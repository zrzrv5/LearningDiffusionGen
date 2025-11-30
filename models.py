"""
Score Model for Li-Si-P-S Amorphous Structure Generation

This module implements the score model for unconditional diffusion-based
generation of Li-Si-P-S (lithium thiophosphate) solid electrolyte structures.

Architecture: MeshGraphNet-based Encoder-Processor-Decoder
"""

import torch
import numpy as np

from torch import Tensor
from typing import Tuple

from torch import nn
from graphite import MLP, GaussianRandomFourierFeatures, Processor, Decoder

import lightning as L


class Encoder(nn.Module):
    """
    Encoder for the diffusion model.
    
    Encodes:
    - Node features (one-hot atomic species) -> node embeddings
    - Edge features (relative positions + distances) -> edge embeddings  
    - Time step -> time embeddings (added to node embeddings)
    
    Args:
        num_species: Number of atomic species (4 for Li-Si-P-S)
        node_dim: Output dimension for node embeddings
        edge_dim: Output dimension for edge embeddings
    """
    def __init__(self, num_species: int, node_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.num_species = num_species
        self.node_dim = node_dim
        self.edge_dim = edge_dim

        # Node encoder: one-hot species -> embedding
        self.embed_node = nn.Sequential(
            MLP([num_species, node_dim, node_dim], act=nn.SiLU()), 
            nn.LayerNorm(node_dim)
        )
        
        # Edge encoder: [edge_vec (3D), edge_len (1D)] -> embedding
        self.embed_edge = nn.Sequential(
            MLP([4, edge_dim, edge_dim], act=nn.SiLU()),  # 3 + 1 = 4
            nn.LayerNorm(edge_dim)
        )
        
        # Time encoder: scalar time -> embedding (Fourier features)
        self.embed_time = nn.Sequential(
            GaussianRandomFourierFeatures(node_dim, input_dim=1),
            MLP([node_dim, node_dim, node_dim], act=nn.SiLU()),
            nn.LayerNorm(node_dim),
        )

    def forward(self, x: Tensor, edge_attr: Tensor, t: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x: One-hot species [num_nodes, num_species]
            edge_attr: Edge features [num_edges, 4]
            t: Time step [num_nodes, 1]
            
        Returns:
            h_node: Node embeddings [num_nodes, node_dim]
            h_edge: Edge embeddings [num_edges, edge_dim]
        """
        h_node = self.embed_node(x)
        h_edge = self.embed_edge(edge_attr)
        h_node = h_node + self.embed_time(t)
        return h_node, h_edge


class ScoreModel(nn.Module):
    """
    Full score model: Encoder -> Processor (MGN) -> Decoder
    
    Predicts the score (gradient of log probability) for denoising.
    Output is normalized by sigma for stable training.
    """
    def __init__(self, encoder, processor, decoder):
        super().__init__()
        self.encoder   = encoder
        self.processor = processor
        self.decoder   = decoder
    
    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor, 
                t: Tensor, sigma: Tensor) -> Tensor:
        """
        Args:
            x: One-hot species [num_nodes, num_species]
            edge_index: Graph connectivity [2, num_edges]
            edge_attr: Edge features [num_edges, 4]
            t: Diffusion time [num_nodes, 1]
            sigma: Noise level [num_nodes, 1]
            
        Returns:
            score: Predicted score / sigma [num_nodes, 3]
        """
        h_node, h_edge = self.encoder(x, edge_attr, t)
        h_node, h_edge = self.processor(h_node, edge_index, h_edge)
        return self.decoder(h_node) / sigma


class LitScoreNet(L.LightningModule):
    """
    PyTorch Lightning module for training the score model.
    
    Features:
    - Exponential Moving Average (EMA) for stable inference
    - Denoising score matching loss
    - Adam optimizer
    
    Args:
        num_species: Number of atomic species (4 for Li, Si, P, S)
        num_convs: Number of message passing layers
        dim: Hidden dimension
        ema_decay: EMA decay rate (higher = slower update)
        learn_rate: Learning rate
    """
    def __init__(self, num_species: int = 4, num_convs: int = 5, dim: int = 200, 
                 ema_decay: float = 0.9999, learn_rate: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        
        # Core model
        self.model = ScoreModel(
            encoder   = Encoder(num_species, dim, dim),
            processor = Processor(num_convs, dim, dim),
            decoder   = Decoder(dim, 3),  # Output 3D displacement
        )

        # EMA model for stable inference
        ema_avg = lambda avg_params, params, num_avg: ema_decay*avg_params + (1-ema_decay)*params
        self.ema_model = torch.optim.swa_utils.AveragedModel(self.model, avg_fn=ema_avg)

        self.learn_rate = learn_rate

    def training_step(self, batch, batch_idx):
        """
        Denoising score matching loss:
        L = E[||sigma * score + eps||^2]
        """
        score = self.model(batch.z, batch.edge_index, batch.edge_attr, batch.t, batch.sigma_r)
        loss = (score * batch.sigma_r + batch.eps_r).pow(2).sum(dim=-1).mean()
        
        self.log('train_loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch.num_graphs)
        return loss
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.learn_rate)

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        self.ema_model.update_parameters(self.model)

