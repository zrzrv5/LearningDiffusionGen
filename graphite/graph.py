"""
Neural network utilities for graph neural networks.

Extracted from graphite library for self-contained project.
Includes: MLP, basis functions, MeshGraphNets components, periodic graph construction.
"""

import torch
import copy
from torch import nn
from torch_geometric.utils import scatter

from torch import Tensor
from typing import List, Tuple


# ============== MLP ==============

class MLP(nn.Module):
    """Multi-layer perceptron."""
    def __init__(self, dims: List[int], act=None) -> None:
        super().__init__()
        self.dims = dims
        self.act = act
        
        num_layers = len(dims)
        layers = []
        for i in range(num_layers - 1):
            layers += [nn.Linear(dims[i], dims[i+1])]
            if (act is not None) and (i < num_layers - 2):
                layers += [act]

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp(x)


# ============== Basis Functions ==============

class GaussianRandomFourierFeatures(nn.Module):
    """
    Gaussian random Fourier features for time embedding.
    Reference: https://arxiv.org/abs/2006.10739
    """
    def __init__(self, embed_dim: int, input_dim: int = 1, sigma: float = 1.0) -> None:
        super().__init__()
        self.register_buffer('B', torch.randn(input_dim, embed_dim // 2) * sigma)

    def forward(self, v: Tensor) -> Tensor:
        v_proj = 2 * torch.pi * v @ self.B
        return torch.cat([torch.cos(v_proj), torch.sin(v_proj)], dim=-1)


# ============== MeshGraphNets Components ==============

class EdgeProcessor(nn.Module):
    def __init__(self, dims: List[int]) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(MLP(dims, act=nn.SiLU()), nn.LayerNorm(dims[-1]))

    def forward(self, x_i: Tensor, x_j: Tensor, edge_attr: Tensor) -> Tensor:
        out = torch.cat([x_i, x_j, edge_attr], dim=-1)
        out = self.edge_mlp(out)
        return edge_attr + out


class NodeProcessor(nn.Module):
    def __init__(self, dims: List[int]) -> None:
        super().__init__()
        self.node_mlp = nn.Sequential(MLP(dims, act=nn.SiLU()), nn.LayerNorm(dims[-1]))

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        j = edge_index[1]
        out = scatter(edge_attr, index=j, dim=0, dim_size=x.size(0))
        out = torch.cat([x, out], dim=-1)
        out = self.node_mlp(out)
        return x + out


class MeshGraphNetsConv(nn.Module):
    """
    MeshGraphNets convolution/processor operation.
    Reference: https://arxiv.org/pdf/2010.03409v4.pdf
    """
    def __init__(self, node_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.edge_processor = EdgeProcessor([node_dim * 2 + edge_dim] + [edge_dim] * 3)
        self.node_processor = NodeProcessor([node_dim + edge_dim] + [node_dim] * 3)
    
    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tuple[Tensor, Tensor]:
        i = edge_index[0]
        j = edge_index[1]
        edge_attr = self.edge_processor(x[i], x[j], edge_attr)
        x = self.node_processor(x, edge_index, edge_attr)
        return x, edge_attr


class Processor(nn.Module):
    """MeshGraphNets Processor (stack of convolutions)."""
    def __init__(self, num_convs: int, node_dim: int, edge_dim: int) -> None:
        super().__init__()
        self.num_convs = num_convs
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.convs = nn.ModuleList(
            [copy.deepcopy(MeshGraphNetsConv(node_dim, edge_dim)) for _ in range(num_convs)]
        )

    def forward(self, h_node: Tensor, edge_index: Tensor, h_edge: Tensor) -> Tuple[Tensor, Tensor]:
        for conv in self.convs:
            h_node, h_edge = conv(h_node, edge_index, h_edge)
        return h_node, h_edge


class Decoder(nn.Module):
    """MeshGraphNets Decoder."""
    def __init__(self, node_dim: int, out_dim: int) -> None:
        super().__init__()
        self.node_dim = node_dim
        self.out_dim = out_dim
        self.decoder = MLP([node_dim, node_dim, out_dim], act=nn.SiLU())
    
    def forward(self, h_node: Tensor) -> Tensor:
        return self.decoder(h_node)


# ============== Graph Construction ==============

def periodic_radius_graph(x: Tensor, r: float, cell: Tensor, loop: bool = False) -> Tuple[Tensor, Tensor]:
    """
    Computes graph edges based on cutoff radius with periodic boundary conditions.
    
    Args:
        x: Atomic positions [N, 3]
        r: Cutoff radius
        cell: Periodic cell matrix [3, 3]
        loop: Whether to include self-loops
        
    Returns:
        edge_index: Edge indices [2, E]
        edge_vec: Edge vectors [E, 3]
    
    Note: O(N^2) complexity, but fast for small systems.
    """
    inv_cell = torch.linalg.pinv(cell)
    
    # Compute all pairwise vectors
    vec = x[None, :, :] - x[:, None, :]
    
    # Apply minimum image convention
    vec = vec - torch.round(vec @ inv_cell) @ cell
    
    # Compute distances
    dist = torch.linalg.norm(vec, dim=-1)
    
    # Exclude self-loops if needed
    dist += torch.eye(x.size(0), device=x.device) * (1. - float(loop)) * (r + 1.)
    
    # Find edges within cutoff
    edge_index = torch.nonzero(dist < r).T
    i, j = edge_index
    edge_vec = vec[i, j]
    
    return edge_index, edge_vec

