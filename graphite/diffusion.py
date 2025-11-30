"""
Diffusion utilities for score-based generative models.

Extracted from graphite library for self-contained project.
"""

import torch
from torch import Tensor


class VarianceExplodingDiffuser:
    """
    Variance Exploding (VE) diffusion process.
    
    Forward process: x_t = x_0 + sigma(t) * eps
    where sigma(t) = k * t
    
    Args:
        k: Maximum noise level (sigma_max = k at t=1)
        t_min: Minimum time (avoid division issues)
        t_max: Maximum time
    """
    def __init__(self, k: float = 1.0, t_min: float = 1e-3, t_max: float = 0.999) -> None:
        self.k = k
        self.t_min = t_min
        self.t_max = t_max

        # sigma = k*t (linear noise schedule)
        self.alpha = lambda t: 1
        self.sigma = lambda t: k * t
        self.f     = lambda t: 0
        self.g2    = lambda t: 2 * (k**2) * t
        self.g     = lambda t: self.g2(t) ** 0.5

    def forward_noise(self, x: Tensor, t: Tensor):
        """
        Add noise to data (forward diffusion).
        
        Args:
            x: Clean data [N, D]
            t: Time step [N, 1] or scalar
            
        Returns:
            x_noisy: Noised data
            eps: The noise that was added
        """
        alpha = self.alpha(t)
        sigma = self.sigma(t)
        eps = torch.randn_like(x)
        return alpha * x + sigma * eps, eps

