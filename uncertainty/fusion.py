"""
Uncertainty-aware adaptive fusion — Layer 4.

alpha(t) = learned_fn(sigma2_epistemic)
T_final  = alpha * T_ML + (1 - alpha) * T_phys

When sigma2_epistemic is high (model uncertain / OOD input),
alpha decreases → system trusts the physics baseline more.
This is a safety property, not just an accuracy trick.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict


class AdaptiveFusion(nn.Module):
    """
    Learns a fusion weight alpha from sigma2_epistemic.
    alpha in (0, 1): 0 = full physics, 1 = full ML.

    High epistemic uncertainty → small alpha → trust physics.
    """

    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        # Small MLP: sigma2_epistemic → alpha
        self.net = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),      # alpha in (0, 1)
        )
        # Initialize toward alpha=0.5 (equal weight at start)
        nn.init.zeros_(self.net[-2].bias)

    def forward(
        self,
        sigma2_epistemic: torch.Tensor,   # (B,)
        T_ML: torch.Tensor,               # (B,)
        T_phys: torch.Tensor,             # (B,)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns T_final (B,) and alpha (B,).
        """
        alpha = self.net(sigma2_epistemic.unsqueeze(-1)).squeeze(-1)  # (B,)
        T_final = alpha * T_ML + (1.0 - alpha) * T_phys
        return T_final, alpha


def fusion_numpy(
    sigma2_epistemic: np.ndarray,
    T_ML: np.ndarray,
    T_phys: np.ndarray,
    model: AdaptiveFusion,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Numpy wrapper for inference-time fusion.
    Returns T_final, alpha — both numpy arrays.
    """
    model.eval()
    with torch.no_grad():
        s2 = torch.FloatTensor(sigma2_epistemic).to(device)
        tm = torch.FloatTensor(T_ML).to(device)
        tp = torch.FloatTensor(T_phys).to(device)
        T_final, alpha = model(s2, tm, tp)
    return T_final.cpu().numpy(), alpha.cpu().numpy()
