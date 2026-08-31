"""
Evidential PINN — Layer 3a.

Architecture:
  Input (B, T, F)
  → 1D CNN (local temporal patterns)     [ablation: can disable]
  → LSTM (long-range sequence modeling)
  → Evidential head → (γ, ν, α, β)     [Normal-Inverse-Gamma params]

Outputs per forward pass:
  T_ML   : temperature prediction (mean of NIG)
  sigma2_epistemic : epistemic uncertainty
  sigma2_aleatoric : aleatoric uncertainty

Loss:
  L = L_NLL_evidential + lambda_phys * ||epsilon_phys||²
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Dict, Optional


# ── Evidential regression loss (Amini et al., 2020) ──────────────────────────

def evidential_loss(
    y: torch.Tensor,
    gamma: torch.Tensor,
    nu: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    lambda_coef: float = 1.0,
) -> torch.Tensor:
    """
    Normal-Inverse-Gamma negative log-likelihood + regularization.
    y     : targets (B,)
    gamma : predicted mean (B,)
    nu    : evidence for mean (B,)  — must be > 0
    alpha : evidence for variance (B,) — must be > 1
    beta  : scale (B,)  — must be > 0
    """
    omega = 2.0 * beta * (1.0 + nu)

    nll = (
        0.5 * torch.log(torch.tensor(np.pi) / (nu + 1e-8))
        - alpha * torch.log(omega + 1e-8)
        + (alpha + 0.5) * torch.log(nu * (y - gamma)**2 + omega + 1e-8)
        + torch.lgamma(alpha + 1e-8)
        - torch.lgamma(alpha + 0.5 + 1e-8)
    )

    # Evidence regularizer: penalizes high evidence on wrong predictions
    reg = torch.abs(y - gamma) * (2.0 * nu + alpha)

    return (nll + lambda_coef * reg).mean()


def decompose_uncertainty(
    nu: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Decompose NIG output into aleatoric and epistemic uncertainty.
    sigma2_aleatoric = beta / (alpha - 1)        [irreducible noise]
    sigma2_epistemic = beta / (nu * (alpha - 1)) [reducible model gap]
    """
    denom = (alpha - 1.0).clamp(min=1e-4)
    sigma2_aleatoric = beta / denom
    sigma2_epistemic = beta / (nu.clamp(min=1e-4) * denom)
    return sigma2_aleatoric, sigma2_epistemic


# ── Model definition ──────────────────────────────────────────────────────────

class EvidentialPINN(nn.Module):
    """
    CNN-LSTM with evidential output head.

    use_cnn : if False, skip CNN (for ablation CNN+LSTM vs LSTM-only)
    """

    def __init__(
        self,
        n_features: int = 5,
        cnn_filters: int = 32,
        cnn_kernel: int = 5,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.2,
        evidential_hidden: int = 32,
        use_cnn: bool = True,
    ):
        super().__init__()
        self.use_cnn = use_cnn
        self.n_features = n_features

        # CNN block
        if use_cnn:
            self.cnn = nn.Sequential(
                nn.Conv1d(n_features, cnn_filters, kernel_size=cnn_kernel,
                          padding=cnn_kernel // 2),
                nn.ReLU(),
                nn.Conv1d(cnn_filters, cnn_filters, kernel_size=3, padding=1),
                nn.ReLU(),
            )
            lstm_in = cnn_filters
        else:
            self.cnn = None
            lstm_in = n_features

        # LSTM block
        self.lstm = nn.LSTM(
            input_size=lstm_in,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)

        # Evidential head: outputs 4 NIG parameters (γ, ν, α, β)
        self.evidential_head = nn.Sequential(
            nn.Linear(lstm_hidden, evidential_hidden),
            nn.ReLU(),
            nn.Linear(evidential_hidden, 4),
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x : (B, T, F)
        Returns: gamma, nu, alpha, beta — each (B,)
        """
        # CNN expects (B, F, T)
        if self.use_cnn:
            out = self.cnn(x.permute(0, 2, 1))   # (B, cnn_filters, T)
            out = out.permute(0, 2, 1)            # (B, T, cnn_filters)
        else:
            out = x

        # LSTM — take final timestep hidden state
        out, _ = self.lstm(out)                   # (B, T, lstm_hidden)
        out = self.dropout(out[:, -1, :])         # (B, lstm_hidden)

        # Evidential output
        ev = self.evidential_head(out)            # (B, 4)

        gamma = ev[:, 0]
        nu    = F.softplus(ev[:, 1]) + 1e-4      # > 0
        alpha = F.softplus(ev[:, 2]) + 1.0       # > 1
        beta  = F.softplus(ev[:, 3]) + 1e-4      # > 0

        return gamma, nu, alpha, beta

    def predict(
        self, x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Full inference: returns T_ML, sigma2_epistemic, sigma2_aleatoric.
        """
        gamma, nu, alpha, beta = self.forward(x)
        s2_alea, s2_epi = decompose_uncertainty(nu, alpha, beta)
        return {
            "T_ML":              gamma,
            "sigma2_epistemic":  s2_epi,
            "sigma2_aleatoric":  s2_alea,
            "gamma": gamma, "nu": nu, "alpha": alpha, "beta": beta,
        }


# ── PINN training step ────────────────────────────────────────────────────────

class EvidentialPINNLoss(nn.Module):
    """
    Combined evidential NLL + physics residual loss.
    L = L_evidential + lambda_phys * mean(epsilon_phys²)
    """

    def __init__(self, lambda_phys: float = 0.1):
        super().__init__()
        self.lambda_phys = lambda_phys

    def forward(
        self,
        y: torch.Tensor,
        gamma: torch.Tensor,
        nu: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        epsilon_phys: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        y             : targets (B,) — temperature at window end
        epsilon_phys  : physics residual (B, T-1) or None
        """
        l_ev = evidential_loss(y, gamma, nu, alpha, beta)

        if epsilon_phys is not None and self.lambda_phys > 0:
            l_phys = (epsilon_phys ** 2).mean()
            loss = l_ev + self.lambda_phys * l_phys
        else:
            l_phys = torch.tensor(0.0)
            loss = l_ev

        return loss, {
            "loss_total":      loss.item(),
            "loss_evidential": l_ev.item(),
            "loss_physics":    l_phys.item() if isinstance(l_phys, torch.Tensor) else 0.0,
        }
