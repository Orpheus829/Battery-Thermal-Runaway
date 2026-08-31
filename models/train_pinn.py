"""
Training loop for the Evidential PINN (Layer 3a).
Handles: batching, physics loss, early stopping, checkpointing.
"""

import os
import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, Tuple, Optional

from models.evidential_pinn import EvidentialPINN, EvidentialPINNLoss
from bernardi_ode import BernardiODE


def train_pinn(
    model: EvidentialPINN,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    ode: BernardiODE,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 0.001,
    lambda_phys: float = 0.1,
    lr_patience: int = 10,
    grad_clip: float = 1.0,
    device: str = "cpu",
    save_path: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, list]:
    """
    Train the Evidential PINN with physics-regularized loss.

    X_train : (N, T, F)
    y_train : (N,) — temperature at end of window (regression target)
    """
    model = model.to(device)
    criterion = EvidentialPINNLoss(lambda_phys=lambda_phys)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=lr_patience // 2, factor=0.5
    )

    # Datasets
    X_tr = torch.FloatTensor(X_train)
    y_tr = torch.FloatTensor(y_train)
    X_va = torch.FloatTensor(X_val)
    y_va = torch.FloatTensor(y_val)

    train_ds = TensorDataset(X_tr, y_tr)
    val_ds   = TensorDataset(X_va, y_va)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    history = {"train_loss": [], "val_loss": [], "val_mse": []}
    best_val_loss = float("inf")
    patience_count = 0

    for epoch in range(epochs):
        # ── Training ──────────────────────────────────────────────
        model.train()
        train_losses = []

        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()

            gamma, nu, alpha, beta = model(X_b)

            # Physics residual: use TC1 channel (index 2) as temperature
            # approximate current as zero (ORNL has no current sensor)
            T_pred = gamma.detach().cpu().numpy()
            eps_phys = None
            if lambda_phys > 0:
                # Simplified: compute residual on batch mean trajectory
                # Full per-sample residual is expensive; use batch-level proxy
                T_arr = X_b[:, :, 2].mean(dim=0).cpu().numpy()  # mean T trace
                t_arr = np.arange(len(T_arr), dtype=float)
                I_arr = np.zeros_like(t_arr)   # ORNL no current — zero proxy
                try:
                    resid = ode.physics_residual(t_arr, T_arr, I_arr)
                    eps_phys = torch.FloatTensor(resid).to(device)
                    eps_phys = eps_phys.unsqueeze(0).expand(len(X_b), -1)
                except Exception:
                    eps_phys = None

            loss, loss_dict = criterion(y_b, gamma, nu, alpha, beta, eps_phys)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_losses.append(loss_dict["loss_total"])

        # ── Validation ────────────────────────────────────────────
        model.eval()
        val_losses, val_mses = [], []

        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                gamma, nu, alpha, beta = model(X_b)
                loss, _ = criterion(y_b, gamma, nu, alpha, beta)
                mse = ((gamma - y_b) ** 2).mean().item()
                val_losses.append(loss.item())
                val_mses.append(mse)

        avg_train = np.mean(train_losses)
        avg_val   = np.mean(val_losses)
        avg_mse   = np.mean(val_mses)

        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["val_mse"].append(avg_mse)

        scheduler.step(avg_val)

        if verbose and (epoch + 1) % 10 == 0:
            print(f"  [PINN] Epoch {epoch+1:3d}/{epochs}  "
                  f"train={avg_train:.4f}  val={avg_val:.4f}  "
                  f"val_mse={avg_mse:.4f}")

        # Early stopping + checkpointing
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_count = 0
            if save_path:
                torch.save(model.state_dict(), save_path)
        else:
            patience_count += 1
            if patience_count >= lr_patience:
                print(f"  [PINN] Early stopping at epoch {epoch+1}")
                break

    # Load best weights
    if save_path and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))
        print(f"  [PINN] Loaded best checkpoint from {save_path}")

    return history
