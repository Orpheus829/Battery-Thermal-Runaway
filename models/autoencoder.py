"""
LSTM Autoencoder — Layer 5 (Anomaly Detection).

Trained exclusively on NASA PCoE healthy discharge cycles.
At inference: per-channel reconstruction error flags anomalies.
Never sees TR events during training.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Tuple


class LSTMAutoencoder(nn.Module):
    """
    Sequence-to-sequence LSTM autoencoder.
    Encoder compresses, decoder reconstructs the input sequence.
    Anomaly score = per-channel MSE between input and reconstruction.
    """

    def __init__(
        self,
        n_features: int = 5,
        lstm_hidden: int = 32,
        lstm_layers: int = 1,
        latent_dim: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_features = n_features
        self.lstm_hidden = lstm_hidden
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # Bottleneck: compress to latent_dim
        self.enc_fc = nn.Linear(lstm_hidden, latent_dim)

        # Expand back
        self.dec_fc = nn.Linear(latent_dim, lstm_hidden)

        # Decoder: reconstruct full sequence from latent vector
        self.decoder = nn.LSTM(
            input_size=lstm_hidden,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.output_layer = nn.Linear(lstm_hidden, n_features)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) → latent: (B, latent_dim)"""
        _, (h, _) = self.encoder(x)
        latent = self.enc_fc(h[-1])             # (B, latent_dim)
        return latent

    def decode(self, latent: torch.Tensor, seq_len: int) -> torch.Tensor:
        """latent: (B, latent_dim) → recon: (B, T, F)"""
        hidden = self.dec_fc(latent)             # (B, lstm_hidden)
        # Repeat latent as input sequence
        dec_input = hidden.unsqueeze(1).repeat(1, seq_len, 1)
        out, _ = self.decoder(dec_input)
        return self.output_layer(out)            # (B, T, F)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns reconstruction: (B, T, F)"""
        latent = self.encode(x)
        return self.decode(latent, x.size(1))

    def reconstruction_error(
        self, x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Per-channel MSE between input and reconstruction.
        Returns dict with overall and per-channel errors.
        x: (B, T, F)
        """
        recon = self.forward(x)
        # Per-channel MSE: (B, F)
        per_channel = ((x - recon) ** 2).mean(dim=1)

        return {
            "E_AE_total":   per_channel.mean(dim=1),   # (B,)
            "E_AE_per_ch":  per_channel,               # (B, F)
            "reconstruction": recon,
        }


def train_autoencoder(
    model: LSTMAutoencoder,
    X_healthy: np.ndarray,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 0.001,
    device: str = "cpu",
    verbose: bool = True,
) -> LSTMAutoencoder:
    """
    Train the autoencoder on healthy windows only.
    X_healthy: (N, T, F) numpy array
    """
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    X_tensor = torch.FloatTensor(X_healthy)
    dataset = torch.utils.data.TensorDataset(X_tensor)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True
    )

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)

        avg_loss = total_loss / len(X_healthy)
        if verbose and (epoch + 1) % 10 == 0:
            print(f"  [AE] Epoch {epoch+1}/{epochs}  loss={avg_loss:.6f}")

    return model


def compute_anomaly_scores(
    model: LSTMAutoencoder,
    X: np.ndarray,
    batch_size: int = 256,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute anomaly scores for a set of windows.
    Returns:
      E_total  : (N,) overall reconstruction error per window
      E_per_ch : (N, F) per-channel reconstruction error
    """
    model.eval()
    X_tensor = torch.FloatTensor(X)
    dataset = torch.utils.data.TensorDataset(X_tensor)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False
    )

    E_total_list, E_per_ch_list = [], []

    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            errors = model.reconstruction_error(batch)
            E_total_list.append(errors["E_AE_total"].cpu().numpy())
            E_per_ch_list.append(errors["E_AE_per_ch"].cpu().numpy())

    return np.concatenate(E_total_list), np.concatenate(E_per_ch_list)
