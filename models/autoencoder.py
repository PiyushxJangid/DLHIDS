"""
Deep Autoencoder model for anomaly detection (PyTorch).

Architecture:
  Encoder: input_dim → 64 → 32 → 16  (bottleneck)
  Decoder: 16 → 32 → 64 → input_dim
"""

import torch
import torch.nn as nn


class DeepAutoencoder(nn.Module):
    """Deep Autoencoder with BatchNorm and Dropout."""

    def __init__(self, input_dim: int):
        super().__init__()

        # ── Encoder ──
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),

            nn.Linear(32, 16),
            nn.ReLU(),
        )

        # ── Decoder ──
        self.decoder = nn.Sequential(
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),

            nn.Linear(32, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),

            nn.Linear(64, input_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


def build_autoencoder(input_dim: int) -> DeepAutoencoder:
    """Build a Deep Autoencoder."""
    return DeepAutoencoder(input_dim)


if __name__ == "__main__":
    model = build_autoencoder(122)
    total = sum(p.numel() for p in model.parameters())
    print(f"DeepAutoencoder — {total:,} parameters")
    print(model)
