"""
LSTM Autoencoder model for sequential anomaly detection (PyTorch).

Architecture:
  Encoder: LSTM(64) → LSTM(32) → latent
  Decoder: repeat latent → LSTM(32) → LSTM(64) → Linear → Sigmoid
"""

import torch
import torch.nn as nn


class LSTMAutoencoder(nn.Module):
    """LSTM Autoencoder for sequence reconstruction."""

    def __init__(self, input_dim: int, timesteps: int = 1):
        super().__init__()
        self.input_dim = input_dim
        self.timesteps = timesteps

        # ── Encoder ──
        self.enc_lstm1 = nn.LSTM(input_dim, 64, batch_first=True)
        self.enc_drop1 = nn.Dropout(0.2)
        self.enc_lstm2 = nn.LSTM(64, 32, batch_first=True)

        # ── Decoder ──
        self.dec_lstm1 = nn.LSTM(32, 32, batch_first=True)
        self.dec_drop1 = nn.Dropout(0.2)
        self.dec_lstm2 = nn.LSTM(32, 64, batch_first=True)
        self.output_layer = nn.Linear(64, input_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, timesteps, features)

        # Encode
        out, _ = self.enc_lstm1(x)
        out = self.enc_drop1(out)
        _, (hidden, _) = self.enc_lstm2(out)
        # hidden shape: (1, batch, 32)
        latent = hidden.squeeze(0)  # (batch, 32)

        # Repeat for decoder input
        dec_input = latent.unsqueeze(1).repeat(1, self.timesteps, 1)  # (batch, timesteps, 32)

        # Decode
        out, _ = self.dec_lstm1(dec_input)
        out = self.dec_drop1(out)
        out, _ = self.dec_lstm2(out)
        out = self.sigmoid(self.output_layer(out))  # (batch, timesteps, input_dim)
        return out


def build_lstm_autoencoder(input_dim: int, timesteps: int = 1) -> LSTMAutoencoder:
    """Build an LSTM Autoencoder."""
    return LSTMAutoencoder(input_dim, timesteps)


if __name__ == "__main__":
    model = build_lstm_autoencoder(122, timesteps=1)
    total = sum(p.numel() for p in model.parameters())
    print(f"LSTMAutoencoder — {total:,} parameters")
    print(model)
