"""
Training pipeline for DL-HIDS models (PyTorch).

Trains both the Deep Autoencoder and the LSTM Autoencoder on normal-class
samples, saving model weights, training history, and anomaly thresholds.
"""

import os
import json
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.autoencoder import build_autoencoder
from models.lstm_autoencoder import build_lstm_autoencoder

SAVED_MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _ensure_dirs() -> None:
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def _compute_reconstruction_errors(
    model: nn.Module,
    X: np.ndarray,
    reshape_lstm: bool = False,
) -> np.ndarray:
    """Compute per-sample MSE reconstruction errors."""
    model.eval()
    with torch.no_grad():
        t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        if reshape_lstm:
            t = t.unsqueeze(1)  # (N, 1, D)
        recon = model(t)
        if reshape_lstm:
            recon = recon.squeeze(1)
            t = t.squeeze(1)
        # Clip errors to 0.20 to prevent single binary features from dominating threshold logic
        mae = torch.mean(torch.clamp(torch.abs(t - recon), max=0.20), dim=1)
    return mae.cpu().numpy()


def compute_threshold(model: nn.Module, X: np.ndarray, reshape_lstm: bool = False) -> dict:
    """Compute anomaly threshold as mean + 3*std of reconstruction errors."""
    errors = _compute_reconstruction_errors(model, X, reshape_lstm)
    mean_err = float(np.mean(errors))
    std_err = float(np.std(errors))
    threshold = mean_err + 3 * std_err
    return {"mean": mean_err, "std": std_err, "threshold": threshold}


def _train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    model_path: str,
    patience: int = 10,
) -> dict:
    """Generic training loop with early stopping and checkpointing."""
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    model.to(DEVICE)

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0
    history = {"loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        # ── Train ──
        model.train()
        train_losses = []
        for (batch,) in train_loader:
            batch = batch.to(DEVICE)
            recon = model(batch)
            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        # ── Validate ──
        model.eval()
        val_losses = []
        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(DEVICE)
                recon = model(batch)
                loss = criterion(recon, batch)
                val_losses.append(loss.item())

        avg_train = np.mean(train_losses)
        avg_val = np.mean(val_losses)
        history["loss"].append(float(avg_train))
        history["val_loss"].append(float(avg_val))

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} — loss: {avg_train:.6f}  val_loss: {avg_val:.6f}")

        # ── Checkpoint ──
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"  Early stopping at epoch {epoch} (patience={patience})")
            break

    # Restore best weights and save
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), model_path)

    return history


def _prepare_loaders(
    X: np.ndarray, batch_size: int, val_split: float, reshape_lstm: bool
) -> tuple[DataLoader, DataLoader]:
    """Split data and create DataLoaders."""
    n_val = int(len(X) * val_split)
    X_train_np, X_val_np = X[n_val:], X[:n_val]

    if reshape_lstm:
        X_train_t = torch.tensor(X_train_np, dtype=torch.float32).unsqueeze(1)
        X_val_t = torch.tensor(X_val_np, dtype=torch.float32).unsqueeze(1)
    else:
        X_train_t = torch.tensor(X_train_np, dtype=torch.float32)
        X_val_t = torch.tensor(X_val_np, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train_t), batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(TensorDataset(X_val_t), batch_size=batch_size, drop_last=True)
    return train_loader, val_loader


def train_autoencoder(
    X_train_normal: np.ndarray,
    input_dim: int,
    epochs: int = 100,
    batch_size: int = 32,
) -> tuple[nn.Module, dict, dict]:
    """Train the Deep Autoencoder and return model + history + threshold."""
    _ensure_dirs()

    model = build_autoencoder(input_dim)
    model_path = os.path.join(SAVED_MODELS_DIR, "autoencoder.pt")

    print("\n" + "─" * 50)
    print("  Training Deep Autoencoder")
    print("─" * 50)

    train_loader, val_loader = _prepare_loaders(X_train_normal, batch_size, 0.1, False)
    history = _train_loop(model, train_loader, val_loader, epochs, model_path)

    # Threshold
    thresh_info = compute_threshold(model, X_train_normal, reshape_lstm=False)
    with open(os.path.join(RESULTS_DIR, "ae_threshold.json"), "w") as f:
        json.dump(thresh_info, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "ae_history.json"), "w") as f:
        json.dump(history, f)

    print(f"[✓] Autoencoder threshold: {thresh_info['threshold']:.6f}")
    return model, history, thresh_info


def train_lstm_autoencoder(
    X_train_normal: np.ndarray,
    input_dim: int,
    epochs: int = 100,
    batch_size: int = 32,
) -> tuple[nn.Module, dict, dict]:
    """Train the LSTM Autoencoder and return model + history + threshold."""
    _ensure_dirs()

    model = build_lstm_autoencoder(input_dim, timesteps=1)
    model_path = os.path.join(SAVED_MODELS_DIR, "lstm_autoencoder.pt")

    print("\n" + "─" * 50)
    print("  Training LSTM Autoencoder")
    print("─" * 50)

    train_loader, val_loader = _prepare_loaders(X_train_normal, batch_size, 0.1, True)
    history = _train_loop(model, train_loader, val_loader, epochs, model_path)

    # Threshold
    thresh_info = compute_threshold(model, X_train_normal, reshape_lstm=True)
    with open(os.path.join(RESULTS_DIR, "lstm_threshold.json"), "w") as f:
        json.dump(thresh_info, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "lstm_history.json"), "w") as f:
        json.dump(history, f)

    print(f"[✓] LSTM-AE threshold: {thresh_info['threshold']:.6f}")
    return model, history, thresh_info
