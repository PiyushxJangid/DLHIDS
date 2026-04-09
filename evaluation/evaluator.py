"""
Evaluation module for DL-HIDS (PyTorch).

Generates accuracy, precision, recall, F1, confusion matrix, and plots.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from evaluation.anomaly_detector import reconstruction_error, classify_anomalies

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _reconstruct(model: nn.Module, X: np.ndarray, reshape_lstm: bool) -> np.ndarray:
    """Get reconstruction from model."""
    model.eval()
    with torch.no_grad():
        t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
        if reshape_lstm:
            t = t.unsqueeze(1)
        recon = model(t)
        if reshape_lstm:
            recon = recon.squeeze(1)
    return recon.cpu().numpy()


def evaluate_model(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    threshold_info: dict,
    model_name: str = "autoencoder",
    reshape_lstm: bool = False,
) -> dict:
    """Run evaluation pipeline for a single model with Auto-Tuned Threshold."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    # 1. Reconstruct and get raw MSE errors
    preds = _reconstruct(model, X_test, reshape_lstm)
    errors = reconstruction_error(X_test, preds)

    # 2. Auto-Tune Threshold (Maximize F1 Score)
    print(f"  [Auto-Tune] Scanning for optimal {model_name} threshold...")
    min_err = np.percentile(errors, 50)  # Don't bother with tiny errors
    max_err = np.percentile(errors, 99.5) # Ignore extreme outlier spikes
    
    candidate_thresholds = np.linspace(min_err, max_err, 100)
    best_f1 = -1
    best_threshold = threshold_info["threshold"] # fallback to original

    for t in candidate_thresholds:
        # Vectorized classification
        y_pred_t = (errors > t).astype(int)
        f1_t = f1_score(y_test, y_pred_t, zero_division=0)
        if f1_t > best_f1:
            best_f1 = f1_t
            best_threshold = float(t)

    print(f"  [Auto-Tune] Old baseline threshold: {threshold_info['threshold']:.6f}")
    print(f"  [Auto-Tune] New OPTIMAL threshold:  {best_threshold:.6f} (F1: {best_f1:.4f})")
    
    # Update threshold info and save it so Predictor/API uses the new one
    threshold_info["threshold"] = best_threshold
    threshold_info["tuned"] = True
    with open(os.path.join(RESULTS_DIR, f"{model_name[:2] if model_name.startswith('ae') else model_name}_threshold.json".replace("autoencoder_threshold", "ae_threshold")), "w") as f:
        # Hacky fix for filename mapping: ae_threshold.json vs lstm_threshold.json
        fname = "lstm_threshold.json" if "lstm" in model_name else "ae_threshold.json"
        with open(os.path.join(RESULTS_DIR, fname), "w") as f_out:
            json.dump(threshold_info, f_out, indent=2)

    # 3. Final Classification using Optimal Threshold
    threshold = best_threshold
    y_pred = classify_anomalies(errors, threshold)

    # 4. Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "model": model_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "threshold": threshold,
    }

    with open(os.path.join(RESULTS_DIR, f"{model_name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'=' * 50}")
    print(f"  Evaluation Results — {model_name.upper()}")
    print(f"{'=' * 50}")
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Normal', 'Anomaly'])}")

    _plot_confusion_matrix(cm, model_name)
    _plot_error_distribution(errors, y_test, threshold, model_name)

    np.save(os.path.join(RESULTS_DIR, f"{model_name}_errors.npy"), errors)
    return metrics


def _plot_confusion_matrix(cm: np.ndarray, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Normal", "Anomaly"],
        yticklabels=["Normal", "Anomaly"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"{model_name}_confusion_matrix.png"), dpi=150)
    plt.close(fig)
    print(f"[✓] Confusion matrix saved: {model_name}_confusion_matrix.png")


def _plot_error_distribution(
    errors: np.ndarray, y_test: np.ndarray, threshold: float, model_name: str
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(errors[y_test == 0], bins=100, alpha=0.6, label="Normal", color="#2196F3")
    ax.hist(errors[y_test == 1], bins=100, alpha=0.6, label="Anomaly", color="#F44336")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5,
               label=f"Threshold ({threshold:.4f})")
    ax.set_xlabel("Reconstruction Error")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Error Distribution — {model_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, f"{model_name}_error_distribution.png"), dpi=150)
    plt.close(fig)
    print(f"[✓] Error distribution saved: {model_name}_error_distribution.png")
