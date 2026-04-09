#!/usr/bin/env python3
"""
DL-HIDS — Full pipeline runner.

Executes: Preprocessing → Training → Evaluation (for both models).
"""

import os
import sys
import time

# Ensure project root is on PYTHONPATH
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from data.preprocessing import run_preprocessing
from training.trainer import train_autoencoder, train_lstm_autoencoder
from evaluation.evaluator import evaluate_model


def main() -> None:
    t0 = time.time()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║      DL-HIDS: Deep Learning Host Intrusion Detection    ║")
    print("║                 Full Pipeline Runner                     ║")
    print("╚══════════════════════════════════════════════════════════╝\n")

    # ── Step 1: Preprocess ──
    data = run_preprocessing()

    X_train_normal = data["X_train_normal"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    input_dim = data["input_dim"]

    # ── Step 2: Train Deep Autoencoder ──
    ae_model, _, ae_thresh = train_autoencoder(
        X_train_normal, input_dim, epochs=100, batch_size=32
    )

    # ── Step 3: Train LSTM Autoencoder ──
    lstm_model, _, lstm_thresh = train_lstm_autoencoder(
        X_train_normal, input_dim, epochs=100, batch_size=32
    )

    # ── Step 4: Evaluate ──
    ae_metrics = evaluate_model(
        ae_model, X_test, y_test, ae_thresh,
        model_name="autoencoder", reshape_lstm=False,
    )
    lstm_metrics = evaluate_model(
        lstm_model, X_test, y_test, lstm_thresh,
        model_name="lstm_autoencoder", reshape_lstm=True,
    )

    elapsed = time.time() - t0
    print(f"\n{'=' * 58}")
    print(f"  Pipeline completed in {elapsed:.1f}s")
    print(f"  AE  — Accuracy: {ae_metrics['accuracy']:.4f}  F1: {ae_metrics['f1_score']:.4f}")
    print(f"  LSTM — Accuracy: {lstm_metrics['accuracy']:.4f}  F1: {lstm_metrics['f1_score']:.4f}")
    print(f"{'=' * 58}")


if __name__ == "__main__":
    main()
