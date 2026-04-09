"""
Real-time prediction module for DL-HIDS (PyTorch).

Loads a saved model and artifacts, preprocesses raw input, and returns
anomaly score, prediction, and severity.
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data.preprocessing import CATEGORICAL_COLS, load_artifacts
from models.autoencoder import build_autoencoder
from models.lstm_autoencoder import build_lstm_autoencoder
from evaluation.anomaly_detector import severity_level

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Predictor:
    """Wraps a trained PyTorch model for single-sample inference."""

    def __init__(self, model_type: str = "autoencoder"):
        self.model_type = model_type
        self.is_lstm = model_type == "lstm_autoencoder"

        # Load scaler + column names (need input_dim first)
        self.scaler, self.columns = load_artifacts()
        input_dim = len(self.columns)

        # Build model architecture and load weights
        model_path = os.path.join(SAVED_MODELS_DIR, f"{model_type}.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run the training pipeline first."
            )

        if self.is_lstm:
            self.model = build_lstm_autoencoder(input_dim, timesteps=1)
        else:
            self.model = build_autoencoder(input_dim)

        self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        self.model.to(DEVICE)
        self.model.eval()

        # Load threshold
        thresh_name = "lstm_threshold.json" if self.is_lstm else "ae_threshold.json"
        with open(os.path.join(RESULTS_DIR, thresh_name)) as f:
            self.thresh_info = json.load(f)

    def preprocess_input(self, features: dict) -> np.ndarray:
        """Convert a raw feature dictionary into a model-ready array."""
        df = pd.DataFrame([features])
        cats_present = [c for c in CATEGORICAL_COLS if c in df.columns]
        if cats_present:
            df = pd.get_dummies(df, columns=cats_present)
        df = df.reindex(columns=self.columns, fill_value=0)
        X = self.scaler.transform(df.values.astype(np.float32))
        return X

    def predict(self, features: dict) -> dict:
        """Run a single prediction."""
        X = self.preprocess_input(features)

        with torch.no_grad():
            t = torch.tensor(X, dtype=torch.float32).to(DEVICE)
            if self.is_lstm:
                t = t.unsqueeze(1)
            recon = self.model(t)
            if self.is_lstm:
                recon = recon.squeeze(1)
                t = t.squeeze(1)
            # Clip errors to 0.20 to prevent single binary features from dominating
            error = float(torch.mean(torch.clamp(torch.abs(t - recon), max=0.20)).item())

        threshold = self.thresh_info["threshold"]
        is_anomaly = error > threshold
        sev = severity_level(error, threshold)

        return {
            "anomaly_score": round(error, 6),
            "threshold": round(threshold, 6),
            "prediction": "anomaly" if is_anomaly else "normal",
            "severity": sev,
        }
