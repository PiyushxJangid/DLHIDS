"""
Anomaly detection logic.

Computes reconstruction error and classifies inputs as normal or anomalous
with severity levels: low, medium, high.
"""

import numpy as np


def reconstruction_error(original: np.ndarray, reconstructed: np.ndarray) -> np.ndarray:
    """Compute per-sample Mean Clipped Absolute Error for robust scoring.
    Clipping to 0.20 ensures that a single fully-mispredicted binary feature
    cannot single-handedly breach the anomaly threshold."""
    return np.mean(np.clip(np.abs(original - reconstructed), a_min=0.0, a_max=0.20), axis=1)


def classify_anomalies(
    errors: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """
    Binary classification: 1 = anomaly if error > threshold.
    """
    return (errors > threshold).astype(int)


def severity_level(
    error: float,
    threshold: float,
) -> str:
    """
    Classify severity based on calibrated multipliers of the dynamic threshold.
    Calibrated against modern SOC industry parameter ranges:
    """
    if error <= threshold:
        return "normal"
    elif error <= 1.5 * threshold:
        return "low"
    elif error <= 3.0 * threshold:
        return "medium"
    else:
        return "high"


def severity_levels_batch(
    errors: np.ndarray,
    threshold: float,
) -> list[str]:
    """Classify severity for a batch of errors."""
    return [severity_level(e, threshold) for e in errors]
