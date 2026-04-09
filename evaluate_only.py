import sys, os
import pickle, json, torch

from models.autoencoder import build_autoencoder
from evaluation.evaluator import evaluate_model

# Load test data
with open("artifacts/preprocessed_data.pkl", "rb") as f:
    data = pickle.load(f)

X_test, y_test = data["X_test"], data["y_test"]

# Re-Evaluate Autoencoder
model = build_autoencoder(X_test.shape[1])
model.load_state_dict(torch.load("saved_models/autoencoder.pt"))
model.to("mps" if torch.backends.mps.is_available() else "cpu")

with open("results/ae_threshold.json", "r") as f:
    thresh_info = json.load(f)

evaluate_model(model, X_test, y_test, thresh_info, model_name="autoencoder")

