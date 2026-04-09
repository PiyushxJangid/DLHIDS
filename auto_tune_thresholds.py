#!/usr/bin/env python3
import sys, os
import json, torch

from models.autoencoder import build_autoencoder
from models.lstm_autoencoder import build_lstm_autoencoder
from evaluation.evaluator import evaluate_model
from data.preprocessing import run_preprocessing

print("Loading data...")
data = run_preprocessing()
X_train_normal = data["X_train_normal"]
X_test = data["X_test"]
y_test = data["y_test"]

print("Evaluating Deep Autoencoder...")
model_ae = build_autoencoder(X_test.shape[1])
model_ae.load_state_dict(torch.load("saved_models/autoencoder.pt"))
model_ae.to("mps" if torch.backends.mps.is_available() else "cpu")

with open("results/ae_threshold.json", "r") as f:
    thresh_info_ae = json.load(f)

evaluate_model(model_ae, X_test, y_test, thresh_info_ae, model_name="autoencoder")

print("Evaluating LSTM Autoencoder...")
model_lstm = build_lstm_autoencoder(X_test.shape[1], timesteps=1)
model_lstm.load_state_dict(torch.load("saved_models/lstm_autoencoder.pt"))
model_lstm.to("mps" if torch.backends.mps.is_available() else "cpu")

with open("results/lstm_threshold.json", "r") as f:
    thresh_info_lstm = json.load(f)

evaluate_model(model_lstm, X_test, y_test, thresh_info_lstm, model_name="lstm_autoencoder", reshape_lstm=True)

print("Done tuning thresholds!")
