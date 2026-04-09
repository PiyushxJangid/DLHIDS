# 🛡️ DL-HIDS: Deep Learning Host Intrusion Detection System

> A production-ready **Host Intrusion Detection System** that uses **Deep Autoencoders** and **LSTM Autoencoders** to detect anomalous host system behavior in real-time — trained entirely on **unsupervised learning** using the **NSL-KDD** dataset.

---


## 💡 What Is This?

**DL-HIDS** is a two-model intrusion detection system that learns what "normal" host system activity looks like, then flags anything that deviates — without ever being explicitly told what an attack looks like.

Instead of rule-based detection (e.g., firewalls), this system uses **unsupervised deep learning** to automatically discover anomalies in system calls and usage patterns.

**Key capabilities:**
- 🔍 Detects anomalies at 4 severity levels: `NORMAL`, `LOW`, `MEDIUM`, `HIGH`
- ⚡ Real-time prediction via a FastAPI REST endpoint
- 📊 Live monitoring via a Streamlit dashboard
- 🖥️ Simulated host monitoring agent with SOC-realistic system activity
- 🧠 Dual-model ensemble: Dense Autoencoder + LSTM Autoencoder

---

## 🧠 How It Works

### The Core Idea: Unsupervised Anomaly Detection

The models are trained **only on normal system activity**. They learn to compress and reconstruct it accurately. When an anomaly (attack) occurs, the model fails to reconstruct it correctly — resulting in a high **reconstruction error**.

```
Normal Behavior  →  Low Reconstruction Error  →  NORMAL
Anomalous Activity →  High Reconstruction Error →  ANOMALY
```

### Step-by-Step Flow

```
Raw Host Features (41 columns)
        │
        ▼
  MinMax Scaling + Label Encoding
        │
        ▼
┌─────────────────────────────┐
│  Deep Autoencoder (PyTorch) │  ← Compress 122-dim → 16-dim → reconstruct
└─────────────────────────────┘
┌─────────────────────────────┐
│  LSTM Autoencoder (PyTorch) │  ← Temporal pattern compression
└─────────────────────────────┘
        │
        ▼
  Reconstruction Error (Clipped MAE)
        │
        ▼
  Compare against threshold (μ + 3σ)
        │
        ▼
  Severity: NORMAL / LOW / MEDIUM / HIGH
```

### Why Clipped MAE?

In host system data, one extreme feature spike (e.g., massive `num_failed_logins`) can dominate the error signal. We clip per-feature errors to `0.20` so a single outlier feature cannot single-handedly trigger an alert. The model must detect deviation **across multiple metrics**.

### Why μ + 3σ Threshold?

The threshold is calculated from the training set's reconstruction errors:
- **μ**: Average error on normal training data
- **σ**: Standard deviation of that error
- **Threshold = μ + 3σ** — captures 99.7% of normal variance

Any error above this is flagged as anomalous. Severity is determined by how far above the threshold the error is.

---

## 📁 Project Structure

```
DLHIDS/
├── data/
│   └── preprocessing.py        # NSL-KDD dataset loader, encoder, normalizer
├── models/
│   ├── autoencoder.py          # Deep Autoencoder architecture (PyTorch)
│   └── lstm_autoencoder.py     # LSTM Autoencoder architecture (PyTorch)
├── training/
│   └── trainer.py              # Training loop with early stopping
├── evaluation/
│   ├── anomaly_detector.py     # Threshold-based anomaly classifier
│   └── evaluator.py            # Metrics (accuracy, F1, confusion matrix)
├── prediction/
│   └── predictor.py            # Real-time single-sample prediction
├── api/
│   └── main.py                 # FastAPI REST API
├── dashboard/
│   └── app.py                  # Streamlit SOC dashboard
├── host_monitor.py             # Simulated host monitoring agent
├── simulate_hids_attack.py     # Attack traffic simulator for testing
├── evaluate_only.py            # Run evaluation without retraining
├── auto_tune_thresholds.py     # Threshold auto-tuning utility
├── run_pipeline.py             # End-to-end pipeline: train + evaluate
└── requirements.txt
```

**Auto-generated directories after training:**

| Directory       | Contents                                          |
|-----------------|---------------------------------------------------|
| `datasets/`     | Downloaded NSL-KDD CSV files                      |
| `artifacts/`    | Saved scaler and label encodings (`.joblib`)      |
| `saved_models/` | Best model checkpoints (`.keras` / `.pt`)         |
| `results/`      | Metrics JSON, confusion matrix PNGs, error plots  |

---

## 🛠️ Tech Stack

| Category         | Libraries                              |
|------------------|----------------------------------------|
| Deep Learning    | PyTorch ≥ 2.0                         |
| Data Processing  | pandas, numpy, scikit-learn            |
| Visualization    | matplotlib, seaborn, plotly            |
| API Server       | FastAPI, Uvicorn                       |
| Dashboard        | Streamlit                              |
| Host Monitoring  | psutil, requests                       |
| Python Version   | 3.10+                                  |

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/DLHIDS.git
cd DLHIDS
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the System

### Step 1 — Train Both Models (Full Pipeline)

This downloads the NSL-KDD dataset, preprocesses it, trains both models, and evaluates them:

```bash
python run_pipeline.py
```

> **Note:** First run downloads ~5 MB of data. Training runs up to 100 epochs per model with early stopping. Expect 5–15 minutes depending on your hardware.

**Expected output:**
```
Pipeline completed in 312.4s
AE   — Accuracy: 0.9721  F1: 0.9698
LSTM — Accuracy: 0.9684  F1: 0.9661
```

### Step 2 — Start the API Server

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Swagger docs available at: **http://localhost:8000/docs**

### Step 3 — Launch the Monitoring Dashboard

```bash
streamlit run dashboard/app.py
```

Opens at: **http://localhost:8501**

> ⚠️ The API server (Step 2) must be running for the Real-time Alerts tab to work.

### Step 4 — Run the Host Monitoring Agent

In a separate terminal, start the simulated monitoring agent:

```bash
python host_monitor.py
```

This generates SOC-realistic traffic (78% normal, 15% low, 5% medium, 2% high severity) and continuously feeds it to the API for real-time classification.

### Step 5 — Simulate an Attack (Optional)

```bash
python simulate_hids_attack.py
```

Sends targeted attack payloads to the API to test detection capability.

---

## 📡 API Reference

**Base URL:** `http://localhost:8000`

### `GET /health`

Returns the current health status of the API.

**Response:**
```json
{ "status": "ok" }
```

### `POST /predict`

Classifies a set of host system features as normal or anomalous.

**Request Body:**
```json
{
  "features": {
    "duration": 0,
    "protocol_type": "tcp",
    "service": "http",
    "flag": "SF",
    "src_bytes": 181,
    "dst_bytes": 5450,
    "num_failed_logins": 0,
    "logged_in": 1,
    "root_shell": 0,
    "num_file_creations": 2,
    "count": 8,
    "srv_count": 8
    // ... all 41 host features
  }
}
```

**Response:**
```json
{
  "anomaly_score": 0.03142,
  "is_anomaly": false,
  "severity": "normal",
  "threshold": 0.08751
}
```

| Field           | Description                                           |
|-----------------|-------------------------------------------------------|
| `anomaly_score` | Reconstruction error (lower = more normal)            |
| `is_anomaly`    | `true` if score exceeds threshold                     |
| `severity`      | One of: `normal`, `low`, `medium`, `high`             |
| `threshold`     | The μ + 3σ cutoff used for classification             |

---

## 📊 Dashboard

The Streamlit dashboard has four tabs:

| Tab                  | What It Shows                                              |
|----------------------|------------------------------------------------------------|
| 📊 Anomaly Scores    | Histogram of reconstruction errors with threshold line     |
| 🔢 Confusion Matrix  | Heatmap with accuracy, precision, recall, F1-score         |
| 📋 Prediction Logs   | Table of all predictions made in the current session       |
| 🚨 Real-time Alerts  | Manual host metric submission with live classification     |

---

## 🏗️ Model Architecture

### Deep Autoencoder

```
Input (122-dim host features)
  └─► Linear(122→64) → ReLU
        └─► Linear(64→32) → ReLU
              └─► Linear(32→16) → ReLU    ← Bottleneck (latent space)
                    └─► Linear(16→32) → ReLU
                          └─► Linear(32→64) → ReLU
                                └─► Linear(64→122) → Sigmoid
```

### LSTM Autoencoder

```
Input (122-dim sequence)
  └─► LSTM(64) → LSTM(32) → Latent Vector
        └─► RepeatVector
              └─► LSTM(32) → LSTM(64)
                    └─► TimeDistributed Dense → Output
```

| Model             | Loss | Bottleneck | Best For                    |
|-------------------|------|------------|-----------------------------|
| Deep Autoencoder  | MSE  | 16 neurons | Static system anomalies     |
| LSTM Autoencoder  | MSE  | Sequence   | Temporal/sequential attacks |

---

## 🔍 Anomaly Detection Logic

```
Reconstruction Error = mean(clip(|original - reconstructed|, 0.0, 0.20))

Threshold = μ + 3σ  (over training set errors)

Severity:
  score < threshold           → NORMAL
  threshold ≤ score < μ+4σ   → LOW
  μ+4σ ≤ score < μ+5σ        → MEDIUM
  score ≥ μ+5σ               → HIGH
```

---


