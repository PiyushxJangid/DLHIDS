"""
FastAPI REST endpoint for DL-HIDS real-time prediction.

Endpoints:
    GET  /health   – health check
    POST /predict  – predict anomaly from host activity features
"""

import os
import sys

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List
import time

from prediction.predictor import Predictor

# Global history for live dashboard
prediction_history = []
MAX_HISTORY = 50

# ── App ──
app = FastAPI(
    title="DL-HIDS API",
    description="Deep Learning Host Intrusion Detection System",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load predictor (lazy singleton) ──
_predictor: Optional[Predictor] = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        try:
            _predictor = Predictor(model_type="autoencoder")
        except FileNotFoundError as e:
            raise HTTPException(
                status_code=503,
                detail=str(e),
            )
    return _predictor


# ── Schemas ──
class HostActivityInput(BaseModel):
    """Raw host activity features as a flat dictionary."""
    features: dict

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "features": {
                        "duration": 0,
                        "protocol_type": "tcp",
                        "service": "http",
                        "flag": "SF",
                        "src_bytes": 181,
                        "dst_bytes": 5450,
                        "land": 0,
                        "wrong_fragment": 0,
                        "urgent": 0,
                        "hot": 0,
                        "num_failed_logins": 0,
                        "logged_in": 1,
                        "num_compromised": 0,
                        "root_shell": 0,
                        "su_attempted": 0,
                        "num_root": 0,
                        "num_file_creations": 0,
                        "num_shells": 0,
                        "num_access_files": 0,
                        "num_outbound_cmds": 0,
                        "is_host_login": 0,
                        "is_guest_login": 0,
                        "count": 8,
                        "srv_count": 8,
                        "serror_rate": 0.0,
                        "srv_serror_rate": 0.0,
                        "rerror_rate": 0.0,
                        "srv_rerror_rate": 0.0,
                        "same_srv_rate": 1.0,
                        "diff_srv_rate": 0.0,
                        "srv_diff_host_rate": 0.0,
                        "dst_host_count": 9,
                        "dst_host_srv_count": 9,
                        "dst_host_same_srv_rate": 1.0,
                        "dst_host_diff_srv_rate": 0.0,
                        "dst_host_same_src_port_rate": 0.11,
                        "dst_host_srv_diff_host_rate": 0.0,
                        "dst_host_serror_rate": 0.0,
                        "dst_host_srv_serror_rate": 0.0,
                        "dst_host_rerror_rate": 0.0,
                        "dst_host_srv_rerror_rate": 0.0,
                    }
                }
            ]
        }
    }


class PredictionOutput(BaseModel):
    anomaly_score: float
    threshold: float
    prediction: str
    severity: str


# ── Endpoints ──

@app.get("/health")
def health():
    return {"status": "healthy", "service": "DL-HIDS"}


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: HostActivityInput):
    """
    Accept host activity features and return anomaly prediction.
    """
    predictor = get_predictor()
    try:
        result = predictor.predict(payload.features)
        
        # Save to history for live monitoring
        entry = {
            "ts": time.time(),
            "features": payload.features,
            "prediction": result["prediction"],
            "severity": result["severity"],
            "anomaly_score": result["anomaly_score"]
        }
        prediction_history.append(entry)
        if len(prediction_history) > MAX_HISTORY:
            prediction_history.pop(0)
            
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {e}")
    return result

@app.get("/live_stream")
def live_stream():
    """Return the recent prediction history for the live dashboard."""
    return {"history": prediction_history}


# ── Static Frontend ──
app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "website"), html=True), name="website")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
