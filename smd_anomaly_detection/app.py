import os
import sys
import pickle
import torch
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, field_validator

# ── Path configuration to import local modules ───────────────────────────────
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from smd_anomaly_detection.models.lstm_autoencoder import LSTMAutoencoder
from smd_anomaly_detection.models.gru_autoencoder import GRUAutoencoder
from smd_anomaly_detection.models.usad import USAD

# ── Load environment config ──────────────────────────────────────────────────
MODEL_TYPE = os.getenv("MODEL_TYPE", "gru").lower()  # "gru", "lstm", or "usad"
WINDOW_SIZE = int(os.getenv("WINDOW_SIZE", "50"))
NUM_FEATURES = int(os.getenv("NUM_FEATURES", "38"))
HIDDEN_SIZE = int(os.getenv("HIDDEN_SIZE", "64"))
NUM_LAYERS = int(os.getenv("NUM_LAYERS", "2"))
LATENT_DIM = int(os.getenv("LATENT_DIM", "64"))
DEFAULT_THRESHOLD = float(os.getenv("DEFAULT_THRESHOLD", "0.05"))

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    os.path.join(PROJECT_ROOT, "smd_outputs", "models", f"{MODEL_TYPE}_autoencoder.pt" if MODEL_TYPE != "usad" else "usad.pt")
)
SCALER_PATH = os.getenv(
    "SCALER_PATH",
    os.path.join(PROJECT_ROOT, "smd_outputs", "models", "scaler.pkl")
)

# ── Initialize FastAPI ────────────────────────────────────────────────────────
app = FastAPI(
    title="SMD Anomaly Detection API",
    description="Real-time multivariate server telemetry anomaly detection.",
    version="1.0.0"
)

# Global variables for loaded model, device, and scaler
model = None
scaler = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@app.on_event("startup")
def load_artifacts():
    global model, scaler
    
    # 1. Load Scaler
    if os.path.exists(SCALER_PATH):
        try:
            with open(SCALER_PATH, "rb") as f:
                scaler = pickle.load(f)
            print(f"[Startup] Scaler loaded successfully from {SCALER_PATH}")
        except Exception as e:
            print(f"[Startup] Error loading scaler: {e}")
    else:
        print(f"[Startup] Warning: Scaler not found at {SCALER_PATH}. Predictions will assume pre-scaled values.")

    # 2. Instantiate Model Class
    if MODEL_TYPE == "gru":
        model = GRUAutoencoder(
            input_size=NUM_FEATURES,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            window_size=WINDOW_SIZE
        )
    elif MODEL_TYPE == "lstm":
        model = LSTMAutoencoder(
            input_size=NUM_FEATURES,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            window_size=WINDOW_SIZE
        )
    elif MODEL_TYPE == "usad":
        input_dim = WINDOW_SIZE * NUM_FEATURES
        model = USAD(input_dim=input_dim, latent_dim=LATENT_DIM)
    else:
        raise ValueError(f"Unknown MODEL_TYPE: {MODEL_TYPE}")

    # 3. Load Model Weights
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            model.to(device)
            model.eval()
            print(f"[Startup] Model weights loaded from {MODEL_PATH} on {device}")
        except Exception as e:
            print(f"[Startup] Error loading model weights: {e}")
            model = None
    else:
        print(f"[Startup] Warning: Model weights not found at {MODEL_PATH}. Prediction endpoint will return dummy errors.")


# ── Pydantic Request validation ──────────────────────────────────────────────
class WindowPayload(BaseModel):
    window: list[list[float]]

    @field_validator("window")
    @classmethod
    def validate_dimensions(cls, v):
        if len(v) != WINDOW_SIZE:
            raise ValueError(f"Input window length must be exactly {WINDOW_SIZE} timesteps.")
        for i, timestep in enumerate(v):
            if len(timestep) != NUM_FEATURES:
                raise ValueError(f"Timestep {i} must contain exactly {NUM_FEATURES} features.")
        return v


# ── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Return API health status, loaded configuration, and resource availability."""
    return {
        "status": "healthy" if model is not None else "degraded",
        "model_type": MODEL_TYPE,
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "window_size": WINDOW_SIZE,
        "num_features": NUM_FEATURES,
        "device": str(device),
        "configured_threshold": DEFAULT_THRESHOLD
    }

@app.post("/predict")
def predict(
    payload: WindowPayload,
    threshold: float = Query(None, description="Override the default anomaly score threshold.")
):
    """
    Predict anomaly status for a single multivariate time-series window.
    
    Returns:
      - anomaly_score: Float (reconstruction error)
      - is_anomaly: Boolean flag
      - threshold: Current threshold used
    """
    global model, scaler
    
    if model is None:
        raise HTTPException(
            status_code=503, 
            detail="Model is not loaded. Please train the model and restart the service."
        )

    # Resolve threshold
    eval_thresh = threshold if threshold is not None else DEFAULT_THRESHOLD

    # Convert window to numpy array
    try:
        data = np.array(payload.window, dtype=np.float32)  # shape: (W, F)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid data structure: {e}")

    # Scale the window if scaler is available
    if scaler is not None:
        try:
            # MinMaxScaler expects 2D array of shape (N, F).
            # Our data is already shape (W, F).
            data = scaler.transform(data).astype(np.float32)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Scaling error: {e}")

    # Convert to torch tensor and run forward pass
    with torch.no_grad():
        x = torch.tensor(data).unsqueeze(0).to(device)  # shape: (1, W, F)
        
        if MODEL_TYPE == "usad":
            # USAD expects flat representation
            x_flat = x.view(1, -1)  # shape: (1, W*F)
            x_hat1, x_hat2 = model(x_flat)
            # Use USAD's built-in scoring formula (alpha=0.1, beta=0.9 as defaults)
            score_tensor = USAD.anomaly_score(x_flat, x_hat1, x_hat2, alpha=0.1, beta=0.9)
            score = float(score_tensor.cpu().numpy()[0])
        else:
            # LSTM/GRU expect sequence input
            x_hat = model(x)  # shape: (1, W, F)
            # Per-window MSE reconstruction loss
            score_tensor = ((x - x_hat) ** 2).mean()
            score = float(score_tensor.cpu().numpy())

    return {
        "model_type": MODEL_TYPE,
        "anomaly_score": round(score, 6),
        "threshold": eval_thresh,
        "is_anomaly": score > eval_thresh
    }
