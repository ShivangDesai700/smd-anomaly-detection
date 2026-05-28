import os
import sys
import pytest
from fastapi.testclient import TestClient
import torch

# Add project root to path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import smd_anomaly_detection.app as app_module
from smd_anomaly_detection.app import app

client = TestClient(app)

@pytest.fixture(autouse=True)
def ensure_mock_model():
    """Ensure a mock model is loaded if weights are not available on disk."""
    if app_module.model is None:
        class MockModel:
            def __call__(self, x):
                # Returns dummy output matching expected shapes on the same device as x
                W, F = app_module.WINDOW_SIZE, app_module.NUM_FEATURES
                if app_module.MODEL_TYPE == "usad":
                    # USAD returns AE1 and AE2 outputs of shape (B, W*F)
                    return torch.zeros(1, W * F, device=x.device), torch.zeros(1, W * F, device=x.device)
                else:
                    # LSTM/GRU returns shape (B, W, F)
                    return torch.zeros(1, W, F, device=x.device)
            def to(self, device):
                return self
            def eval(self):
                return self
        app_module.model = MockModel()
        print("[Test Fixture] Mock model successfully injected for test execution.")


def test_health_endpoint():
    """Test that the health endpoint returns details and status successfully."""
    response = client.get("/health")
    assert response.status_code == 200
    json_data = response.json()
    assert "status" in json_data
    assert "model_type" in json_data
    assert "window_size" in json_data
    assert "num_features" in json_data


def test_predict_endpoint_valid_payload():
    """Test prediction with a valid window dimensions payload."""
    W = app_module.WINDOW_SIZE
    F = app_module.NUM_FEATURES
    
    # Generate valid dummy payload (W timesteps of F features)
    dummy_window = [[0.0] * F for _ in range(W)]
    
    response = client.post("/predict", json={"window": dummy_window})
    assert response.status_code == 200
    json_data = response.json()
    assert "anomaly_score" in json_data
    assert "is_anomaly" in json_data
    assert "threshold" in json_data
    assert json_data["model_type"] == app_module.MODEL_TYPE


def test_predict_endpoint_invalid_window_size():
    """Test that predict endpoint fails validation when window size is incorrect."""
    F = app_module.NUM_FEATURES
    # Payload has window size of W - 5 (invalid)
    invalid_window = [[0.0] * F for _ in range(app_module.WINDOW_SIZE - 5)]
    
    response = client.post("/predict", json={"window": invalid_window})
    assert response.status_code == 422  # Validation Error


def test_predict_endpoint_invalid_feature_dimension():
    """Test that predict endpoint fails validation when feature dimensions are incorrect."""
    W = app_module.WINDOW_SIZE
    # Payload has 10 features instead of 38 (invalid)
    invalid_window = [[0.0] * 10 for _ in range(W)]
    
    response = client.post("/predict", json={"window": invalid_window})
    assert response.status_code == 422  # Validation Error
