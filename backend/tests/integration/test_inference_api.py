import pytest
from httpx import AsyncClient
from unittest.mock import patch, MagicMock

from app.db.models import RegisteredModel
from app.core.model_card import ModelStage

@pytest.fixture
def mock_engine_predict():
    with patch("app.core.inference_engine.InferenceEngine.predict") as mock_predict:
        yield mock_predict

@pytest.mark.asyncio
async def test_predict_success(client: AsyncClient, mock_engine_predict):
    mock_engine_predict.return_value = (MagicMock(prediction=1, confidence=0.9), 2)
    
    # We use tabular_classification because we know it exists in the registry 
    # (since the registry is auto-discovered in the fixture).
    # Random Forest takes 4 features according to its schema.
    payload = {
        "features": {
            "feature_0": 1.0,
            "feature_1": 2.0,
            "feature_2": 3.0,
            "feature_3": 4.0
        }
    }
    
    response = await client.post("/api/v1/predict/tabular_classification/random_forest", json=payload)
    
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == 1
    assert data["confidence"] == 0.9
    assert data["model_version"] == 2
    
@pytest.mark.asyncio
async def test_predict_invalid_input(client: AsyncClient):
    # Pass missing 'features' key entirely
    payload = {
        "wrong_key": {
            "feature_0": 1.0
        }
    }
    
    response = await client.post("/api/v1/predict/tabular_classification/random_forest", json=payload)
    assert response.status_code == 422
    assert "features" in response.text
    
@pytest.mark.asyncio
async def test_predict_missing_model(client: AsyncClient, mock_engine_predict):
    mock_engine_predict.side_effect = KeyError("Not found")
    
    payload = {
        "features": {
            "feature_0": 1.0,
            "feature_1": 2.0,
            "feature_2": 3.0,
            "feature_3": 4.0
        }
    }
    response = await client.post("/api/v1/predict/tabular_classification/random_forest", json=payload)
    assert response.status_code == 404
    assert "No production model loaded" in response.text
