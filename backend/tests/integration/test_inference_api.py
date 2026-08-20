import pytest
from httpx import AsyncClient
from unittest.mock import patch, MagicMock


@pytest.fixture
def mock_engine_predict():
    with patch("app.core.inference_engine.InferenceEngine.predict") as mock_predict:
        yield mock_predict


@pytest.mark.asyncio
async def test_predict_success(client: AsyncClient, mock_engine_predict):
    mock_engine_predict.return_value = (MagicMock(prediction=1, confidence=0.9), 2)

    payload = {
        "features": {
            "feature_0": 1.0,
            "feature_1": 2.0,
            "feature_2": 3.0,
            "feature_3": 4.0,
        }
    }

    response = await client.post("/api/v1/predict/tabular_classification/random_forest", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == 1
    assert data["confidence"] == 0.9
    assert data["model_version"] == 2


@pytest.mark.asyncio
async def test_predict_and_query_logs(client: AsyncClient, mock_engine_predict):
    mock_engine_predict.return_value = (MagicMock(prediction="cat", confidence=0.88), 1)

    payload = {
        "features": {
            "feature_0": 10.5,
            "feature_1": 20.2,
            "feature_2": 30.1,
            "feature_3": 40.0,
        }
    }

    resp = await client.post("/api/v1/predict/tabular_classification/random_forest", json=payload)
    assert resp.status_code == 200

    # Query logs endpoint
    logs_resp = await client.get("/api/v1/predict/logs?task_name=tabular_classification&model_name=random_forest")
    assert logs_resp.status_code == 200
    logs = logs_resp.json()
    assert len(logs) >= 1
    log = logs[0]
    assert log["task_name"] == "tabular_classification"
    assert log["model_name"] == "random_forest"
    assert log["model_version"] == 1
    assert log["prediction"] == "cat"
    assert log["confidence"] == 0.88
    assert "latency_ms" in log
    assert "input_hash" in log
    assert log["input_data"] == payload


@pytest.mark.asyncio
async def test_predict_invalid_input(client: AsyncClient):
    # Pass missing 'features' key entirely
    payload = {
        "wrong_key": {
            "feature_0": 1.0,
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
            "feature_3": 4.0,
        }
    }
    response = await client.post("/api/v1/predict/tabular_classification/random_forest", json=payload)
    assert response.status_code == 404
    assert "No production model loaded" in response.text
