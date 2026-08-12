import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from app.auth.dependencies import verify_api_key
from app.main import create_app

@pytest.fixture
def client() -> TestClient:
    app = create_app()
    return TestClient(app)

@pytest.fixture(autouse=True)
def mock_auth() -> MagicMock:
    with patch("app.auth.dependencies.KeyStore.validate_key") as mock:
        mock_meta = MagicMock()
        mock_meta.name = "test-user"
        # We need it to return None if there is no api key or it's invalid
        # But wait, verify_api_key checks if api_key header is present. If missing, it throws 401 immediately.
        # We just need validate_key to succeed when an api key is provided.
        mock.return_value = mock_meta
        yield mock

@pytest.fixture
def mock_registry() -> MagicMock:
    with patch("app.core.training_manager.get_registry") as mock:
        registry_instance = MagicMock()
        mock.return_value = registry_instance
        yield registry_instance

@pytest.fixture
def mock_delay() -> MagicMock:
    with patch("app.core.training_manager.execute_training_pipeline.delay") as mock:
        mock_task = MagicMock()
        mock_task.id = "mock-job-id"
        mock.return_value = mock_task
        yield mock

@pytest.fixture
def mock_async_result() -> MagicMock:
    with patch("app.core.training_manager.AsyncResult") as mock:
        mock_result = MagicMock()
        mock_result.state = "TRAINING"
        mock_result.result = None
        mock.return_value = mock_result
        yield mock_result

@pytest.fixture
def mock_revoke() -> MagicMock:
    with patch("app.core.training_manager.celery_app.control.revoke") as mock:
        yield mock


def test_submit_job_no_api_key(client: TestClient) -> None:
    response = client.post("/api/v1/train", json={
        "task_name": "task",
        "model_name": "model",
        "dataset_id": "test_id",
        "target_column": "label"
    })
    assert response.status_code == 401
    assert response.json() == {"detail": "Missing API key. Provide it via the X-API-Key header."}


def test_submit_job_invalid_model(client: TestClient, mock_registry: MagicMock) -> None:
    # Setup mock to raise KeyError like a real registry when model is missing
    mock_registry.get_model.side_effect = KeyError("Model 'invalid' is not registered")
    
    response = client.post(
        "/api/v1/train", 
        json={
            "task_name": "task",
            "model_name": "invalid",
            "dataset_id": "test_id",
            "target_column": "label"
        },
        headers={"X-API-Key": "test-api-key"}
    )
    
    assert response.status_code == 400
    assert "not registered" in response.json()["detail"]


def test_submit_job_success(client: TestClient, mock_registry: MagicMock, mock_delay: MagicMock) -> None:
    # Model exists
    mock_registry.get_model.return_value = MagicMock()
    
    response = client.post(
        "/api/v1/train", 
        json={
            "task_name": "task",
            "model_name": "model",
            "dataset_id": "test_id",
            "target_column": "label",
            "hyperparameters": {"n": 10}
        },
        headers={"X-API-Key": "test-api-key"}
    )
    
    assert response.status_code == 202
    assert response.json() == {"job_id": "mock-job-id"}
    
    # Verify .delay() was called with correctly mapped dataset paths
    mock_delay.assert_called_once_with(
        task_name="task",
        model_name="model",
        training_data_path="test_id",
        evaluation_data_path="test_id",
        target_column="label",
        hyperparameters={"n": 10}
    )


def test_get_job_status(client: TestClient, mock_async_result: MagicMock) -> None:
    response = client.get("/api/v1/train/mock-job-id", headers={"X-API-Key": "test-api-key"})
    
    assert response.status_code == 200
    assert response.json() == {
        "job_id": "mock-job-id",
        "state": "TRAINING",
        "result": None
    }


def test_get_job_status_success_state(client: TestClient, mock_async_result: MagicMock) -> None:
    mock_async_result.state = "SUCCESS"
    mock_async_result.result = {"passed_evaluation": True, "failed_metrics": {}}
    
    response = client.get("/api/v1/train/mock-job-id", headers={"X-API-Key": "test-api-key"})
    
    assert response.status_code == 200
    assert response.json() == {
        "job_id": "mock-job-id",
        "state": "SUCCESS",
        "result": {"passed_evaluation": True, "failed_metrics": {}}
    }


def test_cancel_job(client: TestClient, mock_revoke: MagicMock) -> None:
    response = client.delete("/api/v1/train/mock-job-id", headers={"X-API-Key": "test-api-key"})
    
    assert response.status_code == 204
    mock_revoke.assert_called_once_with("mock-job-id", terminate=True, signal="SIGTERM")


def test_submit_job_broker_down(client: TestClient, mock_registry: MagicMock, mock_delay: MagicMock) -> None:
    mock_registry.get_model.return_value = MagicMock()
    from kombu.exceptions import OperationalError
    mock_delay.side_effect = OperationalError("Connection refused")
    
    response = client.post(
        "/api/v1/train", 
        json={
            "task_name": "task",
            "model_name": "model",
            "dataset_id": "test_id",
            "target_column": "label"
        },
        headers={"X-API-Key": "test-api-key"}
    )
    
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]
