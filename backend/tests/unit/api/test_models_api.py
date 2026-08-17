import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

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
        mock.return_value = mock_meta
        yield mock

@pytest.fixture
def mock_registry():
    with patch("app.api.routes.models.ModelRegistry") as MockRegistry:
        # MockRegistry is the class. When instantiated, it returns mock_instance
        # But wait, in routes we use dependency injection:
        # async def get_model_registry(db) -> ModelRegistry: return ModelRegistry(db)
        # So we should patch the actual dependency or the class itself.
        mock_instance = MagicMock()
        MockRegistry.return_value = mock_instance
        
        # We need to make the async methods return coroutines that return the values
        # MagicMock handles async methods in Python 3.8+ by returning AsyncMock if they are defined as async,
        # but since we are mocking a class, let's explicitly use AsyncMock for the methods.
        from unittest.mock import AsyncMock
        mock_instance.register_model = AsyncMock()
        mock_instance.list_models = AsyncMock()
        mock_instance.list_versions = AsyncMock()
        mock_instance.get_model_card = AsyncMock()
        mock_instance.promote_model = AsyncMock()
        mock_instance.rollback_to_previous = AsyncMock()
        mock_instance.rollback_to_version = AsyncMock()
        
        yield mock_instance

def test_register_model_success(client: TestClient, mock_registry):
    mock_model = MagicMock()
    mock_model.model_name = "rf_model"
    mock_model.task_name = "tabular_task"
    mock_model.version = 1
    mock_model.stage = "Staging"
    mock_model.registered_at = "2025-01-01T00:00:00Z"
    
    # Needs to be a Pydantic dict or object that matches RegisterModelResponse
    mock_registry.register_model.return_value = mock_model
    
    response = client.post(
        "/api/v1/models",
        json={"mlflow_run_id": "test_run", "model_name": "rf_model", "task_name": "tabular_task"},
        headers={"X-API-Key": "test"}
    )
    
    assert response.status_code == 201
    data = response.json()
    assert data["version"] == 1
    assert data["stage"] == "Staging"

def test_register_model_validation_error(client: TestClient, mock_registry):
    mock_registry.register_model.side_effect = ValueError("Model did not pass evaluation")
    
    response = client.post(
        "/api/v1/models",
        json={"mlflow_run_id": "test_run", "model_name": "rf_model", "task_name": "tabular_task"},
        headers={"X-API-Key": "test"}
    )
    
    assert response.status_code == 400
    assert "Model did not pass evaluation" in response.json()["detail"]

def test_list_models_pagination(client: TestClient, mock_registry):
    mock_registry.list_models.return_value = []
    
    response = client.get(
        "/api/v1/models?skip=10&limit=5",
        headers={"X-API-Key": "test"}
    )
    
    assert response.status_code == 200
    mock_registry.list_models.assert_called_once_with(task_name=None, stage=None, skip=10, limit=5)

def test_list_versions_pagination(client: TestClient, mock_registry):
    mock_registry.list_versions.return_value = []
    
    response = client.get(
        "/api/v1/models/task/model/versions?skip=20&limit=50",
        headers={"X-API-Key": "test"}
    )
    
    assert response.status_code == 200
    mock_registry.list_versions.assert_called_once_with(task_name="task", model_name="model", skip=20, limit=50)

def test_get_model_card_not_found(client: TestClient, mock_registry):
    mock_registry.get_model_card.side_effect = ValueError("Model version 99 not found")
    
    response = client.get(
        "/api/v1/models/task/model/versions/99/card",
        headers={"X-API-Key": "test"}
    )
    
    assert response.status_code == 404

def test_change_stage_concurrency_error(client: TestClient, mock_registry):
    mock_registry.promote_model.side_effect = ValueError("Another version was promoted to Production concurrently.")
    
    response = client.put(
        "/api/v1/models/task/model/versions/1/stage",
        json={"stage": "Production"},
        headers={"X-API-Key": "test"}
    )
    
    assert response.status_code == 409
    assert "concurrently" in response.json()["detail"]

def test_rollback_to_previous(client: TestClient, mock_registry):
    import uuid
    mock_model = MagicMock()
    mock_model.id = uuid.uuid4()
    mock_model.model_name = "model"
    mock_model.task_name = "task"
    mock_model.version = 1
    mock_model.stage = "Production"
    mock_model.mlflow_run_id = "run_1"
    mock_model.promoted_at = "2025-01-01T00:00:00Z"
    
    mock_registry.rollback_to_previous.return_value = mock_model
    
    response = client.post(
        "/api/v1/models/task/model/rollback",
        json={},
        headers={"X-API-Key": "test"}
    )
    
    assert response.status_code == 200
    mock_registry.rollback_to_previous.assert_called_once_with(task_name="task", model_name="model")

def test_rollback_to_version(client: TestClient, mock_registry):
    import uuid
    mock_model = MagicMock()
    mock_model.id = uuid.uuid4()
    mock_model.model_name = "model"
    mock_model.task_name = "task"
    mock_model.version = 3
    mock_model.stage = "Production"
    mock_model.mlflow_run_id = "run_3"
    mock_model.promoted_at = "2025-01-01T00:00:00Z"
    
    mock_registry.rollback_to_version.return_value = mock_model
    
    response = client.post(
        "/api/v1/models/task/model/rollback",
        json={"version": 3},
        headers={"X-API-Key": "test"}
    )
    
    assert response.status_code == 200
    mock_registry.rollback_to_version.assert_called_once_with(task_name="task", model_name="model", target_version=3)
