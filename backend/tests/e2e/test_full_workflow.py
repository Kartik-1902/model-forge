from unittest.mock import MagicMock, patch
from httpx import AsyncClient
import pytest


@pytest.fixture
def mock_mlflow():
    with patch("app.core.model_registry.mlflow.get_run") as mock_get_run, \
         patch("app.core.model_card.mlflow.get_run") as mock_card_get_run, \
         patch("app.core.inference_engine.mlflow.artifacts.download_artifacts") as mock_download:
        fake_run = MagicMock()
        fake_run.data.metrics = {
            "accuracy": 0.95,
            "f1": 0.94,
            "operational_inference_latency": 0.005,
            "operational_artifact_size_bytes": 1024,
            "operational_memory_usage_mb": 12.0,
        }
        fake_run.data.params = {"n_estimators": "100", "pipeline_passed": "True"}
        fake_run.data.tags = {"task_name": "tabular_classification", "model_name": "random_forest"}
        fake_run.info.start_time = 1700000000000
        fake_run.info.end_time = 1700000005000

        mock_get_run.return_value = fake_run
        mock_card_get_run.return_value = fake_run
        mock_download.return_value = "/fake/model.pkl"
        yield mock_get_run, mock_download


@pytest.mark.asyncio
async def test_full_platform_lifecycle_and_rollback(client: AsyncClient, mock_mlflow):
    """End-to-end integration test validating the full Phase 1 platform lifecycle:

    1. Register Model v1 -> Verify Staging
    2. Retrieve Model Card v1
    3. Promote v1 to Production -> Hot-reload engine
    4. Predict with v1 -> Verify model_version == 1 in response
    5. Register Model v2 -> Verify Staging
    6. Promote v2 to Production -> Verify v2 Production, v1 Archived
    7. Predict with v2 -> Verify model_version == 2 in response
    8. Rollback -> Verify v1 Production, v2 Archived
    9. Predict after Rollback -> Verify model_version == 1 in response
    10. Query Prediction Logs -> Verify log ingestion, latencies, and input hashes
    """
    # Mock inference model implementation instances
    mock_model_v1 = MagicMock()
    mock_model_v1.predict.return_value = MagicMock(prediction="class_0", confidence=0.92)

    mock_model_v2 = MagicMock()
    mock_model_v2.predict.return_value = MagicMock(prediction="class_1", confidence=0.87)

    # 1. Register Model v1
    reg_v1_resp = await client.post(
        "/api/v1/models",
        json={
            "mlflow_run_id": "run_v1_test_123",
            "model_name": "random_forest",
            "task_name": "tabular_classification",
        },
    )
    assert reg_v1_resp.status_code == 201
    v1_data = reg_v1_resp.json()
    assert v1_data["version"] == 1
    assert v1_data["stage"] == "Staging"

    # 2. Retrieve Model Card for v1
    card_resp = await client.get("/api/v1/models/tabular_classification/random_forest/versions/1/card")
    assert card_resp.status_code == 200
    card_data = card_resp.json()
    assert card_data["model_name"] == "random_forest"
    assert card_data["task_name"] == "tabular_classification"

    # Patch InferenceEngine._load_model to load mock_model_v1 for v1
    with patch("app.tasks.registry.TaskRegistry.get_model") as mock_get_model:
        mock_model_cls = MagicMock()
        mock_model_cls.load.return_value = mock_model_v1
        mock_get_model.return_value = mock_model_cls

        # 3. Promote v1 to Production
        prom_v1_resp = await client.put(
            "/api/v1/models/tabular_classification/random_forest/versions/1/stage",
            json={"stage": "Production"},
        )
        assert prom_v1_resp.status_code == 200
        assert prom_v1_resp.json()["stage"] == "Production"
        assert prom_v1_resp.json()["promoted_at"] is not None

        # 4. Predict with v1
        pred_v1_resp = await client.post(
            "/api/v1/predict/tabular_classification/random_forest",
            json={"features": {"feature_0": 1.0, "feature_1": 2.0, "feature_2": 3.0, "feature_3": 4.0}},
        )
        assert pred_v1_resp.status_code == 200
        assert pred_v1_resp.json()["model_version"] == 1
        assert pred_v1_resp.json()["prediction"] == "class_0"

    # 5. Register Model v2
    reg_v2_resp = await client.post(
        "/api/v1/models",
        json={
            "mlflow_run_id": "run_v2_test_456",
            "model_name": "random_forest",
            "task_name": "tabular_classification",
        },
    )
    assert reg_v2_resp.status_code == 201
    v2_data = reg_v2_resp.json()
    assert v2_data["version"] == 2
    assert v2_data["stage"] == "Staging"

    # Patch InferenceEngine._load_model to load mock_model_v2 for v2
    with patch("app.tasks.registry.TaskRegistry.get_model") as mock_get_model:
        mock_model_cls = MagicMock()
        mock_model_cls.load.return_value = mock_model_v2
        mock_get_model.return_value = mock_model_cls

        # 6. Promote v2 to Production
        prom_v2_resp = await client.put(
            "/api/v1/models/tabular_classification/random_forest/versions/2/stage",
            json={"stage": "Production"},
        )
        assert prom_v2_resp.status_code == 200
        assert prom_v2_resp.json()["stage"] == "Production"

        # Verify v1 is now Archived and v2 is Production in the registry
        versions_resp = await client.get("/api/v1/models/tabular_classification/random_forest/versions")
        assert versions_resp.status_code == 200
        versions = {v["version"]: v["stage"] for v in versions_resp.json()}
        assert versions[2] == "Production"
        assert versions[1] == "Archived"

        # 7. Predict with v2
        pred_v2_resp = await client.post(
            "/api/v1/predict/tabular_classification/random_forest",
            json={"features": {"feature_0": 1.0, "feature_1": 2.0, "feature_2": 3.0, "feature_3": 4.0}},
        )
        assert pred_v2_resp.status_code == 200
        assert pred_v2_resp.json()["model_version"] == 2
        assert pred_v2_resp.json()["prediction"] == "class_1"

    # Patch for rollback to load v1 back
    with patch("app.tasks.registry.TaskRegistry.get_model") as mock_get_model:
        mock_model_cls = MagicMock()
        mock_model_cls.load.return_value = mock_model_v1
        mock_get_model.return_value = mock_model_cls

        # 8. Execute Rollback to previous Production version
        rollback_resp = await client.post(
            "/api/v1/models/tabular_classification/random_forest/rollback",
            json={},
        )
        assert rollback_resp.status_code == 200
        assert rollback_resp.json()["version"] == 1
        assert rollback_resp.json()["stage"] == "Production"

        # Verify DB states after rollback: v1 is Production, v2 is Archived
        versions_after = await client.get("/api/v1/models/tabular_classification/random_forest/versions")
        assert versions_after.status_code == 200
        states_after = {v["version"]: v["stage"] for v in versions_after.json()}
        assert states_after[1] == "Production"
        assert states_after[2] == "Archived"

        # 9. Predict after rollback -> Must execute with v1
        pred_post_rollback = await client.post(
            "/api/v1/predict/tabular_classification/random_forest",
            json={"features": {"feature_0": 1.0, "feature_1": 2.0, "feature_2": 3.0, "feature_3": 4.0}},
        )
        assert pred_post_rollback.status_code == 200
        assert pred_post_rollback.json()["model_version"] == 1
        assert pred_post_rollback.json()["prediction"] == "class_0"

    # 10. Query Prediction Logs and verify full logging
    logs_resp = await client.get("/api/v1/predict/logs?task_name=tabular_classification&model_name=random_forest")
    assert logs_resp.status_code == 200
    logs = logs_resp.json()
    assert len(logs) == 3
    versions_logged = [log["model_version"] for log in logs]
    assert 1 in versions_logged
    assert 2 in versions_logged
    for log in logs:
        assert log["task_name"] == "tabular_classification"
        assert log["model_name"] == "random_forest"
        assert "input_hash" in log
        assert "latency_ms" in log
        assert log["latency_ms"] >= 0
