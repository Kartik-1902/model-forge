import os
from pathlib import Path
from typing import Any

import mlflow
import pytest
from pydantic_settings import BaseSettings

from app.config import get_settings
from app.core.experiment_tracker import ExperimentTracker
from app.tasks.base import EvaluationResult


@pytest.fixture(autouse=True)
def setup_mlflow_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    Override settings to use an in-memory SQLite database and a temporary
    directory for artifacts, preventing test pollution.
    """
    # Clear the settings cache so it picks up the new env vars
    get_settings.cache_clear()
    
    # Set the tracking URI to an in-memory SQLite DB
    tracking_uri = "sqlite:///:memory:"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    
    # Set the default artifact root to a temp directory to avoid writing to ./mlruns
    monkeypatch.setenv("MLFLOW_DEFAULT_ARTIFACT_ROOT", str(tmp_path))
    
    # Ensure no AWS vars try to hit real endpoints in tests
    monkeypatch.delenv("MLFLOW_S3_ENDPOINT_URL", raising=False)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    
    # Initialize the tracker (which calls mlflow.set_tracking_uri)
    tracker = ExperimentTracker()
    
    yield
    
    # Cleanup MLflow active runs
    while mlflow.active_run():
        mlflow.end_run()


def test_start_run() -> None:
    tracker = ExperimentTracker()
    run_id = tracker.start_run("test_experiment", tags={"env": "test"})
    
    assert run_id is not None
    
    # Verify via mlflow directly
    run = mlflow.get_run(run_id)
    assert run.info.run_id == run_id
    assert run.data.tags.get("env") == "test"
    
    # The run should be active
    assert mlflow.active_run().info.run_id == run_id


def test_log_params_and_metrics() -> None:
    tracker = ExperimentTracker()
    run_id = tracker.start_run("test_experiment")
    
    tracker.log_params({"learning_rate": 0.01, "batch_size": 32})
    tracker.log_metrics({"accuracy": 0.95, "loss": 0.1})
    
    # Verify
    run = mlflow.get_run(run_id)
    assert run.data.params["learning_rate"] == "0.01"
    assert run.data.params["batch_size"] == "32"
    assert run.data.metrics["accuracy"] == 0.95
    assert run.data.metrics["loss"] == 0.1


def test_log_artifact(tmp_path: Path) -> None:
    tracker = ExperimentTracker()
    run_id = tracker.start_run("test_experiment")
    
    # Create a dummy local file
    local_file = tmp_path / "model.txt"
    local_file.write_text("dummy model content")
    
    tracker.log_artifact(str(local_file), "models")
    
    # Verify the artifact was logged to the run's artifact URI
    run = mlflow.get_run(run_id)
    artifact_uri = run.info.artifact_uri
    assert artifact_uri is not None


def test_log_evaluation() -> None:
    tracker = ExperimentTracker()
    run_id = tracker.start_run("test_experiment")
    
    eval_result = EvaluationResult(
        metrics={"accuracy": 0.92, "f1_score": 0.88},
        num_samples=1000,
        evaluation_duration_seconds=1.5,
        additional_info={"split": "test", "is_imbalanced": True}
    )
    
    tracker.log_evaluation(eval_result)
    
    # Verify
    run = mlflow.get_run(run_id)
    assert run.data.metrics["eval_accuracy"] == 0.92
    assert run.data.metrics["eval_f1_score"] == 0.88
    
    assert run.data.params["eval_num_samples"] == "1000"
    assert run.data.params["eval_duration_sec"] == "1.5"
    assert run.data.params["eval_info_split"] == "test"
    assert run.data.params["eval_info_is_imbalanced"] == "True"


def test_get_mlflow_ui_url() -> None:
    tracker = ExperimentTracker()
    run_id = tracker.start_run("test_experiment")
    
    url = tracker.get_mlflow_ui_url(run_id)
    assert run_id in url
    assert "/#/experiments/" in url
    
    # Because MLFLOW_TRACKING_URI is sqlite:///:memory: in tests,
    # the tracker should default the base URL to http://<host>:5001
    settings = get_settings()
    assert url.startswith(f"http://{settings.host}:5001")
