import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app.core.evaluation_engine import EvaluationEngine, OperationalMetrics
from app.core.experiment_tracker import ExperimentTracker
from app.tasks.base import EvaluationResult, ModelImplementation, TaskDefinition


class MockTask(TaskDefinition):
    @property
    def task_name(self) -> str:
        return "mock_task"

    @property
    def input_schema(self) -> type:
        return MagicMock()

    @property
    def output_schema(self) -> type:
        return MagicMock()

    @property
    def evaluation_metrics(self) -> list[str]:
        return ["accuracy", "f1"]

    def get_default_thresholds(self) -> dict[str, float]:
        return {"accuracy": 0.8, "f1": 0.75}


class MockModel(ModelImplementation):
    def __init__(self, task: TaskDefinition, mock_metrics: dict[str, float]):
        super().__init__(task)
        self.mock_metrics = mock_metrics

    @property
    def model_name(self) -> str:
        return "mock_model"

    @property
    def framework(self) -> str:
        return "mock_framework"

    def train(self, train_data: Any) -> Any:
        pass

    def predict(self, input_data: Any) -> Any:
        pass

    def evaluate(self, evaluation_data: Any) -> EvaluationResult:
        return EvaluationResult(
            metrics=self.mock_metrics,
            num_samples=100,
            evaluation_duration_seconds=0.1,
            additional_info={"mock": True}
        )

    def save(self, path: str) -> None:
        # Create a dummy file to simulate artifact size
        with open(Path(path), "wb") as f:
            f.write(b"0" * 1024)  # 1 KB

    @classmethod
    def load(cls, path: str, task: "TaskDefinition") -> "ModelImplementation":
        pass


@pytest.fixture
def mock_tracker() -> MagicMock:
    return MagicMock(spec=ExperimentTracker)


@pytest.fixture
def task() -> MockTask:
    return MockTask()


def test_engine_passes_model(mock_tracker: MagicMock, task: MockTask) -> None:
    # Model metrics comfortably exceed thresholds (0.8 and 0.75)
    model = MockModel(task, {"accuracy": 0.9, "f1": 0.85})
    engine = EvaluationEngine(tracker=mock_tracker)

    result = engine.evaluate(model, evaluation_data=None)

    assert result.passed is True
    assert len(result.failed_metrics) == 0
    assert result.model_metrics["accuracy"] == 0.9
    
    # Verify tracker logging
    mock_tracker.log_evaluation.assert_called_once()
    mock_tracker.log_artifact.assert_called_once()
    mock_tracker.log_params.assert_called_with({
        "pipeline_passed": True,
        "pipeline_failed_metrics_count": 0,
    })


def test_engine_fails_model(mock_tracker: MagicMock, task: MockTask) -> None:
    # Model fails on accuracy (0.75 < 0.80) but passes f1
    model = MockModel(task, {"accuracy": 0.75, "f1": 0.80})
    engine = EvaluationEngine(tracker=mock_tracker)

    result = engine.evaluate(model, evaluation_data=None)

    assert result.passed is False
    assert "accuracy" in result.failed_metrics
    assert result.failed_metrics["accuracy"] == 0.75
    assert "f1" not in result.failed_metrics


def test_engine_fails_missing_metric(mock_tracker: MagicMock, task: MockTask) -> None:
    # Model forgets to return f1
    model = MockModel(task, {"accuracy": 0.9})
    engine = EvaluationEngine(tracker=mock_tracker)

    result = engine.evaluate(model, evaluation_data=None)

    assert result.passed is False
    assert "f1" in result.failed_metrics
    assert result.failed_metrics["f1"] == -1.0


def test_engine_threshold_overrides(mock_tracker: MagicMock, task: MockTask) -> None:
    # Ordinarily this would pass, but we override accuracy threshold to 0.95
    model = MockModel(task, {"accuracy": 0.9, "f1": 0.85})
    engine = EvaluationEngine(tracker=mock_tracker)

    result = engine.evaluate(model, evaluation_data=None, overrides={"accuracy": 0.95})

    assert result.passed is False
    assert "accuracy" in result.failed_metrics


def test_engine_operational_metrics(mock_tracker: MagicMock, task: MockTask) -> None:
    model = MockModel(task, {"accuracy": 0.9, "f1": 0.85})
    engine = EvaluationEngine(tracker=mock_tracker)

    # We patch time.perf_counter to ensure latency is strictly > 0
    # and we don't need to patch psutil as it naturally measures RSS which is >= 0
    with patch("time.perf_counter", side_effect=[0.0, 1.5]):
        result = engine.evaluate(model, evaluation_data=None)

    assert result.operational_metrics.inference_latency_seconds == 1.5
    assert result.operational_metrics.artifact_size_bytes == 1024  # 1 KB from save()
    assert result.operational_metrics.memory_usage_mb >= 0.0

    # Ensure memory metric was passed to MLflow
    # Note log_metrics is called for operational metrics
    called_metrics = mock_tracker.log_metrics.call_args[0][0]
    assert "operational_inference_latency" in called_metrics
    assert "operational_artifact_size_bytes" in called_metrics
