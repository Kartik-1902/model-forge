from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from app.core.evaluation_engine import PipelineEvaluationResult
from app.tasks.base import TrainingResult
from app.workers.training_worker import execute_training_pipeline


@pytest.fixture
def mock_registry() -> MagicMock:
    with patch("app.workers.training_worker.get_registry") as mock:
        registry_instance = MagicMock()
        mock.return_value = registry_instance
        yield registry_instance


@pytest.fixture
def mock_tracker() -> MagicMock:
    with patch("app.workers.training_worker.ExperimentTracker") as mock:
        tracker_instance = MagicMock()
        tracker_instance.start_run.return_value = "test_run_123"
        mock.return_value = tracker_instance
        yield tracker_instance


@pytest.fixture
def mock_engine() -> MagicMock:
    with patch("app.workers.training_worker.EvaluationEngine") as mock:
        engine_instance = MagicMock()
        # Mock successful passing evaluation
        engine_instance.evaluate.return_value = PipelineEvaluationResult(
            passed=True,
            failed_metrics={},
            model_metrics={"accuracy": 0.9},
            operational_metrics=MagicMock(),
        )
        mock.return_value = engine_instance
        yield engine_instance


def test_execute_training_pipeline_success(
    mock_registry: MagicMock,
    mock_tracker: MagicMock,
    mock_engine: MagicMock,
) -> None:
    # Setup mocks
    mock_task_def = MagicMock()
    mock_model_cls = MagicMock()
    mock_model_instance = MagicMock()
    
    mock_registry.get_task.return_value = mock_task_def
    mock_registry.get_model.return_value = mock_model_cls
    mock_model_cls.return_value = mock_model_instance
    
    mock_model_instance.train.return_value = TrainingResult(
        metrics={"accuracy": 0.8},
        artifact_path="",
        training_duration_seconds=1.0,
    )

    # We patch self.update_state to verify transitions
    with patch("app.workers.training_worker.execute_training_pipeline.update_state") as mock_update_state:
        # Call the task function directly
        result = execute_training_pipeline(
            task_name="test_task",
            model_name="test_model",
            training_data_path="/path/to/train.csv",
            evaluation_data_path="/path/to/eval.csv",
            target_column="label",
            hyperparameters={"n_estimators": 10},
        )

        # Assertions
        assert result["passed_evaluation"] is True
        assert result["failed_metrics"] == {}
        assert result["run_id"] == "test_run_123"

        # Verify tracker was used
        mock_tracker.start_run.assert_called_once_with(experiment_name="test_task")
        mock_tracker.log_params.assert_called_with({"n_estimators": 10})

        # Verify state updates
        assert mock_update_state.call_count == 2
        mock_update_state.assert_any_call(state="TRAINING", meta={"run_id": "test_run_123"})
        mock_update_state.assert_any_call(state="EVALUATING", meta={"run_id": "test_run_123"})

        # Verify model methods were called with correct explicit dictionaries
        mock_model_instance.train.assert_called_once_with({
            "data_path": "/path/to/train.csv",
            "target_column": "label",
            "params": {"n_estimators": 10},
        })
        mock_engine.evaluate.assert_called_once_with(
            mock_model_instance,
            {"data_path": "/path/to/eval.csv", "target_column": "label"},
            overrides=None,
        )


def test_execute_training_pipeline_fails_evaluation(
    mock_registry: MagicMock,
    mock_tracker: MagicMock,
    mock_engine: MagicMock,
) -> None:
    # Setup mocks
    mock_registry.get_task.return_value = MagicMock()
    mock_registry.get_model.return_value = MagicMock()
    mock_registry.get_model.return_value.return_value.train.return_value = TrainingResult(
        metrics={"accuracy": 0.5}, artifact_path="", training_duration_seconds=1.0
    )
    
    # Engine fails the model
    mock_engine.evaluate.return_value = PipelineEvaluationResult(
        passed=False,
        failed_metrics={"accuracy": 0.5},
        model_metrics={"accuracy": 0.5},
        operational_metrics=MagicMock(),
    )

    with patch("app.workers.training_worker.execute_training_pipeline.update_state"):
        result = execute_training_pipeline(
            task_name="test_task",
            model_name="test_model",
            training_data_path="t.csv",
            evaluation_data_path="e.csv",
            target_column="label",
        )

    # The task should succeed, but the business payload indicates failure
    assert result["passed_evaluation"] is False
    assert result["failed_metrics"] == {"accuracy": 0.5}


def test_execute_training_pipeline_code_crash(
    mock_registry: MagicMock,
    mock_tracker: MagicMock,
) -> None:
    # Model throws an exception during training
    mock_model_instance = MagicMock()
    mock_registry.get_model.return_value.return_value = mock_model_instance
    mock_model_instance.train.side_effect = ValueError("Dataset not found")

    with patch("app.workers.training_worker.execute_training_pipeline.update_state"):
        with pytest.raises(ValueError, match="Dataset not found"):
            execute_training_pipeline(
                task_name="test",
                model_name="test",
                training_data_path="bad.csv",
                evaluation_data_path="bad.csv",
                target_column="label",
            )
    
    # Verify tracker logged the failure
    mock_tracker.log_params.assert_any_call({"pipeline_status": "CRASHED", "error": "Dataset not found"})
