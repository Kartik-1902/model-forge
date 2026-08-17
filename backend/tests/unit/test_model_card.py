import pytest
from unittest.mock import patch, MagicMock
from datetime import datetime

from app.core.model_card import generate_model_card, ModelCard, ModelStage
from pydantic import BaseModel

class DummyInput(BaseModel):
    feature1: float

class DummyOutput(BaseModel):
    prediction: float

class DummyTaskDef:
    input_schema = DummyInput
    output_schema = DummyOutput
    
    def get_default_thresholds(self):
        return {"eval_accuracy": 0.8}

def test_generate_model_card():
    # Mock MLflow run
    mock_run = MagicMock()
    mock_run.data.metrics = {
        "eval_accuracy": 0.85,
        "operational_inference_latency": 0.05,
        "operational_artifact_size_bytes": 1024.0,
        "operational_memory_usage_mb": 256.0
    }
    mock_run.data.params = {
        "pipeline_passed": "True",
        "n_estimators": "100"
    }
    mock_run.info.start_time = 1600000000000
    mock_run.info.end_time = 1600000005000 # 5 seconds later
    
    with patch("app.core.model_card.mlflow.get_run") as mock_get_run:
        mock_get_run.return_value = mock_run
        
        card = generate_model_card(
            run_id="test_run_123",
            model_name="rf_model",
            task_name="tabular_task",
            version=1,
            framework="sklearn",
            registered_by="admin",
            task_def=DummyTaskDef()
        )
        
        # Verify ModelCard properties
        assert card.model_name == "rf_model"
        assert card.task_name == "tabular_task"
        assert card.version == 1
        assert card.framework == "sklearn"
        
        assert card.metrics["eval_accuracy"] == 0.85
        assert card.evaluation_thresholds == {"eval_accuracy": 0.8}
        assert card.passed_evaluation is True
        
        assert card.inference_latency_seconds == 0.05
        assert card.artifact_size_bytes == 1024
        assert card.memory_usage_mb == 256.0
        
        assert card.hyperparameters["n_estimators"] == "100"
        assert card.training_duration_seconds == 5.0
        assert card.mlflow_run_id == "test_run_123"
        
        assert "properties" in card.input_schema
        assert "feature1" in card.input_schema["properties"]
        
        assert card.registered_by == "admin"
        assert isinstance(card.registered_at, datetime)

def test_generate_model_card_failed_pipeline():
    mock_run = MagicMock()
    mock_run.data.metrics = {
        "eval_accuracy": 0.75,
        "operational_inference_latency": 0.05,
        "operational_artifact_size_bytes": 1024.0,
        "operational_memory_usage_mb": 256.0
    }
    mock_run.data.params = {
        "pipeline_passed": "False",
    }
    mock_run.info.start_time = 1600000000000
    mock_run.info.end_time = 1600000005000
    
    with patch("app.core.model_card.mlflow.get_run") as mock_get_run:
        mock_get_run.return_value = mock_run
        
        card = generate_model_card(
            run_id="test_run_123",
            model_name="rf_model",
            task_name="tabular_task",
            version=1,
            framework="sklearn",
            registered_by="admin",
            task_def=DummyTaskDef()
        )
        
        assert card.passed_evaluation is False
