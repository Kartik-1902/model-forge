import mlflow
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# pyrefly: ignore [missing-import]
from app.tasks.base import TaskDefinition


class ModelStage(str, Enum):
    STAGING = "Staging"
    PRODUCTION = "Production"
    ARCHIVED = "Archived"


class ModelCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Identity
    model_name: str
    task_name: str
    version: int = Field(ge=1)
    framework: str

    # Performance
    metrics: dict[str, float]
    evaluation_thresholds: dict[str, float]
    passed_evaluation: bool

    # Operational
    inference_latency_seconds: float = Field(ge=0.0)
    artifact_size_bytes: int = Field(ge=0)
    memory_usage_mb: float = Field(ge=0.0)

    # Training
    hyperparameters: dict[str, Any]
    training_duration_seconds: float = Field(ge=0.0)
    mlflow_run_id: str

    # Schema
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]

    # Provenance
    registered_at: datetime
    registered_by: str

def generate_model_card(
    run_id: str,
    model_name: str,
    task_name: str,
    version: int,
    framework: str,
    registered_by: str,
    task_def: TaskDefinition,
) -> ModelCard:
    """Generates an immutable ModelCard snapshot from a completed MLflow run."""
    
    # 1. Fetch live data from MLflow
    run = mlflow.get_run(run_id)
    metrics = run.data.metrics
    params = run.data.params
    
    # 2. Calculate training duration
    start_time = run.info.start_time
    end_time = run.info.end_time
    # MLflow timestamps are in milliseconds
    duration_seconds = (end_time - start_time) / 1000.0 if start_time and end_time else 0.0
    
    # 3. Construct the hardened card (relying on guaranteed metrics)
    return ModelCard(
        model_name=model_name,
        task_name=task_name,
        version=version,
        framework=framework,
        
        metrics=metrics,
        evaluation_thresholds=task_def.get_default_thresholds(),
        passed_evaluation=params.get("pipeline_passed") == "True",
        
        inference_latency_seconds=metrics["operational_inference_latency"],
        artifact_size_bytes=int(metrics["operational_artifact_size_bytes"]),
        memory_usage_mb=metrics["operational_memory_usage_mb"],
        
        hyperparameters=params,
        training_duration_seconds=duration_seconds,
        mlflow_run_id=run_id,
        
        input_schema=task_def.input_schema.model_json_schema(),
        output_schema=task_def.output_schema.model_json_schema(),
        
        registered_at=datetime.now(timezone.utc),
        registered_by=registered_by
    )
