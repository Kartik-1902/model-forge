from typing import Any

from pydantic import BaseModel, Field


class TrainingRequest(BaseModel):
    """
    Payload required to submit a new model training job.
    """
    task_name: str = Field(..., description="The name of the registered task (e.g., 'tabular_classification')")
    model_name: str = Field(..., description="The name of the registered model (e.g., 'random_forest')")
    dataset_id: str = Field(..., description="The unique identifier (or path) for the dataset to train and evaluate on.")
    target_column: str = Field(..., description="The column in the dataset to predict.")
    hyperparameters: dict[str, Any] | None = Field(default=None, description="Optional model-specific hyperparameters.")


class TrainingJobStatus(BaseModel):
    """
    The current state and results of a submitted training job.
    """
    job_id: str = Field(..., description="The unique ID of the Celery task.")
    state: str = Field(..., description="The current granular state (e.g., PENDING, TRAINING, EVALUATING, SUCCESS, FAILURE).")
    result: dict[str, Any] | None = Field(default=None, description="The final business outcome of the job if SUCCESS.")
