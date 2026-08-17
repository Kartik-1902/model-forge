from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

# pyrefly: ignore [missing-import]
from app.core.model_card import ModelStage


class RegisterModelRequest(BaseModel):
    mlflow_run_id: str
    model_name: str
    task_name: str


class RegisterModelResponse(BaseModel):
    model_name: str
    task_name: str
    version: int
    stage: ModelStage
    registered_at: datetime


class ModelVersionResponse(BaseModel):
    id: UUID
    model_name: str
    task_name: str
    version: int
    stage: ModelStage
    mlflow_run_id: str
    registered_at: datetime
    promoted_at: datetime | None = None


class ChangeStageRequest(BaseModel):
    stage: ModelStage

class RollbackRequest(BaseModel):
    version: int | None = None