from datetime import datetime
from typing import Any
import uuid
from pydantic import BaseModel, ConfigDict


class PredictResponse(BaseModel):
    prediction: Any
    confidence: float | None
    model_version: int
    task_name: str
    model_name: str


class PredictionLogResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    task_name: str
    model_name: str
    model_version: int
    input_hash: str
    input_data: dict[str, Any]
    prediction: Any
    confidence: float | None
    latency_ms: float
    created_at: datetime
    api_key_name: str
