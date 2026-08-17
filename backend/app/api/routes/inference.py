from typing import Any
from fastapi import APIRouter, Depends, HTTPException, Body
from pydantic import BaseModel, ValidationError

from app.auth.dependencies import verify_api_key
from app.core.inference_engine import InferenceEngine
from app.dependencies import get_inference_engine
from app.tasks.registry import get_registry

router = APIRouter(
    prefix="/predict",
    tags=["inference"],
    dependencies=[Depends(verify_api_key)]
)

class PredictResponse(BaseModel):
    prediction: Any
    confidence: float | None
    model_version: int
    task_name: str
    model_name: str

@router.post("/{task_name}/{model_name}", response_model=PredictResponse)
async def predict(
    task_name: str,
    model_name: str,
    input_data: dict[str, Any] = Body(...),
    engine: InferenceEngine | None = Depends(get_inference_engine)
):
    if not engine:
        raise HTTPException(status_code=503, detail="Inference engine not initialized")
    # 1. Resolve task definition
    registry = get_registry()
    try:
        task_def = registry.get_task(task_name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Task '{task_name}' not found")

    # 2. Dynamic validation
    try:
        validated_input = task_def.input_schema.model_validate(input_data)
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors())

    # 3. Predict (which handles missing models natively)
    try:
        prediction_result, version = engine.predict(task_name, model_name, validated_input)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No production model loaded for {task_name}/{model_name}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    return PredictResponse(
        prediction=prediction_result.prediction,
        confidence=prediction_result.confidence,
        model_version=version,
        task_name=task_name,
        model_name=model_name
    )
