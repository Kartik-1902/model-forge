import time
from typing import Any, Optional

from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException, Query
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas.inference import PredictResponse, PredictionLogResponse
from app.auth.dependencies import verify_api_key
from app.core.inference_engine import InferenceEngine
from app.core.prediction_logger import compute_input_hash, record_prediction_log
from app.db.models import PredictionLog
from app.dependencies import get_db_session, get_inference_engine
from app.tasks.registry import get_registry

router = APIRouter(
    prefix="/predict",
    tags=["inference"],
    dependencies=[Depends(verify_api_key)],
)


@router.post("/{task_name}/{model_name}", response_model=PredictResponse)
async def predict(
    task_name: str,
    model_name: str,
    background_tasks: BackgroundTasks,
    input_data: dict[str, Any] = Body(...),
    engine: InferenceEngine | None = Depends(get_inference_engine),
    api_key_name: str = Depends(verify_api_key),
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

    # 3. Deterministic input hash and latency measurement
    input_hash = compute_input_hash(input_data)
    start_time = time.perf_counter()

    # 4. Predict (which handles missing models natively)
    try:
        prediction_result, version = engine.predict(task_name, model_name, validated_input)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No production model loaded for {task_name}/{model_name}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    # 5. Background non-blocking persistence (independent session)
    background_tasks.add_task(
        record_prediction_log,
        task_name=task_name,
        model_name=model_name,
        model_version=version,
        input_hash=input_hash,
        input_data=input_data,
        prediction=prediction_result.prediction,
        confidence=prediction_result.confidence,
        latency_ms=latency_ms,
        api_key_name=api_key_name,
    )

    return PredictResponse(
        prediction=prediction_result.prediction,
        confidence=prediction_result.confidence,
        model_version=version,
        task_name=task_name,
        model_name=model_name,
    )


@router.get("/logs", response_model=list[PredictionLogResponse])
async def list_prediction_logs(
    task_name: Optional[str] = None,
    model_name: Optional[str] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=100),
    db: AsyncSession = Depends(get_db_session),
):
    query = select(PredictionLog)
    if task_name:
        query = query.where(PredictionLog.task_name == task_name)
    if model_name:
        query = query.where(PredictionLog.model_name == model_name)

    query = query.order_by(PredictionLog.created_at.desc()).offset(skip).limit(limit)
    result = await db.execute(query)
    return list(result.scalars().all())
