from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas.models import (
    ChangeStageRequest,
    ModelVersionResponse,
    RegisterModelRequest,
    RegisterModelResponse,
    RollbackRequest,
)
from app.auth.dependencies import verify_api_key
from app.core.inference_engine import InferenceEngine
from app.core.model_card import ModelStage
from app.core.model_registry import ModelRegistry
from app.dependencies import get_db_session, get_inference_engine

import logging
logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/models",
    tags=["models"],
    dependencies=[Depends(verify_api_key)],
)


def get_model_registry(db: AsyncSession = Depends(get_db_session)) -> ModelRegistry:
    return ModelRegistry(db)


def handle_registry_error(e: ValueError) -> None:
    """Centralized mapping of ModelRegistry exceptions to HTTP statuses."""
    err_msg = str(e)
    if "concurrently" in err_msg:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=err_msg)
    if "not found" in err_msg.lower():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=err_msg)
    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err_msg)


@router.post(
    "",
    response_model=RegisterModelResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new model version",
)
async def register_model(
    request: RegisterModelRequest,
    api_key_name: str = Depends(verify_api_key),
    registry: ModelRegistry = Depends(get_model_registry),
):
    try:
        registered_model = await registry.register_model(
            run_id=request.mlflow_run_id,
            model_name=request.model_name,
            task_name=request.task_name,
            registered_by=api_key_name,
        )
        return registered_model
    except ValueError as e:
        handle_registry_error(e)


@router.get(
    "",
    response_model=List[ModelVersionResponse],
    summary="List all registered models",
)
async def list_models(
    task_name: Optional[str] = None,
    stage: Optional[ModelStage] = None,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=100),
    registry: ModelRegistry = Depends(get_model_registry),
):
    models = await registry.list_models(
        task_name=task_name, stage=stage, skip=skip, limit=limit
    )
    return models


@router.get(
    "/{task_name}/{model_name}/versions",
    response_model=List[ModelVersionResponse],
    summary="List all versions for a specific task and model",
)
async def list_versions(
    task_name: str,
    model_name: str,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=100),
    registry: ModelRegistry = Depends(get_model_registry),
):
    versions = await registry.list_versions(
        task_name=task_name, model_name=model_name, skip=skip, limit=limit
    )
    return versions


@router.get(
    "/{task_name}/{model_name}/versions/{version}/card",
    summary="Get the model card JSON for a specific version",
)
async def get_model_card(
    task_name: str,
    model_name: str,
    version: int,
    registry: ModelRegistry = Depends(get_model_registry),
):
    try:
        card = await registry.get_model_card(
            task_name=task_name, model_name=model_name, version=version
        )
        return card
    except ValueError as e:
        handle_registry_error(e)


@router.put(
    "/{task_name}/{model_name}/versions/{version}/stage",
    response_model=ModelVersionResponse,
    summary="Change the lifecycle stage of a model version",
)
async def change_stage(
    task_name: str,
    model_name: str,
    version: int,
    request: ChangeStageRequest,
    registry: ModelRegistry = Depends(get_model_registry),
    engine: Optional[InferenceEngine] = Depends(get_inference_engine),
):
    try:
        model = await registry.promote_model(
            task_name=task_name,
            model_name=model_name,
            version=version,
            target_stage=request.stage,
        )
        
        # Trigger hot reload based on stage change if engine is initialized
        if engine:
            if request.stage == ModelStage.PRODUCTION:
                try:
                    engine.reload_model(model)
                except Exception as e:
                    logger.error(f"DB Promotion succeeded but hot-reload failed: {e}")
            elif request.stage == ModelStage.ARCHIVED:
                prod_model = await registry.get_production_model(task_name, model_name)
                if not prod_model:
                    engine.unload_model(task_name, model_name)
                
        return model
    except ValueError as e:
        handle_registry_error(e)


@router.post(
    "/{task_name}/{model_name}/rollback",
    response_model=ModelVersionResponse,
    summary="Rollback a task/model line to a previous stable Production version",
)
async def rollback_model(
    task_name: str,
    model_name: str,
    request: Optional[RollbackRequest] = None,
    registry: ModelRegistry = Depends(get_model_registry),
    engine: Optional[InferenceEngine] = Depends(get_inference_engine),
):
    try:
        if request and request.version is not None:
            model = await registry.rollback_to_version(
                task_name=task_name,
                model_name=model_name,
                target_version=request.version,
            )
        else:
            model = await registry.rollback_to_previous(
                task_name=task_name, model_name=model_name
            )
            
        # Trigger hot reload if engine is initialized
        if engine:
            try:
                engine.reload_model(model)
            except Exception as e:
                logger.error(f"DB Rollback succeeded but hot-reload failed: {e}")

        return model
    except ValueError as e:
        handle_registry_error(e)
