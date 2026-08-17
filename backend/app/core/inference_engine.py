import logging
import threading
from dataclasses import dataclass
from typing import Any
import os

import mlflow
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.db.models import RegisteredModel
from app.core.model_card import ModelStage
from app.tasks.registry import get_registry

logger = logging.getLogger(__name__)

@dataclass
class LoadedModel:
    model: Any  # ModelImplementation
    version: int

class InferenceEngine:
    def __init__(self):
        self._models: dict[tuple[str, str], LoadedModel] = {}
        self._lock = threading.RLock()
        self._cache_dir = "model_cache"
        os.makedirs(self._cache_dir, exist_ok=True)

    async def load_production_models(self, session: AsyncSession) -> None:
        """Called at startup to load all production models."""
        query = select(RegisteredModel).where(RegisteredModel.stage == ModelStage.PRODUCTION)
        result = await session.execute(query)
        prod_models = result.scalars().all()
        
        for record in prod_models:
            try:
                self._load_model(record)
            except Exception as e:
                logger.error(f"Failed to load production model {record.task_name}/{record.model_name} v{record.version} during startup: {e}")

    def _load_model(self, record: RegisteredModel) -> None:
        """Download artifact, deserialize model, and atomically swap into the dictionary."""
        task_name = record.task_name
        model_name = record.model_name
        run_id = record.mlflow_run_id

        # 1. Prepare cache directory for this model
        model_cache_path = os.path.join(self._cache_dir, task_name, model_name, str(record.version))
        os.makedirs(model_cache_path, exist_ok=True)
        
        # 2. Download artifact from MLflow (I/O, no lock)
        artifact_path = "models/model.pkl" 
        try:
            local_artifact_path = mlflow.artifacts.download_artifacts(
                run_id=run_id,
                artifact_path=artifact_path,
                dst_path=model_cache_path
            )
        except Exception as e:
            raise RuntimeError(f"Failed to download MLflow artifact for run {run_id}: {e}")

        # 3. Resolve classes from registry
        registry = get_registry()
        try:
            task_def = registry.get_task(task_name)
            model_cls = registry.get_model(task_name, model_name)
        except KeyError as e:
            raise ValueError(f"Task or model not found in registry: {e}")

        # 4. Deserialize/load the model (I/O & Compute, no lock)
        try:
            loaded_instance = model_cls.load(local_artifact_path, task_def)
        except Exception as e:
            raise RuntimeError(f"Failed to deserialize model: {e}")

        # 5. Atomically update the dictionary (Acquire Lock)
        loaded = LoadedModel(model=loaded_instance, version=record.version)
        with self._lock:
            self._models[(task_name, model_name)] = loaded
            
        logger.info(f"Successfully loaded {task_name}/{model_name} version {record.version} into InferenceEngine")

    def predict(self, task_name: str, model_name: str, validated_input: Any) -> tuple[Any, int]:
        """Perform lock-free prediction by acquiring a local reference."""
        # 1. Acquire lock briefly to grab reference
        with self._lock:
            loaded_model = self._models.get((task_name, model_name))
            if not loaded_model:
                raise KeyError(f"No production model loaded for {task_name}/{model_name}")
        
        # Lock is now released!
        # 2. Execute prediction (lock-free)
        prediction_result = loaded_model.model.predict(validated_input)
        
        return prediction_result, loaded_model.version

    def reload_model(self, record: RegisteredModel) -> None:
        """Safely attempt to hot-reload a newly promoted model."""
        try:
            self._load_model(record)
        except Exception as e:
            logger.error(f"Hot-reload failed for {record.task_name}/{record.model_name} v{record.version}. Old version remains serving. Error: {e}")
            raise

    def unload_model(self, task_name: str, model_name: str) -> None:
        """Remove a model from memory."""
        with self._lock:
            self._models.pop((task_name, model_name), None)
            
    def list_loaded_models(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._models.keys())
