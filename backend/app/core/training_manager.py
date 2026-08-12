import logging

from celery.result import AsyncResult
from fastapi import HTTPException
from kombu.exceptions import OperationalError
import redis.exceptions

from app.api.schemas.training import TrainingJobStatus, TrainingRequest
from app.tasks.registry import get_registry
from app.workers.celery_app import celery_app
from app.workers.training_worker import execute_training_pipeline

logger = logging.getLogger(__name__)


class TrainingManager:
    """
    Central orchestration layer for managing model training jobs.
    This is the ONLY component authorized to submit tasks to the Celery worker.
    """

    def submit_job(self, request: TrainingRequest) -> str:
        """
        Validates the request against the registry and submits it to Celery.
        Returns the Celery Task ID.
        """
        registry = get_registry()

        # Validate that the task and model actually exist before queuing
        try:
            registry.get_model(request.task_name, request.model_name)
        except KeyError as e:
            # Re-raise as ValueError so the API route can return a 400 Bad Request
            raise ValueError(str(e))

        # Resolution Layer: In the MVP, dataset_id is directly a path string.
        # Once the Dataset Registry is built, this will look up the S3 URI from the DB.
        training_data_path = request.dataset_id
        evaluation_data_path = request.dataset_id

        # Dispatch to Celery
        # We explicitly NEVER use `.delay()` elsewhere.
        try:
            task = execute_training_pipeline.delay(
                task_name=request.task_name,
                model_name=request.model_name,
                training_data_path=training_data_path,
                evaluation_data_path=evaluation_data_path,
                target_column=request.target_column,
                hyperparameters=request.hyperparameters,
            )
        except (OperationalError, RuntimeError, ConnectionError, redis.exceptions.ConnectionError) as e:
            logger.error(f"Failed to connect to Celery broker or backend: {e}")
            raise HTTPException(status_code=503, detail="Background job broker is currently unavailable.")

        logger.info(f"Submitted training job {task.id} for {request.task_name}/{request.model_name}")
        return task.id

    def get_job_status(self, job_id: str) -> TrainingJobStatus:
        """
        Retrieves the granular status of the Celery job.
        """
        result = AsyncResult(job_id, app=celery_app)

        state = result.state
        output_payload = None

        if state == "SUCCESS":
            output_payload = result.result
        elif state == "FAILURE":
            # If the task crashed, result.result is the exception instance
            output_payload = {"error": str(result.result)}

        return TrainingJobStatus(
            job_id=job_id,
            state=state,
            result=output_payload,
        )

    def cancel_job(self, job_id: str) -> None:
        """
        Issues a revoke signal to Celery to stop compute.
        Does NOT delete the MLflow tracking run.
        """
        logger.info(f"Revoking training job {job_id}")
        celery_app.control.revoke(job_id, terminate=True, signal="SIGTERM")
