from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from app.auth.dependencies import verify_api_key
from app.api.schemas.training import TrainingJobStatus, TrainingRequest
from app.core.training_manager import TrainingManager

router = APIRouter(
    prefix="/train",
    tags=["training"],
    dependencies=[Depends(verify_api_key)]
)

# A simple dependency injection for TrainingManager to make tests easier
def get_training_manager() -> TrainingManager:
    return TrainingManager()


class SubmitJobResponse(BaseModel):
    job_id: str


@router.post(
    "",
    response_model=SubmitJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Submit a background training job",
)
def submit_training_job(
    request: TrainingRequest,
    manager: TrainingManager = Depends(get_training_manager)
) -> SubmitJobResponse:
    """
    Validates the task and model, then pushes a training job to the Celery background worker.
    Returns the Job ID immediately.
    """
    try:
        job_id = manager.submit_job(request)
        return SubmitJobResponse(job_id=job_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except ConnectionError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))


@router.get(
    "/{job_id}",
    response_model=TrainingJobStatus,
    summary="Get granular status of a training job",
)
def get_training_job_status(
    job_id: str,
    manager: TrainingManager = Depends(get_training_manager)
) -> TrainingJobStatus:
    """
    Poll the current state (PENDING, TRAINING, EVALUATING, SUCCESS, FAILURE) of a submitted job.
    """
    return manager.get_job_status(job_id)


@router.delete(
    "/{job_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Cancel a running training job",
)
def cancel_training_job(
    job_id: str,
    manager: TrainingManager = Depends(get_training_manager)
) -> None:
    """
    Sends a revoke signal to Celery to stop compute. 
    Does not delete the partial tracking run.
    """
    manager.cancel_job(job_id)
