import logging
import traceback
from typing import Any

from celery import Task

from app.core.evaluation_engine import EvaluationEngine
from app.core.experiment_tracker import ExperimentTracker
from app.tasks.registry import get_registry
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="execute_training_pipeline")
def execute_training_pipeline(
    self: Task,
    task_name: str,
    model_name: str,
    training_data_path: str,
    evaluation_data_path: str,
    target_column: str,
    hyperparameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Executes the full training and evaluation lifecycle for a model.
    """
    registry = get_registry()
    hyperparameters = hyperparameters or {}

    try:
        # 1. Resolve Task and Model classes
        task_def = registry.get_task(task_name)
        model_cls = registry.get_model(task_name, model_name)
        
        # Instantiate Model
        model = model_cls(task_def)
    except Exception as e:
        logger.error(f"Failed to resolve task or model from registry: {e}")
        # Transition to FAILURE
        raise

    # 2. Instantiate Tracking & Evaluation Engine
    tracker = ExperimentTracker()
    engine = EvaluationEngine(tracker)

    # Note: MLflow limits experiment names, we use the task_name
    run_id = tracker.start_run(experiment_name=task_name)
    tracker.log_params(hyperparameters)

    try:
        # 3. Training Phase
        self.update_state(state="TRAINING", meta={"run_id": run_id})
        
        # Construct the payload required by the model (MVP logic)
        train_payload = {
            "data_path": training_data_path,
            "target_column": target_column,
            "params": hyperparameters,
        }
        
        training_result = model.train(train_payload)
        # We optionally could log training_result.metrics here, but the 
        # EvaluationEngine logs the final eval metrics. For completeness,
        # we can log training metrics with a prefix.
        tracker.log_metrics({f"train_{k}": v for k, v in training_result.metrics.items()})

        # 4. Evaluation Phase
        self.update_state(state="EVALUATING", meta={"run_id": run_id})
        
        eval_payload = {
            "data_path": evaluation_data_path,
            "target_column": target_column,
        }
        
        pipeline_result = engine.evaluate(model, eval_payload, overrides=None)

        # 5. Success Return Payload
        return {
            "passed_evaluation": pipeline_result.passed,
            "failed_metrics": pipeline_result.failed_metrics,
            "run_id": run_id,
        }

    except Exception as e:
        logger.error(f"Training pipeline crashed: {e}\n{traceback.format_exc()}")
        # Tag the run as failed in MLflow
        tracker.log_params({"pipeline_status": "CRASHED", "error": str(e)})
        
        # Transition to FAILURE state natively in Celery by re-raising
        raise
    finally:
        # Guarantee the MLflow run is closed regardless of success or failure.
        # Critical for --pool=solo where all tasks share the same process.
        tracker.end_run()
