import urllib.parse
from typing import Any

import mlflow

from app.config import get_settings
from app.tasks.base import EvaluationResult


class ExperimentTracker:
    """
    Abstraction layer over MLflow.
    Decouples core platform logic from the MLflow SDK.
    """

    def __init__(self) -> None:
        """Initialize the tracker with settings from config."""
        settings = get_settings()
        
        # Set tracking URI (metadata database)
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    def start_run(self, experiment_name: str, tags: dict[str, str] | None = None) -> str:
        """
        Create/get an experiment and start a run.
        Returns the MLflow run ID.
        """
        mlflow.set_experiment(experiment_name)
        active_run = mlflow.start_run(tags=tags)
        return active_run.info.run_id

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters to the currently active run."""
        mlflow.log_params(params)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log metrics to the currently active run."""
        mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        """Log a local file/directory as an artifact."""
        mlflow.log_artifact(local_path, artifact_path)
        
    def log_evaluation(self, evaluation_result: EvaluationResult) -> None:
        """
        Log the final evaluation metrics and metadata into MLflow.
        """
        # Log evaluation metrics with an 'eval_' prefix for clarity
        eval_metrics = {f"eval_{k}": v for k, v in evaluation_result.metrics.items()}
        self.log_metrics(eval_metrics)
        
        # We can also log num_samples or other info as params
        self.log_params({
            "eval_num_samples": evaluation_result.num_samples,
            "eval_duration_sec": evaluation_result.evaluation_duration_seconds,
        })
        
        if evaluation_result.additional_info:
            for k, v in evaluation_result.additional_info.items():
                # Safely log as string if it's complex, otherwise directly
                if isinstance(v, (int, float, str, bool)):
                    self.log_params({f"eval_info_{k}": v})
                else:
                    self.log_params({f"eval_info_{k}": str(v)})

    def get_mlflow_ui_url(self, run_id: str) -> str:
        """
        Return a direct link to the run in the MLflow UI.
        Example: http://localhost:5001/#/experiments/1/runs/uuid
        """
        # To get the experiment ID, we need to inspect the current run
        run = mlflow.get_run(run_id)
        experiment_id = run.info.experiment_id
        
        settings = get_settings()
        base_url = settings.mlflow_tracking_uri.rstrip("/")
        
        # If the tracking URI is a local path or sqlite, default to the web port
        if not base_url.startswith("http"):
            base_url = f"http://{settings.host}:5001"
            
        return f"{base_url}/#/experiments/{experiment_id}/runs/{run_id}"

    def end_run(self) -> None:
        """End the currently active MLflow run."""
        mlflow.end_run()
