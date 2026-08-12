import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil

from app.core.experiment_tracker import ExperimentTracker
from app.tasks.base import ModelImplementation


@dataclass
class OperationalMetrics:
    inference_latency_seconds: float
    memory_usage_mb: float
    artifact_size_bytes: int


@dataclass
class PipelineEvaluationResult:
    passed: bool
    failed_metrics: dict[str, float]
    model_metrics: dict[str, float]
    operational_metrics: OperationalMetrics
    additional_info: dict[str, Any] = field(default_factory=dict)


class EvaluationEngine:
    """
    Quality gate that strictly determines if a model passes metric thresholds.
    Also collects operational metrics (memory, latency, size) and logs
    the final outcomes to MLflow.
    """

    def __init__(self, tracker: ExperimentTracker):
        self.tracker = tracker

    def _get_process_memory_mb(self) -> float:
        """Helper to get current process RSS memory in MB."""
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)

    def _get_directory_size(self, directory: str | Path) -> int:
        """Helper to recursively calculate the size of a directory in bytes."""
        path = Path(directory)
        if not path.exists():
            return 0
        if path.is_file():
            return path.stat().st_size
        return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())

    def evaluate(
        self,
        model: ModelImplementation,
        evaluation_data: Any,
        overrides: dict[str, float] | None = None,
    ) -> PipelineEvaluationResult:
        """
        Evaluate the model, enforce thresholds, and measure operational metrics.
        """
        # 1. Operational Tracking: Start
        memory_before_mb = self._get_process_memory_mb()
        start_time = time.perf_counter()

        # 2. Execute raw model evaluation
        raw_result = model.evaluate(evaluation_data)

        # 3. Operational Tracking: Stop
        end_time = time.perf_counter()
        memory_after_mb = self._get_process_memory_mb()
        
        # Calculate deltas (prevent negative memory delta if GC occurred)
        inference_latency = end_time - start_time
        memory_delta = max(0.0, memory_after_mb - memory_before_mb)

        # 4. Artifact lifecycle (save to temp, measure size, upload, cleanup)
        artifact_size = 0
        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = os.path.join(temp_dir, "model.pkl")
            model.save(artifact_path)
            artifact_size = os.path.getsize(artifact_path)
            self.tracker.log_artifact(artifact_path, "models")

        # Combine into OperationalMetrics
        operational_metrics = OperationalMetrics(
            inference_latency_seconds=inference_latency,
            memory_usage_mb=memory_delta,
            artifact_size_bytes=artifact_size,
        )

        # 5. Threshold Checking
        thresholds = model.task.get_default_thresholds()
        if overrides:
            thresholds.update(overrides)

        passed = True
        failed_metrics: dict[str, float] = {}

        for metric_name, minimum_value in thresholds.items():
            actual_value = raw_result.metrics.get(metric_name)
            if actual_value is None:
                passed = False
                failed_metrics[metric_name] = -1.0  # Sentinel for missing metric
            elif actual_value < minimum_value:
                passed = False
                failed_metrics[metric_name] = actual_value

        # 6. Log final results to tracker
        self.tracker.log_evaluation(raw_result)
        
        self.tracker.log_params({
            "pipeline_passed": passed,
            "pipeline_failed_metrics_count": len(failed_metrics),
        })
        
        self.tracker.log_metrics({
            "operational_inference_latency": operational_metrics.inference_latency_seconds,
            "operational_memory_usage_mb": operational_metrics.memory_usage_mb,
            "operational_artifact_size_bytes": operational_metrics.artifact_size_bytes,
        })

        return PipelineEvaluationResult(
            passed=passed,
            failed_metrics=failed_metrics,
            model_metrics=raw_result.metrics,
            operational_metrics=operational_metrics,
            additional_info=raw_result.additional_info,
        )
