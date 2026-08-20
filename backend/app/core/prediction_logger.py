import hashlib
import json
import logging
from typing import Any

from app.db.database import async_session_maker
from app.db.models import PredictionLog

logger = logging.getLogger(__name__)


def compute_input_hash(input_data: Any) -> str:
    """Deterministic JSON canonicalization -> SHA-256 hash.

    Semantically identical payloads with different key orders produce identical hashes.
    """
    canonical_json = json.dumps(
        input_data, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


async def record_prediction_log(
    task_name: str,
    model_name: str,
    model_version: int,
    input_hash: str,
    input_data: dict[str, Any],
    prediction: Any,
    confidence: float | None,
    latency_ms: float,
    api_key_name: str,
    session_factory=None,
) -> None:
    """Persist prediction log record in an independent background database session."""
    factory = session_factory or async_session_maker
    try:
        async with factory() as session:
            entry = PredictionLog(
                task_name=task_name,
                model_name=model_name,
                model_version=model_version,
                input_hash=input_hash,
                input_data=input_data,
                prediction=prediction,
                confidence=confidence,
                latency_ms=latency_ms,
                api_key_name=api_key_name,
            )
            session.add(entry)
            await session.commit()
    except Exception as e:
        logger.error("Failed to record prediction log in background task: %s", e, exc_info=True)
