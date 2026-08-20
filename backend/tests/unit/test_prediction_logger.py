import pytest
from sqlalchemy import select

from app.core.prediction_logger import compute_input_hash, record_prediction_log
from app.db.models import PredictionLog


def test_deterministic_input_hash():
    # Semantically identical payloads with different key orders
    payload_a = {"features": {"b": 2, "a": 1}, "meta": {"id": 10}}
    payload_b = {"meta": {"id": 10}, "features": {"a": 1, "b": 2}}

    hash_a = compute_input_hash(payload_a)
    hash_b = compute_input_hash(payload_b)

    assert hash_a == hash_b
    assert len(hash_a) == 64

    # Different payload produces different hash
    payload_c = {"features": {"b": 3, "a": 1}, "meta": {"id": 10}}
    assert compute_input_hash(payload_c) != hash_a


@pytest.mark.asyncio
async def test_record_prediction_log(db_session):
    # Test recording into database using custom session factory
    from sqlalchemy.ext.asyncio import async_sessionmaker
    from tests.conftest import test_engine

    custom_session_maker = async_sessionmaker(test_engine, expire_on_commit=False)

    await record_prediction_log(
        task_name="test_task",
        model_name="test_model",
        model_version=1,
        input_hash="fake_hash_123",
        input_data={"feature_0": 1.0},
        prediction="class_a",
        confidence=0.95,
        latency_ms=12.4,
        api_key_name="test_key",
        session_factory=custom_session_maker,
    )

    stmt = select(PredictionLog).where(PredictionLog.input_hash == "fake_hash_123")
    result = await db_session.execute(stmt)
    entry = result.scalar_one_or_none()

    assert entry is not None
    assert entry.task_name == "test_task"
    assert entry.model_name == "test_model"
    assert entry.model_version == 1
    assert entry.prediction == "class_a"
    assert entry.confidence == 0.95
    assert entry.latency_ms == 12.4
    assert entry.api_key_name == "test_key"


@pytest.mark.asyncio
async def test_record_prediction_log_optional_confidence(db_session):
    from sqlalchemy.ext.asyncio import async_sessionmaker
    from tests.conftest import test_engine

    custom_session_maker = async_sessionmaker(test_engine, expire_on_commit=False)

    await record_prediction_log(
        task_name="test_task",
        model_name="test_model",
        model_version=2,
        input_hash="fake_hash_no_conf",
        input_data={"feature_0": 2.0},
        prediction=42,
        confidence=None,
        latency_ms=5.0,
        api_key_name="test_key",
        session_factory=custom_session_maker,
    )

    stmt = select(PredictionLog).where(PredictionLog.input_hash == "fake_hash_no_conf")
    result = await db_session.execute(stmt)
    entry = result.scalar_one_or_none()

    assert entry is not None
    assert entry.confidence is None
