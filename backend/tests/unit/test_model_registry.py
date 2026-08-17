import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from sqlalchemy.exc import IntegrityError, DBAPIError

from app.core.model_registry import ModelRegistry
from app.db.models import RegisteredModel
from app.core.model_card import ModelStage

@pytest.fixture
def mock_session():
    session = AsyncMock()
    # By default, result.scalar_one_or_none() returns None
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    session.execute.return_value = mock_result
    return session

@pytest.fixture
def registry(mock_session):
    return ModelRegistry(session=mock_session)

@pytest.fixture
def mock_mlflow():
    with patch("app.core.model_registry.mlflow.get_run") as mock_get_run:
        run = MagicMock()
        run.data.params = {"pipeline_passed": "True"}
        mock_get_run.return_value = run
        yield mock_get_run

@pytest.fixture
def mock_task_registry():
    with patch("app.core.model_registry.get_registry") as mock_get_registry:
        task_registry = MagicMock()
        task_def = MagicMock()
        model_cls = MagicMock()
        model_instance = MagicMock()
        model_instance.framework = "scikit-learn"
        model_cls.return_value = model_instance
        
        task_registry.get_task.return_value = task_def
        task_registry.get_model.return_value = model_cls
        
        mock_get_registry.return_value = task_registry
        yield mock_get_registry

@pytest.fixture
def mock_generate_model_card():
    with patch("app.core.model_registry.generate_model_card") as mock_gen:
        card = MagicMock()
        card.model_dump.return_value = {"fake": "card_data"}
        mock_gen.return_value = card
        yield mock_gen

@pytest.mark.asyncio
async def test_first_registration_gets_version_1(registry, mock_session, mock_mlflow, mock_task_registry, mock_generate_model_card):
    # session.execute returns None for max version
    model = await registry.register_model("run_1", "rf_model", "tabular_task", "test_user")
    
    assert model.version == 1
    assert model.model_name == "rf_model"
    mock_session.add.assert_called_once()
    mock_session.commit.assert_awaited_once()

@pytest.mark.asyncio
async def test_subsequent_registration_gets_next_version(registry, mock_session, mock_mlflow, mock_task_registry, mock_generate_model_card):
    # Mock that current max version is 5
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = 5
    mock_session.execute.return_value = mock_result
    
    model = await registry.register_model("run_1", "rf_model", "tabular_task", "test_user")
    
    assert model.version == 6
    mock_generate_model_card.assert_called_once()
    assert mock_generate_model_card.call_args[1]["version"] == 6

@pytest.mark.asyncio
async def test_failed_evaluation_cannot_be_registered(registry, mock_mlflow):
    # Set pipeline_passed to False
    mock_mlflow.return_value.data.params = {"pipeline_passed": "False"}
    
    with pytest.raises(ValueError, match="Model did not pass evaluation"):
        await registry.register_model("run_1", "rf_model", "tabular_task", "test_user")
        
    # Also test completely missing parameter
    mock_mlflow.return_value.data.params = {}
    with pytest.raises(ValueError, match="Model did not pass evaluation"):
        await registry.register_model("run_1", "rf_model", "tabular_task", "test_user")

@pytest.mark.asyncio
async def test_newly_registered_models_start_in_staging(registry, mock_session, mock_mlflow, mock_task_registry, mock_generate_model_card):
    model = await registry.register_model("run_1", "rf_model", "tabular_task", "test_user")
    assert model.stage == ModelStage.STAGING

@pytest.mark.asyncio
async def test_version_collision_causes_retry(registry, mock_session, mock_mlflow, mock_task_registry, mock_generate_model_card):
    # Setup session.commit to fail on first call with uq_model_version, then succeed
    
    class FakeError:
        orig = Exception("duplicate key value violates unique constraint \"uq_model_version\"")
        
    mock_session.commit.side_effect = [
        IntegrityError("insert", "params", FakeError.orig),
        None  # Success on second try
    ]
    
    # Setup session.execute to return max=1 on first try, then max=2 on second try
    res1 = MagicMock()
    res1.scalar_one_or_none.return_value = 1
    res2 = MagicMock()
    res2.scalar_one_or_none.return_value = 2
    mock_session.execute.side_effect = [res1, res2]
    
    model = await registry.register_model("run_1", "rf_model", "tabular_task", "test_user")
    
    # Should have retried and successfully gotten version 3
    assert model.version == 3
    assert mock_session.rollback.call_count == 1
    assert mock_session.commit.call_count == 2
    assert mock_session.execute.call_count == 2

@pytest.mark.asyncio
async def test_unrelated_integrity_error_fails_immediately(registry, mock_session, mock_mlflow, mock_task_registry, mock_generate_model_card):
    class FakeError:
        orig = Exception("null value in column \"task_name\" violates not-null constraint")
        
    mock_session.commit.side_effect = IntegrityError("insert", "params", FakeError.orig)
    
    with pytest.raises(IntegrityError):
        await registry.register_model("run_1", "rf_model", "tabular_task", "test_user")
        
    # Rollback called, but no retry (execute only called once)
    assert mock_session.rollback.call_count == 1
    assert mock_session.execute.call_count == 1

@pytest.mark.asyncio
async def test_retry_exhaustion_produces_error(registry, mock_session, mock_mlflow, mock_task_registry, mock_generate_model_card):
    class FakeError:
        orig = Exception("uq_model_version")
        
    # Always fail
    mock_session.commit.side_effect = IntegrityError("insert", "params", FakeError.orig)
    
    with pytest.raises(ValueError, match="Failed to register model due to high concurrent collisions after 3 attempts"):
        await registry.register_model("run_1", "rf_model", "tabular_task", "test_user")
        
    assert mock_session.rollback.call_count == 3
    assert mock_session.execute.call_count == 3

@pytest.mark.asyncio
async def test_promote_model_not_found(registry, mock_session):
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_session.execute.return_value = mock_result
    
    with pytest.raises(ValueError, match="Model version 1 not found for tabular_task/rf_model"):
        await registry.promote_model("tabular_task", "rf_model", 1, ModelStage.PRODUCTION)

@pytest.mark.asyncio
async def test_promote_model_staging_to_production(registry, mock_session):
    target_model = MagicMock(id=1, stage=ModelStage.STAGING)
    
    res1 = MagicMock()
    res1.scalar_one_or_none.return_value = target_model
    res2 = MagicMock()
    res2.scalar_one_or_none.return_value = None
    
    mock_session.execute.side_effect = [res1, res2]
    
    with patch("app.core.model_registry.func.now") as mock_now:
        mock_now.return_value = "fake_now"
        await registry.promote_model("tabular_task", "rf_model", 1, ModelStage.PRODUCTION)
    
    assert target_model.stage == ModelStage.PRODUCTION
    assert target_model.promoted_at == "fake_now"
    mock_session.commit.assert_awaited_once()

@pytest.mark.asyncio
async def test_promote_model_staging_to_archived(registry, mock_session):
    target_model = MagicMock(id=1, stage=ModelStage.STAGING)
    target_model.promoted_at = None
    
    res1 = MagicMock()
    res1.scalar_one_or_none.return_value = target_model
    mock_session.execute.return_value = res1
    
    await registry.promote_model("tabular_task", "rf_model", 1, ModelStage.ARCHIVED)
    
    assert target_model.stage == ModelStage.ARCHIVED
    assert target_model.promoted_at is None
    mock_session.commit.assert_awaited_once()

@pytest.mark.asyncio
async def test_promote_model_production_to_archived(registry, mock_session):
    target_model = MagicMock(id=1, stage=ModelStage.PRODUCTION)
    target_model.promoted_at = "historical_time"
    
    res1 = MagicMock()
    res1.scalar_one_or_none.return_value = target_model
    mock_session.execute.return_value = res1
    
    await registry.promote_model("tabular_task", "rf_model", 1, ModelStage.ARCHIVED)
    
    assert target_model.stage == ModelStage.ARCHIVED
    assert target_model.promoted_at == "historical_time"
    mock_session.commit.assert_awaited_once()

@pytest.mark.asyncio
async def test_promote_model_archived_to_production_rejected(registry, mock_session):
    target_model = MagicMock(id=1, stage=ModelStage.ARCHIVED)
    res1 = MagicMock()
    res1.scalar_one_or_none.return_value = target_model
    mock_session.execute.return_value = res1
    
    with pytest.raises(ValueError, match="Invalid transition from Archived to Production"):
        await registry.promote_model("tabular_task", "rf_model", 1, ModelStage.PRODUCTION)

@pytest.mark.asyncio
async def test_promote_model_staging_to_staging_rejected(registry, mock_session):
    target_model = MagicMock(id=1, stage=ModelStage.STAGING)
    res1 = MagicMock()
    res1.scalar_one_or_none.return_value = target_model
    mock_session.execute.return_value = res1
    
    with pytest.raises(ValueError, match="Model is already in Staging"):
        await registry.promote_model("tabular_task", "rf_model", 1, ModelStage.STAGING)

@pytest.mark.asyncio
async def test_promote_model_production_to_staging_rejected(registry, mock_session):
    target_model = MagicMock(id=1, stage=ModelStage.PRODUCTION)
    res1 = MagicMock()
    res1.scalar_one_or_none.return_value = target_model
    mock_session.execute.return_value = res1
    
    with pytest.raises(ValueError, match="Invalid transition from Production to Staging"):
        await registry.promote_model("tabular_task", "rf_model", 1, ModelStage.STAGING)

@pytest.mark.asyncio
async def test_promote_model_to_production_demotes_current(registry, mock_session):
    target_model = MagicMock(id=1, stage=ModelStage.STAGING)
    current_prod = MagicMock(id=2, stage=ModelStage.PRODUCTION)
    
    res1 = MagicMock()
    res1.scalar_one_or_none.return_value = target_model
    res2 = MagicMock()
    res2.scalar_one_or_none.return_value = current_prod
    
    mock_session.execute.side_effect = [res1, res2]
    
    await registry.promote_model("tabular_task", "rf_model", 1, ModelStage.PRODUCTION)
    
    assert target_model.stage == ModelStage.PRODUCTION
    assert current_prod.stage == ModelStage.ARCHIVED

@pytest.mark.asyncio
async def test_promote_model_multiple_production_rows_corruption(registry, mock_session):
    from sqlalchemy.exc import MultipleResultsFound
    target_model = MagicMock(id=1, stage=ModelStage.STAGING)
    
    res1 = MagicMock()
    res1.scalar_one_or_none.return_value = target_model
    res2 = MagicMock()
    res2.scalar_one_or_none.side_effect = MultipleResultsFound()
    
    mock_session.execute.side_effect = [res1, res2]
    
    with pytest.raises(ValueError, match="Database corruption: Multiple Production models found."):
        await registry.promote_model("tabular_task", "rf_model", 1, ModelStage.PRODUCTION)

@pytest.mark.asyncio
async def test_promote_model_concurrent_production_collision(registry, mock_session):
    from sqlalchemy.exc import IntegrityError
    target_model = MagicMock(id=1, stage=ModelStage.STAGING)
    
    res1 = MagicMock()
    res1.scalar_one_or_none.return_value = target_model
    res2 = MagicMock()
    res2.scalar_one_or_none.return_value = None
    
    mock_session.execute.side_effect = [res1, res2]
    
    class FakeError:
        orig = Exception("ix_one_production_per_model")
        
    mock_session.commit.side_effect = IntegrityError("update", "params", FakeError.orig)
    
    with pytest.raises(ValueError, match="Another version was promoted to Production concurrently"):
        await registry.promote_model("tabular_task", "rf_model", 1, ModelStage.PRODUCTION)
        
    mock_session.rollback.assert_awaited_once()

@pytest.mark.asyncio
async def test_get_production_model(registry, mock_session):
    target_model = MagicMock(id=1, stage=ModelStage.PRODUCTION)
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = target_model
    mock_session.execute.return_value = mock_result
    
    result = await registry.get_production_model("tabular_task", "rf_model")
    assert result == target_model

@pytest.mark.asyncio
async def test_list_versions(registry, mock_session):
    model1 = MagicMock(version=2)
    model2 = MagicMock(version=1)
    
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = [model1, model2]
    mock_session.execute.return_value = mock_result
    
    results = await registry.list_versions("tabular_task", "rf_model")
    assert results == [model1, model2]

@pytest.mark.asyncio
async def test_list_models(registry, mock_session):
    model1 = MagicMock(task_name="task", model_name="model", version=1)
    
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = [model1]
    mock_session.execute.return_value = mock_result
    
    results = await registry.list_models(task_name="task", stage=ModelStage.PRODUCTION)
    assert results == [model1]

@pytest.mark.asyncio
async def test_get_model_card(registry, mock_session):
    mock_card = {"accuracy": 0.9}
    
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = mock_card
    mock_session.execute.return_value = mock_result
    
    card = await registry.get_model_card("tabular_task", "rf_model", 1)
    assert card == mock_card

@pytest.mark.asyncio
async def test_get_model_card_not_found(registry, mock_session):
    mock_result = MagicMock()
    mock_result.scalar_one_or_none.return_value = None
    mock_session.execute.return_value = mock_result
    
    with pytest.raises(ValueError, match="Model version 1 not found"):
        await registry.get_model_card("tabular_task", "rf_model", 1)

# ── rollback_to_previous tests ──

@pytest.mark.asyncio
async def test_rollback_previous_selects_previously_production_not_latest_archived(registry, mock_session):
    """v1 (Archived, promoted_at=10:00), v2 (Archived, promoted_at=None), v3 (Production).
    Previous rollback must select v1, not v2."""
    from datetime import datetime, timezone

    v3_prod = MagicMock(id=3, stage=ModelStage.PRODUCTION)
    v1_prev = MagicMock(id=1, stage=ModelStage.ARCHIVED, promoted_at=datetime(2025, 1, 1, 10, 0, tzinfo=timezone.utc))

    # First query: current Production -> v3
    res_prod = MagicMock()
    res_prod.scalar_one_or_none.return_value = v3_prod
    # Second query: fallback (Archived + promoted_at IS NOT NULL, ORDER BY promoted_at DESC) -> v1
    res_fallback = MagicMock()
    res_fallback.scalars.return_value.first.return_value = v1_prev

    mock_session.execute.side_effect = [res_prod, res_fallback]

    result = await registry.rollback_to_previous("tabular_task", "rf_model")

    assert result == v1_prev
    assert v3_prod.stage == ModelStage.ARCHIVED
    assert v1_prev.stage == ModelStage.PRODUCTION
    mock_session.commit.assert_awaited_once()

@pytest.mark.asyncio
async def test_rollback_previous_never_production_not_selected(registry, mock_session):
    """When all archived versions have promoted_at=None, no previous stable exists."""
    res_prod = MagicMock()
    res_prod.scalar_one_or_none.return_value = MagicMock(id=1, stage=ModelStage.PRODUCTION)
    res_fallback = MagicMock()
    res_fallback.scalars.return_value.first.return_value = None

    mock_session.execute.side_effect = [res_prod, res_fallback]

    with pytest.raises(ValueError, match="No previously-Production version found"):
        await registry.rollback_to_previous("tabular_task", "rf_model")

@pytest.mark.asyncio
async def test_rollback_previous_no_previous_production_exists(registry, mock_session):
    """No archived versions at all."""
    res_prod = MagicMock()
    res_prod.scalar_one_or_none.return_value = MagicMock(id=1, stage=ModelStage.PRODUCTION)
    res_fallback = MagicMock()
    res_fallback.scalars.return_value.first.return_value = None

    mock_session.execute.side_effect = [res_prod, res_fallback]

    with pytest.raises(ValueError, match="No previously-Production version found"):
        await registry.rollback_to_previous("tabular_task", "rf_model")

@pytest.mark.asyncio
async def test_rollback_previous_promoted_at_updated(registry, mock_session):
    from datetime import datetime, timezone

    v1_prev = MagicMock(id=1, stage=ModelStage.ARCHIVED, promoted_at=datetime(2025, 1, 1, tzinfo=timezone.utc))
    res_prod = MagicMock()
    res_prod.scalar_one_or_none.return_value = None  # No current production
    res_fallback = MagicMock()
    res_fallback.scalars.return_value.first.return_value = v1_prev

    mock_session.execute.side_effect = [res_prod, res_fallback]

    with patch("app.core.model_registry.func.now") as mock_now:
        mock_now.return_value = "new_timestamp"
        await registry.rollback_to_previous("tabular_task", "rf_model")

    assert v1_prev.promoted_at == "new_timestamp"
    assert v1_prev.stage == ModelStage.PRODUCTION

@pytest.mark.asyncio
async def test_rollback_previous_concurrent_collision(registry, mock_session):
    from datetime import datetime, timezone

    v1_prev = MagicMock(id=1, stage=ModelStage.ARCHIVED, promoted_at=datetime(2025, 1, 1, tzinfo=timezone.utc))
    res_prod = MagicMock()
    res_prod.scalar_one_or_none.return_value = None
    res_fallback = MagicMock()
    res_fallback.scalars.return_value.first.return_value = v1_prev

    mock_session.execute.side_effect = [res_prod, res_fallback]

    class FakeError:
        orig = Exception("ix_one_production_per_model")

    mock_session.commit.side_effect = IntegrityError("update", "params", FakeError.orig)

    with pytest.raises(ValueError, match="Another version was promoted to Production concurrently"):
        await registry.rollback_to_previous("tabular_task", "rf_model")

    mock_session.rollback.assert_awaited_once()

# ── rollback_to_version tests ──

@pytest.mark.asyncio
async def test_rollback_to_version_valid_historical(registry, mock_session):
    from datetime import datetime, timezone

    target = MagicMock(id=1, stage=ModelStage.ARCHIVED, promoted_at=datetime(2025, 1, 1, tzinfo=timezone.utc), version=1)
    current_prod = MagicMock(id=3, stage=ModelStage.PRODUCTION)

    res_target = MagicMock()
    res_target.scalar_one_or_none.return_value = target
    res_prod = MagicMock()
    res_prod.scalar_one_or_none.return_value = current_prod

    mock_session.execute.side_effect = [res_target, res_prod]

    result = await registry.rollback_to_version("tabular_task", "rf_model", 1)

    assert result == target
    assert target.stage == ModelStage.PRODUCTION
    assert current_prod.stage == ModelStage.ARCHIVED
    mock_session.commit.assert_awaited_once()

@pytest.mark.asyncio
async def test_rollback_to_version_staging_only_rejected(registry, mock_session):
    """A version that was only STAGING -> ARCHIVED (promoted_at=None) must be rejected."""
    target = MagicMock(id=2, stage=ModelStage.ARCHIVED, promoted_at=None, version=2)
    res_target = MagicMock()
    res_target.scalar_one_or_none.return_value = target
    mock_session.execute.return_value = res_target

    with pytest.raises(ValueError, match="Version 2 was never in Production"):
        await registry.rollback_to_version("tabular_task", "rf_model", 2)

@pytest.mark.asyncio
async def test_rollback_to_version_not_archived_rejected(registry, mock_session):
    """Cannot rollback a version that is currently in Staging or Production."""
    target = MagicMock(id=1, stage=ModelStage.STAGING, version=1)
    res_target = MagicMock()
    res_target.scalar_one_or_none.return_value = target
    mock_session.execute.return_value = res_target

    with pytest.raises(ValueError, match="Version 1 is in Staging, not Archived"):
        await registry.rollback_to_version("tabular_task", "rf_model", 1)

@pytest.mark.asyncio
async def test_rollback_to_version_not_found(registry, mock_session):
    res_target = MagicMock()
    res_target.scalar_one_or_none.return_value = None
    mock_session.execute.return_value = res_target

    with pytest.raises(ValueError, match="Model version 99 not found"):
        await registry.rollback_to_version("tabular_task", "rf_model", 99)

@pytest.mark.asyncio
async def test_rollback_to_version_promoted_at_updated(registry, mock_session):
    from datetime import datetime, timezone

    target = MagicMock(id=1, stage=ModelStage.ARCHIVED, promoted_at=datetime(2025, 1, 1, tzinfo=timezone.utc), version=1)
    res_target = MagicMock()
    res_target.scalar_one_or_none.return_value = target
    res_prod = MagicMock()
    res_prod.scalar_one_or_none.return_value = None

    mock_session.execute.side_effect = [res_target, res_prod]

    with patch("app.core.model_registry.func.now") as mock_now:
        mock_now.return_value = "restored_timestamp"
        await registry.rollback_to_version("tabular_task", "rf_model", 1)

    assert target.promoted_at == "restored_timestamp"
    assert target.stage == ModelStage.PRODUCTION

@pytest.mark.asyncio
async def test_rollback_to_version_concurrent_collision(registry, mock_session):
    from datetime import datetime, timezone

    target = MagicMock(id=1, stage=ModelStage.ARCHIVED, promoted_at=datetime(2025, 1, 1, tzinfo=timezone.utc), version=1)
    res_target = MagicMock()
    res_target.scalar_one_or_none.return_value = target
    res_prod = MagicMock()
    res_prod.scalar_one_or_none.return_value = None

    mock_session.execute.side_effect = [res_target, res_prod]

    class FakeError:
        orig = Exception("ix_one_production_per_model")

    mock_session.commit.side_effect = IntegrityError("update", "params", FakeError.orig)

    with pytest.raises(ValueError, match="Another version was promoted to Production concurrently"):
        await registry.rollback_to_version("tabular_task", "rf_model", 1)

    mock_session.rollback.assert_awaited_once()
