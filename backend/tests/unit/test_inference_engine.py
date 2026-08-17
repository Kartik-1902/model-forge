import pytest
from unittest.mock import patch, MagicMock
from app.core.inference_engine import InferenceEngine, LoadedModel
from app.db.models import RegisteredModel
from app.core.model_card import ModelStage

@pytest.fixture
def mock_mlflow():
    with patch("app.core.inference_engine.mlflow.artifacts.download_artifacts") as mock_download:
        mock_download.return_value = "/fake/path/model.pkl"
        yield mock_download

@pytest.fixture
def mock_registry():
    with patch("app.core.inference_engine.get_registry") as mock_get_registry:
        registry = MagicMock()
        task_def = MagicMock()
        model_cls = MagicMock()
        
        loaded_model_instance = MagicMock()
        loaded_model_instance.predict.return_value = MagicMock(prediction="test_pred", confidence=0.99)
        model_cls.load.return_value = loaded_model_instance
        
        registry.get_task.return_value = task_def
        registry.get_model.return_value = model_cls
        mock_get_registry.return_value = registry
        yield registry, model_cls

@pytest.mark.asyncio
async def test_load_production_models(db_session, mock_mlflow, mock_registry):
    # Setup database with a production model
    engine = InferenceEngine()
    
    prod_model = RegisteredModel(
        task_name="test_task",
        model_name="test_model",
        version=1,
        stage=ModelStage.PRODUCTION,
        mlflow_run_id="fake_run",
        registered_by="test",
        model_card={}
    )
    db_session.add(prod_model)
    await db_session.commit()
    
    await engine.load_production_models(db_session)
    
    assert ("test_task", "test_model") in engine._models
    loaded = engine._models[("test_task", "test_model")]
    assert loaded.version == 1

def test_predict_success(mock_mlflow, mock_registry):
    engine = InferenceEngine()
    mock_model = MagicMock()
    mock_model.predict.return_value = MagicMock(prediction="test", confidence=0.9)
    engine._models[("test_task", "test_model")] = LoadedModel(model=mock_model, version=2)
    
    result, version = engine.predict("test_task", "test_model", {"input": "data"})
    assert result.prediction == "test"
    assert version == 2

def test_predict_missing_model():
    engine = InferenceEngine()
    with pytest.raises(KeyError, match="No production model loaded"):
        engine.predict("test_task", "missing", {})

def test_reload_atomic_failure(mock_mlflow, mock_registry):
    engine = InferenceEngine()
    # Pre-populate with v1
    v1_model = MagicMock()
    engine._models[("test_task", "test_model")] = LoadedModel(model=v1_model, version=1)
    
    _, mock_model_cls = mock_registry
    mock_model_cls.load.side_effect = Exception("Deserialization crash")
    
    record = RegisteredModel(
        task_name="test_task",
        model_name="test_model",
        version=2,
        stage=ModelStage.PRODUCTION,
        mlflow_run_id="run2",
        registered_by="test",
        model_card={}
    )
    
    with pytest.raises(RuntimeError, match="Failed to deserialize model"):
        engine.reload_model(record)
        
    # v1 should still be serving!
    assert engine._models[("test_task", "test_model")].version == 1
