from celery import Celery

from app.config import get_settings
from app.tasks.registry import init_registry

settings = get_settings()

celery_app = Celery(
    "model_forge",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.workers.training_worker"]
)

# Initialize the global plugin registry so workers can resolve tasks and models.
init_registry()

# Optional: configure Celery
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    broker_connection_retry_on_startup=True, # For worker
    broker_connection_max_retries=0,         # For FastAPI client to fail fast
    broker_connection_timeout=2.0,           # Force fast failure if port is stuck
    broker_transport_options={
        "socket_timeout": 2.0,
        "socket_connect_timeout": 2.0,
    }
)
