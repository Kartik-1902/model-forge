# ModelForge

A plugin-based ML platform: train scikit-learn models as background jobs, gate them on evaluation metrics, register and promote them through lifecycle stages, and serve the Production version over a REST API with hot reload. Built with FastAPI, Celery + Redis, MLflow, and PostgreSQL.

> Built with AI coding agents (Google Antigravity, Claude Code) under the author's direction and diff-by-diff review.

## What it does

- **Train asynchronously**: `POST /api/v1/train` queues a Celery job (state: `PENDING` -> `TRAINING` -> `EVALUATING` -> `SUCCESS`/`FAILURE`); runs, params, metrics and the model artifact are tracked in MLflow (artifacts stored in MinIO).
- **Gate on quality**: after training, an evaluation step checks metric thresholds (defaults for `tabular_classification`: accuracy >= 0.70, F1 >= 0.65). Only runs that passed can be registered.
- **Register and promote**: registered versions start in `Staging`; allowed transitions are Staging -> Production, Staging -> Archived, Production -> Archived. Each version gets a generated model card. A database constraint allows at most one Production version per model, and rollback to a previous version is supported.
- **Serve**: `POST /api/v1/predict/{task}/{model}` validates input against the task's schema, predicts with the loaded Production model, and logs the prediction (input hash, confidence, latency) in the background.
- **Secure by default**: every `/api/v1` route requires an `X-API-Key` (`/health` and `/version` are open); keys are stored as hashes.

## Why

Training scripts usually stop at "a pickle file". This project explores the surrounding lifecycle: reproducible tracked runs, an explicit quality gate before a model can be registered, controlled promotion/rollback, and serving that can swap in a new model without restarting the API.

## Architecture

```mermaid
flowchart LR
    Client -->|X-API-Key| API[FastAPI app<br/>backend/app/main.py]
    API -->|submit job| Redis[(Redis<br/>Celery broker/backend)]
    Redis --> Worker[Celery worker<br/>workers/training_worker.py]
    Worker --> Plugins[Task/Model plugins<br/>tasks/tabular_classification]
    Worker --> Eval[EvaluationEngine<br/>threshold gate]
    Eval --> MLflow[MLflow tracking]
    MLflow --> MinIO[(MinIO<br/>artifacts)]
    API --> Registry[ModelRegistry<br/>stages + model cards]
    Registry --> PG[(PostgreSQL<br/>registry, API keys, prediction logs)]
    Registry -->|promote / rollback| Engine[InferenceEngine<br/>RLock-guarded hot reload]
    Engine -->|load artifact| MLflow
    API -->|predict| Engine
```

Plugins are discovered at startup by scanning `backend/app/tasks/`:
- `TaskDefinition` (`tasks/base.py`) declares input/output schemas, metrics and default thresholds.
- `ModelImplementation` (`tasks/base.py`) implements train / predict / evaluate / save / load for a framework.

## Tech stack

| Area | From `pyproject.toml` / `docker-compose.yml` |
|---|---|
| API | FastAPI, Uvicorn, Pydantic, pydantic-settings |
| Async jobs | Celery (Redis broker and result backend) |
| ML | scikit-learn, pandas |
| Tracking | MLflow (server v2.12.1), MinIO, boto3 |
| Database | PostgreSQL 15, SQLAlchemy (async, asyncpg), Alembic (4 migrations) |
| Tooling | uv, pytest + pytest-asyncio, ruff, mypy (strict) |

## Key features (with file references)

- `backend/app/core/evaluation_engine.py` - threshold gate; also records inference latency, memory delta and artifact size to MLflow.
- `backend/app/core/model_registry.py` - versioning with retry on version collision, transition matrix, rollback, unique-Production constraint (`ix_one_production_per_model`).
- `backend/app/core/inference_engine.py` - loads Production models at startup; on promotion/rollback the new model is downloaded and deserialized outside the lock, then swapped in under a `threading.RLock`. If the reload fails, the old version keeps serving.
- `backend/app/auth/` - API keys (`mf_...`) stored as SHA-256 hashes; a bootstrap admin key from env creates the first key.
- `backend/app/tasks/tabular_classification/` - scikit-learn pipeline: median imputation + scaling for numeric columns, most-frequent imputation + one-hot encoding for categoricals, `RandomForestClassifier`.
- `backend/app/core/model_card.py` - model card (metrics, params, operational metrics) generated from the MLflow run at registration.
- `backend/app/core/prediction_logger.py` - persists each prediction with latency in ms.

## API endpoints

Generated from the route decorators in `backend/app/api/routes/` and `backend/app/main.py`.

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | none | Liveness |
| GET | `/version` | none | App name, version, environment |
| POST | `/api/v1/admin/keys` | admin key | Create an API key (returned once) |
| GET | `/api/v1/admin/keys` | admin key | List keys (prefix, status, last used) |
| DELETE | `/api/v1/admin/keys/{key_prefix}` | admin key | Revoke a key |
| GET | `/api/v1/tasks` | API key | List registered tasks |
| GET | `/api/v1/tasks/{task_name}` | API key | Task info |
| GET | `/api/v1/tasks/{task_name}/models` | API key | Models available for a task |
| POST | `/api/v1/train` | API key | Submit a training job (202, returns `job_id`) |
| GET | `/api/v1/train/{job_id}` | API key | Poll job state/result |
| DELETE | `/api/v1/train/{job_id}` | API key | Cancel (revoke) a job |
| POST | `/api/v1/models` | API key | Register a model version from an MLflow run |
| GET | `/api/v1/models` | API key | List models (filter by task, stage; paginated) |
| GET | `/api/v1/models/{task}/{model}/versions` | API key | List versions |
| GET | `/api/v1/models/{task}/{model}/versions/{version}/card` | API key | Model card |
| PUT | `/api/v1/models/{task}/{model}/versions/{version}/stage` | API key | Change lifecycle stage (hot-reloads engine) |
| POST | `/api/v1/models/{task}/{model}/rollback` | API key | Roll back Production |
| POST | `/api/v1/predict/{task}/{model}` | API key | Predict with the Production model |
| GET | `/api/v1/predict/logs` | API key | Prediction logs (filter by task/model; paginated) |

Interactive docs are served by FastAPI at `/docs` when the server is running.

## Getting started

Prerequisites: Python >= 3.12, [uv](https://astral.sh/uv), Docker (for infrastructure).

```bash
# 1. Install dependencies
uv sync

# 2. Configure (placeholders; set your own BOOTSTRAP_ADMIN_KEY).
#    The API and worker run from backend/ and read `.env` from their working directory.
cp .env.example backend/.env        # PowerShell: Copy-Item .env.example backend/.env

# 3. Start infrastructure only: Redis, PostgreSQL, MinIO (+ bucket setup), MLflow
docker compose up -d

# 4. Apply migrations, then start the API (from backend/)
cd backend
uv run alembic upgrade head
uv run uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

# 5. In another terminal (from backend/), start the training worker
uv run celery -A app.workers.celery_app worker --loglevel=info
```

Environment variables (see `.env.example`; defaults in `backend/app/config.py`): `DATABASE_URL`, `REDIS_URL`, `MLFLOW_TRACKING_URI`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `MLFLOW_S3_ENDPOINT_URL`, `AWS_ENDPOINT_URL_S3`, `MLFLOW_S3_IGNORE_TLS`, `API_KEY_HEADER`, `BOOTSTRAP_ADMIN_KEY`, plus app settings (`APP_NAME`, `APP_VERSION`, `DEBUG`, `ENVIRONMENT`, `HOST`, `PORT`).

> The compose file uses development defaults (`postgres/postgres`, `minioadmin/minioadmin`) and makes the MinIO `mlflow` bucket publicly readable. It is for local development only; do not expose it. Replace `BOOTSTRAP_ADMIN_KEY=change_me_in_production` with your own value.

### Try it

```bash
# Create an API key with the bootstrap admin key
curl -X POST http://localhost:8000/api/v1/admin/keys \
  -H "Content-Type: application/json" -H "X-API-Key: <your-bootstrap-admin-key>" \
  -d '{"name":"my-first-key"}'

# Submit a training job. dataset_id is currently a file path resolved from the worker's working directory (backend/).
curl -X POST http://localhost:8000/api/v1/train \
  -H "Content-Type: application/json" -H "X-API-Key: <your-api-key>" \
  -d '{"task_name":"tabular_classification","model_name":"random_forest","dataset_id":"tests/fixtures/iris_sample.csv","target_column":"species"}'

# Poll the job
curl http://localhost:8000/api/v1/train/<job_id> -H "X-API-Key: <your-api-key>"
```

Then register the passing run (`POST /api/v1/models`), promote it to Production (`PUT .../stage`), and call `POST /api/v1/predict/tabular_classification/random_forest`. See `backend/tests/e2e/test_full_workflow.py` for the exact request flow (it mocks MLflow).

## Testing

```bash
uv run pytest
```

`pyproject.toml` sets `testpaths = ["backend/tests"]`. There are 106 `test_` functions under `backend/tests` (counted with `grep -r "def test_" backend/tests`, excluding one fixture named `test_api_key`) across unit, API, integration and e2e folders. Tests use an in-memory SQLite database (`aiosqlite`, see `backend/tests/conftest.py`). Pass/fail results are not recorded in this repo; run the command to confirm.

Other dev commands: `uv run ruff check .`, `uv run ruff format .`, `uv run mypy backend/app/`.

## Design decisions

- **Plugin contracts over ad-hoc scripts**: adding a task or model means adding a package under `backend/app/tasks/`; no registry edits.
- **Gate before registry**: `register_model` rejects runs whose `pipeline_passed` param is not `True`.
- **Fail-safe reload**: a failed hot reload logs an error and leaves the previous model serving.
- **Database-enforced invariants**: unique version per model and one Production version per model are constraints, with retry/conflict handling in the registry.

## Limitations

- **Infrastructure-only compose**: `docker-compose.yml` runs Redis, PostgreSQL, MinIO and MLflow. The API and Celery worker run on the host via `uv`; there is no Dockerfile for them.
- **Latency is measured and logged, not enforced**: only the metric thresholds gate promotion; latency, memory and artifact size are recorded to MLflow.
- **Evaluation data is the training data**: the training manager passes the same `dataset_id` as both training and evaluation data, and the random forest evaluates on it directly, so reported metrics are in-sample. A held-out split and a dataset registry are not implemented (the code notes `dataset_id` is a plain path for now).
- **One task and one model**: `tabular_classification` with `random_forest` only.
- **Job status is polled** (`GET /api/v1/train/{job_id}`); there is no push/streaming.
- **No CI**: there are no GitHub Actions workflows.
- Results (accuracy figures, load tests, benchmarks) are not recorded in this repo.

## Roadmap (not implemented)

- Held-out evaluation split and a dataset registry
- Additional task types and model implementations
- Dockerfiles for the API and worker
