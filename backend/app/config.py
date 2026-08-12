import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", case_sensitive=False
    )

    app_name: str = "Model Forge"
    app_version: str = "0.1.0"
    debug: bool = False
    environment: str = "development"

    port: int = 8000
    host: str = "127.0.0.1"

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/modelforge"

    redis_url: str = "redis://localhost:6379/0"

    mlflow_tracking_uri: str = "http://localhost:5001"

    # MinIO / AWS S3 Settings for MLflow
    aws_access_key_id: str = "minioadmin"
    aws_secret_access_key: str = "minioadmin"
    aws_default_region: str = "us-east-1"
    mlflow_s3_endpoint_url: str = "http://localhost:9000"
    aws_endpoint_url_s3: str | None = None
    mlflow_s3_ignore_tls: bool = False

    api_key_header: str = "X-API-Key"
    bootstrap_admin_key: str | None = None


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    
    # Configure global environment for MLflow / Boto3
    if settings.mlflow_s3_endpoint_url:
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.mlflow_s3_endpoint_url
    if settings.aws_access_key_id:
        os.environ["AWS_ACCESS_KEY_ID"] = settings.aws_access_key_id
    if settings.aws_secret_access_key:
        os.environ["AWS_SECRET_ACCESS_KEY"] = settings.aws_secret_access_key
    if settings.aws_default_region:
        os.environ["AWS_DEFAULT_REGION"] = settings.aws_default_region
    if settings.aws_endpoint_url_s3:
        os.environ["AWS_ENDPOINT_URL_S3"] = settings.aws_endpoint_url_s3
    if settings.mlflow_s3_ignore_tls:
        os.environ["MLFLOW_S3_IGNORE_TLS"] = "true"
        
    return settings
