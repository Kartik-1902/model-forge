from datetime import datetime

from sqlalchemy import Boolean, DateTime, String, JSON, UniqueConstraint, Index, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.sql import func

import uuid


class Base(DeclarativeBase):
    pass


class APIKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(11), unique=True, index=True, nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

class RegisteredModel(Base):
    __tablename__ = "registered_models"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    mlflow_run_id: Mapped[str] = mapped_column(String(60), nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    task_name: Mapped[str] = mapped_column(String(100), nullable=False)
    version: Mapped[int] = mapped_column(nullable=False)
    stage: Mapped[str]= mapped_column(String(20), nullable=False, default="Staging")
    model_card: Mapped[dict] = mapped_column(JSON , nullable=False)
    registered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    promoted_at: Mapped[datetime | None]= mapped_column(DateTime(timezone=True), nullable=True)
    registered_by: Mapped[str] = mapped_column(String(100), nullable=False)

    __table_args__ = (
        UniqueConstraint("task_name", "model_name", "version", name="uq_model_version"),
        Index(
            "ix_one_production_per_model",
            "task_name", "model_name",
            unique=True,
            postgresql_where=text("stage = 'Production'"),
            sqlite_where=text("stage = 'Production'"),
        ),
        Index("ix_registered_model_production", "task_name", "model_name", "stage"),
    )


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    task_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[int] = mapped_column(nullable=False)
    input_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    input_data: Mapped[dict] = mapped_column(JSON, nullable=False)
    prediction: Mapped[dict | list | int | float | str | bool] = mapped_column(JSON, nullable=False)
    confidence: Mapped[float | None] = mapped_column(nullable=True)
    latency_ms: Mapped[float] = mapped_column(nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    api_key_name: Mapped[str] = mapped_column(String(100), nullable=False)

    __table_args__ = (
        Index("ix_prediction_logs_task_model_created", "task_name", "model_name", "created_at"),
    )