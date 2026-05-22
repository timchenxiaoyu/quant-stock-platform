from datetime import date, datetime
from typing import Optional

from sqlalchemy import String, Float, Date, DateTime, Text, JSON, Integer, Boolean, Enum as SAEnum
from sqlalchemy.orm import Mapped, mapped_column
import enum

from app.models.base import Base, TimestampMixin


class TaskStatus(str, enum.Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TrainingTask(Base, TimestampMixin):
    __tablename__ = "training_tasks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200))
    model_type: Mapped[str] = mapped_column(String(50))
    dataset: Mapped[str] = mapped_column(String(50), default="Alpha158")
    market: Mapped[str] = mapped_column(String(20), default="csi300")
    train_start: Mapped[date] = mapped_column(Date)
    train_end: Mapped[date] = mapped_column(Date)
    valid_start: Mapped[date] = mapped_column(Date)
    valid_end: Mapped[date] = mapped_column(Date)
    test_start: Mapped[date] = mapped_column(Date)
    test_end: Mapped[date] = mapped_column(Date)
    hyperparams: Mapped[Optional[dict]] = mapped_column(JSON)
    pipeline_config: Mapped[Optional[dict]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default=TaskStatus.PENDING)
    celery_task_id: Mapped[Optional[str]] = mapped_column(String(200))
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    training_log: Mapped[Optional[dict]] = mapped_column(JSON)
    label_expr: Mapped[Optional[str]] = mapped_column(String(500))
    auto_tune: Mapped[bool] = mapped_column(Boolean, default=False)
    tune_trials: Mapped[Optional[int]] = mapped_column(Integer)
    train_mode: Mapped[str] = mapped_column(String(20), default="single")
    wf_config: Mapped[Optional[dict]] = mapped_column(JSON)


class ModelVersion(Base, TimestampMixin):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(index=True)
    name: Mapped[str] = mapped_column(String(200))
    model_type: Mapped[str] = mapped_column(String(50))
    version: Mapped[str] = mapped_column(String(50))
    artifact_path: Mapped[str] = mapped_column(String(500))
    dataset: Mapped[str] = mapped_column(String(50))
    market: Mapped[str] = mapped_column(String(20))
    ic: Mapped[Optional[float]] = mapped_column(Float)
    icir: Mapped[Optional[float]] = mapped_column(Float)
    rank_ic: Mapped[Optional[float]] = mapped_column(Float)
    rank_icir: Mapped[Optional[float]] = mapped_column(Float)
    annualized_return: Mapped[Optional[float]] = mapped_column(Float)
    max_drawdown: Mapped[Optional[float]] = mapped_column(Float)
    sharpe_ratio: Mapped[Optional[float]] = mapped_column(Float)
    feature_importance: Mapped[Optional[dict]] = mapped_column(JSON)
    pipeline_type: Mapped[Optional[str]] = mapped_column(String(50), default="single")
    stage1_metrics: Mapped[Optional[dict]] = mapped_column(JSON)
    is_active: Mapped[bool] = mapped_column(default=False)
    label_expr: Mapped[Optional[str]] = mapped_column(String(500))
    wf_summary: Mapped[Optional[dict]] = mapped_column(JSON)
    health_status: Mapped[Optional[str]] = mapped_column(String(20), default="healthy")
    health_checked_at: Mapped[Optional[datetime]] = mapped_column(DateTime)


class ModelPrediction(Base):
    __tablename__ = "model_predictions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(index=True)
    ts_code: Mapped[str] = mapped_column(String(20), index=True)
    trade_date: Mapped[date] = mapped_column(Date, index=True)
    score: Mapped[float] = mapped_column(Float)
    rank: Mapped[Optional[int]] = mapped_column(Integer)
