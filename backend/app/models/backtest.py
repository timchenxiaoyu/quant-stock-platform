from datetime import date, datetime
from typing import Optional

from sqlalchemy import String, Float, Date, Text, JSON, Integer
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin


class BacktestTask(Base, TimestampMixin):
    __tablename__ = "backtest_tasks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200))
    model_id: Mapped[int] = mapped_column(index=True)
    strategy_type: Mapped[str] = mapped_column(String(50), default="topk")
    market: Mapped[str] = mapped_column(String(20), default="csi300")
    benchmark: Mapped[str] = mapped_column(String(20), default="SH000300")
    start_date: Mapped[date] = mapped_column(Date)
    end_date: Mapped[date] = mapped_column(Date)
    topk: Mapped[int] = mapped_column(Integer, default=30)
    n_drop: Mapped[Optional[int]] = mapped_column(Integer)
    rebalance_freq: Mapped[str] = mapped_column(String(10), default="day")
    commission_rate: Mapped[float] = mapped_column(Float, default=0.0005)
    slippage: Mapped[float] = mapped_column(Float, default=0.001)
    stamp_duty: Mapped[float] = mapped_column(Float, default=0.001)
    extra_params: Mapped[Optional[dict]] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    celery_task_id: Mapped[Optional[str]] = mapped_column(String(200))
    error_message: Mapped[Optional[str]] = mapped_column(Text)


class BacktestResult(Base, TimestampMixin):
    __tablename__ = "backtest_results"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(index=True, unique=True)
    annualized_return: Mapped[Optional[float]] = mapped_column(Float)
    benchmark_return: Mapped[Optional[float]] = mapped_column(Float)
    excess_return: Mapped[Optional[float]] = mapped_column(Float)
    max_drawdown: Mapped[Optional[float]] = mapped_column(Float)
    sharpe_ratio: Mapped[Optional[float]] = mapped_column(Float)
    information_ratio: Mapped[Optional[float]] = mapped_column(Float)
    calmar_ratio: Mapped[Optional[float]] = mapped_column(Float)
    win_rate: Mapped[Optional[float]] = mapped_column(Float)
    turnover: Mapped[Optional[float]] = mapped_column(Float)
    daily_returns: Mapped[Optional[dict]] = mapped_column(JSON)
    monthly_returns: Mapped[Optional[dict]] = mapped_column(JSON)
    nav_data: Mapped[Optional[dict]] = mapped_column(JSON)
    benchmark_nav_data: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    group_nav_data: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)


class BacktestTrade(Base):
    __tablename__ = "backtest_trades"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(index=True)
    trade_date: Mapped[date] = mapped_column(Date)
    ts_code: Mapped[str] = mapped_column(String(20))
    direction: Mapped[str] = mapped_column(String(10))
    price: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float)
    amount: Mapped[float] = mapped_column(Float)
    commission: Mapped[float] = mapped_column(Float, default=0)
