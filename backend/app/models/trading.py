from datetime import date, datetime
from typing import Optional

from sqlalchemy import String, Float, Date, Integer, JSON, Boolean
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin


class TradingAccount(Base, TimestampMixin):
    __tablename__ = "trading_accounts"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100))
    model_id: Mapped[int] = mapped_column(index=True)
    initial_cash: Mapped[float] = mapped_column(Float, default=1000000.0)
    current_cash: Mapped[float] = mapped_column(Float, default=1000000.0)
    total_assets: Mapped[float] = mapped_column(Float, default=1000000.0)
    total_pnl: Mapped[float] = mapped_column(Float, default=0.0)
    total_pnl_pct: Mapped[float] = mapped_column(Float, default=0.0)
    topk: Mapped[int] = mapped_column(Integer, default=10)
    max_stock_weight: Mapped[float] = mapped_column(Float, default=0.15)
    rebalance_freq: Mapped[str] = mapped_column(String(10), default="day")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    risk_params: Mapped[Optional[dict]] = mapped_column(JSON)


class Position(Base, TimestampMixin):
    __tablename__ = "positions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    account_id: Mapped[int] = mapped_column(index=True)
    ts_code: Mapped[str] = mapped_column(String(20))
    stock_name: Mapped[Optional[str]] = mapped_column(String(50))
    volume: Mapped[int] = mapped_column(Integer)
    cost_price: Mapped[float] = mapped_column(Float)
    current_price: Mapped[Optional[float]] = mapped_column(Float)
    market_value: Mapped[Optional[float]] = mapped_column(Float)
    pnl: Mapped[float] = mapped_column(Float, default=0.0)
    pnl_pct: Mapped[float] = mapped_column(Float, default=0.0)
    weight: Mapped[float] = mapped_column(Float, default=0.0)


class TradeOrder(Base, TimestampMixin):
    __tablename__ = "trade_orders"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    account_id: Mapped[int] = mapped_column(index=True)
    ts_code: Mapped[str] = mapped_column(String(20))
    trade_date: Mapped[date] = mapped_column(Date, index=True)
    direction: Mapped[str] = mapped_column(String(10))
    price: Mapped[float] = mapped_column(Float)
    volume: Mapped[int] = mapped_column(Integer)
    amount: Mapped[float] = mapped_column(Float)
    commission: Mapped[float] = mapped_column(Float, default=0)
    status: Mapped[str] = mapped_column(String(20), default="filled")
    reason: Mapped[Optional[str]] = mapped_column(String(200))


class NetValueRecord(Base):
    __tablename__ = "net_value_records"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    account_id: Mapped[int] = mapped_column(index=True)
    trade_date: Mapped[date] = mapped_column(Date)
    net_value: Mapped[float] = mapped_column(Float)
    total_assets: Mapped[float] = mapped_column(Float)
    daily_return: Mapped[float] = mapped_column(Float, default=0.0)
    benchmark_return: Mapped[Optional[float]] = mapped_column(Float)
