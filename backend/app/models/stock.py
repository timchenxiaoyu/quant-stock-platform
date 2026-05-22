from datetime import date, datetime
from typing import Optional

from sqlalchemy import String, Float, Date, DateTime, Text, JSON, BigInteger, Index, Boolean, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin


class Stock(Base, TimestampMixin):
    __tablename__ = "stocks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    ts_code: Mapped[str] = mapped_column(String(20), unique=True, index=True)
    symbol: Mapped[str] = mapped_column(String(10))
    name: Mapped[str] = mapped_column(String(50))
    area: Mapped[Optional[str]] = mapped_column(String(20))
    industry: Mapped[Optional[str]] = mapped_column(String(50))
    market: Mapped[Optional[str]] = mapped_column(String(20))
    list_date: Mapped[Optional[date]] = mapped_column(Date)
    delist_date: Mapped[Optional[date]] = mapped_column(Date)
    is_hs: Mapped[Optional[str]] = mapped_column(String(5))
    is_st: Mapped[bool] = mapped_column(Boolean, default=False)
    market_type: Mapped[str] = mapped_column(String(5), default="CN", index=True)
    currency: Mapped[str] = mapped_column(String(5), default="CNY")


class StockDaily(Base):
    __tablename__ = "stock_daily"
    __table_args__ = (
        UniqueConstraint("market_type", "ts_code", "trade_date", name="uq_stock_daily_market_code_date"),
        Index("ix_stock_daily_ts_code_trade_date", "ts_code", "trade_date"),
        Index("ix_stock_daily_market_type", "market_type"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    ts_code: Mapped[str] = mapped_column(String(20), index=True)
    trade_date: Mapped[date] = mapped_column(Date, index=True)
    market_type: Mapped[str] = mapped_column(String(5), default="CN")
    open: Mapped[Optional[float]] = mapped_column(Float)
    high: Mapped[Optional[float]] = mapped_column(Float)
    low: Mapped[Optional[float]] = mapped_column(Float)
    close: Mapped[Optional[float]] = mapped_column(Float)
    pre_close: Mapped[Optional[float]] = mapped_column(Float)
    pct_chg: Mapped[Optional[float]] = mapped_column(Float)
    volume: Mapped[Optional[float]] = mapped_column(Float)
    amount: Mapped[Optional[float]] = mapped_column(Float)
    turnover_rate: Mapped[Optional[float]] = mapped_column(Float)
    pe: Mapped[Optional[float]] = mapped_column(Float)
    pb: Mapped[Optional[float]] = mapped_column(Float)
    ps: Mapped[Optional[float]] = mapped_column(Float)
    total_mv: Mapped[Optional[float]] = mapped_column(Float)
    circ_mv: Mapped[Optional[float]] = mapped_column(Float)
    adj_factor: Mapped[Optional[float]] = mapped_column(Float)


class Industry(Base, TimestampMixin):
    __tablename__ = "industries"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    index_code: Mapped[str] = mapped_column(String(20))
    index_name: Mapped[str] = mapped_column(String(50))
    level: Mapped[str] = mapped_column(String(10))
    industry_name: Mapped[Optional[str]] = mapped_column(String(50))
    src: Mapped[str] = mapped_column(String(10), default="SW")


class IndexWeight(Base):
    """指数历史成分股权重，来自 Tushare index_weight，按月度缓存"""
    __tablename__ = "index_weights"
    __table_args__ = (
        UniqueConstraint("index_code", "trade_date", "con_code", name="uq_idx_weight"),
        Index("ix_idx_weight_code_date", "index_code", "trade_date"),
        Index("ix_idx_weight_con_code", "con_code"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    index_code: Mapped[str] = mapped_column(String(20))
    trade_date: Mapped[date] = mapped_column(Date)
    con_code: Mapped[str] = mapped_column(String(20))
    weight: Mapped[Optional[float]] = mapped_column(Float)


class DataSyncTask(Base, TimestampMixin):
    """Tracks long-running data sync/conversion jobs and prevents concurrent writers."""
    __tablename__ = "data_sync_tasks"
    __table_args__ = (
        Index("ix_data_sync_status", "status"),
        Index("ix_data_sync_market", "market"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    celery_task_id: Mapped[Optional[str]] = mapped_column(String(200), unique=True, index=True)
    task_type: Mapped[str] = mapped_column(String(50))
    market: Mapped[str] = mapped_column(String(10), default="CN")
    status: Mapped[str] = mapped_column(String(20), default="pending")
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    error_message: Mapped[Optional[str]] = mapped_column(Text)
    result: Mapped[Optional[dict]] = mapped_column(JSON)


class FinancialIndicator(Base):
    """季度财务指标，来自 Tushare fina_indicator，按公告日前向填充后写入 Qlib"""
    __tablename__ = "financial_indicators"
    __table_args__ = (
        UniqueConstraint("ts_code", "ann_date", name="uq_financial_ts_ann"),
        Index("ix_financial_ts_code", "ts_code"),
        Index("ix_financial_ann_date", "ann_date"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    ts_code: Mapped[str] = mapped_column(String(20))
    ann_date: Mapped[date] = mapped_column(Date)        # 公告日（用于前向填充，避免未来信息泄露）
    end_date: Mapped[date] = mapped_column(Date)        # 报告期
    roe: Mapped[Optional[float]] = mapped_column(Float)             # 净资产收益率(%)
    roa: Mapped[Optional[float]] = mapped_column(Float)             # 总资产净利率(%)
    grossprofit_margin: Mapped[Optional[float]] = mapped_column(Float)  # 毛利率(%)
    netprofit_margin: Mapped[Optional[float]] = mapped_column(Float)    # 净利率(%)
    basic_eps: Mapped[Optional[float]] = mapped_column(Float)       # 基本每股收益(元)
    tr_yoy: Mapped[Optional[float]] = mapped_column(Float)          # 营收同比增长率(%)
    netprofit_yoy: Mapped[Optional[float]] = mapped_column(Float)   # 净利润同比增长率(%)
    debt_to_assets: Mapped[Optional[float]] = mapped_column(Float)  # 资产负债率(%)
