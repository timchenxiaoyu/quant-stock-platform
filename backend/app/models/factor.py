from datetime import date, datetime
from typing import Optional

from sqlalchemy import String, Float, Date, Text, JSON, Index
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, TimestampMixin


class FactorDefinition(Base, TimestampMixin):
    __tablename__ = "factor_definitions"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    expression: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(50), default="custom")
    description: Mapped[Optional[str]] = mapped_column(Text)
    ic_mean: Mapped[Optional[float]] = mapped_column(Float)
    icir: Mapped[Optional[float]] = mapped_column(Float)
    rank_ic_mean: Mapped[Optional[float]] = mapped_column(Float)
    rank_icir: Mapped[Optional[float]] = mapped_column(Float)
    params: Mapped[Optional[dict]] = mapped_column(JSON)


class FactorValue(Base):
    __tablename__ = "factor_values"
    __table_args__ = (
        Index("ix_factor_values_lookup", "factor_id", "trade_date", "ts_code"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    factor_id: Mapped[int] = mapped_column(index=True)
    ts_code: Mapped[str] = mapped_column(String(20))
    trade_date: Mapped[date] = mapped_column(Date)
    value: Mapped[Optional[float]] = mapped_column(Float)
