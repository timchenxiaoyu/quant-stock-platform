from datetime import datetime, timezone, timedelta

from sqlalchemy import DateTime, func, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

TZ_SHANGHAI = timezone(timedelta(hours=8))


def now_shanghai():
    return datetime.now(TZ_SHANGHAI)


class Base(DeclarativeBase):
    pass


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=text("(now() AT TIME ZONE 'Asia/Shanghai')"),
        default=now_shanghai,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=text("(now() AT TIME ZONE 'Asia/Shanghai')"),
        default=now_shanghai, onupdate=now_shanghai,
    )
