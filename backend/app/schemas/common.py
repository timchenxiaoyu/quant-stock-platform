from pydantic import BaseModel
from typing import Any, Generic, Optional, TypeVar
from datetime import date

T = TypeVar("T")


class APIResponse(BaseModel, Generic[T]):
    code: int = 0
    message: str = "success"
    data: Optional[T] = None


class PaginatedResponse(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    page_size: int


class DateRange(BaseModel):
    start_date: date
    end_date: date
