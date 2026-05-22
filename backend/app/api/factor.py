import logging
from datetime import date
from typing import Optional

import pandas as pd
from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.factor import FactorDefinition, FactorValue
from app.schemas.common import APIResponse

router = APIRouter()


class FactorCreate(BaseModel):
    name: str
    expression: str
    category: str = "custom"
    description: Optional[str] = None


class FactorOut(BaseModel):
    id: int
    name: str
    expression: str
    category: str
    description: Optional[str] = None
    ic_mean: Optional[float] = None
    icir: Optional[float] = None
    rank_ic_mean: Optional[float] = None
    rank_icir: Optional[float] = None

    model_config = {"from_attributes": True}


class FactorAnalyzeRequest(BaseModel):
    start_date: str = "2020-01-01"
    end_date: str = "2024-12-31"
    market: str = "csi300"


@router.get("/factors")
async def list_factors(
    category: Optional[str] = Query(None),
    sort_by: str = Query("id"),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
):
    query = select(FactorDefinition)
    count_query = select(func.count(FactorDefinition.id))

    if category:
        query = query.where(FactorDefinition.category == category)
        count_query = count_query.where(FactorDefinition.category == category)

    if sort_by == "ic":
        query = query.order_by(FactorDefinition.ic_mean.desc().nullslast())
    elif sort_by == "icir":
        query = query.order_by(FactorDefinition.icir.desc().nullslast())
    else:
        query = query.order_by(FactorDefinition.id.desc())

    total = (await db.execute(count_query)).scalar() or 0
    results = (
        await db.execute(query.offset((page - 1) * page_size).limit(page_size))
    ).scalars().all()

    return APIResponse(data={
        "items": [FactorOut.model_validate(f) for f in results],
        "total": total,
        "page": page,
        "page_size": page_size,
    })


@router.post("/factors")
async def create_factor(req: FactorCreate, db: AsyncSession = Depends(get_db)):
    existing = (
        await db.execute(select(FactorDefinition).where(FactorDefinition.name == req.name))
    ).scalar_one_or_none()
    if existing:
        return APIResponse(code=400, message=f"因子 '{req.name}' 已存在")

    factor = FactorDefinition(
        name=req.name,
        expression=req.expression,
        category=req.category,
        description=req.description,
    )
    db.add(factor)
    await db.commit()
    await db.refresh(factor)
    return APIResponse(data=FactorOut.model_validate(factor))


@router.get("/factors/builtins")
async def get_builtin_factors():
    from app.core.factor_engine import FactorEngine
    engine = FactorEngine()
    return APIResponse(data=engine.get_builtin_factors())


@router.get("/factors/{factor_id}")
async def get_factor_detail(factor_id: int, db: AsyncSession = Depends(get_db)):
    factor = (
        await db.execute(select(FactorDefinition).where(FactorDefinition.id == factor_id))
    ).scalar_one_or_none()
    if not factor:
        return APIResponse(code=404, message="因子不存在")
    return APIResponse(data=FactorOut.model_validate(factor))


@router.delete("/factors/{factor_id}")
async def delete_factor(factor_id: int, db: AsyncSession = Depends(get_db)):
    factor = (
        await db.execute(select(FactorDefinition).where(FactorDefinition.id == factor_id))
    ).scalar_one_or_none()
    if not factor:
        return APIResponse(code=404, message="因子不存在")

    await db.execute(delete(FactorValue).where(FactorValue.factor_id == factor_id))
    await db.delete(factor)
    await db.commit()
    return APIResponse(message="删除成功")


@router.post("/factors/{factor_id}/analyze")
async def analyze_factor(factor_id: int, req: FactorAnalyzeRequest, db: AsyncSession = Depends(get_db)):
    factor = (
        await db.execute(select(FactorDefinition).where(FactorDefinition.id == factor_id))
    ).scalar_one_or_none()
    if not factor:
        return APIResponse(code=404, message="因子不存在")

    from app.core.factor_engine import FactorEngine
    engine = FactorEngine()

    log = logging.getLogger(__name__)

    try:
        factor_values = engine.compute_factor(factor.expression, req.start_date, req.end_date, req.market)
        log.warning(f"[analyze] factor_values shape={factor_values.shape}, nulls={factor_values['factor'].isna().sum()}")

        returns = engine.compute_factor("Ref($close,-1)/$close-1", req.start_date, req.end_date, req.market)
        log.warning(f"[analyze] returns shape={returns.shape}, nulls={returns['factor'].isna().sum()}")

        aligned = pd.concat([factor_values["factor"], returns["factor"]], axis=1).dropna()
        log.warning(f"[analyze] aligned shape={aligned.shape}, dates={aligned.index.get_level_values(0).nunique()}")

        analysis = engine.analyze_factor(factor_values["factor"], returns["factor"])
        log.warning(f"[analyze] result keys={list(analysis.keys())}")

        if "error" not in analysis:
            factor.ic_mean = analysis.get("ic_mean")
            factor.icir = analysis.get("icir")
            factor.rank_ic_mean = analysis.get("rank_ic_mean")
            factor.rank_icir = analysis.get("rank_icir")
            await db.commit()

        return APIResponse(data=analysis)
    except Exception as e:
        log.exception(f"因子分析异常: {e}")
        return APIResponse(code=500, message=f"因子分析失败: {str(e)}")


@router.get("/factors/{factor_id}/values")
async def get_factor_values(
    factor_id: int,
    start_date: Optional[date] = Query(None),
    end_date: Optional[date] = Query(None),
    limit: int = Query(500, ge=1, le=5000),
    db: AsyncSession = Depends(get_db),
):
    query = select(FactorValue).where(FactorValue.factor_id == factor_id)
    if start_date:
        query = query.where(FactorValue.trade_date >= start_date)
    if end_date:
        query = query.where(FactorValue.trade_date <= end_date)
    query = query.order_by(FactorValue.trade_date.desc()).limit(limit)

    results = (await db.execute(query)).scalars().all()
    return APIResponse(data=[{
        "ts_code": r.ts_code,
        "trade_date": r.trade_date.isoformat(),
        "value": r.value,
    } for r in results])


@router.get("/factors/correlation")
async def get_factor_correlation(
    factor_ids: str = Query(..., description="逗号分隔的因子ID"),
    market: str = Query("csi300"),
    db: AsyncSession = Depends(get_db),
):
    ids = [int(x) for x in factor_ids.split(",") if x.strip()]
    factors = (
        await db.execute(select(FactorDefinition).where(FactorDefinition.id.in_(ids)))
    ).scalars().all()

    if len(factors) < 2:
        return APIResponse(code=400, message="至少需要 2 个因子")

    from app.core.factor_engine import FactorEngine
    engine = FactorEngine()
    expressions = [f.expression for f in factors]
    result = engine.get_factor_correlation(expressions, market=market)
    result["factor_names"] = [f.name for f in factors]
    return APIResponse(data=result)
