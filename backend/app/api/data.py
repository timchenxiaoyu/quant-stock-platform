from datetime import date, datetime, timedelta, timezone
from uuid import uuid4
from typing import Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select, func, extract, distinct
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.stock import Stock, StockDaily, DataSyncTask
from app.schemas.common import APIResponse

router = APIRouter()
TZ_SHANGHAI = timezone(timedelta(hours=8))
STALE_SYNC_AFTER = timedelta(hours=24)


class StockOut(BaseModel):
    id: int
    ts_code: str
    symbol: str
    name: str
    area: Optional[str] = None
    industry: Optional[str] = None
    market: Optional[str] = None
    list_date: Optional[date] = None
    is_st: bool = False
    market_type: str = "CN"
    currency: str = "CNY"

    model_config = {"from_attributes": True}


class StockDailyOut(BaseModel):
    trade_date: date
    open: Optional[float] = None
    high: Optional[float] = None
    low: Optional[float] = None
    close: Optional[float] = None
    pre_close: Optional[float] = None
    pct_chg: Optional[float] = None
    volume: Optional[float] = None
    amount: Optional[float] = None
    turnover_rate: Optional[float] = None
    pe: Optional[float] = None
    pb: Optional[float] = None
    adj_factor: Optional[float] = None

    model_config = {"from_attributes": True}


@router.get("/stocks")
async def list_stocks(
    keyword: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    industry: Optional[str] = Query(None),
    market: Optional[str] = Query(None, description="市场类型: CN/HK/US"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    query = select(Stock)
    count_query = select(func.count(Stock.id))

    if market:
        query = query.where(Stock.market_type == market.upper())
        count_query = count_query.where(Stock.market_type == market.upper())

    keyword = keyword or search
    if keyword:
        query = query.where(
            (Stock.ts_code.ilike(f"%{keyword}%")) | (Stock.name.ilike(f"%{keyword}%"))
        )
        count_query = count_query.where(
            (Stock.ts_code.ilike(f"%{keyword}%")) | (Stock.name.ilike(f"%{keyword}%"))
        )
    if industry:
        query = query.where(Stock.industry == industry)
        count_query = count_query.where(Stock.industry == industry)

    total = (await db.execute(count_query)).scalar() or 0
    results = (
        await db.execute(
            query.order_by(Stock.ts_code).offset((page - 1) * page_size).limit(page_size)
        )
    ).scalars().all()

    return APIResponse(data={
        "items": [StockOut.model_validate(s) for s in results],
        "total": total,
        "page": page,
        "page_size": page_size,
    })


@router.get("/stocks/{ts_code}")
async def get_stock_detail(ts_code: str, db: AsyncSession = Depends(get_db)):
    stock = (await db.execute(select(Stock).where(Stock.ts_code == ts_code))).scalar_one_or_none()
    if not stock:
        return APIResponse(code=404, message="股票不存在")
    return APIResponse(data=StockOut.model_validate(stock))


@router.get("/stocks/{ts_code}/daily")
async def get_stock_daily(
    ts_code: str,
    start_date: Optional[date] = Query(None),
    end_date: Optional[date] = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    db: AsyncSession = Depends(get_db),
):
    query = select(StockDaily).where(StockDaily.ts_code == ts_code)
    if start_date:
        query = query.where(StockDaily.trade_date >= start_date)
    if end_date:
        query = query.where(StockDaily.trade_date <= end_date)
    query = query.order_by(StockDaily.trade_date.desc()).limit(limit)

    results = (await db.execute(query)).scalars().all()
    return APIResponse(data=[StockDailyOut.model_validate(r) for r in results])


@router.get("/market/overview")
async def market_overview(market: Optional[str] = Query("CN", description="市场类型: CN/HK/US")):
    from app.core.data_sync import TushareDataSync
    syncer = TushareDataSync()
    data = syncer.get_market_overview(market)
    return APIResponse(data=data)


@router.post("/sync/full")
async def sync_full(db: AsyncSession = Depends(get_db)):
    return await _submit_sync_task(db, "app.tasks.data_tasks.task_sync_full", "CN")


@router.post("/sync/incremental")
async def sync_incremental(db: AsyncSession = Depends(get_db)):
    return await _submit_sync_task(db, "app.tasks.data_tasks.task_sync_incremental", "CN")


@router.post("/convert-qlib")
async def convert_qlib(db: AsyncSession = Depends(get_db)):
    return await _submit_sync_task(db, "app.tasks.data_tasks.task_convert_qlib", "CN")


@router.post("/sync/financial-indicators")
async def sync_financial_indicators(db: AsyncSession = Depends(get_db)):
    """触发季度财务指标同步（fina_indicator），完成后自动重新转换 Qlib 格式"""
    return await _submit_sync_task(db, "app.tasks.data_tasks.task_sync_financial_indicators", "CN")


@router.post("/sync/index-weights")
async def sync_index_weights(db: AsyncSession = Depends(get_db)):
    """同步指数成分股权重数据（index_weight），完成后重新生成 instruments 文件"""
    return await _submit_sync_task(db, "app.tasks.data_tasks.task_sync_index_weights", "CN")


@router.get("/index-weights/count")
async def index_weights_count(db: AsyncSession = Depends(get_db)):
    """返回已缓存的指数成分股条数"""
    from app.models.stock import IndexWeight
    count = (await db.execute(select(func.count(IndexWeight.id)))).scalar() or 0
    return APIResponse(data={"count": count})


@router.get("/financial-indicators/count")
async def financial_indicators_count(db: AsyncSession = Depends(get_db)):
    """返回已同步的财务指标条数"""
    from app.models.stock import FinancialIndicator
    count = (await db.execute(select(func.count(FinancialIndicator.id)))).scalar() or 0
    return APIResponse(data={"count": count})


@router.get("/sync/status")
async def sync_status(
    market: Optional[str] = Query(None, description="市场类型: CN/HK/US，不传则返回全部"),
    db: AsyncSession = Depends(get_db),
):
    from app.models.stock import FinancialIndicator, IndexWeight

    if market:
        m = market.upper()
        daily_filter = StockDaily.market_type == m
        stock_filter = Stock.market_type == m
    else:
        daily_filter = None
        stock_filter = None

    q_latest = select(func.max(StockDaily.trade_date))
    q_earliest = select(func.min(StockDaily.trade_date))
    q_stock_count = select(func.count(Stock.id))
    q_total_records = select(func.count(StockDaily.id))

    if daily_filter is not None:
        q_latest = q_latest.where(daily_filter)
        q_earliest = q_earliest.where(daily_filter)
        q_total_records = q_total_records.where(daily_filter)
    if stock_filter is not None:
        q_stock_count = q_stock_count.where(stock_filter)

    latest_date = (await db.execute(q_latest)).scalar()
    earliest_date = (await db.execute(q_earliest)).scalar()
    stock_count = (await db.execute(q_stock_count)).scalar() or 0
    total_records = (await db.execute(q_total_records)).scalar() or 0
    fin_count = (await db.execute(select(func.count(FinancialIndicator.id)))).scalar() or 0
    idx_weight_count = (await db.execute(select(func.count(IndexWeight.id)))).scalar() or 0
    running_task = await _get_running_sync_task(db, market.upper() if market else None)

    yr = extract("year", StockDaily.trade_date).label("yr")
    yearly_q = select(
        yr,
        func.count().label("records"),
        func.count(distinct(StockDaily.ts_code)).label("stocks"),
    )
    if daily_filter is not None:
        yearly_q = yearly_q.where(daily_filter)
    yearly_rows = (await db.execute(yearly_q.group_by(yr).order_by(yr))).all()
    yearly_stats = [
        {"year": int(r.yr), "records": r.records, "stocks": r.stocks}
        for r in yearly_rows
    ]

    return APIResponse(data={
        "market": market.upper() if market else "ALL",
        "last_sync_date": latest_date.isoformat() if latest_date else None,
        "data_start_date": earliest_date.isoformat() if earliest_date else None,
        "stock_count": stock_count,
        "total_records": total_records,
        "financial_indicator_count": fin_count,
        "index_weight_count": idx_weight_count,
        "yearly_stats": yearly_stats,
        "is_syncing": running_task is not None,
        "running_task": running_task,
    })


# ==================== 港股同步端点 ====================

@router.post("/sync/hk/full")
async def sync_hk_full(db: AsyncSession = Depends(get_db)):
    """港股全量同步"""
    return await _submit_sync_task(db, "app.tasks.data_tasks.task_sync_hk_full", "HK")


@router.post("/sync/hk/incremental")
async def sync_hk_incremental(db: AsyncSession = Depends(get_db)):
    """港股增量同步"""
    return await _submit_sync_task(db, "app.tasks.data_tasks.task_sync_hk_incremental", "HK")


# ==================== 美股同步端点 ====================

@router.post("/sync/us/full")
async def sync_us_full(db: AsyncSession = Depends(get_db)):
    """美股全量同步"""
    return await _submit_sync_task(db, "app.tasks.data_tasks.task_sync_us_full", "US")


@router.post("/sync/us/incremental")
async def sync_us_incremental(db: AsyncSession = Depends(get_db)):
    """美股增量同步"""
    return await _submit_sync_task(db, "app.tasks.data_tasks.task_sync_us_incremental", "US")


# ==================== 多市场 Qlib 转换 ====================

@router.post("/convert-qlib/{market}")
async def convert_qlib_market(market: str, db: AsyncSession = Depends(get_db)):
    """按市场转换 Qlib 格式（CN/HK/US）"""
    m = market.upper()
    if m not in ("CN", "HK", "US"):
        return APIResponse(code=400, message="无效市场类型，支持: CN/HK/US")
    return await _submit_sync_task(db, "app.tasks.data_tasks.task_convert_qlib_market", m, args=[m])


async def _get_running_sync_task(db: AsyncSession, market: Optional[str]) -> Optional[dict]:
    stale_before = datetime.now(TZ_SHANGHAI) - STALE_SYNC_AFTER
    stale_query = select(DataSyncTask).where(
        DataSyncTask.status.in_(("pending", "running")),
        DataSyncTask.started_at.is_not(None),
        DataSyncTask.started_at < stale_before,
    )
    stale_tasks = (await db.execute(stale_query)).scalars().all()
    if stale_tasks:
        for stale in stale_tasks:
            stale.status = "failed"
            stale.finished_at = datetime.now(TZ_SHANGHAI)
            stale.error_message = "数据任务超时未完成，已自动标记失败"
        await db.commit()

    query = (
        select(DataSyncTask)
        .where(DataSyncTask.status.in_(("pending", "running")))
        .order_by(DataSyncTask.started_at.desc().nullslast(), DataSyncTask.id.desc())
    )
    if market:
        query = query.where(DataSyncTask.market == market)
    task = (await db.execute(query.limit(1))).scalar_one_or_none()
    if not task:
        return None
    return {
        "id": task.id,
        "task_id": task.celery_task_id,
        "task_type": task.task_type,
        "market": task.market,
        "status": task.status,
        "started_at": task.started_at.isoformat() if task.started_at else None,
    }


async def _submit_sync_task(
    db: AsyncSession,
    celery_name: str,
    market: str,
    args: Optional[list] = None,
) -> APIResponse:
    running = await _get_running_sync_task(db, market)
    if running:
        return APIResponse(code=409, message="已有数据任务正在执行", data={"running_task": running})

    task_id = uuid4().hex
    sync_task = DataSyncTask(
        celery_task_id=task_id,
        task_type=celery_name.rsplit(".", 1)[-1]
        .replace("task_sync_", "")
        .replace("task_convert_", "convert_")
        .replace("task_", ""),
        market=market,
        status="pending",
    )
    db.add(sync_task)
    await db.commit()

    from app.celery_app import celery_app
    try:
        celery_app.send_task(celery_name, args=args or [], task_id=task_id)
    except Exception as e:
        sync_task.status = "failed"
        sync_task.error_message = str(e)
        await db.commit()
        raise

    return APIResponse(data={"task_id": task_id, "status": "submitted", "market": market})
