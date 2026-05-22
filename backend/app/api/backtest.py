from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.backtest import BacktestTask, BacktestResult, BacktestTrade
from app.models.model import ModelVersion
from app.models.stock import Stock
from app.schemas.common import APIResponse

router = APIRouter()


class BacktestRunRequest(BaseModel):
    name: str
    model_id: int
    strategy_type: str = "topk"
    market: str = "csi300"
    benchmark: str = "SH000300"
    start_date: date
    end_date: date
    topk: int = 30
    n_drop: Optional[int] = None
    rebalance_freq: str = "day"
    commission_rate: float = 0.0005
    slippage: float = 0.001
    stamp_duty: float = 0.001
    n_groups: int = 5
    regenerate_predictions: bool = False


@router.post("/run")
async def run_backtest(req: BacktestRunRequest, db: AsyncSession = Depends(get_db)):
    task = BacktestTask(
        name=req.name,
        model_id=req.model_id,
        strategy_type=req.strategy_type,
        market=req.market,
        benchmark=req.benchmark,
        start_date=req.start_date,
        end_date=req.end_date,
        topk=req.topk,
        n_drop=req.n_drop,
        rebalance_freq=req.rebalance_freq,
        commission_rate=req.commission_rate,
        slippage=req.slippage,
        stamp_duty=req.stamp_duty,
        extra_params={"n_groups": req.n_groups, "regenerate_predictions": req.regenerate_predictions},
        status="pending",
    )
    db.add(task)
    await db.commit()
    await db.refresh(task)

    from app.celery_app import celery_app
    celery_task = celery_app.send_task("app.tasks.backtest_tasks.task_run_backtest", args=[task.id])
    task.celery_task_id = celery_task.id
    await db.commit()

    return APIResponse(data={"task_id": task.id, "status": "submitted"})


@router.get("/tasks")
async def list_backtest_tasks(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    total = (await db.execute(select(func.count(BacktestTask.id)))).scalar() or 0
    results = (
        await db.execute(
            select(BacktestTask).order_by(BacktestTask.id.desc()).offset((page - 1) * page_size).limit(page_size)
        )
    ).scalars().all()

    model_ids = list({t.model_id for t in results if t.model_id})
    model_name_map: dict[int, str] = {}
    if model_ids:
        models = (await db.execute(
            select(ModelVersion.id, ModelVersion.name).where(ModelVersion.id.in_(model_ids))
        )).all()
        model_name_map = {m.id: m.name for m in models}

    return APIResponse(data={
        "items": [{
            "id": t.id,
            "name": t.name,
            "model_id": t.model_id,
            "model_name": model_name_map.get(t.model_id, ""),
            "strategy_type": t.strategy_type,
            "market": t.market,
            "benchmark": t.benchmark,
            "start_date": t.start_date.isoformat(),
            "end_date": t.end_date.isoformat(),
            "topk": t.topk,
            "status": t.status,
            "created_at": t.created_at.isoformat() if t.created_at else None,
        } for t in results],
        "total": total,
        "page": page,
        "page_size": page_size,
    })


@router.get("/tasks/{task_id}")
async def get_backtest_detail(task_id: int, db: AsyncSession = Depends(get_db)):
    task = (await db.execute(select(BacktestTask).where(BacktestTask.id == task_id))).scalar_one_or_none()
    if not task:
        return APIResponse(code=404, message="回测任务不存在")

    result = (await db.execute(select(BacktestResult).where(BacktestResult.task_id == task_id))).scalar_one_or_none()

    model = (await db.execute(
        select(ModelVersion.name).where(ModelVersion.id == task.model_id)
    )).scalar_one_or_none()

    data = {
        "id": task.id,
        "name": task.name,
        "model_id": task.model_id,
        "model_name": model or "",
        "strategy_type": task.strategy_type,
        "market": task.market,
        "benchmark": task.benchmark,
        "start_date": task.start_date.isoformat(),
        "end_date": task.end_date.isoformat(),
        "topk": task.topk,
        "rebalance_freq": task.rebalance_freq,
        "commission_rate": task.commission_rate,
        "status": task.status,
        "error_message": task.error_message,
    }

    if result:
        data["result"] = {
            "annualized_return": result.annualized_return,
            "benchmark_return": result.benchmark_return,
            "excess_return": result.excess_return,
            "max_drawdown": result.max_drawdown,
            "sharpe_ratio": result.sharpe_ratio,
            "information_ratio": result.information_ratio,
            "calmar_ratio": result.calmar_ratio,
            "win_rate": result.win_rate,
            "turnover": result.turnover,
            "monthly_returns": result.monthly_returns,
        }

    return APIResponse(data=data)


@router.get("/tasks/{task_id}/trades")
async def get_backtest_trades(
    task_id: int,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=5000),
    db: AsyncSession = Depends(get_db),
):
    total = (
        await db.execute(select(func.count(BacktestTrade.id)).where(BacktestTrade.task_id == task_id))
    ).scalar() or 0

    trades = (
        await db.execute(
            select(BacktestTrade)
            .where(BacktestTrade.task_id == task_id)
            .order_by(BacktestTrade.trade_date.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).scalars().all()

    ts_codes = list({t.ts_code for t in trades if t.ts_code})
    stock_name_map: dict[str, str] = {}
    if ts_codes:
        stocks = (await db.execute(
            select(Stock.ts_code, Stock.name).where(Stock.ts_code.in_(ts_codes))
        )).all()
        stock_name_map = {s.ts_code: s.name for s in stocks}

    return APIResponse(data={
        "items": [{
            "trade_date": t.trade_date.isoformat(),
            "ts_code": t.ts_code,
            "stock_name": stock_name_map.get(t.ts_code, ""),
            "direction": t.direction,
            "price": t.price,
            "volume": t.volume,
            "amount": t.amount,
            "commission": t.commission,
        } for t in trades],
        "total": total,
    })


@router.get("/tasks/{task_id}/nav")
async def get_backtest_nav(task_id: int, db: AsyncSession = Depends(get_db)):
    result = (await db.execute(select(BacktestResult).where(BacktestResult.task_id == task_id))).scalar_one_or_none()
    if not result:
        return APIResponse(code=404, message="回测结果不存在")
    return APIResponse(data={
        "nav_data": result.nav_data,
        "benchmark_nav_data": getattr(result, "benchmark_nav_data", None) or {},
        "daily_returns": result.daily_returns,
        "group_nav_data": getattr(result, "group_nav_data", None) or {},
    })


@router.get("/tasks/{task_id}/progress")
async def get_backtest_progress(task_id: int, db: AsyncSession = Depends(get_db)):
    task = (await db.execute(select(BacktestTask).where(BacktestTask.id == task_id))).scalar_one_or_none()
    if not task:
        return APIResponse(code=404, message="回测任务不存在")

    progress_info = {
        "status": task.status,
        "error_message": task.error_message,
        "celery_task_id": task.celery_task_id,
        "step": None,
        "progress": None,
        "detail": None,
    }

    if task.celery_task_id and task.status in ("pending", "running"):
        try:
            from app.celery_app import celery_app
            result = celery_app.AsyncResult(task.celery_task_id)
            if result.state == "PROGRESS" and isinstance(result.info, dict):
                progress_info["step"] = result.info.get("step")
                progress_info["progress"] = result.info.get("progress")
                progress_info["detail"] = result.info.get("detail")
            elif result.state == "PENDING":
                progress_info["step"] = "排队等待中"
            elif result.state == "STARTED":
                progress_info["step"] = "任务已启动"
            elif result.state == "FAILURE":
                progress_info["step"] = "执行失败"
                progress_info["error_message"] = str(result.info) if result.info else task.error_message
        except Exception:
            pass

    return APIResponse(data=progress_info)


@router.delete("/tasks/{task_id}")
async def delete_backtest(task_id: int, db: AsyncSession = Depends(get_db)):
    await db.execute(delete(BacktestTrade).where(BacktestTrade.task_id == task_id))
    await db.execute(delete(BacktestResult).where(BacktestResult.task_id == task_id))
    await db.execute(delete(BacktestTask).where(BacktestTask.id == task_id))
    await db.commit()
    return APIResponse(message="删除成功")
