from typing import Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.trading import TradingAccount, Position, TradeOrder, NetValueRecord
from app.schemas.common import APIResponse

router = APIRouter()


class AccountCreate(BaseModel):
    name: str
    model_id: int
    initial_cash: float = 1000000.0
    topk: int = 10
    max_stock_weight: float = 0.15
    rebalance_freq: str = "day"


class AccountUpdate(BaseModel):
    is_active: Optional[bool] = None
    topk: Optional[int] = None
    max_stock_weight: Optional[float] = None


@router.post("/accounts")
async def create_account(req: AccountCreate, db: AsyncSession = Depends(get_db)):
    account = TradingAccount(
        name=req.name,
        model_id=req.model_id,
        initial_cash=req.initial_cash,
        current_cash=req.initial_cash,
        total_assets=req.initial_cash,
        topk=req.topk,
        max_stock_weight=req.max_stock_weight,
        rebalance_freq=req.rebalance_freq,
    )
    db.add(account)
    await db.commit()
    await db.refresh(account)

    return APIResponse(data={
        "id": account.id,
        "name": account.name,
        "initial_cash": account.initial_cash,
    })


@router.get("/accounts")
async def list_accounts(db: AsyncSession = Depends(get_db)):
    results = (await db.execute(select(TradingAccount).order_by(TradingAccount.id.desc()))).scalars().all()
    return APIResponse(data=[{
        "id": a.id,
        "name": a.name,
        "model_id": a.model_id,
        "initial_cash": a.initial_cash,
        "current_cash": a.current_cash,
        "total_assets": a.total_assets,
        "total_pnl": a.total_pnl,
        "total_pnl_pct": a.total_pnl_pct,
        "topk": a.topk,
        "is_active": a.is_active,
        "created_at": a.created_at.isoformat() if a.created_at else None,
    } for a in results])


@router.get("/accounts/{account_id}")
async def get_account_detail(account_id: int, db: AsyncSession = Depends(get_db)):
    account = (
        await db.execute(select(TradingAccount).where(TradingAccount.id == account_id))
    ).scalar_one_or_none()
    if not account:
        return APIResponse(code=404, message="账户不存在")

    positions = (
        await db.execute(
            select(Position).where(Position.account_id == account_id, Position.volume > 0)
        )
    ).scalars().all()

    return APIResponse(data={
        "id": account.id,
        "name": account.name,
        "model_id": account.model_id,
        "initial_cash": account.initial_cash,
        "current_cash": account.current_cash,
        "total_assets": account.total_assets,
        "total_pnl": account.total_pnl,
        "total_pnl_pct": account.total_pnl_pct,
        "topk": account.topk,
        "max_stock_weight": account.max_stock_weight,
        "is_active": account.is_active,
        "positions": [{
            "ts_code": p.ts_code,
            "stock_name": p.stock_name,
            "volume": p.volume,
            "cost_price": p.cost_price,
            "current_price": p.current_price,
            "market_value": p.market_value,
            "pnl": p.pnl,
            "pnl_pct": p.pnl_pct,
            "weight": p.weight,
        } for p in positions],
    })


@router.get("/accounts/{account_id}/positions")
async def get_positions(account_id: int, db: AsyncSession = Depends(get_db)):
    positions = (
        await db.execute(
            select(Position).where(Position.account_id == account_id, Position.volume > 0)
        )
    ).scalars().all()

    return APIResponse(data=[{
        "ts_code": p.ts_code,
        "stock_name": p.stock_name,
        "volume": p.volume,
        "cost_price": p.cost_price,
        "current_price": p.current_price,
        "market_value": p.market_value,
        "pnl": p.pnl,
        "pnl_pct": p.pnl_pct,
        "weight": p.weight,
    } for p in positions])


@router.get("/accounts/{account_id}/orders")
async def get_orders(
    account_id: int,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
):
    total = (
        await db.execute(select(func.count(TradeOrder.id)).where(TradeOrder.account_id == account_id))
    ).scalar() or 0

    orders = (
        await db.execute(
            select(TradeOrder)
            .where(TradeOrder.account_id == account_id)
            .order_by(TradeOrder.trade_date.desc(), TradeOrder.id.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
    ).scalars().all()

    return APIResponse(data={
        "items": [{
            "id": o.id,
            "ts_code": o.ts_code,
            "trade_date": o.trade_date.isoformat(),
            "direction": o.direction,
            "price": o.price,
            "volume": o.volume,
            "amount": o.amount,
            "commission": o.commission,
            "status": o.status,
            "reason": o.reason,
        } for o in orders],
        "total": total,
    })


@router.get("/accounts/{account_id}/nav")
async def get_account_nav(account_id: int, db: AsyncSession = Depends(get_db)):
    records = (
        await db.execute(
            select(NetValueRecord)
            .where(NetValueRecord.account_id == account_id)
            .order_by(NetValueRecord.trade_date)
        )
    ).scalars().all()

    return APIResponse(data=[{
        "trade_date": r.trade_date.isoformat(),
        "net_value": r.net_value,
        "total_assets": r.total_assets,
        "daily_return": r.daily_return,
    } for r in records])


@router.post("/accounts/{account_id}/rebalance")
async def trigger_rebalance(account_id: int):
    from app.celery_app import celery_app
    task = celery_app.send_task("app.tasks.trading_tasks.task_daily_rebalance", args=[account_id])
    return APIResponse(data={"task_id": task.id, "status": "submitted"})


@router.patch("/accounts/{account_id}")
async def update_account(account_id: int, req: AccountUpdate, db: AsyncSession = Depends(get_db)):
    account = (
        await db.execute(select(TradingAccount).where(TradingAccount.id == account_id))
    ).scalar_one_or_none()
    if not account:
        return APIResponse(code=404, message="账户不存在")

    if req.is_active is not None:
        account.is_active = req.is_active
    if req.topk is not None:
        account.topk = req.topk
    if req.max_stock_weight is not None:
        account.max_stock_weight = req.max_stock_weight

    await db.commit()
    return APIResponse(message="更新成功")
