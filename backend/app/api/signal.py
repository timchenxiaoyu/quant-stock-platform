from typing import Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select, func, delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.signal import SignalConfig, SignalLog
from app.schemas.common import APIResponse

router = APIRouter()


class SignalConfigCreate(BaseModel):
    channel: str
    name: str
    webhook_url: Optional[str] = None
    email: Optional[str] = None
    template: Optional[str] = None
    enabled: bool = True
    params: Optional[dict] = None


class SignalConfigUpdate(BaseModel):
    name: Optional[str] = None
    webhook_url: Optional[str] = None
    email: Optional[str] = None
    template: Optional[str] = None
    enabled: Optional[bool] = None
    params: Optional[dict] = None


@router.get("/configs")
async def list_configs(db: AsyncSession = Depends(get_db)):
    results = (await db.execute(select(SignalConfig).order_by(SignalConfig.id.desc()))).scalars().all()
    return APIResponse(data=[{
        "id": c.id,
        "channel": c.channel,
        "name": c.name,
        "webhook_url": c.webhook_url,
        "email": c.email,
        "enabled": c.enabled,
        "params": c.params,
        "created_at": c.created_at.isoformat() if c.created_at else None,
    } for c in results])


@router.post("/configs")
async def create_config(req: SignalConfigCreate, db: AsyncSession = Depends(get_db)):
    config = SignalConfig(
        channel=req.channel,
        name=req.name,
        webhook_url=req.webhook_url,
        email=req.email,
        template=req.template,
        enabled=req.enabled,
        params=req.params,
    )
    db.add(config)
    await db.commit()
    await db.refresh(config)
    return APIResponse(data={"id": config.id, "name": config.name})


@router.patch("/configs/{config_id}")
async def update_config(config_id: int, req: SignalConfigUpdate, db: AsyncSession = Depends(get_db)):
    config = (
        await db.execute(select(SignalConfig).where(SignalConfig.id == config_id))
    ).scalar_one_or_none()
    if not config:
        return APIResponse(code=404, message="配置不存在")

    if req.name is not None:
        config.name = req.name
    if req.webhook_url is not None:
        config.webhook_url = req.webhook_url
    if req.email is not None:
        config.email = req.email
    if req.template is not None:
        config.template = req.template
    if req.enabled is not None:
        config.enabled = req.enabled
    if req.params is not None:
        config.params = req.params

    await db.commit()
    return APIResponse(message="更新成功")


@router.delete("/configs/{config_id}")
async def delete_config(config_id: int, db: AsyncSession = Depends(get_db)):
    await db.execute(delete(SignalLog).where(SignalLog.config_id == config_id))
    await db.execute(delete(SignalConfig).where(SignalConfig.id == config_id))
    await db.commit()
    return APIResponse(message="删除成功")


@router.post("/test/{config_id}")
async def test_push(config_id: int, db: AsyncSession = Depends(get_db)):
    config = (
        await db.execute(select(SignalConfig).where(SignalConfig.id == config_id))
    ).scalar_one_or_none()
    if not config:
        return APIResponse(code=404, message="配置不存在")

    from app.core.signal_engine import SignalEngine
    engine = SignalEngine()

    test_content = "## 测试推送\n\n这是一条测试消息，来自量化选股平台。"
    success = False

    if config.channel == "wechat":
        success = engine.send_wechat(config.webhook_url, test_content)
    elif config.channel == "email":
        success = engine.send_email(config.email, "量化选股平台 - 测试推送", test_content)
    elif config.channel == "serverchan":
        params = config.params or {}
        success = engine.send_serverchan(params.get("key", ""), "测试推送", test_content)

    return APIResponse(data={"success": success, "channel": config.channel})


@router.get("/logs")
async def get_logs(
    config_id: Optional[int] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
):
    query = select(SignalLog)
    count_query = select(func.count(SignalLog.id))

    if config_id:
        query = query.where(SignalLog.config_id == config_id)
        count_query = count_query.where(SignalLog.config_id == config_id)

    total = (await db.execute(count_query)).scalar() or 0
    logs = (
        await db.execute(
            query.order_by(SignalLog.id.desc()).offset((page - 1) * page_size).limit(page_size)
        )
    ).scalars().all()

    return APIResponse(data={
        "items": [{
            "id": l.id,
            "config_id": l.config_id,
            "signal_type": l.signal_type,
            "channel": l.channel,
            "status": l.status,
            "content": l.content[:200] if l.content else None,
            "error_message": l.error_message,
            "created_at": l.created_at.isoformat() if l.created_at else None,
        } for l in logs],
        "total": total,
    })
