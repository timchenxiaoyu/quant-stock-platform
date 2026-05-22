from datetime import date
from typing import Optional
import os

from fastapi import APIRouter, Body, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.model import ModelVersion, ModelPrediction, TrainingTask, TaskStatus
from app.models.stock import Stock, StockDaily
from app.schemas.common import APIResponse

router = APIRouter()


class TrainRequest(BaseModel):
    name: str
    model_type: str = "lightgbm"
    dataset: str = "Alpha158"
    market: str = "csi300"
    train_start: date
    train_end: date
    valid_start: date
    valid_end: date
    test_start: date
    test_end: date
    hyperparams: Optional[dict] = None
    label_expr: Optional[str] = None
    auto_tune: bool = False
    tune_trials: int = 30


class WalkForwardTrainRequest(BaseModel):
    name: str
    model_type: str = "lightgbm"
    dataset: str = "Alpha158"
    market: str = "csi300"
    wf_config: dict
    hyperparams: Optional[dict] = None
    label_expr: Optional[str] = None


class EnsembleTrainRequest(BaseModel):
    name: str
    market: str = "csi1000"
    train_start: date
    train_end: date
    valid_start: date
    valid_end: date
    test_start: date
    test_end: date
    stage1_hyperparams: Optional[dict] = None
    stage2_hyperparams: Optional[dict] = None
    traditional_factors: list[str] = ["momentum", "volatility", "valuation", "quality"]
    label_expr: Optional[str] = None


class RerunRequest(BaseModel):
    model_type: Optional[str] = None
    dataset: Optional[str] = None
    market: Optional[str] = None
    train_start: Optional[date] = None
    train_end: Optional[date] = None
    valid_start: Optional[date] = None
    valid_end: Optional[date] = None
    test_start: Optional[date] = None
    test_end: Optional[date] = None
    hyperparams: Optional[dict] = None
    stage1_hyperparams: Optional[dict] = None
    stage2_hyperparams: Optional[dict] = None
    traditional_factors: Optional[list[str]] = None
    label_expr: Optional[str] = None


class ModelOut(BaseModel):
    id: int
    task_id: int
    name: str
    model_type: str
    version: str
    dataset: str
    market: str
    ic: Optional[float] = None
    icir: Optional[float] = None
    rank_ic: Optional[float] = None
    rank_icir: Optional[float] = None
    annualized_return: Optional[float] = None
    max_drawdown: Optional[float] = None
    pipeline_type: Optional[str] = "single"
    is_active: bool = False
    label_expr: Optional[str] = None
    health_status: Optional[str] = "healthy"
    wf_summary: Optional[dict] = None

    model_config = {"from_attributes": True}


class PredictionOut(BaseModel):
    ts_code: str
    stock_name: Optional[str] = None
    score: float
    rank: Optional[int] = None
    industry: Optional[str] = None
    pred_close: Optional[float] = None
    latest_close: Optional[float] = None


@router.get("/models")
async def list_models(
    model_type: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    query = select(ModelVersion)
    count_query = select(func.count(ModelVersion.id))

    if model_type:
        query = query.where(ModelVersion.model_type == model_type)
        count_query = count_query.where(ModelVersion.model_type == model_type)

    total = (await db.execute(count_query)).scalar() or 0
    results = (
        await db.execute(query.order_by(ModelVersion.id.desc()).offset((page - 1) * page_size).limit(page_size))
    ).scalars().all()

    return APIResponse(data={
        "items": [ModelOut.model_validate(m) for m in results],
        "total": total,
        "page": page,
        "page_size": page_size,
    })


@router.get("/models/{model_id}")
async def get_model_detail(model_id: int, db: AsyncSession = Depends(get_db)):
    model = (await db.execute(select(ModelVersion).where(ModelVersion.id == model_id))).scalar_one_or_none()
    if not model:
        return APIResponse(code=404, message="模型不存在")

    data = ModelOut.model_validate(model)
    return APIResponse(data={
        **data.model_dump(),
        "feature_importance": model.feature_importance,
        "artifact_path": model.artifact_path,
    })


@router.post("/train")
async def submit_training(req: TrainRequest, db: AsyncSession = Depends(get_db)):
    task = TrainingTask(
        name=req.name,
        model_type=req.model_type,
        dataset=req.dataset,
        market=req.market,
        train_start=req.train_start,
        train_end=req.train_end,
        valid_start=req.valid_start,
        valid_end=req.valid_end,
        test_start=req.test_start,
        test_end=req.test_end,
        hyperparams=req.hyperparams,
        label_expr=req.label_expr,
        auto_tune=req.auto_tune,
        tune_trials=req.tune_trials if req.auto_tune else None,
        status="pending",
    )
    db.add(task)
    await db.commit()
    await db.refresh(task)

    from app.celery_app import celery_app
    celery_task = celery_app.send_task("app.tasks.model_tasks.task_train_model", args=[task.id])

    task.celery_task_id = celery_task.id
    await db.commit()

    return APIResponse(data={"task_id": task.id, "celery_task_id": celery_task.id, "status": "submitted"})


@router.post("/train/walk-forward")
async def submit_walk_forward_training(req: WalkForwardTrainRequest, db: AsyncSession = Depends(get_db)):
    wf_config = req.wf_config
    windows_preview = []
    try:
        from app.core.walk_forward_engine import WalkForwardEngine
        windows_preview = WalkForwardEngine.generate_windows(wf_config)
    except Exception:
        pass

    first_w = windows_preview[0] if windows_preview else {}
    last_w = windows_preview[-1] if windows_preview else {}

    def _parse_date(s):
        from datetime import date as _date
        if isinstance(s, _date):
            return s
        return _date.fromisoformat(str(s)) if s else None

    task = TrainingTask(
        name=req.name,
        model_type=req.model_type,
        dataset=req.dataset,
        market=req.market,
        train_start=_parse_date(first_w.get("train_start", wf_config.get("total_start"))),
        train_end=_parse_date(last_w.get("train_end", wf_config.get("total_end"))),
        valid_start=_parse_date(first_w.get("valid_start", wf_config.get("total_start"))),
        valid_end=_parse_date(last_w.get("valid_end", wf_config.get("total_end"))),
        test_start=_parse_date(first_w.get("test_start", wf_config.get("total_start"))),
        test_end=_parse_date(last_w.get("test_end", wf_config.get("total_end"))),
        hyperparams=req.hyperparams,
        label_expr=req.label_expr,
        train_mode="walk_forward",
        wf_config=wf_config,
        status="pending",
    )
    db.add(task)
    await db.commit()
    await db.refresh(task)

    from app.celery_app import celery_app
    celery_task = celery_app.send_task("app.tasks.model_tasks.task_train_walk_forward", args=[task.id])

    task.celery_task_id = celery_task.id
    await db.commit()

    return APIResponse(data={
        "task_id": task.id,
        "celery_task_id": celery_task.id,
        "status": "submitted",
        "n_windows": len(windows_preview),
    })


@router.post("/train/walk-forward/preview")
async def preview_walk_forward_windows(wf_config: dict = Body(...)):
    try:
        from app.core.walk_forward_engine import WalkForwardEngine
        windows = WalkForwardEngine.generate_windows(wf_config)
        return APIResponse(data={"windows": windows, "n_windows": len(windows)})
    except Exception as e:
        return APIResponse(code=400, message=str(e))


@router.get("/models/health")
async def check_models_health(db: AsyncSession = Depends(get_db)):
    from app.celery_app import celery_app
    celery_task = celery_app.send_task("app.tasks.model_tasks.task_model_health_check")
    return APIResponse(data={"celery_task_id": celery_task.id, "status": "submitted"})


@router.get("/models/{model_id}/health")
async def get_model_health(model_id: int, db: AsyncSession = Depends(get_db)):
    model = (await db.execute(select(ModelVersion).where(ModelVersion.id == model_id))).scalar_one_or_none()
    if not model:
        return APIResponse(code=404, message="模型不存在")
    return APIResponse(data={
        "model_id": model.id,
        "health_status": model.health_status,
        "health_checked_at": model.health_checked_at.isoformat() if model.health_checked_at else None,
    })


@router.post("/train/ensemble")
async def submit_ensemble_training(req: EnsembleTrainRequest, db: AsyncSession = Depends(get_db)):
    pipeline_config = {
        "type": "tsgru_lgb",
        "stage1": {"model_type": "tsgru", "hyperparams": req.stage1_hyperparams},
        "stage2": {"model_type": "lightgbm", "hyperparams": req.stage2_hyperparams},
        "traditional_factors": req.traditional_factors,
    }
    task = TrainingTask(
        name=req.name,
        model_type="tsgru_lgb",
        dataset="Alpha360",
        market=req.market,
        train_start=req.train_start,
        train_end=req.train_end,
        valid_start=req.valid_start,
        valid_end=req.valid_end,
        test_start=req.test_start,
        test_end=req.test_end,
        pipeline_config=pipeline_config,
        label_expr=req.label_expr,
        status="pending",
    )
    db.add(task)
    await db.commit()
    await db.refresh(task)

    from app.celery_app import celery_app
    celery_task = celery_app.send_task("app.tasks.model_tasks.task_train_ensemble", args=[task.id])

    task.celery_task_id = celery_task.id
    await db.commit()

    return APIResponse(data={"task_id": task.id, "celery_task_id": celery_task.id, "status": "submitted"})


@router.get("/train/{task_id}/status")
async def get_train_status(task_id: int, db: AsyncSession = Depends(get_db)):
    task = (await db.execute(select(TrainingTask).where(TrainingTask.id == task_id))).scalar_one_or_none()
    if not task:
        return APIResponse(code=404, message="训练任务不存在")

    data = {
        "task_id": task.id,
        "name": task.name,
        "model_type": task.model_type,
        "dataset": task.dataset,
        "market": task.market,
        "status": task.status,
        "hyperparams": task.hyperparams,
        "pipeline_config": task.pipeline_config,
        "label_expr": task.label_expr,
        "auto_tune": task.auto_tune,
        "tune_trials": task.tune_trials,
        "train_mode": task.train_mode or "single",
        "wf_config": task.wf_config,
        "train_start": task.train_start.isoformat() if task.train_start else None,
        "train_end": task.train_end.isoformat() if task.train_end else None,
        "valid_start": task.valid_start.isoformat() if task.valid_start else None,
        "valid_end": task.valid_end.isoformat() if task.valid_end else None,
        "test_start": task.test_start.isoformat() if task.test_start else None,
        "test_end": task.test_end.isoformat() if task.test_end else None,
        "error_message": task.error_message,
        "created_at": task.created_at.isoformat() if task.created_at else None,
        "updated_at": task.updated_at.isoformat() if task.updated_at else None,
        "celery_progress": None,
        "model_version": None,
        "training_log": task.training_log,
    }

    if task.celery_task_id:
        try:
            from celery.result import AsyncResult
            from app.celery_app import celery_app as _celery
            result = AsyncResult(task.celery_task_id, app=_celery)
            meta = result.info if isinstance(result.info, dict) else {}
            data["celery_progress"] = {
                "state": result.state,
                "step": meta.get("step"),
            }
        except Exception:
            pass

    model = (await db.execute(
        select(ModelVersion).where(ModelVersion.task_id == task_id).order_by(ModelVersion.id.desc()).limit(1)
    )).scalar_one_or_none()
    if model:
        import math

        def _safe(v):
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                return None
            return v

        data["model_version"] = {
            "id": model.id,
            "name": model.name,
            "version": model.version,
            "ic": _safe(model.ic),
            "icir": _safe(model.icir),
            "rank_ic": _safe(model.rank_ic),
            "rank_icir": _safe(model.rank_icir),
            "annualized_return": _safe(model.annualized_return),
            "max_drawdown": _safe(model.max_drawdown),
            "sharpe_ratio": _safe(model.sharpe_ratio),
            "artifact_path": model.artifact_path,
            "pipeline_type": model.pipeline_type,
            "stage1_metrics": model.stage1_metrics,
            "is_active": model.is_active,
            "label_expr": model.label_expr,
            "wf_summary": model.wf_summary,
            "health_status": model.health_status,
        }

    return APIResponse(data=data)


@router.post("/train/{task_id}/rerun")
async def rerun_training(task_id: int, req: Optional[RerunRequest] = Body(None), db: AsyncSession = Depends(get_db)):
    task = (await db.execute(select(TrainingTask).where(TrainingTask.id == task_id))).scalar_one_or_none()
    if not task:
        return APIResponse(code=404, message="训练任务不存在")

    if task.status in ("running", "pending"):
        return APIResponse(code=400, message="任务正在运行或排队中，无法重新执行")

    if req:
        for field in ("model_type", "dataset", "market", "train_start", "train_end",
                      "valid_start", "valid_end", "test_start", "test_end", "hyperparams",
                      "label_expr"):
            value = getattr(req, field, None)
            if value is not None:
                setattr(task, field, value)
        if task.pipeline_config and (req.stage1_hyperparams or req.stage2_hyperparams or req.traditional_factors):
            config = dict(task.pipeline_config)
            if req.stage1_hyperparams is not None:
                config["stage1_hyperparams"] = req.stage1_hyperparams
            if req.stage2_hyperparams is not None:
                config["stage2_hyperparams"] = req.stage2_hyperparams
            if req.traditional_factors is not None:
                config["traditional_factors"] = req.traditional_factors
            task.pipeline_config = config

    task.status = "pending"
    task.error_message = None
    task.celery_task_id = None
    task.training_log = None
    await db.commit()

    from app.celery_app import celery_app
    if task.model_type == "tsgru_lgb":
        celery_task = celery_app.send_task("app.tasks.model_tasks.task_train_ensemble", args=[task.id])
    elif task.train_mode == "walk_forward":
        celery_task = celery_app.send_task("app.tasks.model_tasks.task_train_walk_forward", args=[task.id])
    else:
        celery_task = celery_app.send_task("app.tasks.model_tasks.task_train_model", args=[task.id])

    task.celery_task_id = celery_task.id
    await db.commit()

    return APIResponse(data={"task_id": task.id, "celery_task_id": celery_task.id, "status": "submitted"})


@router.post("/train/{task_id}/cancel")
async def cancel_training_task(task_id: int, db: AsyncSession = Depends(get_db)):
    """终止运行中的训练任务（保留记录，尝试保存当前最优模型）"""
    task = (await db.execute(select(TrainingTask).where(TrainingTask.id == task_id))).scalar_one_or_none()
    if not task:
        return APIResponse(code=404, message="训练任务不存在")

    if task.status not in ("pending", "running"):
        return APIResponse(code=400, message=f"任务状态为 {task.status}，无法终止")

    if task.celery_task_id:
        try:
            from app.celery_app import celery_app
            celery_app.control.revoke(task.celery_task_id, terminate=True, signal="SIGTERM")
        except Exception:
            pass

    task.status = TaskStatus.CANCELLED
    await db.commit()

    return APIResponse(message="训练任务已终止")


@router.delete("/train/{task_id}")
async def delete_training_task(task_id: int, db: AsyncSession = Depends(get_db)):
    task = (await db.execute(select(TrainingTask).where(TrainingTask.id == task_id))).scalar_one_or_none()
    if not task:
        return APIResponse(code=404, message="训练任务不存在")

    if task.celery_task_id and task.status in ("pending", "running"):
        try:
            from app.celery_app import celery_app
            celery_app.control.revoke(task.celery_task_id, terminate=True, signal="SIGKILL")
        except Exception:
            pass

    await db.delete(task)
    await db.commit()

    return APIResponse(message="训练任务已删除")


@router.get("/trains")
async def list_training_tasks(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    total = (await db.execute(select(func.count(TrainingTask.id)))).scalar() or 0
    results = (
        await db.execute(
            select(TrainingTask).order_by(TrainingTask.id.desc()).offset((page - 1) * page_size).limit(page_size)
        )
    ).scalars().all()

    return APIResponse(data={
        "items": [{
            "id": t.id,
            "name": t.name,
            "model_type": t.model_type,
            "dataset": t.dataset,
            "market": t.market,
            "status": t.status,
            "train_start": t.train_start.isoformat() if t.train_start else None,
            "train_end": t.train_end.isoformat() if t.train_end else None,
            "valid_start": t.valid_start.isoformat() if t.valid_start else None,
            "valid_end": t.valid_end.isoformat() if t.valid_end else None,
            "test_start": t.test_start.isoformat() if t.test_start else None,
            "test_end": t.test_end.isoformat() if t.test_end else None,
            "hyperparams": t.hyperparams,
            "pipeline_config": t.pipeline_config,
            "label_expr": t.label_expr,
            "auto_tune": t.auto_tune,
            "train_mode": t.train_mode or "single",
            "wf_config": t.wf_config,
            "error_message": t.error_message,
            "created_at": t.created_at.isoformat() if t.created_at else None,
        } for t in results],
        "total": total,
        "page": page,
        "page_size": page_size,
    })


class PredictRequest(BaseModel):
    trade_date: Optional[str] = None


@router.post("/models/{model_id}/predict")
async def trigger_prediction(
    model_id: int,
    req: PredictRequest = PredictRequest(),
    db: AsyncSession = Depends(get_db),
):
    model = (await db.execute(select(ModelVersion).where(ModelVersion.id == model_id))).scalar_one_or_none()
    if not model:
        return APIResponse(code=404, message="模型不存在")

    from app.tasks.model_tasks import task_daily_prediction
    result = task_daily_prediction.delay(model_id, req.trade_date)
    return APIResponse(data={"celery_task_id": result.id, "model_id": model_id, "message": "预测任务已提交"})


@router.get("/models/{model_id}/predictions")
async def get_predictions(
    model_id: int,
    trade_date: Optional[date] = Query(None),
    top_n: int = Query(50, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
):
    query = select(ModelPrediction).where(ModelPrediction.model_id == model_id)

    if trade_date:
        query = query.where(ModelPrediction.trade_date == trade_date)
    else:
        latest_date = (
            await db.execute(
                select(func.max(ModelPrediction.trade_date)).where(ModelPrediction.model_id == model_id)
            )
        ).scalar()
        if latest_date:
            query = query.where(ModelPrediction.trade_date == latest_date)

    query = query.order_by(ModelPrediction.rank).limit(top_n)
    predictions = (await db.execute(query)).scalars().all()

    results = []
    for p in predictions:
        stock = (await db.execute(select(Stock).where(Stock.ts_code == p.ts_code))).scalar_one_or_none()
        pred_daily = (await db.execute(
            select(StockDaily).where(StockDaily.ts_code == p.ts_code, StockDaily.trade_date == p.trade_date)
        )).scalar_one_or_none()
        latest_daily = (await db.execute(
            select(StockDaily).where(StockDaily.ts_code == p.ts_code).order_by(StockDaily.trade_date.desc()).limit(1)
        )).scalar_one_or_none()
        results.append(PredictionOut(
            ts_code=p.ts_code,
            stock_name=stock.name if stock else None,
            score=p.score,
            rank=p.rank,
            industry=stock.industry if stock else None,
            pred_close=pred_daily.close if pred_daily else None,
            latest_close=latest_daily.close if latest_daily else None,
        ))

    return APIResponse(data={"items": [r.model_dump() for r in results], "trade_date": predictions[0].trade_date.isoformat() if predictions else None})


@router.get("/predictions/latest")
async def get_latest_predictions(
    top_n: int = Query(10, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    active_model = (
        await db.execute(select(ModelVersion).where(ModelVersion.is_active == True).limit(1))
    ).scalar_one_or_none()

    if not active_model:
        active_model = (
            await db.execute(select(ModelVersion).order_by(ModelVersion.id.desc()).limit(1))
        ).scalar_one_or_none()

    if not active_model:
        return APIResponse(data={"items": [], "model_id": None, "trade_date": None})

    latest_date = (
        await db.execute(
            select(func.max(ModelPrediction.trade_date)).where(ModelPrediction.model_id == active_model.id)
        )
    ).scalar()

    if not latest_date:
        return APIResponse(data={"items": [], "model_id": active_model.id, "trade_date": None})

    predictions = (
        await db.execute(
            select(ModelPrediction).where(
                ModelPrediction.model_id == active_model.id,
                ModelPrediction.trade_date == latest_date,
            ).order_by(ModelPrediction.rank).limit(top_n)
        )
    ).scalars().all()

    results = []
    for p in predictions:
        stock = (await db.execute(select(Stock).where(Stock.ts_code == p.ts_code))).scalar_one_or_none()
        results.append({
            "ts_code": p.ts_code,
            "stock_name": stock.name if stock else None,
            "score": p.score,
            "rank": p.rank,
            "industry": stock.industry if stock else None,
        })

    return APIResponse(data={
        "items": results,
        "model_id": active_model.id,
        "model_name": active_model.name,
        "trade_date": latest_date.isoformat(),
    })


class BlendRequest(BaseModel):
    model_ids: list[int]
    trade_date: str
    method: str = "ic_weighted"


class VoteRequest(BaseModel):
    model_ids: list[int]
    trade_date: str
    top_n: int = 50


@router.post("/models/blend")
async def blend_predictions(req: BlendRequest):
    from app.core.ensemble_engine import EnsembleEngine
    engine = EnsembleEngine()
    try:
        results = engine.blend_models(req.model_ids, req.trade_date, method=req.method)
        return APIResponse(data={"items": results[:100], "total": len(results), "method": req.method})
    except Exception as e:
        return APIResponse(code=500, message=str(e))


@router.post("/models/vote")
async def vote_predictions(req: VoteRequest):
    from app.core.ensemble_engine import EnsembleEngine
    engine = EnsembleEngine()
    try:
        results = engine.vote_models(req.model_ids, req.trade_date, top_n=req.top_n)
        return APIResponse(data={"items": results, "total": len(results)})
    except Exception as e:
        return APIResponse(code=500, message=str(e))


@router.delete("/models/{model_id}")
async def delete_model(model_id: int, db: AsyncSession = Depends(get_db)):
    model = (await db.execute(select(ModelVersion).where(ModelVersion.id == model_id))).scalar_one_or_none()
    if not model:
        return APIResponse(code=404, message="模型不存在")

    if model.is_active:
        return APIResponse(code=400, message="活跃模型不能删除，请先激活其他模型")

    if model.artifact_path:
        try:
            if os.path.isfile(model.artifact_path):
                os.remove(model.artifact_path)
        except OSError:
            pass

    await db.execute(
        select(ModelPrediction).where(ModelPrediction.model_id == model_id)
    )
    await db.execute(
        ModelPrediction.__table__.delete().where(ModelPrediction.model_id == model_id)
    )

    await db.delete(model)
    await db.commit()

    return APIResponse(message="模型已删除，本地文件已清理")


@router.post("/models/{model_id}/activate")
async def activate_model(model_id: int, db: AsyncSession = Depends(get_db)):
    model = (await db.execute(select(ModelVersion).where(ModelVersion.id == model_id))).scalar_one_or_none()
    if not model:
        return APIResponse(code=404, message="模型不存在")

    all_models = (await db.execute(select(ModelVersion).where(ModelVersion.is_active == True))).scalars().all()
    for m in all_models:
        m.is_active = False

    model.is_active = True
    await db.commit()
    return APIResponse(message=f"已设置模型 {model.name} 为活跃模型")
