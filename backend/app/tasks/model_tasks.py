import logging
from datetime import datetime, timezone, timedelta

TZ_SHANGHAI = timezone(timedelta(hours=8))

from sqlalchemy import select

from app.celery_app import celery_app
from app.database import SyncSessionLocal
from app.core.model_engine import ModelEngine
from app.models.model import TrainingTask

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="app.tasks.model_tasks.task_train_model")
def task_train_model(self, task_id: int):
    """训练模型"""
    logger.info(f"开始训练模型, training_task_id={task_id}, celery_task_id={self.request.id}")

    db = SyncSessionLocal()
    try:
        task = db.execute(
            select(TrainingTask).where(TrainingTask.id == task_id)
        ).scalar_one_or_none()

        if task:
            task.celery_task_id = self.request.id
            db.commit()
    finally:
        db.close()

    self.update_state(state="PROGRESS", meta={"step": "初始化模型引擎"})

    engine = ModelEngine()

    try:
        self.update_state(state="PROGRESS", meta={"step": "训练中"})
        result = engine.train_model(task_id)

        model_id = result.get("model_id")
        if model_id:
            self.update_state(state="PROGRESS", meta={"step": "生成最新预测"})
            try:
                from sqlalchemy import func as sa_func
                from app.models.stock import StockDaily
                db2 = SyncSessionLocal()
                latest_date = db2.execute(
                    select(sa_func.max(StockDaily.trade_date))
                ).scalar()
                db2.close()

                if latest_date:
                    trade_date_str = latest_date.isoformat()
                    logger.info(f"训练完成，自动预测最新交易日: model_id={model_id}, date={trade_date_str}")
                    preds = engine.predict(model_id, trade_date_str)
                    logger.info(f"自动预测完成: {len(preds)} 只股票")
                    result["auto_predict"] = {"trade_date": trade_date_str, "count": len(preds)}
            except Exception as e:
                logger.warning(f"训练后自动预测失败（不影响训练结果）: {e}")

        return {"status": "success", **result}
    except Exception as e:
        logger.error(f"模型训练失败: task_id={task_id}, error={e}")
        raise


@celery_app.task(bind=True, name="app.tasks.model_tasks.task_train_ensemble")
def task_train_ensemble(self, task_id: int):
    """训练组合模型 (TSGRU + LightGBM)"""
    logger.info(f"开始训练组合模型, training_task_id={task_id}, celery_task_id={self.request.id}")

    db = SyncSessionLocal()
    try:
        task = db.execute(
            select(TrainingTask).where(TrainingTask.id == task_id)
        ).scalar_one_or_none()
        if task:
            task.celery_task_id = self.request.id
            db.commit()
    finally:
        db.close()

    def progress_callback(step: str):
        self.update_state(state="PROGRESS", meta={"step": step})

    self.update_state(state="PROGRESS", meta={"step": "初始化组合模型引擎"})

    from app.core.ensemble_engine import EnsembleEngine
    engine = EnsembleEngine()

    try:
        result = engine.train_ensemble(task_id, progress_callback=progress_callback)

        model_id = result.get("model_id")
        if model_id:
            self.update_state(state="PROGRESS", meta={"step": "生成最新预测"})
            try:
                from sqlalchemy import func as sa_func
                from app.models.stock import StockDaily
                db2 = SyncSessionLocal()
                latest_date = db2.execute(
                    select(sa_func.max(StockDaily.trade_date))
                ).scalar()
                db2.close()

                if latest_date:
                    trade_date_str = latest_date.isoformat()
                    logger.info(f"组合模型训练完成，自动预测: model_id={model_id}, date={trade_date_str}")
                    preds = engine.predict_ensemble(model_id, trade_date_str)
                    logger.info(f"自动预测完成: {len(preds)} 只股票")
                    result["auto_predict"] = {"trade_date": trade_date_str, "count": len(preds)}
            except Exception as e:
                logger.warning(f"训练后自动预测失败（不影响训练结果）: {e}")

        return {"status": "success", **result}
    except Exception as e:
        logger.error(f"组合模型训练失败: task_id={task_id}, error={e}")
        raise


@celery_app.task(bind=True, name="app.tasks.model_tasks.task_train_walk_forward")
def task_train_walk_forward(self, task_id: int):
    """Walk-Forward 滚动窗口训练"""
    logger.info(f"开始 Walk-Forward 训练, training_task_id={task_id}, celery_task_id={self.request.id}")

    db = SyncSessionLocal()
    try:
        task = db.execute(
            select(TrainingTask).where(TrainingTask.id == task_id)
        ).scalar_one_or_none()
        if task:
            task.celery_task_id = self.request.id
            db.commit()
    finally:
        db.close()

    def progress_callback(step: str):
        self.update_state(state="PROGRESS", meta={"step": step})

    self.update_state(state="PROGRESS", meta={"step": "初始化 Walk-Forward 引擎"})

    from app.core.walk_forward_engine import WalkForwardEngine
    engine = WalkForwardEngine()

    try:
        result = engine.train_walk_forward(task_id, progress_callback=progress_callback)

        model_id = result.get("model_id")
        if model_id:
            self.update_state(state="PROGRESS", meta={"step": "生成最新预测"})
            try:
                from sqlalchemy import func as sa_func
                from app.models.stock import StockDaily
                db2 = SyncSessionLocal()
                latest_date = db2.execute(
                    select(sa_func.max(StockDaily.trade_date))
                ).scalar()
                db2.close()

                if latest_date:
                    trade_date_str = latest_date.isoformat()
                    logger.info(f"Walk-Forward 训练完成，自动预测: model_id={model_id}, date={trade_date_str}")
                    pred_engine = ModelEngine()
                    preds = pred_engine.predict(model_id, trade_date_str)
                    logger.info(f"自动预测完成: {len(preds)} 只股票")
                    result["auto_predict"] = {"trade_date": trade_date_str, "count": len(preds)}
            except Exception as e:
                logger.warning(f"训练后自动预测失败（不影响训练结果）: {e}")

        return {"status": "success", **result}
    except Exception as e:
        logger.error(f"Walk-Forward 训练失败: task_id={task_id}, error={e}")
        raise


@celery_app.task(bind=True, name="app.tasks.model_tasks.task_model_health_check")
def task_model_health_check(self, model_id: int = None):
    """模型健康检查"""
    logger.info(f"开始模型健康检查, model_id={model_id}")
    self.update_state(state="PROGRESS", meta={"step": "检查模型健康状态"})

    from app.core.health_check import check_model_health, check_all_active_models

    try:
        if model_id:
            results = [check_model_health(model_id)]
        else:
            results = check_all_active_models()

        stale_models = [r for r in results if r.get("health_status") == "stale"]

        if stale_models:
            logger.warning(f"发现 {len(stale_models)} 个衰退模型: "
                         f"{[r.get('model_name', r.get('model_id')) for r in stale_models]}")

        return {"status": "success", "results": results, "stale_count": len(stale_models)}
    except Exception as e:
        logger.error(f"模型健康检查失败: {e}")
        raise


@celery_app.task(bind=True, name="app.tasks.model_tasks.task_daily_prediction")
def task_daily_prediction(self, model_id: int, trade_date: str = None):
    """每日预测 - 自动识别单模型或组合模型"""
    if not trade_date:
        from app.core.qlib_init import ensure_qlib_init
        ensure_qlib_init()
        from qlib.data import D
        cal = D.calendar()
        if len(cal):
            trade_date = cal[-1].strftime("%Y-%m-%d")
        else:
            trade_date = datetime.now(TZ_SHANGHAI).strftime("%Y-%m-%d")

    logger.info(f"开始每日预测, model_id={model_id}, date={trade_date}")
    self.update_state(state="PROGRESS", meta={"step": "生成预测"})

    from app.models.model import ModelVersion
    db = SyncSessionLocal()
    try:
        mv = db.execute(
            select(ModelVersion).where(ModelVersion.id == model_id)
        ).scalar_one_or_none()
        is_ensemble = mv and mv.pipeline_type == "ensemble"
    finally:
        db.close()

    try:
        if is_ensemble:
            from app.core.ensemble_engine import EnsembleEngine
            engine = EnsembleEngine()
            results = engine.predict_ensemble(model_id, trade_date)
        else:
            engine = ModelEngine()
            results = engine.predict(model_id, trade_date)

        return {
            "status": "success",
            "model_id": model_id,
            "trade_date": trade_date,
            "predictions_count": len(results),
            "top10": results[:10],
        }
    except Exception as e:
        logger.error(f"每日预测失败: model_id={model_id}, error={e}")
        raise
