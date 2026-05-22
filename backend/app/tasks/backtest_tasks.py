import logging

from sqlalchemy import select

from app.celery_app import celery_app
from app.database import SyncSessionLocal
from app.core.backtest_engine import BacktestEngine
from app.models.backtest import BacktestTask

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="app.tasks.backtest_tasks.task_run_backtest")
def task_run_backtest(self, task_id: int):
    """运行回测"""
    logger.info(f"开始回测, backtest_task_id={task_id}, celery_task_id={self.request.id}")

    db = SyncSessionLocal()
    try:
        task = db.execute(
            select(BacktestTask).where(BacktestTask.id == task_id)
        ).scalar_one_or_none()

        if task:
            task.celery_task_id = self.request.id
            db.commit()
    finally:
        db.close()

    def progress_callback(step: str, progress: int = None, detail: str = None):
        meta = {"step": step}
        if progress is not None:
            meta["progress"] = progress
        if detail is not None:
            meta["detail"] = detail
        self.update_state(state="PROGRESS", meta=meta)

    progress_callback("初始化回测引擎")

    engine = BacktestEngine()

    try:
        result = engine.run_backtest(task_id, progress_callback=progress_callback)
        return {"status": "success", **result}
    except Exception as e:
        logger.error(f"回测失败: task_id={task_id}, error={e}")
        raise
