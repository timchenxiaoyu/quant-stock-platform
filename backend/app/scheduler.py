"""
APScheduler 定时任务配置
交易日自动执行：数据同步 -> 模型预测 -> 调仓 -> 信号推送
"""

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

scheduler = BackgroundScheduler(timezone="Asia/Shanghai")


def setup_scheduler():
    from app.celery_app import celery_app

    # 每个交易日 16:00 增量同步数据
    scheduler.add_job(
        lambda: celery_app.send_task("app.tasks.data_tasks.task_sync_incremental"),
        CronTrigger(day_of_week="mon-fri", hour=16, minute=0),
        id="daily_sync",
        replace_existing=True,
    )

    # 每个交易日 17:00 执行模型预测（自动查找活跃模型）
    def _send_daily_prediction():
        from app.database import SyncSessionLocal
        from app.models.model import ModelVersion
        from sqlalchemy import select
        db = SyncSessionLocal()
        try:
            active_model = db.execute(
                select(ModelVersion).where(ModelVersion.is_active == True).limit(1)
            ).scalar_one_or_none()
            if not active_model:
                active_model = db.execute(
                    select(ModelVersion).order_by(ModelVersion.id.desc()).limit(1)
                ).scalar_one_or_none()
            if active_model:
                celery_app.send_task(
                    "app.tasks.model_tasks.task_daily_prediction",
                    args=[active_model.id],
                )
        finally:
            db.close()

    scheduler.add_job(
        _send_daily_prediction,
        CronTrigger(day_of_week="mon-fri", hour=17, minute=0),
        id="daily_prediction",
        replace_existing=True,
    )

    # 每个交易日 17:30 更新持仓 + 调仓
    scheduler.add_job(
        lambda: celery_app.send_task("app.tasks.trading_tasks.task_update_positions"),
        CronTrigger(day_of_week="mon-fri", hour=17, minute=30),
        id="update_positions",
        replace_existing=True,
    )

    scheduler.add_job(
        lambda: celery_app.send_task("app.tasks.trading_tasks.task_daily_rebalance"),
        CronTrigger(day_of_week="mon-fri", hour=17, minute=45),
        id="daily_rebalance",
        replace_existing=True,
    )

    # 每周五 19:00 模型健康检查
    scheduler.add_job(
        lambda: celery_app.send_task("app.tasks.model_tasks.task_model_health_check"),
        CronTrigger(day_of_week="fri", hour=19, minute=0),
        id="weekly_health_check",
        replace_existing=True,
    )

    # 每个交易日 18:00 信号推送
    scheduler.add_job(
        lambda: celery_app.send_task("app.tasks.trading_tasks.task_daily_signal_push"),
        CronTrigger(day_of_week="mon-fri", hour=18, minute=0),
        id="daily_signal_push",
        replace_existing=True,
    )

    # 港股：工作日 17:00 增量同步（港股 16:00 收盘，约 18 点数据就绪）
    scheduler.add_job(
        lambda: celery_app.send_task("app.tasks.data_tasks.task_sync_hk_incremental"),
        CronTrigger(day_of_week="mon-fri", hour=17, minute=0),
        id="hk_daily_sync",
        replace_existing=True,
    )

    # 美股：周二~周六 06:00 增量同步（美股 T+1 日凌晨数据可用）
    scheduler.add_job(
        lambda: celery_app.send_task("app.tasks.data_tasks.task_sync_us_incremental"),
        CronTrigger(day_of_week="tue-sat", hour=6, minute=0),
        id="us_daily_sync",
        replace_existing=True,
    )

    scheduler.start()
