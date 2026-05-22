import logging

from sqlalchemy import select

from app.celery_app import celery_app
from app.database import SyncSessionLocal
from app.core.trading_engine import TradingEngine
from app.core.signal_engine import SignalEngine
from app.models.trading import TradingAccount
from app.models.signal import SignalConfig

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, name="app.tasks.trading_tasks.task_daily_rebalance")
def task_daily_rebalance(self, account_id: int):
    """每日调仓"""
    logger.info(f"开始每日调仓, account_id={account_id}")
    self.update_state(state="PROGRESS", meta={"step": "执行调仓"})

    engine = TradingEngine()

    try:
        result = engine.rebalance(account_id)
        self.update_state(state="PROGRESS", meta={"step": "更新持仓"})
        engine.update_positions(account_id)
        engine.calculate_nav(account_id)

        return {"status": "success", **result}
    except Exception as e:
        logger.error(f"每日调仓失败: account_id={account_id}, error={e}")
        raise


@celery_app.task(bind=True, name="app.tasks.trading_tasks.task_update_positions")
def task_update_positions(self):
    """更新所有活跃账户的持仓"""
    logger.info("开始更新持仓")

    db = SyncSessionLocal()
    try:
        accounts = db.execute(
            select(TradingAccount).where(TradingAccount.is_active == True)
        ).scalars().all()
        account_ids = [a.id for a in accounts]
    finally:
        db.close()

    engine = TradingEngine()
    results = []

    for account_id in account_ids:
        try:
            engine.update_positions(account_id)
            nav_result = engine.calculate_nav(account_id)
            results.append({"account_id": account_id, "status": "success", **nav_result})
        except Exception as e:
            logger.error(f"更新持仓失败: account_id={account_id}, error={e}")
            results.append({"account_id": account_id, "status": "failed", "error": str(e)})

    return {"status": "success", "results": results}


@celery_app.task(bind=True, name="app.tasks.trading_tasks.task_daily_signal_push")
def task_daily_signal_push(self):
    """每日信号推送"""
    logger.info("开始每日信号推送")

    db = SyncSessionLocal()
    try:
        configs = db.execute(
            select(SignalConfig).where(SignalConfig.enabled == True)
        ).scalars().all()
        config_ids = [c.id for c in configs]
    finally:
        db.close()

    engine = SignalEngine()
    results = []

    for config_id in config_ids:
        try:
            result = engine.push_daily_signal(config_id)
            results.append(result)
        except Exception as e:
            logger.error(f"信号推送失败: config_id={config_id}, error={e}")
            results.append({"config_id": config_id, "status": "failed", "error": str(e)})

    return {"status": "success", "results": results}
