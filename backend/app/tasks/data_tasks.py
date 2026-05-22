import logging
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, text
from sqlalchemy.exc import IntegrityError

from app.celery_app import celery_app
from app.core.data_sync import TushareDataSync
from app.database import SyncSessionLocal
from app.models.stock import DataSyncTask, StockDaily

TZ_SHANGHAI = timezone(timedelta(hours=8))

logger = logging.getLogger(__name__)

RUNNING_STATUSES = ("pending", "running")
WRITE_TASK_TYPES = {"full", "incremental", "convert_qlib", "financial", "index_weights"}
STALE_SYNC_AFTER = timedelta(hours=24)


def _lock_key_for_market(market: str) -> int:
    return {
        "CN": 1001,
        "HK": 1002,
        "US": 1003,
    }.get((market or "").upper(), 1000)


def _register_sync_task(celery_task_id: str, task_type: str, market: str) -> DataSyncTask:
    """Create a visible sync task row and reject concurrent writers for the same market."""
    db = SyncSessionLocal()
    try:
        if task_type in WRITE_TASK_TYPES:
            db.execute(
                text("SELECT pg_advisory_xact_lock(:key)"),
                {"key": _lock_key_for_market(market)},
            )

        if task_type in WRITE_TASK_TYPES:
            stale_before = datetime.now(TZ_SHANGHAI) - STALE_SYNC_AFTER
            stale_tasks = db.query(DataSyncTask).filter(
                DataSyncTask.market == market,
                DataSyncTask.status.in_(RUNNING_STATUSES),
                DataSyncTask.started_at.isnot(None),
                DataSyncTask.started_at < stale_before,
            ).all()
            for stale in stale_tasks:
                stale.status = "failed"
                stale.finished_at = datetime.now(TZ_SHANGHAI)
                stale.error_message = "数据任务超时未完成，已自动标记失败"

            running = db.query(DataSyncTask).filter(
                DataSyncTask.market == market,
                DataSyncTask.status.in_(RUNNING_STATUSES),
            ).first()
            if running and running.celery_task_id != celery_task_id:
                raise RuntimeError(
                    f"{market} 数据任务正在执行: {running.task_type} ({running.celery_task_id})"
                )

        task = db.query(DataSyncTask).filter(
            DataSyncTask.celery_task_id == celery_task_id
        ).one_or_none()
        if task is None:
            task = DataSyncTask(
                celery_task_id=celery_task_id,
                task_type=task_type,
                market=market,
                status="running",
                started_at=datetime.now(TZ_SHANGHAI),
            )
            db.add(task)
        else:
            task.task_type = task_type
            task.market = market
            task.status = "running"
            task.started_at = task.started_at or datetime.now(TZ_SHANGHAI)
            task.finished_at = None
            task.error_message = None
        db.commit()
        db.refresh(task)
        return task
    except IntegrityError:
        db.rollback()
        task = db.query(DataSyncTask).filter(
            DataSyncTask.celery_task_id == celery_task_id
        ).one()
        task.status = "running"
        db.commit()
        db.refresh(task)
        return task
    finally:
        db.close()


def _finish_sync_task(celery_task_id: str, status: str, result: dict = None, error: str = None):
    db = SyncSessionLocal()
    try:
        task = db.query(DataSyncTask).filter(
            DataSyncTask.celery_task_id == celery_task_id
        ).one_or_none()
        if task:
            task.status = status
            task.finished_at = datetime.now(TZ_SHANGHAI)
            task.result = result
            task.error_message = error
            db.commit()
    finally:
        db.close()


def _retry_or_fail(self, exc: Exception, max_retries: int):
    if self.request.retries >= max_retries:
        _finish_sync_task(self.request.id, "failed", error=str(exc))
        raise exc
    raise self.retry(exc=exc, countdown=60, max_retries=max_retries)


def _safe_sync_end_date(market: str) -> str:
    """Avoid requesting an in-progress trading day from Tushare."""
    now = datetime.now(TZ_SHANGHAI)
    if market == "US":
        # Before early Shanghai morning, the previous US session may still be trading.
        safe_dt = now - timedelta(days=2 if now.hour < 6 else 1)
    else:
        safe_dt = now if now.hour >= 18 else now - timedelta(days=1)
    return safe_dt.strftime("%Y%m%d")


@celery_app.task(bind=True, name="app.tasks.data_tasks.task_sync_full")
def task_sync_full(self):
    """全量数据同步：股票列表 + 行业 + 全部日线 + 指数成分股"""
    logger.info(f"开始全量数据同步, task_id={self.request.id}")
    self.update_state(state="PROGRESS", meta={"step": "同步股票列表"})
    _register_sync_task(self.request.id, "full", "CN")

    syncer = TushareDataSync()

    try:
        stock_result = syncer.sync_stock_list()
        self.update_state(state="PROGRESS", meta={"step": "同步行业分类"})

        industry_result = syncer.sync_industry()
        self.update_state(state="PROGRESS", meta={"step": "同步日线数据"})

        end_date = _safe_sync_end_date("CN")
        start_date = "20150101"
        daily_result = syncer.sync_daily_data(start_date, end_date)

        self.update_state(state="PROGRESS", meta={"step": "同步指数成分股"})
        index_result = syncer.sync_index_weights(start_date="20100101", end_date=end_date)

        self.update_state(state="PROGRESS", meta={"step": "转换 Qlib 格式"})
        qlib_result = syncer.convert_to_qlib_format()

        result = {
            "status": "success",
            "stock": stock_result,
            "industry": industry_result,
            "daily": daily_result,
            "index_weights": index_result,
            "qlib": qlib_result,
        }
        _finish_sync_task(self.request.id, "success", result=result)
        return result
    except Exception as e:
        logger.error(f"全量同步失败: {e}")
        _retry_or_fail(self, e, 3)


@celery_app.task(bind=True, name="app.tasks.data_tasks.task_sync_incremental")
def task_sync_incremental(self):
    """增量同步：从数据库最后交易日的次日同步到今天"""
    logger.info(f"开始增量数据同步, task_id={self.request.id}")
    _register_sync_task(self.request.id, "incremental", "CN")

    syncer = TushareDataSync()

    try:
        today = _safe_sync_end_date("CN")

        db = SyncSessionLocal()
        try:
            last_date = db.query(func.max(StockDaily.trade_date)).filter(
                StockDaily.market_type == "CN"
            ).scalar()
        finally:
            db.close()

        if last_date:
            start_date = (last_date + timedelta(days=1)).strftime("%Y%m%d")
        else:
            start_date = "20150101"

        logger.info(f"增量同步范围: {start_date} ~ {today}")

        stock_result = syncer.sync_stock_list()
        daily_result = syncer.sync_daily_data(start_date, today)

        self.update_state(state="PROGRESS", meta={"step": "转换 Qlib 格式"})
        qlib_result = syncer.convert_to_qlib_format()

        result = {
            "status": "success",
            "stock": stock_result,
            "daily": daily_result,
            "qlib": qlib_result,
        }
        _finish_sync_task(self.request.id, "success", result=result)
        return result
    except Exception as e:
        logger.error(f"增量同步失败: {e}")
        _retry_or_fail(self, e, 3)


@celery_app.task(bind=True, name="app.tasks.data_tasks.task_convert_qlib")
def task_convert_qlib(self):
    """转换 Qlib 格式"""
    logger.info(f"开始转换 Qlib 格式, task_id={self.request.id}")
    _register_sync_task(self.request.id, "convert_qlib", "CN")

    syncer = TushareDataSync()

    try:
        result = {"status": "success", **syncer.convert_to_qlib_format()}
        _finish_sync_task(self.request.id, "success", result=result)
        return result
    except Exception as e:
        logger.error(f"Qlib 格式转换失败: {e}")
        _retry_or_fail(self, e, 2)


@celery_app.task(bind=True, name="app.tasks.data_tasks.task_sync_financial_indicators")
def task_sync_financial_indicators(self, start_date: str = "20150101", ts_codes: list = None):
    """同步季度财务指标（fina_indicator），完成后自动重新转换 Qlib 格式"""
    logger.info(f"开始同步财务指标, task_id={self.request.id}")
    self.update_state(state="PROGRESS", meta={"step": "同步 fina_indicator"})
    _register_sync_task(self.request.id, "financial", "CN")

    syncer = TushareDataSync()

    try:
        fin_result = syncer.sync_financial_indicators(start_date=start_date, ts_codes=ts_codes)

        self.update_state(state="PROGRESS", meta={"step": "转换 Qlib 格式"})
        qlib_result = syncer.convert_to_qlib_format()

        result = {"status": "success", "financial": fin_result, "qlib": qlib_result}
        _finish_sync_task(self.request.id, "success", result=result)
        return result
    except Exception as e:
        logger.error(f"财务指标同步失败: {e}")
        _retry_or_fail(self, e, 2)


@celery_app.task(bind=True, name="app.tasks.data_tasks.task_sync_index_weights")
def task_sync_index_weights(self, start_date: str = "20100101"):
    """同步指数成分股权重数据到 DB，完成后重新生成 instruments 文件"""
    logger.info(f"开始同步指数成分股, task_id={self.request.id}")
    self.update_state(state="PROGRESS", meta={"step": "同步 index_weight"})
    _register_sync_task(self.request.id, "index_weights", "CN")

    syncer = TushareDataSync()

    try:
        end_date = _safe_sync_end_date("CN")
        result = syncer.sync_index_weights(start_date=start_date, end_date=end_date)

        self.update_state(state="PROGRESS", meta={"step": "重新转换 Qlib 格式"})
        qlib_result = syncer.convert_to_qlib_format()

        result = {"status": "success", "index_weights": result, "qlib": qlib_result}
        _finish_sync_task(self.request.id, "success", result=result)
        return result
    except Exception as e:
        logger.error(f"指数成分股同步失败: {e}")
        _retry_or_fail(self, e, 2)


# ==================== 港股任务 ====================


@celery_app.task(bind=True, name="app.tasks.data_tasks.task_sync_hk_full")
def task_sync_hk_full(self):
    """港股全量同步：股票列表 + 全部日线"""
    logger.info(f"开始港股全量同步, task_id={self.request.id}")
    self.update_state(state="PROGRESS", meta={"step": "同步港股列表"})
    _register_sync_task(self.request.id, "full", "HK")

    syncer = TushareDataSync()

    try:
        stock_result = syncer.sync_hk_stock_list()
        self.update_state(state="PROGRESS", meta={"step": "同步港股日线数据"})

        end_date = _safe_sync_end_date("HK")
        start_date = "20150101"
        daily_result = syncer.sync_hk_daily_data(start_date, end_date)

        self.update_state(state="PROGRESS", meta={"step": "转换 HK Qlib 格式"})
        qlib_result = syncer.convert_to_qlib_format_multi("HK")

        result = {
            "status": "success",
            "stock": stock_result,
            "daily": daily_result,
            "qlib": qlib_result,
        }
        _finish_sync_task(self.request.id, "success", result=result)
        return result
    except Exception as e:
        logger.error(f"港股全量同步失败: {e}")
        _retry_or_fail(self, e, 3)


@celery_app.task(bind=True, name="app.tasks.data_tasks.task_sync_hk_incremental")
def task_sync_hk_incremental(self):
    """港股增量同步：从数据库最后交易日的次日同步到今天"""
    logger.info(f"开始港股增量同步, task_id={self.request.id}")
    _register_sync_task(self.request.id, "incremental", "HK")

    syncer = TushareDataSync()

    try:
        today = _safe_sync_end_date("HK")

        db = SyncSessionLocal()
        try:
            last_date = db.query(func.max(StockDaily.trade_date)).filter(
                StockDaily.market_type == "HK"
            ).scalar()
        finally:
            db.close()

        if last_date:
            start_date = (last_date + timedelta(days=1)).strftime("%Y%m%d")
        else:
            start_date = "20150101"

        logger.info(f"港股增量同步范围: {start_date} ~ {today}")

        stock_result = syncer.sync_hk_stock_list()
        daily_result = syncer.sync_hk_daily_data(start_date, today)

        self.update_state(state="PROGRESS", meta={"step": "转换 HK Qlib 格式"})
        qlib_result = syncer.convert_to_qlib_format_multi("HK")

        result = {
            "status": "success",
            "stock": stock_result,
            "daily": daily_result,
            "qlib": qlib_result,
        }
        _finish_sync_task(self.request.id, "success", result=result)
        return result
    except Exception as e:
        logger.error(f"港股增量同步失败: {e}")
        _retry_or_fail(self, e, 3)


# ==================== 美股任务 ====================


@celery_app.task(bind=True, name="app.tasks.data_tasks.task_sync_us_full")
def task_sync_us_full(self):
    """美股全量同步：股票列表 + 全部日线"""
    logger.info(f"开始美股全量同步, task_id={self.request.id}")
    self.update_state(state="PROGRESS", meta={"step": "同步美股列表"})
    _register_sync_task(self.request.id, "full", "US")

    syncer = TushareDataSync()

    try:
        stock_result = syncer.sync_us_stock_list()
        self.update_state(state="PROGRESS", meta={"step": "同步美股日线数据"})

        end_date = _safe_sync_end_date("US")
        start_date = "20150101"
        daily_result = syncer.sync_us_daily_data(start_date, end_date)

        self.update_state(state="PROGRESS", meta={"step": "转换 US Qlib 格式"})
        qlib_result = syncer.convert_to_qlib_format_multi("US")

        result = {
            "status": "success",
            "stock": stock_result,
            "daily": daily_result,
            "qlib": qlib_result,
        }
        _finish_sync_task(self.request.id, "success", result=result)
        return result
    except Exception as e:
        logger.error(f"美股全量同步失败: {e}")
        _retry_or_fail(self, e, 3)


@celery_app.task(bind=True, name="app.tasks.data_tasks.task_sync_us_incremental")
def task_sync_us_incremental(self):
    """美股增量同步：从数据库最后交易日的次日同步到今天"""
    logger.info(f"开始美股增量同步, task_id={self.request.id}")
    _register_sync_task(self.request.id, "incremental", "US")

    syncer = TushareDataSync()

    try:
        today = _safe_sync_end_date("US")

        db = SyncSessionLocal()
        try:
            last_date = db.query(func.max(StockDaily.trade_date)).filter(
                StockDaily.market_type == "US"
            ).scalar()
        finally:
            db.close()

        if last_date:
            start_date = (last_date + timedelta(days=1)).strftime("%Y%m%d")
        else:
            start_date = "20150101"

        logger.info(f"美股增量同步范围: {start_date} ~ {today}")

        stock_result = syncer.sync_us_stock_list()
        daily_result = syncer.sync_us_daily_data(start_date, today)

        self.update_state(state="PROGRESS", meta={"step": "转换 US Qlib 格式"})
        qlib_result = syncer.convert_to_qlib_format_multi("US")

        result = {
            "status": "success",
            "stock": stock_result,
            "daily": daily_result,
            "qlib": qlib_result,
        }
        _finish_sync_task(self.request.id, "success", result=result)
        return result
    except Exception as e:
        logger.error(f"美股增量同步失败: {e}")
        _retry_or_fail(self, e, 3)


# ==================== 多市场 Qlib 转换任务 ====================


@celery_app.task(bind=True, name="app.tasks.data_tasks.task_convert_qlib_market")
def task_convert_qlib_market(self, market: str = "CN"):
    """按市场转换 Qlib 格式"""
    logger.info(f"开始转换 {market} Qlib 格式, task_id={self.request.id}")
    _register_sync_task(self.request.id, "convert_qlib", market)

    syncer = TushareDataSync()

    try:
        result = {"status": "success", "market": market, **syncer.convert_to_qlib_format_multi(market)}
        _finish_sync_task(self.request.id, "success", result=result)
        return result
    except Exception as e:
        logger.error(f"{market} Qlib 格式转换失败: {e}")
        _retry_or_fail(self, e, 2)
