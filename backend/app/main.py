import json
import math
import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.config import get_settings
from app.database import async_engine
from app.models.base import Base
from app.api import data, factor, model, backtest, trading, signal


class _NanEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None
        return super().default(o)

    def encode(self, o):
        return super().encode(self._sanitize(o))

    def _sanitize(self, o):
        if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
            return None
        if isinstance(o, dict):
            return {k: self._sanitize(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [self._sanitize(v) for v in o]
        return o


class NanSafeJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return json.dumps(content, cls=_NanEncoder, ensure_ascii=False).encode("utf-8")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # 自动补充新增字段（无 alembic 场景）
        await conn.execute(
            text("""
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='training_tasks' AND column_name='training_log'
                    ) THEN
                        ALTER TABLE training_tasks ADD COLUMN training_log JSONB;
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='training_tasks' AND column_name='pipeline_config'
                    ) THEN
                        ALTER TABLE training_tasks ADD COLUMN pipeline_config JSONB;
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='model_versions' AND column_name='pipeline_type'
                    ) THEN
                        ALTER TABLE model_versions ADD COLUMN pipeline_type VARCHAR(50) DEFAULT 'single';
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='model_versions' AND column_name='stage1_metrics'
                    ) THEN
                        ALTER TABLE model_versions ADD COLUMN stage1_metrics JSONB;
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='training_tasks' AND column_name='label_expr'
                    ) THEN
                        ALTER TABLE training_tasks ADD COLUMN label_expr VARCHAR(500);
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='training_tasks' AND column_name='auto_tune'
                    ) THEN
                        ALTER TABLE training_tasks ADD COLUMN auto_tune BOOLEAN DEFAULT FALSE;
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='training_tasks' AND column_name='tune_trials'
                    ) THEN
                        ALTER TABLE training_tasks ADD COLUMN tune_trials INTEGER;
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='training_tasks' AND column_name='train_mode'
                    ) THEN
                        ALTER TABLE training_tasks ADD COLUMN train_mode VARCHAR(20) DEFAULT 'single';
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='training_tasks' AND column_name='wf_config'
                    ) THEN
                        ALTER TABLE training_tasks ADD COLUMN wf_config JSONB;
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='model_versions' AND column_name='label_expr'
                    ) THEN
                        ALTER TABLE model_versions ADD COLUMN label_expr VARCHAR(500);
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='model_versions' AND column_name='wf_summary'
                    ) THEN
                        ALTER TABLE model_versions ADD COLUMN wf_summary JSONB;
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='model_versions' AND column_name='health_status'
                    ) THEN
                        ALTER TABLE model_versions ADD COLUMN health_status VARCHAR(20) DEFAULT 'healthy';
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='model_versions' AND column_name='health_checked_at'
                    ) THEN
                        ALTER TABLE model_versions ADD COLUMN health_checked_at TIMESTAMP;
                    END IF;
                    -- 港美股支持：stocks 表新增字段
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='stocks' AND column_name='market_type'
                    ) THEN
                        ALTER TABLE stocks ADD COLUMN market_type VARCHAR(5) DEFAULT 'CN';
                        CREATE INDEX IF NOT EXISTS ix_stocks_market_type ON stocks(market_type);
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='stocks' AND column_name='currency'
                    ) THEN
                        ALTER TABLE stocks ADD COLUMN currency VARCHAR(5) DEFAULT 'CNY';
                    END IF;
                    -- 港美股支持：stock_daily 表新增字段
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='stock_daily' AND column_name='market_type'
                    ) THEN
                        ALTER TABLE stock_daily ADD COLUMN market_type VARCHAR(5) DEFAULT 'CN';
                        CREATE INDEX IF NOT EXISTS ix_stock_daily_market_type ON stock_daily(market_type);
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='stock_daily' AND column_name='pre_close'
                    ) THEN
                        ALTER TABLE stock_daily ADD COLUMN pre_close FLOAT;
                    END IF;
                    IF NOT EXISTS (
                        SELECT 1 FROM information_schema.columns
                        WHERE table_name='stock_daily' AND column_name='pct_chg'
                    ) THEN
                        ALTER TABLE stock_daily ADD COLUMN pct_chg FLOAT;
                    END IF;
                    -- 日线去重：保留每个 market/stock/date 的最新一条，避免添加唯一约束失败
                    IF EXISTS (
                        SELECT 1 FROM information_schema.tables
                        WHERE table_name='stock_daily'
                    ) THEN
                        DELETE FROM stock_daily a
                        USING stock_daily b
                        WHERE a.id < b.id
                          AND COALESCE(a.market_type, 'CN') = COALESCE(b.market_type, 'CN')
                          AND a.ts_code = b.ts_code
                          AND a.trade_date = b.trade_date;
                        ALTER TABLE stock_daily ALTER COLUMN market_type SET DEFAULT 'CN';
                        UPDATE stock_daily SET market_type = 'CN' WHERE market_type IS NULL;
                        ALTER TABLE stock_daily ALTER COLUMN market_type SET NOT NULL;
                    END IF;
                    CREATE UNIQUE INDEX IF NOT EXISTS uq_stock_daily_market_code_date
                        ON stock_daily(market_type, ts_code, trade_date);
                END $$;
            """)
        )
    yield
    await async_engine.dispose()


settings = get_settings()

app = FastAPI(
    title=settings.APP_NAME,
    version="0.1.0",
    lifespan=lifespan,
    default_response_class=NanSafeJSONResponse,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data.router, prefix="/api/data", tags=["数据管理"])
app.include_router(factor.router, prefix="/api/factor", tags=["因子分析"])
app.include_router(model.router, prefix="/api/model", tags=["模型训练"])
app.include_router(backtest.router, prefix="/api/backtest", tags=["策略回测"])
app.include_router(trading.router, prefix="/api/trading", tags=["模拟交易"])
app.include_router(signal.router, prefix="/api/signal", tags=["信号推送"])


@app.websocket("/api/ws/training/{task_id}")
async def training_ws(websocket: WebSocket, task_id: int):
    """
    WebSocket 端点：实时推送训练任务的进度和日志。
    客户端连接后，每 2 秒轮询 DB 获取最新状态，推送给客户端。
    当任务完成(success/failed/cancelled)时自动关闭连接。
    """
    await websocket.accept()
    try:
        from app.database import SyncSessionLocal
        from app.models.model import TrainingTask, ModelVersion
        from sqlalchemy import select

        last_log_hash = None

        while True:
            db = SyncSessionLocal()
            try:
                task = db.execute(
                    select(TrainingTask).where(TrainingTask.id == task_id)
                ).scalar_one_or_none()

                if not task:
                    await websocket.send_json({"type": "error", "message": "任务不存在"})
                    break

                celery_progress = None
                if task.celery_task_id:
                    try:
                        from celery.result import AsyncResult
                        from app.celery_app import celery_app as _celery
                        result = AsyncResult(task.celery_task_id, app=_celery)
                        meta = result.info if isinstance(result.info, dict) else {}
                        celery_progress = {"state": result.state, "step": meta.get("step")}
                    except Exception:
                        pass

                current_log = task.training_log or {}
                log_hash = str(hash(str(current_log)))

                payload = {
                    "type": "progress",
                    "task_id": task.id,
                    "status": task.status,
                    "celery_progress": celery_progress,
                }

                if log_hash != last_log_hash:
                    payload["training_log"] = current_log
                    last_log_hash = log_hash

                if task.status in ("success", "failed", "cancelled"):
                    model = db.execute(
                        select(ModelVersion)
                        .where(ModelVersion.task_id == task_id)
                        .order_by(ModelVersion.id.desc())
                    ).scalar_one_or_none()
                    if model:
                        payload["model_version"] = {
                            "id": model.id,
                            "name": model.name,
                            "ic": model.ic,
                            "icir": model.icir,
                            "rank_ic": model.rank_ic,
                            "rank_icir": model.rank_icir,
                        }
                    if task.error_message:
                        payload["error_message"] = task.error_message

                    await websocket.send_json(payload)
                    break

                await websocket.send_json(payload)

            finally:
                db.close()

            await asyncio.sleep(2)

    except WebSocketDisconnect:
        pass
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass


@app.get("/api/health")
async def health_check():
    return {"status": "ok"}
