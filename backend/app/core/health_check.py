"""
模型健康检查：检测模型衰退并可选自动触发重训。

逻辑：
1. 取最近 N 个交易日的预测结果
2. 与实际收益对比，计算滚动 IC
3. 如果 rolling IC 连续低于阈值，标记模型为 degrading/stale
"""

import logging
from datetime import date, datetime, timezone, timedelta

import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import select, func, and_

from app.database import SyncSessionLocal
from app.models.model import ModelVersion, ModelPrediction
from app.models.stock import StockDaily

logger = logging.getLogger(__name__)

TZ_SHANGHAI = timezone(timedelta(hours=8))

IC_WINDOW = 20
IC_THRESHOLD = 0.01
DEGRADING_DAYS = 5


def check_model_health(model_id: int) -> dict:
    """
    检查单个模型的健康状态。

    返回: {"health_status": "healthy"/"degrading"/"stale", "rolling_ic": [...], "detail": ...}
    """
    db = SyncSessionLocal()
    try:
        model_version = db.execute(
            select(ModelVersion).where(ModelVersion.id == model_id)
        ).scalar_one_or_none()

        if not model_version:
            return {"error": f"模型 {model_id} 不存在"}

        recent_dates = db.execute(
            select(ModelPrediction.trade_date)
            .where(ModelPrediction.model_id == model_id)
            .distinct()
            .order_by(ModelPrediction.trade_date.desc())
            .limit(IC_WINDOW + 10)
        ).scalars().all()

        if len(recent_dates) < 5:
            return {
                "health_status": model_version.health_status or "healthy",
                "detail": "预测数据不足，无法评估",
            }

        daily_ics = []

        for trade_date in recent_dates:
            predictions = db.execute(
                select(ModelPrediction)
                .where(
                    ModelPrediction.model_id == model_id,
                    ModelPrediction.trade_date == trade_date,
                )
            ).scalars().all()

            if len(predictions) < 10:
                continue

            ts_codes = [p.ts_code for p in predictions]
            scores = {p.ts_code: p.score for p in predictions}

            future_date = _get_next_n_trading_date(db, trade_date, 5)
            if future_date is None:
                continue

            returns = {}
            for ts_code in ts_codes:
                cur_price = db.execute(
                    select(StockDaily.close)
                    .where(StockDaily.ts_code == ts_code, StockDaily.trade_date == trade_date)
                ).scalar()
                fut_price = db.execute(
                    select(StockDaily.close)
                    .where(StockDaily.ts_code == ts_code, StockDaily.trade_date == future_date)
                ).scalar()
                if cur_price and fut_price and cur_price > 0:
                    returns[ts_code] = (fut_price - cur_price) / cur_price

            common = set(scores.keys()) & set(returns.keys())
            if len(common) < 10:
                continue

            pred_vals = [scores[c] for c in common]
            ret_vals = [returns[c] for c in common]

            try:
                ic, _ = stats.pearsonr(pred_vals, ret_vals)
                daily_ics.append({"date": trade_date.isoformat(), "ic": float(ic)})
            except Exception:
                continue

        if not daily_ics:
            return {
                "health_status": model_version.health_status or "healthy",
                "detail": "无法计算 IC（缺少未来收益数据）",
            }

        ic_values = [d["ic"] for d in daily_ics]
        rolling_mean = float(np.mean(ic_values[:IC_WINDOW])) if len(ic_values) >= IC_WINDOW else float(np.mean(ic_values))

        recent_low_count = sum(1 for ic in ic_values[:DEGRADING_DAYS] if ic < IC_THRESHOLD)

        if recent_low_count >= DEGRADING_DAYS:
            health_status = "stale"
        elif recent_low_count >= DEGRADING_DAYS // 2:
            health_status = "degrading"
        else:
            health_status = "healthy"

        model_version.health_status = health_status
        model_version.health_checked_at = datetime.now(TZ_SHANGHAI)
        db.commit()

        return {
            "health_status": health_status,
            "rolling_ic_mean": rolling_mean,
            "recent_ics": daily_ics[:IC_WINDOW],
            "detail": f"最近{len(ic_values)}个交易日 IC 均值={rolling_mean:.4f}, "
                      f"低于阈值天数={recent_low_count}/{DEGRADING_DAYS}",
        }

    finally:
        db.close()


def check_all_active_models() -> list[dict]:
    """检查所有活跃模型的健康状态"""
    db = SyncSessionLocal()
    try:
        active_models = db.execute(
            select(ModelVersion).where(ModelVersion.is_active == True)
        ).scalars().all()

        if not active_models:
            latest = db.execute(
                select(ModelVersion).order_by(ModelVersion.id.desc()).limit(1)
            ).scalar_one_or_none()
            active_models = [latest] if latest else []

        results = []
        for model in active_models:
            result = check_model_health(model.id)
            result["model_id"] = model.id
            result["model_name"] = model.name
            results.append(result)

        return results
    finally:
        db.close()


def _get_next_n_trading_date(db, from_date: date, n: int):
    """获取 from_date 之后第 n 个交易日"""
    result = db.execute(
        select(StockDaily.trade_date)
        .where(StockDaily.trade_date > from_date)
        .distinct()
        .order_by(StockDaily.trade_date)
        .limit(n)
    ).scalars().all()

    if len(result) >= n:
        return result[-1]
    return None
