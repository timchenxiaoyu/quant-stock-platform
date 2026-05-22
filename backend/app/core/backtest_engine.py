import logging
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd
import qlib
from qlib.backtest import backtest as qlib_backtest
from app.core.qlib_init import ensure_qlib_init
from qlib.backtest.executor import SimulatorExecutor
from qlib.contrib.strategy import TopkDropoutStrategy
from qlib.contrib.evaluate import risk_analysis
from qlib.data import D
from sqlalchemy import select

from sqlalchemy import func as sa_func

from app.config import get_settings
from app.database import SyncSessionLocal
from app.models.backtest import BacktestTask, BacktestResult, BacktestTrade
from app.models.model import ModelVersion, ModelPrediction
from app.models.stock import StockDaily

logger = logging.getLogger(__name__)


BENCHMARK_MAP = {
    "hs300": "SH000300",
    "csi300": "SH000300",
    "zz500": "SH000905",
    "csi500": "SH000905",
    "zz1000": "SH000852",
    "csi1000": "SH000852",
    "sh000300": "SH000300",
    "sh000905": "SH000905",
    "sh000852": "SH000852",
}


class BacktestEngine:
    """回测引擎，基于 Qlib 的 backtest 模块运行策略回测"""

    def __init__(self):
        ensure_qlib_init()

    def run_backtest(self, task_id: int, progress_callback=None) -> dict:
        """使用 Qlib 的 backtest 模块运行 TopK 策略回测"""
        def _report(step: str, progress: int = None, detail: str = None):
            if progress_callback:
                progress_callback(step, progress, detail)

        db = SyncSessionLocal()
        try:
            task = db.execute(
                select(BacktestTask).where(BacktestTask.id == task_id)
            ).scalar_one_or_none()

            if not task:
                raise ValueError(f"回测任务 {task_id} 不存在")

            task.status = "running"
            db.commit()

            _report("加载模型信息", 5)

            model_version = db.execute(
                select(ModelVersion).where(ModelVersion.id == task.model_id)
            ).scalar_one_or_none()

            if not model_version:
                raise ValueError(f"模型 {task.model_id} 不存在")

            regenerate = (task.extra_params or {}).get("regenerate_predictions", False)
            _report("检查并补全预测数据", 10, f"区间: {task.start_date} ~ {task.end_date}")
            logger.info(f"检查并补全预测数据: model_id={task.model_id}, {task.start_date}~{task.end_date}, regenerate={regenerate}")
            self._auto_generate_predictions(db, task.model_id, task.start_date, task.end_date, _report,
                                            regenerate=regenerate)

            _report("加载预测数据", 60)

            predictions = db.execute(
                select(ModelPrediction).where(
                    ModelPrediction.model_id == task.model_id,
                    ModelPrediction.trade_date >= task.start_date,
                    ModelPrediction.trade_date <= task.end_date,
                )
            ).scalars().all()

            if not predictions:
                raise ValueError("回测区间内无有效交易日数据，预测生成失败")

            pred_data = []
            for p in predictions:
                qlib_code = self._ts_code_to_qlib(p.ts_code)
                pred_data.append({
                    "datetime": pd.Timestamp(p.trade_date),
                    "instrument": qlib_code,
                    "score": p.score,
                })

            pred_df = pd.DataFrame(pred_data)
            pred_series = pred_df.set_index(["datetime", "instrument"])["score"]

            strategy_config = {
                "class": "TopkDropoutStrategy",
                "module_path": "qlib.contrib.strategy",
                "kwargs": {
                    "signal": pred_series,
                    "topk": task.topk,
                    "n_drop": task.n_drop or task.topk // 3,
                },
            }

            _report("构建策略配置", 65)

            benchmark_code = BENCHMARK_MAP.get(task.benchmark, task.benchmark)

            cal = D.calendar(freq="day")
            if cal is not None and len(cal) > 1:
                last_cal_date = pd.Timestamp(cal[-1]).date()
                safe_end = min(task.end_date, last_cal_date - pd.Timedelta(days=1))
                safe_end = max(safe_end, task.start_date)
            else:
                safe_end = task.end_date

            slippage = task.slippage or 0.0
            backtest_config = {
                "start_time": task.start_date.isoformat(),
                "end_time": safe_end.isoformat(),
                "account": 100_000_000,
                "benchmark": benchmark_code,
                "exchange_kwargs": {
                    "freq": "day",
                    "limit_threshold": 0.095,
                    "deal_price": "close",
                    "open_cost": task.commission_rate + slippage,
                    "close_cost": task.commission_rate + task.stamp_duty + slippage,
                    "min_cost": 5,
                    "trade_unit": 100,
                },
            }

            strategy = TopkDropoutStrategy(
                signal=pred_series,
                topk=task.topk,
                n_drop=task.n_drop or task.topk // 3,
            )

            executor = SimulatorExecutor(
                time_per_step="day",
                generate_portfolio_metrics=True,
            )

            _report("执行Qlib回测", 70, f"TopK={task.topk}, 基准={benchmark_code}")

            portfolio_metric_dict, indicator_dict = qlib_backtest(
                strategy=strategy, executor=executor, **backtest_config
            )

            report_normal = portfolio_metric_dict.get("1day", [None, None])
            if isinstance(report_normal, (list, tuple)) and len(report_normal) >= 1:
                report_df = report_normal[0]
            else:
                report_df = report_normal

            _report("计算绩效指标", 85)

            if isinstance(report_df, pd.DataFrame) and not report_df.empty:
                daily_returns = report_df.get("return", pd.Series(dtype=float))
                benchmark_returns = report_df.get("bench", pd.Series(dtype=float))
                metrics = self.calculate_metrics(daily_returns, benchmark_returns)

                nav_data = (1 + daily_returns).cumprod()
                nav_dict = {
                    dt.strftime("%Y-%m-%d"): float(v)
                    for dt, v in nav_data.items()
                }

                if not benchmark_returns.empty:
                    bench_nav_data = (1 + benchmark_returns).cumprod()
                    bench_nav_dict = {
                        dt.strftime("%Y-%m-%d"): float(v)
                        for dt, v in bench_nav_data.items()
                    }
                else:
                    bench_nav_dict = {}

                monthly_returns = daily_returns.resample("ME").apply(
                    lambda x: (1 + x).prod() - 1
                )
                monthly_dict = {
                    dt.strftime("%Y-%m"): float(v)
                    for dt, v in monthly_returns.items()
                }

                daily_dict = {
                    dt.strftime("%Y-%m-%d"): float(v)
                    for dt, v in daily_returns.items()
                }
            else:
                metrics = {}
                nav_dict = {}
                bench_nav_dict = {}
                monthly_dict = {}
                daily_dict = {}

            _report("计算分层回测", 88)
            n_groups = (task.extra_params or {}).get("n_groups", 5)
            group_nav = self.calc_group_backtest(db, predictions, task.start_date, task.end_date, n_groups)

            result = BacktestResult(
                task_id=task_id,
                annualized_return=metrics.get("annualized_return"),
                benchmark_return=metrics.get("benchmark_return"),
                excess_return=metrics.get("excess_return"),
                max_drawdown=metrics.get("max_drawdown"),
                sharpe_ratio=metrics.get("sharpe_ratio"),
                information_ratio=metrics.get("information_ratio"),
                calmar_ratio=metrics.get("calmar_ratio"),
                win_rate=metrics.get("win_rate"),
                turnover=metrics.get("turnover"),
                daily_returns=daily_dict,
                monthly_returns=monthly_dict,
                nav_data=nav_dict,
                benchmark_nav_data=bench_nav_dict,
                group_nav_data=group_nav,
            )
            db.add(result)

            _report("保存调仓记录", 92)
            self._save_trades(db, task_id, indicator_dict)

            _report("回测完成", 100)
            task.status = "completed"
            db.commit()

            logger.info(f"回测完成: task_id={task_id}")
            return {
                "task_id": task_id,
                "metrics": metrics,
                "nav_data": nav_dict,
            }

        except Exception as e:
            task.status = "failed"
            task.error_message = str(e)
            db.commit()
            logger.error(f"回测失败: task_id={task_id}, error={e}")
            raise
        finally:
            db.close()

    def calculate_metrics(self, daily_returns: pd.Series, benchmark_returns: pd.Series) -> dict:
        """计算绩效指标"""
        if daily_returns.empty:
            return {}

        total_days = len(daily_returns)
        annual_factor = 252

        cumulative_return = (1 + daily_returns).prod() - 1
        annualized_return = (1 + cumulative_return) ** (annual_factor / total_days) - 1

        benchmark_cum_return = (1 + benchmark_returns).prod() - 1 if not benchmark_returns.empty else 0
        benchmark_ann_return = (
            (1 + benchmark_cum_return) ** (annual_factor / total_days) - 1
            if not benchmark_returns.empty else 0
        )

        excess_return = annualized_return - benchmark_ann_return

        nav = (1 + daily_returns).cumprod()
        running_max = nav.cummax()
        drawdown = (nav - running_max) / running_max
        max_drawdown = abs(float(drawdown.min()))

        daily_std = daily_returns.std()
        sharpe_ratio = (
            float(annualized_return / (daily_std * np.sqrt(annual_factor)))
            if daily_std > 0 else 0
        )

        if not benchmark_returns.empty:
            excess_daily = daily_returns - benchmark_returns
            tracking_error = excess_daily.std() * np.sqrt(annual_factor)
            information_ratio = (
                float(excess_return / tracking_error) if tracking_error > 0 else 0
            )
        else:
            information_ratio = 0

        calmar_ratio = float(annualized_return / max_drawdown) if max_drawdown > 0 else 0

        win_rate = float((daily_returns > 0).sum() / total_days) if total_days > 0 else 0

        return {
            "annualized_return": float(annualized_return),
            "benchmark_return": float(benchmark_ann_return),
            "excess_return": float(excess_return),
            "max_drawdown": float(max_drawdown),
            "sharpe_ratio": float(sharpe_ratio),
            "information_ratio": float(information_ratio),
            "calmar_ratio": float(calmar_ratio),
            "win_rate": float(win_rate),
            "total_days": total_days,
        }

    def _auto_generate_predictions(self, db, model_id: int, start_date: date, end_date: date,
                                    _report=None, regenerate: bool = False):
        """自动为回测区间内的所有交易日生成预测"""
        from app.core.model_engine import ModelEngine

        if regenerate:
            deleted = db.execute(
                ModelPrediction.__table__.delete().where(
                    ModelPrediction.model_id == model_id,
                    ModelPrediction.trade_date >= start_date,
                    ModelPrediction.trade_date <= end_date,
                )
            )
            db.commit()
            logger.info(f"已清除 model_id={model_id} 在 {start_date}~{end_date} 的旧预测数据，将重新生成")

        existing_dates = set(
            db.execute(
                select(ModelPrediction.trade_date).where(
                    ModelPrediction.model_id == model_id,
                    ModelPrediction.trade_date >= start_date,
                    ModelPrediction.trade_date <= end_date,
                ).distinct()
            ).scalars().all()
        )

        trading_days = db.execute(
            select(StockDaily.trade_date).where(
                StockDaily.trade_date >= start_date,
                StockDaily.trade_date <= end_date,
            ).distinct().order_by(StockDaily.trade_date)
        ).scalars().all()

        missing_days = [d for d in trading_days if d not in existing_dates]

        if not missing_days:
            return

        logger.info(f"需要生成 {len(missing_days)} 天的预测数据")
        engine = ModelEngine()

        if _report:
            _report("生成预测数据", 12, f"批量加载数据中... ({len(missing_days)} 天)")

        def _batch_progress(done, total, dt_str, n_stocks):
            if _report:
                pct = 10 + int(50 * done / total)
                _report("生成预测数据", pct, f"{done}/{total} 天 ({dt_str}, {n_stocks} 只)")

        try:
            date_strs = [d.isoformat() for d in missing_days]
            results = engine.predict_batch(
                model_id, date_strs, progress_callback=_batch_progress,
            )
            logger.info(f"批量预测完成: 共 {len(results)}/{len(missing_days)} 天有预测结果")
        except Exception as e:
            logger.error(f"批量预测失败，回退到逐天预测: {e}")
            for i, trade_date in enumerate(missing_days):
                try:
                    if _report:
                        pct = 10 + int(50 * (i + 1) / len(missing_days))
                        _report("生成预测数据", pct,
                                f"{i + 1}/{len(missing_days)} 天 ({trade_date})")
                    engine.predict(model_id, trade_date.isoformat())
                except Exception as e2:
                    logger.warning(f"预测 {trade_date} 失败: {e2}")

    def _save_trades(self, db, task_id: int, indicator_dict: dict):
        """从 Qlib indicator_dict 中提取交易记录并保存"""
        try:
            indicators = indicator_dict.get("1day", (None, None))
            if not isinstance(indicators, (list, tuple)) or len(indicators) < 2:
                logger.warning(f"task_id={task_id}: indicator_dict 结构异常")
                return

            report_indicator = indicators[1]
            if report_indicator is None or not hasattr(report_indicator, "order_indicator_his"):
                logger.warning(f"task_id={task_id}: 无 order_indicator_his")
                return

            trade_records = []

            for trade_dt, numpy_oi in report_indicator.order_indicator_his.items():
                trade_date = pd.Timestamp(trade_dt).date()

                deal_amount_sd = numpy_oi.data.get("deal_amount")
                if deal_amount_sd is None or not hasattr(deal_amount_sd, "data") or len(deal_amount_sd.data) == 0:
                    continue

                instruments = deal_amount_sd.index.tolist()
                deal_amounts = deal_amount_sd.data
                trade_prices = numpy_oi.data.get("trade_price").data if numpy_oi.data.get("trade_price") else [0] * len(instruments)
                trade_values = numpy_oi.data.get("trade_value").data if numpy_oi.data.get("trade_value") else [0] * len(instruments)
                trade_costs = numpy_oi.data.get("trade_cost").data if numpy_oi.data.get("trade_cost") else [0] * len(instruments)
                trade_dirs = numpy_oi.data.get("trade_dir").data if numpy_oi.data.get("trade_dir") else [0] * len(instruments)

                for i, instrument in enumerate(instruments):
                    amount = float(deal_amounts[i]) if i < len(deal_amounts) else 0
                    if amount == 0:
                        continue

                    ts_code = self._qlib_to_ts_code(instrument)
                    price = float(trade_prices[i]) if i < len(trade_prices) else 0
                    value = float(trade_values[i]) if i < len(trade_values) else 0
                    cost = float(trade_costs[i]) if i < len(trade_costs) else 0
                    direction = "sell" if value < 0 else "buy"

                    trade_records.append(BacktestTrade(
                        task_id=task_id,
                        trade_date=trade_date,
                        ts_code=ts_code,
                        direction=direction,
                        price=round(price, 2),
                        volume=round(abs(amount)),
                        amount=round(abs(value), 2),
                        commission=round(abs(cost), 2),
                    ))

            if trade_records:
                db.add_all(trade_records)
                logger.info(f"task_id={task_id}: 保存 {len(trade_records)} 条调仓记录")
            else:
                logger.warning(f"task_id={task_id}: 未提取到调仓记录")

        except Exception as e:
            logger.warning(f"task_id={task_id}: 保存调仓记录失败: {e}", exc_info=True)

    def _qlib_to_ts_code(self, qlib_code: str) -> str:
        """qlib 代码转 tushare 代码: SZ000001 -> 000001.SZ"""
        if not qlib_code or len(qlib_code) < 3:
            return qlib_code
        exchange = qlib_code[:2]
        symbol = qlib_code[2:]
        return f"{symbol}.{exchange}"

    def _ts_code_to_qlib(self, ts_code: str) -> str:
        """tushare 代码转 qlib 代码: 000001.SZ -> SZ000001"""
        symbol, exchange = ts_code.split(".")
        return f"{exchange}{symbol}"

    def calc_group_backtest(self, db, predictions, start_date, end_date, n_groups: int = 5) -> dict:
        """
        分层回测：按预测分数将股票分成 N 组，计算各组等权组合的日收益和净值曲线。
        返回 {"group_1": {"2026-01-06": 1.003, ...}, ..., "long_short": {...}}
        """
        pred_df = pd.DataFrame([
            {"trade_date": p.trade_date, "ts_code": p.ts_code, "score": p.score}
            for p in predictions
        ])
        if pred_df.empty:
            return {}

        trade_dates = sorted(pred_df["trade_date"].unique())

        all_ts_codes = pred_df["ts_code"].unique().tolist()
        daily_rows = db.execute(
            select(StockDaily.ts_code, StockDaily.trade_date, StockDaily.close).where(
                StockDaily.ts_code.in_(all_ts_codes),
                StockDaily.trade_date >= start_date,
                StockDaily.trade_date <= end_date,
            )
        ).all()

        price_df = pd.DataFrame([
            {"ts_code": r.ts_code, "trade_date": r.trade_date, "close": r.close}
            for r in daily_rows
        ])
        if price_df.empty:
            return {}

        price_pivot = price_df.pivot(index="trade_date", columns="ts_code", values="close")
        daily_ret = price_pivot.pct_change()

        group_nav = {f"group_{i+1}": {} for i in range(n_groups)}
        group_nav["long_short"] = {}
        cum_nav = {f"group_{i+1}": 1.0 for i in range(n_groups)}
        cum_nav["long_short"] = 1.0

        prev_date = None
        for td in trade_dates:
            if td not in pred_df["trade_date"].values:
                continue

            day_pred = pred_df[pred_df["trade_date"] == td].sort_values("score", ascending=False)
            n_stocks = len(day_pred)
            if n_stocks < n_groups:
                continue

            group_size = n_stocks // n_groups
            groups = {}
            for g in range(n_groups):
                start_idx = g * group_size
                end_idx = start_idx + group_size if g < n_groups - 1 else n_stocks
                groups[f"group_{g+1}"] = day_pred.iloc[start_idx:end_idx]["ts_code"].tolist()

            if prev_date is not None and td in daily_ret.index:
                for gname, stocks in groups.items():
                    valid_stocks = [s for s in stocks if s in daily_ret.columns]
                    if valid_stocks:
                        avg_ret = daily_ret.loc[td, valid_stocks].mean()
                        if pd.notna(avg_ret):
                            cum_nav[gname] *= (1 + avg_ret)

                top_stocks = [s for s in groups["group_1"] if s in daily_ret.columns]
                bottom_stocks = [s for s in groups[f"group_{n_groups}"] if s in daily_ret.columns]
                if top_stocks and bottom_stocks:
                    long_ret = daily_ret.loc[td, top_stocks].mean()
                    short_ret = daily_ret.loc[td, bottom_stocks].mean()
                    if pd.notna(long_ret) and pd.notna(short_ret):
                        cum_nav["long_short"] *= (1 + long_ret - short_ret)

            date_str = td.isoformat() if hasattr(td, "isoformat") else str(td)
            for gname in cum_nav:
                group_nav[gname][date_str] = round(cum_nav[gname], 6)

            prev_date = td

        return group_nav
