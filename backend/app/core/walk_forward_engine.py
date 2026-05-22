"""
WalkForwardEngine: 滚动窗口时间序列交叉验证

用户提供总时间范围和窗口参数，系统自动生成多个 (train, valid, test) 片段，
每个片段独立训练模型并计算指标，最终汇总结果。
只保存最后一个窗口训练出的模型用于线上预测。
"""

import os
import io
import sys
import copy
import logging
import pickle
from datetime import date, datetime, timezone, timedelta
from dateutil.relativedelta import relativedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from sqlalchemy import select, update

from app.config import get_settings
from app.database import SyncSessionLocal
from app.core.qlib_init import ensure_qlib_init
from app.core.model_engine import (
    MODEL_REGISTRY, DEFAULT_HYPERPARAMS, SUPPORTED_HANDLERS,
    HANDLER_INPUT_SIZE, FEATURE_PROCESSORS, LABEL_LEARN_PROCESSORS,
    LABEL_INFER_PROCESSORS, LABEL_PRESETS, DEFAULT_LABEL_EXPR,
    FlushingCapture, ModelEngine,
)
from app.models.model import ModelVersion, TrainingTask, TaskStatus
from qlib.utils import init_instance_by_config

logger = logging.getLogger(__name__)


def _sanitize_for_json(obj):
    """递归清理 dict/list 中的 NaN/Inf，替换为 None，确保 PostgreSQL JSON 兼容"""
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


class WalkForwardEngine:
    """滚动窗口训练引擎"""

    def __init__(self):
        settings = get_settings()
        self.model_save_dir = os.path.expanduser(settings.MODEL_SAVE_DIR)
        Path(self.model_save_dir).mkdir(parents=True, exist_ok=True)
        ensure_qlib_init()

    @staticmethod
    def generate_windows(wf_config: dict) -> list[dict]:
        """
        根据 wf_config 生成所有滚动窗口。

        wf_config 格式:
        {
            "total_start": "2015-01-01",
            "total_end": "2025-12-31",
            "train_months": 60,      # 训练窗口长度(月)
            "valid_months": 6,       # 验证窗口长度(月)
            "test_months": 6,        # 测试窗口长度(月)
            "step_months": 6,        # 滚动步长(月)
        }

        返回: [{"train_start": date, "train_end": date, "valid_start": date,
                 "valid_end": date, "test_start": date, "test_end": date}, ...]
        """
        total_start = date.fromisoformat(wf_config["total_start"])
        total_end = date.fromisoformat(wf_config["total_end"])
        train_months = wf_config["train_months"]
        valid_months = wf_config["valid_months"]
        test_months = wf_config["test_months"]
        step_months = wf_config["step_months"]

        windows = []
        cursor = total_start

        while True:
            train_start = cursor
            train_end = train_start + relativedelta(months=train_months) - timedelta(days=1)
            valid_start = train_end + timedelta(days=1)
            valid_end = valid_start + relativedelta(months=valid_months) - timedelta(days=1)
            test_start = valid_end + timedelta(days=1)
            test_end = test_start + relativedelta(months=test_months) - timedelta(days=1)

            if test_end > total_end:
                test_end = total_end
                if test_start > total_end:
                    break

            windows.append({
                "train_start": train_start.isoformat(),
                "train_end": train_end.isoformat(),
                "valid_start": valid_start.isoformat(),
                "valid_end": valid_end.isoformat(),
                "test_start": test_start.isoformat(),
                "test_end": test_end.isoformat(),
            })

            cursor = cursor + relativedelta(months=step_months)

            if cursor + relativedelta(months=train_months + valid_months) > total_end:
                break

        return windows

    def train_walk_forward(self, task_id: int, progress_callback=None) -> dict:
        """
        执行 Walk-Forward 训练。

        对每个窗口：构建数据集 → 训练模型 → 在 test 上预测 → 计算 IC 指标
        最后一个窗口的模型会被保存用于线上预测。
        """
        db = SyncSessionLocal()
        try:
            task = db.execute(
                select(TrainingTask).where(TrainingTask.id == task_id)
            ).scalar_one_or_none()

            if not task:
                raise ValueError(f"训练任务 {task_id} 不存在")

            if task.status not in (TaskStatus.PENDING, TaskStatus.FAILED):
                return {"skipped": True, "reason": f"任务状态为 {task.status}"}

            task.status = TaskStatus.RUNNING
            db.commit()

            model_type = task.model_type.lower()
            if model_type not in MODEL_REGISTRY:
                raise ValueError(f"不支持的模型类型: {model_type}")

            wf_config = task.wf_config
            if not wf_config:
                raise ValueError("Walk-Forward 配置为空")

            windows = self.generate_windows(wf_config)
            if not windows:
                raise ValueError("无法生成有效的滚动窗口")

            label_expr = task.label_expr or DEFAULT_LABEL_EXPR
            user_hyperparams = task.hyperparams or {}
            merged_hyperparams = {**DEFAULT_HYPERPARAMS.get(model_type, {}), **user_hyperparams}

            handler_class = task.dataset if task.dataset in SUPPORTED_HANDLERS else "Alpha158"
            input_size = HANDLER_INPUT_SIZE.get(handler_class, 20)

            is_tra = model_type == "tra"
            if is_tra:
                tra_num_states = merged_hyperparams.get("tra_config", {}).get("num_states", 3)
                tra_seq_len = merged_hyperparams.pop("seq_len", 60)
                tra_horizon = merged_hyperparams.pop("horizon", None)
                if tra_horizon is None:
                    tra_horizon = ModelEngine._guess_label_horizon(label_expr)
                tra_batch_size = merged_hyperparams.pop("batch_size", -1)

                mc = dict(merged_hyperparams.get("model_config", {}))
                mc["input_size"] = input_size
                merged_hyperparams["model_config"] = mc

            window_results = []
            last_model = None
            last_dataset = None
            last_window = None

            if progress_callback:
                progress_callback(f"共 {len(windows)} 个窗口")

            for i, window in enumerate(windows):
                if progress_callback:
                    progress_callback(f"窗口 {i+1}/{len(windows)} 训练中")

                logger.info(f"Walk-Forward 窗口 {i+1}/{len(windows)}: "
                           f"train={window['train_start']}~{window['train_end']}, "
                           f"test={window['test_start']}~{window['test_end']}")

                handler_config = self._build_handler_config(
                    handler_class=handler_class,
                    start_time=window["train_start"],
                    end_time=window["test_end"],
                    instruments=task.market,
                    fit_start_time=window["train_start"],
                    fit_end_time=window["train_end"],
                    label_expr=label_expr,
                )

                segments = {
                    "train": (window["train_start"], window["train_end"]),
                    "valid": (window["valid_start"], window["valid_end"]),
                    "test": (window["test_start"], window["test_end"]),
                }

                if is_tra:
                    dataset_config = {
                        "class": "MTSDatasetH",
                        "module_path": "qlib.contrib.data.dataset",
                        "kwargs": {
                            "handler": handler_config,
                            "segments": segments,
                            "seq_len": tra_seq_len,
                            "horizon": tra_horizon,
                            "num_states": tra_num_states,
                            "batch_size": tra_batch_size,
                            "input_size": input_size,
                        },
                    }
                else:
                    dataset_config = {
                        "class": "DatasetH",
                        "module_path": "qlib.data.dataset",
                        "kwargs": {"handler": handler_config, "segments": segments},
                    }

                model_config = {
                    "class": MODEL_REGISTRY[model_type],
                    "kwargs": copy.deepcopy(merged_hyperparams),
                }

                try:
                    dataset = init_instance_by_config(dataset_config)
                except (IndexError, ValueError, KeyError) as e:
                    logger.warning(f"Walk-Forward 窗口 {i+1} 数据不足，跳过: {e}")
                    window_results.append({
                        "window_idx": i,
                        **window,
                        "metrics": {"error": f"数据不足: {e}"},
                        "skipped": True,
                    })
                    continue

                model = init_instance_by_config(model_config)

                captured = FlushingCapture(task_id, lambda x: {}, flush_interval=30.0)
                old_stdout, old_stderr = sys.stdout, sys.stderr
                sys.stdout = captured
                sys.stderr = captured
                try:
                    model.fit(dataset)
                finally:
                    sys.stdout, sys.stderr = old_stdout, old_stderr

                if is_tra:
                    dataset.clear_memory()
                    model._inference_no_label = True
                pred = model.predict(dataset, segment="test")
                if is_tra:
                    model._inference_no_label = False
                metrics = self._compute_metrics(pred, dataset, "test")

                valid_metrics = {}
                try:
                    if is_tra:
                        model._inference_no_label = True
                    pred_valid = model.predict(dataset, segment="valid")
                    if is_tra:
                        model._inference_no_label = False
                    valid_metrics = self._compute_metrics(pred_valid, dataset, "valid")
                except Exception as e:
                    logger.warning(f"窗口 {i+1} 验证集预测失败: {e}")

                window_results.append({
                    "window_idx": i,
                    **window,
                    "metrics": metrics,
                    "valid_metrics": valid_metrics,
                })

                last_model = model
                last_dataset = dataset
                last_window = window

                wf_progress = {
                    "completed_windows": i + 1,
                    "total_windows": len(windows),
                    "window_results": window_results,
                }
                db.execute(
                    update(TrainingTask)
                    .where(TrainingTask.id == task_id)
                    .values(training_log=_sanitize_for_json({"wf_progress": wf_progress}))
                )
                db.commit()

            ic_values = [r["metrics"].get("ic") for r in window_results if r["metrics"].get("ic") is not None]
            icir_values = [r["metrics"].get("icir") for r in window_results if r["metrics"].get("icir") is not None]
            rank_ic_values = [r["metrics"].get("rank_ic") for r in window_results if r["metrics"].get("rank_ic") is not None]
            rank_icir_values = [r["metrics"].get("rank_icir") for r in window_results if r["metrics"].get("rank_icir") is not None]

            wf_summary = {
                "n_windows": len(windows),
                "window_results": window_results,
                "aggregate": {
                    "ic_mean": float(np.mean(ic_values)) if ic_values else None,
                    "ic_std": float(np.std(ic_values)) if ic_values else None,
                    "ic_min": float(np.min(ic_values)) if ic_values else None,
                    "ic_max": float(np.max(ic_values)) if ic_values else None,
                    "icir_mean": float(np.mean(icir_values)) if icir_values else None,
                    "rank_ic_mean": float(np.mean(rank_ic_values)) if rank_ic_values else None,
                    "rank_ic_std": float(np.std(rank_ic_values)) if rank_ic_values else None,
                    "rank_icir_mean": float(np.mean(rank_icir_values)) if rank_icir_values else None,
                },
            }

            if last_model is None:
                raise ValueError(
                    f"所有 {len(windows)} 个窗口均因数据不足被跳过，"
                    "请检查时间范围是否超出已同步的数据范围"
                )

            if progress_callback:
                progress_callback("保存最终模型")

            norm_stats = ModelEngine._extract_norm_stats(last_dataset)
            if norm_stats is not None:
                logger.info(f"Walk-Forward 提取归一化统计量: mean shape={norm_stats['mean_train'].shape}")

            version_str = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
            artifact_path = os.path.join(
                self.model_save_dir, f"{model_type}_{task.market}_{version_str}_wf.pkl"
            )
            with open(artifact_path, "wb") as f:
                if is_tra:
                    pickle.dump({
                        "model": last_model,
                        "tra_meta": {
                            "seq_len": tra_seq_len,
                            "horizon": tra_horizon,
                            "num_states": tra_num_states,
                            "input_size": input_size,
                        },
                        "norm_stats": norm_stats,
                    }, f)
                else:
                    pickle.dump({
                        "model": last_model,
                        "norm_stats": norm_stats,
                    }, f)

            final_metrics = window_results[-1]["metrics"] if window_results else {}

            feature_importance = self._get_feature_importance(last_model, model_type)

            model_version = ModelVersion(
                task_id=task_id,
                name=f"{model_type}_{task.market}_{version_str}_wf",
                model_type=model_type,
                version=version_str,
                artifact_path=artifact_path,
                dataset=task.dataset,
                market=task.market,
                ic=final_metrics.get("ic"),
                icir=final_metrics.get("icir"),
                rank_ic=final_metrics.get("rank_ic"),
                rank_icir=final_metrics.get("rank_icir"),
                feature_importance=feature_importance,
                label_expr=label_expr,
                wf_summary=wf_summary,
            )
            db.add(model_version)

            task.status = TaskStatus.SUCCESS
            task.training_log = _sanitize_for_json({"wf_progress": wf_summary})
            db.commit()
            db.refresh(model_version)

            logger.info(f"Walk-Forward 训练完成: task_id={task_id}, model_id={model_version.id}, "
                       f"windows={len(windows)}, ic_mean={wf_summary['aggregate'].get('ic_mean')}")
            return {
                "model_id": model_version.id,
                "metrics": final_metrics,
                "wf_summary": wf_summary,
                "artifact_path": artifact_path,
            }

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error_message = str(e)
            db.commit()
            logger.error(f"Walk-Forward 训练失败: task_id={task_id}, error={e}")
            raise
        finally:
            db.close()

    def _build_handler_config(self, handler_class, start_time, end_time,
                              instruments, fit_start_time=None, fit_end_time=None,
                              label_expr=None):
        """构建 handler 配置"""
        expr = label_expr or DEFAULT_LABEL_EXPR
        kwargs = {
            "start_time": start_time,
            "end_time": end_time,
            "instruments": instruments,
            "infer_processors": FEATURE_PROCESSORS + LABEL_INFER_PROCESSORS,
            "learn_processors": LABEL_LEARN_PROCESSORS,
            "label": ([expr], ["LABEL0"]),
            "process_type": "append",
        }
        if fit_start_time and fit_end_time:
            kwargs["fit_start_time"] = fit_start_time
            kwargs["fit_end_time"] = fit_end_time

        return {
            "class": handler_class,
            "module_path": "qlib.contrib.data.handler",
            "kwargs": kwargs,
        }

    def _compute_metrics(self, pred, dataset, segment: str) -> dict:
        """计算 IC 指标"""
        from app.core.model_engine import ModelEngine
        pred_s, label_s = ModelEngine._extract_pred_and_label(pred, dataset, segment)
        aligned = pd.concat([pred_s.rename("pred"), label_s.rename("label")], axis=1).dropna()

        ic_list, rank_ic_list, ls_returns = [], [], []

        for dt in aligned.index.get_level_values(0).unique():
            sub = aligned[aligned.index.get_level_values(0) == dt]
            if len(sub) < 10:
                continue

            if sub["pred"].std() == 0 or sub["label"].std() == 0:
                continue

            ic, _ = stats.pearsonr(sub["pred"], sub["label"])
            rank_ic, _ = stats.spearmanr(sub["pred"], sub["label"])

            if np.isnan(ic) or np.isnan(rank_ic):
                continue

            ic_list.append(ic)
            rank_ic_list.append(rank_ic)

            n = len(sub)
            top_k = max(n // 5, 1)
            sorted_sub = sub.sort_values("pred", ascending=False)
            ls_returns.append(
                sorted_sub["label"].iloc[:top_k].mean() - sorted_sub["label"].iloc[-top_k:].mean()
            )

        ic_s = pd.Series(ic_list)
        ric_s = pd.Series(rank_ic_list)
        ls_s = pd.Series(ls_returns)

        metrics = {}
        if len(ic_s) > 0:
            metrics["ic"] = float(ic_s.mean())
            metrics["icir"] = float(ic_s.mean() / ic_s.std()) if ic_s.std() > 0 else None
            metrics["ic_positive_ratio"] = float((ic_s > 0).mean())
        if len(ric_s) > 0:
            metrics["rank_ic"] = float(ric_s.mean())
            metrics["rank_icir"] = float(ric_s.mean() / ric_s.std()) if ric_s.std() > 0 else None
        if len(ls_s) > 0:
            metrics["long_short_annualized"] = float(ls_s.mean() * 252)

        for k, v in list(metrics.items()):
            if v is not None and (np.isnan(v) or np.isinf(v)):
                metrics[k] = None

        return metrics

    def _get_feature_importance(self, model, model_type: str) -> Optional[dict]:
        try:
            if model_type in ("lightgbm", "xgboost", "catboost"):
                importance = model.get_feature_importance()
                if isinstance(importance, dict):
                    return importance
                elif hasattr(importance, "tolist"):
                    return {f"feature_{i}": v for i, v in enumerate(importance.tolist())}
        except Exception:
            pass
        return None
