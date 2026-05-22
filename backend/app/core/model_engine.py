import os
import io
import re
import sys
import time
import logging
import pickle
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import qlib
from qlib.data import D
from app.core.qlib_init import ensure_qlib_init
from qlib.contrib.model.gbdt import LGBModel
from qlib.data.dataset.handler import DataHandlerLP
from qlib.data.dataset import DatasetH
from qlib.utils import init_instance_by_config
from scipy import stats
from sqlalchemy import select, update

from app.config import get_settings
from app.database import SyncSessionLocal
from app.models.model import ModelVersion, ModelPrediction, TrainingTask, TaskStatus

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Monkey-patch qlib TRA: fix pandas attribute-access & empty-metrics issues
# ---------------------------------------------------------------------------
try:
    import qlib.contrib.model.pytorch_tra as _tra_mod

    def _patched_evaluate(pred):
        pred = pred.rank(pct=True)
        score = pred["score"]
        label = pred["label"]
        diff = score - label
        return {
            "MSE": (diff ** 2).mean(),
            "MAE": diff.abs().mean(),
            "IC": score.corr(label, method="spearman"),
        }

    _tra_mod.evaluate = _patched_evaluate

    import torch  # noqa: E401
    from tqdm import tqdm  # noqa: E401

    def _fixed_test_epoch(self, epoch, data_set, return_pred=False,
                          prefix="test", is_pretrain=False):
        self.model.eval()
        self.tra.eval()
        data_set.eval()

        # 推理模式下禁止 transport 使用真实标签，防止未来函数泄露
        no_label = getattr(self, "_inference_no_label", False)

        preds = []
        probs = []
        P_all = []
        metrics = []
        for batch in tqdm(data_set):
            data = batch["data"]
            state = batch["state"]
            label = batch["label"]
            count = batch["daily_count"]
            index = batch["daily_index"] if self.use_daily_transport else batch["index"]

            with torch.no_grad():
                hidden = self.model(data)
                all_preds_t, choice, prob = self.tra(hidden, state)

            label_degenerate = (
                torch.isnan(label).all()
                or (label.numel() > 1 and label.std().item() < 1e-8)
            )
            if no_label or label_degenerate:
                if self.transport_method == "router":
                    if self.use_daily_transport:
                        pred_parts = []
                        start = 0
                        for i, cnt in enumerate(count):
                            slc = slice(start, start + cnt)
                            start += cnt
                            pred_parts.append(
                                all_preds_t[slc][:, prob[i].argmax(dim=-1)]
                            )
                        pred = torch.cat(pred_parts, dim=0)
                    else:
                        pred = all_preds_t[
                            torch.arange(len(all_preds_t)),
                            prob.argmax(dim=-1),
                        ]
                else:
                    if self.use_daily_transport:
                        pred_parts = []
                        start = 0
                        for i, cnt in enumerate(count):
                            slc = slice(start, start + cnt)
                            start += cnt
                            pred_parts.append(
                                (prob[i] * all_preds_t[slc]).sum(dim=1)
                            )
                        pred = torch.cat(pred_parts, dim=0)
                    else:
                        pred = (prob * all_preds_t).sum(dim=1)
            elif is_pretrain or self.transport_method != "none":
                loss, pred, L, P = self.transport_fn(
                    all_preds_t, label, choice, prob,
                    state.mean(dim=1), count,
                    self.transport_method if not is_pretrain else "oracle",
                    self.alpha, training=False,
                )
                data_set.assign_data(index, L)
                if P is not None and return_pred:
                    P_all.append(pd.DataFrame(P.cpu().numpy(), index=index))
            else:
                pred = all_preds_t.mean(dim=1)

            X = np.c_[pred.cpu().numpy(), label.cpu().numpy(),
                       all_preds_t.cpu().numpy()]
            columns = ["score", "label"] + [
                "score_%d" % d for d in range(all_preds_t.shape[1])
            ]
            pred = pd.DataFrame(X, index=batch["index"], columns=columns)
            metrics.append(_patched_evaluate(pred))

            if return_pred:
                preds.append(pred)
                if prob is not None:
                    cols = ["prob_%d" % d for d in range(all_preds_t.shape[1])]
                    probs.append(pd.DataFrame(
                        prob.cpu().numpy(), index=index, columns=cols))

        metrics_df = pd.DataFrame(metrics)
        if metrics_df.empty:
            metrics_dict = {"MSE": float("nan"), "MAE": float("nan"),
                            "IC": float("nan"), "ICIR": float("nan")}
        else:
            ic = metrics_df["IC"]
            metrics_dict = {
                "MSE": metrics_df["MSE"].mean(),
                "MAE": metrics_df["MAE"].mean(),
                "IC": ic.mean(),
                "ICIR": ic.mean() / ic.std() if ic.std() != 0 else float("nan"),
            }

        if getattr(self, "_writer", None) is not None and epoch >= 0 and not is_pretrain:
            for key, value in metrics_dict.items():
                self._writer.add_scalar(prefix + "/" + key, value, epoch)

        if return_pred:
            preds = pd.concat(preds, axis=0) if preds else pd.DataFrame()
            if hasattr(preds, "index") and len(preds):
                preds.index = data_set.restore_index(preds.index)
                preds.index = preds.index.swaplevel()
                preds.sort_index(inplace=True)
            if probs:
                probs = pd.concat(probs, axis=0)
                if self.use_daily_transport:
                    probs.index = data_set.restore_daily_index(probs.index)
                else:
                    probs.index = data_set.restore_index(probs.index)
                    probs.index = probs.index.swaplevel()
                    probs.sort_index(inplace=True)
            if len(P_all):
                P_all = pd.concat(P_all, axis=0)
            return metrics_dict, preds, probs, P_all

        return metrics_dict, [], [], []

    _tra_mod.TRAModel.test_epoch = _fixed_test_epoch
    logger.info("Patched qlib TRAModel.test_epoch for pandas compatibility")

    _original_train_epoch = _tra_mod.TRAModel.train_epoch

    def _safe_train_epoch(self, epoch, data_set, is_pretrain=False):
        """Wrap train_epoch to guard against ZeroDivisionError when dataset is empty."""
        try:
            return _original_train_epoch(self, epoch, data_set, is_pretrain=is_pretrain)
        except ZeroDivisionError:
            logger.warning(f"TRA train_epoch epoch={epoch}: dataset is empty (total_count=0), returning inf loss")
            return float("inf")

    _tra_mod.TRAModel.train_epoch = _safe_train_epoch
    logger.info("Patched qlib TRAModel.train_epoch for zero-division guard")
except Exception:
    logger.debug("qlib TRA monkey-patch skipped (module not available)")

MODEL_REGISTRY = {
    "lightgbm": "qlib.contrib.model.gbdt.LGBModel",
    "xgboost": "qlib.contrib.model.xgboost.XGBModel",
    "catboost": "qlib.contrib.model.catboost_model.CatBoostModel",
    "mlp": "qlib.contrib.model.pytorch_nn.DNNModel",
    "lstm": "qlib.contrib.model.pytorch_lstm.LSTM",
    "gru": "qlib.contrib.model.pytorch_gru.GRU",
    "transformer": "qlib.contrib.model.pytorch_transformer.Transformer",
    "alstm": "qlib.contrib.model.pytorch_alstm.ALSTM",
    "localformer": "qlib.contrib.model.pytorch_localformer.LocalformerModel",
    "tra": "qlib.contrib.model.pytorch_tra.TRAModel",
    "tsgru": "app.core.models.tsgru.TSGRUModel",
}


SUPPORTED_HANDLERS = {"Alpha158", "Alpha360"}

HANDLER_INPUT_SIZE = {
    "Alpha360": 6,
    "Alpha158": 20,
}

DEFAULT_HYPERPARAMS = {
    "lightgbm": {
        "loss": "mse",
        "colsample_bytree": 0.8879,
        "learning_rate": 0.0421,
        "subsample": 0.8789,
        "lambda_l1": 40.0,
        "lambda_l2": 5.0,
        "max_depth": 8,
        "num_leaves": 210,
        "num_threads": 20,
        "early_stopping_rounds": 50,
        "num_boost_round": 1000,
    },
    "xgboost": {
        "colsample_bytree": 0.8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "max_depth": 8,
        "reg_alpha": 5.0,
        "reg_lambda": 10.0,
        "n_estimators": 1000,
        "early_stopping_rounds": 50,
    },
    "catboost": {
        "learning_rate": 0.05,
        "depth": 8,
        "l2_leaf_reg": 10.0,
        "iterations": 1000,
        "early_stopping_rounds": 50,
        "verbose": 100,
    },
    "transformer": {
        "d_feat": 6,
        "d_model": 64,
        "nhead": 2,
        "num_layers": 2,
        "dropout": 0.3,
        "n_epochs": 100,
        "lr": 0.0001,
        "batch_size": 2048,
        "early_stop": 10,
        "loss": "mse",
        "optimizer": "adam",
        "GPU": -1,
    },
    "alstm": {
        "d_feat": 6,
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.0,
        "n_epochs": 200,
        "lr": 0.001,
        "batch_size": 2000,
        "early_stop": 20,
        "loss": "mse",
        "optimizer": "adam",
        "GPU": -1,
    },
    "localformer": {
        "d_feat": 20,
        "d_model": 64,
        "nhead": 2,
        "num_layers": 2,
        "dropout": 0,
        "n_epochs": 100,
        "lr": 0.0001,
        "batch_size": 2048,
        "early_stop": 10,
        "loss": "mse",
        "optimizer": "adam",
        "reg": 0.001,
        "n_jobs": 1,
        "GPU": -1,
    },
    "tra": {
        "model_config": {
            "input_size": 6,
            "hidden_size": 64,
            "num_layers": 2,
            "rnn_arch": "GRU",
            "use_attn": True,
            "dropout": 0.0,
        },
        "tra_config": {
            "num_states": 3,
            "hidden_size": 8,
            "tau": 1.0,
            "src_info": "LR_TPE",
        },
        "model_type": "RNN",
        "lr": 1e-3,
        "n_epochs": 50,
        "early_stop": 8,
        "lamb": 2.0,
        "rho": 0.99,
        "transport_method": "router",
        "memory_mode": "sample",
    },
    "tsgru": {
        "d_feat": 6,
        "hidden_size": 64,
        "num_layers": 2,
        "scales": "1,5,20",
        "decomp_kernel": 25,
        "dropout": 0.1,
        "n_epochs": 100,
        "lr": 0.001,
        "batch_size": 2048,
        "early_stop": 10,
        "loss": "mse",
        "optimizer": "adam",
        "GPU": -1,
    },
}

LABEL_PRESETS = {
    "ret_1d": "Ref($close, -2)/Ref($close, -1) - 1",
    "ret_3d": "Ref($close, -4)/Ref($close, -1) - 1",
    "ret_5d": "Ref($close, -6)/Ref($close, -1) - 1",
    "ret_10d": "Ref($close, -11)/Ref($close, -1) - 1",
    "ret_20d": "Ref($close, -21)/Ref($close, -1) - 1",
}
DEFAULT_LABEL_EXPR = "Ref($close, -6)/Ref($close, -1) - 1"

FEATURE_PROCESSORS = [
    {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
    {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
]

LABEL_LEARN_PROCESSORS = [
    {"class": "DropnaLabel"},
    {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
]

LABEL_INFER_PROCESSORS = [
    {"class": "Fillna", "kwargs": {"fields_group": "label"}},
]


class FlushingCapture(io.StringIO):
    """包装 StringIO，定期将已解析的训练指标增量刷新到 DB，支持前端实时展示。
    内部维护一个 _metric_lines 列表，只保留有意义的指标行（过滤 tqdm 进度条噪音）。
    """

    def __init__(self, task_id: int, parse_fn, flush_interval: float = 30.0):
        super().__init__()
        self._task_id = task_id
        self._parse_fn = parse_fn
        self._flush_interval = flush_interval
        self._last_flush = time.time()
        self._metric_lines: list[str] = []

    def write(self, s):
        result = super().write(s)
        # 提取含指标关键词的行，过滤 tqdm 进度条
        for line in s.split("\n"):
            stripped = line.strip()
            if not stripped:
                continue
            # 跳过 tqdm 进度条行（含 |、it/s、%| 等特征）
            if "it/s" in stripped or "it/s]" in stripped:
                continue
            if stripped.startswith(("\r", "\x1b")):
                continue
            # 保留含有指标信息的行
            if any(kw in stripped for kw in (
                "metric", "Metric", "IC", "loss", "Loss", "MSE", "MAE",
                "Epoch", "epoch", "valid", "train", "test", "early_stop",
            )):
                self._metric_lines.append(stripped)

        now = time.time()
        if now - self._last_flush >= self._flush_interval:
            self._last_flush = now
            self._flush_to_db()
        return result

    def get_metric_text(self) -> str:
        """返回只含指标行的文本，用于解析训练曲线"""
        return "\n".join(self._metric_lines)

    def _flush_to_db(self):
        try:
            parsed = self._parse_fn(self.get_metric_text())
            if parsed.get("metrics"):
                db = SyncSessionLocal()
                try:
                    db.execute(
                        update(TrainingTask)
                        .where(TrainingTask.id == self._task_id)
                        .values(training_log=parsed)
                    )
                    db.commit()
                finally:
                    db.close()
        except Exception:
            pass


class ModelEngine:
    """模型训练引擎，基于 Qlib 构建和训练量化模型"""

    def __init__(self):
        settings = get_settings()
        self.model_save_dir = os.path.expanduser(settings.MODEL_SAVE_DIR)
        Path(self.model_save_dir).mkdir(parents=True, exist_ok=True)
        ensure_qlib_init()

    def train_model(self, task_id: int) -> dict:
        """
        根据配置训练 Qlib 模型
        支持 LightGBM, XGBoost, CatBoost, MLP, LSTM, GRU
        """
        db = SyncSessionLocal()
        try:
            task = db.execute(
                select(TrainingTask).where(TrainingTask.id == task_id)
            ).scalar_one_or_none()

            if not task:
                raise ValueError(f"训练任务 {task_id} 不存在")

            if task.status not in (TaskStatus.PENDING, TaskStatus.FAILED):
                logger.warning(f"跳过训练: task_id={task_id}, 当前状态={task.status}")
                return {"skipped": True, "reason": f"任务状态为 {task.status}，非 pending/failed"}

            if task.auto_tune:
                if task.model_type.lower() == "tra":
                    logger.warning(f"TRA 模型不支持自动调参（有状态数据集），跳过调参直接训练: task_id={task_id}")
                    task.auto_tune = False
                    db.commit()
                else:
                    db.close()
                    return self.auto_tune_model(task_id)

            task.status = TaskStatus.RUNNING
            db.commit()

            model_type = task.model_type.lower()
            if model_type not in MODEL_REGISTRY:
                raise ValueError(f"不支持的模型类型: {model_type}")

            user_hyperparams = task.hyperparams or {}
            merged_hyperparams = {**DEFAULT_HYPERPARAMS.get(model_type, {}), **user_hyperparams}

            # 解析标签表达式
            label_expr = task.label_expr or DEFAULT_LABEL_EXPR

            handler_class = task.dataset if task.dataset in SUPPORTED_HANDLERS else "Alpha158"
            input_size = HANDLER_INPUT_SIZE.get(handler_class, 20)
            handler_config = self._build_handler_config(
                handler_class=handler_class,
                start_time=task.train_start.isoformat(),
                end_time=task.test_end.isoformat(),
                instruments=task.market,
                fit_start_time=task.train_start.isoformat(),
                fit_end_time=task.train_end.isoformat(),
                label_expr=label_expr,
            )

            segments = {
                "train": (task.train_start.isoformat(), task.train_end.isoformat()),
                "valid": (task.valid_start.isoformat(), task.valid_end.isoformat()),
                "test": (task.test_start.isoformat(), task.test_end.isoformat()),
            }

            if model_type == "tra":
                tra_num_states = merged_hyperparams.get("tra_config", {}).get("num_states", 3)
                tra_seq_len = merged_hyperparams.pop("seq_len", 60)
                tra_horizon = merged_hyperparams.pop("horizon", None)
                if tra_horizon is None:
                    tra_horizon = self._guess_label_horizon(task.label_expr or "")
                tra_batch_size = merged_hyperparams.pop("batch_size", -1)

                mc = dict(merged_hyperparams.get("model_config", {}))
                mc["input_size"] = input_size
                merged_hyperparams["model_config"] = mc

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
                model_config = {
                    "class": MODEL_REGISTRY[model_type],
                    "kwargs": merged_hyperparams,
                }
            else:
                dataset_config = {
                    "class": "DatasetH",
                    "module_path": "qlib.data.dataset",
                    "kwargs": {
                        "handler": handler_config,
                        "segments": segments,
                    },
                }
                model_config = {
                    "class": MODEL_REGISTRY[model_type],
                    "kwargs": merged_hyperparams,
                }

            logger.info(
                f"训练配置: handler={handler_class}, market={task.market}, "
                f"model={model_type}, hyperparams keys={list(merged_hyperparams.keys())}, "
                f"processors={len(handler_config['kwargs'].get('infer_processors', []))} infer + "
                f"{len(handler_config['kwargs'].get('learn_processors', []))} learn"
            )

            dataset = init_instance_by_config(dataset_config)
            norm_stats = self._extract_norm_stats(dataset)
            if norm_stats is not None:
                logger.info(f"提取归一化统计量: mean shape={norm_stats['mean_train'].shape}")
            model = init_instance_by_config(model_config)

            captured = FlushingCapture(task_id, self._parse_training_log, flush_interval=10.0)
            old_stdout, old_stderr = sys.stdout, sys.stderr
            sys.stdout = captured
            sys.stderr = captured
            try:
                model.fit(dataset)
            finally:
                sys.stdout, sys.stderr = old_stdout, old_stderr

            training_log = self._parse_training_log(captured.get_metric_text())
            task.training_log = training_log
            db.commit()

            if model_type == "tra":
                dataset.clear_memory()
                model._inference_no_label = True
            pred = model.predict(dataset, segment="test")
            if model_type == "tra":
                model._inference_no_label = False

            metrics = self._compute_all_metrics(pred, dataset, segment="test")

            # 同时计算验证集指标
            if model_type == "tra":
                model._inference_no_label = True
            pred_valid = model.predict(dataset, segment="valid")
            if model_type == "tra":
                model._inference_no_label = False
            valid_metrics = self._compute_all_metrics(pred_valid, dataset, segment="valid")
            logger.info(f"验证集指标: {valid_metrics}")
            logger.info(f"测试集指标: {metrics}")

            # 将 valid_metrics 保存到 training_log 中
            training_log["valid_metrics"] = valid_metrics
            training_log["test_metrics"] = metrics
            task.training_log = training_log
            db.commit()

            version_str = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
            artifact_path = os.path.join(
                self.model_save_dir, f"{model_type}_{task.market}_{version_str}.pkl"
            )
            with open(artifact_path, "wb") as f:
                if model_type == "tra":
                    pickle.dump({
                        "model": model,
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
                        "model": model,
                        "norm_stats": norm_stats,
                    }, f)

            feature_importance = self._get_feature_importance_from_model(model, model_type)

            model_version = ModelVersion(
                task_id=task_id,
                name=f"{model_type}_{task.market}_{version_str}",
                model_type=model_type,
                version=version_str,
                artifact_path=artifact_path,
                dataset=task.dataset,
                market=task.market,
                ic=metrics.get("ic"),
                icir=metrics.get("icir"),
                rank_ic=metrics.get("rank_ic"),
                rank_icir=metrics.get("rank_icir"),
                feature_importance=feature_importance,
                label_expr=label_expr,
            )
            db.add(model_version)

            task.status = TaskStatus.SUCCESS
            db.commit()
            db.refresh(model_version)

            logger.info(f"模型训练完成: task_id={task_id}, model_id={model_version.id}")
            return {
                "model_id": model_version.id,
                "metrics": metrics,
                "artifact_path": artifact_path,
            }

        except (KeyboardInterrupt, SystemExit) as e:
            sys.stdout, sys.stderr = old_stdout, old_stderr
            logger.warning(f"训练被终止: task_id={task_id}")

            training_log = self._parse_training_log(captured.get_metric_text())
            task.training_log = training_log
            has_trained = bool(training_log.get("metrics"))

            if has_trained and model is not None:
                try:
                    logger.info(f"尝试保存已终止训练的当前模型: task_id={task_id}")
                    if model_type == "tra":
                        model._inference_no_label = True
                    pred = model.predict(dataset, segment="test")
                    metrics = self._compute_all_metrics(pred, dataset, segment="test")

                    version_str = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
                    artifact_path = os.path.join(
                        self.model_save_dir, f"{model_type}_{task.market}_{version_str}_cancelled.pkl"
                    )
                    with open(artifact_path, "wb") as f:
                        if model_type == "tra":
                            pickle.dump({
                                "model": model,
                                "tra_meta": {
                                    "seq_len": tra_seq_len,
                                    "horizon": tra_horizon,
                                    "num_states": tra_num_states,
                                    "input_size": input_size,
                                },
                            }, f)
                        else:
                            pickle.dump(model, f)

                    feature_importance = self._get_feature_importance_from_model(model, model_type)
                    model_version = ModelVersion(
                        task_id=task_id,
                        name=f"{model_type}_{task.market}_{version_str}_cancelled",
                        model_type=model_type,
                        version=version_str,
                        artifact_path=artifact_path,
                        dataset=task.dataset,
                        market=task.market,
                        ic=metrics.get("ic"),
                        icir=metrics.get("icir"),
                        rank_ic=metrics.get("rank_ic"),
                        rank_icir=metrics.get("rank_icir"),
                        feature_importance=feature_importance,
                        label_expr=label_expr,
                    )
                    db.add(model_version)
                    task.status = TaskStatus.CANCELLED
                    task.error_message = "训练被手动终止，已保存当前最优模型"
                    db.commit()
                    logger.info(f"已终止训练并保存模型: task_id={task_id}, model_id={model_version.id}")
                    return {"model_id": model_version.id, "metrics": metrics, "cancelled": True}
                except Exception as save_err:
                    logger.warning(f"终止后保存模型失败: {save_err}")

            task.status = TaskStatus.CANCELLED
            task.error_message = "训练被手动终止"
            db.commit()
            return {"cancelled": True}

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error_message = str(e)
            db.commit()
            logger.error(f"模型训练失败: task_id={task_id}, error={e}")
            raise
        finally:
            db.close()

    @staticmethod
    def _extract_norm_stats(dataset) -> Optional[dict]:
        """从 dataset 的 handler 中提取已拟合的 RobustZScoreNorm 统计量"""
        handler = getattr(dataset, "handler", None)
        if handler is None:
            return None
        processors = getattr(handler, "infer_processors", [])
        for proc in processors:
            if hasattr(proc, "mean_train") and hasattr(proc, "std_train"):
                return {
                    "mean_train": np.array(proc.mean_train, dtype=np.float32),
                    "std_train": np.array(proc.std_train, dtype=np.float32),
                }
        return None

    @staticmethod
    def _apply_norm_to_mts_dataset(dataset, norm_stats: dict):
        """将保存的归一化统计量应用到 MTSDatasetH 的 _data 上"""
        mean = norm_stats["mean_train"]
        std = norm_stats["std_train"]
        n_feats = dataset._data.shape[1]
        if len(mean) != n_feats:
            logger.warning(
                f"norm_stats 维度 ({len(mean)}) != 数据特征数 ({n_feats})，跳过归一化"
            )
            return
        dataset._data = (dataset._data - mean) / std
        dataset._data = np.clip(dataset._data, -3, 3)
        np.nan_to_num(dataset._data, copy=False)

    @staticmethod
    def _apply_norm_to_dataset(dataset, norm_stats: dict):
        """将保存的归一化统计量应用到 DatasetH handler 的 feature 数据上"""
        handler = dataset.handler
        df = handler._data
        feature_cols = [c for c in df.columns if c[0] == "feature"]
        if not feature_cols:
            return
        mean = norm_stats["mean_train"]
        std = norm_stats["std_train"]
        if len(mean) != len(feature_cols):
            logger.warning(
                f"norm_stats 维度 ({len(mean)}) != feature 列数 ({len(feature_cols)})，跳过归一化"
            )
            return
        X = df[feature_cols].values.astype(np.float32)
        X = (X - mean) / std
        X = np.clip(X, -3, 3)
        np.nan_to_num(X, copy=False)
        df[feature_cols] = X

    def _build_handler_config(
        self,
        handler_class: str,
        start_time: str,
        end_time: str,
        instruments: str,
        fit_start_time: str = None,
        fit_end_time: str = None,
        label_expr: str = None,
        skip_norm: bool = False,
    ) -> dict:
        """构建 handler 配置，包含特征预处理和标签处理流程"""
        expr = label_expr or DEFAULT_LABEL_EXPR
        if skip_norm:
            infer_procs = [
                {"class": "Fillna", "kwargs": {"fields_group": "feature"}},
            ] + LABEL_INFER_PROCESSORS
        else:
            infer_procs = FEATURE_PROCESSORS + LABEL_INFER_PROCESSORS
        kwargs = {
            "start_time": start_time,
            "end_time": end_time,
            "instruments": instruments,
            "infer_processors": infer_procs,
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

    @staticmethod
    def _extract_pred_and_label(pred, dataset, segment: str):
        """从 pred 和 dataset 中提取对齐的 (pred_series, label_series)，兼容 TRA/MTSDatasetH"""
        from qlib.contrib.data.dataset import MTSDatasetH as _MTS

        if isinstance(pred, pd.DataFrame):
            pred_s = pred["score"] if "score" in pred.columns else pred.iloc[:, 0]
        else:
            pred_s = pred

        if isinstance(dataset, _MTS):
            label = dataset.handler.fetch(dataset.segments[segment], col_set="label")
        else:
            label = dataset.prepare(segment, col_set="label")

        if isinstance(label, pd.DataFrame):
            label_s = label.iloc[:, 0]
        else:
            label_s = label

        return pred_s, label_s

    @staticmethod
    def _guess_label_horizon(label_expr: str) -> int:
        """从 label 表达式中推断前瞻天数，用于 TRA 的 horizon 参数。

        对 Ref($close, -N) 类表达式取最大 N 值减 1；解析失败返回 5。
        """
        import re
        matches = re.findall(r'Ref\s*\(\s*\$\w+\s*,\s*-(\d+)\s*\)', label_expr)
        if matches:
            max_n = max(int(m) for m in matches)
            return max(max_n - 1, 1)
        return 5

    def _compute_all_metrics(self, pred, dataset, segment: str) -> dict:
        """计算完整的评估指标：IC/ICIR/RankIC/RankICIR/IC正率/long-short收益"""
        pred_s, label_s = self._extract_pred_and_label(pred, dataset, segment)
        aligned = pd.concat([pred_s.rename("pred"), label_s.rename("label")], axis=1).dropna()

        ic_list = []
        rank_ic_list = []
        long_short_returns = []

        for dt in aligned.index.get_level_values(0).unique():
            mask = aligned.index.get_level_values(0) == dt
            sub = aligned[mask]
            if len(sub) < 10:
                continue

            ic, _ = stats.pearsonr(sub["pred"], sub["label"])
            rank_ic, _ = stats.spearmanr(sub["pred"], sub["label"])
            ic_list.append(ic)
            rank_ic_list.append(rank_ic)

            n = len(sub)
            top_k = max(n // 5, 1)
            sorted_sub = sub.sort_values("pred", ascending=False)
            long_ret = sorted_sub["label"].iloc[:top_k].mean()
            short_ret = sorted_sub["label"].iloc[-top_k:].mean()
            long_short_returns.append(long_ret - short_ret)

        ic_series = pd.Series(ic_list)
        rank_ic_series = pd.Series(rank_ic_list)
        ls_series = pd.Series(long_short_returns)

        metrics = {}
        if len(ic_series) > 0:
            metrics["ic"] = float(ic_series.mean())
            metrics["icir"] = float(ic_series.mean() / ic_series.std()) if ic_series.std() > 0 else None
            metrics["ic_positive_ratio"] = float((ic_series > 0).mean())
        else:
            metrics["ic"] = None
            metrics["icir"] = None
            metrics["ic_positive_ratio"] = None

        if len(rank_ic_series) > 0:
            metrics["rank_ic"] = float(rank_ic_series.mean())
            metrics["rank_icir"] = float(rank_ic_series.mean() / rank_ic_series.std()) if rank_ic_series.std() > 0 else None
        else:
            metrics["rank_ic"] = None
            metrics["rank_icir"] = None

        if len(ls_series) > 0:
            ann_ls = float(ls_series.mean() * 252)
            metrics["long_short_annualized"] = ann_ls
        else:
            metrics["long_short_annualized"] = None

        import math
        return {k: (None if v is not None and isinstance(v, float) and (math.isnan(v) or math.isinf(v)) else v)
                for k, v in metrics.items()}

    def _get_feature_importance_from_model(self, model, model_type: str) -> Optional[dict]:
        """获取模型特征重要性"""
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

    def _parse_training_log(self, raw_output: str) -> dict:
        """
        解析训练过程中捕获的 stdout/stderr，提取各模型框架的训练 loss 曲线。
        返回 { "raw": str, "metrics": { "<metric_name>": [[iter, value], ...] } }
        """
        metrics: dict[str, list] = {}

        # LightGBM: [100]\ttrain's l2: 0.00123\tvalid's l2: 0.00145
        lgb_iter_re = re.compile(r"^\s*\[(\d+)\]")
        lgb_metric_re = re.compile(r"([\w']+(?:\s+\w+)*)\s*:\s*([\d.eE+-]+)")
        for line in raw_output.splitlines():
            iter_m = lgb_iter_re.match(line)
            if iter_m:
                iteration = int(iter_m.group(1))
                for metric_name, value in lgb_metric_re.findall(line):
                    metric_name = metric_name.replace("'s ", "_").replace("'", "")
                    key = f"lgb_{metric_name}"
                    if key not in metrics:
                        metrics[key] = []
                    metrics[key].append([iteration, float(value)])

        # XGBoost: [100]\ttrain-rmse:0.12345\tvalid-rmse:0.13456
        xgb_metric_re = re.compile(r"([\w-]+)\s*:\s*([\d.eE+-]+)")
        if not metrics:
            for line in raw_output.splitlines():
                iter_m = lgb_iter_re.match(line)
                if iter_m:
                    iteration = int(iter_m.group(1))
                    for metric_name, value in xgb_metric_re.findall(line):
                        key = f"xgb_{metric_name}"
                        if key not in metrics:
                            metrics[key] = []
                        metrics[key].append([iteration, float(value)])

        # CatBoost: iter\tlearn_loss\ttest_loss\tbest_test_loss  (tab-separated numeric)
        if not metrics:
            catboost_re = re.compile(r"^(\d+)\t([\d.eE+-]+)\t([\d.eE+-]+)")
            for line in raw_output.splitlines():
                m = catboost_re.match(line.strip())
                if m:
                    iteration = int(m.group(1))
                    metrics.setdefault("cat_train_loss", []).append([iteration, float(m.group(2))])
                    metrics.setdefault("cat_test_loss", []).append([iteration, float(m.group(3))])

        # Neural network (PyTorch Qlib): Epoch XX: train_loss=X.XXX valid_loss=X.XXX
        nn_pattern = re.compile(
            r"[Ee]poch\s*(\d+).*?"
            r"train[_ ]?loss\s*[=:]\s*([\d.eE+-]+)"
            r"(?:.*?valid[_ ]?loss\s*[=:]\s*([\d.eE+-]+))?"
        )
        if not metrics:
            for line in raw_output.splitlines():
                m = nn_pattern.search(line)
                if m:
                    epoch = int(m.group(1))
                    metrics.setdefault("train_loss", []).append([epoch, float(m.group(2))])
                    if m.group(3):
                        metrics.setdefault("valid_loss", []).append([epoch, float(m.group(3))])

        # TRA model (qlib): Epoch N: ... train metrics: {'MSE': ..., 'IC': ...} / valid metrics: {...}
        if not metrics:
            tra_epoch_re = re.compile(r"Epoch\s+(\d+)\s*:")
            tra_metrics_re = re.compile(r"(train|valid)\s+metrics:\s*\{([^}]+)\}")
            tra_value_re = re.compile(r"'(\w+)':\s*(?:np\.float64\()?([\d.eE+-]+)\)?")
            current_epoch = -1
            for line in raw_output.splitlines():
                epoch_m = tra_epoch_re.search(line)
                if epoch_m:
                    current_epoch = int(epoch_m.group(1))
                    continue
                if current_epoch < 0:
                    continue
                metrics_m = tra_metrics_re.search(line)
                if metrics_m:
                    phase = metrics_m.group(1)  # train / valid
                    for name, val in tra_value_re.findall(metrics_m.group(2)):
                        key = f"tra_{phase}_{name}"
                        metrics.setdefault(key, []).append([current_epoch, float(val)])

        raw_truncated = raw_output[:5000] if len(raw_output) > 5000 else raw_output

        return {
            "raw": raw_truncated,
            "metrics": metrics,
        }

    @staticmethod
    def _get_search_space(model_type: str, trial) -> dict:
        """根据模型类型返回 Optuna 搜索空间"""
        if model_type == "lightgbm":
            return {
                "loss": "mse",
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "lambda_l1": trial.suggest_float("lambda_l1", 1.0, 100.0, log=True),
                "lambda_l2": trial.suggest_float("lambda_l2", 1.0, 100.0, log=True),
                "max_depth": trial.suggest_int("max_depth", 4, 12),
                "num_leaves": trial.suggest_int("num_leaves", 50, 300),
                "num_threads": 20,
                "early_stopping_rounds": 50,
                "num_boost_round": trial.suggest_int("num_boost_round", 500, 2000),
            }
        elif model_type == "xgboost":
            return {
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "subsample": trial.suggest_float("subsample", 0.5, 1.0),
                "max_depth": trial.suggest_int("max_depth", 4, 12),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 50.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50.0, log=True),
                "n_estimators": trial.suggest_int("n_estimators", 500, 2000),
                "early_stopping_rounds": 50,
            }
        elif model_type == "catboost":
            return {
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "depth": trial.suggest_int("depth", 4, 10),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 100.0, log=True),
                "iterations": trial.suggest_int("iterations", 500, 2000),
                "early_stopping_rounds": 50,
                "verbose": 100,
            }
        elif model_type == "tra":
            base = dict(DEFAULT_HYPERPARAMS.get(model_type, {}))
            base["lr"] = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
            base["n_epochs"] = trial.suggest_int("n_epochs", 50, 200)
            base["early_stop"] = trial.suggest_int("early_stop", 5, 30)
            return base
        else:
            base = dict(DEFAULT_HYPERPARAMS.get(model_type, {}))
            base["lr"] = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
            base["dropout"] = trial.suggest_float("dropout", 0.0, 0.5)
            base["n_epochs"] = trial.suggest_int("n_epochs", 50, 200)
            if "hidden_size" in base:
                base["hidden_size"] = trial.suggest_categorical("hidden_size", [32, 64, 128])
            if "batch_size" in base:
                base["batch_size"] = trial.suggest_categorical("batch_size", [1024, 2048, 4096])
            return base

    def auto_tune_model(self, task_id: int) -> dict:
        """使用 Optuna 自动搜索最优超参数，然后用最优参数训练最终模型"""
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        db = SyncSessionLocal()
        try:
            task = db.execute(
                select(TrainingTask).where(TrainingTask.id == task_id)
            ).scalar_one_or_none()

            if not task:
                raise ValueError(f"训练任务 {task_id} 不存在")

            task.status = TaskStatus.RUNNING
            db.commit()

            model_type = task.model_type.lower()
            if model_type not in MODEL_REGISTRY:
                raise ValueError(f"不支持的模型类型: {model_type}")

            label_expr = task.label_expr or DEFAULT_LABEL_EXPR
            handler_class = task.dataset if task.dataset in SUPPORTED_HANDLERS else "Alpha158"
            input_size = HANDLER_INPUT_SIZE.get(handler_class, 20)

            handler_config = self._build_handler_config(
                handler_class=handler_class,
                start_time=task.train_start.isoformat(),
                end_time=task.test_end.isoformat(),
                instruments=task.market,
                fit_start_time=task.train_start.isoformat(),
                fit_end_time=task.train_end.isoformat(),
                label_expr=label_expr,
            )

            segments = {
                "train": (task.train_start.isoformat(), task.train_end.isoformat()),
                "valid": (task.valid_start.isoformat(), task.valid_end.isoformat()),
                "test": (task.test_start.isoformat(), task.test_end.isoformat()),
            }

            is_tra = model_type == "tra"
            if is_tra:
                user_hp = task.hyperparams or {}
                tra_num_states = user_hp.get("tra_config", {}).get("num_states", 3)
                tra_seq_len = user_hp.get("seq_len", 60)
                tra_horizon = user_hp.get("horizon", 2)
                tra_batch_size = user_hp.get("batch_size", -1)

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
                    "kwargs": {
                        "handler": handler_config,
                        "segments": segments,
                    },
                }
            dataset = init_instance_by_config(dataset_config)

            n_trials = task.tune_trials or 50

            def objective(trial):
                params = self._get_search_space(model_type, trial)

                if model_type not in ("lightgbm", "xgboost", "catboost"):
                    if "d_feat" in params:
                        params["d_feat"] = input_size

                if is_tra:
                    mc = dict(params.get("model_config", {}))
                    mc["input_size"] = input_size
                    params["model_config"] = mc

                model_config = {
                    "class": MODEL_REGISTRY[model_type],
                    "kwargs": params,
                }

                # 重定向 stdout/stderr 避免模型输出干扰 Optuna
                old_stdout, old_stderr = sys.stdout, sys.stderr
                sys.stdout = io.StringIO()
                sys.stderr = io.StringIO()
                try:
                    model = init_instance_by_config(model_config)
                    model.fit(dataset)
                    pred = model.predict(dataset, segment="valid")
                finally:
                    sys.stdout, sys.stderr = old_stdout, old_stderr

                pred_s, label_s = ModelEngine._extract_pred_and_label(pred, dataset, "valid")
                aligned = pd.concat([pred_s.rename("pred"), label_s.rename("label")], axis=1).dropna()

                ic_list = []
                for dt in aligned.index.get_level_values(0).unique():
                    sub = aligned[aligned.index.get_level_values(0) == dt]
                    if len(sub) < 10:
                        continue
                    ic, _ = stats.pearsonr(sub["pred"], sub["label"])
                    ic_list.append(ic)

                if not ic_list:
                    return 0.0
                return float(np.mean(ic_list))

            study = optuna.create_study(direction="maximize", study_name=f"tune_{task_id}")
            study.optimize(objective, n_trials=n_trials)

            # 记录调参历史
            trial_history = []
            for t in study.trials:
                trial_history.append({
                    "number": t.number,
                    "value": t.value,
                    "params": t.params,
                    "state": str(t.state),
                })

            tune_result = {
                "best_trial": study.best_trial.number,
                "best_ic": study.best_value,
                "best_params": study.best_params,
                "n_trials": n_trials,
                "trials": trial_history,
            }

            task.training_log = {"tune_result": tune_result}
            db.commit()

            logger.info(
                f"Optuna 调参完成: task_id={task_id}, best_ic={study.best_value:.4f}, "
                f"best_params={study.best_params}"
            )

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error_message = f"自动调参失败: {str(e)}"
            db.commit()
            logger.error(f"自动调参失败: task_id={task_id}, error={e}")
            raise
        finally:
            db.close()

        # 用最优超参数重新训练最终模型
        db = SyncSessionLocal()
        try:
            task = db.execute(
                select(TrainingTask).where(TrainingTask.id == task_id)
            ).scalar_one_or_none()
            task.hyperparams = study.best_params
            task.auto_tune = False  # 避免递归调用
            task.status = TaskStatus.PENDING
            db.commit()
        finally:
            db.close()

        return self.train_model(task_id)

    def predict(self, model_id: int, trade_date: str) -> list[dict]:
        """加载模型并生成预测评分"""
        db = SyncSessionLocal()
        try:
            model_version = db.execute(
                select(ModelVersion).where(ModelVersion.id == model_id)
            ).scalar_one_or_none()

            if not model_version:
                raise ValueError(f"模型 {model_id} 不存在")

            with open(model_version.artifact_path, "rb") as f:
                artifact = pickle.load(f)

            is_tra = model_version.model_type == "tra"
            if isinstance(artifact, dict):
                model = artifact["model"]
                norm_stats = artifact.get("norm_stats")
                if is_tra:
                    tra_meta = artifact["tra_meta"]
            else:
                model = artifact
                norm_stats = None

            task = db.execute(
                select(TrainingTask).where(TrainingTask.id == model_version.task_id)
            ).scalar_one_or_none()

            label_expr = model_version.label_expr or DEFAULT_LABEL_EXPR

            handler_class = model_version.dataset if model_version.dataset in SUPPORTED_HANDLERS else "Alpha158"

            cal = D.calendar(start_time=trade_date, end_time=trade_date)
            if not len(cal):
                logger.warning(f"模型 {model_id}: {trade_date} 不在交易日历中，无法预测")
                return []

            test_data = D.features(
                D.instruments(model_version.market),
                ["$close"], start_time=trade_date, end_time=trade_date,
            )
            if test_data.empty or test_data.dropna().empty:
                logger.warning(f"模型 {model_id}: {trade_date} 无可用行情数据，无法预测")
                return []

            has_norm = norm_stats is not None
            if not has_norm:
                logger.warning(
                    f"模型 {model_id} 未保存归一化统计量，特征将不做归一化。"
                    "建议重新训练模型以获得更准确的预测。"
                )

            if is_tra:
                warmup_days = tra_meta["seq_len"] + tra_meta.get("horizon", 2) + 5
                full_cal = D.calendar(end_time=trade_date)
                warmup_start_idx = max(0, len(full_cal) - warmup_days)
                test_start = full_cal[warmup_start_idx].strftime("%Y-%m-%d")

                handler_config = self._build_handler_config(
                    handler_class=handler_class,
                    start_time=test_start,
                    end_time=trade_date,
                    instruments=model_version.market,
                    label_expr=label_expr,
                    skip_norm=True,
                )
                dataset_config = {
                    "class": "MTSDatasetH",
                    "module_path": "qlib.contrib.data.dataset",
                    "kwargs": {
                        "handler": handler_config,
                        "segments": {"test": (test_start, trade_date)},
                        "seq_len": tra_meta["seq_len"],
                        "horizon": tra_meta["horizon"],
                        "num_states": tra_meta["num_states"],
                        "batch_size": -1,
                        "input_size": tra_meta["input_size"],
                    },
                }
            else:
                handler_config = self._build_handler_config(
                    handler_class=handler_class,
                    start_time=trade_date,
                    end_time=trade_date,
                    instruments=model_version.market,
                    label_expr=label_expr,
                    skip_norm=True,
                )
                dataset_config = {
                    "class": "DatasetH",
                    "module_path": "qlib.data.dataset",
                    "kwargs": {
                        "handler": handler_config,
                        "segments": {"test": (trade_date, trade_date)},
                    },
                }

            dataset = init_instance_by_config(dataset_config)
            if has_norm:
                if is_tra:
                    self._apply_norm_to_mts_dataset(dataset, norm_stats)
                else:
                    self._apply_norm_to_dataset(dataset, norm_stats)
            if is_tra:
                model._inference_no_label = True
            pred = model.predict(dataset, segment="test")
            if is_tra:
                model._inference_no_label = False

            if isinstance(pred, pd.DataFrame) and pred.empty:
                logger.warning(f"模型 {model_id} 在 {trade_date} 无预测结果")
                return []
            elif isinstance(pred, pd.Series) and pred.empty:
                logger.warning(f"模型 {model_id} 在 {trade_date} 无预测结果")
                return []

            if isinstance(pred, pd.DataFrame):
                if "score" in pred.columns:
                    pred_s = pred["score"]
                else:
                    pred_s = pred.iloc[:, 0]
                if isinstance(pred_s, pd.DataFrame):
                    pred_s = pred_s.iloc[:, 0]
            else:
                pred_s = pred

            pred_df = pred_s.reset_index()
            if len(pred_df.columns) == 3:
                pred_df.columns = ["datetime", "instrument", "score"]
            elif len(pred_df.columns) > 3:
                pred_df = pred_df.iloc[:, [0, 1, -1]].copy()
                pred_df.columns = ["datetime", "instrument", "score"]
            else:
                pred_df.columns = ["instrument", "score"]
                pred_df["datetime"] = trade_date

            if "datetime" in pred_df.columns:
                pred_df["datetime"] = pd.to_datetime(pred_df["datetime"])
                target_dt = pd.Timestamp(trade_date)
                if (pred_df["datetime"] == target_dt).any():
                    pred_df = pred_df[pred_df["datetime"] == target_dt]

            pred_df = pred_df[~pred_df["instrument"].str.startswith("SH000")]
            pred_df = pred_df[~pred_df["instrument"].str.startswith("SZ399")]

            pred_df = pred_df.sort_values("score", ascending=False).reset_index(drop=True)
            pred_df["rank"] = range(1, len(pred_df) + 1)

            dt = datetime.strptime(trade_date, "%Y-%m-%d").date()

            db.execute(
                ModelPrediction.__table__.delete().where(
                    ModelPrediction.model_id == model_id,
                    ModelPrediction.trade_date == dt,
                )
            )

            results = []
            for _, row in pred_df.iterrows():
                ts_code = self._qlib_to_ts_code(row["instrument"])
                prediction = ModelPrediction(
                    model_id=model_id,
                    ts_code=ts_code,
                    trade_date=dt,
                    score=float(row["score"]),
                    rank=int(row["rank"]),
                )
                db.add(prediction)
                results.append({
                    "ts_code": ts_code,
                    "score": float(row["score"]),
                    "rank": int(row["rank"]),
                })

            db.commit()
            logger.info(f"预测完成: model_id={model_id}, date={trade_date}, stocks={len(results)}")
            return results

        finally:
            db.close()

    def predict_batch(self, model_id: int, trade_dates: list[str],
                      progress_callback=None) -> dict[str, list[dict]]:
        """批量预测：一次性加载 handler 覆盖整个日期范围，避免逐天重建。

        Returns: {trade_date_str: [{"ts_code": ..., "score": ..., "rank": ...}, ...]}
        """
        if not trade_dates:
            return {}

        trade_dates = sorted(trade_dates)
        date_min, date_max = trade_dates[0], trade_dates[-1]
        trade_date_set = set(trade_dates)

        db = SyncSessionLocal()
        try:
            model_version = db.execute(
                select(ModelVersion).where(ModelVersion.id == model_id)
            ).scalar_one_or_none()
            if not model_version:
                raise ValueError(f"模型 {model_id} 不存在")

            with open(model_version.artifact_path, "rb") as f:
                artifact = pickle.load(f)

            is_tra = model_version.model_type == "tra"
            if isinstance(artifact, dict):
                model = artifact["model"]
                norm_stats = artifact.get("norm_stats")
                if is_tra:
                    tra_meta = artifact["tra_meta"]
            else:
                model = artifact
                norm_stats = None

            task = db.execute(
                select(TrainingTask).where(TrainingTask.id == model_version.task_id)
            ).scalar_one_or_none()

            label_expr = model_version.label_expr or DEFAULT_LABEL_EXPR
            handler_class = model_version.dataset if model_version.dataset in SUPPORTED_HANDLERS else "Alpha158"

            has_norm = norm_stats is not None
            if not has_norm:
                logger.warning(
                    f"模型 {model_id} 未保存归一化统计量，特征将不做归一化。"
                    "建议重新训练模型以获得更准确的预测。"
                )

            if is_tra:
                warmup_days = tra_meta["seq_len"] + tra_meta.get("horizon", 2) + 5
                full_cal = D.calendar(end_time=date_max)
                first_date_idx = next(
                    i for i, d in enumerate(full_cal) if d.strftime("%Y-%m-%d") >= date_min
                )
                warmup_start_idx = max(0, first_date_idx - warmup_days)
                batch_start = full_cal[warmup_start_idx].strftime("%Y-%m-%d")

                handler_config = self._build_handler_config(
                    handler_class=handler_class,
                    start_time=batch_start,
                    end_time=date_max,
                    instruments=model_version.market,
                    label_expr=label_expr,
                    skip_norm=True,
                )
                dataset_config = {
                    "class": "MTSDatasetH",
                    "module_path": "qlib.contrib.data.dataset",
                    "kwargs": {
                        "handler": handler_config,
                        "segments": {"test": (batch_start, date_max)},
                        "seq_len": tra_meta["seq_len"],
                        "horizon": tra_meta["horizon"],
                        "num_states": tra_meta["num_states"],
                        "batch_size": -1,
                        "input_size": tra_meta["input_size"],
                    },
                }
            else:
                handler_config = self._build_handler_config(
                    handler_class=handler_class,
                    start_time=date_min,
                    end_time=date_max,
                    instruments=model_version.market,
                    label_expr=label_expr,
                    skip_norm=True,
                )
                dataset_config = {
                    "class": "DatasetH",
                    "module_path": "qlib.data.dataset",
                    "kwargs": {
                        "handler": handler_config,
                        "segments": {"test": (date_min, date_max)},
                    },
                }

            logger.info(f"批量预测: model_id={model_id}, {date_min}~{date_max}, "
                        f"{len(trade_dates)} 天, handler={handler_class}")

            dataset = init_instance_by_config(dataset_config)
            if has_norm:
                if is_tra:
                    self._apply_norm_to_mts_dataset(dataset, norm_stats)
                else:
                    self._apply_norm_to_dataset(dataset, norm_stats)
            if is_tra:
                model._inference_no_label = True
            pred = model.predict(dataset, segment="test")
            if is_tra:
                model._inference_no_label = False

            if (isinstance(pred, pd.DataFrame) and pred.empty) or \
               (isinstance(pred, pd.Series) and pred.empty):
                logger.warning(f"批量预测: model_id={model_id} 无预测结果")
                return {}

            if isinstance(pred, pd.DataFrame):
                pred_s = pred["score"] if "score" in pred.columns else pred.iloc[:, 0]
                if isinstance(pred_s, pd.DataFrame):
                    pred_s = pred_s.iloc[:, 0]
            else:
                pred_s = pred

            pred_df = pred_s.reset_index()
            if len(pred_df.columns) == 3:
                pred_df.columns = ["datetime", "instrument", "score"]
            elif len(pred_df.columns) > 3:
                pred_df = pred_df.iloc[:, [0, 1, -1]].copy()
                pred_df.columns = ["datetime", "instrument", "score"]
            else:
                pred_df.columns = ["instrument", "score"]

            pred_df = pred_df[~pred_df["instrument"].str.startswith("SH000")]
            pred_df = pred_df[~pred_df["instrument"].str.startswith("SZ399")]

            if "datetime" in pred_df.columns:
                pred_df["datetime"] = pd.to_datetime(pred_df["datetime"])
                pred_df["date_str"] = pred_df["datetime"].dt.strftime("%Y-%m-%d")
            else:
                pred_df["date_str"] = date_min

            all_results: dict[str, list[dict]] = {}
            processed = 0
            for dt_str, group in pred_df.groupby("date_str"):
                if dt_str not in trade_date_set:
                    continue

                day_df = group.sort_values("score", ascending=False).reset_index(drop=True)
                day_df["rank"] = range(1, len(day_df) + 1)

                dt = datetime.strptime(dt_str, "%Y-%m-%d").date()

                db.execute(
                    ModelPrediction.__table__.delete().where(
                        ModelPrediction.model_id == model_id,
                        ModelPrediction.trade_date == dt,
                    )
                )

                results = []
                for _, row in day_df.iterrows():
                    ts_code = self._qlib_to_ts_code(row["instrument"])
                    db.add(ModelPrediction(
                        model_id=model_id,
                        ts_code=ts_code,
                        trade_date=dt,
                        score=float(row["score"]),
                        rank=int(row["rank"]),
                    ))
                    results.append({
                        "ts_code": ts_code,
                        "score": float(row["score"]),
                        "rank": int(row["rank"]),
                    })

                all_results[dt_str] = results
                processed += 1

                if processed % 10 == 0:
                    db.commit()
                    logger.info(f"批量预测入库进度: {processed}/{len(trade_dates)}")

                if progress_callback:
                    progress_callback(processed, len(trade_dates), dt_str, len(results))

            db.commit()
            logger.info(f"批量预测完成: model_id={model_id}, "
                        f"共 {processed}/{len(trade_dates)} 天有预测结果")
            return all_results

        finally:
            db.close()

    def patch_model_norm_stats(self, model_id: int) -> bool:
        """为已有模型补充保存归一化统计量（无需重新训练）。

        通过加载训练时相同的 handler 配置来拟合 RobustZScoreNorm，
        然后将统计量写回 artifact 文件。
        """
        db = SyncSessionLocal()
        try:
            mv = db.execute(
                select(ModelVersion).where(ModelVersion.id == model_id)
            ).scalar_one_or_none()
            if not mv:
                raise ValueError(f"模型 {model_id} 不存在")

            task = db.execute(
                select(TrainingTask).where(TrainingTask.id == mv.task_id)
            ).scalar_one_or_none()
            if not task:
                raise ValueError(f"训练任务 {mv.task_id} 不存在")

            with open(mv.artifact_path, "rb") as f:
                artifact = pickle.load(f)
            if isinstance(artifact, dict) and artifact.get("norm_stats") is not None:
                logger.info(f"模型 {model_id} 已包含 norm_stats，无需补充")
                return True

            label_expr = mv.label_expr or DEFAULT_LABEL_EXPR
            handler_class = mv.dataset if mv.dataset in SUPPORTED_HANDLERS else "Alpha158"

            handler_config = self._build_handler_config(
                handler_class=handler_class,
                start_time=task.train_start.isoformat(),
                end_time=task.test_end.isoformat(),
                instruments=mv.market,
                fit_start_time=task.train_start.isoformat(),
                fit_end_time=task.train_end.isoformat(),
                label_expr=label_expr,
            )
            logger.info(
                f"加载训练数据以提取归一化统计量: {task.train_start} ~ {task.test_end}"
            )
            handler = init_instance_by_config(handler_config)

            norm_stats = None
            processors = getattr(handler, "infer_processors", [])
            for proc in processors:
                if hasattr(proc, "mean_train") and hasattr(proc, "std_train"):
                    norm_stats = {
                        "mean_train": np.array(proc.mean_train, dtype=np.float32),
                        "std_train": np.array(proc.std_train, dtype=np.float32),
                    }
                    break

            if norm_stats is None:
                logger.error(f"未能从 handler 中提取归一化统计量")
                return False

            if isinstance(artifact, dict):
                artifact["norm_stats"] = norm_stats
            else:
                artifact = {"model": artifact, "norm_stats": norm_stats}

            with open(mv.artifact_path, "wb") as f:
                pickle.dump(artifact, f)
            logger.info(
                f"模型 {model_id} norm_stats 已保存: "
                f"mean shape={norm_stats['mean_train'].shape}"
            )
            return True
        finally:
            db.close()

    def _qlib_to_ts_code(self, qlib_code: str) -> str:
        """qlib 代码转 tushare 代码: SZ000001 -> 000001.SZ"""
        exchange = qlib_code[:2]
        symbol = qlib_code[2:]
        return f"{symbol}.{exchange}"

    def get_feature_importance(self, model_path: str) -> Optional[dict]:
        """获取指定模型文件的特征重要性"""
        try:
            with open(model_path, "rb") as f:
                artifact = pickle.load(f)
            model = artifact["model"] if isinstance(artifact, dict) else artifact
            importance = model.get_feature_importance()
            if isinstance(importance, dict):
                return importance
            elif hasattr(importance, "tolist"):
                return {f"feature_{i}": v for i, v in enumerate(importance.tolist())}
        except Exception as e:
            logger.error(f"获取特征重要性失败: {e}")
        return None
