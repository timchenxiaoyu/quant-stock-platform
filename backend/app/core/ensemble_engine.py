"""
EnsembleEngine: Two-stage ensemble model training pipeline.

Stage 1: Train TSGRU on time-series features (Alpha360), extract hidden vectors.
Stage 2: Combine hidden vectors with traditional quant factors, train LightGBM
          to produce the final stock selection factor.
"""

import io
import os
import re
import sys
import logging
import pickle
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import qlib
from qlib.data import D
from qlib.data.dataset import DatasetH
from qlib.utils import init_instance_by_config
from scipy import stats
from sqlalchemy import select

from app.config import get_settings
from app.core.qlib_init import ensure_qlib_init
from app.core.model_engine import (
    LABEL_PRESETS, DEFAULT_LABEL_EXPR,
    MODEL_REGISTRY, SUPPORTED_HANDLERS, HANDLER_INPUT_SIZE,
    ModelEngine,
)
from app.core.models.tsgru import TSGRUModel
from app.database import SyncSessionLocal
from app.models.model import ModelVersion, ModelPrediction, TrainingTask, TaskStatus

logger = logging.getLogger(__name__)

TRADITIONAL_FACTOR_GROUPS = {
    "momentum": [
        ("Ref($close,5)/$close", "mom_5"),
        ("Ref($close,10)/$close", "mom_10"),
        ("Ref($close,20)/$close", "mom_20"),
        ("Ref($close,60)/$close", "mom_60"),
    ],
    "volatility": [
        ("Std($close,5)/$close", "vol_5"),
        ("Std($close,10)/$close", "vol_10"),
        ("Std($close,20)/$close", "vol_20"),
        ("Std($close,60)/$close", "vol_60"),
    ],
    "valuation": [
        ("$close/$open", "co_ratio"),
        ("$high/$low", "hl_ratio"),
        ("($high-$low)/$close", "range_pct"),
        ("($close-$open)/$close", "body_pct"),
    ],
    "quality": [
        ("Mean($close,5)/Mean($close,20)", "ma5_ma20"),
        ("Mean($close,10)/Mean($close,60)", "ma10_ma60"),
        ("Slope($close,20)/$close", "trend_20"),
        ("Slope($close,60)/$close", "trend_60"),
    ],
    "liquidity": [
        ("Mean($volume,5)/($volume+1e-12)", "vma5_ratio"),
        ("Mean($volume,10)/($volume+1e-12)", "vma10_ratio"),
        ("Mean($volume,20)/($volume+1e-12)", "vma20_ratio"),
        ("Std($volume,20)/(Mean($volume,20)+1e-12)", "vol_cv_20"),
    ],
    "technical": [
        ("Corr($close,$volume,5)", "corr_cv_5"),
        ("Corr($close,$volume,10)", "corr_cv_10"),
        ("Corr($close/Ref($close,1),$volume/Ref($volume,1),5)", "cord_5"),
        ("Std(Abs($close/Ref($close,1)-1)*$volume,5)/(Mean(Abs($close/Ref($close,1)-1)*$volume,5)+1e-12)", "wvma_5"),
    ],
}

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

DEFAULT_STAGE1_PARAMS = {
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
}

DEFAULT_STAGE2_PARAMS = {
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
}


class EnsembleEngine:
    """Two-stage ensemble model training engine (TSGRU + LightGBM)."""

    def __init__(self):
        settings = get_settings()
        self.model_save_dir = os.path.expanduser(settings.MODEL_SAVE_DIR)
        Path(self.model_save_dir).mkdir(parents=True, exist_ok=True)
        ensure_qlib_init()

    def train_ensemble(self, task_id: int, progress_callback=None) -> dict:
        """
        Full two-stage ensemble training pipeline.
        progress_callback: optional callable(step_name: str) for Celery progress updates.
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

            pipeline_config = task.pipeline_config or {}
            stage1_params = {**DEFAULT_STAGE1_PARAMS, **(pipeline_config.get("stage1", {}).get("hyperparams") or {})}
            stage2_params = {**DEFAULT_STAGE2_PARAMS, **(pipeline_config.get("stage2", {}).get("hyperparams") or {})}
            factor_groups = pipeline_config.get("traditional_factors", ["momentum", "volatility", "valuation", "quality"])
            label_expr = task.label_expr or DEFAULT_LABEL_EXPR

            segments = {
                "train": (task.train_start.isoformat(), task.train_end.isoformat()),
                "valid": (task.valid_start.isoformat(), task.valid_end.isoformat()),
                "test": (task.test_start.isoformat(), task.test_end.isoformat()),
            }

            # ============================================================
            # Stage 1: Train TSGRU on Alpha360 features
            # ============================================================
            if progress_callback:
                progress_callback("Stage1 训练中 (TSGRU)")

            handler_config_s1 = self._build_handler_config(
                handler_class="Alpha360",
                start_time=task.train_start.isoformat(),
                end_time=task.test_end.isoformat(),
                instruments=task.market,
                fit_start_time=task.train_start.isoformat(),
                fit_end_time=task.train_end.isoformat(),
                label_expr=label_expr,
            )

            dataset_s1 = init_instance_by_config({
                "class": "DatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {"handler": handler_config_s1, "segments": segments},
            })

            tsgru = TSGRUModel(**stage1_params)

            captured_s1 = io.StringIO()
            old_stdout, old_stderr = sys.stdout, sys.stderr
            sys.stdout = captured_s1
            sys.stderr = captured_s1
            try:
                tsgru.fit(dataset_s1)
            finally:
                sys.stdout, sys.stderr = old_stdout, old_stderr

            stage1_log = self._parse_training_log(captured_s1.getvalue())

            # Stage1 standalone metrics
            pred_s1 = tsgru.predict(dataset_s1, segment="test")
            stage1_metrics = self._compute_metrics(pred_s1, dataset_s1, "test")

            # ============================================================
            # Stage 2: Extract hidden vectors + traditional factors -> LightGBM
            # ============================================================
            if progress_callback:
                progress_callback("提取隐向量")

            hidden_train = tsgru.extract_hidden_vectors(dataset_s1, segment="train")
            hidden_valid = tsgru.extract_hidden_vectors(dataset_s1, segment="valid")
            hidden_test = tsgru.extract_hidden_vectors(dataset_s1, segment="test")

            if progress_callback:
                progress_callback("构建传统因子")

            trad_factors = self._build_traditional_factors(
                instruments=task.market,
                start_time=task.train_start.isoformat(),
                end_time=task.test_end.isoformat(),
                factor_groups=factor_groups,
            )

            labels = self._build_labels(
                instruments=task.market,
                start_time=task.train_start.isoformat(),
                end_time=task.test_end.isoformat(),
                label_expr=label_expr,
            )

            if progress_callback:
                progress_callback("Stage2 训练中 (LightGBM)")

            merged_train = self._merge_features(hidden_train, trad_factors, labels)
            merged_valid = self._merge_features(hidden_valid, trad_factors, labels)
            merged_test = self._merge_features(hidden_test, trad_factors, labels)

            from qlib.contrib.model.gbdt import LGBModel

            feature_cols = [c for c in merged_train.columns if c != "label"]
            lgb_model = LGBModel(**stage2_params)

            stage2_dataset = self._build_stage2_dataset(
                merged_train, merged_valid, merged_test, feature_cols
            )

            captured_s2 = io.StringIO()
            sys.stdout = captured_s2
            sys.stderr = captured_s2
            try:
                lgb_model.fit(stage2_dataset)
            finally:
                sys.stdout, sys.stderr = old_stdout, old_stderr

            stage2_log = self._parse_training_log(captured_s2.getvalue())

            # ============================================================
            # Evaluate final ensemble
            # ============================================================
            if progress_callback:
                progress_callback("评估模型")

            pred_s2 = lgb_model.predict(stage2_dataset, segment="test")
            final_metrics = self._compute_metrics_from_df(pred_s2, merged_test)

            # ============================================================
            # Save artifact
            # ============================================================
            version_str = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S")
            artifact_path = os.path.join(
                self.model_save_dir, f"tsgru_lgb_{task.market}_{version_str}.pkl"
            )
            with open(artifact_path, "wb") as f:
                pickle.dump({
                    "type": "tsgru_lgb",
                    "tsgru_model": tsgru,
                    "lgb_model": lgb_model,
                    "stage1_params": stage1_params,
                    "stage2_params": stage2_params,
                    "factor_groups": factor_groups,
                    "feature_cols": feature_cols,
                    "d_feat": stage1_params["d_feat"],
                    "hidden_size": stage1_params["hidden_size"],
                }, f)

            feature_importance = self._get_lgb_importance(lgb_model)

            combined_log = {
                "raw": (stage1_log.get("raw", "") + "\n---Stage2---\n" + stage2_log.get("raw", ""))[:5000],
                "metrics": {
                    **{f"s1_{k}": v for k, v in stage1_log.get("metrics", {}).items()},
                    **{f"s2_{k}": v for k, v in stage2_log.get("metrics", {}).items()},
                },
            }
            task.training_log = combined_log
            db.commit()

            model_version = ModelVersion(
                task_id=task_id,
                name=f"tsgru_lgb_{task.market}_{version_str}",
                model_type="tsgru_lgb",
                version=version_str,
                artifact_path=artifact_path,
                dataset="Alpha360",
                market=task.market,
                ic=final_metrics.get("ic"),
                icir=final_metrics.get("icir"),
                rank_ic=final_metrics.get("rank_ic"),
                rank_icir=final_metrics.get("rank_icir"),
                feature_importance=feature_importance,
                pipeline_type="ensemble",
                label_expr=label_expr,
                stage1_metrics={
                    "ic": stage1_metrics.get("ic"),
                    "icir": stage1_metrics.get("icir"),
                    "rank_ic": stage1_metrics.get("rank_ic"),
                    "rank_icir": stage1_metrics.get("rank_icir"),
                },
            )
            db.add(model_version)

            task.status = TaskStatus.SUCCESS
            db.commit()
            db.refresh(model_version)

            logger.info(f"组合模型训练完成: task_id={task_id}, model_id={model_version.id}")
            return {
                "model_id": model_version.id,
                "metrics": final_metrics,
                "stage1_metrics": stage1_metrics,
                "artifact_path": artifact_path,
            }

        except Exception as e:
            task.status = TaskStatus.FAILED
            task.error_message = str(e)
            db.commit()
            logger.error(f"组合模型训练失败: task_id={task_id}, error={e}")
            raise
        finally:
            db.close()

    def predict_ensemble(self, model_id: int, trade_date: str) -> list[dict]:
        """Load ensemble model and generate predictions for a given date."""
        db = SyncSessionLocal()
        try:
            model_version = db.execute(
                select(ModelVersion).where(ModelVersion.id == model_id)
            ).scalar_one_or_none()

            if not model_version:
                raise ValueError(f"模型 {model_id} 不存在")

            with open(model_version.artifact_path, "rb") as f:
                artifact = pickle.load(f)

            tsgru_model: TSGRUModel = artifact["tsgru_model"]
            lgb_model = artifact["lgb_model"]
            factor_groups = artifact["factor_groups"]
            feature_cols = artifact["feature_cols"]

            task = db.execute(
                select(TrainingTask).where(TrainingTask.id == model_version.task_id)
            ).scalar_one_or_none()

            label_expr = getattr(model_version, 'label_expr', None) or DEFAULT_LABEL_EXPR

            # Stage1: get hidden vectors
            handler_config = self._build_handler_config(
                handler_class="Alpha360",
                start_time=trade_date,
                end_time=trade_date,
                instruments=model_version.market,
                fit_start_time=task.train_start.isoformat() if task else None,
                fit_end_time=task.train_end.isoformat() if task else None,
                label_expr=label_expr,
            )

            dataset_s1 = init_instance_by_config({
                "class": "DatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {
                    "handler": handler_config,
                    "segments": {"test": (trade_date, trade_date)},
                },
            })

            hidden_vectors = tsgru_model.extract_hidden_vectors(dataset_s1, segment="test")

            # Traditional factors
            trad_factors = self._build_traditional_factors(
                instruments=model_version.market,
                start_time=trade_date,
                end_time=trade_date,
                factor_groups=factor_groups,
            )

            merged = hidden_vectors.join(trad_factors, how="left").fillna(0)

            for col in feature_cols:
                if col not in merged.columns:
                    merged[col] = 0.0
            merged = merged[feature_cols]

            # Stage2: LightGBM prediction
            stage2_ds = self._build_prediction_dataset(merged)
            pred = lgb_model.predict(stage2_ds, segment="test")

            if pred.empty:
                logger.warning(f"组合模型 {model_id} 在 {trade_date} 无预测结果")
                return []

            pred_df = pred.reset_index()
            pred_df.columns = ["datetime", "instrument", "score"]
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
            logger.info(f"组合模型预测完成: model_id={model_id}, date={trade_date}, stocks={len(results)}")
            return results

        finally:
            db.close()

    def blend_models(self, model_ids: list[int], trade_date: str,
                     weights: list[float] = None, method: str = "ic_weighted") -> list[dict]:
        """
        加载多个已训练模型，融合它们的预测结果。

        method:
        - "equal": 等权平均（可通过 weights 指定自定义权重）
        - "ic_weighted": 按各模型 IC 加权（归一化后）
        - "rank_average": 对各模型输出的排名取平均

        返回: [{"ts_code": ..., "score": ..., "rank": ...}, ...]
        """
        if not model_ids:
            raise ValueError("model_ids 不能为空")

        db = SyncSessionLocal()
        try:
            model_versions = []
            for mid in model_ids:
                mv = db.execute(
                    select(ModelVersion).where(ModelVersion.id == mid)
                ).scalar_one_or_none()
                if not mv:
                    raise ValueError(f"模型 {mid} 不存在")
                model_versions.append(mv)

            all_preds: dict[int, pd.Series] = {}
            for mv in model_versions:
                pred = self._predict_single_model(db, mv, trade_date)
                if pred is not None and not pred.empty:
                    pred_reset = pred.reset_index()
                    pred_reset.columns = ["datetime", "instrument", "score"]
                    all_preds[mv.id] = pred_reset.set_index("instrument")["score"]

            if not all_preds:
                logger.warning(f"所有模型在 {trade_date} 均无预测结果")
                return []

            pred_df = pd.DataFrame(all_preds).dropna(how="all")
            valid_ids = [mid for mid in model_ids if mid in pred_df.columns]

            if method == "equal":
                if weights:
                    w_map = {mid: weights[i] for i, mid in enumerate(model_ids)
                             if mid in valid_ids and i < len(weights)}
                    w = np.array([w_map.get(mid, 1.0) for mid in valid_ids])
                    w = w / w.sum()
                    final_score = pred_df[valid_ids].fillna(0).dot(w)
                else:
                    final_score = pred_df[valid_ids].mean(axis=1)

            elif method == "ic_weighted":
                ic_vals = []
                for mid in valid_ids:
                    mv = next(m for m in model_versions if m.id == mid)
                    ic_vals.append(max(mv.ic or 0.0, 0.01))
                ic_w = np.array(ic_vals)
                ic_w = ic_w / ic_w.sum()
                final_score = pred_df[valid_ids].fillna(0).dot(ic_w)

            elif method == "rank_average":
                rank_df = pred_df[valid_ids].rank(ascending=False, method="min")
                avg_rank = rank_df.mean(axis=1)
                final_score = -avg_rank

            else:
                raise ValueError(f"不支持的融合方法: {method}")

            result_df = pd.DataFrame({
                "instrument": final_score.index,
                "score": final_score.values,
            }).sort_values("score", ascending=False).reset_index(drop=True)
            result_df["rank"] = range(1, len(result_df) + 1)

            dt = datetime.strptime(trade_date, "%Y-%m-%d").date()
            save_model_id = model_ids[0]
            db.execute(
                ModelPrediction.__table__.delete().where(
                    ModelPrediction.model_id == save_model_id,
                    ModelPrediction.trade_date == dt,
                )
            )

            results = []
            for _, row in result_df.iterrows():
                ts_code = self._qlib_to_ts_code(row["instrument"])
                db.add(ModelPrediction(
                    model_id=save_model_id,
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

            db.commit()
            logger.info(
                f"Blending 预测完成: models={model_ids}, method={method}, "
                f"date={trade_date}, stocks={len(results)}"
            )
            return results

        finally:
            db.close()

    def vote_models(self, model_ids: list[int], trade_date: str,
                    top_n: int = 50) -> list[dict]:
        """
        多模型排名投票：各模型独立选出 top_n 股票，被多个模型同时选中的排名更靠前。

        返回: [{"ts_code": ..., "vote_count": ..., "avg_score": ..., "rank": ...}, ...]
        """
        if not model_ids:
            raise ValueError("model_ids 不能为空")

        db = SyncSessionLocal()
        try:
            model_versions = []
            for mid in model_ids:
                mv = db.execute(
                    select(ModelVersion).where(ModelVersion.id == mid)
                ).scalar_one_or_none()
                if not mv:
                    raise ValueError(f"模型 {mid} 不存在")
                model_versions.append(mv)

            vote_counter: dict[str, list[float]] = {}
            for mv in model_versions:
                pred = self._predict_single_model(db, mv, trade_date)
                if pred is None or pred.empty:
                    continue

                pred_reset = pred.reset_index()
                pred_reset.columns = ["datetime", "instrument", "score"]
                pred_reset = pred_reset.sort_values("score", ascending=False).head(top_n)

                for _, row in pred_reset.iterrows():
                    inst = row["instrument"]
                    vote_counter.setdefault(inst, []).append(float(row["score"]))

            if not vote_counter:
                logger.warning(f"所有模型在 {trade_date} 均无预测结果")
                return []

            vote_df = pd.DataFrame([
                {
                    "instrument": inst,
                    "vote_count": len(scores),
                    "avg_score": float(np.mean(scores)),
                }
                for inst, scores in vote_counter.items()
            ])
            vote_df = vote_df.sort_values(
                ["vote_count", "avg_score"], ascending=[False, False]
            ).reset_index(drop=True)
            vote_df["rank"] = range(1, len(vote_df) + 1)

            dt = datetime.strptime(trade_date, "%Y-%m-%d").date()
            save_model_id = model_ids[0]
            db.execute(
                ModelPrediction.__table__.delete().where(
                    ModelPrediction.model_id == save_model_id,
                    ModelPrediction.trade_date == dt,
                )
            )

            results = []
            for _, row in vote_df.iterrows():
                ts_code = self._qlib_to_ts_code(row["instrument"])
                db.add(ModelPrediction(
                    model_id=save_model_id,
                    ts_code=ts_code,
                    trade_date=dt,
                    score=float(row["avg_score"]),
                    rank=int(row["rank"]),
                ))
                results.append({
                    "ts_code": ts_code,
                    "vote_count": int(row["vote_count"]),
                    "avg_score": float(row["avg_score"]),
                    "rank": int(row["rank"]),
                })

            db.commit()
            logger.info(
                f"Voting 预测完成: models={model_ids}, top_n={top_n}, "
                f"date={trade_date}, stocks={len(results)}"
            )
            return results

        finally:
            db.close()

    # ================================================================
    # Internal helpers
    # ================================================================

    def _predict_single_model(self, db, model_version: ModelVersion,
                              trade_date: str) -> Optional[pd.Series]:
        """加载单个模型并返回原始预测 Series（MultiIndex: datetime×instrument），不保存到数据库。"""
        try:
            with open(model_version.artifact_path, "rb") as f:
                artifact = pickle.load(f)

            task = db.execute(
                select(TrainingTask).where(TrainingTask.id == model_version.task_id)
            ).scalar_one_or_none()

            label_expr = model_version.label_expr or DEFAULT_LABEL_EXPR
            fit_start = task.train_start.isoformat() if task else None
            fit_end = task.train_end.isoformat() if task else None

            if model_version.model_type == "tsgru_lgb":
                tsgru_model = artifact["tsgru_model"]
                lgb_model = artifact["lgb_model"]
                factor_groups = artifact["factor_groups"]
                feature_cols = artifact["feature_cols"]

                handler_config = self._build_handler_config(
                    handler_class="Alpha360",
                    start_time=trade_date, end_time=trade_date,
                    instruments=model_version.market,
                    fit_start_time=fit_start, fit_end_time=fit_end,
                    label_expr=label_expr,
                )
                dataset_s1 = init_instance_by_config({
                    "class": "DatasetH",
                    "module_path": "qlib.data.dataset",
                    "kwargs": {
                        "handler": handler_config,
                        "segments": {"test": (trade_date, trade_date)},
                    },
                })
                hidden_vectors = tsgru_model.extract_hidden_vectors(dataset_s1, segment="test")
                trad_factors = self._build_traditional_factors(
                    instruments=model_version.market,
                    start_time=trade_date, end_time=trade_date,
                    factor_groups=factor_groups,
                )
                merged = hidden_vectors.join(trad_factors, how="left").fillna(0)
                for col in feature_cols:
                    if col not in merged.columns:
                        merged[col] = 0.0
                merged = merged[feature_cols]
                stage2_ds = self._build_prediction_dataset(merged)
                return lgb_model.predict(stage2_ds, segment="test")

            elif model_version.model_type == "tra":
                model_obj = artifact["model"]
                tra_meta = artifact["tra_meta"]
                norm_stats = artifact.get("norm_stats")
                handler_class = model_version.dataset if model_version.dataset in SUPPORTED_HANDLERS else "Alpha158"

                warmup_days = tra_meta["seq_len"] + tra_meta.get("horizon", 2) + 5
                full_cal = D.calendar(end_time=trade_date)
                warmup_start_idx = max(0, len(full_cal) - warmup_days)
                test_start = full_cal[warmup_start_idx].strftime("%Y-%m-%d")

                handler_config = self._build_handler_config(
                    handler_class=handler_class,
                    start_time=test_start, end_time=trade_date,
                    instruments=model_version.market,
                    label_expr=label_expr,
                    skip_norm=True,
                )
                dataset = init_instance_by_config({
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
                })
                if norm_stats is not None:
                    ModelEngine._apply_norm_to_mts_dataset(dataset, norm_stats)
                model_obj._inference_no_label = True
                pred = model_obj.predict(dataset, segment="test")
                model_obj._inference_no_label = False
                return pred

            else:
                model_obj = artifact
                handler_class = model_version.dataset if model_version.dataset in SUPPORTED_HANDLERS else "Alpha158"
                handler_config = self._build_handler_config(
                    handler_class=handler_class,
                    start_time=trade_date, end_time=trade_date,
                    instruments=model_version.market,
                    fit_start_time=fit_start, fit_end_time=fit_end,
                    label_expr=label_expr,
                )
                dataset = init_instance_by_config({
                    "class": "DatasetH",
                    "module_path": "qlib.data.dataset",
                    "kwargs": {
                        "handler": handler_config,
                        "segments": {"test": (trade_date, trade_date)},
                    },
                })
                return model_obj.predict(dataset, segment="test")

        except Exception as e:
            logger.error(f"模型 {model_version.id} ({model_version.model_type}) 预测失败: {e}")
            return None

    def _build_handler_config(self, handler_class, start_time, end_time,
                              instruments, fit_start_time=None, fit_end_time=None,
                              label_expr=None, skip_norm=False):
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

    def _build_traditional_factors(self, instruments, start_time, end_time,
                                   factor_groups: list[str]) -> pd.DataFrame:
        """Compute traditional quant factors using Qlib expressions."""
        all_exprs = []
        all_names = []
        for group_name in factor_groups:
            if group_name in TRADITIONAL_FACTOR_GROUPS:
                for expr, name in TRADITIONAL_FACTOR_GROUPS[group_name]:
                    all_exprs.append(expr)
                    all_names.append(name)

        if not all_exprs:
            return pd.DataFrame()

        inst = D.instruments(market=instruments)
        df = D.features(
            instruments=inst,
            fields=all_exprs,
            start_time=start_time,
            end_time=end_time,
        )
        df.columns = all_names

        df = df.replace([np.inf, -np.inf], np.nan)
        for col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val if not np.isnan(median_val) else 0.0)

        return df

    def _build_labels(self, instruments, start_time, end_time, label_expr=None) -> pd.Series:
        expr = label_expr or DEFAULT_LABEL_EXPR
        inst = D.instruments(market=instruments)
        df = D.features(
            instruments=inst,
            fields=[expr],
            start_time=start_time,
            end_time=end_time,
        )
        df.columns = ["label"]
        return df["label"]

    def _merge_features(self, hidden_df: pd.DataFrame, trad_factors: pd.DataFrame,
                        labels: pd.Series) -> pd.DataFrame:
        """Merge hidden vectors with traditional factors, aligned by index."""
        merged = hidden_df.join(trad_factors, how="inner")
        merged = merged.join(labels, how="inner")
        merged = merged.dropna(subset=["label"])
        return merged

    def _build_stage2_dataset(self, train_df, valid_df, test_df, feature_cols):
        """Build a pseudo DatasetH from pre-merged DataFrames for LGBModel."""
        return _PandasDatasetAdapter(train_df, valid_df, test_df, feature_cols)

    def _build_prediction_dataset(self, features_df: pd.DataFrame):
        """Build a prediction-only dataset adapter."""
        return _PandasDatasetAdapter(
            train_df=features_df, valid_df=features_df, test_df=features_df,
            feature_cols=list(features_df.columns),
        )

    def _compute_metrics(self, pred, dataset, segment: str) -> dict:
        from app.core.model_engine import ModelEngine
        pred_s, label_s = ModelEngine._extract_pred_and_label(pred, dataset, segment)
        aligned = pd.concat([pred_s.rename("pred"), label_s.rename("label")], axis=1).dropna()
        return self._calc_ic_metrics(aligned)

    def _compute_metrics_from_df(self, pred: pd.Series, merged_df: pd.DataFrame) -> dict:
        label = merged_df["label"]
        aligned = pd.concat([pred.rename("pred"), label.rename("label")], axis=1).dropna()
        return self._calc_ic_metrics(aligned)

    def _calc_ic_metrics(self, aligned: pd.DataFrame) -> dict:
        ic_list, rank_ic_list, ls_returns = [], [], []

        for dt in aligned.index.get_level_values(0).unique():
            sub = aligned[aligned.index.get_level_values(0) == dt]
            if len(sub) < 10:
                continue

            ic, _ = stats.pearsonr(sub["pred"], sub["label"])
            rank_ic, _ = stats.spearmanr(sub["pred"], sub["label"])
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

        return metrics

    def _get_lgb_importance(self, lgb_model) -> Optional[dict]:
        try:
            importance = lgb_model.get_feature_importance()
            if isinstance(importance, dict):
                return importance
            elif hasattr(importance, "tolist"):
                return {f"feature_{i}": v for i, v in enumerate(importance.tolist())}
        except Exception:
            pass
        return None

    def _parse_training_log(self, raw_output: str) -> dict:
        metrics: dict[str, list] = {}

        lgb_pattern = re.compile(r"\[(\d+)\]\s+([\w']+)\s*:\s*([\d.eE+-]+)")
        for line in raw_output.splitlines():
            parts = lgb_pattern.findall(line)
            if parts:
                iteration = int(parts[0][0])
                for _, metric_name, value in parts:
                    key = f"lgb_{metric_name.replace(chr(39), '')}"
                    metrics.setdefault(key, []).append([iteration, float(value)])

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

        raw_truncated = raw_output[:5000] if len(raw_output) > 5000 else raw_output
        return {"raw": raw_truncated, "metrics": metrics}

    def _qlib_to_ts_code(self, qlib_code: str) -> str:
        exchange = qlib_code[:2]
        symbol = qlib_code[2:]
        return f"{symbol}.{exchange}"


class _PandasDatasetAdapter:
    """
    Minimal adapter that wraps pre-merged DataFrames to satisfy LGBModel's
    expected interface (prepare method returning feature/label DataFrames).
    """

    def __init__(self, train_df: pd.DataFrame, valid_df: pd.DataFrame,
                 test_df: pd.DataFrame, feature_cols: list[str]):
        self._data = {"train": train_df, "valid": valid_df, "test": test_df}
        self._feature_cols = feature_cols

    def prepare(self, segment: str, col_set=None, data_key=None, **kwargs):
        df = self._data.get(segment)
        if df is None or df.empty:
            return pd.DataFrame()

        if col_set == "label":
            if "label" in df.columns:
                return df[["label"]]
            return pd.DataFrame(index=df.index)

        if col_set == ["feature", "label"] or col_set == ("feature", "label"):
            available_feat = [c for c in self._feature_cols if c in df.columns]
            result_cols = available_feat
            if "label" in df.columns:
                result_cols = available_feat + ["label"]
            return df[result_cols]

        if col_set == "feature" or col_set == ["feature"]:
            available_feat = [c for c in self._feature_cols if c in df.columns]
            return df[available_feat]

        available_feat = [c for c in self._feature_cols if c in df.columns]
        result_cols = available_feat
        if "label" in df.columns:
            result_cols = available_feat + ["label"]
        return df[result_cols]
