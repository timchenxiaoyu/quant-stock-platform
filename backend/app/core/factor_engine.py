import logging
from typing import Optional

import numpy as np
import pandas as pd
import qlib
from qlib.data import D
from app.core.qlib_init import ensure_qlib_init
from scipy import stats

from app.config import get_settings

logger = logging.getLogger(__name__)


class FactorEngine:
    """因子计算引擎，基于 Qlib 进行因子计算与分析"""

    def __init__(self):
        ensure_qlib_init()

    def compute_factor(
        self,
        expression: str,
        start_date: str,
        end_date: str,
        market: str = "csi300",
    ) -> pd.DataFrame:
        """
        使用 Qlib 的 D.features() 计算因子值
        expression: Qlib 表达式，如 "$close/Ref($close,5)-1"
        返回 DataFrame，index 为 (datetime, instrument)，列为因子值
        """
        logger.warning(f"[compute_factor] expr={expression!r}, {start_date}~{end_date}, market={market}")

        instruments = D.instruments(market=market)
        fields = [expression]
        names = ["factor"]

        df = D.features(
            instruments,
            fields,
            start_time=start_date,
            end_time=end_date,
        )
        df.columns = names
        logger.warning(f"[compute_factor] result shape={df.shape}, nulls={df['factor'].isna().sum()}")

        if df.empty:
            available = "$open, $high, $low, $close, $volume, $amount, $adj_factor, $change"
            raise ValueError(
                f"因子表达式 '{expression}' 计算结果为空。\n"
                f"Qlib cn_data 仅支持 OHLCV 行情字段：{available}。\n"
                f"不支持 $roe、$pe、$pb 等基本面字段，请修改表达式。"
            )
        return df

    def analyze_factor(self, factor_values: pd.Series, returns: pd.Series) -> dict:
        """
        计算因子分析指标
        factor_values: 因子值 Series，index 为 (datetime, instrument)
        returns: 未来收益率 Series，对齐的 index
        """
        aligned = pd.concat([factor_values, returns], axis=1).dropna()
        if aligned.empty:
            return {"error": "无有效数据"}

        factor_col = aligned.iloc[:, 0]
        return_col = aligned.iloc[:, 1]

        dates = aligned.index.get_level_values(0).unique()
        ic_list = []
        rank_ic_list = []
        valid_dates = []

        for dt in dates:
            mask = aligned.index.get_level_values(0) == dt
            f = factor_col[mask]
            r = return_col[mask]
            if len(f) < 10:
                continue

            ic, _ = stats.pearsonr(f, r)
            rank_ic, _ = stats.spearmanr(f, r)
            ic_list.append(float(ic))
            rank_ic_list.append(float(rank_ic))
            valid_dates.append(dt)

        if not ic_list:
            return {"error": "有效截面数据不足"}

        ic_series = pd.Series(ic_list)
        rank_ic_series = pd.Series(rank_ic_list)

        group_returns = self._compute_group_returns(aligned, n_groups=5)

        return {
            "ic_mean": float(ic_series.mean()),
            "ic_std": float(ic_series.std()),
            "icir": float(ic_series.mean() / ic_series.std()) if ic_series.std() > 0 else 0.0,
            "rank_ic_mean": float(rank_ic_series.mean()),
            "rank_ic_std": float(rank_ic_series.std()),
            "rank_icir": (
                float(rank_ic_series.mean() / rank_ic_series.std())
                if rank_ic_series.std() > 0 else 0.0
            ),
            "ic_positive_ratio": float((ic_series > 0).mean()),
            "ic_series": {
                "dates": [str(d.date()) if hasattr(d, "date") else str(d) for d in valid_dates],
                "values": ic_list,
            },
            "group_returns": group_returns,
            "num_dates": len(ic_list),
        }

    def _compute_group_returns(self, aligned: pd.DataFrame, n_groups: int = 5) -> dict:
        """分组计算因子收益"""
        factor_col = aligned.iloc[:, 0]
        return_col = aligned.iloc[:, 1]

        dates = aligned.index.get_level_values(0).unique()
        group_ret = {f"group_{i+1}": [] for i in range(n_groups)}

        for dt in dates:
            mask = aligned.index.get_level_values(0) == dt
            f = factor_col[mask]
            r = return_col[mask]
            if len(f) < n_groups:
                continue

            sorted_idx = f.argsort()
            group_size = len(f) // n_groups

            for g in range(n_groups):
                start = g * group_size
                end = start + group_size if g < n_groups - 1 else len(f)
                group_ret[f"group_{g+1}"].append(float(r.iloc[sorted_idx[start:end]].mean()))

        return {k: float(np.mean(v)) if v else 0.0 for k, v in group_ret.items()}

    def get_factor_correlation(self, factor_expressions: list[str], market: str = "csi300",
                               start_date: str = "2020-01-01", end_date: str = "2023-12-31") -> dict:
        """计算多个因子之间的相关性矩阵"""
        instruments = D.instruments(market=market)

        df = D.features(
            instruments=instruments,
            fields=factor_expressions,
            start_time=start_date,
            end_time=end_date,
        )
        df.columns = [f"factor_{i}" for i in range(len(factor_expressions))]

        corr_matrix = df.corr(method="spearman")

        return {
            "correlation_matrix": corr_matrix.to_dict(),
            "factor_names": list(corr_matrix.columns),
        }

    def get_builtin_factors(self) -> list[dict]:
        """返回 Alpha158 内置因子列表"""
        alpha158_factors = [
            {"name": "KBAR_open", "expression": "$open/$close", "category": "价格", "description": "开盘价/收盘价"},
            {"name": "KBAR_high", "expression": "$high/$close", "category": "价格", "description": "最高价/收盘价"},
            {"name": "KBAR_low", "expression": "$low/$close", "category": "价格", "description": "最低价/收盘价"},
            {"name": "KBAR_upper_shadow", "expression": "($high-Greater($open,$close))/$close", "category": "价格", "description": "上影线"},
            {"name": "KBAR_lower_shadow", "expression": "(Less($open,$close)-$low)/$close", "category": "价格", "description": "下影线"},
            {"name": "ROC5", "expression": "Ref($close,5)/$close", "category": "动量", "description": "5日变动率"},
            {"name": "ROC10", "expression": "Ref($close,10)/$close", "category": "动量", "description": "10日变动率"},
            {"name": "ROC20", "expression": "Ref($close,20)/$close", "category": "动量", "description": "20日变动率"},
            {"name": "ROC30", "expression": "Ref($close,30)/$close", "category": "动量", "description": "30日变动率"},
            {"name": "ROC60", "expression": "Ref($close,60)/$close", "category": "动量", "description": "60日变动率"},
            {"name": "MA5", "expression": "Mean($close,5)/$close", "category": "均线", "description": "5日均线偏离"},
            {"name": "MA10", "expression": "Mean($close,10)/$close", "category": "均线", "description": "10日均线偏离"},
            {"name": "MA20", "expression": "Mean($close,20)/$close", "category": "均线", "description": "20日均线偏离"},
            {"name": "MA30", "expression": "Mean($close,30)/$close", "category": "均线", "description": "30日均线偏离"},
            {"name": "MA60", "expression": "Mean($close,60)/$close", "category": "均线", "description": "60日均线偏离"},
            {"name": "STD5", "expression": "Std($close,5)/$close", "category": "波动率", "description": "5日波动率"},
            {"name": "STD10", "expression": "Std($close,10)/$close", "category": "波动率", "description": "10日波动率"},
            {"name": "STD20", "expression": "Std($close,20)/$close", "category": "波动率", "description": "20日波动率"},
            {"name": "STD60", "expression": "Std($close,60)/$close", "category": "波动率", "description": "60日波动率"},
            {"name": "VOLUME_MA5", "expression": "Mean($volume,5)/($volume+1e-12)", "category": "成交量", "description": "5日成交量均值比"},
            {"name": "VOLUME_MA10", "expression": "Mean($volume,10)/($volume+1e-12)", "category": "成交量", "description": "10日成交量均值比"},
            {"name": "VOLUME_MA20", "expression": "Mean($volume,20)/($volume+1e-12)", "category": "成交量", "description": "20日成交量均值比"},
            {"name": "RSRS", "expression": "($high-$low)/$open", "category": "技术指标", "description": "阻力支撑相对强度"},
            {"name": "CORR5", "expression": "Corr($close,$volume,5)", "category": "量价相关", "description": "5日量价相关"},
            {"name": "CORR10", "expression": "Corr($close,$volume,10)", "category": "量价相关", "description": "10日量价相关"},
            {"name": "CORD5", "expression": "Corr($close/Ref($close,1),$volume/Ref($volume,1),5)", "category": "量价相关", "description": "5日涨跌量价相关"},
            {"name": "WVMA5", "expression": "Std(Abs($close/Ref($close,1)-1)*$volume,5)/(Mean(Abs($close/Ref($close,1)-1)*$volume,5)+1e-12)", "category": "量价相关", "description": "5日加权波动"},
            {"name": "BETA5", "expression": "Slope($close,5)/$close", "category": "趋势", "description": "5日线性趋势"},
            {"name": "BETA10", "expression": "Slope($close,10)/$close", "category": "趋势", "description": "10日线性趋势"},
            {"name": "BETA20", "expression": "Slope($close,20)/$close", "category": "趋势", "description": "20日线性趋势"},
        ]
        return alpha158_factors
