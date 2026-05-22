import os
import logging
import time
import shutil
import tempfile
import fcntl
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import tushare as ts
from sqlalchemy import select, func
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.config import get_settings
from app.database import SyncSessionLocal
from app.models.stock import Stock, StockDaily, Industry, FinancialIndicator, IndexWeight

logger = logging.getLogger(__name__)


class TushareDataSync:
    """Tushare 数据同步引擎，负责从 Tushare Pro 拉取数据并同步到数据库"""

    def __init__(self, token: str = None):
        settings = get_settings()
        self.pro = ts.pro_api(token or settings.TUSHARE_TOKEN)
        self.qlib_data_dir = os.path.expanduser(settings.QLIB_DATA_DIR)

    @staticmethod
    def _replace_dir_atomic(src: Path, dst: Path):
        """Replace a Qlib data directory with a fully built staging directory."""
        backup = dst.with_name(f"{dst.name}.bak")
        if backup.exists():
            shutil.rmtree(backup)
        if dst.exists():
            os.replace(dst, backup)
        os.replace(src, dst)
        if backup.exists():
            shutil.rmtree(backup)

    def _run_with_file_lock(self, lock_name: str, fn):
        lock_path = Path(tempfile.gettempdir()) / lock_name
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, "w") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            return fn()

    @staticmethod
    def _upsert_stock_daily(db, records: list[dict]):
        if not records:
            return
        stmt = pg_insert(StockDaily.__table__).values(records)
        excluded = stmt.excluded
        update_cols = {
            col: getattr(excluded, col)
            for col in (
                "open", "high", "low", "close", "pre_close", "pct_chg", "volume", "amount",
                "turnover_rate", "pe", "pb", "ps", "total_mv", "circ_mv", "adj_factor",
            )
        }
        db.execute(
            stmt.on_conflict_do_update(
                index_elements=["market_type", "ts_code", "trade_date"],
                set_=update_cols,
            )
        )

    def sync_stock_list(self) -> dict:
        """从 tushare 拉取全部 A 股股票列表并存入 stocks 表"""
        logger.info("开始同步股票列表...")

        df_l = self.pro.stock_basic(
            exchange="", list_status="L",
            fields="ts_code,symbol,name,area,industry,market,list_date,is_hs"
        )
        df_d = self.pro.stock_basic(
            exchange="", list_status="D",
            fields="ts_code,symbol,name,area,industry,market,list_date,delist_date,is_hs"
        )
        df_p = self.pro.stock_basic(
            exchange="", list_status="P",
            fields="ts_code,symbol,name,area,industry,market,list_date,is_hs"
        )
        df = pd.concat([df_l, df_d, df_p], ignore_index=True)

        db = SyncSessionLocal()
        try:
            inserted, updated = 0, 0
            for _, row in df.iterrows():
                existing = db.execute(
                    select(Stock).where(Stock.ts_code == row["ts_code"])
                ).scalar_one_or_none()

                list_date = (
                    datetime.strptime(row["list_date"], "%Y%m%d").date()
                    if pd.notna(row.get("list_date")) else None
                )
                delist_date = (
                    datetime.strptime(row["delist_date"], "%Y%m%d").date()
                    if pd.notna(row.get("delist_date")) else None
                )

                if existing:
                    existing.name = row["name"]
                    existing.area = row.get("area")
                    existing.industry = row.get("industry")
                    existing.market = row.get("market")
                    existing.list_date = list_date
                    existing.delist_date = delist_date
                    existing.is_hs = row.get("is_hs")
                    updated += 1
                else:
                    stock = Stock(
                        ts_code=row["ts_code"],
                        symbol=row["symbol"],
                        name=row["name"],
                        area=row.get("area"),
                        industry=row.get("industry"),
                        market=row.get("market"),
                        list_date=list_date,
                        delist_date=delist_date,
                        is_hs=row.get("is_hs"),
                    )
                    db.add(stock)
                    inserted += 1

            db.commit()
            logger.info(f"股票列表同步完成: 新增 {inserted}, 更新 {updated}")
            return {"inserted": inserted, "updated": updated, "total": len(df)}
        except Exception as e:
            db.rollback()
            logger.error(f"同步股票列表失败: {e}")
            raise
        finally:
            db.close()

    def sync_daily_data(self, start_date: str, end_date: str) -> dict:
        """
        拉取日线行情+每日指标+复权因子，存入 stock_daily 表
        start_date/end_date 格式: YYYYMMDD
        """
        logger.info(f"开始同步日线数据: {start_date} ~ {end_date}")

        trade_dates = self.pro.trade_cal(
            exchange="SSE", start_date=start_date, end_date=end_date, is_open="1"
        )["cal_date"].tolist()

        db = SyncSessionLocal()
        total_records = 0

        try:
            for trade_date in trade_dates:
                df_daily = self.pro.daily(trade_date=trade_date)
                if df_daily.empty:
                    continue

                df_basic = self.pro.daily_basic(
                    trade_date=trade_date,
                    fields="ts_code,trade_date,turnover_rate,pe,pb,ps,total_mv,circ_mv"
                )

                df_adj = self.pro.adj_factor(trade_date=trade_date)

                df = df_daily.merge(df_basic, on=["ts_code", "trade_date"], how="left")
                df = df.merge(df_adj, on=["ts_code", "trade_date"], how="left")

                records = []
                for _, row in df.iterrows():
                    records.append({
                        "ts_code": row["ts_code"],
                        "trade_date": datetime.strptime(row["trade_date"], "%Y%m%d").date(),
                        "market_type": "CN",
                        "open": row.get("open"),
                        "high": row.get("high"),
                        "low": row.get("low"),
                        "close": row.get("close"),
                        "pre_close": row.get("pre_close"),
                        "pct_chg": row.get("pct_chg"),
                        "volume": row.get("vol"),
                        "amount": row.get("amount"),
                        "turnover_rate": row.get("turnover_rate"),
                        "pe": row.get("pe"),
                        "pb": row.get("pb"),
                        "ps": row.get("ps"),
                        "total_mv": row.get("total_mv"),
                        "circ_mv": row.get("circ_mv"),
                        "adj_factor": row.get("adj_factor"),
                    })
                self._upsert_stock_daily(db, records)

                total_records += len(df)
                db.commit()
                logger.info(f"已同步 {trade_date}: {len(df)} 条记录")

            logger.info(f"日线数据同步完成: 共 {total_records} 条")
            return {"total_records": total_records, "trade_dates": len(trade_dates)}
        except Exception as e:
            db.rollback()
            logger.error(f"同步日线数据失败: {e}")
            raise
        finally:
            db.close()

    def sync_industry(self) -> dict:
        """拉取申万行业分类"""
        logger.info("开始同步申万行业分类...")

        db = SyncSessionLocal()
        try:
            total = 0
            for level in ["L1", "L2", "L3"]:
                df = self.pro.index_classify(level=level, src="SW")
                if df.empty:
                    continue

                for _, row in df.iterrows():
                    existing = db.execute(
                        select(Industry).where(
                            Industry.index_code == row["index_code"],
                            Industry.level == level,
                        )
                    ).scalar_one_or_none()

                    if not existing:
                        record = Industry(
                            index_code=row["index_code"],
                            index_name=row["index_name"],
                            level=level,
                            industry_name=row.get("industry_name"),
                            src="SW",
                        )
                        db.add(record)
                        total += 1

            db.commit()
            logger.info(f"行业分类同步完成: 新增 {total} 条")
            return {"inserted": total}
        except Exception as e:
            db.rollback()
            logger.error(f"同步行业分类失败: {e}")
            raise
        finally:
            db.close()

    def _ts_code_to_qlib(self, ts_code: str) -> str:
        """tushare 代码转 qlib 代码: 000001.SZ -> SZ000001"""
        symbol, exchange = ts_code.split(".")
        return f"{exchange}{symbol}"

    def convert_to_qlib_format(self) -> dict:
        """将 PostgreSQL 中的数据转为 Qlib bin 格式（批量读取，高性能）"""
        logger.info("开始转换 Qlib 数据格式...")

        target_dir = Path(self.qlib_data_dir).expanduser()
        staging_parent = target_dir.parent
        staging_parent.mkdir(parents=True, exist_ok=True)
        tmp_dir_obj = tempfile.TemporaryDirectory(prefix=f".{target_dir.name}.", dir=str(staging_parent))
        qlib_dir = Path(tmp_dir_obj.name)
        features_dir = qlib_dir / "features"
        calendars_dir = qlib_dir / "calendars"
        instruments_dir = qlib_dir / "instruments"
        for d in [features_dir, calendars_dir, instruments_dir]:
            d.mkdir(parents=True, exist_ok=True)

        db = SyncSessionLocal()
        try:
            settings = get_settings()
            from app.database import sync_engine

            logger.info("批量读取 A 股日线数据（含估值字段）...")
            df_all = pd.read_sql(
                "SELECT ts_code, trade_date, open, high, low, close, volume, amount, adj_factor,"
                " pe, pb, ps, total_mv, circ_mv, turnover_rate "
                "FROM stock_daily WHERE market_type = 'CN' OR market_type IS NULL "
                "ORDER BY ts_code, trade_date",
                sync_engine,
            )
            logger.info(f"读取完成: {len(df_all)} 条记录")

            if df_all.empty:
                return {"exported_stocks": 0, "error": "数据库中无行情数据"}

            df_all["trade_date"] = pd.to_datetime(df_all["trade_date"])
            all_dates = sorted(df_all["trade_date"].unique())
            date_to_idx = {d: i for i, d in enumerate(all_dates)}
            all_dates_idx = pd.DatetimeIndex(all_dates)
            n_all_dates = len(all_dates)

            calendar_path = calendars_dir / "day.txt"
            with open(calendar_path, "w") as f:
                for d in all_dates:
                    f.write(pd.Timestamp(d).strftime("%Y-%m-%d") + "\n")
            logger.info(f"日历写入完成: {len(all_dates)} 个交易日")

            # OHLCV + 复权字段
            ohlcv_fields = ["open", "high", "low", "close", "volume", "amount", "adj_factor"]
            # 日频估值字段（无需复权处理）
            valuation_fields = ["pe", "pb", "ps", "total_mv", "circ_mv", "turnover_rate"]
            exported_count = 0
            instrument_lines = []

            for ts_code, group in df_all.groupby("ts_code"):
                group = group.sort_values("trade_date").reset_index(drop=True)
                qlib_code = self._ts_code_to_qlib(ts_code)
                stock_dir = features_dir / qlib_code
                stock_dir.mkdir(parents=True, exist_ok=True)

                start_date = group["trade_date"].iloc[0]
                end_date = group["trade_date"].iloc[-1]
                start_idx = date_to_idx[start_date]
                end_idx = date_to_idx[end_date] + 1

                group_indexed = group.set_index("trade_date").reindex(
                    all_dates[start_idx:end_idx]
                )

                adj = group_indexed["adj_factor"].values
                adj_ratio = np.where(np.isnan(adj) | (adj == 0), 1.0, adj).astype("float32")
                for col in ("open", "high", "low", "close"):
                    group_indexed[col] = group_indexed[col].values * adj_ratio

                for field in ohlcv_fields:
                    arr = group_indexed[field].astype("float32").values
                    bin_path = stock_dir / f"{field}.day.bin"
                    with open(bin_path, "wb") as f:
                        np.hstack([np.float32(start_idx), arr]).tofile(f)

                for field in valuation_fields:
                    arr = group_indexed[field].astype("float32").values
                    bin_path = stock_dir / f"{field}.day.bin"
                    with open(bin_path, "wb") as f:
                        np.hstack([np.float32(start_idx), arr]).tofile(f)

                instrument_lines.append(
                    f"{qlib_code}\t{pd.Timestamp(start_date).strftime('%Y-%m-%d')}\t{pd.Timestamp(end_date).strftime('%Y-%m-%d')}"
                )
                exported_count += 1
                if exported_count % 500 == 0:
                    logger.info(f"已处理 {exported_count} 只股票...")

            # ---------- 季度财务指标：前向填充到日频 ----------
            fin_fields = ["roe", "roa", "grossprofit_margin", "netprofit_margin",
                          "basic_eps", "tr_yoy", "netprofit_yoy", "debt_to_assets"]
            try:
                df_fin = pd.read_sql(
                    "SELECT ts_code, ann_date, roe, roa, grossprofit_margin, netprofit_margin,"
                    " basic_eps, tr_yoy, netprofit_yoy, debt_to_assets "
                    "FROM financial_indicators ORDER BY ts_code, ann_date",
                    sync_engine,
                )
                if not df_fin.empty:
                    df_fin["ann_date"] = pd.to_datetime(df_fin["ann_date"])
                    fin_exported = 0
                    for ts_code, fin_group in df_fin.groupby("ts_code"):
                        qlib_code = self._ts_code_to_qlib(ts_code)
                        stock_dir = features_dir / qlib_code
                        if not stock_dir.exists():
                            continue
                        fin_group = (
                            fin_group.set_index("ann_date")[fin_fields]
                            .sort_index()
                        )
                        # 去重（同一公告日取最新一条）
                        fin_group = fin_group[~fin_group.index.duplicated(keep="last")]
                        # 前向填充到所有交易日
                        fin_daily = fin_group.reindex(all_dates_idx, method="ffill")
                        for field in fin_fields:
                            arr = fin_daily[field].astype("float32").values
                            bin_path = stock_dir / f"{field}.day.bin"
                            with open(bin_path, "wb") as f:
                                np.hstack([np.float32(0), arr]).tofile(f)
                        fin_exported += 1

                    logger.info(f"季度财务指标写入完成: {fin_exported} 只股票")
                else:
                    logger.info("financial_indicators 表为空，跳过财务因子写入")
            except Exception as e:
                logger.warning(f"写入财务因子时出错（不影响行情数据）: {e}")

            index_count = self._write_index_bin_files(
                features_dir, instrument_lines, all_dates, date_to_idx
            )

            all_path = instruments_dir / "all.txt"
            with open(all_path, "w") as f:
                f.write("\n".join(instrument_lines) + "\n")

            self._generate_market_instruments(
                instruments_dir, instrument_lines, all_dates, None
            )

            def _swap():
                self._replace_dir_atomic(qlib_dir, target_dir)

            self._run_with_file_lock("quant_stock_qlib_cn.lock", _swap)
            tmp_dir_obj = None
            logger.info(f"Qlib 格式转换完成: 导出 {exported_count} 只股票, {index_count} 个指数")
            return {"exported_stocks": exported_count, "index_count": index_count, "qlib_dir": str(target_dir)}
        except Exception as e:
            logger.error(f"转换 Qlib 格式失败: {e}")
            raise
        finally:
            if tmp_dir_obj is not None:
                try:
                    tmp_dir_obj.cleanup()
                except Exception:
                    pass
            db.close()

    def _write_index_bin_files(self, features_dir: Path, instrument_lines: list, all_dates, date_to_idx: dict) -> int:
        """从 Tushare 拉取指数日线并写入 Qlib bin 文件"""
        INDEX_LIST = [
            ("000300.SH", "SH000300"),
            ("000905.SH", "SH000905"),
            ("000852.SH", "SH000852"),
        ]

        if not all_dates or len(all_dates) == 0:
            return 0

        start_date = pd.Timestamp(all_dates[0]).strftime("%Y%m%d")
        end_date = pd.Timestamp(all_dates[-1]).strftime("%Y%m%d")
        fields = ["open", "high", "low", "close", "volume", "amount"]
        count = 0

        for ts_code, qlib_code in INDEX_LIST:
            try:
                df = self.pro.index_daily(
                    ts_code=ts_code, start_date=start_date, end_date=end_date
                )
                if df is None or df.empty:
                    logger.warning(f"指数 {ts_code} 无数据")
                    continue

                df["trade_date"] = pd.to_datetime(df["trade_date"])
                df = df.sort_values("trade_date").reset_index(drop=True)

                df_aligned = df[df["trade_date"].isin(date_to_idx.keys())]
                if df_aligned.empty:
                    logger.warning(f"指数 {ts_code} 在日历范围内无数据")
                    continue

                stock_dir = features_dir / qlib_code
                stock_dir.mkdir(parents=True, exist_ok=True)

                idx_start = date_to_idx[df_aligned["trade_date"].iloc[0]]

                col_map = {
                    "open": "open", "high": "high", "low": "low",
                    "close": "close", "volume": "vol", "amount": "amount",
                }

                for field in fields:
                    src_col = col_map.get(field, field)
                    if src_col not in df_aligned.columns:
                        arr = np.zeros(len(df_aligned), dtype=np.float32)
                    else:
                        arr = df_aligned[src_col].astype("float32").values

                    bin_path = stock_dir / f"{field}.day.bin"
                    with open(bin_path, "wb") as f:
                        np.hstack([np.float32(idx_start), arr]).tofile(f)

                adj_arr = np.ones(len(df_aligned), dtype=np.float32)
                adj_path = stock_dir / "adj_factor.day.bin"
                with open(adj_path, "wb") as f:
                    np.hstack([np.float32(idx_start), adj_arr]).tofile(f)

                start_dt = pd.Timestamp(df_aligned["trade_date"].iloc[0]).strftime("%Y-%m-%d")
                end_dt = pd.Timestamp(df_aligned["trade_date"].iloc[-1]).strftime("%Y-%m-%d")
                instrument_lines.append(f"{qlib_code}\t{start_dt}\t{end_dt}")

                count += 1
                logger.info(f"指数 {ts_code} -> {qlib_code} 写入完成: {len(df_aligned)} 天")

            except Exception as e:
                logger.warning(f"指数 {ts_code} 写入失败: {e}")

        return count

    def _generate_market_instruments(self, instruments_dir, instrument_lines, all_dates=None, _db=None):
        """生成 csi300/csi500/csi1000 的 instruments 文件（基于历史成分股，消除前视偏差）"""
        import time

        all_instruments = {}
        for line in instrument_lines:
            parts = line.split("\t")
            if len(parts) >= 3:
                all_instruments[parts[0]] = (parts[1], parts[2])

        if all_dates and len(all_dates) > 0:
            data_start = pd.Timestamp(all_dates[0]).strftime("%Y-%m-%d")
            data_end = pd.Timestamp(all_dates[-1]).strftime("%Y-%m-%d")
        else:
            all_starts = [v[0] for v in all_instruments.values()]
            all_ends = [v[1] for v in all_instruments.values()]
            data_start = min(all_starts) if all_starts else "2010-01-01"
            data_end = max(all_ends) if all_ends else "2025-12-31"

        index_weight_candidates: dict[str, list[str]] = {
            "csi300": ["399300.SZ", "000300.SH"],
            "csi500": ["399905.SZ", "000905.SH"],
            "csi1000": ["399852.SZ", "000852.SH"],
        }
        market_order = ["csi300", "csi500", "csi1000"]

        for mi, market in enumerate(market_order):
            try:
                candidates = index_weight_candidates[market]

                members_history = self._load_members_from_db(candidates, data_start, data_end)

                if not members_history:
                    if mi > 0:
                        time.sleep(2.0)
                    logger.info(f"{market} DB 无缓存成分股数据，尝试实时 API")
                    used_code = ""
                    for index_code in candidates:
                        members_history = self._fetch_index_members_history(
                            index_code, data_start, data_end
                        )
                        time.sleep(0.35)
                        if members_history:
                            used_code = index_code
                            break
                else:
                    used_code = "DB_CACHE"

                if not members_history:
                    logger.error(
                        f"{market}（已尝试 {','.join(candidates)}）历史成分股为空，"
                        f"跳过生成（请先执行「同步指数成分股」任务）"
                    )
                    continue

                all_ranges = [r for ranges in members_history.values() for r in ranges]
                all_member_starts = [v[0] for v in all_ranges]
                all_member_ends = [v[1] for v in all_ranges]
                unique_starts = set(all_member_starts)
                unique_ends = set(all_member_ends)
                history_unreliable = (len(unique_starts) <= 1 and len(unique_ends) <= 1)
                if history_unreliable:
                    logger.error(
                        f"{market}({used_code}) 历史成分股日期不可靠"
                        f"（仅 {unique_starts}~{unique_ends}），跳过生成以避免前视偏差"
                    )
                    continue

                latest_member_end = max(all_member_ends)

                market_lines = []
                for qlib_code, member_ranges in members_history.items():
                    if qlib_code not in all_instruments:
                        continue
                    data_s, data_e = all_instruments[qlib_code]
                    for member_start, member_end in member_ranges:
                        effective_start = max(data_s, member_start)
                        if member_end >= latest_member_end:
                            effective_end = data_e
                        else:
                            effective_end = min(data_e, member_end)
                        if effective_start <= effective_end:
                            market_lines.append(f"{qlib_code}\t{effective_start}\t{effective_end}")

                if not market_lines:
                    logger.error(
                        f"{market} 匹配成分股为 0，跳过生成"
                    )
                    continue

                market_path = instruments_dir / f"{market}.txt"
                with open(market_path, "w") as f:
                    f.write("\n".join(sorted(market_lines)) + "\n")

                logger.info(
                    f"{market} instruments 生成完成: {len(market_lines)} 只股票 "
                    f"(source: {used_code})"
                )

            except Exception as e:
                logger.error(f"生成 {market} instruments 失败: {e}，跳过")

    @staticmethod
    def _date_ranges_from_seen_dates(dates: list[str]) -> list[tuple[str, str]]:
        """Compress observed membership dates into contiguous effective ranges."""
        if not dates:
            return []
        periods = sorted({pd.Timestamp(d).to_period("M") for d in dates})
        ranges = []
        start_p = prev_p = periods[0]
        for p in periods[1:]:
            if p.ordinal == prev_p.ordinal + 1:
                prev_p = p
                continue
            ranges.append((
                start_p.to_timestamp(how="start").strftime("%Y-%m-%d"),
                prev_p.to_timestamp(how="end").strftime("%Y-%m-%d"),
            ))
            start_p = prev_p = p
        ranges.append((
            start_p.to_timestamp(how="start").strftime("%Y-%m-%d"),
            prev_p.to_timestamp(how="end").strftime("%Y-%m-%d"),
        ))
        return ranges

    def _load_members_from_db(self, index_codes: list[str], start_date: str, end_date: str) -> dict:
        """
        从 index_weights 表加载历史成分股区间。
        返回 {qlib_code: [(start_date, end_date), ...]}
        """
        db = SyncSessionLocal()
        try:
            from sqlalchemy import and_
            start_d = pd.Timestamp(start_date).date()
            end_d = pd.Timestamp(end_date).date()

            rows = db.execute(
                select(IndexWeight.con_code, IndexWeight.trade_date).where(
                    and_(
                        IndexWeight.index_code.in_(index_codes),
                        IndexWeight.trade_date >= start_d,
                        IndexWeight.trade_date <= end_d,
                    )
                )
            ).all()

            if not rows:
                return {}

            stock_dates: dict[str, list[str]] = {}
            for con_code, trade_date in rows:
                qlib_code = self._ts_code_to_qlib(con_code)
                td_str = trade_date.strftime("%Y-%m-%d")
                if qlib_code not in stock_dates:
                    stock_dates[qlib_code] = []
                stock_dates[qlib_code].append(td_str)

            result = {}
            for qlib_code, dates in stock_dates.items():
                result[qlib_code] = self._date_ranges_from_seen_dates(dates)

            logger.info(f"从 DB 加载成分股: {len(result)} 只 (index_codes={index_codes})")
            return result
        finally:
            db.close()

    def sync_index_weights(self, start_date: str = "20100101", end_date: str = None) -> dict:
        """
        同步指数成分股权重数据到 index_weights 表。
        按月度拉取 csi300/csi500/csi1000 的历史成分股并持久化，
        后续 convert_to_qlib_format 时从 DB 读取而非实时调 API。
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")

        index_candidates = {
            "csi300": ["399300.SZ", "000300.SH"],
            "csi500": ["399905.SZ", "000905.SH"],
            "csi1000": ["399852.SZ", "000852.SH"],
        }

        db = SyncSessionLocal()
        total_upserted = 0

        try:
            start_dt = pd.Timestamp(start_date)
            end_dt = pd.Timestamp(end_date)

            for market, candidates in index_candidates.items():
                logger.info(f"同步 {market} 成分股权重: {start_date} ~ {end_date}")
                fetched = False

                for index_code in candidates:
                    if fetched:
                        break

                    start_m = start_dt.to_period("M")
                    end_m = end_dt.to_period("M")
                    market_count = 0

                    for m in pd.period_range(start_m, end_m, freq="M"):
                        m_start = m.to_timestamp(how="start")
                        m_end = m.to_timestamp(how="end")
                        eff_start = max(m_start, start_dt)
                        eff_end = min(m_end, end_dt)
                        if eff_start > eff_end:
                            continue

                        sd = eff_start.strftime("%Y%m%d")
                        ed = eff_end.strftime("%Y%m%d")

                        try:
                            df = self.pro.index_weight(
                                index_code=index_code,
                                start_date=sd,
                                end_date=ed,
                            )
                            time.sleep(0.5)
                        except Exception as e:
                            logger.warning(f"index_weight {index_code} {sd}-{ed} 失败: {e}")
                            time.sleep(1.0)
                            continue

                        if df is None or df.empty:
                            continue

                        rows_to_upsert = []
                        for _, row in df.iterrows():
                            con_code = row.get("con_code") or row.get("ts_code")
                            trade_date_val = row.get("trade_date")
                            weight_val = row.get("weight")
                            if not con_code or pd.isna(trade_date_val):
                                continue
                            td = pd.Timestamp(str(trade_date_val)).date()
                            rows_to_upsert.append({
                                "index_code": index_code,
                                "trade_date": td,
                                "con_code": str(con_code),
                                "weight": float(weight_val) if pd.notna(weight_val) else None,
                            })

                        if rows_to_upsert:
                            for r in rows_to_upsert:
                                existing = db.execute(
                                    select(IndexWeight).where(
                                        IndexWeight.index_code == r["index_code"],
                                        IndexWeight.trade_date == r["trade_date"],
                                        IndexWeight.con_code == r["con_code"],
                                    )
                                ).scalar_one_or_none()
                                if existing:
                                    existing.weight = r["weight"]
                                else:
                                    db.add(IndexWeight(**r))
                            db.commit()
                            market_count += len(rows_to_upsert)

                    if market_count > 0:
                        fetched = True
                        total_upserted += market_count
                        logger.info(f"{market}({index_code}) 同步完成: {market_count} 条记录")

                if not fetched:
                    logger.warning(f"{market} 所有候选代码均无数据")

            logger.info(f"指数成分股同步完成: 共 {total_upserted} 条记录")
            return {"upserted": total_upserted}
        except Exception as e:
            db.rollback()
            logger.error(f"同步指数成分股失败: {e}")
            raise
        finally:
            db.close()

    def _fetch_index_members_history(self, index_code: str, start_date: str, end_date: str) -> dict:
        """
        获取指数历史成分股及其在指数中的实际区间。
        按「季度」调用 index_weight(start_date, end_date)，减少请求次数、降低限流导致全程空表的概率；
        返回 {qlib_code: [(start_date, end_date), ...]}。
        start_date/end_date 格式: YYYY-MM-DD
        """
        import time

        start_dt = pd.Timestamp(start_date)
        end_dt = pd.Timestamp(end_date)

        stock_seen_dates: dict[str, list[str]] = {}
        queried = 0
        total_periods = 0

        start_q = start_dt.to_period("Q-DEC")
        end_q = end_dt.to_period("Q-DEC")
        for q in pd.period_range(start_q, end_q, freq="Q-DEC"):
            total_periods += 1
            q_start = q.to_timestamp(how="start")
            q_end = q.to_timestamp(how="end")
            eff_start = max(q_start, start_dt)
            eff_end = min(q_end, end_dt)
            if eff_start > eff_end:
                continue
            sd = eff_start.strftime("%Y%m%d")
            ed = eff_end.strftime("%Y%m%d")

            try:
                df = self.pro.index_weight(
                    index_code=index_code,
                    start_date=sd,
                    end_date=ed,
                )
                time.sleep(0.45)
                if df is not None and not df.empty:
                    queried += 1
                    for _, row in df.iterrows():
                        ts_code = row.get("con_code") or row.get("ts_code")
                        if not ts_code or not isinstance(ts_code, str) or "." not in ts_code:
                            continue
                        qlib_code = self._ts_code_to_qlib(ts_code)
                        td_val = row.get("trade_date")
                        if pd.notna(td_val):
                            report_date = pd.Timestamp(str(td_val)).strftime("%Y%m%d")
                        else:
                            report_date = sd
                        if qlib_code not in stock_seen_dates:
                            stock_seen_dates[qlib_code] = []
                        stock_seen_dates[qlib_code].append(report_date)
            except Exception as e:
                logger.warning(f"index_weight {index_code} {sd}-{ed} 失败: {e}")
                time.sleep(0.6)

        result = {}
        for qlib_code, dates in stock_seen_dates.items():
            result[qlib_code] = self._date_ranges_from_seen_dates(dates)

        logger.info(
            f"指数 {index_code} 历史成分股: {len(result)} 只, "
            f"采样 {queried}/{total_periods} 个季度 ({start_date} ~ {end_date})"
        )
        return result

    def get_market_overview(self, market: str = "CN") -> dict:
        """获取市场概览数据（涨跌统计、上涨/下跌数等）"""
        market = (market or "CN").upper()
        db = SyncSessionLocal()
        try:
            latest_date = db.execute(
                select(func.max(StockDaily.trade_date)).where(StockDaily.market_type == market)
            ).scalar()

            if not latest_date:
                return {"error": "无行情数据"}

            records = db.execute(
                select(StockDaily).where(
                    StockDaily.trade_date == latest_date,
                    StockDaily.market_type == market,
                )
            ).scalars().all()

            prev_date = db.execute(
                select(func.max(StockDaily.trade_date)).where(
                    StockDaily.trade_date < latest_date,
                    StockDaily.market_type == market,
                )
            ).scalar()

            prev_close_map = {}
            if prev_date:
                prev_records = db.execute(
                    select(StockDaily.ts_code, StockDaily.close).where(
                        StockDaily.trade_date == prev_date,
                        StockDaily.market_type == market,
                    )
                ).all()
                prev_close_map = {r[0]: r[1] for r in prev_records}

            up_count = 0
            down_count = 0
            flat_count = 0
            limit_up = 0
            limit_down = 0
            total_amount = 0.0

            for r in records:
                total_amount += (r.amount or 0)
                prev_close = prev_close_map.get(r.ts_code)
                if prev_close and prev_close > 0 and r.close:
                    change_pct = (r.close - prev_close) / prev_close * 100
                    if change_pct > 0:
                        up_count += 1
                    elif change_pct < 0:
                        down_count += 1
                    else:
                        flat_count += 1
                    if change_pct >= 9.9:
                        limit_up += 1
                    elif change_pct <= -9.9:
                        limit_down += 1

            return {
                "trade_date": latest_date.isoformat(),
                "market": market,
                "total_stocks": len(records),
                "up_count": up_count,
                "down_count": down_count,
                "flat_count": flat_count,
                "limit_up": limit_up,
                "limit_down": limit_down,
                "total_amount": round(total_amount, 2),
            }
        finally:
            db.close()

    # ==================== 港股同步 ====================

    def sync_hk_stock_list(self) -> dict:
        """从 Tushare 拉取港股列表并存入 stocks 表"""
        logger.info("开始同步港股列表...")

        df = self.pro.hk_basic(list_status="L")
        df_d = self.pro.hk_basic(list_status="D")
        df = pd.concat([df, df_d], ignore_index=True)

        db = SyncSessionLocal()
        try:
            inserted, updated = 0, 0
            for _, row in df.iterrows():
                ts_code = row["ts_code"]
                existing = db.execute(
                    select(Stock).where(Stock.ts_code == ts_code)
                ).scalar_one_or_none()

                list_date = (
                    datetime.strptime(row["list_date"], "%Y%m%d").date()
                    if pd.notna(row.get("list_date")) else None
                )
                delist_date = (
                    datetime.strptime(row["delist_date"], "%Y%m%d").date()
                    if pd.notna(row.get("delist_date")) else None
                )

                if existing:
                    existing.name = row.get("name") or row.get("enname") or ""
                    existing.list_date = list_date
                    existing.delist_date = delist_date
                    existing.market_type = "HK"
                    existing.currency = "HKD"
                    updated += 1
                else:
                    stock = Stock(
                        ts_code=ts_code,
                        symbol=ts_code.split(".")[0] if "." in ts_code else ts_code,
                        name=row.get("name") or row.get("enname") or "",
                        market=row.get("market"),
                        list_date=list_date,
                        delist_date=delist_date,
                        market_type="HK",
                        currency="HKD",
                    )
                    db.add(stock)
                    inserted += 1

            db.commit()
            logger.info(f"港股列表同步完成: 新增 {inserted}, 更新 {updated}")
            return {"inserted": inserted, "updated": updated, "total": len(df)}
        except Exception as e:
            db.rollback()
            logger.error(f"同步港股列表失败: {e}")
            raise
        finally:
            db.close()

    def sync_hk_daily_data(self, start_date: str, end_date: str) -> dict:
        """
        拉取港股日线行情（hk_daily）存入 stock_daily 表
        start_date/end_date 格式: YYYYMMDD
        """
        logger.info(f"开始同步港股日线数据: {start_date} ~ {end_date}")

        trade_dates = self.pro.hk_tradecal(
            start_date=start_date, end_date=end_date, is_open="1"
        )["cal_date"].tolist()

        db = SyncSessionLocal()
        total_records = 0

        try:
            for trade_date in trade_dates:
                time.sleep(0.4)
                df_daily = self.pro.hk_daily(trade_date=trade_date)
                if df_daily is None or df_daily.empty:
                    continue

                td = datetime.strptime(trade_date, "%Y%m%d").date()
                records = []
                for _, row in df_daily.iterrows():
                    records.append({
                        "ts_code": row["ts_code"],
                        "trade_date": td,
                        "market_type": "HK",
                        "open": row.get("open"),
                        "high": row.get("high"),
                        "low": row.get("low"),
                        "close": row.get("close"),
                        "pre_close": row.get("pre_close"),
                        "pct_chg": row.get("pct_chg"),
                        "volume": row.get("vol"),
                        "amount": row.get("amount"),
                    })
                self._upsert_stock_daily(db, records)

                total_records += len(df_daily)
                db.commit()
                logger.info(f"港股已同步 {trade_date}: {len(df_daily)} 条记录")

            logger.info(f"港股日线数据同步完成: 共 {total_records} 条")
            return {"total_records": total_records, "trade_dates": len(trade_dates)}
        except Exception as e:
            db.rollback()
            logger.error(f"同步港股日线数据失败: {e}")
            raise
        finally:
            db.close()

    # ==================== 美股同步 ====================

    def sync_us_stock_list(self) -> dict:
        """从 Tushare 拉取美股列表并存入 stocks 表"""
        logger.info("开始同步美股列表...")

        dfs = []
        offset = 0
        while True:
            df_page = self.pro.us_basic(offset=offset, limit=5000)
            if df_page is None or df_page.empty:
                break
            dfs.append(df_page)
            offset += 5000
            time.sleep(0.3)
            if len(df_page) < 5000:
                break

        if not dfs:
            return {"inserted": 0, "updated": 0, "total": 0}

        df = pd.concat(dfs, ignore_index=True)

        db = SyncSessionLocal()
        try:
            inserted, updated = 0, 0
            for _, row in df.iterrows():
                ts_code = row["ts_code"]
                existing = db.execute(
                    select(Stock).where(Stock.ts_code == ts_code)
                ).scalar_one_or_none()

                list_date = (
                    datetime.strptime(str(row["list_date"]), "%Y%m%d").date()
                    if pd.notna(row.get("list_date")) else None
                )

                name = row.get("name") or row.get("enname") or ts_code

                if existing:
                    existing.name = name
                    existing.list_date = list_date
                    existing.market_type = "US"
                    existing.currency = "USD"
                    updated += 1
                else:
                    stock = Stock(
                        ts_code=ts_code,
                        symbol=ts_code.split(".")[0] if "." in ts_code else ts_code,
                        name=name,
                        market=row.get("classify"),
                        list_date=list_date,
                        market_type="US",
                        currency="USD",
                    )
                    db.add(stock)
                    inserted += 1

            db.commit()
            logger.info(f"美股列表同步完成: 新增 {inserted}, 更新 {updated}")
            return {"inserted": inserted, "updated": updated, "total": len(df)}
        except Exception as e:
            db.rollback()
            logger.error(f"同步美股列表失败: {e}")
            raise
        finally:
            db.close()

    def sync_us_daily_data(self, start_date: str, end_date: str) -> dict:
        """
        拉取美股日线行情（us_daily）存入 stock_daily 表
        start_date/end_date 格式: YYYYMMDD
        美股无独立 trade_cal，按自然日逐日尝试拉取
        """
        logger.info(f"开始同步美股日线数据: {start_date} ~ {end_date}")

        date_range = pd.date_range(start=start_date, end=end_date, freq="B")
        trade_dates = [d.strftime("%Y%m%d") for d in date_range]

        db = SyncSessionLocal()
        total_records = 0

        try:
            for trade_date in trade_dates:
                time.sleep(0.4)
                df_daily = self.pro.us_daily(trade_date=trade_date)
                if df_daily is None or df_daily.empty:
                    continue

                td = datetime.strptime(trade_date, "%Y%m%d").date()
                records = []
                for _, row in df_daily.iterrows():
                    records.append({
                        "ts_code": row["ts_code"],
                        "trade_date": td,
                        "market_type": "US",
                        "open": row.get("open"),
                        "high": row.get("high"),
                        "low": row.get("low"),
                        "close": row.get("close"),
                        "pre_close": row.get("pre_close"),
                        "pct_chg": row.get("pct_change") or row.get("pct_chg"),
                        "volume": row.get("vol"),
                        "amount": row.get("amount"),
                        "turnover_rate": row.get("turnover_ratio"),
                        "pe": row.get("pe"),
                        "pb": row.get("pb"),
                        "total_mv": row.get("total_mv"),
                    })
                self._upsert_stock_daily(db, records)

                total_records += len(df_daily)
                db.commit()
                logger.info(f"美股已同步 {trade_date}: {len(df_daily)} 条记录")

            logger.info(f"美股日线数据同步完成: 共 {total_records} 条")
            return {"total_records": total_records, "trade_dates": len(trade_dates)}
        except Exception as e:
            db.rollback()
            logger.error(f"同步美股日线数据失败: {e}")
            raise
        finally:
            db.close()

    # ==================== 多市场 Qlib 格式转换 ====================

    def convert_to_qlib_format_multi(self, market: str = "CN") -> dict:
        """将指定市场的数据转为 Qlib bin 格式"""
        settings = get_settings()
        if market == "HK":
            target_dir = Path(os.path.expanduser(settings.QLIB_DATA_DIR_HK))
        elif market == "US":
            target_dir = Path(os.path.expanduser(settings.QLIB_DATA_DIR_US))
        else:
            return self.convert_to_qlib_format()

        logger.info(f"开始转换 {market} Qlib 数据格式 -> {target_dir}")

        staging_parent = target_dir.parent
        staging_parent.mkdir(parents=True, exist_ok=True)
        tmp_dir_obj = tempfile.TemporaryDirectory(prefix=f".{target_dir.name}.", dir=str(staging_parent))
        try:
            qlib_dir = Path(tmp_dir_obj.name)
            features_dir = qlib_dir / "features"
            calendars_dir = qlib_dir / "calendars"
            instruments_dir = qlib_dir / "instruments"
            for d in [features_dir, calendars_dir, instruments_dir]:
                d.mkdir(parents=True, exist_ok=True)

            from app.database import sync_engine

            df_all = pd.read_sql(
                "SELECT ts_code, trade_date, open, high, low, close, volume, amount, "
                "adj_factor, pe, pb, total_mv, turnover_rate, pre_close "
                "FROM stock_daily WHERE market_type = %(market)s ORDER BY ts_code, trade_date",
                sync_engine,
                params={"market": market},
            )
            logger.info(f"{market} 读取完成: {len(df_all)} 条记录")

            if df_all.empty:
                return {"exported_stocks": 0, "error": f"{market} 数据库中无行情数据"}

            df_all["trade_date"] = pd.to_datetime(df_all["trade_date"])
            all_dates = sorted(df_all["trade_date"].unique())
            date_to_idx = {d: i for i, d in enumerate(all_dates)}

            calendar_path = calendars_dir / "day.txt"
            with open(calendar_path, "w") as f:
                for d in all_dates:
                    f.write(pd.Timestamp(d).strftime("%Y-%m-%d") + "\n")
            logger.info(f"{market} 日历写入完成: {len(all_dates)} 个交易日")

            fields = ["open", "high", "low", "close", "volume", "amount"]
            optional_fields = ["adj_factor", "pe", "pb", "total_mv", "turnover_rate"]
            exported_count = 0
            instrument_lines = []

            for ts_code, group in df_all.groupby("ts_code"):
                group = group.sort_values("trade_date").reset_index(drop=True)
                qlib_code = self._ts_code_to_qlib_multi(ts_code, market)
                stock_dir = features_dir / qlib_code
                stock_dir.mkdir(parents=True, exist_ok=True)

                start_date_ts = group["trade_date"].iloc[0]
                end_date_ts = group["trade_date"].iloc[-1]
                start_idx = date_to_idx[start_date_ts]
                end_idx = date_to_idx[end_date_ts] + 1

                group_indexed = group.set_index("trade_date").reindex(
                    all_dates[start_idx:end_idx]
                )

                adj = group_indexed.get("adj_factor")
                if adj is not None:
                    adj_values = adj.values
                    adj_ratio = np.where(
                        np.isnan(adj_values) | (adj_values == 0), 1.0, adj_values
                    ).astype("float32")
                    for col in ("open", "high", "low", "close"):
                        group_indexed[col] = group_indexed[col].values * adj_ratio

                for field in fields:
                    arr = group_indexed[field].astype("float32").values
                    bin_path = stock_dir / f"{field}.day.bin"
                    with open(bin_path, "wb") as f:
                        np.hstack([np.float32(start_idx), arr]).tofile(f)

                for field in optional_fields:
                    if field in group_indexed.columns:
                        arr = group_indexed[field].astype("float32").values
                        if not np.all(np.isnan(arr)):
                            bin_path = stock_dir / f"{field}.day.bin"
                            with open(bin_path, "wb") as f:
                                np.hstack([np.float32(start_idx), arr]).tofile(f)

                instrument_lines.append(
                    f"{qlib_code}\t{pd.Timestamp(start_date_ts).strftime('%Y-%m-%d')}\t{pd.Timestamp(end_date_ts).strftime('%Y-%m-%d')}"
                )
                exported_count += 1
                if exported_count % 500 == 0:
                    logger.info(f"{market} 已处理 {exported_count} 只股票...")

            all_path = instruments_dir / "all.txt"
            with open(all_path, "w") as f:
                f.write("\n".join(instrument_lines) + "\n")

            def _swap():
                self._replace_dir_atomic(qlib_dir, target_dir)

            self._run_with_file_lock(f"quant_stock_qlib_{market.lower()}.lock", _swap)
            tmp_dir_obj = None
            logger.info(f"{market} Qlib 格式转换完成: 导出 {exported_count} 只股票")
            return {"exported_stocks": exported_count, "qlib_dir": str(target_dir)}
        finally:
            if tmp_dir_obj is not None:
                try:
                    tmp_dir_obj.cleanup()
                except Exception:
                    pass

    def _ts_code_to_qlib_multi(self, ts_code: str, market: str) -> str:
        """多市场 ts_code 转 qlib 代码"""
        if market == "HK":
            # 00700.HK -> HK00700
            symbol = ts_code.split(".")[0] if "." in ts_code else ts_code
            return f"HK{symbol}"
        elif market == "US":
            # AAPL -> AAPL (美股直接使用 ts_code 去掉后缀)
            return ts_code.split(".")[0] if "." in ts_code else ts_code
        else:
            return self._ts_code_to_qlib(ts_code)

    def sync_financial_indicators(
        self,
        start_date: str = "20150101",
        end_date: str = None,
        ts_codes: list = None,
    ) -> dict:
        """
        从 Tushare fina_indicator 拉取季度财务指标，存入 financial_indicators 表。
        按股票逐一拉取，注意 Tushare 接口频率限制（约 200次/分）。
        start_date/end_date 格式: YYYYMMDD
        ts_codes: 指定股票列表，None 则同步数据库中全部股票
        """
        if end_date is None:
            end_date = datetime.now().strftime("%Y%m%d")

        db = SyncSessionLocal()
        try:
            if ts_codes is None:
                stocks = db.execute(
                    select(Stock.ts_code).where(Stock.market_type == "CN")
                ).scalars().all()
            else:
                stocks = ts_codes

            fin_fields = "ts_code,ann_date,end_date,roe,roa,grossprofit_margin,netprofit_margin,basic_eps,tr_yoy,netprofit_yoy,debt_to_assets"
            inserted, updated, failed = 0, 0, 0
            total = len(stocks)

            logger.info(f"开始同步财务指标: 共 {total} 只股票, {start_date}~{end_date}")

            for i, ts_code in enumerate(stocks):
                try:
                    df = self.pro.fina_indicator(
                        ts_code=ts_code,
                        start_date=start_date,
                        end_date=end_date,
                        fields=fin_fields,
                    )
                    if df is None or df.empty:
                        continue

                    for _, row in df.iterrows():
                        if pd.isna(row.get("ann_date")) or pd.isna(row.get("end_date")):
                            continue

                        ann_date = datetime.strptime(str(row["ann_date"]), "%Y%m%d").date()
                        end_date_val = datetime.strptime(str(row["end_date"]), "%Y%m%d").date()

                        existing = db.execute(
                            select(FinancialIndicator).where(
                                FinancialIndicator.ts_code == ts_code,
                                FinancialIndicator.ann_date == ann_date,
                            )
                        ).scalar_one_or_none()

                        def _float(v):
                            return float(v) if pd.notna(v) else None

                        if existing:
                            existing.end_date = end_date_val
                            existing.roe = _float(row.get("roe"))
                            existing.roa = _float(row.get("roa"))
                            existing.grossprofit_margin = _float(row.get("grossprofit_margin"))
                            existing.netprofit_margin = _float(row.get("netprofit_margin"))
                            existing.basic_eps = _float(row.get("basic_eps"))
                            existing.tr_yoy = _float(row.get("tr_yoy"))
                            existing.netprofit_yoy = _float(row.get("netprofit_yoy"))
                            existing.debt_to_assets = _float(row.get("debt_to_assets"))
                            updated += 1
                        else:
                            record = FinancialIndicator(
                                ts_code=ts_code,
                                ann_date=ann_date,
                                end_date=end_date_val,
                                roe=_float(row.get("roe")),
                                roa=_float(row.get("roa")),
                                grossprofit_margin=_float(row.get("grossprofit_margin")),
                                netprofit_margin=_float(row.get("netprofit_margin")),
                                basic_eps=_float(row.get("basic_eps")),
                                tr_yoy=_float(row.get("tr_yoy")),
                                netprofit_yoy=_float(row.get("netprofit_yoy")),
                                debt_to_assets=_float(row.get("debt_to_assets")),
                            )
                            db.add(record)
                            inserted += 1

                    db.commit()

                    # Tushare 频率控制（约 200次/分 → 每次 0.35s）
                    time.sleep(0.35)

                    if (i + 1) % 100 == 0:
                        logger.info(f"财务指标进度: {i + 1}/{total}, 新增 {inserted}, 更新 {updated}")

                except Exception as e:
                    db.rollback()
                    logger.warning(f"股票 {ts_code} 财务指标同步失败: {e}")
                    failed += 1
                    time.sleep(1)

            logger.info(f"财务指标同步完成: 新增 {inserted}, 更新 {updated}, 失败 {failed}")
            return {"inserted": inserted, "updated": updated, "failed": failed, "total": total}
        except Exception as e:
            db.rollback()
            logger.error(f"财务指标同步失败: {e}")
            raise
        finally:
            db.close()
