import logging
from datetime import date, datetime
from typing import Optional

import pandas as pd
from sqlalchemy import select, func, and_

from app.config import get_settings
from app.database import SyncSessionLocal
from app.models.trading import TradingAccount, Position, TradeOrder, NetValueRecord
from app.models.model import ModelPrediction, ModelVersion
from app.models.stock import Stock, StockDaily

logger = logging.getLogger(__name__)


class TradingEngine:
    """模拟交易引擎，基于模型信号执行模拟调仓"""

    def __init__(self):
        self.settings = get_settings()
        self.commission_rate = 0.0003
        self.stamp_duty = 0.001
        self.min_commission = 5.0

    def rebalance(self, account_id: int) -> dict:
        """
        根据模型最新预测信号执行调仓
        获取当前持仓和目标持仓（TopK），生成买卖订单，模拟撮合
        """
        db = SyncSessionLocal()
        try:
            account = db.execute(
                select(TradingAccount).where(TradingAccount.id == account_id)
            ).scalar_one_or_none()

            if not account:
                raise ValueError(f"交易账户 {account_id} 不存在")

            if not account.is_active:
                raise ValueError(f"交易账户 {account_id} 已停用")

            latest_pred_date = db.execute(
                select(func.max(ModelPrediction.trade_date)).where(
                    ModelPrediction.model_id == account.model_id
                )
            ).scalar()

            if not latest_pred_date:
                raise ValueError("无预测数据")

            predictions = db.execute(
                select(ModelPrediction).where(
                    ModelPrediction.model_id == account.model_id,
                    ModelPrediction.trade_date == latest_pred_date,
                ).order_by(ModelPrediction.rank)
            ).scalars().all()

            target_codes = [p.ts_code for p in predictions[:account.topk]]

            current_positions = db.execute(
                select(Position).where(
                    Position.account_id == account_id,
                    Position.volume > 0,
                )
            ).scalars().all()
            current_codes = {p.ts_code for p in current_positions}

            sell_codes = current_codes - set(target_codes)
            buy_codes = set(target_codes) - current_codes

            latest_trade_date = db.execute(
                select(func.max(StockDaily.trade_date))
            ).scalar()

            price_map = {}
            if latest_trade_date:
                prices = db.execute(
                    select(StockDaily.ts_code, StockDaily.close, StockDaily.high, StockDaily.low).where(
                        StockDaily.trade_date == latest_trade_date
                    )
                ).all()
                price_map = {p[0]: {"close": p[1], "high": p[2], "low": p[3]} for p in prices}

            orders = []
            trade_date = latest_pred_date

            for ts_code in sell_codes:
                pos = next((p for p in current_positions if p.ts_code == ts_code), None)
                if not pos:
                    continue

                price_info = price_map.get(ts_code)
                if not price_info or not price_info["close"]:
                    continue

                sell_price = price_info["close"]

                if self._is_limit_down(price_info):
                    logger.info(f"跌停无法卖出: {ts_code}")
                    continue

                amount = sell_price * pos.volume
                commission = max(amount * self.commission_rate, self.min_commission)
                commission += amount * self.stamp_duty

                order = TradeOrder(
                    account_id=account_id,
                    ts_code=ts_code,
                    trade_date=trade_date,
                    direction="sell",
                    price=sell_price,
                    volume=pos.volume,
                    amount=amount,
                    commission=commission,
                    status="filled",
                    reason="调仓卖出",
                )
                db.add(order)
                orders.append({"ts_code": ts_code, "direction": "sell", "volume": pos.volume, "price": sell_price})

                account.current_cash += amount - commission
                pos.volume = 0
                pos.market_value = 0

            if buy_codes:
                available_cash = account.current_cash * 0.98
                per_stock_cash = available_cash / len(buy_codes)
                max_per_stock = account.total_assets * account.max_stock_weight

                per_stock_cash = min(per_stock_cash, max_per_stock)

                for ts_code in buy_codes:
                    price_info = price_map.get(ts_code)
                    if not price_info or not price_info["close"]:
                        continue

                    buy_price = price_info["close"]

                    if self._is_limit_up(price_info):
                        logger.info(f"涨停无法买入: {ts_code}")
                        continue

                    volume = int(per_stock_cash / buy_price / 100) * 100
                    if volume <= 0:
                        continue

                    amount = buy_price * volume
                    commission = max(amount * self.commission_rate, self.min_commission)

                    if amount + commission > account.current_cash:
                        continue

                    order = TradeOrder(
                        account_id=account_id,
                        ts_code=ts_code,
                        trade_date=trade_date,
                        direction="buy",
                        price=buy_price,
                        volume=volume,
                        amount=amount,
                        commission=commission,
                        status="filled",
                        reason="调仓买入",
                    )
                    db.add(order)
                    orders.append({"ts_code": ts_code, "direction": "buy", "volume": volume, "price": buy_price})

                    account.current_cash -= (amount + commission)

                    existing_pos = db.execute(
                        select(Position).where(
                            Position.account_id == account_id,
                            Position.ts_code == ts_code,
                        )
                    ).scalar_one_or_none()

                    stock = db.execute(
                        select(Stock).where(Stock.ts_code == ts_code)
                    ).scalar_one_or_none()
                    stock_name = stock.name if stock else ""

                    if existing_pos:
                        total_cost = existing_pos.cost_price * existing_pos.volume + buy_price * volume
                        existing_pos.volume += volume
                        existing_pos.cost_price = total_cost / existing_pos.volume
                        existing_pos.current_price = buy_price
                        existing_pos.market_value = buy_price * existing_pos.volume
                    else:
                        new_pos = Position(
                            account_id=account_id,
                            ts_code=ts_code,
                            stock_name=stock_name,
                            volume=volume,
                            cost_price=buy_price,
                            current_price=buy_price,
                            market_value=buy_price * volume,
                            pnl=0,
                            pnl_pct=0,
                        )
                        db.add(new_pos)

            self._update_account_summary(db, account)
            db.commit()

            logger.info(f"调仓完成: account_id={account_id}, orders={len(orders)}")
            return {
                "account_id": account_id,
                "trade_date": trade_date.isoformat(),
                "orders": orders,
                "sell_count": len(sell_codes),
                "buy_count": len(buy_codes),
            }

        except Exception as e:
            db.rollback()
            logger.error(f"调仓失败: account_id={account_id}, error={e}")
            raise
        finally:
            db.close()

    def update_positions(self, account_id: int) -> dict:
        """更新持仓价格和盈亏"""
        db = SyncSessionLocal()
        try:
            positions = db.execute(
                select(Position).where(
                    Position.account_id == account_id,
                    Position.volume > 0,
                )
            ).scalars().all()

            if not positions:
                return {"updated": 0}

            latest_trade_date = db.execute(
                select(func.max(StockDaily.trade_date))
            ).scalar()

            if not latest_trade_date:
                return {"updated": 0}

            ts_codes = [p.ts_code for p in positions]
            prices = db.execute(
                select(StockDaily.ts_code, StockDaily.close).where(
                    StockDaily.trade_date == latest_trade_date,
                    StockDaily.ts_code.in_(ts_codes),
                )
            ).all()
            price_map = {p[0]: p[1] for p in prices}

            updated = 0
            for pos in positions:
                current_price = price_map.get(pos.ts_code)
                if current_price:
                    pos.current_price = current_price
                    pos.market_value = current_price * pos.volume
                    pos.pnl = (current_price - pos.cost_price) * pos.volume
                    pos.pnl_pct = (
                        (current_price - pos.cost_price) / pos.cost_price * 100
                        if pos.cost_price > 0 else 0
                    )
                    updated += 1

            account = db.execute(
                select(TradingAccount).where(TradingAccount.id == account_id)
            ).scalar_one_or_none()

            if account:
                self._update_account_summary(db, account)

            db.commit()
            return {"updated": updated}
        finally:
            db.close()

    def calculate_nav(self, account_id: int) -> dict:
        """计算并记录每日净值"""
        db = SyncSessionLocal()
        try:
            account = db.execute(
                select(TradingAccount).where(TradingAccount.id == account_id)
            ).scalar_one_or_none()

            if not account:
                raise ValueError(f"交易账户 {account_id} 不存在")

            positions = db.execute(
                select(Position).where(
                    Position.account_id == account_id,
                    Position.volume > 0,
                )
            ).scalars().all()

            total_market_value = sum(p.market_value or 0 for p in positions)
            total_assets = account.current_cash + total_market_value
            net_value = total_assets / account.initial_cash

            latest_trade_date = db.execute(
                select(func.max(StockDaily.trade_date))
            ).scalar()

            if not latest_trade_date:
                latest_trade_date = date.today()

            prev_record = db.execute(
                select(NetValueRecord).where(
                    NetValueRecord.account_id == account_id,
                ).order_by(NetValueRecord.trade_date.desc())
            ).scalars().first()

            daily_return = 0.0
            if prev_record and prev_record.net_value > 0:
                daily_return = (net_value - prev_record.net_value) / prev_record.net_value

            record = NetValueRecord(
                account_id=account_id,
                trade_date=latest_trade_date,
                net_value=net_value,
                total_assets=total_assets,
                daily_return=daily_return,
            )
            db.add(record)

            account.total_assets = total_assets
            account.total_pnl = total_assets - account.initial_cash
            account.total_pnl_pct = (total_assets - account.initial_cash) / account.initial_cash * 100

            db.commit()
            return {
                "account_id": account_id,
                "trade_date": latest_trade_date.isoformat(),
                "net_value": net_value,
                "total_assets": total_assets,
                "daily_return": daily_return,
            }
        finally:
            db.close()

    def _is_limit_up(self, price_info: dict) -> bool:
        """判断是否涨停"""
        close = price_info.get("close", 0)
        high = price_info.get("high", 0)
        if close and high and close == high:
            return True
        return False

    def _is_limit_down(self, price_info: dict) -> bool:
        """判断是否跌停"""
        close = price_info.get("close", 0)
        low = price_info.get("low", 0)
        if close and low and close == low:
            return True
        return False

    def _update_account_summary(self, db, account: TradingAccount):
        """更新账户汇总信息"""
        positions = db.execute(
            select(Position).where(
                Position.account_id == account.id,
                Position.volume > 0,
            )
        ).scalars().all()

        total_market_value = sum(p.market_value or 0 for p in positions)
        account.total_assets = account.current_cash + total_market_value
        account.total_pnl = account.total_assets - account.initial_cash
        account.total_pnl_pct = (
            (account.total_assets - account.initial_cash) / account.initial_cash * 100
            if account.initial_cash > 0 else 0
        )

        if account.total_assets > 0:
            for pos in positions:
                pos.weight = (pos.market_value or 0) / account.total_assets * 100
