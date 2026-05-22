import json
import logging
import smtplib
from datetime import date
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Optional

import requests
from sqlalchemy import select

from app.config import get_settings
from app.database import SyncSessionLocal
from app.models.signal import SignalConfig, SignalLog
from app.models.model import ModelPrediction
from app.models.stock import Stock
from app.models.trading import TradeOrder

logger = logging.getLogger(__name__)


class SignalEngine:
    """信号推送引擎，支持企业微信、邮件、Server酱等推送渠道"""

    def __init__(self):
        self.settings = get_settings()

    def send_wechat(self, webhook_url: str, content: str) -> bool:
        """企业微信 Webhook 推送"""
        try:
            payload = {
                "msgtype": "markdown",
                "markdown": {
                    "content": content,
                },
            }
            resp = requests.post(webhook_url, json=payload, timeout=10)
            result = resp.json()
            if result.get("errcode") == 0:
                logger.info("企业微信推送成功")
                return True
            else:
                logger.error(f"企业微信推送失败: {result}")
                return False
        except Exception as e:
            logger.error(f"企业微信推送异常: {e}")
            return False

    def send_email(self, to_email: str, subject: str, content: str) -> bool:
        """SMTP 邮件推送"""
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = self.settings.SMTP_USER
            msg["To"] = to_email

            html_part = MIMEText(content, "html", "utf-8")
            msg.attach(html_part)

            if self.settings.SMTP_PORT == 465:
                server = smtplib.SMTP_SSL(self.settings.SMTP_HOST, self.settings.SMTP_PORT)
            else:
                server = smtplib.SMTP(self.settings.SMTP_HOST, self.settings.SMTP_PORT)
                server.starttls()

            server.login(self.settings.SMTP_USER, self.settings.SMTP_PASSWORD)
            server.sendmail(self.settings.SMTP_USER, [to_email], msg.as_string())
            server.quit()
            logger.info(f"邮件推送成功: {to_email}")
            return True
        except Exception as e:
            logger.error(f"邮件推送失败: {e}")
            return False

    def send_serverchan(self, key: str, title: str, content: str) -> bool:
        """Server酱推送"""
        try:
            url = f"https://sctapi.ftqq.com/{key}.send"
            payload = {
                "title": title,
                "desp": content,
            }
            resp = requests.post(url, data=payload, timeout=10)
            result = resp.json()
            if result.get("code") == 0:
                logger.info("Server酱推送成功")
                return True
            else:
                logger.error(f"Server酱推送失败: {result}")
                return False
        except Exception as e:
            logger.error(f"Server酱推送异常: {e}")
            return False

    def format_stock_selection(self, predictions: list[dict]) -> str:
        """格式化选股结果为推送内容"""
        lines = [
            f"## 📈 今日选股信号",
            f"**日期**: {date.today().isoformat()}",
            f"**入选股票数**: {len(predictions)}",
            "",
            "| 排名 | 代码 | 名称 | 评分 |",
            "| --- | --- | --- | --- |",
        ]

        for p in predictions[:20]:
            lines.append(
                f"| {p.get('rank', '-')} | {p.get('ts_code', '')} | "
                f"{p.get('name', '')} | {p.get('score', 0):.4f} |"
            )

        if len(predictions) > 20:
            lines.append(f"\n> 共 {len(predictions)} 只股票入选，仅显示前 20 只")

        return "\n".join(lines)

    def format_rebalance_signal(self, orders: list[dict]) -> str:
        """格式化调仓信号"""
        buy_orders = [o for o in orders if o.get("direction") == "buy"]
        sell_orders = [o for o in orders if o.get("direction") == "sell"]

        lines = [
            f"## 🔄 调仓信号",
            f"**日期**: {date.today().isoformat()}",
            f"**买入**: {len(buy_orders)} 只 | **卖出**: {len(sell_orders)} 只",
            "",
        ]

        if sell_orders:
            lines.append("### 卖出")
            lines.append("| 代码 | 数量 | 价格 |")
            lines.append("| --- | --- | --- |")
            for o in sell_orders:
                lines.append(f"| {o.get('ts_code', '')} | {o.get('volume', 0)} | {o.get('price', 0):.2f} |")
            lines.append("")

        if buy_orders:
            lines.append("### 买入")
            lines.append("| 代码 | 数量 | 价格 |")
            lines.append("| --- | --- | --- |")
            for o in buy_orders:
                lines.append(f"| {o.get('ts_code', '')} | {o.get('volume', 0)} | {o.get('price', 0):.2f} |")

        return "\n".join(lines)

    def push_daily_signal(self, config_id: int) -> dict:
        """执行每日推送"""
        db = SyncSessionLocal()
        try:
            config = db.execute(
                select(SignalConfig).where(SignalConfig.id == config_id)
            ).scalar_one_or_none()

            if not config:
                raise ValueError(f"推送配置 {config_id} 不存在")

            if not config.enabled:
                return {"status": "disabled", "config_id": config_id}

            params = config.params or {}
            model_id = params.get("model_id")
            topk = params.get("topk", 10)

            from sqlalchemy import func as sqlfunc
            latest_date = db.execute(
                select(sqlfunc.max(ModelPrediction.trade_date)).where(
                    ModelPrediction.model_id == model_id
                )
            ).scalar()

            if not latest_date:
                self._log_signal(db, config.id, "daily", config.channel, "", "failed", "无预测数据")
                return {"status": "no_data"}

            predictions = db.execute(
                select(ModelPrediction).where(
                    ModelPrediction.model_id == model_id,
                    ModelPrediction.trade_date == latest_date,
                ).order_by(ModelPrediction.rank)
            ).scalars().all()

            pred_list = []
            for p in predictions[:topk]:
                stock = db.execute(
                    select(Stock).where(Stock.ts_code == p.ts_code)
                ).scalar_one_or_none()
                pred_list.append({
                    "rank": p.rank,
                    "ts_code": p.ts_code,
                    "name": stock.name if stock else "",
                    "score": p.score,
                })

            content = self.format_stock_selection(pred_list)

            success = False
            if config.channel == "wechat":
                success = self.send_wechat(config.webhook_url, content)
            elif config.channel == "email":
                success = self.send_email(
                    config.email or self.settings.NOTIFY_EMAIL,
                    f"量化选股信号 - {latest_date.isoformat()}",
                    content,
                )
            elif config.channel == "serverchan":
                key = params.get("key") or self.settings.SERVERCHAN_KEY
                success = self.send_serverchan(key, f"选股信号 {latest_date}", content)

            status = "success" if success else "failed"
            self._log_signal(db, config.id, "daily", config.channel, content, status)

            db.commit()
            return {"status": status, "config_id": config_id, "stocks_count": len(pred_list)}

        except Exception as e:
            logger.error(f"每日推送失败: config_id={config_id}, error={e}")
            self._log_signal(db, config_id, "daily", "unknown", "", "failed", str(e))
            db.commit()
            return {"status": "error", "error": str(e)}
        finally:
            db.close()

    def _log_signal(self, db, config_id: int, signal_type: str, channel: str,
                    content: str, status: str, error_message: Optional[str] = None):
        """记录推送日志"""
        log = SignalLog(
            config_id=config_id,
            signal_type=signal_type,
            channel=channel,
            content=content[:2000] if content else "",
            status=status,
            error_message=error_message,
        )
        db.add(log)
