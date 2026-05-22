"""
每日增量更新脚本
可配合 crontab 在交易日收盘后自动执行

crontab 示例 (每个交易日 16:30 执行):
  30 16 * * 1-5 cd /path/to/project && python scripts/daily_update.py

使用方法:
  python scripts/daily_update.py [--date 20260502]
"""

import argparse
import sys
import os
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from app.config import get_settings
from app.core.data_sync import TushareDataSync


def main():
    parser = argparse.ArgumentParser(description='每日增量更新')
    parser.add_argument('--date', type=str, help='指定日期 YYYYMMDD，默认今天')
    parser.add_argument('--token', type=str, help='Tushare Pro Token')
    args = parser.parse_args()

    settings = get_settings()
    token = args.token or settings.TUSHARE_TOKEN
    if not token:
        print('错误: 请提供 Tushare Pro Token')
        sys.exit(1)

    trade_date = args.date or datetime.now().strftime('%Y%m%d')
    syncer = TushareDataSync(token)

    print(f'每日增量更新: {trade_date}')

    print('[1/4] 更新股票列表...')
    syncer.sync_stock_list()

    print(f'[2/4] 拉取日线数据 ({trade_date})...')
    syncer.sync_daily_data(trade_date, trade_date)

    print('[3/4] 更新 Qlib 数据...')
    syncer.convert_to_qlib_format()

    print('[4/4] 完成!')


if __name__ == '__main__':
    main()
