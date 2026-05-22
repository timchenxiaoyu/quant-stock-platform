"""
全量数据初始化脚本
从 Tushare Pro 拉取全部 A 股历史数据并转换为 Qlib 格式

使用方法:
  python scripts/init_data.py --token YOUR_TUSHARE_TOKEN --start 20100101 --end 20260502
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from app.config import get_settings
from app.core.data_sync import TushareDataSync


def main():
    parser = argparse.ArgumentParser(description='初始化 A 股数据')
    parser.add_argument('--token', type=str, help='Tushare Pro Token')
    parser.add_argument('--start', type=str, default='20100101', help='起始日期 YYYYMMDD')
    parser.add_argument('--end', type=str, default='20260502', help='结束日期 YYYYMMDD')
    parser.add_argument('--skip-qlib', action='store_true', help='跳过 Qlib 格式转换')
    args = parser.parse_args()

    settings = get_settings()
    token = args.token or settings.TUSHARE_TOKEN
    if not token:
        print('错误: 请提供 Tushare Pro Token (--token 或 .env 中配置)')
        sys.exit(1)

    syncer = TushareDataSync(token)

    print('=' * 60)
    print('A 股数据全量初始化')
    print('=' * 60)

    print('\n[1/4] 同步股票列表...')
    syncer.sync_stock_list()

    print('\n[2/4] 同步行业分类...')
    syncer.sync_industry()

    print(f'\n[3/4] 同步日线数据 ({args.start} ~ {args.end})...')
    syncer.sync_daily_data(args.start, args.end)

    if not args.skip_qlib:
        print('\n[4/4] 转换为 Qlib 格式...')
        syncer.convert_to_qlib_format()
    else:
        print('\n[4/4] 跳过 Qlib 格式转换')

    print('\n' + '=' * 60)
    print('数据初始化完成!')
    print('=' * 60)


if __name__ == '__main__':
    main()
