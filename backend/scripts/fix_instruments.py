"""
修复 Qlib instruments 文件：重新生成 csi300/csi500/csi1000 的成分股列表。

用法：在 backend 目录下执行
    python scripts/fix_instruments.py
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
from app.config import get_settings
from app.core.data_sync import TushareDataSync

settings = get_settings()
qlib_dir = Path(os.path.expanduser(settings.QLIB_DATA_DIR))
instruments_dir = qlib_dir / "instruments"

all_txt = instruments_dir / "all.txt"
if not all_txt.exists():
    print(f"[ERROR] {all_txt} 不存在，请先完成数据同步")
    sys.exit(1)

legacy_csi100 = instruments_dir / "csi100.txt"
if legacy_csi100.exists():
    legacy_csi100.unlink()
    print("已删除过时的 csi100.txt（不再维护中证100 instruments）")

instrument_lines = all_txt.read_text().strip().split("\n")
print(f"读取 all.txt: {len(instrument_lines)} 只股票")

syncer = TushareDataSync()
syncer._generate_market_instruments(instruments_dir, instrument_lines)

print("\n--- 验证结果 ---")
for name in ["all", "csi300", "csi500", "csi1000"]:
    p = instruments_dir / f"{name}.txt"
    if p.exists():
        lines = p.read_text().strip().split("\n")
        print(f"  {name}.txt: {len(lines)} 只股票")
    else:
        print(f"  {name}.txt: 不存在")
