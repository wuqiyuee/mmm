"""图2_收益动态的运行入口，先明确选择固定效应口径。

单面板默认加入日期固定效应。--batch 批量运行默认选择两种固定效应。
批量可用 --returns、--cues 指定中文简称，用 --check-windows 1 10 只核查指定窗口。
提示口径与筛样规格保留在文件名中，季度版逐窗口进度保存在“回归数据”中。
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", action="store_true", help="按收益口径批量估计多种提示。")
    parser.add_argument(
        "--spec",
        choices=("公司季度固定效应", "加入日期固定效应"),
        help="本次固定效应口径。",
    )
    args, remaining = parser.parse_known_args()
    if args.batch:
        entry = Path(__file__).resolve().with_name("批量回归.py")
        if args.spec:
            remaining = ["--spec", args.spec, *remaining]
    else:
        entry = Path(__file__).resolve().with_name((args.spec or "加入日期固定效应") + ".py")
    subprocess.run([sys.executable, str(entry), *remaining], check=True)


if __name__ == "__main__":
    main()
