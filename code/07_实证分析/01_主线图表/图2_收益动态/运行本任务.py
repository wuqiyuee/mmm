"""图2_收益动态的运行入口，先明确选择固定效应口径。

默认加入日期固定效应。按固定效应和收益口径建目录，下设“回归数据”和“图片”。
提示口径与筛样规格保留在文件名中，季度版逐窗口进度保存在“回归数据”中。
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec",
        choices=("公司季度固定效应", "加入日期固定效应"),
        default="加入日期固定效应",
        help="本次固定效应口径。",
    )
    args, remaining = parser.parse_known_args()
    entry = Path(__file__).resolve().with_name(args.spec + ".py")
    subprocess.run([sys.executable, str(entry), *remaining], check=True)


if __name__ == "__main__":
    main()
