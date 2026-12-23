"""读取万得中报和年报股票汇总表，输出股票×报告期的公募基金持股比例。

持股比例直接取原表的「持股占流通股比(%)」，例如 5.2 表示 5.2%。
报告期末日表示持仓时点，可用日期用于后续季度匹配。
源表没有记录的股票不在这一阶段补行或补零。
"""

from datetime import date, timedelta
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUT_DIR = ROOT / "input/wind/全部持股（汇总）"
OUTPUT_PATH = (
    ROOT / "中间结果/02_变量构造结果/公募基金持股/万得公募基金持股_报告期.csv"
)

REPORT_FILENAME = re.compile(r"全部持股[（(]汇总[)）]([0-9]{4})(中报|年报)\.xlsx")
# 沪深 A 股代码，覆盖主板、科创板和创业板。
A_SHARE_CODE = r"(?:6[08][0-9]{4}\.SH|(?:00|30)[0-9]{4}\.SZ)"
RATIO_COLUMN = "持股占流通股比(%)"

# 已核实的万得整期汇总历史可用日期，键为对应报告期末日。
WIND_AVAILABLE_DATES: dict[date, date] = {}


def get_available_date(report_date: date) -> tuple[date, str]:
    """有万得历史可用日期时优先使用，否则取披露截止日次日作为代理，防止前视偏差"""
    if report_date in WIND_AVAILABLE_DATES:
        available_date = WIND_AVAILABLE_DATES[report_date]
        if available_date <= report_date:
            raise ValueError(f"万得可用日期须晚于报告期末日：{report_date}")
        return available_date, "万得历史可用日期"

    if report_date == date(2019, 12, 31):
        # 疫情期间受影响机构可申请延期 1—2 个月，整期汇总按最长两个月估算。
        return date(2020, 6, 1), "疫情延期代理"

    if report_date < date(2019, 9, 1):
        # 证监会第19号令：中报60日内，年报90日内。
        disclosure_days = 60 if report_date.month == 6 else 90
        return report_date + timedelta(days=disclosure_days + 1), "第19号令期限代理"

    # 证监会第158号令：中报两个月内，年报三个月内。
    if report_date.month == 6:
        return date(report_date.year, 9, 1), "第158号令期限代理"
    return date(report_date.year + 1, 4, 1), "第158号令期限代理"


def main() -> None:
    workbooks = sorted(path for path in INPUT_DIR.glob("*.xlsx") if not path.name.startswith("~$"))
    if not workbooks:
        raise FileNotFoundError(f"未找到万得持股工作簿：{INPUT_DIR}")

    report_dates = set()
    report_frames = []
    for workbook in workbooks:
        filename_match = REPORT_FILENAME.fullmatch(workbook.name)
        if filename_match is None:
            raise ValueError(f"无法从工作簿文件名识别报告期：{workbook.name}")

        year_text, report_type = filename_match.groups()
        year = int(year_text)
        report_date = date(year, 6, 30) if report_type == "中报" else date(year, 12, 31)
        if report_date in report_dates:
            raise ValueError(f"同一报告期存在多个工作簿：{report_date}")
        report_dates.add(report_date)
        available_date, date_source = get_available_date(report_date)

        # 第一张表以股票为单位汇总，第2行是字段名。
        stock_summary = pd.read_excel(
            workbook,
            sheet_name="sheet1",
            header=1,
            usecols=["代码", RATIO_COLUMN],
            dtype={"代码": "string"},
            engine="openpyxl",
        )
        wind_codes = stock_summary["代码"].str.strip().str.upper()
        stock_rows = wind_codes.str.fullmatch(A_SHARE_CODE, na=False)
        if not stock_rows.any():
            raise ValueError(f"工作簿没有沪深 A 股记录：{workbook.name}")

        stock_codes = wind_codes.loc[stock_rows].str.slice(0, 6)
        raw_ratio = stock_summary.loc[stock_rows, RATIO_COLUMN]
        holding_ratio = pd.to_numeric(raw_ratio, errors="coerce")
        invalid_number = raw_ratio.notna() & holding_ratio.isna()
        if invalid_number.any():
            examples = stock_codes.loc[invalid_number].head().tolist()
            raise ValueError(f"{workbook.name} 存在无法转换为数值的持股比例，股票示例：{examples}")

        # ior_out_of_range 标记超出 0—100% 的观测，原值保留供核对。
        out_of_range = holding_ratio.notna() & ~holding_ratio.between(0, 100)
        report_frames.append(pd.DataFrame({
            "Stkcd": stock_codes,
            "report_date": report_date,
            "available_date": available_date,
            "available_date_source": date_source,
            "ior_float_pct": holding_ratio,
            "ior_out_of_range": out_of_range.astype("int8"),
        }))

    holdings = pd.concat(report_frames, ignore_index=True)
    key_columns = ["Stkcd", "report_date"]
    duplicate_rows = holdings.duplicated(key_columns, keep=False)
    if duplicate_rows.any():
        examples = holdings.loc[duplicate_rows, key_columns].head().to_string(index=False)
        raise ValueError(f"股票代码与报告期末日不唯一：\n{examples}")

    holdings = holdings.sort_values(["report_date", "Stkcd"])
    missing_count = int(holdings["ior_float_pct"].isna().sum())
    abnormal = holdings.loc[holdings["ior_out_of_range"].eq(1), key_columns + ["ior_float_pct"]]
    print(f"报告期 {min(report_dates)} 至 {max(report_dates)}，共 {len(report_dates)} 期")
    print(f"沪深 A 股记录 {len(holdings):,} 条，持股比例缺失 {missing_count:,} 条")
    print(f"持股比例超出 0—100% 的记录 {len(abnormal):,} 条")
    if not abnormal.empty:
        print(abnormal.to_string(index=False))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    work_dir = ROOT / "work"
    work_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="wind_fund_holdings_", dir=work_dir) as temp_dir:
        temp_path = Path(temp_dir) / OUTPUT_PATH.name
        holdings.to_csv(temp_path, index=False, encoding="utf-8-sig")
        temp_path.replace(OUTPUT_PATH)
    print(f"已保存：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
