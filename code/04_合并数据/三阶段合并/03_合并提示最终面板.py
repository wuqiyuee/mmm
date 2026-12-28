"""第三阶段：构造共享底表、缩尾收益和提示事件，按需写独立回归面板。

本次任务为所选提示口径（含行业排名）×收益口径×筛样规格的全部组合。
各提示口径均可搭配标签或因子收益。运行前须备齐第二阶段事件表及摘要。
每个组合保存三表组合摘要，符合顶部保留条件的组合另存独立面板。
所有口径均带公募持股，持股缺失不参与基准筛样。

CSMAR（国泰安数据库）的Annodt（公告日期）只在非交易日映射至下一交易日。
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import inspect
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

COMMON_DIR = Path(__file__).resolve().parents[2] / "07_实证分析" / "90_公共模块"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from 读取回归面板 import (
    CUE_COLUMN, DAY_KEYS, file_stamp, iter_panel_batches, key_bytes, read_panel_info,
)


START_YEAR = 2005
END_YEAR = 2025

# 一、本次运行。每类可填多项，单项保留末尾逗号。两类提示合并后与收益、筛样规格逐一组合。
CUE_DEFINITIONS = ("size90", "size95", "hs300")  # 市值90分位、95分位、沪深300
INDUSTRY_TOP_NS = ()  # 每行业入选名额，例如 (4, 5, 6)。仅跑行业时将上一行设为 ()
RETURN_DEFINITIONS = ("official_labels",)
SAMPLE_SPECS = (5,)  # 规格5检查公司季度单例，规格6另检查日期单例

# 二、独立面板保留清单。仅对本次运行中符合条件的组合生效。
KEEP_CUE_DEFINITIONS = ("size90", "size95", "hs300")  # 长期保留的非行业提示口径
KEEP_INDUSTRY_TOP_NS = (4, 5, 6)  # 长期保留的行业排名口径
KEEP_RETURN_DEFINITIONS = ("official_labels",)  # 官方标签收益
KEEP_SAMPLE_SPECS = (5,)  # 长期保留的合并筛样规格

# 三、分批读写和目录设置。
CHUNK_SIZE = 250_000
STAGE_ROOT_NAME = "三阶段合并_提示公司原始市值"
EVENT_ROOT_NAME = "提示事件"

FINAL_ROOT_NAME = "4_最终回归面板"

# 万得使用现股票代码回溯记录历史持仓。
# 以下五组对应关系已结合国泰安公司资料及实际持仓数据核对。
# 仅用于匹配同一报告期的公募持股比例，保留被提示公司原始代码。
FUND_CODE_MAP = {
    "000022": "001872",  # 深赤湾A → 招商港口
    "000043": "001914",  # 中航善达 → 招商积余
    "300114": "302132",  # 中航电测 → 中航成飞
    "600849": "601607",  # 上药转换 → 上海医药
    "601313": "601360",  # 江南嘉捷 → 三六零
}

# 特殊情况：历史600018（上港集箱）在万得中以T00018.SH收录，
# 涉及2004年年报至2006年中报共4期持仓。
# 当前基础样本中的600018始于2007-10-26，均对应新上港集团。
# 若未来扩大历史样本范围，须根据报告期及上市主体单独匹配。


# 依次为输出口径名称、上游文件名或前缀、因子模型、因子收益指标。
# 标签收益没有因子模型和因子收益指标。
RETURN_SETTINGS = {
    "self_built_labels": (
        "自算标签收益",
        "DGTW特征调整收益率.csv",
        None,
        None,
    ),
    "official_labels": (
        "官方标签收益",
        "官方标签_特征调整收益率.csv",
        None,
        None,
    ),
    "official_ff3": ("国泰安三因子收益", "国泰安官方", "ff3", "bhar"),
    "official_ff5": ("国泰安五因子收益", "国泰安官方", "ff5", "bhar"),
    "self_ff3": ("自算三因子收益", "基础样本", "ff3", "bhar"),
    "self_ff5": ("自算五因子收益", "基础样本", "ff5", "bhar"),
    "official_ff3_car": ("国泰安三因子CAR", "国泰安官方", "ff3", "car"),
    "official_ff5_car": ("国泰安五因子CAR", "国泰安官方", "ff5", "car"),
    "self_ff3_car": ("自算三因子CAR", "基础样本", "ff3", "car"),
    "self_ff5_car": ("自算五因子CAR", "基础样本", "ff5", "car"),
}
RECALL_DATE_KEYS = ["StkcdRecall", "Trddt"]
BASELINE_HORIZONS = (1, 10)  # 两日和十一日窗口共同决定基准样本。


def parse_args():
    """命令行按维度覆盖顶部参数，单项和多项使用相同的入口。"""
    parser = argparse.ArgumentParser(
        description="按选定的被解释变量口径、筛样规格和提示口径生成最终面板。"
    )

    parser.add_argument(
        "--return-definition",
        choices=tuple(RETURN_SETTINGS),
        nargs="+",
        help=(
            "被解释变量口径。self_built_labels 和 official_labels 为自算和官方标签收益；"
            "official_ff3、official_ff5、self_ff3、self_ff5 为国泰安及自算的三因子、五因子"
            "买入持有异常收益，加 _car 后缀时使用累计异常收益。"
        ),
    )

    parser.add_argument(
        "--sample-spec",
        type=int,
        choices=(5, 6),
        nargs="+",
        help="合并阶段的回归样本筛选规格。",
    )

    parser.add_argument(
        "--cue-definition", nargs="+", choices=("size90", "size95", "hs300"),
        help="指定一个或多个非行业提示口径，可与行业名额同时使用。",
    )
    parser.add_argument(
        "--industry-top-n", type=int, nargs="+",
        help="指定一个或多个行业排名名额，例如 4 5 6。单独指定时仅处理行业口径。",
    )

    parser.add_argument(
        "--include-fund-ownership",
        action="store_true",
        help="兼容旧命令，公共底表已统一合入公募基金持股。",
    )

    return parser.parse_args()


def find_root() -> Path:
    for folder in Path(__file__).resolve().parents:
        if (folder / "AGENTS.md").is_file() and (folder / "中间结果").is_dir():
            return folder
    raise FileNotFoundError("找不到包含AGENTS.md和中间结果的项目根目录。")


def build_stage_paths(root: Path) -> dict:
    """列出各收益口径共用的正式输入。"""
    paths = {
        "TRD_Dalyr_DGTW_path": root / "中间结果/01_清洗后样本/DGTW构建用个股日度面板.csv",
        "eligibility_path": root / "中间结果/01_清洗后样本/基础清洗后个股日度样本索引_td.csv",
        "calendar_path": root / "中间结果/01_清洗后样本/市场交易日历_td.csv",
        "IAR_Rept_path": root / "input/CSMAR/年、中、季报基本情况文件1990-12-31至2026-06-30/IAR_Rept.csv",
        "performance_forecast_controls_path": root / "中间结果/02_变量构造结果/5公司公告事件/业绩预告快报控制变量_公告日期口径.csv",
        "other_event_controls_path": root / "中间结果/02_变量构造结果/5公司公告事件/专题研究事件控制变量_公告日期口径.csv",
        "AES_AEV_controls_path": root / "中间结果/02_变量构造结果/3分段新闻_AES_AEV/DATAGO_分段新闻_真实交易日控制变量.csv",
    }

    # 公募持股报告期表：股票代码、报告期、代理可用日和原始比例。
    paths["fund_holdings_path"] = root / (
        "中间结果/02_变量构造结果/公募基金持股/"
        "万得公募基金持股_报告期.csv"
    )

    # 公司文件：用于核对历史证券身份及报告期末上市资格。
    paths["company_info_path"] = root / (
        "input/CSMAR/"
        "公司文件(1990-12-10至2026-08-21)/TRD_Co.csv"
    )

    return paths


def build_return_paths(root: Path, return_definition: str) -> dict:
    """只定位当前收益所需的上游文件。"""
    _, filename, model, measure = RETURN_SETTINGS[return_definition]
    folder = root / "中间结果/02_变量构造结果"
    if model is None:
        return {"adjusted_return_path": folder / "1DGTW特征调整收益率" / filename}

    factor_dir = folder / "因子调整收益率"
    prefix = f"{filename}三因子和五因子调整收益"
    suffix = "CAR_50窗" if measure == "car" else "50窗"
    return {
        "adjusted_return_path": factor_dir / f"{prefix}_两日和十一日.csv",
        "factor_full_return_path": factor_dir / f"{prefix}_{suffix}.csv.gz",
    }


def stage_root(root: Path) -> Path:
    return root / "中间结果/04_合并数据" / STAGE_ROOT_NAME


def save_summary(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def normalize_stock_code(x: object) -> str:
    """标准化股票代码，填充为6位数，并转换为字符串"""
    if pd.isna(x):
        return ''
    s = str(x).strip()
    if s == '':
        return ''
    return f"{int(float(s)):06d}"


def load_pattern_daily_panel(daily_panel_path):
    """从上游宽表仅读取公司日键、填充状态、年份和前三日市值。"""
    daily = pd.read_csv(
        daily_panel_path,
        usecols=["Stkcd", "td", "Trddt", "Filling", "year", "mktcap_tm3"],
        dtype={
            "Stkcd": "string", "td": "int32", "Filling": "float32",
            "year": "float32", "mktcap_tm3": "float32",
        },
        parse_dates=["Trddt"],
    )
    daily["Stkcd"] = daily["Stkcd"].apply(normalize_stock_code)
    return daily.rename(columns={"Stkcd": "StkcdRecall"})


def add_own_earnings_announcement_flag(
    daily_panel,
    report_path,
    event_date_mode,
    calendar_path=None,
    window=0,
):
    """将自身公告日期映射到交易日，并合并 ownEA 标记。"""

    if event_date_mode not in {
        "next_if_nontrading",
        "strict_next_trading",
    }:
        raise ValueError(
            "自身公告事件日口径设置无效："
            f"{event_date_mode!r}"
        )

    report = pd.read_csv(
        report_path,
        usecols=["Stkcd", "Accper", "Annodt"],
        parse_dates=["Accper", "Annodt"],
    )

    report["Stkcd"] = (
        report["Stkcd"]
        .apply(normalize_stock_code)
    )

    report = report.rename(
        columns={"Stkcd": "StkcdRecall"}
    )

    calendar_source = (
        pd.read_csv(calendar_path, usecols=["Trddt", "td"], parse_dates=["Trddt"])
        if calendar_path is not None else daily_panel[["Trddt", "td"]]
    )
    calendar = (
        calendar_source
        .drop_duplicates()
        .sort_values("Trddt")
    )
    if calendar_path is not None and (calendar.empty or calendar[["Trddt", "td"]].isna().any().any()
            or calendar.duplicated("Trddt").any() or calendar.duplicated("td").any()
            or not np.all(np.diff(calendar["td"].to_numpy()) == 1)):
        raise ValueError("公告映射需要日期、序号唯一且连续的正式市场日历。")

    announcement_dates = (
        report[["Annodt"]]
        .dropna()
        .loc[lambda dates: dates["Annodt"] >= calendar["Trddt"].min()]
        .drop_duplicates()
        .sort_values("Annodt")
    )

    announcement_dates = pd.merge_asof(
        announcement_dates,
        calendar,
        left_on="Annodt",
        right_on="Trddt",
        direction="forward",
        allow_exact_matches=(
            event_date_mode == "next_if_nontrading"
        ),
    )

    own_ea = (
        report
        .merge(
            announcement_dates,
            on="Annodt",
            how="left",
            validate="many_to_one",
        )
        .dropna(subset=["Trddt"])
        [["StkcdRecall", "Trddt", "td"]]
        .drop_duplicates()
    )

    own_ea["ownEA"] = 1

    daily_panel = daily_panel.merge(
        own_ea[["StkcdRecall", "Trddt", "ownEA"]],
        on=["StkcdRecall", "Trddt"],
        how="left",
        validate="one_to_one",
    )

    daily_panel["ownEA"] = (
        daily_panel["ownEA"]
        .fillna(0)
        .astype("int8")
    )

    # 主回归直接使用全部公告的市场日序号，不因公司停牌而丢失窗口内公告。
    # 默认window=0（窗口为零）保留其他调用方先标记、再单独构造窗口的接口。
    if window:
        if not isinstance(window, int) or isinstance(window, bool) or window < 0:
            raise ValueError("公告窗口必须为非负整数。")
        event_keys = pd.MultiIndex.from_frame(own_ea[["StkcdRecall", "td"]])
        for offset in range(1, window + 1):
            for prefix, sign in [("tp", 1), ("tm", -1)]:
                target_keys = pd.MultiIndex.from_arrays([
                    daily_panel["StkcdRecall"], daily_panel["td"] + sign * offset,
                ])
                daily_panel[f"ownEA_{prefix}{offset}"] = target_keys.isin(event_keys).astype("int8")

    print(
        "ownEA为1的数量：",
        (daily_panel["ownEA"] == 1).sum(),
    )
    print(
        "ownEA为1的比例：",
        (daily_panel["ownEA"] == 1).sum()
        / len(daily_panel),
    )

    unmatched_own_ea = (
        own_ea
        .merge(
            daily_panel[["StkcdRecall", "Trddt"]],
            on=["StkcdRecall", "Trddt"],
            how="left",
            indicator=True,
        )
        .loc[lambda data: data["_merge"].eq("left_only")]
        .copy()
    )

    print(
        "未匹配自身公告事件数：",
        len(unmatched_own_ea),
    )
    print(
        unmatched_own_ea["Trddt"]
        .dt.year
        .value_counts()
        .sort_index()
    )

    return daily_panel



def merge_own_event_controls(
    daily_panel,
    performance_forecast_path,
    other_event_path,
):
    """读取并合并被提示公司的业绩预告和专题事件控制变量。"""

    performance_forecast_controls = pd.read_csv(
        performance_forecast_path,
        encoding="utf-8-sig",
        usecols=[
            "StkcdRecall",
            "Trddt",
            "ownPerformanceForecastBrief",
        ],
        dtype={"StkcdRecall": "string"},
        parse_dates=["Trddt"],
    )

    other_event_controls = pd.read_csv(
        other_event_path,
        encoding="utf-8-sig",
        usecols=[
            "StkcdRecall",
            "Trddt",
            "ownOtherEventER",
        ],
        dtype={"StkcdRecall": "string"},
        parse_dates=["Trddt"],
    )

    control_tables = [
        (
            "业绩预告快报",
            performance_forecast_controls,
            "ownPerformanceForecastBrief",
        ),
        (
            "专题事件",
            other_event_controls,
            "ownOtherEventER",
        ),
    ]

    for controls_name, controls_df, value_col in control_tables:
        controls_df["StkcdRecall"] = (
            controls_df["StkcdRecall"]
            .apply(normalize_stock_code)
        )

        missing_key = (
            controls_df["StkcdRecall"].eq("")
            | controls_df["Trddt"].isna()
        ).sum()

        duplicate_key = controls_df.duplicated(
            ["StkcdRecall", "Trddt"]
        ).sum()

        print(
            f"{controls_name}控制表缺失键数：{missing_key}，"
            f"重复键数：{duplicate_key}"
        )

        if missing_key != 0 or duplicate_key != 0:
            raise ValueError(
                f"{controls_name}控制表在 "
                "StkcdRecall-Trddt 层面存在缺失或重复，"
                "请先检查。"
            )

        controls_df[value_col] = (
            pd.to_numeric(
                controls_df[value_col],
                errors="raise",
            )
            .fillna(0)
            .astype("int8")
        )

    # 两张控制表已经按真实交易日整理，直接按公司和交易日合并。
    daily_panel = daily_panel.merge(
        performance_forecast_controls,
        on=["StkcdRecall", "Trddt"],
        how="left",
        validate="one_to_one",
    )

    daily_panel = daily_panel.merge(
        other_event_controls,
        on=["StkcdRecall", "Trddt"],
        how="left",
        validate="one_to_one",
    )

    control_cols = [
        "ownPerformanceForecastBrief",
        "ownOtherEventER",
    ]

    daily_panel[control_cols] = (
        daily_panel[control_cols]
        .fillna(0)
        .astype("int8")
    )

        # 直接使用来源变量进行统计和后续回归。
    print(
        "专题事件控制变量为1的数量：",
        daily_panel["ownOtherEventER"].sum(),
    )
    print(
        "业绩预告或快报控制变量为1的数量：",
        daily_panel["ownPerformanceForecastBrief"].sum(),
    )
    print(
        "两类自身事件控制变量同时为1的数量：",
        (
            daily_panel["ownOtherEventER"].eq(1)
            & daily_panel["ownPerformanceForecastBrief"].eq(1)
        ).sum(),
    )

    return daily_panel


def merge_news_controls(daily_panel, news_path):
    """读取并合并真实交易日新闻控制变量。"""

    news_controls = pd.read_csv(
        news_path,
        encoding="utf-8-sig",
        usecols=[
            "Stkcd",
            "date",
            "AES",
            "AEV",
            "aesIncrease",
            "aesDecrease",
            "logIncreaseAEV",
            "logDecreaseAEV",
        ],
        dtype={"Stkcd": "string"},
        parse_dates=["date"],
    )

    news_controls["Stkcd"] = (
        news_controls["Stkcd"]
        .apply(normalize_stock_code)
    )

    news_controls = news_controls.rename(
        columns={
            "Stkcd": "StkcdRecall",
            "date": "Trddt",
        }
    )

    daily_panel["Trddt"] = pd.to_datetime(
        daily_panel["Trddt"],
        errors="coerce",
    )
    news_controls["Trddt"] = pd.to_datetime(
        news_controls["Trddt"],
        errors="coerce",
    )

    news_key_missing = (
        news_controls["StkcdRecall"].eq("")
        | news_controls["StkcdRecall"].isna()
        | news_controls["Trddt"].isna()
    ).sum()

    news_key_duplicate = news_controls.duplicated(
        ["StkcdRecall", "Trddt"]
    ).sum()

    print(
        "新闻控制表缺失键数：",
        news_key_missing,
        "，重复键数：",
        news_key_duplicate,
    )

    if news_key_missing != 0 or news_key_duplicate != 0:
        raise ValueError(
            "新闻控制表在 StkcdRecall-Trddt 层面存在缺失或重复。"
        )

    panel_key_missing = (
        daily_panel["StkcdRecall"].eq("")
        | daily_panel["StkcdRecall"].isna()
        | daily_panel["Trddt"].isna()
    ).sum()

    panel_key_duplicate = daily_panel.duplicated(
        ["StkcdRecall", "Trddt"]
    ).sum()

    if panel_key_missing != 0 or panel_key_duplicate != 0:
        raise ValueError(
            "日度主面板在 StkcdRecall-Trddt 层面存在缺失或重复。"
        )

    news_numeric_cols = [
        "AES",
        "AEV",
        "aesIncrease",
        "aesDecrease",
        "logIncreaseAEV",
        "logDecreaseAEV",
    ]

    news_controls[news_numeric_cols] = (
        news_controls[news_numeric_cols]
        .apply(pd.to_numeric, errors="raise")
    )

    if (news_controls["AEV"].dropna() < 0).any():
        raise ValueError(
            "真实交易日新闻控制表中的 AEV 不应出现负数。"
        )

    # 统计新闻表中无法匹配日度主面板的公司—交易日。
    panel_keys = (
        daily_panel[["StkcdRecall", "Trddt"]]
        .drop_duplicates()
    )

    unmatched_news = (
        news_controls[["StkcdRecall", "Trddt"]]
        .merge(
            panel_keys,
            on=["StkcdRecall", "Trddt"],
            how="left",
            indicator=True,
        )
        .loc[lambda data: data["_merge"].eq("left_only")]
    )

    unmatched_rate = (
        len(unmatched_news) / len(news_controls)
        if len(news_controls) != 0
        else np.nan
    )

    print("真实交易日新闻控制表行数：", len(news_controls))
    print("无法匹配日度主面板的新闻键数：", len(unmatched_news))
    print("无法匹配比例：", unmatched_rate)

    daily_panel = daily_panel.merge(
        news_controls,
        on=["StkcdRecall", "Trddt"],
        how="left",
        validate="one_to_one",
    )

    print(
        "合并真实交易日新闻控制变量后表结构：",
        daily_panel.shape,
    )

    for news_col in news_numeric_cols:
        print(
            f"{news_col} 非缺失数量：",
            daily_panel[news_col].notna().sum(),
        )

    print("媒体控制变量汇总：")
    print(
        daily_panel[
            [
                "aesIncrease",
                "aesDecrease",
                "logIncreaseAEV",
                "logDecreaseAEV",
            ]
        ].describe()
    )

    return daily_panel


def merge_adjusted_returns(
    daily_panel,
    adjusted_return_path,
):
    """读取上游特征调整收益率，并合并到日度主面板。"""

    base_return_cols = [
        "chAdj_ret_tm3",
        "chAdj_ret_tm2",
        "chAdj_ret_tm1",
        "chAdj_ret_t",
    ]

    forward_return_cols = [
        f"chAdj_ret_t_t{i}"
        for i in range(1, 51)
    ]

    return_columns = base_return_cols + forward_return_cols
    adjusted_returns = pd.read_csv(
        adjusted_return_path,
        encoding="utf-8-sig",
        usecols=["Stkcd", "Trddt", *return_columns],
        dtype={"Stkcd": "string", **dict.fromkeys(return_columns, "float32")},
        parse_dates=["Trddt"],
    )

    adjusted_returns["Stkcd"] = (
        adjusted_returns["Stkcd"]
        .apply(normalize_stock_code)
    )

    return_rename = {
        "Stkcd": "StkcdRecall",
        "chAdj_ret_tm3": "chAdjreturn_tm3_Recall",
        "chAdj_ret_tm2": "chAdjreturn_tm2_Recall",
        "chAdj_ret_tm1": "chAdjreturn_tm1_Recall",
        "chAdj_ret_t": "chAdjreturn_t_Recall",
    }

    return_rename.update({
        f"chAdj_ret_t_t{i}": f"chAdjreturn_t_tp{i}_Recall"
        for i in range(1, 51)
    })

    adjusted_returns.rename(columns=return_rename, inplace=True)

    duplicate_count = adjusted_returns.duplicated(
        ["StkcdRecall", "Trddt"]
    ).sum()

    print(
        "特征调整收益率表重复键数量：",
        duplicate_count,
    )

    if duplicate_count != 0:
        raise ValueError(
            "特征调整收益率在被提示公司与交易日层面不唯一。"
        )

    daily_panel = daily_panel.merge(
        adjusted_returns,
        on=["StkcdRecall", "Trddt"],
        how="left",
        validate="one_to_one",
    )

    del adjusted_returns
    gc.collect()

    print(
        "合并特征调整收益率后表结构：",
        daily_panel.shape,
    )

    check_cols = [
        "chAdjreturn_t_Recall",
        "chAdjreturn_t_tp1_Recall",
        "chAdjreturn_t_tp10_Recall",
    ]

    for col in check_cols:
        print(
            f"{col} 缺失比例：",
            daily_panel[col].isna().mean(),
        )

    return daily_panel


def merge_factor_baseline_returns(daily_panel, return_path, model, measure):
    """合入所选模型的两日、十一日缩尾收益，以现有列名进入基准筛样。"""
    column_names = {
        f"{model}_{measure}_t{h}_w": f"chAdjreturn_t_tp{h}_Recall_w"
        for h in BASELINE_HORIZONS
    }
    print(f"读取两日和十一日因子收益：{return_path}", flush=True)
    returns = pd.read_csv(
        return_path,
        encoding="utf-8-sig",
        usecols=[*RECALL_DATE_KEYS, *column_names],
        dtype={"StkcdRecall": "string", **dict.fromkeys(column_names, "float32")},
        parse_dates=["Trddt"],
    ).rename(columns=column_names)
    daily_panel = daily_panel.merge(
        returns, on=RECALL_DATE_KEYS, how="left", validate="one_to_one", indicator=True,
    )
    if not daily_panel.pop("_merge").eq("both").all():
        raise ValueError("两窗因子收益表没有覆盖全部基础公司日，请核对样本期和文件完整性。")
    for column in column_names.values():
        print(f"{column} 缺失比例：{daily_panel[column].isna().mean():.2%}", flush=True)
    return daily_panel


def xtile_by_group(s, n):
    """按原文默认分位规则分组，并列值不拆分。"""
    if n < 2:
        raise ValueError("分组数量至少为2。")

    out = pd.Series(
        pd.NA,
        index=s.index,
        dtype="Int64",
    )

    non_missing = s.dropna()
    m = len(non_missing)

    if m == 0:
        return out

    values = non_missing.to_numpy(dtype="float64")
    sorted_values = np.sort(values)
    cutpoints = np.empty(n - 1, dtype="float64")

    for k in range(1, n):
        lower_index, remainder = divmod(m * k, n)

        if remainder == 0:
            cutpoints[k - 1] = (
                sorted_values[lower_index - 1]
                + sorted_values[lower_index]
            ) / 2
        else:
            cutpoints[k - 1] = sorted_values[lower_index]

    groups = (
        np.searchsorted(cutpoints, values, side="left") + 1
    )

    out.loc[non_missing.index] = groups
    return out


def by_year_xtile_2(df, value_col, year_col="year"):
    """按年份分为低组1、高组2，缺失保留。"""
    return (
        df.groupby(year_col)[value_col]
        .transform(
            lambda s: xtile_by_group(s, n=2).astype("float64")
        )
    )


def add_interference_groups(daily_panel):
    """按年份划分干扰指标高低组，并生成对应标记。"""

    if "year" not in daily_panel.columns:
        daily_panel["year"] = daily_panel["Trddt"].dt.year

    # 当前使用上一季度关系对应的干扰指标。
    for i in range(1, 2):
        for weight in ["EW", "VW"]:
            for suffix in ["S90p", "S5090"]:
                value_col = (
                    f"nrFirmsAnnLag{i}{weight}{suffix}"
                )
                group_col = (
                    f"interferenceGroup{weight}Lag{i}{suffix}"
                )
                low_col = (
                    f"lowInterference{weight}Lag{i}{suffix}"
                )
                high_col = (
                    f"highInterference{weight}Lag{i}{suffix}"
                )

                daily_panel[group_col] = by_year_xtile_2(
                    daily_panel,
                    value_col,
                    year_col="year",
                )

                daily_panel[low_col] = (
                    daily_panel[group_col] == 1
                ).astype("int8")

                daily_panel[high_col] = (
                    daily_panel[group_col] == 2
                ).astype("int8")

    return daily_panel


def xtile_nq(series, q):
    """对整列按原文规则进行分位分组，缺失保留。"""
    return xtile_by_group(series, n=q).astype("float64")


def add_sue_cue_quantiles(daily_panel):
    """将三种提示盈余惊喜均值分别划分为五分位组。"""

    for i in range(1, 2):
        for sue_id in [1, 2, 3]:
            for weight in ["VW", "EW"]:
                value_col = (
                    f"sue{sue_id}CueLag{i}S90p{weight}"
                )
                group_col = (
                    f"sue{sue_id}CueLag{i}{weight}S90p_quintile"
                )

                daily_panel[group_col] = xtile_nq(
                    daily_panel[value_col],
                    q=5,
                )

    return daily_panel


def add_recalled_firm_size_group(daily_panel):
    """按年度划分被提示公司规模组，并生成小公司标记。"""

    # 保留最终输出使用的被提示公司市值名称。
    daily_panel["marketCap_Minus3_Recall"] = (
        daily_panel["mktcap_tm3"]
    )

    daily_panel["marketCap_Minus3_Recall_medGr"] = (
        by_year_xtile_2(
            daily_panel,
            "marketCap_Minus3_Recall",
            year_col="year",
        )
    )

    daily_panel["smallFirm"] = (
        daily_panel["marketCap_Minus3_Recall_medGr"] == 1
    ).astype("int8")

    return daily_panel


def winsorize_limits(s, p=0.01):
    """
    只计算缩尾阈值，不立刻生成缩尾后的整列。
    """
    print(
        f"[缩尾阈值] {s.name}：开始计算下侧分位点。",
        flush=True,
    )
    lower = s.quantile(p)
    print(
        f"[缩尾阈值] {s.name}：下侧分位点完成，开始计算上侧分位点。",
        flush=True,
    )
    upper = s.quantile(1 - p)
    print(
        f"[缩尾阈值] {s.name}：上下侧分位点均已完成。",
        flush=True,
    )
    return lower, upper


def add_winsor_col(df, col, winsor_limits):
    """使用传入的全样本缩尾阈值，生成缩尾后的变量。"""

    print(f"[生成缩尾列] {col}：开始。", flush=True)
    lower, upper = winsor_limits[col]
    df[f"{col}_w"] = df[col].clip(
        lower=lower,
        upper=upper,
    )
    print(f"[生成缩尾列] {col}：完成。", flush=True)


def compute_pattern_winsor_limits(daily_panel, p=0.01):
    """在筛选基准样本前，计算全样本缩尾阈值及对应变量清单。"""

    # 调整后收益率：事件前各日、事件当日及后续累计窗口。
    dep_vars = [
        "chAdjreturn_tm3_Recall",
        "chAdjreturn_tm2_Recall",
        "chAdjreturn_tm1_Recall",
        "chAdjreturn_t_Recall",
    ]

    dep_vars += [
        f"chAdjreturn_t_tp{i}_Recall"
        for i in range(1, 51)
    ]

    # 提示公司盈余惊喜：三种指标，各有市值加权和等权口径。
    sue_winsor_cols = []
    for i in range(1, 2):
        for sue_id in [1, 2, 3]:
            for weight in ["VW", "EW"]:
                sue_winsor_cols.append(
                    f"sue{sue_id}CueLag{i}S90p{weight}"
                )

    # 只为当前表中实际存在的变量计算阈值。
    winsor_source_cols = [
        col
        for col in dep_vars + sue_winsor_cols
        if col in daily_panel.columns
    ]

    print(
        f"[缩尾阈值] 开始计算，共 {len(winsor_source_cols)} 个变量。",
        flush=True,
    )
    winsor_limits = {}
    for col in winsor_source_cols:
        winsor_limits[col] = winsorize_limits(
            daily_panel[col],
            p=p,
        )

    print("[缩尾阈值] 所有变量计算完成。", flush=True)
    return winsor_limits, winsor_source_cols


def baseline_regression_sample_mask(
    df,
    dep_col,
    rhs_cols,
    fe_cols,
    cluster_cols=None,
    regression_sample_spec=5,
):
    """检查必要变量，并按选定回归规格递归删除固定效应单例。"""

    if regression_sample_spec not in (5, 6):
        raise ValueError("合并阶段回归样本筛选规格只能为5或6。")

    cluster_cols = cluster_cols or []

    # 第一组固定效应：被提示公司×年度季度。
    fe_groups = [fe_cols]

    # 规格6另加日期固定效应，两组分别检查。
    if regression_sample_spec == 6:
        fe_groups.append(["Trddt"])

    # 一、检查所需列是否存在。
    fe_columns = []
    for group_cols in fe_groups:
        fe_columns.extend(group_cols)

    numeric_cols = [dep_col] + rhs_cols
    needed_cols = list(dict.fromkeys(
        numeric_cols + fe_columns + cluster_cols
    ))

    missing_cols = [
        column for column in needed_cols
        if column not in df.columns
    ]
    if missing_cols:
        raise ValueError(f"缺少回归样本筛选所需变量：{missing_cols}")

    # 二、检查本轮回归必要变量是否完整、数值是否有效。
    valid = df[needed_cols].notna().all(axis=1)

    for column in numeric_cols:
        valid &= np.isfinite(
            df[column].to_numpy(dtype="float64")
        )

    # 只复制判断单例所需的列，保留原行索引。
    sample_cols = list(dict.fromkeys([dep_col] + fe_columns))
    sample = df.loc[valid, sample_cols].copy()

    # 三、分别检查各组固定效应，递归删除单例。
    total_removed = 0

    while not sample.empty:
        singleton = np.zeros(len(sample), dtype=bool)

        for group_cols in fe_groups:
            group_size = (
                sample.groupby(
                    group_cols,
                    observed=True,
                    sort=False,
                )[dep_col]
                .transform("size")
                .to_numpy()
            )
            singleton |= group_size == 1

        removed = int(singleton.sum())

        if removed == 0:
            break

        total_removed += removed
        sample = sample.loc[~singleton]

    # 四、返回与输入表逐行对应的保留标记。
    result = pd.Series(False, index=df.index)
    result.loc[sample.index] = True

    print(
        f"回归样本筛选规格（{regression_sample_spec}）："
        f"删除单例观测{total_removed:,}条，"
        f"保留{len(sample):,}条。",
        flush=True,
    )

    return result


# 两轮基准回归共用自身公告窗口、其他公告及新闻控制变量。
BASELINE_RHS = (
    [f"ownEA_tm{i}" for i in range(10, 0, -1)]
    + ["ownEA"]
    + [f"ownEA_tp{i}" for i in range(1, 11)]
    + [
        "ownOtherEventER", "ownPerformanceForecastBrief",
        "aesIncrease", "aesDecrease", "logIncreaseAEV", "logDecreaseAEV",
    ]
)


def filter_pattern_baseline_sample(
    daily_panel,
    regression_sample_spec=5,
):
    """按选定规格，依次筛选两日和十一日基准回归样本。"""

    # 先筛选事件日至后第1个交易日的样本，
    # 再在剩余样本中筛选事件日至后第10个交易日的样本。
    for horizon in BASELINE_HORIZONS:
        dep_col = f"chAdjreturn_t_tp{horizon}_Recall_w"
        print(
            f"[基准筛样] {dep_col}：开始，当前行数 {len(daily_panel)}。",
            flush=True,
        )
        sample_mask = baseline_regression_sample_mask(
            df=daily_panel,
            dep_col=dep_col,
            rhs_cols=BASELINE_RHS,
            fe_cols=["StkcdRecall", "yearQuarter"],
            cluster_cols=["StkcdRecall", "Trddt"],
            regression_sample_spec=regression_sample_spec,
        )

        print(
            f"[基准筛样] {dep_col}：掩码计算完成，开始筛选并复制整表。",
            flush=True,
        )
        daily_panel = daily_panel.loc[sample_mask].copy()
        print(
            f"[基准筛样] {dep_col}：整表筛选完成，剩余 {len(daily_panel)} 行。",
            flush=True,
        )

    return daily_panel


def read_event_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"缺少第二阶段提示事件表：{path}")
    events = pd.read_csv(
        path,
        encoding="utf-8-sig",
        parse_dates=["date"],
        dtype={"StkcdRecall": "string"},
    )
    events["StkcdRecall"] = events["StkcdRecall"].apply(normalize_stock_code)
    key = ["StkcdRecall", "date"]
    if events.duplicated(key).any():
        raise ValueError(f"提示事件表在被提示公司×事件日层面重复：{path}")
    return events


def build_base(paths: dict) -> pd.DataFrame:
    """以资格索引为准，核对标签与因子口径的公司日键、填充状态完全一致。"""
    base = pd.read_csv(
        paths["eligibility_path"],
        usecols=["Stkcd", "td", "Trddt", "Filling"],
        dtype={"Stkcd": "string", "td": "int32", "Filling": "float32"},
        parse_dates=["Trddt"],
        encoding="utf-8-sig",
    )
    base = base.loc[base["Trddt"].dt.year.between(START_YEAR, END_YEAR)].copy()
    base["StkcdRecall"] = base.pop("Stkcd").apply(normalize_stock_code)
    if base.empty or base.duplicated(DAY_KEYS).any() or base.duplicated(RECALL_DATE_KEYS).any():
        raise ValueError("被提示公司基础样本为空或公司日键重复。")
    daily = base.merge(
        load_pattern_daily_panel(paths["TRD_Dalyr_DGTW_path"]),
        on=[*DAY_KEYS, "Trddt", "Filling"],
        how="inner",
        validate="1:1",
    )
    if len(daily) != len(base):
        raise ValueError("标签日度面板与基础样本的公司日或填充状态不一致，无法共享底表。")
    del base
    daily = add_own_earnings_announcement_flag(
        daily_panel=daily,
        report_path=paths["IAR_Rept_path"],
        event_date_mode="next_if_nontrading",
        calendar_path=paths["calendar_path"],
        window=10,
    )
    daily = merge_own_event_controls(
        daily_panel=daily,
        performance_forecast_path=paths["performance_forecast_controls_path"],
        other_event_path=paths["other_event_controls_path"],
    )
    daily = merge_news_controls(
        daily_panel=daily,
        news_path=paths["AES_AEV_controls_path"],
    )
    daily = add_recalled_firm_size_group(daily)
    daily = daily.drop(columns=["mktcap_tm3", "marketCap_Minus3_Recall_medGr", "AES", "AEV"])
    daily["quarter"] = daily["Trddt"].dt.quarter
    daily["yearQuarter"] = daily["Trddt"].dt.to_period("Q").astype("string")
    daily = daily.sort_values(DAY_KEYS, ignore_index=True)
    return merge_fund_ownership(daily, paths)


def build_events(base: pd.DataFrame, event_path: Path, event_info: dict):
    """在筛样前的有效公司日内构造分组和缩尾值。非事件日的连续指标原本均缺失。"""
    events = read_event_table(event_path).rename(columns={"date": "Trddt"})
    if (
        len(events) != event_info["rows"]
        or not events["cueDefinition"].eq(event_info["cue_definition"]).all()
        or not events["cueColumn"].eq(CUE_COLUMN).all()
    ):
        raise ValueError("提示事件行数或口径与第二阶段摘要不符。")
    top_n = event_info["industry_top_n"]
    if top_n is not None and not events["industryTopN"].eq(top_n).all():
        raise ValueError("事件表的行业名额与摘要不符。")
    if not events[CUE_COLUMN].dropna().isin([0, 1]).all():
        raise ValueError("主提示标记必须为0、1或缺失。")
    # base_row 为筛样前底表行号，用于在不同收益和筛样规格下查找保留的正提示日。
    keys = base[[*RECALL_DATE_KEYS, "td", "year"]].reset_index(names="base_row")
    events = events.merge(keys, on=RECALL_DATE_KEYS, how="inner", validate="1:1")
    events = add_interference_groups(events)
    events = add_sue_cue_quantiles(events)
    limits, columns = compute_pattern_winsor_limits(events)
    for col in columns:
        add_winsor_col(events, col, limits)
    groups = [col for col in events if col.startswith("interferenceGroup")]
    events = events.drop(columns=["Trddt", "year", *groups])
    # 公司日左连接后，整数统计量在非事件日也可能缺失。统一各批次的列类型。
    for col in events.select_dtypes(include="integer"):
        if col not in ("td", "base_row", "industryTopN"):
            events[col] = events[col].astype("float64")
    # 统一文本类型，避免整批均无事件时列被推断为空类型。
    for col in ("event_Trddt", "cueReportSourcesLag1S90p", "industryCuePolicy", "cueColumn"):
        if col in events:
            events[col] = events[col].astype("string")
    return events, limits


def merge_fund_ownership(
    daily: pd.DataFrame,
    paths: dict,
) -> pd.DataFrame:
    """按交易日匹配被提示公司最新可用的公募基金持股比例。"""

    # 1. 读取万得股票×报告期公募基金持股表。
    holdings = pd.read_csv(
        paths["fund_holdings_path"],
        usecols=[
            "Stkcd",
            "report_date",
            "available_date",
            "ior_float_pct",
            "ior_out_of_range",
        ],
        dtype={"Stkcd": "string"},
        parse_dates=["report_date", "available_date"],
        encoding="utf-8-sig",
    )

    if holdings.empty:
        raise ValueError("公募基金持股表为空。")

    if holdings[["Stkcd", "report_date", "available_date"]].isna().any().any():
        raise ValueError("公募基金持股表存在股票代码或日期缺失。")

    if holdings.duplicated(["Stkcd", "report_date"]).any():
        raise ValueError("公募基金持股表在股票×报告期层面存在重复。")

    # 2. 提取各报告期及其代理可用日。
    schedule = (
        holdings[["report_date", "available_date"]]
        .drop_duplicates()
        .sort_values("report_date")
        .reset_index(drop=True)
    )

    if schedule["report_date"].duplicated().any():
        raise ValueError("同一持股报告期对应多个代理可用日。")

    if (schedule["available_date"] <= schedule["report_date"]).any():
        raise ValueError("持股代理可用日必须晚于报告期末。")

    if not schedule["available_date"].is_monotonic_increasing:
        raise ValueError("持股代理可用日未按报告期顺序排列。")

    if schedule["available_date"].duplicated().any():
        raise ValueError("不同持股报告期对应相同代理可用日。")

    # 3. 提取筛样前底表的唯一交易日。
    trading_dates = (
        daily[["Trddt"]]
        .drop_duplicates()
        .sort_values("Trddt")
        .reset_index(drop=True)
    )

    # 4. 每个交易日匹配截至当天已经可用的最新持股报告期。
    date_map = pd.merge_asof(
        trading_dates,
        schedule,
        left_on="Trddt",
        right_on="available_date",
        direction="backward",
        allow_exact_matches=True,
    )


    # 5. 将每个交易日对应的最新可用持股报告期匹配至日度面板。
    daily["ior_report_date"] = daily["Trddt"].map(
        date_map.set_index("Trddt")["report_date"]
    )

    # 6. 提取唯一的被提示公司×持股报告期组合，减少重复匹配。
    stock_reports = (
        daily[["StkcdRecall", "ior_report_date"]]
        .dropna(subset=["ior_report_date"])
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # 7. 根据历史代码映射关系生成万得持股匹配代码。
    stock_reports["ior_match_code"] = (
        stock_reports["StkcdRecall"].replace(FUND_CODE_MAP)
    )

    # 8. 读取公司文件，提取沪深A股历史上市日期。
    company = pd.read_csv(
        paths["company_info_path"],
        usecols=["Stkcd", "Listdt", "Markettype"],
        dtype={"Stkcd": "string"},
        encoding="utf-8-sig",
    )

    company = company.loc[
        company["Markettype"].isin([1, 4, 16, 32])
    ].copy()

    company["Listdt"] = pd.to_datetime(
        company["Listdt"], errors="raise"
    )

    # 将已核实的历史代码与现代码归入同一持股匹配代码。
    company["ior_match_code"] = (
        company["Stkcd"].replace(FUND_CODE_MAP)
    )

    # 同一代码链取最早上市日期，避免使用新代码启用日误判历史上市资格。
    listing_dates = (
        company.groupby("ior_match_code")["Listdt"].min()
    )

    stock_reports["listing_date"] = (
        stock_reports["ior_match_code"].map(listing_dates)
    )

    # 9. 判断被提示公司在持股报告期末是否已经上市。
    stock_reports["listed_at_report"] = (
        stock_reports["listing_date"].notna()
        & stock_reports["listing_date"].le(
            stock_reports["ior_report_date"]
        )
    )

    # 10. 按持股匹配代码×报告期合并万得公募持股比例。
    stock_reports = stock_reports.merge(
        holdings[
            ["Stkcd", "report_date", "ior_float_pct", "ior_out_of_range"]
        ],
        left_on=["ior_match_code", "ior_report_date"],
        right_on=["Stkcd", "report_date"],
        how="left",
        validate="many_to_one",
        indicator="ior_merge",
    )


    # ================================================================
    # 公募基金持股比例的匹配及缺失值处理口径
    # ================================================================
    # 一、匹配规则
    # 1. 按交易日匹配代理可用日不晚于当天的最新一期中报或年报持仓。
    # 2. 先确定报告期，再按股票代码匹配持仓；当期缺行时不沿用更早一期持仓。
    # 3. 对已核实的历史股票代码进行映射，避免代码变更造成假缺失。
    # 4. 根据历史上市日期判断股票在对应报告期末是否已经上市。
    #
    # 二、缺失值处理依据
    # 万得公募基金持股汇总表仅收录观察到公募基金持仓的股票。
    # 经万得与国泰安基金持仓数据交叉核查，符合上市资格且当期
    # 未观察到持仓的股票，主检验假定其公募基金持股比例为0。
    # 该处理属于研究假设，保留匹配状态以便后续稳健性检验。
    #
    # 三、具体赋值规则
    # 1. 万得有记录且持股比例在[0, 100]之间：保留原值。
    # 2. 万得有记录且原始比例显示为0：保留0，归为原始匹配。
    # 3. 万得无记录，但报告期已覆盖、证券身份已确认且当时已上市：
    #    持股比例赋0，归为条件补零。
    # 4. 万得有持仓记录但比例为空：保留缺失。
    # 5. 原始持股比例小于0或大于100：回归用比例设为缺失。
    # 6. 报告期末尚未上市或证券身份、上市资格无法确认：保留缺失。
    # 7. 交易日尚无可用报告期：保留缺失。
    #
    # 四、回归使用口径
    # 主检验：保留原始有效匹配及条件补零的观测。
    # 稳健性检验：仅保留原始有效匹配的观测，包括原始显示为0的记录。
    # 持股比例采用百分数单位，例如5.2表示5.2%，不额外缩尾或标准化。
    # 第三阶段不因公募基金持股比例缺失而剔除观测。
    # 原有主回归及图2沿用原基准样本筛选规则。
    # 在后续公募基金持股异质性检验中，再根据持股比例的有效性
    # 筛选共同回归样本，确保基准模型与交互模型使用相同的观测。
    # ================================================================


    # 最终面板保留的公募基金持股变量：
    # ior_reg         ：回归用公募基金持股占流通股比例（%）。
    # ior_status      ：持股匹配状态，用于区分原始匹配、条件补零及各类缺失。
    # ior_report_date ：交易日对应的最新可用持股报告期末日期。

    # 11. 检查样本期间所需的中报和年报是否连续覆盖。
    expected_reports = pd.date_range(
        start=f"{START_YEAR - 1}-12-31",
        end=f"{END_YEAR}-06-30",
        freq=pd.offsets.MonthEnd(6),
    )

    missing_reports = expected_reports.difference(schedule["report_date"])

    if not missing_reports.empty:
        raise ValueError(
            f"公募基金持股表缺少报告期：{missing_reports.tolist()}"
        )

    # 核对原始股票代码、持股匹配代码及历史上市日期。
    identity_valid = (
        stock_reports["StkcdRecall"].isin(company["Stkcd"])
        & stock_reports["ior_match_code"].isin(company["Stkcd"])
        & stock_reports["listing_date"].notna()
    )

    # 证券身份明确且在报告期末已经上市。
    eligible = identity_valid & stock_reports["listed_at_report"]


    # 12. 区分持股匹配状态，并按研究口径生成回归用持股比例。
    raw_ratio = stock_reports["ior_float_pct"]

    # 万得当期存在持仓记录。
    matched = eligible & stock_reports["ior_merge"].eq("both")

    # 万得当期无持仓记录，且满足条件补零要求。
    zero_imputed = eligible & stock_reports["ior_merge"].eq("left_only")

    # 原始持股比例有效，包括原始显示为0的记录。
    valid_ratio = (
        matched
        & raw_ratio.notna()
        & raw_ratio.between(0, 100)
        & stock_reports["ior_out_of_range"].eq(0)
    )

    # 初始化回归用持股比例，仅对有效匹配和条件补零记录赋值。
    stock_reports["ior_reg"] = raw_ratio.where(valid_ratio)
    stock_reports.loc[zero_imputed, "ior_reg"] = 0.0

    # 记录持股匹配状态，供后续样本核查及稳健性检验使用。
    stock_reports["ior_status"] = "身份或上市资格待核查"

    stock_reports.loc[
        identity_valid & ~stock_reports["listed_at_report"],
        "ior_status",
    ] = "报告期末尚未上市"

    stock_reports.loc[
        matched & raw_ratio.isna(),
        "ior_status",
    ] = "原始比例缺失"

    stock_reports.loc[
        matched & raw_ratio.notna() & ~valid_ratio,
        "ior_status",
    ] = "原始比例异常"

    stock_reports.loc[valid_ratio, "ior_status"] = "原始匹配"
    stock_reports.loc[zero_imputed, "ior_status"] = "条件补零"

    # 13. 将持股比例及匹配状态按原始股票代码×报告期接回日度面板。
    report_keys = ["StkcdRecall", "ior_report_date"]

    ownership_lookup = stock_reports.set_index(
        report_keys,
        verify_integrity=True,
    )[["ior_reg", "ior_status"]]

    daily_keys = pd.MultiIndex.from_frame(daily[report_keys])

    ownership_daily = ownership_lookup.reindex(daily_keys)
    ownership_daily.index = daily.index

    # 样本初期尚无可用持股报告期，持股比例保留缺失。
    no_report = daily["ior_report_date"].isna()

    ownership_daily.loc[
        no_report, "ior_status"
    ] = "无可用报告期"

    # 已有可用报告期的观测必须能够匹配到明确的持股处理状态。
    if ownership_daily["ior_status"].isna().any():
        raise ValueError("存在未能识别持股匹配状态的公司日。")

    # 将回归用持股比例和匹配状态写入日度面板。
    daily["ior_reg"] = ownership_daily["ior_reg"]
    daily["ior_status"] = ownership_daily["ior_status"].astype("category")

    return daily


def load_factor_windows(base: pd.DataFrame, paths: dict, model: str, measure: str) -> pd.DataFrame:
    """按公司日逐块读取因子收益，保留两窗筛样表的精度并核验50窗锚点。"""
    anchors = merge_factor_baseline_returns(
        base[RECALL_DATE_KEYS], paths["adjusted_return_path"], model, measure,
    )
    columns = {
        f"{model}_{measure}_t{h}_w": f"chAdjreturn_t_tp{h}_Recall_w"
        for h in range(1, 51)
    }
    baseline = [f"chAdjreturn_t_tp{h}_Recall_w" for h in BASELINE_HORIZONS]
    daily_keys = pd.MultiIndex.from_frame(base[RECALL_DATE_KEYS])
    values = np.empty((len(base), len(columns)), dtype="float32")
    offset = 0
    with pd.read_csv(
        paths["factor_full_return_path"],
        encoding="utf-8-sig",
        usecols=[*RECALL_DATE_KEYS, *columns],
        dtype={"StkcdRecall": "string", **dict.fromkeys(columns, "float32")},
        parse_dates=["Trddt"],
        chunksize=CHUNK_SIZE,
    ) as chunks:
        for chunk in chunks:
            positions = daily_keys.get_indexer(pd.MultiIndex.from_frame(chunk[RECALL_DATE_KEYS]))
            matched = positions >= 0
            end = offset + int(matched.sum())
            if not np.array_equal(positions[matched], np.arange(offset, end)):
                raise ValueError("50窗因子收益表的公司日有缺失、重复或排序错误。")
            values[offset:end] = chunk.loc[matched, list(columns)].to_numpy()
            offset = end
    if offset != len(base) or np.isinf(values).any():
        raise ValueError("50窗因子收益覆盖不完整或存在无穷值。")
    returns = pd.DataFrame(values, columns=list(columns.values()))
    if not np.allclose(
        returns[baseline].to_numpy(), anchors[baseline].to_numpy(),
        rtol=1e-6, atol=1e-8, equal_nan=True,
    ):
        raise ValueError("两窗与50窗因子收益的第1窗或第10窗不一致。")
    returns[baseline] = anchors[baseline]
    return returns


def build_returns(base: pd.DataFrame, paths: dict, return_definition: str):
    """每个收益口径只计算一次缩尾值及规格5、6的顺序筛样标记。"""
    limits = {}
    _, _, model, measure = RETURN_SETTINGS[return_definition]
    if model is None:
        returns = merge_adjusted_returns(base[RECALL_DATE_KEYS], paths["adjusted_return_path"])
        if not returns[RECALL_DATE_KEYS].equals(base[RECALL_DATE_KEYS]):
            raise ValueError("调整收益合并后公司日顺序发生变化。")
        returns.drop(columns=RECALL_DATE_KEYS, inplace=True)
        limits, columns = compute_pattern_winsor_limits(returns)
        # 保留事件前3日、当日及50个前向窗口的缩尾收益，逐列释放原值。
        for col in columns:
            lower, upper = limits[col]
            returns[f"{col}_w"] = returns.pop(col).clip(lower=lower, upper=upper)
    else:
        returns = load_factor_windows(base, paths, model, measure)

    # 主提示只有0、1两种有限值，事件缺失补0。筛样只检查有限性，无须按提示口径重复筛选。
    sample = base[[*RECALL_DATE_KEYS, "yearQuarter", *BASELINE_RHS]].copy()
    for h in BASELINE_HORIZONS:
        col = f"chAdjreturn_t_tp{h}_Recall_w"
        sample[col] = returns[col]
    for spec in (5, 6):
        retained = filter_pattern_baseline_sample(sample, regression_sample_spec=spec)
        # keep_spec5 和 keep_spec6 分别标记通过对应两轮筛样的公司日。
        returns[f"keep_spec{spec}"] = sample.index.isin(retained.index)
        del retained

    for col in DAY_KEYS:
        returns[col] = base[col]
    return returns, limits


def source_versions(sources: dict, rules: tuple, **settings) -> dict:
    """按表记录实际计算函数及相关参数。注释、运行清单和保留清单不参与版本判断。"""
    digest = hashlib.sha256()
    for function in rules:
        # 语法树保留计算逻辑，忽略注释、缩进格式和行号。
        tree = ast.parse(inspect.getsource(function))
        digest.update(ast.dump(tree).encode("utf-8"))
    return {
        "years": [START_YEAR, END_YEAR],
        "builder": digest.hexdigest(),
        "settings": settings,
        "day_keys": DAY_KEYS,
        "date_keys": RECALL_DATE_KEYS,
        "sources": {name: file_stamp(path) for name, path in sources.items()},
    }


def cached_block(path: Path, inputs: dict):
    summary_path = path.with_suffix(".json")
    if not path.exists() and not summary_path.exists():
        return None
    if not path.is_file() or not summary_path.is_file():
        raise FileExistsError(f"共享表或摘要不完整，请核对：{path}")
    block = json.loads(summary_path.read_text(encoding="utf-8"))
    if block["inputs"] != inputs or block["file"] != file_stamp(path):
        raise ValueError(f"共享表或上游版本已变化，请核对后重新构造：{path}")
    print(f"复用共享表：{path}", flush=True)
    return block


def publish_panel(root: Path, path: Path, frames, summary: dict, stamp_name: str, *, prior=None):
    """同盘临时写入，核对后发布。仅在补存独立面板时更新已核验的组合摘要。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    summary_path = path.with_suffix(".json")
    work_dir = root / "work"
    work_dir.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=work_dir) as temp:
        staged_summary = Path(temp) / summary_path.name
        if frames is None:
            save_summary(staged_summary, summary)
            summary_path.hardlink_to(staged_summary)
            return

        staged = Path(temp) / path.name
        writer = None
        try:
            for frame in frames:
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    if stamp_name == "panel_file":
                        # 标签收益额外保留事件前3天及当天缩尾收益，因子收益只有前向50窗。
                        expected = 221 if "factor_model" in summary else 225
                        if table.num_columns != expected:
                            raise ValueError(f"独立面板应有{expected}列，实际为{table.num_columns}列。")
                    writer = pq.ParquetWriter(staged, table.schema, compression="zstd")
                writer.write_table(table, row_group_size=CHUNK_SIZE)
        finally:
            if writer is not None:
                writer.close()
        if writer is None or pq.read_metadata(staged).num_rows != summary["rows"]:
            raise ValueError(f"写入行数与摘要不一致：{path}")
        summary[stamp_name] = {**file_stamp(staged), "path": str(path.resolve())}
        save_summary(staged_summary, summary)
        path.hardlink_to(staged)
        try:
            if prior is None:
                summary_path.hardlink_to(staged_summary)
            else:
                if file_stamp(summary_path) != prior:
                    raise FileExistsError(f"补存期间组合摘要已变化：{summary_path}")
                staged_summary.replace(summary_path)
        except BaseException:
            path.unlink()
            raise


def save_block(root, path, data, inputs, base_key_hash, **details):
    for stamp in inputs["sources"].values():
        if file_stamp(Path(stamp["path"])) != stamp:
            raise ValueError(f"构造共享表期间输入发生变化：{stamp['path']}")
    block = {
        "inputs": inputs,
        "base_key_hash": base_key_hash,
        "rows": len(data),
        "columns": list(data.columns),
        **details,
    }
    publish_panel(root, path, [data], block, "file")
    # 摘要统一采用落盘后的类型，确保首次运行和复用时缩尾界限均为列表。
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


def prepare_base(root: Path, paths: dict):
    """全批次只构造或读取一次公共公司日底表。"""
    base_path = stage_root(root) / "1_公共公司日底表" / "公司日控制与持股.parquet"
    rules = (
        build_base, load_pattern_daily_panel, normalize_stock_code, key_bytes,
        add_own_earnings_announcement_flag, merge_own_event_controls, merge_news_controls,
        add_recalled_firm_size_group, by_year_xtile_2, xtile_by_group, merge_fund_ownership,
    )
    base_inputs = source_versions(paths, rules, fund_code_map=FUND_CODE_MAP)
    base_info = cached_block(base_path, base_inputs)
    if base_info is None:
        base = build_base(paths)
        fingerprint = hashlib.sha256(key_bytes(base)).hexdigest()
        base_info = save_block(root, base_path, base, base_inputs, fingerprint)
    else:
        base = pd.read_parquet(base_path, engine="pyarrow")
        fingerprint = hashlib.sha256(key_bytes(base)).hexdigest()
        if fingerprint != base_info["base_key_hash"]:
            raise ValueError("公司日底表的键或顺序已变化。")

    return base, base_info


def prepare_returns(root, base, base_info, return_definition, paths):
    """每种收益一次生成两种筛样标记，供所有提示口径共用。"""
    label, _, model, measure = RETURN_SETTINGS[return_definition]
    return_path = stage_root(root) / "2_缩尾收益与样本掩码" / f"{label}_50窗缩尾.parquet"
    sources = {**paths, "base": Path(base_info["file"]["path"])}
    rules = (build_returns, filter_pattern_baseline_sample, baseline_regression_sample_mask)
    if model is None:
        rules += (
            merge_adjusted_returns, normalize_stock_code,
            compute_pattern_winsor_limits, winsorize_limits,
        )
    else:
        rules += (load_factor_windows, merge_factor_baseline_returns)
    return_inputs = source_versions(
        sources, rules, return_definition=return_definition, model=model, measure=measure,
        horizons=list(BASELINE_HORIZONS), controls=BASELINE_RHS,
    )
    return_info = cached_block(return_path, return_inputs)
    if return_info is None:
        returns, limits = build_returns(base, paths, return_definition)
        return_info = save_block(
            root, return_path, returns, return_inputs, base_info["base_key_hash"],
            return_definition=return_definition, winsor_limits=limits,
        )
    return return_info


def write_final_panel(root, paths, event_path, event_info, blocks, sample_spec):
    """为每个组合登记摘要，按保留清单决定是否另存独立面板。"""
    definition = event_info["cue_definition"]
    top_n = event_info["industry_top_n"]
    return_definition = blocks["returns"]["return_definition"]
    label, filename, model, measure = RETURN_SETTINGS[return_definition]
    save_full = (
        return_definition in KEEP_RETURN_DEFINITIONS
        and sample_spec in KEEP_SAMPLE_SPECS
        and (definition in KEEP_CUE_DEFINITIONS or top_n in KEEP_INDUSTRY_TOP_NS)
    )
    event_summary_path = event_path.with_name("提示事件审计摘要.json")
    folder = stage_root(root) / FINAL_ROOT_NAME / event_path.parent.name / label
    summary_path = folder / f"最终回归面板_筛样规格{sample_spec}.json"
    output_path = summary_path.with_suffix(".parquet") if save_full else summary_path

    # 拼接规则影响最终面板，底表、收益表和事件表各自核对生成逻辑。
    reader_code = (COMMON_DIR / "读取回归面板.py").read_text(encoding="utf-8")
    summary = {
        "stage": 3,
        "include_fund_ownership": True,
        "cue_definition": definition,
        "cue_label": event_info["cue_label"],
        "marketcap_quantile": event_info["marketcap_quantile"],
        "industry_top_n": top_n,
        "industry_cue_cleaned": event_info.get("industry_cue_cleaned"),
        "start_year": START_YEAR,
        "end_year": END_YEAR,
        "cue_column": CUE_COLUMN,
        "return_definition": return_definition,
        "return_label": label,
        "return_source_path": str(paths["adjusted_return_path"]),
        "regression_sample_spec": sample_spec,
        "reader": hashlib.sha256(ast.dump(ast.parse(reader_code)).encode("utf-8")).hexdigest(),
        "grain": "StkcdRecall × Trddt",
        "blocks": blocks,
        "event_path": str(event_path),
        "event_summary_path": str(event_summary_path),
        "output_path": str(output_path),
    }

    if model is not None:
        full_path = paths["factor_full_return_path"]
        summary.update({
            "factor_model": model,
            "factor_source": "国泰安" if filename == "国泰安官方" else "基础样本自算",
            "factor_return_measure": (
                "缩尾累计异常收益率"
                if measure == "car"
                else "缩尾买入持有异常收益率"
            ),
            "factor_full_return_path": str(full_path),
        })

    if summary_path.exists():
        prior = file_stamp(summary_path)
        existing = read_panel_info(summary_path)
        for key in ("cue_label", "return_definition", "regression_sample_spec", "blocks", "reader"):
            if existing.get(key) != summary[key]:
                raise FileExistsError(f"现有面板与本次输入不一致：{summary_path}")
        if save_full and "panel_file" not in existing:
            # 原来只有组合摘要，本次选入保留清单。沿用原有审计结果，成功写表后更新摘要。
            existing["output_path"] = str(output_path)
            publish_panel(
                root, output_path, iter_panel_batches(existing), existing, "panel_file", prior=prior,
            )
        elif save_full:
            read_panel_info(output_path)
        return {"output_path": output_path, "summary_path": summary_path, "rows": existing["rows"]}

    # 仅用窄表生成持股审计，避免持有整个225列面板。
    audit_cols = [*RECALL_DATE_KEYS, "ior_status", "ior_reg", CUE_COLUMN]
    daily = pd.concat(iter_panel_batches(summary, audit_cols), ignore_index=True)
    if daily.empty or daily.duplicated(RECALL_DATE_KEYS).any():
        raise ValueError("筛样结果为空或公司日重复。")
    summary.update({
        "rows": len(daily),
        "firms": int(daily["StkcdRecall"].nunique()),
        "key_duplicate_count": 0,
        "positive_cue_rows": int(daily[CUE_COLUMN].sum()),
    })

    # 按持股匹配状态统计公司日数、公司数和正提示公司日数。
    audit_metrics = {
        "公司日数": ("StkcdRecall", "size"),
        "公司数": ("StkcdRecall", "nunique"),
        "正提示公司日数": (CUE_COLUMN, "sum"),
    }

    status_summary = (
        daily.groupby("ior_status", observed=True)
        .agg(**audit_metrics)
        .reset_index()
    )

    # 按交易年份及持股匹配状态统计，检查各年度的数据覆盖情况。
    annual_summary = (
        daily.groupby(
            [daily["Trddt"].dt.year.rename("交易年份"), "ior_status"],
            observed=True,
        )
        .agg(**audit_metrics)
        .reset_index()
    )

    # 检查各类持股匹配状态是否完整覆盖最终面板。
    if status_summary["公司日数"].sum() != len(daily):
        raise ValueError("持股匹配状态统计与最终面板行数不一致。")

    if annual_summary["公司日数"].sum() != len(daily):
        raise ValueError("持股年度匹配统计与最终面板行数不一致。")

    # 将持股数据来源、构造口径及匹配结果写入审计摘要。
    summary["fund_ownership"] = {
        "持股数据来源": str(paths["fund_holdings_path"]),
        "公司信息来源": str(paths["company_info_path"]),
        "持股指标": "公募基金持股占流通股比例",
        "持股单位": "百分数，5.2表示5.2%",
        "时间匹配规则": "逐交易日匹配代理可用日不晚于当天的最新报告期",
        "历史代码映射": FUND_CODE_MAP,
        "缺行处理规则": "报告期已覆盖、证券身份明确且已上市的股票，当期无持仓记录时赋零",
        "最终保留变量": [
            "ior_reg",
            "ior_status",
            "ior_report_date",
        ],
        "持股有效公司日数": int(daily["ior_reg"].notna().sum()),
        "持股缺失公司日数": int(daily["ior_reg"].isna().sum()),
        "持股匹配状态统计": status_summary.to_dict("records"),
        "分年度持股匹配统计": annual_summary.to_dict("records"),
    }

    del daily
    frames = iter_panel_batches(summary) if save_full else None
    publish_panel(root, output_path, frames, summary, "panel_file")
    print(f"完成：{output_path}", flush=True)
    return {"output_path": output_path, "summary_path": summary_path, "rows": summary["rows"]}


def read_event_info(event_path: Path, definition: str, top_n: int | None) -> dict:
    """在读取大表之前，逐个检查本批次第二阶段文件与口径。"""
    if not event_path.is_file():
        raise FileNotFoundError(f"缺少第二阶段提示事件表：{event_path}")
    event_summary_path = event_path.with_name("提示事件审计摘要.json")

    if not event_summary_path.is_file():
        raise FileNotFoundError(
            f"缺少第二阶段口径摘要：{event_summary_path}"
        )

    event_info = json.loads(
        event_summary_path.read_text(encoding="utf-8")
    )

    required_fields = {
        "cue_label", "cue_definition", "marketcap_quantile", "industry_top_n",
        "event_path", "rows",
    }
    missing_fields = required_fields - event_info.keys()

    if missing_fields:
        raise ValueError(
            f"第二阶段摘要缺少字段：{sorted(missing_fields)}。"
            "请先用修改后的第二阶段生成对应口径。"
        )

    if event_info["cue_definition"] != definition:
        raise ValueError("事件摘要的提示口径与当前选择不一致。")

    if event_info["industry_top_n"] != top_n:
        raise ValueError("事件摘要的行业名额与当前选择不一致。")

    if definition == "industry_top" and event_info.get("industry_cue_cleaned") is not False:
        raise ValueError("行业排名口径需要提示公司未清洗的事件摘要。")

    if definition == "industry_top":
        # 兼容早期摘要中的简写，统一使用当前未清洗版本的目录名。
        if event_info["cue_label"] not in (event_path.parent.name, f"行业前{top_n}名"):
            raise ValueError(f"事件摘要的口径名称应为「{event_path.parent.name}」。")
        event_info["cue_label"] = event_path.parent.name

    if Path(event_info["event_path"]).resolve() != event_path.resolve():
        raise ValueError("事件摘要对应的事件文件与当前选择不一致。")
    return event_info


def prepare_events(root, base, base_info, event_path, event_info):
    """同一提示口径的事件和衍生变量只构造一次，跨收益和筛样规格复用。"""
    definition = event_info["cue_definition"]
    top_n = event_info["industry_top_n"]
    event_block = stage_root(root) / "3_提示事件与衍生表" / f"{event_path.parent.name}.parquet"
    sources = {
        "base": Path(base_info["file"]["path"]),
        "events": event_path,
        "summary": event_path.with_name("提示事件审计摘要.json"),
    }
    rules = (
        build_events, read_event_table, normalize_stock_code, add_interference_groups,
        by_year_xtile_2, xtile_by_group, add_sue_cue_quantiles, xtile_nq,
        compute_pattern_winsor_limits, winsorize_limits, add_winsor_col,
    )
    inputs = source_versions(sources, rules, cue_column=CUE_COLUMN, definition=definition, top_n=top_n)
    block = cached_block(event_block, inputs)
    if block is None:
        events, limits = build_events(base, event_path, event_info)
        block = save_block(
            root, event_block, events, inputs, base_info["base_key_hash"],
            cue_definition=definition, cue_label=event_info["cue_label"],
            industry_top_n=top_n, cue_column=CUE_COLUMN, winsor_limits=limits,
        )
    return block


def save_batch_index(root, return_definition, spec, results):
    """每个收益和筛样规格单独登记本次批量运行的提示口径。"""
    label = RETURN_SETTINGS[return_definition][0]
    folder = stage_root(root) / FINAL_ROOT_NAME / label
    index_path = folder / f"本次运行结果_筛样规格{spec}.json"
    folder.mkdir(parents=True, exist_ok=True)
    (root / "work").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root / "work") as temp:
        staged_index = Path(temp) / index_path.name
        save_summary(staged_index, {
            "stage": 3,
            "return_definition": return_definition,
            "return_label": label,
            "regression_sample_spec": spec,
            "results": results,
        })
        staged_index.replace(index_path)
    return index_path


def main(
    industry_top_n=None, *, cue_definitions=None, return_definitions=None, sample_specs=None,
) -> dict:
    # 命令行指定任一类提示时，只处理明确选中的口径。
    if cue_definitions is None and industry_top_n is None:
        cue_definitions, industry_top_n = CUE_DEFINITIONS, INDUSTRY_TOP_NS
    if isinstance(industry_top_n, int):
        industry_top_n = (industry_top_n,)
    cues = cue_definitions or ()
    ranks = industry_top_n or ()
    if not isinstance(cues, (tuple, list)) or not isinstance(ranks, (tuple, list)):
        raise ValueError('请用列表或元组填写提示口径，单项例如 ("hs300",) 或 (4,)。')
    if not cues and not ranks:
        raise ValueError("请至少选择一个提示口径或行业名额。")
    if any(cue not in ("size90", "size95", "hs300") for cue in cues):
        raise ValueError("非行业提示口径可选 size90、size95、hs300。")
    if any(type(n) is not int or n < 1 for n in ranks):
        raise ValueError("行业名额必须为正整数。")
    definitions = [(cue, None) for cue in dict.fromkeys(cues)]
    definitions.extend(("industry_top", n) for n in dict.fromkeys(ranks))

    if return_definitions is None:
        return_definitions = RETURN_DEFINITIONS
    if sample_specs is None:
        sample_specs = SAMPLE_SPECS
    selections = (
        return_definitions, sample_specs, KEEP_CUE_DEFINITIONS,
        KEEP_INDUSTRY_TOP_NS, KEEP_RETURN_DEFINITIONS, KEEP_SAMPLE_SPECS,
    )
    if any(not isinstance(items, (tuple, list)) for items in selections):
        raise ValueError('请用列表或元组填写运行和保留清单，单项例如 ("official_labels",) 或 (5,)。')
    if not return_definitions or not sample_specs:
        raise ValueError("请至少选择一种收益口径和一种筛样规格。")
    if any(name not in RETURN_SETTINGS for name in (*return_definitions, *KEEP_RETURN_DEFINITIONS)):
        raise ValueError(f"收益口径须选自：{tuple(RETURN_SETTINGS)}。")
    for spec in (*sample_specs, *KEEP_SAMPLE_SPECS):
        if type(spec) is not int or spec not in (5, 6):
            raise ValueError("筛样规格只能选5或6。")
    if any(cue not in ("size90", "size95", "hs300") for cue in KEEP_CUE_DEFINITIONS):
        raise ValueError("请检查独立面板的非行业提示口径。")
    if any(type(n) is not int or n < 1 for n in KEEP_INDUSTRY_TOP_NS):
        raise ValueError("独立面板的行业名额必须为正整数。")

    # 先核对全部任务所需的文件，避免缺一份输入时已开始构造其他组合。
    root = find_root()
    paths = build_stage_paths(root)
    event_root = stage_root(root) / EVENT_ROOT_NAME
    event_inputs = {}
    for definition, top_n in definitions:
        folder = f"行业前{top_n}名_提示公司未清洗" if top_n is not None else definition
        event_path = event_root / folder / "提示事件.csv"
        event_inputs[event_path] = read_event_info(event_path, definition, top_n)

    return_inputs = {}
    for name in dict.fromkeys(return_definitions):
        return_inputs[name] = build_return_paths(root, name)
        for path in return_inputs[name].values():
            if not path.is_file():
                raise FileNotFoundError(f"缺少{name}的上游收益：{path}")

    # 共享数据按各自口径构造一次。后续组合阶段只传递文件信息，逐批读取数据。
    base, base_info = prepare_base(root, paths)
    return_blocks = {}
    for name, sources in return_inputs.items():
        return_blocks[name] = prepare_returns(root, base, base_info, name, sources)
    base_keys = base[[*DAY_KEYS, "Trddt", "year"]]
    del base
    event_blocks = {}
    for event_path, event_info in event_inputs.items():
        event_blocks[event_path] = prepare_events(root, base_keys, base_info, event_path, event_info)
    del base_keys

    results = []
    index_paths = []
    for name, return_block in return_blocks.items():
        panel_paths = {**paths, **return_inputs[name]}
        for spec in dict.fromkeys(sample_specs):
            batch = []
            for event_path, event_info in event_inputs.items():
                blocks = {
                    "base": base_info,
                    "returns": return_block,
                    "events": event_blocks[event_path],
                }
                result = write_final_panel(
                    root, panel_paths, event_path, event_info, blocks, spec,
                )
                batch.append({
                    "cue_definition": event_info["cue_definition"],
                    "cue_label": event_info["cue_label"],
                    "industry_top_n": event_info["industry_top_n"],
                    "return_definition": name,
                    "return_label": RETURN_SETTINGS[name][0],
                    "regression_sample_spec": spec,
                    **result,
                })
            results.extend(batch)
            if len(batch) > 1:
                index_paths.append(save_batch_index(root, name, spec, batch))

    return {
        "results": results,
        "index_path": index_paths[0] if len(index_paths) == 1 else None,
        "index_paths": index_paths,
    }


if __name__ == "__main__":
    args = parse_args()
    main(
        industry_top_n=args.industry_top_n,
        cue_definitions=args.cue_definition,
        return_definitions=args.return_definition,
        sample_specs=args.sample_spec,
    )
