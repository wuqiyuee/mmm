"""第三阶段：把统一提示事件表合并到日度面板并生成最终回归面板。

各口径按同一顺序处理日度基础面板、自身公告和公司事件、新闻、提示事件、
特征调整收益、干扰和盈余惊喜分组、缩尾、基准样本筛选及未来提示变量。

参数、输出路径及筛样规格沿用三阶段设计，主提示资格由第二阶段确定。
使用标签收益时，用 --industry-top-n 指定5、6、7或8，只合并所选行业排名口径的面板。
用 --return-definition 选择因子收益时，默认生成市值90分位面板，
指定 --industry-top-n 5 时生成行业前5名面板。口径名带 _car 时使用累计异常收益。

CSMAR（国泰安数据库）的Annodt（公告日期）只在非交易日映射至下一交易日。
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


START_YEAR = 2005
END_YEAR = 2025
REGRESSION_SAMPLE_SPEC = 5
SINGLE_RUN_TOP_NS = (5, 6, 7, 8)  # 标签收益支持单独运行的行业排名口径
FACTOR_INDUSTRY_TOP_N = 5
CHUNK_SIZE = 250_000
STAGE_ROOT_NAME = "三阶段合并_提示公司原始市值"
EVENT_ROOT_NAME = "提示事件"

# 是否合入被提示公司的公募基金持股比例。
INCLUDE_FUND_OWNERSHIP = False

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


# 本次使用的被解释变量口径。
RETURN_DEFINITION = "self_built_labels"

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
CUE_COLUMN = "quarterLag1size90plus"
BASELINE_HORIZONS = (1, 10)  # 两日和十一日窗口共同决定基准样本。

# 直接运行时，命令行参数覆盖顶部默认设置。
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="按选定的被解释变量口径、筛样规格和提示口径生成最终面板。"
    )

    parser.add_argument(
        "--return-definition",
        choices=tuple(RETURN_SETTINGS),
        default=RETURN_DEFINITION,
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
        default=REGRESSION_SAMPLE_SPEC,
        help="合并阶段的回归样本筛选规格。",
    )

    parser.add_argument(
        "--industry-top-n",
        type=int,
        choices=SINGLE_RUN_TOP_NS,
        help="只生成指定行业排名口径的面板。因子收益可选5，标签收益可选5、6、7或8。",
    )

    parser.add_argument(
        "--include-fund-ownership",
        action="store_true",
        default=INCLUDE_FUND_OWNERSHIP,
        help="合入公募基金持股变量，输出到独立的含公募持股面板目录。",
    )

    cli_args = parser.parse_args()

    RETURN_DEFINITION = cli_args.return_definition
    REGRESSION_SAMPLE_SPEC = cli_args.sample_spec
    INCLUDE_FUND_OWNERSHIP = cli_args.include_fund_ownership


FINAL_ROOT_NAME = (
    "最终面板_含公募持股"
    if INCLUDE_FUND_OWNERSHIP
    else "最终面板"
)
if RETURN_DEFINITION not in RETURN_SETTINGS:
    raise ValueError(f"无法识别被解释变量口径：{RETURN_DEFINITION}")

RETURN_LABEL, RETURN_FILE, FACTOR_MODEL, FACTOR_RETURN_MEASURE = RETURN_SETTINGS[RETURN_DEFINITION]



def find_root() -> Path:
    for folder in Path(__file__).resolve().parents:
        if (folder / "AGENTS.md").is_file() and (folder / "中间结果").is_dir():
            return folder
    raise FileNotFoundError("找不到包含AGENTS.md和中间结果的项目根目录。")


def build_stage_paths(root: Path) -> dict:
    """列出第三阶段直接读取的正式数据文件。"""
    paths = {
        "TRD_Dalyr_DGTW_path": root / "中间结果/01_清洗后样本/DGTW构建用个股日度面板.csv",
        "eligibility_path": root / "中间结果/01_清洗后样本/基础清洗后个股日度样本索引_td.csv",
        "calendar_path": root / "中间结果/01_清洗后样本/市场交易日历_td.csv",
        "IAR_Rept_path": root / "input/CSMAR/年、中、季报基本情况文件1990-12-31至2026-06-30/IAR_Rept.csv",
        "performance_forecast_controls_path": root / "中间结果/02_变量构造结果/5公司公告事件/业绩预告快报控制变量_公告日期口径.csv",
        "other_event_controls_path": root / "中间结果/02_变量构造结果/5公司公告事件/专题研究事件控制变量_公告日期口径.csv",
        "AES_AEV_controls_path": root / "中间结果/02_变量构造结果/3分段新闻_AES_AEV/DATAGO_分段新闻_真实交易日控制变量.csv",
    }

    if INCLUDE_FUND_OWNERSHIP:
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

    if FACTOR_MODEL is None:
        paths["adjusted_return_path"] = (
            root / "中间结果/02_变量构造结果/1DGTW特征调整收益率" / RETURN_FILE
        )
    else:
        factor_dir = root / "中间结果/02_变量构造结果/因子调整收益率"
        factor_filename = f"{RETURN_FILE}三因子和五因子调整收益"
        paths["adjusted_return_path"] = factor_dir / f"{factor_filename}_两日和十一日.csv"
        full_window_suffix = "CAR_50窗" if FACTOR_RETURN_MEASURE == "car" else "50窗"
        paths["factor_full_return_path"] = factor_dir / f"{factor_filename}_{full_window_suffix}.csv.gz"
    return paths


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


def union_pipe_values(values):
    """合并以竖线分隔的来源标识，去重后按升序保留。"""
    tokens = set()
    for value in values.dropna():
        tokens.update(token for token in str(value).split("|") if token)
    return "|".join(sorted(tokens))


def sue_denominator_agg_specs():
    """返回三种 SUE 的非缺失 cue 数量和市值加总规则。"""
    specs = {}
    for sue_id in [1, 2, 3]:
        specs[f"sumSue{sue_id}ValidCueCountLag1S90p"] = (
            f"validSue{sue_id}CueLag1S90p",
            "sum",
        )
        specs[f"sumSue{sue_id}ValidCueMarketCapLag1S90p"] = (
            f"validSue{sue_id}CueMarketCapLag1S90p",
            "sum",
        )
    return specs


def build_pattern_cue_agg_specs(data_columns):
    """根据输入字段，构造求和与最大值聚合规则。"""

    agg_dict = {
        # 所选主组和三个真实市值辅助组的提示数量。
        "nrCuesLag1S90p": ("quarterLag1size90plus", "sum"),
        "nrCuesLag1S5090": ("quarterLag1size50_90", "sum"),
        "nrCuesLag1S1050": ("quarterLag1size10_50", "sum"),
        "nrCuesLag1S10m": ("quarterLag1size10minus", "sum"),

        # 盈余惊喜的等权分子。
        "sumSue1Lag1S90p": ("sue1Lag1S90p", "sum"),
        "sumSue2Lag1S90p": ("sue2Lag1S90p", "sum"),
        "sumSue3Lag1S90p": ("sue3Lag1S90p", "sum"),

        # 盈余惊喜的市值加权分子。
        "sumSue1Lag1XmarketCapS90p": (
            "sue1Lag1XmarketCapS90p", "sum"
        ),
        "sumSue2Lag1XmarketCapS90p": (
            "sue2Lag1XmarketCapS90p", "sum"
        ),
        "sumSue3Lag1XmarketCapS90p": (
            "sue3Lag1XmarketCapS90p", "sum"
        ),

        # 市值分母。
        "sumMarketCap_Minus3Lag1S90p": (
            "marketCap_Minus3Lag1S90p", "sum"
        ),
        "sumMarketCap_Minus3Lag1S5090": (
            "marketCap_Minus3Lag1S5090", "sum"
        ),

        # 历史共同公告数量的等权分子。
        "sumNrFirmsAnnLag1S90p": (
            "nrFirmsAnnLag1S90p", "sum"
        ),
        "sumNrFirmsAnnLag1S5090": (
            "nrFirmsAnnLag1S5090", "sum"
        ),

        # 历史共同公告数量的市值加权分子。
        "sumNrFirmsAnnLag1XmarketCapS90p": (
            "nrFirmsAnnLag1XmarketCapS90p", "sum"
        ),
        "sumNrFirmsAnnLag1XmarketCapS5090": (
            "nrFirmsAnnLag1XmarketCapS5090", "sum"
        ),
    }

    # 加入三种盈余惊喜各自的有效提示数量和有效市值。
    agg_dict.update(sue_denominator_agg_specs())

    # 所选主提示的实际报告来源及来源专属盈余惊喜，供后续核查。
    agg_dict["cueReportSourcesLag1S90p"] = (
        "lag1CueReportSourcesS90p", union_pipe_values
    )
    for anchor in ["Annual", "Q1"]:
        flag = f"lag1{anchor}Anchorsize90plus"
        agg_dict[f"nrCuesLag1{anchor}S90p"] = (flag, "sum")
        for sue_id in [1, 2, 3]:
            prefix = f"sue{sue_id}{anchor}Anchor"
            agg_dict[f"sumSue{sue_id}{anchor}AnchorLag1S90p"] = (
                f"{prefix}Lag1S90p", "sum"
            )
            agg_dict[f"sumSue{sue_id}{anchor}AnchorValidCueLag1S90p"] = (
                f"{prefix}ValidCueLag1S90p", "sum"
            )

    max_cols = [
        # 基础提示标记。
        "quarterLag1size90plus",
        "quarterLag1size50_90",
        "quarterLag1size10_50",
        "quarterLag1size10minus",
        "lag1AnnualAnchorsize90plus",
        "lag1Q1Anchorsize90plus",

        # 历史注意力和成交量标记。
        "lag1hiAEVsize90plus",
        "lag1hiavolsize90plus",
        "lag1hiavolSsize90plus",
        "lag1hiAEVsize50_90",
        "lag1hiavolsize50_90",
        "lag1hiavolSsize50_90",

        # 历史高绝对盈余惊喜。
        "lag1hi_sue1_abssize90plus",
        "lag1hi_sue2_abssize90plus",
        "lag1hi_sue3_abssize90plus",
        "lag1hi_sue1_abssize50_90",
        "lag1hi_sue2_abssize50_90",
        "lag1hi_sue3_abssize50_90",

        # 历史双方正向盈余惊喜。
        "lag1sue1possize90plus",
        "lag1sue2possize90plus",
        "lag1sue3possize90plus",
        "lag1sue1possize50_90",
        "lag1sue2possize50_90",
        "lag1sue3possize50_90",

        # 历史双方负向盈余惊喜。
        "lag1sue1negsize90plus",
        "lag1sue2negsize90plus",
        "lag1sue3negsize90plus",
        "lag1sue1negsize50_90",
        "lag1sue2negsize50_90",
        "lag1sue3negsize50_90",

        # 历史双方极端正向盈余惊喜。
        "lag1hi_sue1_possize90plus",
        "lag1hi_sue2_possize90plus",
        "lag1hi_sue3_possize90plus",
        "lag1hi_sue1_possize50_90",
        "lag1hi_sue2_possize50_90",
        "lag1hi_sue3_possize50_90",

        # 历史双方极端负向盈余惊喜。
        "lag1hi_sue1_negsize90plus",
        "lag1hi_sue2_negsize90plus",
        "lag1hi_sue3_negsize90plus",
        "lag1hi_sue1_negsize50_90",
        "lag1hi_sue2_negsize50_90",
        "lag1hi_sue3_negsize50_90",

        # 历史价格异动，具体口径由配置决定。
        "lag1topMoversize90plus",
        "lag1topMoversize50_90",
    ]

    for col in max_cols:
        if col in data_columns:
            agg_dict[col] = (col, "max")

    return agg_dict


def load_pattern_daily_panel(daily_panel_path):
    """读取个股日度面板，标准化股票代码并重命名收益变量。"""

    forward_return_cols = [
        f"raw_ret_t_t{i}"
        for i in range(1, 51)
    ]

    base_return_cols = [
        "raw_ret_tm3",
        "raw_ret_tm2",
        "raw_ret_tm1",
        "raw_ret_t",
    ]

    daily_panel = pd.read_csv(
        daily_panel_path,
        encoding="utf-8",
        usecols=(
            [
                "Stkcd",
                "td",
                "Trddt",
                "Filling",
                "year",
                "mktcap_tm3",
            ]
            + base_return_cols
            + forward_return_cols
        ),
        dtype=(
            {
                "Stkcd": "string",
                "td": "int32",
                "Filling": "float32",
                "year": "float32",
                "mktcap_tm3": "float32",
            }
            | {
                column: "float32"
                for column in base_return_cols + forward_return_cols
            }
        ),
        parse_dates=["Trddt"],
    )

    daily_panel["Stkcd"] = (
        daily_panel["Stkcd"]
        .apply(normalize_stock_code)
    )

    # 日度面板在后续全部按被提示公司命名。
    daily_panel = (
        daily_panel
        .rename(columns={"Stkcd": "StkcdRecall"})
        .drop(columns=["IndustryCode"], errors="ignore")
    )

    raw_return_rename = {
        "raw_ret_tm3": "return_tm3_Recall",
        "raw_ret_tm2": "return_tm2_Recall",
        "raw_ret_tm1": "return_tm1_Recall",
        "raw_ret_t": "return_t_Recall",
    }

    raw_return_rename.update({
        f"raw_ret_t_t{i}": f"return_t_tp{i}_Recall"
        for i in range(1, 51)
    })

    daily_panel = daily_panel.rename(
        columns=raw_return_rename
    )

    return daily_panel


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


def merge_pattern_cue_events(
    daily_panel,
    cue_events_path,
    cue_events=None,
):
    """合并提示事件指标，保持被提示公司与交易日层面的行粒度。"""

    # 传入事件表时直接使用；未传入时读取已保存文件。
    if cue_events is None:
        cue_panel = pd.read_csv(
            cue_events_path,
            encoding="utf-8-sig",
            parse_dates=["date"],
            dtype={"StkcdRecall": "string"},
        )
        cue_panel["StkcdRecall"] = (
            cue_panel["StkcdRecall"]
            .apply(normalize_stock_code)
        )

        # 从已保存的沪深300事件表读取时，恢复内部计算列名。
        # 以季度关系或历史机制开头的列使用规模后缀，其余汇总列使用主组后缀。
        if "cueDefinition" in cue_panel.columns:
            definitions = cue_panel["cueDefinition"].dropna().unique()
            if len(definitions) != 1 or definitions[0] not in {"size90", "hs300"}:
                raise ValueError("提示事件表没有唯一、有效的提示口径标记。")
            if definitions[0] == "hs300":
                rename_columns = {}
                for col in cue_panel.columns:
                    if "HS300" in col:
                        suffix = "size90plus" if col.startswith(("quarterLag", "lag")) else "S90p"
                        rename_columns[col] = col.replace("HS300", suffix)
                cue_panel = cue_panel.rename(columns=rename_columns)
    else:
        cue_panel = cue_events.copy()

    daily_panel["Trddt"] = pd.to_datetime(
        daily_panel["Trddt"]
    )
    cue_panel["date"] = pd.to_datetime(
        cue_panel["date"]
    )

    # 检查日度主面板唯一性。
    duplicate_main = daily_panel.duplicated(
        ["StkcdRecall", "Trddt"]
    ).sum()

    print("日度主面板重复键数量：", duplicate_main)

    if duplicate_main != 0:
        raise ValueError(
            "日度主面板在被提示公司与交易日层面不唯一。"
        )

    # 检查聚合事件表唯一性。
    duplicate_cue = cue_panel.duplicated(
        ["StkcdRecall", "date"]
    ).sum()

    print("提示事件表重复键数量：", duplicate_cue)

    if duplicate_cue != 0:
        raise ValueError(
            "提示事件表在被提示公司与事件交易日层面不唯一。"
        )

    print("提示事件表记录数：", len(cue_panel))

    daily_panel = daily_panel.merge(
        cue_panel,
        left_on=["StkcdRecall", "Trddt"],
        right_on=["StkcdRecall", "date"],
        how="left",
        validate="one_to_one",
    )

    matched_cue_count = (
        daily_panel["date"].notna().sum()
    )

    print(
        "能匹配到日度主面板的事件表记录数：",
        matched_cue_count,
    )
    print(
        "无法匹配到日度主面板的事件表记录数：",
        len(cue_panel) - matched_cue_count,
    )

    del cue_panel

    # 主面板已有交易日期，删除合并带入的日期别名。
    daily_panel = daily_panel.drop(
        columns=["date"],
        errors="ignore",
    )

    print("合并提示事件后的表结构：", daily_panel.shape)
    print(
        "合并后被提示公司与交易日重复键数量：",
        daily_panel.duplicated(
            ["StkcdRecall", "Trddt"]
        ).sum(),
    )

    return daily_panel


def fill_pattern_cue_indicators(daily_panel):
    """将提示标记和提示数量的缺失填0，保留连续指标的缺失。"""

    # 当前聚合规则中的最大值项，全部是0/1提示标记。
    # 复用同一份清单，且只处理当前表中已有的列。
    agg_specs = build_pattern_cue_agg_specs(
        daily_panel.columns
    )

    cue_dummy_cols = [
        col
        for col, (_, aggregation) in agg_specs.items()
        if aggregation == "max"
    ]

    daily_panel[cue_dummy_cols] = (
        daily_panel[cue_dummy_cols]
        .fillna(0)
        .astype("int8")
    )

    print("提示标记缺失值已设为0")
    print(
        daily_panel[cue_dummy_cols]
        .sum()
        .sort_values(ascending=False)
        .head(20)
    )

    cue_count_cols = [
        "nrCuesLag1S90p",
        "nrCuesLag1S5090",
        "nrCuesLag1S1050",
        "nrCuesLag1S10m",
        "nrCuesLag1AnnualS90p",
        "nrCuesLag1Q1S90p",
    ]

    cue_count_cols = [
        col for col in cue_count_cols
        if col in daily_panel.columns
    ]

    daily_panel[cue_count_cols] = (
        daily_panel[cue_count_cols]
        .fillna(0)
    )
    if "cueReportSourcesLag1S90p" in daily_panel.columns:
        daily_panel["cueReportSourcesLag1S90p"] = (
            daily_panel["cueReportSourcesLag1S90p"].fillna("")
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

    adjusted_returns = pd.read_csv(
        adjusted_return_path,
        encoding="utf-8-sig",
        dtype=(
            {
                "Stkcd": "string",
                "portfolioNumber": "float32",
            }
            | {
                column: "float32"
                for column in (
                    base_return_cols + forward_return_cols
                )
            }
        ),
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

    adjusted_returns = adjusted_returns.rename(
        columns=return_rename
    )

    keep_adj_cols = (
        ["StkcdRecall", "Trddt", "portfolioNumber"]
        + [
            col for col in adjusted_returns.columns
            if col.startswith("chAdjreturn_")
        ]
    )

    adjusted_returns = (
        adjusted_returns[keep_adj_cols].copy()
    )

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


def prepare_pattern_baseline_inputs(daily_panel, winsor_limits):
    """准备基准回归所需的缩尾因变量和季度标识，并整理表结构。"""

    if winsor_limits:
        print("[基准变量] 开始生成两个基准因变量的缩尾列。", flush=True)
    # 使用已经算好的阈值，先生成两个基准因变量的缩尾列。
    for col in [
        "chAdjreturn_t_tp1_Recall",
        "chAdjreturn_t_tp10_Recall",
    ]:
        if col in winsor_limits:
            add_winsor_col(
                df=daily_panel,
                col=col,
                winsor_limits=winsor_limits,
            )

    print("[基准变量] 开始生成季度标识。", flush=True)
    # 生成日历季度和年度—季度固定效应标识。
    daily_panel["quarter"] = daily_panel["Trddt"].dt.quarter
    daily_panel["yearQuarter"] = (
        daily_panel["Trddt"].dt.to_period("Q")
    )
    print("[基准变量] 季度及年度季度标识生成完成。", flush=True)

    print(
        "[基准变量] 基准变量准备完成，整表整理将在样本筛选后进行。",
        flush=True,
    )

    return daily_panel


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


# 两轮基准回归共用提示变量、自身公告窗口、其他公告及新闻控制变量。
BASELINE_RHS = (
    [CUE_COLUMN]
    + [f"ownEA_tm{i}" for i in range(10, 0, -1)]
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


def add_remaining_pattern_winsor_cols(
    daily_panel,
    winsor_source_cols,
    winsor_limits,
):
    """使用筛选前计算的阈值，补生成其余缩尾列。"""

    print("基准样本筛选后补生成其余缩尾变量......", flush=True)

    for col in winsor_source_cols:
        w_col = f"{col}_w"

        if (
            col in daily_panel.columns
            and w_col not in daily_panel.columns
        ):
            add_winsor_col(
                df=daily_panel,
                col=col,
                winsor_limits=winsor_limits,
            )

    print(
        "最终同时进入两个基准回归的样本量：",
        len(daily_panel),
    )
    print(
        "最终提示事件数量：",
        daily_panel["quarterLag1size90plus"].sum(),
    )

    return daily_panel


def add_future_pattern_cue_flags(daily_panel):
    """根据筛选后保留的基准提示事件，生成未来十个交易日标记。"""

    # 检查被提示公司与交易日序号的组合是否唯一。
    duplicate_count = daily_panel.duplicated(
        ["StkcdRecall", "td"]
    ).sum()

    print(
        "构造未来提示标记前的重复记录数：",
        duplicate_count,
    )

    if duplicate_count != 0:
        raise ValueError(
            "被提示公司与交易日序号的组合不唯一，"
            "不能构造未来提示标记。"
        )

    # 提取最终基准样本中保留的提示事件日。
    cue_days = (
        daily_panel.loc[
            daily_panel["quarterLag1size90plus"].eq(1),
            ["StkcdRecall", "td"],
        ]
        .drop_duplicates()
        .copy()
    )

    print("基准提示事件数：", len(cue_days))

    for i in range(1, 11):
        # 将事件日序号减去偏移量，匹配到事件发生前的日期。
        future_cue = cue_days.copy()
        future_cue["td"] = future_cue["td"] - i

        future_cue = (
            future_cue
            .drop_duplicates(["StkcdRecall", "td"])
            .assign(**{f"cue_tp{i}": 1})
        )

        daily_panel = daily_panel.merge(
            future_cue,
            on=["StkcdRecall", "td"],
            how="left",
            validate="1:1",
        )

        daily_panel[f"cue_tp{i}"] = (
            daily_panel[f"cue_tp{i}"]
            .fillna(0)
            .astype("int8")
        )

    print("未来提示事件标记生成完成。")
    print(
        daily_panel[
            [f"cue_tp{i}" for i in range(1, 11)]
        ].sum()
    )

    return daily_panel


def clean_pattern_final_columns(daily_panel):
    """确认核心原始收益率列齐全，再删除最终输出不需要的中间列。"""

    expected_return_cols = (
        [
            "return_tm3_Recall",
            "return_tm2_Recall",
            "return_tm1_Recall",
            "return_t_Recall",
        ]
        + [
            f"return_t_tp{i}_Recall"
            for i in range(1, 51)
        ]
    )

    missing_return_cols = [
        col
        for col in expected_return_cols
        if col not in daily_panel.columns
    ]

    if missing_return_cols:
        raise ValueError(
            "请先完成核心原始收益率列的重命名，再清理辅助列。"
            f" 当前缺少：{missing_return_cols[:10]}"
        )

    drop_cols_final = [
        # 新闻水平指标，最终保留四个新闻变化控制变量。
        "AES",
        "AEV",

        # 规模和干扰分组的中间列，最终保留对应标记。
        "marketCap_Minus3_Recall_medGr",
        "interferenceGroupEWLag1S90p",
        "interferenceGroupEWLag1S5090",
        "interferenceGroupVWLag1S90p",
        "interferenceGroupVWLag1S5090",

        # 日度面板和特征调整收益率构造中的辅助字段。
        "ret",
        "retn",
        "Markettype",
        "size",
        "sizew",
        "trade_days_1m",
        "trade_days_1y",
        "mktcap_tm3",
        "float_mktcap_tm3",
        "mktcap_tm3_valid",
        "float_mktcap_tm3_valid",
        "portfolioNumber",
    ]

    # 删除原始收益率旧前缀下剩余的辅助字段。
    drop_cols_final += [
        col
        for col in daily_panel.columns
        if col.startswith("raw_ret_")
    ]

    drop_cols_final = list(dict.fromkeys(drop_cols_final))

    drop_cols_existing = [
        col
        for col in drop_cols_final
        if col in daily_panel.columns
    ]

    print("最终输出前删除中间变量数量：", len(drop_cols_existing))
    print(drop_cols_existing)

    return daily_panel.drop(columns=drop_cols_existing)


def read_event_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"缺少第二阶段提示事件表：{path}")
    events = pd.read_csv(
        path,
        encoding="utf-8-sig",
        usecols=["StkcdRecall", "date", CUE_COLUMN] if FACTOR_MODEL is not None else None,
        parse_dates=["date"],
        dtype={"StkcdRecall": "string"},
    )
    events["StkcdRecall"] = events["StkcdRecall"].apply(normalize_stock_code)
    key = ["StkcdRecall", "date"]
    if events.duplicated(key).any():
        raise ValueError(f"提示事件表在被提示公司×事件日层面重复：{path}")
    return events


def load_recalled_daily_panel(root: Path, paths: dict) -> pd.DataFrame:
    # 因子收益面板直接从基础公司日起步，后面用两窗表检查覆盖。
    base_columns = ["Stkcd", "td", "Trddt"]
    if FACTOR_MODEL is not None:
        base_columns.append("Filling")
    base_path = paths["eligibility_path"]
    base_parts = []
    for chunk in pd.read_csv(
        base_path,
        usecols=base_columns,
        dtype={"Stkcd": "string"},
        parse_dates=["Trddt"],
        chunksize=CHUNK_SIZE,
        encoding="utf-8-sig",
    ):
        selected = chunk.loc[
            chunk["Trddt"].dt.year.between(START_YEAR, END_YEAR),
            base_columns,
        ].copy()
        if not selected.empty:
            base_parts.append(selected)
    if not base_parts:
        raise ValueError("指定年份没有被提示公司基础样本记录。")
    base = pd.concat(base_parts, ignore_index=True)
    base["StkcdRecall"] = base["Stkcd"].apply(normalize_stock_code)
    base = base.drop(columns=["Stkcd"])
    if base.duplicated(["StkcdRecall", "td"]).any():
        raise ValueError("被提示公司基础样本索引的公司日键重复。")
    if FACTOR_MODEL is None:
        daily = load_pattern_daily_panel(paths["TRD_Dalyr_DGTW_path"]).merge(
            base,
            on=["StkcdRecall", "td", "Trddt"],
            how="inner",
            validate="1:1",
        )
    else:
        daily = base
    del base, base_parts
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
    return daily


def add_final_panel_features(
    daily: pd.DataFrame,
    events: pd.DataFrame,
    event_path: Path,
    paths: dict,
    definition: str,
) -> pd.DataFrame:
    """按原文顺序把提示事件和最终回归变量加入日度面板。"""
    daily = merge_pattern_cue_events(
        daily_panel=daily,
        cue_events_path=event_path,
        cue_events=events,
    )
    daily = fill_pattern_cue_indicators(daily)
    if FACTOR_MODEL is not None:
        # 表2和图2只需要提示、控制和因子调整收益，先用两窗筛基准样本。
        daily = daily[[*RECALL_DATE_KEYS, "Filling", *BASELINE_RHS]].copy()
        daily = merge_factor_baseline_returns(
            daily, paths["adjusted_return_path"], FACTOR_MODEL, FACTOR_RETURN_MEASURE,
        )
        daily = prepare_pattern_baseline_inputs(daily, winsor_limits={})
        daily = filter_pattern_baseline_sample(daily, regression_sample_spec=REGRESSION_SAMPLE_SPEC)
        if daily.empty:
            raise ValueError(f"{definition}筛样后没有观测。")
        return daily.drop(columns=["quarter", "yearQuarter"]).sort_values(
            RECALL_DATE_KEYS, ignore_index=True,
        )

    daily = merge_adjusted_returns(
        daily_panel=daily,
        adjusted_return_path=paths["adjusted_return_path"],
    )
    daily = add_interference_groups(daily)
    daily = add_sue_cue_quantiles(daily)
    daily = add_recalled_firm_size_group(daily)# 按年分大小公司；注意 t-3 市值缺失行在 smallFirm 中会被置 0，表 4 筛大公司组时须额外排除市值缺失
    winsor_limits, winsor_source_cols = compute_pattern_winsor_limits(
        daily_panel=daily,
        p=0.01,
    )#  1% 缩尾
    daily = prepare_pattern_baseline_inputs(
        daily_panel=daily,
        winsor_limits=winsor_limits,
    )
    daily = filter_pattern_baseline_sample(
        daily_panel=daily,
        regression_sample_spec=REGRESSION_SAMPLE_SPEC,
    )# 依次用[t,t+1]和[t,t+10]跑两轮筛样：要求因变量+28项控制/提示+固定效应与聚类列非缺失且有限，再递归删单例（规格5查公司×年季，规格6另查日期）
    if daily.empty:
        raise ValueError(f"{definition}筛样后没有观测。")
    daily = daily.sort_values(["StkcdRecall", "Trddt"]).reset_index(drop=True)
    daily = add_remaining_pattern_winsor_cols(
        daily_panel=daily,
        winsor_source_cols=winsor_source_cols,
        winsor_limits=winsor_limits,
    )
    daily = add_future_pattern_cue_flags(daily)
    daily = clean_pattern_final_columns(daily)
    return daily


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

    # 3. 提取最终面板的唯一交易日。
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

def write_factor_panel(daily, factor_path, output_path, model, measure):
    """逐块补入50窗收益，核对两窗锚点，并按筛样后的公司日顺序写出。"""
    column_names = {
        f"{model}_{measure}_t{h}_w": f"chAdjreturn_t_tp{h}_Recall_w"
        for h in range(1, 51)
    }
    anchor_columns = [f"{model}_{measure}_t{h}_w" for h in BASELINE_HORIZONS]
    baseline_columns = [column_names[column] for column in anchor_columns]
    non_return_columns = [column for column in daily if column not in baseline_columns]
    daily_keys = pd.MultiIndex.from_frame(daily[RECALL_DATE_KEYS])
    rows_written = 0  # 下一批应当匹配到筛样后面板的起始行位置。

    print(f"读取50窗因子收益并写出最终面板：{factor_path}", flush=True)
    with pd.read_csv(
        factor_path,
        encoding="utf-8-sig",
        usecols=[*RECALL_DATE_KEYS, *column_names],
        dtype={"StkcdRecall": "string", **dict.fromkeys(column_names, "float32")},
        parse_dates=["Trddt"],
        chunksize=CHUNK_SIZE,
    ) as chunks, output_path.open("w", encoding="utf-8-sig", newline="") as output:
        for chunk in chunks:
            positions = daily_keys.get_indexer(pd.MultiIndex.from_frame(chunk[RECALL_DATE_KEYS]))
            matched = positions >= 0
            end = rows_written + int(matched.sum())
            if end == rows_written:
                continue
            if not np.array_equal(positions[matched], np.arange(rows_written, end)):
                raise ValueError("50窗因子收益表的回归公司日有缺失、重复或排序错误。")

            baseline = daily.iloc[rows_written:end]
            long_returns = chunk.loc[matched, list(column_names)].reset_index(drop=True)
            if np.isinf(long_returns.to_numpy()).any():
                raise ValueError("50窗因子收益表存在无穷值。")
            # 两窗和50窗的累计计算及读入精度可有浮点舍入差异。
            if not np.allclose(
                long_returns[anchor_columns].to_numpy(), baseline[baseline_columns].to_numpy(),
                rtol=1e-6, atol=1e-8,
            ):
                raise ValueError("两窗与50窗因子收益的第1窗或第10窗不一致。")
            long_returns = long_returns.rename(columns=column_names)
            long_returns[baseline_columns] = baseline[baseline_columns].to_numpy()
            block = pd.concat([
                baseline[non_return_columns].reset_index(drop=True), long_returns,
            ], axis=1)
            block.to_csv(
                output, index=False, header=(rows_written == 0), date_format="%Y-%m-%d",
            )
            if end // 1_000_000 > rows_written // 1_000_000 or end == len(daily):
                print(f"已写出 {end:,}/{len(daily):,} 个回归公司日。", flush=True)
            rows_written = end

    if rows_written != len(daily):
        raise ValueError(f"50窗因子收益表仅匹配 {rows_written:,}/{len(daily):,} 个回归公司日。")


def write_final_panel(
    root: Path,
    daily: pd.DataFrame,
    event_path: Path,
    definition: str,
    top_n: int | None,
    paths: dict,
    event_info: dict,
    event_summary_path: Path,
) -> dict:
    """按提示口径和被解释变量口径保存最终面板及摘要。"""
    daily = daily.copy()
    daily["cueDefinition"] = definition
    if FACTOR_MODEL is None:
        daily["industryTopN"] = int(top_n) if top_n is not None else pd.NA

    if definition == "industry_top":
        label = f"行业前{top_n}名_提示公司未清洗"
    else:
        label = definition

    folder = (
        stage_root(root)
        / FINAL_ROOT_NAME
        / label
        / RETURN_LABEL
    )
    folder.mkdir(parents=True, exist_ok=True)

    output_path = folder / (
        f"最终回归面板_筛样规格{REGRESSION_SAMPLE_SPEC}.csv"
    )
    summary_path = output_path.with_suffix(".json")

    summary = {
        "stage": 3,
        "include_fund_ownership": INCLUDE_FUND_OWNERSHIP,
        "cue_definition": definition,
        "cue_label": event_info["cue_label"],
        "marketcap_quantile": event_info["marketcap_quantile"],
        "industry_top_n": top_n,
        "industry_cue_cleaned": event_info.get("industry_cue_cleaned"),
        "start_year": START_YEAR,
        "end_year": END_YEAR,
        "cue_column": CUE_COLUMN,
        "return_definition": RETURN_DEFINITION,
        "return_label": RETURN_LABEL,
        "return_source_path": str(paths["adjusted_return_path"]),
        "regression_sample_spec": REGRESSION_SAMPLE_SPEC,
        "grain": "StkcdRecall × Trddt",
        "rows": int(len(daily)),
        "firms": int(daily["StkcdRecall"].nunique()),
        "key_duplicate_count": int(
            daily.duplicated(["StkcdRecall", "Trddt"]).sum()
        ),
        "event_path": str(event_path),
        "event_summary_path": str(event_summary_path),
        "output_path": str(output_path),
    }

    # 含公募持股模式禁止覆盖已有正式面板或摘要。
    if INCLUDE_FUND_OWNERSHIP and (
        output_path.exists() or summary_path.exists()
    ):
        raise FileExistsError(
            f"含公募持股的正式面板或摘要已存在，请先核对目录：{folder}"
        )
    
    # 公募基金持股匹配审计。
    if INCLUDE_FUND_OWNERSHIP:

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


    if FACTOR_MODEL is None:
        daily.to_csv(output_path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
        save_summary(summary_path, summary)
    else:
        full_path = paths["factor_full_return_path"]
        summary.update({
            "factor_model": FACTOR_MODEL,
            "factor_source": "国泰安" if RETURN_FILE == "国泰安官方" else "基础样本自算",
            "factor_return_measure": (
                "缩尾累计异常收益率"
                if FACTOR_RETURN_MEASURE == "car"
                else "缩尾买入持有异常收益率"
            ),
            "factor_full_return_path": str(full_path),
        })
        if output_path.exists() or summary_path.exists():
            raise FileExistsError(f"因子回归面板或摘要已经存在：{folder}")
        work_dir = root / "work"
        work_dir.mkdir(exist_ok=True)
        # 50窗读完并通过核验后提交文件，避免留下只写了一部分的正式面板。
        with TemporaryDirectory(dir=work_dir) as temp_dir:
            staged_panel = Path(temp_dir) / output_path.name
            staged_summary = Path(temp_dir) / summary_path.name
            write_factor_panel(
                daily, full_path, staged_panel, FACTOR_MODEL, FACTOR_RETURN_MEASURE,
            )
            save_summary(staged_summary, summary)
            output_path.hardlink_to(staged_panel)
            try:
                summary_path.hardlink_to(staged_summary)
            except BaseException:
                output_path.unlink()
                raise
        print(f"因子回归面板已保存：{output_path}", flush=True)

    return {
        "cue_definition": definition,
        "cue_label": event_info["cue_label"],
        "industry_top_n": top_n,
        "return_definition": RETURN_DEFINITION,
        "return_label": RETURN_LABEL,
        "output_path": output_path,
        "summary_path": summary_path,
        "rows": int(len(daily)),
    }

def finish_one_definition(
    root: Path,
    paths: dict,
    event_path: Path,
    definition: str,
    top_n: int | None,
) -> dict:
    # 先核对第二阶段摘要，再读取事件表和日度大表。
    event_summary_path = event_path.with_name("提示事件审计摘要.json")

    if not event_summary_path.is_file():
        raise FileNotFoundError(
            f"缺少第二阶段口径摘要：{event_summary_path}"
        )

    event_info = json.loads(
        event_summary_path.read_text(encoding="utf-8")
    )

    required_fields = {"cue_label", "marketcap_quantile"}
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

    if (
        definition == "industry_top"
        and top_n in SINGLE_RUN_TOP_NS
        and event_info["cue_label"] != event_path.parent.name
    ):
        raise ValueError(f"事件摘要的口径名称应为「{event_path.parent.name}」。")

    if Path(event_info["event_path"]).resolve() != event_path.resolve():
        raise ValueError("事件摘要对应的事件文件与当前选择不一致。")

    events = read_event_table(event_path)
    daily = load_recalled_daily_panel(root, paths)

    daily = add_final_panel_features(
        daily=daily,
        events=events,
        event_path=event_path,
        paths=paths,
        definition=definition,
    )

    # 基准样本筛选完成后，按需合入被提示公司的公募基金持股比例。
    if INCLUDE_FUND_OWNERSHIP:
        daily = merge_fund_ownership(
            daily=daily,
            paths=paths,
        )
    return write_final_panel(
        root=root,
        daily=daily,
        event_path=event_path,
        definition=definition,
        top_n=top_n,
        paths=paths,
        event_info=event_info,
        event_summary_path=event_summary_path,
    )


def main(industry_top_n: int | None = None) -> dict:
    allowed_top_ns = (
        (FACTOR_INDUSTRY_TOP_N,) if FACTOR_MODEL is not None else SINGLE_RUN_TOP_NS
    )
    if industry_top_n is not None and industry_top_n not in allowed_top_ns:
        raise ValueError(f"当前收益口径的单次运行行业名额须为 {allowed_top_ns} 之一。")

    root = find_root()
    paths = build_stage_paths(root)
    event_root = stage_root(root) / EVENT_ROOT_NAME

    # 检查本次选择的基础调整收益文件。
    if not paths["adjusted_return_path"].is_file():
        raise FileNotFoundError(
            f"缺少所选基础调整收益：{paths['adjusted_return_path']}"
        )
    if FACTOR_MODEL is not None and not paths["factor_full_return_path"].is_file():
        raise FileNotFoundError(f"缺少所选50窗因子收益：{paths['factor_full_return_path']}")

    if industry_top_n is not None:
        event_path = event_root / f"行业前{industry_top_n}名_提示公司未清洗" / "提示事件.csv"
        definitions = [("industry_top", industry_top_n, event_path)]
    elif FACTOR_MODEL is not None:
        definitions = [("size90", None, event_root / "size90/提示事件.csv")]
    else:
        definitions = [
            ("size90", None, event_root / "size90/提示事件.csv"),
            ("size95", None, event_root / "size95/提示事件.csv"),
            ("hs300", None, event_root / "hs300/提示事件.csv"),
            # ("industry_top", 2, event_root / "行业前2名_提示公司未清洗/提示事件.csv"),
            # ("industry_top", 4, event_root / "行业前4名_提示公司未清洗/提示事件.csv"),
            # ("industry_top", 5, event_root / "行业前5名_提示公司未清洗/提示事件.csv"),
            # ("industry_top", 10, event_root / "行业前10名_提示公司未清洗/提示事件.csv"),
        ]

    # 开始计算前，检查各口径的事件表和摘要是否齐全。
    for definition, top_n, event_path in definitions:
        if not event_path.is_file():
            raise FileNotFoundError(
                f"缺少第二阶段提示事件表：{event_path}"
            )

        event_summary_path = event_path.with_name(
            "提示事件审计摘要.json"
        )
        if not event_summary_path.is_file():
            raise FileNotFoundError(
                f"缺少第二阶段口径摘要：{event_summary_path}"
            )

    results = [
        finish_one_definition(
            root, paths, event_path, definition, top_n
        )
        for definition, top_n, event_path in definitions
    ]

    # 单口径用面板自带的摘要登记，批量运行索引按被解释变量口径分别保存。
    if industry_top_n is not None or FACTOR_MODEL is not None:
        return {"results": results, "index_path": None}

    index_path = (
        stage_root(root)
        / FINAL_ROOT_NAME
        / RETURN_LABEL
        / "本次运行结果.json"
    )
    save_summary(
        index_path,
        {
            "stage": 3,
            "return_definition": RETURN_DEFINITION,
            "return_label": RETURN_LABEL,
            "results": results,
        },
    )

    return {
        "results": results,
        "index_path": index_path,
    }


if __name__ == "__main__":
    main(industry_top_n=cli_args.industry_top_n)
