"""按被提示公司和起始交易日构造表 2、图 2 的三因子和五因子调整收益。

对每个起点用事前历史估计因子暴露。两窗模式保存表 2 的两日和十一日
调整收益及诊断。「50窗」输出缩尾买入持有异常收益，
「CAR 50窗」输出缩尾累计异常收益，并与既有两窗结果核对。
"""

import gzip
from pathlib import Path
from tempfile import TemporaryFile

import numpy as np
import pandas as pd


# 1. 文件路径及估计窗口
ROOT = Path(__file__).resolve().parents[4]
SAMPLE_DIR = ROOT / "中间结果/01_清洗后样本"
RESULT_DIR = ROOT / "中间结果/02_变量构造结果/因子调整收益率"
FACTOR_SOURCE = "国泰安"  # 可选“自算”或“国泰安”。
OUTPUT_MODE = "两窗"  # 可选“两窗”、“50窗”（买入持有异常收益）或“CAR 50窗”。
FACTOR_DIR = RESULT_DIR / "基础样本自算日度因子"
OUTPUT = RESULT_DIR / "基础样本三因子和五因子调整收益_两日和十一日.csv"
OFFICIAL_OUTPUT = RESULT_DIR / "国泰安官方三因子和五因子调整收益_两日和十一日.csv"
FULL_OUTPUT = RESULT_DIR / "基础样本三因子和五因子调整收益_50窗.csv.gz"
OFFICIAL_FULL_OUTPUT = RESULT_DIR / "国泰安官方三因子和五因子调整收益_50窗.csv.gz"
CAR_FULL_OUTPUT = RESULT_DIR / "基础样本三因子和五因子调整收益_CAR_50窗.csv.gz"
OFFICIAL_CAR_FULL_OUTPUT = RESULT_DIR / "国泰安官方三因子和五因子调整收益_CAR_50窗.csv.gz"

CSMAR_DIR = ROOT / "input/CSMAR"
OFFICIAL_FACTOR_FILES = {
    "ff3": (
        CSMAR_DIR / "三因子模型指标(日)(1990-12-19至2026-11-16)" / "STK_MKT_THRFACDAY.csv"
    ),
    "ff5": (
        CSMAR_DIR / "五因子模型指标(日)(1994-01-03至2026-11-16)" / "STK_MKT_FIVEFACDAY.csv"
    ),
}
RATE_FILE = (
    CSMAR_DIR / "金融机构人民币存贷款基准利率调整表（1952-09-15至2025-05-20）"
    / "MBK_FINRMBDEPOSITLOAND.csv"
)

START_DATE = "2005-01-01"
END_DATE = "2025-12-31"
EST_FIRST = 250  # 估计期从起点前第 250 个交易日开始。
EST_LAST = 21  # 截至起点前第 21 个交易日，含该日。
MIN_OBS = 120  # 两个模型各自要求的最低有效交易日数。
HORIZONS = (1, 10)  # 窗口包含起点，共 2 日和 11 日。
FULL_HORIZONS = tuple(range(1, 51))  # 图 2 的终点 t+1 至 t+50。

# 后缀 1 对应流通市值加权，五因子表采用 2×3 分组。
MODEL_FILES = {
    "ff3": ("日度三因子.csv", ["rf", "RiskPremium1", "SMB1", "HML1"]),
    "ff5": (
        "日度五因子.csv",
        ["rf", "RiskPremium1", "SMB1", "HML1", "RMW1", "CMA1"],
    ),
}
KEYS = ["Stkcd", "td"]
RAW_WINDOWS = [f"raw_ret_t_t{h}" for h in HORIZONS]


# 2. 分块读取个股日收益
def read_quote_blocks(first_td, last_td):
    """将块末尚未读完整的股票移交下一块。"""
    tail = None
    with pd.read_csv(
        SAMPLE_DIR / "DGTW构建用个股日度面板.csv",
        usecols=[*KEYS, "raw_ret_t", *RAW_WINDOWS],
        dtype={"Stkcd": "int32", "td": "int32"},
        chunksize=250_000,
    ) as chunks:
        for chunk in chunks:
            chunk = chunk.loc[chunk["td"].between(first_td, last_td)]
            if chunk.empty:
                continue
            if tail is not None:
                chunk = pd.concat([tail, chunk], ignore_index=True)

            codes = chunk["Stkcd"]
            if not codes.is_monotonic_increasing:
                raise ValueError("个股日度面板须按股票代码升序排列。")

            cut = codes.searchsorted(codes.iat[-1], side="left")
            if cut:
                yield chunk.iloc[:cut]
            tail = chunk.iloc[cut:].copy()

    if tail is not None:
        yield tail


# 3. 按股票和起点估计因子暴露
def fit_exposures(hist_td, stock_ret, factors, start_td):
    """对基础资格合格的真实交易日做带截距的最小二乘估计。"""
    valid = np.isfinite(stock_ret) & np.isfinite(factors).all(axis=1)
    hist_td = hist_td[valid]
    stock_ret, factors = stock_ret[valid], factors[valid]

    # 将收益换算成百分点，第一列 1 对应截距。
    y = 100 * (stock_ret - factors[:, 0])
    x = np.column_stack([np.ones(len(y)), 100 * factors[:, 1:]])

    # 用市场交易日序号定位窗口，缺日不改变起止边界。
    left = np.searchsorted(hist_td, start_td - EST_FIRST, side="left")
    right = np.searchsorted(hist_td, start_td - EST_LAST, side="right")
    nobs = right - left 
    beta = np.full((len(start_td), x.shape[1]), np.nan)

    rows = np.flatnonzero(nobs >= MIN_OBS)                                                                                         
    if len(rows):
        # 累计 X'X 和 X'y，两端作差得到各回归窗口的交叉积。
        xx = np.pad(
            np.cumsum(x[:, :, None] * x[:, None, :], axis=0),
            ((1, 0), (0, 0), (0, 0)),
        )
        xy = np.pad(np.cumsum(x * y[:, None], axis=0), ((1, 0), (0, 0)))
        gram = xx[right[rows]] - xx[left[rows]]
        rhs = xy[right[rows]] - xy[left[rows]]

        # 排除奇异或接近奇异的回归矩阵。
        eigenvalues = np.linalg.eigvalsh(gram)
        stable = eigenvalues[:, 0] > 1e-10 * eigenvalues[:, -1]
        if stable.any():
            beta[rows[stable]] = np.linalg.solve(
                gram[stable], rhs[stable, :, None]
            )[..., 0]

    # 0 表示已估计，1 表示历史日不足，2 表示回归矩阵不可稳定求解。
    status = np.where(
        nobs < MIN_OBS, 1, np.where(np.isfinite(beta).all(axis=1), 0, 2)
    )
    return beta, nobs.astype("uint16"), status.astype("uint8")


# 4. 固定事前系数，预测窗口日收益并计算两种调整收益
def calculate_stock(
    stock, model_factors, td_origin, first_start, last_start, *,
    full_windows=False, full_measure="bhar",
):
    stock = stock.sort_values("td").set_index("td", verify_integrity=True)
    starts = stock.loc[first_start:last_start]
    if starts.empty:
        return None

    start_td = starts.index.to_numpy()
    horizons = FULL_HORIZONS if full_windows else HORIZONS
    window_td = start_td[:, None] + np.arange(max(horizons) + 1)
    # 合格填充日沿用原收益，不合格或缺失日期保留空值。
    actual = stock["raw_ret_t"].reindex(window_td.ravel()).to_numpy()
    actual = actual.reshape(window_td.shape)

    # 两种模式都与项目已有的两日、十一日原始收益核对，包含缺失位置。
    for h, old_col in zip(HORIZONS, RAW_WINDOWS):
        actual_compound = np.prod(1 + actual[:, :h + 1], axis=1) - 1
        if not np.allclose(
            actual_compound, starts[old_col].to_numpy(),
            rtol=1e-10, atol=1e-12, equal_nan=True,
        ):
            code = starts["Stkcd"].iat[0]
            raise ValueError(f"股票 {code:06d} 的原始 {h + 1} 日收益不一致。")

    result = starts[["Stkcd", "Filling"]].reset_index()
    hist = stock.loc[stock["Filling"].eq(0)]
    hist_td = hist.index.to_numpy()
    if full_windows:
        actual_complete = np.logical_and.accumulate(np.isfinite(actual), axis=1)
        full_returns = {}  # 先按列收集长窗结果，一次构造收益表。
        if full_measure == "bhar":
            actual_growth = np.cumprod(1 + actual, axis=1)

    for model, factors in model_factors.items():
        beta, nobs, fit_status = fit_exposures(
            hist_td, hist["raw_ret_t"].to_numpy(),
            factors[hist_td - td_origin], start_td,
        )
        # 正常日收益 = 无风险利率 + 截距 + 各因子收益乘以对应斜率。
        # beta 的截距以百分点计，括号内的结果除以 100 恢复小数。
        event_factors = factors[window_td - td_origin]
        factor_contribution = np.einsum(
            "ik,ihk->ih", beta[:, 1:], 100 * event_factors[:, :, 1:]
        )
        expected = event_factors[:, :, 0] + (beta[:, 0, None] + factor_contribution) / 100

        if full_windows:
            predictable = np.isfinite(event_factors).all(axis=2) & np.isfinite(expected)
            if full_measure == "bhar":
                # 预测收益不大于 −100% 时，复利窗口从该日开始无效。
                predictable &= expected > -1
            expected_complete = np.logical_and.accumulate(predictable, axis=1)
            with np.errstate(over="ignore", invalid="ignore"):
                if full_measure == "bhar":
                    cumulative_returns = actual_growth - np.cumprod(1 + expected, axis=1)
                else:
                    cumulative_returns = np.cumsum(actual - expected, axis=1)
            valid = (
                (fit_status == 0)[:, None] & actual_complete & expected_complete
                & np.isfinite(cumulative_returns)
            )
            cumulative_returns[~valid] = np.nan
            for h in horizons:
                full_returns[f"{model}_{full_measure}_t{h}"] = cumulative_returns[:, h]
            continue

        result[f"{model}_nobs"] = nobs # 区分两种输出模式
        result[f"{model}_fit_status"] = fit_status

        for h in HORIZONS:
            realized = actual[:, :h + 1]
            predicted = expected[:, :h + 1]
            return_ok = np.isfinite(realized).all(axis=1)
            factor_ok = np.isfinite(event_factors[:, :h + 1]).all(axis=(1, 2))
            valid = (fit_status == 0) & return_ok & factor_ok
            compound_ok = valid & (predicted > -1).all(axis=1)

            # CAR 为日异常收益之和，BHAR 为实际和预测复合收益之差。
            result[f"{model}_car_t{h}"] = np.where(
                valid, (realized - predicted).sum(axis=1), np.nan
            )
            result[f"{model}_bhar_t{h}"] = np.where(
                compound_ok,
                np.prod(1 + realized, axis=1) - np.prod(1 + predicted, axis=1),
                np.nan,
            )

            # 诊断值可相加：1 缺个股收益，2 缺因子，4 预测收益无法复合。
            result[f"{model}_window_status_t{h}"] = (
                (~return_ok).astype("uint8")
                + 2 * (~factor_ok).astype("uint8")
                + 4 * (valid & ~compound_ok).astype("uint8")
            )

    if full_windows:
        return pd.concat([result, pd.DataFrame(full_returns)], axis=1)
    return result


# 5. 按交易日历对齐国泰安发布因子和项目日度无风险利率
def load_official_factors(calendar, first_td, last_td):
    """因子数组按完整交易日历排列，校验计算所需日期的有效值。"""
    rates = pd.read_csv(
        RATE_FILE, usecols=["ChangeDate", "LumpFixed3Month"], parse_dates=["ChangeDate"],
    )
    rates = rates.loc[rates["ChangeDate"].le("2015-10-24")].sort_values("ChangeDate")
    if rates["ChangeDate"].duplicated().any():
        raise ValueError("三个月定存基准利率的生效日期重复。")

    # 沿用自算因子的利率截点，匹配最近生效的年利率并按 365 天复利折成日利率。
    annual_rate = pd.merge_asof(
        calendar[["Trddt"]], rates, left_on="Trddt", right_on="ChangeDate",
    )["LumpFixed3Month"].to_numpy(dtype="float64")
    daily_rf = np.expm1(np.log1p(annual_rate / 100) / 365)

    model_factors = {}
    for model, (_, columns) in MODEL_FILES.items():
        # P9714 为沪深 A 股（含创业板和科创板），五因子选 2×3 组合。
        filters = {"MarkettypeID": "P9714"}
        if model == "ff5":
            filters["Portfolios"] = 1
        factor = pd.read_csv(
            OFFICIAL_FACTOR_FILES[model],
            usecols=["TradingDate", *filters, *columns[1:]],
            parse_dates=["TradingDate"],
        )
        for column, value in filters.items():
            factor = factor.loc[factor[column].eq(value)]
        factor = factor.set_index("TradingDate", verify_integrity=True)
        if factor.index.hasnans:
            raise ValueError(f"国泰安 {model} 因子表有缺失的交易日期。")

        # 发布的 RiskPremium1 已是市场超额收益。rf 单独用于个股收益的折算。
        aligned = calendar.join(factor[columns[1:]], on="Trddt")
        aligned["rf"] = daily_rf
        aligned = aligned[columns]
        required = aligned.loc[first_td:last_td]
        missing = ~np.isfinite(required).all(axis=1)
        if missing.any():
            date = calendar.at[required.index[missing][0], "Trddt"]
            raise ValueError(f"国泰安 {model} 因子或无风险利率缺失，首个日期为 {date:%Y-%m-%d}。")
        model_factors[model] = aligned.to_numpy(dtype="float64")
    return model_factors


# 6. 按基础资格匹配行情，逐股计算所选窗口
def print_progress(stage, previous, completed, total, unit):
    """在阶段开始、跨过 5% 刻度和完成时刷新终端。"""
    if total and (
        completed in (0, total) or completed * 20 // total > previous * 20 // total
    ):
        print(f"{stage} {completed:,}/{total:,} {unit}（{completed / total:.1%}）", flush=True)


def iter_stock_results(
    sample, model_factors, td_origin, first_start, last_start, *,
    first_td, last_td, full_windows, expected_rows, full_measure="bhar",
):
    """按行情分块合并资格索引，依次生成每只股票的调整收益。"""
    processed_rows = 0
    print_progress("计算调整收益", 0, 0, expected_rows, "公司日")
    for quotes in read_quote_blocks(first_td, last_td):
        first_stock, last_stock = quotes["Stkcd"].iloc[[0, -1]]
        eligible = sample.loc[first_stock:last_stock].reset_index(drop=True)
        panel = eligible.merge(
            quotes, on=KEYS, how="left", validate="one_to_one", indicator=True,
        )
        if not panel.pop("_merge").eq("both").all():
            raise ValueError(
                f"股票 {first_stock:06d} 至 {last_stock:06d} 有基础资格键缺行情行。"
            )

        for _, stock in panel.groupby("Stkcd", sort=False):
            result = calculate_stock(
                stock, model_factors, td_origin, first_start, last_start,
                full_windows=full_windows, full_measure=full_measure,
            )
            if result is not None:
                yield result
                previous_rows = processed_rows
                processed_rows += len(result)
                print_progress(
                    "计算调整收益", previous_rows, processed_rows, expected_rows, "公司日",
                )


# 7. 50 窗结果按列计算全样本缩尾阈值，分批输出图 2 所需的收益
def check_car_anchors(
    reference_path, raw_returns, columns, limits, stock_codes, start_tds, dates, td_origin,
):
    """逐块复核两日和十一日累计异常收益的公司日键、原值和缩尾值。"""
    anchors = [f"{model}_car_t{h}" for model in MODEL_FILES for h in HORIZONS]
    winsorized_anchors = [f"{column}_w" for column in anchors]
    anchor_indices = [columns.index(column) for column in anchors]
    rows_checked = 0
    total_rows = len(stock_codes)
    print_progress("核对既有两窗累计异常收益", 0, 0, total_rows, "公司日")
    with pd.read_csv(
        reference_path,
        usecols=["StkcdRecall", "Trddt", "td", *anchors, *winsorized_anchors],
        dtype={"StkcdRecall": "int32", "td": "int32"},
        parse_dates=["Trddt"],
        encoding="utf-8-sig",
        chunksize=250_000,
    ) as chunks:
        for reference in chunks:
            end = rows_checked + len(reference)
            rows = slice(rows_checked, end)
            if (
                not np.array_equal(reference["StkcdRecall"].to_numpy(), stock_codes[rows])
                or not np.array_equal(reference["td"].to_numpy(), start_tds[rows])
                or not np.array_equal(
                    reference["Trddt"].to_numpy(), dates[start_tds[rows] - td_origin],
                )
            ):
                raise ValueError(f"{reference_path.name} 的公司日键与新结果不一致。")

            raw = raw_returns[anchor_indices, rows].T
            clipped = np.clip(raw, limits[anchor_indices, 0], limits[anchor_indices, 1])
            for fields, computed in ((anchors, raw), (winsorized_anchors, clipped)):
                matches = np.isclose(
                    reference[fields].to_numpy(), computed, rtol=1e-8, atol=1e-10,
                    equal_nan=True,
                )
                if not matches.all():
                    row, column = np.argwhere(~matches)[0]
                    stock = reference["StkcdRecall"].iat[row]
                    date = reference["Trddt"].iat[row]
                    raise ValueError(
                        f"{reference_path.name} 中股票 {stock:06d} 在 {date:%Y-%m-%d} "
                        f"的 {fields[column]} 数值或缺失位置与新结果不一致。"
                    )
            print_progress("核对既有两窗累计异常收益", rows_checked, end, total_rows, "公司日")
            rows_checked = end
    if rows_checked != total_rows:
        raise ValueError(f"{reference_path.name} 的公司日行数与新结果不一致。")


def save_full_window_returns(
    results, output_path, expected_rows, dates, td_origin, *,
    full_measure="bhar", reference_path=None,
):
    """磁盘缓存保留原值，用于逐列缩尾和分批生成压缩表。"""
    if expected_rows == 0:
        raise ValueError("指定期间没有合格的起始公司日。")
    columns = [f"{model}_{full_measure}_t{h}" for model in MODEL_FILES for h in FULL_HORIZONS]
    output_columns = [f"{column}_w" for column in columns]
    stock_codes = np.empty(expected_rows, dtype="int32")
    start_tds = np.empty(expected_rows, dtype="int32")
    work_dir = ROOT / "work"
    work_dir.mkdir(exist_ok=True)

    with TemporaryFile(dir=work_dir) as cache_file:
        # 每个收益列连续存放，计算分位点时每次只读一个完整列。
        raw_returns = np.memmap(
            cache_file, mode="w+", dtype="float64", shape=(len(columns), expected_rows),
        )
        rows_written = 0
        for stock_result in results:
            end = rows_written + len(stock_result)
            if end > expected_rows:
                raise ValueError("输出的起始公司日多于基础样本索引。")
            rows = slice(rows_written, end)
            stock_codes[rows] = stock_result["Stkcd"].to_numpy()
            start_tds[rows] = stock_result["td"].to_numpy()
            raw_returns[:, rows] = stock_result[columns].to_numpy(dtype="float64").T
            rows_written = end
        if rows_written != expected_rows:
            raise ValueError("输出的起始公司日与基础样本索引不一致。")

        column_count = len(columns)
        limits = np.empty((column_count, 2))
        print_progress("计算缩尾阈值", 0, 0, column_count, "列")
        for col in range(column_count):
            limits[col] = pd.Series(raw_returns[col], copy=False).quantile([0.01, 0.99]).to_numpy()
            print_progress("计算缩尾阈值", col, col + 1, column_count, "列")

        if reference_path is not None:
            check_car_anchors(
                reference_path, raw_returns, columns, limits, stock_codes, start_tds, dates, td_origin,
            )

        print_progress("压缩写出", 0, 0, rows_written, "公司日")
        with output_path.open("xb", buffering=0) as compressed_file:
            try:
                with gzip.open(
                    compressed_file, "wt", compresslevel=1, encoding="utf-8-sig", newline="",
                ) as csv_file:
                    for offset in range(0, rows_written, 25_000):
                        rows = slice(offset, offset + 25_000)
                        clipped = np.clip(
                            raw_returns[:, rows], limits[:, :1], limits[:, 1:],
                        ).T
                        block = pd.DataFrame(clipped, columns=output_columns)
                        codes = pd.Series(stock_codes[rows], dtype="string").str.zfill(6)
                        block.insert(0, "StkcdRecall", codes)
                        block.insert(1, "Trddt", dates[start_tds[rows] - td_origin])
                        block.to_csv(csv_file, index=False, header=(offset == 0))
                        print_progress(
                            "压缩写出", offset, offset + len(block), rows_written, "公司日",
                        )
            except BaseException:
                compressed_file.close()
                output_path.unlink(missing_ok=True)
                raise


# 8. 准备输入并按所选模式保存结果
def main():
    if FACTOR_SOURCE not in ("自算", "国泰安"):
        raise ValueError("因子来源请选择‘自算’或‘国泰安’。")
    if OUTPUT_MODE not in ("两窗", "50窗", "CAR 50窗"):
        raise ValueError("输出模式请选择‘两窗’、‘50窗’或‘CAR 50窗’。")
    use_official = FACTOR_SOURCE == "国泰安"
    full_windows = OUTPUT_MODE != "两窗"
    full_measure = "car" if OUTPUT_MODE == "CAR 50窗" else "bhar"
    short_output = OFFICIAL_OUTPUT if use_official else OUTPUT
    reference_path = None
    if full_measure == "car":
        output_path = OFFICIAL_CAR_FULL_OUTPUT if use_official else CAR_FULL_OUTPUT
        reference_path = short_output
        if not reference_path.is_file():
            raise FileNotFoundError(f"缺少两窗累计异常收益核对文件：{reference_path}")
    elif full_windows:
        output_path = OFFICIAL_FULL_OUTPUT if use_official else FULL_OUTPUT
    else:
        output_path = short_output

    print(f"因子来源为{FACTOR_SOURCE}，输出模式为{OUTPUT_MODE}。", flush=True)
    print(f"本次输出 {output_path}", flush=True)
    if output_path.exists():
        raise FileExistsError(output_path)

    print("读取交易日历和日度因子。", flush=True)
    calendar = pd.read_csv(
        SAMPLE_DIR / "市场交易日历_td.csv",
        usecols=["td", "Trddt"], parse_dates=["Trddt"],
    ).set_index("td", verify_integrity=True).sort_index()
    if (
        calendar["Trddt"].isna().any()
        or calendar["Trddt"].duplicated().any()
        or not calendar["Trddt"].is_monotonic_increasing
        or not np.all(np.diff(calendar.index) == 1)
    ):
        raise ValueError("市场交易日历存在缺日、重复日期或顺序错误。")

    start_days = calendar.index[calendar["Trddt"].between(START_DATE, END_DATE)]
    if start_days.empty:
        raise ValueError("指定期间没有市场交易日。")
    first_start, last_start = int(start_days[0]), int(start_days[-1])
    horizons = FULL_HORIZONS if full_windows else HORIZONS
    first_td, last_td = first_start - EST_FIRST, last_start + max(horizons)
    td_origin = int(calendar.index[0])  # 市场交易日序号转为数组位置的原点。
    if first_td < td_origin or last_td > calendar.index[-1]:
        raise ValueError("交易日历没有覆盖估计期和收益窗口。")

    if use_official:
        model_factors = load_official_factors(calendar, first_td, last_td)
    else:
        model_factors = {}
        for model, (filename, columns) in MODEL_FILES.items():
            factor = pd.read_csv(
                FACTOR_DIR / filename, usecols=["date", *columns], parse_dates=["date"],
            ).set_index("date", verify_integrity=True)
            model_factors[model] = (
                calendar.join(factor, on="Trddt")[columns].to_numpy(dtype="float64")
            )

    print("读取基础样本索引。", flush=True)
    sample = pd.read_csv(
        SAMPLE_DIR / "基础清洗后个股日度样本索引_td.csv",
        usecols=[*KEYS, "Filling"],
        dtype={"Stkcd": "int32", "td": "int32", "Filling": "float32"},
    )
    sample = sample.loc[sample["td"].between(first_td, last_td)]
    if (
        sample.duplicated(KEYS).any()
        or not sample["Filling"].isin([0, 1]).all()
        or not sample["Stkcd"].is_monotonic_increasing
    ):
        raise ValueError("基础索引的键、填充标志或股票排序异常。")

    expected_rows = int(sample["td"].between(first_start, last_start).sum())
    sample = sample.set_index("Stkcd", drop=False)
    stock_results = iter_stock_results(
        sample, model_factors, td_origin, first_start, last_start,
        first_td=first_td, last_td=last_td, full_windows=full_windows,
        expected_rows=expected_rows, full_measure=full_measure,
    )
    dates = calendar["Trddt"].to_numpy()
    if full_windows:
        save_full_window_returns(
            stock_results, output_path, expected_rows, dates, td_origin,
            full_measure=full_measure, reference_path=reference_path,
        )
        print(f"已输出 {expected_rows:,} 个公司日：{output_path}", flush=True)
        return

    parts = list(stock_results)
    if not parts or sum(map(len, parts)) != expected_rows:
        raise ValueError("输出的起始公司日与基础样本索引不一致。")

    result = pd.concat(parts, ignore_index=True)
    del parts

    # 每个因变量在筛样前分别取 1% 和 99% 分位点。
    return_columns = [col for col in result if "_car_" in col or "_bhar_" in col]
    column_count = len(return_columns)
    limits = {}
    print_progress("计算缩尾阈值", 0, 0, column_count, "列")
    for index, col in enumerate(return_columns):
        limits[col] = result[col].quantile([0.01, 0.99]).to_numpy()
        print_progress("计算缩尾阈值", index, index + 1, column_count, "列")

    print_progress("写出收益", 0, 0, expected_rows, "公司日")
    with output_path.open("x", encoding="utf-8-sig", newline="") as file:
        try:
            for offset in range(0, len(result), 100_000):
                block = result.iloc[offset:offset + 100_000].copy()
                code = block.pop("Stkcd").astype("string").str.zfill(6)
                block.insert(0, "StkcdRecall", code)
                block.insert(1, "Trddt", dates[block["td"].to_numpy() - td_origin])
                for col, (lower, upper) in limits.items():
                    block[f"{col}_w"] = block[col].clip(lower, upper)
                block.to_csv(file, index=False, header=(offset == 0))
                print_progress(
                    "写出收益", offset, offset + len(block), expected_rows, "公司日",
                )
        except BaseException:
            file.close()
            output_path.unlink(missing_ok=True)
            raise

    for model in MODEL_FILES:
        print(f"{model} 估计状态计数")
        print(result[f"{model}_fit_status"].value_counts().sort_index())
    print(f"已输出 {len(result):,} 个公司日：{output_path}", flush=True)


if __name__ == "__main__":
    main()
