"""按被提示公司和起始交易日构造表 2 的三因子、五因子调整收益。

对每个起点用事前历史估计因子暴露。输出两日和十一日的复合
收益之差、每日异常收益之和，以及缩尾值和缺失诊断。
"""

from pathlib import Path

import numpy as np
import pandas as pd


# 1. 文件路径及估计窗口
ROOT = Path(__file__).resolve().parents[4]
SAMPLE_DIR = ROOT / "中间结果/01_清洗后样本"
FACTOR_DIR = (
    ROOT / "中间结果/02_变量构造结果/因子调整收益率/基础样本自算日度因子"
)
OUTPUT = FACTOR_DIR.parent / "基础样本三因子和五因子调整收益_两日和十一日.csv"

START_DATE = "2005-01-01"
END_DATE = "2025-12-31"
EST_FIRST = 250  # 估计期从起点前第 250 个交易日开始。
EST_LAST = 21  # 截至起点前第 21 个交易日，含该日。
MIN_OBS = 120  # 两个模型各自要求的最低有效交易日数。
HORIZONS = (1, 10)  # 窗口包含起点，共 2 日和 11 日。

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
def calculate_stock(stock, model_factors, td_origin, first_start, last_start):
    stock = stock.sort_values("td").set_index("td", verify_integrity=True)
    starts = stock.loc[first_start:last_start]
    if starts.empty:
        return None

    start_td = starts.index.to_numpy()
    window_td = start_td[:, None] + np.arange(max(HORIZONS) + 1)
    # 合格填充日沿用原收益，不合格或缺失日期保留空值。
    actual = stock["raw_ret_t"].reindex(window_td.ravel()).to_numpy()
    actual = actual.reshape(window_td.shape)

    # 先与项目已有的原始窗口收益核对，包含缺失位置。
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

    for model, factors in model_factors.items():
        beta, nobs, fit_status = fit_exposures(
            hist_td, hist["raw_ret_t"].to_numpy(),
            factors[hist_td - td_origin], start_td,
        )
        result[f"{model}_nobs"] = nobs
        result[f"{model}_fit_status"] = fit_status

        # 正常日收益 = 无风险利率 + 截距 + 各因子收益乘以对应斜率。
        # beta 的截距以百分点计，括号内的结果除以 100 恢复小数。
        event_factors = factors[window_td - td_origin]
        factor_contribution = np.einsum(
            "ik,ihk->ih", beta[:, 1:], 100 * event_factors[:, :, 1:]
        )
        expected = event_factors[:, :, 0] + (beta[:, 0, None] + factor_contribution) / 100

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

    return result


# 5. 按起点截取样本，逐股计算，在基准筛样前缩尾并保存
def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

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
    first_td, last_td = first_start - EST_FIRST, last_start + max(HORIZONS)
    td_origin = int(calendar.index[0])  # 市场交易日序号转为数组位置的原点。
    if first_td < td_origin or last_td > calendar.index[-1]:
        raise ValueError("交易日历没有覆盖估计期和收益窗口。")

    model_factors = {}
    for model, (filename, columns) in MODEL_FILES.items():
        factor = pd.read_csv(
            FACTOR_DIR / filename, usecols=["date", *columns], parse_dates=["date"],
        ).set_index("date", verify_integrity=True)
        model_factors[model] = (
            calendar.join(factor, on="Trddt")[columns].to_numpy(dtype="float64")
        )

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
    parts = []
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
                stock, model_factors, td_origin, first_start, last_start
            )
            if result is not None:
                parts.append(result)

    if not parts or sum(map(len, parts)) != expected_rows:
        raise ValueError("输出的起始公司日与基础样本索引不一致。")

    result = pd.concat(parts, ignore_index=True)
    del parts

    # 每个因变量在筛样前分别取 1% 和 99% 分位点。
    limits = {
        col: result[col].quantile([0.01, 0.99]).to_numpy()
        for col in result if "_car_" in col or "_bhar_" in col
    }

    dates = calendar["Trddt"].to_numpy()
    with OUTPUT.open("x", encoding="utf-8-sig", newline="") as file:
        try:
            for offset in range(0, len(result), 100_000):
                block = result.iloc[offset:offset + 100_000].copy()
                code = block.pop("Stkcd").astype("string").str.zfill(6)
                block.insert(0, "StkcdRecall", code)
                block.insert(1, "Trddt", dates[block["td"].to_numpy() - td_origin])
                for col, (lower, upper) in limits.items():
                    block[f"{col}_w"] = block[col].clip(lower, upper)
                block.to_csv(file, index=False, header=(offset == 0))
        except BaseException:
            file.close()
            OUTPUT.unlink(missing_ok=True)
            raise

    for model in MODEL_FILES:
        print(f"{model} 估计状态计数")
        print(result[f"{model}_fit_status"].value_counts().sort_index())
    print(f"已输出 {len(result):,} 个公司日：{OUTPUT}")


if __name__ == "__main__":
    main()
