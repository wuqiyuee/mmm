"""图2批量回归。读取2005—2025年筛样规格5的三表组合摘要，逐窗估计单提示模型。

按收益口径共享样本，在自然季度内吸收固定效应，再按全期公司和交易日期双向聚类。
--check-windows 1 10 只打印选定窗口（百分点）。正式输出覆盖全部50窗，按图2原目录和单位保存。
已有结果须明确选择 --resume 续算同版本进度，或 --replace 重算所选组合。
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import sys
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[4]
MODULES = ROOT / "code/07_实证分析/90_公共模块"
sys.path.insert(0, str(MODULES))
sys.path.insert(0, str(ROOT / "code/04_合并数据/三阶段合并"))

from 任务入口 import RETURN_FOLDERS, main_result_labels, regression_spec_id
from 读取回归面板 import panel_signature, read_panel_info
from 图2图3_公司季度固定效应 import draw_dynamic_figure
from 图2图3扩展_日期固定效应回归公共模块 import (
    _residualize_quarter_block, significance_stars,
)

PANELS = ROOT / "中间结果/04_合并数据/三阶段合并_提示公司原始市值/4_最终回归面板"
OUTPUT = ROOT / "图表结果/01_主线图表/图2_收益动态"
VERSIONS = ("公司季度固定效应", "加入日期固定效应")
CUES = {
    "市值90分位": "size90", "市值95分位": "size95", "沪深300": "hs300",
    **{f"行业前{rank}名": f"行业前{rank}名_提示公司未清洗" for rank in (2, 4, 5, 6, 7, 8, 10)},
}
KEYS = ["StkcdRecall", "td"]
CONTROLS = (
    [f"ownEA_tm{day}" for day in range(10, 0, -1)] + ["ownEA"]
    + [f"ownEA_tp{day}" for day in range(1, 11)]
    + ["ownOtherEventER", "ownPerformanceForecastBrief",
       "aesIncrease", "aesDecrease", "logIncreaseAEV", "logDecreaseAEV"]
)
OUTCOMES = {window: f"chAdjreturn_t_tp{window}_Recall_w" for window in range(1, 51)}
PERCENT_FIELDS = ["coef", "se", "ci_low", "ci_high"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--spec", choices=VERSIONS, help="省略时同时估计两种固定效应。")
    parser.add_argument("--returns", nargs="+", choices=list(RETURN_FOLDERS), default=list(RETURN_FOLDERS))
    parser.add_argument("--cues", nargs="+", choices=list(CUES), default=list(CUES))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="核对版本后从已有窗口继续。")
    mode.add_argument("--replace", action="store_true", help="从头重算并替换选定口径的已有结果。")
    mode.add_argument("--check-windows", type=int, nargs="+", choices=list(OUTCOMES),
                      help="只计算并打印指定窗口，不写结果。")
    args = parser.parse_args()
    for values in (args.cues, args.returns, args.check_windows or []):
        if len(values) != len(set(values)):
            parser.error("提示、收益或窗口选择存在重复。")
    return args


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_panels(labels, cues):
    """先核对各摘要，再确认跨提示共享收益表、跨收益共享事件表。"""
    panels = {}
    for label in labels:
        for cue in cues:
            path = PANELS / CUES[cue] / label / "最终回归面板_筛样规格5.json"
            info = read_panel_info(path)
            require((info["start_year"], info["end_year"], info["regression_sample_spec"])
                    == (2005, 2025, 5), path)
            require(info["return_label"] == label and info["cue_label"].split("_")[0] == cue, path)
            require(info["key_duplicate_count"] == 0 and info["cue_column"] == "quarterLag1size90plus", path)
            panels[label, cue] = info
            for name, anchor in (
                ("base", (labels[0], cues[0])),
                ("events", (labels[0], cue)),
                ("returns", (label, cues[0])),
            ):
                require(info["blocks"][name]["file"] == panels[anchor]["blocks"][name]["file"],
                        f"{path} 的{name}共享表版本冲突")
    return panels


def read_block(info, name, columns):
    block = info["blocks"][name]
    data = pq.ParquetFile(block["file"]["path"]).read(columns=columns, use_threads=False)
    require(len(data) == block["rows"] and all(not data[key].null_count for key in KEYS),
            f"{name}行数或主键异常")
    return data


def shared_data(panels, label, cues):
    """校验稀疏事件表的底表行号与公司日键，只保留正提示行的位置。"""
    base = read_block(panels[label, cues[0]], "base", KEYS + ["Trddt", "Filling"] + CONTROLS)
    stocks = base["StkcdRecall"].cast("int32").to_numpy()
    days = base["td"].to_numpy()
    positions = {}
    for cue in cues:
        info = panels[label, cue]
        column = info["cue_column"]
        events = read_block(info, "events", KEYS + ["base_row", column])
        index = events["base_row"].to_numpy()
        require(np.issubdtype(index.dtype, np.integer) and len(index) > 0
                and index.min() >= 0 and index.max() < len(base), f"{cue}事件位置越界")
        require(len(np.unique(index)) == len(index), f"{cue}事件位置重复")
        require(np.array_equal(stocks[index], events["StkcdRecall"].cast("int32").to_numpy())
                and np.array_equal(days[index], events["td"].to_numpy()), f"{cue}公司日错位")
        indicator = events[column].to_numpy()
        require(np.isin(indicator, [0, 1]).all(), f"{cue}主提示异常")
        positions[cue] = index[indicator == 1]
    return base, positions


def prepare_sample(label, panels, base, positions):
    """同一收益下按规格5筛选。矩阵依次存放27个控制变量和各提示列。"""
    info = panels[label, next(iter(positions))]
    returns = read_block(info, "returns", KEYS + ["keep_spec5"])
    require(all(base[key].equals(returns[key]) for key in KEYS), f"{label}收益与底表错位")
    keep = returns["keep_spec5"].to_numpy()
    require(keep.dtype == np.bool_ and keep.any(), f"{label}筛样标记异常")
    firms = pd.factorize(base["StkcdRecall"].cast("int32").to_numpy()[keep])[0]
    dates, calendar = pd.factorize(base["Trddt"].to_numpy()[keep], sort=True)
    require(dates.min() >= 0 and len(np.unique(firms * len(calendar) + dates)) == len(firms),
            f"{label}公司日键异常")
    quarters = pd.DatetimeIndex(calendar).to_period("Q").asi8[dates]
    order = np.argsort(quarters, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(quarters[order])) + 1)
    require(len(groups) == 84, f"{label}年度季度数异常")
    filling = base["Filling"].to_numpy()[keep]
    require(np.isin(filling, [0, 1]).all(), f"{label}填充标记异常")

    matrix = np.empty((len(firms), len(CONTROLS) + len(positions)), dtype=np.float32)
    for column, name in enumerate(CONTROLS):
        matrix[:, column] = base[name].to_numpy()[keep]
    for column, (cue, index) in enumerate(positions.items(), len(CONTROLS)):
        indicator = np.zeros(len(base), dtype=np.uint8)
        indicator[index] = 1
        matrix[:, column] = indicator[keep]
        require(len(firms) == panels[label, cue]["rows"], f"{label}{cue}行数异常")
        require(np.count_nonzero(matrix[:, column]) == panels[label, cue]["positive_cue_rows"],
                f"{label}{cue}正提示日数异常")
    require(np.isfinite(matrix).all(), f"{label}控制或提示变量缺失")
    return keep, matrix, firms, dates, groups, filling


def select_rows(indices, firms, dates, with_dates):
    """每季度内先用窗口有效样本识别单例，双固定效应时递归删除至收敛。"""
    while len(indices):
        stocks = firms[indices]
        drop = np.bincount(stocks)[stocks] == 1
        if with_dates:
            days = dates[indices]
            drop |= np.bincount(days)[days] == 1
        if not drop.any():
            break
        indices = indices[~drop]
    return indices


def absorb(matrix, outcome, firms, dates, groups, with_dates):
    """逐季度投影，保留回归行号、固定效应实际秩和吸收前各列总和。"""
    valid = np.isfinite(outcome)
    selected = [
        select_rows(group[valid[group]], firms, dates, with_dates)
        for group in groups
    ]
    rows = np.concatenate(selected)
    require(len(rows) > 0, "删除单例后窗口无观测")
    rank = 0
    offset = 0
    within = np.empty((len(rows), matrix.shape[1] + 1), dtype=np.float64)
    totals = np.zeros(within.shape[1])
    for indices in selected:
        if not len(indices):
            continue
        firm_codes, levels = pd.factorize(firms[indices])
        rank += len(levels)
        values = within[offset:offset + len(indices)]
        values[:, :-1] = matrix[indices]
        values[:, -1] = outcome[indices]
        offset += len(indices)
        if with_dates:
            totals += values.sum(axis=0)
            day_codes, days = pd.factorize(dates[indices])
            incidence = sparse.csr_matrix((np.ones(len(indices)), (firm_codes, day_codes)))
            components = connected_components(incidence.T @ incidence, directed=False, return_labels=False)
            rank += len(days) - int(components)
            values[:] = _residualize_quarter_block(values, firm_codes, day_codes)
        else:
            sums = sparse.csr_matrix((np.ones(len(indices)), (firm_codes, np.arange(len(indices)))))
            means = (sums @ values) / np.bincount(firm_codes)[:, None]
            values -= means[firm_codes]
    return within, rows, rank, totals, int(valid.sum()) - len(rows)


def estimate_window(matrix, outcome, firms, dates, groups, filling, with_dates):
    """共同剔除控制项，逐列单独估计提示系数。聚类编号跨季度保持一致。"""
    within, rows, rank, totals, dropped = absorb(matrix, outcome, firms, dates, groups, with_dates)
    stocks, days = firms[rows], dates[rows]
    nobs = len(rows)
    firm_count = int(np.count_nonzero(np.bincount(stocks)))
    date_count = int(np.count_nonzero(np.bincount(days)))
    control_count = len(CONTROLS)
    slopes = control_count + 1
    degrees = nobs - rank - slopes
    require(degrees > 0 and min(firm_count, date_count) > 1, "自由度或聚类数异常")
    scale = (nobs - 1) / (nobs - slopes - 1)
    critical = stats.t.ppf(0.975, degrees)

    controls = within[:, :control_count]
    targets = within[:, control_count:]
    cross = within.T @ within
    control_cross = cross[:control_count, :control_count]
    require(np.linalg.cond(control_cross) < 1e6, "控制变量交叉积条件数过高")
    projection = np.linalg.solve(control_cross, cross[:control_count, control_count:])
    residuals = np.empty((targets.shape[1], nobs), dtype=np.float64)
    for start in range(0, nobs, 200_000):
        chunk = slice(start, start + 200_000)
        residuals[:, chunk] = (targets[chunk] - controls[chunk] @ projection).T

    if with_dates:
        centered = outcome[rows].astype(np.float64) - totals[-1] / nobs
        total_ss = centered @ centered
        require(total_ss > 0, "收益总离差平方和为零")
        filled = int(filling[rows].sum())
    results = []
    for column, cue in enumerate(residuals[:-1], control_count):
        denominator = cue @ cue
        require(denominator > 1e-10, "提示被固定效应或控制变量吸收")
        coefficient = (cue @ residuals[-1]) / denominator
        errors = residuals[-1] - coefficient * cue
        score = errors * cue / denominator
        firm_score = np.bincount(stocks, weights=score)
        date_score = np.bincount(days, weights=score)
        variance = scale * (
            firm_count / (firm_count - 1) * (firm_score @ firm_score)
            + date_count / (date_count - 1) * (date_score @ date_score)
            - nobs / (nobs - 1) * (score @ score)
        )
        require(np.isfinite(variance) and variance > 0, "双向聚类方差异常")
        error = np.sqrt(variance)
        lower, upper = coefficient - critical * error, coefficient + critical * error
        require(np.isfinite([coefficient, lower, upper]).all(), "提示系数或区间异常")
        if not with_dates:
            results.append(dict(coef=coefficient, se=error, ci_low=lower, ci_high=upper, nobs=nobs))
            continue

        # 显式常数模型在吸收后加回全样本均值，以此还原29列交叉积矩阵。
        columns = [column, *range(control_count)]
        means = np.r_[1.0, totals[columns] / nobs]
        restored = nobs * np.outer(means, means)
        restored[1:, 1:] += cross[np.ix_(columns, columns)]
        condition = float(np.linalg.cond(restored))
        require(np.isfinite(condition) and condition < 1e12, "解释变量矩阵条件数异常")
        statistic = coefficient / error
        probability = 2 * stats.t.sf(abs(statistic), degrees)
        results.append({
            "线索系数": coefficient * 100, "聚类标准误": error * 100,
            "置信区间下界": lower * 100, "置信区间上界": upper * 100,
            "t值": statistic, "p值": probability, "显著性": significance_stars(probability),
            "回归样本量": nobs, "被提示公司聚类数": firm_count, "日期聚类数": date_count,
            "删除单例组观测数": dropped, "正提示公司日数": int(totals[column]),
            "填充起始日数": filled, "残差自由度": degrees, "固定效应实际秩": rank,
            "解释变量矩阵条件数": condition, "系数求解方法": "分季度吸收固定效应后逐提示残差回归",
            "R方": max(1 - (errors @ errors) / total_ss, 0.0),
        })
    return results

@dataclass
class Curve:
    """一张图对应一套输入签名、正式路径和按窗口编号索引的进度。"""

    title: str
    result: Path
    progress: Path
    image: Path
    specification: dict
    run_info: dict
    rows: dict = field(default_factory=dict)

    @property
    def with_dates(self):
        return self.progress == self.result


def make_curve(info, spec):
    cue, label = info["cue_label"], info["return_label"]
    folder, _, tag = main_result_labels(cue, label, 5)
    directory = OUTPUT / f"{VERSIONS.index(spec) + 1:02d}_{spec}" / folder
    stem = f"图2_{spec}_{tag}"
    result = directory / "回归数据" / f"{stem}.csv"
    image = directory / "图片" / f"{stem}.png"
    path = Path(info["output_path"]).with_suffix(".json")
    inputs = {
        "固定效应": spec,
        "面板": panel_signature(path, info),
        "脚本": {
            source.name: hashlib.sha256(source.read_bytes()).hexdigest()
            for source in (Path(__file__), MODULES / "图2图3扩展_日期固定效应回归公共模块.py")
        },
        "依赖版本": {name: version(name) for name in ("numpy", "pandas", "scipy", "pyarrow")},
    }
    signature = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    title = f"收益动态和长期反转：{cue}提示\n{label}；合并筛样规格5"
    if spec == VERSIONS[0]:
        progress = result.with_name(f"{stem}_逐窗口进度.csv")
        return Curve(title + "；公司×年度季度固定效应", result, progress, image,
                     {}, {"signature": signature})

    specification = {
        "提示口径名称": cue, "被解释变量口径名称": label, "合并筛样规格": "5",
        "口径标识": regression_spec_id(cue, label, 5),
        "提示变量": info["cue_column"], "新闻来源": "datago_segmented",
        "表2规格": "(6)", "日期固定效应": "是", "被提示公司×年度季度固定效应": "是",
        "控制变量": "是", "结果单位": "百分点", "有限样本修正": "是",
        "口径说明": (
            f"{cue}提示；被解释变量：{label}；"
            "个人365天共同覆盖排除；一级供应链及同行业排除；"
            "提示方保留金融和房地产；被提示方沿用非金融等基础资格、保留房地产，"
            "不追加市值和60个月交易史筛选；2005—2009年数行者报刊、"
            "2010—2025年数行者网络；允许合格填充日起点；保留全部年份"
        ),
    }
    stamp = path.stat()
    run_info = {
        "输入面板路径": str(path.resolve()), "输入面板字节数": str(stamp.st_size),
        "输入面板修改时间纳秒": str(stamp.st_mtime_ns), "计算版本": signature,
    }
    title += ("\n个人365天排除；数行者分段新闻；合格填充日起点；全部年份\n"
              "固定效应：被提示公司×年度季度；交易日期（事件起点）")
    return Curve(title, result, result, image, specification, run_info)


def restore(curve, args):
    """先检查所有目标文件，拒绝将传统回归、其他输入或其他版本的窗口混入批量进度。"""
    if args.check_windows or args.replace:
        return
    if not any(path.exists() for path in (curve.progress, curve.result, curve.image)):
        return
    if not args.resume or not curve.progress.is_file():
        raise FileExistsError(f"已有图2文件，请核对续算或重算范围：{curve.result}")
    expected = {**curve.specification, **curve.run_info}
    saved = pd.read_csv(curve.progress, dtype={key: str for key in expected},
                        keep_default_na=False, float_precision="round_trip")
    require(not saved.empty, curve.progress)
    for key, value in expected.items():
        require(key in saved and saved[key].eq(value).all(), f"{curve.progress}的{key}不一致")

    if curve.with_dates:
        window_key = "窗口序号"
        fields = ["线索系数", "聚类标准误", "置信区间下界", "置信区间上界", "回归样本量",
                  "t值", "p值", "残差自由度", "固定效应实际秩", "解释变量矩阵条件数", "R方",
                  "被提示公司聚类数", "日期聚类数", "删除单例组观测数", "正提示公司日数", "填充起始日数"]
        require(saved["残差自由度"].gt(0).all() and saved["p值"].between(0, 1).all()
                and saved["系数求解方法"].ne("").all(), curve.progress)
    else:
        window_key = "window"
        fields = [*PERCENT_FIELDS, "nobs"]
    windows = saved[window_key]
    require(windows.isin(list(OUTCOMES)).all() and windows.is_unique, curve.progress)
    coefficient, error, lower, upper, count = fields[:5]
    require(np.isfinite(saved[fields].to_numpy(dtype=float)).all()
            and saved[error].gt(0).all() and saved[count].gt(0).all()
            and saved[count].mod(1).eq(0).all()
            and saved[coefficient].between(saved[lower], saved[upper]).all(), curve.progress)
    for row in saved.to_dict("records"):
        window = int(row[window_key])
        if curve.with_dates:
            require(row["因变量"] == OUTCOMES[window] and row["事件窗口"] == f"[t, t+{window}]"
                    and row["显著性"] == significance_stars(row["p值"]), curve.progress)
        curve.rows[window] = row


def draw_date_figure(table, title, path):
    """日期版每个窗口使用其残差自由度计算三档区间。"""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path("/System/Library/Fonts/Hiragino Sans GB.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=str(font)).get_name()]
    plt.rcParams["axes.unicode_minus"] = False
    figure, axis = plt.subplots(figsize=(10, 5))
    windows = table["窗口序号"]
    coefficients = table["线索系数"]
    for order, (level, color, width) in enumerate((
        (99, "#bdbdbd", 0.8), (95, "#78909c", 1.6), (90, "#1f4e79", 2.8),
    ), 1):
        radius = stats.t.ppf((1 + level / 100) / 2, table["残差自由度"]) * table["聚类标准误"]
        axis.vlines(windows, coefficients - radius, coefficients + radius,
                    colors=color, linewidth=width, zorder=order,
                    label=f"{level}%置信区间（{100 - level}%水平）")
    colors = np.where(table["p值"] < 0.10, "#d62728", "#1a1a1a")
    axis.scatter(windows, coefficients, color=colors, s=16, zorder=4)
    axis.scatter([], [], color="#d62728", s=16, label="红点：10%水平显著")
    axis.axhline(0, color="#333333", linewidth=0.8)
    axis.set_title(title, fontsize=12)
    axis.set_xlabel("事件窗口")
    axis.set_ylabel("提示变量系数（百分点）")
    ticks = [1, *range(5, 51, 5)]
    axis.set_xticks(ticks, [f"[t,t+{tick}]" for tick in ticks])
    axis.legend(loc="upper right", frameon=False, fontsize=9, handlelength=1.4)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(direction="out")
    figure.tight_layout()
    figure.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def save_curve(curve, temporary):
    """逐窗写入进度。全部50窗完成后发布图片和正式结果，每个文件均先暂存再替换。"""
    table = pd.DataFrame([curve.rows[window] for window in sorted(curve.rows)])
    curve.progress.parent.mkdir(parents=True, exist_ok=True)
    progress = temporary / curve.progress.name
    table.to_csv(progress, index=False, encoding="utf-8-sig")
    if curve.rows.keys() != OUTCOMES.keys():
        progress.replace(curve.progress)
        return

    curve.image.parent.mkdir(parents=True, exist_ok=True)
    image = temporary / curve.image.name
    if curve.with_dates:
        draw_date_figure(table, curve.title, image)
    else:
        table = table.drop(columns="signature")
        table[PERCENT_FIELDS] *= 100
        table.to_csv(temporary / curve.result.name, index=False, encoding="utf-8-sig")
        draw_dynamic_figure(table, curve.title, image)
        (temporary / curve.result.name).replace(curve.result)
    image.replace(curve.image)
    progress.replace(curve.progress)
    print(f"完成：{curve.image}", flush=True)


def run_return(label, panels, base, positions, curves, windows, temporary):
    """收益列逐窗读取，一次只保留一个收益窗口的两种固定效应所需数据。"""
    keep, matrix, firms, dates, groups, filling = prepare_sample(label, panels, base, positions)
    info = panels[label, next(iter(positions))]
    returns = pq.ParquetFile(info["blocks"]["returns"]["file"]["path"])
    for window in sorted(set(windows) | {1, 10}):
        column = OUTCOMES[window]
        outcome = returns.read(columns=[column], use_threads=False)[column].to_numpy()[keep].astype("float32")
        require(not np.isinf(outcome).any(), f"{label}窗口{window}存在无穷值")
        if window in (1, 10):
            require(np.isfinite(outcome).all(), f"{label}基础窗口{window}缺失")
        if window not in windows:
            continue
        for spec, group in curves.items():
            if all(window in curve.rows for curve in group):
                continue
            print(f"{label} {spec} 窗口{window}", flush=True)
            estimates = estimate_window(matrix, outcome, firms, dates, groups, filling, spec == VERSIONS[1])
            for cue, curve, estimate in zip(positions, group, estimates, strict=True):
                if window in curve.rows:
                    continue
                if temporary is None:
                    display = estimate
                    if not curve.with_dates:
                        display = {
                            "线索系数": estimate["coef"] * 100, "聚类标准误": estimate["se"] * 100,
                            "置信区间下界": estimate["ci_low"] * 100, "置信区间上界": estimate["ci_high"] * 100,
                            "回归样本量": estimate["nobs"],
                        }
                    print(cue, "（百分点）", json.dumps(display, ensure_ascii=False, allow_nan=False), flush=True)
                    continue
                if curve.with_dates:
                    row = {**curve.specification, "窗口序号": window, "事件窗口": f"[t, t+{window}]",
                           "因变量": column, **estimate, **curve.run_info}
                else:
                    row = {"window": window, **estimate, **curve.run_info}
                curve.rows[window] = row
                save_curve(curve, temporary)


def run_batch(args):
    specs = [args.spec] if args.spec else VERSIONS
    panels = load_panels(args.returns, args.cues)
    batches = {}
    for label in args.returns:
        batches[label] = {}
        for spec in specs:
            group = [make_curve(panels[label, cue], spec) for cue in args.cues]
            for curve in group:
                restore(curve, args)
            batches[label][spec] = group

    base, positions = shared_data(panels, args.returns[0], args.cues)
    if args.check_windows:
        for label, curves in batches.items():
            run_return(label, panels, base, positions, curves, args.check_windows, None)
        return

    staging = ROOT / "work" / "图2结果暂存"
    staging.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=staging) as directory:
        temporary = Path(directory)
        for label, curves in batches.items():
            pending = set()
            for group in curves.values():
                for curve in group:
                    pending.update(OUTCOMES.keys() - curve.rows.keys())
                    if len(curve.rows) == len(OUTCOMES) and not (curve.image.is_file() and curve.result.is_file()):
                        save_curve(curve, temporary)
            if pending:
                run_return(label, panels, base, positions, curves, pending, temporary)


def main():
    args = parse_args()
    if args.check_windows:
        run_batch(args)
        return
    # 从进度核对到最终发布仅允许一个批量写入进程，进程退出时自动释放锁。
    with Path(__file__).open("rb") as script:
        try:
            fcntl.flock(script, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("已有图2批量进程正在写入，请先核对运行状态。") from error
        run_batch(args)


if __name__ == "__main__":
    main()
