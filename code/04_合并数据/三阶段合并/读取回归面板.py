"""表2和图2共用的面板入口。传入完整面板路径，或传入第三阶段摘要按三表组合。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


DAY_KEYS = ["StkcdRecall", "td"]
CUE_COLUMN = "quarterLag1size90plus"
FUTURE_FLAGS = [f"cue_tp{i}" for i in range(1, 11)]
# 第二阶段按最大值聚合的标记，以及筛样前生成的干扰分组标记。
CUE_FLAGS = [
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
] + [
    f"{level}Interference{weight}Lag1{group}"
    for level in ("low", "high")
    for weight in ("EW", "VW")
    for group in ("S90p", "S5090")
]

CUE_COUNTS = [
    "nrCuesLag1S90p",
    "nrCuesLag1S5090",
    "nrCuesLag1S1050",
    "nrCuesLag1S10m",
    "nrCuesLag1AnnualS90p",
    "nrCuesLag1Q1S90p",
]


def file_stamp(path: Path) -> dict:
    """记录输入文件版本，供共享表复用和断点续算核对。"""
    stat = path.stat()
    return {"path": str(path.resolve()), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def key_bytes(frame: pd.DataFrame) -> bytes:
    """按物理行序计算公司日键的逐行指纹，可按批次连续更新摘要。"""
    return pd.util.hash_pandas_object(frame[DAY_KEYS], index=False).to_numpy().tobytes()


def read_panel_info(path: Path) -> dict:
    """完整面板只依赖同名摘要。直接传入摘要时，按其中登记的三张表读取。"""
    summary = path.with_suffix(".json")
    info = json.loads(summary.read_text(encoding="utf-8"))
    required = {
        "cue_definition", "cue_label", "industry_top_n", "cue_column",
        "return_definition", "return_label", "regression_sample_spec", "output_path",
    }
    missing = required - info.keys()
    if missing:
        raise ValueError(f"面板摘要缺少字段：{sorted(missing)}。")
    spec = int(info["regression_sample_spec"])
    if spec not in (5, 6) or path.stem != f"最终回归面板_筛样规格{spec}":
        raise ValueError("面板文件名与摘要中的筛样规格不一致。")
    output = Path(info["output_path"])
    if path.suffix == ".json":
        if output.with_suffix(".json").resolve() != summary.resolve() or "blocks" not in info:
            raise ValueError("请选择第三阶段生成的三表组合摘要。")
        check_blocks(info)
    elif path.suffix not in (".csv", ".parquet") or output.resolve() != path.resolve():
        raise ValueError("口径摘要对应的面板与本次选择不一致。")
    elif path.suffix == ".parquet" and file_stamp(path) != info["panel_file"]:
        raise ValueError("独立面板与摘要记录的版本不一致。")
    return info


def check_blocks(info: dict) -> None:
    """防止跨口径、跨批次拼接。三张表必须来自同一批筛样前公司日。"""
    blocks = info["blocks"]
    for name in ("base", "returns", "events"):
        block = blocks[name]
        if file_stamp(Path(block["file"]["path"])) != block["file"]:
            raise ValueError(f"共享表已变化，请重新核对组合摘要：{name}")
        if block["base_key_hash"] != blocks["base"]["base_key_hash"]:
            raise ValueError("共享表登记的公司日主键不一致。")
        if name != "base" and block["inputs"]["sources"]["base"] != blocks["base"]["file"]:
            raise ValueError("收益表或事件表对应的底表版本不一致。")
    if blocks["returns"]["return_definition"] != info["return_definition"]:
        raise ValueError("收益表与摘要的收益口径不一致。")
    for field in ("cue_definition", "cue_label", "industry_top_n", "cue_column"):
        if blocks["events"][field] != info[field]:
            raise ValueError(f"事件表与摘要口径不一致：{field}")


def panel_signature(path: Path, info: dict) -> dict:
    """续算时核对实际读取的全部数据文件、口径摘要和读取代码。"""
    files = [path]
    if path.suffix == ".json":
        files = [Path(block["file"]["path"]) for block in info["blocks"].values()]
    return {
        "files": [file_stamp(file) for file in files],
        "summary": hashlib.sha256(path.with_suffix(".json").read_bytes()).hexdigest(),
        "reader": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def fill_cue_indicators(frame: pd.DataFrame) -> None:
    """非事件日仅补提示标记、次数和来源。连续值与盈余惊喜分组保留缺失。"""
    for column in CUE_FLAGS:
        if column in frame:
            frame[column] = frame[column].fillna(0).astype("int8")
    for column in CUE_COUNTS:
        if column in frame:
            frame[column] = frame[column].fillna(0)
    source = "cueReportSourcesLag1S90p"
    if source in frame:
        frame[source] = frame[source].fillna("")


def iter_panel_batches(info: dict, columns=None):
    """同一条组合路径用于第三阶段写出和回归时按需读列。"""
    import pyarrow.parquet as pq

    check_blocks(info)
    blocks = info["blocks"]
    base = pq.ParquetFile(blocks["base"]["file"]["path"])
    returns = pq.ParquetFile(blocks["returns"]["file"]["path"])
    event_path = blocks["events"]["file"]["path"]
    mask = f"keep_spec{info['regression_sample_spec']}"
    keep = returns.read(columns=[mask]).column(mask).to_numpy()
    if keep.dtype != np.bool_ or len(keep) != base.metadata.num_rows:
        raise ValueError("筛样标记缺失或行数与公司日底表不一致。")
    if not keep.any():
        raise ValueError("当前收益口径和筛样规格没有保留任何公司日。")

    # 需要未来标记时，先取全样本中通过当前筛样的正提示日，允许跨批次匹配。
    wanted = set(columns) if columns is not None else None
    future = [col for col in FUTURE_FLAGS if wanted is None or col in wanted]
    event_cols = None
    if wanted is not None:
        event_cols = [
            col for col in blocks["events"]["columns"]
            if col in wanted or col in [*DAY_KEYS, "base_row", CUE_COLUMN]
        ]
    events = pd.read_parquet(event_path, columns=event_cols, engine="pyarrow")
    # 按底表行号排序，在每一批读取时同时核对稀疏事件的股票和交易日。
    events = events.sort_values("base_row", ignore_index=True)
    positions = events.pop("base_row").to_numpy()
    if len(positions) and (positions.min() < 0 or positions.max() >= len(keep)):
        raise ValueError("提示事件对应的公司日位置越界。")
    if future:
        positive = events[CUE_COLUMN].eq(1) & keep[positions]
        cue_days = pd.MultiIndex.from_frame(events.loc[positive, DAY_KEYS])
    events = events.set_index(DAY_KEYS, verify_integrity=True)

    base_cols = [
        col for col in base.schema_arrow.names
        if wanted is None or col in wanted or col in DAY_KEYS
    ]
    ret_cols = [
        col for col in returns.schema_arrow.names
        if col in DAY_KEYS or (col.endswith("_w") and (wanted is None or col in wanted))
    ]
    batch_size = 250_000
    base_batches = base.iter_batches(batch_size=batch_size, columns=base_cols)
    ret_batches = returns.iter_batches(batch_size=batch_size, columns=ret_cols)
    digest = hashlib.sha256()
    offset = 0
    for base_batch, ret_batch in zip(base_batches, ret_batches, strict=True):
        daily = base_batch.to_pandas()
        values = ret_batch.to_pandas()
        if not daily[DAY_KEYS].equals(values[DAY_KEYS]):
            raise ValueError(f"公司日底表与收益表从第 {offset + 1} 行所在批次起错位。")
        digest.update(key_bytes(daily))
        start, stop = positions.searchsorted([offset, offset + len(daily)])
        if start < stop:
            event_rows = daily.iloc[positions[start:stop] - offset]
            if not pd.MultiIndex.from_frame(event_rows[DAY_KEYS]).equals(events.index[start:stop]):
                raise ValueError("事件表行号与公司日底表的实际主键不符。")
        selected = keep[offset:offset + len(daily)]
        offset += len(daily)
        if not selected.any():
            continue

        daily = daily.loc[selected].reset_index(drop=True)
        values = values.loc[selected].drop(columns=DAY_KEYS).reset_index(drop=True)
        daily_keys = pd.MultiIndex.from_frame(daily[DAY_KEYS])
        matched = events.reindex(daily_keys).reset_index(drop=True)
        fill_cue_indicators(matched)
        matched["cueDefinition"] = info["cue_definition"]
        if wanted is None or "industryTopN" in wanted:
            matched["industryTopN"] = pd.Series(
                info["industry_top_n"], index=daily.index, dtype="Int64",
            )
        for col in future:
            horizon = int(col.removeprefix("cue_tp"))
            target = pd.MultiIndex.from_arrays([daily["StkcdRecall"], daily["td"] + horizon])
            matched[col] = target.isin(cue_days).astype("int8")

        frame = pd.concat([daily, values, matched], axis=1)
        yield frame if columns is None else frame[columns]

    if offset != len(keep) or digest.hexdigest() != blocks["base"]["base_key_hash"]:
        raise ValueError("实际公司日键指纹与生成时不一致。")
    check_blocks(info)


def read_panel(path: Path, info: dict, columns: list, dtypes: dict) -> pd.DataFrame:
    """仅加载回归需要的列，沿用原回归脚本指定的数值精度。"""
    if path.suffix == ".csv":
        return pd.read_csv(path, usecols=columns, dtype=dtypes, encoding="utf-8-sig")
    if path.suffix == ".parquet":
        data = pd.read_parquet(path, columns=columns, engine="pyarrow")
        data = data.astype(dtypes, copy=False)
    else:
        parts = (part.astype(dtypes, copy=False) for part in iter_panel_batches(info, columns))
        data = pd.concat(parts, ignore_index=True)
    if len(data) != info["rows"]:
        raise ValueError("面板行数与摘要不一致。")
    return data
