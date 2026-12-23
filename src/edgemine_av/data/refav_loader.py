"""Load RefAV (Argoverse 2 scenario mining) log-prompt pairs and ground-truth labels.

The scenario mining add-on lives at s3://argoverse/tasks/scenario_mining/ and is
downloaded by scripts/download_data.py into data/refav/.

log_prompt_pairs_{train,val,test}.json
    Mapping log_id -> [prompt, ...].
scenario_mining_{train,val}_annotations.feather
    One row per cuboid, timestamp and (log, prompt) pair. Columns:
    log_id, prompt, track_uuid, mining_category, timestamp_ns, generation_type,
    category, length_m, width_m, height_m, qw, qx, qy, qz, tx_m, ty_m, tz_m,
    num_interior_pts. Cuboid poses are in the egovehicle frame at
    timestamp_ns (10 Hz lidar timestamps). mining_category is one of
    REFERRED_OBJECT, RELATED_OBJECT or OTHER_OBJECT. The table also contains
    one EGO_VEHICLE cuboid per timestamp.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REFERRED_OBJECT = 0
RELATED_OBJECT = 1
OTHER_OBJECT = 2
MINING_CATEGORY_TO_LABEL = {
    "REFERRED_OBJECT": REFERRED_OBJECT,
    "RELATED_OBJECT": RELATED_OBJECT,
    "OTHER_OBJECT": OTHER_OBJECT,
}

# The official evaluation keeps every 5th lidar timestamp (10 Hz -> 2 Hz).
EVALUATION_STRIDE = 5

ANNOTATION_COLUMNS = [
    "log_id",
    "prompt",
    "track_uuid",
    "mining_category",
    "timestamp_ns",
    "generation_type",
    "category",
    "length_m",
    "width_m",
    "height_m",
    "qw",
    "qx",
    "qy",
    "qz",
    "tx_m",
    "ty_m",
    "tz_m",
    "num_interior_pts",
]


def load_log_prompt_pairs(path: str | Path) -> dict[str, list[str]]:
    """Read a log_prompt_pairs_*.json file."""
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of log_id to prompts")
    return {str(k): [str(p) for p in v] for k, v in data.items()}


def iter_pairs(pairs: dict[str, list[str]]) -> list[tuple[str, str]]:
    """Flatten the mapping into (log_id, prompt) pairs in file order."""
    return [(log_id, p) for log_id, prompts in pairs.items() for p in prompts]


def load_mining_annotations(
    path: str | Path, columns: list[str] | None = None, log_ids: list[str] | None = None
) -> pd.DataFrame:
    """Read the scenario mining annotations feather file and check its schema."""
    df = pd.read_feather(path, columns=columns)
    missing = [c for c in (columns or ANNOTATION_COLUMNS) if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if log_ids is not None:
        df = df[df["log_id"].isin(set(log_ids))].reset_index(drop=True)
    return df


@dataclass(frozen=True)
class PairStats:
    """Counts describing a RefAV split."""

    num_logs: int
    num_prompts: int
    num_pairs: int
    num_positive_pairs: int
    num_negative_pairs: int


def pair_labels(annotations: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (log_id, prompt) with is_positive.

    A pair is positive when at least one cuboid is labeled REFERRED_OBJECT.
    This is the unfiltered label; the official evaluation additionally marks
    timestamps whose referred objects all fall outside 50 m or the map ROI as
    ambiguous (see evaluation_timestamps).
    """
    referred = annotations["mining_category"] == "REFERRED_OBJECT"
    return (
        annotations.assign(_ref=referred)
        .groupby(["log_id", "prompt"], sort=False)["_ref"]
        .any()
        .rename("is_positive")
        .reset_index()
    )


def split_stats(pairs: dict[str, list[str]], annotations: pd.DataFrame | None = None) -> PairStats:
    """Count logs, unique prompts and pairs, plus positive/negative pairs if labels are given."""
    flat = iter_pairs(pairs)
    pos = neg = 0
    if annotations is not None:
        labels = pair_labels(annotations)
        pos = int(labels["is_positive"].sum())
        neg = int(len(labels) - pos)
    return PairStats(
        num_logs=len(pairs),
        num_prompts=len({p for _, p in flat}),
        num_pairs=len(flat),
        num_positive_pairs=pos,
        num_negative_pairs=neg,
    )


def evaluation_timestamps(timestamps_ns: np.ndarray, stride: int = EVALUATION_STRIDE) -> np.ndarray:
    """Timestamps kept by the official evaluation: sorted unique timestamps, every stride."""
    return np.sort(np.unique(np.asarray(timestamps_ns, dtype=np.int64)))[::stride]


def referred_timestamps(pair_df: pd.DataFrame) -> np.ndarray:
    """Evaluation timestamps at which the pair has at least one referred object."""
    ts = evaluation_timestamps(pair_df["timestamp_ns"].to_numpy())
    ref = pair_df.loc[pair_df["mining_category"] == "REFERRED_OBJECT", "timestamp_ns"].unique()
    return ts[np.isin(ts, ref)]
