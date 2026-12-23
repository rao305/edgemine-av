"""Ground-truth sequences for the RefAV scenario mining evaluation.

Reproduces refAV.dataset_conversion.convert_log_prompt_df: for every (log, prompt) pair the
mining annotations are turned into frames at the 2 Hz evaluation timestamps, cuboids are moved
from the egovehicle frame to the city frame, and each cuboid is labeled referred (0), related
(1) or other (2). Track ids are the position of the track uuid in the order of first
appearance within the log, as in the official conversion. The is_positive flags (including
ambiguous timestamps) are added afterwards by evaluation.roi_filter.assign_is_positive.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from edgemine_av.data.av2_loader import load_ego_poses
from edgemine_av.scene.context import quats_to_matrices, yaw_from_matrices

EVAL_STRIDE = 5
CATEGORY_LABEL = {"REFERRED_OBJECT": 0, "RELATED_OBJECT": 1, "OTHER_OBJECT": 2}


def load_val_annotations(path: str | Path, log_ids: list[str] | None = None) -> pd.DataFrame:
    cols = [
        "log_id",
        "prompt",
        "track_uuid",
        "mining_category",
        "timestamp_ns",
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
    ]
    df = pd.read_feather(path, columns=cols)
    if log_ids is not None:
        df = df[df["log_id"].isin(set(log_ids))]
    return df.reset_index(drop=True)


def build_log_ground_truth(
    log_id: str, log_ann: pd.DataFrame, log_dir: str | Path, prompts: list[str]
) -> dict[tuple[str, str], list[dict]]:
    """Ground-truth sequences for all prompts of one log (frames without is_positive)."""
    log_ann = log_ann.reset_index(drop=True)
    timestamps = np.sort(log_ann["timestamp_ns"].unique().astype(np.int64))
    eval_ts = timestamps[::EVAL_STRIDE]
    uuid_order = list(pd.unique(log_ann["track_uuid"]))
    uuid_index = {u: i for i, u in enumerate(uuid_order)}

    poses = load_ego_poses(log_dir).set_index("timestamp_ns")
    ep = poses.loc[eval_ts]
    ego_rot = quats_to_matrices(ep[["qw", "qx", "qy", "qz"]].to_numpy())
    ego_trans = ep[["tx_m", "ty_m", "tz_m"]].to_numpy(dtype=np.float64)

    # Geometry of every cuboid at the evaluation timestamps, shared by all prompts.
    sub = log_ann[log_ann["timestamp_ns"].isin(eval_ts)].copy()
    sub["_row"] = np.arange(len(sub))
    t_pos = {int(t): j for j, t in enumerate(eval_ts)}
    tj = sub["timestamp_ns"].map(t_pos).to_numpy()
    obj_rot = quats_to_matrices(sub[["qw", "qx", "qy", "qz"]].to_numpy())
    city_rot = np.einsum("nij,njk->nik", ego_rot[tj], obj_rot)
    yaw = yaw_from_matrices(city_rot)
    ego_xyz = sub[["tx_m", "ty_m", "tz_m"]].to_numpy(dtype=np.float64)
    city_xyz = np.einsum("nij,nj->ni", ego_rot[tj], ego_xyz) + ego_trans[tj]
    size = sub[["length_m", "width_m", "height_m"]].to_numpy(dtype=np.float32)
    track = sub["track_uuid"].map(uuid_index).to_numpy(dtype=np.int32)

    out: dict[tuple[str, str], list[dict]] = {}
    for prompt in prompts:
        p_rows = sub["prompt"].to_numpy() == prompt
        labels = sub["mining_category"].map(CATEGORY_LABEL).to_numpy(dtype=np.int32)
        frames = []
        for j, ts in enumerate(eval_ts):
            m = p_rows & (tj == j)
            n = int(m.sum())
            lab = labels[m]
            frames.append(
                {
                    "timestamp_ns": int(ts),
                    "ego_translation_m": [float(v) for v in ego_trans[j]],
                    "translation_m": city_xyz[m].reshape(n, 3),
                    "size": size[m].reshape(n, 3),
                    "yaw": yaw[m].astype(np.float32),
                    "label": lab,
                    "name": np.array(
                        [
                            {0: "REFERRED_OBJECT", 1: "RELATED_OBJECT", 2: "OTHER_OBJECT"}[int(v)]
                            for v in lab
                        ],
                        dtype="<U31",
                    ),
                    "track_id": track[m],
                    "score": np.ones(n, dtype=np.float32),
                }
            )
        out[(log_id, prompt)] = frames
    return out


def prediction_frames(ctx, score: np.ndarray, min_score: float = 0.0) -> list[dict]:
    """Turn an (N, T) score array into evaluation frames at the 2 Hz timestamps.

    Every present track with a score above min_score is emitted as a referred object with that
    score, so the official per-prompt threshold sweep decides the operating point. Track ids
    are the SceneContext track indices, which are consistent over time within the log.
    """
    ev = ctx.eval_indices
    frames = []
    ids = np.arange(ctx.n_tracks, dtype=np.int32)
    for t in ev:
        s = np.asarray(score[:, t], dtype=np.float64)
        m = ctx.present[:, t] & (s > min_score)
        n = int(m.sum())
        frames.append(
            {
                "timestamp_ns": int(ctx.timestamps_ns[t]),
                "ego_translation_m": [float(ctx.x[0, t]), float(ctx.y[0, t]), float(ctx.z[0, t])],
                "translation_m": np.stack([ctx.x[m, t], ctx.y[m, t], ctx.z[m, t]], axis=1).reshape(
                    n, 3
                ),
                "size": np.stack([ctx.length[m, t], ctx.width[m, t], ctx.height[m, t]], axis=1)
                .astype(np.float32)
                .reshape(n, 3),
                "yaw": ctx.yaw[m, t].astype(np.float32),
                "label": np.zeros(n, dtype=np.int32),
                "name": np.array(["REFERRED_OBJECT"] * n, dtype="<U31"),
                "track_id": ids[m],
                "score": s[m].astype(np.float32),
            }
        )
    return frames
