"""Vision-only retrieval from the visual attribute index.

The vision-only baseline uses no 3D symbolic predicates. A track's score at an evaluation
timestamp comes from the CLIP similarity of its projected front-center crop to the prompt.
Tracks without a crop at that timestamp borrow the similarity of their nearest crop in time
(a track's appearance changes slowly), and tracks never seen by the front camera fall back to
the frame-level scene similarity, which carries no object-level evidence and is therefore
damped. The ego track always uses the frame-level similarity.

Raw cosine similarities are mapped to [0, 1] with a per-(log, prompt) min-max normalization,
so the official multi-threshold sweep sees a spread of scores. This uses no labels.
"""

from __future__ import annotations

import numpy as np

from edgemine_av.scene.context import EVAL_STRIDE, SceneContext
from edgemine_av.symbolic.compiler import QueryPlan, compile_prompt
from edgemine_av.symbolic.predicates import TrackMask
from edgemine_av.vision.index import VisualIndex

NO_CROP_DAMPING = 0.5


def minmax(x: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Min-max normalize finite values to [0, 1]; invalid entries become 0."""
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x) if valid is None else (np.isfinite(x) & valid)
    out = np.zeros_like(x)
    if not ok.any():
        return out
    lo, hi = float(x[ok].min()), float(x[ok].max())
    if hi - lo < 1e-9:
        out[ok] = 0.5
    else:
        out[ok] = (x[ok] - lo) / (hi - lo)
    return out


def nearest_eval_columns(n_times: int, stride: int = EVAL_STRIDE) -> np.ndarray:
    """For every time index, the column position of the nearest evaluation timestamp."""
    ev = np.arange(0, n_times, stride)
    t = np.arange(n_times)
    j = np.searchsorted(ev, t)
    j = np.clip(j, 1, max(len(ev) - 1, 1))
    if len(ev) == 1:
        return np.zeros(n_times, dtype=np.int64)
    left = ev[j - 1]
    right = ev[j]
    pick = np.where(t - left <= right - t, j - 1, j)
    return pick.astype(np.int64)


def fill_track_crops(crop_sim: np.ndarray) -> np.ndarray:
    """Fill NaN entries of (N, E) crop similarities with the nearest crop of the same track."""
    out = crop_sim.copy()
    e = crop_sim.shape[1]
    cols = np.arange(e)
    for i in range(crop_sim.shape[0]):
        row = crop_sim[i]
        have = np.nonzero(np.isfinite(row))[0]
        if len(have) == 0 or len(have) == e:
            continue
        pos = np.searchsorted(have, cols)
        pos_r = np.clip(pos, 0, len(have) - 1)
        pos_l = np.clip(pos - 1, 0, len(have) - 1)
        left, right = have[pos_l], have[pos_r]
        nearest = np.where(cols - left <= right - cols, left, right)
        out[i] = row[nearest]
    return out


class VisionOnlyRetriever:
    """Scores tracks and timestamps from the visual index alone."""

    def __init__(self, index: VisualIndex, no_crop_damping: float = NO_CROP_DAMPING):
        self.index = index
        self.no_crop_damping = no_crop_damping

    def raw_scores(
        self, ctx: SceneContext, text_emb: np.ndarray, plan: QueryPlan | None = None
    ) -> np.ndarray:
        """Raw visual evidence (N, T) in cosine units, NaN where nothing is known."""
        ev = ctx.eval_indices
        ev_ts = ctx.timestamps_ns[ev]
        crop = self.index.crop_similarity_arrays(ctx.log_id, ctx.track_ids, ev_ts, text_emb)
        filled = fill_track_crops(crop)
        _, frame_sims = self.index.score_frames(ctx.log_id, text_emb)
        frame_ts, _ = self.index.score_frames(ctx.log_id, text_emb)
        frame_by_eval = np.full(len(ev_ts), np.nan)
        f_index = {int(t): k for k, t in enumerate(frame_ts.tolist())}
        for k, t in enumerate(ev_ts.tolist()):
            if int(t) in f_index:
                frame_by_eval[k] = frame_sims[f_index[int(t)]]
        scene = np.broadcast_to(frame_by_eval[None, :], filled.shape)
        raw = np.where(np.isfinite(filled), filled, self.no_crop_damping * scene)
        if plan is None or plan.target_is_ego:
            raw = raw.copy()
            raw[0] = frame_by_eval
        cols = nearest_eval_columns(ctx.n_times)
        return raw[:, cols]

    def score(self, ctx: SceneContext, prompt: str, text_emb: np.ndarray) -> TrackMask:
        plan = compile_prompt(prompt)
        raw = self.raw_scores(ctx, text_emb, plan)
        score = minmax(raw, ctx.present)
        score = np.where(ctx.present, score, 0.0)
        return TrackMask.from_score(score, ctx.present)
