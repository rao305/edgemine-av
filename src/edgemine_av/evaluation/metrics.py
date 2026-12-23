"""RefAV / Argoverse 2 scenario mining metrics.

Implements the four official metrics computed by
av2.evaluation.scenario_mining.eval.evaluate (av2-api fork used by RefAV):

- HOTA-Temporal: HOTA over referred objects, only at timestamps where they are referred.
- HOTA-Track: HOTA after every track that is ever referred is marked referred for its whole life.
- Timestamp BA: balanced accuracy of "does this timestamp contain a referred object".
- Log BA: balanced accuracy of "does this log contain a referred object".

Each metric is computed per prompt (each prompt is a class) and averaged over prompts.

Inputs use the official sequence format: a dict keyed by (log_id, prompt) whose values are
lists of frame dicts sorted by timestamp_ns. Each frame has timestamp_ns, ego_translation_m
(city frame), translation_m (N, 3, city frame), size, yaw, label (0 referred, 1 related,
2 other), name, track_id and score. Temporal-only predictions may instead carry a boolean
is_positive per frame; ground-truth frames may carry is_positive in {True, False, None},
where None marks an ambiguous timestamp that is excluded from the temporal metrics.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Hashable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

REFERRED_OBJECT = 0
MATCH_DISTANCE_M = 2.0
MAX_RANGE_M = 50.0
NUM_SCORE_THRESHOLDS = 10
MIN_RECALL = 0.1
HOTA_ALPHAS = np.arange(0.05, 0.99, 0.05)

Sequences = dict[tuple[str, str], list[dict]]


# --------------------------------------------------------------------------- helpers


def _prompt(seq_id) -> str:
    if isinstance(seq_id, tuple):
        return seq_id[1]
    # String keys look like "(<log_id>, <prompt>)"; the log id is 36 characters.
    return seq_id[42:-2]


def _as_tuple_keys(seqs: Sequences) -> Sequences:
    out = {}
    for k, v in seqs.items():
        if isinstance(k, tuple):
            out[k] = v
        else:
            out[(k[2:38], k[42:-2])] = v
    return out


def _safe_rate(num: int, den: int) -> float:
    return float(num / den) if den else 1.0


def _index_frame(frame: dict, mask: np.ndarray) -> dict:
    out = dict(frame)
    n = len(frame["track_id"])
    for k, v in frame.items():
        if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n and k != "ego_translation_m":
            out[k] = v[mask]
    return out


def filter_max_dist(seqs: Sequences, max_range_m: float = MAX_RANGE_M) -> Sequences:
    """Drop objects whose xy distance to the ego vehicle exceeds max_range_m."""
    out = {}
    for k, frames in seqs.items():
        new = []
        for f in frames:
            if len(f["track_id"]) == 0:
                new.append(dict(f))
                continue
            d = np.linalg.norm(
                f["translation_m"][:, :2] - np.asarray(f["ego_translation_m"])[:2], axis=1
            )
            new.append(_index_frame(f, d <= max_range_m))
        out[k] = new
    return out


def referred_full_tracks(seqs: Sequences) -> Sequences:
    """Mark every instance of a track that is ever referred as referred."""
    out = {}
    for k, frames in seqs.items():
        referred = set()
        for f in frames:
            referred.update(f["track_id"][f["label"] == REFERRED_OBJECT].tolist())
        new = []
        for f in frames:
            g = deepcopy(f)
            mask = np.isin(f["track_id"], list(referred))
            names = np.array(f["name"], dtype="<U31").copy()
            names[mask] = "REFERRED_OBJECT"
            g["name"] = names
            g["label"] = np.where(mask, REFERRED_OBJECT, f["label"])
            new.append(g)
        out[k] = new
    return out


def classify_referred_objects(seqs: Sequences) -> Sequences:
    """Keep only referred objects and set their class name to the prompt."""
    out = {}
    for k, frames in seqs.items():
        prompt = _prompt(k)
        new = []
        for f in frames:
            mask = f["label"] == REFERRED_OBJECT
            g = _index_frame(f, mask)
            g["name"] = np.array([prompt] * int(mask.sum()), dtype="<U256")
            new.append(g)
        out[k] = new
    return out


# --------------------------------------------------------------------------- temporal


@dataclass
class TemporalCounts:
    """Per-prompt confusion counts for the log- and timestamp-level decisions."""

    log: dict[str, np.ndarray] = field(default_factory=dict)  # prompt -> [tp, fp, tn, fn]
    timestamp: dict[str, np.ndarray] = field(default_factory=dict)


def _frame_positive_gt(frame: dict) -> tuple[bool, bool]:
    """Return (is_positive, is_ambiguous) for a ground-truth frame."""
    if "is_positive" in frame:
        v = frame["is_positive"]
        if v is None:
            return False, True
        return bool(v), False
    return bool(len(frame["label"]) > 0 and REFERRED_OBJECT in frame["label"]), False


def _frame_positive_pred(frame: dict) -> bool:
    if "is_positive" in frame and frame["is_positive"]:
        return True
    return bool("label" in frame and len(frame["label"]) > 0 and REFERRED_OBJECT in frame["label"])


def temporal_counts(predictions: Sequences, labels: Sequences) -> TemporalCounts:
    """Accumulate per-prompt TP/FP/TN/FN at log and timestamp level."""
    counts = TemporalCounts()
    for seq_id, gt_frames in labels.items():
        prompt = _prompt(seq_id)
        log_c = counts.log.setdefault(prompt, np.zeros(4, dtype=np.int64))
        ts_c = counts.timestamp.setdefault(prompt, np.zeros(4, dtype=np.int64))
        pred_frames = predictions[seq_id]

        gt_pos = np.zeros(len(gt_frames), dtype=bool)
        ambiguous = np.zeros(len(gt_frames), dtype=bool)
        log_gt = False
        for j, f in enumerate(gt_frames):
            pos, amb = _frame_positive_gt(f)
            gt_pos[j], ambiguous[j] = pos, amb
            log_gt |= pos

        pred_pos = np.zeros(len(gt_frames), dtype=bool)
        log_pred = False
        for j, f in enumerate(pred_frames):
            pred_pos[j] = _frame_positive_pred(f)
            log_pred |= pred_pos[j]

        if np.all(ambiguous):
            continue

        keep = ~ambiguous
        g, p = gt_pos[keep], pred_pos[keep]
        ts_c += [np.sum(g & p), np.sum(~g & p), np.sum(~g & ~p), np.sum(g & ~p)]

        if log_pred and log_gt:
            log_c[0] += 1
        elif log_pred and not log_gt:
            log_c[1] += 1
        elif not log_pred and not log_gt:
            log_c[2] += 1
        else:
            log_c[3] += 1
    return counts


def balanced_accuracy_by_prompt(counts: dict[str, np.ndarray]) -> dict[str, float]:
    """BA = (TPR + TNR) / 2 per prompt; a missing rate (zero denominator) counts as 1."""
    out = {}
    for prompt, (tp, fp, tn, fn) in counts.items():
        tpr = _safe_rate(tp, tp + fn)
        tnr = _safe_rate(tn, tn + fp)
        out[prompt] = (tpr + tnr) / 2
    return out


# --------------------------------------------------------------------------- HOTA


def center_similarity(
    gt_xyz: np.ndarray, pred_xyz: np.ndarray, zero_distance: float = MATCH_DISTANCE_M
):
    """Similarity max(0, 1 - xy_distance / zero_distance)."""
    if len(gt_xyz) == 0 or len(pred_xyz) == 0:
        return np.zeros((len(gt_xyz), len(pred_xyz)))
    d = np.linalg.norm(gt_xyz[:, None, :2] - pred_xyz[None, :, :2], axis=2)
    return np.maximum(0, 1 - d / zero_distance)


def _hota_sequence(gt_ids, pr_ids, sims, num_gt_ids: int, num_pr_ids: int) -> dict:
    n_alpha = len(HOTA_ALPHAS)
    res = {k: np.zeros(n_alpha) for k in ("tp", "fn", "fp", "AssA")}
    num_gt_dets = sum(len(x) for x in gt_ids)
    num_pr_dets = sum(len(x) for x in pr_ids)
    eps = np.finfo("float").eps
    if num_pr_dets == 0:
        res["fn"] = num_gt_dets * np.ones(n_alpha)
        return res
    if num_gt_dets == 0:
        res["fp"] = num_pr_dets * np.ones(n_alpha)
        return res

    potential = np.zeros((num_gt_ids, num_pr_ids))
    gt_count = np.zeros((num_gt_ids, 1))
    pr_count = np.zeros((1, num_pr_ids))
    for g, p, sim in zip(gt_ids, pr_ids, sims, strict=True):
        denom = sim.sum(0)[np.newaxis, :] + sim.sum(1)[:, np.newaxis] - sim
        sim_iou = np.zeros_like(sim)
        m = denom > eps
        sim_iou[m] = sim[m] / denom[m]
        potential[g[:, np.newaxis], p[np.newaxis, :]] += sim_iou
        gt_count[g] += 1
        pr_count[0, p] += 1
    alignment = potential / (gt_count + pr_count - potential)
    matches = [np.zeros_like(potential) for _ in HOTA_ALPHAS]

    for g, p, sim in zip(gt_ids, pr_ids, sims, strict=True):
        if len(g) == 0:
            res["fp"] += len(p)
            continue
        if len(p) == 0:
            res["fn"] += len(g)
            continue
        score = alignment[g[:, np.newaxis], p[np.newaxis, :]] * sim
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(HOTA_ALPHAS):
            ok = sim[rows, cols] >= alpha - eps
            mr, mc = rows[ok], cols[ok]
            n = len(mr)
            res["tp"][a] += n
            res["fn"][a] += len(g) - n
            res["fp"][a] += len(p) - n
            if n > 0:
                matches[a][g[mr], p[mc]] += 1

    for a in range(n_alpha):
        mc = matches[a]
        ass = mc / np.maximum(1, gt_count + pr_count - mc)
        res["AssA"][a] = np.sum(mc * ass) / np.maximum(1, res["tp"][a])
    return res


def hota_by_prompt(predictions: Sequences, labels: Sequences) -> dict[str, float]:
    """HOTA per prompt, combining the prompt's (log, prompt) sequences as TrackEval does.

    Both inputs must already be reduced to referred objects with name == prompt.
    """
    by_prompt: dict[str, list] = defaultdict(list)
    for seq_id, gt_frames in labels.items():
        prompt = _prompt(seq_id)
        pr_frames = predictions[seq_id]
        gt_ids, pr_ids, sims = [], [], []
        gt_map: dict = {}
        pr_map: dict = {}
        for gf, pf in zip(gt_frames, pr_frames, strict=True):
            gm = gf["name"] == prompt
            pm = pf["name"] == prompt
            g_ids = np.array(
                [gt_map.setdefault(t, len(gt_map)) for t in gf["track_id"][gm]], dtype=int
            )
            p_ids = np.array(
                [pr_map.setdefault(t, len(pr_map)) for t in pf["track_id"][pm]], dtype=int
            )
            gt_ids.append(g_ids)
            pr_ids.append(p_ids)
            sims.append(center_similarity(gf["translation_m"][gm], pf["translation_m"][pm]))
        by_prompt[prompt].append(_hota_sequence(gt_ids, pr_ids, sims, len(gt_map), len(pr_map)))

    out = {}
    for prompt, seq_results in by_prompt.items():
        tp = sum(r["tp"] for r in seq_results)
        fn = sum(r["fn"] for r in seq_results)
        fp = sum(r["fp"] for r in seq_results)
        ass_num = sum(r["AssA"] * r["tp"] for r in seq_results)
        ass = ass_num / np.maximum(1, tp)
        det = tp / np.maximum(1, tp + fn + fp)
        out[prompt] = float(np.mean(np.sqrt(det * ass)))
    return out


# --------------------------------------------------------------------------- score thresholds


def _matched_scores(labels: Sequences, predictions: Sequences, prompt: str):
    scores, n_gt = [], 0
    for seq_id, gt_frames in labels.items():
        if _prompt(seq_id) != prompt:
            continue
        for gf, pf in zip(gt_frames, predictions[seq_id], strict=True):
            gm = gf["name"] == prompt
            pm = pf["name"] == prompt
            sim = center_similarity(gf["translation_m"][gm], pf["translation_m"][pm])
            _, cols = linear_sum_assignment(-sim)
            scores.append(pf["score"][pm][cols])
            n_gt += int(gm.sum())
    return (np.concatenate(scores) if scores else np.zeros(0)), n_gt


def score_thresholds_for_prompt(
    labels: Sequences, predictions: Sequences, prompt: str
) -> np.ndarray:
    """Candidate score thresholds at evenly spaced recall levels (official procedure)."""
    recall_levels = np.linspace(MIN_RECALL, 1, NUM_SCORE_THRESHOLDS).round(12)[::-1]
    scores, n_gt = _matched_scores(labels, predictions, prompt)
    if len(scores) == 0:
        return np.zeros_like(recall_levels)
    scores = np.sort(scores)[::-1]
    recall_values = np.arange(1, len(scores) + 1) / n_gt
    thresholds = np.interp(recall_levels, recall_values, scores, right=0)
    thresholds[recall_levels > recall_values.max()] = np.nan
    return np.nan_to_num(thresholds, nan=0)


def _filter_scores(seqs: Sequences, thresholds: dict[str, float]) -> Sequences:
    # Group thresholds by prompt once, then test each object against its own prompt's
    # threshold instead of scanning every prompt for every frame.
    by_prompt: dict[str, list[float]] = defaultdict(list)
    for name, thr in thresholds.items():
        by_prompt[name].append(thr)
    out = {}
    for k, frames in seqs.items():
        new = []
        for f in frames:
            names = f["name"]
            scores = f["score"]
            keep = np.zeros(len(f["track_id"]), dtype=bool)
            if len(keep):
                for name in np.unique(names):
                    thrs = by_prompt.get(name)
                    if not thrs:
                        continue
                    sel = names == name
                    for thr in thrs:
                        keep |= sel & (scores >= thr)
            new.append(_index_frame(f, keep))
        out[k] = new
    return out


# --------------------------------------------------------------------------- top level


@dataclass
class RefAVMetrics:
    hota_temporal: float
    hota_track: float
    timestamp_ba: float
    log_ba: float
    by_prompt: dict[str, dict[str, float]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float]:
        return {
            "HOTA-Temporal": self.hota_temporal,
            "HOTA-Track": self.hota_track,
            "Timestamp BA": self.timestamp_ba,
            "Log BA": self.log_ba,
        }


def _contains_tracking(predictions: Sequences) -> bool:
    for frames in predictions.values():
        for f in frames:
            if "is_positive" not in f:
                return True
            if "track_id" in f and isinstance(f["track_id"], np.ndarray) and len(f["track_id"]) > 0:
                return True
    return False


def _group_by_prompt(seqs: Sequences) -> dict[str, Sequences]:
    out: dict[str, Sequences] = defaultdict(dict)
    for k, v in seqs.items():
        out[_prompt(k)][k] = v
    return out


def _mean(d: dict[str, float]) -> float:
    return float(np.mean(np.array(list(d.values()))))


def evaluate(
    predictions: Sequences,
    labels: Sequences,
    max_range_m: float = MAX_RANGE_M,
    roi_filter: Callable[[Sequences], Sequences] | None = None,
) -> RefAVMetrics:
    """Compute the four official RefAV metrics.

    roi_filter optionally removes objects outside the map ROI (the official code does this
    when given the dataset directory). Scores are returned on the 0-100 scale.
    """
    predictions = _as_tuple_keys(deepcopy(predictions))
    labels = _as_tuple_keys(deepcopy(labels))
    missing = set(labels) - set(predictions)
    if missing:
        raise KeyError(f"predictions missing {len(missing)} (log, prompt) pairs")

    by_prompt: dict[str, dict[str, float]] = defaultdict(dict)

    if not _contains_tracking(predictions):
        preds = classify_referred_objects(predictions)
        gts = classify_referred_objects(labels)
        counts = temporal_counts(preds, gts)
        log_ba = balanced_accuracy_by_prompt(counts.log)
        ts_ba = balanced_accuracy_by_prompt(counts.timestamp)
        return RefAVMetrics(0.0, 0.0, 100 * _mean(ts_ba), 100 * _mean(log_ba))

    labels_f = filter_max_dist(labels, max_range_m)
    preds_f = filter_max_dist(predictions, max_range_m)
    if roi_filter is not None:
        labels_f = roi_filter(labels_f)
        preds_f = roi_filter(preds_f)

    # Temporal localization pass (also fixes the score thresholds used for BA).
    gt_t = classify_referred_objects(labels_f)
    pr_t = classify_referred_objects(preds_f)
    prompts = sorted({_prompt(k) for k in gt_t})
    candidates = {p: score_thresholds_for_prompt(gt_t, pr_t, p) for p in prompts}

    # Each prompt is scored independently: the HOTA of a prompt only depends on the
    # sequences and the score threshold of that prompt, so the sweep runs per prompt.
    gt_by_p = _group_by_prompt(gt_t)
    pr_by_p = _group_by_prompt(pr_t)
    best_thr, best_hota = {}, {}
    for p in prompts:
        vals = []
        for ti in range(NUM_SCORE_THRESHOLDS):
            filtered = _filter_scores(pr_by_p.get(p, {}), {p: candidates[p][ti]})
            vals.append(hota_by_prompt(filtered, gt_by_p[p]).get(p, 0.0))
        j = int(np.argmax(vals))
        best_thr[p] = candidates[p][j]
        best_hota[p] = max(0.0, float(np.max(vals)))
    hota_temporal = best_hota

    filtered = _filter_scores(pr_t, best_thr)
    counts = temporal_counts(filtered, gt_t)
    log_ba = balanced_accuracy_by_prompt(counts.log)
    ts_ba = balanced_accuracy_by_prompt(counts.timestamp)

    # Full-track pass.
    gt_f = classify_referred_objects(referred_full_tracks(labels_f))
    pr_f = classify_referred_objects(referred_full_tracks(preds_f))
    cand_f = {p: score_thresholds_for_prompt(gt_f, pr_f, p) for p in prompts}
    gt_f_by_p = _group_by_prompt(gt_f)
    pr_f_by_p = _group_by_prompt(pr_f)
    hota_track = {}
    for p in prompts:
        vals = []
        for ti in range(NUM_SCORE_THRESHOLDS):
            filtered = _filter_scores(pr_f_by_p.get(p, {}), {p: cand_f[p][ti]})
            vals.append(hota_by_prompt(filtered, gt_f_by_p[p]).get(p, 0.0))
        hota_track[p] = max(0.0, float(np.max(vals)))

    for p in prompts:
        by_prompt[p] = {
            "HOTA-Temporal": 100 * hota_temporal[p],
            "HOTA-Track": 100 * hota_track[p],
            "Timestamp BA": 100 * ts_ba[p],
            "Log BA": 100 * log_ba[p],
        }
    return RefAVMetrics(
        100 * _mean(hota_temporal),
        100 * _mean(hota_track),
        100 * _mean(ts_ba),
        100 * _mean(log_ba),
        dict(by_prompt),
    )


# --------------------------------------------------------------------------- bootstrap


def paired_bootstrap_ci(
    units: Sequence[Hashable],
    statistic: Callable[[list], float],
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Percentile bootstrap CI of a paired statistic.

    units are the resampling units (for example log ids). statistic(sample) receives a list
    of units drawn with replacement and returns the paired difference (or any statistic).
    Returns (point_estimate, lower, upper).
    """
    units = list(units)
    if not units:
        raise ValueError("no resampling units")
    rng = np.random.default_rng(seed)
    point = float(statistic(units))
    stats = np.empty(n_resamples)
    n = len(units)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        stats[b] = statistic([units[i] for i in idx])
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


# --------------------------------------------------------------------------- per-pair components

METRICS = ("HOTA-Temporal", "HOTA-Track", "Timestamp BA", "Log BA")


def _sequence_hota(gt_frames: list[dict], pr_frames: list[dict], prompt: str) -> dict:
    """HOTA statistics of one (log, prompt) sequence (same computation as hota_by_prompt)."""
    gt_ids, pr_ids, sims = [], [], []
    gt_map: dict = {}
    pr_map: dict = {}
    for gf, pf in zip(gt_frames, pr_frames, strict=True):
        gm = gf["name"] == prompt
        pm = pf["name"] == prompt
        gt_ids.append(
            np.array([gt_map.setdefault(t, len(gt_map)) for t in gf["track_id"][gm]], dtype=int)
        )
        pr_ids.append(
            np.array([pr_map.setdefault(t, len(pr_map)) for t in pf["track_id"][pm]], dtype=int)
        )
        sims.append(center_similarity(gf["translation_m"][gm], pf["translation_m"][pm]))
    return _hota_sequence(gt_ids, pr_ids, sims, len(gt_map), len(pr_map))


def pair_components(
    predictions: Sequences,
    labels: Sequences,
    max_range_m: float = MAX_RANGE_M,
    roi_filter: Callable[[Sequences], Sequences] | None = None,
) -> dict[tuple[str, str], dict]:
    """Per-(log, prompt) statistics that reproduce evaluate() and allow fast bootstrapping.

    Score thresholds are chosen per prompt exactly as in evaluate(). For every pair the result
    stores the HOTA-Temporal and HOTA-Track statistics of that pair at its prompt's chosen
    thresholds, and its log- and timestamp-level confusion counts. aggregate_components()
    combines any multiset of pairs into the four metrics.
    """
    predictions = _as_tuple_keys(deepcopy(predictions))
    labels = _as_tuple_keys(deepcopy(labels))
    missing = set(labels) - set(predictions)
    if missing:
        raise KeyError(f"predictions missing {len(missing)} (log, prompt) pairs")
    if not _contains_tracking(predictions):
        raise ValueError("pair_components needs predictions with tracked objects")

    labels_f = filter_max_dist(labels, max_range_m)
    preds_f = filter_max_dist(predictions, max_range_m)
    if roi_filter is not None:
        labels_f = roi_filter(labels_f)
        preds_f = roi_filter(preds_f)

    gt_t = classify_referred_objects(labels_f)
    pr_t = classify_referred_objects(preds_f)
    prompts = sorted({_prompt(k) for k in gt_t})
    gt_by_p = _group_by_prompt(gt_t)
    pr_by_p = _group_by_prompt(pr_t)
    gt_f = classify_referred_objects(referred_full_tracks(labels_f))
    pr_f = classify_referred_objects(referred_full_tracks(preds_f))
    gt_f_by_p = _group_by_prompt(gt_f)
    pr_f_by_p = _group_by_prompt(pr_f)

    out: dict[tuple[str, str], dict] = {}
    for p in prompts:
        cand = score_thresholds_for_prompt(gt_t, pr_t, p)
        vals = [
            hota_by_prompt(_filter_scores(pr_by_p.get(p, {}), {p: cand[ti]}), gt_by_p[p]).get(
                p, 0.0
            )
            for ti in range(NUM_SCORE_THRESHOLDS)
        ]
        thr_t = cand[int(np.argmax(vals))]
        filtered = _filter_scores(pr_by_p.get(p, {}), {p: thr_t})
        counts = {k: temporal_counts({k: filtered[k]}, {k: gt_by_p[p][k]}) for k in gt_by_p[p]}

        cand_f = score_thresholds_for_prompt(gt_f, pr_f, p)
        vals_f = [
            hota_by_prompt(_filter_scores(pr_f_by_p.get(p, {}), {p: cand_f[ti]}), gt_f_by_p[p]).get(
                p, 0.0
            )
            for ti in range(NUM_SCORE_THRESHOLDS)
        ]
        thr_f = cand_f[int(np.argmax(vals_f))]
        filtered_f = _filter_scores(pr_f_by_p.get(p, {}), {p: thr_f})

        for k in gt_by_p[p]:
            c = counts[k]
            skipped = p not in c.log
            out[k] = {
                "prompt": p,
                "temporal": _sequence_hota(gt_by_p[p][k], filtered[k], p),
                "track": _sequence_hota(gt_f_by_p[p][k], filtered_f[k], p),
                "log": None if skipped else c.log[p].copy(),
                "timestamp": None if skipped else c.timestamp[p].copy(),
                "threshold_temporal": float(thr_t),
                "threshold_track": float(thr_f),
            }
    return out


def _combine_hota(stats: list[dict]) -> float:
    tp = sum(r["tp"] for r in stats)
    fn = sum(r["fn"] for r in stats)
    fp = sum(r["fp"] for r in stats)
    ass_num = sum(r["AssA"] * r["tp"] for r in stats)
    ass = ass_num / np.maximum(1, tp)
    det = tp / np.maximum(1, tp + fn + fp)
    return float(np.mean(np.sqrt(det * ass)))


def aggregate_components(
    components: dict[tuple[str, str], dict],
    log_counts: dict[str, int] | None = None,
) -> dict[str, float]:
    """Combine per-pair components into the four metrics (0-100 scale).

    log_counts optionally gives the multiplicity of each log (bootstrap resamples); pairs of
    logs with multiplicity zero are left out and missing logs count once.
    """
    per_prompt: dict[str, dict[str, list]] = {}
    for (log_id, prompt), c in components.items():
        mult = 1 if log_counts is None else int(log_counts.get(log_id, 0))
        if mult <= 0:
            continue
        slot = per_prompt.setdefault(
            prompt, {"temporal": [], "track": [], "log": np.zeros(4), "ts": np.zeros(4)}
        )
        for _ in range(mult):
            slot["temporal"].append(c["temporal"])
            slot["track"].append(c["track"])
        if c["log"] is not None:
            slot["log"] += mult * c["log"]
            slot["ts"] += mult * c["timestamp"]
    acc = {m: [] for m in METRICS}
    for prompt, slot in per_prompt.items():
        acc["HOTA-Temporal"].append(max(0.0, _combine_hota(slot["temporal"])))
        acc["HOTA-Track"].append(max(0.0, _combine_hota(slot["track"])))
        # Balanced accuracy over prompts follows balanced_accuracy_by_prompt; prompts whose
        # pairs were all ambiguous never enter the counts in temporal_counts, but they are
        # still prompts of the split, so keep them with the zero-denominator convention.
        acc["Log BA"].append(balanced_accuracy_by_prompt({prompt: slot["log"]})[prompt])
        acc["Timestamp BA"].append(balanced_accuracy_by_prompt({prompt: slot["ts"]})[prompt])
    return {m: 100 * float(np.mean(v)) if v else 0.0 for m, v in acc.items()}
