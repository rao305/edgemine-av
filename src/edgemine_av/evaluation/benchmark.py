"""Helpers for the RefAV validation benchmark: systems, paired bootstrap and summaries."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from edgemine_av.evaluation.metrics import METRICS, aggregate_components

# System name -> (kind, router switches). Switches are passed to RouterConfig.
SYSTEMS: dict[str, dict] = {
    "symbolic_only": {"use_visual": False},
    "vision_only": {"vision": True},
    "hybrid": {},
    "hybrid_no_router": {"use_router": False},
    "hybrid_no_map": {"use_map": False},
    "symbolic_no_map": {"use_visual": False, "use_map": False},
}

COMPARISONS = (
    ("hybrid", "symbolic_only"),
    ("hybrid", "vision_only"),
    ("hybrid", "hybrid_no_router"),
    ("hybrid", "hybrid_no_map"),
)


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def latency_summary(ms) -> dict[str, float]:
    """Mean and percentile summary of per-query latencies in milliseconds."""
    a = np.asarray(ms, dtype=np.float64)
    if a.size == 0:
        raise ValueError("no latency samples")
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def paired_log_bootstrap(
    comps_a: dict,
    comps_b: dict,
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Paired log-clustered bootstrap of metric(a) - metric(b) from per-pair components.

    Logs are resampled with replacement; every pair of a sampled log moves with it. Score
    thresholds stay at the values chosen on the full split. Returns, per metric, the point
    difference and the percentile interval.
    """
    logs = sorted({k[0] for k in comps_a})
    index = {lid: i for i, lid in enumerate(logs)}
    groups_a: dict[str, list] = defaultdict(list)
    groups_b: dict[str, list] = defaultdict(list)
    for k, c in comps_a.items():
        groups_a[c["prompt"]].append((index[k[0]], c))
    for k, c in comps_b.items():
        groups_b[c["prompt"]].append((index[k[0]], c))
    prompts = sorted(groups_a)

    def stack(groups):
        out = {}
        for p in prompts:
            items = groups[p]
            li = np.array([i for i, _ in items], dtype=np.int64)
            cols = {}
            for key in ("temporal", "track"):
                tp = np.stack([c[key]["tp"] for _, c in items])
                fn = np.stack([c[key]["fn"] for _, c in items])
                fp = np.stack([c[key]["fp"] for _, c in items])
                at = np.stack([c[key]["AssA"] * c[key]["tp"] for _, c in items])
                cols[key] = np.concatenate([tp, fn, fp, at], axis=1)
            cols["log"] = np.stack(
                [np.zeros(4) if c["log"] is None else c["log"] for _, c in items]
            ).astype(np.float64)
            cols["ts"] = np.stack(
                [np.zeros(4) if c["timestamp"] is None else c["timestamp"] for _, c in items]
            ).astype(np.float64)
            out[p] = (li, cols)
        return out

    sa, sb = stack(groups_a), stack(groups_b)

    def metrics_from(stacked, mult):
        acc = {m: 0.0 for m in METRICS}
        counts = {m: 0 for m in METRICS}
        for p in prompts:
            li, cols = stacked[p]
            w = mult[li].astype(np.float64)
            if not w.any():
                continue  # none of the prompt's logs are in this resample
            for key, name in (("temporal", "HOTA-Temporal"), ("track", "HOTA-Track")):
                tp, fn, fp, at = np.split(w @ cols[key], 4)
                ass = at / np.maximum(1, tp)
                det = tp / np.maximum(1, tp + fn + fp)
                acc[name] += max(0.0, float(np.mean(np.sqrt(det * ass))))
                counts[name] += 1
            for key, name in (("ts", "Timestamp BA"), ("log", "Log BA")):
                tp, fp, tn, fn = w @ cols[key]
                # Skip prompts missing either class in this resample so an all-positive
                # baseline does not receive a free TNR=1.0 when its negative logs drop out.
                if (tp + fn) == 0 or (tn + fp) == 0:
                    continue
                acc[name] += (tp / (tp + fn) + tn / (tn + fp)) / 2
                counts[name] += 1
        return {m: 100 * acc[m] / max(counts[m], 1) for m in METRICS}

    n = len(logs)
    ones = np.ones(n, dtype=np.int64)
    point_a = metrics_from(sa, ones)
    point_b = metrics_from(sb, ones)
    rng = np.random.default_rng(seed)
    diffs = {m: np.empty(n_resamples) for m in METRICS}
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        mult = np.bincount(idx, minlength=n)
        ma = metrics_from(sa, mult)
        mb = metrics_from(sb, mult)
        for m in METRICS:
            diffs[m][b] = ma[m] - mb[m]
    out = {}
    for m in METRICS:
        lo, hi = np.percentile(diffs[m], [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out[m] = {
            "difference": point_a[m] - point_b[m],
            "ci_low": float(lo),
            "ci_high": float(hi),
        }
    return out


def check_against_components(comps: dict) -> dict[str, float]:
    return aggregate_components(comps)
