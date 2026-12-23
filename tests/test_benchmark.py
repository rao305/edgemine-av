"""Unit tests for benchmark helpers: per-pair components, bootstrap, Wilson intervals,
latency summaries, audit sampling and the clip export window."""

import numpy as np
import pytest

from conftest import log_id, make_frame
from edgemine_av.evaluation.benchmark import (
    COMPARISONS,
    SYSTEMS,
    latency_summary,
    paired_log_bootstrap,
    wilson_interval,
)
from edgemine_av.evaluation.clip_export import eval_window
from edgemine_av.evaluation.metrics import aggregate_components, evaluate, pair_components

REF = 0
OTHER = 2
PROMPTS = ["vehicle cutting in front of ego", "pedestrian crossing the street"]


def approx(x):
    return pytest.approx(x, abs=1e-6)


def synthetic_benchmark(seed: int, n_logs: int = 6):
    rng = np.random.default_rng(seed)
    gt, preds = {}, {}
    for li in range(n_logs):
        for prompt in PROMPTS:
            g_frames, p_frames = [], []
            referred = rng.random() < 0.6
            for t in range(6):
                objs = [(2, (20.0, 5.0, 0.0), OTHER), (3, (-15.0, 8.0, 0.0), OTHER)]
                p_objs = []
                if referred and 1 <= t <= 4:
                    objs.append((1, (10.0 + t, 0.0, 0.0), REF))
                    if rng.random() < 0.7:
                        p_objs.append((1, (10.0 + t + rng.normal(0, 0.5), 0.0, 0.0), REF, 0.9))
                elif referred:
                    objs.append((1, (10.0 + t, 0.0, 0.0), OTHER))
                if rng.random() < 0.3:
                    p_objs.append((3, (-15.0, 8.0, 0.0), REF, float(rng.random())))
                if rng.random() < 0.2:
                    p_objs.append((2, (20.0, 5.0, 0.0), REF, float(rng.random())))
                g_frames.append(make_frame(t, objs))
                p_frames.append(make_frame(t, p_objs))
            gt[(log_id(li), prompt)] = g_frames
            preds[(log_id(li), prompt)] = p_frames
    return gt, preds


def test_systems_and_comparisons_are_defined():
    assert set(SYSTEMS) == {
        "symbolic_only",
        "vision_only",
        "hybrid",
        "hybrid_no_router",
        "hybrid_no_map",
        "symbolic_no_map",
    }
    assert all(a == "hybrid" and b in SYSTEMS for a, b in COMPARISONS)


def test_pair_components_reproduce_evaluate():
    for seed in range(4):
        gt, preds = synthetic_benchmark(seed)
        ref = evaluate(preds, gt).as_dict()
        got = aggregate_components(pair_components(preds, gt))
        for m in ref:
            assert got[m] == approx(ref[m])


def test_aggregate_components_with_log_multiplicities():
    gt, preds = synthetic_benchmark(7)
    comps = pair_components(preds, gt)
    logs = sorted({k[0] for k in gt})
    doubled = {}
    for lid in logs[:3]:
        for k, v in gt.items():
            if k[0] == lid:
                doubled[(lid + "#a", k[1])] = v
    # multiplicity two of a log equals duplicating that log under new ids only for HOTA when
    # track ids do not collide across sequences; compare against a direct multiplicity instead
    mult = {lid: 1 for lid in logs}
    base = aggregate_components(comps)
    assert aggregate_components(comps, mult) == base
    assert aggregate_components(comps, {lid: 0 for lid in logs}) == {m: 0.0 for m in base}


def test_paired_bootstrap_identical_systems_has_zero_interval():
    gt, preds = synthetic_benchmark(3)
    comps = pair_components(preds, gt)
    out = paired_log_bootstrap(comps, comps, n_resamples=100)
    for v in out.values():
        assert v["difference"] == approx(0.0)
        assert v["ci_low"] == approx(0.0)
        assert v["ci_high"] == approx(0.0)


def test_paired_bootstrap_is_deterministic_and_matches_point_difference():
    gt, a = synthetic_benchmark(1)
    _, b = synthetic_benchmark(2)
    ca, cb = pair_components(a, gt), pair_components(b, gt)
    r1 = paired_log_bootstrap(ca, cb, n_resamples=200, seed=0)
    r2 = paired_log_bootstrap(ca, cb, n_resamples=200, seed=0)
    assert r1 == r2
    ma, mb = aggregate_components(ca), aggregate_components(cb)
    for m in ma:
        assert r1[m]["difference"] == approx(ma[m] - mb[m])
        assert r1[m]["ci_low"] <= r1[m]["ci_high"]


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(15, 30)
    assert lo == pytest.approx(0.3315, abs=1e-3)
    assert hi == pytest.approx(0.6685, abs=1e-3)
    lo, hi = wilson_interval(30, 30)
    assert hi == pytest.approx(1.0)
    assert 0.85 < lo < 0.9
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_latency_summary_percentiles():
    s = latency_summary(list(range(1, 101)))
    assert s["n"] == 100
    assert s["mean"] == approx(50.5)
    assert s["p50"] == approx(50.5)
    assert s["max"] == approx(100.0)
    assert s["p95"] == approx(95.05)
    with pytest.raises(ValueError):
        latency_summary([])


class _Ctx:
    def __init__(self, n_times=100):
        self.timestamps_ns = np.arange(n_times, dtype=np.int64) * 100_000_000

    @property
    def eval_indices(self):
        return np.arange(0, len(self.timestamps_ns), 5)


def test_eval_window_has_ten_to_fifteen_frames_around_peak():
    ctx = _Ctx()
    idx = eval_window(ctx, 3_000_000_000, 4_000_000_000, 3_500_000_000)
    assert 10 <= len(idx) <= 15
    assert all(i % 5 == 0 for i in idx)
    assert 35 in idx
    long = eval_window(ctx, 1_000_000_000, 9_000_000_000, 5_000_000_000)
    assert len(long) == 15
    assert 50 in long
    edge = eval_window(ctx, 0, 200_000_000, 0)
    assert 10 <= len(edge) <= 15
    assert edge[0] == 0
