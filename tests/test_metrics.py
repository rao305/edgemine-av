"""Hand-computed checks of the RefAV metrics and the paired bootstrap."""

import numpy as np
import pytest

from conftest import log_id, make_frame, temporal_frame
from edgemine_av.evaluation.metrics import (
    balanced_accuracy_by_prompt,
    evaluate,
    paired_bootstrap_ci,
    referred_full_tracks,
    temporal_counts,
)

P = "vehicle cutting in front of ego"
OTHER = 2
REF = 0


def approx(x):
    return pytest.approx(x, abs=1e-6)


# Ground truth: log 0 positive (track 1 referred at t=0,1 and a plain object after),
# log 1 negative. Track 2 is never referred.
def base_gt():
    gt = {
        (log_id(0), P): [
            make_frame(0, [(1, (10, 0, 0), REF), (2, (20, 0, 0), OTHER)]),
            make_frame(1, [(1, (11, 0, 0), REF), (2, (20, 0, 0), OTHER)]),
            make_frame(2, [(1, (12, 0, 0), OTHER), (2, (20, 0, 0), OTHER)]),
            make_frame(3, [(1, (13, 0, 0), OTHER), (2, (20, 0, 0), OTHER)]),
        ],
        (log_id(1), P): [make_frame(t, [(3, (5, 5, 0), OTHER)]) for t in range(4)],
    }
    return gt


def copy_with_labels(gt, label_fn):
    out = {}
    for key, frames in gt.items():
        new = []
        for j, f in enumerate(frames):
            objs = [
                (int(t), tuple(x), label_fn(key, j, int(t), int(lab)), float(s))
                for t, x, lab, s in zip(
                    f["track_id"], f["translation_m"], f["label"], f["score"], strict=True
                )
            ]
            new.append(make_frame(f["timestamp_ns"], objs))
        out[key] = new
    return out


def test_perfect_prediction_scores_100():
    gt = base_gt()
    m = evaluate(gt, gt)
    assert m.hota_temporal == approx(100)
    assert m.hota_track == approx(100)
    assert m.timestamp_ba == approx(100)
    assert m.log_ba == approx(100)


def test_empty_prediction_gives_zero_hota_and_chance_ba():
    gt = base_gt()
    pred = {k: [make_frame(f["timestamp_ns"], []) for f in v] for k, v in gt.items()}
    m = evaluate(pred, gt)
    assert m.hota_temporal == approx(0)
    assert m.hota_track == approx(0)
    # No positives predicted: TPR = 0, TNR = 1, BA = 50.
    assert m.timestamp_ba == approx(50)
    assert m.log_ba == approx(50)


def test_all_positive_prediction():
    gt = base_gt()
    pred = copy_with_labels(gt, lambda key, j, t, lab: REF)
    m = evaluate(pred, gt)
    # Every object is referred everywhere: recall is perfect but precision is poor.
    # Log level: both logs predicted positive -> TPR 1, TNR 0 -> 50.
    assert m.log_ba == approx(50)
    # Timestamp level: 2 positive and 6 negative timestamps -> TPR 1, TNR 0 -> 50.
    assert m.timestamp_ba == approx(50)
    assert 0 < m.hota_temporal < 100
    assert 0 < m.hota_track < 100


def test_partial_temporal_overlap_balanced_accuracy():
    gt = base_gt()

    # Predict track 1 referred only at t=0 in log 0, nothing in log 1.
    def lab(key, j, t, label):
        return REF if key[0] == log_id(0) and t == 1 and j == 0 else OTHER

    pred = copy_with_labels(gt, lab)
    m = evaluate(pred, gt)
    # Log 0 is still detected (one referred timestamp), log 1 correct negative -> log BA 100.
    assert m.log_ba == approx(100)
    # Timestamps: TP 1, FN 1, FP 0, TN 6 -> (1/2 + 1) / 2 = 75.
    assert m.timestamp_ba == approx(75)
    assert m.hota_temporal < 100


def test_unbalanced_logs_use_balanced_accuracy():
    # One positive log and three negative logs for the same prompt.
    gt = {(log_id(0), P): [make_frame(0, [(1, (10, 0, 0), REF)])]}
    for i in range(1, 4):
        gt[(log_id(i), P)] = [make_frame(0, [(1, (10, 0, 0), OTHER)])]
    # Predict positive on the positive log and on one negative log.
    pred = {
        (log_id(0), P): [make_frame(0, [(1, (10, 0, 0), REF)])],
        (log_id(1), P): [make_frame(0, [(1, (10, 0, 0), REF)])],
        (log_id(2), P): [make_frame(0, [(1, (10, 0, 0), OTHER)])],
        (log_id(3), P): [make_frame(0, [(1, (10, 0, 0), OTHER)])],
    }
    m = evaluate(pred, gt)
    # TPR = 1/1, TNR = 2/3 -> BA = (1 + 2/3) / 2 = 83.33, while plain accuracy would be 75.
    assert m.log_ba == approx(100 * (1 + 2 / 3) / 2)
    assert m.timestamp_ba == approx(100 * (1 + 2 / 3) / 2)


def test_metrics_are_averaged_over_prompts():
    q = "pedestrian crossing"
    gt = base_gt()
    gt[(log_id(2), q)] = [make_frame(0, [(4, (8, 1, 0), REF)])]
    gt[(log_id(3), q)] = [make_frame(0, [(4, (8, 1, 0), OTHER)])]
    # Perfect on P, empty on q.
    pred = {k: v for k, v in gt.items() if k[1] == P}
    pred[(log_id(2), q)] = [make_frame(0, [])]
    pred[(log_id(3), q)] = [make_frame(0, [])]
    m = evaluate(pred, gt)
    assert m.log_ba == approx((100 + 50) / 2)
    assert m.hota_temporal == approx(50)
    assert set(m.by_prompt) == {P, q}


def test_id_switch_lowers_hota_through_association():
    T = 4
    gt = {
        (log_id(0), P): [make_frame(t, [(1, (10 + t, 0, 0), REF)]) for t in range(T)],
        (log_id(1), P): [make_frame(t, [(1, (10 + t, 0, 0), OTHER)]) for t in range(T)],
    }
    same = {
        (log_id(0), P): [make_frame(t, [(7, (10 + t, 0, 0), REF)]) for t in range(T)],
        (log_id(1), P): [make_frame(t, [(7, (10 + t, 0, 0), OTHER)]) for t in range(T)],
    }
    switched = {
        (log_id(0), P): [
            make_frame(t, [(7 if t < 2 else 8, (10 + t, 0, 0), REF)]) for t in range(T)
        ],
        (log_id(1), P): same[(log_id(1), P)],
    }
    m_same = evaluate(same, gt)
    m_switch = evaluate(switched, gt)
    assert m_same.hota_temporal == approx(100)
    # Detection is perfect (DetA = 1) but association: two predicted ids match 2 of 4
    # frames each, so AssA = 0.5 and HOTA = sqrt(0.5) = 70.71.
    assert m_switch.hota_temporal == approx(100 * np.sqrt(0.5))
    assert m_switch.timestamp_ba == approx(100)


def test_localization_beyond_match_distance_is_not_matched():
    gt = base_gt()
    # Shift the referred object by 2.5 m: beyond the 2 m zero-similarity distance.
    pred = copy_with_labels(gt, lambda key, j, t, lab: lab)
    for f in pred[(log_id(0), P)]:
        f["translation_m"][0, 0] += 2.5
    m = evaluate(pred, gt)
    assert m.hota_temporal == approx(0)
    # The shifted object is still labeled referred, so the temporal decisions are unchanged.
    assert m.timestamp_ba == approx(100)


def test_hota_track_extends_referred_label_over_whole_track():
    gt = base_gt()
    full = referred_full_tracks(gt)
    labels = [f["label"].tolist() for f in full[(log_id(0), P)]]
    assert labels == [[REF, OTHER]] * 4

    # Predicting track 1 referred over its whole life is perfect for HOTA-Track,
    # but costs HOTA-Temporal at t=2,3 where it is not referred.
    pred = copy_with_labels(gt, lambda key, j, t, lab: REF if t == 1 else lab)
    m = evaluate(pred, gt)
    assert m.hota_track == approx(100)
    assert m.hota_temporal < 100


def test_objects_beyond_50m_are_ignored():
    gt = base_gt()
    pred = copy_with_labels(gt, lambda key, j, t, lab: lab)
    # A far-away false referred object in the negative log should not count.
    for f in pred[(log_id(1), P)]:
        far = make_frame(f["timestamp_ns"], [(9, (80, 0, 0), REF)])
        for k in ("translation_m", "size", "yaw", "label", "name", "track_id", "score"):
            f[k] = np.concatenate([f[k], far[k]])
    m = evaluate(pred, gt)
    assert m.log_ba == approx(100)
    assert m.hota_temporal == approx(100)


def test_ambiguous_timestamps_are_excluded():
    gt = base_gt()
    gt[(log_id(0), P)][1]["is_positive"] = None  # ambiguous
    gt[(log_id(0), P)][0]["is_positive"] = True
    gt[(log_id(0), P)][2]["is_positive"] = False
    gt[(log_id(0), P)][3]["is_positive"] = False
    for f in gt[(log_id(1), P)]:
        f["is_positive"] = False
    pred = {k: [temporal_frame(f["timestamp_ns"], False) for f in v] for k, v in gt.items()}
    counts = temporal_counts(pred, gt)
    tp, fp, tn, fn = counts.timestamp[P]
    # 8 timestamps minus 1 ambiguous: 1 positive missed, 6 true negatives.
    assert (tp, fp, tn, fn) == (0, 0, 6, 1)
    ba = balanced_accuracy_by_prompt(counts.timestamp)[P]
    assert ba == approx(0.5)


def test_temporal_only_predictions_report_zero_hota():
    gt = base_gt()
    pred = {
        (log_id(0), P): [temporal_frame(t, t < 2) for t in range(4)],
        (log_id(1), P): [temporal_frame(t, False) for t in range(4)],
    }
    m = evaluate(pred, gt)
    assert m.hota_temporal == 0
    assert m.hota_track == 0
    assert m.timestamp_ba == approx(100)
    assert m.log_ba == approx(100)


def test_missing_pairs_raise():
    gt = base_gt()
    pred = {k: v for k, v in gt.items() if k[0] != log_id(1)}
    with pytest.raises(KeyError):
        evaluate(pred, gt)


def test_paired_bootstrap_is_deterministic_and_brackets_estimate():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 1, 60)
    b = a + rng.normal(0.05, 0.1, 60)
    units = list(range(60))

    def diff(sample):
        return float(np.mean([b[i] - a[i] for i in sample]))

    r1 = paired_bootstrap_ci(units, diff, n_resamples=500, seed=0)
    r2 = paired_bootstrap_ci(units, diff, n_resamples=500, seed=0)
    r3 = paired_bootstrap_ci(units, diff, n_resamples=500, seed=1)
    assert r1 == r2
    assert r1[1:] != r3[1:]
    point, lo, hi = r1
    assert point == approx(np.mean(b - a))
    assert lo <= point <= hi
    assert lo > 0  # the improvement is clear in this synthetic sample


def test_paired_bootstrap_identical_systems_give_zero_interval():
    units = list(range(20))
    point, lo, hi = paired_bootstrap_ci(units, lambda s: 0.0, n_resamples=100)
    assert (point, lo, hi) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([], lambda s: 0.0)
