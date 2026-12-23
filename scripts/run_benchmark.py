"""Run the RefAV validation benchmark for all systems and ablations.

Builds the ground truth (official 50 m range, 5 m dilated drivable-area ROI and ambiguous
timestamps) and the predictions of every system for all 1,500 validation (log, prompt) pairs,
computes the four official metrics, and estimates paired log-clustered bootstrap 95%
intervals. Per-log work runs in a process pool; results are written to results/cp3/.

    python scripts/run_benchmark.py --workers 6
"""

from __future__ import annotations

import argparse
import json
import pickle
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "data/refav/log_prompt_pairs_val.json"
ANNOTATIONS = ROOT / "data/refav/scenario_mining_val_annotations.feather"
LOG_ROOT = ROOT / "data/av2/val"
INDEX_DIR = ROOT / "results/cp2/visual_index"

_INDEX = None
_PAIRS = None
_ANN = None


def _init(pairs, ann_dir):
    global _INDEX, _PAIRS, _ANN
    from edgemine_av.vision.index import VisualIndex

    _INDEX = VisualIndex.load(INDEX_DIR)
    _PAIRS = pairs
    _ANN = Path(ann_dir)


def _system_scores(ctx, prompt, emb):
    from edgemine_av.evaluation.benchmark import SYSTEMS
    from edgemine_av.hybrid.router import HybridRouter, RouterConfig
    from edgemine_av.symbolic.compiler import compile_prompt
    from edgemine_av.vision.retriever import VisionOnlyRetriever

    plan = compile_prompt(prompt)
    out = {}
    for name, cfg in SYSTEMS.items():
        if cfg.get("vision"):
            out[name] = VisionOnlyRetriever(_INDEX).score(ctx, prompt, emb).score
        else:
            switches = {k: v for k, v in cfg.items() if k != "vision"}
            router = HybridRouter(_INDEX, RouterConfig(**switches))
            out[name] = router.score(ctx, prompt, emb, plan).score
    return out


def process_log(log_id: str) -> dict:
    """Ground truth and predictions of one log, already range- and ROI-filtered."""
    from edgemine_av.evaluation.ground_truth import build_log_ground_truth, prediction_frames
    from edgemine_av.evaluation.metrics import filter_max_dist
    from edgemine_av.evaluation.roi_filter import assign_is_positive, filter_roi
    from edgemine_av.scene.context import SceneContext

    t0 = time.time()
    log_dir = LOG_ROOT / log_id
    ctx = SceneContext.from_log_dir(log_dir)
    roi = ctx.map_index.roi
    import pandas as pd

    prompts = _PAIRS[log_id]
    # Each log's mining annotations are stored separately so workers never hold the full
    # 1.1 GB annotation table.
    log_ann = pd.read_feather(_ANN / f"{log_id}.feather")
    gt = build_log_ground_truth(log_id, log_ann, log_dir, prompts)
    gt = assign_is_positive(gt, {log_id: roi})
    gt = filter_roi(filter_max_dist(gt), {log_id: roi})
    preds = {name: {} for name in _system_scores_names()}
    for prompt in prompts:
        emb = _INDEX.prompt_embedding(prompt)
        for name, score in _system_scores(ctx, prompt, emb).items():
            frames = prediction_frames(ctx, score)
            key = (log_id, prompt)
            preds[name][key] = filter_roi(filter_max_dist({key: frames}), {log_id: roi})[key]
    return {"log_id": log_id, "gt": gt, "preds": preds, "seconds": time.time() - t0}


def _system_scores_names():
    from edgemine_av.evaluation.benchmark import SYSTEMS

    return list(SYSTEMS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N logs (debug)")
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results/cp3/benchmark_val_1500.json")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from edgemine_av.data.refav_loader import load_log_prompt_pairs
    from edgemine_av.evaluation.benchmark import COMPARISONS, SYSTEMS, paired_log_bootstrap
    from edgemine_av.evaluation.ground_truth import load_val_annotations
    from edgemine_av.evaluation.metrics import aggregate_components, pair_components

    pairs = load_log_prompt_pairs(PAIRS)
    logs = list(pairs)
    if args.limit:
        logs = logs[: args.limit]
        pairs = {k: pairs[k] for k in logs}
    t0 = time.time()
    ann_dir = args.cache_dir or (ROOT / "results/cp3/cache")
    ann_dir = Path(ann_dir) / "log_annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    missing = [lid for lid in logs if not (ann_dir / f"{lid}.feather").exists()]
    if missing:
        ann = load_val_annotations(ANNOTATIONS, missing)
        for lid, df in ann.groupby("log_id"):
            df.reset_index(drop=True).to_feather(ann_dir / f"{lid}.feather")
        del ann
    print(f"annotations prepared in {time.time() - t0:.1f} s", flush=True)

    results = {}
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(pairs, str(ann_dir))) as ex:
        for i, res in enumerate(ex.map(process_log, logs, chunksize=1)):
            results[res["log_id"]] = res
            if (i + 1) % 10 == 0 or i + 1 == len(logs):
                print(f"  {i + 1}/{len(logs)} logs, {time.time() - t0:.1f} s", flush=True)
    prep_s = time.time() - t0

    gt = {}
    preds = {name: {} for name in SYSTEMS}
    for lid in logs:
        gt.update(results[lid]["gt"])
        for name in SYSTEMS:
            preds[name].update(results[lid]["preds"][name])
    if args.cache_dir:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        with open(args.cache_dir / "filtered_sequences.pkl", "wb") as fh:
            pickle.dump({"gt": gt, "preds": preds}, fh, protocol=pickle.HIGHEST_PROTOCOL)
    n_pairs = len(gt)
    ambiguous = sum(f.get("is_positive") is None for v in gt.values() for f in v)
    n_frames = sum(len(v) for v in gt.values())
    del results

    comps = {}
    metrics = {}
    timing = {}
    for name in SYSTEMS:
        t0 = time.time()
        comps[name] = pair_components(preds[name], gt)
        metrics[name] = aggregate_components(comps[name])
        timing[name] = time.time() - t0
        print(name, {m: round(v, 3) for m, v in metrics[name].items()}, flush=True)
    del preds

    comparisons = {}
    t0 = time.time()
    for a, b in COMPARISONS:
        comparisons[f"{a} - {b}"] = paired_log_bootstrap(
            comps[a], comps[b], n_resamples=args.resamples, seed=args.seed
        )
    boot_s = time.time() - t0

    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        commit = None

    full_split = n_pairs == 1500 and len(logs) == 150
    g7 = full_split and all(s in metrics for s in ("symbolic_only", "vision_only", "hybrid"))
    hota_diff = comparisons["hybrid - symbolic_only"]["HOTA-Temporal"]
    out = {
        "split": "refav_val",
        "num_logs": len(logs),
        "num_pairs": n_pairs,
        "num_prompts": len({p for _, p in gt}),
        "evaluation_frames": n_frames,
        "ambiguous_frames": int(ambiguous),
        "ground_truth": (
            "official conversion: 2 Hz timestamps, 50 m range filter, 5 m dilated drivable-area "
            "ROI, ambiguous timestamps excluded from the temporal balanced accuracy"
        ),
        "metrics": metrics,
        "paired_bootstrap": {
            "resamples": args.resamples,
            "seed": args.seed,
            "unit": "log",
            "interval": "percentile 95%",
            "note": (
                "score thresholds are fixed at the values chosen on the full split; "
                "components are recombined per resample"
            ),
            "comparisons": comparisons,
        },
        "gates": {
            "G7": {
                "criterion": (
                    "all 1,500 validation pairs evaluated for symbolic_only, vision_only and "
                    "hybrid, with paired bootstrap 95% CIs"
                ),
                "passed": bool(g7),
            },
            "G8_accuracy": {
                "criterion": (
                    "hybrid beats symbolic_only on HOTA-Temporal with the 95% CI of the "
                    "difference above zero"
                ),
                "difference": hota_diff["difference"],
                "ci_low": hota_diff["ci_low"],
                "ci_high": hota_diff["ci_high"],
                "passed": bool(hota_diff["ci_low"] > 0),
            },
        },
        "systems": {k: v for k, v in SYSTEMS.items()},
        "runtime_s": {
            "prepare_logs": prep_s,
            "components_per_system": timing,
            "bootstrap_all_comparisons": boot_s,
        },
        "workers": args.workers,
        "python": platform.python_version(),
        "git_commit_before_results": commit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
