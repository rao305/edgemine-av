"""Single-process CPU query latency for the RefAV validation pairs.

Measures the wall-clock time from receiving a prompt to producing the per-track scores for
that pair, excluding loading from disk. Scene contexts and the visual index are loaded before
timing starts. One warm-up pass over all pairs precedes the timed pass. Prompt embeddings are
taken from the index cache; the frozen OpenCLIP text tower is timed separately on the same
prompts, and the end-to-end latency adds that text encoding time for systems that use visual
evidence.

Run with one thread:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmark_latency.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/cp3/latency_val_1500.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from edgemine_av.data.refav_loader import load_log_prompt_pairs
    from edgemine_av.evaluation.benchmark import latency_summary
    from edgemine_av.hybrid.router import HybridRouter, RouterConfig
    from edgemine_av.scene.context import SceneContext
    from edgemine_av.symbolic.compiler import compile_prompt
    from edgemine_av.vision.index import VisualIndex
    from edgemine_av.vision.retriever import VisionOnlyRetriever
    from edgemine_av.vision.text import OpenClipTextEncoder

    threads = {
        k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    }
    pairs = load_log_prompt_pairs(ROOT / "data/refav/log_prompt_pairs_val.json")
    logs = list(pairs)[: args.limit] if args.limit else list(pairs)
    index = VisualIndex.load(ROOT / "results/cp2/visual_index")
    ctxs = {lid: SceneContext.from_log_dir(ROOT / "data/av2/val" / lid) for lid in logs}
    order = [(lid, p) for lid in logs for p in pairs[lid]]

    systems = {
        "symbolic_only": (HybridRouter(index, RouterConfig(use_visual=False)), False),
        "vision_only": (VisionOnlyRetriever(index), True),
        "hybrid": (HybridRouter(index), True),
    }

    def run(model, lid, prompt):
        emb = index.prompt_embedding(prompt)
        plan = compile_prompt(prompt)
        if isinstance(model, VisionOnlyRetriever):
            return model.score(ctxs[lid], prompt, emb)
        return model.score(ctxs[lid], prompt, emb, plan)

    results = {}
    for name, (model, _) in systems.items():
        for lid, p in order:  # warm-up pass
            run(model, lid, p)
        times = []
        for lid, p in order:
            t0 = time.perf_counter()
            run(model, lid, p)
            times.append((time.perf_counter() - t0) * 1000)
        results[name] = {"cached_text": times}
        print(name, {k: round(v, 2) for k, v in latency_summary(times).items()}, flush=True)

    t0 = time.time()
    encoder = OpenClipTextEncoder(index.meta["model"], index.meta["pretrained"], device="cpu")
    load_s = time.time() - t0
    prompts = sorted({p for _, p in order})
    encoder.encode(prompts[:2])
    text_ms = {}
    for p in prompts:
        t1 = time.perf_counter()
        live = encoder.encode([p])[0]
        text_ms[p] = (time.perf_counter() - t1) * 1000
        cached = index.prompt_embedding(p)
        if cached is not None and abs(float(live @ cached) - 1.0) > 1e-4:
            raise RuntimeError(f"live embedding differs from cached embedding for {p!r}")
    text_list = [text_ms[p] for _, p in order]
    print("text", {k: round(v, 2) for k, v in latency_summary(text_list).items()}, flush=True)

    out_systems = {}
    for name, (_, uses_text) in systems.items():
        cached = results[name]["cached_text"]
        entry = {"cached_text_ms": latency_summary(cached)}
        if uses_text:
            entry["end_to_end_with_live_text_ms"] = latency_summary(
                [c + t for c, t in zip(cached, text_list, strict=True)]
            )
        else:
            entry["end_to_end_with_live_text_ms"] = latency_summary(cached)
            entry["note"] = "symbolic_only does not encode the prompt text"
        out_systems[name] = entry

    hybrid_p95 = out_systems["hybrid"]["end_to_end_with_live_text_ms"]["p95"]
    all_p95 = {n: v["end_to_end_with_live_text_ms"]["p95"] for n, v in out_systems.items()}
    out = {
        "split": "refav_val",
        "num_pairs": len(order),
        "num_logs": len(logs),
        "process": "single process, single thread",
        "thread_env": threads,
        "warmup_passes": 1,
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "text_encoder": {
            "model": index.meta["model"],
            "pretrained": index.meta["pretrained"],
            "load_s": load_s,
            "unique_prompts": len(prompts),
            "live_encode_ms": latency_summary(list(text_ms.values())),
            "live_matches_cached": True,
        },
        "systems": out_systems,
        "gate_G8_latency": {
            "criterion": "p95 query latency below 1 s per pair on CPU",
            "hybrid_end_to_end_p95_ms": hybrid_p95,
            "all_systems_end_to_end_p95_ms": all_p95,
            "passed": bool(all(v < 1000 for v in all_p95.values())),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
