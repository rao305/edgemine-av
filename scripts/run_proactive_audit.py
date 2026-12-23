"""Run the proactive long-tail miners on the validation logs and prepare a precision audit.

Mines the six event families on every validation log, records clip counts, severity and
front-camera visibility per family, draws a deterministic sample of up to 30 clips per family
(seed 0) and renders one verification strip per sampled clip (front-center frame nearest the
peak with the projected 3D boxes, plus a BEV inset) to the audit directory. The verdicts of
the visual review are read back from a JSON file and turned into precision with Wilson 95%
intervals.

    python scripts/run_proactive_audit.py --workers 6 --audit-dir ../edgemine-av-brief/audit_sheets
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PER_FAMILY = 30
SEED = 0


def mine_log(log_id: str) -> list[dict]:
    from edgemine_av.mining.risk_miners import FAMILIES, mine_all
    from edgemine_av.scene.context import SceneContext
    from edgemine_av.triage.cards import CameraLookup, generate_triage_card

    log_dir = ROOT / "data/av2/val" / log_id
    ctx = SceneContext.from_log_dir(log_dir)
    camera = CameraLookup(log_dir=log_dir, index=_INDEX, log_id=log_id)
    out = []
    for inc in mine_all(ctx, FAMILIES):
        card = generate_triage_card(ctx, inc, camera=camera)
        d = inc.to_dict()
        d["camera_visible"] = bool(card.camera_visible)
        d["headline"] = card.headline
        out.append(d)
    return out


_INDEX = None


def _init():
    global _INDEX
    from edgemine_av.vision.index import VisualIndex

    _INDEX = VisualIndex.load(ROOT / "results/cp2/visual_index")


def sample_clips(incidents: list[dict], per_family: int = SAMPLE_PER_FAMILY, seed: int = SEED):
    """Deterministic sample of up to per_family clips per family."""
    rng = np.random.default_rng(seed)
    samples = {}
    families = sorted({d["family"] for d in incidents})
    for fam in families:
        items = sorted(
            (d for d in incidents if d["family"] == fam),
            key=lambda d: (d["log_id"], d["start_ns"], d["primary_track_id"]),
        )
        n = min(per_family, len(items))
        idx = sorted(rng.choice(len(items), size=n, replace=False).tolist()) if items else []
        samples[fam] = [items[i] for i in idx]
    return samples


def clip_key(d: dict) -> str:
    return f"{d['log_id']}|{d['family']}|{d['start_ns']}|{d['primary_track_id']}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--audit-dir", type=Path, default=ROOT.parent / "edgemine-av-brief/audit_sheets"
    )
    ap.add_argument("--verdicts", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "results/cp3/proactive_audit.json")
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    from edgemine_av.data.refav_loader import load_log_prompt_pairs
    from edgemine_av.evaluation.benchmark import wilson_interval
    from edgemine_av.mining.risk_miners import FAMILIES

    pairs = load_log_prompt_pairs(ROOT / "data/refav/log_prompt_pairs_val.json")
    logs = list(pairs)
    incidents: list[dict] = []
    with ProcessPoolExecutor(args.workers, initializer=_init) as ex:
        for res in ex.map(mine_log, logs):
            incidents.extend(res)
    incidents.sort(key=lambda d: (d["family"], d["log_id"], d["start_ns"], d["primary_track_id"]))

    families = {}
    for fam in FAMILIES:
        items = [d for d in incidents if d["family"] == fam]
        sev = np.array([d["severity"] for d in items]) if items else np.zeros(0)
        families[fam] = {
            "clips": len(items),
            "logs_with_clips": len({d["log_id"] for d in items}),
            "camera_visible": int(sum(d["camera_visible"] for d in items)),
            "camera_visible_rate": (
                float(np.mean([d["camera_visible"] for d in items])) if items else None
            ),
            "severity": {
                "mean": float(sev.mean()) if len(sev) else None,
                "median": float(np.median(sev)) if len(sev) else None,
                "min": float(sev.min()) if len(sev) else None,
                "max": float(sev.max()) if len(sev) else None,
                "high_tier_fraction": float(np.mean(sev >= 0.6)) if len(sev) else None,
            },
        }

    samples = sample_clips(incidents)
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    with open(args.audit_dir / "incidents_all.json", "w") as fh:
        json.dump(incidents, fh)
    manifest = []
    for fam, items in samples.items():
        for j, d in enumerate(items):
            manifest.append({"family": fam, "sample_index": j, "key": clip_key(d), **d})
    with open(args.audit_dir / "audit_sample.json", "w") as fh:
        json.dump(manifest, fh, indent=1)
    if not args.skip_render:
        from edgemine_av.evaluation.clip_render import render_audit_strips

        render_audit_strips(manifest, args.audit_dir, ROOT / "data/av2/val")

    verdicts = None
    if args.verdicts and args.verdicts.exists():
        verdicts = json.loads(args.verdicts.read_text())

    audit = {}
    for fam in FAMILIES:
        rows = [m for m in manifest if m["family"] == fam]
        entry = {"sampled": len(rows)}
        if verdicts is not None:
            vs = [verdicts["verdicts"].get(m["key"]) for m in rows]
            judged = [v for v in vs if v is not None]
            correct = sum(1 for v in judged if v["correct"])
            lo, hi = wilson_interval(correct, len(judged))
            entry.update(
                {
                    "reviewed": len(judged),
                    "correct": correct,
                    "precision": correct / len(judged) if judged else None,
                    "wilson_95_ci": [lo, hi],
                    "failure_modes": _count_modes(judged),
                }
            )
        audit[fam] = entry

    out = {
        "split": "refav_val",
        "num_logs": len(logs),
        "families": families,
        "total_clips": len(incidents),
        "sampling": {
            "per_family": SAMPLE_PER_FAMILY,
            "seed": SEED,
            "method": "uniform without replacement over the family's clips, sorted by key",
        },
        "review": None if verdicts is None else verdicts.get("review"),
        "precision_audit": audit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({f: families[f]["clips"] for f in FAMILIES}), "total", len(incidents))
    print("wrote", args.out)


def _count_modes(judged: list[dict]) -> dict[str, int]:
    modes: dict[str, int] = {}
    for v in judged:
        if not v["correct"]:
            m = v.get("reason", "unspecified")
            modes[m] = modes.get(m, 0) + 1
    return dict(sorted(modes.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    main()
