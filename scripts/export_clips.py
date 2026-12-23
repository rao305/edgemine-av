"""Export curated validation clip bundles for the replay viewer.

Each bundle holds 10-15 front-center camera frames at the 2 Hz evaluation timestamps, the
synced 3D object poses and static map geometry for the bird's-eye view, the projected camera
boxes of the highlighted tracks, and the incident triage card. Mined clips come from the
proactive miners; query clips are RefAV validation (log, prompt) pairs scored by the hybrid
retriever, with the referred and related objects taken from the RefAV annotations.

    python scripts/export_clips.py --out results/cp3/clips
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG_ROOT = ROOT / "data/av2/val"
INDEX_DIR = ROOT / "results/cp2/visual_index"
ANNOTATIONS = ROOT / "data/refav/scenario_mining_val_annotations.feather"

# Curated selection: (clip id, family, log prefix, start_ns) for mined incidents and
# (clip id, log prefix, prompt) for RefAV query hits.
MINED_SELECTION = [
    ("cut_in_4e3fedbb", "cut_in", "4e3fedbb"),
    ("hard_brake_de9cf513", "hard_brake", "de9cf513"),
    ("close_vru_335aabef", "close_vru", "335aabef"),
    ("unprotected_turn_44adf4c4", "unprotected_turn", "44adf4c4"),
    ("lane_change_6aaf5b08", "lane_change", "6aaf5b08"),
    ("low_ttc_76916359", "low_ttc", "76916359"),
]
QUERY_SELECTION = [
    ("refav_0b86f508_bicycle_facing_traffic", "0b86f508", "bicycle facing toward moving traffic"),
    ("refav_d1395998_pedestrian_facing_bus", "d1395998", "pedestrian facing toward the bus"),
]
# For close_vru the chosen incident is the wheeled rider, not the wheeled device on the same log.
MINED_TRACK_PREFIX = {"close_vru_335aabef": "758bcb8d"}


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def resolve_log(prefix: str, logs: list[str]) -> str:
    hits = [lid for lid in logs if lid.startswith(prefix)]
    if len(hits) != 1:
        raise ValueError(f"log prefix {prefix} matches {len(hits)} logs")
    return hits[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/cp3/clips")
    ap.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="optional directory for peak camera + BEV previews of each clip",
    )
    args = ap.parse_args()

    import pandas as pd

    from edgemine_av.data.refav_loader import load_log_prompt_pairs
    from edgemine_av.evaluation.clip_export import export_clip
    from edgemine_av.evaluation.clip_render import LogRenderData
    from edgemine_av.hybrid.router import HybridRouter
    from edgemine_av.mining.risk_miners import FAMILIES, MinedIncident, mine_all
    from edgemine_av.symbolic.compiler import compile_prompt
    from edgemine_av.triage.cards import CameraLookup, generate_triage_card
    from edgemine_av.vision.index import VisualIndex

    pairs = load_log_prompt_pairs(ROOT / "data/refav/log_prompt_pairs_val.json")
    logs = list(pairs)
    index = VisualIndex.load(INDEX_DIR)
    router = HybridRouter(index)

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    cache: dict[str, LogRenderData] = {}

    def render_data(lid: str) -> LogRenderData:
        if lid not in cache:
            cache.clear()
            cache[lid] = LogRenderData(LOG_ROOT / lid)
        return cache[lid]

    def finish(clip_id: str, entry: dict, result: dict, source: str) -> None:
        clip_dir = args.out / clip_id
        size = dir_size(clip_dir)
        manifest.append(
            {
                "clip_id": clip_id,
                "source": source,
                **entry,
                "num_frames": result["num_frames"],
                "bytes": size,
            }
        )
        if args.preview_dir:
            result["preview"].save(args.preview_dir / f"{clip_id}.jpg", quality=88)
        print(f"{clip_id}: {result['num_frames']} frames, {size / 1024:.0f} KB", flush=True)

    # Mined incidents, regenerated from the logs so the selection stays reproducible.
    for clip_id, family, prefix in MINED_SELECTION:
        lid = resolve_log(prefix, logs)
        data = render_data(lid)
        ctx = data.ctx
        incidents = [d for d in mine_all(ctx, FAMILIES) if d.family == family]
        incidents = [d for d in incidents if d.log_id == lid]
        track_prefix = MINED_TRACK_PREFIX.get(clip_id)
        if track_prefix:
            incidents = [d for d in incidents if d.primary_track_id.startswith(track_prefix)]
        if not incidents:
            raise RuntimeError(f"no {family} incident in {lid}")
        camera = CameraLookup(log_dir=LOG_ROOT / lid, index=index, log_id=lid)
        # Prefer incidents whose primary object is seen by the front camera; otherwise the
        # most severe one.
        cards = [generate_triage_card(ctx, d, camera=camera) for d in incidents]
        order = sorted(
            range(len(incidents)),
            key=lambda k: (not cards[k].camera_visible, -incidents[k].severity),
        )
        inc: MinedIncident = incidents[order[0]]
        card = cards[order[0]]
        result = export_clip(
            data,
            args.out / clip_id,
            clip_id,
            inc.start_ns,
            inc.end_ns,
            inc.peak_ns,
            inc.primary_track_id,
            list(inc.related_track_ids),
            card.to_dict(),
            {"source": "proactive", "family": family, "severity": round(float(inc.severity), 3)},
        )
        finish(
            clip_id,
            {
                "family": family,
                "log_id": lid,
                "headline": card.headline,
                "camera_visible": bool(card.camera_visible),
            },
            result,
            "proactive",
        )

    # RefAV query hits.
    ann = pd.read_feather(
        ANNOTATIONS, columns=["log_id", "prompt", "track_uuid", "mining_category", "timestamp_ns"]
    )
    for clip_id, prefix, prompt in QUERY_SELECTION:
        lid = resolve_log(prefix, logs)
        if prompt not in pairs[lid]:
            raise RuntimeError(f"{prompt!r} is not a validation prompt of {lid}")
        data = render_data(lid)
        ctx = data.ctx
        emb = index.prompt_embedding(prompt)
        scores = router.score(ctx, prompt, emb, compile_prompt(prompt)).score
        camera = CameraLookup(log_dir=LOG_ROOT / lid, index=index, log_id=lid)
        card = generate_triage_card(ctx, prompt=prompt, track_scores=scores, camera=camera)
        sub = ann[(ann.log_id == lid) & (ann.prompt == prompt)]
        known = set(ctx.track_ids)
        referred = sorted(set(sub[sub.mining_category == "REFERRED_OBJECT"].track_uuid) & known)
        related = sorted(
            (set(sub[sub.mining_category == "RELATED_OBJECT"].track_uuid) & known) - set(referred)
        )
        ref_ts = sub[sub.mining_category == "REFERRED_OBJECT"].timestamp_ns.to_numpy(np.int64)
        if len(ref_ts):
            start_ns, end_ns = int(ref_ts.min()), int(ref_ts.max())
            peak_ns = int(np.median(ref_ts))
        else:
            start_ns, end_ns, peak_ns = card.start_ns, card.end_ns, card.peak_ns
        primary = referred[0] if referred else card.primary_track_id
        # Put the annotated object with the highest hybrid score first.
        if referred:
            peak_scores = {t: float(np.max(scores[ctx.track_ids.index(t)])) for t in referred}
            referred = sorted(referred, key=lambda t: -peak_scores[t])
            primary = referred[0]
        result = export_clip(
            data,
            args.out / clip_id,
            clip_id,
            start_ns,
            end_ns,
            peak_ns,
            primary,
            referred[1:] + related,
            card.to_dict(),
            {
                "source": "query",
                "family": "refav_query",
                "prompt": prompt,
                "referred_track_ids": referred,
                "related_track_ids_annotated": related,
            },
        )
        finish(
            clip_id,
            {
                "family": "refav_query",
                "prompt": prompt,
                "log_id": lid,
                "headline": card.headline,
                "camera_visible": bool(card.camera_visible),
                "referred_objects": len(referred),
            },
            result,
            "query",
        )

    total = dir_size(args.out)
    out = {
        "split": "refav_val",
        "camera": "ring_front_center",
        "frame_rate_hz": 2,
        "num_clips": len(manifest),
        "total_bytes": total,
        "clips": manifest,
    }
    (args.out / "manifest.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {len(manifest)} clips, {total / 1024 / 1024:.2f} MB to {args.out}")


if __name__ == "__main__":
    main()
