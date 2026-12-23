#!/usr/bin/env python3
"""Build the local visual attribute index from front-center camera frames.

Runs fully locally with a frozen OpenCLIP model on CPU. No API keys and no network calls are
needed once the model weights are cached. The script reads only sensor logs, camera frames and
the RefAV validation pair list (prompt strings); it never reads validation labels.

    python scripts/build_visual_index.py --out results/cp2/visual_index

Outputs (gitignored): frames.npz, crops.npz, visibility.npz, prompts.npz, meta.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edgemine_av.data.av2_loader import (  # noqa: E402
    EgoPoseIndex,
    list_camera_frames,
    load_camera_calibration,
    nearest_camera_frame,
)
from edgemine_av.data.refav_loader import load_log_prompt_pairs  # noqa: E402
from edgemine_av.scene.context import SceneContext  # noqa: E402
from edgemine_av.vision.index import VisualIndex  # noqa: E402
from edgemine_av.vision.projection import CROP_VISIBLE, project_tracks_to_camera  # noqa: E402

DEFAULT_MODEL = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"


class ImageEncoder:
    def __init__(self, model_name: str, pretrained: str, threads: int):
        import open_clip
        import torch

        torch.set_num_threads(threads)
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def encode_images(self, images: list, batch_size: int = 64) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                x = torch.stack([self.preprocess(im) for im in images[i : i + batch_size]])
                f = self.model.encode_image(x).float()
                f = f / f.norm(dim=-1, keepdim=True)
                out.append(f.numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)

    def encode_texts(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                tok = self.tokenizer(texts[i : i + batch_size])
                f = self.model.encode_text(tok).float()
                f = f / f.norm(dim=-1, keepdim=True)
                out.append(f.numpy())
        return np.concatenate(out) if out else np.zeros((0, 1), dtype=np.float32)


def collect_log(log_dir: Path, max_range_m: float) -> dict:
    """Collect frame paths, crop boxes and visibility records for one log (no model calls)."""
    from PIL import Image

    ctx = SceneContext.from_log_dir(log_dir, with_map=False)
    calib = load_camera_calibration(log_dir)
    poses = EgoPoseIndex.from_log_dir(log_dir)
    frames = list_camera_frames(log_dir)
    corners = ctx.corners_3d()
    rec = {
        "log_id": ctx.log_id,
        "frames": [],  # (eval_ts, cam_ts, path)
        "crops": [],  # (track_id, eval_ts, crop_bbox, image)
        "vis": [],  # (track_id, eval_ts, state, bbox)
        "missing_frames": 0,
    }
    decoded: dict[int, object] = {}
    for t in ctx.eval_indices.tolist():
        ts = int(ctx.timestamps_ns[t])
        cf = nearest_camera_frame(frames, ts)
        if cf is None:
            rec["missing_frames"] += 1
            continue
        cam_ts, path = cf
        rec["frames"].append((ts, cam_ts, path))
        proj = project_tracks_to_camera(
            ctx,
            t,
            poses.nearest(cam_ts),
            calib,
            corners_city=corners[:, t],
            max_range_m=max_range_m,
        )
        img = None
        for i in np.nonzero(ctx.present[:, t])[0].tolist():
            if i == 0 or ctx.dist_to_ego[i, t] > max_range_m:
                continue
            state = int(proj.state[i])
            rec["vis"].append((ctx.track_ids[i], ts, state, proj.bbox[i].astype(np.float32)))
            if state == CROP_VISIBLE:
                if img is None:
                    if cam_ts not in decoded:
                        decoded[cam_ts] = Image.open(path).convert("RGB")
                    img = decoded[cam_ts]
                box = tuple(float(v) for v in proj.crop_bbox[i])
                rec["crops"].append(
                    (ctx.track_ids[i], ts, proj.crop_bbox[i].astype(np.float32), img.crop(box))
                )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", type=Path, default=Path("results/cp2/visual_index"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    ap.add_argument("--logs", type=int, default=0, help="only the first N logs (for smoke runs)")
    ap.add_argument("--max-range-m", type=float, default=50.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4, help="log loading threads")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    t_start = time.time()
    pairs = load_log_prompt_pairs(args.data_dir / "refav" / f"log_prompt_pairs_{args.split}.json")
    logs = sorted(pairs)
    if args.logs:
        logs = logs[: args.logs]
    encoder = ImageEncoder(args.model, args.pretrained, args.threads)

    cols: dict[str, list] = {
        k: []
        for k in (
            "frame_log",
            "frame_ts",
            "frame_cam_ts",
            "frame_file",
            "frame_emb",
            "crop_log",
            "crop_track",
            "crop_ts",
            "crop_bbox",
            "crop_emb",
            "vis_log",
            "vis_track",
            "vis_ts",
            "vis_state",
            "vis_bbox",
        )
    }
    missing = 0
    t_collect = t_encode = 0.0
    chunk = max(1, args.workers)
    with ThreadPoolExecutor(args.workers) as pool:
        for start in range(0, len(logs), chunk):
            group = logs[start : start + chunk]
            a = time.time()
            recs = list(
                pool.map(
                    lambda lg: collect_log(
                        args.data_dir / "av2" / args.split / lg, args.max_range_m
                    ),
                    group,
                )
            )
            t_collect += time.time() - a
            for rec in recs:
                missing += rec["missing_frames"]
                from PIL import Image

                a = time.time()
                imgs = [Image.open(p).convert("RGB") for _, _, p in rec["frames"]]
                f_emb = encoder.encode_images(imgs, args.batch_size)
                c_emb = encoder.encode_images([c[3] for c in rec["crops"]], args.batch_size)
                t_encode += time.time() - a
                lg = rec["log_id"]
                for (ts, cam_ts, p), e in zip(rec["frames"], f_emb, strict=True):
                    cols["frame_log"].append(lg)
                    cols["frame_ts"].append(ts)
                    cols["frame_cam_ts"].append(cam_ts)
                    cols["frame_file"].append(p.name)
                    cols["frame_emb"].append(e)
                for (tr, ts, box, _), e in zip(rec["crops"], c_emb, strict=True):
                    cols["crop_log"].append(lg)
                    cols["crop_track"].append(tr)
                    cols["crop_ts"].append(ts)
                    cols["crop_bbox"].append(box)
                    cols["crop_emb"].append(e)
                for tr, ts, state, box in rec["vis"]:
                    cols["vis_log"].append(lg)
                    cols["vis_track"].append(tr)
                    cols["vis_ts"].append(ts)
                    cols["vis_state"].append(state)
                    cols["vis_bbox"].append(box)
            done = min(start + chunk, len(logs))
            print(
                f"{done}/{len(logs)} logs, frames {len(cols['frame_ts'])}, "
                f"crops {len(cols['crop_ts'])}, {time.time() - t_start:.0f}s",
                flush=True,
            )

    prompts = sorted({p for lg in logs for p in pairs[lg]})
    a = time.time()
    prompt_emb = encoder.encode_texts(prompts)
    t_text = time.time() - a

    dim = int(cols["frame_emb"][0].shape[0]) if cols["frame_emb"] else 0
    index = VisualIndex.from_arrays(
        frame_log=np.array(cols["frame_log"], dtype=str),
        frame_ts=np.array(cols["frame_ts"], dtype=np.int64),
        frame_cam_ts=np.array(cols["frame_cam_ts"], dtype=np.int64),
        frame_file=np.array(cols["frame_file"], dtype=str),
        frame_emb=np.array(cols["frame_emb"], dtype=np.float32).reshape(-1, dim),
        crop_log=np.array(cols["crop_log"], dtype=str),
        crop_track=np.array(cols["crop_track"], dtype=str),
        crop_ts=np.array(cols["crop_ts"], dtype=np.int64),
        crop_bbox=np.array(cols["crop_bbox"], dtype=np.float32).reshape(-1, 4),
        crop_emb=np.array(cols["crop_emb"], dtype=np.float32).reshape(-1, dim),
        vis_log=np.array(cols["vis_log"], dtype=str),
        vis_track=np.array(cols["vis_track"], dtype=str),
        vis_ts=np.array(cols["vis_ts"], dtype=np.int64),
        vis_state=np.array(cols["vis_state"], dtype=np.int8),
        vis_bbox=np.array(cols["vis_bbox"], dtype=np.float32).reshape(-1, 4),
        prompt_text=np.array(prompts, dtype=str),
        prompt_emb=prompt_emb,
        meta={
            "model": args.model,
            "pretrained": args.pretrained,
            "embedding_dim": dim,
            "split": args.split,
            "num_logs": len(logs),
            "camera": "ring_front_center",
            "max_range_m": args.max_range_m,
            "missing_frames": missing,
        },
    )
    index.save(args.out)
    total = time.time() - t_start
    summary = {
        "logs": len(logs),
        "frames": len(cols["frame_ts"]),
        "crops": len(cols["crop_ts"]),
        "visibility_records": len(cols["vis_ts"]),
        "prompts": len(prompts),
        "missing_frames": missing,
        "collect_s": round(t_collect, 1),
        "encode_s": round(t_encode, 1),
        "text_encode_s": round(t_text, 2),
        "total_s": round(total, 1),
    }
    (args.out / "build_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
