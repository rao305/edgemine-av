"""Export synced front-camera, BEV and triage-card clip bundles."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from edgemine_av.evaluation.clip_render import (
    LogRenderData,
    draw_bev,
    draw_camera,
    time_index,
    track_indices,
)
from edgemine_av.scene.context import EVAL_STRIDE

EXPORT_WIDTH = 420
JPEG_QUALITY = 72
ROLE_CODES = {"other": 0, "related": 1, "primary": 2}


def eval_window(ctx, start_ns: int, end_ns: int, peak_ns: int, n_min=10, n_max=15) -> list[int]:
    """Indices of 10-15 evaluation timestamps (2 Hz) covering the event window around the peak."""
    ev = ctx.eval_indices
    ts = ctx.timestamps_ns[ev]
    pk = int(np.argmin(np.abs(ts - int(peak_ns))))
    a = int(np.searchsorted(ts, int(start_ns), side="left"))
    b = int(np.searchsorted(ts, int(end_ns), side="right")) - 1
    a, b = min(a, pk), max(b, pk)
    # pad symmetrically to at least n_min frames
    while b - a + 1 < n_min:
        if a > 0 and (pk - a <= b - pk or b >= len(ts) - 1):
            a -= 1
        elif b < len(ts) - 1:
            b += 1
        else:
            break
    # trim symmetrically around the peak to at most n_max frames
    while b - a + 1 > n_max:
        if pk - a > b - pk:
            a += 1
        else:
            b -= 1
    return [int(ev[j]) for j in range(a, b + 1)]


def _track_table(ctx, frames: list[dict]) -> list[dict]:
    """Index the tracks that appear in the clip and rewrite per-frame objects and boxes as arrays.

    Objects become [track, x, y, yaw, length, width] and projected boxes become
    [track, role, x0, y0, x1, y1], where track indexes the returned table and role is
    2 for the primary track, 1 for a related track and 0 otherwise.
    """
    index: dict[str, int] = {}
    table: list[dict] = []

    def ref(track_id: str) -> int:
        if track_id not in index:
            i = ctx.track_ids.index(track_id)
            index[track_id] = len(table)
            table.append({"track_id": track_id, "category": str(ctx.category[i]), "is_ego": i == 0})
        return index[track_id]

    for f in frames:
        f["objects"] = [
            [ref(o["track_id"]), o["x"], o["y"], o["yaw"], o["length"], o["width"]]
            for o in f["objects"]
        ]
        f["boxes"] = [
            [ref(b["track_id"]), ROLE_CODES[b["role"]], *b["bbox_xyxy"]] for b in f["boxes"]
        ]
    return table


def _bev_geometry(data: LogRenderData, t: int, radius_m: float = 70.0) -> dict:
    """Static and dynamic BEV geometry in the city frame, rounded to centimetres."""
    ctx = data.ctx
    ego = np.array([ctx.x[0, t], ctx.y[0, t]])

    def near(pts):
        return np.linalg.norm(np.asarray(pts)[:, :2] - ego, axis=1).min() <= radius_m

    def rnd(pts):
        return [[round(float(x), 2), round(float(y), 2)] for x, y in np.asarray(pts)[:, :2]]

    drivable = [
        rnd(p.exterior.coords) for p in data.vmap.drivable_areas.values() if near(p.exterior.coords)
    ]
    lanes = []
    for lane in data.vmap.lane_segments.values():
        left, right = lane.left_boundary[:, :2], lane.right_boundary[:, :2]
        if not near(left):
            continue
        li = np.linspace(0, len(left) - 1, 11).round().astype(int)
        ri = np.linspace(0, len(right) - 1, 11).round().astype(int)
        lanes.append(rnd(0.5 * (left[li] + right[ri])))
    return {"drivable_polygons": drivable, "lane_centerlines": lanes}


def _objects(ctx, t: int, radius_m: float = 70.0) -> list[dict]:
    out = []
    for i in range(ctx.n_tracks):
        if not ctx.present[i, t]:
            continue
        if np.hypot(ctx.x[i, t] - ctx.x[0, t], ctx.y[i, t] - ctx.y[0, t]) > radius_m:
            continue
        out.append(
            {
                "track_id": ctx.track_ids[i],
                "category": str(ctx.category[i]),
                "is_ego": i == 0,
                "x": round(float(ctx.x[i, t]), 2),
                "y": round(float(ctx.y[i, t]), 2),
                "yaw": round(float(ctx.yaw[i, t]), 4),
                "length": round(float(ctx.length[i, t]), 2),
                "width": round(float(ctx.width[i, t]), 2),
            }
        )
    return out


def export_clip(
    data: LogRenderData,
    out_dir: Path,
    clip_id: str,
    start_ns: int,
    end_ns: int,
    peak_ns: int,
    primary_track_id: str | None,
    related_track_ids: list[str],
    card: dict,
    meta: dict,
) -> dict:
    """Write frames and clip.json for one clip; returns the manifest entry."""
    ctx = data.ctx
    out_dir = Path(out_dir)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    primary = track_indices(ctx, [primary_track_id] if primary_track_id else [])
    related = track_indices(ctx, related_track_ids)
    idx = eval_window(ctx, start_ns, end_ns, peak_ns)
    frames = []
    for k, t in enumerate(idx):
        ts = int(ctx.timestamps_ns[t])
        img, boxes, cam_ts = draw_camera(data, ts, EXPORT_WIDTH, primary, related, draw_all=False)
        name = f"frames/{k:02d}.jpg"
        # draw_camera already drew the highlighted boxes; store the clean resized image instead
        hit = data.camera_frame(ts)
        if hit is not None:
            from PIL import Image

            raw = Image.open(hit[1]).convert("RGB")
            scale = EXPORT_WIDTH / raw.width
            raw = raw.resize(
                (EXPORT_WIDTH, int(round(raw.height * scale))), Image.Resampling.BILINEAR
            )
            raw.save(frames_dir / f"{k:02d}.jpg", quality=JPEG_QUALITY)
            w, h = raw.size
        else:
            img.save(frames_dir / f"{k:02d}.jpg", quality=JPEG_QUALITY)
            w, h = img.size
        boxes_out = []
        for i, box in boxes.items():
            boxes_out.append(
                {
                    "track_id": ctx.track_ids[i],
                    "category": str(ctx.category[i]),
                    "role": "primary" if i in primary else ("related" if i in related else "other"),
                    "bbox_xyxy": box,
                }
            )
        frames.append(
            {
                "index": k,
                "timestamp_ns": ts,
                "camera_timestamp_ns": cam_ts,
                "image": name,
                "width": w,
                "height": h,
                "is_peak": abs(ts - int(peak_ns))
                == min(abs(int(ctx.timestamps_ns[u]) - int(peak_ns)) for u in idx),
                "boxes": boxes_out,
                "ego_pose": {
                    "x": round(float(ctx.x[0, t]), 2),
                    "y": round(float(ctx.y[0, t]), 2),
                    "yaw": round(float(ctx.yaw[0, t]), 4),
                },
                "objects": _objects(ctx, t),
            }
        )
    tracks = _track_table(ctx, frames)
    bev_static = _bev_geometry(data, time_index(ctx, peak_ns))
    clip = {
        "clip_id": clip_id,
        "log_id": ctx.log_id,
        **meta,
        "start_ns": int(start_ns),
        "end_ns": int(end_ns),
        "peak_ns": int(peak_ns),
        "primary_track_id": primary_track_id,
        "related_track_ids": list(related_track_ids),
        "camera": "ring_front_center",
        "eval_stride": EVAL_STRIDE,
        "image_width": EXPORT_WIDTH,
        "tracks": tracks,
        "object_fields": ["track", "x", "y", "yaw", "length", "width"],
        "box_fields": ["track", "role", "x0", "y0", "x1", "y1"],
        "box_roles": {v: k for k, v in ROLE_CODES.items()},
        "frames": frames,
        "bev": {"frame": "city", **bev_static},
        "triage_card": card,
    }
    (out_dir / "clip.json").write_text(json.dumps(clip, separators=(",", ":")) + "\n")
    # small preview for inspection: peak frame with boxes next to the BEV
    tp = time_index(ctx, peak_ns)
    cam, _, _ = draw_camera(data, int(peak_ns), 420, primary, related)
    bev = draw_bev(data, tp, cam.height, primary, related, range_m=45.0)
    from PIL import Image

    prev = Image.new("RGB", (cam.width + bev.width, cam.height))
    prev.paste(cam, (0, 0))
    prev.paste(bev, (cam.width, 0))
    return {"clip_id": clip_id, "num_frames": len(frames), "preview": prev}
