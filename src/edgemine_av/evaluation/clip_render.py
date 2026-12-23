"""Rendering helpers for audit strips and exported clips.

Draws projected 3D boxes on front-center camera frames and ego-centric bird's-eye views
(drivable area, lane centerlines, oriented boxes). Uses Pillow only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from edgemine_av.data.av2_loader import (
    EgoPoseIndex,
    list_camera_frames,
    load_camera_calibration,
    load_vector_map,
)
from edgemine_av.scene.context import VEHICLE_CATEGORIES, VRU_CATEGORIES, SceneContext
from edgemine_av.vision.projection import OUT_OF_FOV, project_tracks_to_camera

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
PRIMARY = (255, 64, 64)
RELATED = (255, 196, 0)
EGO = (40, 220, 255)
OTHER = (170, 170, 170)


def font(size: int):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except OSError:
        return ImageFont.load_default()


def time_index(ctx: SceneContext, timestamp_ns: int) -> int:
    return int(np.argmin(np.abs(ctx.timestamps_ns - int(timestamp_ns))))


class LogRenderData:
    """Per-log resources reused across frames: scene, calibration, poses, map, camera list."""

    def __init__(self, log_dir: str | Path):
        self.log_dir = Path(log_dir)
        self.ctx = SceneContext.from_log_dir(self.log_dir)
        self.calib = load_camera_calibration(self.log_dir)
        self.poses = EgoPoseIndex.from_log_dir(self.log_dir)
        self.vmap = load_vector_map(self.log_dir)
        self.frames = list_camera_frames(self.log_dir)

    def camera_frame(self, timestamp_ns: int) -> tuple[int, Path] | None:
        if not self.frames:
            return None
        ts = np.array([t for t, _ in self.frames], dtype=np.int64)
        k = int(np.argmin(np.abs(ts - int(timestamp_ns))))
        return int(ts[k]), self.frames[k][1]


def project_boxes(data: LogRenderData, t: int, cam_ts: int):
    """Projected boxes (N, 4) and visibility states at time index t for the camera time."""
    proj = project_tracks_to_camera(
        data.ctx, t, data.poses.nearest(cam_ts), data.calib, max_range_m=None
    )
    return proj.bbox, proj.state


def draw_camera(
    data: LogRenderData,
    timestamp_ns: int,
    width: int,
    primary: list[int] | None = None,
    related: list[int] | None = None,
    draw_all: bool = True,
) -> tuple[Image.Image, dict[int, list[float]], int | None]:
    """Front-center frame resized to width with boxes; returns image, boxes, camera timestamp."""
    ctx = data.ctx
    hit = data.camera_frame(timestamp_ns)
    t = time_index(ctx, timestamp_ns)
    if hit is None:
        img = Image.new("RGB", (width, int(width * 2048 / 1550)), (30, 30, 30))
        return img, {}, None
    cam_ts, path = hit
    img = Image.open(path).convert("RGB")
    scale = width / img.width
    img = img.resize((width, int(round(img.height * scale))), Image.BILINEAR)
    boxes, state = project_boxes(data, t, cam_ts)
    primary = primary or []
    related = related or []
    draw = ImageDraw.Draw(img)
    out: dict[int, list[float]] = {}
    order = list(range(1, ctx.n_tracks))
    for i in order:
        if not ctx.present[i, t] or state[i] == OUT_OF_FOV:
            continue
        x0, y0, x1, y1 = (float(v) * scale for v in boxes[i])
        x0c, y0c = max(x0, 0.0), max(y0, 0.0)
        x1c, y1c = min(x1, float(img.width)), min(y1, float(img.height))
        if x1c <= x0c or y1c <= y0c:
            continue
        out[i] = [round(x0c, 1), round(y0c, 1), round(x1c, 1), round(y1c, 1)]
        if i in primary:
            color, w = PRIMARY, 4
        elif i in related:
            color, w = RELATED, 3
        elif draw_all:
            color, w = OTHER, 1
        else:
            continue
        draw.rectangle([x0c, y0c, x1c, y1c], outline=color, width=w)
    return img, out, cam_ts


def _to_ego(points_xy: np.ndarray, ego_inv) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float64)
    p3 = np.concatenate([pts[:, :2], np.zeros((len(pts), 1))], axis=1)
    return ego_inv.transform_from(p3)[:, :2]


def draw_bev(
    data: LogRenderData,
    t: int,
    size: int,
    primary: list[int] | None = None,
    related: list[int] | None = None,
    range_m: float = 50.0,
) -> Image.Image:
    """Ego-centric BEV: forward is up, left is left."""
    ctx = data.ctx
    img = Image.new("RGB", (size, size), (24, 26, 30))
    draw = ImageDraw.Draw(img)
    ego_inv = data.poses.exact(int(ctx.timestamps_ns[t])).inverse()
    scale = size / (2 * range_m)

    def px(xy_ego):
        xy = np.asarray(xy_ego)
        return np.stack([size / 2 - xy[:, 1] * scale, size / 2 - xy[:, 0] * scale], axis=1)

    ego_xy = np.array([[ctx.x[0, t], ctx.y[0, t]]])
    for poly in data.vmap.drivable_areas.values():
        pts = np.asarray(poly.exterior.coords)
        if np.linalg.norm(pts[:, :2] - ego_xy, axis=1).min() > range_m * 1.6:
            continue
        q = px(_to_ego(pts, ego_inv))
        draw.polygon([tuple(v) for v in q], fill=(52, 56, 64))
    for lane in data.vmap.lane_segments.values():
        left = lane.left_boundary[:, :2]
        right = lane.right_boundary[:, :2]
        if np.linalg.norm(left - ego_xy, axis=1).min() > range_m * 1.5:
            continue
        n = min(len(left), len(right))
        if len(left) != len(right):
            li = np.linspace(0, len(left) - 1, 11).round().astype(int)
            ri = np.linspace(0, len(right) - 1, 11).round().astype(int)
            center = 0.5 * (left[li] + right[ri])
        else:
            center = 0.5 * (left[:n] + right[:n])
        q = px(_to_ego(center, ego_inv))
        draw.line([tuple(v) for v in q], fill=(90, 96, 108), width=1)

    primary = primary or []
    related = related or []
    for i in range(ctx.n_tracks):
        if not ctx.present[i, t]:
            continue
        c = ctx.corners[i, t]
        if np.linalg.norm([ctx.x[i, t] - ctx.x[0, t], ctx.y[i, t] - ctx.y[0, t]]) > range_m * 1.4:
            continue
        q = px(_to_ego(c, ego_inv))
        if i == 0:
            color = EGO
        elif i in primary:
            color = PRIMARY
        elif i in related:
            color = RELATED
        elif ctx.category[i] in VRU_CATEGORIES:
            color = (120, 230, 120)
        elif ctx.category[i] in VEHICLE_CATEGORIES:
            color = (200, 200, 210)
        else:
            color = (140, 140, 150)
        pts = [tuple(v) for v in q]
        draw.polygon(pts, outline=color, width=3 if (i in primary or i == 0) else 1)
        if i in primary:
            draw.polygon(pts, fill=(120, 30, 30))
            draw.polygon(pts, outline=color, width=3)
    # ego heading arrow
    draw.line([(size / 2, size / 2), (size / 2, size / 2 - 6 * scale)], fill=EGO, width=2)
    draw.text((6, 4), f"BEV +/-{int(range_m)} m", fill=(220, 220, 220), font=font(13))
    return img


def track_indices(ctx: SceneContext, ids: list[str]) -> list[int]:
    return [ctx.track_ids.index(t) for t in ids if t in ctx.track_ids]


def render_audit_strip(
    data: LogRenderData, inc: dict, label: str, cam_width: int = 420
) -> Image.Image:
    """Front-camera peak frame with boxes beside a BEV inset, with a caption."""
    ctx = data.ctx
    primary = track_indices(ctx, [inc["primary_track_id"]])
    related = track_indices(ctx, list(inc.get("related_track_ids") or []))
    cam, _, _ = draw_camera(data, inc["peak_ns"], cam_width, primary, related)
    t = time_index(ctx, inc["peak_ns"])
    bev = draw_bev(data, t, cam.height, primary, related, range_m=45.0)
    cap_h = 62
    out = Image.new("RGB", (cam.width + bev.width, cam.height + cap_h), (12, 12, 12))
    out.paste(cam, (0, cap_h))
    out.paste(bev, (cam.width, cap_h))
    d = ImageDraw.Draw(out)
    phys = (
        f"sev {inc['severity']:.2f}  TTC {_fmt(inc.get('min_ttc_s'))}s  "
        f"clr {_fmt(inc.get('min_clearance_m'))}m  ego {_fmt(inc.get('ego_speed_mps'))}m/s  "
        f"decel {_fmt(inc.get('peak_decel_mps2'))}m/s2"
    )
    d.text((6, 4), label, fill=(255, 255, 255), font=font(16))
    d.text((6, 24), phys, fill=(230, 230, 160), font=font(14))
    d.text(
        (6, 42),
        f"{inc['log_id'][:8]}  {inc.get('headline', '')}",
        fill=(190, 190, 190),
        font=font(13),
    )
    return out


def _fmt(v) -> str:
    return "-" if v is None else f"{float(v):.1f}"


def render_audit_strips(manifest: list[dict], out_dir: Path, log_root: Path) -> None:
    """Render one strip per sampled clip and contact sheets of six strips per family."""
    out_dir = Path(out_dir)
    cache: dict[str, LogRenderData] = {}
    by_family: dict[str, list[tuple[str, Image.Image]]] = {}
    for m in manifest:
        lid = m["log_id"]
        if lid not in cache:
            cache.clear()
            cache[lid] = LogRenderData(Path(log_root) / lid)
        label = f"{m['family']} #{m['sample_index']:02d}"
        strip = render_audit_strip(cache[lid], m, label)
        fam_dir = out_dir / m["family"]
        fam_dir.mkdir(parents=True, exist_ok=True)
        strip.save(fam_dir / f"{m['sample_index']:02d}.jpg", quality=85)
        by_family.setdefault(m["family"], []).append((label, strip))
    sheets = out_dir / "contact_sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    for fam, strips in by_family.items():
        for s in range(0, len(strips), 6):
            chunk = [im for _, im in strips[s : s + 6]]
            w = max(im.width for im in chunk)
            cols = 2
            rows = (len(chunk) + cols - 1) // cols
            h = max(im.height for im in chunk)
            sheet = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
            for k, im in enumerate(chunk):
                sheet.paste(im, ((k % cols) * w, (k // cols) * h))
            sheet.save(sheets / f"{fam}_{s // 6}.jpg", quality=85)
