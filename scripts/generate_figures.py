#!/usr/bin/env python3
"""Generate the README demo GIFs and the report figures.

Reads the CP3 result files (results/cp3/*.json) and the exported clip bundles
(viewer/clips/) and writes docs/figures/. Uses Pillow only, so it runs with the
base install.

    python scripts/generate_figures.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]

FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# Dark palette shared with the clip explorer.
BG = (11, 15, 20)
PANEL = (18, 24, 33)
GRID = (36, 48, 64)
TEXT = (230, 237, 245)
MUTED = (139, 155, 176)
PRIMARY = (255, 77, 61)
RELATED = (34, 211, 238)
EGO = (125, 211, 252)
OTHER = (150, 163, 180)
PEAK = (245, 185, 66)
DRIVABLE = (23, 34, 49)
DRIVABLE_EDGE = (43, 60, 82)
LANE = (61, 81, 107)

SYSTEM_LABELS = {
    "symbolic_only": "symbolic only",
    "hybrid": "hybrid",
    "hybrid_no_router": "hybrid, no router",
    "hybrid_no_map": "hybrid, no map",
    "symbolic_no_map": "symbolic, no map",
    "vision_only": "vision only",
}
SYSTEM_COLORS = {
    "symbolic_only": (96, 165, 250),
    "hybrid": (245, 185, 66),
    "hybrid_no_router": (251, 146, 60),
    "hybrid_no_map": (167, 139, 250),
    "symbolic_no_map": (52, 211, 153),
    "vision_only": (148, 163, 184),
}
METRICS = ["HOTA-Temporal", "HOTA-Track", "Timestamp BA", "Log BA"]
FAMILY_LABELS = {
    "cut_in": "cut-in",
    "hard_brake": "hard brake",
    "close_vru": "close VRU",
    "unprotected_turn": "unprotected turn",
    "lane_change": "lane change",
    "low_ttc": "low TTC",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REGULAR, size)
    except OSError:
        return ImageFont.load_default()


def text_size(draw: ImageDraw.ImageDraw, s: str, f) -> tuple[int, int]:
    x0, y0, x1, y1 = draw.textbbox((0, 0), s, font=f)
    return x1 - x0, y1 - y0


# --------------------------------------------------------------------------------------
# Clip rendering (camera overlay + BEV), shared by the GIFs.
# --------------------------------------------------------------------------------------


def track_roles(clip: dict) -> dict[int, int]:
    by_id = {t["track_id"]: i for i, t in enumerate(clip["tracks"])}
    roles: dict[int, int] = {}
    p = by_id.get(clip.get("primary_track_id"))
    if p is not None:
        roles[p] = 2
    for rid in clip.get("related_track_ids") or []:
        i = by_id.get(rid)
        if i is not None and i not in roles:
            roles[i] = 1
    return roles


def category(clip: dict, idx: int) -> str:
    try:
        return clip["tracks"][idx]["category"].lower().replace("_", " ")
    except IndexError:
        return "object"


def draw_camera_panel(clip: dict, frame: dict, clip_dir: Path, height: int) -> Image.Image:
    img = Image.open(clip_dir / frame["image"]).convert("RGB")
    scale = height / img.height
    img = img.resize((round(img.width * scale), height), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    boxes = sorted(frame["boxes"], key=lambda b: b[1])
    labels = []
    for track, role, x0, y0, x1, y1 in boxes:
        if role == 0:
            continue  # other tracks stay off in the demo GIFs to keep the primary readable
        color = PRIMARY if role == 2 else RELATED
        rect = [x0 * scale, y0 * scale, x1 * scale, y1 * scale]
        draw.rectangle(rect, outline=color, width=3 if role == 2 else 2)
        name = ("primary: " if role == 2 else "related: ") + category(clip, track)
        labels.append((role, name, rect, color))
    f = font(13, bold=True)
    placed: list[tuple[float, float, float, float]] = []
    for _role, name, rect, color in sorted(labels, key=lambda t: -t[0]):
        tw, th = text_size(draw, name, f)
        w, h = tw + 8, th + 6
        lx = max(0, min(rect[0], img.width - w - 1))
        for cy in (rect[1] - h - 1, rect[3] + 1, rect[1] + 1):
            ly = max(0, min(cy, img.height - h))
            if not any(lx < p[2] and lx + w > p[0] and ly < p[3] and ly + h > p[1] for p in placed):
                break
        placed.append((lx, ly, lx + w, ly + h))
        draw.rectangle([lx, ly, lx + w, ly + h], fill=color)
        draw.text((lx + 4, ly + 2), name, font=f, fill=(11, 15, 20))
    if frame.get("is_peak"):
        tag = "peak frame"
        tw, th = text_size(draw, tag, f)
        draw.rectangle([8, 8, 16 + tw, 14 + th], fill=PEAK)
        draw.text((12, 10), tag, font=f, fill=(26, 20, 5))
    return img


def box_corners(o: list[float]) -> list[tuple[float, float]]:
    _, x, y, yaw, length, width = o
    c, s = math.cos(yaw), math.sin(yaw)
    hl, hw = length / 2, width / 2
    return [
        (x + a * c - b * s, y + a * s + b * c)
        for a, b in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))
    ]


def draw_bev_panel(
    clip: dict, frame: dict, width: int, height: int, show_other: bool = True
) -> Image.Image:
    ss = 2  # supersample for smooth lines
    W, H = width * ss, height * ss
    img = Image.new("RGB", (W, H), (7, 10, 14))
    draw = ImageDraw.Draw(img)
    ego = frame["ego_pose"]
    ahead, behind = 45.0, 25.0
    scale = min(H / (ahead + behind), W / 70.0)
    cx = W / 2
    cy = H * ahead / (ahead + behind)
    cyaw, syaw = math.cos(ego["yaw"]), math.sin(ego["yaw"])

    def to_screen(x: float, y: float) -> tuple[float, float]:
        dx, dy = x - ego["x"], y - ego["y"]
        fwd = dx * cyaw + dy * syaw
        left = -dx * syaw + dy * cyaw
        return cx - left * scale, cy - fwd * scale

    for poly in clip["bev"].get("drivable_polygons", []):
        pts = [to_screen(p[0], p[1]) for p in poly]
        if len(pts) >= 3:
            draw.polygon(pts, fill=DRIVABLE, outline=DRIVABLE_EDGE)
    for line in clip["bev"].get("lane_centerlines", []):
        pts = [to_screen(p[0], p[1]) for p in line]
        if len(pts) >= 2:
            draw.line(pts, fill=LANE, width=ss)

    ex, ey = to_screen(ego["x"], ego["y"])
    ring_font = font(10 * ss)
    for r in (10, 20, 30, 40, 50):
        rr = r * scale
        draw.ellipse([ex - rr, ey - rr, ex + rr, ey + rr], outline=(52, 66, 84), width=ss)
        draw.text((ex + 4 * ss, ey - rr + 3 * ss), f"{r} m", font=ring_font, fill=(120, 140, 165))

    trail = [to_screen(fr["ego_pose"]["x"], fr["ego_pose"]["y"]) for fr in clip["frames"]]
    if len(trail) >= 2:
        draw.line(trail, fill=(70, 120, 150), width=ss + 1)

    roles = track_roles(clip)
    objs = []
    for o in frame["objects"]:
        idx = o[0]
        is_ego = bool(clip["tracks"][idx]["is_ego"]) if idx < len(clip["tracks"]) else False
        objs.append((o, roles.get(idx, 0), is_ego))
    objs.sort(key=lambda t: 3 if t[2] else t[1])
    label_font = font(12 * ss, bold=True)
    for o, role, is_ego in objs:
        if not is_ego and role == 0 and not show_other:
            continue
        pts = [to_screen(px, py) for px, py in box_corners(o)]
        if is_ego:
            color, fill, lw = EGO, (70, 120, 150), 2
        elif role == 2:
            color, fill, lw = PRIMARY, (150, 45, 38), 2
        elif role == 1:
            color, fill, lw = RELATED, (25, 120, 135), 2
        else:
            color, fill, lw = OTHER, (60, 68, 80), 1
        draw.polygon(pts, fill=fill, outline=color)
        draw.line(pts + [pts[0]], fill=color, width=lw * ss)
        mx, my = to_screen(o[1], o[2])
        fx, fy = (pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2
        draw.line([(mx, my), (fx, fy)], fill=color, width=lw * ss)
        if is_ego:
            draw.text((mx + 8 * ss, my + 4 * ss), "ego", font=label_font, fill=EGO)
        elif role:
            draw.text(
                (mx + 8 * ss, my - 16 * ss), category(clip, o[0]), font=label_font, fill=color
            )
    return img.resize((width, height), Image.LANCZOS)


def physics_footer(clip: dict, frame: dict, width: int, height: int) -> Image.Image:
    """Three text rows: headline, severity/source/frame metadata, measured physics."""
    img = Image.new("RGB", (width, height), PANEL)
    draw = ImageDraw.Draw(img)
    card = clip["triage_card"]
    p = card["physics"]
    title_font = font(17, bold=True)
    small = font(13)
    val_font = font(14, bold=True)
    draw.text((14, 6), card["headline"], font=title_font, fill=TEXT)

    t0 = clip["frames"][0]["timestamp_ns"]
    peak = next((i for i, f in enumerate(clip["frames"]) if f.get("is_peak")), 0)
    off = (frame["timestamp_ns"] - t0) / 1e9
    rel = off - (clip["frames"][peak]["timestamp_ns"] - t0) / 1e9
    when = "peak" if abs(rel) < 1e-6 else f"{rel:+.1f} s from peak"
    src = (
        "RefAV query"
        if clip["source"] == "query"
        else "proactive mining, " + FAMILY_LABELS.get(clip["family"], clip["family"])
    )
    tier = f"{card['severity_tier']} severity {card['severity']:.2f}"
    x = 14
    draw.text((x, 32), tier, font=small, fill=PEAK)
    x += text_size(draw, tier, small)[0]
    meta = f"   |   {src}   |   log {clip['log_id'][:8]}   |   frame {frame['index'] + 1}/{len(clip['frames'])}   |   t+{off:.1f} s ({when})"
    draw.text((x, 32), meta, font=small, fill=MUTED)

    cells = [
        ("min TTC", f"{p['min_ttc_s']:.2f} s"),
        ("min clearance", f"{p['min_clearance_m']:.2f} m"),
        ("ego speed", f"{p['ego_speed_mps']:.1f} m/s"),
        ("peak decel", f"{p['peak_decel_mps2']:.2f} m/s^2"),
        ("camera visible", "yes" if card["camera_visible"] else "no"),
    ]
    x = 14
    for k, v in cells:
        label = k + " "
        draw.text((x, 56), label, font=small, fill=MUTED)
        x += text_size(draw, label, small)[0] + 2
        draw.text((x, 55), v, font=val_font, fill=TEXT)
        x += text_size(draw, v, val_font)[0] + 26
    return img


def render_demo_frame(clip: dict, frame: dict, clip_dir: Path) -> Image.Image:
    cam_h = 420
    cam = draw_camera_panel(clip, frame, clip_dir, cam_h)
    bev_w = 560
    bev = draw_bev_panel(clip, frame, bev_w, cam_h)
    gap = 8
    header = 30
    footer = 80
    width = cam.width + gap + bev.width
    out = Image.new("RGB", (width, header + cam_h + gap + footer), BG)
    draw = ImageDraw.Draw(out)
    hf = font(14, bold=True)
    draw.text((10, 7), "Front camera + 3D boxes", font=hf, fill=TEXT)
    draw.text((cam.width + gap + 10, 7), "Bird's-eye view, ego-centered", font=hf, fill=TEXT)
    out.paste(cam, (0, header))
    out.paste(bev, (cam.width + gap, header))
    out.paste(physics_footer(clip, frame, width, footer), (0, header + cam_h + gap))
    return out


def write_gif(clip_dir: Path, out_path: Path, fps: float = 2.5, colors: int = 128) -> None:
    clip = json.loads((clip_dir / "clip.json").read_text())
    frames = [render_demo_frame(clip, f, clip_dir) for f in clip["frames"]]
    # Hold the peak frame a little longer so the key moment is easy to see.
    durations = []
    seq = []
    base = int(1000 / fps)
    for f, img in zip(clip["frames"], frames, strict=True):
        seq.append(img)
        durations.append(base * 3 if f.get("is_peak") else base)
    # Shared palette across frames limits flicker and file size.
    strip = Image.new("RGB", (frames[0].width, frames[0].height * len(frames)))
    for i, img in enumerate(frames):
        strip.paste(img, (0, i * frames[0].height))
    palette = strip.quantize(
        colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    q = [img.quantize(palette=palette, dither=Image.Dither.NONE) for img in seq]
    q[0].save(
        out_path, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True
    )


# --------------------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------------------


def benchmark_figure(bench: dict, out: Path) -> None:
    W, H = 1400, 760
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    title = font(26, bold=True)
    sub = font(16)
    lab = font(15)
    small = font(13)
    val = font(13, bold=True)
    d.text(
        (40, 26),
        "RefAV validation benchmark: 150 logs, 1,500 (log, prompt) pairs, 403 prompts",
        font=title,
        fill=TEXT,
    )
    d.text(
        (40, 64),
        "Official RefAV metrics on a 0-100 scale, ground-truth 3D tracks for every system. Higher is better.",
        font=sub,
        fill=MUTED,
    )

    systems = list(SYSTEM_LABELS)
    left, right, top, bottom = 90, W - 40, 150, H - 130
    ymax = 80
    for tick in range(0, ymax + 1, 10):
        y = bottom - (bottom - top) * tick / ymax
        d.line([(left, y), (right, y)], fill=GRID, width=1)
        s = str(tick)
        tw, th = text_size(d, s, small)
        d.text((left - 10 - tw, y - th / 2 - 2), s, font=small, fill=MUTED)
    d.line([(left, top), (left, bottom)], fill=GRID, width=1)
    d.line([(left, bottom), (right, bottom)], fill=GRID, width=1)

    group_w = (right - left) / len(METRICS)
    n = len(systems)
    bar_w = group_w * 0.78 / n
    for gi, metric in enumerate(METRICS):
        gx = left + gi * group_w
        for si, sysname in enumerate(systems):
            v = bench["metrics"][sysname][metric]
            x0 = gx + group_w * 0.11 + si * bar_w
            x1 = x0 + bar_w * 0.86
            y = bottom - (bottom - top) * v / ymax
            d.rectangle([x0, y, x1, bottom], fill=SYSTEM_COLORS[sysname])
            s = f"{v:.2f}"
            tw, th = text_size(d, s, val)
            # Rotate value labels vertically above each bar to avoid collisions.
            lab_img = Image.new("RGBA", (tw + 4, th + 6), (0, 0, 0, 0))
            ImageDraw.Draw(lab_img).text((2, 0), s, font=val, fill=TEXT)
            lab_img = lab_img.rotate(90, expand=True)
            img.paste(
                lab_img,
                (int((x0 + x1) / 2 - lab_img.width / 2), int(y - lab_img.height - 4)),
                lab_img,
            )
        s = metric
        tw, _ = text_size(d, s, lab)
        d.text((gx + group_w / 2 - tw / 2, bottom + 12), s, font=lab, fill=TEXT)
        if gi:
            d.line([(gx, top), (gx, bottom)], fill=(24, 32, 43), width=1)

    # Legend
    lx = left
    ly = H - 70
    for sysname in systems:
        d.rectangle([lx, ly, lx + 18, ly + 14], fill=SYSTEM_COLORS[sysname])
        s = SYSTEM_LABELS[sysname]
        d.text((lx + 24, ly - 2), s, font=lab, fill=TEXT)
        tw, _ = text_size(d, s, lab)
        lx += 24 + tw + 34
    img.save(out)


def forest_figure(bench: dict, out: Path) -> None:
    W, H = 1400, 900
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    pb = bench["paired_bootstrap"]
    d.text(
        (40, 26),
        "Paired differences on RefAV validation with log-clustered bootstrap 95% intervals",
        font=font(26, bold=True),
        fill=TEXT,
    )
    d.text(
        (40, 64),
        f"{pb['resamples']:,} resamples, unit = log, percentile interval. Positive values favour the hybrid system.",
        font=font(16),
        fill=MUTED,
    )

    comps = [
        ("hybrid_minus_vision_only", "hybrid - vision only"),
        ("hybrid_minus_hybrid_no_router", "hybrid - hybrid, no router"),
        ("hybrid_minus_hybrid_no_map", "hybrid - hybrid, no map"),
        ("hybrid_minus_symbolic_only", "hybrid - symbolic only"),
    ]
    comparisons = pb["comparisons"]
    label_font = font(15)
    head_font = font(17, bold=True)
    small = font(13)
    val_font = font(13)

    # Two panels: the large vision-only gap gets its own scale.
    panels = [
        (comps[:1], 60, 640, "Compared with vision only"),
        (comps[1:], 760, 1330, "Ablations and symbolic baseline"),
    ]
    top0 = 150
    row_h = 44
    for group, px0, px1, ptitle in panels:
        rows = [(c, m) for c, _ in group for m in METRICS]
        vals = []
        for c, m in rows:
            e = comparisons[c][m]
            vals += [e["ci_low"], e["ci_high"], 0.0]
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.12
        lo, hi = lo - pad, hi + pad
        plot_l = px0 + 250
        plot_r = px1 - 10
        d.text((px0, top0 - 36), ptitle, font=head_font, fill=TEXT)

        def sx(v: float, lo=lo, hi=hi, plot_l=plot_l, plot_r=plot_r) -> float:
            return plot_l + (plot_r - plot_l) * (v - lo) / (hi - lo)

        y_top = top0
        block = len(METRICS) * row_h
        y_bot = top0 + len(group) * (block + 34) - 34
        # zero line
        zx = sx(0.0)
        d.line([(zx, y_top - 8), (zx, y_bot + 6)], fill=(200, 210, 222), width=2)
        # x ticks
        step = nice_step(hi - lo)
        t = math.ceil(lo / step) * step
        while t <= hi:
            x = sx(t)
            d.line([(x, y_bot + 6), (x, y_bot + 12)], fill=MUTED, width=1)
            s = f"{t:+.0f}" if abs(t) >= 1 or t == 0 else f"{t:+.1f}"
            if abs(t) < 1e-9:
                s = "0"
            tw, _ = text_size(d, s, small)
            d.text((x - tw / 2, y_bot + 14), s, font=small, fill=MUTED)
            t += step
        d.line([(plot_l, y_bot + 6), (plot_r, y_bot + 6)], fill=GRID, width=1)

        y = top0
        for c, cname in group:
            d.text((px0, y - 2), cname, font=head_font, fill=PEAK if "vision" in c else TEXT)
            y += 26
            for m in METRICS:
                e = comparisons[c][m]
                yc = y + 12
                d.text((px0 + 16, yc - 9), m, font=label_font, fill=TEXT)
                x_lo, x_hi, x_d = sx(e["ci_low"]), sx(e["ci_high"]), sx(e["difference"])
                sig_pos = e["ci_low"] > 0
                sig_neg = e["ci_high"] < 0
                color = (
                    (52, 211, 153) if sig_pos else ((255, 107, 97) if sig_neg else (148, 163, 184))
                )
                d.line([(x_lo, yc), (x_hi, yc)], fill=color, width=3)
                d.line([(x_lo, yc - 7), (x_lo, yc + 7)], fill=color, width=2)
                d.line([(x_hi, yc - 7), (x_hi, yc + 7)], fill=color, width=2)
                d.ellipse([x_d - 6, yc - 6, x_d + 6, yc + 6], fill=color, outline=BG)
                s = f"{e['difference']:+.2f} [{e['ci_low']:+.2f}, {e['ci_high']:+.2f}]"
                d.text((px0 + 16, yc + 12), s, font=val_font, fill=MUTED)
                y += row_h
            y += 8
    # legend
    ly = H - 48
    lx = 60
    for color, s in (
        ((52, 211, 153), "interval above zero"),
        ((255, 107, 97), "interval below zero"),
        ((148, 163, 184), "interval crosses zero"),
    ):
        d.line([(lx, ly + 7), (lx + 26, ly + 7)], fill=color, width=3)
        d.ellipse([lx + 8, ly + 1, lx + 20, ly + 13], fill=color)
        d.text((lx + 34, ly - 1), s, font=label_font, fill=TEXT)
        tw, _ = text_size(d, s, label_font)
        lx += 34 + tw + 40
    img.save(out)


def nice_step(span: float) -> float:
    raw = span / 5
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def latency_mining_figure(lat: dict, audit: dict, out: Path) -> None:
    W, H = 1500, 760
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text(
        (40, 24),
        "Single-process CPU query latency and proactive long-tail mining",
        font=font(26, bold=True),
        fill=TEXT,
    )
    title_font = font(18, bold=True)
    lab = font(14)
    small = font(12)
    val = font(12, bold=True)

    # ---- panel (a): latency, log scale ----
    d.text(
        (40, 76),
        "(a) Query latency per (log, prompt) pair, 1,500 pairs",
        font=title_font,
        fill=TEXT,
    )
    left, right, top, bottom = 110, 720, 130, 560
    ymin_dec, ymax_dec = 0, 4  # 1 ms .. 10,000 ms

    def sy(v: float) -> float:
        lv = math.log10(max(v, 1e-3))
        return bottom - (bottom - top) * (lv - ymin_dec) / (ymax_dec - ymin_dec)

    for dec in range(ymin_dec, ymax_dec + 1):
        y = sy(10**dec)
        d.line([(left, y), (right, y)], fill=GRID, width=1)
        s = f"{10**dec:,}"
        tw, th = text_size(d, s, small)
        d.text((left - 8 - tw, y - th / 2 - 2), s, font=small, fill=MUTED)
    d.text((left, top - 22), "milliseconds, log scale", font=small, fill=MUTED)
    ty = sy(1000)
    for x in range(left, right, 12):
        d.line([(x, ty), (x + 6, ty)], fill=PEAK, width=2)

    series = [
        (
            "symbolic only",
            lat["systems"]["symbolic_only"]["end_to_end_with_live_text_ms"],
            (96, 165, 250),
        ),
        (
            "vision only,\ncached text",
            lat["systems"]["vision_only"]["cached_text_ms"],
            (148, 163, 184),
        ),
        (
            "vision only,\nlive text",
            lat["systems"]["vision_only"]["end_to_end_with_live_text_ms"],
            (100, 116, 139),
        ),
        ("hybrid,\ncached text", lat["systems"]["hybrid"]["cached_text_ms"], (245, 185, 66)),
        (
            "hybrid,\nlive text",
            lat["systems"]["hybrid"]["end_to_end_with_live_text_ms"],
            (217, 119, 6),
        ),
    ]
    stats = [("p50", (255, 255, 255)), ("p95", (210, 220, 232)), ("p99", (160, 172, 188))]
    gw = (right - left) / len(series)
    gap_x = left + 3 * gw
    s = "1,000 ms p95 target"
    tw, _ = text_size(d, s, small)
    d.rectangle([gap_x - tw / 2 - 4, ty - 34, gap_x + tw / 2 + 4, ty - 18], fill=BG)
    d.text((gap_x - tw / 2, ty - 34), s, font=small, fill=PEAK)
    bw = gw * 0.22
    for i, (name, st, color) in enumerate(series):
        gx = left + i * gw
        for j, (k, _) in enumerate(stats):
            v = st[k]
            x0 = gx + gw * 0.14 + j * bw
            x1 = x0 + bw * 0.88
            y = sy(v)
            shade = tuple(int(c * (1 - 0.18 * j)) for c in color)
            d.rectangle([x0, y, x1, bottom], fill=shade)
            s = f"{v:,.1f}" if v < 100 else f"{v:,.0f}"
            tw, th = text_size(d, s, val)
            li = Image.new("RGBA", (tw + 4, th + 6), (0, 0, 0, 0))
            ImageDraw.Draw(li).text((2, 0), s, font=val, fill=TEXT)
            li = li.rotate(90, expand=True)
            img.paste(li, (int((x0 + x1) / 2 - li.width / 2), int(y - li.height - 3)), li)
        lines = name.split(",\n")
        for li_, s in enumerate(lines):
            tw, _ = text_size(d, s, lab)
            d.text((gx + gw / 2 - tw / 2, bottom + 10 + li_ * 18), s, font=lab, fill=TEXT)
    # shade legend
    lx = left
    for j, (k, _) in enumerate(stats):
        shade = tuple(int(c * (1 - 0.18 * j)) for c in (200, 200, 200))
        d.rectangle([lx, bottom + 54, lx + 16, bottom + 66], fill=shade)
        d.text((lx + 22, bottom + 51), k, font=small, fill=TEXT)
        lx += 70
    d.text(
        (lx + 10, bottom + 51),
        "lighter bars = lower percentile; symbolic only never encodes prompt text",
        font=small,
        fill=MUTED,
    )

    # ---- panel (b): mining counts ----
    bx0 = 800
    d.text(
        (bx0, 76),
        f"(b) Proactive mining over {audit['num_logs']} validation logs: {audit['total_clips']} clips",
        font=title_font,
        fill=TEXT,
    )
    fams = list(audit["families"])
    left2, right2 = bx0 + 60, W - 50
    maxc = max(audit["families"][f]["clips"] for f in fams)
    top_lim = math.ceil(maxc / 50) * 50
    for tick in range(0, top_lim + 1, 50):
        y = bottom - (bottom - top) * tick / top_lim
        d.line([(left2, y), (right2, y)], fill=GRID, width=1)
        s = str(tick)
        tw, th = text_size(d, s, small)
        d.text((left2 - 8 - tw, y - th / 2 - 2), s, font=small, fill=MUTED)
    gw2 = (right2 - left2) / len(fams)
    vis_c, out_c = (56, 189, 248), (71, 85, 105)
    for i, f in enumerate(fams):
        e = audit["families"][f]
        vis = e["camera_visible"]
        tot = e["clips"]
        x0 = left2 + i * gw2 + gw2 * 0.22
        x1 = left2 + (i + 1) * gw2 - gw2 * 0.22
        yv = bottom - (bottom - top) * vis / top_lim
        yt = bottom - (bottom - top) * tot / top_lim
        if vis:
            d.rectangle([x0, yv, x1, bottom], fill=vis_c)
        if tot - vis:
            d.rectangle([x0, yt, x1, yv], fill=out_c)
        s = str(tot)
        tw, _ = text_size(d, s, val)
        d.text(((x0 + x1) / 2 - tw / 2, yt - 18), s, font=val, fill=TEXT)
        s = FAMILY_LABELS.get(f, f)
        tw, _ = text_size(d, s, lab)
        d.text(((x0 + x1) / 2 - tw / 2, bottom + 10), s, font=lab, fill=TEXT)
        s = f"{e['camera_visible_rate'] * 100:.0f}% visible"
        tw, _ = text_size(d, s, small)
        d.text(((x0 + x1) / 2 - tw / 2, bottom + 30), s, font=small, fill=MUTED)
    lx = left2
    for color, s in (
        (vis_c, "primary visible in front-center camera at peak"),
        (out_c, "outside front-center field of view"),
    ):
        d.rectangle([lx, bottom + 56, lx + 16, bottom + 68], fill=color)
        d.text((lx + 22, bottom + 53), s, font=small, fill=TEXT)
        tw, _ = text_size(d, s, small)
        lx += 22 + tw + 30
    img.save(out)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "cp3")
    ap.add_argument("--clips", type=Path, default=ROOT / "viewer" / "clips")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    bench = json.loads((args.results / "benchmark_val_1500.json").read_text())
    lat = json.loads((args.results / "latency_val_1500.json").read_text())
    audit = json.loads((args.results / "proactive_audit.json").read_text())

    write_gif(args.clips / "cut_in_4e3fedbb", args.out / "demo_cut_in.gif")
    write_gif(
        args.clips / "refav_0b86f508_bicycle_facing_traffic", args.out / "demo_refav_bicycle.gif"
    )
    benchmark_figure(bench, args.out / "benchmark_comparison.png")
    forest_figure(bench, args.out / "ablation_bootstrap_ci.png")
    latency_mining_figure(lat, audit, args.out / "latency_and_mining.png")
    for p in sorted(args.out.iterdir()):
        print(
            f"{p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}  {p.stat().st_size / 1e6:.2f} MB"
        )


if __name__ == "__main__":
    main()
