"""Structured plain-English incident triage cards for mined and query-retrieved clips.

A card pins a clip to its timestamp window, gives a severity score and tier, lists the measured
physics (minimum TTC, minimum clearance, ego speed, peak deceleration, relative speed), records
whether the primary object is visible in the front-center camera together with the projected
box, and describes in plain English what happened and why the clip is a long-tail case.

Summaries are generated from templates filled with measured values. No language model is used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from edgemine_av.data.av2_loader import (
    EgoPoseIndex,
    list_camera_frames,
    load_camera_calibration,
    nearest_camera_frame,
)
from edgemine_av.mining.risk_miners import (
    MinedIncident,
    _clearance_series,
    _closing_ttc,
    _median_dt,
)
from edgemine_av.scene.context import EGO_TRACK_ID, SceneContext
from edgemine_av.vision.index import UNKNOWN, VisualIndex
from edgemine_av.vision.projection import CROP_VISIBLE, IN_FOV, project_tracks_to_camera

SEVERITY_TIERS = ((0.8, "CRITICAL"), (0.6, "HIGH"), (0.35, "MEDIUM"), (0.0, "LOW"))

FAMILY_LABELS = {
    "cut_in": "Cut-in",
    "hard_brake": "Hard braking",
    "close_vru": "Close vulnerable road user",
    "unprotected_turn": "Unprotected turn",
    "lane_change": "Lane change",
    "low_ttc": "Low time-to-collision",
}

CATEGORY_NAMES = {
    "REGULAR_VEHICLE": "car",
    "PEDESTRIAN": "pedestrian",
    "BICYCLIST": "bicyclist",
    "BICYCLE": "bicycle",
    "MOTORCYCLE": "motorcycle",
    "MOTORCYCLIST": "motorcyclist",
    "BUS": "bus",
    "BOX_TRUCK": "box truck",
    "TRUCK": "truck",
    "TRUCK_CAB": "truck cab",
    "LARGE_VEHICLE": "large vehicle",
    "SCHOOL_BUS": "school bus",
    "EGO_VEHICLE": "ego vehicle",
}


def severity_tier(severity: float) -> str:
    s = float(min(1.0, max(0.0, severity)))
    for threshold, tier in SEVERITY_TIERS:
        if s >= threshold:
            return tier
    return "LOW"


def category_name(category: str) -> str:
    return CATEGORY_NAMES.get(str(category), str(category).lower().replace("_", " "))


def _fmt(value: float | None, unit: str, nd: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return "not available"
    return f"{value:.{nd}f} {unit}"


@dataclass
class IncidentTriageCard:
    clip_id: str
    log_id: str
    source: str  # "proactive" | "query"
    event_type: str
    start_ns: int
    end_ns: int
    peak_ns: int
    duration_s: float
    severity: float
    severity_tier: str
    physics: dict
    camera_visible: bool
    peak_camera_frame: str | None
    peak_bbox_xyxy: list[float] | None
    headline: str
    plain_english_summary: str
    triage_tags: list[str] = field(default_factory=list)
    primary_track_id: str | None = None
    prompt: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ camera lookup
@dataclass
class CameraLookup:
    """Front-center camera access for one log, from the visual index or the log directory."""

    log_dir: Path | None = None
    index: VisualIndex | None = None
    log_id: str = ""
    _calib: object = None
    _poses: EgoPoseIndex | None = None
    _frames: list | None = None

    def frame_for(self, timestamp_ns: int) -> tuple[int, str] | None:
        if self.index is not None:
            rows = self.index.frame_rows(self.log_id)
            if len(rows):
                ts = self.index.frame_ts[rows]
                k = int(np.argmin(np.abs(ts - int(timestamp_ns))))
                # map the evaluation timestamp to its camera frame only if it is close
                if abs(int(ts[k]) - int(timestamp_ns)) <= 300_000_000:
                    return int(self.index.frame_cam_ts[rows[k]]), str(
                        self.index.frame_file[rows[k]]
                    )
        if self.log_dir is not None:
            if self._frames is None:
                self._frames = list_camera_frames(self.log_dir)
            hit = nearest_camera_frame(self._frames, timestamp_ns)
            if hit is not None:
                return int(hit[0]), Path(hit[1]).name
        return None

    def _clip(self, box) -> list[float]:
        """Clip a projected box to the image so cards never report pixels outside the frame."""
        w, h = 1550.0, 2048.0
        if self.log_dir is not None and (self.log_dir / "calibration").is_dir():
            if self._calib is None:
                self._calib = load_camera_calibration(self.log_dir)
                self._poses = EgoPoseIndex.from_log_dir(self.log_dir)
            w, h = float(self._calib.width), float(self._calib.height)
        x0, y0, x1, y1 = (float(v) for v in box)
        return [
            round(min(max(x0, 0.0), w), 1),
            round(min(max(y0, 0.0), h), 1),
            round(min(max(x1, 0.0), w), 1),
            round(min(max(y1, 0.0), h), 1),
        ]

    def project(self, ctx: SceneContext, track_index: int, t: int, cam_ts: int):
        """Visibility state and box of one track at time index t, projected at the camera time."""
        if self.log_dir is None or not (self.log_dir / "calibration").is_dir():
            return None
        if self._calib is None:
            self._calib = load_camera_calibration(self.log_dir)
            self._poses = EgoPoseIndex.from_log_dir(self.log_dir)
        proj = project_tracks_to_camera(
            ctx, t, self._poses.nearest(cam_ts), self._calib, max_range_m=None
        )
        return int(proj.state[track_index]), proj.bbox[track_index]


def _time_index(ctx: SceneContext, timestamp_ns: int) -> int:
    return int(np.argmin(np.abs(ctx.timestamps_ns - int(timestamp_ns))))


def _camera_fields(
    ctx: SceneContext,
    track_id: str,
    peak_ns: int,
    camera: CameraLookup | None,
) -> tuple[bool, str | None, list[float] | None]:
    if camera is None or track_id not in ctx.track_ids:
        return False, None, None
    frame = camera.frame_for(peak_ns)
    frame_name = frame[1] if frame is not None else None
    i = ctx.track_index(track_id)
    if i == 0:
        # ego-only events: the scene ahead is what the front camera sees
        return frame is not None, frame_name, None
    t = _time_index(ctx, peak_ns)
    if camera.index is not None:
        ev = ctx.eval_indices
        ev_ts = ctx.timestamps_ns[ev]
        near_ts = int(ev_ts[int(np.argmin(np.abs(ev_ts - int(peak_ns))))])
        state = camera.index.visibility(ctx.log_id, track_id, near_ts)
        if state != UNKNOWN:
            box = camera.index.visibility_bbox(ctx.log_id, track_id, near_ts)
            visible = state in (CROP_VISIBLE, IN_FOV)
            return (
                visible,
                frame_name,
                (camera._clip(box) if (visible and box is not None) else None),
            )
    if frame is not None:
        res = camera.project(ctx, i, t, frame[0])
        if res is not None:
            state, box = res
            visible = state in (CROP_VISIBLE, IN_FOV)
            return visible, frame_name, (camera._clip(box) if visible else None)
    return False, frame_name, None


# ------------------------------------------------------------------ physics
def _query_physics(ctx: SceneContext, i: int, a: int, b: int) -> dict:
    sl = slice(a, b + 1)
    if i == 0:
        clearance = ttc = None
    else:
        clearance = _clearance_series(ctx, i)
        ttc = _closing_ttc(clearance, _median_dt(ctx))
    rel = (
        np.hypot(ctx.vx[i, sl] - ctx.vx[0, sl], ctx.vy[i, sl] - ctx.vy[0, sl])
        if i != 0
        else np.zeros(1)
    )

    def finite_min(v):
        if v is None:
            return None
        vals = v[sl]
        return round(float(np.min(vals[np.isfinite(vals)])), 3) if np.isfinite(vals).any() else None

    decel = -min(
        0.0, float(np.min(ctx.accel[0, sl])), float(np.min(ctx.accel[i, sl])) if i else 0.0
    )
    return {
        "min_ttc_s": finite_min(ttc),
        "min_clearance_m": finite_min(clearance),
        "ego_speed_mps": round(float(np.max(ctx.speed[0, sl])), 3),
        "peak_decel_mps2": round(decel, 3),
        "rel_speed_mps": round(float(np.max(rel)), 3) if i != 0 else 0.0,
    }


def _position_phrase(ctx: SceneContext, i: int, t: int) -> str:
    if i == 0:
        return ""
    fwd, lat = float(ctx.ego_x[i, t]), float(ctx.ego_y[i, t])
    lon = "ahead of" if fwd >= 0 else "behind"
    side = "in the ego lane" if abs(lat) < 1.5 else "to the left" if lat > 0 else "to the right"
    return f"{abs(fwd):.1f} m {lon} the ego vehicle and {side}"


# ------------------------------------------------------------------ summaries
def _physics_sentence(ph: dict) -> str:
    parts = []
    if ph.get("min_ttc_s") is not None:
        parts.append(f"minimum time-to-collision {_fmt(ph['min_ttc_s'], 's')}")
    if ph.get("min_clearance_m") is not None:
        parts.append(f"minimum clearance {_fmt(ph['min_clearance_m'], 'm')}")
    parts.append(f"ego speed up to {_fmt(ph.get('ego_speed_mps'), 'm/s')}")
    if ph.get("peak_decel_mps2"):
        parts.append(f"peak deceleration {_fmt(ph['peak_decel_mps2'], 'm/s^2')}")
    if ph.get("rel_speed_mps"):
        parts.append(f"relative speed up to {_fmt(ph['rel_speed_mps'], 'm/s')}")
    return "Measured " + ", ".join(parts) + "."


def _proactive_text(
    family: str, who: str, primary_is_ego: bool, pos: str, ph: dict, duration: float
) -> tuple[str, str, list[str]]:
    where = f" ({pos})" if pos else ""
    if family == "cut_in":
        head = f"Cut-in by a {who}"
        what = (
            f"A {who} moved laterally into the ego vehicle's lane ahead of it{where}. "
            "Cut-ins leave little time to react and are rare enough that planners often see few of them."
        )
        tags = ["cut-in", "lane-intrusion"]
    elif family == "hard_brake":
        subject = "The ego vehicle" if primary_is_ego else f"A {who} ahead of the ego vehicle"
        head = "Hard braking by the ego vehicle" if primary_is_ego else f"Hard braking by a {who}"
        what = (
            f"{subject} decelerated sharply{where}. "
            "Hard braking signals an unexpected conflict and raises the risk of a rear-end collision."
        )
        tags = ["hard-brake", "longitudinal-risk"]
    elif family == "close_vru":
        head = f"{who.capitalize()} passing close to the ego vehicle"
        what = (
            f"A {who} came within a small clearance of the ego vehicle{where}. "
            "Close passes by vulnerable road users are safety-critical because any prediction error leaves no margin."
        )
        tags = ["vulnerable-road-user", "close-pass"]
    elif family == "unprotected_turn":
        head = "Unprotected turn across traffic"
        what = (
            f"The ego vehicle turned across the path of oncoming or crossing traffic{where}. "
            "Unprotected turns require judging gaps in conflicting traffic and are a common source of intersection conflicts."
        )
        tags = ["unprotected-turn", "intersection"]
    elif family == "lane_change":
        subject = "The ego vehicle" if primary_is_ego else f"A {who}"
        head = "Ego lane change" if primary_is_ego else f"Lane change by a {who}"
        what = (
            f"{subject} changed lanes{where}. "
            "Lane changes near other road users need lateral negotiation and can surprise nearby drivers."
        )
        tags = ["lane-change", "lateral-maneuver"]
    elif family == "low_ttc":
        head = f"Low time-to-collision with a {who}"
        what = (
            f"A {who} was on a closing course with the ego vehicle{where}. "
            "A short predicted time-to-collision marks a potential conflict that a planner must resolve early."
        )
        tags = ["low-ttc", "conflict"]
    else:
        head = f"Incident: {family.replace('_', ' ')}"
        what = f"A {family.replace('_', ' ')} event involving a {who}{where}."
        tags = [family.replace("_", "-")]
    summary = f"{what} The clip lasts {duration:.1f} s. {_physics_sentence(ph)}"
    return head, summary, tags


def _risk_tags(ph: dict) -> list[str]:
    tags = []
    ttc = ph.get("min_ttc_s")
    clr = ph.get("min_clearance_m")
    if ttc is not None and ttc < 2.0:
        tags.append("ttc-under-2s")
    if clr is not None and clr < 1.5:
        tags.append("clearance-under-1.5m")
    if (ph.get("peak_decel_mps2") or 0.0) >= 3.0:
        tags.append("hard-deceleration")
    return tags


# ------------------------------------------------------------------ public API
def generate_triage_card(
    ctx: SceneContext,
    incident: MinedIncident | None = None,
    *,
    prompt: str | None = None,
    track_scores: np.ndarray | None = None,
    threshold: float = 0.5,
    camera: CameraLookup | None = None,
    clip_index: int = 0,
) -> IncidentTriageCard:
    """Build a triage card for a mined incident or for a prompt-retrieved clip.

    For query clips, pass prompt and the (N, T) score array of the retrieval result. The clip
    window is the span of evaluation-independent timestamps where any non-ego track scores at
    least threshold (or the ego track, for ego-target prompts); the primary track is the one
    with the highest peak score.
    """
    if incident is not None:
        return _proactive_card(ctx, incident, camera, clip_index)
    if prompt is None or track_scores is None:
        raise ValueError("pass a MinedIncident, or a prompt with track_scores")
    return _query_card(
        ctx, prompt, np.asarray(track_scores, dtype=np.float64), threshold, camera, clip_index
    )


def _proactive_card(
    ctx: SceneContext, inc: MinedIncident, camera: CameraLookup | None, clip_index: int
) -> IncidentTriageCard:
    duration = float(inc.end_ns - inc.start_ns) / 1e9
    primary = inc.primary_track_id
    i = ctx.track_index(primary) if primary in ctx.track_ids else 0
    t_peak = _time_index(ctx, inc.peak_ns)
    who = category_name(ctx.category[i]) if i != 0 else "ego vehicle"
    pos = _position_phrase(ctx, i, t_peak)
    ph = {
        "min_ttc_s": inc.min_ttc_s,
        "min_clearance_m": inc.min_clearance_m,
        "ego_speed_mps": inc.ego_speed_mps,
        "peak_decel_mps2": inc.peak_decel_mps2,
        "rel_speed_mps": inc.rel_speed_mps,
    }
    head, summary, tags = _proactive_text(inc.family, who, i == 0, pos, ph, duration)
    visible, frame, box = _camera_fields(ctx, primary, inc.peak_ns, camera)
    tags = tags + _risk_tags(ph) + (["camera-visible"] if visible else ["not-in-front-camera"])
    sev = round(float(inc.severity), 3)
    return IncidentTriageCard(
        clip_id=f"{inc.log_id}:{inc.family}:{inc.start_ns}:{clip_index}",
        log_id=inc.log_id,
        source="proactive",
        event_type=inc.family,
        start_ns=int(inc.start_ns),
        end_ns=int(inc.end_ns),
        peak_ns=int(inc.peak_ns),
        duration_s=round(duration, 3),
        severity=sev,
        severity_tier=severity_tier(sev),
        physics=ph,
        camera_visible=bool(visible),
        peak_camera_frame=frame,
        peak_bbox_xyxy=box,
        headline=head,
        plain_english_summary=summary,
        triage_tags=tags,
        primary_track_id=primary,
    )


def _runs_any(mask: np.ndarray) -> list[tuple[int, int]]:
    runs = []
    start = None
    for t, m in enumerate(mask.tolist()):
        if m and start is None:
            start = t
        elif not m and start is not None:
            runs.append((start, t - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _query_card(
    ctx: SceneContext,
    prompt: str,
    scores: np.ndarray,
    threshold: float,
    camera: CameraLookup | None,
    clip_index: int,
) -> IncidentTriageCard:
    hit = (scores >= threshold) & ctx.present
    if not hit.any():
        # nothing retrieved: describe the highest scoring moment instead
        cand = np.where(ctx.present, scores, -1.0)
        if cand.shape[0] > 1 and cand[1:].max() >= 0:
            cand = cand.copy()
            cand[0] = -1.0  # prefer a road user over the ego track as the closest candidate
        flat = int(np.argmax(cand))
        i, t_peak = np.unravel_index(flat, scores.shape)
        a = b = int(t_peak)
        retrieved = False
    else:
        retrieved = True
        per_t = hit.any(axis=0)
        runs = _runs_any(per_t)
        # pick the run containing the global peak
        masked = np.where(hit, scores, -1.0)
        i_peak, t_peak = np.unravel_index(int(np.argmax(masked)), scores.shape)
        a, b = next((r for r in runs if r[0] <= t_peak <= r[1]), runs[0])
        i = int(i_peak)
    t_peak = int(t_peak)
    ts = ctx.timestamps_ns
    start_ns, end_ns, peak_ns = int(ts[a]), int(ts[b]), int(ts[t_peak])
    duration = (end_ns - start_ns) / 1e9
    primary = ctx.track_ids[i]
    who = category_name(ctx.category[i]) if i != 0 else "ego vehicle"
    ph = _query_physics(ctx, i, a, b)
    peak_score = float(scores[i, t_peak])
    pos = _position_phrase(ctx, i, t_peak)

    # severity from measured risk: short TTC, small clearance, hard deceleration
    sev = 0.0
    if ph["min_ttc_s"] is not None:
        sev = max(sev, 1.0 - ph["min_ttc_s"] / 5.0)
    if ph["min_clearance_m"] is not None:
        sev = max(sev, 1.0 - ph["min_clearance_m"] / 5.0)
    sev = max(sev, min(1.0, ph["peak_decel_mps2"] / 6.0))
    sev = round(float(min(1.0, max(0.0, sev))), 3)

    subject = "The ego vehicle" if i == 0 else f"A {who}"
    where = f", {pos}," if pos else ""
    if retrieved:
        what = f'{subject}{where} matched the query "{prompt}" with peak score {peak_score:.2f}.'
    else:
        what = (
            f'No object reached the retrieval threshold for the query "{prompt}"; the closest '
            f"candidate was {subject.lower()}{where} with score {peak_score:.2f}."
        )
    summary = f"{what} The clip lasts {duration:.1f} s. {_physics_sentence(ph)}"
    visible, frame, box = _camera_fields(ctx, primary, peak_ns, camera)
    tags = ["query-retrieved" if retrieved else "query-no-match"] + _risk_tags(ph)
    tags.append("camera-visible" if visible else "not-in-front-camera")
    return IncidentTriageCard(
        clip_id=f"{ctx.log_id}:query:{start_ns}:{clip_index}",
        log_id=ctx.log_id,
        source="query",
        event_type="query",
        start_ns=start_ns,
        end_ns=end_ns,
        peak_ns=peak_ns,
        duration_s=round(float(duration), 3),
        severity=sev,
        severity_tier=severity_tier(sev),
        physics=ph,
        camera_visible=bool(visible),
        peak_camera_frame=frame,
        peak_bbox_xyxy=box,
        headline=f"Query match: {prompt}" if retrieved else f"No match: {prompt}",
        plain_english_summary=summary,
        triage_tags=tags,
        primary_track_id=primary if primary != EGO_TRACK_ID else EGO_TRACK_ID,
        prompt=prompt,
    )
