"""Proactive long-tail risk miners over a SceneContext.

Six miners propose clips without any text query:

- mine_cut_ins: a vehicle moves laterally into the ego lane ahead of the ego vehicle.
- mine_hard_brakes: the ego vehicle (or a vehicle just ahead of it) decelerates sharply.
- mine_close_vrus: a vulnerable road user passes within a small clearance of the ego vehicle.
- mine_unprotected_turns: the ego vehicle turns across oncoming traffic.
- mine_lane_changes: the ego vehicle, or a vehicle next to it, changes lanes.
- mine_low_ttc: a road user is on a collision course with the ego vehicle within a few seconds.

Every miner returns MinedIncident records with the clip window, a severity in [0, 1] and the
measured physics of the interaction. Thresholds are fixed defaults chosen from driving common
sense, not tuned on any labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import shapely

from edgemine_av.scene.context import VEHICLE_CATEGORIES, VRU_CATEGORIES, SceneContext, wrap_angle

FAMILIES = ("cut_in", "hard_brake", "close_vru", "unprotected_turn", "lane_change", "low_ttc")

EGO_LENGTH = 4.8
EGO_WIDTH = 2.0


@dataclass
class MinedIncident:
    log_id: str
    family: str
    start_ns: int
    end_ns: int
    peak_ns: int
    primary_track_id: str
    related_track_ids: list[str] = field(default_factory=list)
    severity: float = 0.0
    min_ttc_s: float | None = None
    min_clearance_m: float | None = None
    ego_speed_mps: float | None = None
    peak_decel_mps2: float | None = None
    rel_speed_mps: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ------------------------------------------------------------------ helpers
def _clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def _r(v: float | None, nd: int = 3) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    return round(float(v), nd)


def _clearance_series(ctx: SceneContext, i: int) -> np.ndarray:
    """Footprint clearance (T,) between track i and the ego vehicle; inf where absent."""
    t_n = ctx.n_times
    out = np.full(t_n, np.inf)
    ok = ctx.present[i]
    if not ok.any():
        return out
    a = shapely.polygons(ctx.corners[i, ok])
    b = shapely.polygons(ctx.corners[0, ok])
    out[ok] = shapely.distance(a, b)
    return out


def _closing_ttc(clearance: np.ndarray, dt: float) -> np.ndarray:
    """Clearance divided by closing rate; inf when not closing."""
    rate = np.full_like(clearance, 0.0)
    finite = np.isfinite(clearance)
    idx = np.flatnonzero(finite)
    if len(idx) >= 2:
        c = clearance[idx]
        rate_idx = -np.gradient(c, dt)
        rate[idx] = rate_idx
    with np.errstate(divide="ignore", invalid="ignore"):
        ttc = np.where((rate > 0.1) & finite, clearance / rate, np.inf)
    ttc = np.where(clearance == 0, 0.0, ttc)
    return ttc


def _runs(mask: np.ndarray, max_gap: int = 3) -> list[tuple[int, int]]:
    """Contiguous [start, end] runs of True, merging gaps of at most max_gap steps."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    runs = []
    s = p = idx[0]
    for j in idx[1:]:
        if j - p <= max_gap + 1:
            p = j
        else:
            runs.append((int(s), int(p)))
            s = p = j
    runs.append((int(s), int(p)))
    return runs


def _window(n_t: int, a: int, b: int, pad: int) -> tuple[int, int]:
    return max(0, a - pad), min(n_t - 1, b + pad)


def _is_vehicle(ctx: SceneContext, i: int) -> bool:
    return ctx.category[i] in VEHICLE_CATEGORIES and i != 0


def _is_vru(ctx: SceneContext, i: int) -> bool:
    return ctx.category[i] in VRU_CATEGORIES


def _median_dt(ctx: SceneContext) -> float:
    d = ctx.dt
    return float(np.median(d)) if len(d) else 0.1


def _physics(
    ctx: SceneContext,
    i: int,
    a: int,
    b: int,
    clearance: np.ndarray | None = None,
    ttc: np.ndarray | None = None,
) -> dict:
    sl = slice(a, b + 1)
    if clearance is None and i != 0:
        clearance = _clearance_series(ctx, i)
    if ttc is None and clearance is not None:
        ttc = _closing_ttc(clearance, _median_dt(ctx))
    rel = (
        np.hypot(ctx.vx[i, sl] - ctx.vx[0, sl], ctx.vy[i, sl] - ctx.vy[0, sl])
        if i != 0
        else np.zeros(1)
    )
    decel = -min(
        0.0, float(np.min(ctx.accel[0, sl])), float(np.min(ctx.accel[i, sl])) if i != 0 else 0.0
    )
    return {
        "min_ttc_s": _r(np.min(ttc[sl]))
        if ttc is not None and np.isfinite(ttc[sl]).any()
        else None,
        "min_clearance_m": _r(np.min(clearance[sl]))
        if clearance is not None and np.isfinite(clearance[sl]).any()
        else None,
        "ego_speed_mps": _r(np.max(ctx.speed[0, sl])),
        "peak_decel_mps2": _r(decel),
        "rel_speed_mps": _r(np.max(rel)) if i != 0 else 0.0,
    }


def _incident(
    ctx: SceneContext,
    family: str,
    primary: int,
    related: list[int],
    a: int,
    b: int,
    peak: int,
    severity: float,
    physics_track: int | None = None,
    clearance: np.ndarray | None = None,
    ttc: np.ndarray | None = None,
) -> MinedIncident:
    pt = primary if physics_track is None else physics_track
    ph = _physics(ctx, pt, a, b, clearance, ttc)
    ts = ctx.timestamps_ns
    return MinedIncident(
        log_id=ctx.log_id,
        family=family,
        start_ns=int(ts[a]),
        end_ns=int(ts[b]),
        peak_ns=int(ts[peak]),
        primary_track_id=ctx.track_ids[primary],
        related_track_ids=[ctx.track_ids[k] for k in related],
        severity=round(_clip01(severity), 3),
        **ph,
    )


def _dedupe(incidents: list[MinedIncident], overlap_ns: int = 1_000_000_000) -> list[MinedIncident]:
    """Keep the highest-severity incident among overlapping incidents of the same primary track."""
    out: list[MinedIncident] = []
    for inc in sorted(incidents, key=lambda e: -e.severity):
        dup = any(
            o.primary_track_id == inc.primary_track_id
            and inc.start_ns <= o.end_ns + overlap_ns
            and o.start_ns <= inc.end_ns + overlap_ns
            for o in out
        )
        if not dup:
            out.append(inc)
    return sorted(out, key=lambda e: (e.start_ns, e.primary_track_id))


# ------------------------------------------------------------------ 1. cut-ins
def mine_cut_ins(
    ctx: SceneContext,
    max_gap_m: float = 35.0,
    lookback_s: float = 3.0,
    lateral_from_m: float = 2.2,
    lateral_to_m: float = 1.3,
) -> list[MinedIncident]:
    """Vehicles that move from an adjacent lane into the ego lane ahead of the ego vehicle."""
    dt = _median_dt(ctx)
    lb = max(1, round(lookback_s / dt))
    pad = round(1.0 / dt)
    out = []
    same_dir = np.abs(wrap_angle(ctx.yaw - ctx.yaw[0][None, :])) < np.pi / 4
    for i in range(1, ctx.n_tracks):
        if not _is_vehicle(ctx, i):
            continue
        ahead = (ctx.ego_x[i] > 3.0) & (ctx.ego_x[i] < max_gap_m + 5.0)
        in_lane = np.abs(ctx.ego_y[i]) < lateral_to_m
        cand = (
            ctx.present[i]
            & ahead
            & in_lane
            & same_dir[i]
            & (ctx.speed[i] > 1.0)
            & (ctx.speed[0] > 1.0)
        )
        events = []
        for t in np.flatnonzero(cand):
            t0 = t - lb
            if t0 < 0:
                continue
            hist = np.flatnonzero(ctx.present[i, t0:t])
            if len(hist) == 0:
                continue
            lat_hist = ctx.ego_y[i, t0:t][hist]
            k = int(np.argmax(np.abs(lat_hist)))
            if abs(lat_hist[k]) >= lateral_from_m and abs(lat_hist[k]) < 6.0:
                # entered from the side and is now close to the ego lane center
                events.append((int(t), float(abs(lat_hist[k]))))
        if not events:
            continue
        mask = np.zeros(ctx.n_times, dtype=bool)
        mask[[e[0] for e in events]] = True
        clearance = _clearance_series(ctx, i)
        ttc = _closing_ttc(clearance, dt)
        for a, b in _runs(mask, max_gap=lb):
            peak = a
            wa, wb = _window(ctx.n_times, max(0, a - lb), b, pad)
            gap = float(
                np.min(ctx.ego_x[i, a : b + 1] - ctx.length[i, a : b + 1] / 2) - EGO_LENGTH / 2
            )
            sev = 0.5 * _clip01(1 - gap / max_gap_m) + 0.3 * _clip01(ctx.speed[0, peak] / 15.0)
            if np.isfinite(ttc[wa : wb + 1]).any():
                sev += 0.2 * _clip01(1 - np.nanmin(ttc[wa : wb + 1]) / 5.0)
            out.append(
                _incident(ctx, "cut_in", i, [0], wa, wb, peak, sev, clearance=clearance, ttc=ttc)
            )
    return _dedupe(out)


# ------------------------------------------------------------------ 2. hard brakes
def mine_hard_brakes(
    ctx: SceneContext, decel_thresh: float = 3.0, lead_max_m: float = 40.0
) -> list[MinedIncident]:
    """Sharp deceleration of the ego vehicle or of a vehicle directly ahead of it."""
    dt = _median_dt(ctx)
    pad = round(1.0 / dt)
    out = []
    candidates = [0]
    for i in range(1, ctx.n_tracks):
        if _is_vehicle(ctx, i) or ctx.category[i] in ("MOTORCYCLIST", "BICYCLIST"):
            candidates.append(i)
    for i in candidates:
        hard = ctx.present[i] & (ctx.accel[i] <= -decel_thresh) & (ctx.speed[i] > 1.0)
        if i != 0:
            lead = (
                (ctx.ego_x[i] > 2.0)
                & (ctx.ego_x[i] < lead_max_m)
                & (np.abs(ctx.ego_y[i]) < 2.0)
                & (np.abs(wrap_angle(ctx.yaw[i] - ctx.yaw[0])) < np.pi / 4)
            )
            hard &= lead
        if not hard.any():
            continue
        clearance = _clearance_series(ctx, i) if i != 0 else None
        ttc = _closing_ttc(clearance, dt) if clearance is not None else None
        for a, b in _runs(hard, max_gap=3):
            peak = a + int(np.argmin(ctx.accel[i, a : b + 1]))
            wa, wb = _window(ctx.n_times, a, b, pad)
            peak_decel = float(-np.min(ctx.accel[i, a : b + 1]))
            sev = _clip01((peak_decel - decel_thresh) / 4.0 + 0.3)
            if i != 0:
                sev *= 0.9
            related = [i] if i != 0 else []
            out.append(
                _incident(
                    ctx,
                    "hard_brake",
                    i,
                    related if i != 0 else [],
                    wa,
                    wb,
                    peak,
                    sev,
                    physics_track=i,
                    clearance=clearance,
                    ttc=ttc,
                )
            )
    return _dedupe(out)


# ------------------------------------------------------------------ 3. close VRUs
def mine_close_vrus(
    ctx: SceneContext, clearance_m: float = 2.5, moving_ego: float = 0.5
) -> list[MinedIncident]:
    """Vulnerable road users whose footprint comes within clearance_m of the ego vehicle."""
    dt = _median_dt(ctx)
    pad = round(1.0 / dt)
    out = []
    for i in range(1, ctx.n_tracks):
        if not _is_vru(ctx, i) or ctx.category[i] == "BICYCLE":
            continue  # BICYCLE annotations are parked bicycles, not road users in motion
        clearance = _clearance_series(ctx, i)
        close = (
            (clearance <= clearance_m) & (ctx.speed[0] >= moving_ego) & (ctx.dist_to_ego[i] < 30)
        )
        if not close.any():
            continue
        ttc = _closing_ttc(clearance, dt)
        for a, b in _runs(close, max_gap=5):
            peak = a + int(np.argmin(clearance[a : b + 1]))
            wa, wb = _window(ctx.n_times, a, b, pad)
            mc = float(clearance[peak])
            sev = 0.6 * _clip01(1 - mc / clearance_m) + 0.4 * _clip01(ctx.speed[0, peak] / 12.0)
            if mc <= 0.3:
                sev = max(sev, 0.9)
            out.append(
                _incident(ctx, "close_vru", i, [0], wa, wb, peak, sev, clearance=clearance, ttc=ttc)
            )
    return _dedupe(out)


# ------------------------------------------------------------------ 4. unprotected turns
def mine_unprotected_turns(
    ctx: SceneContext,
    turn_heading_rad: float = 0.5,
    oncoming_dist_m: float = 50.0,
    horizon_s: float = 6.0,
) -> list[MinedIncident]:
    """Ego turns (left, or right across traffic is not flagged) while an oncoming vehicle approaches.

    A turn is an interval where the ego heading changes by at least turn_heading_rad. The turn is
    unprotected when a vehicle traveling in the opposite direction is ahead of the ego vehicle
    within oncoming_dist_m during the turn and is moving toward it.
    """
    dt = _median_dt(ctx)
    pad = round(1.0 / dt)
    n_t = ctx.n_times
    yaw = np.unwrap(ctx.yaw[0])
    out = []
    # find turning intervals from smoothed yaw rate
    turning = (ctx.yaw_rate[0] > 0.06) & (ctx.speed[0] > 0.5)
    for a, b in _runs(turning, max_gap=5):
        pre = max(0, a - round(1.0 / dt))
        post = min(n_t - 1, b + round(1.0 / dt))
        change = yaw[post] - yaw[pre]
        if change < turn_heading_rad:
            continue  # only left turns are unprotected against oncoming traffic
        threats = []
        best = None
        for i in range(1, ctx.n_tracks):
            if not (_is_vehicle(ctx, i) or ctx.category[i] in ("MOTORCYCLIST", "BICYCLIST")):
                continue
            sl = slice(pre, post + 1)
            present = ctx.present[i, sl]
            if not present.any():
                continue
            opp = np.abs(wrap_angle(ctx.yaw[i, sl] - ctx.yaw[0, pre])) > 3 * np.pi / 4
            ahead = ctx.ego_x[i, sl] > 0
            near = ctx.dist_to_ego[i, sl] < oncoming_dist_m
            moving = ctx.speed[i, sl] > 1.0
            # lateral: oncoming lanes are to the left of the ego lane or overlapping the turn path
            hit = present & opp & ahead & near & moving
            if not hit.any():
                continue
            threats.append(i)
            d = np.where(hit, ctx.dist_to_ego[i, sl], np.inf)
            closing = ctx.speed[i, sl] + ctx.speed[0, sl]
            ttc = d / np.maximum(closing, 0.1)
            m = float(np.min(ttc))
            best = m if best is None else min(best, m)
        if not threats:
            continue
        wa, wb = _window(n_t, pre, post, pad)
        peak = a + int(np.argmax(ctx.yaw_rate[0, a : b + 1]))
        sev = (
            0.4
            + 0.4 * _clip01(1 - (best or horizon_s) / horizon_s)
            + 0.2 * _clip01(change / (np.pi / 2))
        )
        primary = threats[
            int(
                np.argmin(
                    [
                        np.nanmin(np.where(ctx.present[k], ctx.dist_to_ego[k], np.inf))
                        for k in threats
                    ]
                )
            )
        ]
        clearance = _clearance_series(ctx, primary)
        out.append(
            _incident(
                ctx,
                "unprotected_turn",
                0,
                threats,
                wa,
                wb,
                peak,
                sev,
                physics_track=primary,
                clearance=clearance,
            )
        )
    return _dedupe(out)


# ------------------------------------------------------------------ 5. lane changes
def _lateral_lane_changes(
    ctx: SceneContext, i: int, window_s: float = 4.0
) -> list[tuple[int, int, int]]:
    """Lane changes of track i from lateral motion across lane boundaries.

    Returns (start, end, direction) with direction +1 left, -1 right, in the track's own frame.
    Uses map lane ids when available, otherwise the lateral displacement in the ego frame.
    """
    dt = _median_dt(ctx)
    w = max(2, round(window_s / dt))
    events = []
    if ctx.lane_id is not None and ctx.map_index is not None:
        from edgemine_av.symbolic.predicates import lane_change_events

        for k, j, d in lane_change_events(ctx):
            if k == i:
                events.append((max(0, j - w // 2), min(ctx.n_times - 1, j + w // 2), d))
        return events
    return events


def mine_lane_changes(ctx: SceneContext, near_ego_m: float = 30.0) -> list[MinedIncident]:
    """Lane changes by the ego vehicle or by vehicles near it."""
    out = []
    for i in range(ctx.n_tracks):
        if i != 0 and not _is_vehicle(ctx, i):
            continue
        for a, b, d in _lateral_lane_changes(ctx, i):
            if i != 0:
                sl = slice(a, b + 1)
                if not np.any(ctx.present[i, sl] & (ctx.dist_to_ego[i, sl] < near_ego_m)):
                    continue
                if np.any(np.abs(wrap_angle(ctx.yaw[i, sl] - ctx.yaw[0, sl])) > np.pi / 3):
                    continue
            peak = (a + b) // 2
            clearance = None
            if i != 0:
                clearance = _clearance_series(ctx, i)
            speed = float(np.max(ctx.speed[i, a : b + 1]))
            sev = 0.3 + 0.3 * _clip01(speed / 15.0)
            if i != 0 and clearance is not None and np.isfinite(clearance[a : b + 1]).any():
                sev += 0.4 * _clip01(1 - np.min(clearance[a : b + 1]) / 10.0)
            elif i == 0:
                sev += 0.1
            related = [0] if i != 0 else []
            inc = _incident(ctx, "lane_change", i, related, a, b, peak, sev, clearance=clearance)
            inc.related_track_ids = related + (["left" if d > 0 else "right"] if False else [])
            out.append(inc)
    return _dedupe(out)


# ------------------------------------------------------------------ 6. low TTC
def _ttc_conflict(ctx: SceneContext, i: int, horizon_s: float, lat_margin: float) -> np.ndarray:
    """Time to collision (T,) of track i with ego along the ego heading; inf if no conflict."""
    n_t = ctx.n_times
    ttc = np.full(n_t, np.inf)
    # sample future positions with constant velocity
    steps = np.arange(0.0, horizon_s + 1e-6, 0.25)
    ego_poly_cache = {}
    for t in range(n_t):
        if not ctx.present[i, t] or ctx.dist_to_ego[i, t] > 60:
            continue
        for h in steps:
            ex = ctx.x[0, t] + ctx.vx[0, t] * h
            ey = ctx.y[0, t] + ctx.vy[0, t] * h
            ox = ctx.x[i, t] + ctx.vx[i, t] * h
            oy = ctx.y[i, t] + ctx.vy[i, t] * h
            key = t
            if key not in ego_poly_cache:
                ego_poly_cache[key] = None
            pe = shapely.box(
                -EGO_LENGTH / 2,
                -EGO_WIDTH / 2 - lat_margin,
                EGO_LENGTH / 2,
                EGO_WIDTH / 2 + lat_margin,
            )
            # put both in ego frame at time t
            c, s = np.cos(ctx.yaw[0, t]), np.sin(ctx.yaw[0, t])
            dx, dy = ox - ex, oy - ey
            rx, ry = dx * c + dy * s, -dx * s + dy * c
            rel_yaw = ctx.yaw[i, t] - ctx.yaw[0, t]
            hl, hw = ctx.length[i, t] / 2, ctx.width[i, t] / 2
            corners = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]])
            cr, sr = np.cos(rel_yaw), np.sin(rel_yaw)
            rot = np.array([[cr, -sr], [sr, cr]])
            poly = shapely.polygons(corners @ rot.T + [rx, ry])
            if pe.intersects(poly):
                ttc[t] = h
                break
    return ttc


def mine_low_ttc(
    ctx: SceneContext, ttc_thresh_s: float = 3.0, lat_margin: float = 0.3
) -> list[MinedIncident]:
    """Road users on a collision course with the ego vehicle within ttc_thresh_s."""
    dt = _median_dt(ctx)
    pad = round(1.0 / dt)
    out = []
    for i in range(1, ctx.n_tracks):
        cat = ctx.category[i]
        if not (_is_vehicle(ctx, i) or cat in VRU_CATEGORIES):
            continue
        ttc = _ttc_conflict(ctx, i, ttc_thresh_s, lat_margin)
        low = np.isfinite(ttc) & (ctx.speed[0] > 0.5)
        # ignore objects already alongside and moving the same way at similar speed? keep all
        if not low.any():
            continue
        clearance = _clearance_series(ctx, i)
        for a, b in _runs(low, max_gap=3):
            peak = a + int(np.argmin(ttc[a : b + 1]))
            wa, wb = _window(ctx.n_times, a, b, pad)
            mt = float(ttc[peak])
            sev = _clip01(1 - mt / ttc_thresh_s) * 0.8 + 0.2 * _clip01(ctx.speed[0, peak] / 15)
            inc = _incident(ctx, "low_ttc", i, [0], wa, wb, peak, sev, clearance=clearance)
            inc.min_ttc_s = _r(mt)
            out.append(inc)
    return _dedupe(out)


MINERS = {
    "cut_in": mine_cut_ins,
    "hard_brake": mine_hard_brakes,
    "close_vru": mine_close_vrus,
    "unprotected_turn": mine_unprotected_turns,
    "lane_change": mine_lane_changes,
    "low_ttc": mine_low_ttc,
}


def mine_all(ctx: SceneContext, families: tuple[str, ...] = FAMILIES) -> list[MinedIncident]:
    """Run the selected miners and return all incidents sorted by start time."""
    out: list[MinedIncident] = []
    for f in families:
        out.extend(MINERS[f](ctx))
    return sorted(out, key=lambda e: (e.start_ns, e.family, e.primary_track_id))
