"""Vectorized spatio-temporal atomic predicates over a SceneContext.

Every predicate returns a TrackMask: a boolean (N, T) array over tracks and timestamps plus a
continuous confidence in [0, 1]. Boolean results are the confidence thresholded at 0.5, so
score-threshold sweeps (as used by the official multi-threshold HOTA) can slide the decision
boundary smoothly.

Conventions:
- Pairwise predicates read "A <relation> B", e.g. behind(ctx, A, B) marks A when A is behind
  some B. A is the TrackMask of candidate referred objects, B the mask of related objects.
- Pairwise masks are only True where both tracks are present.
- Distances between objects are footprint clearances (0 when footprints overlap) unless noted.
- Left and right are from the reference object's point of view.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

from edgemine_av.scene.context import (
    ANIMAL_CATEGORIES,
    CONSTRUCTION_CATEGORIES,
    VEHICLE_CATEGORIES,
    VRU_CATEGORIES,
    WHEELED_CATEGORIES,
    SceneContext,
    wrap_angle,
)

# ------------------------------------------------------------------ thresholds (m, m/s, m/s^2, rad)
MOVING_SPEED = 0.5
STOPPED_SPEED = 0.5
PARKED_DISPLACEMENT = 3.0
ACCEL_MIN = 0.65
BRAKE_MAX = -1.0
HARD_BRAKE_MAX = -3.0
TURN_YAW_RATE = 0.08
TURN_MIN_HEADING_CHANGE = 0.35  # ~20 degrees over the turn window
REVERSE_SPEED = 0.3
FAST_SPEED = 15.0
SLOW_SPEED = 3.0
NEAR_DEFAULT_M = 10.0
LANE_LATERAL_M = 2.0
FOLLOW_MAX_M = 30.0
SAME_DIR_RAD = np.pi / 4
OPP_DIR_RAD = 3 * np.pi / 4
FACING_RAD = np.pi / 6
SIDE_ANGLE_RAD = np.pi / 4


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


@dataclass
class TrackMask:
    """Boolean mask and confidence over (track, timestamp)."""

    mask: np.ndarray
    score: np.ndarray

    @classmethod
    def from_score(cls, score: np.ndarray, present: np.ndarray | None = None) -> TrackMask:
        score = np.clip(np.nan_to_num(np.asarray(score, dtype=np.float64)), 0.0, 1.0)
        if present is not None:
            score = np.where(present, score, 0.0)
        return cls(score >= 0.5, score)

    @classmethod
    def from_bool(cls, mask: np.ndarray, present: np.ndarray | None = None) -> TrackMask:
        mask = np.asarray(mask, dtype=bool)
        if present is not None:
            mask = mask & present
        return cls(mask, mask.astype(np.float64))

    def __and__(self, other: TrackMask) -> TrackMask:
        return land(self, other)

    def __or__(self, other: TrackMask) -> TrackMask:
        return lor(self, other)

    def __invert__(self) -> TrackMask:
        return TrackMask(~self.mask, 1.0 - self.score)

    @property
    def count(self) -> int:
        return int(self.mask.sum())


def all_objects(ctx: SceneContext) -> TrackMask:
    return TrackMask.from_bool(ctx.present)


def _broadcast_track(ctx: SceneContext, per_track: np.ndarray) -> np.ndarray:
    return np.broadcast_to(np.asarray(per_track)[:, None], ctx.present.shape)


# ================================================================== category
_LARGE = (
    "LARGE_VEHICLE",
    "TRUCK",
    "BOX_TRUCK",
    "TRUCK_CAB",
    "BUS",
    "SCHOOL_BUS",
    "ARTICULATED_BUS",
)
CATEGORY_ALIASES: dict[str, tuple[str, ...]] = {
    "REGULAR_VEHICLE": ("REGULAR_VEHICLE",),
    "CAR": ("REGULAR_VEHICLE",),
    "PASSENGER_VEHICLE": ("REGULAR_VEHICLE",),
    "TRUCK": ("TRUCK", "BOX_TRUCK", "TRUCK_CAB", "LARGE_VEHICLE"),
    "BOX_TRUCK": ("BOX_TRUCK",),
    "LARGE_VEHICLE": _LARGE,
    "TRUCK_CAB": ("TRUCK_CAB",),
    "SEMI_TRUCK": ("TRUCK_CAB", "VEHICULAR_TRAILER"),
    "TRAILER": ("VEHICULAR_TRAILER",),
    "BUS": ("BUS", "SCHOOL_BUS", "ARTICULATED_BUS"),
    "CITY_BUS": ("BUS", "ARTICULATED_BUS"),
    "SCHOOL_BUS": ("SCHOOL_BUS",),
    "ARTICULATED_BUS": ("ARTICULATED_BUS",),
    "RAILED_VEHICLE": ("RAILED_VEHICLE",),
    "PEDESTRIAN": ("PEDESTRIAN",),
    "PERSON": ("PEDESTRIAN",),
    "BICYCLIST": ("BICYCLIST",),
    "CYCLIST": ("BICYCLIST",),
    "BICYCLE": ("BICYCLE", "BICYCLIST"),
    "PARKED_BICYCLE": ("BICYCLE",),
    "MOTORCYCLIST": ("MOTORCYCLIST",),
    "MOTORCYCLE": ("MOTORCYCLE", "MOTORCYCLIST"),
    "STROLLER": ("STROLLER",),
    "WHEELCHAIR": ("WHEELCHAIR",),
    "WHEELED_DEVICE": ("WHEELED_DEVICE", "WHEELED_RIDER"),
    "BOLLARD": ("BOLLARD",),
    "CONE": ("CONSTRUCTION_CONE",),
    "CONSTRUCTION_CONE": ("CONSTRUCTION_CONE",),
    "CONSTRUCTION_BARREL": ("CONSTRUCTION_BARREL",),
    "MESSAGE_BOARD_TRAILER": ("MESSAGE_BOARD_TRAILER",),
    "STOP_SIGN": ("STOP_SIGN",),
    "DOG": ("DOG",),
    "EGO_VEHICLE": ("EGO_VEHICLE",),
    "VEHICLE": tuple(sorted(VEHICLE_CATEGORIES)),
    "VRU": tuple(sorted(VRU_CATEGORIES)),
    "WHEELED": tuple(sorted(WHEELED_CATEGORIES)),
    "CONSTRUCTION": tuple(sorted(CONSTRUCTION_CATEGORIES)),
    "ANIMAL": tuple(sorted(ANIMAL_CATEGORIES)),
    "ANY": (),
}


def category(ctx: SceneContext, name: str) -> TrackMask:
    """Tracks whose category matches a category name, alias or coarse group."""
    key = name.upper()
    if key == "ANY":
        return all_objects(ctx)
    cats = CATEGORY_ALIASES.get(key, (key,))
    sel = np.isin(ctx.category, list(cats))
    return TrackMask.from_bool(_broadcast_track(ctx, sel), ctx.present)


def category_any(ctx: SceneContext, names: list[str]) -> TrackMask:
    out = TrackMask.from_bool(np.zeros_like(ctx.present))
    for n in names:
        out = lor(out, category(ctx, n))
    return out


# ================================================================== motion
def moving(ctx: SceneContext, min_speed: float = MOVING_SPEED) -> TrackMask:
    return TrackMask.from_score(_sigmoid((ctx.speed - min_speed) / 0.15), ctx.present)


def stopped(ctx: SceneContext, max_speed: float = STOPPED_SPEED) -> TrackMask:
    """Instantaneously not moving (includes temporarily stopped and parked objects)."""
    return TrackMask.from_score(_sigmoid((max_speed - ctx.speed) / 0.15), ctx.present)


stationary = stopped


def track_displacement(ctx: SceneContext) -> np.ndarray:
    """(N,) maximum displacement of each track from its first observed position."""
    out = np.zeros(ctx.n_tracks)
    for i in range(ctx.n_tracks):
        p = ctx.present[i]
        if p.sum() < 2:
            continue
        xy = np.stack([ctx.x[i, p], ctx.y[i, p]], axis=1)
        out[i] = np.linalg.norm(xy - xy[0], axis=1).max()
    return out


def parked(ctx: SceneContext, max_displacement: float = PARKED_DISPLACEMENT) -> TrackMask:
    """Objects that barely move over their whole observed lifetime."""
    disp = track_displacement(ctx)
    s = _broadcast_track(ctx, _sigmoid((max_displacement - disp) / 0.5))
    return TrackMask.from_score(np.minimum(s, stopped(ctx).score + 0.25), ctx.present)


def accelerating(ctx: SceneContext, min_accel: float = ACCEL_MIN) -> TrackMask:
    s = _sigmoid((ctx.accel - min_accel) / 0.3)
    return TrackMask.from_score(np.minimum(s, moving(ctx).score + 0.25), ctx.present)


def braking(ctx: SceneContext, max_accel: float = BRAKE_MAX) -> TrackMask:
    return TrackMask.from_score(_sigmoid((max_accel - ctx.accel) / 0.3), ctx.present)


decelerating = braking


def hard_braking(ctx: SceneContext, max_accel: float = HARD_BRAKE_MAX) -> TrackMask:
    return TrackMask.from_score(_sigmoid((max_accel - ctx.accel) / 0.5), ctx.present)


def _net_heading_change(ctx: SceneContext, horizon: int = 10) -> np.ndarray:
    """Heading change (N, T) from a few steps before to a few steps after, within presence."""
    n, t = ctx.present.shape
    out = np.zeros((n, t))
    yaw = np.unwrap(ctx.yaw, axis=1)
    for i in range(n):
        idx = np.flatnonzero(ctx.present[i])
        if len(idx) < 3:
            continue
        for j in idx:
            a = max(idx[0], j - horizon)
            b = min(idx[-1], j + horizon)
            if not ctx.present[i, a : b + 1].all():
                continue
            out[i, j] = yaw[i, b] - yaw[i, a]
    return out


def turning(ctx: SceneContext, direction: str | None = None) -> TrackMask:
    """Turning left (positive yaw rate) or right, judged by yaw rate and net heading change."""
    change = _net_heading_change(ctx)
    if direction == "left":
        s = _sigmoid((change - TURN_MIN_HEADING_CHANGE) / 0.1)
    elif direction == "right":
        s = _sigmoid((-change - TURN_MIN_HEADING_CHANGE) / 0.1)
    elif direction is None:
        s = _sigmoid((np.abs(change) - TURN_MIN_HEADING_CHANGE) / 0.1)
    else:
        raise ValueError(f"unknown direction {direction!r}")
    return TrackMask.from_score(np.minimum(s, moving(ctx, 0.3).score + 0.25), ctx.present)


def turning_left(ctx: SceneContext) -> TrackMask:
    return turning(ctx, "left")


def turning_right(ctx: SceneContext) -> TrackMask:
    return turning(ctx, "right")


def reversing(ctx: SceneContext) -> TrackMask:
    v_long = ctx.vx * np.cos(ctx.yaw) + ctx.vy * np.sin(ctx.yaw)
    return TrackMask.from_score(_sigmoid((-v_long - REVERSE_SPEED) / 0.1), ctx.present)


def fast(ctx: SceneContext, min_speed: float = FAST_SPEED) -> TrackMask:
    return TrackMask.from_score(_sigmoid((ctx.speed - min_speed) / 1.0), ctx.present)


def slow(ctx: SceneContext, max_speed: float = SLOW_SPEED) -> TrackMask:
    s = np.minimum(_sigmoid((max_speed - ctx.speed) / 0.3), moving(ctx, 0.2).score)
    return TrackMask.from_score(s, ctx.present)


def _lane_chain(m, lane: int, hops: int = 2) -> set[int]:
    seen = {lane}
    frontier = {lane}
    for _ in range(hops):
        nxt = set()
        for x in frontier:
            nxt.update(m.lane_succ.get(x, []))
            nxt.update(m.lane_pred.get(x, []))
        nxt -= seen
        seen |= nxt
        frontier = nxt
    return seen


def _neighbor_direction(m, old: int, new: int) -> int:
    """+1 if new is a left neighbor of old's chain, -1 if right, 0 otherwise."""
    chain = _lane_chain(m, old)
    left, right = set(), set()
    for x in chain:
        ln, rn = m.lane_left.get(x), m.lane_right.get(x)
        if ln is not None:
            left.add(int(ln))
        if rn is not None:
            right.add(int(rn))
    new_chain = _lane_chain(m, new, hops=1)
    if new_chain & left:
        return 1
    if new_chain & right:
        return -1
    return 0


def lane_change_events(ctx: SceneContext, max_gap_steps: int = 30) -> list[tuple[int, int, int]]:
    """Lane changes as (track, timestamp index, direction) with direction +1 left, -1 right.

    A lane change is a transition between two lane assignments where the new lane is a left or
    right neighbor of the old lane (or of a lane connected to it longitudinally), the object is
    moving, and it is not inside an intersection.
    """
    if ctx.lane_id is None or ctx.map_index is None:
        return []
    m = ctx.map_index
    events = []
    for i in range(ctx.n_tracks):
        idx = np.flatnonzero(ctx.present[i] & (ctx.lane_id[i] >= 0))
        prev_lane, prev_t = None, None
        for j in idx:
            j = int(j)
            lane = int(ctx.lane_id[i, j])
            if prev_lane is not None and lane != prev_lane and j - prev_t <= max_gap_steps:
                d = _neighbor_direction(m, prev_lane, lane)
                if d != 0 and ctx.speed[i, j] > 1.0 and not ctx.in_intersection[i, j]:
                    events.append((i, j, d))
            prev_lane, prev_t = lane, j
    return events


def changing_lanes(ctx: SceneContext, direction: str | None = None, window: int = 10) -> TrackMask:
    """Objects within a time window of a lane change to the left, right or either side."""
    score = np.zeros(ctx.present.shape)
    for i, j, d in lane_change_events(ctx):
        if direction == "left" and d != 1:
            continue
        if direction == "right" and d != -1:
            continue
        lo, hi = max(0, j - window), min(ctx.n_times, j + window + 1)
        for k in range(lo, hi):
            score[i, k] = max(score[i, k], 1.0 - 0.5 * abs(k - j) / (window + 1))
    return TrackMask.from_score(score, ctx.present)


def changing_lanes_left(ctx: SceneContext) -> TrackMask:
    return changing_lanes(ctx, "left")


def changing_lanes_right(ctx: SceneContext) -> TrackMask:
    return changing_lanes(ctx, "right")


# ================================================================== map
def _require_map(ctx: SceneContext, name: str) -> np.ndarray:
    v = getattr(ctx, name)
    if v is None:
        raise ValueError("SceneContext has no map fields; build it with with_map=True")
    return v


def on_drivable_area(ctx: SceneContext) -> TrackMask:
    return TrackMask.from_bool(_require_map(ctx, "on_drivable_area"), ctx.present)


def in_roi(ctx: SceneContext) -> TrackMask:
    return TrackMask.from_bool(_require_map(ctx, "in_roi"), ctx.present)


def off_road(ctx: SceneContext) -> TrackMask:
    return TrackMask.from_bool(~_require_map(ctx, "on_drivable_area"), ctx.present)


on_sidewalk = off_road


def in_intersection(ctx: SceneContext) -> TrackMask:
    return TrackMask.from_bool(_require_map(ctx, "in_intersection"), ctx.present)


at_intersection = in_intersection


def near_intersection(ctx: SceneContext, dist_m: float = 10.0) -> TrackMask:
    inside = _require_map(ctx, "in_intersection")
    polys = []
    if ctx.map_index is not None:
        polys = [
            p
            for p, f in zip(ctx.map_index.lane_polys, ctx.map_index.lane_intersection, strict=True)
            if f
        ]
    if not polys:
        return TrackMask.from_bool(inside, ctx.present)
    pts = shapely.points(np.stack([ctx.x, ctx.y], -1).reshape(-1, 2))
    d = shapely.distance(pts, shapely.union_all(np.array(polys, dtype=object))).reshape(
        ctx.present.shape
    )
    return TrackMask.from_score(_sigmoid((dist_m - d) / 1.0), ctx.present)


def on_crosswalk(ctx: SceneContext) -> TrackMask:
    return TrackMask.from_bool(_require_map(ctx, "on_crosswalk"), ctx.present)


def near_crosswalk(ctx: SceneContext) -> TrackMask:
    return TrackMask.from_bool(_require_map(ctx, "near_crosswalk"), ctx.present)


def on_lane_type(ctx: SceneContext, lane_type: str) -> TrackMask:
    return TrackMask.from_bool(_require_map(ctx, "lane_type") == lane_type.upper(), ctx.present)


def at_stop_sign(ctx: SceneContext, dist_m: float = 15.0) -> TrackMask:
    d = _require_map(ctx, "dist_to_stop_sign")
    return TrackMask.from_score(_sigmoid((dist_m - d) / 1.5), ctx.present)


def _center_distance(ctx: SceneContext, i: int, k: int, j: int) -> float:
    return float(np.hypot(ctx.x[i, j] - ctx.x[k, j], ctx.y[i, j] - ctx.y[k, j]))


def _lane_relation(ctx: SceneContext, a: TrackMask, b: TrackMask, kind: str) -> TrackMask:
    lane = _require_map(ctx, "lane_id")
    m = ctx.map_index
    n, t_n = ctx.present.shape
    score = np.zeros((n, t_n))
    bmask = b.mask & ctx.present
    for j in range(t_n):
        bs = np.flatnonzero(bmask[:, j])
        if len(bs) == 0:
            continue
        for i in np.flatnonzero(a.mask[:, j] & ctx.present[:, j]):
            la = int(lane[i, j])
            if la < 0:
                continue
            for k in bs:
                if k == i:
                    continue
                lb = int(lane[k, j])
                if lb < 0:
                    continue
                if kind == "same":
                    ok = lb == la or lb in _lane_chain(m, la, hops=1)
                elif kind == "adjacent":
                    nb = {m.lane_left.get(la), m.lane_right.get(la)} - {None}
                    ok = lb in nb or la in {m.lane_left.get(lb), m.lane_right.get(lb)}
                elif kind == "opposite":
                    hd = abs(wrap_angle(ctx.lane_heading[i, j] - ctx.lane_heading[k, j]))
                    ok = hd > OPP_DIR_RAD and _center_distance(ctx, i, k, j) < 25.0
                else:
                    raise ValueError(kind)
                if ok:
                    score[i, j] = 1.0
                    break
    return TrackMask.from_score(score, ctx.present)


def in_same_lane_as(ctx: SceneContext, a: TrackMask, b: TrackMask) -> TrackMask:
    return _lane_relation(ctx, a, b, "same")


def in_adjacent_lane_of(ctx: SceneContext, a: TrackMask, b: TrackMask) -> TrackMask:
    return _lane_relation(ctx, a, b, "adjacent")


def in_opposite_lane_of(ctx: SceneContext, a: TrackMask, b: TrackMask) -> TrackMask:
    return _lane_relation(ctx, a, b, "opposite")


# ================================================================== pairwise geometry
def footprint_clearance(ctx: SceneContext, t: int, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Clearance between footprints of tracks ia and ib at time t (0 if overlapping)."""
    if len(ia) == 0:
        return np.zeros(0)
    pa = shapely.polygons(ctx.corners[ia, t])
    pb = shapely.polygons(ctx.corners[ib, t])
    return shapely.distance(pa, pb)


def relative_in_frame(
    ctx: SceneContext, t: int, ia: np.ndarray, ib: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Position of A in B's frame (forward, left) and center distance."""
    dx = ctx.x[ia, t] - ctx.x[ib, t]
    dy = ctx.y[ia, t] - ctx.y[ib, t]
    c, s = np.cos(ctx.yaw[ib, t]), np.sin(ctx.yaw[ib, t])
    fwd = dx * c + dy * s
    left = -dx * s + dy * c
    return fwd, left, np.hypot(dx, dy)


def _pairs_at(ctx: SceneContext, t: int, a: TrackMask, b: TrackMask):
    ia = np.flatnonzero(a.mask[:, t] & ctx.present[:, t])
    ib = np.flatnonzero(b.mask[:, t] & ctx.present[:, t])
    if len(ia) == 0 or len(ib) == 0:
        return None
    A, B = np.meshgrid(ia, ib, indexing="ij")
    keep = A != B
    return A[keep], B[keep]


def _pairwise(ctx: SceneContext, a: TrackMask, b: TrackMask, fn) -> TrackMask:
    """Evaluate fn(t, ia, ib) -> confidence per pair and take the max over related objects B."""
    n, t_n = ctx.present.shape
    score = np.zeros((n, t_n))
    for t in range(t_n):
        p = _pairs_at(ctx, t, a, b)
        if p is None:
            continue
        ia, ib = p
        conf = np.clip(np.asarray(fn(t, ia, ib), dtype=np.float64), 0.0, 1.0)
        np.maximum.at(score[:, t], ia, conf)
    return TrackMask.from_score(score, ctx.present)


def near(
    ctx: SceneContext, a: TrackMask, b: TrackMask, dist_m: float = NEAR_DEFAULT_M
) -> TrackMask:
    return _pairwise(
        ctx,
        a,
        b,
        lambda t, ia, ib: _sigmoid(
            (dist_m - footprint_clearance(ctx, t, ia, ib)) / max(0.5, 0.1 * dist_m)
        ),
    )


def _direction_conf(fwd, left, dist, which: str) -> np.ndarray:
    ang = np.arctan2(left, fwd)  # bearing of A from B, in B's frame
    if which == "front":
        off = np.abs(ang)
    elif which == "behind":
        off = np.pi - np.abs(ang)
    elif which == "left":
        off = np.abs(ang - np.pi / 2)
    elif which == "right":
        off = np.abs(ang + np.pi / 2)
    else:
        raise ValueError(which)
    return _sigmoid((SIDE_ANGLE_RAD * 1.5 - off) / 0.15) * (dist > 0.1)


def _direction(ctx, a, b, which, max_dist=60.0):
    def fn(t, ia, ib):
        fwd, left, dist = relative_in_frame(ctx, t, ia, ib)
        return _direction_conf(fwd, left, dist, which) * _sigmoid((max_dist - dist) / 3.0)

    return _pairwise(ctx, a, b, fn)


def in_front_of(ctx: SceneContext, a: TrackMask, b: TrackMask, max_dist: float = 60.0) -> TrackMask:
    """A is in front of B (along B's heading)."""
    return _direction(ctx, a, b, "front", max_dist)


def behind(ctx: SceneContext, a: TrackMask, b: TrackMask, max_dist: float = 60.0) -> TrackMask:
    return _direction(ctx, a, b, "behind", max_dist)


def left_of(ctx: SceneContext, a: TrackMask, b: TrackMask, max_dist: float = 60.0) -> TrackMask:
    """A is on B's left side."""
    return _direction(ctx, a, b, "left", max_dist)


def right_of(ctx: SceneContext, a: TrackMask, b: TrackMask, max_dist: float = 60.0) -> TrackMask:
    return _direction(ctx, a, b, "right", max_dist)


def facing(ctx: SceneContext, a: TrackMask, b: TrackMask, max_dist: float = 50.0) -> TrackMask:
    """A's heading points toward B and B lies in front of A."""

    def fn(t, ia, ib):
        dx = ctx.x[ib, t] - ctx.x[ia, t]
        dy = ctx.y[ib, t] - ctx.y[ia, t]
        bearing = wrap_angle(np.arctan2(dy, dx) - ctx.yaw[ia, t])
        dist = np.hypot(dx, dy)
        return _sigmoid((FACING_RAD * 1.5 - np.abs(bearing)) / 0.1) * _sigmoid(
            (max_dist - dist) / 3
        )

    return _pairwise(ctx, a, b, fn)


def heading_same_direction(ctx: SceneContext, a: TrackMask, b: TrackMask) -> TrackMask:
    return _pairwise(
        ctx,
        a,
        b,
        lambda t, ia, ib: _sigmoid(
            (SAME_DIR_RAD - np.abs(wrap_angle(ctx.yaw[ia, t] - ctx.yaw[ib, t]))) / 0.1
        ),
    )


def heading_opposite_direction(ctx: SceneContext, a: TrackMask, b: TrackMask) -> TrackMask:
    return _pairwise(
        ctx,
        a,
        b,
        lambda t, ia, ib: _sigmoid(
            (np.abs(wrap_angle(ctx.yaw[ia, t] - ctx.yaw[ib, t])) - OPP_DIR_RAD) / 0.1
        ),
    )


def _closing_rate(ctx: SceneContext, t: int, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    """Rate at which the distance between A and B shrinks (positive = closing), m/s."""
    dx = ctx.x[ib, t] - ctx.x[ia, t]
    dy = ctx.y[ib, t] - ctx.y[ia, t]
    d = np.maximum(np.hypot(dx, dy), 1e-6)
    dvx = ctx.vx[ib, t] - ctx.vx[ia, t]
    dvy = ctx.vy[ib, t] - ctx.vy[ia, t]
    return -(dx * dvx + dy * dvy) / d


def approaching(ctx: SceneContext, a: TrackMask, b: TrackMask, min_rate: float = 0.5) -> TrackMask:
    """Distance between A and B is decreasing."""
    return _pairwise(
        ctx, a, b, lambda t, ia, ib: _sigmoid((_closing_rate(ctx, t, ia, ib) - min_rate) / 0.3)
    )


def _same_lane_pair(ctx: SceneContext, t: int, ia: np.ndarray, ib: np.ndarray) -> np.ndarray:
    _, left, _ = relative_in_frame(ctx, t, ia, ib)
    if ctx.lane_id is None or ctx.map_index is None:
        return np.abs(left) < LANE_LATERAL_M
    la, lb = ctx.lane_id[ia, t], ctx.lane_id[ib, t]
    ok = (la >= 0) & (la == lb)
    m = ctx.map_index
    for k in np.flatnonzero(~ok & (la >= 0) & (lb >= 0)):
        ok[k] = int(lb[k]) in _lane_chain(m, int(la[k]), hops=1)
    ok |= ((la < 0) | (lb < 0)) & (np.abs(left) < LANE_LATERAL_M)
    return ok


def following(
    ctx: SceneContext, a: TrackMask, b: TrackMask, max_dist: float = FOLLOW_MAX_M
) -> TrackMask:
    """A is behind B, in the same lane and heading the same way."""

    def fn(t, ia, ib):
        fwd, _, dist = relative_in_frame(ctx, t, ia, ib)
        same = _same_lane_pair(ctx, t, ia, ib)
        dir_ok = np.abs(wrap_angle(ctx.yaw[ia, t] - ctx.yaw[ib, t])) < SAME_DIR_RAD
        return (fwd < 0) * same * dir_ok * _sigmoid((max_dist - dist) / 2.0)

    return _pairwise(ctx, a, b, fn)


def being_followed_by(
    ctx: SceneContext, a: TrackMask, b: TrackMask, max_dist: float = FOLLOW_MAX_M
) -> TrackMask:
    """B is behind A, in the same lane and heading the same way."""

    def fn(t, ia, ib):
        fwd, _, dist = relative_in_frame(ctx, t, ib, ia)  # B in A's frame
        same = _same_lane_pair(ctx, t, ia, ib)
        dir_ok = np.abs(wrap_angle(ctx.yaw[ia, t] - ctx.yaw[ib, t])) < SAME_DIR_RAD
        return (fwd < 0) * same * dir_ok * _sigmoid((max_dist - dist) / 2.0)

    return _pairwise(ctx, a, b, fn)


def _spread(score: np.ndarray, steps: int) -> np.ndarray:
    return near_time_window(TrackMask.from_score(score), steps).score


def overtaking(ctx: SceneContext, a: TrackMask, b: TrackMask, side: str | None = None) -> TrackMask:
    """A passes B: same direction, laterally offset, A faster, going from behind B to ahead of B."""
    n, t_n = ctx.present.shape
    score = np.zeros((n, t_n))
    horizon = 15  # steps (1.5 s) before and after
    for t in range(t_n):
        p = _pairs_at(ctx, t, a, b)
        if p is None:
            continue
        ia, ib = p
        t0, t1 = max(0, t - horizon), min(t_n - 1, t + horizon)
        both = ctx.present[ia, t0] & ctx.present[ib, t0] & ctx.present[ia, t1] & ctx.present[ib, t1]
        _, left_now, dist_now = relative_in_frame(ctx, t, ia, ib)

        def fwd_at(tt, ia=ia, ib=ib):
            dx = ctx.x[ia, tt] - ctx.x[ib, tt]
            dy = ctx.y[ia, tt] - ctx.y[ib, tt]
            return dx * np.cos(ctx.yaw[ib, tt]) + dy * np.sin(ctx.yaw[ib, tt])

        f0, f1 = fwd_at(t0), fwd_at(t1)
        dir_ok = np.abs(wrap_angle(ctx.yaw[ia, t] - ctx.yaw[ib, t])) < SAME_DIR_RAD
        lateral = np.abs(left_now) > 1.0
        if side == "left":
            lateral &= left_now > 0
        elif side == "right":
            lateral &= left_now < 0
        passed = (f0 < 0) & (f1 > 0)
        faster = ctx.speed[ia, t] > ctx.speed[ib, t] + 0.5
        conf = both & dir_ok & lateral & passed & faster & (dist_now < 30.0)
        np.maximum.at(score[:, t], ia, conf.astype(float))
    return TrackMask.from_score(_spread(score, 5), ctx.present)


def crossing_path_of(
    ctx: SceneContext, a: TrackMask, b: TrackMask, horizon_s: float = 4.0, max_dist: float = 30.0
) -> TrackMask:
    """A crosses B's path: headings differ by 30-150 degrees and A's motion carries it across
    B's heading line in front of B within the horizon."""

    def fn(t, ia, ib):
        hd = np.abs(wrap_angle(ctx.yaw[ia, t] - ctx.yaw[ib, t]))
        crossing_angle = (hd > np.pi / 6) & (hd < 5 * np.pi / 6)
        fwd, left, dist = relative_in_frame(ctx, t, ia, ib)
        cb, sb = np.cos(ctx.yaw[ib, t]), np.sin(ctx.yaw[ib, t])
        vlat = -(ctx.vx[ia, t] - ctx.vx[ib, t]) * sb + (ctx.vy[ia, t] - ctx.vy[ib, t]) * cb
        with np.errstate(divide="ignore", invalid="ignore"):
            t_cross = np.where(np.abs(vlat) > 0.2, -left / vlat, np.inf)
        vfwd_rel = (ctx.vx[ia, t] - ctx.vx[ib, t]) * cb + (ctx.vy[ia, t] - ctx.vy[ib, t]) * sb
        fwd_at_cross = fwd + vfwd_rel * np.clip(t_cross, -0.5, horizon_s)
        b_fwd_at_cross = ctx.speed[ib, t] * np.clip(t_cross, -0.5, horizon_s)
        gap = fwd_at_cross - b_fwd_at_cross
        will_cross = (t_cross >= -0.5) & (t_cross <= horizon_s) & (gap > -3.0) & (gap < 25.0)
        moving_a = ctx.speed[ia, t] > 0.3
        return (crossing_angle & will_cross & moving_a & (fwd > -5.0) & (dist < max_dist)).astype(
            float
        )

    return _pairwise(ctx, a, b, fn)


def cutting_in_front_of(
    ctx: SceneContext, a: TrackMask, b: TrackMask, max_gap_m: float = 30.0
) -> TrackMask:
    """A moves laterally into B's lane ahead of B, heading the same way."""
    n, t_n = ctx.present.shape
    score = np.zeros((n, t_n))
    horizon = 15
    for t in range(t_n):
        p = _pairs_at(ctx, t, a, b)
        if p is None:
            continue
        ia, ib = p
        fwd, left, _ = relative_in_frame(ctx, t, ia, ib)
        left0 = np.empty(len(ia))
        for k in range(len(ia)):
            tt = max(t - horizon, 0)
            while tt < t and not (ctx.present[ia[k], tt] and ctx.present[ib[k], tt]):
                tt += 1
            dx = ctx.x[ia[k], tt] - ctx.x[ib[k], tt]
            dy = ctx.y[ia[k], tt] - ctx.y[ib[k], tt]
            left0[k] = -dx * np.sin(ctx.yaw[ib[k], tt]) + dy * np.cos(ctx.yaw[ib[k], tt])
        entered = (np.abs(left0) > 2.0) & (np.abs(left) < 1.5)
        dir_ok = np.abs(wrap_angle(ctx.yaw[ia, t] - ctx.yaw[ib, t])) < SAME_DIR_RAD
        in_front = (fwd > 1.0) & (fwd < max_gap_m)
        conf = entered & dir_ok & in_front & (ctx.speed[ia, t] > 1.0)
        np.maximum.at(score[:, t], ia, conf.astype(float))
    return TrackMask.from_score(_spread(score, 5), ctx.present)


# ================================================================== ego-relative
def ego_mask(ctx: SceneContext) -> TrackMask:
    sel = np.zeros(ctx.n_tracks, dtype=bool)
    sel[0] = True
    return TrackMask.from_bool(_broadcast_track(ctx, sel), ctx.present)


def ego_facing(ctx: SceneContext, a: TrackMask) -> TrackMask:
    """A is facing toward the ego vehicle."""
    return facing(ctx, a, ego_mask(ctx))


def _ego_sector(ctx: SceneContext, a: TrackMask, which: str, max_dist: float) -> TrackMask:
    conf = _direction_conf(ctx.ego_x, ctx.ego_y, ctx.dist_to_ego, which) * _sigmoid(
        (max_dist - ctx.dist_to_ego) / 3.0
    )
    conf = conf.copy()
    conf[0] = 0.0
    return TrackMask.from_score(np.minimum(conf, a.score), ctx.present)


def in_front_of_ego(ctx: SceneContext, a: TrackMask, max_dist: float = 60.0) -> TrackMask:
    return _ego_sector(ctx, a, "front", max_dist)


def behind_ego(ctx: SceneContext, a: TrackMask, max_dist: float = 60.0) -> TrackMask:
    return _ego_sector(ctx, a, "behind", max_dist)


def left_of_ego(ctx: SceneContext, a: TrackMask, max_dist: float = 60.0) -> TrackMask:
    return _ego_sector(ctx, a, "left", max_dist)


def right_of_ego(ctx: SceneContext, a: TrackMask, max_dist: float = 60.0) -> TrackMask:
    return _ego_sector(ctx, a, "right", max_dist)


def near_ego(ctx: SceneContext, a: TrackMask, dist_m: float = NEAR_DEFAULT_M) -> TrackMask:
    return near(ctx, a, ego_mask(ctx), dist_m)


# ================================================================== logical and temporal
def land(a: TrackMask, b: TrackMask) -> TrackMask:
    return TrackMask(a.mask & b.mask, np.minimum(a.score, b.score))


def lor(a: TrackMask, b: TrackMask) -> TrackMask:
    return TrackMask(a.mask | b.mask, np.maximum(a.score, b.score))


def lnot(a: TrackMask, present: np.ndarray | None = None) -> TrackMask:
    m = ~a.mask
    s = 1.0 - a.score
    if present is not None:
        m &= present
        s = np.where(present, s, 0.0)
    return TrackMask(m, s)


def persists(a: TrackMask, min_steps: int) -> TrackMask:
    """Keep only runs of True that last at least min_steps consecutive timestamps."""
    if min_steps <= 1:
        return a
    n, t = a.mask.shape
    out = np.zeros_like(a.mask)
    for i in range(n):
        j = 0
        while j < t:
            if a.mask[i, j]:
                k = j
                while k < t and a.mask[i, k]:
                    k += 1
                if k - j >= min_steps:
                    out[i, j:k] = True
                j = k
            else:
                j += 1
    return TrackMask(out, np.where(out, a.score, a.score * 0.25))


def eventually(a: TrackMask, present: np.ndarray | None = None) -> TrackMask:
    """Track-level propagation: a track is marked at all its timestamps if it is ever marked."""
    ever = a.mask.any(axis=1)
    m = np.broadcast_to(ever[:, None], a.mask.shape).copy()
    s = np.broadcast_to(a.score.max(axis=1)[:, None], a.score.shape).copy()
    if present is not None:
        m &= present
        s = np.where(present, s, 0.0)
    return TrackMask(m, s)


at_any_time = eventually


def near_time_window(a: TrackMask, steps: int) -> TrackMask:
    """Dilate the mask in time by the given number of timestamps on each side."""
    if steps <= 0:
        return a
    m = a.mask.copy()
    s = a.score.copy()
    for d in range(1, steps + 1):
        m[:, d:] |= a.mask[:, :-d]
        m[:, :-d] |= a.mask[:, d:]
        decay = 1.0 - 0.5 * d / (steps + 1)
        s[:, d:] = np.maximum(s[:, d:], a.score[:, :-d] * decay)
        s[:, :-d] = np.maximum(s[:, :-d], a.score[:, d:] * decay)
    return TrackMask(m, s)


def count_related(
    ctx: SceneContext, a: TrackMask, b: TrackMask, predicate, min_count: int, **kwargs
) -> TrackMask:
    """A is marked when at least min_count distinct B objects satisfy predicate(ctx, A, B)."""
    n, t_n = ctx.present.shape
    counts = np.zeros((n, t_n))
    base_a = a.mask & ctx.present
    base_b = b.mask & ctx.present
    for t in range(t_n):
        ia = np.flatnonzero(base_a[:, t])
        ib = np.flatnonzero(base_b[:, t])
        if len(ia) == 0 or len(ib) == 0:
            continue
        for k in ib:
            single_b = np.zeros((n, t_n), dtype=bool)
            single_b[k, t] = True
            bm = TrackMask.from_bool(single_b)
            res = predicate(ctx, a, bm, **kwargs)
            hit = res.mask[:, t] & base_a[:, t]
            hit[k] = False
            counts[:, t] += hit
    return TrackMask.from_score(_sigmoid((counts - min_count + 0.5) / 0.3), ctx.present)
