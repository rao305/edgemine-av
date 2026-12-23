"""Synthetic scenes with straight lanes, used by unit tests and examples.

Coordinates are in a city frame whose x axis points along the road. Lanes are 3.5 m wide and
run along x. Lane 2 is centered at y = 0, lane 3 is the lane to its left (y = +3.5), lane 1
is to its right, and lanes with negative ids on the far side carry oncoming traffic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon

from edgemine_av.scene.context import SceneContext, estimate_kinematics
from edgemine_av.scene.roi import yaw_corners

LANE_WIDTH = 3.5


@dataclass
class TrackSpec:
    track_id: str
    category: str
    xy: np.ndarray  # (T, 2), NaN rows where absent
    yaw: np.ndarray  # (T,)
    size: tuple[float, float, float] = (4.6, 1.9, 1.6)


@dataclass
class MapSpec:
    """Straight-lane map description."""

    lane_centers: dict[int, float] = field(
        default_factory=lambda: {2: 0.0, 3: LANE_WIDTH, 1: -LANE_WIDTH}
    )
    left_neighbor: dict[int, int | None] = field(default_factory=lambda: {2: 3, 3: None, 1: 2})
    right_neighbor: dict[int, int | None] = field(default_factory=lambda: {2: 1, 3: 2, 1: None})
    lane_direction: dict[int, float] = field(default_factory=dict)  # heading per lane, default 0
    lane_type: dict[int, str] = field(default_factory=dict)
    intersection_x: tuple[float, float] | None = None
    crosswalk_x: tuple[float, float] | None = None
    drivable_y: tuple[float, float] = (-2 * LANE_WIDTH, 2 * LANE_WIDTH)
    stop_signs: list[tuple[float, float]] = field(default_factory=list)
    x_range: tuple[float, float] = (-200.0, 400.0)


class _FakeMapIndex:
    def __init__(self, spec: MapSpec):
        self.lane_left = dict(spec.left_neighbor)
        self.lane_right = dict(spec.right_neighbor)
        self.lane_succ = {k: [] for k in spec.lane_centers}
        self.lane_pred = {k: [] for k in spec.lane_centers}
        self.lane_polys = []
        self.lane_intersection = []
        self.crossings = []
        if spec.intersection_x is not None:
            x0, x1 = spec.intersection_x
            y0, y1 = spec.drivable_y
            self.lane_polys.append(Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
            self.lane_intersection.append(True)
        if spec.crosswalk_x is not None:
            x0, x1 = spec.crosswalk_x
            y0, y1 = spec.drivable_y[0] - 3, spec.drivable_y[1] + 3
            self.crossings.append(Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))


def straight(x0: float, y: float, speed: float, t: np.ndarray, accel: float = 0.0) -> np.ndarray:
    """Positions (T, 2) of an object moving along +x from x0 at constant acceleration."""
    x = x0 + speed * t + 0.5 * accel * t * t
    return np.stack([x, np.full_like(t, y)], axis=1)


def build_scene(
    tracks: list[TrackSpec],
    n_times: int,
    map_spec: MapSpec | None = None,
    dt_s: float = 0.1,
    log_id: str = "synthetic",
) -> SceneContext:
    """Assemble a SceneContext from track specifications. tracks[0] must be the ego vehicle."""
    assert tracks and tracks[0].category == "EGO_VEHICLE"
    n, t_n = len(tracks), n_times
    ts = (np.arange(t_n) * dt_s * 1e9).astype(np.int64) + 10**18
    present = np.zeros((n, t_n), dtype=bool)
    x = np.zeros((n, t_n))
    y = np.zeros((n, t_n))
    yaw = np.zeros((n, t_n))
    length = np.zeros((n, t_n))
    width = np.zeros((n, t_n))
    height = np.zeros((n, t_n))
    for i, tr in enumerate(tracks):
        ok = ~np.isnan(tr.xy[:, 0])
        present[i] = ok
        x[i, ok] = tr.xy[ok, 0]
        y[i, ok] = tr.xy[ok, 1]
        yaw[i] = np.nan_to_num(tr.yaw)
        length[i] = tr.size[0]
        width[i] = tr.size[1]
        height[i] = tr.size[2]
    dt = np.diff(ts) / 1e9
    vx, vy, speed, accel, yaw_rate = estimate_kinematics(
        np.stack([x, y], -1), yaw, present, dt, smooth_window=3
    )
    corners = yaw_corners(
        np.stack([x, y], -1).reshape(-1, 2),
        np.stack([length, width], -1).reshape(-1, 2),
        yaw.reshape(-1),
    ).reshape(n, t_n, 4, 2)
    ctx = SceneContext(
        log_id=log_id,
        timestamps_ns=ts,
        track_ids=[tr.track_id for tr in tracks],
        category=np.array([tr.category for tr in tracks], dtype="<U40"),
        present=present,
        x=x,
        y=y,
        z=np.zeros((n, t_n)),
        yaw=yaw,
        length=length,
        width=width,
        height=height,
        vx=vx,
        vy=vy,
        speed=speed,
        accel=accel,
        yaw_rate=yaw_rate,
        corners=corners,
    )
    if map_spec is not None:
        attach_straight_map(ctx, map_spec)
    return ctx


def attach_straight_map(ctx: SceneContext, spec: MapSpec) -> None:
    n, t_n = ctx.present.shape
    lane_ids = sorted(spec.lane_centers)
    lane = np.full((n, t_n), -1, dtype=np.int64)
    heading = np.full((n, t_n), np.nan)
    offset = np.full((n, t_n), np.nan)
    for lid in lane_ids:
        c = spec.lane_centers[lid]
        inside = (np.abs(ctx.y - c) <= LANE_WIDTH / 2) & (lane < 0)
        d = spec.lane_direction.get(lid, 0.0)
        lane[inside] = lid
        heading[inside] = d
        sign = 1.0 if abs(d) < np.pi / 2 else -1.0
        offset[inside] = sign * (ctx.y[inside] - c)
    ctx.lane_id = lane
    ctx.lane_heading = heading
    ctx.lateral_offset_m = offset
    from edgemine_av.scene.context import wrap_angle

    ctx.lane_heading_diff = wrap_angle(ctx.yaw - np.nan_to_num(heading))
    ctx.lane_type = np.array(
        [[spec.lane_type.get(int(v), "VEHICLE") if v >= 0 else "" for v in row] for row in lane],
        dtype="<U16",
    )
    ctx.left_neighbor_lane_id = np.array(
        [
            [
                -1 if spec.left_neighbor.get(int(v)) is None else spec.left_neighbor[int(v)]
                for v in row
            ]
            for row in lane
        ]
    )
    ctx.right_neighbor_lane_id = np.array(
        [
            [
                -1 if spec.right_neighbor.get(int(v)) is None else spec.right_neighbor[int(v)]
                for v in row
            ]
            for row in lane
        ]
    )
    y0, y1 = spec.drivable_y
    ctx.on_drivable_area = (ctx.y >= y0) & (ctx.y <= y1)
    ctx.in_roi = (ctx.y >= y0 - 5) & (ctx.y <= y1 + 5) & ctx.present
    if spec.intersection_x is not None:
        a, b = spec.intersection_x
        ctx.in_intersection = (ctx.x >= a) & (ctx.x <= b) & ctx.on_drivable_area
    else:
        ctx.in_intersection = np.zeros((n, t_n), dtype=bool)
    if spec.crosswalk_x is not None:
        a, b = spec.crosswalk_x
        ctx.on_crosswalk = (ctx.x >= a) & (ctx.x <= b)
        ctx.near_crosswalk = (ctx.x >= a - 5) & (ctx.x <= b + 5)
    else:
        ctx.on_crosswalk = np.zeros((n, t_n), dtype=bool)
        ctx.near_crosswalk = np.zeros((n, t_n), dtype=bool)
    if spec.stop_signs:
        pts = np.array(spec.stop_signs)
        d = np.min(np.hypot(ctx.x[..., None] - pts[:, 0], ctx.y[..., None] - pts[:, 1]), axis=-1)
        ctx.dist_to_stop_sign = d
    else:
        ctx.dist_to_stop_sign = np.full((n, t_n), np.inf)
    ctx.map_index = _FakeMapIndex(spec)
