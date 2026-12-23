"""Vectorized per-log scene context for predicate evaluation and risk mining.

A SceneContext holds one Argoverse 2 sensor log as dense (N, T) arrays, where N is the number
of tracks (index 0 is always the ego vehicle) and T is the number of 10 Hz lidar timestamps.
Tracks that are not annotated at a timestamp are marked absent in present. All positions are
in the city frame unless a field says ego_.

Kinematics are estimated from positions: velocities are centered differences smoothed with a
short moving average, longitudinal acceleration is the derivative of speed along the heading,
and yaw rate is the derivative of the unwrapped yaw. Map fields come from the log's HD vector
map through Shapely spatial indexes, and in_roi reproduces the official RefAV ROI check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial.transform import Rotation
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from edgemine_av.data.av2_loader import (
    VectorMap,
    load_annotations,
    load_ego_poses,
    load_vector_map,
)
from edgemine_av.scene.roi import RoiRaster

EGO_TRACK_ID = "EGO_VEHICLE"
EGO_SIZE_LWH = (4.8, 2.0, 1.6)  # approximate Argoverse 2 collection vehicle
EVAL_STRIDE = 5  # 10 Hz -> 2 Hz

# Coarse category groups. "VEHICLE" follows the RefAV vehicle superclass.
VEHICLE_CATEGORIES = frozenset(
    {
        "EGO_VEHICLE",
        "ARTICULATED_BUS",
        "BOX_TRUCK",
        "BUS",
        "LARGE_VEHICLE",
        "CAR",
        "MOTORCYCLE",
        "RAILED_VEHICLE",
        "REGULAR_VEHICLE",
        "SCHOOL_BUS",
        "TRUCK",
        "TRUCK_CAB",
    }
)
VRU_CATEGORIES = frozenset(
    {
        "PEDESTRIAN",
        "BICYCLIST",
        "BICYCLE",
        "MOTORCYCLIST",
        "STROLLER",
        "WHEELCHAIR",
        "WHEELED_RIDER",
        "WHEELED_DEVICE",
        "DOG",
        "ANIMAL",
    }
)
WHEELED_CATEGORIES = frozenset(
    {
        "BICYCLE",
        "BICYCLIST",
        "MOTORCYCLE",
        "MOTORCYCLIST",
        "WHEELCHAIR",
        "WHEELED_DEVICE",
        "WHEELED_RIDER",
        "STROLLER",
    }
)
CONSTRUCTION_CATEGORIES = frozenset(
    {
        "BOLLARD",
        "CONSTRUCTION_BARREL",
        "CONSTRUCTION_CONE",
        "MESSAGE_BOARD_TRAILER",
        "TRAFFIC_LIGHT_TRAILER",
    }
)
ANIMAL_CATEGORIES = frozenset({"DOG", "ANIMAL"})
SIGN_CATEGORIES = frozenset({"STOP_SIGN", "SIGN", "MOBILE_PEDESTRIAN_CROSSING_SIGN"})
STATIC_CATEGORIES = CONSTRUCTION_CATEGORIES | SIGN_CATEGORIES | {"BICYCLE"}

GROUPS = {
    "VEHICLE": VEHICLE_CATEGORIES,
    "VRU": VRU_CATEGORIES,
    "WHEELED": WHEELED_CATEGORIES,
    "CONSTRUCTION": CONSTRUCTION_CATEGORIES,
    "ANIMAL": ANIMAL_CATEGORIES,
    "SIGN": SIGN_CATEGORIES,
}


def wrap_angle(a: np.ndarray) -> np.ndarray:
    """Wrap angles to (-pi, pi]."""
    return -((-np.asarray(a) + np.pi) % (2 * np.pi) - np.pi)


def quats_to_matrices(q: np.ndarray) -> np.ndarray:
    """Rotation matrices (N, 3, 3) for scalar-first quaternions (N, 4)."""
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    m = np.empty((len(q), 3, 3))
    m[:, 0, 0] = 1 - 2 * (y * y + z * z)
    m[:, 0, 1] = 2 * (x * y - z * w)
    m[:, 0, 2] = 2 * (x * z + y * w)
    m[:, 1, 0] = 2 * (x * y + z * w)
    m[:, 1, 1] = 1 - 2 * (x * x + z * z)
    m[:, 1, 2] = 2 * (y * z - x * w)
    m[:, 2, 0] = 2 * (x * z - y * w)
    m[:, 2, 1] = 2 * (y * z + x * w)
    m[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def yaw_from_matrices(m: np.ndarray) -> np.ndarray:
    """Yaw (z-x-y intrinsic Euler angle) for (N, 3, 3) rotations, as in the official conversion."""
    return Rotation.from_matrix(np.asarray(m)).as_euler("zxy")[:, 0]


def _segments(present_row: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous [start, end) runs of True in a boolean row."""
    idx = np.flatnonzero(present_row)
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(idx) - 1]])
    return [(int(idx[s]), int(idx[e]) + 1) for s, e in zip(starts, ends, strict=True)]


def _smooth(v: np.ndarray, window: int) -> np.ndarray:
    if len(v) < 3 or window <= 1:
        return v
    window = min(window, len(v) if len(v) % 2 == 1 else len(v) - 1)
    if window <= 1:
        return v
    pad = window // 2
    # Linear extrapolation at both ends keeps constant-velocity motion unbiased.
    left = v[0] - (v[1] - v[0]) * np.arange(pad, 0, -1)
    right = v[-1] + (v[-1] - v[-2]) * np.arange(1, pad + 1)
    padded = np.concatenate([left, v, right])
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def estimate_kinematics(
    xy: np.ndarray, yaw: np.ndarray, present: np.ndarray, dt: np.ndarray, smooth_window: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate (vx, vy, speed, accel, yaw_rate) for (N, T) positions and headings.

    dt holds the time step (T-1,) between consecutive timestamps in seconds.
    Derivatives use centered differences inside each contiguous run of presence.
    """
    n, t = present.shape
    vx = np.zeros((n, t))
    vy = np.zeros((n, t))
    accel = np.zeros((n, t))
    yaw_rate = np.zeros((n, t))
    for i in range(n):
        for s, e in _segments(present[i]):
            if e - s < 2:
                continue
            tt = np.concatenate([[0.0], np.cumsum(dt[s : e - 1])])
            px = _smooth(xy[i, s:e, 0], smooth_window)
            py = _smooth(xy[i, s:e, 1], smooth_window)
            vx[i, s:e] = np.gradient(px, tt)
            vy[i, s:e] = np.gradient(py, tt)
            yw = _smooth(np.unwrap(yaw[i, s:e]), 3)
            yaw_rate[i, s:e] = np.gradient(yw, tt)
            v_long = vx[i, s:e] * np.cos(yaw[i, s:e]) + vy[i, s:e] * np.sin(yaw[i, s:e])
            accel[i, s:e] = np.gradient(_smooth(v_long, 3), tt)
    speed = np.hypot(vx, vy)
    return vx, vy, speed, accel, yaw_rate


def _resample_polyline(pts: np.ndarray, n: int = 11) -> np.ndarray:
    line = LineString(pts)
    if line.length == 0:
        return np.repeat(pts[:1], n, axis=0)
    d = np.linspace(0, line.length, n)
    return np.array([line.interpolate(x).coords[0] for x in d])


@dataclass
class MapIndex:
    """Shapely indexes over one log's HD map."""

    vmap: VectorMap
    lane_ids: np.ndarray
    lane_polys: list[Polygon]
    lane_types: np.ndarray
    lane_intersection: np.ndarray
    lane_left: dict[int, int | None]
    lane_right: dict[int, int | None]
    lane_succ: dict[int, list[int]]
    lane_pred: dict[int, list[int]]
    centerlines: dict[int, np.ndarray]
    lane_tree: STRtree
    drivable: object
    drivable_polys: list[Polygon]
    crossings: list[Polygon]
    crossing_tree: STRtree | None
    roi: RoiRaster | None = None

    @classmethod
    def build(cls, vmap: VectorMap, with_roi: bool = True) -> MapIndex:
        lane_ids, polys, types, inter = [], [], [], []
        left, right, centers = {}, {}, {}
        succ, pred = {}, {}
        for lid, ls in vmap.lane_segments.items():
            poly = ls.polygon
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty or poly.geom_type != "Polygon":
                continue
            lane_ids.append(lid)
            polys.append(poly)
            types.append(ls.lane_type)
            inter.append(ls.is_intersection)
            left[lid] = ls.left_neighbor_id
            right[lid] = ls.right_neighbor_id
            lb = _resample_polyline(ls.left_boundary[:, :2])
            rb = _resample_polyline(ls.right_boundary[:, :2])
            centers[lid] = (lb + rb) / 2.0
            succ[lid] = list(ls.successors)
            pred[lid] = list(ls.predecessors)
        drivable_polys = []
        for p in vmap.drivable_areas.values():
            q = p if p.is_valid else p.buffer(0)
            if not q.is_empty:
                drivable_polys.append(q)
        crossings = []
        for p in vmap.pedestrian_crossings.values():
            q = p if p.is_valid else p.buffer(0)
            if not q.is_empty:
                crossings.append(q)
        roi = RoiRaster.from_vector_map(vmap) if with_roi and drivable_polys else None
        return cls(
            vmap=vmap,
            lane_ids=np.asarray(lane_ids, dtype=np.int64),
            lane_polys=polys,
            lane_types=np.asarray(types, dtype="<U16"),
            lane_intersection=np.asarray(inter, dtype=bool),
            lane_left=left,
            lane_right=right,
            lane_succ=succ,
            lane_pred=pred,
            centerlines=centers,
            lane_tree=STRtree(polys),
            drivable=unary_union(drivable_polys) if drivable_polys else Polygon(),
            drivable_polys=drivable_polys,
            crossings=crossings,
            crossing_tree=STRtree(crossings) if crossings else None,
            roi=roi,
        )


@dataclass
class SceneContext:
    """Dense (N, T) arrays describing one log. Track index 0 is the ego vehicle."""

    log_id: str
    timestamps_ns: np.ndarray  # (T,)
    track_ids: list[str]  # (N,)
    category: np.ndarray  # (N,)
    present: np.ndarray  # (N, T) bool
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    yaw: np.ndarray
    length: np.ndarray
    width: np.ndarray
    height: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    speed: np.ndarray
    accel: np.ndarray
    yaw_rate: np.ndarray
    corners: np.ndarray  # (N, T, 4, 2) bottom footprint corners, city frame
    # map fields
    on_drivable_area: np.ndarray = None
    in_roi: np.ndarray = None
    lane_id: np.ndarray = None  # -1 when not on a lane
    lane_type: np.ndarray = None
    in_intersection: np.ndarray = None
    lane_heading: np.ndarray = None
    lane_heading_diff: np.ndarray = None
    lateral_offset_m: np.ndarray = None  # signed, positive = left of lane center
    on_crosswalk: np.ndarray = None
    near_crosswalk: np.ndarray = None
    left_neighbor_lane_id: np.ndarray = None
    right_neighbor_lane_id: np.ndarray = None
    dist_to_stop_sign: np.ndarray = None
    map_index: MapIndex | None = field(default=None, repr=False)
    # derived ego-relative fields
    ego_x: np.ndarray = field(init=False, default=None)
    ego_y: np.ndarray = field(init=False, default=None)
    dist_to_ego: np.ndarray = field(init=False, default=None)
    bearing_from_ego: np.ndarray = field(init=False, default=None)
    rel_heading: np.ndarray = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.refresh_ego_relative()

    # ------------------------------------------------------------------ basics
    @property
    def n_tracks(self) -> int:
        return len(self.track_ids)

    @property
    def n_times(self) -> int:
        return len(self.timestamps_ns)

    @property
    def dt(self) -> np.ndarray:
        return np.diff(self.timestamps_ns) / 1e9

    @property
    def eval_indices(self) -> np.ndarray:
        """Indices of the 2 Hz evaluation timestamps (every 5th lidar timestamp)."""
        return np.arange(0, self.n_times, EVAL_STRIDE)

    def track_index(self, track_id: str) -> int:
        return self.track_ids.index(track_id)

    def refresh_ego_relative(self) -> None:
        ex, ey, eyaw = self.x[0], self.y[0], self.yaw[0]
        dx = self.x - ex[None, :]
        dy = self.y - ey[None, :]
        c, s = np.cos(eyaw)[None, :], np.sin(eyaw)[None, :]
        self.ego_x = dx * c + dy * s
        self.ego_y = -dx * s + dy * c
        self.dist_to_ego = np.hypot(dx, dy)
        self.bearing_from_ego = np.arctan2(self.ego_y, self.ego_x)
        self.rel_heading = wrap_angle(self.yaw - eyaw[None, :])
        self.dist_to_ego[0] = 0.0

    def group_mask(self, group: str) -> np.ndarray:
        """(N,) mask of tracks in a coarse group or with an exact category name."""
        cats = GROUPS.get(group)
        if cats is None:
            return self.category == group
        return np.isin(self.category, list(cats))

    # ------------------------------------------------------------------ builders
    @classmethod
    def from_log_dir(
        cls, log_dir: str | Path, with_map: bool = True, with_roi: bool = True
    ) -> SceneContext:
        log_dir = Path(log_dir)
        ann = load_annotations(log_dir)
        poses = load_ego_poses(log_dir)
        ctx = cls.from_frames(log_dir.name, ann, poses)
        if with_map:
            ctx.attach_map(MapIndex.build(load_vector_map(log_dir), with_roi=with_roi))
        return ctx

    @classmethod
    def from_frames(cls, log_id: str, ann, poses) -> SceneContext:
        """Build track arrays from an annotations table (egovehicle frame) and ego poses."""
        timestamps = np.sort(ann["timestamp_ns"].unique().astype(np.int64))
        poses = poses.set_index("timestamp_ns")
        missing = [t for t in timestamps if t not in poses.index]
        if missing:
            raise KeyError(f"{len(missing)} annotation timestamps have no ego pose")
        ep = poses.loc[timestamps]
        ego_rot = quats_to_matrices(ep[["qw", "qx", "qy", "qz"]].to_numpy())
        ego_trans = ep[["tx_m", "ty_m", "tz_m"]].to_numpy(dtype=np.float64)

        uuids = sorted(u for u in ann["track_uuid"].unique() if u != EGO_TRACK_ID)
        track_ids = [EGO_TRACK_ID, *uuids]
        t_index = {int(t): j for j, t in enumerate(timestamps)}
        n_index = {u: i for i, u in enumerate(track_ids)}
        n, t = len(track_ids), len(timestamps)

        present = np.zeros((n, t), dtype=bool)
        xyz = np.zeros((n, t, 3))
        yaw = np.zeros((n, t))
        dims = np.zeros((n, t, 3))
        rot = np.zeros((n, t, 3, 3))
        category = np.empty(n, dtype="<U40")
        category[0] = EGO_TRACK_ID

        present[0] = True
        xyz[0] = ego_trans
        yaw[0] = yaw_from_matrices(ego_rot)
        dims[0] = EGO_SIZE_LWH
        rot[0] = ego_rot

        ann = ann[ann["track_uuid"] != EGO_TRACK_ID]
        rows_t = ann["timestamp_ns"].map(t_index).to_numpy()
        rows_n = ann["track_uuid"].map(n_index).to_numpy()
        obj_rot = quats_to_matrices(ann[["qw", "qx", "qy", "qz"]].to_numpy())
        obj_xyz = ann[["tx_m", "ty_m", "tz_m"]].to_numpy(dtype=np.float64)
        city_rot = np.einsum("nij,njk->nik", ego_rot[rows_t], obj_rot)
        city_xyz = np.einsum("nij,nj->ni", ego_rot[rows_t], obj_xyz) + ego_trans[rows_t]
        present[rows_n, rows_t] = True
        xyz[rows_n, rows_t] = city_xyz
        rot[rows_n, rows_t] = city_rot
        yaw[rows_n, rows_t] = yaw_from_matrices(city_rot)
        dims[rows_n, rows_t] = ann[["length_m", "width_m", "height_m"]].to_numpy(dtype=np.float64)
        cats = ann.groupby("track_uuid")["category"].first()
        for u, c in cats.items():
            category[n_index[u]] = c

        # Fill absent entries' dimensions with the track median so footprints stay defined.
        for i in range(1, n):
            p = present[i]
            if p.any() and not p.all():
                dims[i, ~p] = np.median(dims[i, p], axis=0)

        dt = np.diff(timestamps) / 1e9
        vx, vy, speed, accel, yaw_rate = estimate_kinematics(xyz[..., :2], yaw, present, dt)
        # Static infrastructure does not move; zero out annotation jitter.
        static = np.isin(category, list(STATIC_CATEGORIES))
        vx[static] = vy[static] = speed[static] = accel[static] = yaw_rate[static] = 0.0

        corners = _footprints(xyz[..., :2], dims[..., :2], yaw, rot)
        return cls(
            log_id=str(log_id),
            timestamps_ns=timestamps,
            track_ids=track_ids,
            category=category,
            present=present,
            x=xyz[..., 0].copy(),
            y=xyz[..., 1].copy(),
            z=xyz[..., 2].copy(),
            yaw=yaw,
            length=dims[..., 0].copy(),
            width=dims[..., 1].copy(),
            height=dims[..., 2].copy(),
            vx=vx,
            vy=vy,
            speed=speed,
            accel=accel,
            yaw_rate=yaw_rate,
            corners=corners,
        )

    # ------------------------------------------------------------------ map
    def attach_map(self, m: MapIndex, near_crosswalk_m: float = 5.0) -> None:
        """Compute all per-(track, timestamp) map fields."""
        n, t = self.present.shape
        flat = np.stack([self.x, self.y], axis=-1).reshape(-1, 2)
        points = shapely.points(flat)

        self.on_drivable_area = shapely.contains_xy(m.drivable, flat[:, 0], flat[:, 1]).reshape(
            n, t
        )

        # Lane assignment: containing lane whose heading best matches the track heading, else the
        # nearest lane within 3 m.
        lane_id = np.full(n * t, -1, dtype=np.int64)
        lane_heading = np.full(n * t, np.nan)
        lat_off = np.full(n * t, np.nan)
        yaw_flat = self.yaw.reshape(-1)
        if len(m.lane_polys):
            qi, ti = m.lane_tree.query(points, predicate="intersects")
            best_cost = np.full(n * t, np.inf)
            for q, k in zip(qi, ti, strict=True):
                h, off = _centerline_projection(m.centerlines[int(m.lane_ids[k])], flat[q])
                d = abs(wrap_angle(yaw_flat[q] - h))
                cost = min(d, np.pi - d) + 0.05 * abs(off)
                if cost < best_cost[q]:
                    best_cost[q] = cost
                    lane_id[q] = m.lane_ids[k]
                    lane_heading[q] = h
                    lat_off[q] = off
            unassigned = np.flatnonzero(lane_id < 0)
            if len(unassigned):
                near_idx, _ = m.lane_tree.query_nearest(
                    points[unassigned], max_distance=3.0, return_distance=True, all_matches=False
                )
                for q_local, k in zip(near_idx[0], near_idx[1], strict=True):
                    q = unassigned[q_local]
                    h, off = _centerline_projection(m.centerlines[int(m.lane_ids[k])], flat[q])
                    lane_id[q] = m.lane_ids[k]
                    lane_heading[q] = h
                    lat_off[q] = off
        self.lane_id = lane_id.reshape(n, t)
        self.lane_heading = lane_heading.reshape(n, t)
        self.lateral_offset_m = lat_off.reshape(n, t)
        self.lane_heading_diff = wrap_angle(self.yaw - self.lane_heading)

        id_to_k = {int(v): k for k, v in enumerate(m.lane_ids)}
        inter = np.zeros(n * t, dtype=bool)
        ltype = np.full(n * t, "", dtype="<U16")
        left = np.full(n * t, -1, dtype=np.int64)
        right = np.full(n * t, -1, dtype=np.int64)
        for q in np.flatnonzero(lane_id >= 0):
            lid = int(lane_id[q])
            k = id_to_k[lid]
            inter[q] = m.lane_intersection[k]
            ltype[q] = m.lane_types[k]
            ln, rn = m.lane_left.get(lid), m.lane_right.get(lid)
            left[q] = -1 if ln is None else int(ln)
            right[q] = -1 if rn is None else int(rn)
        self.in_intersection = inter.reshape(n, t)
        self.lane_type = ltype.reshape(n, t)
        self.left_neighbor_lane_id = left.reshape(n, t)
        self.right_neighbor_lane_id = right.reshape(n, t)

        if m.crossing_tree is not None:
            on_cw = np.zeros(n * t, dtype=bool)
            qi, _ = m.crossing_tree.query(points, predicate="intersects")
            on_cw[qi] = True
            dist = shapely.distance(points, shapely.union_all(np.array(m.crossings, dtype=object)))
            self.on_crosswalk = on_cw.reshape(n, t)
            self.near_crosswalk = (dist <= near_crosswalk_m).reshape(n, t)
        else:
            self.on_crosswalk = np.zeros((n, t), dtype=bool)
            self.near_crosswalk = np.zeros((n, t), dtype=bool)

        stops = np.flatnonzero(self.category == "STOP_SIGN")
        if len(stops):
            sp = [
                Point(np.median(self.x[i, self.present[i]]), np.median(self.y[i, self.present[i]]))
                for i in stops
            ]
            d = np.min([shapely.distance(points, p) for p in sp], axis=0)
            self.dist_to_stop_sign = d.reshape(n, t)
        else:
            self.dist_to_stop_sign = np.full((n, t), np.inf)

        if m.roi is not None:
            corners3 = self.corners_3d()
            self.in_roi = m.roi.boxes_in_roi(corners3.reshape(-1, 8, 3)).reshape(n, t)
        else:
            self.in_roi = np.ones((n, t), dtype=bool)
        self.in_roi &= self.present
        self.map_index = m

    def corners_3d(self) -> np.ndarray:
        """Eight cuboid corners (N, T, 8, 3) using yaw-only rotations (pitch and roll are negligible)."""
        from edgemine_av.scene.roi import UNIT_CORNERS

        c, s = np.cos(self.yaw), np.sin(self.yaw)
        rot = np.zeros((*self.yaw.shape, 3, 3))
        rot[..., 0, 0] = c
        rot[..., 0, 1] = -s
        rot[..., 1, 0] = s
        rot[..., 1, 1] = c
        rot[..., 2, 2] = 1.0
        size = np.stack([self.length, self.width, self.height], axis=-1)
        center = np.stack([self.x, self.y, self.z], axis=-1)
        local = UNIT_CORNERS * size[:, :, None, :] / 2.0
        return np.einsum("ntij,ntkj->ntki", rot, local) + center[:, :, None, :]


def _footprints(xy, lw, yaw, rot) -> np.ndarray:
    """Bottom footprint corners (N, T, 4, 2) using the full rotation projected to xy."""
    signs = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=np.float64)
    local = np.zeros((*yaw.shape, 4, 3))
    local[..., :2] = signs * lw[:, :, None, :] / 2.0
    world = np.einsum("ntij,ntkj->ntki", rot, local)
    return world[..., :2] + xy[:, :, None, :]


def _centerline_projection(center: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Heading of the closest centerline segment and signed lateral offset (left positive)."""
    a = center[:-1]
    b = center[1:]
    d = b - a
    seg_len2 = np.maximum((d * d).sum(1), 1e-12)
    u = np.clip(((p - a) * d).sum(1) / seg_len2, 0.0, 1.0)
    proj = a + u[:, None] * d
    dist = np.linalg.norm(p - proj, axis=1)
    k = int(np.argmin(dist))
    tangent = d[k] / np.sqrt(seg_len2[k])
    rel = p - proj[k]
    cross = tangent[0] * rel[1] - tangent[1] * rel[0]
    return float(np.arctan2(tangent[1], tangent[0])), float(cross)


__all__ = [
    "EGO_TRACK_ID",
    "GROUPS",
    "MapIndex",
    "SceneContext",
    "estimate_kinematics",
    "wrap_angle",
]
