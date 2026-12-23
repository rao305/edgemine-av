"""Load Argoverse 2 sensor logs: cuboid tracks, ego poses, calibration and HD maps.

Expected layout per log (as stored on s3://argoverse/datasets/av2/sensor/<split>/<log_id>/):

    annotations.feather                      3D cuboids at 10 Hz, egovehicle frame
    city_SE3_egovehicle.feather              ego poses in the city frame
    calibration/intrinsics.feather           pinhole intrinsics per camera
    calibration/egovehicle_SE3_sensor.feather  sensor poses in the egovehicle frame
    map/log_map_archive_<log_id>____<city>.json  vector map (lane segments, crossings, drivable areas)
    map/<log_id>___img_Sim2_city.json        similarity transform for the raster map
    map/<log_id>_ground_height_surface____<city>.npy
    sensors/cameras/ring_front_center/<timestamp_ns>.jpg   20 Hz, 1550 x 2048 (portrait)

Coordinate frames follow the Argoverse convention: dst_SE3_src maps points from src to dst.
"""

from __future__ import annotations

import json
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from edgemine_av.geometry import SE3, yaw_from_matrix

FRONT_CAMERA = "ring_front_center"


def load_annotations(log_dir: str | Path) -> pd.DataFrame:
    """Read annotations.feather (cuboids in the egovehicle frame)."""
    return pd.read_feather(Path(log_dir) / "annotations.feather")


def load_ego_poses(log_dir: str | Path) -> pd.DataFrame:
    """Read city_SE3_egovehicle.feather sorted by timestamp."""
    df = pd.read_feather(Path(log_dir) / "city_SE3_egovehicle.feather")
    return df.sort_values("timestamp_ns").reset_index(drop=True)


class EgoPoseIndex:
    """Timestamp -> city_SE3_ego lookup with exact and nearest-neighbour access."""

    def __init__(self, poses: pd.DataFrame):
        poses = poses.sort_values("timestamp_ns")
        self.timestamps = poses["timestamp_ns"].to_numpy(dtype=np.int64)
        self._poses = {int(r.timestamp_ns): SE3.from_row(r) for r in poses.itertuples(index=False)}

    @classmethod
    def from_log_dir(cls, log_dir: str | Path) -> EgoPoseIndex:
        return cls(load_ego_poses(log_dir))

    def exact(self, timestamp_ns: int) -> SE3:
        return self._poses[int(timestamp_ns)]

    def nearest_timestamp(self, timestamp_ns: int) -> int:
        ts = self.timestamps
        i = bisect_left(ts.tolist(), int(timestamp_ns))
        if i == 0:
            return int(ts[0])
        if i >= len(ts):
            return int(ts[-1])
        before, after = int(ts[i - 1]), int(ts[i])
        return before if timestamp_ns - before <= after - timestamp_ns else after

    def nearest(self, timestamp_ns: int) -> SE3:
        """Pose at the pose timestamp closest to timestamp_ns (used for camera frames)."""
        return self._poses[self.nearest_timestamp(timestamp_ns)]


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole camera model. Argoverse stores undistorted images, so no distortion is applied."""

    name: str
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    ego_SE3_cam: SE3

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])


def load_camera_calibration(log_dir: str | Path, camera: str = FRONT_CAMERA) -> CameraCalibration:
    """Read intrinsics and extrinsics for one camera."""
    log_dir = Path(log_dir)
    intr = pd.read_feather(log_dir / "calibration" / "intrinsics.feather")
    extr = pd.read_feather(log_dir / "calibration" / "egovehicle_SE3_sensor.feather")
    i = intr[intr["sensor_name"] == camera]
    e = extr[extr["sensor_name"] == camera]
    if len(i) != 1 or len(e) != 1:
        raise KeyError(f"{camera} not found in calibration of {log_dir}")
    i, e = i.iloc[0], e.iloc[0]
    return CameraCalibration(
        name=camera,
        fx=float(i.fx_px),
        fy=float(i.fy_px),
        cx=float(i.cx_px),
        cy=float(i.cy_px),
        width=int(i.width_px),
        height=int(i.height_px),
        ego_SE3_cam=SE3.from_row(e),
    )


def project_ego_to_image(
    points_ego: np.ndarray, calib: CameraCalibration
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project (N, 3) egovehicle-frame points to pixels.

    Returns (uv, depth, valid) where depth is the camera-frame z and valid marks points
    in front of the camera (z > 0) that land inside the image.
    """
    pts = np.asarray(points_ego, dtype=np.float64).reshape(-1, 3)
    cam = calib.ego_SE3_cam.inverse().transform_from(pts)
    depth = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = calib.fx * cam[:, 0] / depth + calib.cx
        v = calib.fy * cam[:, 1] / depth + calib.cy
    uv = np.stack([u, v], axis=1)
    valid = (depth > 0) & (u >= 0) & (u < calib.width) & (v >= 0) & (v < calib.height)
    return uv, depth, valid


def cuboid_vertices_ego(row) -> np.ndarray:
    """Eight corners (8, 3) of a cuboid annotation row, in the egovehicle frame.

    Vertex order matches Argoverse: front face 0-3, back face 4-7.
    """
    unit = np.array(
        [
            [+1, +1, +1],
            [+1, -1, +1],
            [+1, -1, -1],
            [+1, +1, -1],
            [-1, +1, +1],
            [-1, -1, +1],
            [-1, -1, -1],
            [-1, +1, -1],
        ],
        dtype=np.float64,
    )
    dims = np.array([row.length_m, row.width_m, row.height_m], dtype=np.float64)
    ego_SE3_obj = SE3.from_row(row)
    return ego_SE3_obj.transform_from(unit * dims / 2.0)


def list_camera_frames(log_dir: str | Path, camera: str = FRONT_CAMERA) -> list[tuple[int, Path]]:
    """Return sorted (timestamp_ns, path) pairs for downloaded camera frames."""
    cam_dir = Path(log_dir) / "sensors" / "cameras" / camera
    if not cam_dir.is_dir():
        return []
    return sorted((int(p.stem), p) for p in cam_dir.glob("*.jpg"))


def nearest_camera_frame(
    frames: list[tuple[int, Path]], timestamp_ns: int
) -> tuple[int, Path] | None:
    """Camera frame whose timestamp is closest to a lidar timestamp."""
    if not frames:
        return None
    ts = [t for t, _ in frames]
    i = bisect_left(ts, int(timestamp_ns))
    cands = [j for j in (i - 1, i) if 0 <= j < len(frames)]
    j = min(cands, key=lambda k: abs(ts[k] - timestamp_ns))
    return frames[j]


@dataclass
class LaneSegment:
    id: int
    lane_type: str
    is_intersection: bool
    left_boundary: np.ndarray
    right_boundary: np.ndarray
    predecessors: list[int]
    successors: list[int]
    left_neighbor_id: int | None
    right_neighbor_id: int | None

    @property
    def polygon(self) -> Polygon:
        ring = np.vstack([self.left_boundary[:, :2], self.right_boundary[::-1, :2]])
        return Polygon(ring)


@dataclass
class VectorMap:
    """HD vector map for one log, in city coordinates."""

    lane_segments: dict[int, LaneSegment]
    pedestrian_crossings: dict[int, Polygon]
    drivable_areas: dict[int, Polygon]
    path: Path

    def drivable_area_union(self):
        from shapely.ops import unary_union

        return unary_union(list(self.drivable_areas.values()))


def _xyz(points: list[dict]) -> np.ndarray:
    return np.array([[p["x"], p["y"], p.get("z", 0.0)] for p in points], dtype=np.float64)


def find_map_archive(log_dir: str | Path) -> Path:
    matches = sorted((Path(log_dir) / "map").glob("log_map_archive_*.json"))
    if not matches:
        raise FileNotFoundError(f"no log_map_archive_*.json under {log_dir}/map")
    return matches[0]


def load_vector_map(log_dir: str | Path) -> VectorMap:
    """Read the vector map archive of a log."""
    path = find_map_archive(log_dir)
    with open(path) as f:
        raw = json.load(f)
    lanes = {}
    for key, ls in raw.get("lane_segments", {}).items():
        lanes[int(key)] = LaneSegment(
            id=int(ls["id"]),
            lane_type=str(ls["lane_type"]),
            is_intersection=bool(ls["is_intersection"]),
            left_boundary=_xyz(ls["left_lane_boundary"]),
            right_boundary=_xyz(ls["right_lane_boundary"]),
            predecessors=[int(x) for x in ls.get("predecessors", [])],
            successors=[int(x) for x in ls.get("successors", [])],
            left_neighbor_id=ls.get("left_neighbor_id"),
            right_neighbor_id=ls.get("right_neighbor_id"),
        )
    crossings = {}
    for key, pc in raw.get("pedestrian_crossings", {}).items():
        e1, e2 = _xyz(pc["edge1"]), _xyz(pc["edge2"])
        crossings[int(key)] = Polygon(np.vstack([e1[:, :2], e2[::-1, :2]]))
    areas = {}
    for key, da in raw.get("drivable_areas", {}).items():
        areas[int(key)] = Polygon(_xyz(da["area_boundary"])[:, :2])
    return VectorMap(lanes, crossings, areas, path)


def cuboid_yaw_city(row, city_SE3_ego: SE3) -> float:
    """Yaw of a cuboid in the city frame."""
    return yaw_from_matrix(city_SE3_ego.compose(SE3.from_row(row)).rotation)
