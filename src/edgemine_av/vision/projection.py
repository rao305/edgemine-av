"""Project 3D tracks of a SceneContext onto the front-center camera.

Cuboid corners are taken in the city frame, moved into the egovehicle frame at the camera
timestamp (the nearest ego pose), then into the camera frame with the static extrinsic, and
projected with the pinhole intrinsics. Argoverse images are undistorted, so no distortion is
applied.

Each (track, timestamp) gets one visibility state:
- OUT_OF_FOV: the track is not annotated, is behind the camera, or its projected box does not
  overlap the image.
- IN_FOV: some part of the box is inside the image, but it is too small or too truncated to
  give a clean crop.
- CROP_VISIBLE: the box is mostly inside the image and large enough for a clean crop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edgemine_av.data.av2_loader import CameraCalibration
from edgemine_av.geometry import SE3
from edgemine_av.scene.context import SceneContext

OUT_OF_FOV = 0
IN_FOV = 1
CROP_VISIBLE = 2

MIN_CROP_SIDE_PX = 24.0
MIN_INSIDE_FRACTION = 0.8
CROP_PAD_FRACTION = 0.1


@dataclass
class CameraProjection:
    """Projected boxes for one camera frame. Arrays are (N,) or (N, 4) over tracks."""

    state: np.ndarray  # OUT_OF_FOV / IN_FOV / CROP_VISIBLE
    bbox: np.ndarray  # raw projected (x0, y0, x1, y1), may extend outside the image
    crop_bbox: np.ndarray  # padded and clipped box used for cropping
    depth: np.ndarray  # camera-frame depth of the cuboid center (inf when behind)


def project_points(
    points_city: np.ndarray, city_SE3_ego_cam: SE3, calib: CameraCalibration
) -> tuple[np.ndarray, np.ndarray]:
    """Project (..., 3) city-frame points; returns (uv (..., 2), depth (...))."""
    pts = np.asarray(points_city, dtype=np.float64)
    shape = pts.shape[:-1]
    ego = city_SE3_ego_cam.inverse().transform_from(pts.reshape(-1, 3))
    cam = calib.ego_SE3_cam.inverse().transform_from(ego)
    depth = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = calib.fx * cam[:, 0] / depth + calib.cx
        v = calib.fy * cam[:, 1] / depth + calib.cy
    return np.stack([u, v], axis=1).reshape(*shape, 2), depth.reshape(shape)


def project_tracks_to_camera(
    ctx: SceneContext,
    t: int,
    city_SE3_ego_cam: SE3,
    calib: CameraCalibration,
    corners_city: np.ndarray | None = None,
    max_range_m: float | None = 50.0,
    min_crop_side_px: float = MIN_CROP_SIDE_PX,
    min_inside_fraction: float = MIN_INSIDE_FRACTION,
) -> CameraProjection:
    """Project every track at time index t and classify its visibility in the camera."""
    corners = ctx.corners_3d()[:, t] if corners_city is None else corners_city
    uv, depth = project_points(corners, city_SE3_ego_cam, calib)  # (N, 8, 2), (N, 8)
    center = np.stack([ctx.x[:, t], ctx.y[:, t], ctx.z[:, t]], axis=1)
    _, center_depth = project_points(center, city_SE3_ego_cam, calib)

    present = ctx.present[:, t].copy()
    if max_range_m is not None:
        present &= ctx.dist_to_ego[:, t] <= max_range_m
    present[0] = False  # the ego vehicle carries the camera

    front = (depth > 0.5).all(axis=1)
    with np.errstate(invalid="ignore"):
        x0, y0 = np.nanmin(uv[..., 0], axis=1), np.nanmin(uv[..., 1], axis=1)
        x1, y1 = np.nanmax(uv[..., 0], axis=1), np.nanmax(uv[..., 1], axis=1)
    x0 = np.nan_to_num(x0, nan=0.0, posinf=0.0, neginf=0.0)
    x1 = np.nan_to_num(x1, nan=0.0, posinf=0.0, neginf=0.0)
    y0 = np.nan_to_num(y0, nan=0.0, posinf=0.0, neginf=0.0)
    y1 = np.nan_to_num(y1, nan=0.0, posinf=0.0, neginf=0.0)
    w = np.maximum(x1 - x0, 1e-6)
    h = np.maximum(y1 - y0, 1e-6)
    cx0, cx1 = np.maximum(x0, 0.0), np.minimum(x1, float(calib.width))
    cy0, cy1 = np.maximum(y0, 0.0), np.minimum(y1, float(calib.height))
    cw, ch = np.maximum(cx1 - cx0, 0.0), np.maximum(cy1 - cy0, 0.0)

    overlaps = present & front & (cw > 0) & (ch > 0)
    clean = (
        overlaps
        & (cw / w >= min_inside_fraction)
        & (ch / h >= min_inside_fraction)
        & (np.minimum(cw, ch) >= min_crop_side_px)
    )
    state = np.where(clean, CROP_VISIBLE, np.where(overlaps, IN_FOV, OUT_OF_FOV)).astype(np.int8)

    pad_x, pad_y = CROP_PAD_FRACTION * w, CROP_PAD_FRACTION * h
    crop = np.stack(
        [
            np.maximum(x0 - pad_x, 0.0),
            np.maximum(y0 - pad_y, 0.0),
            np.minimum(x1 + pad_x, float(calib.width)),
            np.minimum(y1 + pad_y, float(calib.height)),
        ],
        axis=1,
    )
    bbox = np.stack([x0, y0, x1, y1], axis=1)
    depth_out = np.where(center_depth > 0, center_depth, np.inf)
    return CameraProjection(state=state, bbox=bbox, crop_bbox=crop, depth=depth_out)
