"""Official RefAV region-of-interest (ROI) check.

The official scenario mining evaluation removes every cuboid that has no vertex inside the
map ROI. The ROI is the drivable area rasterized at 10 cm and dilated by 5 m with an L2
distance transform (av2.map.map_api.RoiMapLayer). This module reproduces that raster with
Pillow and SciPy so the official av2 package and OpenCV are not required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from edgemine_av.data.av2_loader import VectorMap, load_vector_map

ROI_RESOLUTION_M = 0.1
ROI_DILATION_M = 5.0

# Unit cube corners in Argoverse vertex order (front face 0-3, back face 4-7).
UNIT_CORNERS = np.array(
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


def cuboid_corners(translation: np.ndarray, size: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Corners (N, 8, 3) of N cuboids from centers, (l, w, h) sizes and (N, 3, 3) rotations."""
    translation = np.asarray(translation, dtype=np.float64).reshape(-1, 3)
    size = np.asarray(size, dtype=np.float64).reshape(-1, 3)
    local = UNIT_CORNERS[None, :, :] * size[:, None, :] / 2.0
    return (
        np.einsum("nij,nkj->nki", np.asarray(rotation, dtype=np.float64), local)
        + translation[:, None, :]
    )


def yaw_corners(translation_xy: np.ndarray, size_lw: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Four bottom corners (N, 4, 2) of yaw-only boxes, ordered front-left, front-right, back-right, back-left."""
    c = np.asarray(translation_xy, dtype=np.float64).reshape(-1, 2)
    lw = np.asarray(size_lw, dtype=np.float64).reshape(-1, 2) / 2.0
    yaw = np.asarray(yaw, dtype=np.float64).reshape(-1)
    signs = np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=np.float64)
    local = signs[None, :, :] * lw[:, None, :]
    cos, sin = np.cos(yaw), np.sin(yaw)
    rot = np.stack([np.stack([cos, -sin], -1), np.stack([sin, cos], -1)], -2)
    return np.einsum("nij,nkj->nki", rot, local) + c[:, None, :]


@dataclass
class RoiRaster:
    """Binary ROI grid with the official city-to-grid transform."""

    array: np.ndarray  # (H, W) uint8, 1 inside the ROI
    origin_xy: np.ndarray  # city coordinate of grid coordinate (0, 0)
    scale: float = 1.0 / ROI_RESOLUTION_M

    @classmethod
    def from_drivable_polygons(
        cls,
        polygons_xy: list[np.ndarray],
        dilation_m: float = ROI_DILATION_M,
        resolution_m: float = ROI_RESOLUTION_M,
    ) -> RoiRaster:
        if not polygons_xy:
            raise ValueError("at least one drivable area polygon is required")
        polys = [np.asarray(p, dtype=np.float64)[:, :2] for p in polygons_xy]
        xmin = math.floor(min(p[:, 0].min() for p in polys))
        ymin = math.floor(min(p[:, 1].min() for p in polys))
        xmax = math.ceil(max(p[:, 0].max() for p in polys))
        ymax = math.ceil(max(p[:, 1].max() for p in polys))
        scale = 1.0 / resolution_m
        img_h = int((ymax - ymin + 1) * scale)
        img_w = int((xmax - xmin + 1) * scale)
        origin = np.array([xmin, ymin], dtype=np.float64)

        mask_img = Image.new("L", size=(img_w, img_h), color=0)
        draw = ImageDraw.Draw(mask_img)
        for p in polys:
            grid = np.round((p - origin) * scale).astype(np.int32)
            draw.polygon([(int(x), int(y)) for x, y in grid], outline=1, fill=1)
        drivable = np.array(mask_img, dtype=np.uint8)

        # Distance from every pixel to the nearest drivable pixel, in grid units.
        dist = distance_transform_edt(1 - drivable)
        roi = (dist <= dilation_m / resolution_m).astype(np.uint8)
        return cls(array=roi, origin_xy=origin, scale=scale)

    @classmethod
    def from_vector_map(cls, vmap: VectorMap, **kwargs) -> RoiRaster:
        polys = [np.asarray(p.exterior.coords) for p in vmap.drivable_areas.values()]
        return cls.from_drivable_polygons(polys, **kwargs)

    @classmethod
    def from_log_dir(cls, log_dir: str | Path, **kwargs) -> RoiRaster:
        return cls.from_vector_map(load_vector_map(log_dir), **kwargs)

    def contains_points(self, points_xy: np.ndarray) -> np.ndarray:
        """True for points inside the ROI. Indexing truncates toward zero, as in the official code."""
        pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        grid = ((pts - self.origin_xy) * self.scale).astype(np.int64)
        h, w = self.array.shape
        valid = (grid[:, 0] >= 0) & (grid[:, 0] < w) & (grid[:, 1] >= 0) & (grid[:, 1] < h)
        out = np.zeros(len(pts), dtype=bool)
        out[valid] = self.array[grid[valid, 1], grid[valid, 0]] == 1
        return out

    def boxes_in_roi(self, corners_xy: np.ndarray) -> np.ndarray:
        """True for boxes with at least one corner inside the ROI. corners_xy: (N, K, 2) or (N, K, 3)."""
        corners = np.asarray(corners_xy, dtype=np.float64)
        if corners.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        k = corners.shape[1]
        inside = self.contains_points(corners[..., :2].reshape(-1, 2)).reshape(-1, k)
        return inside.any(axis=1)
