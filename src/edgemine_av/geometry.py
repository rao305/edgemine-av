"""Small SE(3) helpers used by the dataset loaders (scalar-first quaternions)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def quat_to_matrix(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Rotation matrix for a scalar-first quaternion (Argoverse convention)."""
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    n = np.linalg.norm(q)
    if n == 0:
        raise ValueError("zero quaternion")
    w, x, y, z = q / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


@dataclass(frozen=True)
class SE3:
    """Rigid transform ``dst_SE3_src`` mapping points from ``src`` into ``dst``."""

    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def from_quat_trans(cls, quat_wxyz, trans_xyz) -> SE3:
        qw, qx, qy, qz = (float(v) for v in quat_wxyz)
        return cls(quat_to_matrix(qw, qx, qy, qz), np.asarray(trans_xyz, dtype=np.float64))

    @classmethod
    def from_row(cls, row) -> SE3:
        """Build from a feather row with qw, qx, qy, qz, tx_m, ty_m, tz_m columns."""
        return cls.from_quat_trans((row.qw, row.qx, row.qy, row.qz), (row.tx_m, row.ty_m, row.tz_m))

    @classmethod
    def identity(cls) -> SE3:
        return cls(np.eye(3), np.zeros(3))

    def transform_from(self, points: np.ndarray) -> np.ndarray:
        """Apply the transform to (..., 3) points given in the source frame."""
        pts = np.asarray(points, dtype=np.float64)
        return pts @ self.rotation.T + self.translation

    def inverse(self) -> SE3:
        rt = self.rotation.T
        return SE3(rt, -rt @ self.translation)

    def compose(self, other: SE3) -> SE3:
        """Return ``self * other`` (apply ``other`` first, then ``self``)."""
        return SE3(
            self.rotation @ other.rotation,
            self.rotation @ other.translation + self.translation,
        )

    def matrix(self) -> np.ndarray:
        m = np.eye(4)
        m[:3, :3] = self.rotation
        m[:3, 3] = self.translation
        return m


def yaw_from_matrix(rotation: np.ndarray) -> float:
    """Yaw (rotation about z), the first angle of the z-x-y intrinsic Euler decomposition.

    This is the convention used by the official RefAV ground-truth conversion.
    """
    from scipy.spatial.transform import Rotation

    return float(Rotation.from_matrix(np.asarray(rotation, dtype=np.float64)).as_euler("zxy")[0])
