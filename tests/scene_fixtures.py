"""Builders for small synthetic scenes used by the CP1 unit tests."""

from __future__ import annotations

import numpy as np

from edgemine_av.scene.synthetic import MapSpec, TrackSpec, build_scene, straight

DT = 0.1


def times(n: int) -> np.ndarray:
    return np.arange(n) * DT


def ego_straight(n: int, speed: float = 10.0, y: float = 0.0, x0: float = 0.0) -> TrackSpec:
    t = times(n)
    return TrackSpec(
        "EGO_VEHICLE", "EGO_VEHICLE", straight(x0, y, speed, t), np.zeros(n), (4.8, 2.0, 1.6)
    )


def vehicle(
    track_id: str,
    n: int,
    x0: float,
    y: float,
    speed: float,
    category: str = "REGULAR_VEHICLE",
    yaw: float = 0.0,
    accel: float = 0.0,
    size=(4.6, 1.9, 1.6),
) -> TrackSpec:
    t = times(n)
    xy = straight(x0, y, speed, t, accel)
    if yaw != 0.0:  # drive along the heading direction
        d = np.stack([np.cos(yaw), np.sin(yaw)])
        s = speed * t + 0.5 * accel * t * t
        xy = np.stack([x0 + d[0] * s, y + d[1] * s], axis=1)
    return TrackSpec(track_id, category, xy, np.full(n, yaw), size)


def with_lateral_shift(
    spec: TrackSpec, y_from: float, y_to: float, t_start: float, duration: float
):
    """Move a track sideways from y_from to y_to between t_start and t_start + duration."""
    t = times(len(spec.yaw))
    f = np.clip((t - t_start) / duration, 0.0, 1.0)
    spec.xy = spec.xy.copy()
    spec.xy[:, 1] = y_from + (y_to - y_from) * f
    return spec


def scene(tracks, n: int, with_map: bool = True, **map_kwargs):
    return build_scene(tracks, n, MapSpec(**map_kwargs) if with_map else None)


def marked_tracks(ctx, tm) -> set[str]:
    return {ctx.track_ids[i] for i in np.flatnonzero(tm.mask.any(axis=1))}
