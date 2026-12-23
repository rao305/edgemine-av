"""Local visual attribute index over front-center camera frames and projected object crops."""

from edgemine_av.vision.index import VisualIndex
from edgemine_av.vision.projection import (
    CROP_VISIBLE,
    IN_FOV,
    OUT_OF_FOV,
    project_tracks_to_camera,
)

__all__ = [
    "CROP_VISIBLE",
    "IN_FOV",
    "OUT_OF_FOV",
    "VisualIndex",
    "project_tracks_to_camera",
]
