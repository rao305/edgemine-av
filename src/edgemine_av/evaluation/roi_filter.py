"""Official RefAV ROI filtering and ambiguous ground-truth timestamps.

Mirrors av2.evaluation.scenario_mining.eval.filter_drivable_area and the is_positive
assignment in refAV.dataset_conversion.create_gt_pkl_file:

- An object is kept when at least one of its eight cuboid corners lies inside the map ROI
  (drivable area dilated by 5 m on a 10 cm raster).
- A ground-truth timestamp is positive when a referred object survives the 50 m range filter
  and the ROI filter, ambiguous (is_positive = None) when it had referred objects but none
  survived, and negative otherwise.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from pathlib import Path

import numpy as np

from edgemine_av.evaluation.metrics import MAX_RANGE_M, Sequences, _index_frame, filter_max_dist
from edgemine_av.scene.roi import RoiRaster, yaw_corners

REFERRED_OBJECT = 0

RoiLookup = Mapping[str, RoiRaster] | Callable[[str], RoiRaster]


def _log_id(seq_id) -> str:
    if isinstance(seq_id, tuple):
        return seq_id[0]
    return seq_id[2:38]


def load_roi_rasters(dataset_dir: str | Path, log_ids) -> dict[str, RoiRaster]:
    """Build the ROI raster of each requested log under a dataset split directory."""
    dataset_dir = Path(dataset_dir)
    return {lid: RoiRaster.from_log_dir(dataset_dir / lid) for lid in sorted(set(log_ids))}


def _lookup(rois: RoiLookup, log_id: str) -> RoiRaster:
    return rois[log_id] if isinstance(rois, Mapping) else rois(log_id)


def frame_roi_mask(frame: dict, roi: RoiRaster) -> np.ndarray:
    """Boolean mask of objects in a frame with at least one footprint corner inside the ROI."""
    n = len(frame["track_id"])
    if n == 0:
        return np.zeros(0, dtype=bool)
    corners = yaw_corners(frame["translation_m"][:, :2], frame["size"][:, :2], frame["yaw"])
    return roi.boxes_in_roi(corners)


def filter_roi(seqs: Sequences, rois: RoiLookup) -> Sequences:
    """Remove objects with no cuboid corner inside the map ROI of their log."""
    out = {}
    for k, frames in seqs.items():
        roi = _lookup(rois, _log_id(k))
        out[k] = [
            _index_frame(f, frame_roi_mask(f, roi)) if len(f["track_id"]) else dict(f)
            for f in frames
        ]
    return out


def _has_referred(frame: dict) -> bool:
    return len(frame["label"]) > 0 and bool(np.any(np.asarray(frame["label"]) == REFERRED_OBJECT))


def assign_is_positive(
    labels: Sequences, rois: RoiLookup | None = None, max_range_m: float = MAX_RANGE_M
) -> Sequences:
    """Return a copy of ground-truth sequences with is_positive set on every frame.

    The input frames are kept unfiltered; only the flag reflects the filtering, as in the
    official ground-truth conversion.
    """
    filtered = filter_max_dist(labels, max_range_m)
    if rois is not None:
        filtered = filter_roi(filtered, rois)
    out = {}
    for k, frames in labels.items():
        new = []
        for f, g in zip(frames, filtered[k], strict=True):
            h = deepcopy(f)
            if _has_referred(g):
                h["is_positive"] = True
            elif _has_referred(f):
                h["is_positive"] = None
            else:
                h["is_positive"] = False
            new.append(h)
        out[k] = new
    return out


def make_roi_filter(rois: RoiLookup) -> Callable[[Sequences], Sequences]:
    """ROI filter callable for metrics.evaluate(roi_filter=...)."""

    def _filter(seqs: Sequences) -> Sequences:
        return filter_roi(seqs, rois)

    return _filter
