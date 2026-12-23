from pathlib import Path

import numpy as np
import pytest

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def log_id(i: int) -> str:
    """A 36-character log id, the length the official key parsing assumes."""
    return f"{i:08d}-0000-0000-0000-000000000000"


def make_frame(ts: int, objects, ego=(0.0, 0.0, 0.0)) -> dict:
    """objects: iterable of (track_id, (x, y, z), label) or (..., score)."""
    objects = list(objects)
    n = len(objects)
    return {
        "timestamp_ns": ts,
        "ego_translation_m": list(ego),
        "translation_m": np.array([o[1] for o in objects], dtype=float).reshape(n, 3),
        "size": np.ones((n, 3), dtype=np.float32),
        "yaw": np.zeros(n, dtype=np.float32),
        "label": np.array([o[2] for o in objects], dtype=np.int32),
        "name": np.array(
            ["REFERRED_OBJECT" if o[2] == 0 else "OTHER_OBJECT" for o in objects], dtype="<U31"
        ),
        "track_id": np.array([o[0] for o in objects], dtype=np.int32),
        "score": np.array([o[3] if len(o) > 3 else 1.0 for o in objects], dtype=np.float32),
    }


def temporal_frame(ts: int, positive: bool) -> dict:
    f = make_frame(ts, [])
    f["is_positive"] = positive
    return f


@pytest.fixture
def frame_factory():
    return make_frame
