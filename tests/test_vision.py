"""Visual index storage, cosine scoring, visibility gating and the vision-only retriever."""

from __future__ import annotations

import numpy as np
import pytest

from edgemine_av.vision.index import UNKNOWN, VisualIndex, normalize_rows
from edgemine_av.vision.projection import (
    CROP_VISIBLE,
    IN_FOV,
    OUT_OF_FOV,
    project_points,
    project_tracks_to_camera,
)
from edgemine_av.vision.retriever import (
    VisionOnlyRetriever,
    fill_track_crops,
    minmax,
    nearest_eval_columns,
)
from edgemine_av.vision.text import TextEncoder
from scene_fixtures import ego_straight, scene, vehicle

LOG = "0a0a0a0a-0000-0000-0000-000000000000"
D = 8


def unit(v):
    return normalize_rows(np.asarray(v, dtype=np.float32).reshape(1, -1))[0]


def make_index(tmp_path=None) -> VisualIndex:
    rng = np.random.default_rng(0)
    ts = np.array([0, 500_000_000, 1_000_000_000], dtype=np.int64)
    frame_emb = rng.normal(size=(3, D))
    crops = [
        ("car_a", 0, [10, 10, 60, 60]),
        ("car_a", 500_000_000, [12, 10, 62, 60]),
        ("car_a", 1_000_000_000, [14, 10, 64, 60]),
        ("ped_b", 500_000_000, [100, 100, 130, 180]),
    ]
    crop_emb = rng.normal(size=(len(crops), D))
    vis = [
        ("car_a", 0, CROP_VISIBLE),
        ("car_a", 500_000_000, CROP_VISIBLE),
        ("car_a", 1_000_000_000, CROP_VISIBLE),
        ("ped_b", 500_000_000, CROP_VISIBLE),
        ("rear_c", 0, OUT_OF_FOV),
        ("rear_c", 500_000_000, OUT_OF_FOV),
        ("edge_d", 0, IN_FOV),
    ]
    return VisualIndex.from_arrays(
        frame_log=np.array([LOG] * 3),
        frame_ts=ts,
        frame_cam_ts=ts - 10_000_000,
        frame_file=np.array([f"{t}.jpg" for t in ts - 10_000_000]),
        frame_emb=frame_emb.astype(np.float16),
        crop_log=np.array([LOG] * len(crops)),
        crop_track=np.array([c[0] for c in crops]),
        crop_ts=np.array([c[1] for c in crops], dtype=np.int64),
        crop_bbox=np.array([c[2] for c in crops], dtype=np.float32),
        crop_emb=crop_emb.astype(np.float16),
        vis_log=np.array([LOG] * len(vis)),
        vis_track=np.array([v[0] for v in vis]),
        vis_ts=np.array([v[1] for v in vis], dtype=np.int64),
        vis_state=np.array([v[2] for v in vis], dtype=np.int8),
        vis_bbox=np.tile(np.array([1, 2, 30, 40], dtype=np.float32), (len(vis), 1)),
        prompt_text=np.array(["red car"]),
        prompt_emb=rng.normal(size=(1, D)).astype(np.float16),
        meta={"model": "synthetic"},
    )


def test_index_roundtrip_and_normalization(tmp_path):
    idx = make_index()
    idx.save(tmp_path)
    loaded = VisualIndex.load(tmp_path)
    assert loaded.meta["num_frames"] == 3
    assert loaded.meta["num_crops"] == 4
    assert loaded.dim == D
    np.testing.assert_allclose(np.linalg.norm(loaded.frame_emb, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(loaded.crop_emb, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(loaded.crop_emb, idx.crop_emb, atol=1e-3)
    assert loaded.prompt_embedding("red car") is not None
    assert loaded.prompt_embedding("missing prompt") is None
    assert loaded.logs == [LOG]


def test_score_frames_matches_cosine(tmp_path):
    idx = make_index()
    q = idx.frame_emb[1].copy()
    ts, scores = idx.score_frames(LOG, q)
    assert ts.tolist() == sorted(ts.tolist())
    assert int(np.argmax(scores)) == 1
    assert scores[1] == pytest.approx(1.0, abs=1e-5)
    assert np.all(scores <= 1.0 + 1e-5)
    ts_none, s_none = idx.score_frames("unknown-log", q)
    assert len(ts_none) == 0 and len(s_none) == 0


def test_score_tracks_pooling():
    idx = make_index()
    q = idx.crop_emb[3].copy()  # ped_b crop
    top = idx.score_tracks(LOG, q)
    assert set(top) == {"car_a", "ped_b"}
    assert top["ped_b"] == pytest.approx(1.0, abs=1e-5)
    mx = idx.score_tracks(LOG, q, pooling="max")
    mean = idx.score_tracks(LOG, q, pooling="mean")
    assert mx["car_a"] >= top["car_a"] >= mean["car_a"] - 1e-6


def test_visibility_lookup_and_dense_arrays():
    idx = make_index()
    assert idx.visibility(LOG, "car_a", 0) == CROP_VISIBLE
    assert idx.visibility(LOG, "rear_c", 0) == OUT_OF_FOV
    assert idx.visibility(LOG, "edge_d", 0) == IN_FOV
    assert idx.visibility(LOG, "nobody", 0) == UNKNOWN
    assert idx.visibility_bbox(LOG, "rear_c", 0) is None
    assert idx.visibility_bbox(LOG, "car_a", 0).tolist() == [1, 2, 30, 40]
    ts = np.array([0, 100_000_000, 500_000_000])
    state, bbox = idx.visibility_arrays(LOG, ["car_a", "rear_c", "edge_d"], ts)
    assert state.shape == (3, 3)
    assert state[1, 0] == OUT_OF_FOV
    assert state[0, 1] == UNKNOWN  # not an evaluation timestamp
    assert bbox.shape == (3, 3, 4)
    cam = idx.camera_frame(LOG, 500_000_000)
    assert cam is not None and cam[1].endswith(".jpg")


def test_crop_similarity_arrays_nan_without_crop():
    idx = make_index()
    q = idx.crop_emb[0]
    arr = idx.crop_similarity_arrays(LOG, ["car_a", "rear_c"], idx.frame_ts, q)
    assert np.isfinite(arr[0]).all()
    assert np.isnan(arr[1]).all()


def test_fill_track_crops_uses_nearest_in_time():
    crop = np.array([[0.1, np.nan, np.nan, 0.4, np.nan], [np.nan] * 5])
    filled = fill_track_crops(crop)
    np.testing.assert_allclose(filled[0], [0.1, 0.1, 0.4, 0.4, 0.4])
    assert np.isnan(filled[1]).all()


def test_minmax_and_nearest_eval_columns():
    out = minmax(np.array([0.2, 0.3, np.nan, 0.4]))
    np.testing.assert_allclose(out, [0.0, 0.5, 0.0, 1.0])
    cols = nearest_eval_columns(12)
    assert cols.tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2]
    assert nearest_eval_columns(3).tolist() == [0, 0, 0]


def test_text_encoder_cache_first():
    idx = make_index()
    enc = TextEncoder(idx)
    a = enc.encode("red car")
    b = enc.encode("red car")
    assert a is b or np.allclose(a, b)
    assert enc.model_calls == 0
    with pytest.raises(KeyError):
        enc.encode("not cached")


def _camera_setup():
    """A synthetic pinhole camera looking along +x of the ego frame."""
    from edgemine_av.data.av2_loader import CameraCalibration
    from edgemine_av.geometry import SE3

    # camera frame: z forward, x right, y down. Ego frame: x forward, y left, z up.
    rot = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    ego_SE3_cam = SE3(rot.T, np.array([1.5, 0.0, 1.5]))
    calib = CameraCalibration(
        "ring_front_center", 1000.0, 1000.0, 775.0, 1024.0, 1550, 2048, ego_SE3_cam
    )
    return calib


def test_projection_ahead_visible_behind_out_of_fov():
    from edgemine_av.geometry import SE3

    calib = _camera_setup()
    n = 20
    ctx = scene(
        [
            ego_straight(n),
            vehicle("ahead", n, 25.0, 0.0, 0.0),
            vehicle("behind", n, -25.0, 0.0, 0.0),
            vehicle("far_side", n, 5.0, 30.0, 0.0),
        ],
        n,
        with_map=False,
    )
    city_SE3_ego = SE3.identity()
    proj = project_tracks_to_camera(ctx, 0, city_SE3_ego, calib)
    ids = ctx.track_ids
    assert proj.state[ids.index("ahead")] == CROP_VISIBLE
    assert proj.state[ids.index("behind")] == OUT_OF_FOV
    assert proj.state[ids.index("far_side")] == OUT_OF_FOV
    assert proj.state[0] == OUT_OF_FOV  # ego carries the camera
    box = proj.crop_bbox[ids.index("ahead")]
    assert 0 <= box[0] < box[2] <= calib.width
    assert 0 <= box[1] < box[3] <= calib.height
    # the vehicle ahead is centered horizontally in the image
    assert abs((box[0] + box[2]) / 2 - calib.cx) < 40


def test_projection_range_limit_and_points():
    from edgemine_av.geometry import SE3

    calib = _camera_setup()
    n = 10
    ctx = scene([ego_straight(n), vehicle("far", n, 80.0, 0.0, 0.0)], n, with_map=False)
    proj = project_tracks_to_camera(ctx, 0, SE3.identity(), calib, max_range_m=50.0)
    assert proj.state[1] == OUT_OF_FOV
    uv, depth = project_points(np.array([[20.0, 0.0, 1.5]]), SE3.identity(), calib)
    assert depth[0] > 0
    assert abs(uv[0, 0] - calib.cx) < 1.0


def test_vision_only_retriever_ranks_matching_crop():
    n = 20
    ctx = scene(
        [ego_straight(n), vehicle("match", n, 20.0, 0.0, 0.0), vehicle("other", n, 20.0, 4.0, 0.0)],
        n,
        with_map=False,
    )
    log = ctx.log_id
    rng = np.random.default_rng(1)
    q = unit(rng.normal(size=D))
    ev_ts = ctx.timestamps_ns[ctx.eval_indices]
    tracks, stamps, embs = [], [], []
    for ts in ev_ts.tolist():
        tracks.append("match")
        stamps.append(ts)
        embs.append(q + 0.05 * rng.normal(size=D))
        tracks.append("other")
        stamps.append(ts)
        embs.append(-q + 0.05 * rng.normal(size=D))
    idx = VisualIndex.from_arrays(
        frame_log=np.array([log] * len(ev_ts)),
        frame_ts=ev_ts,
        frame_cam_ts=ev_ts,
        frame_file=np.array(["f.jpg"] * len(ev_ts)),
        frame_emb=rng.normal(size=(len(ev_ts), D)),
        crop_log=np.array([log] * len(tracks)),
        crop_track=np.array(tracks),
        crop_ts=np.array(stamps, dtype=np.int64),
        crop_bbox=np.zeros((len(tracks), 4), dtype=np.float32),
        crop_emb=np.array(embs),
        vis_log=np.array([log] * len(tracks)),
        vis_track=np.array(tracks),
        vis_ts=np.array(stamps, dtype=np.int64),
        vis_state=np.full(len(tracks), CROP_VISIBLE, dtype=np.int8),
        vis_bbox=np.zeros((len(tracks), 4), dtype=np.float32),
    )
    mask = VisionOnlyRetriever(idx).score(ctx, "a car", q)
    im, io = ctx.track_index("match"), ctx.track_index("other")
    assert mask.score[im].mean() > 0.9
    assert mask.score[io].mean() < 0.1
    assert mask.mask[im].all() and not mask.mask[io].any()
    assert np.all(mask.score[~ctx.present] == 0)
