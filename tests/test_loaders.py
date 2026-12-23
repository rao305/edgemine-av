"""Loader schema checks, camera projection math, and optional real-data checks."""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import DATA_DIR, log_id
from edgemine_av.data import av2_loader as av2
from edgemine_av.data import refav_loader as refav
from edgemine_av.geometry import SE3


def write_feather(df: pd.DataFrame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_feather(path)


@pytest.fixture
def synthetic_log(tmp_path):
    log = tmp_path / "log"
    ann = pd.DataFrame(
        {
            "timestamp_ns": [100, 100, 200],
            "track_uuid": ["a", "b", "a"],
            "category": ["REGULAR_VEHICLE", "PEDESTRIAN", "REGULAR_VEHICLE"],
            "length_m": [4.0, 0.8, 4.0],
            "width_m": [2.0, 0.8, 2.0],
            "height_m": [1.5, 1.7, 1.5],
            "qw": [1.0, 1.0, 1.0],
            "qx": [0.0, 0.0, 0.0],
            "qy": [0.0, 0.0, 0.0],
            "qz": [0.0, 0.0, 0.0],
            "tx_m": [10.0, 5.0, 11.0],
            "ty_m": [0.0, 2.0, 0.0],
            "tz_m": [0.75, 0.85, 0.75],
            "num_interior_pts": [10, 5, 10],
        }
    )
    write_feather(ann, log / "annotations.feather")
    poses = pd.DataFrame(
        {
            "timestamp_ns": [100, 150, 200],
            "qw": [1.0, 1.0, 1.0],
            "qx": [0.0, 0.0, 0.0],
            "qy": [0.0, 0.0, 0.0],
            "qz": [0.0, 0.0, 0.0],
            "tx_m": [100.0, 101.0, 102.0],
            "ty_m": [0.0, 0.0, 0.0],
            "tz_m": [0.0, 0.0, 0.0],
        }
    )
    write_feather(poses, log / "city_SE3_egovehicle.feather")
    # Camera at (1, 0, 1.5) in the ego frame, looking along ego +x.
    # Camera axes: x right = -ego y, y down = -ego z, z forward = ego x.
    r = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=float)  # cam_R_ego
    ego_R_cam = r.T
    from scipy.spatial.transform import Rotation

    qx, qy, qz, qw = Rotation.from_matrix(ego_R_cam).as_quat()
    write_feather(
        pd.DataFrame(
            {
                "sensor_name": ["ring_front_center"],
                "qw": [qw],
                "qx": [qx],
                "qy": [qy],
                "qz": [qz],
                "tx_m": [1.0],
                "ty_m": [0.0],
                "tz_m": [1.5],
            }
        ),
        log / "calibration" / "egovehicle_SE3_sensor.feather",
    )
    write_feather(
        pd.DataFrame(
            {
                "sensor_name": ["ring_front_center"],
                "fx_px": [1000.0],
                "fy_px": [1000.0],
                "cx_px": [500.0],
                "cy_px": [400.0],
                "k1": [0.0],
                "k2": [0.0],
                "k3": [0.0],
                "height_px": np.array([800], dtype=np.uint16),
                "width_px": np.array([1000], dtype=np.uint16),
            }
        ),
        log / "calibration" / "intrinsics.feather",
    )
    map_json = {
        "lane_segments": {
            "1": {
                "id": 1,
                "is_intersection": False,
                "lane_type": "VEHICLE",
                "left_lane_boundary": [{"x": 0, "y": 2, "z": 0}, {"x": 10, "y": 2, "z": 0}],
                "right_lane_boundary": [{"x": 0, "y": -2, "z": 0}, {"x": 10, "y": -2, "z": 0}],
                "predecessors": [],
                "successors": [2],
                "left_neighbor_id": None,
                "right_neighbor_id": None,
            }
        },
        "pedestrian_crossings": {
            "5": {
                "edge1": [{"x": 12, "y": -2, "z": 0}, {"x": 12, "y": 2, "z": 0}],
                "edge2": [{"x": 15, "y": -2, "z": 0}, {"x": 15, "y": 2, "z": 0}],
            }
        },
        "drivable_areas": {
            "9": {
                "area_boundary": [
                    {"x": -5, "y": -5, "z": 0},
                    {"x": 20, "y": -5, "z": 0},
                    {"x": 20, "y": 5, "z": 0},
                    {"x": -5, "y": 5, "z": 0},
                ]
            }
        },
    }
    (log / "map").mkdir()
    (log / "map" / "log_map_archive_x____DTW_city_1.json").write_text(json.dumps(map_json))
    return log


def test_av2_loaders_read_synthetic_log(synthetic_log):
    ann = av2.load_annotations(synthetic_log)
    assert len(ann) == 3
    assert {"timestamp_ns", "track_uuid", "tx_m", "qw"} <= set(ann.columns)
    poses = av2.EgoPoseIndex.from_log_dir(synthetic_log)
    assert poses.exact(200).translation.tolist() == [102.0, 0.0, 0.0]
    assert poses.nearest_timestamp(160) == 150
    assert poses.nearest_timestamp(10) == 100
    cal = av2.load_camera_calibration(synthetic_log)
    assert (cal.width, cal.height) == (1000, 800)
    assert np.allclose(cal.K, [[1000, 0, 500], [0, 1000, 400], [0, 0, 1]])
    vm = av2.load_vector_map(synthetic_log)
    assert set(vm.lane_segments) == {1}
    assert vm.lane_segments[1].successors == [2]
    assert vm.lane_segments[1].polygon.area == pytest.approx(40.0)
    assert vm.pedestrian_crossings[5].area == pytest.approx(12.0)
    assert vm.drivable_area_union().area == pytest.approx(250.0)


def test_missing_camera_raises(synthetic_log):
    with pytest.raises(KeyError):
        av2.load_camera_calibration(synthetic_log, "ring_rear_left")


def test_projection_pinhole_center_and_offsets(synthetic_log):
    cal = av2.load_camera_calibration(synthetic_log)
    # Point straight ahead of the camera (camera at ego (1, 0, 1.5)) lands on the principal point.
    uv, depth, valid = av2.project_ego_to_image(np.array([[11.0, 0.0, 1.5]]), cal)
    assert np.allclose(uv[0], [500.0, 400.0])
    assert depth[0] == pytest.approx(10.0)
    assert valid[0]
    # 1 m to ego-left (+y) is 1 m to camera-left: u decreases by fx / depth.
    uv, _, _ = av2.project_ego_to_image(np.array([[11.0, 1.0, 1.5]]), cal)
    assert np.allclose(uv[0], [400.0, 400.0])
    # 2 m above the camera: v decreases by fy * 2 / depth.
    uv, _, _ = av2.project_ego_to_image(np.array([[11.0, 0.0, 3.5]]), cal)
    assert np.allclose(uv[0], [500.0, 200.0])


def test_projection_marks_behind_and_outside_invalid(synthetic_log):
    cal = av2.load_camera_calibration(synthetic_log)
    pts = np.array([[-5.0, 0.0, 1.5], [11.0, 9.0, 1.5], [11.0, 0.0, 1.5]])
    _, depth, valid = av2.project_ego_to_image(pts, cal)
    assert depth[0] < 0
    assert valid.tolist() == [False, False, True]


def test_cuboid_vertices_and_se3_inverse():
    row = pd.Series(
        dict(
            length_m=4.0,
            width_m=2.0,
            height_m=1.5,
            qw=1.0,
            qx=0.0,
            qy=0.0,
            qz=0.0,
            tx_m=10.0,
            ty_m=1.0,
            tz_m=0.75,
        )
    )
    v = av2.cuboid_vertices_ego(row)
    assert v.shape == (8, 3)
    assert np.allclose(v.min(axis=0), [8.0, 0.0, 0.0])
    assert np.allclose(v.max(axis=0), [12.0, 2.0, 1.5])
    t = SE3.from_quat_trans((0.5, 0.5, 0.5, 0.5), (1, 2, 3))
    pts = np.random.default_rng(0).normal(size=(5, 3))
    assert np.allclose(t.inverse().transform_from(t.transform_from(pts)), pts)


def test_camera_frame_lookup(tmp_path):
    cam = tmp_path / "sensors" / "cameras" / "ring_front_center"
    cam.mkdir(parents=True)
    for ts in (1000, 2000, 3000):
        (cam / f"{ts}.jpg").write_bytes(b"")
    frames = av2.list_camera_frames(tmp_path)
    assert [t for t, _ in frames] == [1000, 2000, 3000]
    assert av2.nearest_camera_frame(frames, 2400)[0] == 2000
    assert av2.nearest_camera_frame(frames, 2600)[0] == 3000
    assert av2.nearest_camera_frame([], 1) is None


def test_refav_pair_loading_and_labels(tmp_path):
    pairs = {log_id(0): ["prompt a", "prompt b"], log_id(1): ["prompt a", "prompt c"]}
    p = tmp_path / "log_prompt_pairs_val.json"
    p.write_text(json.dumps(pairs))
    loaded = refav.load_log_prompt_pairs(p)
    assert loaded == pairs
    assert refav.iter_pairs(loaded)[0] == (log_id(0), "prompt a")

    rows = []
    referred = {(log_id(0), "prompt a"), (log_id(1), "prompt c")}
    for lid, prompts in pairs.items():
        for pr in prompts:
            for ts in range(0, 120, 10):
                rows.append(
                    {
                        "log_id": lid,
                        "prompt": pr,
                        "track_uuid": "u1",
                        "mining_category": "REFERRED_OBJECT"
                        if (lid, pr) in referred and ts in (30, 40)
                        else "OTHER_OBJECT",
                        "timestamp_ns": ts,
                    }
                )
    ann = pd.DataFrame(rows)
    stats = refav.split_stats(loaded, ann)
    assert (stats.num_logs, stats.num_prompts, stats.num_pairs) == (2, 3, 4)
    assert (stats.num_positive_pairs, stats.num_negative_pairs) == (2, 2)
    pair = ann[(ann.log_id == log_id(0)) & (ann.prompt == "prompt a")]
    assert refav.evaluation_timestamps(pair.timestamp_ns.to_numpy()).tolist() == [0, 50, 100]
    assert refav.referred_timestamps(pair).tolist() == []  # 30 and 40 are not evaluation timestamps
    pair2 = pair.assign(
        mining_category=np.where(pair.timestamp_ns == 50, "REFERRED_OBJECT", pair.mining_category)
    )
    assert refav.referred_timestamps(pair2).tolist() == [50]


def test_refav_annotations_schema_check(tmp_path):
    pd.DataFrame({"log_id": ["x"]}).to_feather(tmp_path / "bad.feather")
    with pytest.raises(ValueError):
        refav.load_mining_annotations(tmp_path / "bad.feather")


# ---------------------------------------------------------------- real data (skipped in CI)

REFAV_DIR = DATA_DIR / "refav"
AV2_VAL = DATA_DIR / "av2" / "val"
real = pytest.mark.real_data


@real
@pytest.mark.skipif(
    not (REFAV_DIR / "scenario_mining_val_annotations.feather").exists(),
    reason="RefAV val annotations not downloaded",
)
def test_real_refav_val_counts():
    pairs = refav.load_log_prompt_pairs(REFAV_DIR / "log_prompt_pairs_val.json")
    ann = refav.load_mining_annotations(
        REFAV_DIR / "scenario_mining_val_annotations.feather",
        columns=["log_id", "prompt", "mining_category", "timestamp_ns"],
    )
    stats = refav.split_stats(pairs, ann)
    assert stats.num_logs == 150
    assert stats.num_pairs == 1500
    assert stats.num_prompts == 403
    assert stats.num_positive_pairs == 1054
    assert stats.num_negative_pairs == 446
    assert set(refav.iter_pairs(pairs)) == set(
        map(tuple, ann[["log_id", "prompt"]].drop_duplicates().values)
    )


def _first_real_log():
    if not AV2_VAL.is_dir():
        return None
    logs = sorted(p for p in AV2_VAL.iterdir() if (p / "annotations.feather").exists())
    return logs[0] if logs else None


@real
@pytest.mark.skipif(_first_real_log() is None, reason="AV2 sensor val logs not downloaded")
def test_real_av2_log_schemas_and_projection():
    log = _first_real_log()
    ann = av2.load_annotations(log)
    assert {"timestamp_ns", "track_uuid", "category", "length_m", "qw", "tx_m"} <= set(ann.columns)
    poses = av2.EgoPoseIndex.from_log_dir(log)
    lidar_ts = np.sort(ann.timestamp_ns.unique())
    assert set(lidar_ts.tolist()) <= set(poses.timestamps.tolist())
    cal = av2.load_camera_calibration(log)
    assert (cal.width, cal.height) == (1550, 2048)
    # The camera looks forward: a point 20 m ahead of ego projects near the image center.
    uv, depth, valid = av2.project_ego_to_image(np.array([[20.0, 0.0, 0.5]]), cal)
    assert depth[0] > 0 and valid[0]
    assert abs(uv[0, 0] - cal.cx) < 100
    vm = av2.load_vector_map(log)
    assert len(vm.lane_segments) > 0 and len(vm.drivable_areas) > 0

    frames = av2.list_camera_frames(log)
    if frames:
        from PIL import Image

        assert Image.open(frames[0][1]).size == (1550, 2048)
        # Camera frames may be a 2 Hz subset (nearest frame per evaluation timestamp), so
        # check the alignment against the nearest 2 Hz evaluation timestamp.
        eval_ts = lidar_ts[::5]
        mid = int(lidar_ts[len(lidar_ts) // 2])
        ref = int(eval_ts[np.argmin(np.abs(eval_ts - mid))])
        ct, _ = av2.nearest_camera_frame(frames, ref)
        assert abs(ct - ref) < 50_000_000
