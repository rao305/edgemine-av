"""Incident triage cards: schema, severity tiers, physics, camera fields and summaries."""

from __future__ import annotations

import json

import numpy as np
import pytest

from edgemine_av.mining import risk_miners as M
from edgemine_av.mining.risk_miners import MinedIncident
from edgemine_av.scene.synthetic import TrackSpec
from edgemine_av.symbolic.compiler import compile_and_execute
from edgemine_av.triage.cards import (
    CameraLookup,
    generate_triage_card,
    severity_tier,
)
from scene_fixtures import ego_straight, scene, times, vehicle, with_lateral_shift

FIELDS = {
    "clip_id",
    "log_id",
    "source",
    "event_type",
    "start_ns",
    "end_ns",
    "peak_ns",
    "duration_s",
    "severity",
    "severity_tier",
    "physics",
    "camera_visible",
    "peak_camera_frame",
    "peak_bbox_xyxy",
    "headline",
    "plain_english_summary",
    "triage_tags",
}
PHYSICS = {"min_ttc_s", "min_clearance_m", "ego_speed_mps", "peak_decel_mps2", "rel_speed_mps"}

KEYWORDS = {
    "cut_in": "moved laterally",
    "hard_brake": "decelerated sharply",
    "close_vru": "small clearance",
    "unprotected_turn": "turned across",
    "lane_change": "changed lanes",
    "low_ttc": "closing course",
}


def _speed_profile(n, v0, t_brake, decel, v_min=1.0):
    t = times(n)
    v = np.where(t < t_brake, v0, np.maximum(v0 - decel * (t - t_brake), v_min))
    x = np.concatenate([[0.0], np.cumsum(v[:-1]) * 0.1])
    return np.stack([x, np.zeros(n)], axis=1)


def _turning_ego(n, sign, speed=8.0):
    t = times(n)
    yaw = np.zeros(n)
    xy = np.zeros((n, 2))
    for k in range(1, n):
        if 4.0 <= t[k] < 8.0:
            yaw[k] = yaw[k - 1] + sign * (np.pi / 2) / 40
        else:
            yaw[k] = yaw[k - 1]
        xy[k] = xy[k - 1] + speed * 0.1 * np.array([np.cos(yaw[k]), np.sin(yaw[k])])
    return TrackSpec("EGO_VEHICLE", "EGO_VEHICLE", xy, yaw, (4.8, 2.0, 1.6))


def family_scenes():
    n = 100
    cut = with_lateral_shift(vehicle("cut", n, 25.0, 3.5, 8.0), 3.5, 0.0, 3.0, 2.0)
    ego_brake = TrackSpec(
        "EGO_VEHICLE", "EGO_VEHICLE", _speed_profile(n, 12.0, 4.0, 4.5), np.zeros(n), (4.8, 2, 1.6)
    )
    t = times(n)
    ped = TrackSpec(
        "ped",
        "PEDESTRIAN",
        np.stack([np.full(n, 25.0), -6.0 + 1.2 * t], axis=1),
        np.full(n, np.pi / 2),
        (0.7, 0.7, 1.7),
    )
    t120 = times(120)
    onc = TrackSpec(
        "onc",
        "REGULAR_VEHICLE",
        np.stack([80 - 10 * t120, np.full(120, 3.5)], axis=1),
        np.full(120, np.pi),
    )
    mover = with_lateral_shift(vehicle("mover", n, 10.0, 0.0, 10.0), 0.0, 3.5, 3.0, 2.0)
    return {
        "cut_in": (scene([ego_straight(n, 10.0), cut], n), M.mine_cut_ins),
        "hard_brake": (scene([ego_brake], n), M.mine_hard_brakes),
        "close_vru": (scene([ego_straight(n, 8.0), ped], n), M.mine_close_vrus),
        "unprotected_turn": (
            scene([_turning_ego(120, +1.0), onc], 120, intersection_x=(20, 60)),
            M.mine_unprotected_turns,
        ),
        "lane_change": (scene([ego_straight(n, 10.0, y=-3.5), mover], n), M.mine_lane_changes),
        "low_ttc": (
            scene([ego_straight(n, 10.0), vehicle("stopped", n, 45.0, 0.0, 0.0)], n),
            M.mine_low_ttc,
        ),
    }


@pytest.mark.parametrize("family", sorted(KEYWORDS))
def test_proactive_card_for_each_family(family):
    ctx, miner = family_scenes()[family]
    incidents = miner(ctx)
    assert incidents, family
    inc = incidents[0]
    card = generate_triage_card(ctx, inc)
    d = card.to_dict()
    assert set(d) >= FIELDS
    assert set(d["physics"]) == PHYSICS
    assert d["source"] == "proactive" and d["event_type"] == family
    assert d["start_ns"] <= d["peak_ns"] <= d["end_ns"]
    assert d["duration_s"] == pytest.approx((d["end_ns"] - d["start_ns"]) / 1e9, abs=1e-3)
    assert 0.0 <= d["severity"] <= 1.0
    assert d["severity_tier"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    assert d["severity"] == pytest.approx(inc.severity)
    assert d["headline"]
    summary = d["plain_english_summary"]
    assert KEYWORDS[family] in summary
    assert "Measured" in summary and f"{d['duration_s']:.1f} s" in summary
    assert d["physics"]["ego_speed_mps"] == inc.ego_speed_mps
    # no camera configured: nothing is claimed visible
    assert d["camera_visible"] is False
    assert d["peak_bbox_xyxy"] is None
    json.dumps(d)


def test_severity_tiers():
    assert severity_tier(0.0) == "LOW"
    assert severity_tier(0.34) == "LOW"
    assert severity_tier(0.35) == "MEDIUM"
    assert severity_tier(0.6) == "HIGH"
    assert severity_tier(0.8) == "CRITICAL"
    assert severity_tier(1.0) == "CRITICAL"
    assert severity_tier(1.5) == "CRITICAL"
    assert severity_tier(-0.2) == "LOW"


def test_physics_formatting_in_summary():
    ctx, miner = family_scenes()["low_ttc"]
    card = generate_triage_card(ctx, miner(ctx)[0])
    s = card.plain_english_summary
    assert "minimum time-to-collision" in s and " s," in s
    assert "minimum clearance" in s and " m" in s
    assert "ego speed up to" in s and "m/s" in s
    assert "-0.0" not in s


def test_query_card_from_retrieved_scores():
    n = 60
    ctx = scene(
        [
            ego_straight(n, 10.0),
            vehicle("lead", n, 30.0, 0.0, 10.0),
            vehicle("side", n, 5.0, 8.0, 10.0),
        ],
        n,
    )
    mask = compile_and_execute(ctx, "vehicle in front of ego vehicle")
    card = generate_triage_card(
        ctx, prompt="vehicle in front of ego vehicle", track_scores=mask.score
    )
    d = card.to_dict()
    assert set(d) >= FIELDS
    assert d["source"] == "query" and d["event_type"] == "query"
    assert d["prompt"] == "vehicle in front of ego vehicle"
    assert d["primary_track_id"] == "lead"
    assert "matched the query" in d["plain_english_summary"]
    assert "query-retrieved" in d["triage_tags"]
    assert d["start_ns"] <= d["peak_ns"] <= d["end_ns"]
    assert 0.0 <= d["severity"] <= 1.0


def test_query_card_without_match():
    n = 30
    ctx = scene([ego_straight(n, 10.0), vehicle("lead", n, 30.0, 0.0, 10.0)], n)
    scores = np.zeros(ctx.present.shape)
    card = generate_triage_card(ctx, prompt="a red bus", track_scores=scores)
    assert card.source == "query"
    assert "No object reached" in card.plain_english_summary
    assert "query-no-match" in card.triage_tags
    assert card.primary_track_id == "lead"


def test_generate_requires_inputs():
    n = 10
    ctx = scene([ego_straight(n)], n)
    with pytest.raises(ValueError):
        generate_triage_card(ctx)


def test_camera_fields_from_projection(tmp_path):
    """With calibration on disk, the card reports front-camera visibility and a projected box."""
    import pandas as pd

    n = 40
    ctx = scene([ego_straight(n, 10.0), vehicle("stopped", n, 35.0, 0.0, 0.0)], n)
    log_dir = tmp_path / ctx.log_id
    (log_dir / "calibration").mkdir(parents=True)
    cam_dir = log_dir / "sensors" / "cameras" / "ring_front_center"
    cam_dir.mkdir(parents=True)
    # camera looks along ego +x: z_cam = x_ego, x_cam = -y_ego, y_cam = -z_ego
    rot = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    # ego_SE3_cam rotation maps camera axes to ego axes, i.e. the inverse of the above
    r_ec = rot.T
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(r_ec).as_quat()  # x, y, z, w
    pd.DataFrame(
        {
            "sensor_name": ["ring_front_center"],
            "fx_px": [1000.0],
            "fy_px": [1000.0],
            "cx_px": [775.0],
            "cy_px": [1024.0],
            "width_px": [1550],
            "height_px": [2048],
        }
    ).to_feather(log_dir / "calibration" / "intrinsics.feather")
    pd.DataFrame(
        {
            "sensor_name": ["ring_front_center"],
            "qw": [q[3]],
            "qx": [q[0]],
            "qy": [q[1]],
            "qz": [q[2]],
            "tx_m": [1.5],
            "ty_m": [0.0],
            "tz_m": [1.5],
        }
    ).to_feather(log_dir / "calibration" / "egovehicle_SE3_sensor.feather")
    # ego poses: identity at every timestamp is not stored; write poses matching the scene
    yaw = ctx.yaw[0]
    poses = pd.DataFrame(
        {
            "timestamp_ns": ctx.timestamps_ns,
            "qw": np.cos(yaw / 2),
            "qx": 0.0,
            "qy": 0.0,
            "qz": np.sin(yaw / 2),
            "tx_m": ctx.x[0],
            "ty_m": ctx.y[0],
            "tz_m": ctx.z[0],
        }
    )
    poses.to_feather(log_dir / "city_SE3_egovehicle.feather")
    for ts in ctx.timestamps_ns[::2].tolist():
        (cam_dir / f"{ts}.jpg").write_bytes(b"")

    inc = M.mine_low_ttc(ctx)[0]
    cam = CameraLookup(log_dir=log_dir, log_id=ctx.log_id)
    card = generate_triage_card(ctx, inc, camera=cam)
    assert card.peak_camera_frame is not None and card.peak_camera_frame.endswith(".jpg")
    assert card.camera_visible is True
    box = card.peak_bbox_xyxy
    assert box is not None and len(box) == 4
    assert box[0] < box[2] and box[1] < box[3]
    assert "camera-visible" in card.triage_tags


def test_card_from_manual_incident_fields():
    n = 20
    ctx = scene([ego_straight(n), vehicle("v", n, 20.0, 0.0, 5.0)], n)
    ts = ctx.timestamps_ns
    inc = MinedIncident(
        log_id=ctx.log_id,
        family="cut_in",
        start_ns=int(ts[2]),
        end_ns=int(ts[12]),
        peak_ns=int(ts[7]),
        primary_track_id="v",
        severity=0.85,
        min_ttc_s=1.2,
        min_clearance_m=0.9,
        ego_speed_mps=9.0,
        peak_decel_mps2=3.5,
        rel_speed_mps=4.0,
    )
    card = generate_triage_card(ctx, inc)
    assert card.severity_tier == "CRITICAL"
    assert {"ttc-under-2s", "clearance-under-1.5m", "hard-deceleration"} <= set(card.triage_tags)
    assert "1.2 s" in card.plain_english_summary
