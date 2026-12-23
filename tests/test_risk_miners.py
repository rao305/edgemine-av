"""Synthetic positive and negative tests for the six proactive risk miners."""

from __future__ import annotations

import numpy as np

from edgemine_av.mining import risk_miners as M
from edgemine_av.scene.synthetic import TrackSpec
from scene_fixtures import ego_straight, scene, times, vehicle, with_lateral_shift


# ------------------------------------------------------------------ helpers
def _speed_profile(n: int, v0: float, t_brake: float, decel: float, v_min: float = 1.0):
    t = times(n)
    v = np.where(t < t_brake, v0, np.maximum(v0 - decel * (t - t_brake), v_min))
    x = np.concatenate([[0.0], np.cumsum(v[:-1]) * 0.1])
    return np.stack([x, np.zeros(n)], axis=1)


def _turning_ego(n: int, sign: float, speed: float = 8.0) -> TrackSpec:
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


def _families(incidents):
    return {i.family for i in incidents}


# ------------------------------------------------------------------ cut-in
def test_cut_in_positive_and_negative():
    n = 100
    cut = with_lateral_shift(vehicle("cut", n, 25.0, 3.5, 8.0), 3.5, 0.0, 3.0, 2.0)
    ctx = scene([ego_straight(n, 10.0), cut], n)
    hits = M.mine_cut_ins(ctx)
    assert [h.primary_track_id for h in hits] == ["cut"]
    h = hits[0]
    assert h.family == "cut_in" and 0.0 <= h.severity <= 1.0
    assert h.start_ns <= h.peak_ns <= h.end_ns
    assert h.min_clearance_m is not None and h.ego_speed_mps > 5
    assert h.related_track_ids == ["EGO_VEHICLE"]

    stay = vehicle("stay", n, 25.0, 3.5, 8.0)
    assert M.mine_cut_ins(scene([ego_straight(n, 10.0), stay], n)) == []
    # a vehicle cutting in behind the ego vehicle is not a cut-in ahead
    behind = with_lateral_shift(vehicle("behind", n, -30.0, 3.5, 12.0), 3.5, 0.0, 3.0, 2.0)
    assert M.mine_cut_ins(scene([ego_straight(n, 10.0), behind], n)) == []


def test_cut_in_severity_orders_closer_gap_higher():
    n = 100
    close = with_lateral_shift(vehicle("close", n, 16.0, 3.5, 8.5), 3.5, 0.0, 3.0, 2.0)
    far = with_lateral_shift(vehicle("far", n, 32.0, 3.5, 8.5), 3.5, 0.0, 3.0, 2.0)
    s_close = M.mine_cut_ins(scene([ego_straight(n, 10.0), close], n))
    s_far = M.mine_cut_ins(scene([ego_straight(n, 10.0), far], n))
    assert s_close and s_far
    assert s_close[0].severity > s_far[0].severity


# ------------------------------------------------------------------ hard brake
def test_hard_brake_positive_and_negative():
    n = 100
    ego = TrackSpec(
        "EGO_VEHICLE", "EGO_VEHICLE", _speed_profile(n, 12.0, 4.0, 4.5), np.zeros(n), (4.8, 2, 1.6)
    )
    hits = M.mine_hard_brakes(scene([ego], n))
    assert len(hits) == 1 and hits[0].primary_track_id == "EGO_VEHICLE"
    assert hits[0].peak_decel_mps2 == pytest_approx(4.5, 0.6)
    assert M.mine_hard_brakes(scene([ego_straight(n, 12.0)], n)) == []
    gentle = TrackSpec(
        "EGO_VEHICLE", "EGO_VEHICLE", _speed_profile(n, 12.0, 4.0, 1.0), np.zeros(n), (4.8, 2, 1.6)
    )
    assert M.mine_hard_brakes(scene([gentle], n)) == []


def pytest_approx(v, tol):
    class _A:
        def __eq__(self, other):
            return abs(other - v) <= tol

    return _A()


def test_hard_brake_severity_orders_stronger_higher():
    n = 100
    strong = TrackSpec(
        "EGO_VEHICLE", "EGO_VEHICLE", _speed_profile(n, 14.0, 4.0, 7.0), np.zeros(n), (4.8, 2, 1.6)
    )
    mild = TrackSpec(
        "EGO_VEHICLE",
        "EGO_VEHICLE",
        _speed_profile(n, 14.0, 4.0, 3.5, 1.0),
        np.zeros(n),
        (4.8, 2, 1.6),
    )
    a = M.mine_hard_brakes(scene([strong], n))
    b = M.mine_hard_brakes(scene([mild], n))
    assert a and b and a[0].severity > b[0].severity
    assert a[0].peak_decel_mps2 > b[0].peak_decel_mps2


# ------------------------------------------------------------------ close VRU
def _crossing_ped(n: int, x: float, y0: float, vy: float, name="ped") -> TrackSpec:
    t = times(n)
    xy = np.stack([np.full(n, x), y0 + vy * t], axis=1)
    return TrackSpec(
        name, "PEDESTRIAN", xy, np.full(n, np.pi / 2 if vy > 0 else -np.pi / 2), (0.7, 0.7, 1.7)
    )


def test_close_vru_positive_and_negative():
    n = 100
    ctx = scene([ego_straight(n, 8.0), _crossing_ped(n, 25.0, -6.0, 1.2)], n)
    hits = M.mine_close_vrus(ctx)
    assert [h.primary_track_id for h in hits] == ["ped"]
    assert hits[0].min_clearance_m is not None and hits[0].min_clearance_m < 2.5
    far = scene([ego_straight(n, 8.0), _crossing_ped(n, 25.0, 9.0, 0.0)], n)
    assert M.mine_close_vrus(far) == []
    # a vehicle passing close is not a VRU
    car = scene([ego_straight(n, 8.0), vehicle("car", n, 5.0, 3.0, 8.0)], n)
    assert M.mine_close_vrus(car) == []


def test_close_vru_severity_orders_closer_higher():
    n = 100

    # pedestrian walking parallel on the left, closer vs farther laterally
    def parallel(y):
        t = times(n)
        xy = np.stack([20 + 1.0 * t, np.full(n, y)], axis=1)
        return TrackSpec("ped", "PEDESTRIAN", xy, np.zeros(n), (0.7, 0.7, 1.7))

    a = M.mine_close_vrus(scene([ego_straight(n, 3.0), parallel(1.6)], n))
    b = M.mine_close_vrus(scene([ego_straight(n, 3.0), parallel(3.0)], n))
    assert a and b
    assert a[0].min_clearance_m < b[0].min_clearance_m
    assert a[0].severity > b[0].severity


# ------------------------------------------------------------------ unprotected turn
def test_unprotected_turn_positive_and_negative():
    n = 120
    ego = _turning_ego(n, +1.0)
    t = times(n)
    onc = TrackSpec(
        "onc",
        "REGULAR_VEHICLE",
        np.stack([80 - 10 * t, np.full(n, 3.5)], axis=1),
        np.full(n, np.pi),
    )
    hits = M.mine_unprotected_turns(scene([ego, onc], n, intersection_x=(20, 60)))
    assert len(hits) == 1
    assert hits[0].primary_track_id == "EGO_VEHICLE"
    assert hits[0].related_track_ids == ["onc"]
    assert 0 < hits[0].severity <= 1

    assert M.mine_unprotected_turns(scene([ego], n, intersection_x=(20, 60))) == []
    right = _turning_ego(n, -1.0)
    assert M.mine_unprotected_turns(scene([right, onc], n, intersection_x=(20, 60))) == []
    assert M.mine_unprotected_turns(scene([ego_straight(n, 8.0), onc], n)) == []


# ------------------------------------------------------------------ lane change
def test_lane_change_positive_and_negative():
    n = 100
    mover = with_lateral_shift(vehicle("mover", n, 10.0, 0.0, 10.0), 0.0, 3.5, 3.0, 2.0)
    hits = M.mine_lane_changes(scene([ego_straight(n, 10.0, y=-3.5), mover], n))
    assert [h.primary_track_id for h in hits] == ["mover"]
    assert hits[0].family == "lane_change"
    stay = vehicle("stay", n, 10.0, 0.0, 10.0)
    assert M.mine_lane_changes(scene([ego_straight(n, 10.0, y=-3.5), stay], n)) == []


def test_ego_lane_change_detected():
    n = 100
    ego = with_lateral_shift(ego_straight(n, 10.0), 0.0, 3.5, 3.0, 2.0)
    hits = M.mine_lane_changes(scene([ego], n))
    assert [h.primary_track_id for h in hits] == ["EGO_VEHICLE"]


# ------------------------------------------------------------------ low TTC
def test_low_ttc_positive_and_negative():
    n = 100
    # stopped vehicle ahead while ego approaches at 10 m/s
    stopped = vehicle("stopped", n, 45.0, 0.0, 0.0)
    hits = M.mine_low_ttc(scene([ego_straight(n, 10.0), stopped], n))
    assert [h.primary_track_id for h in hits] == ["stopped"]
    assert hits[0].min_ttc_s is not None and hits[0].min_ttc_s <= 3.0
    # lead vehicle matching ego speed: gap stays constant, no collision course within 3 s
    lead = vehicle("lead", n, 40.0, 0.0, 10.0)
    assert M.mine_low_ttc(scene([ego_straight(n, 10.0), lead], n)) == []
    # oncoming vehicle in the opposite lane does not share the ego path
    onc = vehicle("onc", n, 90.0, -3.5, 10.0, yaw=np.pi)
    assert M.mine_low_ttc(scene([ego_straight(n, 10.0), onc], n)) == []


def test_low_ttc_severity_orders_smaller_ttc_higher():
    n = 100
    near = vehicle("near", n, 25.0, 0.0, 0.0)
    far = vehicle("far", n, 38.0, 0.0, 0.0)
    a = M.mine_low_ttc(scene([ego_straight(n, 10.0), near], n))
    b = M.mine_low_ttc(scene([ego_straight(n, 10.0), far], n))
    assert a and b
    assert a[0].min_ttc_s <= b[0].min_ttc_s
    assert a[0].severity >= b[0].severity


def test_mine_all_returns_sorted_incidents():
    n = 100
    cut = with_lateral_shift(vehicle("cut", n, 25.0, 3.5, 8.0), 3.5, 0.0, 3.0, 2.0)
    res = M.mine_all(scene([ego_straight(n, 10.0), cut], n))
    assert res
    assert [r.start_ns for r in res] == sorted(r.start_ns for r in res)
    assert _families(res) <= set(M.FAMILIES)
    d = res[0].to_dict()
    assert {"log_id", "family", "start_ns", "end_ns", "peak_ns", "severity", "min_ttc_s"} <= set(d)
