"""Unit tests for SceneContext construction, the ROI filter and every predicate family."""

from __future__ import annotations

import numpy as np
import pytest

from edgemine_av.evaluation.metrics import evaluate
from edgemine_av.evaluation.roi_filter import assign_is_positive, filter_roi
from edgemine_av.scene.roi import RoiRaster, yaw_corners
from edgemine_av.symbolic import predicates as P
from scene_fixtures import ego_straight, marked_tracks, scene, times, vehicle, with_lateral_shift

N = 60


def base_scene():
    """Ego at 10 m/s; a lead vehicle ahead, a vehicle behind, a pedestrian to the left."""
    tracks = [
        ego_straight(N, 10.0),
        vehicle("lead", N, 25.0, 0.0, 10.0),
        vehicle("rear", N, -15.0, 0.0, 10.0),
        vehicle("left", N, 0.0, 5.0, 10.0),
        vehicle("ped", N, 1.0, 6.0, 10.0, category="PEDESTRIAN", size=(0.7, 0.7, 1.7)),
        vehicle("oncoming", N, 1.0, -6.0, 10.0),
    ]
    return scene(tracks, N)


# ------------------------------------------------------------------ categories
def test_category_aliases_and_groups():
    ctx = scene(
        [
            ego_straight(N),
            vehicle("car", N, 20, 0, 5),
            vehicle("truck", N, 30, 0, 5, category="BOX_TRUCK"),
            vehicle("bus", N, 40, 0, 5, category="SCHOOL_BUS"),
            vehicle("ped", N, 15, 5, 0, category="PEDESTRIAN"),
            vehicle("cyc", N, 18, 4, 3, category="BICYCLIST"),
            vehicle("cone", N, 22, 3, 0, category="CONSTRUCTION_CONE"),
        ],
        N,
    )
    assert marked_tracks(ctx, P.category(ctx, "car")) == {"car"}
    assert marked_tracks(ctx, P.category(ctx, "REGULAR_VEHICLE")) == {"car"}
    assert marked_tracks(ctx, P.category(ctx, "truck")) == {"truck"}
    assert marked_tracks(ctx, P.category(ctx, "bus")) == {"bus"}
    assert marked_tracks(ctx, P.category(ctx, "school bus".upper().replace(" ", "_"))) == {"bus"}
    assert marked_tracks(ctx, P.category(ctx, "VEHICLE")) == {"EGO_VEHICLE", "car", "truck", "bus"}
    assert marked_tracks(ctx, P.category(ctx, "VRU")) == {"ped", "cyc"}
    assert marked_tracks(ctx, P.category(ctx, "CONSTRUCTION")) == {"cone"}
    assert marked_tracks(ctx, P.category(ctx, "EGO_VEHICLE")) == {"EGO_VEHICLE"}
    assert marked_tracks(ctx, P.category(ctx, "ANY")) == set(ctx.track_ids)


# ------------------------------------------------------------------ motion
def test_moving_stopped_parked():
    ctx = scene(
        [
            ego_straight(N, 8.0),
            vehicle("moving", N, 20, 0, 8.0),
            vehicle("parked", N, 30, 3.5, 0.0),
        ],
        N,
    )
    assert marked_tracks(ctx, P.moving(ctx)) == {"EGO_VEHICLE", "moving"}
    assert marked_tracks(ctx, P.stopped(ctx)) == {"parked"}
    assert marked_tracks(ctx, P.parked(ctx)) == {"parked"}


def test_accelerating_and_braking():
    n = 80
    tracks = [
        ego_straight(n, 10.0),
        vehicle("speeding_up", n, 20, 0, 4.0, accel=1.5),
        vehicle("braking", n, 40, 3.5, 14.0, accel=-2.0),
        vehicle("hard", n, 60, -3.5, 16.0, accel=-4.5),
    ]
    ctx = scene(tracks, n)
    acc = marked_tracks(ctx, P.accelerating(ctx))
    assert "speeding_up" in acc and "braking" not in acc
    br = marked_tracks(ctx, P.braking(ctx))
    assert {"braking", "hard"} <= br and "speeding_up" not in br
    hb = marked_tracks(ctx, P.hard_braking(ctx))
    assert "hard" in hb and "braking" not in hb


def test_turning_left_and_right():
    n = 80
    t = times(n)

    def arc(sign):
        yaw = sign * np.clip((t - 2.0) / 4.0, 0, 1) * (np.pi / 2)
        xy = np.zeros((n, 2))
        for k in range(1, n):
            xy[k] = xy[k - 1] + 6.0 * DT_ * np.array([np.cos(yaw[k]), np.sin(yaw[k])])
        return xy, yaw

    DT_ = 0.1
    lxy, lyaw = arc(+1)
    rxy, ryaw = arc(-1)
    from edgemine_av.scene.synthetic import TrackSpec

    ctx = scene(
        [
            ego_straight(n, 6.0),
            TrackSpec("left_turner", "REGULAR_VEHICLE", lxy + [30, 20], lyaw),
            TrackSpec("right_turner", "REGULAR_VEHICLE", rxy + [30, -20], ryaw),
            vehicle("straight", n, 50, 0, 6.0),
        ],
        n,
    )
    assert marked_tracks(ctx, P.turning_left(ctx)) == {"left_turner"}
    assert marked_tracks(ctx, P.turning_right(ctx)) == {"right_turner"}
    assert marked_tracks(ctx, P.turning(ctx)) == {"left_turner", "right_turner"}


def test_reversing_fast_slow():
    ctx = scene(
        [
            ego_straight(N, 10.0),
            vehicle("reverse", N, 20, 3.5, -1.5),
            vehicle("fast", N, 30, -3.5, 20.0),
            vehicle("slow", N, 40, 0, 1.5),
        ],
        N,
    )
    assert "reverse" in marked_tracks(ctx, P.reversing(ctx))
    assert "fast" in marked_tracks(ctx, P.fast(ctx))
    assert "slow" not in marked_tracks(ctx, P.fast(ctx))
    assert "slow" in marked_tracks(ctx, P.slow(ctx))


def test_changing_lanes_direction():
    n = 80
    left = with_lateral_shift(vehicle("to_left", n, 20, 0.0, 10.0), 0.0, 3.5, 3.0, 2.0)
    right = with_lateral_shift(vehicle("to_right", n, 20, 0.0, 10.0), 0.0, -3.5, 3.0, 2.0)
    stay = vehicle("stay", n, 45, 0.0, 10.0)
    ctx = scene([ego_straight(n, 0.0, y=-3.5), left, right, stay], n)
    events = {(ctx.track_ids[i], d) for i, _, d in P.lane_change_events(ctx)}
    assert ("to_left", 1) in events
    assert ("to_right", -1) in events
    assert marked_tracks(ctx, P.changing_lanes_left(ctx)) == {"to_left"}
    assert marked_tracks(ctx, P.changing_lanes_right(ctx)) == {"to_right"}
    assert marked_tracks(ctx, P.changing_lanes(ctx)) == {"to_left", "to_right"}


# ------------------------------------------------------------------ map
def test_map_predicates():
    ctx = scene(
        [
            ego_straight(N, 8.0),
            vehicle("road", N, 20, 0, 8),
            vehicle("sidewalk", N, 20, 9.0, 0, category="PEDESTRIAN"),
            vehicle("crossing", N, 50, 1.0, 0, category="PEDESTRIAN"),
            vehicle("inter", N, 80, 0, 5),
        ],
        N,
        crosswalk_x=(48.0, 52.0),
        intersection_x=(75.0, 90.0),
    )
    on_road = marked_tracks(ctx, P.on_drivable_area(ctx))
    assert {"road", "EGO_VEHICLE", "crossing"} <= on_road and "sidewalk" not in on_road
    assert "sidewalk" in marked_tracks(ctx, P.off_road(ctx))
    assert "crossing" in marked_tracks(ctx, P.on_crosswalk(ctx))
    assert "crossing" in marked_tracks(ctx, P.near_crosswalk(ctx))
    assert "inter" in marked_tracks(ctx, P.in_intersection(ctx))
    assert "road" not in marked_tracks(ctx, P.in_intersection(ctx))
    assert P.in_roi(ctx).mask[0].all()


def test_lane_relations():
    ctx = scene(
        [
            ego_straight(N, 8.0),
            vehicle("ahead", N, 25, 0.3, 8),
            vehicle("beside", N, 5, 3.5, 8),
            vehicle("oncoming", N, 60, -7.0, 8, yaw=np.pi),
        ],
        N,
        lane_centers={10: 0.0, 11: 3.5, 9: -3.5, 8: -7.0},
        left_neighbor={10: 11, 11: None, 9: 10, 8: 9},
        right_neighbor={10: 9, 11: 10, 9: 8, 8: None},
        lane_direction={8: np.pi},
        drivable_y=(-9.0, 5.5),
    )
    cars = P.category(ctx, "VEHICLE")
    same = P.in_same_lane_as(ctx, P.category(ctx, "EGO_VEHICLE"), cars)
    assert same.mask[0].any()
    adj = P.in_adjacent_lane_of(
        ctx, P.category(ctx, "EGO_VEHICLE"), P.category(ctx, "REGULAR_VEHICLE")
    )
    assert adj.mask[0].any()
    opp = P.in_opposite_lane_of(ctx, cars, cars)
    assert "oncoming" in marked_tracks(ctx, opp)


def test_map_predicates_require_map():
    ctx = scene([ego_straight(N)], N, with_map=False)
    with pytest.raises(ValueError):
        P.on_drivable_area(ctx)


# ------------------------------------------------------------------ pairwise relations
def test_direction_relations():
    ctx = base_scene()
    ego = P.ego_mask(ctx)
    cars = P.category(ctx, "REGULAR_VEHICLE")
    assert "lead" in marked_tracks(ctx, P.in_front_of(ctx, cars, ego))
    assert "rear" in marked_tracks(ctx, P.behind(ctx, cars, ego))
    assert "left" in marked_tracks(ctx, P.left_of(ctx, cars, ego))
    assert "lead" not in marked_tracks(ctx, P.behind(ctx, cars, ego))
    right = vehicle("right", N, 0, -6.0, 10)
    ctx2 = scene([ego_straight(N), right], N)
    assert "right" in marked_tracks(
        ctx2, P.right_of(ctx2, P.category(ctx2, "REGULAR_VEHICLE"), P.ego_mask(ctx2))
    )


def test_near_distance_threshold():
    ctx = scene([ego_straight(N), vehicle("close", N, 8, 0, 10), vehicle("far", N, 60, 0, 10)], N)
    cars = P.category(ctx, "REGULAR_VEHICLE")
    near5 = marked_tracks(ctx, P.near(ctx, cars, P.ego_mask(ctx), 5.0))
    assert "close" in near5 and "far" not in near5
    near60 = marked_tracks(ctx, P.near(ctx, cars, P.ego_mask(ctx), 60.0))
    assert {"close", "far"} <= near60


def test_facing_and_heading_relations():
    ctx = scene(
        [
            ego_straight(N, 5.0),
            vehicle("facing_ego", N, 20, 0.0, 0.0, yaw=np.pi, category="PEDESTRIAN"),
            vehicle("away", N, 40, 0.0, 5.0, yaw=0.0, category="PEDESTRIAN"),
            vehicle("same", N, 15, 3.5, 5.0),
            vehicle("opp", N, 40, -3.5, 5.0, yaw=np.pi),
        ],
        N,
    )
    ego = P.ego_mask(ctx)
    peds = P.category(ctx, "PEDESTRIAN")
    facing = marked_tracks(ctx, P.facing(ctx, peds, ego))
    assert "facing_ego" in facing and "away" not in facing
    cars = P.category(ctx, "REGULAR_VEHICLE")
    assert "same" in marked_tracks(ctx, P.heading_same_direction(ctx, cars, ego))
    assert "opp" in marked_tracks(ctx, P.heading_opposite_direction(ctx, cars, ego))
    assert "opp" not in marked_tracks(ctx, P.heading_same_direction(ctx, cars, ego))


def test_approaching_following():
    ctx = scene(
        [
            ego_straight(N, 5.0),
            vehicle("catching", N, -20, 0, 12.0),
            vehicle("lead", N, 20, 0, 5.0),
            vehicle("leaving", N, 30, 3.5, 12.0),
        ],
        N,
    )
    cars = P.category(ctx, "REGULAR_VEHICLE")
    ego = P.ego_mask(ctx)
    appr = marked_tracks(ctx, P.approaching(ctx, cars, ego))
    assert "catching" in appr and "leaving" not in appr
    lead_mask = P.TrackMask.from_bool((np.array(ctx.track_ids) == "lead")[:, None] & ctx.present)
    foll = marked_tracks(ctx, P.following(ctx, P.category(ctx, "VEHICLE"), lead_mask))
    assert "EGO_VEHICLE" in foll
    followed = marked_tracks(ctx, P.being_followed_by(ctx, lead_mask, P.category(ctx, "VEHICLE")))
    assert "lead" in followed


def test_overtaking_crossing_cut_in():
    n = 80
    # faster car in the left lane passes a slower car
    ctx = scene(
        [
            ego_straight(n, 0.0, y=-7.0),
            vehicle("slow", n, 30, 0, 5.0),
            vehicle("passer", n, 10, 3.5, 12.0),
        ],
        n,
    )
    cars = P.category(ctx, "REGULAR_VEHICLE")
    assert "passer" in marked_tracks(ctx, P.overtaking(ctx, cars, cars))
    assert "slow" not in marked_tracks(ctx, P.overtaking(ctx, cars, cars))

    # pedestrian crossing in front of a moving car
    t = times(n)
    ped_xy = np.stack([np.full(n, 30.0), -6 + 1.5 * t], axis=1)
    from edgemine_av.scene.synthetic import TrackSpec

    ctx = scene(
        [
            ego_straight(n, 0.0, y=-7.0),
            vehicle("car", n, 0, 0, 6.0),
            TrackSpec("ped", "PEDESTRIAN", ped_xy, np.full(n, np.pi / 2), (0.7, 0.7, 1.7)),
        ],
        n,
    )
    crossed = P.crossing_path_of(
        ctx, P.category(ctx, "PEDESTRIAN"), P.category(ctx, "REGULAR_VEHICLE")
    )
    assert "ped" in marked_tracks(ctx, crossed)

    # vehicle cutting in front of ego from the left lane
    cut = with_lateral_shift(vehicle("cut", n, 25, 3.5, 8.0), 3.5, 0.0, 3.0, 2.0)
    ctx = scene([ego_straight(n, 10.0), cut, vehicle("other", n, 25, -3.5, 10.0)], n)
    cut_in = P.cutting_in_front_of(ctx, P.category(ctx, "REGULAR_VEHICLE"), P.ego_mask(ctx))
    assert marked_tracks(ctx, cut_in) == {"cut"}


# ------------------------------------------------------------------ ego-relative
def test_ego_relative_predicates():
    ctx = base_scene()
    objs = P.all_objects(ctx)
    assert "lead" in marked_tracks(ctx, P.in_front_of_ego(ctx, objs))
    assert "rear" in marked_tracks(ctx, P.behind_ego(ctx, objs))
    assert {"left", "ped"} <= marked_tracks(ctx, P.left_of_ego(ctx, objs))
    assert "oncoming" in marked_tracks(ctx, P.right_of_ego(ctx, objs))
    assert "EGO_VEHICLE" not in marked_tracks(ctx, P.in_front_of_ego(ctx, objs))
    facing = P.ego_facing(ctx, P.category(ctx, "PEDESTRIAN"))
    assert facing.mask.shape == ctx.present.shape


# ------------------------------------------------------------------ logical and temporal
def test_logical_combinators():
    ctx = base_scene()
    a = P.category(ctx, "REGULAR_VEHICLE")
    b = P.moving(ctx)
    assert np.array_equal(P.land(a, b).mask, a.mask & b.mask)
    assert np.array_equal(P.lor(a, b).mask, a.mask | b.mask)
    not_a = P.lnot(a, ctx.present)
    assert np.array_equal(not_a.mask, ~a.mask & ctx.present)
    assert np.array_equal((a & b).mask, (a.mask & b.mask))
    assert np.array_equal((a | b).mask, (a.mask | b.mask))


def test_temporal_combinators():
    m = np.zeros((2, 12), dtype=bool)
    m[0, 2:5] = True  # run of 3
    m[0, 8] = True  # run of 1
    m[1, 0:6] = True
    tm = P.TrackMask.from_bool(m)
    p = P.persists(tm, 3)
    assert p.mask[0].tolist() == [
        False,
        False,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert p.mask[1, :6].all() and not p.mask[1, 6:].any()
    ev = P.eventually(tm)
    assert ev.mask[0].all() and ev.mask[1].all()
    assert np.array_equal(P.at_any_time(tm).mask, ev.mask)
    w = P.near_time_window(tm, 1)
    assert w.mask[0].tolist() == [
        False,
        True,
        True,
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        False,
        False,
    ]
    empty = P.eventually(P.TrackMask.from_bool(np.zeros((1, 4), dtype=bool)))
    assert not empty.mask.any()


def test_count_related():
    ctx = scene(
        [
            ego_straight(N),
            vehicle("target", N, 20, 0, 5),
            vehicle("c1", N, 24, 3.0, 0, category="CONSTRUCTION_CONE", size=(0.4, 0.4, 0.8)),
            vehicle("c2", N, 22, -3.0, 0, category="CONSTRUCTION_CONE", size=(0.4, 0.4, 0.8)),
            vehicle("c3", N, 18, 3.0, 0, category="CONSTRUCTION_CONE", size=(0.4, 0.4, 0.8)),
            vehicle("solo", N, 60, 0, 5),
        ],
        N,
    )
    cars = P.category(ctx, "REGULAR_VEHICLE")
    cones = P.category(ctx, "CONSTRUCTION_CONE")
    three = P.count_related(ctx, cars, cones, P.near, 3, dist_m=6.0)
    assert "target" in marked_tracks(ctx, three)
    assert "solo" not in marked_tracks(ctx, three)
    four = P.count_related(ctx, cars, cones, P.near, 4, dist_m=6.0)
    assert "target" not in marked_tracks(ctx, four)


def test_scores_are_bounded_and_consistent():
    ctx = base_scene()
    for tm in (P.moving(ctx), P.near(ctx, P.all_objects(ctx), P.ego_mask(ctx), 10.0)):
        assert tm.score.min() >= 0.0 and tm.score.max() <= 1.0
        assert np.array_equal(tm.mask, tm.score >= 0.5)
        assert not tm.mask[~ctx.present].any()


# ------------------------------------------------------------------ ROI filter (gate G5)
def test_roi_raster_square_dilation():
    # Two separated drivable squares inside a larger bounding box so dilation is tested inside grid bounds.
    a = np.array([[0, 0], [20, 0], [20, 20], [0, 20], [0, 0]], dtype=float)
    b = np.array([[40, 40], [60, 40], [60, 60], [40, 60], [40, 40]], dtype=float)
    roi = RoiRaster.from_drivable_polygons([a, b])
    pts = np.array([[10, 10], [24.5, 10], [26.0, 10], [10, 24.5], [30, 30], [22, 22]])
    inside = roi.contains_points(pts)
    assert inside[0] and inside[1] and not inside[2] and inside[3] and not inside[4]
    # (22, 22) is 2*sqrt(2) = 2.83 m from corner (20, 20), inside the 5 m L2 dilation.
    assert inside[5]


def test_roi_boxes_any_corner():
    a = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], dtype=float)
    b = np.array([[50, 50], [60, 50], [60, 60], [50, 60]], dtype=float)
    roi = RoiRaster.from_drivable_polygons([a, b])
    # Center at x=26.5 with length 4 has back corner at 24.5 (inside 5 m dilation of x=20).
    centers = np.array([[10, 10], [26.5, 10], [35, 35]])
    corners = yaw_corners(centers, np.tile([4.0, 2.0], (3, 1)), np.zeros(3))
    assert roi.boxes_in_roi(corners).tolist() == [True, True, False]


def _frame(ts, objs, ego=(0.0, 0.0, 0.0)):
    n = len(objs)
    return {
        "timestamp_ns": ts,
        "ego_translation_m": list(ego),
        "translation_m": np.array([o[1] for o in objs], dtype=float).reshape(n, 3),
        "size": np.tile([4.0, 2.0, 1.5], (n, 1)),
        "yaw": np.zeros(n),
        "label": np.array([o[2] for o in objs], dtype=np.int32),
        "name": np.array(["REFERRED_OBJECT" if o[2] == 0 else "OTHER_OBJECT" for o in objs]),
        "track_id": np.array([o[0] for o in objs], dtype=np.int32),
        "score": np.ones(n),
    }


def test_roi_filter_and_ambiguous_timestamps():
    square = np.array([[-50, -10], [50, -10], [50, 10], [-50, 10]], dtype=float)
    roi = RoiRaster.from_drivable_polygons([square])
    key = ("0" * 8 + "-0000-0000-0000-000000000000", "prompt")
    labels = {
        key: [
            _frame(0, [(1, (5, 0, 0), 0), (2, (6, 30, 0), 2)]),  # referred inside ROI -> True
            _frame(1, [(1, (5, 30, 0), 0)]),  # referred outside ROI -> ambiguous
            _frame(2, [(2, (6, 0, 0), 2)]),  # no referred -> False
            _frame(3, [(1, (80, 0, 0), 0)]),  # referred beyond 50 m -> ambiguous
        ]
    }
    filtered = filter_roi(labels, {key[0]: roi})
    assert filtered[key][0]["track_id"].tolist() == [1]
    flagged = assign_is_positive(labels, {key[0]: roi})
    assert [f["is_positive"] for f in flagged[key]] == [True, None, False, None]
    # original frames are not pruned
    assert len(flagged[key][0]["track_id"]) == 2

    preds = {key: [dict(f, score=np.ones(len(f["track_id"]))) for f in labels[key]]}
    res = evaluate(preds, flagged, roi_filter=lambda s: filter_roi(s, {key[0]: roi}))
    assert res.timestamp_ba == pytest.approx(100.0)
