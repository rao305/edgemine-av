"""Unit tests for the deterministic natural-language compiler."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from edgemine_av.symbolic.compiler import compile_prompt, execute_plan
from scene_fixtures import ego_straight, marked_tracks, scene, vehicle

TRAIN_PROMPTS = (
    Path(__file__).resolve().parents[1] / "data" / "refav" / "log_prompt_pairs_train.json"
)
N = 60


def plan_signature(prompt: str) -> str:
    return json.dumps(compile_prompt(prompt).to_dict(), sort_keys=True)


def test_deterministic_output():
    prompts = [
        "bicycle behind a bus",
        "vehicle changing lanes to the right",
        "pedestrian in front of a bicyclist who is to the left of a vehicle",
    ]
    for p in prompts:
        assert plan_signature(p) == plan_signature(p)


def test_unary_prompt():
    plan = compile_prompt("accelerating vehicle changing lanes to the right")
    assert plan.target_category == "VEHICLE"
    assert "accelerating" in plan.unary_predicates
    assert "changing_lanes_right" in plan.unary_predicates
    assert plan.relations == []


def test_relational_prompt():
    plan = compile_prompt("bicycle behind a bus")
    assert plan.target_category == "BICYCLE"
    assert len(plan.relations) == 1
    assert plan.relations[0].predicate == "behind"
    assert plan.relations[0].related_category == "BUS"


def test_ego_relative_prompt_with_distance():
    plan = compile_prompt("box truck braking in front of ego vehicle")
    assert plan.target_category == "BOX_TRUCK"
    assert "braking" in plan.unary_predicates
    assert plan.relations[0].predicate == "in_front_of"
    assert plan.relations[0].related_is_ego


def test_negated_prompt():
    plan = compile_prompt("pedestrian facing away from the ego vehicle")
    assert plan.relations[0].predicate == "facing"
    assert plan.relations[0].negated


def test_nested_relation_prompt():
    plan = compile_prompt("pedestrian in front of a bicyclist who is to the left of a vehicle")
    rel = plan.relations[0]
    assert rel.predicate == "in_front_of" and rel.related_category == "BICYCLIST"
    assert rel.nested and rel.nested[0].predicate == "left_of"
    assert rel.nested[0].related_category == "VEHICLE"


def test_visual_cue_prompt_lowers_coverage():
    plain = compile_prompt("vehicle turning right")
    visual = compile_prompt("vehicle with flashing brake lights")
    assert plain.symbolic_coverage == 1.0
    assert visual.visual_cues
    assert visual.symbolic_coverage < 1.0
    signaler = compile_prompt("ego vehicle passing official signaler")
    assert "traffic controller" in signaler.visual_cues
    assert signaler.symbolic_coverage < 1.0


def test_alternatives_and_counts():
    plan = compile_prompt(
        "motorcycle or pedestrian within 5 meters to the right of the ego vehicle"
    )
    assert set(plan.target_categories) == {"MOTORCYCLE", "PEDESTRIAN"}
    assert plan.relations[0].predicate == "right_of"
    assert plan.relations[0].distance_m == 5.0
    cones = compile_prompt("box truck near at least 3 construction cones")
    assert cones.relations[0].min_count == 3


def test_unknown_prompt_still_returns_plan():
    plan = compile_prompt("")
    assert plan.target_category == "ANY"
    assert execute_plan is not None


def test_execution_on_synthetic_scene():
    ctx = scene(
        [
            ego_straight(N, 8.0),
            vehicle("lead", N, 25.0, 0.0, 8.0),
            vehicle("bus", N, 45.0, 0.0, 8.0, category="BUS", size=(12.0, 2.5, 3.2)),
            vehicle("bike", N, 38.0, 0.0, 6.0, category="BICYCLIST", size=(1.8, 0.7, 1.7)),
            vehicle("parked", N, 30.0, 3.5, 0.0),
        ],
        N,
    )
    lead = execute_plan(ctx, compile_prompt("vehicle in front of ego vehicle"))
    assert "lead" in marked_tracks(ctx, lead)
    assert "EGO_VEHICLE" not in marked_tracks(ctx, lead)

    behind_bus = execute_plan(ctx, compile_prompt("bicycle behind a bus"))
    assert "bike" in marked_tracks(ctx, behind_bus)

    parked = execute_plan(ctx, compile_prompt("parked vehicle"))
    assert marked_tracks(ctx, parked) == {"parked"}

    ego = execute_plan(ctx, compile_prompt("ego vehicle"))
    assert marked_tracks(ctx, ego) == {"EGO_VEHICLE"}


def test_execution_is_deterministic():
    ctx = scene([ego_straight(N), vehicle("lead", N, 25.0, 0.0, 8.0)], N)
    a = execute_plan(ctx, compile_prompt("vehicle in front of ego vehicle"))
    b = execute_plan(ctx, compile_prompt("vehicle in front of ego vehicle"))
    assert np.array_equal(a.mask, b.mask) and np.array_equal(a.score, b.score)


@pytest.mark.real_data
@pytest.mark.skipif(not TRAIN_PROMPTS.exists(), reason="training prompts not downloaded")
def test_all_train_prompts_parse():
    pairs = json.loads(TRAIN_PROMPTS.read_text())
    prompts = sorted({p for v in pairs.values() for p in v})
    assert len(prompts) == 273
    for p in prompts:
        plan = compile_prompt(p)
        assert "parse error" not in " ".join(plan.notes), p
        assert plan.target_category
        assert 0.0 <= plan.symbolic_coverage <= 1.0
        again = compile_prompt(p)
        assert plan.to_dict() == again.to_dict()
