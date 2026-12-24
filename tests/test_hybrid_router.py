"""Evidence-aware hybrid router: routing rules, field-of-view invariant, ablations."""

from __future__ import annotations

import numpy as np
import pytest

from edgemine_av.hybrid.router import (
    HybridRouter,
    RouterConfig,
    needs_visual_evidence,
    strip_map_terms,
)
from edgemine_av.symbolic.compiler import QueryPlan, compile_prompt
from edgemine_av.vision.index import UNKNOWN, VisualIndex
from edgemine_av.vision.projection import CROP_VISIBLE, IN_FOV, OUT_OF_FOV
from scene_fixtures import ego_straight, scene, vehicle

D = 8


def fuse(sym, vis, state, plan, config=None, present=None):
    router = HybridRouter(index=object(), config=config)  # fuse only checks index is not None
    sym = np.asarray(sym, dtype=np.float64).reshape(1, -1)
    vis = np.asarray(vis, dtype=np.float64).reshape(1, -1)
    state = np.asarray(state, dtype=np.int8).reshape(1, -1)
    present = np.ones_like(sym, dtype=bool) if present is None else present
    return router.fuse(sym, vis, state, plan, present)[0]


COMPLETE = QueryPlan(prompt="car turning left", target_category="REGULAR_VEHICLE")
CUES = QueryPlan(
    prompt="red car",
    target_category="REGULAR_VEHICLE",
    visual_cues=["color"],
    symbolic_coverage=0.8,
)


def test_needs_visual_evidence():
    assert not needs_visual_evidence(COMPLETE)
    assert needs_visual_evidence(CUES)
    partial = QueryPlan(prompt="x", target_category="ANY", symbolic_coverage=0.7)
    assert needs_visual_evidence(partial)


def test_out_of_fov_tracks_keep_symbolic_score():
    sym = [0.9, 0.3, 0.7, 0.0]
    vis = [0.0, 0.0, np.nan, 1.0]
    state = [OUT_OF_FOV, OUT_OF_FOV, UNKNOWN, OUT_OF_FOV]
    for plan in (COMPLETE, CUES):
        out = fuse(sym, vis, state, plan)
        np.testing.assert_allclose(out, sym)


def test_visual_cue_queries_rerank_with_visual_evidence():
    sym = [0.8, 0.8]
    vis = [0.95, 0.05]
    state = [CROP_VISIBLE, CROP_VISIBLE]
    cue_out = fuse(sym, vis, state, CUES)
    # agreement raises the score, disagreement lowers it
    assert cue_out[0] > 0.8
    assert cue_out[1] < 0.8
    assert cue_out[0] > cue_out[1]


def test_fully_symbolic_prompts_keep_exact_symbolic_score():
    sym = [0.9, 0.9, 0.4, 0.0]
    vis = [1.0, 0.0, 0.0, 1.0]
    state = [CROP_VISIBLE, CROP_VISIBLE, IN_FOV, CROP_VISIBLE]
    out = fuse(sym, vis, state, COMPLETE)
    np.testing.assert_array_equal(out, np.asarray(sym))


def test_cue_prompt_in_fov_without_crop_keeps_symbolic_score():
    out = fuse([0.9, 0.3], [0.0, 1.0], [IN_FOV, IN_FOV], CUES)
    np.testing.assert_array_equal(out, [0.9, 0.3])


def test_cue_prompt_with_ambiguous_visual_keeps_symbolic_score():
    band = RouterConfig().ambiguous_band
    out = fuse([0.9, 0.6], [0.5, 0.5 + band / 2], [CROP_VISIBLE, CROP_VISIBLE], CUES)
    np.testing.assert_array_equal(out, [0.9, 0.6])


def test_cue_prompt_never_promotes_zero_symbolic_score():
    out = fuse([0.0], [1.0], [CROP_VISIBLE], CUES)
    assert out[0] == 0.0


def test_low_coverage_prompt_uses_visual_evidence():
    partial = QueryPlan(prompt="x", target_category="ANY", symbolic_coverage=0.5)
    out = fuse([0.8], [0.05], [CROP_VISIBLE], partial)
    assert out[0] < 0.8


def test_ablation_use_visual_false_returns_symbolic():
    sym = [0.9, 0.4]
    out = fuse(sym, [0.0, 1.0], [CROP_VISIBLE] * 2, CUES, RouterConfig(use_visual=False))
    np.testing.assert_allclose(out, sym)


def test_ablation_use_router_false_is_plain_average():
    cfg = RouterConfig(use_router=False)
    out_cue = fuse([0.8], [0.2], [CROP_VISIBLE], CUES, cfg)
    out_ver = fuse([0.8], [0.2], [CROP_VISIBLE], COMPLETE, cfg)
    assert out_cue[0] == pytest.approx(0.5)
    assert out_ver[0] == pytest.approx(0.5)
    # the plain fusion ignores field of view only through visibility, out-of-view stays symbolic
    assert fuse([0.8], [0.2], [OUT_OF_FOV], CUES, cfg)[0] == pytest.approx(0.8)


def test_absent_entries_are_zero():
    present = np.array([[True, False]])
    out = fuse([0.9, 0.9], [0.9, 0.9], [CROP_VISIBLE] * 2, COMPLETE, present=present)
    assert out[1] == 0.0


def test_strip_map_terms_removes_map_predicates_only():
    plan = compile_prompt("vehicle in intersection")
    stripped = strip_map_terms(plan)
    assert "in_intersection" not in stripped.unary_predicates
    assert plan.target_category == stripped.target_category
    assert "in_intersection" in plan.unary_predicates  # original unchanged


def _index_for(ctx, crop_tracks, states, q, rng):
    log = ctx.log_id
    ev_ts = ctx.timestamps_ns[ctx.eval_indices]
    tracks, stamps, embs = [], [], []
    for tr, sign in crop_tracks.items():
        for ts in ev_ts.tolist():
            tracks.append(tr)
            stamps.append(ts)
            embs.append(sign * q + 0.02 * rng.normal(size=D))
    vis_tracks, vis_ts, vis_state = [], [], []
    for tr, st in states.items():
        for ts in ev_ts.tolist():
            vis_tracks.append(tr)
            vis_ts.append(ts)
            vis_state.append(st)
    return VisualIndex.from_arrays(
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
        vis_log=np.array([log] * len(vis_tracks)),
        vis_track=np.array(vis_tracks),
        vis_ts=np.array(vis_ts, dtype=np.int64),
        vis_state=np.array(vis_state, dtype=np.int8),
        vis_bbox=np.zeros((len(vis_tracks), 4), dtype=np.float32),
    )


def test_router_end_to_end_scene_and_determinism():
    n = 20
    ctx = scene(
        [
            ego_straight(n),
            vehicle("front", n, 20.0, 0.0, 0.0),
            vehicle("rear", n, -20.0, 0.0, 0.0),
        ],
        n,
    )
    rng = np.random.default_rng(3)
    q = rng.normal(size=D)
    q /= np.linalg.norm(q)
    idx = _index_for(
        ctx,
        {"front": -1.0},
        {"front": CROP_VISIBLE, "rear": OUT_OF_FOV},
        q,
        rng,
    )
    prompt = "vehicle behind ego vehicle"
    router = HybridRouter(idx)
    a = router.score(ctx, prompt, q)
    b = router.score(ctx, prompt, q)
    np.testing.assert_array_equal(a.score, b.score)
    sym = HybridRouter(idx, RouterConfig(use_visual=False)).score(ctx, prompt, q)
    ir = ctx.track_index("rear")
    # the rear vehicle is outside the front camera view, so its score is unchanged
    np.testing.assert_allclose(a.score[ir], sym.score[ir])
    assert sym.score[ir].max() > 0.5


def test_router_without_index_falls_back_to_symbolic():
    n = 10
    ctx = scene([ego_straight(n), vehicle("front", n, 20.0, 0.0, 0.0)], n)
    router = HybridRouter(None)
    out = router.score(ctx, "vehicle in front of ego vehicle", None)
    sym = router.symbolic_mask(ctx, compile_prompt("vehicle in front of ego vehicle"))
    np.testing.assert_allclose(out.score, sym.score)


def test_use_map_false_runs_without_map_fields():
    n = 10
    ctx = scene([ego_straight(n), vehicle("front", n, 20.0, 0.0, 0.0)], n, with_map=False)
    out = HybridRouter(None, RouterConfig(use_map=False)).score(ctx, "vehicle in intersection")
    assert out.score.shape == ctx.present.shape
