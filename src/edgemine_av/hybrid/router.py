"""Evidence-aware hybrid query router.

The router combines the continuous symbolic score of the compiled query plan with visual
evidence from the front-center camera index. All weights are fixed constants chosen from the
design described below; none of them was tuned on validation labels.

Routing rules, applied per (track, timestamp):

1. Field-of-view gating. A track that the front camera cannot see (outside its field of view,
   or not recorded) keeps its pure symbolic score. It is never penalized for having no crop.
2. Prompt routing. Visual reranking runs only when the prompt carries a genuine appearance or
   state cue (color, lights, clothing, carried objects, emergency vehicles, signalers, gaze or
   interaction) or the symbolic compiler cannot express the prompt (coverage below 1). Prompts
   that are fully described by 3D geometry, kinematics, category and map relations return the
   exact symbolic-only score, so CLIP noise never touches them.
3. Conservative fusion on visual-cue prompts. Only tracks with a real camera crop are
   reranked. Tracks that are in view but were never cropped, and tracks whose normalized
   visual score is close to neutral (|v - 0.5| < AMBIGUOUS_BAND), keep their symbolic score.
   The fused score is a weighted geometric mean of the symbolic and visual scores, so a
   symbolic score of zero (wrong category or failed required predicate) is never promoted.
4. Scene-level prompts (the ego vehicle is the target) use the frame-level similarity as the
   visual evidence for the ego track.

Ablation switches: use_visual=False gives the symbolic-only system; use_router=False replaces
the evidence-aware rules with a plain fixed average of symbolic and visual scores;
use_map=False evaluates the symbolic plan on a scene without map fields (map predicates are
skipped by the compiler when map fields are unavailable).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edgemine_av.scene.context import SceneContext
from edgemine_av.symbolic.compiler import QueryPlan, compile_prompt, execute_plan
from edgemine_av.symbolic.predicates import TrackMask
from edgemine_av.vision.index import UNKNOWN, VisualIndex
from edgemine_av.vision.projection import CROP_VISIBLE, IN_FOV, OUT_OF_FOV
from edgemine_av.vision.retriever import fill_track_crops, minmax, nearest_eval_columns

# Fixed routing constants (not tuned on validation labels).
CUE_VISUAL_WEIGHT = 0.5  # visual weight when the prompt carries visual evidence
VERIFY_FLOOR = 0.6  # kept for config compatibility; non-cue prompts are no longer modified
AMBIGUOUS_BAND = 0.15  # |v - 0.5| below this counts as ambiguous visual evidence
PLAIN_VISUAL_WEIGHT = 0.5  # visual weight of the non-routed fixed fusion
FRAME_WEIGHT = 0.3  # weight of frame-level evidence for tracks in view without a crop
EPS = 1e-3

MAP_UNARY = frozenset(
    {
        "in_intersection",
        "near_intersection",
        "near_crosswalk",
        "off_road",
        "on_drivable_area",
        "at_stop_sign",
        "jaywalking",
        "bike_lane",
        "bus_lane",
    }
)
MAP_RELATIONS = frozenset({"in_same_lane_as"})


def plan_uses_map(plan: QueryPlan) -> bool:
    if any(u in MAP_UNARY for u in plan.unary_predicates):
        return True

    def walk(rels) -> bool:
        for r in rels:
            if r.predicate in MAP_RELATIONS or any(u in MAP_UNARY for u in r.related_unary):
                return True
            if walk(r.nested):
                return True
        return False

    return walk(plan.relations)


def strip_map_terms(plan: QueryPlan) -> QueryPlan:
    """Copy of a plan without map-dependent unary predicates and relations."""
    from copy import deepcopy

    out = deepcopy(plan)
    out.unary_predicates = [u for u in out.unary_predicates if u not in MAP_UNARY]

    def clean(rels):
        kept = []
        for r in rels:
            if r.predicate in MAP_RELATIONS:
                continue
            r.related_unary = [u for u in r.related_unary if u not in MAP_UNARY]
            r.nested = clean(r.nested)
            kept.append(r)
        return kept

    out.relations = clean(out.relations)
    return out


@dataclass
class RouterConfig:
    use_router: bool = True
    use_visual: bool = True
    use_map: bool = True
    cue_visual_weight: float = CUE_VISUAL_WEIGHT
    verify_floor: float = VERIFY_FLOOR
    plain_visual_weight: float = PLAIN_VISUAL_WEIGHT
    frame_weight: float = FRAME_WEIGHT
    ambiguous_band: float = AMBIGUOUS_BAND


def needs_visual_evidence(plan: QueryPlan) -> bool:
    return bool(plan.visual_cues) or plan.symbolic_coverage < 1.0


class HybridRouter:
    """Fuse symbolic and visual scores for one compiled prompt."""

    def __init__(self, index: VisualIndex | None, config: RouterConfig | None = None):
        self.index = index
        self.config = config or RouterConfig()

    # ------------------------------------------------------------------ symbolic
    def symbolic_mask(self, ctx: SceneContext, plan: QueryPlan) -> TrackMask:
        if not self.config.use_map:
            return execute_plan(ctx, strip_map_terms(plan))
        return execute_plan(ctx, plan)

    # ------------------------------------------------------------------ visual evidence
    def visual_evidence(
        self, ctx: SceneContext, text_emb: np.ndarray, plan: QueryPlan
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (visual (N, T) in [0, 1], visibility state (N, T), has_crop (N, T))."""
        idx = self.index
        n, t_n = ctx.present.shape
        if idx is None:
            nan = np.full((n, t_n), np.nan)
            return nan, np.full((n, t_n), UNKNOWN, dtype=np.int8), np.zeros((n, t_n), bool)
        ev = ctx.eval_indices
        ev_ts = ctx.timestamps_ns[ev]
        crop = idx.crop_similarity_arrays(ctx.log_id, ctx.track_ids, ev_ts, text_emb)
        has_crop_ev = np.isfinite(crop)
        state_ev, _ = idx.visibility_arrays(ctx.log_id, ctx.track_ids, ev_ts)
        filled = fill_track_crops(crop)
        frame_ts, frame_sims = idx.score_frames(ctx.log_id, text_emb)
        frame_by_eval = np.full(len(ev_ts), np.nan)
        f_index = {int(t): k for k, t in enumerate(frame_ts.tolist())}
        for k, t in enumerate(ev_ts.tolist()):
            if int(t) in f_index:
                frame_by_eval[k] = frame_sims[f_index[int(t)]]

        # Normalize crop and frame similarities separately to [0, 1] within this (log, prompt).
        crop_norm = minmax(filled)
        frame_norm = minmax(frame_by_eval)
        seen = np.isfinite(filled)
        vis_ev = np.where(seen, crop_norm, frame_norm[None, :])
        # Tracks in view but never cropped: frame evidence is weaker, pull it toward neutral.
        weak = ~seen & (state_ev == IN_FOV)
        vis_ev = np.where(
            weak, 0.5 + self.config.frame_weight * (frame_norm[None, :] - 0.5), vis_ev
        )
        if plan.target_is_ego:
            vis_ev = vis_ev.copy()
            vis_ev[0] = frame_norm
            state_ev = state_ev.copy()
            state_ev[0] = CROP_VISIBLE  # the scene is always "visible" to the front camera
            has_crop_ev = has_crop_ev.copy()
            has_crop_ev[0] = np.isfinite(frame_by_eval)

        cols = nearest_eval_columns(t_n)
        return vis_ev[:, cols], state_ev[:, cols], has_crop_ev[:, cols]

    # ------------------------------------------------------------------ fusion
    def fuse(
        self,
        symbolic: np.ndarray,
        visual: np.ndarray,
        state: np.ndarray,
        plan: QueryPlan,
        present: np.ndarray,
    ) -> np.ndarray:
        cfg = self.config
        s = np.clip(np.asarray(symbolic, dtype=np.float64), 0.0, 1.0)
        if not cfg.use_visual or self.index is None:
            return np.where(present, s, 0.0)
        v = np.asarray(visual, dtype=np.float64)
        known_v = np.isfinite(v)
        v = np.where(known_v, v, 0.5)
        # Visible to the camera: cropped, or in view. Unknown / out of view keeps symbolic.
        visible = known_v & (state != OUT_OF_FOV) & (state != UNKNOWN)
        if not cfg.use_router:
            w = cfg.plain_visual_weight
            fused = (1.0 - w) * s + w * v
        elif needs_visual_evidence(plan):
            w = cfg.cue_visual_weight
            fused = np.power(np.maximum(s, EPS), 1.0 - w) * np.power(np.maximum(v, EPS), w)
            # A symbolic score of zero means the category or a required predicate failed, so the
            # visual evidence cannot promote the candidate on its own.
            fused = np.where(s <= 0.0, 0.0, fused)
            # Conservative: rerank only tracks with a real crop and a decisive visual score.
            decisive = (state == CROP_VISIBLE) & (np.abs(v - 0.5) >= cfg.ambiguous_band)
            fused = np.where(decisive, fused, s)
        else:
            # Fully symbolic prompt: return the symbolic-only score unchanged.
            fused = s
        out = np.where(visible, fused, s)
        return np.where(present, np.clip(out, 0.0, 1.0), 0.0)

    def score(
        self,
        ctx: SceneContext,
        prompt: str,
        text_emb: np.ndarray | None = None,
        plan: QueryPlan | None = None,
    ) -> TrackMask:
        plan = plan or compile_prompt(prompt)
        sym = self.symbolic_mask(ctx, plan)
        if not self.config.use_visual or self.index is None or text_emb is None:
            score = np.where(ctx.present, sym.score, 0.0)
            return TrackMask.from_score(score, ctx.present)
        visual, state, _ = self.visual_evidence(ctx, text_emb, plan)
        fused = self.fuse(sym.score, visual, state, plan, ctx.present)
        return TrackMask.from_score(fused, ctx.present)


__all__ = [
    "HybridRouter",
    "RouterConfig",
    "needs_visual_evidence",
    "plan_uses_map",
    "strip_map_terms",
]
