"""Deterministic, zero-API natural-language compiler from RefAV-style prompts to query plans.

The grammar was written from the RefAV training prompts and general driving English. It is a
phrase-level parser that walks the prompt from left to right:

1. Normalize the prompt (lowercase, spelling variants, plural nouns, "pedestrian crossing"
   rewritten to "crosswalk" when it names the place rather than the action).
2. Find category noun phrases ("box truck", "ego vehicle", "construction cone", ...). The first
   noun phrase is the referred (target) category. Alternatives joined by "or" are merged.
3. Split the text into gaps between noun phrases. The words before a relational phrase in a gap
   modify the noun phrase before the gap; the relational phrase links an owner noun phrase to
   the noun phrase after the gap.
4. Ownership: a relation normally belongs to the noun phrase right before it. Relative clauses
   ("that has", "that is", "who is") attach to the noun phrase that opened the clause, and a
   trailing possessive or side phrase ("to its right", "on the left side") describes where the
   related object is relative to the owner.
5. Visual-only modifiers (lights, colors, clothing, carried objects, traffic controllers) are
   recorded in visual_cues, and symbolic_coverage drops so a later evidence-aware router knows
   when camera evidence can add information.

execute_plan turns a QueryPlan into a TrackMask of referred objects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from edgemine_av.scene.context import SceneContext
from edgemine_av.symbolic import predicates as P
from edgemine_av.symbolic.predicates import TrackMask

EGO = "EGO_VEHICLE"

# ------------------------------------------------------------------ lexicons
CATEGORY_PHRASES: list[tuple[str, str]] = [
    ("ego vehicle", EGO),
    ("ego-vehicle", EGO),
    ("passenger vehicle", "REGULAR_VEHICLE"),
    ("regular vehicle", "REGULAR_VEHICLE"),
    ("car", "REGULAR_VEHICLE"),
    ("box truck", "BOX_TRUCK"),
    ("delivery truck", "BOX_TRUCK"),
    ("semi truck", "SEMI_TRUCK"),
    ("truck cab", "TRUCK_CAB"),
    ("large vehicle", "LARGE_VEHICLE"),
    ("truck", "TRUCK"),
    ("school bus", "SCHOOL_BUS"),
    ("articulated bus", "ARTICULATED_BUS"),
    ("city bus", "CITY_BUS"),
    ("bus", "BUS"),
    ("railed vehicle", "RAILED_VEHICLE"),
    ("vehicle", "VEHICLE"),
    ("traffic", "VEHICLE"),
    ("pedestrian", "PEDESTRIAN"),
    ("people", "PEDESTRIAN"),
    ("person", "PEDESTRIAN"),
    ("bicyclist", "BICYCLIST"),
    ("cyclist", "BICYCLIST"),
    ("bicycle", "BICYCLE"),
    ("bike", "BICYCLE"),
    ("motorcyclist", "MOTORCYCLIST"),
    ("motorcycle", "MOTORCYCLE"),
    ("stroller", "STROLLER"),
    ("wheelchair user", "WHEELCHAIR"),
    ("wheelchair", "WHEELCHAIR"),
    ("wheeled device", "WHEELED_DEVICE"),
    ("golf cart", "WHEELED_DEVICE"),
    ("segway", "WHEELED_DEVICE"),
    ("bollard", "BOLLARD"),
    ("construction cone", "CONSTRUCTION_CONE"),
    ("traffic cone", "CONSTRUCTION_CONE"),
    ("cone", "CONSTRUCTION_CONE"),
    ("construction barrel", "CONSTRUCTION_BARREL"),
    ("construction barrier", "CONSTRUCTION_BARREL"),
    ("barrel", "CONSTRUCTION_BARREL"),
    ("barrier", "CONSTRUCTION_BARREL"),
    ("construction indicator", "CONSTRUCTION"),
    ("construction item", "CONSTRUCTION"),
    ("message board trailer", "MESSAGE_BOARD_TRAILER"),
    ("stop sign", "STOP_SIGN"),
    ("dog", "DOG"),
    ("animal", "ANIMAL"),
    ("object", "ANY"),
    ("objects", "ANY"),
]

VISUAL_CUES: list[tuple[str, str]] = [
    ("brake light", "brake lights"),
    ("brake lights", "brake lights"),
    ("blinker", "blinker"),
    ("turn signal", "turn signal"),
    ("flashing", "flashing"),
    ("hazard lights", "hazard lights"),
    ("carrying", "carrying"),
    ("wearing", "wearing"),
    ("door open", "door open"),
    ("open door", "door open"),
    ("police", "police"),
    ("ambulance", "ambulance"),
    ("official signaler", "traffic controller"),
    ("traffic controller", "traffic controller"),
    ("traffic officer", "traffic controller"),
    ("umbrella", "umbrella"),
    ("conversing", "interaction"),
    ("watching", "gaze"),
]
COLOR_WORDS = ("red", "white", "blue", "black", "yellow", "green", "silver", "gray")

# Unary modifiers: (regex, predicate). Alternatives within one pattern are ordered so the most
# specific phrase wins; matches never overlap.
UNARY_PATTERNS: list[tuple[str, str]] = [
    (r"\baccelerating\b", "accelerating"),
    (r"\b(?:braking hard|hard braking|braking heavily|heavily braking)\b", "hard_braking"),
    (r"\b(?:braking|decelerating)\b", "braking"),
    (
        r"\b(?:changing lanes? to the left|left lane change|lane change to the left)\b",
        "changing_lanes_left",
    ),
    (
        r"\b(?:changing lanes? to the right|right lane change|lane change to the right)\b",
        "changing_lanes_right",
    ),
    (r"\b(?:changing lanes?|lane-changing|lane changing|merging|swerving)\b", "changing_lanes"),
    (r"\b(?:turning left|left turn|making a left turn)\b", "turning_left"),
    (r"\b(?:turning right|right turn|making a right turn|making right turn)\b", "turning_right"),
    (r"\bturning\b", "turning"),
    (r"\bparked\b", "parked"),
    (r"\b(?:stopped|stationary|nearly stopped)\b", "stopped"),
    (r"\b(?:moving|active|driving|traveling|riding|walking)\b", "moving"),
    (r"\bcrawling\b", "slow"),
    (r"\breversing\b", "reversing"),
    (r"\bwaiting\b", "stopped"),
    (r"\b(?:on|at|in) (?:the |an |a )?intersection\b", "in_intersection"),
    (r"\bnear (?:an |a |the )?intersection\b", "near_intersection"),
    (r"\bwithin [\d\.]+ meters? of (?:an |a |the )?intersection\b", "near_intersection"),
    (r"\bnot using (?:a |the )?crosswalk\b|\bjaywalking\b", "jaywalking"),
    (
        r"\b(?:at|on|using) (?:a |the )?(?:designated )?crosswalk\b|\bdesignated crossing\b",
        "near_crosswalk",
    ),
    (r"\bnear (?:a |the )?crosswalk\b", "near_crosswalk"),
    (r"\bon (?:the )?sidewalk\b", "off_road"),
    (r"\b(?:on|in) (?:the )?(?:road|roadway)\b", "on_drivable_area"),
    (r"\bin (?:the |a )?(?:vehicle lane|bike lane)\b", "lane:BIKE_OR_VEHICLE"),
    (r"\bin (?:the |a )?bus lane\b", "bus_lane"),
    (r"\b(?:at|near) (?:a |the )?stop sign\b", "at_stop_sign"),
    (r"\bconstruction zone\b", "near_construction"),
    (r"\blane splitting\b", "lane_splitting"),
    (r"\bover \d+(?:\.\d+)? meters? away\b", "far_from_ego"),
]

NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5}

# Relational phrases, longest first. "with" is weak: it only applies if nothing stronger matches.
RELATION_PATTERNS: list[tuple[str, str]] = [
    (r"being crossed by|being crossed", "crossed_by"),
    (r"crossing in front of", "crossing_path_of"),
    (r"crossing (?:the )?path of", "crossing_path_of"),
    (r"cutting in front of", "cutting_in_front_of"),
    (r"being overtaken on the left|being passed on the left", "overtaken_left"),
    (
        r"being overtaken on the right|being passed on the right|getting passed from the right|being overtaken on right",
        "overtaken_right",
    ),
    (r"being overtaken|getting passed|being passed", "overtaken"),
    (r"overtaking", "overtaking"),
    (r"being followed by", "being_followed_by"),
    (r"following closely behind|following behind|following|tailgating", "following"),
    (
        r"traveling in the opposite direction as|traveling opposite to|opposite direction (?:as|to|from)|against",
        "heading_opposite_direction",
    ),
    (
        r"in the same lane as|in same lane as|sharing (?:a |the )?lane (?:as|with)|sharing lane (?:as|with)",
        "in_same_lane_as",
    ),
    (r"traveling alongside|alongside|traveling with", "alongside"),
    (r"facing away from", "facing_away"),
    (r"facing toward|facing towards|facing|heading toward", "facing"),
    (r"approaching", "approaching"),
    (r"passing between|walking between|maneuvering between", "between"),
    (r"between", "between"),
    (r"in front of|ahead of", "in_front_of"),
    (r"behind", "behind"),
    (r"(?:to|on) the back[- ]right of|back[- ]right of", "back_right"),
    (r"(?:to|on) the back[- ]left of|back[- ]left of", "back_left"),
    (r"(?:to|on) the front[- ]left of|front[- ]left of", "front_left"),
    (r"(?:to|on) the front[- ]right of|front[- ]right of", "front_right"),
    (r"(?:to|on) the left(?: side)? of|on the left side of", "left_of"),
    (r"(?:to|on) the right(?: side)? of|on the right side of", "right_of"),
    (
        r"within [\d\.]+(?:-\d+(?:\.\d+)?)? meters?(?: to either side of| on either side of| of)?|within [\d\.]+ meters?",
        "near",
    ),
    (r"passing by|passing near|passing|near|nearby|in close proximity to|close to|next to", "near"),
    (r"surrounded by", "near"),
    (r"crossed by", "crossed_by"),
    (r"getting closer to", "approaching"),
    (r"crossing", "crossing_path_of"),
    (r"with", "near"),
]

_REL_RE = [(re.compile(r"(?<![\w-])(?:" + p + r")(?![\w-])"), n) for p, n in RELATION_PATTERNS]


@dataclass
class Relation:
    predicate: str
    related_category: str
    related_categories: list[str] = field(default_factory=list)
    distance_m: float | None = None
    min_distance_m: float | None = None
    min_count: int = 1
    negated: bool = False
    related_unary: list[str] = field(default_factory=list)
    related_is_ego: bool = False
    nested: list[Relation] = field(default_factory=list)
    related_index: int = -1


@dataclass
class QueryPlan:
    prompt: str
    target_category: str
    target_categories: list[str] = field(default_factory=list)
    unary_predicates: list[str] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    visual_cues: list[str] = field(default_factory=list)
    symbolic_coverage: float = 1.0
    min_count: int = 1
    target_is_ego: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        def rel(r: Relation) -> dict:
            return {
                "predicate": r.predicate,
                "related_category": r.related_category,
                "related_categories": list(r.related_categories),
                "distance_m": r.distance_m,
                "min_distance_m": r.min_distance_m,
                "min_count": r.min_count,
                "negated": r.negated,
                "related_unary": list(r.related_unary),
                "nested": [rel(x) for x in r.nested],
            }

        return {
            "prompt": self.prompt,
            "target_category": self.target_category,
            "target_categories": list(self.target_categories),
            "unary_predicates": list(self.unary_predicates),
            "relations": [rel(r) for r in self.relations],
            "visual_cues": list(self.visual_cues),
            "symbolic_coverage": self.symbolic_coverage,
            "min_count": self.min_count,
        }


# ------------------------------------------------------------------ normalization
_PLURAL = {
    "vehicles": "vehicle",
    "pedestrians": "pedestrian",
    "bicycles": "bicycle",
    "bicyclists": "bicyclist",
    "cyclists": "cyclist",
    "buses": "bus",
    "trucks": "truck",
    "cars": "car",
    "motorcycles": "motorcycle",
    "strollers": "stroller",
    "bollards": "bollard",
    "cones": "cone",
    "barrels": "barrel",
    "barriers": "barrier",
    "dogs": "dog",
    "devices": "device",
    "indicators": "indicator",
}


def normalize(prompt: str) -> str:
    s = prompt.lower().strip().replace("\u2019", "'").replace("towards", "toward")
    s = s.replace("-", "-")
    s = re.sub(r"\(.*?\)", " ", s)  # drop parenthetical examples
    s = re.sub(r"\s+", " ", s)
    # "pedestrian crossing" as a place (after at/a/the) -> crosswalk; keep the verb sense
    s = re.sub(r"\b(at|near|on) (a |the )?pedestrian crossing\b", r"\1 \2crosswalk", s)
    s = re.sub(r"\bpedestrian crossing sign\b", "crosswalk sign", s)
    words = []
    for w in s.split(" "):
        core = w.strip(",")
        words.append(w.replace(core, _PLURAL[core], 1) if core in _PLURAL else w)
    s = " ".join(words)
    return s.strip()


@dataclass
class _Mention:
    start: int
    end: int
    category: str
    alternatives: list[str] = field(default_factory=list)
    prefix_count: int = 1


def _find_mentions(s: str) -> list[_Mention]:
    taken = np.zeros(len(s) + 1, dtype=bool)
    mentions: list[_Mention] = []
    for phrase, cat in sorted(CATEGORY_PHRASES, key=lambda p: -len(p[0])):
        for m in re.finditer(r"\b" + re.escape(phrase) + r"\b", s):
            if taken[m.start() : m.end()].any():
                continue
            after = s[m.end() :]
            before = s[: m.start()]
            if phrase in ("bike", "bus") and after.startswith(" lane"):
                continue
            if phrase == "traffic" and re.search(r"dense $", before):
                continue
            if phrase == "traffic" and (
                re.match(r"\s+(?:controller|officer|cone)", after)
                or re.search(r"construction $", before)
            ):
                continue
            taken[m.start() : m.end()] = True
            mentions.append(_Mention(m.start(), m.end(), cat))
    mentions.sort(key=lambda m: m.start)
    merged: list[_Mention] = []
    for m in mentions:
        if merged:
            between = s[merged[-1].end : m.start]
            if re.fullmatch(r"\s*(?:,\s*)?(?:or|and)?\s*", between) and (
                "," in between or "or" in between
            ):
                prev = merged[-1]
                prev.alternatives = (prev.alternatives or [prev.category]) + [m.category]
                prev.end = m.end
                continue
        merged.append(m)
    return merged


def _visual_cues(s: str) -> list[str]:
    cues: list[str] = []
    for phrase, cue in VISUAL_CUES:
        if re.search(r"\b" + re.escape(phrase) + r"\b", s) and cue not in cues:
            cues.append(cue)
    for c in COLOR_WORDS:
        if re.search(r"\b" + c + r"\b", s) and "color" not in cues:
            cues.append("color")
    return cues


def _unary_in(text: str, subject_category: str | None = None) -> list[str]:
    found: list[str] = []
    spans: list[tuple[int, int]] = []
    for pat, name in UNARY_PATTERNS:
        for m in re.finditer(pat, text):
            if any(m.start() < e and m.end() > b for b, e in spans):
                continue
            spans.append((m.start(), m.end()))
            if name == "lane:BIKE_OR_VEHICLE":
                name = "bike_lane" if "bike lane" in m.group(0) else "vehicle_lane"
            if name not in found:
                found.append(name)
    if "vehicle_lane" in found:
        found.remove("vehicle_lane")  # default lane type, not restrictive
    for specific, generic in (
        ("hard_braking", "braking"),
        ("changing_lanes_left", "changing_lanes"),
        ("changing_lanes_right", "changing_lanes"),
        ("turning_left", "turning"),
        ("turning_right", "turning"),
        ("parked", "stopped"),
        ("parked", "moving"),
        ("stopped", "moving"),
        ("jaywalking", "near_crosswalk"),
    ):
        if specific in found and generic in found:
            found.remove(generic)
    return found


def _relations_in(text: str) -> list[tuple[str, int, int]]:
    """Non-overlapping relational phrases in text, left to right, longest match at each spot."""
    cands = []
    for rx, name in _REL_RE:
        for m in rx.finditer(text):
            cands.append((m.start(), -m.end(), m.end(), name))
    cands.sort()
    out = []
    last_end = -1
    for start, _neg_end, end, name in cands:
        if start < last_end:
            continue
        out.append((name, start, end))
        last_end = end
    return out


def _distance(text: str) -> tuple[float | None, float | None]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:-\s*(\d+(?:\.\d+)?))?\s*meters?", text)
    if not m:
        return None, None
    a = float(m.group(1))
    if m.group(2):
        return float(m.group(2)), a
    return a, None


def _count_phrase(text: str) -> int:
    m = re.search(r"at least (\d+|two|three|four|five)", text)
    if m:
        g = m.group(1)
        return int(g) if g.isdigit() else NUMBER_WORDS[g]
    if re.search(r"\bmultiple\b", text):
        return 2
    m = re.search(r"\bgroup of (\d+|two|three|four|five)", text)
    if m:
        g = m.group(1)
        return int(g) if g.isdigit() else NUMBER_WORDS[g]
    return 1


# ------------------------------------------------------------------ compiler
_SIDE_AFTER = [
    (r"^\s*(?:\w+\s+){0,2}?to (?:its|the) left\b|^\s*on (?:its|the) left(?: side)?\b", "left_of"),
    (
        r"^\s*(?:\w+\s+){0,2}?to (?:its|the) right\b|^\s*on (?:its|the) right(?: side)?\b|^\s*(?:\w+\s+){0,2}?on the right side\b",
        "right_of",
    ),
    (r"^\s*(?:\w+\s+){0,2}?\b(?:in front|ahead)\b", "in_front_of"),
    (r"^\s*(?:\w+\s+){0,2}?\bbehind\b", "behind"),
]


def compile_prompt(prompt: str) -> QueryPlan:
    """Parse a prompt into a QueryPlan. Never raises on ordinary English input."""
    try:
        return _compile(prompt)
    except Exception as exc:  # defensive: a plan is always returned
        plan = QueryPlan(prompt=prompt, target_category="ANY", target_categories=["ANY"])
        plan.symbolic_coverage = 0.0
        plan.notes.append(f"parse error: {type(exc).__name__}")
        return plan


def _compile(prompt: str) -> QueryPlan:
    s = normalize(prompt)
    cues = _visual_cues(s)
    mentions = _find_mentions(s)

    # Leading list "pedestrians, strollers, or wheeled devices ..." -> alternatives of target.
    if not mentions:
        plan = QueryPlan(prompt=prompt, target_category="ANY", target_categories=["ANY"])
        if "traffic controller" in cues:
            plan.target_category = "PEDESTRIAN"
            plan.target_categories = ["PEDESTRIAN"]
            plan.unary_predicates = _unary_in(s)
        plan.visual_cues = cues
        plan.symbolic_coverage = 0.3 if cues else 0.5
        plan.notes.append("no category noun found")
        return plan

    target = mentions[0]
    plan = QueryPlan(
        prompt=prompt,
        target_category=target.category,
        target_categories=list(target.alternatives or [target.category]),
        target_is_ego=target.category == EGO,
    )
    n_m = len(mentions)
    unary: list[list[str]] = [[] for _ in range(n_m)]
    rels: list[list[Relation]] = [[] for _ in range(n_m)]

    prefix = s[: target.start]
    unary[0] = _unary_in(prefix)
    if re.search(r"\bgroup of\b", prefix):
        plan.min_count = max(2, _count_phrase(prefix) if _count_phrase(prefix) > 1 else 3)

    # clause_owner: the mention a relative clause refers back to
    clause_owner: int | None = None
    pending_ordinal: tuple[int, str] | None = None

    for k in range(n_m):
        gap_start = mentions[k].end
        gap_end = mentions[k + 1].start if k + 1 < n_m else len(s)
        gap = s[gap_start:gap_end]
        found = _relations_in(gap)

        # ordinal pattern "two cars ahead" / "two vehicles behind" is consumed as a unit
        ordinal = re.search(r"\b(two|three) (?:car|vehicle)\b", s[mentions[k].start : gap_end])

        if k + 1 == n_m:
            before = gap
            if found:
                before = gap[: found[0][1]]
            for u in _unary_in(gap):
                if u not in unary[k]:
                    unary[k].append(u)
            owner = k
            passive = _passive_in(gap)
            if passive:
                rels[owner].append(Relation(passive, "ANY", ["ANY"]))
            if re.search(r"\bnot facing\b", gap):
                rels[owner].append(Relation("facing", "VEHICLE", ["VEHICLE"], negated=True))
            _trailing_relations(gap, owner, mentions, rels, found)
            mm = re.search(r"\bthat (?:has|have)\b(.*)$", gap)
            if mm:
                side = None
                for pat, sd in _SIDE_AFTER:
                    if re.search(pat.lstrip("^"), mm.group(1)):
                        side = sd
                        break
                cats = _find_mentions(mm.group(1))
                if cats:
                    rels[k].append(
                        Relation(
                            side or "near", cats[0].category, [cats[0].category], distance_m=10.0
                        )
                    )
            continue

        if re.search(r"\bthat (?:has|have)\b", gap):
            side = None
            tail_txt = s[mentions[k + 1].end : (mentions[k + 2].start if k + 2 < n_m else len(s))]
            for pat, sd in _SIDE_AFTER:
                if re.search(pat.lstrip("^"), tail_txt):
                    side = sd
                    break
            nxt = mentions[k + 1]
            rels[k].append(
                Relation(
                    side or "near",
                    nxt.category,
                    list(nxt.alternatives or [nxt.category]),
                    distance_m=10.0,
                    related_index=k + 1,
                )
            )
            continue
        if mentions[k + 1].category == "STOP_SIGN":
            for u in _unary_in(gap + " stop sign"):
                if u not in unary[k]:
                    unary[k].append(u)
            if found and found[0][0] == "near":
                rels[k].append(
                    Relation(
                        "near", "STOP_SIGN", ["STOP_SIGN"], distance_m=10.0, related_index=k + 1
                    )
                )
            elif not found and "at_stop_sign" not in unary[k]:
                unary[k].append("at_stop_sign")
            for name, _, _ in [f for f in found if f[0] not in ("near",)]:
                rels[k].append(Relation(name, "STOP_SIGN", ["STOP_SIGN"], related_index=k + 1))
            continue
        if re.search(r"\bnot facing\b", gap):
            for u in _unary_in(gap):
                if u not in unary[k]:
                    unary[k].append(u)
            nxt = mentions[k + 1]
            rels[k].append(
                Relation(
                    "facing",
                    nxt.category,
                    list(nxt.alternatives or [nxt.category]),
                    negated=True,
                    related_index=k + 1,
                )
            )
            continue
        if not found:
            for u in _unary_in(gap):
                if u not in unary[k]:
                    unary[k].append(u)
            if k == 0 and re.search(r"with", gap):
                nxt = mentions[k + 1]
                rels[0].append(
                    Relation(
                        "near",
                        nxt.category,
                        list(nxt.alternatives or [nxt.category]),
                        distance_m=15.0,
                        related_unary=_unary_in(gap),
                        related_index=k + 1,
                    )
                )
            # juxtaposition without a relation word: treat as weak association only if "and"
            if re.fullmatch(r"\s+and\s+", gap) and k == 0:
                plan.notes.append("coordinated target")
                for c in mentions[k + 1].alternatives or [mentions[k + 1].category]:
                    if c not in plan.target_categories:
                        plan.target_categories.append(c)
            continue

        name, rs, re_ = found[0]
        before = gap[:rs]
        between = gap[re_:]
        for u in _unary_in(before):
            if u not in unary[k]:
                unary[k].append(u)

        owner = k
        rel_clause = re.search(r"\b(?:that|which|who)\b", before)
        if rel_clause:
            owner = k
            clause_owner = k
        passive = _passive_in(before)
        if passive and not any(r.predicate == passive for r in rels[k]):
            rels[k].append(Relation(passive, "ANY", ["ANY"]))
        elif clause_owner is not None and k > clause_owner and not re.search(r"\bwhile\b", before):
            owner = k

        nxt = mentions[k + 1]
        related = list(nxt.alternatives or [nxt.category])
        d_max, d_min = _distance(gap[rs:])
        if "over" in gap[rs:re_] and d_max is not None:
            d_min, d_max = d_max, None
        cnt = max(_count_phrase(before[-30:] + " " + between), _count_phrase(between))
        negated = name == "facing_away"
        if negated:
            name = "facing"
        if name == "near" and d_max is None and gap[rs:re_].strip() == "with":
            d_max = 10.0
        if name == "near" and d_max is None and d_min is None:
            d_max = 10.0
        # "crossing" as bare verb: subject crosses the object -> crossing_path_of
        relation = Relation(
            predicate=name,
            related_category=related[0],
            related_categories=related,
            distance_m=d_max,
            min_distance_m=d_min,
            min_count=cnt,
            negated=negated,
            related_is_ego=nxt.category == EGO,
            related_index=k + 1,
        )
        # "within N meters behind X"
        phrase = gap[rs:]
        if name == "near" and "behind" in phrase:
            relation.predicate = "behind"
        if name == "near" and ("ahead of" in phrase or "in front of" in phrase):
            relation.predicate = "in_front_of"
        if name == "near" and "either side" in phrase:
            relation.predicate = "beside"
        if name == "near" and re.search(r"to the right", gap[rs:]):
            relation.predicate = "right_of"
        if name == "near" and re.search(r"to the left", gap[rs:]):
            relation.predicate = "left_of"
        rels[owner].append(relation)

        # a second relation in the same gap (rare) is ignored unless it is a side phrase
        if len(found) > 1:
            pass
        if ordinal is not None and ordinal.group(0).split()[0] in ("two", "three"):
            pending_ordinal = pending_ordinal

    # unary modifiers of related mentions and side phrases after related mentions
    for k in range(1, n_m):
        prev_end = mentions[k - 1].end
        pre_gap = s[prev_end : mentions[k].start]
        rel_pre = _relations_in(pre_gap)
        pre_txt = pre_gap[rel_pre[-1][2] :] if rel_pre else pre_gap
        for u in _unary_in(pre_txt):
            if u not in unary[k]:
                unary[k].append(u)
        gap_end = mentions[k + 1].start if k + 1 < n_m else len(s)
        gap = s[mentions[k].end : gap_end]
        found = _relations_in(gap)
        tail = gap if (not found or k + 1 == n_m) else gap[: found[0][1]]
        if (
            k + 1 == n_m
            and k >= 2
            and re.search(r"\band\b", s[mentions[k - 1].end : mentions[k].start])
        ):
            for name, _, _ in found:
                if name in ("behind", "in_front_of", "near") and mentions[k].category != EGO:
                    rels[0].append(
                        Relation(
                            name, mentions[k].category, [mentions[k].category], related_index=k
                        )
                    )
        for owner_rels in rels:
            for r in owner_rels:
                if r.related_index == k:
                    for u in unary[k]:
                        if u not in r.related_unary:
                            r.related_unary.append(u)
                    for pat, side in _SIDE_AFTER:
                        if re.search(pat, tail) and r.predicate in ("near", "between"):
                            r.predicate = side
                            break
                    r.nested = rels[k]

    for k in range(1, n_m - 1):
        gap = s[mentions[k].end : mentions[k + 1].start]
        if re.search(r"and", gap) and not _relations_in(gap):
            nxt = mentions[k + 1]
            pred = None
            if re.search(r"behind", gap):
                pred = "behind"
            elif re.search(r"(?:ahead|in front)", gap):
                pred = "in_front_of"
            if pred:
                rels[0].append(
                    Relation(
                        pred,
                        nxt.category,
                        list(nxt.alternatives or [nxt.category]),
                        related_is_ego=nxt.category == EGO,
                        related_index=k + 1,
                    )
                )

    # target unary modifiers
    for u in unary[0]:
        if u not in plan.unary_predicates:
            plan.unary_predicates.append(u)
    plan.relations = rels[0]

    # coordinated "bicycle and vehicle traveling in bike lane": both are referred
    _apply_ordinals(s, plan, mentions)
    _apply_numeric_speed(s, plan)
    if "far_from_ego" in plan.unary_predicates:
        plan.unary_predicates.remove("far_from_ego")
        m = re.search(r"over (\d+(?:\.\d+)?) meters? away", s)
        plan.relations.append(
            Relation("near", EGO, [EGO], min_distance_m=float(m.group(1)), related_is_ego=True)
        )

    # "ego vehicle two cars ahead of another vehicle": ego is n vehicles behind
    if (
        plan.target_category == "ANY"
        and len(mentions) > 1
        and mentions[1].category == EGO
        and "getting closer" in s
    ):
        plan.relations = [Relation("approaching", EGO, [EGO], related_is_ego=True)]

    plan.visual_cues = cues
    plan.symbolic_coverage = _coverage(s, cues)
    return plan


def _passive_in(gap: str) -> str | None:
    """Passive relations with no explicit object: 'being overtaken on the right'."""
    if re.search(r"being overtaken on (?:the )?left|being passed on (?:the )?left", gap):
        return "overtaken_left"
    if re.search(
        r"being overtaken on (?:the )?right|being passed on (?:the )?right|passed from the right",
        gap,
    ):
        return "overtaken_right"
    if re.search(r"being overtaken|being passed|getting passed", gap):
        return "overtaken"
    if re.search(r"being crossed", gap):
        return "crossed_by"
    if re.search(r"\btailgated\b", gap):
        return "being_followed_by"
    return None


def _trailing_relations(gap, owner, mentions, rels, found) -> None:
    """Relations after the last noun phrase with an implicit ego object ("... ahead")."""
    if any(r.related_is_ego for r in rels[owner]):
        return
    if owner != 0 and mentions[0].category != EGO:
        return
    gap = re.sub(
        r"(?:changing lanes?|lane change|turning|turn|swerving)(?: to)?(?: the)? (?:left|right)",
        " ",
        gap,
    )
    if re.search(r"\btwo (?:car|vehicle)\b", gap) or _passive_in(gap):
        return
    if re.search(r"\bthat (?:has|have)\b", gap) or re.search(r"\b(?:its|their)\b", gap):
        return
    implicit = None
    if re.search(r"\b(?:ahead|in front)\b", gap):
        implicit = "in_front_of"
    elif re.search(r"\bbehind\b", gap):
        implicit = "behind"
    elif re.search(r"either side", gap):
        implicit = "beside"
    elif re.search(r"\bto the left\b|\bon the left\b", gap):
        implicit = "left_of"
    elif re.search(r"\bto the right\b|\bon the right\b|\bright side\b", gap):
        implicit = "right_of"
    if implicit:
        d_max, _ = _distance(gap)
        rels[owner].append(Relation(implicit, EGO, [EGO], distance_m=d_max, related_is_ego=True))


def _apply_ordinals(s: str, plan: QueryPlan, mentions) -> None:
    m = re.search(
        r"\b(two|three) (?:car|vehicle)s? (ahead of|in front of|back from|behind|back|ahead)\b", s
    )
    if not m:
        m2 = re.search(r"\b(two|three) (?:car|vehicle)s? (?:back|behind)\b", s)
        if not m2:
            return
        m = m2
    n = NUMBER_WORDS[m.group(1)]
    tail = m.group(0)
    direction = "behind" if re.search(r"back|behind", tail) else "in_front_of"
    # keep modifiers that follow the ordinal ("... is braking")
    after = s[m.end() :]
    extra = _unary_in(after)
    rels_after: list[Relation] = []
    if "crossed by" in after:
        rels_after.append(Relation("crossed_by", "PEDESTRIAN", ["PEDESTRIAN"]))
    if plan.target_is_ego:
        # "ego vehicle two cars ahead of another vehicle": the ego is the referred object
        plan.relations = [
            Relation(
                f"ego_ordinal_{direction}", "VEHICLE", ["VEHICLE"], min_count=n, nested=rels_after
            )
        ]
        return
    plan.unary_predicates = [u for u in plan.unary_predicates] + [
        u for u in extra if u not in plan.unary_predicates
    ]
    plan.relations = [
        Relation(
            f"ordinal_{direction}", EGO, [EGO], min_count=n, related_is_ego=True, nested=rels_after
        )
    ]


def _apply_numeric_speed(s: str, plan: QueryPlan) -> None:
    m = re.search(r"over (\d+(?:\.\d+)?) meters? per second", s)
    if m:
        plan.unary_predicates.append(f"speed_over:{m.group(1)}")


def _coverage(s: str, cues: list[str]) -> float:
    words = re.findall(r"[a-z]+", s)
    if not words:
        return 1.0
    visual_words: set[str] = set()
    for phrase, cue in VISUAL_CUES:
        if cue in cues and re.search(r"\b" + re.escape(phrase) + r"\b", s):
            visual_words.update(phrase.split())
    if "color" in cues:
        visual_words.update(COLOR_WORDS)
    visual = sum(w in visual_words for w in words)
    grounded = len(words) - visual
    return round(float(grounded / (grounded + 1.5 * visual)), 3)


# ------------------------------------------------------------------ execution
_UNARY = {
    "accelerating": P.accelerating,
    "braking": P.braking,
    "hard_braking": P.hard_braking,
    "changing_lanes": P.changing_lanes,
    "changing_lanes_left": P.changing_lanes_left,
    "changing_lanes_right": P.changing_lanes_right,
    "turning_left": P.turning_left,
    "turning_right": P.turning_right,
    "turning": P.turning,
    "parked": P.parked,
    "stopped": P.stopped,
    "moving": P.moving,
    "slow": P.slow,
    "reversing": P.reversing,
    "in_intersection": P.in_intersection,
    "near_intersection": P.near_intersection,
    "near_crosswalk": P.near_crosswalk,
    "off_road": P.off_road,
    "on_drivable_area": P.on_drivable_area,
    "at_stop_sign": P.at_stop_sign,
}


def _apply_unary(ctx: SceneContext, mask: TrackMask, names: list[str]) -> TrackMask:
    for u in names:
        try:
            if u in _UNARY:
                mask = P.land(mask, _UNARY[u](ctx))
            elif u == "jaywalking":
                road = P.land(P.on_drivable_area(ctx), P.lnot(P.on_crosswalk(ctx), ctx.present))
                mask = P.land(mask, road)
            elif u == "bike_lane":
                mask = P.land(mask, P.on_lane_type(ctx, "BIKE"))
            elif u == "bus_lane":
                mask = P.land(mask, P.on_lane_type(ctx, "BUS"))
            elif u == "near_construction":
                mask = P.land(mask, P.near(ctx, mask, P.category(ctx, "CONSTRUCTION"), 15.0))
            elif u == "lane_splitting":
                mask = P.land(mask, P.moving(ctx))
            elif u.startswith("speed_over:"):
                mask = P.land(mask, P.fast(ctx, float(u.split(":")[1])))
        except ValueError:
            continue  # map fields unavailable
    return mask


def _category_mask(ctx: SceneContext, cats: list[str]) -> TrackMask:
    m = P.category_any(ctx, cats)
    if EGO not in cats:
        m = P.land(m, P.lnot(P.ego_mask(ctx), ctx.present))
    return m


def _related_mask(ctx: SceneContext, r: Relation) -> TrackMask:
    if r.related_is_ego or r.related_category == EGO:
        m = P.ego_mask(ctx)
    else:
        m = _category_mask(ctx, r.related_categories or [r.related_category])
    m = _apply_unary(ctx, m, r.related_unary)
    for nested in r.nested:
        m = _apply_relation(ctx, m, nested)
    return m


_NEAR_FN = {
    "near": P.near,
    "in_front_of": P.in_front_of,
    "behind": P.behind,
    "left_of": P.left_of,
    "right_of": P.right_of,
}


def _apply_relation(ctx: SceneContext, a: TrackMask, r: Relation) -> TrackMask:
    b = _related_mask(ctx, r)
    p = r.predicate
    d = r.distance_m
    if p == "near":
        res = P.near(ctx, a, b, d if d is not None else 10.0)
        if r.min_distance_m is not None:
            res = P.land(res, P.lnot(P.near(ctx, a, b, r.min_distance_m), ctx.present))
    elif p == "in_front_of":
        res = P.in_front_of(ctx, a, b, d or 60.0)
    elif p == "behind":
        res = P.behind(ctx, a, b, d or 60.0)
    elif p == "left_of":
        res = P.left_of(ctx, a, b, d or 60.0)
    elif p == "right_of":
        res = P.right_of(ctx, a, b, d or 60.0)
    elif p in ("back_right", "back_left", "front_left", "front_right"):
        lon = P.behind(ctx, a, b) if p.startswith("back") else P.in_front_of(ctx, a, b)
        lat = P.right_of(ctx, a, b) if p.endswith("right") else P.left_of(ctx, a, b)
        res = P.lor(lon, lat)
        diag = _diagonal(ctx, a, b, p)
        res = diag if diag.count else res
    elif p == "beside":
        res = P.lor(P.left_of(ctx, a, b, d or 15.0), P.right_of(ctx, a, b, d or 15.0))
    elif p == "facing":
        res = P.facing(ctx, a, b)
    elif p == "approaching":
        res = P.land(P.approaching(ctx, a, b), P.near(ctx, a, b, d or 40.0))
    elif p == "following":
        res = P.following(ctx, a, b)
    elif p == "being_followed_by":
        res = P.being_followed_by(ctx, a, b)
    elif p == "overtaking":
        res = P.overtaking(ctx, a, b)
    elif p in ("overtaken", "overtaken_left", "overtaken_right"):
        side = {"overtaken_left": "left", "overtaken_right": "right"}.get(p)
        reverse_b = b
        res = _overtaken_by(ctx, a, reverse_b, side)
    elif p == "crossed_by":
        res = P.crossing_path_of(ctx, b, a)
    elif p == "crossing_path_of":
        res = P.crossing_path_of(ctx, a, b)
    elif p == "cutting_in_front_of":
        res = P.cutting_in_front_of(ctx, a, b)
    elif p == "heading_opposite_direction":
        res = P.land(P.heading_opposite_direction(ctx, a, b), P.near(ctx, a, b, 40.0))
    elif p == "alongside":
        res = P.land(P.near(ctx, a, b, 8.0), P.heading_same_direction(ctx, a, b))
    elif p == "in_same_lane_as":
        try:
            res = P.in_same_lane_as(ctx, a, b)
        except ValueError:
            res = P.near(ctx, a, b, 15.0)
    elif p == "between":
        res = P.near(ctx, a, b, d or 8.0)
    elif p.startswith("ordinal_"):
        res = _ordinal(ctx, a, r, ego_is_target=False)
        for nested in r.nested:
            res = _apply_relation(ctx, res, nested)
    elif p.startswith("ego_ordinal_"):
        res = a
    else:
        res = P.near(ctx, a, b, d or 10.0)
    if r.min_count > 1 and p in _NEAR_FN:
        fn = _NEAR_FN[p]
        kwargs = {"dist_m": d or 10.0} if fn is P.near else {}
        res = P.count_related(ctx, a, b, fn, r.min_count, **kwargs)
    if r.negated:
        res = P.lnot(res, ctx.present)
    return P.land(res, a)


def _diagonal(ctx: SceneContext, a: TrackMask, b: TrackMask, p: str) -> TrackMask:
    """A in a diagonal sector of B (front-left, back-right, ...)."""
    n, t_n = ctx.present.shape
    score = np.zeros((n, t_n))
    want_front = p.startswith("front")
    want_left = p.endswith("left")
    for t in range(t_n):
        pr = P._pairs_at(ctx, t, a, b)
        if pr is None:
            continue
        ia, ib = pr
        fwd, left, dist = P.relative_in_frame(ctx, t, ia, ib)
        ok = ((fwd > 0.5) if want_front else (fwd < -0.5)) & (
            (left > 0.5) if want_left else (left < -0.5)
        )
        ok &= dist < 60.0
        np.maximum.at(score[:, t], ia, ok.astype(float))
    return TrackMask.from_score(score, ctx.present)


def _overtaken_by(ctx: SceneContext, a: TrackMask, b: TrackMask, side: str | None) -> TrackMask:
    """A is being overtaken by B: B overtakes A. Side is where B passes, from A's view."""
    swapped = P.overtaking(ctx, b, a, None)
    # map B-side to A-side: if B passes on A's left, B is on A's left.
    n, t_n = ctx.present.shape
    score = np.zeros((n, t_n))
    if not swapped.mask.any():
        return TrackMask.from_score(score, ctx.present)
    for t in range(t_n):
        pr = P._pairs_at(ctx, t, a, b)
        if pr is None:
            continue
        ia, ib = pr
        _, left, dist = P.relative_in_frame(ctx, t, ib, ia)  # B in A's frame
        ok = swapped.mask[ib, t] & (dist < 30.0)
        if side == "left":
            ok &= left > 0.5
        elif side == "right":
            ok &= left < -0.5
        np.maximum.at(score[:, t], ia, ok.astype(float))
    return TrackMask.from_score(score, ctx.present)


def _ordinal(ctx: SceneContext, a: TrackMask, r: Relation, ego_is_target: bool) -> TrackMask:
    """The n-th vehicle ahead of (or behind) the ego vehicle in the ego's lane."""
    n_required = r.min_count
    n, t_n = ctx.present.shape
    score = np.zeros((n, t_n))
    ahead = r.predicate.endswith("in_front_of")
    for t in range(t_n):
        ids = np.flatnonzero(a.mask[:, t] & ctx.present[:, t])
        ids = ids[ids != 0]
        if len(ids) == 0:
            continue
        fwd = ctx.ego_x[ids, t]
        lat = np.abs(ctx.ego_y[ids, t])
        sel = ((fwd > 2.0) if ahead else (fwd < -2.0)) & (lat < 2.5)
        ids, fwd = ids[sel], fwd[sel]
        if len(ids) < n_required:
            continue
        order = np.argsort(fwd) if ahead else np.argsort(-fwd)
        score[ids[order[n_required - 1]], t] = 1.0
    return TrackMask.from_score(score, ctx.present)


def execute_plan(ctx: SceneContext, plan: QueryPlan) -> TrackMask:
    """Evaluate a QueryPlan on a scene and return the referred-object mask."""
    if plan.target_is_ego:
        mask = P.ego_mask(ctx)
    else:
        mask = _category_mask(ctx, plan.target_categories or [plan.target_category])
    mask = _apply_unary(ctx, mask, plan.unary_predicates)
    for r in plan.relations:
        mask = _apply_relation(ctx, mask, r)
    if plan.min_count > 1 and not plan.target_is_ego:
        mask = P.count_related(ctx, mask, mask, P.near, plan.min_count - 1, dist_m=5.0)
    return mask


def compile_and_execute(ctx: SceneContext, prompt: str) -> TrackMask:
    return execute_plan(ctx, compile_prompt(prompt))
