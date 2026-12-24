# EdgeMine AV technical report

EdgeMine AV mines long-tail driving scenarios from real Argoverse 2 logs and turns each one into an incident triage card. It supports two modes: prompt-driven retrieval, evaluated on the RefAV (CVPR 2026 Argoverse 2 Scenario Mining) validation split, and proactive mining, where fixed risk miners propose clips for six event families without a query. Everything runs locally on CPU with no external API calls.

All numbers below come from `results/cp3/benchmark_val_1500.json`, `results/cp3/latency_val_1500.json`, `results/cp3/proactive_audit.json` and `results/cp3/clips/manifest.json`. The evaluation protocol, dataset facts and published reference numbers are in [protocol.md](protocol.md).

## 1. Architecture and zero-leakage compiler design

```mermaid
flowchart LR
    A[Argoverse 2 logs<br/>3D tracks, ego poses, HD map] --> B[Scene context<br/>kinematics, lanes, crosswalks]
    P[Text prompt] --> C[Deterministic compiler<br/>query plan]
    C --> D[Symbolic predicate engine]
    B --> D
    B --> M[Proactive risk miners<br/>6 families]
    V[ring_front_center frames] --> I[Local CLIP ViT-B-32 index<br/>frames, crops, visibility]
    P --> I
    D --> R[Evidence-aware hybrid router]
    I --> R
    R --> E[Official RefAV metrics<br/>paired bootstrap CIs]
    R --> T[Triage cards]
    M --> T
    T --> X[Clip bundles and explorer]
```

**Scene context.** Each log is loaded into a `SceneContext` that holds the 3D tracks in the city frame, ego poses, per-track kinematics (speed, acceleration, heading rate) and map features derived from the HD map: lane association, drivable area, intersections and pedestrian crossings.

**Compiler.** `compile_prompt` is a deterministic, phrase-level parser from RefAV-style English to a query plan: a referred category, unary predicates, relations to other objects or to the ego vehicle, ordinals, distances and counts. The grammar was written from the RefAV training prompts and general driving English. No language model is called, so the same prompt always produces the same plan, and compilation costs microseconds.

**Zero leakage.** Three separations keep validation labels out of the system design:

- The compiler grammar and all miner thresholds are fixed defaults chosen from driving common sense, not fitted to labels.
- The hybrid router weights are fixed design constants "chosen from the design", not tuned on validation labels (see the module docstring of `hybrid/router.py`).
- The visual index builder reads sensor logs, camera frames and the validation pair list (prompt strings only). It never reads validation annotations.

The validation split is used only for reporting.

**Visual index.** A frozen OpenCLIP ViT-B-32 (laion2b_s34b_b79k) embeds front-center frames and projected 3D object crops at the 2 Hz evaluation timestamps, and records whether each track is inside the camera field of view. The index is stored as float16 NumPy arrays, so scoring needs only NumPy.

**Hybrid router.** The router fuses the continuous symbolic score with visual evidence per (track, timestamp) using four rules:

1. Field-of-view gating: a track the front camera cannot see keeps its symbolic score and is never penalized for a missing crop.
2. Prompt routing: visual reranking runs only when the plan carries a genuine appearance or state cue (colors, lights, clothing, carried objects, emergency vehicles, signalers, gaze or interaction) or the compiler covers only part of the prompt. Prompts that 3D geometry, kinematics, category and map relations fully describe return the exact symbolic-only score.
3. Conservative fusion on visual-cue prompts: only tracks with a real camera crop and a decisive normalized visual score are reranked, through a weighted geometric mean. Tracks in view but never cropped, and tracks whose visual score is close to neutral, keep their symbolic score, and a symbolic score of zero is never promoted.
4. Scene-level prompts, where the ego vehicle is the target, use frame-level similarity as the visual evidence.

The first version of the router also used vision as a bounded verifier on symbolically complete prompts. Of the 273 RefAV training prompts, 267 compile to symbolically complete plans without a visual cue and only 6 carry a visual cue, so that verifier applied CLIP noise to almost every prompt and cost 0.63 HOTA-Temporal against symbolic only. The tightened routing was designed from the training prompts and general driving-scene reasoning only; no validation label was used to choose it.

**Proactive miners.** Six miners propose clips: cut-in, hard brake, close VRU, unprotected turn, lane change and low TTC. Each returns a clip window, a severity in [0, 1] and the measured physics of the interaction.

**Triage cards.** Cards pin a clip to its timestamp window and give a severity score and tier, the measured physics (minimum TTC, minimum clearance, ego speed, peak deceleration, relative speed), front-camera visibility, and a plain-English summary. Summaries are templates filled with measured values; no language model is used.

## 2. Official RefAV validation benchmark and ablations

The benchmark covers all 150 validation logs, 1,500 (log, prompt) pairs and 403 prompts, with 48,060 evaluation timestamps of which 3,484 are ambiguous and excluded from the temporal balanced accuracy. Ground truth follows the official conversion: 2 Hz timestamps, the 50 m range filter and the drivable area dilated by 5 m as the ROI. All systems use the same ground-truth 3D tracks, so the comparison measures scenario mining rather than perception.

| System | HOTA-Temporal | HOTA-Track | Timestamp BA | Log BA |
|---|---|---|---|---|
| Symbolic only | **35.54** | 36.32 | **70.77** | **70.86** |
| Vision only | 18.44 | 27.70 | 56.26 | 50.01 |
| Hybrid | 35.49 | 36.29 | 70.71 | **70.86** |
| Hybrid, no router (fixed combination) | 34.02 | 34.38 | 68.57 | 67.02 |
| Hybrid, no map | 32.46 | 37.25 | 68.95 | 68.88 |
| Symbolic, no map | 32.51 | **37.28** | 69.01 | 68.88 |

![Benchmark comparison](figures/benchmark_comparison.png)

Ablations: `symbolic_only` turns visual evidence off; `hybrid_no_router` replaces the evidence-aware rules with a plain fixed average of symbolic and visual scores; `*_no_map` evaluates the symbolic plan without map fields.

### Paired bootstrap intervals

Intervals are log-clustered paired bootstrap percentile 95% intervals with 2,000 resamples and seed 0. All pairs of a sampled log move together. For Log BA and Timestamp BA, prompts missing either class in a resample are skipped so that no rate is imputed as 1.0.

| Comparison | Metric | Difference | 95% CI |
|---|---|---|---|
| hybrid - vision only | HOTA-Temporal | +17.04 | [+15.10, +18.41] |
| hybrid - vision only | HOTA-Track | +8.59 | [+7.32, +10.89] |
| hybrid - vision only | Timestamp BA | +14.46 | [+14.10, +17.45] |
| hybrid - vision only | Log BA | +20.85 | [+20.47, +25.04] |
| hybrid - hybrid, no router | HOTA-Temporal | +1.46 | [+0.90, +2.54] |
| hybrid - hybrid, no router | HOTA-Track | +1.91 | [+1.13, +2.97] |
| hybrid - hybrid, no router | Timestamp BA | +2.14 | [+1.48, +3.26] |
| hybrid - hybrid, no router | Log BA | +3.84 | [+2.44, +5.77] |
| hybrid - hybrid, no map | HOTA-Temporal | +3.02 | [+2.09, +3.42] |
| hybrid - hybrid, no map | HOTA-Track | -0.96 | [-1.60, -0.28] |
| hybrid - hybrid, no map | Timestamp BA | +1.76 | [+1.65, +2.76] |
| hybrid - hybrid, no map | Log BA | +1.98 | [+1.14, +3.19] |
| hybrid - symbolic only | HOTA-Temporal | -0.05 | [-0.09, +0.02] |
| hybrid - symbolic only | HOTA-Track | -0.03 | [-0.05, +0.03] |
| hybrid - symbolic only | Timestamp BA | -0.06 | [-0.10, +0.03] |
| hybrid - symbolic only | Log BA | 0.00 | [0.00, 0.00] |

![Paired bootstrap intervals](figures/ablation_bootstrap_ci.png)

What the intervals say:

- **Vision adds little on aggregate, but the router matters.** The hybrid is clearly better than vision only on all four metrics. The evidence-aware router beats the fixed combination on all four metrics, with every interval above zero.
- **The map helps temporal and balanced-accuracy metrics.** Removing map fields from the hybrid costs 3.02 HOTA-Temporal, 1.76 Timestamp BA and 1.98 Log BA. HOTA-Track moves the other way: the no-map variants score about 1.0 higher on HOTA-Track, and the hybrid-minus-no-map HOTA-Track interval is entirely below zero.
- **The tightened router matches symbolic only.** Against symbolic only, the hybrid differs by -0.05 HOTA-Temporal (CI [-0.09, +0.02]), -0.03 HOTA-Track, -0.06 Timestamp BA and 0.00 Log BA, and every interval includes zero, so the two systems are statistically indistinguishable. The hybrid still does not beat symbolic only, so gate G8 (hybrid above symbolic only with the interval above zero) is not met. Because only 6 of the 273 training prompts carry a visual cue, there is little room for visual reranking to add accuracy on this prompt mix, but it no longer costs accuracy on prompts that geometry already resolves.

### Published reference numbers

The published CVPR 2026 challenge leaderboard reports **test-split** results: RefProg (RefAV baseline) 26.27 / 36.18 / 68.07 / 70.46, HYU_OASIS (1st) 38.50 / 52.63 / 74.32 / 77.12 and Argonaut (2nd) 37.04 / 55.11 / 75.50 / 80.75 (HOTA-Temporal / HOTA-Track / Timestamp BA / Log BA). Argonaut also reports a validation ablation: full system 35.62 / 51.34 / 74.35 / 78.75 and all-symbolic 34.37 / 50.43 / 67.68 / 71.08. These systems use LLM-based prompt understanding, while EdgeMine AV uses a local grammar and a local CLIP index. Test and validation numbers are not directly comparable, and HOTA-Track in particular differs strongly between the published systems and ours, so these rows are context rather than a head-to-head ranking.

## 3. Single-process CPU latency and tail analysis

Latency is wall-clock time from receiving a prompt to producing the prediction for one pair, excluding data loading, measured in one process with one thread (OMP, OpenBLAS and MKL thread counts set to 1) after one warm-up pass, on an Intel Xeon CPU with 8 logical CPUs. "Cached text" uses prompt embeddings stored in the index. "Live text" adds encoding the prompt with the CLIP text tower, which takes 61.7 ms at p50 and 77.2 ms at p95 per prompt.

| System | Text | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |
|---|---|---|---|---|---|
| Symbolic only | not used | 6.16 | 179.88 | 2,386.49 | 8,191.68 |
| Vision only | cached | 1.64 | 2.79 | 3.46 | 5.63 |
| Vision only | live | 63.36 | 78.78 | 86.19 | 90.30 |
| Hybrid | cached | 10.44 | 193.37 | 2,451.56 | 9,010.98 |
| Hybrid | live | 73.91 | 255.72 | 2,516.47 | 9,076.54 |

![Latency and mining](figures/latency_and_mining.png)

- **The p95 target is met.** Gate G8 also required p95 query latency below 1 s per pair on CPU. Every system passes: the highest end-to-end p95 is the hybrid with live text at 255.72 ms.
- **The tail is heavy.** Symbolic only and hybrid p99 are about 2.4 s, and the slowest pairs take over 8 s. The tail is present in symbolic only, which never encodes text, so it comes from symbolic execution of prompts with expensive relational predicates over crowded logs, not from CLIP.
- **Median queries are fast.** Half of the hybrid queries finish within 10.44 ms with cached text and 73.91 ms with live text. Vision only with cached text is the fastest at 1.64 ms p50, because it only scores stored embeddings.
- Loading the CLIP text tower takes 10.40 s once per process and is not included in per-query latency.

## 4. Proactive long-tail risk mining and precision audit

The six miners were run on all 150 validation logs and proposed 435 clips.

| Family | Clips | Logs with clips | Primary visible in front camera at peak | Median severity | High-tier fraction |
|---|---|---|---|---|---|
| Cut-in | 42 | 36 | 42 (100%) | 0.374 | 14.3% |
| Hard brake | 41 | 39 | 41 (100%) | 0.558 | 39.0% |
| Close VRU | 37 | 30 | 0 (0%) | 0.377 | 10.8% |
| Unprotected turn | 11 | 11 | 11 (100%) | 0.889 | 100.0% |
| Lane change | 108 | 62 | 56 (51.9%) | 0.572 | 38.0% |
| Low TTC | 196 | 91 | 146 (74.5%) | 0.279 | 16.3% |
| **Total** | **435** | | **296** | | |

The audit drew a uniform sample without replacement of up to 30 clips per family (seed 0): 30 each for cut-in, hard brake, close VRU, lane change and low TTC, and all 11 unprotected turns, for 161 sampled clips. A stratified subset of 61 of those clips was reviewed by eye: the first 10 sampled clips of each of cut-in, hard brake, close VRU, lane change and low TTC, and all 11 unprotected turns. Each clip was judged from five front-camera + BEV frames spanning its window, together with per-track telemetry (lane association, lateral offset, speeds, accelerations and distances). A clip counts as a true positive only when the named event is visible; verdicts and one-line reasons are in `results/cp3/proactive_audit_verdicts.json`.

| Family | Clips audited | True positives | Precision | 95% Wilson CI | Main false-positive causes |
|---|---|---|---|---|---|
| Cut-in | 10 | 6 | 60.0% | [31.3%, 83.2%] | vehicles crossing ego's lane into another lane or turning across it (4) |
| Hard brake | 10 | 10 | 100.0% | [72.2%, 100.0%] | none |
| Close VRU | 10 | 3 | 30.0% | [10.8%, 60.3%] | pedestrians on the sidewalk or roadside that ego passes (5); riders crossing ahead and moving away (2) |
| Unprotected turn | 11 | 10 | 90.9% | [62.3%, 98.4%] | no oncoming or conflicting vehicle (1) |
| Lane change | 10 | 5 | 50.0% | [23.7%, 76.3%] | turns through intersections (3); vehicles staying in ego's lane (2) |
| Low TTC | 10 | 0 | 0.0% | [0.0%, 27.8%] | following vehicles behind ego (3); stationary roadside or parked objects ego passes (5); adjacent-lane or distant oncoming vehicles (2) |
| **Overall** | **61** | **34** | **55.7%** | **[43.3%, 67.5%]** | |

Hard brake and unprotected turn are reliable. Cut-in and lane change are right about half to three fifths of the time, mostly because turns and crossings through intersections are mistaken for lateral maneuvers. Close VRU often flags pedestrians that ego passes at a safe lateral distance, and low TTC is the weakest family: every reviewed clip was a rear-following, stationary or adjacent-lane case rather than a real closing interaction in ego's path. The low-TTC and close-VRU miners need a path-overlap check before their clips can be treated as incidents. With 10 or 11 clips per family the intervals are wide.

## 5. Interactive clip explorer and qualitative case studies

Eight curated clips were exported as self-contained bundles: six proactive clips, one per family, and two RefAV query results. Each bundle contains 10 to 15 front-center frames at 2 Hz, the projected camera boxes of the highlighted tracks, synced 3D object poses, drivable-area polygons and lane centerlines, and the triage card. The bundles total 2.98 MB and ship under `viewer/clips/`.

The explorer (`viewer/index.html`) is a static page with no backend and no external dependencies. It shows the clip list with source, family and severity badges; the front-center frame with toggleable primary, related and other boxes; a synced bird's-eye view with an ego-centered or city-frame mode, distance rings and the ego trail; playback controls with a peak-frame marker, 0.5x, 1x and 2x speeds and keyboard shortcuts; and the triage card.

```bash
python3 -m http.server -d viewer 8000
```

**Cut-in (`cut_in_4e3fedbb`, proactive, severity 0.64, HIGH).** A car moves laterally into the ego lane ahead. The primary car is boxed in red in the camera and in the BEV throughout the clip. The card reports minimum TTC 7.35 s, minimum clearance 3.56 m, ego speed 11.4 m/s and peak deceleration 2.83 m/s². This is a moderate cut-in rather than a near miss, which the physics makes clear.

**Bicycle facing toward moving traffic (`0b86f508`, RefAV query, severity 0.54, MEDIUM).** This prompt describes object orientation, which is hard to express with geometry alone. The curated clip shows the referred bicycle and the related vehicle on the right side of the road, both visible in the front camera and in the BEV. The triage summary records a peak query score of 1.00 for the match.

**Close VRU (`close_vru_335aabef`, proactive, severity 0.17, LOW).** A wheeled rider passes close to the ego vehicle: minimum clearance 1.90 m and minimum TTC 0.91 s. The rider is visible in the BEV next to the ego vehicle, but the camera panel shows no box and the card is tagged `not-in-front-camera`. This matches the family-level result that none of the 37 close-VRU clips has its primary object in the front-center view at the peak, because these passes happen beside the vehicle, outside that camera's field of view.

## 6. Limitations and next steps

- **Aggregate accuracy.** After tightening, the hybrid is statistically tied with symbolic only (-0.05 HOTA-Temporal, CI [-0.09, +0.02]) but does not beat it. Visual evidence helps only the few prompts with appearance cues; a stronger or driving-adapted vision encoder would be needed to gain more.
- **Single-camera coverage.** Only `ring_front_center` is indexed, so side and rear events such as close VRU passes cannot be verified visually. Indexing the side ring cameras would close this gap.
- **Mining precision.** On 61 reviewed clips the miners reach 55.7% precision overall (95% Wilson CI [43.3%, 67.5%]). Low TTC (0 of 10) and close VRU (3 of 10) are the weakest families and need path-overlap and lateral-clearance checks.
- **Latency tail.** A small set of relational prompts takes seconds. Caching repeated sub-relation masks across prompts of the same log, or pruning candidate pairs earlier, should cut the p99.
- **Track-level metric.** Map fields lower HOTA-Track slightly while improving the other metrics. Understanding that trade-off needs a per-prompt breakdown.
- **Test split.** Test labels are scored on EvalAI, so all results here are on validation.

## Reproducing

```bash
python scripts/download_data.py refav
python scripts/download_data.py logs --split val
pip install -e ".[vision]"
python scripts/build_visual_index.py --out results/cp2/visual_index
python scripts/run_benchmark.py --workers 6
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmark_latency.py
python scripts/run_proactive_audit.py --workers 6
python scripts/export_clips.py --out results/cp3/clips
python scripts/generate_figures.py
```

Argoverse 2 and RefAV data are licensed CC BY-NC-SA 4.0.
