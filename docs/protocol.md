# Evaluation protocol

Status: frozen at CP0. Any later change is recorded in the changelog at the end, with the reason.

## 1. Dataset

RefAV / Argoverse 2 Scenario Mining (CVPR 2026), built on the Argoverse 2 Sensor dataset.
Both are public on the `argoverse` S3 bucket and can be read anonymously over HTTPS, with no
account, login or approval. License: CC BY-NC-SA 4.0. Raw Argoverse 2 logs are not redistributed in this repository; 8 downsampled preview clips (`viewer/clips/`) and 2 preview GIFs (`docs/figures/`) are bundled with attribution under CC BY-NC-SA 4.0 for non-commercial demo replay.

- Scenario mining add-on: `s3://argoverse/tasks/scenario_mining/`
- Sensor logs: `s3://argoverse/datasets/av2/sensor/val/<log_id>/`

Verified on 2026-12-23 by anonymous listing and download. Every downloaded file matched its
S3 size, and its MD5 where the ETag is a plain MD5.

### 1.1 RefAV splits

| Split | Logs | (log, prompt) pairs | Unique prompts | Prompts per log |
|---|---|---|---|---|
| train | 700 | 7,000 | 273 | 10 |
| val | 150 | 1,500 | 403 | 10 |
| test | 150 | 1,500 | 417 | 10 |

Test labels are not public (the test split is scored on EvalAI), so all development and the
head-to-head comparison in this project use the validation split.

Validation split (`scenario_mining_val_annotations.feather`, 1,128,373,802 bytes, 17,254,820 rows):

- 1,054 positive and 446 negative (log, prompt) pairs. A pair is positive when at least one
  cuboid is labeled `REFERRED_OBJECT`.
- All 403 prompts have at least one positive and one negative log (2 to 8 logs per prompt,
  median 3). Log-level balanced accuracy is therefore defined for every prompt.
- `mining_category` counts: OTHER_OBJECT 16,918,979, REFERRED_OBJECT 209,977,
  RELATED_OBJECT 125,864. `generation_type`: procedural 13,689,741, manual 3,565,079.
- The pair lists and the annotation file contain exactly the same 1,500 (log, prompt) pairs.
- All 150 RefAV validation logs are in the Argoverse 2 Sensor `val` split.
- Lidar timestamps are at 10 Hz (about 100.2 ms apart), 151 to 197 per log. The official
  evaluation keeps every 5th timestamp (2 Hz), which gives 31 to 40 evaluation timestamps per
  pair and 48,060 evaluation timestamps over the split.
- The mining annotations are the sensor cuboids plus one `EGO_VEHICLE` cuboid per timestamp,
  repeated for each of the 10 prompts of the log. Cuboid poses are in the egovehicle frame.

File hashes (SHA-256):

| File | Bytes | SHA-256 |
|---|---|---|
| `log_prompt_pairs_val.json` | 89,160 | `93f32bbc841e9375837bfc66ce777485599ca423976bf5151a5dc92b945a0f0c` |
| `scenario_mining_val_annotations.feather` | 1,128,373,802 | `e461e51057fdf347a11bdd60609e7de0b0bd8d0eb199314b3fd73c50106d48c9` |
| `log_prompt_pairs_train.json` | 401,393 | `69e6ab25fe406da09703ba4402c1d9421170a1a925f2a20bc5055570957cac7b` |
| `log_prompt_pairs_test.json` | 88,860 | `f9b2cf3432bd5f2772cecb2028da9939e44eb64f13149d55e107190877f257ea` |

### 1.2 Sensor log files for the 150 validation logs

| Content | Files | Bytes |
|---|---|---|
| `annotations.feather` (3D cuboid tracks, 10 Hz) | 150 | 90,475,364 |
| `city_SE3_egovehicle.feather` (ego poses) | 150 | 24,897,524 |
| `calibration/` (intrinsics, sensor extrinsics) | 300 | 1,485,968 |
| `map/` (vector map archive, ground height, raster Sim2) | 450 | 238,114,889 |
| Total tracks + poses + calibration + maps | 1,050 | 354,973,745 |
| `sensors/cameras/ring_front_center/` (all frames) | 47,930 | 13,735,729,146 |
| front center, every 10th frame (about 2 Hz) | 4,807 | 1,377,393,683 |
| front center, every 5th frame (about 4 Hz) | 9,613 | 2,754,609,849 |

For CP0 the full front-center camera stream of two validation logs was downloaded:
20dd185d (397 frames, 91,379,292 bytes) and 5f278cdd (319 frames, 65,264,388 bytes).
Lidar sweeps and the other six cameras are not downloaded.

Camera facts, checked on log 20dd185d:

- `ring_front_center` images are 1550 x 2048 JPEG (portrait), about 20 Hz.
- Intrinsics for that camera: fx = fy = 1780.83 px, cx = 769.41, cy = 1019.49.
- Camera timestamps are not equal to lidar timestamps. The nearest camera frame is about
  10 ms before each lidar timestamp (median about 9.8 ms on the sampled frames).
- Argoverse images are undistorted, and the official projection is a plain pinhole model, so
  the stored k1, k2, k3 are not applied. Projection was checked visually: projected 3D
  cuboids line up with vehicles in the image after moving the cuboids from the lidar-time ego
  frame to the camera-time ego frame through the city frame.

Reproduction:

    python scripts/download_data.py refav
    python scripts/download_data.py logs
    python scripts/download_data.py camera --logs 2
    python scripts/download_data.py verify --write

`data/manifest.json` stores the byte size and SHA-256 of every local data file.

## 2. Official metrics

Source: `av2.evaluation.scenario_mining.eval.evaluate` from the av2-api fork used by RefAV
(github.com/CainanD/av2-api-sm, commit c8412d2), called by `refAV/eval.py` in
github.com/CainanD/RefAV (commit 5c5be64). Our implementation is
`src/edgemine_av/evaluation/metrics.py`.

Input format: a dict keyed by `(log_id, prompt)`. Each value is a list of frames ordered by
`timestamp_ns`. Frames carry `translation_m` (city frame), `ego_translation_m`, `label`
(0 referred, 1 related, 2 other), `track_id` and `score`.

Preprocessing, in order:

1. Ground truth is built at 2 Hz (every 5th lidar timestamp), with cuboids moved to the city frame.
2. Objects farther than 50 m (xy) from the ego vehicle are removed from labels and predictions.
3. Objects with no cuboid vertex inside the map ROI are removed. The ROI is the drivable area
   dilated by 5 m on a 10 cm raster. The official code does this when it is given the dataset
   directory.
4. A ground-truth timestamp is positive if a referred object remains after filtering, ambiguous
   (`is_positive = None`) if it had referred objects but all were filtered out, and negative
   otherwise. Ambiguous timestamps are left out of the timestamp metric. If every timestamp of a
   pair is ambiguous, the pair is left out of both temporal metrics.

Per prompt (each prompt is treated as a class):

- **Log BA** = (TPR + TNR) / 2 over the (log, prompt) pairs of that prompt. A log is predicted
  positive if any of its timestamps contains a referred object. A rate whose denominator is zero
  counts as 1.
- **Timestamp BA** = (TPR + TNR) / 2 over the non-ambiguous evaluation timestamps of that prompt.
- **HOTA-Temporal**: HOTA (Luiten et al., 2020) over referred objects, counting a referred track
  only at the timestamps where it is referred. Similarity is
  `max(0, 1 - d_xy / 2 m)`, HOTA is averaged over alpha = 0.05, 0.10, ..., 0.95, and sequences
  of the same prompt are combined by TrackEval's detection-weighted combination.
- **HOTA-Track**: the same, after every track that is referred at any timestamp is marked
  referred for its whole life, in both labels and predictions.

Score thresholds: for HOTA, the official code tries 10 score thresholds per prompt, placed at
recall levels evenly spaced from 0.1 to 1.0, and keeps the best HOTA for that prompt. Log BA and
Timestamp BA are computed on the predictions filtered with the thresholds chosen by the
HOTA-Temporal pass. Predictions with a constant score are not affected by this step.

Each reported metric is the mean over prompts, on a 0-100 scale.

Verification: on 40 random synthetic benchmarks with several prompts, varying scores, missed
detections, false positives and empty predictions, and on 12 more with ambiguous timestamps and
temporal-only predictions, our four metrics matched the official implementation to within
6e-6 (0-100 scale). The official code parses string keys by position and assumes 36-character
log ids, so tuple keys `(log_id, prompt)` are used everywhere.

Not yet reproduced: the ROI filter (step 3) and the official ground-truth `is_positive` flags
that depend on it. Until that is added, timestamp labels come from the referred objects within
50 m. This is tracked as gate G5.

## 3. Confidence intervals

Paired bootstrap, 2,000 resamples, seed 0, percentile 95% interval. The resampling unit is the
log: all (log, prompt) pairs of a sampled log move together, because pairs from the same log
are correlated. For each resample all four metrics are recomputed for both systems, and the
interval is taken over the paired difference. Implemented by `paired_bootstrap_ci`.

## 4. Systems compared

All systems use the same ground-truth 3D cuboid tracks from `annotations.feather`, so the
comparison measures scenario mining rather than perception.

| System | Input | Output |
|---|---|---|
| Symbolic-only | prompt compiled to predicates over 3D tracks and the HD map | referred tracks per timestamp |
| Vision-only | prompt matched against a local visual index of front-center frames | positive timestamps (temporal), tracks via frame-level assignment |
| Hybrid | evidence-aware router that combines symbolic predicates and visual cues | referred tracks per timestamp |

Ablations planned for CP3: Hybrid without the router (fixed combination), without visual cues,
without map predicates, and with each proactive risk miner family removed.

The train split (7,000 pairs) may be used to fit thresholds and router weights. The validation
split is only used for reporting.

## 5. Proactive long-tail mining audit

Separately from prompt-driven retrieval, the miner proposes clips for fixed event families:
cut-in, hard brake, close VRU, unprotected turn, lane change and low TTC. For each family a
random sample of proposed clips (at least 30 per family where available) is checked by
reviewing the synced front-camera frames and BEV, and precision is reported with a Wilson 95%
interval. The review protocol and reviewer are recorded with the results.

## 6. Latency

Single process on CPU, no GPU. For each of the 1,500 validation pairs, wall-clock time is
measured from receiving the prompt to producing the prediction for that pair, excluding data
loading from disk. Report p50 and p95 over pairs after one warm-up pass, with the CPU model
and thread count. Target: p95 below 1 s per pair for every system, with no external API calls.

## 7. Published reference numbers

External results from the CVPR 2026 Argoverse 2 Scenario Mining Challenge leaderboard, **test
split**. They are not validation numbers and are not directly comparable to our validation
results. Sources: HYU_OASIS repository results table, arXiv 2606.09180 (leaderboard table),
and the Argonaut paper (arXiv 2612.23374), which identifies the leaderboard entry "MTL" as
Argonaut.

| Entry | HOTA-Temporal | HOTA-Track | Timestamp BA | Log BA |
|---|---|---|---|---|
| RefProg (RefAV baseline) | 26.27 | 36.18 | 68.07 | 70.46 |
| HYU_OASIS (1st, spatiotemporal track) | 38.50 | 52.63 | 74.32 | 77.12 |
| Argonaut (MTL, 2nd) | 37.04 | 55.11 | 75.50 | 80.75 |

Argonaut also reports a validation ablation: full system 35.62 / 51.34 / 74.35 / 78.75,
all-symbolic 34.37 / 50.43 / 67.68 / 71.08, all-visual 27.00 / 41.23 / 68.22 / 72.43
(HOTA-Temporal / HOTA-Track / Timestamp BA / Log BA).

## 8. Pass/fail gates

| Gate | Checkpoint | Criterion |
|---|---|---|
| G0 | CP0 | Anonymous access to RefAV and AV2 Sensor val verified; dataset counts and hashes recorded; selective download under 2 GB for tracks, maps and labels. |
| G1 | CP0 | `pytest`, `ruff check` and `ruff format --check` pass locally; CI workflow runs the same checks. |
| G2 | CP0 | Metric implementation matches the official evaluator on synthetic cases, including perfect, empty and ambiguous cases. |
| G3 | CP1 | Atomic predicate engine and NL-to-predicate compiler implemented with unit tests for every predicate family; deterministic output. |
| G4 | CP1 | Proactive miners (cut-in, hard brake, close VRU, unprotected turn, lane change, TTC) implemented and unit tested on synthetic tracks. |
| G5 | CP3 | Official ground-truth preprocessing reproduced, including ROI filtering and ambiguous timestamps, checked against the official conversion code. |
| G6 | CP2 | Visual index built locally from front-center frames with no API keys; triage cards generated for real clips with timestamp window, severity and measured physics. |
| G7 | CP3 | All 1,500 validation pairs evaluated for Symbolic-only, Vision-only and Hybrid, with paired bootstrap 95% CIs. |
| G8 | CP3 | Hybrid beats Symbolic-only on HOTA-Temporal with the 95% CI of the difference above zero, and p95 query latency below 1 s per pair on CPU. |
| G9 | CP4 | `viewer/index.html` loads in headless Chrome with 0 console errors and 0 missing assets; README is 400-600 words; CI green. No public deployment without explicit approval. |

## Changelog

- 2026-12-23: frozen at CP0.
