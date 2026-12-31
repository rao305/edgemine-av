# EdgeMine AV

Local, zero-API-cost long-tail scenario mining and incident triage on real Argoverse 2 driving video.

![Side-by-side demo GIFs: proactive cut-in clip (front-center camera with projected 3D boxes and synced bird's-eye view) and RefAV query clip for bicycle facing toward moving traffic.](docs/figures/readme_hero.gif)

EdgeMine AV answers natural-language scenario queries such as "bicycle facing toward moving traffic" on the RefAV validation split, and mines six long-tail risk families without any query: cut-in, hard brake, close VRU, unprotected turn, lane change and low TTC. Every result becomes a triage card with measured physics. A deterministic grammar compiles prompts and a local OpenCLIP ViT-B-32 index supplies visual evidence, so nothing calls an external API.

<p align="center">
  <img src="docs/figures/demo_cut_in.gif" width="49%" alt="Proactive cut-in clip: front-center camera with projected 3D boxes and synced bird's-eye view">
  <img src="docs/figures/demo_refav_bicycle.gif" width="49%" alt="RefAV query clip for bicycle facing toward moving traffic">
</p>

## How it works

```mermaid
flowchart LR
    A[Argoverse 2 logs<br/>3D tracks, ego poses, HD map] --> B[Scene context]
    P[Text prompt] --> C[Deterministic compiler]
    C --> D[Symbolic predicate engine]
    B --> D
    B --> M[Proactive risk miners<br/>6 families]
    V[ring_front_center frames] --> I[Local CLIP index]
    P --> I
    D --> R[Evidence-aware hybrid router]
    I --> R
    R --> E[Official RefAV metrics]
    R --> T[Triage cards]
    M --> T
    T --> X[Clip explorer]
```

The router keeps the symbolic score for tracks the front camera cannot see, reranks with CLIP only for prompts with visual cues or incomplete compiler coverage, and returns the exact symbolic score otherwise. Its constants are fixed, not tuned on validation labels.

## RefAV validation benchmark

150 validation logs, 1,500 (log, prompt) pairs, official RefAV metrics on a 0-100 scale. Latency is single-process CPU time per pair.

| System | HOTA-Temporal | HOTA-Track | Timestamp BA | Log BA | CPU p50 / p95 (ms) |
|---|---|---|---|---|---|
| Symbolic only | **35.54** | 36.32 | **70.77** | **70.86** | 6.2 / 179.9 |
| Hybrid (router + map) | 35.49 | 36.29 | 70.71 | **70.86** | 73.9 / 255.7 |
| Hybrid, no router | 34.02 | 34.38 | 68.57 | 67.02 | - |
| Hybrid, no map | 32.46 | 37.25 | 68.95 | 68.88 | - |
| Symbolic, no map | 32.51 | 37.28 | 69.01 | 68.88 | - |
| Vision only | 18.44 | 27.70 | 56.26 | 50.01 | 63.4 / 78.8 |

Paired log-clustered bootstrap (2,000 resamples): hybrid beats vision only by +17.04 HOTA-Temporal (95% CI [+15.10, +18.41]) and the hybrid without the router by +1.46 ([+0.90, +2.54]). Against symbolic only it differs by -0.05 ([-0.09, +0.02]), a statistical tie.

For context, the published CVPR 2026 **test** leaderboard lists RefProg at 26.27 HOTA-Temporal and Argonaut at 37.04, from systems using cloud LLMs, so they are not directly comparable.

## Quickstart

```bash
pip install -e .
pytest
python3 -m http.server -d viewer 8000   # open http://localhost:8000
```

Live demo: https://rao305.github.io/edgemine-av/

## Proactive mining audit

A manual review of 61 stratified clips from the 435 mined clips found 55.7% precision (95% Wilson CI [43.3%, 67.5%]). Hard brake (10/10) and unprotected turn (10/11) are reliable, while low TTC (0/10) mostly flags rear-following, stationary or adjacent-lane objects.

## Limitations

- The tightened hybrid router ties symbolic only but does not beat it; few RefAV prompts carry appearance cues that vision can add.
- The single front-center camera misses side-passing close VRUs: none of the 37 mined close-VRU clips has its primary object in view at the peak.
- Low TTC and close VRU clips need review before triage.
- Latency has a heavy tail: hybrid p99 is about 2.5 s, though p95 stays under 1 s.

Details: [technical report](docs/report.md) and [evaluation protocol](docs/protocol.md).

*Preview clips and GIFs derived from the Argoverse 2 Sensor dataset (CC BY-NC-SA 4.0).*
