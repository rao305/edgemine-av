# EdgeMine AV

Local, zero-API-cost long-tail scenario mining and incident triage on real Argoverse 2 driving video, synced 3D tracks and HD maps.

EdgeMine AV answers natural-language scenario queries such as "bicycle facing toward moving traffic" on the RefAV validation split, and mines six long-tail risk families without any query: cut-in, hard brake, close VRU, unprotected turn, lane change and low TTC. Every result becomes a plain-English triage card with a timestamp window, severity tier and measured physics. Prompts are compiled by a deterministic grammar and visual evidence comes from a local OpenCLIP ViT-B-32 index, so nothing calls an external API.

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

The router keeps the symbolic score for tracks the front camera cannot see, leans on visual evidence when a prompt has visual cues or the compiler cannot cover it fully, and otherwise uses vision as a bounded verifier. Router weights are fixed design constants, not tuned on validation labels.

## RefAV validation benchmark

150 validation logs, 1,500 (log, prompt) pairs, 403 prompts, official RefAV metrics on a 0-100 scale. Latency is single-process CPU time per pair.

| System | HOTA-Temporal | HOTA-Track | Timestamp BA | Log BA | CPU p50 / p95 (ms) |
|---|---|---|---|---|---|
| Symbolic only | **35.54** | 36.32 | **70.77** | **70.86** | 6.1 / 192.3 |
| Hybrid (router + map) | 34.91 | 35.99 | 70.62 | 70.51 | 72.5 / 250.2 |
| Hybrid, no router | 34.02 | 34.38 | 68.57 | 67.02 | - |
| Hybrid, no map | 32.11 | 37.12 | 68.98 | 68.20 | - |
| Symbolic, no map | 32.51 | 37.28 | 69.01 | 68.88 | - |
| Vision only | 18.44 | 27.70 | 56.26 | 50.01 | 64.1 / 69.5 |

Paired log-clustered bootstrap intervals (2,000 resamples): hybrid beats vision only by +16.46 HOTA-Temporal (95% CI [+14.36, +17.72]) and the fixed-combination hybrid without the router by +0.88 ([+0.33, +1.69]), but trails symbolic only by -0.63 ([-1.27, -0.24]).

For context, the published CVPR 2026 challenge **test** leaderboard lists RefProg (RefAV baseline) at 26.27 HOTA-Temporal, HYU_OASIS at 38.50 and Argonaut at 37.04. Those test-split numbers come from systems that use cloud LLMs, so they are not directly comparable with the local CPU validation results above.

## Quickstart

```bash
pip install -e .
pytest
python3 -m http.server -d viewer 8000   # open http://localhost:8000
```

## Limitations

- Zero-shot CLIP ViT-B-32 lowers aggregate HOTA-Temporal by 0.63 versus symbolic only, mostly on prompts that 3D geometry already resolves.
- The single front-center camera misses side-passing close VRUs: none of the 37 mined close-VRU clips has its primary object in view at the peak.
- The proactive audit sampled 161 clips, but manual precision review is pending, so no mining precision is reported yet.
- Latency has a heavy tail: hybrid p99 is about 2.5 s, although p95 stays well under the 1 s target.

Details: [technical report](docs/report.md) and [evaluation protocol](docs/protocol.md).

*Preview clips and GIFs derived from the Argoverse 2 Sensor dataset (CC BY-NC-SA 4.0).*
