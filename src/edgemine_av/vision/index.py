"""Pure-NumPy visual attribute index.

The index stores L2-normalized float16 CLIP embeddings of front-center camera frames and of
projected 3D object crops at the 2 Hz evaluation timestamps, plus the camera visibility state
of every track at those timestamps. Building the index needs a vision model, but loading and
scoring it only needs NumPy, so tests and CI never import torch.

Layout on disk (one directory):
- frames.npz: log_id, timestamp_ns, camera_timestamp_ns, camera_file, embedding (F, D)
- crops.npz: log_id, track_id, timestamp_ns, bbox (C, 4) as [x0, y0, x1, y1], embedding (C, D)
- visibility.npz: log_id, track_id, timestamp_ns, state, bbox (V, 4)
- prompts.npz (optional): prompt, embedding (P, D) for precomputed query text
- meta.json: model name, pretrained tag, embedding dimension, counts
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from edgemine_av.vision.projection import CROP_VISIBLE, IN_FOV, OUT_OF_FOV

UNKNOWN = -1  # visibility not recorded (for example the track is absent or beyond 50 m)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    """L2-normalize the last axis in float32."""
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


@dataclass
class VisualIndex:
    frame_log: np.ndarray
    frame_ts: np.ndarray
    frame_cam_ts: np.ndarray
    frame_file: np.ndarray
    frame_emb: np.ndarray  # (F, D) float32, normalized
    crop_log: np.ndarray
    crop_track: np.ndarray
    crop_ts: np.ndarray
    crop_bbox: np.ndarray
    crop_emb: np.ndarray  # (C, D) float32, normalized
    vis_log: np.ndarray
    vis_track: np.ndarray
    vis_ts: np.ndarray
    vis_state: np.ndarray
    vis_bbox: np.ndarray
    prompt_text: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=str))
    prompt_emb: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    meta: dict = field(default_factory=dict)
    _frames_by_log: dict = field(default_factory=dict, repr=False)
    _crops_by_log: dict = field(default_factory=dict, repr=False)
    _vis_by_key: dict = field(default_factory=dict, repr=False)
    _prompt_lookup: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ build / io
    @classmethod
    def from_arrays(cls, **arrays) -> VisualIndex:
        idx = cls(**arrays)
        idx._finalize()
        return idx

    def _finalize(self) -> None:
        for name in ("frame_log", "crop_log", "crop_track", "vis_log", "vis_track", "frame_file"):
            setattr(self, name, np.asarray(getattr(self, name)).astype(str))
        for name in ("frame_ts", "frame_cam_ts", "crop_ts", "vis_ts"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.int64))
        self.frame_emb = normalize_rows(self.frame_emb)
        self.crop_emb = (
            normalize_rows(self.crop_emb)
            if len(self.crop_emb)
            else np.zeros((0, self.frame_emb.shape[1]), dtype=np.float32)
        )
        self.vis_state = np.asarray(self.vis_state, dtype=np.int8)
        self._frames_by_log = {}
        for i, lg in enumerate(self.frame_log.tolist()):
            self._frames_by_log.setdefault(lg, []).append(i)
        self._crops_by_log = {}
        for i, lg in enumerate(self.crop_log.tolist()):
            self._crops_by_log.setdefault(lg, []).append(i)
        self._vis_by_key = {
            (lg, tr, int(ts)): i
            for i, (lg, tr, ts) in enumerate(
                zip(
                    self.vis_log.tolist(),
                    self.vis_track.tolist(),
                    self.vis_ts.tolist(),
                    strict=True,
                )
            )
        }
        self.prompt_text = np.asarray(self.prompt_text).astype(str)
        if len(self.prompt_emb):
            self.prompt_emb = normalize_rows(self.prompt_emb)
        self._prompt_lookup = {p: i for i, p in enumerate(self.prompt_text.tolist())}

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            d / "frames.npz",
            log_id=self.frame_log,
            timestamp_ns=self.frame_ts,
            camera_timestamp_ns=self.frame_cam_ts,
            camera_file=self.frame_file,
            embedding=self.frame_emb.astype(np.float16),
        )
        np.savez_compressed(
            d / "crops.npz",
            log_id=self.crop_log,
            track_id=self.crop_track,
            timestamp_ns=self.crop_ts,
            bbox=np.asarray(self.crop_bbox, dtype=np.float32).reshape(-1, 4),
            embedding=self.crop_emb.astype(np.float16),
        )
        np.savez_compressed(
            d / "visibility.npz",
            log_id=self.vis_log,
            track_id=self.vis_track,
            timestamp_ns=self.vis_ts,
            state=self.vis_state,
            bbox=np.asarray(self.vis_bbox, dtype=np.float32).reshape(-1, 4),
        )
        if len(self.prompt_text):
            np.savez_compressed(
                d / "prompts.npz",
                prompt=self.prompt_text,
                embedding=self.prompt_emb.astype(np.float16),
            )
        meta = dict(self.meta)
        meta.update(
            num_frames=int(len(self.frame_ts)),
            num_crops=int(len(self.crop_ts)),
            num_visibility=int(len(self.vis_ts)),
            num_prompts=int(len(self.prompt_text)),
        )
        (d / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> VisualIndex:
        d = Path(directory)
        with np.load(d / "frames.npz") as f:
            frames = {k: f[k] for k in f.files}
        with np.load(d / "crops.npz") as f:
            crops = {k: f[k] for k in f.files}
        with np.load(d / "visibility.npz") as f:
            vis = {k: f[k] for k in f.files}
        prompts = {"prompt": np.zeros(0, dtype=str), "embedding": np.zeros((0, 0), np.float32)}
        if (d / "prompts.npz").exists():
            with np.load(d / "prompts.npz") as f:
                prompts = {k: f[k] for k in f.files}
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        return cls.from_arrays(
            frame_log=frames["log_id"],
            frame_ts=frames["timestamp_ns"],
            frame_cam_ts=frames["camera_timestamp_ns"],
            frame_file=frames["camera_file"],
            frame_emb=frames["embedding"],
            crop_log=crops["log_id"],
            crop_track=crops["track_id"],
            crop_ts=crops["timestamp_ns"],
            crop_bbox=crops["bbox"],
            crop_emb=crops["embedding"],
            vis_log=vis["log_id"],
            vis_track=vis["track_id"],
            vis_ts=vis["timestamp_ns"],
            vis_state=vis["state"],
            vis_bbox=vis["bbox"],
            prompt_text=prompts["prompt"],
            prompt_emb=prompts["embedding"],
            meta=meta,
        )

    # ------------------------------------------------------------------ queries
    @property
    def dim(self) -> int:
        return int(self.frame_emb.shape[1])

    @property
    def logs(self) -> list[str]:
        return sorted(self._frames_by_log)

    def prompt_embedding(self, prompt: str) -> np.ndarray | None:
        """Precomputed text embedding for a prompt, or None if it was not cached."""
        i = self._prompt_lookup.get(prompt)
        return None if i is None else self.prompt_emb[i]

    def frame_rows(self, log_id: str) -> np.ndarray:
        rows = self._frames_by_log.get(log_id, [])
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows):
            rows = rows[np.argsort(self.frame_ts[rows], kind="stable")]
        return rows

    def score_frames(self, log_id: str, text_emb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Cosine similarity of each indexed frame of a log with a text embedding.

        Returns (timestamps_ns, scores), sorted by timestamp.
        """
        rows = self.frame_rows(log_id)
        q = normalize_rows(np.asarray(text_emb, dtype=np.float32).reshape(1, -1))[0]
        return self.frame_ts[rows], self.frame_emb[rows] @ q

    def crop_rows(self, log_id: str) -> np.ndarray:
        return np.asarray(self._crops_by_log.get(log_id, []), dtype=np.int64)

    def score_crops(self, log_id: str, text_emb: np.ndarray) -> np.ndarray:
        """Cosine similarity of every crop of a log with a text embedding (crop_rows order)."""
        q = normalize_rows(np.asarray(text_emb, dtype=np.float32).reshape(1, -1))[0]
        return self.crop_emb[self.crop_rows(log_id)] @ q

    def score_tracks(
        self, log_id: str, text_emb: np.ndarray, pooling: str = "top2_mean"
    ) -> dict[str, float]:
        """Track-level visual score: pool the crop similarities of each track.

        pooling is "max", "mean" or "top2_mean" (mean of the two best crops, which is less
        sensitive to a single lucky crop than the max while staying close to the best view).
        """
        rows = self.crop_rows(log_id)
        sims = self.score_crops(log_id, text_emb)
        by_track: dict[str, list[float]] = {}
        for r, s in zip(rows.tolist(), sims.tolist(), strict=True):
            by_track.setdefault(str(self.crop_track[r]), []).append(float(s))
        out = {}
        for tr, vals in by_track.items():
            v = np.sort(np.asarray(vals))[::-1]
            if pooling == "max":
                out[tr] = float(v[0])
            elif pooling == "mean":
                out[tr] = float(v.mean())
            else:
                out[tr] = float(v[:2].mean())
        return out

    def visibility(self, log_id: str, track_id: str, timestamp_ns: int) -> int:
        """Visibility state of a track at an evaluation timestamp, or UNKNOWN."""
        i = self._vis_by_key.get((str(log_id), str(track_id), int(timestamp_ns)))
        return UNKNOWN if i is None else int(self.vis_state[i])

    def visibility_bbox(self, log_id: str, track_id: str, timestamp_ns: int) -> np.ndarray | None:
        i = self._vis_by_key.get((str(log_id), str(track_id), int(timestamp_ns)))
        if i is None or self.vis_state[i] == OUT_OF_FOV:
            return None
        return np.asarray(self.vis_bbox[i], dtype=np.float64)

    def camera_frame(self, log_id: str, timestamp_ns: int) -> tuple[int, str] | None:
        """(camera_timestamp_ns, file name) of the indexed frame for an evaluation timestamp."""
        rows = self.frame_rows(log_id)
        hit = rows[self.frame_ts[rows] == int(timestamp_ns)]
        if not len(hit):
            return None
        return int(self.frame_cam_ts[hit[0]]), str(self.frame_file[hit[0]])

    def visibility_arrays(
        self, log_id: str, track_ids: list[str], timestamps_ns: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Dense (N, T) visibility state (UNKNOWN where not recorded) and (N, T, 4) boxes.

        Only evaluation timestamps carry visibility; other columns stay UNKNOWN.
        """
        n, t_n = len(track_ids), len(timestamps_ns)
        state = np.full((n, t_n), UNKNOWN, dtype=np.int8)
        bbox = np.full((n, t_n, 4), np.nan, dtype=np.float64)
        t_index = {int(ts): j for j, ts in enumerate(np.asarray(timestamps_ns).tolist())}
        n_index = {str(tr): i for i, tr in enumerate(track_ids)}
        sel = np.nonzero(self.vis_log == str(log_id))[0]
        for k in sel.tolist():
            i = n_index.get(str(self.vis_track[k]))
            j = t_index.get(int(self.vis_ts[k]))
            if i is None or j is None:
                continue
            state[i, j] = self.vis_state[k]
            bbox[i, j] = self.vis_bbox[k]
        return state, bbox

    def crop_similarity_arrays(
        self, log_id: str, track_ids: list[str], timestamps_ns: np.ndarray, text_emb: np.ndarray
    ) -> np.ndarray:
        """Dense (N, T) crop cosine similarity, NaN where the track has no crop."""
        out = np.full((len(track_ids), len(timestamps_ns)), np.nan, dtype=np.float32)
        rows = self.crop_rows(log_id)
        if not len(rows):
            return out
        sims = self.score_crops(log_id, text_emb)
        t_index = {int(ts): j for j, ts in enumerate(np.asarray(timestamps_ns).tolist())}
        n_index = {str(tr): i for i, tr in enumerate(track_ids)}
        for r, s in zip(rows.tolist(), sims.tolist(), strict=True):
            i = n_index.get(str(self.crop_track[r]))
            j = t_index.get(int(self.crop_ts[r]))
            if i is not None and j is not None:
                out[i, j] = s
        return out


__all__ = ["CROP_VISIBLE", "IN_FOV", "OUT_OF_FOV", "UNKNOWN", "VisualIndex", "normalize_rows"]
