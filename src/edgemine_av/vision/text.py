"""Text embeddings for visual queries, with a cache-first lookup.

Query latency should not depend on loading a neural text encoder, so prompt embeddings that
were computed once when the index was built are served from the index cache. For prompts that
are not cached, OpenClipTextEncoder loads the frozen OpenCLIP text tower on demand (only when
the optional vision dependencies are installed). No network call is made at query time once
the model weights are cached locally, and no API key is used.
"""

from __future__ import annotations

import numpy as np

from edgemine_av.vision.index import VisualIndex, normalize_rows


class OpenClipTextEncoder:
    """Frozen OpenCLIP text tower. Imports torch and open_clip lazily."""

    def __init__(self, model_name: str, pretrained: str, device: str = "cpu"):
        import open_clip
        import torch

        self._torch = torch
        self.model = open_clip.create_model(model_name, pretrained=pretrained)
        self.model.eval().to(device)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.device = device

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        torch = self._torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                tok = self.tokenizer(texts[i : i + batch_size]).to(self.device)
                feats = self.model.encode_text(tok).float().cpu().numpy()
                out.append(feats)
        if not out:
            return np.zeros((0, 0), dtype=np.float32)
        return normalize_rows(np.concatenate(out, axis=0))


class TextEncoder:
    """Cache-first text encoder.

    lookup order: in-memory cache, precomputed prompt embeddings in the index, then the
    optional OpenCLIP encoder. Raises KeyError when a text is unknown and no model is given.
    """

    def __init__(self, index: VisualIndex | None = None, model: OpenClipTextEncoder | None = None):
        self.index = index
        self.model = model
        self._cache: dict[str, np.ndarray] = {}
        self.cache_hits = 0
        self.model_calls = 0

    def encode(self, text: str) -> np.ndarray:
        if text in self._cache:
            self.cache_hits += 1
            return self._cache[text]
        if self.index is not None:
            emb = self.index.prompt_embedding(text)
            if emb is not None:
                self._cache[text] = emb
                self.cache_hits += 1
                return emb
        if self.model is None:
            raise KeyError(f"no cached embedding for {text!r} and no text model available")
        emb = self.model.encode([text])[0]
        self.model_calls += 1
        self._cache[text] = emb
        return emb
