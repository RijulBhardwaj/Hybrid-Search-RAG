"""Persistent embedding cache: one .npz per embedding model, keyed by sha256 of the text."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


class CachedEmbedder:
    """Wraps an embedder; chunk embeddings are stored on disk so restarts and re-chunking skip recompute."""

    def __init__(self, inner, cache_dir: Path, model_name: str):
        self.inner = inner
        self.path = Path(cache_dir) / f"emb_{re.sub(r'[^A-Za-z0-9]+', '_', model_name)}.npz"
        self.hits = 0
        self.misses = 0

    def _load(self) -> dict[str, np.ndarray]:
        if not self.path.exists():
            return {}
        try:
            with np.load(self.path) as z:
                return {k: z[k] for k in z.files}
        except Exception:  # corrupt cache: rebuild
            return {}

    def embed(self, texts: list[str]) -> np.ndarray:
        store = self._load()
        keys = [text_key(t) for t in texts]
        missing = [i for i, k in enumerate(keys) if k not in store]
        self.hits, self.misses = len(texts) - len(missing), len(missing)
        if missing:
            new = self.inner.embed([texts[i] for i in missing])
            # drop entries from a different embedder/dimension that shares this file name
            store = {k: v for k, v in store.items() if v.shape == new[0].shape}
            if len(store) < len(keys) - len(missing):
                return self._recompute(texts, keys)
            for i, vec in zip(missing, new, strict=True):
                store[keys[i]] = np.asarray(vec, dtype=np.float32)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp.npz")
            np.savez(tmp, **store)
            tmp.replace(self.path)
        return np.stack([store[k] for k in keys])

    def _recompute(self, texts: list[str], keys: list[str]) -> np.ndarray:
        self.hits, self.misses = 0, len(texts)
        vecs = np.asarray(self.inner.embed(texts), dtype=np.float32)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, **dict(zip(keys, vecs, strict=True)))
        return vecs

    def embed_query(self, q: str) -> np.ndarray:
        return self.inner.embed_query(q)
