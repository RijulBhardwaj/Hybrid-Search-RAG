"""BM25 + dense retrieval fused with weighted Reciprocal Rank Fusion."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, tokenize

MODEL_NAME = "BAAI/bge-small-en-v1.5"  # fastembed/onnx, ~130MB, CPU
RRF_K = 60


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


def rrf_fuse(rankings: list[list[int]], weights: list[float] | None = None, k: int = RRF_K) -> dict[int, float]:
    """Weighted RRF: score(d) = sum_i w_i / (k + rank_i(d)), ranks 1-based."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights):
        for r, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + r)
    return scores


class FastEmbedder:
    """Lazy wrapper over fastembed (onnx, no torch)."""

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self._model = None

    def _get(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        arr = np.array(list(self._get().embed(texts)), dtype=np.float32)
        return arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9, None)

    def embed_query(self, q: str) -> np.ndarray:
        arr = np.array(list(self._get().query_embed([q])), dtype=np.float32)
        return arr[0] / max(float(np.linalg.norm(arr[0])), 1e-9)


class HybridIndex:
    """embedder needs .embed(list[str]) -> (n,d) normalised and .embed_query(str) -> (d,)."""

    def __init__(self, chunks: list[Chunk], embedder=None, embeddings: np.ndarray | None = None):
        self.chunks = chunks
        self.embedder = embedder
        self.bm25 = BM25Okapi([tokenize(c.text) or ["_"] for c in chunks]) if chunks else None
        if embeddings is None and embedder is not None and chunks:
            embeddings = embedder.embed([c.text for c in chunks])
        self.embeddings = embeddings

    @property
    def has_dense(self) -> bool:
        return self.embeddings is not None and self.embedder is not None

    def bm25_ranking(self, query: str) -> list[int]:
        if not self.chunks:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores, kind="stable")
        return [int(i) for i in order]

    def dense_ranking(self, query: str) -> list[int]:
        if not self.has_dense:
            return []
        sims = self.embeddings @ self.embedder.embed_query(query)
        return [int(i) for i in np.argsort(-sims, kind="stable")]

    def search(self, query: str, k: int = 5, mode: str = "hybrid", alpha: float = 0.5) -> list[Hit]:
        """mode: bm25 | dense | hybrid. alpha = weight of dense in hybrid (0..1)."""
        if not self.chunks:
            return []
        b, d = self.bm25_ranking(query), self.dense_ranking(query)
        b_rank = {i: r for r, i in enumerate(b, 1)}
        d_rank = {i: r for r, i in enumerate(d, 1)}
        if mode == "bm25" or (mode == "hybrid" and not d):
            scores = {i: float(s) for i, s in zip(b, self.bm25.get_scores(tokenize(query))[b])}
        elif mode == "dense":
            if not d:
                raise ValueError("dense retrieval unavailable")
            sims = self.embeddings @ self.embedder.embed_query(query)
            scores = {i: float(sims[i]) for i in d}
        else:
            scores = rrf_fuse([b, d], [1 - alpha, alpha])
        top = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        return [Hit(self.chunks[i], scores[i], b_rank.get(i), d_rank.get(i)) for i in top]
