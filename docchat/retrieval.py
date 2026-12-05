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
    rerank_score: float | None = None


def rrf_fuse(rankings: list[list[int]], weights: list[float] | None = None,
             k: int = RRF_K) -> dict[int, float]:
    """Weighted RRF: score(d) = sum_i w_i / (k + rank_i(d)), ranks 1-based."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights, strict=True):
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


RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # ~80 MB onnx cross-encoder, CPU


class CrossEncoderReranker:
    """Lazy wrapper over fastembed's TextCrossEncoder. score(query, texts) -> list[float]."""

    def __init__(self, model_name: str = RERANK_MODEL):
        self.model_name = model_name
        self._model = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._model = TextCrossEncoder(model_name=self.model_name)
        return [float(x) for x in self._model.rerank(query, texts)]


def indexed_text(chunk: Chunk, headers: bool) -> str:
    """Text used for BM25 / embedding. With headers, prefix the document and page (contextual header)."""
    return f"{chunk.doc} (page {chunk.page}): {chunk.text}" if headers else chunk.text


class HybridIndex:
    """embedder needs .embed(list[str]) -> (n,d) normalised and .embed_query(str) -> (d,).
    headers=True prepends "<doc> (page N): " to each chunk before BM25/embedding (not to the shown text).
    reranker needs .score(query, texts) -> list[float]."""

    def __init__(self, chunks: list[Chunk], embedder=None, embeddings: np.ndarray | None = None,
                 headers: bool = False, reranker=None):
        self.chunks = chunks
        self.embedder = embedder
        self.headers = headers
        self.reranker = reranker
        texts = [indexed_text(c, headers) for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) or ["_"] for t in texts]) if chunks else None
        if embeddings is None and embedder is not None and chunks:
            embeddings = embedder.embed(texts)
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

    def dense_sims(self, query: str) -> np.ndarray | None:
        return self.embeddings @ self.embedder.embed_query(query) if self.has_dense else None

    def dense_ranking(self, query: str, sims: np.ndarray | None = None) -> list[int]:
        if sims is None:
            sims = self.dense_sims(query)
        if sims is None:
            return []
        return [int(i) for i in np.argsort(-sims, kind="stable")]

    @property
    def has_reranker(self) -> bool:
        return self.reranker is not None

    def search(self, query: str, k: int = 5, mode: str = "hybrid", alpha: float = 0.5,
               rerank: bool = False, pool: int = 20) -> list[Hit]:
        """mode: bm25 | dense | hybrid. alpha = weight of dense in hybrid (0..1).
        rerank=True re-scores the top `pool` first-stage hits with the cross-encoder."""
        if not self.chunks:
            return []
        if rerank and self.reranker is not None:
            cands = self.search(query, k=max(pool, k), mode=mode, alpha=alpha)
            scores = self.reranker.score(query, [indexed_text(h.chunk, self.headers) for h in cands])
            order = sorted(range(len(cands)), key=lambda i: (-scores[i], i))[:k]
            return [Hit(cands[i].chunk, scores[i], cands[i].bm25_rank, cands[i].dense_rank, scores[i])
                    for i in order]
        sims = self.dense_sims(query)
        b, d = self.bm25_ranking(query), self.dense_ranking(query, sims)
        b_rank = {i: r for r, i in enumerate(b, 1)}
        d_rank = {i: r for r, i in enumerate(d, 1)}
        if mode == "bm25" or (mode == "hybrid" and not d):
            scores = {i: float(s) for i, s in zip(b, self.bm25.get_scores(tokenize(query))[b], strict=True)}
        elif mode == "dense":
            if not d:
                raise ValueError("dense retrieval unavailable")
            scores = {i: float(sims[i]) for i in d}
        else:
            scores = rrf_fuse([b, d], [1 - alpha, alpha])
        top = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        return [Hit(self.chunks[i], scores[i], b_rank.get(i), d_rank.get(i)) for i in top]
