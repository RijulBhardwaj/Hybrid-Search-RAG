"""Retrieval evaluation: hit@k and MRR (document + page level) for bm25 / dense / hybrid / hybrid+rerank."""
from __future__ import annotations

import json
from pathlib import Path

from .retrieval import HybridIndex

MODES = ["bm25", "dense", "hybrid"]
RERANK = "hybrid+rerank"


def load_qa(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_gold(item: dict, hit) -> bool:
    """A chunk is gold if it is on a gold page and (when the item names a doc) in that doc."""
    return hit.chunk.page in set(item["pages"]) and item.get("doc", hit.chunk.doc) == hit.chunk.doc


def _first_ranks(index: HybridIndex, qa: list[dict], depth: int, **search_kw) -> list[int | None]:
    """Rank (1-based) of the first gold chunk per question, or None; computed once per config."""
    out = []
    for item in qa:
        ranked = index.search(item["q"], k=depth, **search_kw)
        out.append(next((r for r, h in enumerate(ranked, 1) if _is_gold(item, h)), None))
    return out


def _summarise(firsts: list[int | None], ks) -> dict:
    n = len(firsts)
    row = {"n_questions": n, "MRR": sum(1 / f for f in firsts if f) / n}
    row.update({f"hit@{k}": sum(1 for f in firsts if f and f <= k) / n for k in ks})
    return row


def evaluate(index: HybridIndex, qa: list[dict], ks=(1, 3, 5), alpha: float = 0.5,
             modes=MODES, depth: int = 10, rerank: bool | None = None, pool: int = 20,
             by_type: bool = False) -> list[dict]:
    """A query is a hit@k if any of the top-k chunks is gold (see _is_gold). MRR uses the first
    gold chunk's rank within the top `depth` chunks (0 if none). rerank (default: whenever the
    index has a reranker) adds a 'hybrid+rerank' row. by_type adds one row per (method, item['type'])."""
    if rerank is None:
        rerank = index.has_reranker
    configs = [(m, {"mode": m}) for m in modes if m == "bm25" or index.has_dense]
    if rerank and index.has_reranker:
        configs.append((RERANK, {"mode": "hybrid", "rerank": True, "pool": pool}))
    rows = []
    for name, kw in configs:
        firsts = _first_ranks(index, qa, depth, alpha=alpha, **kw)
        rows.append({"method": name, **_summarise(firsts, ks)})
        if by_type:
            for t in sorted({q.get("type", "other") for q in qa}):
                sub = [f for f, q in zip(firsts, qa, strict=True) if q.get("type", "other") == t]
                rows.append({"method": name, "type": t, **_summarise(sub, ks)})
    return rows
