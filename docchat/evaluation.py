"""Retrieval evaluation: hit@k and MRR at page level for bm25 / dense / hybrid."""
from __future__ import annotations

import json
from pathlib import Path

from .retrieval import HybridIndex

MODES = ["bm25", "dense", "hybrid"]


def load_qa(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(index: HybridIndex, qa: list[dict], ks=(1, 3, 5), alpha: float = 0.5,
             modes=MODES, depth: int = 10) -> list[dict]:
    """A query is a hit@k if any of the top-k chunks lies on a gold page. MRR uses the first
    such chunk's rank within the top `depth` chunks (0 if none)."""
    rows = []
    for mode in modes:
        if mode != "bm25" and not index.has_dense:
            continue
        hits_at = {k: 0 for k in ks}
        rr = 0.0
        for item in qa:
            gold = set(item["pages"])
            ranked = index.search(item["q"], k=depth, mode=mode, alpha=alpha)
            first = next((r for r, h in enumerate(ranked, 1) if h.chunk.page in gold), None)
            if first:
                rr += 1 / first
                for k in ks:
                    hits_at[k] += first <= k
        n = len(qa)
        row = {"method": mode, "n_questions": n, "MRR": rr / n}
        row.update({f"hit@{k}": hits_at[k] / n for k in ks})
        rows.append(row)
    return rows
