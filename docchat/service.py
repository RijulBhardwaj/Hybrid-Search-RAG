"""Glue: load documents, build the index, locate bundled sample data."""
from __future__ import annotations

import os
from pathlib import Path

from . import retrieval
from .cache import CachedEmbedder
from .chunking import chunk_document
from .extract import extract_pages, load_pages_cached
from .retrieval import HybridIndex

DATA = Path(__file__).resolve().parent.parent / "data"
SAMPLE_NAME = "HealthyHeart.pdf"
SAMPLE_PDF = DATA / SAMPLE_NAME
SAMPLE_CACHE = DATA / "HealthyHeart.pages.json"
SAMPLE_QA = DATA / "eval_qa.json"
HARD_QA = DATA / "eval_hard.json"
DISTRACTORS = DATA / "distractor_docs.json"
DEFAULT_CACHE = Path(os.environ.get("DOCCHAT_CACHE", Path.home() / ".cache" / "docchat"))


def sample_pages() -> list[str]:
    return load_pages_cached(SAMPLE_PDF, SAMPLE_CACHE)


def build_index(docs: dict[str, list[str]], size: int, overlap: int, dense: bool = True,
                headers: bool = False, rerank: bool = False, cache_dir: Path | None = None) -> HybridIndex:
    """docs: name -> list of page texts. cache_dir persists chunk embeddings across restarts."""
    chunks = []
    for name, pages in docs.items():
        chunks += chunk_document(name, pages, size, overlap, start_id=len(chunks))
    embedder = retrieval.FastEmbedder() if dense else None
    if embedder is not None and cache_dir is not None:
        embedder = CachedEmbedder(embedder, cache_dir, retrieval.MODEL_NAME)
    reranker = retrieval.CrossEncoderReranker() if rerank else None
    return HybridIndex(chunks, embedder, headers=headers, reranker=reranker)


def distractor_docs() -> dict[str, list[str]]:
    """Synthetic distractor documents (written for this repo) used by the hard eval set."""
    import json
    return json.loads(DISTRACTORS.read_text(encoding="utf-8"))


def read_upload(name: str, data: bytes, use_ocr: bool) -> tuple[list[str], int]:
    return extract_pages(data, use_ocr=use_ocr)
