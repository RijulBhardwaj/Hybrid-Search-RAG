"""Glue: load documents, build the index, locate bundled sample data."""
from __future__ import annotations

from pathlib import Path

from . import retrieval
from .chunking import chunk_document
from .extract import extract_pages, load_pages_cached
from .retrieval import HybridIndex

DATA = Path(__file__).resolve().parent.parent / "data"
SAMPLE_NAME = "HealthyHeart.pdf"
SAMPLE_PDF = DATA / SAMPLE_NAME
SAMPLE_CACHE = DATA / "HealthyHeart.pages.json"
SAMPLE_QA = DATA / "eval_qa.json"


def sample_pages() -> list[str]:
    return load_pages_cached(SAMPLE_PDF, SAMPLE_CACHE)


def build_index(docs: dict[str, list[str]], size: int, overlap: int, dense: bool = True) -> HybridIndex:
    """docs: name -> list of page texts."""
    chunks = []
    for name, pages in docs.items():
        chunks += chunk_document(name, pages, size, overlap, start_id=len(chunks))
    embedder = retrieval.FastEmbedder() if dense else None
    return HybridIndex(chunks, embedder)


def read_upload(name: str, data: bytes, use_ocr: bool) -> tuple[list[str], int]:
    return extract_pages(data, use_ocr=use_ocr)
