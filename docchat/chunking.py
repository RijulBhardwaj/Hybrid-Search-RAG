"""Word-window chunking with overlap, tracking the source page."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: int
    doc: str
    page: int  # 1-based
    text: str


def chunk_words(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be in [0, size)")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def chunk_document(doc: str, pages: list[str], size: int = 120, overlap: int = 30,
                   start_id: int = 0) -> list[Chunk]:
    chunks = []
    for pno, text in enumerate(pages, 1):
        for piece in chunk_words(text, size, overlap):
            chunks.append(Chunk(start_id + len(chunks), doc, pno, piece))
    return chunks


_TOKEN = re.compile(r"[a-z0-9]+")
STOP = frozenset(
    ("a an the of and or to in on for is are was were be it its that this with as by at from what how do "
     "does can i you your").split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]
