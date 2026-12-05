"""Deterministic faithfulness check: is every answer sentence supported by the chunks it cites?

No LLM needed. For each sentence we (1) extract [page] citations, (2) check the cited pages were
actually retrieved, and (3) measure how many of the sentence's content words (including numbers)
appear in the cited chunks. This is a lexical proxy: it catches invented numbers, invented
citations and uncited claims, but cannot judge paraphrase-level contradictions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .chunking import tokenize
from .llm import IDK
from .retrieval import Hit

CITE = re.compile(r"\[(\d+)\]")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])|\n+")
SUPPORT_MIN = 0.6


@dataclass
class SentenceCheck:
    text: str
    pages: list[int]
    coverage: float
    status: str  # supported | unsupported | uncited | bad_citation


@dataclass
class FaithfulnessReport:
    sentences: list[SentenceCheck]

    @property
    def score(self) -> float:
        """Share of checked sentences that are supported (1.0 when there is nothing to check)."""
        if not self.sentences:
            return 1.0
        return sum(s.status == "supported" for s in self.sentences) / len(self.sentences)

    @property
    def flagged(self) -> list[SentenceCheck]:
        return [s for s in self.sentences if s.status != "supported"]


def _norm(tok: str) -> str:
    return (tok.rstrip("s") if len(tok) > 3 else tok)[:6]


def _content(text: str) -> set[str]:
    return {_norm(t) for t in tokenize(CITE.sub(" ", text))}


def check_answer(answer: str, hits: list[Hit]) -> FaithfulnessReport:
    if answer.strip() == IDK or not answer.strip():
        return FaithfulnessReport([])
    by_page: dict[int, set[str]] = {}
    for h in hits:
        by_page.setdefault(h.chunk.page, set()).update(_content(h.chunk.text))
    all_words = set().union(*by_page.values()) if by_page else set()
    out = []
    for sent in (s.strip() for s in SENT.split(answer)):
        words = _content(sent)
        if not sent or not words:
            continue
        pages = [int(p) for p in CITE.findall(sent)]
        if not pages:
            cov = len(words & all_words) / len(words)
            out.append(SentenceCheck(sent, [], cov, "uncited"))
            continue
        if any(p not in by_page for p in pages):
            out.append(SentenceCheck(sent, pages, 0.0, "bad_citation"))
            continue
        support = set().union(*(by_page[p] for p in pages))
        cov = len(words & support) / len(words)
        out.append(SentenceCheck(sent, pages, cov, "supported" if cov >= SUPPORT_MIN else "unsupported"))
    return FaithfulnessReport(out)
