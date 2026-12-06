"""Page-image citations: render a cited PDF page and draw a box around the cited text when it can be found.

Box finding: (1) the PDF text layer via pypdfium2 text search of short word shingles from the chunk;
(2) for scanned pages, RapidOCR line boxes whose words overlap the chunk. If neither locates text,
the plain page render is returned (no box).
"""
from __future__ import annotations

import re

from .chunking import tokenize

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in image pixels (origin top-left)


def render_page(pdf_bytes: bytes, page: int, scale: float = 1.4):
    """Render 1-based `page` to a PIL RGB image."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        return pdf[page - 1].render(scale=scale).to_pil().convert("RGB")
    finally:
        pdf.close()


def _shingles(text: str, n: int = 4, limit: int = 12) -> list[str]:
    words = re.findall(r"\S+", text)
    step = max(1, (len(words) - n) // limit) if len(words) > n else 1
    return [" ".join(words[i:i + n]) for i in range(0, max(1, len(words) - n + 1), step)][:limit]


def text_layer_boxes(pdf_bytes: bytes, page: int, chunk_text: str, scale: float = 1.4) -> list[Box]:
    """Boxes (one per text line) for word shingles of the chunk found in the PDF text layer."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(pdf_bytes)
    boxes: list[Box] = []
    try:
        pg = pdf[page - 1]
        height = pg.get_height()
        tp = pg.get_textpage()
        if tp.count_chars() == 0:
            return []
        for sh in _shingles(chunk_text):
            searcher = tp.search(sh)
            while (hit := searcher.get_next()) is not None:
                line: list[tuple[float, float, float, float]] = []
                for i in range(hit[0], hit[0] + hit[1]):
                    l_, b_, r_, t_ = tp.get_charbox(i, loose=True)
                    if line and abs((b_ + t_) / 2 - (line[-1][1] + line[-1][3]) / 2) > (t_ - b_):
                        boxes.append(_union(line, height, scale))
                        line = []
                    line.append((l_, b_, r_, t_))
                if line:
                    boxes.append(_union(line, height, scale))
    finally:
        pdf.close()
    return boxes


def _union(chars, height: float, scale: float) -> Box:
    left = min(c[0] for c in chars)
    bottom = min(c[1] for c in chars)
    right = max(c[2] for c in chars)
    top = max(c[3] for c in chars)
    return (left * scale, (height - top) * scale, right * scale, (height - bottom) * scale)


def ocr_boxes(pdf_bytes: bytes, page: int, chunk_text: str, scale: float = 1.4, min_overlap: float = 0.6
              ) -> list[Box]:
    """OCR the page (RapidOCR, optional dependency) and return boxes of lines whose words are in the chunk."""
    from . import extract
    if not extract.ocr_available():
        return []
    import numpy as np
    from rapidocr_onnxruntime import RapidOCR

    if extract._ocr_engine is None:
        extract._ocr_engine = RapidOCR()
    img = render_page(pdf_bytes, page, scale)
    result, _ = extract._ocr_engine(np.array(img))
    chunk_words = set(tokenize(chunk_text))
    boxes: list[Box] = []
    for pts, text, *_ in result or []:
        words = tokenize(text)
        if len(words) >= 2 and sum(w in chunk_words for w in words) / len(words) >= min_overlap:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes


def cited_page_image(pdf_bytes: bytes, page: int, chunk_text: str, scale: float = 1.4, use_ocr: bool = True):
    """Return (PIL image with highlight boxes, method) with method in text-layer | ocr | none."""
    from PIL import ImageDraw

    img = render_page(pdf_bytes, page, scale)
    boxes, method = [], "none"
    try:
        boxes = text_layer_boxes(pdf_bytes, page, chunk_text, scale)
        method = "text-layer" if boxes else "none"
    except Exception:  # box search is best-effort; fall back to plain render  # nosec B110
        boxes = []
    if not boxes and use_ocr:
        try:
            boxes = ocr_boxes(pdf_bytes, page, chunk_text, scale)
            method = "ocr" if boxes else "none"
        except Exception:  # nosec B110
            boxes = []
    if boxes:
        over = img.convert("RGBA")
        draw = ImageDraw.Draw(over, "RGBA")
        for x0, y0, x1, y1 in boxes:
            draw.rectangle([x0 - 2, y0 - 2, x1 + 2, y1 + 2], fill=(255, 220, 0, 70),
                           outline=(230, 120, 0, 255), width=2)
        img = over.convert("RGB")
    return img, method
