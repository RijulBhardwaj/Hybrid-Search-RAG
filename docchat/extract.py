"""PDF text extraction: pypdf text layer first, optional RapidOCR fallback for scanned pages."""
from __future__ import annotations

import io
import json
from pathlib import Path

MIN_CHARS = 40  # fewer characters than this on a page => treat as scanned


def ocr_available() -> bool:
    try:
        import pypdfium2  # noqa: F401
        from rapidocr_onnxruntime import RapidOCR  # noqa: F401
        return True
    except Exception:
        return False


_ocr_engine = None


def ocr_page(pdf_bytes: bytes, page_index: int, dpi: int = 200) -> str:
    """OCR one page with RapidOCR (onnxruntime, pip-only)."""
    global _ocr_engine
    import numpy as np
    import pypdfium2 as pdfium
    from rapidocr_onnxruntime import RapidOCR

    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    pdf = pdfium.PdfDocument(pdf_bytes)
    img = pdf[page_index].render(scale=dpi / 72).to_pil().convert("RGB")
    result, _ = _ocr_engine(np.array(img))
    return "\n".join(line[1] for line in (result or []))


def extract_pages(pdf_bytes: bytes, use_ocr: bool = True) -> tuple[list[str], int]:
    """Return (page_texts, n_ocr_pages). Page i of the list is page i+1 of the PDF."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages, n_ocr = [], 0
    can_ocr = use_ocr and ocr_available()
    for i, page in enumerate(reader.pages):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if len(text) < MIN_CHARS and can_ocr:
            text = ocr_page(pdf_bytes, i).strip()
            n_ocr += 1
        pages.append(text)
    return pages, n_ocr


def load_pages_cached(pdf_path: Path, cache_path: Path | None = None) -> list[str]:
    """Load pages of a bundled PDF, using a JSON cache of its OCR output when present."""
    if cache_path and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    pages, _ = extract_pages(pdf_path.read_bytes())
    if cache_path:
        cache_path.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
    return pages
