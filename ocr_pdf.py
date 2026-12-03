"""OCR the scanned data/HealthyHeart.pdf (it has no text layer) into data/HealthyHeart.txt.

pip install pymupdf rapidocr-onnxruntime
"""
import fitz  # pymupdf
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()
pages = []
for page in fitz.open("data/HealthyHeart.pdf"):
    png = page.get_pixmap(dpi=200).tobytes("png")
    result, _ = ocr(png)
    pages.append("\n".join(line[1] for line in (result or [])))
open("data/HealthyHeart.txt", "w", encoding="utf-8").write("\n\n".join(pages))
print("chars per page:", [len(p) for p in pages])
