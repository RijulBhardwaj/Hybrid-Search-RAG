from conftest import make_text_pdf

from docchat import pageimage, service

PDF = make_text_pdf(["Eat fish at least twice a week.", "Salt is bad for blood pressure.",
                     "Walking half an hour daily helps."])


def test_render_page_size():
    img = pageimage.render_page(PDF, 1, scale=1.0)
    assert img.size == (612, 792)


def test_text_layer_box_located_and_ordered():
    boxes = pageimage.text_layer_boxes(PDF, 1, "Salt is bad for blood pressure.", scale=1.0)
    assert boxes
    x0, y0, x1, y1 = boxes[0]
    assert 0 < x0 < x1 < 612 and 0 < y0 < y1 < 792
    # second line of text sits below the first line of text (image y grows downward)
    first = pageimage.text_layer_boxes(PDF, 1, "Eat fish at least twice a week.", scale=1.0)[0]
    assert y0 > first[1]


def test_cited_page_image_highlights_pixels():
    plain = pageimage.render_page(PDF, 1)
    img, method = pageimage.cited_page_image(PDF, 1, "Salt is bad for blood pressure.", use_ocr=False)
    assert method == "text-layer" and img.size == plain.size and img.tobytes() != plain.tobytes()


def test_fallback_to_plain_render_when_not_found():
    img, method = pageimage.cited_page_image(PDF, 1, "completely unrelated zebra sentence here", use_ocr=False)
    assert method == "none"
    assert img.tobytes() == pageimage.render_page(PDF, 1).tobytes()


def test_scanned_sample_page_renders():
    img, method = pageimage.cited_page_image(service.SAMPLE_PDF.read_bytes(), 2, "fish at least twice a week",
                                             use_ocr=False)
    assert img.size[0] > 400 and method == "none"  # no text layer, OCR disabled -> plain render
