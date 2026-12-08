import pytest
from conftest import HashEmbedder
from streamlit.testing.v1 import AppTest

from docchat import retrieval

APP = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "streamlit_app.py")


class FakeReranker:
    """Offline stand-in: scores by word overlap with the query."""

    def score(self, query, texts):
        q = set(query.lower().split())
        return [float(len(q & set(t.lower().split()))) for t in texts]


@pytest.fixture(autouse=True)
def offline_embedder(monkeypatch, tmp_path):
    from docchat import service
    monkeypatch.setattr(retrieval, "FastEmbedder", HashEmbedder)
    monkeypatch.setattr(retrieval, "CrossEncoderReranker", FakeReranker)
    monkeypatch.setattr(service, "DEFAULT_CACHE", tmp_path / "cache")


def test_ask_page_retrieves_without_key():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.text_input[0].set_value("How often should I eat fish?").run()
    assert not at.exception
    assert any("rerank score" in e.label for e in at.expander)
    assert any("No API key" in i.value for i in at.info)


def test_ask_page_with_mocked_llm(monkeypatch):
    from docchat import llm
    monkeypatch.setattr(llm, "call_llm", lambda *a, **k: "Twice a week [2].")
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.text_input[0].set_value("sk-test")
    at.text_input[0].set_value("How often should I eat fish?").run()
    assert not at.exception
    assert any("Twice a week [2]." in m.value for m in at.markdown)
    assert any("Faithfulness check" in c.value for c in at.caption)


def test_evaluation_page_shows_table():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.tabs[1].button[0].click().run()
    assert not at.exception
    assert len(at.dataframe) == 1
    methods = list(at.dataframe[0].value.index.get_level_values("method").unique())
    assert methods == ["bm25", "dense", "hybrid", "hybrid+rerank"]


def test_evaluation_easy_set():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.tabs[1].radio[0].set_value("Easy (15 q, 1 doc)")
    at.tabs[1].button[0].click().run()
    assert not at.exception and len(at.dataframe) == 1


def test_page_image_toggle_renders(monkeypatch):
    from PIL import Image

    from docchat import pageimage
    monkeypatch.setattr(pageimage, "cited_page_image", lambda *a, **k: (Image.new("RGB", (50, 50)), "ocr"))
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].set_value("How often should I eat fish?").run()
    at.toggle[0].set_value(True).run()
    assert not at.exception
    assert len(at.image) == 1
