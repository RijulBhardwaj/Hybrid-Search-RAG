import pytest
from streamlit.testing.v1 import AppTest

from conftest import HashEmbedder
from docchat import retrieval

APP = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "streamlit_app.py")


@pytest.fixture(autouse=True)
def offline_embedder(monkeypatch):
    monkeypatch.setattr(retrieval, "FastEmbedder", HashEmbedder)


def test_ask_page_retrieves_without_key():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    at.text_input[0].set_value("How often should I eat fish?").run()
    assert not at.exception
    assert any("page" in e.label for e in at.expander)
    assert any("No API key" in i.value for i in at.info)


def test_ask_page_with_mocked_llm(monkeypatch):
    from docchat import llm
    monkeypatch.setattr(llm, "call_llm", lambda *a, **k: "Twice a week [2].")
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.text_input[0].set_value("sk-test")
    at.text_input[0].set_value("How often should I eat fish?").run()
    assert not at.exception
    assert any("Twice a week [2]." in m.value for m in at.markdown)


def test_evaluation_page_shows_table():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.tabs[1].button[0].click().run()
    assert not at.exception
    assert len(at.dataframe) == 1
    assert list(at.dataframe[0].value.index) == ["bm25", "dense", "hybrid"]
