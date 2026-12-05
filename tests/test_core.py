import pytest
from conftest import HashEmbedder

from docchat import llm
from docchat.chunking import chunk_document, chunk_words, tokenize
from docchat.evaluation import evaluate
from docchat.retrieval import HybridIndex, rrf_fuse

DOCS = {
    "a.pdf": [
        "Salmon and tuna are rich in omega-3 fatty acids that protect the heart.",
        "Regular exercise such as walking and dancing lowers blood pressure.",
        "Limit salt intake because sodium raises hypertension risk.",
    ]
}


def make_index(embedder=HashEmbedder()):  # noqa: B008
    chunks = []
    for n, p in DOCS.items():
        chunks += chunk_document(n, p, 50, 10, len(chunks))
    return HybridIndex(chunks, embedder)


def test_chunk_words_overlap_and_coverage():
    text = " ".join(f"w{i}" for i in range(25))
    ch = chunk_words(text, size=10, overlap=3)
    assert [len(c.split()) for c in ch] == [10, 10, 10, 4]
    assert ch[0].split()[-3:] == ch[1].split()[:3]
    assert set(" ".join(ch).split()) == set(text.split())


def test_chunk_words_edge_cases():
    assert chunk_words("   ") == []
    assert chunk_words("a b c", 10, 2) == ["a b c"]
    with pytest.raises(ValueError):
        chunk_words("a b", 5, 5)


def test_chunk_document_tracks_pages_and_ids():
    ch = chunk_document("d", ["one two", "", "three four five"], 2, 0, start_id=10)
    assert [(c.id, c.page) for c in ch] == [(10, 1), (11, 3), (12, 3)]


def test_tokenize_drops_stopwords():
    assert tokenize("What is the Salt?") == ["salt"]


def test_bm25_ranks_keyword_match_first():
    idx = make_index(None)
    hits = idx.search("salt sodium", k=3, mode="bm25")
    assert hits[0].chunk.page == 3
    assert hits[0].score > 0


def test_rrf_fusion_math():
    s = rrf_fuse([[1, 2, 3], [3, 1]], k=60)
    assert s[1] == pytest.approx(1 / 61 + 1 / 62)
    assert s[3] == pytest.approx(1 / 63 + 1 / 61)
    assert s[2] == pytest.approx(1 / 62)
    w = rrf_fuse([[1, 2], [2, 1]], weights=[1.0, 0.0], k=60)
    assert w[1] > w[2]


def test_hybrid_retrieval_on_synthetic_corpus():
    idx = make_index()
    for q, page in [("omega-3 salmon", 1), ("walking dancing exercise", 2), ("sodium salt", 3)]:
        for mode in ("bm25", "dense", "hybrid"):
            assert idx.search(q, k=1, mode=mode)[0].chunk.page == page
    h = idx.search("salt", k=2, mode="hybrid", alpha=0.0)
    assert h[0].bm25_rank == 1 and h[0].dense_rank is not None


def test_hybrid_without_embedder_falls_back_to_bm25():
    idx = make_index(None)
    assert not idx.has_dense
    assert idx.search("salt", k=1, mode="hybrid")[0].chunk.page == 3
    with pytest.raises(ValueError):
        idx.search("salt", mode="dense")


def test_evaluate_metrics():
    idx = make_index()
    qa = [{"q": "salt sodium", "pages": [3]}, {"q": "omega-3 salmon", "pages": [1]}]
    rows = {r["method"]: r for r in evaluate(idx, qa, ks=(1, 3))}
    assert set(rows) == {"bm25", "dense", "hybrid"}
    assert rows["bm25"]["hit@1"] == 1.0 and rows["bm25"]["MRR"] == 1.0
    assert evaluate(make_index(None), qa)[0]["method"] == "bm25"


def test_answer_path_with_mock_llm():
    idx = make_index()
    hits = idx.search("salt", k=2)
    calls = []

    def fake(provider, model, key, system, prompt):
        calls.append((provider, model, key, system, prompt))
        return "  Limit salt [3].  "

    out = llm.answer_question("How much salt?", hits, "anthropic", "claude-haiku-5-5", "k", llm=fake)
    assert out == "Limit salt [3]."
    _, model, key, system, prompt = calls[0]
    assert model == "claude-haiku-5-5" and key == "k"
    assert "I don't know" in system and "[3]" in prompt and "How much salt?" in prompt


def test_answer_idk_when_no_hits_skips_llm():
    def boom(*a, **k):
        raise AssertionError("must not be called")

    assert llm.answer_question("q", [], "openai", "m", "k", llm=boom) == llm.IDK


def test_build_prompt_contains_pages():
    h = make_index().search("salt", k=1)
    assert llm.build_context(h).startswith("[3] (a.pdf)")
