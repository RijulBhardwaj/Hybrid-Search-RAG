import numpy as np
import pytest
from conftest import HashEmbedder

from docchat import service
from docchat.cache import CachedEmbedder, text_key
from docchat.chunking import Chunk, chunk_document
from docchat.evaluation import RERANK, evaluate, load_qa
from docchat.faithfulness import check_answer
from docchat.llm import IDK
from docchat.retrieval import Hit, HybridIndex, indexed_text

DOCS = {
    "a.pdf": ["Eat fish at least twice a week for omega-3.", "Limit sodium to 1500 milligrams daily."],
    "b.pdf": ["Eat fish at least three times a week.", "Walking thirty minutes helps blood pressure."],
}


def make(headers=False, reranker=None, embedder=HashEmbedder()):  # noqa: B008
    chunks = []
    for n, p in DOCS.items():
        chunks += chunk_document(n, p, 50, 10, len(chunks))
    return HybridIndex(chunks, embedder, headers=headers, reranker=reranker)


class FakeReranker:
    """Prefers texts containing 'three'."""
    def score(self, query, texts):
        return [float("three" in t) for t in texts]


# ---- reranker
def test_rerank_reorders_candidates():
    idx = make(reranker=FakeReranker())
    base = idx.search("fish times a week", k=2, mode="hybrid")
    rr = idx.search("fish times a week", k=2, mode="hybrid", rerank=True)
    assert rr[0].chunk.doc == "b.pdf" and rr[0].rerank_score == 1.0
    assert rr[0].dense_rank is not None and rr[0].bm25_rank is not None
    assert {h.chunk.id for h in base} == {h.chunk.id for h in rr}


def test_rerank_noop_without_reranker():
    idx = make()
    assert not idx.has_reranker
    a = idx.search("fish", k=3, rerank=True)
    b = idx.search("fish", k=3)
    assert [h.chunk.id for h in a] == [h.chunk.id for h in b]


def test_evaluate_adds_rerank_row_and_doc_gold():
    idx = make(reranker=FakeReranker())
    qa = [{"q": "fish three times", "doc": "b.pdf", "pages": [1], "type": "t"},
          {"q": "fish twice", "doc": "b.pdf", "pages": [1], "type": "t"}]  # 2nd: a.pdf must not count as gold
    rows = evaluate(idx, qa, ks=(1,), by_type=True)
    methods = {r["method"] for r in rows}
    assert RERANK in methods
    rr = next(r for r in rows if r["method"] == RERANK and "type" not in r)
    assert rr["hit@1"] == 1.0
    assert any(r.get("type") == "t" for r in rows)
    # doc-aware gold: item naming a.pdf page 1 is not satisfied by b.pdf page 1
    wrong = evaluate(make(), [{"q": "fish three times", "doc": "a.pdf", "pages": [2]}], ks=(1,), modes=["bm25"])
    assert wrong[0]["hit@1"] == 0.0


# ---- contextual headers
def test_header_text_and_bm25_uses_doc_name():
    c = Chunk(0, "Mediterranean.pdf", 3, "body text")
    assert indexed_text(c, True) == "Mediterranean.pdf (page 3): body text"
    assert indexed_text(c, False) == "body text"
    chunks = [Chunk(0, "alpha.pdf", 1, "fish is healthy"), Chunk(1, "beta.pdf", 1, "fish is healthy"),
              Chunk(2, "gamma.pdf", 1, "salt is bad"), Chunk(3, "delta.pdf", 1, "walking is good")]
    plain = HybridIndex(chunks, None, headers=False).search("beta fish", k=1, mode="bm25")[0]
    with_h = HybridIndex(chunks, None, headers=True).search("beta fish", k=1, mode="bm25")[0]
    assert plain.chunk.doc == "alpha.pdf"  # tie on text alone -> first chunk
    assert with_h.chunk.doc == "beta.pdf"  # header makes the doc name searchable
    assert with_h.chunk.text == "fish is healthy"  # shown text is unchanged


# ---- persistent cache
class CountingEmbedder(HashEmbedder):
    calls = 0

    def embed(self, texts):
        CountingEmbedder.calls += len(texts)
        return super().embed(texts)


def test_cache_persists_and_reuses(tmp_path):
    CountingEmbedder.calls = 0
    e1 = CachedEmbedder(CountingEmbedder(), tmp_path, "m/x")
    v1 = e1.embed(["alpha", "beta"])
    assert (e1.hits, e1.misses) == (0, 2) and CountingEmbedder.calls == 2
    e2 = CachedEmbedder(CountingEmbedder(), tmp_path, "m/x")  # new process stand-in
    v2 = e2.embed(["beta", "gamma", "alpha"])
    assert (e2.hits, e2.misses) == (2, 1) and CountingEmbedder.calls == 3
    assert np.allclose(v2[0], v1[1]) and np.allclose(v2[2], v1[0])


def test_cache_survives_corrupt_file(tmp_path):
    e = CachedEmbedder(CountingEmbedder(), tmp_path, "m/x")
    e.path.write_bytes(b"not an npz")
    assert e.embed(["a"]).shape == (1, 256)


def test_cache_discards_entries_of_other_dimension(tmp_path):
    e = CachedEmbedder(CountingEmbedder(), tmp_path, "m/x")
    np.savez(e.path, **{text_key("a"): np.ones(3, dtype=np.float32)})  # stale 3-d vector
    out = e.embed(["a", "b"])
    assert out.shape == (2, 256)


def test_build_index_uses_cache_dir(tmp_path, monkeypatch):
    from docchat import retrieval
    monkeypatch.setattr(retrieval, "FastEmbedder", HashEmbedder)
    idx = service.build_index({"a.pdf": ["salt sodium"]}, 50, 10, True, headers=True, cache_dir=tmp_path)
    assert idx.has_dense and list(tmp_path.glob("emb_*.npz"))


# ---- faithfulness
def H(page, text, doc="d"):
    return Hit(Chunk(page, doc, page, text), 1.0)


HITS = [H(2, "Eat fish at least twice a week, suggests the AHA."), H(3, "Limit saturated fat to 7 percent of calories.")]


def test_faithful_answer_scores_one():
    rep = check_answer("Eat fish at least twice a week [2]. Keep saturated fat under 7 percent of calories [3].", HITS)
    assert [s.status for s in rep.sentences] == ["supported", "supported"]
    assert rep.score == 1.0 and not rep.flagged


def test_invented_number_and_citation_flagged():
    rep = check_answer("Eat fish five times a week every month [2]. Smoking is bad [9].", HITS)
    st = [s.status for s in rep.sentences]
    assert st == ["unsupported", "bad_citation"]
    assert rep.score == 0.0 and len(rep.flagged) == 2


def test_uncited_sentence_and_idk():
    rep = check_answer("Eat fish at least twice a week.", HITS)
    assert rep.sentences[0].status == "uncited" and rep.score == 0.0
    assert check_answer(IDK, HITS).score == 1.0 and check_answer(IDK, HITS).sentences == []


# ---- data files
def test_hard_eval_set_shape_and_references():
    qa = load_qa(service.HARD_QA)
    docs = {service.SAMPLE_NAME: service.sample_pages(), **service.distractor_docs()}
    assert len(qa) >= 40 and len(docs) >= 4
    assert {q["type"] for q in qa} == {"direct", "paraphrase", "distractor"}
    for q in qa:
        assert q["doc"] in docs
        assert all(1 <= p <= len(docs[q["doc"]]) for p in q["pages"])


@pytest.mark.parametrize("headers", [False, True])
def test_hard_eval_runs_offline_bm25(headers):
    docs = {service.SAMPLE_NAME: service.sample_pages(), **service.distractor_docs()}
    idx = service.build_index(docs, 120, 30, dense=False, headers=headers)
    row = evaluate(idx, load_qa(service.HARD_QA))[0]
    assert row["method"] == "bm25" and row["n_questions"] >= 40 and 0 < row["MRR"] <= 1
