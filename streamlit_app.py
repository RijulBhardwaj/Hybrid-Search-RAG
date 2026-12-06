"""DocChat: ask questions over your PDFs with cited answers (hybrid BM25 + dense retrieval)."""
import os

import pandas as pd
import streamlit as st

from docchat import extract, faithfulness, llm, pageimage, service
from docchat.evaluation import evaluate, load_qa

st.set_page_config(page_title="DocChat", page_icon=":material/menu_book:", layout="wide")
st.title("DocChat")
st.caption("Ask questions over your own PDFs. Hybrid retrieval (BM25 + dense, RRF fusion) works without any API key; "
           "a key adds grounded answers with [page] citations.")

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Documents")
    use_sample = st.checkbox("Include sample PDF (Healthline heart-health tips)", value=True)
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    ocr_ok = extract.ocr_available()
    use_ocr = st.checkbox("OCR scanned pages (RapidOCR, slow)", value=ocr_ok, disabled=not ocr_ok)
    st.header("Chunking")
    size = st.slider("Chunk size (words)", 40, 300, 120, 10)
    overlap = st.slider("Overlap (words)", 0, 100, 30, 5)
    st.header("Retrieval")
    k = st.slider("Top-k chunks", 1, 10, 5)
    alpha = st.slider("Dense weight in RRF (0 = BM25 only, 1 = dense only)", 0.0, 1.0, 0.5, 0.05)
    dense_on = st.checkbox("Use dense embeddings (downloads ~130MB model on first use)", value=True)
    headers_on = st.checkbox("Contextual chunk headers (prefix doc + page before indexing)", value=True,
                             help="Helps when several documents cover similar topics.")
    rerank_on = st.checkbox("Cross-encoder reranker (downloads ~80MB model on first use)", value=True,
                            help="Re-scores the top 20 hybrid candidates with a cross-encoder.")
    cache_on = st.checkbox("Persist embeddings on disk", value=True,
                           help="Chunk embeddings are cached so restarts and re-chunking skip recompute.")
    st.header("LLM answers (optional)")
    provider = st.selectbox("Provider", ["anthropic", "openai"])
    model = st.selectbox("Model", llm.ANTHROPIC_MODELS if provider == "anthropic" else llm.OPENAI_MODELS)
    secret_name = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
    try:
        default_key = st.secrets.get(secret_name, "") or os.environ.get(secret_name, "")
    except Exception:
        default_key = os.environ.get(secret_name, "")
    api_key = st.text_input(f"{provider.title()} API key", type="password", value=default_key,
                            help="Only used for this session; never stored.")

# ---------------- load docs ----------------
docs: dict[str, list[str]] = {}
pdf_bytes: dict[str, bytes] = {}
if use_sample:
    docs[service.SAMPLE_NAME] = service.sample_pages()
    pdf_bytes[service.SAMPLE_NAME] = service.SAMPLE_PDF.read_bytes()


@st.cache_data(show_spinner="Extracting text...")
def _extract(name: str, data: bytes, ocr: bool):
    return service.read_upload(name, data, ocr)


for up in uploads or []:
    pages, n_ocr = _extract(up.name, up.getvalue(), use_ocr)
    docs[up.name] = pages
    pdf_bytes[up.name] = up.getvalue()
    msg = f"{up.name}: {len(pages)} pages, {sum(bool(p) for p in pages)} with text"
    if n_ocr:
        msg += f" ({n_ocr} OCR'd)"
    if not any(pages):
        msg += " - no text found" + ("" if ocr_ok else " (OCR unavailable)")
    st.sidebar.caption(msg)


@st.cache_data(show_spinner="Rendering page...", max_entries=32)
def _page_image(name: str, data: bytes, page: int, chunk_text: str):
    return pageimage.cited_page_image(data, page, chunk_text)


@st.cache_resource(show_spinner="Building index (first run downloads the embedding model)...")
def _index(key: tuple, _docs: dict, size: int, overlap: int, dense: bool, headers: bool = False,
           rerank: bool = False, cache: bool = False):
    return service.build_index(_docs, size, overlap, dense, headers, rerank,
                               service.DEFAULT_CACHE if cache else None)


tab_ask, tab_eval = st.tabs(["Ask", "Evaluation"])

with tab_ask:
    if not any(any(p) for p in docs.values()):
        st.info("Tick the sample PDF or upload a PDF to begin.")
    else:
        key = (tuple((n, hash(tuple(p))) for n, p in docs.items()), size, overlap, dense_on,
               headers_on, rerank_on, cache_on)
        try:
            index = _index(key, docs, size, overlap, dense_on, headers_on, rerank_on, cache_on)
        except Exception as e:  # e.g. model download blocked
            st.warning(f"Dense embeddings unavailable ({e}); falling back to BM25 only.")
            index = _index(key + ("bm25",), docs, size, overlap, False, headers_on, rerank_on, cache_on)
        st.caption(f"{len(docs)} document(s), {len(index.chunks)} chunks, "
                   f"dense retrieval {'on' if index.has_dense else 'off'}.")
        q = st.text_input("Question", placeholder="How often should I eat fish?")
        if q:
            try:
                hits = index.search(q, k=k, mode="hybrid", alpha=alpha, rerank=index.has_reranker)
            except Exception as e:  # reranker model unavailable
                st.warning(f"Reranker unavailable ({type(e).__name__}); using hybrid order.")
                hits = index.search(q, k=k, mode="hybrid", alpha=alpha)
            if api_key:
                with st.spinner("Asking the model..."):
                    try:
                        st.subheader("Answer")
                        answer = llm.answer_question(q, hits, provider, model, api_key)
                        st.write(answer)
                        rep = faithfulness.check_answer(answer, hits)
                        if rep.sentences:
                            st.caption(f"Faithfulness check: {rep.score:.0%} of {len(rep.sentences)} "
                                       "sentence(s) supported by the cited passages (lexical check).")
                            for sc in rep.flagged:
                                st.warning(f"{sc.status.replace('_', ' ')} (coverage {sc.coverage:.0%}): {sc.text}")
                    except Exception as e:
                        st.error(f"LLM call failed: {type(e).__name__}: {e}")
            else:
                st.info("No API key set: showing retrieved passages only. Add a key in the sidebar for a cited answer.")
            st.subheader("Retrieved passages")
            for i, h in enumerate(hits, 1):
                label = "rerank score" if h.rerank_score is not None else "RRF score"
                with st.expander(f"{i}. {h.chunk.doc} - page {h.chunk.page} - {label} {h.score:.4f}", expanded=i <= 3):
                    st.write(h.chunk.text)
                    st.caption(f"First-stage BM25 rank: {h.bm25_rank} | dense rank: {h.dense_rank}")
                    if h.chunk.doc in pdf_bytes and st.toggle(
                            "Show page image with highlight", key=f"img{i}_{h.chunk.id}"):
                        try:
                            img, how = _page_image(h.chunk.doc, pdf_bytes[h.chunk.doc], h.chunk.page, h.chunk.text)
                            st.image(img, caption=f"{h.chunk.doc}, page {h.chunk.page} - "
                                     + {"text-layer": "highlight from PDF text layer",
                                        "ocr": "highlight from OCR line boxes (approximate)",
                                        "none": "cited text not located; plain page render"}[how])
                        except Exception as e:
                            st.warning(f"Could not render page: {type(e).__name__}: {e}")

with tab_eval:
    st.markdown(
        "Retrieval quality on bundled question sets. A query is a hit@k if any of the top-k chunks is on a gold "
        "page of the gold document; MRR is over the top 10 chunks. **Easy**: 15 direct questions, sample PDF only. "
        "**Hard**: 48 questions (direct, paraphrased, and distractor-confusable) over the sample PDF plus three "
        "synthetic distractor documents on overlapping topics. Uses the sidebar chunking, dense weight and header "
        "settings; the reranker row appears when the reranker is enabled.")
    suite = st.radio("Question set", ["Hard (48 q, 4 docs)", "Easy (15 q, 1 doc)"], horizontal=True)
    if st.button("Run evaluation", type="primary"):
        with st.spinner("Evaluating..."):
            try:
                hard = suite.startswith("Hard")
                edocs = {service.SAMPLE_NAME: service.sample_pages()}
                if hard:
                    edocs.update(service.distractor_docs())
                idx = _index((("eval", hard), size, overlap, dense_on, headers_on, rerank_on, cache_on), edocs,
                             size, overlap, dense_on, headers_on, rerank_on, cache_on)
                qa = load_qa(service.HARD_QA if hard else service.SAMPLE_QA)
                rows = evaluate(idx, qa, alpha=alpha, by_type=hard)
                df = pd.DataFrame(rows)
                if "type" not in df:
                    df["type"] = "all"
                df["type"] = df["type"].fillna("all")
                df = df.set_index(["method", "type"])
                st.caption(f"{len(qa)} questions, {len(idx.chunks)} chunks (size {size}, overlap {overlap}), "
                           f"dense weight {alpha}, headers {'on' if headers_on else 'off'}.")
                st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if c != "n_questions"}))
                if not idx.has_dense:
                    st.warning("Dense retrieval disabled, so only BM25 is shown.")
            except Exception as e:
                st.error(f"Evaluation failed: {type(e).__name__}: {e}")
