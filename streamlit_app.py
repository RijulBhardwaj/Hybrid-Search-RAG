"""DocChat: ask questions over your PDFs with cited answers (hybrid BM25 + dense retrieval)."""
import os

import pandas as pd
import streamlit as st

from docchat import extract, llm, service
from docchat.evaluation import evaluate, load_qa

st.set_page_config(page_title="DocChat", page_icon=":books:", layout="wide")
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
if use_sample:
    docs[service.SAMPLE_NAME] = service.sample_pages()


@st.cache_data(show_spinner="Extracting text...")
def _extract(name: str, data: bytes, ocr: bool):
    return service.read_upload(name, data, ocr)


for up in uploads or []:
    pages, n_ocr = _extract(up.name, up.getvalue(), use_ocr)
    docs[up.name] = pages
    msg = f"{up.name}: {len(pages)} pages, {sum(bool(p) for p in pages)} with text"
    if n_ocr:
        msg += f" ({n_ocr} OCR'd)"
    if not any(pages):
        msg += " - no text found" + ("" if ocr_ok else " (OCR unavailable)")
    st.sidebar.caption(msg)


@st.cache_resource(show_spinner="Building index (first run downloads the embedding model)...")
def _index(key: tuple, _docs: dict, size: int, overlap: int, dense: bool):
    return service.build_index(_docs, size, overlap, dense)


tab_ask, tab_eval = st.tabs(["Ask", "Evaluation"])

with tab_ask:
    if not any(any(p) for p in docs.values()):
        st.info("Tick the sample PDF or upload a PDF to begin.")
    else:
        key = (tuple((n, hash(tuple(p))) for n, p in docs.items()), size, overlap, dense_on)
        try:
            index = _index(key, docs, size, overlap, dense_on)
        except Exception as e:  # e.g. model download blocked
            st.warning(f"Dense embeddings unavailable ({e}); falling back to BM25 only.")
            index = _index(key + ("bm25",), docs, size, overlap, False)
        st.caption(f"{len(docs)} document(s), {len(index.chunks)} chunks, "
                   f"dense retrieval {'on' if index.has_dense else 'off'}.")
        q = st.text_input("Question", placeholder="How often should I eat fish?")
        if q:
            hits = index.search(q, k=k, mode="hybrid", alpha=alpha)
            if api_key:
                with st.spinner("Asking the model..."):
                    try:
                        st.subheader("Answer")
                        st.write(llm.answer_question(q, hits, provider, model, api_key))
                    except Exception as e:
                        st.error(f"LLM call failed: {type(e).__name__}: {e}")
            else:
                st.info("No API key set: showing retrieved passages only. Add a key in the sidebar for a cited answer.")
            st.subheader("Retrieved passages")
            for i, h in enumerate(hits, 1):
                with st.expander(f"{i}. {h.chunk.doc} - page {h.chunk.page} - RRF score {h.score:.4f}", expanded=i <= 3):
                    st.write(h.chunk.text)
                    st.caption(f"BM25 rank: {h.bm25_rank} | dense rank: {h.dense_rank}")

with tab_eval:
    st.markdown(
        "Retrieval quality on the **bundled sample PDF**, using 15 questions written by hand from its content "
        "(`data/eval_qa.json`). A query counts as a hit@k if any of the top-k chunks is on a gold page. "
        "MRR is computed over the top 10 chunks. Uses the chunking settings in the sidebar; the dense weight "
        "applies to the hybrid row. Small corpus (12 pages), so results saturate; treat differences as indicative.")
    if st.button("Run evaluation", type="primary"):
        with st.spinner("Evaluating..."):
            try:
                idx = _index((("eval", service.SAMPLE_NAME), size, overlap, dense_on), {service.SAMPLE_NAME: service.sample_pages()},
                             size, overlap, dense_on)
                rows = evaluate(idx, load_qa(service.SAMPLE_QA), alpha=alpha)
                df = pd.DataFrame(rows).set_index("method")
                st.caption(f"Measured on {len(idx.chunks)} chunks (size {size}, overlap {overlap}), dense weight {alpha}.")
                st.dataframe(df.style.format({c: "{:.3f}" for c in df.columns if c != "n_questions"}))
                if not idx.has_dense:
                    st.warning("Dense retrieval disabled, so only BM25 is shown.")
            except Exception as e:
                st.error(f"Evaluation failed: {type(e).__name__}: {e}")
