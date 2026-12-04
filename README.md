# DocChat: cited answers over your own PDFs

Ask questions about PDFs and get the exact passages (with page numbers and scores) that answer them. Add an LLM key and you also get a grounded answer with inline `[page]` citations and an explicit "I don't know" when the documents do not cover the question.

**For:** anyone who needs to find things in reports, manuals or papers and wants to verify the source, not trust a black box.

## Features
- Upload PDFs plus a bundled sample (`data/HealthyHeart.pdf`, a 12-page scanned Healthline article).
- Text extraction with `pypdf`; pages with no text layer fall back to OCR via RapidOCR (onnxruntime, pip-only, works on Python 3.13). OCR is slow (~1.5 s/page on CPU) and optional: if the packages are missing the app skips OCR and says "no text found".
- Overlapping word-window chunking (size and overlap adjustable).
- Hybrid retrieval: BM25 (`rank_bm25`) + dense embeddings (`BAAI/bge-small-en-v1.5` through fastembed/onnx, CPU, downloaded from huggingface.co on first use), fused with weighted Reciprocal Rank Fusion (k=60) and a dense-weight slider. Retrieved chunks show page, RRF score and each retriever's rank. **No API key needed for this part.**
- With a key (Anthropic default `claude-sonnet-5-5`, cheap `claude-haiku-5-5`; or OpenAI): answers use only the retrieved passages, cite `[page]`, and say "I don't know based on the provided documents." when context is insufficient.
- Evaluation tab: hit@1/3/5 and MRR for BM25-only vs dense-only vs hybrid, computed live.

## Results (measured)
Source: 15 questions I wrote by hand from the sample PDF's OCR text (`data/eval_qa.json`; gold = page(s) containing the answer), 25 chunks (120 words, 30 overlap), hybrid dense weight 0.5. Hit means a top-k chunk lies on a gold page; MRR over top 10 chunks.

| method | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| BM25 only | 0.933 | 1.000 | 1.000 | 0.967 |
| Dense only | 0.867 | 1.000 | 1.000 | 0.922 |
| Hybrid (RRF) | 0.867 | 1.000 | 1.000 | 0.933 |

Honest reading: the corpus is tiny (12 pages, 25 chunks) and the questions are fairly direct, so everything saturates at hit@3. Differences of one question (1/15) are not significant. In this run hybrid did **not** beat BM25. Hybrid should help more on larger corpora and paraphrased queries; this benchmark cannot show that.

## How it works
`docchat/extract.py` (pypdf + OCR) -> `chunking.py` -> `retrieval.py` (BM25 + embeddings + RRF) -> `llm.py` (prompt, citations, provider calls) ; `evaluation.py` computes the metrics ; `streamlit_app.py` is a thin UI. The OCR text of the sample is cached in `data/HealthyHeart.pages.json` so the demo starts fast.

## Limitations
- Page-level gold labels only; no answer-faithfulness evaluation of LLM output.
- Dense model is English-focused; first run downloads ~130 MB.
- OCR quality is imperfect (e.g. "2o0" for "200"); OCR of large uploads is slow on CPU.
- The sample PDF is a third-party article included for demonstration.

## Run locally
```
pip install -r requirements.txt
streamlit run streamlit_app.py
python -m pytest -q
```
Optionally set `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` (env var or `.streamlit/secrets.toml`) or paste the key in the sidebar. Keys are never stored.

## Deploy
share.streamlit.io, main file `streamlit_app.py`, Python 3.13. Add the key as a secret if you want a default.
