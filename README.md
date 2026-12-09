# DocChat: cited answers over your own PDFs

**Live app:** [https://prmlwjhlwgt2f7vbprpw3g.streamlit.app/](https://prmlwjhlwgt2f7vbprpw3g.streamlit.app/)

Ask questions about PDFs and get the exact passages (with page numbers and scores) that answer them. Add an LLM key and you also get a grounded answer with inline `[page]` citations and an explicit "I don't know" when the documents do not cover the question.

[![CI](https://github.com/RijulBhardwaj/hybrid-search-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RijulBhardwaj/hybrid-search-rag/actions/workflows/ci.yml) [![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/hybrid-search-rag&branch=main&mainModule=streamlit_app.py)

## Screenshots

![Ask tab: retrieved passages with page numbers and scores (no API key)](docs/screenshots/ask.png)

![Evaluation tab: hard question set, per-method MRR and hit@k](docs/screenshots/evaluation.png)

## Features

- Upload PDFs plus a bundled sample (`data/HealthyHeart.pdf`, a 12-page scanned Healthline article). `pypdf` text layer, with RapidOCR fallback for scanned pages (slow, optional).
- Overlapping word-window chunking (size and overlap adjustable); multiple documents are indexed together and cited as `doc, page`.
- Hybrid retrieval: BM25 + dense (`BAAI/bge-small-en-v1.5`, fastembed/onnx, CPU) fused with weighted RRF (k=60).
- **Contextual chunk headers**: `"<doc> (page N): "` is prefixed to each chunk for BM25 and embeddings only (shown text unchanged), so questions that name a document find it.
- **Cross-encoder reranker**: top-20 hybrid candidates are re-scored by `Xenova/ms-marco-MiniLM-L-6-v2` (~80 MB onnx, CPU). `bge-reranker-base` is ~1 GB on disk and was not used because of the 1 GB RAM target.
- **Persistent embedding cache**: chunk embeddings are stored per text hash in `~/.cache/docchat` (override with `DOCCHAT_CACHE`), so restarts and re-chunking skip recomputation.
- **Faithfulness check**: each sentence of an LLM answer is checked for valid `[page]` citations and for how many of its content words (numbers included) occur in the cited passages; unsupported / uncited / bad-citation sentences are flagged. Deterministic and lexical: it catches invented numbers and citations, not subtle paraphrase contradictions. No extra LLM call.
- **Page-image citations**: toggle under each retrieved passage renders the cited PDF page (pypdfium2) with a highlight box. Boxes come from the PDF text layer when present; for scanned pages from RapidOCR line boxes (approximate, ~1.5 s/page, cached); if neither locates the text the plain page is shown.
- With a key (Anthropic default `claude-sonnet-5-5`, cheap `claude-haiku-5-5`; or OpenAI) answers use only the retrieved passages and say "I don't know based on the provided documents." when context is insufficient.
- Evaluation tab: easy (E2E-screenshotted) and hard question sets, per-question-type breakdown, with and without reranker.

## Use cases

- **Analysts, paralegals, compliance and research staff** who search several similar reports or manuals (for example three guides that all mention "fish", "salt" and "walking" with different numbers) and must show **which document and page** an answer came from.
- **Verifying a source** rather than trusting a black box: every passage carries its page number and score, and an optional page image highlights the cited text.
- **Retrieval-only use with no API key**: the search side works offline once the models are downloaded; an LLM key only adds the grounded answer.
- **Auditing LLM answers**: the faithfulness check flags sentences whose citations or content words the cited text does not support.

## How it works

```mermaid
flowchart LR
  P["PDFs"] --> E["extract.py: pypdf and OCR"]
  E --> C["chunking.py"]
  C --> R["retrieval.py: BM25, embeddings, RRF, rerank"]
  K["cache.py: embedding cache"] --> R
  R --> L["llm.py: prompt and provider calls"]
  L --> F["faithfulness.py: citation check"]
  R --> I["pageimage.py: cited page render"]
  S["service.py: load docs, build index"] --> R
  U["streamlit_app.py: thin UI"] --> S
  X["evaluation.py: metrics"] --> R
```

`docchat/extract.py` (pypdf + OCR) -> `chunking.py` -> `retrieval.py` (headers, BM25 + embeddings + RRF, cross-encoder rerank; `cache.py` persists embeddings) -> `llm.py` (prompt, provider calls) -> `faithfulness.py` (citation/support check). `service.py` loads documents, builds the index and locates the bundled sample data; `pageimage.py` renders the cited page with a highlight box; `evaluation.py` computes the metrics; `streamlit_app.py` is a thin UI. The OCR text of the sample is cached in `data/HealthyHeart.pages.json` so the demo starts fast.

## Results

Reproduce with `python scripts/benchmark.py`. Chunks: 120 words, 30 overlap, dense weight 0.5, MRR over the top 10. Hit means a top-k chunk is on a gold page of the gold document.

**Hard set**: `data/eval_hard.json`, 48 hand-written questions (15 direct, 15 paraphrased with low word overlap, 18 distractor-confusable) over the sample PDF plus 3 synthetic distractor documents (`data/distractor_docs.json`, written for this repo, 37 chunks total) that cover the same topics with different numbers. Gold labels were assigned by me; with 48 questions one question is ~2 points, so differences below ~4 points are noise.

| pipeline (hard set) | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.750 | 0.917 | 0.958 | 0.825 |
| Dense | 0.771 | 0.917 | 0.979 | 0.846 |
| Hybrid (before this upgrade) | 0.771 | 0.917 | 0.958 | 0.846 |
| Hybrid + headers | 0.812 | 0.917 | 0.958 | 0.869 |
| Hybrid + reranker | 0.812 | 0.979 | 1.000 | 0.884 |
| **Hybrid + headers + reranker (default)** | **0.854** | **0.979** | **1.000** | **0.908** |

Per type, hybrid MRR before -> after (headers + reranker): direct 0.889 -> 0.911, paraphrase 0.763 -> 0.839, distractor 0.880 -> 0.963. The paraphrase set is the hardest for lexical matching (BM25 MRR 0.628-0.640).

**Easy set**: `data/eval_qa.json`, the original 15 direct questions on the sample PDF only (25 chunks). Everything saturates at hit@3 = 1.000; hit@1 / MRR: hybrid 0.867 / 0.933 -> hybrid + rerank 0.933 / 0.967 (a one-question difference, not significant). This is why the hard set was added.

**Cold start** (this machine, 37 chunks, embedding model already downloaded, shared CPU): building the index took 19.3 s without cache hits vs 0.01 s with a warm persistent cache (embedding step only; model load and BM25 are not included). Streamlit Cloud disks are ephemeral, so the cache helps within a container's lifetime.

## Limitations

- Page-level gold labels only. The faithfulness check is lexical and was unit-tested, not benchmarked against human judgements; it was not run against a live LLM here (no key).
- The hard set is small (48 q) and its distractor documents are synthetic, so absolute numbers are not a claim about real-world corpora.
- Page-image highlights are approximate: OCR-based boxes mark lines whose words overlap the chunk; the highlight was checked visually on the sample, not benchmarked. Answer quality (not just retrieval) was not evaluated.
- Dense model is English-focused; first run downloads ~130 MB (+ ~80 MB reranker).
- OCR quality is imperfect (e.g. "2o0" for "200"); OCR of large uploads is slow on CPU.
- The sample PDF is a third-party article included for demonstration.

## Quick start

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
# open http://localhost:8501, ask a question about the bundled sample PDF or upload your own
```

Optionally set `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` (env var or `.streamlit/secrets.toml`) or paste the key in the sidebar. Keys are never stored.

## Tests and CI

```bash
python -m pytest -q          # 36 tests, all offline: embedder, reranker and LLM are mocked
ruff check .
python scripts/benchmark.py  # reproduces the result tables (downloads models)
```

CI (`.github/workflows/ci.yml`, Python 3.13) runs ruff, bandit, pip-audit and pytest.

## Deploy

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/hybrid-search-rag&branch=main&mainModule=streamlit_app.py) (one tap). Manual: share.streamlit.io: repository `hybrid-search-rag`, branch `main`, main file `streamlit_app.py`, Python 3.13. Optional secrets: `ANTHROPIC_API_KEY` and/or `OPENAI_API_KEY` (otherwise users paste a key in the sidebar). `.streamlit/config.toml` sets the theme and a 50 MB upload cap.

## Project structure

```text
streamlit_app.py   Streamlit UI
docchat/           extract, chunking, retrieval, cache, llm, faithfulness, pageimage, service, evaluation
data/              Sample PDF, cached OCR text, evaluation sets, distractor documents
scripts/           benchmark.py
tests/             pytest suite (offline)
docs/              DECISIONS.md and screenshots/
```

## Data & licences

The sample PDF `data/HealthyHeart.pdf` is a third-party Healthline article included for demonstration only. `data/distractor_docs.json` and the evaluation question sets were written for this repo. Models (`BAAI/bge-small-en-v1.5`, `Xenova/ms-marco-MiniLM-L-6-v2`) are downloaded at runtime under their own licences. Uploaded PDFs stay in your session.

<!-- ai-profile:start -->
## Author

Built by **Rijul Bhardwaj**, AI Engineer at Accion Labs (Bengaluru, India).

[Portfolio](https://personal-website.rijul-ec21.workers.dev/) · [GitHub](https://github.com/RijulBhardwaj) · [LinkedIn](https://www.linkedin.com/in/rijul-bhardwaj-22206629a)

To cite this project, use **Cite this repository** on the GitHub page (from `CITATION.cff`).
<!-- ai-profile:end -->
