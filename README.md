<div align="center">

<img src="assets/logo.svg" alt="Hybrid Search RAG logo" width="120" />

# Hybrid Search RAG

**Retrieval-augmented generation that fuses dense vector search with sparse BM25 keyword search, built on LlamaIndex, FastEmbed and Chroma.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG-7C3AED)
![Chroma](https://img.shields.io/badge/Chroma-vector%20store-FF6446)
![FastEmbed](https://img.shields.io/badge/FastEmbed-bge--small--en--v1.5-2563EB)
![Hugging Face](https://img.shields.io/badge/HF%20Inference-zephyr--7b-FFD21E?logo=huggingface&logoColor=black)

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Hybrid Search RAG: OCR and split, dense FastEmbed plus Chroma retrieval, sparse BM25 retrieval, merged by reciprocal-rank fusion." width="900">

</div>

## Features

- Indexes a document into Chroma using FastEmbed `BAAI/bge-small-en-v1.5` embeddings (local, no API key)
- **True hybrid retrieval**: dense Chroma search and sparse BM25, merged by reciprocal-rank fusion (`QueryFusionRetriever`)
- Optional answer generation with `HuggingFaceH4/zephyr-7b-alpha` through the Hugging Face Inference API (notebook only)
- `hybrid_search.py`: runnable retrieval-only demo, no LLM and no key
- `ocr_pdf.py`: OCRs the bundled scanned PDF (`rapidocr-onnxruntime` + PyMuPDF), because it has no text layer

## Architecture

```mermaid
flowchart LR
  P[HealthyHeart.pdf scanned] -->|ocr_pdf.py| T[data/HealthyHeart.txt]
  T --> N[SentenceSplitter nodes]
  N --> E[FastEmbed bge-small] --> C[(Chroma)]
  N --> B[BM25 index]
  Q[Query] --> C
  Q --> B
  C --> F[Reciprocal rank fusion]
  B --> F
  F --> L[HF Inference LLM, notebook]
  L --> A[Answer]
```

Note: LlamaIndex's Chroma store supports only default (dense) and MMR query modes. In the original notebook, `vector_store_query_mode="hybrid"` therefore returned exactly the dense results; I verified it returns the same hits and scores as the default mode. The notebook now uses explicit BM25 fusion instead.

## Tech stack

LlamaIndex (`llama-index-core` 0.14), `llama-index-embeddings-fastembed`, `llama-index-vector-stores-chroma`, `llama-index-retrievers-bm25`, `llama-index-llms-huggingface-api`, ChromaDB, PyMuPDF, RapidOCR.

## Quickstart

```bash
git clone https://github.com/RijulBhardwaj/Hybrid-Search-RAG.git
cd Hybrid-Search-RAG
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python ocr_pdf.py                                   # once: creates data/HealthyHeart.txt (gitignored)
python hybrid_search.py "how much sodium per day"   # retrieval only, no key needed
```

For generated answers open `Hybrid Rag.ipynb` and provide a Hugging Face token (see `.env.example`). The first run downloads the embedding model (about 130 MB).

## Results

Verified on 2026-12-03 (Python 3.12, llama-index-core 0.14.26): `hybrid_search.py` OCRs the 12-page PDF (about 600 to 1,700 characters per page), builds the index and returns three fused hits for each query tried ("what causes heart attacks", "how much sodium per day"). The sodium query ranks the salt-intake passage first. No retrieval-quality benchmark has been run, and the LLM answer cells have not been re-run (the hosted model's availability is unchecked).

## Roadmap

- Evaluate hybrid vs dense-only on a labelled question set
- Swap the Inference API model for one that is currently served, or a local model
- Gradio/Streamlit demo with a user-supplied token

> The sample PDF is a third-party article (Healthline); keep it only if you are comfortable with that, and consider replacing it with your own document. No licence file is present yet.
