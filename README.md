<div align="center">

<table>
<tr>
<td width="170" align="center"><img src="assets/mascot.svg" width="140" alt="Cartoon purple octopus librarian in glasses holding two magnifying glasses over a stack of books."></td>
<td>
<h1>Hybrid Search RAG</h1>
<b>Retrieval-augmented generation that fuses dense vector search</b><br>
<b>with sparse BM25 keyword search.</b>
</td>
</tr>
</table>

<p align="center">
<a href="#quickstart"><img src="https://img.shields.io/badge/QUICK_START-RUN_IT-22C55E?style=for-the-badge&labelColor=0D1117" alt="QUICK START: RUN IT"></a>
<img src="https://img.shields.io/badge/PYTHON-3.10%2B-3776AB?style=for-the-badge&labelColor=0D1117" alt="PYTHON: 3.10+">
<img src="https://img.shields.io/badge/RETRIEVAL-DENSE_%2B_BM25-8B5CF6?style=for-the-badge&labelColor=0D1117" alt="RETRIEVAL: DENSE + BM25">
<a href="#results"><img src="https://img.shields.io/badge/VERIFIED-2026--12--03-16A34A?style=for-the-badge&labelColor=0D1117" alt="VERIFIED: 2026-12-03"></a>
<img src="https://img.shields.io/badge/STACK-LLAMAINDEX_%2B_CHROMA-7C3AED?style=for-the-badge&labelColor=0D1117" alt="STACK: LLAMAINDEX + CHROMA">
</p>
<p align="center">
<img src="https://img.shields.io/badge/LlamaIndex-7C3AED?style=flat" alt="LlamaIndex">
<img src="https://img.shields.io/badge/Chroma-FF6446?style=flat" alt="Chroma">
<img src="https://img.shields.io/badge/FastEmbed-2563EB?style=flat" alt="FastEmbed">
<img src="https://img.shields.io/badge/BM25-0F766E?style=flat" alt="BM25">
<img src="https://img.shields.io/badge/PyMuPDF-475569?style=flat" alt="PyMuPDF">
<img src="https://img.shields.io/badge/Hugging_Face-FFD21E?style=flat&logo=huggingface&logoColor=black" alt="Hugging Face">
</p>
<!-- LIVE_DEMO -->

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=python+hybrid_search.py+%22how+much+sodium+per+day%22" alt="Animated terminal line typing: python hybrid_search.py "how much sodium per day"">

<img src="assets/story.svg" width="100%" alt="Comic strip: an octopus librarian worries that keyword search misses meaning and vectors miss exact words, fuses both with LlamaIndex, and the sodium query ranks the salt passage first.">

[Features](#features) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Results](#results) · [Roadmap](#roadmap)

<img src="assets/banner.svg" alt="Hybrid Search RAG: OCR and split, dense FastEmbed plus Chroma retrieval, sparse BM25 retrieval, merged by reciprocal-rank fusion." width="900">

</div>

## 📰 News

- **2026-12-03**: Illustrated README: mascot, comic strip and badge grid.
- **2026-12-03**: Working hybrid retrieval script, README polish and notebook fixes (PR #1).
- **2024-08-19**: Repository created with the notebook and first uploads.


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
