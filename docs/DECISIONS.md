# Upgrade decisions (elephant / goldfish review)

Elephant = what we know about this repo (12-page scanned PDF, OCR cached, ~1 GB RAM / CPU-only Streamlit Cloud,
past eval saturated at hit@3 so it could not show differences). Goldfish = would a first-time user get value in 10 s.
## Research (4 web searches, 2026-12-06; sources are mostly review/vendor blogs, so treat as indicative)
- Humata: citation highlighting on the source page is the most-cited strength; cons are weak scanned-PDF/OCR support (paid tier only) and page-based pricing. https://mspoweruser.com/humata-ai-review , https://www.capterra.co.uk/software/1059503/humata
- NotebookLM / ChatPDF comparisons: NotebookLM suits multi-source research with clear citations but cannot show graphics/tables from PDFs and image-only PDFs have been poorly supported; ChatPDF is single-document with free-tier limits. https://autogpt.net/best-ai-tools-for-chatting-with-pdfs/ , https://support.google.com/notebooklm/answer/16269187 , https://www.androidauthority.com/p-3603778/
- Citations lack page metadata in NotebookLM (points to a passage, not a page). https://www.casrai.org/guides/notebooklm-for-research-workflows
- Reranking practice: two-stage retrieve-then-rerank; ms-marco-MiniLM-L-6-v2 is a common light default; pool of 50-100 suggested; domain mismatch makes fixed score cutoffs unreliable; a 2025 benchmark reports reranking can lift recall yet lower answer quality, so measure both. https://redis.io/blog/top-reranking-models-rag-accuracy.md , https://www.splunk.com/en_us/blog/artificial-intelligence/reranker-models.html , https://developer.nvidia.com/blog/how-using-a-reranking-microservice-can-improve-accuracy-and-costs-of-information-retrieval
- Takeaways applied: page-image citation with highlight (Humata's praised feature) built; scanned-PDF support (OCR + OCR-box highlight) is a differentiator; no score cutoff used; we only measured retrieval, not answer quality (noted as limitation). Candidate not done: raising rerank pool from 20 to 50-100 (not measured here; CPU cost).

Elephant = what we know about this repo (12-page scanned PDF, OCR cached, ~1 GB RAM / CPU-only Streamlit Cloud,
past eval saturated at hit@3 so it could not show differences). Goldfish = would a first-time user get value in 10 s.
Persona: an analyst or paralegal comparing several similar reports who must verify sources.

| Item | Elephant | Goldfish | Verdict |
|---|---|---|---|
| PDF extraction + OCR fallback | Needed: sample is scanned; OCR cached | Invisible, works | KEEP |
| Word-window chunking | Simple, adjustable | Fine | KEEP |
| BM25 + dense + RRF | Baseline; saturates on the small eval | Value clear (passages with pages) | KEEP |
| Provider choice Anthropic/OpenAI, own key | Required by spec | Fine | KEEP |
| 15-question eval (1 doc) | Saturates (hit@3 = 1.0); cannot discriminate | "Everything is perfect" is not credible | IMPROVE: keep as "easy" set, add hard set |
| Hard eval set (48 q: direct, paraphrase, distractor; 4 docs) | Needs doc-level gold; distractors must be redistributable, so written synthetically | Shows metrics that move | ADD |
| Cross-encoder reranker | Xenova/ms-marco-MiniLM-L-6-v2 is ~80 MB; bge-reranker-base is ~1 GB on disk, too heavy for 1 GB RAM | "Results are better ordered" | ADD (MiniLM-L-6, top-20 pool) |
| Contextual chunk headers | Free (no model); helps multi-doc ambiguity | Invisible | ADD (toggle, shown text unchanged) |
| Persistent embedding cache | Cold start re-embeds every chunk each restart; cache is per-text sha256 so re-chunking also reuses | Faster start | ADD (on-disk npz; Cloud disk is ephemeral so benefit is per-container) |
| Faithfulness check | Anthropic/OpenAI answers could carry invented numbers/citations; LLM-judge would cost extra calls | "Can I trust this sentence?" | ADD (deterministic lexical check, no extra LLM call) |
| Page-image citations | pypdfium2 (already pinned for OCR) renders the page; box from PDF text layer, else RapidOCR line boxes, else plain render | Humata's most-praised feature: see the source | ADD (built) |
| Multi-document collections | Already supported (docs dict, doc name in citations) | Needs the hard eval to prove it | KEEP (now evaluated) |
