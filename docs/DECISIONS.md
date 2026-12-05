# Upgrade decisions (elephant / goldfish review)

Elephant = what we know about this repo (12-page scanned PDF, OCR cached, ~1 GB RAM / CPU-only Streamlit Cloud,
past eval saturated at hit@3 so it could not show differences). Goldfish = would a first-time user get value in 10 s.
Research note: no live web research was possible in this pass; choices rely on prior knowledge of the space
(NotebookLM, ChatPDF, Adobe Acrobat AI Assistant; common complaints: unverifiable answers, hallucinated citations,
confusion between similar documents) and of current retrieval practice (hybrid retrieval + cross-encoder rerank,
contextual chunk headers). Persona: an analyst or paralegal comparing several similar reports who must verify sources.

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
| Page-image citations | Needs pypdfium2 render per hit; uploaded bytes not retained in session cache | Nice but not core | CUT (not this pass) |
| Multi-document collections | Already supported (docs dict, doc name in citations) | Needs the hard eval to prove it | KEEP (now evaluated) |
