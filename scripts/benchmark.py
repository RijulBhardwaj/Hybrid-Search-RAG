"""Reproduce the README retrieval tables. Needs network on first run (model downloads).

    python scripts/benchmark.py [--rerank-model Xenova/ms-marco-MiniLM-L-12-v2]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from docchat import retrieval, service  # noqa: E402
from docchat.evaluation import evaluate, load_qa  # noqa: E402


def run(docs, qa, headers, reranker, size=120, overlap=30, by_type=False):
    idx = service.build_index(docs, size, overlap, dense=True, headers=headers)
    idx.reranker = reranker
    t = time.time()
    rows = evaluate(idx, qa, by_type=by_type)
    return idx, rows, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerank-model", default=retrieval.RERANK_MODEL)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    reranker = retrieval.CrossEncoderReranker(a.rerank_model)
    sample = {service.SAMPLE_NAME: service.sample_pages()}
    hard_docs = {**sample, **service.distractor_docs()}
    suites = {"easy (15 q, 1 doc)": (sample, load_qa(service.SAMPLE_QA)),
              "hard (48 q, 4 docs)": (hard_docs, load_qa(service.HARD_QA))}
    out = []
    for sname, (docs, qa) in suites.items():
        for headers in (False, True):
            idx, rows, secs = run(docs, qa, headers, reranker, by_type=sname.startswith("hard"))
            for r in rows:
                out.append({"suite": sname, "headers": headers, "chunks": len(idx.chunks), **r})
    df = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
