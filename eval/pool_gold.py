"""Gold-document pooling (as in TREC): the same fact often appears in several
documents (e.g. the exam instructions are printed inside the student guide).
For every answerable question this lists the documents that contain ALL of its
key facts, so they can be reviewed and added to `gold_docs`. Without this step
a retriever would be punished for finding a correct copy of the answer.

Usage:  uv run python -m eval.pool_gold            (report only)
        uv run python -m eval.pool_gold --apply    (add candidates to the test set)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from uot_rag.index import Index
from uot_rag.text import normalize_for_search, tokenize

from .metrics import _fact_present

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--max-docs", type=int, default=6, help="skip facts so generic they match many docs")
    args = ap.parse_args()
    path = HERE / "testset.jsonl"
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    index = Index()
    docs_text = defaultdict(str)
    for c in index.chunks:
        docs_text[c.doc_id] += "\n" + c.title + "\n" + c.text
    prepared = {d: (normalize_for_search(t), set(tokenize(t))) for d, t in docs_text.items()}

    changed = 0
    for r in rows:
        if not r["answerable"] or not r.get("facts"):
            continue
        hits = [d for d, (norm, toks) in prepared.items()
                if all(any(_fact_present(a, norm, toks) for a in f.split("||")) for f in r["facts"])]
        new = [d for d in hits if d not in r["gold_docs"]]
        missing = [d for d in r["gold_docs"] if d not in hits]
        status = "OK" if not missing else f"gold doc lacks a fact: {missing}"
        print(f"{r['id']}: {len(hits)} docs contain all facts | {status}")
        if new and len(hits) <= args.max_docs:
            for d in new:
                print(f"      + candidate {d}  ({index.chunks[[c.doc_id for c in index.chunks].index(d)].title[:60]})")
            if args.apply:
                r["gold_docs"] += new
                changed += 1
        elif new:
            print(f"      ({len(new)} other docs match - facts too generic, not added)")
    if args.apply:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"updated {changed} questions")


if __name__ == "__main__":
    main()
