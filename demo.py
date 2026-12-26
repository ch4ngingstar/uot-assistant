"""Run the lexical retriever on the bundled calendar and audit the recorded experiment."""
import argparse
import csv
from pathlib import Path

from uot_rag.chunking import chunk_pages
from uot_rag.index import BM25
from uot_rag.ingest import load_corpus
from uot_rag.text import tokenize

ROOT = Path(__file__).resolve().parent


def search(query):
    chunks = chunk_pages(load_corpus(ROOT / "data/documents/demo"))
    index = BM25([tokenize(c.embed_text()) for c in chunks])
    scores = index.scores(tokenize(query))
    best = int(scores.argmax())
    return chunks[best] if scores[best] > 0 else None


def benchmark():
    folder = ROOT / "eval/results"
    with (folder / "retrieval_modes.csv").open(encoding="utf-8-sig") as f:
        modes = list(csv.DictReader(f))
    for mode in modes:
        name = mode["config"]
        with (folder / f"retrieval_{name}_per_question.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        hits = sum(int(float(r["hit@5"])) for r in rows)
        mrr = sum(float(r["mrr"]) for r in rows) / len(rows)
        if (len(rows) != int(mode["questions"]) or len({r["id"] for r in rows}) != len(rows)
                or round(hits / len(rows), 4) != float(mode["hit@5"])
                or abs(mrr - float(mode["mrr"])) > 0.0001):
            raise ValueError(f"Summary mismatch for {name}")
        yield name, hits, len(rows), mrr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="When do resit exams start?")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        for name, hits, count, mrr in benchmark():
            print(f"{name:26}  Hit@5 {hits}/{count}   MRR {mrr:.4f}")
    else:
        result = search(args.query)
        if result:
            print(result.doc_id, result.text, sep="\n")
        else:
            print("No matching terms.")
