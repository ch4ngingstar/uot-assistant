"""Experiment: does cross-lingual query expansion help retrieval?

The decision is taken on the DEV set; the test-set numbers are reported only.
Translations are produced by the local LLM and cached in results/translations.json.

Usage:  uv run python -m eval.translation_experiment
"""
import json
import statistics
import time
from pathlib import Path

from uot_rag.index import Index
from uot_rag.llm import get_llm
from uot_rag.rag import translate_query
from uot_rag.retriever import Retriever
from uot_rag.text import detect_language

from .metrics import retrieval_metrics
from .run_eval import RESULTS, load_testset, write_csv

HERE = Path(__file__).resolve().parent


def main():
    cache_f = RESULTS / "translations.json"
    cache = json.loads(cache_f.read_text(encoding="utf-8")) if cache_f.exists() else {}
    llm = get_llm("ollama")
    r = Retriever(Index())
    r.search("warm up", mode="hybrid_rerank")
    rows = []
    for split, path in (("dev", HERE / "devset.jsonl"), ("test", HERE / "testset.jsonl")):
        tests = [t for t in load_testset(path) if t["answerable"]]
        for variant in ("baseline", "translated"):
            per_q, lat = [], []
            for t in tests:
                q = t["question"]
                alt = alt_lang = None
                if variant == "translated":
                    lang = detect_language(q)
                    if q not in cache:
                        t0 = time.perf_counter()
                        alt, alt_lang = translate_query(llm, q, lang)
                        cache[q] = {"text": alt, "lang": alt_lang, "ms": (time.perf_counter() - t0) * 1000}
                    alt, alt_lang = cache[q]["text"], cache[q]["lang"]
                hits, tm = r.search(q, mode="hybrid_rerank", top_k=10, alt_query=alt, alt_lang=alt_lang)
                lat.append(sum(tm.values()) + (cache[q]["ms"] if variant == "translated" else 0))
                docs = [h.chunk.doc_id for h in hits]
                m = retrieval_metrics(docs, t["gold_docs"], 5) | {"mrr10": retrieval_metrics(docs, t["gold_docs"], 10)["mrr"]}
                per_q.append(m | {"cross": t["type"] == "cross-lingual"})
            agg = {"split": split, "variant": variant, "questions": len(per_q),
                   "hit@1": statistics.fmean(1.0 if m["mrr10"] == 1 else 0.0 for m in per_q),
                   "hit@5": statistics.fmean(m["hit@5"] for m in per_q),
                   "mrr": statistics.fmean(m["mrr10"] for m in per_q),
                   "hit@5_crosslingual": statistics.fmean(m["hit@5"] for m in per_q if m["cross"]),
                   "latency_ms": statistics.fmean(lat)}
            rows.append({k: round(v, 4) if isinstance(v, float) else v for k, v in agg.items()})
            print(rows[-1])
    cache_f.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RESULTS / "translation_experiment.csv", rows)


if __name__ == "__main__":
    main()
