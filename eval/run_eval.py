"""Evaluation runner.

  uv run python -m eval.run_eval retrieval              compare the 4 retrieval modes
  uv run python -m eval.run_eval chunks                 chunk-size ablation (rebuilds temp indexes)
  uv run python -m eval.run_eval generation --provider ollama
  uv run python -m eval.run_eval generation --provider gemini
  uv run python -m eval.run_eval generation --provider ollama --closed-book   (no-RAG baseline)

Results are written to eval/results/ as CSV / JSONL and summarised by eval/report.py.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from uot_rag.config import DATA_DIR, settings
from uot_rag.index import Index, build_index
from uot_rag.llm import get_llm
from uot_rag.rag import RAG, is_refusal, NO_ANSWER_TAG
from uot_rag.retriever import MODES, Retriever

from .metrics import binary_prf, fact_recall, percentile, retrieval_metrics, token_f1

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
KS = (1, 3, 5, 10)


def load_testset(path: Path = HERE / "testset.jsonl") -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        r["gold_docs"] = set(r.get("gold_docs", []))
    return rows


def write_csv(path: Path, rows: list[dict]):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel shows Arabic
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def mean(values) -> float:
    values = list(values)
    return statistics.fmean(values) if values else float("nan")


# ----------------------------------------------------------------------------
# retrieval
# ----------------------------------------------------------------------------
def eval_retrieval(retriever: Retriever, tests: list[dict], modes=MODES, label: str = "") -> list[dict]:
    answerable = [t for t in tests if t["answerable"]]
    summary = []
    for mode in modes:
        per_q, lat = [], []
        translations = {}
        tf = RESULTS / "translations.json"
        if mode == "hybrid_rerank_translate" and tf.exists():
            translations = json.loads(tf.read_text(encoding="utf-8"))
        for t in answerable:
            if mode == "hybrid_rerank_translate":
                tr = translations.get(t["question"])  # cached local-LLM translation
                hits, timings = retriever.search(t["question"], mode="hybrid_rerank", top_k=max(KS),
                                                 alt_query=tr and tr["text"], alt_lang=tr and tr["lang"])
                timings["translate_ms"] = tr["ms"] if tr else 0.0
            else:
                hits, timings = retriever.search(t["question"], mode=mode, top_k=max(KS))
            lat.append(sum(timings.values()))
            docs = [h.chunk.doc_id for h in hits]
            row = {"id": t["id"], "lang": t["lang"], "type": t.get("type", "")}
            for k in KS:
                for name, v in retrieval_metrics(docs, t["gold_docs"], k).items():
                    if name == "mrr" and k != max(KS):
                        continue
                    row[name] = v
            per_q.append(row)
        agg = {"config": label or mode, "mode": mode, "questions": len(per_q)}
        for key in per_q[0]:
            if key not in ("id", "lang", "type"):
                agg[key] = round(mean(r[key] for r in per_q), 4)
        for lang in ("en", "ar"):
            sub = [r for r in per_q if r["lang"] == lang]
            if sub:
                agg[f"hit@5_{lang}"] = round(mean(r["hit@5"] for r in sub), 4)
        agg["latency_ms_mean"] = round(mean(lat), 1)
        agg["latency_ms_p95"] = round(percentile(lat, 0.95), 1)
        summary.append(agg)
        print(json.dumps(agg, ensure_ascii=False))
        write_csv(RESULTS / f"retrieval_{label or mode}_per_question.csv", per_q)
    return summary


def cmd_retrieval(args):
    tests = load_testset()
    retriever = Retriever(Index())
    retriever.search("warm up", mode="hybrid_rerank")  # load models before timing
    write_csv(RESULTS / "retrieval_modes.csv", eval_retrieval(retriever, tests, modes=MODES + ("hybrid_rerank_translate",)))


def cmd_chunks(args):
    tests = load_testset()
    rows = []
    for size in args.sizes:
        idx_dir = DATA_DIR / "index_ablation" / f"size_{size}"
        stats = build_index(index_dir=idx_dir, chunk_size=size, chunk_overlap=int(size * 0.17))
        retriever = Retriever(Index(idx_dir))
        retriever.search("warm up", mode="hybrid_rerank")
        for r in eval_retrieval(retriever, tests, modes=("dense", "hybrid_rerank"), label=f"size{size}"):
            r.update({"chunk_size": size, "chunks": stats["chunks"]})
            rows.append(r)
    write_csv(RESULTS / "retrieval_chunk_size.csv", rows)


# ----------------------------------------------------------------------------
# generation
# ----------------------------------------------------------------------------
CLOSED_BOOK_SYSTEM = (
    "You are an assistant for the University of Technology (UOT), Baghdad, Iraq. Answer the question "
    "from your own knowledge. If you do not know, reply exactly " + NO_ANSWER_TAG + ". Answer in the "
    "language of the question.")


def closed_book(llm, question: str) -> dict:
    t0 = time.perf_counter()
    first, text = None, ""
    for tok in llm.stream(CLOSED_BOOK_SYSTEM, question):
        first = first or (time.perf_counter() - t0) * 1000
        text += tok
    total = (time.perf_counter() - t0) * 1000
    return {"answer": text.strip(), "refused": is_refusal(text), "cited": [], "sources": [],
            "timings": {"generate_ms": total, "first_token_ms": first or total, "total_ms": total}}


def cmd_generation(args):
    tests = load_testset()
    if args.limit:
        tests = tests[: args.limit]
    provider = args.provider
    name = provider.replace(":", "_") + ("_closedbook" if args.closed_book else "") + (f"_{args.tag}" if args.tag else "")
    out = RESULTS / f"gen_{name}.jsonl"
    done = {}
    if args.fresh and out.exists():
        out.unlink()
    if out.exists():  # resume (free-tier APIs can stop mid-run)
        for l in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            done[r["id"]] = r
    rag = None if args.closed_book else RAG()
    llm = get_llm(provider)
    ok, why = llm.available()
    if not ok:
        raise SystemExit(why)
    if rag:
        rag.ask("warm up question", provider=provider)

    with open(out, "a", encoding="utf-8") as f:
        for i, t in enumerate(tests, 1):
            if t["id"] in done:
                continue
            try:
                res = closed_book(llm, t["question"]) if args.closed_book else rag.ask(t["question"], provider=provider)
            except Exception as e:  # noqa: BLE001
                print(f"[{t['id']}] ERROR {e}")
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print("rate limit reached - rerun later to resume")
                    break
                continue
            src_docs = [s["doc_id"] for s in res.get("sources", [])]
            cited_docs = [src_docs[n - 1] for n in res.get("cited", []) if 0 < n <= len(src_docs)]
            row = {
                "id": t["id"], "lang": t["lang"], "type": t.get("type", ""), "answerable": t["answerable"],
                "question": t["question"], "answer": res["answer"], "refused": res["refused"],
                "gated": res.get("gated", False), "reference": t.get("answer", ""),
                "token_f1": token_f1(res["answer"], t.get("answer", "")) if t["answerable"] and not res["refused"] else 0.0,
                "fact_recall": fact_recall(res["answer"], t.get("facts", [])) if t["answerable"] and not res["refused"] else 0.0,
                "cited_docs": cited_docs,
                "citation_precision": (sum(d in t["gold_docs"] for d in cited_docs) / len(cited_docs)) if cited_docs else None,
                "timings": res["timings"], "model": llm.name,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done[t["id"]] = row
            print(f"[{i}/{len(tests)}] {t['id']} refused={row['refused']} F1={row['token_f1']:.2f} "
                  f"facts={row['fact_recall']:.2f} {row['timings'].get('total_ms', 0)/1000:.1f}s")
            if provider.startswith("gemini"):
                time.sleep(args.sleep)  # stay inside the free-tier requests-per-minute limit
    summarize_generation(out)


def summarize_generation(path: Path) -> dict:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ans = [r for r in rows if r["answerable"]]
    # positive class = "the system abstains"; truth = question is unanswerable
    abst = binary_prf([0 if r["answerable"] else 1 for r in rows], [1 if r["refused"] else 0 for r in rows])
    correct = [(r["fact_recall"] >= 0.5) if r["answerable"] else r["refused"] for r in rows]
    cits = [r["citation_precision"] for r in ans if r["citation_precision"] is not None]
    tm = lambda k: [r["timings"][k] for r in rows if k in r["timings"] and not r.get("gated")]  # noqa: E731
    s = {
        "run": path.stem.removeprefix("gen_"), "questions": len(rows), "answerable": len(ans),
        "overall_accuracy": round(mean(correct), 4),
        "answer_accuracy": round(mean(r["fact_recall"] >= 0.5 for r in ans), 4),
        # strict: every key fact present (the lenient score above accepts half)
        "answer_accuracy_strict": round(mean(r["fact_recall"] >= 0.999 for r in ans), 4),
        "overall_accuracy_strict": round(mean([(r["fact_recall"] >= 0.999) if r["answerable"] else r["refused"]
                                               for r in rows]), 4),
        "fact_recall": round(mean(r["fact_recall"] for r in ans), 4),
        "token_f1": round(mean(r["token_f1"] for r in ans), 4),
        "false_refusal_rate": round(mean(r["refused"] for r in ans), 4),
        "citation_precision": round(mean(cits), 4) if cits else None,
        "abstain_precision": round(abst["precision"], 4), "abstain_recall": round(abst["recall"], 4),
        "abstain_f1": round(abst["f1"], 4),
        "first_token_s_mean": round(mean(tm("first_token_ms")) / 1000, 2),
        "total_s_mean": round(mean(tm("total_ms")) / 1000, 2),
        "total_s_p95": round(percentile(tm("total_ms"), 0.95) / 1000, 2),
        "retrieve_ms_mean": round(mean(tm("retrieve_ms")), 1) if tm("retrieve_ms") else None,
        "rerank_ms_mean": round(mean(tm("rerank_ms")), 1) if tm("rerank_ms") else None,
    }
    for lang in ("en", "ar"):
        sub = [r for r in ans if r["lang"] == lang]
        if sub:
            s[f"answer_accuracy_{lang}"] = round(mean(r["fact_recall"] >= 0.5 for r in sub), 4)
    (RESULTS / f"summary_{s['run']}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("retrieval")
    c = sub.add_parser("chunks")
    c.add_argument("--sizes", type=int, nargs="+", default=[500, 900, 1400])
    g = sub.add_parser("generation")
    g.add_argument("--provider", default=settings.llm_provider)
    g.add_argument("--closed-book", action="store_true")
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--fresh", action="store_true")
    g.add_argument("--sleep", type=float, default=6.0)
    g.add_argument("--tag", default="")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    {"retrieval": cmd_retrieval, "chunks": cmd_chunks, "generation": cmd_generation}[args.cmd](args)


if __name__ == "__main__":
    main()
