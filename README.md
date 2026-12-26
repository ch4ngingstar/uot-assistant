<h1 align="center">UOT Assistant</h1>
<p align="center"><i>Ask in Arabic or English. Open the passage behind the answer.</i></p>
<p align="center">
  <a href="https://github.com/ch4ngingstar/uot-assistant/actions/workflows/ci.yml"><img alt="Tests" src="https://github.com/ch4ngingstar/uot-assistant/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <img alt="Arabic and English" src="https://img.shields.io/badge/Arabic%20%2B%20English-164D73">
  <img alt="Local generation with Ollama" src="https://img.shields.io/badge/Ollama-local-246858">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-375B83">
</p>
<p align="center"><a href="#try-search">Try search</a> · <a href="#benchmark">Benchmark</a> · <a href="#run-the-app">Run the app</a> · <a href="docs/evaluation.md">Evaluation notes</a></p>

![An Arabic question with a highlighted citation and five expandable source passages](docs/ui_answer_ar.png)

*Research build with the original document collection. [See an English follow-up](docs/ui_answer_en.png).*

A student asks in English when resit exams begin. The timetable is in Arabic. An exact keyword search can miss the date even when the right document is in the library.

UOT Assistant searches both languages, ranks candidate passages and links each answer back to its sources. It can decline a question when the evidence is weak. This is an independent student project built around documents from the University of Technology, Iraq.

## Try search

Five bilingual calendar notes come with the repository. This demo uses the same text normalization, chunking and BM25 implementation as the app. It runs on CPU without model downloads or API keys.

```bash
git clone https://github.com/ch4ngingstar/uot-assistant.git
cd uot-assistant
python -m pip install numpy pymupdf python-dotenv
python -X utf8 demo.py "When do resit exams start?"
python -X utf8 demo.py "متى تبدأ العطلة الربيعية؟"
python demo.py --audit
```

The first two queries print the top matching passage. The audit recomputes Hit@5 and mean reciprocal rank from the archived per-question scores.

## Benchmark

The original experiment indexed **713 documents** into **4,639 passages**. It tested 35 English and 36 Arabic answerable questions. A hit means that at least one of the first five passages came from a relevant document.

| Retrieval strategy | Hits | Hit@5 | MRR | Mean time |
|---|---:|---:|---:|---:|
| BM25 | 47/71 | 66.20% | 0.554 | 1.2 ms |
| BGE-M3 | 55/71 | 77.46% | 0.677 | 24.2 ms |
| Rank fusion | 54/71 | 76.06% | 0.622 | 22.1 ms |
| Fusion + reranking | 64/71 | 90.14% | 0.808 | 722.9 ms |
| Reranking + translated query | 66/71 | 92.96% | 0.832 | 1,534.2 ms |

**Where did the extra time pay off?** Reranking found a relevant document for ten additional questions. Translation added two more hits and roughly doubled mean retrieval time. The [recorded timings](eval/results/retrieval_modes.csv) depend on hardware and run conditions.

<details>
<summary>How often was the generated answer correct?</summary>

A [manual review](eval/results/manual_review_summary.json) rated 55 answers correct, 8 partial and 6 wrong. The assistant declined the other 2 answerable questions. It also declined all 16 deliberately unanswerable questions.

A retrieval hit alone cannot establish that an answer is correct. The [automated evaluation](eval/results/summary_ollama.json) measures fact overlap, citation precision and refusal behavior separately.

</details>

## How it works

1. [Ingestion](uot_rag/ingest.py) reads PDF, DOCX, Markdown and plain text. Optional OCR handles scans. Normalization repairs Arabic presentation forms before search.
2. [Retrieval](uot_rag/retriever.py) merges BM25 and BGE-M3 candidates with reciprocal rank fusion. A cross-encoder reranks passages against the question.
3. [Generation](uot_rag/rag.py) checks relevance, then streams a response with numbered citations. The [FastAPI app](app/server.py) serves the matching local documents for inspection.

## Run the app

Use Python 3.12, [uv](https://docs.astral.sh/uv/) and a running [Ollama](https://ollama.com/) service. The full setup downloads the encoders and language model. The lockfile selects the CUDA 12.8 PyTorch distribution.

```bash
uv sync --frozen
ollama pull qwen3.5:4b
uv run python scripts/build_index.py
uv run uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Open [localhost:8000](http://127.0.0.1:8000) and try a calendar question. To search your own material, place permitted documents under `data/documents/` and rerun the index build. It replaces the previous local index. Keep the app on localhost because it serves indexed files and accepts uploads.

Ollama is the default. Gemini is optional and sends prompts and retrieved text to an external service. Read [configuration and evaluation notes](docs/evaluation.md) before switching providers or comparing results.

## Tests

```bash
python -m pip install pytest numpy pymupdf python-dotenv
python -m pytest -q
```

[Question set](eval/testset.jsonl) · [Ranked retrieval results](eval/results/retrieval_hybrid_rerank_translate_per_question.csv) · [Chunk-size experiment](eval/results/retrieval_chunk_size.csv)

---

Built by [Ali Muhammad](https://github.com/ch4ngingstar) · Independent academic project
