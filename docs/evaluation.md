# Evaluating UOT Assistant

## Three ways to try it

| Path | What it checks | Inputs |
|---|---|---|
| `python -X utf8 demo.py` | Local lexical search | Five short calendar notes |
| `python demo.py --audit` | Recorded Hit@5 and MRR for five retrieval strategies | Per-question score tables |
| Full web app | Retrieval, reranking, streamed answers and citations | Documents you choose to index |

The sample notes summarize a snapshot of the [upper-stage academic calendar](https://sp.uotechnology.edu.iq/_academic-calendar-2/#upper). Check current dates with the university. Screenshots show the larger research collection.

## Reading the experiment

The original evaluation used 713 documents, 1,923 pages and 4,639 chunks. The public repository omits the bulk university archive, generated answers, local vector index and model weights. Reproducing the historical model run requires that original corpus. The audit is a consistency check on the included scores.

- [Development questions](../eval/devset.jsonl) supported tuning. The [test questions](../eval/testset.jsonl) include 71 answerable and 16 out-of-scope cases.
- [Retrieval metrics](../eval/metrics.py) count a passage as relevant if its document is in the gold set. Several passages can come from the same document.
- The translated run found relevant passages for 31/35 English and 35/36 Arabic queries. [Translation timing](../eval/results/translation_experiment.csv) comes from a separate run.
- [Citation precision](../eval/results/summary_ollama.json) was 76.84% by document matching. Checking whether a passage actually supports a claim still takes human review.
- The [closed-book comparison](../eval/results/summary_ollama_closedbook.json) disables retrieval. Automatic fact matching and [manual judgments](../eval/results/manual_review_summary.json) answer different questions.

## Running a new evaluation

Use a separate working copy because the evaluation scripts write to `eval/results/`. Build an index first. Replace the question set with questions whose gold document IDs match your collection. Run `uv run python -m eval.run_eval retrieval` or `uv run python -m eval.run_eval generation --provider ollama`. Save the model tags, hardware and corpus snapshot alongside new results.

## Configuration

Copy [.env.example](../.env.example) to `.env` if you need overrides. Set `RAG_DEVICE=cpu` to force CPU inference. For scanned PDFs, install Tesseract with Arabic and English language data and set `TESSERACT_CMD` and `TESSDATA_DIR`. Do not commit secrets or private documents.

[BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) provides multilingual embeddings. [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) scores query-passage pairs. The local model runs through Ollama. Each model has its own distribution terms.
