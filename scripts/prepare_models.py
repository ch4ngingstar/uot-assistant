"""Download the two search models once (about 4.5 GB, cached for later runs) and
check that the bundled search index is in place.

Usage:  uv run python scripts/prepare_models.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from uot_rag.config import INDEX_DIR  # noqa: E402
from uot_rag.index import embedder  # noqa: E402
from uot_rag.retriever import reranker  # noqa: E402

if __name__ == "__main__":
    print("Downloading / loading the embedding model (BGE-M3)...", flush=True)
    embedder()
    print("Downloading / loading the re-ranking model (bge-reranker-v2-m3)...", flush=True)
    reranker()
    if (INDEX_DIR / "chunks.jsonl").exists():
        print(f"Search index ready: {INDEX_DIR}")
    else:
        print("Search index not found. Build it with:  uv run python scripts/build_index.py")
        sys.exit(1)
