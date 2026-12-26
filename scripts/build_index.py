"""Build (or rebuild) the search index from data/documents.

Usage:  uv run python scripts/build_index.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from uot_rag.config import settings  # noqa: E402
from uot_rag.index import build_index  # noqa: E402

if __name__ == "__main__":
    print(f"embedding model: {settings.embed_model}")
    stats = build_index()
    print(json.dumps(stats, indent=1))
