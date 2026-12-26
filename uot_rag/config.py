"""Central configuration. Every tunable value of the pipeline lives here so the
experiments in eval/ can override them in one place."""
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# The native libraries behind ChromaDB (HNSW) and Tesseract cannot open files in a
# folder whose path has non-ASCII characters (for example an Arabic "Desktop" folder).
# In that case the index and the OCR language files live in C:\uot-rag-data instead
# and are copied there from the project the first time they are needed.
SAFE_DIR = Path(os.getenv("UOT_RAG_SAFE_DIR") or Path(os.environ.get("SystemDrive", "C:") + "\\") / "uot-rag-data")


def ascii_path(src: Path, name: str) -> Path:
    try:
        str(src).encode("ascii")
        return src
    except UnicodeEncodeError:
        dst = SAFE_DIR / name
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst)
        return dst


DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "documents"      # cleaned corpus the index is built from
INDEX_DIR = ascii_path(DATA_DIR / "index", "index")   # chunks.jsonl, Chroma DB, BM25 files
UPLOAD_DIR = DOCS_DIR / "uploads"      # documents added from the web UI
MODELS_DIR = DATA_DIR / "models"       # local fp16 copies of the encoders (fast, offline)


def _model(local_name: str, hub_id: str) -> str:
    """Prefer the local copy (no network, loads in seconds) over the Hugging Face hub."""
    local = MODELS_DIR / local_name
    return str(local) if (local / "config.json").exists() else hub_id


if (MODELS_DIR / "bge-m3").exists() and (MODELS_DIR / "bge-reranker-v2-m3").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")   # the system runs fully offline


@dataclass
class Settings:
    # --- chunking -------------------------------------------------------
    chunk_size: int = 900          # max characters per chunk
    chunk_overlap: int = 150       # characters repeated between neighbours
    min_chunk_chars: int = 60      # drop tiny fragments (menus, footers)

    # --- models ---------------------------------------------------------
    embed_model: str = field(default_factory=lambda: _model("bge-m3", "BAAI/bge-m3"))
    rerank_model: str = field(default_factory=lambda: _model("bge-reranker-v2-m3", "BAAI/bge-reranker-v2-m3"))
    device: str = field(default_factory=lambda: os.getenv("RAG_DEVICE", "auto"))

    # --- retrieval ------------------------------------------------------
    retrieval_mode: str = "hybrid_rerank"  # bm25 | dense | hybrid | hybrid_rerank
    candidates: int = 30           # per retriever, before fusion
    rrf_k: int = 60                # Reciprocal Rank Fusion constant
    top_k: int = 5                 # chunks sent to the LLM
    # Relevance gate: 1/10 of the lowest top score of an answerable dev-set question
    # (0.16), a safety margin for cross-lingual phrasing (see eval/devset.jsonl)
    min_rerank_score: float = 0.016
    query_translation: bool = True   # cross-lingual query expansion (enabled after the dev-set experiment)

    # --- generation -----------------------------------------------------
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3.5:4b"))
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    temperature: float = 0.1
    max_answer_tokens: int = 700


settings = Settings()
