"""Building and loading the two indexes over the same chunks:

* Dense index  - BGE-M3 embeddings stored in a persistent ChromaDB collection
                 (cosine similarity, HNSW graph).
* Sparse index - Okapi BM25 over Arabic-normalised, lightly stemmed tokens.
"""
import json
import math
import shutil
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_pages
from .config import DOCS_DIR, INDEX_DIR, settings
from . import ingest
from .ingest import load_corpus, load_file
from .text import tokenize

COLLECTION = "uot_docs"


# ----------------------------------------------------------------------------
# models (loaded lazily, once per process)
# ----------------------------------------------------------------------------
def _device() -> str:
    if settings.device != "auto":
        return settings.device
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    dev = _device()
    model = SentenceTransformer(settings.embed_model, device=dev)
    if dev == "cuda":
        model.half()            # fp16: half the VRAM, same ranking quality
    model.max_seq_length = 512  # chunks are ~900 chars, well below this
    return model


def embed(texts: list[str], batch_size: int = 16) -> np.ndarray:
    return embedder().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=len(texts) > 64)


# ----------------------------------------------------------------------------
# BM25
# ----------------------------------------------------------------------------
class BM25:
    """Okapi BM25 (Robertson & Zaragoza, 2009) with k1=1.5, b=0.75."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(toks) for toks in docs_tokens]
        self.len = np.array([len(t) for t in docs_tokens], dtype=np.float32)
        self.avgdl = float(self.len.mean()) if len(self.len) else 0.0
        df = Counter(term for tf in self.tf for term in tf)
        n = len(docs_tokens)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # inverted index: term -> list of (doc index, term frequency)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, tf in enumerate(self.tf):
            for t, f in tf.items():
                self.postings.setdefault(t, []).append((i, f))

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf), dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.len / (self.avgdl or 1))
        for t in set(query_tokens):
            for i, f in self.postings.get(t, ()):
                s[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm[i])
        return s


# ----------------------------------------------------------------------------
# persistence
# ----------------------------------------------------------------------------
def _chroma(path: Path = INDEX_DIR):
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    return chromadb.PersistentClient(path=str(path / "chroma"),
                                     settings=ChromaSettings(anonymized_telemetry=False))


def _write_chunks(chunks: list[Chunk], path: Path):
    with open(path / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def _add_to_chroma(col, chunks: list[Chunk], batch: int = 128):
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        vecs = embed([c.embed_text() for c in part])
        col.add(ids=[c.id for c in part], embeddings=vecs.tolist(),
                documents=[c.text for c in part],
                metadatas=[{"doc_id": c.doc_id, "title": c.title, "page": c.page or 0} for c in part])


def build_index(docs_dir: Path = DOCS_DIR, index_dir: Path = INDEX_DIR,
                chunk_size: int | None = None, chunk_overlap: int | None = None) -> dict:
    """Full rebuild: load -> clean -> chunk -> embed -> store."""
    t0 = time.perf_counter()
    pages = load_corpus(docs_dir)
    chunks = chunk_pages(pages, chunk_size, chunk_overlap)
    if index_dir.exists():
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True)
    _write_chunks(chunks, index_dir)
    client = _chroma(index_dir)
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    _add_to_chroma(col, chunks)
    stats = {"documents": len({p.doc_id for p in pages}), "pages": len(pages),
             "chunks": len(chunks), "seconds": round(time.perf_counter() - t0, 1),
             "chunk_size": chunk_size or settings.chunk_size,
             "embed_model": Path(settings.embed_model).name}
    (index_dir / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


class Index:
    """In-memory view of a built index used by the retriever."""

    def __init__(self, index_dir: Path = INDEX_DIR):
        self.dir = index_dir
        self.reload()

    def reload(self):
        lines = (self.dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        self.chunks = [Chunk(**json.loads(l)) for l in lines if l.strip()]
        self.by_id = {c.id: i for i, c in enumerate(self.chunks)}
        self.bm25 = BM25([tokenize(c.embed_text()) for c in self.chunks])
        self.collection = _chroma(self.dir).get_collection(COLLECTION)

    def add_document(self, path: Path, docs_root: Path = DOCS_DIR) -> int:
        """Incrementally index one new file (used by the upload endpoint)."""
        if not ingest._VOCAB:
            ingest.build_vocab(docs_root)
        new = [c for c in chunk_pages(load_file(path, docs_root)) if c.id not in self.by_id]
        if not new:
            return 0
        _add_to_chroma(self.collection, new)
        with open(self.dir / "chunks.jsonl", "a", encoding="utf-8") as f:
            for c in new:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        self.reload()
        return len(new)
