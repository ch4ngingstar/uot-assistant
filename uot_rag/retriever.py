"""Retrieval strategies compared in the evaluation:

  bm25           keyword search only
  dense          BGE-M3 semantic search only
  hybrid         both, merged with Reciprocal Rank Fusion (Cormack et al., 2009)
  hybrid_rerank  hybrid candidates re-scored by a cross-encoder (bge-reranker-v2-m3)
"""
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .chunking import Chunk
from .config import settings
from .index import Index, _device, embed
from .text import tokenize

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    chunk: Chunk
    score: float


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    dev = _device()
    model = CrossEncoder(settings.rerank_model, device=dev, max_length=512)
    if dev == "cuda":
        model.model.half()
    return model


class Retriever:
    def __init__(self, index: Index):
        self.index = index

    # -- individual retrievers ------------------------------------------------
    def bm25(self, query: str, n: int) -> list[tuple[int, float]]:
        s = self.index.bm25.scores(tokenize(query))
        top = np.argsort(-s)[:n]
        return [(int(i), float(s[i])) for i in top if s[i] > 0]

    def dense(self, query: str, n: int) -> list[tuple[int, float]]:
        n = min(n, len(self.index.chunks))
        if n <= 0:
            return []
        qv = embed([query])[0]
        res = self.index.collection.query(query_embeddings=[qv.tolist()], n_results=n)
        out = []
        for cid, dist in zip(res["ids"][0], res["distances"][0]):
            if cid in self.index.by_id:
                out.append((self.index.by_id[cid], 1.0 - float(dist)))  # cosine similarity
        return out

    @staticmethod
    def rrf(*rankings: list[tuple[int, float]], k: int) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, (i, _) in enumerate(ranking, start=1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank)
        return sorted(fused.items(), key=lambda x: -x[1])

    def rerank(self, query: str, cands: list[tuple[int, float]],
               alt_query: str | None = None, alt_lang: str | None = None) -> list[tuple[int, float]]:
        """Cross-encoder re-scoring. With a translated query, every passage is
        paired with the query version in ITS language (language-matched
        re-ranking): same cost, no cross-lingual score penalty."""
        if not cands:
            return []
        def q_for(i):
            if alt_query and self.index.chunks[i].meta.get("lang") == alt_lang:
                return alt_query
            return query
        pairs = [(q_for(i), self.index.chunks[i].embed_text()) for i, _ in cands]
        scores = reranker().predict(pairs, batch_size=16, show_progress_bar=False)
        return sorted(((i, float(s)) for (i, _), s in zip(cands, scores)), key=lambda x: -x[1])

    # -- public API -----------------------------------------------------------
    def search(self, query: str, mode: str | None = None, top_k: int | None = None,
               alt_query: str | None = None, alt_lang: str | None = None) -> tuple[list[Hit], dict]:
        """alt_query: optional translation of the query into the other language
        (cross-lingual query expansion); its BM25 and dense hits join the pool."""
        mode = mode or settings.retrieval_mode
        top_k = top_k or settings.top_k
        n = settings.candidates
        timings = {}
        t = time.perf_counter()
        if mode == "bm25":
            ranked = self.bm25(query, n)
        elif mode == "dense":
            ranked = self.dense(query, n)
        else:
            lists = [self.bm25(query, n), self.dense(query, n)]
            if alt_query:
                lists += [self.bm25(alt_query, n), self.dense(alt_query, n)]
            fused = self.rrf(*lists, k=settings.rrf_k)
            if mode == "hybrid":
                ranked = fused[:n]
            else:
                # The cross-encoder re-scores the UNION of both candidate lists.
                # Truncating the fused list first would drop dense hits for
                # cross-lingual questions, where BM25 contributes only noise.
                timings["retrieve_ms"] = (time.perf_counter() - t) * 1000
                t2 = time.perf_counter()
                ranked = self.rerank(query, fused[: 2 * n], alt_query, alt_lang)
                timings["rerank_ms"] = (time.perf_counter() - t2) * 1000
        timings.setdefault("retrieve_ms", (time.perf_counter() - t) * 1000)
        hits = [Hit(self.index.chunks[i], s) for i, s in ranked[:top_k]]
        return hits, timings
