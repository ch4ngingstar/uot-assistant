"""Recursive character chunking with overlap.

Text is split on the largest natural boundary that keeps pieces under
chunk_size (paragraph -> line -> sentence -> word), then neighbouring pieces
are packed together. Each chunk carries a short header with the document title
so that a chunk taken out of context still says what it is about."""
import hashlib
import re
from dataclasses import dataclass, asdict

from .config import settings
from .ingest import Page

SEPARATORS = [r"\n\n", r"\n", r"(?<=[.!?؟。])\s+", r"(?<=[،,;؛])\s+", r"\s+"]


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    page: int | None
    text: str          # chunk body shown to the user and the LLM
    meta: dict

    def embed_text(self) -> str:
        """What the retrievers index: title header + body."""
        return f"{self.title}\n{self.text}"

    def to_dict(self):
        return asdict(self)


def _split(text: str, size: int, level: int = 0) -> list[str]:
    if len(text) <= size or level >= len(SEPARATORS):
        return [text] if len(text) <= size else [text[i:i + size] for i in range(0, len(text), size)]
    pieces = [p for p in re.split(SEPARATORS[level], text) if p.strip()]
    out = []
    for p in pieces:
        out.extend(_split(p, size, level + 1) if len(p) > size else [p])
    return out


def _pack(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks, cur = [], ""
    for p in pieces:
        p = p.strip()
        if cur and len(cur) + 1 + len(p) > size:
            chunks.append(cur)
            # carry the tail of the previous chunk forward (cut at a word boundary)
            tail = cur[-overlap:]
            cut = tail.find(" ")
            cur = (tail[cut + 1:] if cut != -1 else tail) + "\n" + p
            if len(cur) > size:
                cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def chunk_pages(pages: list[Page], size: int | None = None, overlap: int | None = None) -> list[Chunk]:
    size = size or settings.chunk_size
    overlap = settings.chunk_overlap if overlap is None else overlap
    seen, chunks = set(), []
    for pg in pages:
        for body in _pack(_split(pg.text, size), size, overlap):
            if len(body) < settings.min_chunk_chars:
                continue
            digest = hashlib.sha1(body.encode("utf-8")).hexdigest()
            if digest in seen:          # identical text reachable from two pages
                continue
            seen.add(digest)
            cid = f"{pg.doc_id}#p{pg.page or 0}-{digest[:10]}"
            chunks.append(Chunk(cid, pg.doc_id, pg.title, pg.page, body, dict(pg.meta)))
    return chunks
