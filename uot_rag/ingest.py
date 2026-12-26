"""Document loaders: turn PDF / DOCX / Markdown / text files into page-level
records that keep their source metadata (file, title, page, url, language)."""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from collections import Counter

import pymupdf as fitz

from . import ocr
from .text import (AR_WORD, ARABIC_CHAR, ar_bigrams, clean_text, detect_language,
                   is_visually_ordered, normalize_for_search, repair_lam_alef,
                   reverse_visual_lines, text_quality)

SUPPORTED = {".pdf", ".docx", ".md", ".txt"}


@dataclass
class Page:
    doc_id: str
    title: str
    text: str
    page: int | None = None       # 1-based page number for PDFs
    meta: dict = field(default_factory=dict)


def _doc_id(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _read_front_matter(raw: str) -> tuple[dict, str]:
    """Markdown files produced by prepare_corpus.py start with a JSON header
    between '---' lines holding title / url / source."""
    if raw.startswith("---\n"):
        end = raw.find("\n---\n", 4)
        if end != -1:
            try:
                return json.loads(raw[4:end]), raw[end + 5:]
            except json.JSONDecodeError:
                pass
    return {}, raw


_VOCAB: Counter = Counter()   # Arabic word frequencies from cleanly-extracted text
_BIGRAMS: Counter = Counter()  # Arabic word pairs in logical order (from web pages)
_NVOCAB: Counter = Counter()   # normalised word frequencies from web pages (validity check)


def _learn_vocab(text: str):
    _VOCAB.update(AR_WORD.findall(text))


def oov_rate(text: str) -> float:
    """Share of Arabic words never seen in the clean vocabulary (lower = cleaner)."""
    words = AR_WORD.findall(normalize_for_search(text))
    return sum(1 for w in words if not _NVOCAB[w]) / len(words) if words else 0.0


def _repair(text: str, visual: bool) -> tuple[str, str]:
    method = "text"
    if visual:
        text, method = reverse_visual_lines(text), "text+reorder"
    fixed = repair_lam_alef(text, _VOCAB)
    if fixed != text:
        text, method = fixed, method + "+lig_repair"
    return text, method


def _ocr_is_better(pdf, raw: list[str], visual: bool, digest: str) -> tuple[bool, float, float]:
    """OCR the two most Arabic pages and compare word validity with the text layer."""
    by_arabic = sorted(range(len(raw)), key=lambda i: -len(ARABIC_CHAR.findall(raw[i])))[:2]
    text = "\n".join(_repair(raw[i], visual)[0] for i in by_arabic)
    ocr_text = "\n".join(clean_text(ocr.ocr_page(pdf[i], digest)) for i in by_arabic)
    a, b = oov_rate(text), oov_rate(ocr_text)
    return b < a - 0.05, a, b


def load_pdf(path: Path, doc_id: str) -> list[Page]:
    """Extract text page by page, choosing a strategy per document:

    * normal text layer                       -> used as is
    * words stored in visual (reversed) order -> word order restored per line
    * dropped / reversed lam-alef ligatures   -> repaired with the vocabulary
    * scanned page / broken font encoding     -> OCR (Tesseract, ara+eng)
    * Arabic text layer that loses letters    -> OCR, when a 2-page trial shows
                                                 OCR yields clearly more valid words

    Note: get_text() is called WITHOUT sort=True - sorting spans by x position
    reverses right-to-left Arabic lines."""
    pages = []
    with fitz.open(path) as pdf:
        title = (pdf.metadata or {}).get("title") or path.stem
        raw = [clean_text(pg.get_text("text")) for pg in pdf]
        q = text_quality("\n".join(raw))
        visual = bool(_BIGRAMS) and is_visually_ordered("\n".join(raw), _BIGRAMS)
        use_ocr = q["rare_per_k"] > 2 and q["arabic_chars"] > 200   # broken font table
        digest = ocr.file_hash(path) if ocr.available() else None
        if digest and not use_ocr and q["arabic_chars"] > 1500 and _NVOCAB:
            use_ocr, a, b = _ocr_is_better(pdf, raw, visual, digest)
            if use_ocr:
                print(f"[ingest] OCR chosen for {path.name}: unknown words {a:.0%} -> {b:.0%}", flush=True)
        elif use_ocr:
            print(f"[ingest] OCR, broken text layer: {path.name} ({pdf.page_count} pages)", flush=True)
        for i, (pg, text) in enumerate(zip(pdf, raw), start=1):
            scanned = len(text) < 40 and pg.get_images()
            if (use_ocr or scanned) and digest:
                text, method = clean_text(ocr.ocr_page(pg, digest)), "ocr"
            else:
                text, method = _repair(text, visual)
            if text:
                pages.append(Page(doc_id, title, text, page=i, meta={"type": "pdf", "extraction": method}))
    return pages


def load_docx(path: Path, doc_id: str) -> list[Page]:
    import docx  # python-docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(dict.fromkeys(cells)))  # drop merged-cell repeats
    title = d.core_properties.title or path.stem
    return [Page(doc_id, title, clean_text("\n".join(parts)), meta={"type": "docx"})]


def load_text(path: Path, doc_id: str) -> list[Page]:
    meta, body = _read_front_matter(path.read_text(encoding="utf-8"))
    title = meta.pop("title", None) or path.stem
    meta.setdefault("type", "web" if meta.get("url") else "text")
    return [Page(doc_id, title, clean_text(body), meta=meta)]


def load_file(path: Path, root: Path) -> list[Page]:
    doc_id = _doc_id(path, root)
    ext = path.suffix.lower()
    if ext == ".pdf":
        pages = load_pdf(path, doc_id)
    elif ext == ".docx":
        pages = load_docx(path, doc_id)
    else:
        pages = load_text(path, doc_id)
    for p in pages:
        p.meta["lang"] = detect_language(p.text)
    return pages


def load_manifest(root: Path) -> dict:
    """manifest.json maps a document id to its title and original URL
    (written by fetch_docs.py for downloaded PDFs)."""
    f = root / "manifest.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def build_vocab(root: Path):
    """Learn Arabic spelling frequencies from sources whose text is reliable:
    web pages, Word files, and PDFs without extraction faults."""
    _VOCAB.clear()
    _BIGRAMS.clear()
    _NVOCAB.clear()
    for path in root.rglob("*"):
        ext = path.suffix.lower()
        try:
            if ext in (".md", ".txt"):
                text = path.read_text(encoding="utf-8")
                _learn_vocab(text)
                _BIGRAMS.update(ar_bigrams(text))
                _NVOCAB.update(AR_WORD.findall(normalize_for_search(text)))
            elif ext == ".docx":
                _learn_vocab(" ".join(p.text for p in load_docx(path, "")))
            elif ext == ".pdf":
                with fitz.open(path) as pdf:
                    t = clean_text("\n".join(pg.get_text() for pg in pdf))
                q = text_quality(t)
                if q["lig_per_k"] < 0.5 and q["rare_per_k"] < 0.5:
                    _learn_vocab(t)
        except Exception:  # noqa: BLE001
            continue


def load_corpus(root: Path) -> list[Page]:
    pages: list[Page] = []
    manifest = load_manifest(root)
    build_vocab(root)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            try:
                file_pages = load_file(path, root)
            except Exception as e:  # noqa: BLE001 - one bad file must not stop indexing
                print(f"[ingest] skipped {path.name}: {e}")
                continue
            info = manifest.get(_doc_id(path, root), {})
            for p in file_pages:
                if info.get("title"):
                    p.title = info["title"]
                p.meta.update({k: v for k, v in info.items() if k != "title"})
            pages.extend(file_pages)
    return [p for p in pages if re.search(r"\w", p.text)]
