"""OCR for scanned or badly-encoded PDF pages (Tesseract 5, Arabic + English).

Pages are rendered at 300 dpi in greyscale and passed to the tesseract CLI,
which returns Arabic in correct logical (right-to-left) order. Results are
cached per (file hash, page) so rebuilding the index never re-OCRs a page."""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from .config import DATA_DIR, ROOT, ascii_path

TESSERACT = os.getenv("TESSERACT_CMD") or shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSDATA = Path(os.getenv("TESSDATA_DIR") or ascii_path(ROOT / "tools" / "tessdata", "tessdata"))
CACHE = DATA_DIR / "cache" / "ocr"


def available() -> bool:
    return Path(TESSERACT).exists() and (TESSDATA / "ara.traineddata").exists()


def file_hash(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:16]


def ocr_page(page, digest: str, dpi: int = 300) -> str:
    """page: a PyMuPDF page. digest: hash of the PDF file (cache key)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / f"{digest}_{page.number + 1}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))["text"]
    import pymupdf
    png = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY).tobytes("png")
    # --psm 4: a single column of text of variable sizes (best for forms / regulations)
    r = subprocess.run([TESSERACT, "stdin", "stdout", "-l", "ara+eng", "--psm", "4",
                        "--tessdata-dir", str(TESSDATA)], input=png, capture_output=True, timeout=300)
    text = r.stdout.decode("utf-8", errors="replace")
    cache.write_text(json.dumps({"text": text}, ensure_ascii=False), encoding="utf-8")
    return text
