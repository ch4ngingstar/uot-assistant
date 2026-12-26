"""FastAPI web server: chat API with streaming answers, document list,
document upload, and the static front-end.

Run:  uv run uvicorn app.server:app --port 8000
"""
import json
import re
import threading
from collections import Counter
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from uot_rag.config import DOCS_DIR, INDEX_DIR, UPLOAD_DIR, settings
from uot_rag.ingest import SUPPORTED
from uot_rag.llm import GeminiLLM, OllamaLLM
from uot_rag.rag import RAG, freshness
from uot_rag.retriever import MODES

WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(title="UOT RAG", version="1.0")
_rag: RAG | None = None
_lock = threading.Lock()     # one generation at a time on a single GPU


def rag() -> RAG:
    global _rag
    if _rag is None:
        _rag = RAG()
    return _rag


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    provider: str | None = None          # "ollama" | "gemini"
    mode: str | None = None              # retrieval mode
    top_k: int | None = Field(default=None, ge=1, le=10)


@app.on_event("startup")
def warm_up():
    # load the index and both encoders before the first question arrives
    r = rag()
    r.retriever.search("warm up", mode="hybrid_rerank")


@app.get("/api/status")
def status():
    stats = json.loads((INDEX_DIR / "stats.json").read_text()) if (INDEX_DIR / "stats.json").exists() else {}
    providers = {}
    for key, llm in (("ollama", OllamaLLM()), ("gemini", GeminiLLM())):
        ok, why = llm.available()
        providers[key] = {"name": llm.name, "available": ok, "reason": why}
    return {"index": stats, "chunks": len(rag().index.chunks), "providers": providers,
            "default_provider": settings.llm_provider.split(":")[0],
            "modes": MODES, "default_mode": settings.retrieval_mode, "top_k": settings.top_k}


@app.get("/api/documents")
def documents():
    chunks = rag().index.chunks
    counts = Counter(c.doc_id for c in chunks)
    docs = {}
    for c in chunks:
        docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.title, "type": c.meta.get("type"),
                                   "lang": c.meta.get("lang"), "url": c.meta.get("url"),
                                   "current": not freshness(c).startswith("ARCHIVED"),
                                   "chunks": counts[c.doc_id]})
    # current websites first; titles that are only numbers (file names) last
    return sorted(docs.values(), key=lambda d: (not d["current"], d["title"].strip().isdigit(), d["title"]))


@app.post("/api/ask")
def ask(req: AskRequest):
    if req.mode and req.mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    provider = req.provider or settings.llm_provider
    ok, why = rag().llm(provider).available()
    if not ok:
        raise HTTPException(503, why)

    def events():
        with _lock:
            try:
                for ev in rag().stream(req.question, provider=provider, mode=req.mode, top_k=req.top_k):
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except Exception as e:  # noqa: BLE001 - report to the UI instead of a broken stream
                yield f"data: {json.dumps({'type': 'error', 'message': str(e)[:300]})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(400, f"supported types: {', '.join(sorted(SUPPORTED))}")
    name = re.sub(r"[^\w.\- ]", "_", name)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / name
    data = await file.read()
    if len(data) > 30 * 1024 * 1024:
        raise HTTPException(413, "file larger than 30 MB")
    dest.write_bytes(data)
    with _lock:
        added = rag().index.add_document(dest)
    return {"file": name, "chunks_added": added}


@app.get("/files/{path:path}")
def files(path: str):
    """Serve an indexed source document (PDF opened at #page=N by the UI)."""
    target = (DOCS_DIR / path).resolve()
    if DOCS_DIR.resolve() not in target.parents or not target.is_file():
        raise HTTPException(404)
    return FileResponse(target)


app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
