import os, threading, time, uuid
from collections import defaultdict, deque
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import core

ROOT = Path(__file__).resolve().parent.parent
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
app = FastAPI(title="VisualDoc")
_hits: dict[str, deque] = defaultdict(deque)


def admin(x_admin_token: str = Header(default="")):
    if ADMIN_TOKEN and x_admin_token != ADMIN_TOKEN:
        raise HTTPException(401, "Admin token required")


def rate_limit(request: Request, limit=20, window=60):
    ip = (request.headers.get("x-forwarded-for") or request.client.host or "?").split(",")[0].strip()
    q, now = _hits[ip], time.time()
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        raise HTTPException(429, "Too many searches. Wait a minute and try again.")
    q.append(now)


class Query(BaseModel):
    query: str
    k: int = 4


@app.get("/api/health")
def health():
    return {"ok": True, "backend": core.BACKEND, "gemini_key": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
            "protected": bool(ADMIN_TOKEN)}


@app.get("/api/docs")
def docs():
    return core.list_docs()


@app.post("/api/search", dependencies=[Depends(rate_limit)])
def search(q: Query):
    query = q.query.strip()
    if not query:
        raise HTTPException(400, "Type a question first.")
    try:
        hits = core.search(query, max(1, min(q.k, 6)))
        return {"hits": hits, **core.answer(query, hits)}
    except RuntimeError as e:
        raise HTTPException(500, str(e))
    except Exception as e:
        raise HTTPException(502, f"Search failed: {e}")


def _run(job_id: str, path: Path, name: str):
    job = core.JOBS[job_id]
    try:
        core.index_pdf(path, job, name)
    except Exception as e:
        job.update(status="error", error=str(e))


@app.post("/api/upload", dependencies=[Depends(admin)])
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Upload a PDF file.")
    data = await file.read()
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(413, "PDF is larger than 25 MB.")
    up = core.DATA / "uploads"
    up.mkdir(parents=True, exist_ok=True)
    path = up / f"{uuid.uuid4().hex}.pdf"
    path.write_bytes(data)
    job_id = uuid.uuid4().hex[:10]
    core.JOBS[job_id] = {"status": "queued", "done": 0, "total": 0}
    threading.Thread(target=_run, args=(job_id, path, Path(file.filename).stem), daemon=True).start()
    return {"job": job_id}


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in core.JOBS:
        raise HTTPException(404, "Unknown job")
    return core.JOBS[job_id]


@app.delete("/api/docs/{doc}", dependencies=[Depends(admin)])
def delete(doc: str):
    core.remove_doc(core.slug(doc))
    return {"ok": True}


def _bootstrap():
    """Index any PDFs committed to ./docs that aren't indexed yet (handy on Render's ephemeral disk)."""
    try:
        have = {d["doc"] for d in core.list_docs()}
        for pdf in sorted((ROOT / "docs").glob("*.pdf")):
            if core.slug(pdf.stem) not in have:
                core.index_pdf(pdf, {}, pdf.stem)
    except Exception as e:
        print("bootstrap skipped:", e)


@app.on_event("startup")
def startup():
    core.qd()
    threading.Thread(target=_bootstrap, daemon=True).start()


app.mount("/pages", StaticFiles(directory=core.PAGES), name="pages")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")
