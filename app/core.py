"""VisualDoc core: PDF -> page images -> Qdrant index -> search -> grounded, verified answer."""
import json, os, random, re, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from qdrant_client import QdrantClient, models

# ---------- load .env (no extra package needed) ----------
_env = Path(__file__).resolve().parent.parent / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8-sig").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            _k, _v = _k.strip(), _v.split(" #")[0].strip().strip("\"'")
            if _k and not os.environ.get(_k):
                os.environ[_k] = _v

DATA = Path(os.getenv("DATA_DIR", "data"))
PAGES = DATA / "pages"
PAGES.mkdir(parents=True, exist_ok=True)
BACKEND = os.getenv("BACKEND", "gemini")  # gemini = Render-friendly, colqwen = GPU
GEN_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
DIM = 768
MAX_PAGES = int(os.getenv("MAX_PAGES", "40"))
COL = f"pages_{BACKEND}"
JOBS: dict[str, dict] = {}

_qd, _qd_lock, _gem = None, threading.Lock(), None


def qd() -> QdrantClient:
    global _qd
    with _qd_lock:
        if _qd is None:
            _qd = QdrantClient(path=str(DATA / "qdrant"))
            if not _qd.collection_exists(COL):
                if BACKEND == "colqwen":
                    cfg = models.VectorParams(
                        size=128, distance=models.Distance.COSINE,
                        multivector_config=models.MultiVectorConfig(
                            comparator=models.MultiVectorComparator.MAX_SIM))
                else:
                    cfg = models.VectorParams(size=DIM, distance=models.Distance.COSINE)
                _qd.create_collection(COL, vectors_config=cfg)
        return _qd


def gem():
    global _gem
    if _gem is None:
        from google import genai
        key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set on the server.")
        _gem = genai.Client(api_key=key)
    return _gem


def retry(fn, tries=5):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i + random.random())


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()[:60] or "doc"


def pid(doc: str, page: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc}#{page}"))


# ---------- PDF -> page images ----------
def render_pdf(pdf_path: Path, doc: str):
    out = []
    folder = PAGES / doc
    folder.mkdir(parents=True, exist_ok=True)
    with fitz.open(pdf_path) as pdf:
        for i, page in enumerate(pdf):
            if i >= MAX_PAGES:
                break
            r = page.rect
            zoom = min(2.0, 2000 / max(r.width, r.height))
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            data = pix.tobytes("jpeg", jpg_quality=85)
            (folder / f"p{i + 1}.jpg").write_bytes(data)
            out.append({"page": i + 1, "bytes": data})
    return out


# ---------- Gemini helpers ----------
ANALYZE_PROMPT = """You are indexing one page of a technical or business document for search.
Return JSON: {"title": short page title, "summary": 2-3 sentences on what the page shows,
"labels": every part number, pin name, reference designator, axis label, table header, figure caption
and key number visible on the page (max 60 short strings), "text": the main readable text, condensed}.
Describe diagrams, schematics and charts in words (what connects to what, what trends)."""


def analyze_page(img: bytes) -> dict:
    from google.genai import types
    def call():
        r = gem().models.generate_content(
            model=GEN_MODEL,
            contents=[types.Part.from_bytes(data=img, mime_type="image/jpeg"), ANALYZE_PROMPT],
            config=types.GenerateContentConfig(
                response_mime_type="application/json", temperature=0,
                thinking_config=types.ThinkingConfig(thinking_budget=0)))
        return json.loads(r.text)
    try:
        a = retry(call)
        return a if isinstance(a, dict) else {}
    except json.JSONDecodeError:
        return {}


def page_text(a: dict) -> str:
    labels = a.get("labels") or []
    return f"{a.get('title', '')}\n{a.get('summary', '')}\nLabels: {', '.join(map(str, labels))}\n{a.get('text', '')}"[:6000]


def embed(texts: list[str], task: str) -> list[list[float]]:
    from google.genai import types
    out = []
    for i in range(0, len(texts), 50):
        chunk = texts[i:i + 50]
        r = retry(lambda: gem().models.embed_content(
            model=EMBED_MODEL, contents=chunk,
            config=types.EmbedContentConfig(task_type=task, output_dimensionality=DIM)))
        for e in r.embeddings:
            v = np.array(e.values, dtype=np.float32)
            out.append((v / (np.linalg.norm(v) + 1e-9)).tolist())
    return out


# ---------- indexing ----------
def remove_points_only(doc: str):
    qd().delete(COL, models.FilterSelector(filter=models.Filter(must=[
        models.FieldCondition(key="doc", match=models.MatchValue(value=doc))])))


def remove_doc(doc: str):
    import shutil
    remove_points_only(doc)
    shutil.rmtree(PAGES / doc, ignore_errors=True)


def index_pdf(pdf_path, job: dict | None = None, name: str | None = None) -> str:
    pdf_path = Path(pdf_path)
    job = job if job is not None else {}
    name = name or pdf_path.stem
    doc = slug(name)
    job.update(status="rendering pages", done=0, total=0, doc=doc)
    pages = render_pdf(pdf_path, doc)
    job["total"] = len(pages)
    qd()
    base = lambda p: {"doc": doc, "name": name, "page": p["page"], "image": f"/pages/{doc}/p{p['page']}.jpg"}
    points = []

    if BACKEND == "colqwen":
        from . import colqwen
        job["status"] = "encoding with ColQwen2"
        for p in pages:
            (vecs, grid), = colqwen.encode_images([colqwen.to_pil(p["bytes"])])
            points.append(models.PointStruct(
                id=pid(doc, p["page"]), vector=vecs.tolist(),
                payload={**base(p), "grid": list(grid), "title": f"Page {p['page']}", "summary": ""}))
            job["done"] += 1
    else:
        job["status"] = "reading pages with Gemini"
        def work(p):
            a = analyze_page(p["bytes"]); job["done"] += 1; return a
        with ThreadPoolExecutor(4) as ex:
            analyses = list(ex.map(work, pages))
        job["status"] = "embedding"
        vecs = embed([page_text(a) for a in analyses], "RETRIEVAL_DOCUMENT")
        for p, a, v in zip(pages, analyses, vecs):
            points.append(models.PointStruct(id=pid(doc, p["page"]), vector=v, payload={
                **base(p), "title": a.get("title") or f"Page {p['page']}",
                "summary": a.get("summary", "")}))

    remove_points_only(doc)
    qd().upsert(COL, points)
    job["status"] = "done"
    return doc


def list_docs() -> list[dict]:
    docs, off = {}, None
    while True:
        pts, off = qd().scroll(COL, limit=256, offset=off, with_payload=["doc", "name", "page"], with_vectors=False)
        for p in pts:
            d = docs.setdefault(p.payload["doc"], {"doc": p.payload["doc"], "name": p.payload.get("name"), "pages": 0})
            d["pages"] += 1
        if off is None:
            break
    return sorted(docs.values(), key=lambda d: d["name"] or "")


# ---------- search ----------
def search(query: str, k: int = 4) -> list[dict]:
    colqwen = None
    if BACKEND == "colqwen":
        from . import colqwen
        qv = colqwen.encode_query(query)
        res = qd().query_points(COL, query=qv.tolist(), limit=k, with_payload=True, with_vectors=True).points
    else:
        qv = embed([query], "RETRIEVAL_QUERY")[0]
        res = qd().query_points(COL, query=qv, limit=k, with_payload=True).points
    hits = []
    for i, r in enumerate(res):
        pl = r.payload
        h = {"rank": i + 1, "doc": pl["doc"], "name": pl["name"], "page": pl["page"], "score": round(float(r.score), 4),
             "image": pl["image"], "title": pl.get("title", ""), "summary": pl.get("summary", ""), "boxes": [], "heat": []}
        if colqwen and r.vector is not None:
            h["heat"] = colqwen.heat_boxes(qv, np.array(r.vector, dtype=np.float32), pl["grid"])
        hits.append(h)
    return hits


ANSWER_PROMPT = """You answer questions about document pages. Use ONLY the page images provided.
Each page is labelled R1, R2, ... Rules:
- Cite every claim with its page tag in its own brackets, like [R2]. Never merge tags such as [R1, R2].
- If the pages do not contain the answer, say so plainly and return no evidence.
- Be concise: 1-4 sentences, plus a short list only if the answer is a list.
Return JSON: {"answer": string, "evidence": [{"ref": int, "label": short text, "box_2d": [ymin, xmin, ymax, xmax]}]}
where box_2d is a tight box around the exact region that supports the answer (a pin, a table cell, a callout,
a chart bar) on page R<ref>, normalised to 0-1000."""


def answer(query: str, hits: list[dict]) -> dict:
    from google.genai import types
    if not hits:
        return {"answer": "No pages are indexed yet. Open the library and upload a PDF.", "verified": False, "cited": []}
    contents = [ANSWER_PROMPT, f"Question: {query}"]
    for h in hits:
        contents += [f"R{h['rank']} - {h['name']}, page {h['page']}:",
                     types.Part.from_bytes(data=(PAGES / h["doc"] / f"p{h['page']}.jpg").read_bytes(), mime_type="image/jpeg")]
    def call():
        r = gem().models.generate_content(model=GEN_MODEL, contents=contents, config=types.GenerateContentConfig(
            response_mime_type="application/json", temperature=0.1,
            thinking_config=types.ThinkingConfig(thinking_budget=512)))
        return r.text
    raw = retry(call, tries=3)
    try:
        data = json.loads(raw)
        text, evidence = str(data.get("answer", "")), data.get("evidence") or []
    except json.JSONDecodeError:
        text, evidence = raw, []

    valid = {h["rank"] for h in hits}
    cited = {int(n) for n in re.findall(r"\[R(\d+)\]", text)}
    verified = bool(cited) and cited <= valid
    text = re.sub(r"\[R(\d+)\]", lambda m: m.group(0) if int(m.group(1)) in valid else "", text)
    for e in evidence:
        try:
            ref, box = int(e["ref"]), [max(0, min(1000, float(x))) for x in e["box_2d"]]
            if ref in valid and len(box) == 4 and box[2] > box[0] and box[3] > box[1]:
                hits[ref - 1]["boxes"].append({"label": str(e.get("label", ""))[:60], "box": box})
        except (KeyError, TypeError, ValueError):
            continue
    return {"answer": text, "verified": verified, "cited": sorted(cited & valid)}