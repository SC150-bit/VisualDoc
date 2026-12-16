# VisualDoc – multimodal datasheet search

Ask a question about a PDF full of diagrams, tables and charts. VisualDoc retrieves the right **pages**,
answers with page citations, **verifies** every citation was actually retrieved, and draws a **red markup box**
on the page where the answer lives.

```
PDF ─► page images (PyMuPDF) ─► Gemini reads each page ─► gemini-embedding-001 ─► Qdrant
question ─► embed ─► Qdrant top-k pages ─► Gemini answers from the page images
                                        ├─► citations [R2] checked against retrieved pages
                                        └─► bounding boxes (box_2d) drawn over the page
```

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export GEMINI_API_KEY=...                              # free key: aistudio.google.com
uvicorn app.main:app --reload
```
Open http://localhost:8000, click **Library**, upload a PDF (or drop PDFs in `docs/`; they are indexed on startup).

## Deploy on Render
1. Push this folder to a GitHub repo.
2. Render → **New → Blueprint** → pick the repo (it reads `render.yaml`).
3. Set `GEMINI_API_KEY` when prompted. `ADMIN_TOKEN` is generated for you; uploads/deletes need it, searching doesn't.
4. Deploy. Health check: `/api/health`.

**Free-tier note:** the disk is ephemeral, so uploads vanish on redeploy/restart. Two fixes:
- Commit PDFs into `docs/`; they are re-indexed at boot (costs a few Gemini calls per page after each cold start), or
- Run `python -m app.ingest docs/*.pdf` locally, then commit the `data/` folder (page images + Qdrant index).
  The server then starts instantly with nothing to re-index. Stop the server before committing.

## ColQwen2 mode (the original blueprint)
`BACKEND=colqwen` swaps in `vidore/colqwen2-v1.0` multi-vector retrieval with Qdrant `MAX_SIM`, and the page
overlay becomes a query-token × patch **similarity heatmap** instead of Gemini boxes. A 2B vision-language model
can't run on Render's free tier, so use it locally with a GPU (or Colab):
```bash
pip install -r requirements-colqwen.txt
BACKEND=colqwen python -m app.ingest docs/*.pdf
BACKEND=colqwen uvicorn app.main:app
```
Gemini is still used to write the cited answer. This mode is untested in the build environment, so expect to
tweak versions of `colpali-engine`/`transformers`.

## Configuration
| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | – | required |
| `GEMINI_MODEL` | `gemini-2.5-flash` | reads pages and writes answers (keep a flash model: thinking budget is set to 0 while indexing) |
| `ADMIN_TOKEN` | – | when set, protects upload/delete |
| `MAX_PAGES` | `40` | pages indexed per PDF |
| `DATA_DIR` | `data` | page images + Qdrant files |
| `BACKEND` | `gemini` | `gemini` or `colqwen` |

## Benchmark idea for your README
Compare 10 hard diagram/table questions across: (a) plain text-chunk RAG, (b) this Gemini-described pipeline,
(c) ColQwen2 MaxSim. Record top-1 page hit rate and index size.
