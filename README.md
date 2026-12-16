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
Live Service: https://visualdoc.onrender.com/
