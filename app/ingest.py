"""Index PDFs from the command line:  python -m app.ingest docs/*.pdf"""
import sys
from pathlib import Path
from . import core

for f in sys.argv[1:]:
    job = {}
    print("indexing", f)
    print("  ->", core.index_pdf(Path(f), job), f"({job.get('total')} pages)")
