"""FastAPI extraction service.

    uvicorn app.main:app --reload
    curl -F "file=@dummy_charge_sheet.pdf" http://localhost:8000/extract
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile

from .models import CaseJSON
from .pipeline.orchestrator import extract
from .pipeline.preprocess import SUPPORTED_EXTENSIONS

app = FastAPI(title="Charge Sheet Extraction Service", version="0.1.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract", response_model=CaseJSON)
async def extract_endpoint(file: UploadFile = File(...)) -> CaseJSON:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            400, f"Unsupported file type {ext!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}"
        )
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        return extract(tmp_path)
    except NotImplementedError as e:
        raise HTTPException(422, str(e))
    finally:
        Path(tmp_path).unlink(missing_ok=True)
