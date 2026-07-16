"""FastAPI extraction service.

    uvicorn app.main:app --reload

    # 1. detect what documents are in the bundle (cheap, EasyOCR only)
    curl -F "file=@case_bundle.pdf" http://localhost:8000/detect-documents

    # 2. deep-extract just the FIR + charge sheet (paid OCR, scoped)
    curl -X POST http://localhost:8000/extract \
         -H "Content-Type: application/json" -d '{"document_id": "..."}'

    # 3. run analysis over the resulting Case JSON (stub for now)
    curl -X POST http://localhost:8000/analyze \
         -H "Content-Type: application/json" -d @case.json
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from .models import AnalysisResult, Artifact, CaseJSON
from .pipeline import store
from .pipeline.detect import detect_documents
from .pipeline.orchestrator import extract_from_artifacts
from .pipeline.preprocess import SUPPORTED_EXTENSIONS

app = FastAPI(title="Charge Sheet Extraction Service", version="0.1.0")


class DetectDocumentsResponse(BaseModel):
    document_id: str
    documents: list[Artifact]


class ExtractRequest(BaseModel):
    document_id: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect-documents", response_model=DetectDocumentsResponse)
async def detect_documents_endpoint(file: UploadFile = File(...)) -> DetectDocumentsResponse:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            400, f"Unsupported file type {ext!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}"
        )
    store.purge_expired()
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        bundle, artifacts = detect_documents(tmp_path)
        document_id = store.save_document(bundle, artifacts, tmp_path)
        return DetectDocumentsResponse(document_id=document_id, documents=artifacts)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@app.post("/extract", response_model=CaseJSON)
def extract_endpoint(req: ExtractRequest) -> CaseJSON:
    try:
        bundle, artifacts = store.load_document(req.document_id)
    except store.DocumentNotFound as e:
        raise HTTPException(404, str(e))
    try:
        return extract_from_artifacts(bundle, artifacts)
    except NotImplementedError as e:
        raise HTTPException(422, str(e))


@app.post("/analyze", response_model=AnalysisResult)
def analyze_endpoint(case: CaseJSON) -> AnalysisResult:
    return AnalysisResult(case_id=case.case_id)
