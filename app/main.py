"""FastAPI extraction service.

    uvicorn app.main:app --reload

    # 1. detect what documents are in the bundle (cheap, EasyOCR only)
    curl -F "file=@case_bundle.pdf" http://localhost:8000/detect-documents

    # 2. deep-extract just the FIR + charge sheet (paid OCR, scoped)
    curl -X POST http://localhost:8000/extract \
         -H "Content-Type: application/json" -d '{"document_id": "..."}'

    # 3. ingredient-satisfaction analysis over the resulting Case JSON
    curl -X POST http://localhost:8000/analyze \
         -H "Content-Type: application/json" -d @case.json

    # 4. draft a bail application from the Case JSON (stub for now)
    curl -X POST http://localhost:8000/generate-bail-application \
         -H "Content-Type: application/json" -d '{"case": ...}'

    # combined: detect + extract + analyze in one call
    curl -F "file=@case_bundle.pdf" http://localhost:8000/process-case
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from .models import (
    AnalysisResult, Artifact, BailApplicationResult, CaseJSON, CaseProcessingResult,
)
from .pipeline import store
from .pipeline.analysis import run_case_analysis
from .pipeline.bail import generate_bail_application
from .pipeline.detect import detect_documents
from .pipeline.orchestrator import extract_from_artifacts
from .pipeline.preprocess import SUPPORTED_EXTENSIONS

app = FastAPI(title="Charge Sheet Extraction Service", version="0.1.0")


class DetectDocumentsResponse(BaseModel):
    document_id: str
    documents: list[Artifact]


class ExtractRequest(BaseModel):
    document_id: str


class BailApplicationRequest(BaseModel):
    case: CaseJSON
    accused_id: str | None = None  # None -> draft for the first accused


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
    return run_case_analysis(case)


@app.post("/generate-bail-application", response_model=BailApplicationResult)
def generate_bail_application_endpoint(req: BailApplicationRequest) -> BailApplicationResult:
    return generate_bail_application(req.case, req.accused_id)


@app.post("/process-case", response_model=CaseProcessingResult)
async def process_case_endpoint(file: UploadFile = File(...)) -> CaseProcessingResult:
    """Combined detect -> extract -> analyze in one call, for callers (e.g.
    a UI) that don't need the three-phase scoping /detect-documents exists
    for on huge bundles. Plain sequential composition of the same three
    pipeline functions the separate endpoints call -- no orchestration
    framework needed for a linear, branch-free flow."""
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
        detect_start = time.perf_counter()
        bundle, artifacts = detect_documents(tmp_path)
        document_id = store.save_document(bundle, artifacts, tmp_path)
        detect_seconds = time.perf_counter() - detect_start

        extract_start = time.perf_counter()
        try:
            case = extract_from_artifacts(bundle, artifacts)
        except NotImplementedError as e:
            raise HTTPException(422, str(e))
        extract_seconds = time.perf_counter() - extract_start

        analyze_start = time.perf_counter()
        analysis = run_case_analysis(case)
        analyze_seconds = time.perf_counter() - analyze_start

        pages_deep_extracted = sum(
            a.page_end - a.page_start + 1 for a in artifacts if a.extracted
        )

        return CaseProcessingResult(
            document_id=document_id,
            case=case,
            analysis=analysis,
            pages_total=len(bundle.pages),
            pages_deep_extracted=pages_deep_extracted,
            processing_seconds={
                "detect": round(detect_seconds, 2),
                "extract": round(extract_seconds, 2),
                "analyze": round(analyze_seconds, 2),
            },
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)
