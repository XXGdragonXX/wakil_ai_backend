"""
Document detection: the cheap first pass over a (potentially 500-page) case
file bundle. Classifies every page into an Artifact (type + page range)
using EasyOCR only -- no paid Textract/Vision calls at all, regardless of
document size. This is what makes /detect-documents safe to call on huge
bundles: cost stays flat and low no matter how many pages come in.

Deep extraction (Textract/Vision quality OCR + NER) is a separate, later
step scoped to just the FIR + charge_sheet artifacts this stage identifies
-- see orchestrator.extract_from_artifacts.
"""
from __future__ import annotations

from ..models import Artifact
from .layout import run_layout
from .ocr import run_ocr
from .preprocess import PageBundle, run_preprocess
from .segment import segment


def detect_documents(file_path: str) -> tuple[PageBundle, list[Artifact]]:
    print(f"[detect] preprocess ({file_path})")
    bundle = run_preprocess(file_path)
    print("[detect] cheap OCR pass (EasyOCR only, no paid calls)")
    bundle = run_ocr(bundle, cheap_only=True)
    bundle = run_layout(bundle)
    artifacts = segment(bundle)
    return bundle, artifacts
