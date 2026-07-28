"""
Document detection: the cheap first pass over a (potentially 500-page) case
file bundle. Classifies every page into an Artifact (type + page range) via
GPT vision reading only each page's header crop (see ocr_gpt.py) -- no
Textract/Vision calls, and per-page cost is small and roughly constant
regardless of document size (unlike Textract/Vision's full deep-extraction
pricing tier). Previously EasyOCR-only with zero cost; switched to GPT for
latency (network-bound + concurrent, vs. local CPU-bound inference) at the
cost of a small per-page API charge -- see the OCR_LANGS/OPENAI_API_KEY
config and app/pipeline/ocr_gpt.py for the tradeoff.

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
    print("[detect] cheap classification pass (GPT vision, header crop only)")
    bundle = run_ocr(bundle, cheap_only=True)
    bundle = run_layout(bundle)
    artifacts = segment(bundle)
    return bundle, artifacts
