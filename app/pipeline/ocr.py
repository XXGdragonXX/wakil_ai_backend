"""
Stage 2 — OCR. Digital PDF pages keep the text pdfplumber already extracted
(see preprocess.py, which also captures per-line provenance for those
pages). Pages/images flagged scanned in preprocess (bundle.scanned_pages)
are rasterized (PDFs) or opened directly (image uploads) and routed through
three tiers, each falling back to the next on low confidence or error:

  1. Amazon Textract -- English (best for English forms/tables). Confirmed
     empirically it cannot read Hindi/Devanagari at all (~41% garbled).
  2. Google Cloud Vision -- Hindi/Devanagari (reads it near-perfectly, ~96%).
     Reached when Textract's confidence is low, i.e. the page is Hindi.
  3. EasyOCR -- offline last resort if both cloud engines are unreachable
     (OCR_LANGS=en,hi). No network/credentials needed.

Known limitation: every scanned page hits Textract first even when it's
likely Hindi, so Hindi pages pay for a wasted Textract call before falling
through to Vision. No language hint exists at the API level yet to skip
that -- worth revisiting if Hindi-heavy volume becomes significant.

run_ocr also supports two scoping controls used by the detect/extract API
split (see detect.py / orchestrator.py):
  - cheap_only=True forces EasyOCR for every page, skipping the paid tiers
    entirely -- used for cheap page classification on a whole bundle.
  - only_pages restricts OCR to a specific set of (1-indexed) pages -- used
    to re-OCR just the FIR/charge_sheet pages with the full paid router
    after cheap classification has identified them.
"""
from __future__ import annotations

import pdfplumber
from PIL import Image

from .ocr_easyocr import run_easyocr
from .ocr_textract import run_textract
from .ocr_vision import run_vision
from .preprocess import LineBox, PageBundle

_OCR_RESOLUTION = 300
# Calibrated against real measurements: clean English ~96-99%, garbled
# Hindi (Textract attempting Devanagari) ~41%. Wide margin between them.
_FALLBACK_CONFIDENCE_THRESHOLD = 0.6


def _try_engine(name: str, fn, image: Image.Image):
    """Run an OCR engine, returning (lines, confidence) or None on error."""
    try:
        return fn(image)
    except Exception as e:
        print(f"[ocr router] {name} failed ({e})")
        return None


def _ocr_image(image: Image.Image, cheap_only: bool = False) -> list[LineBox]:
    if cheap_only:
        print("[ocr router] cheap_only requested -- using EasyOCR directly")
        return run_easyocr(image)

    # Tier 1: Textract (English).
    res = _try_engine("Textract", run_textract, image)
    if res and res[1] >= _FALLBACK_CONFIDENCE_THRESHOLD:
        print(f"[ocr router] using Textract (confidence {res[1]:.2f})")
        return res[0]
    if res:
        print(f"[ocr router] Textract confidence {res[1]:.2f} < "
              f"{_FALLBACK_CONFIDENCE_THRESHOLD} (likely Hindi) -- trying Vision")

    # Tier 2: Google Vision (Hindi/Devanagari).
    res = _try_engine("Vision", run_vision, image)
    if res and res[1] >= _FALLBACK_CONFIDENCE_THRESHOLD:
        print(f"[ocr router] using Vision (confidence {res[1]:.2f})")
        return res[0]
    if res:
        print(f"[ocr router] Vision confidence {res[1]:.2f} < "
              f"{_FALLBACK_CONFIDENCE_THRESHOLD} -- falling back to EasyOCR")

    # Tier 3: EasyOCR (offline last resort).
    print("[ocr router] using EasyOCR (offline fallback)")
    return run_easyocr(image)


def run_ocr(bundle: PageBundle, only_pages: set[int] | None = None,
            cheap_only: bool = False) -> PageBundle:
    """only_pages (1-indexed) restricts OCR to specific pages -- used to
    re-OCR just the FIR/charge_sheet pages with the full paid router after
    a cheap classification pass. cheap_only forces EasyOCR everywhere,
    skipping the paid tiers -- used for that cheap classification pass."""
    if not bundle.is_scanned:
        return bundle

    if bundle.file_type == "image":
        if only_pages is not None and 1 not in only_pages:
            return bundle
        lines = _ocr_image(Image.open(bundle.file_path), cheap_only=cheap_only)
        bundle.line_boxes[0] = lines
        bundle.pages[0] = "\n".join(lb.text for lb in lines)
        print(f"OCR'd image {bundle.file_path}: {len(bundle.pages[0])} chars")
        return bundle

    with pdfplumber.open(bundle.file_path) as pdf:
        for i, needs_ocr in enumerate(bundle.scanned_pages):
            if not needs_ocr:
                continue
            if only_pages is not None and (i + 1) not in only_pages:
                continue
            image = pdf.pages[i].to_image(resolution=_OCR_RESOLUTION).original
            lines = _ocr_image(image, cheap_only=cheap_only)
            bundle.line_boxes[i] = lines
            bundle.pages[i] = "\n".join(lb.text for lb in lines)
            print(f"OCR'd page {i + 1}: {len(bundle.pages[i])} chars")

    return bundle
