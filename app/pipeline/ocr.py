"""
Stage 2 — OCR. Digital PDF pages keep the text pdfplumber already extracted
(see preprocess.py, which also captures per-line provenance for those
pages). Pages/images flagged scanned in preprocess (bundle.scanned_pages)
are rasterized (PDFs) or opened directly (image uploads) and routed to one
of two engines:

  - Amazon Textract (primary) -- English only. Confirmed empirically that
    Textract cannot read Hindi/Devanagari at all (garbled output, ~41%
    confidence vs 96-99%+ on English).
  - EasyOCR (fallback) -- used when Textract's confidence comes back low,
    which is what catches Hindi/Devanagari pages (OCR_LANGS=en,hi) as well
    as any Textract failure (network/throttling/credentials).

Known limitation: every scanned page hits Textract first even when it's
likely Hindi, so Hindi pages pay for a wasted Textract call before falling
back. No language hint exists at the API level yet to skip that -- worth
revisiting if Hindi-heavy volume becomes significant.
"""
from __future__ import annotations

import pdfplumber
from PIL import Image

from .ocr_easyocr import run_easyocr
from .ocr_textract import run_textract
from .preprocess import LineBox, PageBundle

_OCR_RESOLUTION = 300
# Calibrated against real measurements: clean English ~96-99%, garbled
# Hindi (Textract attempting Devanagari) ~41%. Wide margin between them.
_FALLBACK_CONFIDENCE_THRESHOLD = 0.6


def _ocr_image(image: Image.Image) -> list[LineBox]:
    try:
        lines, confidence = run_textract(image)
    except Exception as e:
        print(f"[ocr router] Textract call failed ({e}); falling back to EasyOCR")
        return run_easyocr(image)

    if confidence < _FALLBACK_CONFIDENCE_THRESHOLD:
        print(f"[ocr router] Textract confidence {confidence:.2f} below threshold "
              f"{_FALLBACK_CONFIDENCE_THRESHOLD} -- falling back to EasyOCR")
        return run_easyocr(image)

    print(f"[ocr router] using Textract result (confidence {confidence:.2f})")
    return lines


def run_ocr(bundle: PageBundle) -> PageBundle:
    if not bundle.is_scanned:
        return bundle

    if bundle.file_type == "image":
        lines = _ocr_image(Image.open(bundle.file_path))
        bundle.line_boxes[0] = lines
        bundle.pages[0] = "\n".join(lb.text for lb in lines)
        print(f"OCR'd image {bundle.file_path}: {len(bundle.pages[0])} chars")
        return bundle

    with pdfplumber.open(bundle.file_path) as pdf:
        for i, needs_ocr in enumerate(bundle.scanned_pages):
            if not needs_ocr:
                continue
            image = pdf.pages[i].to_image(resolution=_OCR_RESOLUTION).original
            lines = _ocr_image(image)
            bundle.line_boxes[i] = lines
            bundle.pages[i] = "\n".join(lb.text for lb in lines)
            print(f"OCR'd page {i + 1}: {len(bundle.pages[i])} chars")

    return bundle
