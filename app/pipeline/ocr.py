"""
Stage 2 — OCR. Digital PDF pages keep the text pdfplumber already extracted.
Pages/images flagged scanned in preprocess (bundle.scanned_pages) are
rasterized (PDFs) or opened directly (image uploads) and run through
EasyOCR — pure PyTorch, no external OS binary. Model weights are downloaded
once (on first use) and cached under ~/.EasyOCR. Default language is English
(OCR_LANGS=en); add Devanagari with OCR_LANGS=en,hi.
"""
from __future__ import annotations

import os

import easyocr
import numpy as np
import pdfplumber
from PIL import Image

from .preprocess import PageBundle

_OCR_RESOLUTION = 300
_OCR_LANGS = os.environ.get("OCR_LANGS", "en").split(",")

_reader: easyocr.Reader | None = None


def _get_reader() -> easyocr.Reader:
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(_OCR_LANGS, gpu=False, verbose=False)
    return _reader


def _ocr_image(image: Image.Image) -> str:
    lines = _get_reader().readtext(np.array(image), detail=0, paragraph=True)
    return "\n".join(lines)


def run_ocr(bundle: PageBundle) -> PageBundle:
    if not bundle.is_scanned:
        return bundle

    if bundle.file_type == "image":
        text = _ocr_image(Image.open(bundle.file_path))
        print(f"OCR'd image {bundle.file_path}: {len(text)} chars")
        bundle.pages[0] = text
        return bundle

    with pdfplumber.open(bundle.file_path) as pdf:
        for i, needs_ocr in enumerate(bundle.scanned_pages):
            if not needs_ocr:
                continue
            image = pdf.pages[i].to_image(resolution=_OCR_RESOLUTION).original
            text = _ocr_image(image)
            print(f"OCR'd page {i + 1}: {len(text)} chars")
            bundle.pages[i] = text

    return bundle
