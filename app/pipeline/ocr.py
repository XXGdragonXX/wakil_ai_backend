"""
Stage 2 — OCR. Digital PDF pages keep the text pdfplumber already extracted
(see preprocess.py, which also captures per-line provenance for those
pages). Pages/images flagged scanned in preprocess (bundle.scanned_pages)
are rasterized (PDFs) or opened directly (image uploads), deskewed, and run
through EasyOCR -- pure PyTorch, no external OS binary. Model weights are
downloaded once (on first use) and cached under ~/.EasyOCR.

EasyOCR detects text in roughly top-to-bottom raster order, which does NOT
respect a multi-column key-value table's logical row structure (confirmed:
label/value pairs from different table rows interleave in the raw output).
cluster_into_rows reconstructs correct reading order from each detection's
bounding box before building the page text NER consumes, and the same
per-row boxes become PageBundle.line_boxes for provenance.

Default language is English (OCR_LANGS=en); add Devanagari with OCR_LANGS=en,hi.
"""
from __future__ import annotations

import os
from collections import namedtuple

import cv2
import easyocr
import numpy as np
import pdfplumber
from PIL import Image

from .preprocess import LineBox, PageBundle

_OCR_RESOLUTION = 300
_OCR_LANGS = os.environ.get("OCR_LANGS", "en").split(",")
# Two detections belong to the same row if their vertical overlap exceeds
# this fraction of the shorter detection's height.
_ROW_OVERLAP_RATIO = 0.5

_reader: easyocr.Reader | None = None

Detection = namedtuple("Detection", "x0 y0 x1 y1 text confidence")


def _get_reader() -> easyocr.Reader:
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(_OCR_LANGS, gpu=False, verbose=False)
    return _reader


def _deskew(image: Image.Image) -> Image.Image:
    """Detect and correct page skew via minAreaRect over thresholded text pixels."""
    gray = np.array(image.convert("L"))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(binary > 0))
    if coords.shape[0] < 20:
        print(f"[deskew] skipped: only {coords.shape[0]} text pixels found (image too sparse)")
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.1 or abs(angle) > 45:
        print(f"[deskew] skipped: detected angle {angle:.2f} deg (negligible or out of range)")
        return image  # negligible skew, or a degenerate detection -- don't risk it
    print(f"[deskew] correcting {angle:.2f} deg skew (size {image.size} -> expanded canvas)")
    return image.rotate(angle, expand=True, fillcolor=(255, 255, 255), resample=Image.BICUBIC)


def cluster_into_rows(detections: list[Detection]) -> list[list[Detection]]:
    """Group detections into left-to-right, top-to-bottom reading-order rows
    using vertical bbox overlap, instead of trusting EasyOCR's raw detection
    order (which does not respect multi-column table row structure)."""
    rows: list[list[Detection]] = []
    for d in sorted(detections, key=lambda d: d.y0):
        placed = False
        for row in rows:
            row_y0 = min(r.y0 for r in row)
            row_y1 = max(r.y1 for r in row)
            overlap = min(d.y1, row_y1) - max(d.y0, row_y0)
            shortest = min(d.y1 - d.y0, row_y1 - row_y0)
            if shortest > 0 and overlap / shortest > _ROW_OVERLAP_RATIO:
                row.append(d)
                placed = True
                break
        if not placed:
            rows.append([d])
    rows.sort(key=lambda row: min(r.y0 for r in row))
    for row in rows:
        row.sort(key=lambda d: d.x0)
    print(f"[cluster_into_rows] {len(detections)} detections -> {len(rows)} rows "
          f"(sizes: {[len(r) for r in rows]})")
    return rows


def _merge_row(row: list[Detection]) -> LineBox:
    return LineBox(
        text=" ".join(d.text for d in row),
        bbox=[min(d.x0 for d in row), min(d.y0 for d in row),
              max(d.x1 for d in row), max(d.y1 for d in row)],
        confidence=min(d.confidence for d in row),
    )


def _ocr_image(image: Image.Image) -> list[LineBox]:
    image = _deskew(image)
    raw = _get_reader().readtext(np.array(image), detail=1, paragraph=False)
    print(f"[ocr] {len(raw)} raw detections from EasyOCR")
    detections = [
        Detection(
            x0=min(p[0] for p in box), y0=min(p[1] for p in box),
            x1=max(p[0] for p in box), y1=max(p[1] for p in box),
            text=text, confidence=confidence,
        )
        for box, text, confidence in raw
    ]
    rows = cluster_into_rows(detections)
    lines = [_merge_row(row) for row in rows]
    for i, lb in enumerate(lines):
        print(f"[ocr] line {i}: conf={lb.confidence:.2f} bbox={lb.bbox} text={lb.text!r}")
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
