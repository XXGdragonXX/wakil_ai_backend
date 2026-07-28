"""
EasyOCR backend -- pure PyTorch, no external OS binary, supports Devanagari
(OCR_LANGS=en,hi). Used as tier-3 fallback in the deep-extraction paid
router (app/pipeline/ocr.py) when both Textract and Vision are unreachable.
No longer used for the cheap classification pass -- see ocr_gpt.py, which
replaced it there for speed (network-bound GPT calls instead of local
CPU-bound inference).

EasyOCR detects text in roughly top-to-bottom raster order, which does NOT
respect a multi-column key-value table's logical row structure (confirmed:
label/value pairs from different table rows interleave in the raw output).
cluster_into_rows reconstructs correct reading order from each detection's
bounding box before building the page text NER consumes.
"""
from __future__ import annotations

import os
from collections import namedtuple

import cv2
import easyocr
import numpy as np
from PIL import Image

from .preprocess import LineBox

_OCR_LANGS = os.environ.get("OCR_LANGS", "en,hi").split(",")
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


# Below this many thresholded text pixels, a page is too sparse to be worth
# deskewing OR running full OCR recognition on (see run_easyocr) -- it's
# blank, a photo, or a separator page. Shared threshold so both call sites
# agree on what counts as "sparse".
_SPARSE_PAGE_PIXEL_THRESHOLD = 20


def _text_pixel_coords(image: Image.Image) -> np.ndarray:
    """Thresholded (Otsu) text-pixel coordinates -- the shared input for both
    the deskew angle estimate and the blank-page short-circuit in
    run_easyocr, computed once instead of twice."""
    gray = np.array(image.convert("L"))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return np.column_stack(np.where(binary > 0))


def _deskew(image: Image.Image, coords: np.ndarray) -> Image.Image:
    """Detect and correct page skew via minAreaRect over thresholded text pixels."""
    if coords.shape[0] < _SPARSE_PAGE_PIXEL_THRESHOLD:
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
    return rows


def _merge_row(row: list[Detection]) -> LineBox:
    return LineBox(
        text=" ".join(d.text for d in row),
        bbox=[min(d.x0 for d in row), min(d.y0 for d in row),
              max(d.x1 for d in row), max(d.y1 for d in row)],
        confidence=min(d.confidence for d in row),
    )


def run_easyocr(image: Image.Image) -> list[LineBox]:
    coords = _text_pixel_coords(image)
    if coords.shape[0] < _SPARSE_PAGE_PIXEL_THRESHOLD:
        # Blank/photo/separator page -- skip the expensive detection+
        # recognition pass entirely rather than running it just to discover
        # there's nothing to read. classify_page() already treats near-empty
        # text as ArtifactType.photo, so an empty result here is correct.
        print(f"[easyocr] skipped: only {coords.shape[0]} text pixels found "
              f"(page too sparse -- treating as blank)")
        return []
    image = _deskew(image, coords)
    raw = _get_reader().readtext(np.array(image), detail=1, paragraph=False)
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
    avg_confidence = sum(lb.confidence for lb in lines) / len(lines) if lines else 0.0
    print(f"[easyocr] {len(raw)} detections -> {len(lines)} lines, "
          f"average confidence {avg_confidence:.2f}")
    return lines
