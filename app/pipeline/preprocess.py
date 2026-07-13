"""
Stage 1 — Preprocessing & page classification.

v0: digital PDFs — extract per-page text with pdfplumber. Scanned PDF pages
and standalone image uploads (jpg/png/tiff/bmp) are flagged here and OCR'd
in stage 2. v1: add deskew/denoise (OpenCV) and a fine-tuned page classifier
(ViT/DiT, 6 classes: charge_sheet_form / fir / witness_statement /
seizure_memo / medical_forensic / other).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

# Below this many extracted chars, a page is treated as image-only (scanned)
# rather than digital text having simply been sparse.
_SCANNED_PAGE_CHAR_THRESHOLD = 20

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
PDF_EXTENSIONS = {".pdf"}
SUPPORTED_EXTENSIONS = PDF_EXTENSIONS | IMAGE_EXTENSIONS


@dataclass
class LineBox:
    """One logical line of text with its position and extraction confidence.

    For digital PDFs this is a real text line (confidence 1.0). For OCR'd
    pages it's a row reconstructed from individual detections (see
    ocr.cluster_into_rows) -- both paths populate PageBundle.line_boxes in
    the same shape so provenance lookup (app/pipeline/provenance.py) doesn't
    need to know which path produced them.
    """
    text: str
    bbox: list[float]   # [x0, y0, x1, y1] in page coordinates
    confidence: float


@dataclass
class PageBundle:
    file_path: str
    file_type: str                # "pdf" | "image"
    pages: list[str]              # extracted text per page
    page_types: list[str]         # classifier labels per page
    scanned_pages: list[bool] = field(default_factory=list)  # per-page OCR need
    is_scanned: bool = False      # true if any page needs OCR
    line_boxes: list[list[LineBox]] = field(default_factory=list)  # per-page lines w/ provenance


def run_preprocess(file_path: str) -> PageBundle:
    ext = Path(file_path).suffix.lower()
    if ext in PDF_EXTENSIONS:
        return _preprocess_pdf(file_path)
    if ext in IMAGE_EXTENSIONS:
        return _preprocess_image(file_path)
    raise ValueError(
        f"Unsupported file type {ext!r}; expected one of {sorted(SUPPORTED_EXTENSIONS)}"
    )


def _preprocess_pdf(file_path: str) -> PageBundle:
    pages: list[str] = []
    line_boxes: list[list[LineBox]] = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            lines = [
                LineBox(text=ln["text"], bbox=[ln["x0"], ln["top"], ln["x1"], ln["bottom"]],
                        confidence=1.0)
                for ln in page.extract_text_lines()
            ]
            line_boxes.append(lines)
            pages.append("\n".join(ln.text for ln in lines))
    scanned_pages = [len(p.strip()) < _SCANNED_PAGE_CHAR_THRESHOLD for p in pages]
    is_scanned = any(scanned_pages)
    print(f"is scanned document -> {is_scanned} ({sum(scanned_pages)}/{len(pages)} pages)")
    # v0 classifier stub: everything is treated as charge sheet form pages
    page_types = ["charge_sheet_form"] * len(pages)
    print(f"these are the page types -> {page_types}")
    return PageBundle(
        file_path=file_path,
        file_type="pdf",
        pages=pages,
        page_types=page_types,
        scanned_pages=scanned_pages,
        is_scanned=is_scanned,
        line_boxes=line_boxes,
    )


def _preprocess_image(file_path: str) -> PageBundle:
    # A standalone image has no digital text layer -> always OCR'd.
    print("is scanned document -> True (1/1 pages, image upload)")
    return PageBundle(
        file_path=file_path,
        file_type="image",
        pages=[""],
        page_types=["charge_sheet_form"],
        scanned_pages=[True],
        is_scanned=True,
        line_boxes=[[]],
    )
