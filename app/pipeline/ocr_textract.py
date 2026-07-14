"""
Amazon Textract backend -- primary OCR engine. English only (confirmed
empirically: Textract garbles Devanagari text entirely, ~41% confidence on
nonsense output vs 96-99%+ on real English) -- Hindi routes to the EasyOCR
fallback in app/pipeline/ocr.py instead.

Textract's default LINE reading order is already correct for multi-column
key-value tables (confirmed against the same synthetic scan that exposed
EasyOCR's raster-order scrambling bug), and it tolerates moderate page skew
without a separate deskew step -- both confirmed empirically, not assumed.
"""
from __future__ import annotations

import io
import os

import boto3
from PIL import Image

from .preprocess import LineBox

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = boto3.client("textract", region_name=os.environ.get("AWS_REGION"))
    return _client


def run_textract(image: Image.Image) -> tuple[list[LineBox], float]:
    """Returns (lines, average_confidence_0_to_1). Caller decides whether to
    fall back to EasyOCR based on the confidence score."""
    width, height = image.size
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")

    resp = _get_client().detect_document_text(Document={"Bytes": buf.getvalue()})
    blocks = [b for b in resp["Blocks"] if b["BlockType"] == "LINE"]

    lines: list[LineBox] = []
    for b in blocks:
        box = b["Geometry"]["BoundingBox"]
        x0 = box["Left"] * width
        y0 = box["Top"] * height
        lines.append(LineBox(
            text=b["Text"],
            bbox=[x0, y0, x0 + box["Width"] * width, y0 + box["Height"] * height],
            confidence=b["Confidence"] / 100.0,
        ))

    avg_confidence = sum(lb.confidence for lb in lines) / len(lines) if lines else 0.0
    print(f"[textract] {len(lines)} lines, average confidence {avg_confidence:.2f}")
    return lines, avg_confidence
