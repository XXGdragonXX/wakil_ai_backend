"""
Google Cloud Vision backend -- the Hindi/Devanagari OCR engine. Textract
cannot read Devanagari at all (confirmed empirically); Vision reads it
near-perfectly (~0.96 confidence on a Hindi test line vs Textract's garbage).
Used as the second tier in the router (app/pipeline/ocr.py): Textract first
for English, Vision when Textract's confidence is low (i.e. Hindi).

Auth via the GOOGLE_APPLICATION_CREDENTIALS env var (set in .env, loaded by
app/__init__.py) pointing at a service-account key JSON.

Vision has no explicit "line" primitive -- lines are reconstructed from the
word stream using detected line breaks (LINE_BREAK / EOL_SURE_SPACE), which
verify against the real API rather than being assumed. Word bounding boxes
are absolute pixel vertices; confidence is per-word (we take the min across a
line, matching the conservative row-merge in ocr_easyocr).
"""
from __future__ import annotations

import io

from google.cloud import vision

from .preprocess import LineBox

_client: vision.ImageAnnotatorClient | None = None

_BreakType = vision.TextAnnotation.DetectedBreak.BreakType
# A word carrying one of these break types is the last word on its line.
_LINE_END_BREAKS = {_BreakType.LINE_BREAK, _BreakType.EOL_SURE_SPACE}
# Break types that imply a space separates this word from the next.
_SPACE_BREAKS = {_BreakType.SPACE, _BreakType.SURE_SPACE, _BreakType.EOL_SURE_SPACE}


def _get_client() -> vision.ImageAnnotatorClient:
    global _client
    if _client is None:
        _client = vision.ImageAnnotatorClient()
    return _client


def run_vision(image) -> tuple[list[LineBox], float]:
    """Returns (lines, average_confidence_0_to_1). Caller decides fallback."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    resp = _get_client().document_text_detection(image=vision.Image(content=buf.getvalue()))
    if resp.error.message:
        raise RuntimeError(f"Vision API error: {resp.error.message}")

    lines: list[LineBox] = []
    cur_text: list[str] = []
    cur_conf: list[float] = []
    cur_x: list[int] = []
    cur_y: list[int] = []

    def flush():
        if not cur_text:
            return
        lines.append(LineBox(
            text="".join(cur_text).strip(),
            bbox=[min(cur_x), min(cur_y), max(cur_x), max(cur_y)],
            confidence=min(cur_conf),
        ))
        cur_text.clear(); cur_conf.clear(); cur_x.clear(); cur_y.clear()

    for page in resp.full_text_annotation.pages:
        for block in page.blocks:
            for para in block.paragraphs:
                for word in para.words:
                    cur_text.append("".join(s.text for s in word.symbols))
                    cur_conf.append(word.confidence)
                    for v in word.bounding_box.vertices:
                        cur_x.append(v.x)
                        cur_y.append(v.y)
                    brk = word.symbols[-1].property.detected_break.type_
                    if brk in _SPACE_BREAKS:
                        cur_text.append(" ")
                    if brk in _LINE_END_BREAKS:
                        flush()
                flush()  # paragraph boundary also ends a line

    avg = sum(lb.confidence for lb in lines) / len(lines) if lines else 0.0
    print(f"[vision] {len(lines)} lines, average confidence {avg:.2f}")
    return lines, avg
