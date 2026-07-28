"""
GPT vision backend for the cheap classification pass. Reads just the
header-cropped region of a page (cropping happens in ocr.py before
rasterizing, so the image handed here is already small) and transcribes it
verbatim -- classification and its confidence score both still come from
segment.classify_page()'s existing regex layer downstream, unchanged. GPT
here only replaces the "read the header text" step that EasyOCR used to do
for this stage; it is not asked to classify anything itself, so there's no
fabricated LLM confidence to reconcile with the pipeline's confidence-gating
design (see models.py).

Network-bound (unlike EasyOCR's CPU-bound local model), so the cheap pass
runs on a thread pool instead of a process pool -- see ocr.py's run_ocr.

Auth via the OPENAI_API_KEY env var (set in .env), read automatically by the
OpenAI client.
"""
from __future__ import annotations

import base64
import io
import os
import time

from openai import OpenAI
from PIL import Image

from .ocr_easyocr import _SPARSE_PAGE_PIXEL_THRESHOLD, _text_pixel_coords
from .preprocess import LineBox

_OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5.4-mini")

# Establishes the model's role once, separate from the per-call instruction
# in the user turn -- keeps the task framing (pure transcription, no
# interpretation) stable regardless of what the user-turn wording says.
_SYSTEM_PROMPT = (
    "You are an OCR transcription engine for scanned legal documents "
    "(Indian FIRs, charge sheets, court forms). Given an image, transcribe "
    "every visible character exactly as printed -- do not summarize, "
    "translate, correct spelling/grammar, infer missing text, or add any "
    "commentary. If the image contains no legible text, respond with an "
    "empty string and nothing else."
)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def _image_to_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def run_gpt_header_ocr(image: Image.Image) -> list[LineBox]:
    """Transcribe a (already header-cropped) page image verbatim via GPT
    vision. Returns a single LineBox spanning the crop -- classify_page()
    only consumes the joined text, not per-line geometry, for this stage."""
    coords = _text_pixel_coords(image)
    if coords.shape[0] < _SPARSE_PAGE_PIXEL_THRESHOLD:
        # Blank/near-empty header crop -- skip the paid API call entirely,
        # same reasoning as EasyOCR's blank-page short-circuit, but here it
        # also saves real money per skipped call, not just time.
        print(f"[gpt ocr] skipped: only {coords.shape[0]} text pixels found "
              f"(header crop too sparse -- treating as blank)")
        return []

    print(f"[gpt ocr] calling {_OPENAI_MODEL} ({coords.shape[0]} text pixels "
          f"detected, image size {image.size})")
    start = time.perf_counter()
    try:
        response = _get_client().chat.completions.create(
            model=_OPENAI_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": (
                        "Transcribe all visible text in this document header "
                        "image verbatim, preserving line breaks."
                    )},
                    {"type": "image_url", "image_url": {
                        "url": _image_to_data_url(image), "detail": "low",
                    }},
                ]},
            ],
        )
    except Exception as e:
        # A single page's transient failure (rate limit, network blip)
        # shouldn't crash the whole cheap-pass thread pool -- log and treat
        # like a blank page instead, same as the sparse-pixel short-circuit.
        print(f"[gpt ocr] request failed after {time.perf_counter() - start:.2f}s: {e}")
        return []

    elapsed = time.perf_counter() - start
    usage = response.usage
    print(f"[gpt ocr] {_OPENAI_MODEL} responded in {elapsed:.2f}s "
          f"(input_tokens={usage.prompt_tokens if usage else '?'}, "
          f"output_tokens={usage.completion_tokens if usage else '?'}, "
          f"finish_reason={response.choices[0].finish_reason})")

    text = (response.choices[0].message.content or "").strip()
    print(f"[gpt ocr] transcribed {len(text)} chars: {text[:80]!r}"
          f"{'...' if len(text) > 80 else ''}")
    if not text:
        return []
    # confidence=1.0: unused downstream for cheap-pass pages (classify_page()
    # supplies the real ArtifactType confidence from its own regex match),
    # so this is a placeholder, not a claim about transcription accuracy.
    return [LineBox(text=text, bbox=[0, 0, image.width, image.height], confidence=1.0)]
