"""
Stage 2 — OCR. Digital PDF pages keep the text pdfplumber already extracted
(see preprocess.py, which also captures per-line provenance for those
pages). Pages/images flagged scanned in preprocess (bundle.scanned_pages)
are rasterized (PDFs) or opened directly (image uploads).

Deep extraction (only_pages, the paid FIR/charge_sheet re-OCR after cheap
classification) is routed through three tiers, each falling back to the
next on low confidence or error:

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

The cheap classification pass (cheap_only=True) is a different engine
entirely: GPT vision (ocr_gpt.py) reading only the header-cropped region of
each page, since classify_page() only ever looks at the first ~600 chars.
This used to be EasyOCR running on a local CPU process pool; GPT is
network-bound instead, so it runs on a thread pool with much higher
concurrency and no per-worker model-load cost. Rasterization (via pdfium)
must stay single-threaded regardless -- see run_ocr's cheap_only branch.

run_ocr also supports two scoping controls used by the detect/extract API
split (see detect.py / orchestrator.py):
  - cheap_only=True uses the GPT header-classification path for every page,
    skipping the paid deep-extraction tiers entirely.
  - only_pages restricts OCR to a specific set of (1-indexed) pages -- used
    to re-OCR just the FIR/charge_sheet pages with the full paid router
    after cheap classification has identified them.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import pdfplumber
from PIL import Image

from .ocr_easyocr import run_easyocr
from .ocr_gpt import run_gpt_header_ocr
from .ocr_textract import run_textract
from .ocr_vision import run_vision
from .preprocess import LineBox, PageBundle

_OCR_RESOLUTION = 300
# The cheap pass only needs to read enough of a page's header for
# classify_page()'s regex signatures to match ("CHARGE SHEET", "FIRST
# INFORMATION REPORT", ...) -- it doesn't need transcription-quality text
# the way deep extraction does. 150 dpi is still legible for header-sized
# text and quarters the pixel count of the full-resolution deep-extract
# pass.
_CHEAP_OCR_RESOLUTION = 150
# classify_page() (segment.py) only ever looks at a page's first ~600 chars
# -- the header -- to decide its ArtifactType; everything below that is
# discarded. Crop to it (via pdfplumber, before rasterizing) instead of
# rendering + OCR'ing the whole page just to throw most of it away. Deep
# extraction still reads full pages -- NER needs the whole document.
_HEADER_HEIGHT_FRACTION = 0.22
# Calibrated against real measurements: clean English ~96-99%, garbled
# Hindi (Textract attempting Devanagari) ~41%. Wide margin between them.
_FALLBACK_CONFIDENCE_THRESHOLD = 0.6
# GPT calls are network-bound, not CPU-bound -- concurrency is limited by
# API rate limits, not physical cores, so this can run far higher than the
# old EasyOCR process pool's worker count.
_CHEAP_CLASSIFY_WORKERS = 10


def _try_engine(name: str, fn, image: Image.Image):
    """Run an OCR engine, returning (lines, confidence) or None on error."""
    try:
        return fn(image)
    except Exception as e:
        print(f"[ocr router] {name} failed ({e})")
        return None


def _ocr_image(image: Image.Image, cheap_only: bool = False) -> list[LineBox]:
    if cheap_only:
        print("[ocr router] cheap_only requested -- using GPT vision")
        return run_gpt_header_ocr(image)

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
    a cheap classification pass. cheap_only routes every page through GPT
    header-classification instead, skipping the paid deep-extraction tiers
    -- used for that cheap classification pass."""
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

    targets = [
        i for i, needs_ocr in enumerate(bundle.scanned_pages)
        if needs_ocr and (only_pages is None or (i + 1) in only_pages)
    ]
    resolution = _CHEAP_OCR_RESOLUTION if cheap_only else _OCR_RESOLUTION
    print(f"[ocr router] {len(targets)} pages to OCR at {resolution} dpi "
          f"(only_pages={sorted(only_pages) if only_pages else 'all scanned'})")

    if cheap_only:
        # PDFium (the C library behind pdfplumber's to_image()) is not
        # thread-safe for concurrent rendering, even across separate
        # pdfplumber.open() handles on the same file -- confirmed by a real
        # "PDFium: Success" MalformedPDFException under the thread pool.
        # Rasterize every header crop here, single-threaded, first; only the
        # GPT call itself (pure network I/O, no pdfium involved) runs on the
        # thread pool below. Header crops are small (~1MB each at 150 dpi,
        # 22% of page height) so holding all of them in memory at once is
        # fine -- this is not the full-page-at-300dpi case that caused the
        # earlier MemoryError.
        print(f"[ocr router] cheap_only: rasterizing {len(targets)} header crops "
              f"({_HEADER_HEIGHT_FRACTION:.0%} of page height, single-threaded)")
        rasterize_start = time.perf_counter()
        crops: list[tuple[int, Image.Image]] = []
        with pdfplumber.open(bundle.file_path) as pdf:
            for i in targets:
                page = pdf.pages[i]
                header = page.crop((0, 0, page.width, page.height * _HEADER_HEIGHT_FRACTION))
                crops.append((i, header.to_image(resolution=resolution).original))
        print(f"[ocr router] rasterized {len(crops)} header crops in "
              f"{time.perf_counter() - rasterize_start:.1f}s")

        print(f"[ocr router] cheap_only: classifying {len(crops)} pages via GPT "
              f"({_CHEAP_CLASSIFY_WORKERS} concurrent requests)")
        pool_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=_CHEAP_CLASSIFY_WORKERS) as pool:
            futures = [pool.submit(_ocr_image, image, True) for _, image in crops]
            for (i, _), future in zip(crops, futures):
                lines = future.result()
                bundle.line_boxes[i] = lines
                bundle.pages[i] = "\n".join(lb.text for lb in lines)
                print(f"[ocr router] page {i + 1} merged: {len(bundle.pages[i])} chars "
                      f"({len(bundle.line_boxes[i])} lines)")
        elapsed = time.perf_counter() - pool_start
        avg = elapsed / len(crops) if crops else 0.0
        print(f"[ocr router] cheap_only GPT pass finished: {len(crops)} pages in "
              f"{elapsed:.1f}s ({avg:.2f}s/page avg, {_CHEAP_CLASSIFY_WORKERS} concurrent)")
    else:
        with pdfplumber.open(bundle.file_path) as pdf:
            for i in targets:
                page_start = time.perf_counter()
                image = pdf.pages[i].to_image(resolution=resolution).original
                lines = _ocr_image(image, cheap_only=False)
                bundle.line_boxes[i] = lines
                bundle.pages[i] = "\n".join(lb.text for lb in lines)
                print(f"OCR'd page {i + 1}: {len(bundle.pages[i])} chars "
                      f"in {time.perf_counter() - page_start:.1f}s")

    return bundle
