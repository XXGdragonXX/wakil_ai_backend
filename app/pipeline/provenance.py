"""
Provenance lookup: finds which page/line an already-extracted value came
from, so ExtractedField.source can be populated. Deliberately a simple
substring search over PageBundle.line_boxes rather than a full span-tracking
rearchitecture of the regex NER -- ner.py's return contract stays untouched
(raw strings only), matching the doc's "swap internals, keep interface"
principle for this stage.
"""
from __future__ import annotations

from ..models import Provenance
from .preprocess import PageBundle


def locate(bundle: PageBundle, value: str | None) -> tuple[Provenance | None, float | None]:
    """First page/line whose text contains `value` verbatim.

    Returns (Provenance, line_confidence), or (None, None) if no line
    contains the value (e.g. it was reconstructed/normalized and no longer
    matches the source text verbatim).
    """
    if not value:
        return None, None
    for page_idx, lines in enumerate(bundle.line_boxes):
        for lb in lines:
            if value in lb.text:
                print(f"[locate] {value!r} -> page {page_idx + 1}, bbox={lb.bbox}, "
                      f"line_confidence={lb.confidence:.2f}")
                return Provenance(page=page_idx + 1, bbox=lb.bbox), lb.confidence
    print(f"[locate] {value!r} -> no matching line found on any page")
    return None, None
