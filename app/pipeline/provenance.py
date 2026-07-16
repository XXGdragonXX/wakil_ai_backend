"""
Provenance lookup: finds which page/line an already-extracted value came
from, so ExtractedField.source can be populated. Deliberately a simple
substring search over PageBundle.line_boxes rather than a full span-tracking
rearchitecture of the regex NER -- ner.py's return contract stays untouched
(raw strings only), matching the doc's "swap internals, keep interface"
principle for this stage.
"""
from __future__ import annotations

from ..models import Artifact, Provenance
from .preprocess import PageBundle


def _artifact_for_page(artifacts: list[Artifact] | None, page: int) -> str | None:
    if not artifacts:
        return None
    for a in artifacts:
        if a.page_start <= page <= a.page_end:
            return a.id
    return None


def locate(bundle: PageBundle, value: str | None,
           artifacts: list[Artifact] | None = None,
           allowed_pages: set[int] | None = None) -> tuple[Provenance | None, float | None]:
    """First page/line whose text contains `value` verbatim.

    Returns (Provenance, line_confidence), or (None, None) if no line
    contains the value (e.g. it was reconstructed/normalized and no longer
    matches the source text verbatim).

    `allowed_pages` (1-indexed) restricts the search so a value repeated
    elsewhere in a large bundle (e.g. a state name in a witness statement)
    resolves to the artifact it was actually extracted from. `artifacts`, if
    given, populates Provenance.artifact_id from the matched page.
    """
    if not value:
        return None, None
    for page_idx, lines in enumerate(bundle.line_boxes):
        page = page_idx + 1
        if allowed_pages is not None and page not in allowed_pages:
            continue
        for lb in lines:
            if value in lb.text:
                artifact_id = _artifact_for_page(artifacts, page)
                print(f"[locate] {value!r} -> page {page} (confidence {lb.confidence:.2f})")
                return Provenance(artifact_id=artifact_id, page=page, bbox=lb.bbox), lb.confidence
    print(f"[locate] {value!r} -> not found")
    return None, None
