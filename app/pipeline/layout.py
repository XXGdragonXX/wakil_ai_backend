"""
Stage 3 — Layout segmentation. v0 stub: label-anchored regex in ner.py does
the field finding for digital PDFs.
v1: LayoutLMv3 fine-tune labelling s.173 form regions (FIR block, accused
table, sections column, witness list, narrative), trained across >=3-4 state
form formats to avoid single-template overfitting. Outputs region bboxes that
become Provenance on every extracted field.
"""
from __future__ import annotations

from .preprocess import PageBundle


def run_layout(bundle: PageBundle) -> PageBundle:
    return bundle
