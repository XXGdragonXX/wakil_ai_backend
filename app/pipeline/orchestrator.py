"""
Orchestrator: runs the extraction stages and assembles the CaseJSON.

A case-file bundle is first segmented into logical artifacts (segment.py);
deep extraction (OCR text -> NER -> KB) is then SCOPED to the FIR + charge
sheet artifacts only, so witness statements and other documents in a
500-page bundle don't pollute the accused/section extraction. Everything
else is catalogued (type + page range) in case.documents.

In production this becomes a Temporal/Celery workflow with per-stage
checkpointing; the stage interfaces here are designed so that swap is
mechanical (each stage is a pure function over explicit state).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from ..models import (
    Accused, ArtifactType, CaseJSON, ExtractedField, FIRInfo, KeyDates,
    NarrativeBlock, Witness,
)
from ..section_parser import parse_sections
from ..statute_kb import enrich
from .layout import run_layout
from .ner import run_ner
from .ocr import run_ocr
from .preprocess import PageBundle, run_preprocess
from .provenance import locate
from .segment import segment
from .verify import run_checks

EXTRACTION_VERSION = "segment-v0+ner-regex-v0+kb-v0.1"

# Artifact types deep-extracted into the Case JSON. Everything else in the
# bundle is catalogued (type + page range) but not parsed.
DEEP_EXTRACT_TYPES = {ArtifactType.fir, ArtifactType.charge_sheet}


def _parse_date(raw: str | None):
    if not raw:
        return None
    for fmt in ("%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw.strip(), fmt).date()
        except ValueError:
            continue
    return None


def _page_confidence(bundle: PageBundle, page_index: int) -> float:
    """Average per-line confidence for a page -- the practical stand-in for
    flagging handwritten/low-quality regions (no dedicated handwriting
    classifier exists; low OCR confidence is the honest signal available)."""
    if page_index >= len(bundle.line_boxes):
        return 1.0
    lines = bundle.line_boxes[page_index]
    if not lines:
        return 1.0
    return sum(lb.confidence for lb in lines) / len(lines)


def extract(file_path: str, default_act: str = "ipc") -> CaseJSON:
    print(f"[orchestrator] stage 1: preprocess ({file_path})")
    bundle = run_preprocess(file_path)
    print("[orchestrator] stage 2: OCR")
    bundle = run_ocr(bundle)
    print("[orchestrator] stage 3: layout (stub)")
    bundle = run_layout(bundle)

    print("[orchestrator] stage 3b: segment")
    artifacts = segment(bundle)
    deep = [a for a in artifacts if a.type in DEEP_EXTRACT_TYPES]
    for a in deep:
        a.extracted = True
    allowed_pages = {p for a in deep for p in range(a.page_start, a.page_end + 1)}
    if not allowed_pages:
        # Never silently extract nothing: if no FIR/charge_sheet artifact was
        # identified, fall back to the whole bundle (matches "never drop").
        print("[orchestrator] no FIR/charge_sheet artifact found; extracting over all pages")
        allowed_pages = set(range(1, len(bundle.pages) + 1))

    scoped_pages = [bundle.pages[p - 1] for p in sorted(allowed_pages)]

    print("[orchestrator] stage 4: NER (scoped to FIR/charge_sheet)")
    ner = run_ner(scoped_pages)
    conf = ner.confidence

    # Scoping-aware field builders: provenance is restricted to the extracted
    # pages so a value repeated elsewhere in the bundle resolves correctly,
    # and every field's source carries the artifact it came from.
    def _resolve(value: str):
        source, line_conf = locate(bundle, value, artifacts, allowed_pages)
        c = min(conf, line_conf) if line_conf is not None else conf
        if line_conf is not None and line_conf < conf:
            print(f"[confidence] {value!r}: base={conf:.2f} -> {c:.2f} (OCR line {line_conf:.2f})")
        return source, c

    def extracted(value: str) -> ExtractedField:
        source, c = _resolve(value)
        return ExtractedField(value=value, confidence=c, source=source)

    def field(value: str | None) -> ExtractedField | None:
        return extracted(value) if value else None

    def enrich_with_provenance(p):
        source, c = _resolve(p.raw_text)
        return enrich(p, confidence=c, source=source)

    print("[orchestrator] stage 5: section normalization + KB enrichment")
    charged = [
        enrich_with_provenance(p)
        for p in parse_sections(ner.global_section_string or "", default_act)
    ]

    accused = []
    for i, ra in enumerate(ner.accused, start=1):
        own = (
            [enrich_with_provenance(p)
             for p in parse_sections(ra.section_string, default_act)]
            if ra.section_string else list(charged)
        )
        accused.append(Accused(
            id=f"A{i}",
            name=extracted(ra.name),
            parentage=field(ra.parentage),
            sections=own,
        ))

    for a in accused:
        print(f"[orchestrator] accused {a.id}: {a.name.value!r} "
              f"sections={[s.canonical_id for s in a.sections]}")

    case = CaseJSON(
        case_id=str(uuid.uuid4()),
        extraction_version=EXTRACTION_VERSION,
        documents=artifacts,
        fir=FIRInfo(
            number=field(ner.fir_number),
            chargesheet_number=field(ner.chargesheet_number),
            police_station=field(ner.police_station),
            district=field(ner.district),
            state=field(ner.state),
        ),
        dates=KeyDates(
            offence=_parse_date(ner.date_offence),
            fir=_parse_date(ner.date_fir),
            chargesheet_filed=_parse_date(ner.date_filed),
        ),
        court_name=field(ner.court_name),
        investigating_officer=field(ner.io_name),
        complainant=field(ner.victim_name),
        accused=accused,
        witnesses=[Witness(name=extracted(w)) for w in ner.witnesses],
        narrative_blocks=[
            NarrativeBlock(page=p, text=bundle.pages[p - 1],
                           ocr_confidence=_page_confidence(bundle, p - 1))
            for p in sorted(allowed_pages) if bundle.pages[p - 1].strip()
        ],
        property_items=[extracted(p) for p in ner.property_items],
    )
    print(f"[orchestrator] case {case.case_id}: {len(case.documents)} artifacts "
          f"({len(deep)} deep-extracted), {len(case.accused)} accused, "
          f"{len(case.witnesses)} witnesses, {len(case.property_items)} property items")

    print("[orchestrator] stage 6: verification")
    return run_checks(case)
