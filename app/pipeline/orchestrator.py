"""
Orchestrator: runs the six extraction stages and assembles the CaseJSON.

In production this becomes a Temporal/Celery workflow with per-stage
checkpointing; the stage interfaces here are designed so that swap is
mechanical (each stage is a pure function over explicit state).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from ..models import (
    Accused, CaseJSON, ExtractedField, FIRInfo, KeyDates,
    NarrativeBlock, Witness,
)
from ..section_parser import parse_sections
from ..statute_kb import enrich
from .layout import run_layout
from .ner import run_ner
from .ocr import run_ocr
from .preprocess import PageBundle, run_preprocess
from .provenance import locate
from .verify import run_checks

EXTRACTION_VERSION = "layout-v0+ner-regex-v0+kb-v0.1"


def _parse_date(raw: str | None):
    if not raw:
        return None
    for fmt in ("%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw.strip(), fmt).date()
        except ValueError:
            continue
    return None


def _extracted(value: str, confidence: float,
                bundle: PageBundle | None = None) -> ExtractedField:
    source, line_conf = locate(bundle, value) if bundle else (None, None)
    conf = min(confidence, line_conf) if line_conf is not None else confidence
    if line_conf is not None and line_conf < confidence:
        print(f"[confidence] {value!r}: base={confidence:.2f} pulled down to "
              f"{conf:.2f} by OCR line confidence={line_conf:.2f}")
    return ExtractedField(value=value, confidence=conf, source=source)


def _field(value: str | None, confidence: float,
           bundle: PageBundle | None = None) -> ExtractedField | None:
    return _extracted(value, confidence, bundle) if value else None


def _section_provenance(bundle: PageBundle | None, raw_text: str, confidence: float):
    if not bundle:
        return None, confidence
    source, line_conf = locate(bundle, raw_text)
    conf = min(confidence, line_conf) if line_conf is not None else confidence
    return source, conf


def _page_confidence(bundle: PageBundle, page_index: int) -> float:
    """Average per-line confidence for a page -- the practical stand-in for
    flagging handwritten/low-quality regions (no dedicated handwriting
    classifier exists; low OCR confidence is the honest signal available)."""
    if page_index >= len(bundle.line_boxes):
        return 1.0
    lines = bundle.line_boxes[page_index]
    if not lines:
        return 1.0
    avg = sum(lb.confidence for lb in lines) / len(lines)
    print(f"[page_confidence] page {page_index + 1}: avg={avg:.2f} over {len(lines)} lines")
    return avg


def extract(file_path: str, default_act: str = "ipc") -> CaseJSON:
    # Stages 1-3: document -> per-page text (+ layout regions in v1)
    print("####################### Started preprocess ###################")
    bundle = run_preprocess(file_path)
    print("####################### Started OCR ###################")
    bundle = run_ocr(bundle)
    print("####################### Started Layout ###################")
    bundle = run_layout(bundle)

    print ("################### Started stage 4 NER ###############")
    # Stage 4: NER
    ner = run_ner(bundle.pages)
    conf = ner.confidence
    print(f"confidence score -> {conf}")

    # Stage 5: normalization — parse + KB-enrich the charged sections
    print("############################ Started stage 5 if the extraction #####################")

    def _enrich_with_provenance(p):
        source, sconf = _section_provenance(bundle, p.raw_text, conf)
        return enrich(p, confidence=sconf, source=source)

    charged = [
        _enrich_with_provenance(p)
        for p in parse_sections(ner.global_section_string or "", default_act)
    ]

    accused = []
    for i, ra in enumerate(ner.accused, start=1):
        own = (
            [_enrich_with_provenance(p)
             for p in parse_sections(ra.section_string, default_act)]
            if ra.section_string else list(charged)
        )
        accused.append(Accused(
            id=f"A{i}",
            name=_extracted(ra.name, conf, bundle),
            parentage=_field(ra.parentage, conf, bundle),
            sections=own,
        ))

    print(" the below info  is the accused extracted text ")
    for a in accused:
        print(a)
    
    print(" The below info is the case extracted text ")
    case = CaseJSON(
        case_id=str(uuid.uuid4()),
        extraction_version=EXTRACTION_VERSION,
        fir=FIRInfo(
            number=_field(ner.fir_number, conf, bundle),
            chargesheet_number=_field(ner.chargesheet_number, conf, bundle),
            police_station=_field(ner.police_station, conf, bundle),
            district=_field(ner.district, conf, bundle),
            state=_field(ner.state, conf, bundle),
        ),
        dates=KeyDates(
            offence=_parse_date(ner.date_offence),
            fir=_parse_date(ner.date_fir),
            chargesheet_filed=_parse_date(ner.date_filed),
        ),
        court_name=_field(ner.court_name, conf, bundle),
        investigating_officer=_field(ner.io_name, conf, bundle),
        complainant=_field(ner.victim_name, conf, bundle),
        accused=accused,
        witnesses=[Witness(name=_extracted(w, conf, bundle))
                   for w in ner.witnesses],
        narrative_blocks=[
            NarrativeBlock(page=i + 1, text=t, ocr_confidence=_page_confidence(bundle, i))
            for i, t in enumerate(bundle.pages) if t.strip()
        ],
        property_items=[_extracted(p, conf, bundle) for p in ner.property_items],
    )
    for c in case:
        print(c)

    print("#################### starting stage 6 ####################")

    # Stage 6: verification
    return run_checks(case)
