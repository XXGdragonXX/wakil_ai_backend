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
from .preprocess import run_preprocess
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


def _field(value: str | None, confidence: float) -> ExtractedField | None:
    return ExtractedField(value=value, confidence=confidence) if value else None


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

    charged = [
        enrich(p, confidence=conf)
        for p in parse_sections(ner.global_section_string or "", default_act)
    ]

    

    accused = []
    for i, ra in enumerate(ner.accused, start=1):
        own = (
            [enrich(p, confidence=conf)
             for p in parse_sections(ra.section_string, default_act)]
            if ra.section_string else list(charged)
        )
        accused.append(Accused(
            id=f"A{i}",
            name=ExtractedField(value=ra.name, confidence=conf),
            parentage=_field(ra.parentage, conf),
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
            number=_field(ner.fir_number, conf),
            police_station=_field(ner.police_station, conf),
            district=_field(ner.district, conf),
            state=_field(ner.state, conf),
        ),
        dates=KeyDates(
            offence=_parse_date(ner.date_offence),
            fir=_parse_date(ner.date_fir),
            chargesheet_filed=_parse_date(ner.date_filed),
        ),
        investigating_officer=_field(ner.io_name, conf),
        accused=accused,
        witnesses=[Witness(name=ExtractedField(value=w, confidence=conf))
                   for w in ner.witnesses],
        narrative_blocks=[
            NarrativeBlock(page=i + 1, text=t)
            for i, t in enumerate(bundle.pages) if t.strip()
        ],
    )
    for c in case:
        print(c)

    print("#################### starting stage 6 ####################")

    # Stage 6: verification
    return run_checks(case)
