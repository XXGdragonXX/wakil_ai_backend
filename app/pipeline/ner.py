"""
Stage 4 — Legal NER.

v0 = deterministic regex baseline over label-anchored form text, so the whole
pipeline runs end-to-end before any model is trained. It also serves as the
weak-labelling source for bootstrapping annotation in Label Studio.

v1 = fine-tuned InLegalBERT/MuRIL token classifier; swap `run_ner` internals,
keep the return contract identical.

Return contract: NERResult with raw strings + provenance; normalization into
canonical sections happens downstream in statute_kb.enrich, never here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class RawAccused:
    name: str
    parentage: str | None = None
    address: str | None = None
    age: str | None = None
    custody: str | None = None
    section_string: str | None = None   # per-accused sections if listed
    page: int = 1


@dataclass
class NERResult:
    fir_number: str | None = None
    chargesheet_number: str | None = None
    police_station: str | None = None
    district: str | None = None
    state: str | None = None
    court_name: str | None = None
    io_name: str | None = None
    victim_name: str | None = None
    date_offence: str | None = None
    date_fir: str | None = None
    date_filed: str | None = None
    global_section_string: str | None = None
    accused: list[RawAccused] = field(default_factory=list)
    witnesses: list[str] = field(default_factory=list)
    property_items: list[str] = field(default_factory=list)
    confidence: float = 0.75  # regex baseline is deliberately low-trust


_LABELS = {
    "fir_number": r"F\.?I\.?R\.?\s*No\.?\s*[:\-]?\s*([0-9]+\s*/\s*[0-9]{4})",
    "chargesheet_number": r"Charge\s*Sheet\s*No\.?\s*[:\-]?\s*([0-9]+\s*/\s*[0-9]{4})",
    "police_station": r"Police\s+Station\s*[:\-]?\s*([^\n]+)",
    "district": r"District\s*[:\-]?\s*([^\n]+)",
    "state": r"State\s*[:\-]?\s*([^\n]+)",
    "court_name": r"IN\s+THE\s+COURT\s+OF\s+(?:THE\s+)?([^\n]+)",
    "io_name": r"(?:Investigating\s+Officer|I\.?O\.?)\s*(?:Name)?\s*[:\-]\s*([^\n]+)",
    "victim_name": r"Complainant\s*[:\-]\s*([^\n,]+)",
    "date_offence": r"Date\s+of\s+Offence\s*[:\-]?\s*([0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{4})",
    "date_fir": r"Date\s+of\s+(?:FIR|Registration)\s*[:\-]?\s*([0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{4})",
    "date_filed": r"Date\s+of\s+(?:Filing|Charge\s*Sheet)\s*[:\-]?\s*([0-9]{1,2}[./-][0-9]{1,2}[./-][0-9]{4})",
    "global_section_string": r"(?:Sections?|Acts?\s*(?:&|and)\s*Sections?|Under\s+Sections?)\s*(?:applied|invoked)?\s*[:\-]\s*([^\n]+)",
}

_ACCUSED_BLOCK = re.compile(
    r"Accused\s+No\.?\s*(\d+)\s*[:\-]?\s*(?:Name\s*[:\-]\s*)?([^\n,]+)"
    r"(?:,\s*(?:s/o|d/o|w/o)\s*([^\n,]+))?",
    re.IGNORECASE,
)

# "Custody status: On Bail." / "Custody Status - Judicial Custody" etc.
# Matched per-accused within the text segment between one accused's block and
# the next (see run_ner), not globally -- a multi-accused document has one
# status per accused, not one for the whole document.
_CUSTODY_STATUS_LINE = re.compile(
    r"Custody\s+status\s*[:\-]?\s*([^\n.]+)", re.IGNORECASE)

_WITNESS_LINE = re.compile(
    r"^(?:PW|Witness)\s*[-.]?\s*\d+\s*[:\-]?\s*([^\n(,]+)", re.MULTILINE)

_PROPERTY_ITEM_LINE = re.compile(
    r"^(?:Item|Annexure)\s*[-.]?\s*[0-9A-Za-z]+\s*[:\-]\s*([^\n]+)", re.MULTILINE)


def run_ner(pages: list[str]) -> NERResult:
    print(f"[ner] stage 4 start: {len(pages)} pages, {sum(len(p) for p in pages)} chars")
    text = "\n".join(pages)
    result = NERResult()

    for attr, pattern in _LABELS.items():
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            value = m.group(1).strip().rstrip(".,;")
            print(f"[ner] {attr} -> {value!r}")
            setattr(result, attr, value)

    seen_accused_nos: set[str] = set()
    accused_matches = list(_ACCUSED_BLOCK.finditer(text))
    for idx, m in enumerate(accused_matches):
        # First occurrence wins: the particulars block precedes narrative
        # re-mentions like "Accused No. 1 Rajesh..." in the facts section.
        if m.group(1) in seen_accused_nos:
            continue
        seen_accused_nos.add(m.group(1))
        name = m.group(2).strip()

        # Custody status sits later in the same accused's particulars
        # sentence ("...occupation: business, r/o ..., Custody status: On
        # Bail."), not captured by _ACCUSED_BLOCK itself -- search the text
        # between this accused's block and the next one (or end of text).
        seg_end = accused_matches[idx + 1].start() if idx + 1 < len(accused_matches) else len(text)
        custody_m = _CUSTODY_STATUS_LINE.search(text[m.end():seg_end])
        custody = custody_m.group(1).strip().rstrip(".,;") if custody_m else None

        print(f"[ner] accused {m.group(1)} -> {name!r} (custody={custody!r})")
        result.accused.append(
            RawAccused(
                name=name,
                parentage=(m.group(3) or "").strip() or None,
                custody=custody,
            )
        )

    for m in _WITNESS_LINE.finditer(text):
        name = m.group(1).strip()
        if name and name not in result.witnesses:
            result.witnesses.append(name)

    for m in _PROPERTY_ITEM_LINE.finditer(text):
        item = m.group(1).strip()
        if item and item not in result.property_items:
            result.property_items.append(item)

    print(f"[ner] stage 4 done: {len(result.accused)} accused, "
          f"{len(result.witnesses)} witnesses, {len(result.property_items)} property items")
    return result
