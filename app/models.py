"""
The Case JSON contract — the structured output of the extraction stage and the
single source of truth for every downstream stage (ingredient analysis, GenAI
reasoning, drafting). Two invariants:

  1. Every extracted value carries provenance (page + bbox) so the lawyer
     review UI can show exactly where it came from on the scan.
  2. Every extracted value carries a confidence score. Below
     CONFIDENCE_REVIEW_THRESHOLD the field must be human-confirmed before
     downstream stages may rely on it.
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field

CONFIDENCE_REVIEW_THRESHOLD = 0.85


class Regime(str, Enum):
    IPC = "IPC"      # offence pre 2024-07-01: IPC / CrPC / Evidence Act
    BNS = "BNS"      # offence on/after 2024-07-01: BNS / BNSS / BSA
    MIXED = "MIXED"  # inconsistent citations found — needs human resolution
    UNKNOWN = "UNKNOWN"


class Severity(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"


class CustodyStatus(str, Enum):
    judicial_custody = "judicial_custody"
    police_custody = "police_custody"
    on_bail = "on_bail"
    absconding = "absconding"
    not_arrested = "not_arrested"
    unknown = "unknown"


class ArtifactType(str, Enum):
    """Logical document types a case-file bundle is segmented into."""
    index = "index"
    fir = "fir"
    charge_sheet = "charge_sheet"
    case_diary = "case_diary"
    witness_statement = "witness_statement"
    medical_report = "medical_report"          # MLC / post-mortem
    fsl_report = "fsl_report"
    seizure_panchnama = "seizure_panchnama"
    arrest_memo = "arrest_memo"
    site_plan = "site_plan"
    call_detail_record = "call_detail_record"
    court_order = "court_order"
    annexure = "annexure"
    photo = "photo"
    other = "other"


class Artifact(BaseModel):
    """One logical section of a case-file bundle (page range within the whole
    document). `extracted` distinguishes artifacts deep-parsed into the Case
    JSON from those only catalogued (type + page range)."""
    id: str                                    # "D1", "D2", ...
    type: ArtifactType
    title: str | None = None                   # from index, e.g. "Statement of PW-3"
    page_start: int                            # 1-indexed, global bundle page
    page_end: int
    classification_confidence: float = 1.0
    extracted: bool = False


class Provenance(BaseModel):
    artifact_id: str | None = None             # which Artifact this came from
    page: int                                  # global bundle page (1-indexed)
    bbox: list[float] | None = Field(
        default=None, description="[x0, y0, x1, y1] in page coordinates"
    )


class ExtractedField(BaseModel):
    """A scalar value with provenance and confidence."""
    value: str
    confidence: float = 1.0
    source: Provenance | None = None

    @property
    def needs_review(self) -> bool:
        return self.confidence < CONFIDENCE_REVIEW_THRESHOLD


class ChargedSection(BaseModel):
    canonical_id: str                     # e.g. "ipc_420"
    raw_text: str                         # as it appeared on the document
    act: str                              # "ipc", "bns", "it_act", ...
    section: str                          # "420", "318(4)", "120B"
    read_with: list[str] = []             # canonical_ids, e.g. ["ipc_34"]
    cross_regime_equivalent: str | None = None   # ipc_420 <-> bns_318_4
    bailable: bool | None = None
    cognizable: bool | None = None
    compoundable: bool | None = None
    title: str | None = None
    punishment_max: str | None = None
    in_kb: bool = True                    # False => unresolved, must be flagged
    confidence: float = 1.0
    source: Provenance | None = None


class Accused(BaseModel):
    id: str                               # "A1", "A2", ...
    name: ExtractedField
    parentage: ExtractedField | None = None
    address: ExtractedField | None = None
    age: ExtractedField | None = None
    custody_status: CustodyStatus = CustodyStatus.unknown
    sections: list[ChargedSection] = []


class Witness(BaseModel):
    name: ExtractedField
    witness_type: str | None = None       # eyewitness / panch / medical / IO
    statement_page_ref: int | None = None


class NarrativeBlock(BaseModel):
    page: int
    text: str
    language: str = "en"                  # "en", "hi", "hi-en" (code-mixed)
    ocr_confidence: float = 1.0


class VerificationFlag(BaseModel):
    code: str                             # e.g. "REGIME_MISMATCH"
    severity: Severity
    detail: str


class NamedEntityMention(BaseModel):
    """A person name found anywhere in the document, tagged with whatever
    role/label text appeared near it -- free text (e.g. "Petitioner",
    "Advocate for Respondent No. 2", "Investigating Officer"), not a fixed
    enum, since real documents use role wording the rigid Accused/Witness/IO
    schema doesn't cover (petitioners, advocates, respondents, judges, ...).
    See app/pipeline/entities.py."""
    name: str
    role_label: str
    page: int | None = None
    excerpt: str | None = None            # surrounding text, as evidence
    confidence: float = 0.75


class FIRInfo(BaseModel):
    number: ExtractedField | None = None
    chargesheet_number: ExtractedField | None = None
    police_station: ExtractedField | None = None
    district: ExtractedField | None = None
    state: ExtractedField | None = None


class KeyDates(BaseModel):
    offence: date | None = None
    fir: date | None = None
    chargesheet_filed: date | None = None


class CaseJSON(BaseModel):
    """Top-level extraction output."""
    case_id: str
    extraction_version: str
    regime: Regime = Regime.UNKNOWN
    documents: list[Artifact] = []            # segmented artifacts (page ranges)
    fir: FIRInfo = FIRInfo()
    dates: KeyDates = KeyDates()
    court_name: ExtractedField | None = None
    investigating_officer: ExtractedField | None = None
    complainant: ExtractedField | None = None
    accused: list[Accused] = []
    witnesses: list[Witness] = []
    narrative_blocks: list[NarrativeBlock] = []
    property_items: list[ExtractedField] = []
    verification_flags: list[VerificationFlag] = []
    named_entities: list[NamedEntityMention] = []

    def fields_needing_review(self) -> list[str]:
        """Paths of low-confidence fields the review UI must surface."""
        out: list[str] = []
        for a in self.accused:
            if a.name.needs_review:
                out.append(f"accused[{a.id}].name")
            for s in a.sections:
                if s.confidence < CONFIDENCE_REVIEW_THRESHOLD or not s.in_kb:
                    out.append(f"accused[{a.id}].sections[{s.canonical_id}]")
        if self.fir.number and self.fir.number.needs_review:
            out.append("fir.number")
        return out


class IngredientScore(BaseModel):
    """One legal ingredient (element the prosecution must prove) scored
    against the case narrative. 'satisfied' is deliberately three-valued --
    an LLM forced into supported/unsupported on a genuinely unclear fact
    pattern is worse than one allowed to say so."""
    ingredient: str
    satisfied: str                        # "supported" | "unsupported" | "ambiguous"
    confidence: float
    rationale: str
    evidence_page: int | None = None
    evidence_excerpt: str | None = None


class SectionAnalysis(BaseModel):
    """Ingredient-satisfaction result for one charged section. accused_id is
    None for a case-level section -- one the LLM identified directly from
    the narrative rather than one resolved to a specific accused during
    /extract (the fallback path for documents where structural extraction
    found no accused/sections at all)."""
    accused_id: str | None = None
    canonical_id: str
    section_title: str | None = None
    overall: str = "unsupported"          # "supported" | "partially_supported" | "unsupported"
    ingredients: list[IngredientScore] = []
    source: str = "kb"                    # "kb" (curated statute_kb.json) | "csv" (IPC/BNS catalog)


class AnalysisResult(BaseModel):
    """Ingredient-satisfaction analysis of the case narrative against every
    applicable charged section's legal elements (app/pipeline/analysis.py).
    Sections are drawn from two sources: those already resolved per-accused
    during /extract, plus any the LLM identifies directly from the
    narrative -- the latter is what makes this work even when structural
    extraction (regex NER) found nothing usable, e.g. a garbled scan or a
    document that doesn't match the expected charge-sheet layout."""
    case_id: str
    status: str = "not_implemented"
    case_summary: str | None = None
    regime_note: str | None = None
    ingredient_scores: list[SectionAnalysis] = []
    needs_review: list[str] = []


class CaseProcessingResult(BaseModel):
    """Combined output of the full detect -> extract -> analyze pipeline run
    in one call (see /process-case). A UI surfacing only the final
    ingredient scores, with no visibility into what was actually detected,
    how much of the bundle got deep-extracted, or what still needs human
    review, looks like it's hiding its work rather than being transparent
    about it -- pages_total/pages_deep_extracted/processing_seconds and the
    full case (with its verification_flags and documents) are what let a UI
    show that context instead of just a bare answer."""
    document_id: str
    case: CaseJSON
    analysis: AnalysisResult
    pages_total: int
    pages_deep_extracted: int
    processing_seconds: dict[str, float]


class BailApplicationResult(BaseModel):
    """Stub contract for the bail-drafting stage: extract bail-relevant facts
    (custody status, bailable/cognizable, key dates -- already available on
    CaseJSON) and draft a bail application for the court. Establishes the
    /generate-bail-application API shape now; no real drafting logic yet --
    grounds and draft_text are placeholders for that future stage."""
    case_id: str
    status: str = "not_implemented"
    accused_id: str | None = None
    grounds: list[str] = []
    draft_text: str | None = None
