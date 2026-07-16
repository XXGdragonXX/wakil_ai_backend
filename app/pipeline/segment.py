"""
Stage 1b — Bundle segmentation. A real case file is 400-500+ pages spanning
~14 artifact types (index, FIR, charge sheet, witness statements, medical/FSL
reports, panchnamas, ...). This stage splits the bundle into logical
Artifacts (type + page range) so downstream extraction can be SCOPED to the
relevant artifacts (FIR + charge sheet) instead of running one polluted NER
pass over everything.

Hybrid strategy: an Index page (if present) gives reliable page ranges --
artifact ordering varies between files, so the index is the trustworthy
ordering source. A per-page header/keyword classifier verifies the index and
is the fallback when no parseable index exists.

v0 = deterministic keyword/header signatures, same low-trust-baseline
philosophy as the regex NER. v1 = a visual/layout page classifier or a cheap
per-page LLM call (Bedrock Haiku), swapped behind classify_page.
"""
from __future__ import annotations

import re

from ..models import Artifact, ArtifactType
from .preprocess import PageBundle

# Header/keyword signatures per artifact type. First match wins by the order
# here, so more specific types are listed before generic ones (e.g. charge
# sheet before court_order, since both mention a court).
ARTIFACT_SIGNATURES: list[tuple[ArtifactType, list[str]]] = [
    (ArtifactType.index, [r"\bINDEX\b", r"LIST\s+OF\s+DOCUMENTS"]),
    # charge_sheet before fir: a charge sheet carries an "F.I.R. No." field, so
    # it must be matched by its own title first. A true FIR document is titled
    # "FIRST INFORMATION REPORT" (a bare "F.I.R. No." mention is not enough).
    (ArtifactType.charge_sheet, [
        r"FINAL\s+REPORT", r"CHARGE\s*SHEET", r"under\s+section\s+173",
        r"under\s+section\s+193", r"FORM\s+IF-5",
    ]),
    (ArtifactType.fir, [r"FIRST\s+INFORMATION\s+REPORT"]),
    # NOTE: a bare "PW-1" is deliberately NOT a signature -- it fires on a
    # charge sheet's own witness LIST. A real statement starts "STATEMENT OF
    # <name> ... recorded u/s 161".
    (ArtifactType.witness_statement, [
        r"STATEMENT\s+OF\s+(?:SHRI|SMT|PW|WITNESS)", r"u/s\s*161",
        r"under\s+section\s+161",
    ]),
    (ArtifactType.medical_report, [
        r"POST[-\s]?MORTEM", r"MEDICO[-\s]?LEGAL", r"\bMLC\b", r"AUTOPSY",
    ]),
    (ArtifactType.fsl_report, [
        r"FORENSIC\s+SCIENCE\s+LAB", r"\bFSL\b", r"CHEMICAL\s+ANALYSIS",
    ]),
    (ArtifactType.arrest_memo, [r"ARREST\s+MEMO", r"MEMO\s+OF\s+ARREST"]),
    # site_plan before seizure_panchnama: a "Spot Panchnama" (scene sketch) is a
    # site plan, and its "PANCHNAMA" would otherwise be grabbed as a seizure.
    (ArtifactType.site_plan, [r"SITE\s+PLAN", r"SPOT\s+PANCH", r"SCENE\s+OF\s+(?:CRIME|OFFENCE)"]),
    (ArtifactType.seizure_panchnama, [r"SEIZURE\s+(?:MEMO|PANCH)", r"\bPANCHNAMA\b"]),
    (ArtifactType.call_detail_record, [r"CALL\s+DETAIL", r"\bCDR\b"]),
    (ArtifactType.case_diary, [r"CASE\s+DIARY", r"\bCD\s+No"]),
    (ArtifactType.court_order, [r"\bORDER\b", r"BEFORE\s+THE\s+HON"]),
    (ArtifactType.annexure, [r"\bANNEXURE\b", r"\bEXHIBIT\b"]),
]

# Below this many non-whitespace chars, a page is treated as image-only
# (photo / blank scan) rather than a text document.
_MIN_TEXT_CHARS = 15

# Maps index-entry description keywords to artifact types.
_INDEX_DESC_TO_TYPE: list[tuple[str, ArtifactType]] = [
    (r"\bindex\b", ArtifactType.index),
    (r"first\s+information|\bfir\b", ArtifactType.fir),
    (r"charge\s*sheet|final\s+report", ArtifactType.charge_sheet),
    (r"case\s+diary", ArtifactType.case_diary),
    (r"statement|witness|\bpw\b", ArtifactType.witness_statement),
    (r"post.?mortem|medico|medical|mlc|autopsy", ArtifactType.medical_report),
    (r"forensic|\bfsl\b", ArtifactType.fsl_report),
    (r"seizure|panchnama", ArtifactType.seizure_panchnama),
    (r"arrest", ArtifactType.arrest_memo),
    (r"site\s+plan|spot", ArtifactType.site_plan),
    (r"call\s+detail|\bcdr\b", ArtifactType.call_detail_record),
    (r"\border\b", ArtifactType.court_order),
    (r"photo", ArtifactType.photo),
    (r"annexure|exhibit", ArtifactType.annexure),
]

# Index entry line: "<description> .... <start>[-<end>]"
_INDEX_ENTRY = re.compile(
    r"^\s*(?:\d+[.)]\s*)?(?P<desc>.+?)\s*[.\s]{2,}\s*(?P<start>\d+)"
    r"(?:\s*[-–to]+\s*(?P<end>\d+))?\s*$",
    re.MULTILINE,
)


def classify_page(text: str) -> tuple[ArtifactType, float]:
    """Classify a single page's text into an ArtifactType. Returns
    (type, confidence). Near-empty pages are treated as photo/blank."""
    if len(text.strip()) < _MIN_TEXT_CHARS:
        return ArtifactType.photo, 0.5

    head = text[:600]  # signatures live in the header region
    for artifact_type, patterns in ARTIFACT_SIGNATURES:
        for pat in patterns:
            if re.search(pat, head, re.IGNORECASE):
                return artifact_type, 0.9
    return ArtifactType.other, 0.3


def _desc_to_type(desc: str) -> ArtifactType:
    for pat, artifact_type in _INDEX_DESC_TO_TYPE:
        if re.search(pat, desc, re.IGNORECASE):
            return artifact_type
    return ArtifactType.other


def parse_index(text: str) -> list[tuple[str, ArtifactType, int, int]]:
    """Parse an index/table-of-contents page into (title, type, start, end)
    tuples. Returns [] if nothing parseable is found."""
    entries: list[tuple[str, ArtifactType, int, int]] = []
    for m in _INDEX_ENTRY.finditer(text):
        desc = m.group("desc").strip()
        # Skip the index's own header row ("Description ... Pages")
        if re.fullmatch(r"(?i)(sr\.?|no\.?|description|particulars|pages?)+", desc.replace(" ", "")):
            continue
        start = int(m.group("start"))
        end = int(m.group("end")) if m.group("end") else start
        if end < start:
            continue
        entries.append((desc, _desc_to_type(desc), start, end))
    return entries


def _from_index(bundle: PageBundle, index_page: int,
                entries: list[tuple[str, ArtifactType, int, int]]) -> list[Artifact]:
    n_pages = len(bundle.pages)
    artifacts: list[Artifact] = [
        Artifact(id="D1", type=ArtifactType.index, title="Index",
                 page_start=index_page, page_end=index_page,
                 classification_confidence=0.9)
    ]
    for i, (title, atype, start, end) in enumerate(entries, start=2):
        start = max(1, min(start, n_pages))
        end = max(start, min(end, n_pages))
        # Confidence = does the first page's own classification agree?
        page_type, _ = classify_page(bundle.pages[start - 1])
        agree = page_type == atype
        artifacts.append(Artifact(
            id=f"D{i}", type=atype, title=title,
            page_start=start, page_end=end,
            classification_confidence=0.9 if agree else 0.5,
        ))
    return artifacts


def _from_classification(bundle: PageBundle) -> list[Artifact]:
    """Fallback (no parseable index): a new artifact begins only on a page
    with a STRONG document-start header; weaker/`other`/`photo` pages are
    treated as continuations of the current artifact. This keeps multi-page
    documents (e.g. a charge sheet whose page 2 lists witnesses) intact
    rather than splitting on incidental keywords."""
    artifacts: list[Artifact] = []
    cur_type: ArtifactType | None = None
    cur_start = 1
    cur_conf = 0.3

    def close(end: int):
        artifacts.append(Artifact(
            id=f"D{len(artifacts) + 1}", type=cur_type or ArtifactType.other,
            page_start=cur_start, page_end=end, classification_confidence=cur_conf,
        ))

    for i, page in enumerate(bundle.pages, start=1):
        ptype, pconf = classify_page(page)
        strong = pconf >= 0.9
        if cur_type is None:
            cur_type = ptype if strong else ArtifactType.other
            cur_start, cur_conf = i, pconf
        elif strong and ptype != cur_type:
            close(i - 1)
            cur_type, cur_start, cur_conf = ptype, i, pconf
        # otherwise: continuation of the current artifact
    if bundle.pages:
        close(len(bundle.pages))
    return artifacts


def segment(bundle: PageBundle) -> list[Artifact]:
    """Split a bundle into logical Artifacts. Index-driven when an index page
    is found and parseable, else per-page classification."""
    index_page = next(
        (i + 1 for i, p in enumerate(bundle.pages)
         if classify_page(p)[0] == ArtifactType.index),
        None,
    )
    entries = parse_index(bundle.pages[index_page - 1]) if index_page else []

    if index_page and entries:
        artifacts = _from_index(bundle, index_page, entries)
        source = "index"
    else:
        artifacts = _from_classification(bundle)
        source = "classification"

    summary = ", ".join(f"{a.type.value} p{a.page_start}-{a.page_end}" for a in artifacts)
    print(f"[segment] {len(artifacts)} artifacts via {source}: {summary}")
    return artifacts
