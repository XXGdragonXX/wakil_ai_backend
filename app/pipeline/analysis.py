"""
Stage: case analysis -- the real logic behind /analyze.

Two-step flow per case:

1. Propose (_propose_sections): one LLM call reads the raw narrative text
   directly and identifies which IPC/BNS sections plausibly apply, even
   when structural extraction (regex NER during /extract) found no
   accused/sections at all -- e.g. a garbled scan, or a document whose
   layout doesn't match the expected charge-sheet format. This is what
   makes analysis produce something useful on documents the deterministic
   pipeline fails on, instead of just returning "nothing to analyze".

2. Ground + score (_score_section): every section to be analyzed -- both
   ones already resolved per-accused during /extract, and ones proposed in
   step 1 -- gets grounded in the actual statute text before scoring:
   curated ingredients from statute_kb.json when available (human-verified,
   preferred), else title/punishment/description from the full IPC (444) /
   BNS (358) CSV catalogs via statute_lookup.py. One LLM call per section
   scores the narrative against that grounded text, so the model is
   checked against the actual statute language rather than its own
   memory -- and can derive ingredients live from the CSV description when
   no curated list exists, which is what generalizes coverage from the 33
   curated sections to (in principle) all ~800.
"""
from __future__ import annotations

import json
import os

from openai import OpenAI

from ..models import AnalysisResult, CaseJSON, IngredientScore, SectionAnalysis
from ..section_parser import make_canonical_id
from ..statute_kb import load_kb
from ..statute_lookup import lookup_section

_OPENAI_MODEL = os.environ.get("OPENAI_ANALYSIS_MODEL", os.environ.get("OPENAI_MODEL", "gpt-5.4"))

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def _narrative_text(case: CaseJSON) -> str:
    return "\n\n".join(
        f"[Page {nb.page}]\n{nb.text}" for nb in case.narrative_blocks
    ) or "(no narrative text extracted)"


# --- Step 1: propose sections directly from the narrative -----------------

_PROPOSAL_SYSTEM_PROMPT = (
    "You are a legal analyst reviewing an Indian criminal case file. "
    "Automated extraction from a scanned document is imperfect, so the "
    "structured fields provided may be incomplete or wrong -- read the raw "
    "narrative text directly and identify which Indian Penal Code (IPC) or "
    "Bharatiya Nyaya Sanhita (BNS) sections most plausibly apply to the "
    "facts described, even if no section number is explicitly cited. Use "
    "IPC if the offence predates 1 July 2024, BNS if on/after; if the date "
    "is unclear, propose the equivalent sections under both regimes and "
    "explain that in regime_note. Only propose sections plausibly supported "
    "by the narrative -- do not pad the list. If the narrative is too "
    "sparse or garbled to identify anything, return an empty list and say "
    "so in case_summary."
)

_PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {
        "case_summary": {"type": "string"},
        "regime_note": {"type": "string"},
        "proposed_sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "act": {"type": "string", "enum": ["ipc", "bns"]},
                    "section": {"type": "string"},
                },
                "required": ["act", "section"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["case_summary", "regime_note", "proposed_sections"],
    "additionalProperties": False,
}


def _build_proposal_prompt(case: CaseJSON) -> str:
    existing = ", ".join(
        s.canonical_id for a in case.accused for s in a.sections
    ) or "(none resolved)"
    fir = case.fir
    meta = (
        f"FIR number: {fir.number.value if fir.number else 'unknown'}\n"
        f"Police station: {fir.police_station.value if fir.police_station else 'unknown'}\n"
        f"District / State: {fir.district.value if fir.district else 'unknown'} / "
        f"{fir.state.value if fir.state else 'unknown'}\n"
        f"Offence date: {case.dates.offence or 'unknown'}\n"
        f"Already-resolved sections: {existing}\n"
    )
    return f"CASE METADATA:\n{meta}\nNARRATIVE TEXT:\n{_narrative_text(case)}"


def _propose_sections(case: CaseJSON) -> tuple[list[tuple[str, str]], str | None, str | None]:
    try:
        response = _get_client().chat.completions.create(
            model=_OPENAI_MODEL,
            messages=[
                {"role": "system", "content": _PROPOSAL_SYSTEM_PROMPT},
                {"role": "user", "content": _build_proposal_prompt(case)},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "section_proposal", "schema": _PROPOSAL_SCHEMA, "strict": True},
            },
        )
    except Exception as e:
        print(f"[analysis] section-proposal call failed ({e}) -- "
              f"continuing with only already-resolved sections")
        return [], None, None

    parsed = json.loads(response.choices[0].message.content)
    proposed = [(s["act"], s["section"]) for s in parsed["proposed_sections"]]
    print(f"[analysis] proposed {len(proposed)} section(s) from narrative: {proposed}")
    return proposed, parsed.get("case_summary"), parsed.get("regime_note")


# --- Ground a section in curated KB or CSV catalog text --------------------

def _reference_for(act: str, section: str, canonical_id: str) -> dict | None:
    """Curated statute_kb.json ingredients when available (human-verified,
    preferred); otherwise raw title/punishment/description from the full
    IPC/BNS CSV catalog. None if neither source covers this section."""
    kb_entry = load_kb().get(canonical_id)
    if kb_entry and kb_entry.get("ingredients"):
        return {
            "source": "kb",
            "title": kb_entry.get("title"),
            "punishment": kb_entry.get("punishment_max"),
            "ingredients": kb_entry["ingredients"],
            "description": None,
        }
    csv_entry = lookup_section(act, section)
    if csv_entry and csv_entry["description"]:
        # No description means nothing to ground a scoring call against --
        # some CSV rows are missing it (blank cells); treat like "not found"
        # rather than sending the LLM an empty prompt.
        return {
            "source": "csv",
            "title": csv_entry["title"] or canonical_id,
            "punishment": csv_entry["punishment"] or "unspecified",
            "ingredients": None,
            "description": csv_entry["description"],
        }
    return None


# --- Step 2: ground + score one section -----------------------------------

_SCORING_SYSTEM_PROMPT = (
    "You are a legal analyst reviewing an Indian criminal case file. You "
    "are given one charged section's reference material and the case "
    "narrative. If a curated ingredient list is provided, score exactly "
    "those ingredients. Otherwise, first derive the legal ingredients -- "
    "the elements the prosecution must prove -- from the official section "
    "description yourself, then score each one. For every ingredient, "
    "judge whether the narrative supports it ('supported'), contradicts or "
    "omits it ('unsupported'), or the facts genuinely do not settle the "
    "question ('ambiguous' -- use this rather than forcing an answer when "
    "unclear). Never fabricate facts not present in the narrative. Quote "
    "the exact supporting or contradicting text as evidence_excerpt with "
    "its page number when one exists; use null for both otherwise."
)

_SCORING_SCHEMA = {
    "type": "object",
    "properties": {
        "overall": {
            "type": "string",
            "enum": ["supported", "partially_supported", "unsupported"],
        },
        "ingredients": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ingredient": {"type": "string"},
                    "satisfied": {
                        "type": "string",
                        "enum": ["supported", "unsupported", "ambiguous"],
                    },
                    "confidence": {"type": "number"},
                    "rationale": {"type": "string"},
                    "evidence_page": {"type": ["integer", "null"]},
                    "evidence_excerpt": {"type": ["string", "null"]},
                },
                "required": [
                    "ingredient", "satisfied", "confidence",
                    "rationale", "evidence_page", "evidence_excerpt",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": ["overall", "ingredients"],
    "additionalProperties": False,
}


def _build_scoring_prompt(case: CaseJSON, canonical_id: str, ref: dict) -> str:
    if ref["ingredients"]:
        section_text = (
            f"Section {canonical_id} -- {ref['title']} (punishment: {ref['punishment']})\n"
            f"Curated ingredients to score:\n"
            + "\n".join(f"  - {i}" for i in ref["ingredients"])
        )
    else:
        section_text = (
            f"Section {canonical_id} -- {ref['title']} (punishment: {ref['punishment']})\n"
            f"Official description:\n{ref['description']}"
        )
    return f"CASE NARRATIVE:\n{_narrative_text(case)}\n\nCHARGED SECTION:\n{section_text}"


def _score_section(case: CaseJSON, canonical_id: str, ref: dict,
                   accused_id: str | None) -> SectionAnalysis | None:
    print(f"[analysis] scoring {canonical_id} (source={ref['source']}, "
          f"accused={accused_id or 'case-level'})")
    try:
        response = _get_client().chat.completions.create(
            model=_OPENAI_MODEL,
            messages=[
                {"role": "system", "content": _SCORING_SYSTEM_PROMPT},
                {"role": "user", "content": _build_scoring_prompt(case, canonical_id, ref)},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "section_score", "schema": _SCORING_SCHEMA, "strict": True},
            },
        )
    except Exception as e:
        print(f"[analysis] {canonical_id}: LLM call failed ({e}) -- skipping")
        return None

    usage = response.usage
    print(f"[analysis] {canonical_id}: responded "
          f"(input_tokens={usage.prompt_tokens if usage else '?'}, "
          f"output_tokens={usage.completion_tokens if usage else '?'})")

    parsed = json.loads(response.choices[0].message.content)
    return SectionAnalysis(
        accused_id=accused_id,
        canonical_id=canonical_id,
        section_title=ref["title"],
        overall=parsed["overall"],
        ingredients=[IngredientScore(**ing) for ing in parsed["ingredients"]],
        source=ref["source"],
    )


# --- Orchestration ----------------------------------------------------------

def run_case_analysis(case: CaseJSON) -> AnalysisResult:
    proposed, case_summary, regime_note = _propose_sections(case)

    scores: list[SectionAnalysis] = []
    covered: set[str] = set()

    # Sections already resolved per-accused during /extract.
    for accused in case.accused:
        for section in accused.sections:
            if section.canonical_id in covered:
                continue
            ref = _reference_for(section.act, section.section, section.canonical_id)
            if ref is None:
                print(f"[analysis] {section.canonical_id}: no KB or CSV "
                      f"reference found -- skipping")
                continue
            score = _score_section(case, section.canonical_id, ref, accused_id=accused.id)
            if score:
                scores.append(score)
                covered.add(section.canonical_id)

    # Sections the LLM identified directly from the narrative that aren't
    # already covered -- the fallback path for weak/failed structural
    # extraction (see module docstring).
    for act, section in proposed:
        canonical_id = make_canonical_id(act, section)
        if canonical_id in covered:
            continue
        ref = _reference_for(act, section, canonical_id)
        if ref is None:
            print(f"[analysis] proposed {canonical_id}: no KB or CSV "
                  f"reference found -- skipping")
            continue
        score = _score_section(case, canonical_id, ref, accused_id=None)
        if score:
            scores.append(score)
            covered.add(canonical_id)

    needs_review = case.fields_needing_review()
    status = "completed" if scores else "no_sections_identified"
    kb_count = sum(1 for s in scores if s.source == "kb")
    csv_count = sum(1 for s in scores if s.source == "csv")
    print(f"[analysis] done: {len(scores)} section(s) scored "
          f"({kb_count} from curated KB, {csv_count} from IPC/BNS CSV catalog), "
          f"{len(needs_review)} field(s) flagged for review")
    return AnalysisResult(
        case_id=case.case_id, status=status, case_summary=case_summary,
        regime_note=regime_note, ingredient_scores=scores, needs_review=needs_review,
    )
