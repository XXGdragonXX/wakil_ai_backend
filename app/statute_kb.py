"""Statute knowledge base: loads Bare Acts metadata and enriches parsed sections."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .models import ChargedSection, Provenance
from .section_parser import ParsedSection

KB_PATH = Path(__file__).parent / "data" / "statute_kb.json"


@lru_cache(maxsize=1)
def load_kb() -> dict:
    with open(KB_PATH, encoding="utf-8") as f:
        kb = json.load(f)
    kb.pop("_comment", None)
    return kb


def enrich(parsed: ParsedSection, confidence: float = 1.0,
           source: Provenance | None = None) -> ChargedSection:
    """Resolve a ParsedSection against the KB into a ChargedSection.

    Unresolved sections are NOT dropped — they are emitted with in_kb=False so
    the verification stage flags them for human review. Silently dropping a
    charged section is the one unforgivable failure mode of this pipeline.
    """
    kb = load_kb()
    entry = kb.get(parsed.canonical_id)
    if entry is None:
        return ChargedSection(
            canonical_id=parsed.canonical_id,
            raw_text=parsed.raw_text,
            act=parsed.act,
            section=parsed.section,
            read_with=parsed.read_with,
            in_kb=False,
            confidence=confidence,
            source=source,
        )
    return ChargedSection(
        canonical_id=parsed.canonical_id,
        raw_text=parsed.raw_text,
        act=parsed.act,
        section=parsed.section,
        read_with=parsed.read_with,
        cross_regime_equivalent=entry.get("cross_regime_equivalent"),
        bailable=entry.get("bailable"),
        cognizable=entry.get("cognizable"),
        compoundable=entry.get("compoundable"),
        title=entry.get("title"),
        punishment_max=entry.get("punishment_max"),
        in_kb=True,
        confidence=confidence,
        source=source,
    )


def ingredients_for(canonical_id: str) -> list[str]:
    entry = load_kb().get(canonical_id) or {}
    return entry.get("ingredients", [])


def sanction_required(canonical_id: str) -> bool:
    entry = load_kb().get(canonical_id) or {}
    return bool(entry.get("sanction_required", False))


def needs_legal_review(canonical_id: str) -> bool:
    """True if this entry was populated from general knowledge, not yet
    verified against a Bare Acts text (see app/data/statute_kb.json)."""
    entry = load_kb().get(canonical_id) or {}
    return bool(entry.get("needs_legal_review", False))
