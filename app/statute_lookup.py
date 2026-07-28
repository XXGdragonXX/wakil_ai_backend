"""
Pandas-backed lookup over the full IPC (444 sections) and BNS (358 sections)
catalogs -- ipc_sections.csv / bns_sections_clean.csv. Broader coverage than
the curated 33-entry app/data/statute_kb.json (which has richer,
human-verified ingredients/bailable/cognizable/compoundable data for the
sections it covers, and stays the preferred source when available).

Used by app/pipeline/analysis.py to ground LLM-proposed sections in the
actual statute text -- title, punishment, description -- instead of relying
on the model's unverified memory of what a section says. Neither CSV has
subsection granularity (no "318(4)", just whole sections), so lookups are
by base section number/letter-suffix only (e.g. "420", "121A").
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

_IPC_CSV = Path(__file__).parent.parent / "ipc_sections.csv"
_BNS_CSV = Path(__file__).parent.parent / "bns_sections_clean (1).csv"

# Matches the base section token ("420", "121A", "171-I") off the front of
# a ChargedSection.section string that may carry a subsection suffix the
# CSVs don't have ("318(4)" -> "318").
_BASE_SECTION = re.compile(r"^\s*(\d+[A-Za-z]*)")


def _base_section_number(section: str) -> str:
    m = _BASE_SECTION.match(section)
    return (m.group(1) if m else section).upper()


@lru_cache(maxsize=1)
def _ipc_df() -> pd.DataFrame:
    df = pd.read_csv(_IPC_CSV)
    df["_key"] = df["Section"].str.replace("IPC_", "", regex=False).str.upper()
    return df


@lru_cache(maxsize=1)
def _bns_df() -> pd.DataFrame:
    df = pd.read_csv(_BNS_CSV)
    df["_key"] = df["Section"].astype(str).str.upper()
    return df


def _cell(row: "pd.Series", col: str) -> str | None:
    """pandas represents a blank CSV cell as NaN (a float), which fails
    pydantic's `str | None` validation -- NaN is not None. Normalize here so
    every caller gets a real None instead of crashing downstream."""
    value = row[col]
    return None if pd.isna(value) else str(value)


def lookup_section(act: str, section: str) -> dict | None:
    """act: 'ipc' or 'bns'. section: as it appears on a ChargedSection, e.g.
    '420', '121A', '318(4)' (subsection is dropped -- CSVs have no
    subsection granularity). Returns {title, punishment, description} from
    the official catalog, or None if that act/section isn't covered."""
    key = _base_section_number(section)
    if act == "ipc":
        df = _ipc_df()
        match = df[df["_key"] == key]
        if match.empty:
            return None
        row = match.iloc[0]
        return {
            "title": _cell(row, "Offense"),
            "punishment": _cell(row, "Punishment"),
            "description": _cell(row, "Description"),
        }
    if act == "bns":
        df = _bns_df()
        match = df[df["_key"] == key]
        if match.empty:
            return None
        row = match.iloc[0]
        return {
            "title": _cell(row, "Title"),
            "punishment": _cell(row, "Punishment"),
            "description": _cell(row, "Description"),
        }
    return None
