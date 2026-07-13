"""
Parser for messy Indian statute citations as they appear on charge sheets.

Handles inputs like:
    "u/s 341, 323, 504, 506 r/w 34 IPC"
    "420 and 406 r/w 34 of the Indian Penal Code"
    "379/411 IPC"
    "S. 66-C of the IT Act, 2000"
    "318(4) BNS"
    "u/s 302 IPC r/w 120-B"
    "u/s 8(c) r/w 20(b)(ii)(C) NDPS Act"

Output: a list of ParsedSection objects, each a substantive section with its
"read with" companions attached, an act identifier, and a canonical_id that
keys into the statute knowledge base.

Design notes
------------
- "A, B r/w C" legally means each of A and B is read with C, so C is attached
  as a companion to every substantive section on the left, not emitted as an
  independent charge.
- Act scoping: sections are attributed to the nearest act mention that FOLLOWS
  them in the string ("420, 406 IPC & 66C IT Act" -> {420,406}=IPC, {66C}=IT).
  If no act is mentioned anywhere, `default_act` applies.
- This module is deliberately dependency-free and deterministic. It is the
  normalization backbone; ML never touches it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Act alias table. Order matters for overlapping aliases (longest first).
# ---------------------------------------------------------------------------
ACT_ALIASES: list[tuple[str, str]] = [
    (r"bharatiya\s+nyaya\s+sanhita|b\.?\s*n\.?\s*s\.?", "bns"),
    (r"bharatiya\s+nagarik\s+suraksha\s+sanhita|bnss", "bnss"),
    (r"bharatiya\s+sakshya\s+adhiniyam|bsa", "bsa"),
    (r"indian\s+penal\s+code|i\.?\s*p\.?\s*c\.?", "ipc"),
    (r"code\s+of\s+criminal\s+procedure|cr\.?\s*p\.?\s*c\.?", "crpc"),
    (r"indian\s+evidence\s+act|evidence\s+act", "iea"),
    (r"information\s+technology\s+act|i\.?\s*t\.?\s+act", "it_act"),
    (r"n\.?\s*d\.?\s*p\.?\s*s\.?\s*(?:act)?", "ndps"),
    (r"arms\s+act", "arms_act"),
    (r"pocso\s*(?:act)?", "pocso"),
    (r"prevention\s+of\s+corruption\s+act|p\.?\s*c\.?\s+act", "pc_act"),
    (r"motor\s+vehicles?\s+act|m\.?\s*v\.?\s+act", "mv_act"),
    (r"sc\s*/\s*st\s*(?:\(?poa\)?)?\s*act|scheduled\s+castes?", "scst_act"),
    (r"maharashtra\s+police\s+act|bombay\s+police\s+act", "mah_police_act"),
]

# "read with" separators
_RW_SPLIT = re.compile(r"\br\s*[/.]?\s*w\.?\b|\bread\s+with\b", re.IGNORECASE)

# A single section token: 302, 120-B, 318(4), 66C, 8(c), 20(b)(ii)(C), 34
_SECTION_TOKEN = re.compile(
    r"\b(\d{1,4})\s*-?\s*([A-Za-z])?((?:\s*\([0-9A-Za-z]{1,4}\))*)"
)

# Noise to strip before tokenizing
_NOISE = re.compile(
    r"\bu\s*/\s*s\.?\b|\bunder\s+sections?\b|\bunder\s+sec\.?\b"
    r"|\bsections?\b|\bsec\.?\b|\bs\.\s|\bof\s+the\b|\bof\b|\bthe\b|\band\b|&",
    re.IGNORECASE,
)

# Years attached to act names ("IT Act, 2000") — drop so 2000 isn't a section
_ACT_YEAR = re.compile(r",?\s*\b(18|19|20)\d{2}\b")


@dataclass
class ParsedSection:
    act: str                      # canonical act id, e.g. "ipc"
    section: str                  # normalized section, e.g. "120B", "318(4)"
    read_with: list[str] = field(default_factory=list)  # canonical_ids
    raw_text: str = ""            # the original substring, for provenance

    @property
    def canonical_id(self) -> str:
        return make_canonical_id(self.act, self.section)


def make_canonical_id(act: str, section: str) -> str:
    """ 'ipc', '120B' -> 'ipc_120b' ; 'bns', '318(4)' -> 'bns_318_4' """
    s = section.lower().replace("(", "_").replace(")", "")
    return f"{act}_{s}"


def _normalize_token(match: re.Match) -> str:
    num, letter, subs = match.group(1), match.group(2), match.group(3)
    out = num + (letter.upper() if letter else "")
    if subs:
        out += re.sub(r"\s+", "", subs)
    return out


def _find_act_spans(text: str) -> list[tuple[int, int, str]]:
    """Return (start, end, act_id) for every act mention, sorted by position."""
    spans = []
    for pattern, act_id in ACT_ALIASES:
        for m in re.finditer(pattern, text, re.IGNORECASE):
            spans.append((m.start(), m.end(), act_id))
    # Longest-match wins on overlap: sort by start, then longer span first
    spans.sort(key=lambda t: (t[0], -(t[1] - t[0])))
    dedup, covered_until = [], -1
    for start, end, act_id in spans:
        if start >= covered_until:
            dedup.append((start, end, act_id))
            covered_until = end
    return dedup


def _blank_act_mentions(text: str) -> str:
    """Replace act mentions with '|' so they act as chunk boundaries."""
    for pattern, _ in ACT_ALIASES:
        text = re.sub(pattern, "|", text, flags=re.IGNORECASE)
    return text


def _extract_tokens(fragment: str) -> list[str]:
    fragment = _NOISE.sub(" ", fragment)
    return [_normalize_token(m) for m in _SECTION_TOKEN.finditer(fragment)]


def parse_sections(raw: str, default_act: str = "ipc") -> list[ParsedSection]:
    """
    Parse a citation string into substantive sections with read-with companions.
    """
    if not raw or not raw.strip():
        return []
    text = _ACT_YEAR.sub(" ", raw.strip())

    act_spans = _find_act_spans(text)

    # Build chunks: text between act mentions, each scoped to the act that
    # FOLLOWS it ("420, 406 IPC & 66C IT Act" -> {420,406}=ipc, {66C}=it_act).
    # Text after the final act mention inherits that act.
    chunks: list[tuple[str, str]] = []
    prev_end = 0
    for start, end, act_id in act_spans:
        chunks.append((text[prev_end:start], act_id))
        prev_end = end
    if act_spans:
        trailing_act = act_spans[-1][2]
    else:
        trailing_act = default_act
    chunks.append((text[prev_end:], trailing_act))

    results: list[ParsedSection] = []
    prev_chunk_results: list[ParsedSection] = []
    for chunk, chunk_act in chunks:
        if not chunk.strip():
            continue

        # "302 IPC r/w 120-B": the act mention splits the r/w group into the
        # next chunk. A chunk that BEGINS with an r/w separator is a companion
        # group for the previous chunk's sections, not new substantive charges.
        leading_rw = _RW_SPLIT.match(chunk.strip())
        if leading_rw and prev_chunk_results:
            companions = _extract_tokens(chunk)
            for p in prev_chunk_results:
                p.read_with.extend(
                    make_canonical_id(chunk_act, c) for c in companions)
            continue

        rw_parts = _RW_SPLIT.split(chunk)
        substantive = _extract_tokens(rw_parts[0])
        companions = []
        for part in rw_parts[1:]:
            companions.extend(_extract_tokens(part))

        if not substantive and companions:
            # Whole chunk was "r/w X" with nothing before it in the string
            # (malformed): treat companions as substantive, don't drop them.
            substantive, companions = companions, []

        companion_ids = [make_canonical_id(chunk_act, c) for c in companions]
        chunk_results = [
            ParsedSection(
                act=chunk_act,
                section=sec,
                read_with=list(companion_ids),
                raw_text=chunk.strip(),
            )
            for sec in substantive
        ]
        results.extend(chunk_results)
        if chunk_results:
            prev_chunk_results = chunk_results

    # De-duplicate while preserving order
    seen, deduped = set(), []
    for p in results:
        key = (p.canonical_id, tuple(p.read_with))
        if key not in seen:
            seen.add(key)
            deduped.append(p)
    return deduped
