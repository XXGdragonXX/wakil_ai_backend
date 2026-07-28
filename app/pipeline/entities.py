"""
General name + role extraction, via LLM -- complements the narrow regex NER
(ner.py), which only recognizes specific literal patterns tied to the
charge-sheet template it was built against ("Accused No. X:", "Complainant:",
...) and silently has zero coverage for anything else a real document might
name: petitioners, respondents, advocates/counsel, judges, and so on. Given
the extracted narrative text, asks the model to list every person name it
finds along with whatever role/label text appeared near it, so a name isn't
dropped just because it doesn't fit the fixed Accused/Witness/IO schema.

Runs on every /extract call (not just as a fallback when regex NER comes up
empty) -- the rigid schema misses roles like "advocate" even on documents
where regex DOES find an accused, so this always adds coverage the
deterministic layer structurally can't. This is the one deliberate exception
to /extract's otherwise-deterministic, no-LLM design.
"""
from __future__ import annotations

import json
import os

from openai import OpenAI

from ..models import CaseJSON, NamedEntityMention

_OPENAI_MODEL = os.environ.get("OPENAI_ANALYSIS_MODEL", os.environ.get("OPENAI_MODEL", "gpt-5.4"))

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


_SYSTEM_PROMPT = (
    "You are reviewing an Indian legal document. Identify every person name "
    "mentioned in the text -- petitioners, respondents, complainants, "
    "accused, advocates/counsel, judges, investigating officers, witnesses, "
    "or anyone else named -- along with the role/label text found near "
    "that name (e.g. 'Petitioner', 'Advocate for Respondent No. 2', "
    "'Investigating Officer'). Use whatever role wording the document "
    "itself uses. If a name's role isn't clearly labeled, use your best "
    "judgment from context and say so plainly (e.g. 'unclear role, "
    "mentioned in witness list') rather than forcing it into a category "
    "the document doesn't support. Quote a short excerpt of the "
    "surrounding text as evidence, with its page number. Do not invent "
    "names not present in the text, and do not list the same person twice "
    "under different name spellings if they clearly refer to the same "
    "mention."
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "role_label": {"type": "string"},
                    "page": {"type": ["integer", "null"]},
                    "excerpt": {"type": ["string", "null"]},
                    "confidence": {"type": "number"},
                },
                "required": ["name", "role_label", "page", "excerpt", "confidence"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["entities"],
    "additionalProperties": False,
}


def _narrative_text(case: CaseJSON) -> str:
    return "\n\n".join(
        f"[Page {nb.page}]\n{nb.text}" for nb in case.narrative_blocks
    )


def extract_named_entities(case: CaseJSON) -> list[NamedEntityMention]:
    if not case.narrative_blocks:
        print("[entities] no narrative text available -- skipping")
        return []

    print(f"[entities] extracting named entities + roles from "
          f"{len(case.narrative_blocks)} narrative block(s)")
    try:
        response = _get_client().chat.completions.create(
            model=_OPENAI_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _narrative_text(case)},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "named_entities", "schema": _SCHEMA, "strict": True},
            },
        )
    except Exception as e:
        print(f"[entities] LLM call failed ({e}) -- returning no named entities")
        return []

    usage = response.usage
    print(f"[entities] responded (input_tokens={usage.prompt_tokens if usage else '?'}, "
          f"output_tokens={usage.completion_tokens if usage else '?'})")

    parsed = json.loads(response.choices[0].message.content)
    entities = [NamedEntityMention(**e) for e in parsed["entities"]]
    print(f"[entities] found {len(entities)} named entit{'y' if len(entities) == 1 else 'ies'}: "
          f"{[(e.name, e.role_label) for e in entities]}")
    return entities
