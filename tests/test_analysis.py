import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.pipeline.analysis as analysis_module  # noqa: E402
from app.models import (  # noqa: E402
    Accused, CaseJSON, ChargedSection, ExtractedField, NarrativeBlock,
)


def _case(sections: list[ChargedSection] | None = None) -> CaseJSON:
    accused = [Accused(id="A1", name=ExtractedField(value="Test Accused"),
                       sections=sections)] if sections is not None else []
    return CaseJSON(
        case_id="case-1",
        extraction_version="test",
        accused=accused,
        narrative_blocks=[NarrativeBlock(page=1, text="The complainant states the accused induced him "
                                                       "to part with money by false representations.")],
    )


def _fake_client(propose_payload: dict, score_payload: dict):
    """Dispatches on the response_format schema name, since propose and
    score calls use different schemas -- mirrors the real two-step flow."""
    calls = {"propose": 0, "score": 0}

    def create(**kwargs):
        name = kwargs["response_format"]["json_schema"]["name"]
        if name == "section_proposal":
            calls["propose"] += 1
            payload = propose_payload
        else:
            calls["score"] += 1
            payload = score_payload
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


_EMPTY_PROPOSAL = {"case_summary": "n/a", "regime_note": "n/a", "proposed_sections": []}
_GENERIC_SCORE = {
    "overall": "partially_supported",
    "ingredients": [{
        "ingredient": "Deception of a person",
        "satisfied": "supported",
        "confidence": 0.8,
        "rationale": "Narrative describes false representations.",
        "evidence_page": 1,
        "evidence_excerpt": "induced him to part with money by false representations",
    }],
}


class TestRunCaseAnalysis:
    def test_scores_existing_kb_section(self, monkeypatch):
        case = _case([ChargedSection(canonical_id="ipc_420", raw_text="420 IPC", act="ipc",
                                     section="420", title="Cheating", in_kb=True)])
        client, calls = _fake_client(_EMPTY_PROPOSAL, _GENERIC_SCORE)
        monkeypatch.setattr(analysis_module, "_get_client", lambda: client)

        result = analysis_module.run_case_analysis(case)

        assert result.status == "completed"
        assert calls == {"propose": 1, "score": 1}
        section = result.ingredient_scores[0]
        assert section.accused_id == "A1"
        assert section.canonical_id == "ipc_420"
        assert section.source == "kb"
        assert section.ingredients[0].satisfied == "supported"

    def test_proposes_section_when_none_resolved(self, monkeypatch):
        # No accused/sections at all -- the real-world failure mode this
        # flow exists to handle (garbled/non-standard document).
        case = _case(sections=None)
        proposal = {
            "case_summary": "Complainant alleges cheating by false representation.",
            "regime_note": "Offence predates BNS cutover; IPC applies.",
            "proposed_sections": [{"act": "ipc", "section": "420"}],
        }
        client, calls = _fake_client(proposal, _GENERIC_SCORE)
        monkeypatch.setattr(analysis_module, "_get_client", lambda: client)

        result = analysis_module.run_case_analysis(case)

        assert result.status == "completed"
        assert calls == {"propose": 1, "score": 1}
        assert result.case_summary == proposal["case_summary"]
        assert result.regime_note == proposal["regime_note"]
        section = result.ingredient_scores[0]
        assert section.accused_id is None  # case-level, not tied to an accused
        assert section.canonical_id == "ipc_420"
        assert section.source == "kb"

    def test_falls_back_to_csv_when_not_in_curated_kb(self, monkeypatch):
        # Section 127 is in ipc_sections.csv but not the curated 33-entry KB.
        case = _case([ChargedSection(canonical_id="ipc_127", raw_text="127 IPC", act="ipc",
                                     section="127", in_kb=True)])
        client, calls = _fake_client(_EMPTY_PROPOSAL, _GENERIC_SCORE)
        monkeypatch.setattr(analysis_module, "_get_client", lambda: client)

        result = analysis_module.run_case_analysis(case)

        assert calls == {"propose": 1, "score": 1}
        assert result.ingredient_scores[0].source == "csv"

    def test_unresolvable_section_is_skipped_not_guessed(self, monkeypatch):
        # Neither curated KB nor CSV covers this -- should be dropped, not
        # scored against nothing.
        case = _case([ChargedSection(canonical_id="ipc_99999", raw_text="99999 IPC", act="ipc",
                                     section="99999", in_kb=False)])
        client, calls = _fake_client(_EMPTY_PROPOSAL, _GENERIC_SCORE)
        monkeypatch.setattr(analysis_module, "_get_client", lambda: client)

        result = analysis_module.run_case_analysis(case)

        assert calls == {"propose": 1, "score": 0}
        assert result.status == "no_sections_identified"
        assert result.ingredient_scores == []

    def test_proposal_call_failure_is_resilient(self, monkeypatch):
        case = _case([ChargedSection(canonical_id="ipc_420", raw_text="420 IPC", act="ipc",
                                     section="420", title="Cheating", in_kb=True)])

        def create(**kwargs):
            name = kwargs["response_format"]["json_schema"]["name"]
            if name == "section_proposal":
                raise RuntimeError("API unreachable")
            payload = _GENERIC_SCORE
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
            )

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        monkeypatch.setattr(analysis_module, "_get_client", lambda: client)

        result = analysis_module.run_case_analysis(case)

        # Proposal failing shouldn't block scoring of already-resolved sections.
        assert result.status == "completed"
        assert result.case_summary is None
        assert len(result.ingredient_scores) == 1

    def test_scoring_call_failure_is_resilient(self, monkeypatch):
        case = _case([ChargedSection(canonical_id="ipc_420", raw_text="420 IPC", act="ipc",
                                     section="420", title="Cheating", in_kb=True)])

        def raise_error(**kwargs):
            raise RuntimeError("API unreachable")

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=raise_error)))
        monkeypatch.setattr(analysis_module, "_get_client", lambda: client)

        result = analysis_module.run_case_analysis(case)

        assert result.status == "no_sections_identified"
        assert result.ingredient_scores == []

    def test_needs_review_reflects_low_confidence_fields(self, monkeypatch):
        case = _case([ChargedSection(canonical_id="ipc_420", raw_text="420 IPC", act="ipc",
                                     section="420", title="Cheating", in_kb=True, confidence=0.5)])
        client, _ = _fake_client(_EMPTY_PROPOSAL, _GENERIC_SCORE)
        monkeypatch.setattr(analysis_module, "_get_client", lambda: client)

        result = analysis_module.run_case_analysis(case)

        assert any("ipc_420" in item for item in result.needs_review)
