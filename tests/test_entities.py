import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.pipeline.entities as entities_module  # noqa: E402
from app.models import CaseJSON, NarrativeBlock  # noqa: E402


def _fake_client(payload: dict):
    def create(**kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


class TestExtractNamedEntities:
    def test_extracts_names_with_role_labels(self, monkeypatch):
        case = CaseJSON(
            case_id="c1", extraction_version="test",
            narrative_blocks=[NarrativeBlock(
                page=3, text="The petitioner, Ram Kumar, through his advocate Priya Sharma, "
                             "has filed this application before the Hon'ble Court.")],
        )
        payload = {"entities": [
            {"name": "Ram Kumar", "role_label": "Petitioner", "page": 3,
             "excerpt": "The petitioner, Ram Kumar", "confidence": 0.9},
            {"name": "Priya Sharma", "role_label": "Advocate for Petitioner", "page": 3,
             "excerpt": "through his advocate Priya Sharma", "confidence": 0.85},
        ]}
        monkeypatch.setattr(entities_module, "_get_client", lambda: _fake_client(payload))

        result = entities_module.extract_named_entities(case)

        assert len(result) == 2
        assert result[0].name == "Ram Kumar"
        assert result[0].role_label == "Petitioner"
        assert result[1].role_label == "Advocate for Petitioner"

    def test_no_narrative_skips_llm_call(self, monkeypatch):
        case = CaseJSON(case_id="c1", extraction_version="test", narrative_blocks=[])

        def fail_if_called():
            raise AssertionError("must not call the LLM with no narrative text")

        monkeypatch.setattr(entities_module, "_get_client", fail_if_called)

        result = entities_module.extract_named_entities(case)
        assert result == []

    def test_llm_failure_is_resilient(self, monkeypatch):
        case = CaseJSON(
            case_id="c1", extraction_version="test",
            narrative_blocks=[NarrativeBlock(page=1, text="Some narrative text.")],
        )

        def raise_error(**kwargs):
            raise RuntimeError("API unreachable")

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=raise_error)))
        monkeypatch.setattr(entities_module, "_get_client", lambda: client)

        result = entities_module.extract_named_entities(case)
        assert result == []
