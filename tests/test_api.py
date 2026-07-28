import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_dummy_chargesheet as gen  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import app.pipeline.analysis as analysis_module  # noqa: E402
import app.pipeline.entities as entities_module  # noqa: E402
from app.main import app  # noqa: E402
from app.pipeline import store  # noqa: E402

client = TestClient(app)


def _fake_entities_client():
    """Stand-in for the real OpenAI client so /extract's always-on
    named-entity pass (app/pipeline/entities.py) doesn't hit the network in
    these tests -- reports no entities found, since these tests only check
    accused/section fields, not named_entities."""
    payload = {"entities": []}
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response)))


def _fake_analysis_client():
    """Stand-in for the real OpenAI client so the full-flow test doesn't hit
    the network -- /analyze is no longer a stub (app/pipeline/analysis.py),
    same reasoning as mocking the GPT OCR calls in test_detect.py. Dispatches
    on the response_format schema name: the proposal call always reports no
    additional sections (the dummy bundle's sections are already resolved
    during /extract), the scoring call returns a generic canned score
    regardless of which section it's asked about."""
    def fake_create(**kwargs):
        name = kwargs["response_format"]["json_schema"]["name"]
        if name == "section_proposal":
            payload = {"case_summary": "test", "regime_note": "test", "proposed_sections": []}
        else:
            payload = {
                "overall": "partially_supported",
                "ingredients": [{
                    "ingredient": "test ingredient",
                    "satisfied": "ambiguous",
                    "confidence": 0.5,
                    "rationale": "test rationale",
                    "evidence_page": None,
                    "evidence_excerpt": None,
                }],
            }
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))


def _make_bundle_pdf(tmp_path, seed=7) -> Path:
    rng = random.Random(seed)
    template = gen.TEMPLATES[0]
    case = gen.random_case(rng, template)
    pdf = tmp_path / "bundle.pdf"
    gen.build_bundle(case, template, str(pdf), rng)
    return pdf


class TestDetectExtractAnalyzeFlow:
    def test_full_flow(self, tmp_path, monkeypatch):
        monkeypatch.setattr(store, "CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr(entities_module, "_get_client", _fake_entities_client)
        pdf = _make_bundle_pdf(tmp_path)

        with open(pdf, "rb") as f:
            resp = client.post("/detect-documents", files={"file": ("bundle.pdf", f, "application/pdf")})
        assert resp.status_code == 200
        data = resp.json()
        assert "document_id" in data
        assert len(data["documents"]) >= 8
        types = {d["type"] for d in data["documents"]}
        assert "fir" in types
        assert "charge_sheet" in types

        resp = client.post("/extract", json={"document_id": data["document_id"]})
        assert resp.status_code == 200
        case = resp.json()
        assert case["accused"]
        assert case["fir"]["district"] is not None
        # Dummy generator writes "Custody status: On Bail." per accused
        # (make_dummy_chargesheet.py) -- confirm it flows through NER +
        # orchestrator into the CustodyStatus enum, not left at "unknown".
        assert all(a["custody_status"] == "on_bail" for a in case["accused"])

        monkeypatch.setattr(analysis_module, "_get_client", _fake_analysis_client)
        resp = client.post("/analyze", json=case)
        assert resp.status_code == 200
        analysis = resp.json()
        assert analysis["case_id"] == case["case_id"]
        # IPC_COMBOS/BNS_COMBOS in make_dummy_chargesheet.py are restricted
        # to sections already populated in the KB, so at least one accused
        # should always have KB'd sections to analyze.
        assert analysis["status"] == "completed"
        assert analysis["ingredient_scores"]

        resp = client.post("/generate-bail-application", json={"case": case})
        assert resp.status_code == 200
        bail = resp.json()
        assert bail["case_id"] == case["case_id"]
        assert bail["status"] == "not_implemented"

    def test_process_case_combines_all_three_stages(self, tmp_path, monkeypatch):
        monkeypatch.setattr(store, "CACHE_DIR", tmp_path / "cache")
        monkeypatch.setattr(analysis_module, "_get_client", _fake_analysis_client)
        monkeypatch.setattr(entities_module, "_get_client", _fake_entities_client)
        pdf = _make_bundle_pdf(tmp_path, seed=11)

        with open(pdf, "rb") as f:
            resp = client.post("/process-case", files={"file": ("bundle.pdf", f, "application/pdf")})
        assert resp.status_code == 200
        result = resp.json()

        assert "document_id" in result
        assert result["case"]["accused"]
        assert result["case"]["documents"]  # detected artifacts, via CaseJSON.documents
        assert result["analysis"]["status"] == "completed"
        assert result["pages_total"] > 0
        assert result["pages_deep_extracted"] > 0
        assert set(result["processing_seconds"]) == {"detect", "extract", "analyze"}

        # The document_id should also be independently loadable, same as
        # the separate /detect-documents -> /extract flow would leave it.
        resp = client.post("/extract", json={"document_id": result["document_id"]})
        assert resp.status_code == 200

    def test_extract_unknown_document_id_returns_404(self, tmp_path, monkeypatch):
        monkeypatch.setattr(store, "CACHE_DIR", tmp_path / "cache")
        resp = client.post("/extract", json={"document_id": "nonexistent"})
        assert resp.status_code == 404

    def test_detect_documents_rejects_unsupported_extension(self, tmp_path):
        bogus = tmp_path / "file.txt"
        bogus.write_text("hello")
        with open(bogus, "rb") as f:
            resp = client.post("/detect-documents", files={"file": ("file.txt", f, "text/plain")})
        assert resp.status_code == 400
