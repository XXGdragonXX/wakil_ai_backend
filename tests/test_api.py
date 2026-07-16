import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_dummy_chargesheet as gen  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.pipeline import store  # noqa: E402

client = TestClient(app)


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

        resp = client.post("/analyze", json=case)
        assert resp.status_code == 200
        analysis = resp.json()
        assert analysis["case_id"] == case["case_id"]
        assert analysis["status"] == "not_implemented"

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
