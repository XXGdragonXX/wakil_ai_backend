import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_dummy_chargesheet as gen  # noqa: E402

from app.models import ArtifactType  # noqa: E402
from app.pipeline.orchestrator import extract  # noqa: E402
from app.pipeline.preprocess import PageBundle  # noqa: E402
from app.pipeline.segment import classify_page, parse_index, segment  # noqa: E402


def _bundle(pages):
    return PageBundle(file_path="x.pdf", file_type="pdf", pages=pages,
                      page_types=["charge_sheet_form"] * len(pages))


class TestClassifyPage:
    def test_charge_sheet_beats_incidental_fir_mention(self):
        # A charge sheet carries an "F.I.R. No." field but is titled CHARGE SHEET.
        t, _ = classify_page("FINAL REPORT / CHARGE SHEET\nF.I.R. No.: 12/2024")
        assert t == ArtifactType.charge_sheet

    def test_fir_document(self):
        assert classify_page("FIRST INFORMATION REPORT\n...")[0] == ArtifactType.fir

    def test_witness_statement(self):
        t, _ = classify_page("STATEMENT OF SHRI RAM KUMAR\nrecorded u/s 161 Cr.P.C.")
        assert t == ArtifactType.witness_statement

    def test_witness_list_is_not_a_statement(self):
        # A charge sheet's own witness LIST must NOT read as a statement.
        t, _ = classify_page("3. LIST OF WITNESSES\nPW-1: Ram\nPW-2: Shyam")
        assert t != ArtifactType.witness_statement

    def test_medical(self):
        assert classify_page("POST-MORTEM EXAMINATION REPORT")[0] == ArtifactType.medical_report

    def test_site_plan_not_seizure(self):
        assert classify_page("SITE PLAN / SPOT PANCHNAMA")[0] == ArtifactType.site_plan

    def test_seizure(self):
        assert classify_page("SEIZURE PANCHNAMA")[0] == ArtifactType.seizure_panchnama

    def test_blank_page_is_photo(self):
        assert classify_page("   ")[0] == ArtifactType.photo


class TestParseIndex:
    def test_parses_entries_with_types_and_ranges(self):
        text = (
            "INDEX OF DOCUMENTS\n"
            "First Information Report ............... 2 - 3\n"
            "Charge Sheet (Final Report) ............... 4 - 8\n"
            "Statement of PW-1 (u/s 161) ............... 9\n"
        )
        triples = [(t, s, e) for _, t, s, e in parse_index(text)]
        assert (ArtifactType.fir, 2, 3) in triples
        assert (ArtifactType.charge_sheet, 4, 8) in triples
        assert (ArtifactType.witness_statement, 9, 9) in triples

    def test_no_index_returns_empty(self):
        assert parse_index("just some prose with no page ranges") == []


class TestSegment:
    def test_classification_fallback_keeps_multipage_doc_intact(self):
        # No index; the charge sheet spans 2 pages and page 2 (witness list) is
        # a continuation that must NOT split into its own artifact.
        b = _bundle([
            "FINAL REPORT / CHARGE SHEET\nAccused No. 1: X",
            "3. LIST OF WITNESSES\nPW-1: Y\n4. PROPERTY SEIZED",
        ])
        arts = segment(b)
        assert len(arts) == 1
        assert arts[0].type == ArtifactType.charge_sheet
        assert (arts[0].page_start, arts[0].page_end) == (1, 2)

    def test_index_driven_ranges(self):
        b = _bundle([
            "INDEX OF DOCUMENTS\n"
            "First Information Report ..... 2\n"
            "Charge Sheet ..... 3 - 4",
            "FIRST INFORMATION REPORT\n...",
            "FINAL REPORT / CHARGE SHEET\n...",
            "2. BRIEF FACTS OF THE CASE\n...",
        ])
        arts = segment(b)
        cs = next(a for a in arts if a.type == ArtifactType.charge_sheet)
        assert (cs.page_start, cs.page_end) == (3, 4)
        assert any(a.type == ArtifactType.fir for a in arts)


class TestBundleEndToEnd:
    def _extract_bundle(self, tmp_path, seed, monkeypatch):
        # extract_from_artifacts always runs an LLM-based named-entity pass
        # (app/pipeline/entities.py) -- stub it out so these tests don't hit
        # the network; they only care about accused/document fields.
        import app.pipeline.orchestrator as orchestrator_module
        monkeypatch.setattr(orchestrator_module, "extract_named_entities", lambda case: [])

        rng = random.Random(seed)
        template = gen.TEMPLATES[0]
        case = gen.random_case(rng, template)
        pdf = tmp_path / "bundle.pdf"
        gen.build_bundle(case, template, str(pdf), rng)
        return case, extract(str(pdf))

    def test_documents_populated_and_only_relevant_deep_extracted(self, tmp_path, monkeypatch):
        _, result = self._extract_bundle(tmp_path, seed=5, monkeypatch=monkeypatch)
        assert len(result.documents) >= 8
        deep = {d.type for d in result.documents if d.extracted}
        assert deep == {ArtifactType.charge_sheet, ArtifactType.fir}
        assert any(d.type == ArtifactType.witness_statement and not d.extracted
                   for d in result.documents)

    def test_no_witness_statement_pollution_in_accused(self, tmp_path, monkeypatch):
        case, result = self._extract_bundle(tmp_path, seed=5, monkeypatch=monkeypatch)
        # Accused count matches the charge sheet's -- no phantom accused pulled
        # from other artifacts.
        assert len(result.accused) == len(case["accused"])
        # Every accused's provenance is the charge sheet artifact, never a
        # witness-statement page.
        cs_ids = {d.id for d in result.documents if d.type == ArtifactType.charge_sheet}
        for a in result.accused:
            assert a.name.source is not None
            assert a.name.source.artifact_id in cs_ids
