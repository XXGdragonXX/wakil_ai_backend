import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models import Artifact, ArtifactType  # noqa: E402
from app.pipeline import store  # noqa: E402
from app.pipeline.preprocess import LineBox, PageBundle  # noqa: E402


def _sample_bundle(file_path: str) -> PageBundle:
    return PageBundle(
        file_path=file_path,
        file_type="pdf",
        pages=["District: Pune", "Charge sheet body"],
        page_types=["charge_sheet_form", "charge_sheet_form"],
        scanned_pages=[False, False],
        is_scanned=False,
        line_boxes=[
            [LineBox(text="District: Pune", bbox=[0, 0, 10, 10], confidence=1.0)],
            [LineBox(text="Charge sheet body", bbox=[0, 0, 10, 10], confidence=0.9)],
        ],
    )


def _sample_artifacts() -> list[Artifact]:
    return [
        Artifact(id="D1", type=ArtifactType.charge_sheet, page_start=1, page_end=2,
                 classification_confidence=0.9),
    ]


class TestStoreRoundTrip:
    def test_save_then_load_preserves_data(self, tmp_path, monkeypatch):
        monkeypatch.setattr(store, "CACHE_DIR", tmp_path / "cache")
        original = tmp_path / "original.pdf"
        original.write_bytes(b"%PDF-1.4 fake content")

        bundle = _sample_bundle(str(original))
        artifacts = _sample_artifacts()

        document_id = store.save_document(bundle, artifacts, str(original))
        loaded_bundle, loaded_artifacts = store.load_document(document_id)

        assert loaded_bundle.pages == bundle.pages
        assert loaded_bundle.file_type == bundle.file_type
        assert loaded_bundle.is_scanned == bundle.is_scanned
        assert loaded_bundle.line_boxes[0][0].text == "District: Pune"
        assert loaded_bundle.line_boxes[1][0].confidence == 0.9
        # The cached copy of the original file, not the transient upload path.
        assert Path(loaded_bundle.file_path).exists()
        assert Path(loaded_bundle.file_path) != original

        assert len(loaded_artifacts) == 1
        assert loaded_artifacts[0].type == ArtifactType.charge_sheet
        assert loaded_artifacts[0].page_start == 1

    def test_unknown_document_id_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(store, "CACHE_DIR", tmp_path / "cache")
        with pytest.raises(store.DocumentNotFound):
            store.load_document("does-not-exist")


class TestPurgeExpired:
    def test_purges_old_entries_keeps_fresh(self, tmp_path, monkeypatch):
        monkeypatch.setattr(store, "CACHE_DIR", tmp_path / "cache")
        original = tmp_path / "original.pdf"
        original.write_bytes(b"%PDF-1.4 fake content")

        old_id = store.save_document(_sample_bundle(str(original)), _sample_artifacts(), str(original))
        fresh_id = store.save_document(_sample_bundle(str(original)), _sample_artifacts(), str(original))

        # Backdate the "old" entry's timestamp.
        old_marker = store.CACHE_DIR / old_id / "created_at.txt"
        old_marker.write_text(str(time.time() - 999999), encoding="utf-8")

        purged = store.purge_expired(ttl_hours=24)

        assert purged == 1
        with pytest.raises(store.DocumentNotFound):
            store.load_document(old_id)
        store.load_document(fresh_id)  # should not raise
