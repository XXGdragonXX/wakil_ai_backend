"""
Document cache: persists a detect_documents() result (PageBundle + Artifact
list -- the artifact list IS the index of which pages are FIR/charge_sheet/
etc.) keyed by a document_id, so /extract doesn't require the client to
re-upload a potentially 500-page file. Backed by the OS temp directory,
purged opportunistically (no cron/scheduler infra exists yet -- this is the
pragmatic v0; a real background sweeper is a production follow-up).

PageBundle/LineBox are plain dataclasses (not pydantic), so they're
serialized manually here rather than via .model_dump().
"""
from __future__ import annotations

import json
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from ..models import Artifact
from .preprocess import LineBox, PageBundle

CACHE_DIR = Path(tempfile.gettempdir()) / "wakil_ai_doc_cache"
DEFAULT_TTL_HOURS = 24


class DocumentNotFound(Exception):
    """Raised when a document_id is unknown or has been purged."""


def _bundle_to_dict(bundle: PageBundle) -> dict:
    return {
        "file_path": bundle.file_path,
        "file_type": bundle.file_type,
        "pages": bundle.pages,
        "page_types": bundle.page_types,
        "scanned_pages": bundle.scanned_pages,
        "is_scanned": bundle.is_scanned,
        "line_boxes": [
            [{"text": lb.text, "bbox": lb.bbox, "confidence": lb.confidence} for lb in page]
            for page in bundle.line_boxes
        ],
    }


def _bundle_from_dict(d: dict) -> PageBundle:
    return PageBundle(
        file_path=d["file_path"],
        file_type=d["file_type"],
        pages=d["pages"],
        page_types=d["page_types"],
        scanned_pages=d["scanned_pages"],
        is_scanned=d["is_scanned"],
        line_boxes=[
            [LineBox(text=lb["text"], bbox=lb["bbox"], confidence=lb["confidence"])
             for lb in page]
            for page in d["line_boxes"]
        ],
    )


def save_document(bundle: PageBundle, artifacts: list[Artifact],
                  original_file_path: str) -> str:
    document_id = str(uuid.uuid4())
    doc_dir = CACHE_DIR / document_id
    doc_dir.mkdir(parents=True, exist_ok=True)

    original_copy = doc_dir / ("original" + Path(original_file_path).suffix)
    shutil.copyfile(original_file_path, original_copy)

    # Point the cached bundle at the persisted copy, not the transient
    # upload temp path (which the caller may delete after this call).
    bundle.file_path = str(original_copy)

    (doc_dir / "bundle.json").write_text(
        json.dumps(_bundle_to_dict(bundle)), encoding="utf-8")
    (doc_dir / "artifacts.json").write_text(
        json.dumps([a.model_dump() for a in artifacts]), encoding="utf-8")
    (doc_dir / "created_at.txt").write_text(str(time.time()), encoding="utf-8")

    print(f"[store] saved document {document_id} ({len(bundle.pages)} pages, "
          f"{len(artifacts)} artifacts)")
    return document_id


def load_document(document_id: str) -> tuple[PageBundle, list[Artifact]]:
    doc_dir = CACHE_DIR / document_id
    bundle_path = doc_dir / "bundle.json"
    artifacts_path = doc_dir / "artifacts.json"
    if not bundle_path.exists() or not artifacts_path.exists():
        raise DocumentNotFound(f"document_id {document_id!r} not found or expired")

    bundle = _bundle_from_dict(json.loads(bundle_path.read_text(encoding="utf-8")))
    artifacts = [Artifact(**a) for a in json.loads(artifacts_path.read_text(encoding="utf-8"))]
    print(f"[store] loaded document {document_id} ({len(bundle.pages)} pages, "
          f"{len(artifacts)} artifacts)")
    return bundle, artifacts


def purge_expired(ttl_hours: float = DEFAULT_TTL_HOURS) -> int:
    if not CACHE_DIR.exists():
        return 0
    cutoff = time.time() - ttl_hours * 3600
    purged = 0
    for doc_dir in CACHE_DIR.iterdir():
        if not doc_dir.is_dir():
            continue
        marker = doc_dir / "created_at.txt"
        try:
            created_at = float(marker.read_text(encoding="utf-8")) if marker.exists() else 0
        except ValueError:
            created_at = 0
        if created_at < cutoff:
            shutil.rmtree(doc_dir, ignore_errors=True)
            purged += 1
    if purged:
        print(f"[store] purged {purged} expired document(s)")
    return purged
