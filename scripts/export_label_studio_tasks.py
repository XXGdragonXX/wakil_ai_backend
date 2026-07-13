"""
Weak pre-annotation exporter: runs the regex NER baseline over a batch of
charge sheets (PDF or image) and emits Label Studio's task-import JSON, with
predictions pre-filled from the regex matches. This is the "correct, don't
create" loop described in the design doc — annotators fix the regex's
guesses instead of labeling from a blank page.

Reuses app.pipeline.ner's actual regex patterns (not a re-implementation) so
the exported spans always mirror whatever the NER baseline currently does.

Usage:
    python scripts/export_label_studio_tasks.py data/synthetic --out tasks.json
    python scripts/export_label_studio_tasks.py charge_sheet.pdf other.jpg --out tasks.json

Import into Label Studio: Project Settings -> paired with
annotation/label_studio_ner_config.xml -> Import -> tasks.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.ner import (
    _ACCUSED_BLOCK, _LABELS, _PROPERTY_ITEM_LINE, _WITNESS_LINE,
)
from app.pipeline.ocr import run_ocr
from app.pipeline.preprocess import SUPPORTED_EXTENSIONS, run_preprocess

MODEL_VERSION = "regex-ner-v0"

# Maps app.pipeline.ner's field names to the entity labels defined in
# annotation/label_studio_ner_config.xml. Fields with no matching label
# (e.g. accused parentage) are intentionally omitted -- annotators add
# entities the regex baseline doesn't attempt yet (VICTIM_NAME, COURT_NAME,
# PROPERTY_ITEM, ...).
FIELD_TO_LABEL = {
    "fir_number": "CASE_NUMBER",
    "chargesheet_number": "CASE_NUMBER",
    "police_station": "LOCATION",
    "district": "LOCATION",
    "state": "LOCATION",
    "court_name": "COURT_NAME",
    "io_name": "POLICE_OFFICIAL",
    "victim_name": "VICTIM_NAME",
    "date_offence": "DATE_OFFENCE",
    "date_fir": "DATE_EVENT",
    "date_filed": "DATE_EVENT",
    "global_section_string": "STATUTE_SECTION",
}


def _result_entry(start: int, end: int, text: str, label: str) -> dict:
    return {
        "from_name": "label",
        "to_name": "text",
        "type": "labels",
        "value": {"start": start, "end": end, "text": text[start:end], "labels": [label]},
    }


def predict_entities(text: str) -> list[dict]:
    results = []

    for field, pattern in _LABELS.items():
        label = FIELD_TO_LABEL.get(field)
        if not label:
            continue
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            results.append(_result_entry(m.start(1), m.end(1), text, label))

    # First occurrence per accused number wins -- the particulars block
    # precedes narrative re-mentions like "Accused No. 1 Rajesh..." which
    # the same pattern also (over-)matches in free-flowing prose. Mirrors
    # the dedup in app.pipeline.ner.run_ner.
    seen_accused_nos: set[str] = set()
    for m in _ACCUSED_BLOCK.finditer(text):
        if m.group(1) in seen_accused_nos:
            continue
        seen_accused_nos.add(m.group(1))
        results.append(_result_entry(m.start(2), m.end(2), text, "ACCUSED_NAME"))

    for m in _WITNESS_LINE.finditer(text):
        results.append(_result_entry(m.start(1), m.end(1), text, "WITNESS_NAME"))

    for m in _PROPERTY_ITEM_LINE.finditer(text):
        results.append(_result_entry(m.start(1), m.end(1), text, "PROPERTY_ITEM"))

    return results


def build_task(file_path: Path) -> dict:
    bundle = run_preprocess(str(file_path))
    bundle = run_ocr(bundle)
    text = "\n".join(bundle.pages)
    return {
        "data": {"text": text, "source_file": str(file_path)},
        "predictions": [{
            "model_version": MODEL_VERSION,
            "result": predict_entities(text),
        }],
    }


def collect_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files.extend(sorted(
                f for f in path.rglob("*")
                if f.suffix.lower() in SUPPORTED_EXTENSIONS
            ))
        elif path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(path)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="charge sheet files and/or directories")
    parser.add_argument("--out", default="tasks.json", help="output Label Studio tasks JSON")
    args = parser.parse_args()

    files = collect_files(args.paths)
    if not files:
        sys.exit("no supported files found (expected PDF/image inputs)")

    tasks = []
    for f in files:
        print(f"processing {f}")
        try:
            tasks.append(build_task(f))
        except Exception as e:
            print(f"  skipped ({e})")

    Path(args.out).write_text(json.dumps(tasks, indent=2, default=str), encoding="utf-8")
    print(f"wrote {len(tasks)} tasks to {args.out}")


if __name__ == "__main__":
    main()
