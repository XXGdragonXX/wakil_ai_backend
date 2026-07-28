# Charge Sheet Extraction Service (v0 scaffold)

Extraction stage of the charge-sheet-to-defense-draft pipeline. Produces the
**Case JSON** — the structured, provenance-tracked, confidence-scored
representation consumed by ingredient analysis and drafting.

## What is real vs stubbed

| Stage | v0 status |
|---|---|
| 1. Preprocess & page classify | digital-PDF text + image-upload routing real; page classifier stubbed |
| 2. OCR | real — cheap classification pass via GPT vision (header crop only, `app/pipeline/ocr_gpt.py`); deep extraction via Textract→Vision→EasyOCR router (`app/pipeline/ocr.py`) |
| 3. Layout segmentation | stubbed (v1: LayoutLMv3 fine-tune, multi-state forms) |
| 4. Legal NER | regex baseline — runnable, low-trust (confidence 0.75) — plus an always-on LLM pass for names/roles regex can't recognize (petitioner, advocate, respondent, ...): `app/pipeline/entities.py` |
| 5. Section parsing + KB normalization | fully implemented (`app/section_parser.py`, `app/statute_kb.py`), plus a broader IPC/BNS CSV catalog fallback (`app/statute_lookup.py`) |
| 6. Verification checks | fully implemented (`app/pipeline/verify.py`) |
| 7. Ingredient-satisfaction analysis | real — LLM-scored per section, sections drawn from /extract's results plus an LLM proposal pass over the narrative (`app/pipeline/analysis.py`) |

## Run

OCR uses [EasyOCR](https://github.com/JaidedAI/EasyOCR), a pure PyTorch OCR
model — no external OS binary or PATH setup needed. Model weights download
automatically on first use and are cached under `~/.EasyOCR`. Default
language is English (`OCR_LANGS=en`); set `OCR_LANGS=en,hi` for Devanagari
chargesheets.

```bash
pip install -r requirements.txt
python scripts/make_dummy_chargesheet.py          # generates specimen PDF
python -m app.demo dummy_charge_sheet.pdf         # end-to-end extraction
pytest -q                                         # parser + verify tests
uvicorn app.main:app --reload                     # HTTP service
curl -F "file=@dummy_charge_sheet.pdf" localhost:8000/extract | jq
```

## Key design invariants

1. **Never silently drop a charged section.** Unresolved citations are emitted
   with `in_kb=false` and flagged `UNRESOLVED_SECTION`.
2. **Provenance everywhere.** Every field carries page/bbox (bbox arrives with
   the v1 layout model) so the review UI can click-through to the scan.
3. **Confidence gates.** Fields under 0.85 are listed by
   `CaseJSON.fields_needing_review()` and must be human-confirmed.
4. **Normalization is deterministic.** ML finds spans; rules + the statute KB
   decide identity. Swap the regex NER for the InLegalBERT fine-tune without
   touching the parser or KB.

## Next build steps

- Train layout + NER models (see `annotation/label_studio_ner_config.xml`);
  bootstrap with regex pre-annotations for the correct-not-annotate loop.
- Extend `scripts/make_dummy_chargesheet.py` into the synthetic-data generator
  (multiple state form templates, scan degradation, handwriting overlays).
- Populate the statute KB from the Bare Acts (legal-expert task; the KB schema
  in `app/data/statute_kb.json` is the contract).
- Golden set: ~150 doubly-annotated charge sheets, never trained on; gate
  releases on section exact-match F1 >= 0.98.

**Note:** the bundled specimen charge sheet is entirely fictitious and for
software testing only.
