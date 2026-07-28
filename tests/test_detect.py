import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from PIL import Image  # noqa: E402

import make_dummy_chargesheet as gen  # noqa: E402

import app.pipeline.ocr as ocr_module  # noqa: E402
from app.models import ArtifactType  # noqa: E402
from app.pipeline.detect import detect_documents  # noqa: E402
from app.pipeline.preprocess import LineBox  # noqa: E402


class TestDetectDocuments:
    def test_classifies_bundle_using_cheap_ocr_only(self, tmp_path, capsys):
        rng = random.Random(3)
        template = gen.TEMPLATES[0]
        case = gen.random_case(rng, template)
        pdf = tmp_path / "bundle.pdf"
        gen.build_bundle(case, template, str(pdf), rng)

        bundle, artifacts = detect_documents(str(pdf))

        assert len(artifacts) >= 8
        types = {a.type for a in artifacts}
        assert ArtifactType.fir in types
        assert ArtifactType.charge_sheet in types

        # This is a digital (non-degraded) bundle, so no OCR engine runs at
        # all (preprocess already has the text) -- confirms no paid calls.
        out = capsys.readouterr().out
        assert "[textract]" not in out
        assert "[vision]" not in out

    def test_bundle_has_extracted_false_before_deep_extraction(self, tmp_path):
        rng = random.Random(4)
        template = gen.TEMPLATES[0]
        case = gen.random_case(rng, template)
        pdf = tmp_path / "bundle.pdf"
        gen.build_bundle(case, template, str(pdf), rng)

        _, artifacts = detect_documents(str(pdf))
        assert all(not a.extracted for a in artifacts)

    def test_cheap_only_ocr_never_calls_paid_deep_extract_engines(self, monkeypatch):
        # Mock the engines directly -- this test verifies a ROUTING decision
        # (cheap_only=True must use GPT header-classification and never reach
        # Textract/Vision/EasyOCR, all of which belong to the deep-extraction
        # tier), not OCR quality. Mocking verifies the routing in
        # milliseconds instead of paying for a real GPT call or EasyOCR
        # model load per test run.
        calls = {"gpt": 0, "easyocr": 0, "textract": 0, "vision": 0}

        def fake_gpt(image):
            calls["gpt"] += 1
            return [LineBox(text="fake text", bbox=[0, 0, 10, 10], confidence=1.0)]

        def fail_if_called(name):
            def _fail(image):
                calls[name] += 1
                raise AssertionError(f"{name} must not be called when cheap_only=True")
            return _fail

        monkeypatch.setattr(ocr_module, "run_gpt_header_ocr", fake_gpt)
        monkeypatch.setattr(ocr_module, "run_easyocr", fail_if_called("easyocr"))
        monkeypatch.setattr(ocr_module, "run_textract", fail_if_called("textract"))
        monkeypatch.setattr(ocr_module, "run_vision", fail_if_called("vision"))

        lines = ocr_module._ocr_image(Image.new("RGB", (10, 10)), cheap_only=True)

        assert calls == {"gpt": 1, "easyocr": 0, "textract": 0, "vision": 0}
        assert lines[0].text == "fake text"
