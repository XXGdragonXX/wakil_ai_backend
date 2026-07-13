import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.preprocess import LineBox, PageBundle
from app.pipeline.provenance import locate


def _bundle(line_boxes):
    return PageBundle(
        file_path="x.pdf", file_type="pdf",
        pages=["\n".join(lb.text for lb in page) for page in line_boxes],
        page_types=["charge_sheet_form"] * len(line_boxes),
        line_boxes=line_boxes,
    )


class TestLocate:
    def test_finds_value_on_correct_page_and_bbox(self):
        bundle = _bundle([
            [LineBox(text="District: Pune City", bbox=[1, 2, 3, 4], confidence=0.9)],
            [LineBox(text="F.I.R. No.: 123/2024", bbox=[5, 6, 7, 8], confidence=0.8)],
        ])
        source, conf = locate(bundle, "123/2024")
        assert source.page == 2
        assert source.bbox == [5, 6, 7, 8]
        assert conf == 0.8

    def test_no_match_returns_none(self):
        bundle = _bundle([[LineBox(text="District: Pune City", bbox=[1, 2, 3, 4], confidence=1.0)]])
        source, conf = locate(bundle, "not present anywhere")
        assert source is None
        assert conf is None

    def test_falsy_value_returns_none(self):
        bundle = _bundle([[LineBox(text="District: Pune City", bbox=[1, 2, 3, 4], confidence=1.0)]])
        assert locate(bundle, None) == (None, None)
        assert locate(bundle, "") == (None, None)
