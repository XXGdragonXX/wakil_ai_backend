import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.ocr_easyocr import Detection, cluster_into_rows


def _det(x0, y0, x1, y1, text, confidence=0.9):
    return Detection(x0=x0, y0=y0, x1=x1, y1=y1, text=text, confidence=confidence)


class TestClusterIntoRows:
    def test_two_column_table_reconstructed_in_row_order(self):
        # Simulates EasyOCR's raw (roughly top-to-bottom-but-not-quite)
        # detection order scrambling a 2-column key-value table: label and
        # value detections interleave out of row order in the raw list.
        detections = [
            _det(170, 432, 358, 462, "Police Station:"),  # row 2, col 1
            _det(170, 378, 276, 408, "District:"),         # row 1, col 1
            _det(603, 375, 726, 413, "Pune City"),         # row 1, col 2
            _det(603, 432, 726, 462, "Hinjewadi"),         # row 2, col 2
        ]
        rows = cluster_into_rows(detections)
        assert [d.text for d in rows[0]] == ["District:", "Pune City"]
        assert [d.text for d in rows[1]] == ["Police Station:", "Hinjewadi"]

    def test_row_grouping_tolerates_minor_vertical_jitter(self):
        # Two detections on the "same" row but with slightly different y
        # ranges (common with real OCR) should still merge into one row.
        detections = [
            _det(0, 100, 50, 130, "Left"),
            _det(60, 105, 120, 128, "Right"),
        ]
        rows = cluster_into_rows(detections)
        assert len(rows) == 1
        assert [d.text for d in rows[0]] == ["Left", "Right"]

    def test_distinct_rows_not_merged(self):
        detections = [
            _det(0, 0, 50, 20, "Top"),
            _det(0, 200, 50, 220, "Bottom"),
        ]
        rows = cluster_into_rows(detections)
        assert len(rows) == 2
        assert rows[0][0].text == "Top"
        assert rows[1][0].text == "Bottom"

    def test_empty_input(self):
        assert cluster_into_rows([]) == []
