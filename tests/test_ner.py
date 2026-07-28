import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline.ner import run_ner

SAMPLE_TEXT = """
IN THE COURT OF THE JUDICIAL MAGISTRATE FIRST CLASS, PUNE
FINAL REPORT / CHARGE SHEET
District: Pune City
Police Station: Shivajinagar
State: Maharashtra
F.I.R. No.: 123/2024
Charge Sheet No.: 58/2024
Date of Offence: 15.03.2024
Date of FIR: 18.03.2024
Date of Filing: 30.07.2024
Sections applied: 420, 406 r/w 34 IPC
Investigating Officer: PI Vikram S. Deshmukh, Buckle No. 4521
Complainant: Sunil Madhav Joshi, aged 51, r/o Pune

1. PARTICULARS OF THE ACCUSED
Accused No. 1: Rajesh Anil Sathe, s/o Anil Sathe, aged 42 years, occupation:
business, r/o Pune. Custody status: On Bail.

3. LIST OF WITNESSES
PW-1: Sunil Madhav Joshi (Complainant)
PW-2: Ashok Ramchandra Kale (Branch Manager)

4. PROPERTY / DOCUMENTS SEIZED
Item 1: Original agreement dated 12.01.2024 (2 pages)
Item 2: RTGS advice dated 15.03.2024 for Rs. 18,50,000/-
"""


class TestNERCoverage:
    def test_case_numbers(self):
        r = run_ner([SAMPLE_TEXT])
        assert r.fir_number == "123/2024"
        assert r.chargesheet_number == "58/2024"

    def test_court_name(self):
        r = run_ner([SAMPLE_TEXT])
        assert r.court_name is not None
        assert "JUDICIAL MAGISTRATE" in r.court_name

    def test_victim_name(self):
        r = run_ner([SAMPLE_TEXT])
        assert r.victim_name == "Sunil Madhav Joshi"

    def test_property_items(self):
        r = run_ner([SAMPLE_TEXT])
        assert len(r.property_items) == 2
        assert "Original agreement" in r.property_items[0]
        assert "RTGS advice" in r.property_items[1]

    def test_accused_and_witnesses_unaffected(self):
        r = run_ner([SAMPLE_TEXT])
        assert len(r.accused) == 1
        assert r.accused[0].name == "Rajesh Anil Sathe"
        assert "Sunil Madhav Joshi" in r.witnesses
        assert "Ashok Ramchandra Kale" in r.witnesses

    def test_custody_status(self):
        r = run_ner([SAMPLE_TEXT])
        assert r.accused[0].custody == "On Bail"
