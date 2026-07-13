import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.models import (
    Accused, CaseJSON, ChargedSection, ExtractedField, FIRInfo, KeyDates,
    Regime, Witness,
)
from app.pipeline.verify import run_checks
from app.section_parser import parse_sections


def ids(parsed):
    return [p.canonical_id for p in parsed]


class TestSectionParser:
    def test_comma_list_with_read_with(self):
        p = parse_sections("u/s 341, 323, 504, 506 r/w 34 IPC")
        assert ids(p) == ["ipc_341", "ipc_323", "ipc_504", "ipc_506"]
        assert all(x.read_with == ["ipc_34"] for x in p)

    def test_full_act_name(self):
        p = parse_sections("420 and 406 r/w 34 of the Indian Penal Code")
        assert ids(p) == ["ipc_420", "ipc_406"]
        assert p[0].read_with == ["ipc_34"]

    def test_slash_joined_list(self):
        p = parse_sections("379/411 IPC")
        assert ids(p) == ["ipc_379", "ipc_411"]

    def test_letter_suffix_with_hyphen(self):
        p = parse_sections("u/s 302 IPC r/w 120-B")
        assert ids(p) == ["ipc_302"]
        assert p[0].read_with == ["ipc_120b"]

    def test_it_act_with_year(self):
        p = parse_sections("S. 66-C of the IT Act, 2000")
        assert ids(p) == ["it_act_66c"]

    def test_bns_subsection(self):
        p = parse_sections("318(4) BNS")
        assert ids(p) == ["bns_318_4"]

    def test_multi_act(self):
        p = parse_sections("420, 406 IPC & 66C IT Act")
        assert ids(p) == ["ipc_420", "ipc_406", "it_act_66c"]

    def test_ndps_nested_subsections(self):
        p = parse_sections("u/s 8(c) r/w 20(b)(ii)(C) NDPS Act")
        assert ids(p) == ["ndps_8_c"]
        assert p[0].read_with == ["ndps_20_b_ii_c"]

    def test_default_act_when_none_cited(self):
        p = parse_sections("u/s 420, 406", default_act="ipc")
        assert ids(p) == ["ipc_420", "ipc_406"]

    def test_empty(self):
        assert parse_sections("") == []


def _case(**over):
    base = dict(
        case_id="t", extraction_version="t",
        fir=FIRInfo(number=ExtractedField(value="123/2024")),
        dates=KeyDates(offence=date(2024, 3, 15), fir=date(2024, 3, 18),
                       chargesheet_filed=date(2024, 7, 30)),
        investigating_officer=ExtractedField(value="PI X"),
        accused=[Accused(id="A1", name=ExtractedField(value="Y"),
                         sections=[ChargedSection(
                             canonical_id="ipc_420", raw_text="420 IPC",
                             act="ipc", section="420")])],
        witnesses=[Witness(name=ExtractedField(value="W"))],
    )
    base.update(over)
    return CaseJSON(**base)


class TestVerify:
    def test_clean_case_no_high_flags(self):
        case = run_checks(_case())
        assert case.regime == Regime.IPC
        assert not [f for f in case.verification_flags if f.severity == "high"]

    def test_regime_mismatch_post_cutover_ipc(self):
        case = _case(dates=KeyDates(offence=date(2025, 1, 10)))
        case = run_checks(case)
        assert any(f.code == "REGIME_MISMATCH" for f in case.verification_flags)

    def test_unresolved_section_flagged(self):
        c = _case()
        c.accused[0].sections[0].in_kb = False
        c = run_checks(c)
        assert any(f.code == "UNRESOLVED_SECTION" for f in c.verification_flags)

    def test_delayed_fir(self):
        case = _case(dates=KeyDates(offence=date(2024, 1, 1),
                                    fir=date(2024, 3, 1)))
        case = run_checks(case)
        assert any(f.code == "DELAYED_FIR" for f in case.verification_flags)
