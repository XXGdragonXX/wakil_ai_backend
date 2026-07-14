"""
Stage 6 — Completeness & consistency checks. Pure rules, no ML.

Every failed check becomes a VerificationFlag on the CaseJSON. High-severity
flags are potential defense grounds in their own right (e.g. missing sanction,
regime mismatch), so this stage feeds the product, not just QA.
"""

from __future__ import annotations

from datetime import date

from ..models import CaseJSON, Regime, Severity, VerificationFlag
from ..statute_kb import sanction_required

BNS_CUTOVER = date(2024, 7, 1)

IPC_FAMILY = {"ipc", "crpc", "iea"}
BNS_FAMILY = {"bns", "bnss", "bsa"}


def _flag(code: str, severity: Severity, detail: str) -> VerificationFlag:
    return VerificationFlag(code=code, severity=severity, detail=detail)


def infer_regime(case: CaseJSON) -> Regime:
    acts = {
        s.act
        for a in case.accused
        for s in a.sections
    }
    has_ipc = bool(acts & IPC_FAMILY)
    has_bns = bool(acts & BNS_FAMILY)
    if has_ipc and has_bns:
        return Regime.MIXED
    if has_ipc:
        return Regime.IPC
    if has_bns:
        return Regime.BNS
    return Regime.UNKNOWN


def run_checks(case: CaseJSON) -> CaseJSON:
    flags: list[VerificationFlag] = []

    # --- mandatory fields (s.173(2) CrPC / s.193(3) BNSS essentials) -------
    if not (case.fir.number and case.fir.number.value):
        flags.append(_flag("MISSING_FIR_NUMBER", Severity.high,
                           "FIR number not found on the charge sheet."))
    if case.dates.offence is None:
        flags.append(_flag("MISSING_OFFENCE_DATE", Severity.high,
                           "Date of offence not found."))
    if case.investigating_officer is None:
        flags.append(_flag("MISSING_IO", Severity.medium,
                           "Investigating officer name/rank not found."))
    if not case.accused:
        flags.append(_flag("NO_ACCUSED_EXTRACTED", Severity.high,
                           "No accused persons were extracted."))
    if not case.witnesses:
        flags.append(_flag("NO_WITNESS_LIST", Severity.medium,
                           "Witness list (s.173(2)(i)(d)) not found."))

    # --- per-accused checks -------------------------------------------------
    for a in case.accused:
        if not a.sections:
            flags.append(_flag(
                "NO_SECTIONS_FOR_ACCUSED", Severity.high,
                f"Accused {a.id} ({a.name.value}) has no charged sections attached."))
        for s in a.sections:
            if not s.in_kb:
                flags.append(_flag(
                    "UNRESOLVED_SECTION", Severity.high,
                    f"Section '{s.raw_text}' ({s.canonical_id}) not found in "
                    f"statute KB — needs human resolution before analysis."))
            if s.in_kb and sanction_required(s.canonical_id):
                flags.append(_flag(
                    "SANCTION_CHECK_REQUIRED", Severity.high,
                    f"{s.canonical_id} requires prior sanction — verify sanction "
                    f"order is on record (potential ground if absent)."))

    # --- regime consistency -------------------------------------------------
    case.regime = infer_regime(case)
    if case.regime == Regime.MIXED:
        flags.append(_flag(
            "MIXED_REGIME_CITATIONS", Severity.high,
            "Charge sheet cites both IPC-era and BNS-era statutes; verify which "
            "regime governs and whether citations are defective."))
    if case.dates.offence:
        if case.dates.offence >= BNS_CUTOVER and case.regime == Regime.IPC:
            flags.append(_flag(
                "REGIME_MISMATCH", Severity.high,
                f"Offence dated {case.dates.offence} (post BNS cut-over) but "
                f"charged under IPC — citations may be defective."))
        if case.dates.offence < BNS_CUTOVER and case.regime == Regime.BNS:
            flags.append(_flag(
                "REGIME_MISMATCH", Severity.high,
                f"Offence dated {case.dates.offence} (pre BNS cut-over) but "
                f"charged under BNS — Article 20(1) bars retrospective application."))

    # --- chronology ---------------------------------------------------------
    d = case.dates
    if d.offence and d.fir and d.fir < d.offence:
        flags.append(_flag("FIR_PREDATES_OFFENCE", Severity.high,
                           "FIR date is earlier than the offence date."))
    if d.fir and d.chargesheet_filed and d.chargesheet_filed < d.fir:
        flags.append(_flag("FILING_PREDATES_FIR", Severity.high,
                           "Charge sheet filing date precedes FIR date."))
    if d.offence and d.fir and (d.fir - d.offence).days > 30:
        flags.append(_flag(
            "DELAYED_FIR", Severity.medium,
            f"FIR lodged {(d.fir - d.offence).days} days after the offence — "
            f"unexplained delay is a standard defense ground."))

    case.verification_flags = flags
    high = sum(1 for f in flags if f.severity == Severity.high)
    print(f"[verify] stage 6 done: {len(flags)} flags ({high} high severity)")
    return case
