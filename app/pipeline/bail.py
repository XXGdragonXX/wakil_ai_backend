"""
Bail-drafting stage: stub for now.

Establishes the /generate-bail-application API shape ahead of the real
drafting logic. Once implemented, this stage drafts a bail application from
facts already resolved by /extract for the given accused -- custody_status,
bailable/cognizable per charged section (via the statute KB), and the
offence/FIR/chargesheet-filed dates -- templated per whether the offence is
bailable (matter of right) or non-bailable (discretionary grounds).
"""
from __future__ import annotations

from ..models import BailApplicationResult, CaseJSON


def generate_bail_application(case: CaseJSON, accused_id: str | None = None) -> BailApplicationResult:
    return BailApplicationResult(case_id=case.case_id, accused_id=accused_id)
