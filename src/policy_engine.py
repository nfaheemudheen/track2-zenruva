"""Deterministic OPD claim adjudication engine.

The engine consumes an ExtractedBill and applies only the rules supplied in the
challenge README. It never looks at filenames or label files.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from .config import (
    DEFAULT_POLICY,
    REASON_CONSULT_CAP,
    REASON_DUPLICATE,
    REASON_EXCLUDED,
    REASON_MEDS_NO_RX,
    REASON_OUTSIDE_PERIOD,
    REASON_TOTAL_MISMATCH,
    REASON_UNCLEAR,
    Policy,
)
from .extractor import ExtractedBill, money


@dataclass
class DecisionResult:
    decision: str
    eligible_amount: float
    reasons: list[str] = field(default_factory=list)
    checks: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "eligible_amount": money(self.eligible_amount),
            "reasons": list(self.reasons),
            "checks": self.checks,
        }


def duplicate_key(bill: ExtractedBill) -> str | None:
    """Identity of a physical bill for duplicate-submission detection."""
    if not bill.provider_name or not bill.bill_number:
        return None
    provider = "".join(ch for ch in bill.provider_name.lower() if ch.isalnum())
    number = "".join(ch for ch in bill.bill_number.lower() if ch.isalnum())
    return f"{provider}:{number}"


def _missing_fields(bill: ExtractedBill) -> list[str]:
    missing: list[str] = []
    if not bill.provider_name:
        missing.append("provider_name")
    if not bill.bill_number:
        missing.append("bill_number")
    if not bill.bill_date:
        missing.append("bill_date")
    if not bill.patient_name:
        missing.append("patient_name")
    if bill.printed_total is None:
        missing.append("printed_total")
    if not bill.line_items:
        missing.append("line_items")
    if bill.printed_total is not None and bill.printed_total < 0:
        missing.append("printed_total")
    return missing


def adjudicate(
    bill: ExtractedBill,
    seen_bill_keys: set[str] | None = None,
    policy: Policy = DEFAULT_POLICY,
) -> DecisionResult:
    seen = seen_bill_keys if seen_bill_keys is not None else set()
    checks: dict = {}

    # 1. Unclear / missing critical information -> human review.
    missing = _missing_fields(bill)
    if bill.ocr_confidence < policy.confidence_review_threshold:
        missing.append(f"low OCR confidence ({bill.ocr_confidence:.2f})")
    checks["missing_fields"] = missing
    if missing:
        return DecisionResult(
            decision="manual_review",
            eligible_amount=0.0,
            reasons=[f"{REASON_UNCLEAR}: {', '.join(missing)}"],
            checks=checks,
        )

    # 2. Printed total must reconcile with line items. If not, pay nothing for
    #    now and send to a human reviewer.
    line_sum = round(sum(item.amount for item in bill.line_items), 2)
    checks["line_items_sum"] = money(line_sum)
    checks["printed_total"] = money(bill.printed_total)
    if abs(line_sum - float(bill.printed_total)) > policy.total_tolerance:
        return DecisionResult(
            decision="manual_review",
            eligible_amount=0.0,
            reasons=[REASON_TOTAL_MISMATCH],
            checks=checks,
        )

    # 3. Duplicate submission (first submission is adjudicated normally; later
    #    copies are rejected).
    key = duplicate_key(bill)
    checks["duplicate_key"] = key
    if key and key in seen:
        return DecisionResult(
            decision="reject",
            eligible_amount=0.0,
            reasons=[REASON_DUPLICATE],
            checks=checks,
        )

    # 4. Policy period is inclusive.
    try:
        bill_day = date.fromisoformat(bill.bill_date)
    except (TypeError, ValueError):
        return DecisionResult(
            decision="manual_review",
            eligible_amount=0.0,
            reasons=[f"{REASON_UNCLEAR}: bill_date"],
            checks=checks,
        )
    checks["bill_date"] = bill.bill_date
    if not (policy.period_start <= bill_day <= policy.period_end):
        return DecisionResult(
            decision="reject",
            eligible_amount=0.0,
            reasons=[REASON_OUTSIDE_PERIOD],
            checks=checks,
        )

    # 5. Item-level coverage.
    consultation_total = sum(i.amount for i in bill.line_items if i.category == "consultation")
    diagnostics_total = sum(i.amount for i in bill.line_items if i.category == "diagnostics")
    pharmacy_total = sum(i.amount for i in bill.line_items if i.category == "pharmacy")
    excluded_total = sum(i.amount for i in bill.line_items if i.category == "excluded")

    consultation_allowed = min(consultation_total, policy.consultation_cap)
    diagnostics_allowed = diagnostics_total
    if bill.prescription_attached is True:
        pharmacy_allowed = pharmacy_total
    else:
        pharmacy_allowed = 0.0
    excluded_allowed = 0.0

    eligible = round(
        consultation_allowed + diagnostics_allowed + pharmacy_allowed + excluded_allowed,
        2,
    )
    # Never pay more than the reconciled bill total.
    eligible = min(eligible, float(bill.printed_total))

    checks.update(
        {
            "consultation_total": money(consultation_total),
            "consultation_allowed": money(consultation_allowed),
            "diagnostics_total": money(diagnostics_total),
            "diagnostics_allowed": money(diagnostics_allowed),
            "pharmacy_total": money(pharmacy_total),
            "pharmacy_allowed": money(pharmacy_allowed),
            "excluded_total": money(excluded_total),
            "prescription_attached": bill.prescription_attached,
            "eligible_amount": money(eligible),
        }
    )

    reasons: list[str] = []
    if consultation_total > policy.consultation_cap + 0.001:
        reasons.append(REASON_CONSULT_CAP)
    if pharmacy_total > 0 and bill.prescription_attached is not True:
        reasons.append(REASON_MEDS_NO_RX)
    if excluded_total > 0:
        reasons.append(REASON_EXCLUDED)

    if eligible <= 0.001:
        # Nothing covered -> reject. Guarantee an explanatory reason.
        if not reasons:
            reasons.append("no covered items")
        return DecisionResult(
            decision="reject",
            eligible_amount=0.0,
            reasons=reasons,
            checks=checks,
        )

    if eligible >= float(bill.printed_total) - 0.01:
        # Fully covered: no deduction reasons on an approved claim.
        return DecisionResult(
            decision="approve",
            eligible_amount=float(bill.printed_total),
            reasons=[],
            checks=checks,
        )

    return DecisionResult(
        decision="partial",
        eligible_amount=eligible,
        reasons=reasons,
        checks=checks,
    )
