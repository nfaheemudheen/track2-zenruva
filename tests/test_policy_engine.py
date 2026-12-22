from src.extractor import ExtractedBill, LineItem
from src.policy_engine import adjudicate, duplicate_key


def make_bill(**overrides):
    base = dict(
        file="x.jpg",
        bill_type="clinic",
        provider_name="Test Clinic",
        bill_number="B-1",
        bill_date="2026-06-01",
        patient_name="Test Patient",
        doctor_name="Dr. A. Doctor",
        line_items=[LineItem("Consultation fee", "consultation", 1, 800)],
        printed_total=800,
        prescription_attached=None,
    )
    base.update(overrides)
    return ExtractedBill(**base)


def test_approve_simple_consultation():
    res = adjudicate(make_bill())
    assert res.decision == "approve"
    assert res.eligible_amount == 800
    assert res.reasons == []


def test_consultation_cap_partial():
    res = adjudicate(make_bill(line_items=[LineItem("Specialist consultation", "consultation", 1, 1150)], printed_total=1150))
    assert res.decision == "partial"
    assert res.eligible_amount == 1000
    assert res.reasons == ["consultation capped at Rs. 1000"]


def test_diagnostics_covered_in_full():
    res = adjudicate(make_bill(
        bill_type="lab",
        line_items=[LineItem("Lipid profile", "diagnostics", 1, 1200), LineItem("ECG", "diagnostics", 1, 300)],
        printed_total=1500,
    ))
    assert res.decision == "approve"
    assert res.eligible_amount == 1500


def test_medicines_require_prescription():
    items = [LineItem("ORS sachet", "pharmacy", 4, 91), LineItem("Cetirizine 10mg Tab", "pharmacy", 10, 30)]
    res = adjudicate(make_bill(line_items=items, printed_total=121, prescription_attached=False))
    assert res.decision == "reject"
    assert res.eligible_amount == 0
    assert res.reasons == ["medicines need a prescription"]


def test_clinic_consultation_plus_uncovered_medicines_partial():
    items = [LineItem("Follow-up consultation", "consultation", 1, 370), LineItem("Metformin 500mg Tab", "pharmacy", 30, 82)]
    res = adjudicate(make_bill(line_items=items, printed_total=452, prescription_attached=False))
    assert res.decision == "partial"
    assert res.eligible_amount == 370
    assert res.reasons == ["medicines need a prescription"]


def test_medicines_covered_with_prescription():
    items = [LineItem("Cetirizine 10mg Tab", "pharmacy", 10, 37), LineItem("Metformin 500mg Tab", "pharmacy", 30, 40)]
    res = adjudicate(make_bill(bill_type="pharmacy", line_items=items, printed_total=77, prescription_attached=True))
    assert res.decision == "approve"
    assert res.eligible_amount == 77


def test_excluded_only_rejected():
    items = [LineItem("Multivitamin capsules", "excluded", 30, 575)]
    res = adjudicate(make_bill(bill_type="pharmacy", line_items=items, printed_total=575, prescription_attached=True))
    assert res.decision == "reject"
    assert res.eligible_amount == 0
    assert res.reasons == ["supplements and cosmetics are not covered"]


def test_excluded_plus_covered_partial():
    items = [LineItem("Cough syrup 100ml", "pharmacy", 1, 96), LineItem("Sunscreen SPF 50, 50", "excluded", 1, 631)]
    res = adjudicate(make_bill(bill_type="pharmacy", line_items=items, printed_total=727, prescription_attached=True))
    assert res.decision == "partial"
    assert res.eligible_amount == 96
    assert res.reasons == ["supplements and cosmetics are not covered"]


def test_total_mismatch_manual_review_even_if_otherwise_partial():
    items = [LineItem("Specialist consultation", "consultation", 1, 1400), LineItem("Cetirizine 10mg Tab", "pharmacy", 10, 33)]
    res = adjudicate(make_bill(line_items=items, printed_total=1533, prescription_attached=True))
    assert res.decision == "manual_review"
    assert res.eligible_amount == 0
    assert res.reasons == ["printed total does not match line items"]


def test_policy_period_boundaries():
    assert adjudicate(make_bill(bill_date="2026-04-01")).decision == "approve"
    assert adjudicate(make_bill(bill_date="2027-03-31")).decision == "approve"
    for d in ("2026-03-31", "2027-04-01", "2026-01-28"):
        res = adjudicate(make_bill(bill_date=d))
        assert res.decision == "reject"
        assert res.eligible_amount == 0
        assert res.reasons == ["bill date outside policy period"]


def test_duplicate_bill_rejected_only_on_second_submission():
    first = make_bill()
    second = make_bill(file="y.jpg")
    seen = set()
    res1 = adjudicate(first, seen)
    key = duplicate_key(first)
    seen.add(key)
    res2 = adjudicate(second, seen)
    assert res1.decision == "approve"
    assert res2.decision == "reject"
    assert res2.eligible_amount == 0
    assert res2.reasons == ["duplicate bill submission"]


def test_unclear_missing_fields_manual_review():
    res = adjudicate(make_bill(bill_date=None))
    assert res.decision == "manual_review"
    assert res.eligible_amount == 0
    assert "bill_date" in res.reasons[0]


def test_low_ocr_confidence_manual_review():
    res = adjudicate(make_bill(ocr_confidence=0.2))
    assert res.decision == "manual_review"
    assert "low OCR confidence" in res.reasons[0]


def test_consultation_cap_applies_to_combined_consultations_per_visit():
    items = [LineItem("Consultation fee", "consultation", 1, 700), LineItem("Follow-up consultation", "consultation", 1, 500)]
    res = adjudicate(make_bill(line_items=items, printed_total=1200))
    assert res.decision == "partial"
    assert res.eligible_amount == 1000
