"""Configuration and policy constants for the Track 2 OPD claims engine.

All policy values come directly from the supplied challenge README:
  * Policy period: 1 April 2026 to 31 March 2027
  * Consultations covered up to Rs. 1,000 per visit
  * Diagnostics / lab tests covered in full
  * Medicines covered only with a prescription
  * Supplements, cosmetics and toiletries are not covered
  * Printed total mismatch -> manual_review, pay nothing for now
  * Duplicate bill -> reject
  * Nothing covered -> reject
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Policy:
    period_start: date = date(2026, 4, 1)
    period_end: date = date(2027, 3, 31)
    consultation_cap: float = 1000.0
    # Amounts in this dataset are whole rupees. A difference of Re. 1 or more
    # is treated as a mismatch (the scorer also uses a < 1 rupee tolerance).
    total_tolerance: float = 0.99
    confidence_review_threshold: float = 0.45


DEFAULT_POLICY = Policy()

DECISIONS = ("approve", "partial", "reject", "manual_review")

# Canonical reason strings (the first five mirror the supplied sample labels).
REASON_OUTSIDE_PERIOD = "bill date outside policy period"
REASON_MEDS_NO_RX = "medicines need a prescription"
REASON_EXCLUDED = "supplements and cosmetics are not covered"
REASON_CONSULT_CAP = "consultation capped at Rs. 1000"
REASON_TOTAL_MISMATCH = "printed total does not match line items"
REASON_DUPLICATE = "duplicate bill submission"
REASON_UNCLEAR = "unclear or missing information"

# Provider normalisation lexicon learned from the sample bills. The header
# printed on each bill is mapped to its canonical display name and bill family.
# Unknown providers fall back to a title-cased header line and keyword-based
# family detection.
PROVIDER_ALIASES: dict[str, tuple[str, str]] = {
    "sri sai clinic": ("Sri Sai Clinic", "clinic"),
    "sri lakshmi medicals": ("Sri Lakshmi Medicals", "pharmacy"),
    "green cross chemists": ("Green Cross Chemists", "pharmacy"),
    "riverside medicals": ("Riverside Medicals", "pharmacy"),
    "town hall medicals": ("Town Hall Medicals", "pharmacy"),
    "silverline labs": ("Silverline Labs", "lab"),
    "kaveri medical centre": ("Kaveri Medical Centre", "clinic"),
    "kaveri medical center": ("Kaveri Medical Centre", "clinic"),
    "carepoint pharmacy": ("CarePoint Pharmacy", "pharmacy"),
    "neem tree polyclinic": ("Neem Tree Polyclinic", "clinic"),
    "pulse diagnostics": ("Pulse Diagnostics", "lab"),
    "greenleaf diagnostics": ("GreenLeaf Diagnostics", "lab"),
    "bluebell multispeciality clinic": ("Bluebell Multispeciality Clinic", "clinic"),
}

# Keyword rules for classifying line items. Order matters:
# diagnostics are checked before the generic supplement keyword so that a lab
# test such as "Vitamin D (25-OH)" is a diagnostic, while "Multivitamin
# capsules" is an excluded supplement.
CONSULTATION_KEYWORDS = (
    "consultation",
    "consultation fee",
    "doctor's fee",
    "doctor s fee",
    "doctors fee",
    "doctor fee",
    "opd fee",
    "visit fee",
    "specialist fee",
    "follow-up",
    "follow up",
)

DIAGNOSTIC_KEYWORDS = (
    "x-ray",
    "xray",
    "x ray",
    "ecg",
    "ekg",
    "cbc",
    "complete blood count",
    "blood count",
    "blood sugar",
    "fasting blood",
    "fasting sugar",
    "lipid profile",
    "thyroid profile",
    "thyroid",
    "vitamin d",
    "25-oh",
    "25 oh",
    "hba1c",
    "urine routine",
    "urine test",
    "urinalysis",
    "profile",
    "ultrasound",
    "sonography",
    "mri",
    "ct scan",
    "culture",
    "creatinine",
    "hemogram",
    "pathology",
)

EXCLUDED_KEYWORDS = (
    "multivitamin",
    "multi-vitamin",
    "multivitamins",
    "whey protein",
    "protein powder",
    "protein supplement",
    "sunscreen",
    "sun screen",
    "spf",
    "face wash",
    "facewash",
    "hair serum",
    "hair oil",
    "shampoo",
    "conditioner",
    "serum",
    "lotion",
    "moisturizer",
    "moisturiser",
    "cosmetic",
    "cosmetics",
    "toiletry",
    "toiletries",
    "soap",
    "deodorant",
    "perfume",
    "toothpaste",
    "supplement",
    "supplements",
    "nutrition",
    "nutraceutical",
    "collagen",
    "biotin",
)

PHARMACY_KEYWORDS = (
    "tablet",
    "tab",
    "capsule",
    "cap",
    "syrup",
    "sachet",
    "injection",
    "ointment",
    "drops",
    "medicine",
    "ors",
    "mg",
    "ml",
)
