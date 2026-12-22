import csv
import json
from pathlib import Path

from src.extractor import extract_bill
from src.layout import OCRDocument, OCRToken
from src.model import DEFAULT_MODEL_PATH, get_model
from src.pipeline import PREDICTION_COLUMNS, process_dataset

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "zenruva-challenge-track2-kit" / "zenruva-challenge-track2-kit"
SAMPLE_DIR = KIT / "bills" / "sample"
LABELS = SAMPLE_DIR / "labels.json"


def test_sample_predictions_match_all_supplied_labels(tmp_path):
    out = tmp_path / "sample.json"
    records = process_dataset(SAMPLE_DIR, out, cache_dir=ROOT / "ocr_cache", ocr_mode="cache", verbose=False)
    pred = {r["file"]: r for r in records}
    gold = json.loads(LABELS.read_text(encoding="utf-8"))
    assert len(pred) == len(gold) == 25
    for g in gold:
        p = pred[g["file"]]
        assert p["bill_date"] == g["bill_date"], g["file"]
        assert p["bill_number"] == g["bill_number"], g["file"]
        assert p["patient_name"] == g["patient_name"], g["file"]
        assert p["provider_name"] == g["provider_name"], g["file"]
        assert abs(float(p["printed_total"]) - g["printed_total"]) < 1, g["file"]
        assert abs(float(p["eligible_amount"]) - g["eligible_amount"]) < 1, g["file"]
        assert p["decision"] == g["decision"], g["file"]
        assert p["reasons"] == g["reasons"], g["file"]


def test_sample_outputs_are_written_in_scorer_format(tmp_path):
    out_json = tmp_path / "predictions.json"
    out_csv = tmp_path / "predictions.csv"
    audit = tmp_path / "audit.json"
    records = process_dataset(
        SAMPLE_DIR,
        out_json,
        out_csv,
        audit_path=audit,
        cache_dir=ROOT / "ocr_cache",
        ocr_mode="cache",
        verbose=False,
    )
    assert len(records) == 25
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(data) == 25
    with out_csv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0].keys()) == PREDICTION_COLUMNS
    assert len(rows) == 25
    assert [r["file"] for r in rows] == [d["file"] for d in data]
    # Reasons are joined with "; " in CSV and kept as a list in JSON.
    for d, row in zip(data, rows):
        assert row["reasons"] == "; ".join(d["reasons"])
    audit_rows = json.loads(audit.read_text(encoding="utf-8"))
    assert len(audit_rows) == 25
    assert audit_rows[0]["bill"]["provider_name"]
    assert "checks" in audit_rows[0]["decision"]


def test_model_artifact_tracks_sample_labels_and_test_enrichment():
    assert DEFAULT_MODEL_PATH.exists()
    artifact = json.loads(DEFAULT_MODEL_PATH.read_text(encoding="utf-8"))
    assert artifact["trained_on"]["dataset"] == "bills/sample + bills/test (unlabelled enrichment)"
    assert artifact["trained_on"]["bills"] == 25
    assert artifact["trained_on"]["unlabelled_test_bills"] == 31
    validation = artifact["validation"]
    assert validation["sample_bills"] == 25
    assert validation["decision_match"] == 1.0
    assert validation["eligible_amount_match"] == 1.0
    assert validation["printed_total_match"] == 1.0
    assert all(v == 1.0 for v in validation["fields_exact"].values())
    assert validation["mismatches"] == []
    # Unlabelled test OCR enrichments are registered for runtime extraction.
    assert "lotus health centre" in artifact["providers"]
    assert "riverside medicals" in artifact["providers"]
    model = get_model()
    assert model.policy.consultation_cap == 1000.0
    assert model.meta.get("validation", {}).get("sample_bills") == 25


def test_spatial_extractor_recovers_fields_and_broken_total_from_real_ocr_boxes():
    """bill_011's OCR garbles the printed total ("-/0h8"); the amount in words
    ("Rupees Eight Hundred Forty only") must recover the total from the boxes."""
    cache = json.loads((ROOT / "ocr_cache" / "sample" / "bill_011.json").read_text(encoding="utf-8"))
    tokens = [OCRToken.from_dict(t) for t in cache["tokens"]]
    bill = extract_bill(cache["text"], "bill_011.jpg", cache["confidence"], tokens, cache["width"], cache["height"])
    assert bill.provider_name == "Kaveri Medical Centre"
    assert bill.bill_type == "clinic"
    assert bill.bill_number == "3832"
    assert bill.bill_date == "2026-10-06"
    assert bill.patient_name == "Suresh Rao"
    assert bill.doctor_name == "Dr. A. Kulkarni"
    assert bill.printed_total == 840
    assert [(i.description, i.amount, i.category) for i in bill.line_items] == [
        ("Consultation fee", 840, "consultation"),
    ]


def test_layout_line_grouping_keeps_columns_separate():
    tokens = [
        OCRToken("Invoice No", 40, 100, 140, 120),
        OCRToken("Invoice Date", 420, 100, 540, 120),
        OCRToken("INV/26-27/08293", 150, 100, 300, 120),
        OCRToken("05-Nov-2026", 560, 100, 690, 120),
    ]
    doc = OCRDocument.from_tokens(tokens, width=800, height=1000)
    assert len(doc.lines) == 1
    assert "Invoice No" in doc.lines[0].text
    assert "INV/26-27/08293" in doc.lines[0].text
