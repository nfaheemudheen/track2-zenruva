from src.layout import OCRToken

from src.extractor import classify_item, extract_bill, parse_date_token


def test_date_formats_to_iso():
    cases = {
        "10/03/2027": "2027-03-10",
        "22.04.26": "2026-04-22",
        "15-Jun-2026": "2026-06-15",
        "25-Jul-2026": "2026-07-25",
        "2/1/2027": "2027-01-02",
        "05-Mar-2026": "2026-03-05",
        "6/8/2026": "2026-08-06",
        "27-12-2026": "2026-12-27",
        "21-02-2027": "2027-02-21",
        "25/3/2027": "2027-03-25",
        "14-Dec-2026": "2026-12-14",
        "05.04.26": "2026-04-05",
    }
    for raw, expected in cases.items():
        assert parse_date_token(raw) == expected, raw


def test_category_classifier_order():
    assert classify_item("Vitamin D (25-OH)", "lab") == "diagnostics"
    assert classify_item("Follow-up consultation", "lab") == "consultation"
    assert classify_item("Multivitamin capsules", "pharmacy") == "excluded"
    assert classify_item("Sunscreen SPF 50, 50", "pharmacy") == "excluded"
    assert classify_item("Face wash 100g", "pharmacy") == "excluded"
    assert classify_item("Hair serum 100ml", "pharmacy") == "excluded"
    assert classify_item("Whey protein 500g", "pharmacy") == "excluded"
    assert classify_item("ORS sachet", "pharmacy") == "pharmacy"
    assert classify_item("Cough syrup 100ml", "pharmacy") == "pharmacy"
    assert classify_item("Doctor's fee (OPD)", "clinic") == "consultation"
    assert classify_item("Complete blood count (CBC)", "clinic") == "diagnostics"
    assert classify_item("HbA1c", "clinic") == "diagnostics"


def test_extract_handwritten_clinic_bill():
    text = """Kaveri Medical Centre
Dr. N. Hegde
BILL / RECEIPT
No. OP-87090
Date: 16-11-2026
Name: Fathima Sharma
S.No Particulars Amount (Rs.)
1 Specialist consultation 1,150
2 ORS sachet x 4 96
3 Metformin 500mg Tab x 30 74
TOTAL 1,320
No prescription
"""
    bill = extract_bill(text, "x.jpg")
    assert bill.provider_name == "Kaveri Medical Centre"
    assert bill.bill_type == "clinic"
    assert bill.bill_number == "OP-87090"
    assert bill.bill_date == "2026-11-16"
    assert bill.patient_name == "Fathima Sharma"
    assert bill.doctor_name == "Dr. N. Hegde"
    assert bill.printed_total == 1320
    assert bill.prescription_attached is False
    assert [(i.description, i.qty, i.amount, i.category) for i in bill.line_items] == [
        ("Specialist consultation", 1, 1150, "consultation"),
        ("ORS sachet", 4, 96, "pharmacy"),
        ("Metformin 500mg Tab", 30, 74, "pharmacy"),
    ]


def test_extract_pharmacy_bill_split_item_lines():
    text = """TOWN HALL MEDICALS
GSTIN: 29RKALC1467C1Z4
TAX INVOICE
Bill: CS/96706 13.01.27
Patient: Deepa Joshi
Dr: Dr. P. George
Rx No: 4739
Item Qty Batch Exp
Rate Amount
Azithromycin 500mg T 3 B3703 12/29
27.91 84.00
Amoxicillin 500mg Ca 10 C4947 06/29
12.04 120.00
Gross Amount 204.00
NET AMOUNT 204.00
"""
    bill = extract_bill(text, "x.jpg")
    assert bill.provider_name == "Town Hall Medicals"
    assert bill.bill_type == "pharmacy"
    assert bill.bill_number == "CS/96706"
    assert bill.bill_date == "2027-01-13"
    assert bill.patient_name == "Deepa Joshi"
    assert bill.doctor_name == "Dr. P. George"
    assert bill.prescription_attached is True
    assert bill.printed_total == 204
    assert [(i.description, i.qty, i.amount, i.category) for i in bill.line_items] == [
        ("Azithromycin 500mg T", 3, 84, "pharmacy"),
        ("Amoxicillin 500mg Ca", 10, 120, "pharmacy"),
    ]


def test_extract_pharmacy_self_means_no_prescription():
    text = """GREEN CROSS CHEMISTS
TAX INVOICE
Bill: CS/31408 15.09.26
Patient: Rohan Khan
Dr: SELF
Item Qty Batch Exp
Rate Amount
Face wash 100g 1 N76291 02/27
256.15 256.00
Gross Amount 256.00
NET AMOUNT 256.00
"""
    bill = extract_bill(text, "x.jpg")
    assert bill.doctor_name is None
    assert bill.prescription_attached is False
    assert bill.line_items[0].category == "excluded"


def test_extract_lab_invoice_prefers_net_payable():
    text = """Silverline Labs
Pathology & Imaging
INVOICE
Invoice No : INV/26-27/09319
Patient : Meera Fernandes
Referred by : Self
Invoice Date : 21-02-2027
Code Test / Service Amount (Rs.)
T108 Vitamin D (25-OH) 1,120.00
Gross amount 1,120.00
Discount 0.00
Net payable 2,120.00
"""
    bill = extract_bill(text, "x.jpg")
    assert bill.provider_name == "Silverline Labs"
    assert bill.bill_type == "lab"
    assert bill.bill_number == "INV/26-27/09319"
    assert bill.bill_date == "2027-02-21"
    assert bill.patient_name == "Meera Fernandes"
    assert bill.doctor_name is None
    assert bill.prescription_attached is None
    assert bill.printed_total == 2120
    assert [(i.description, i.amount, i.category) for i in bill.line_items] == [
        ("Vitamin D (25-OH)", 1120, "diagnostics")
    ]


def test_clinic_prescription_note_variants():
    base = """Bluebell Multispeciality Clinic
Dr. S. Raman
CASH BILL
No. OP-1
Date: 11/3/2027
Name: Ananya Fernandes
S.No Particulars Amount (Rs.)
1 Doctor's fee (OPD) 340
TOTAL 340
"""
    assert extract_bill(base + "Medicines as per prescription (attached)\n", "x.jpg").prescription_attached is True
    assert extract_bill(base + "No prescription\n", "x.jpg").prescription_attached is False
    assert extract_bill(base, "x.jpg").prescription_attached is None


def test_unknown_provider_and_missing_fields_are_flagged():
    bill = extract_bill("Some New Clinic\nOPD BILL\nDate: 01/05/2026\n", "x.jpg")
    assert bill.provider_name == "Some New Clinic"
    assert bill.bill_date == "2026-05-01"
    assert "bill number not found" in bill.warnings
    assert "patient name not found" in bill.warnings


def test_date_ocr_confusions_are_repaired():
    assert parse_date_token("Date:1611/2026") == "2026-11-16"
    assert parse_date_token("25-Ju1-2026") == "2026-07-25"


def test_test_bill_107_date_and_items_from_flattened_ocr():
    text = """Lotus Health Centre
Multispeciality Clinic Dr.P. George
CASH BILL
No. OP-99487
Name: Joseph Nair Date:1611/2026
S.No Particulars
Specialist consultation Amount (Rs.)
2 urine routine 1360/-
200/-
TOTAL 15601-
Receivedwith thanks: Rupees one Thousand Five Hundred Sixty only
"""
    bill = extract_bill(text, "bill_107.jpg")
    assert bill.bill_date == "2026-11-16"
    assert [i.amount for i in bill.line_items] == [1360, 200]
    assert bill.printed_total == 1560


def test_test_bill_117_uses_amount_column_when_rate_is_next_line():
    text = """RIVERSIDE MEDICALS
TAX INVOICE
BiLl:CS/97873 21.05.26
Patient:Priya Khan
Dr:Dr.S.Raman
RxNo:5053
Qty Batch Exp
Item Rate Amount
Cetirizine 10mg Tab 10 N80392 06/28 29.00
2.92
Metformin 500mg Tab 30 H5088506/29 56.00
1.88
Multivitamin capsule 30 N8045901/28 577.00
19.24
Sunscreen SPF 50,50 1 C26776 12/28 608.00
607.96
1270.00
Gross Amou
"""
    bill = extract_bill(text, "bill_117.jpg")
    assert bill.bill_date == "2026-05-21"
    assert [i.amount for i in bill.line_items] == [29, 56, 577, 608]


def _token(text: str, x0: float, y0: float, x1: float | None = None, height: float = 32.0) -> OCRToken:
    return OCRToken(text, x0, y0, x1 if x1 is not None else x0 + 120.0, y0 + height, 0.95)


def test_spatial_clinic_repairs_date_bill_number_and_total():
    # Mimics OCR where '/' in '1560/-' becomes '1' and the 'No.' box overlaps its value.
    tokens = [
        _token("Lotus Health Centre", 239, 138, 666, 78),
        _token("CASH BILL", 546, 319, 695),
        _token("No.", 148, 357, 211, 28),
        _token("OP-99487", 194, 351, 343, 47),
        _token("Date:1611/2026", 694, 387, 888, 43),
        _token("Name:", 146, 413, 220, 32),
        _token("Joseph Nair", 224, 412, 401, 44),
        _token("S.No", 151, 496, 204, 29),
        _token("Particulars", 229, 500, 341, 33),
        _token("Amount (Rs.)", 879, 535, 1000, 37),
        _token("Specialist consultation", 230, 544, 571, 51),
        _token("1360/-", 957, 577, 1041, 46),
        _token("2", 161, 596, 183, 24),
        _token("urine routine", 228, 597, 433, 41),
        _token("200/-", 956, 629, 1036, 41),
        _token("TOTAL", 759, 825, 843, 32),
        _token("15601-", 933, 819, 1026, 48),
        _token("Rupees one Thousand Five Hundred Sixty only", 357, 874, 940, 57),
    ]
    text = "\n".join(t.text for t in tokens)
    bill = extract_bill(text, "clinic.jpg", 0.96, tokens, 1200.0, 1349.0)
    assert bill.bill_number == "OP-99487"
    assert bill.bill_date == "2026-11-16"
    assert bill.patient_name == "Joseph Nair"
    assert bill.printed_total == 1560
    assert [i.amount for i in bill.line_items] == [1360, 200]


def test_spatial_pharmacy_uses_amount_column_not_rate_column():
    # Amount values (29..608) sit in the rightmost column; Rate values (2.92..607.96)
    # overlap the same horizontal band and must never be paired with descriptions.
    tokens = [
        _token("RIVERSIDE MEDICALS", 193, 82, 504, 41),
        _token("BiLl:CS/97873", 79, 351, 261, 33),
        _token("21.05.26", 404, 341, 506, 30),
        _token("Patient:Priya Khan", 82, 412, 326, 36),
        _token("Item", 89, 546, 147, 24),
        _token("Rate", 384, 559, 442, 27),
        _token("Amount", 552, 548, 631, 30),
        _token("Cetirizine 10mg Tab", 96, 622, 335, 42),
        _token("29.00", 565, 634, 633, 32),
        _token("2.92", 386, 644, 445, 33),
        _token("Metformin 500mg Tab", 96, 681, 337, 45),
        _token("56.00", 566, 693, 634, 30),
        _token("1.88", 388, 704, 447, 31),
        _token("Multivitamin capsule", 101, 741, 352, 42),
        _token("577.00", 557, 751, 634, 30),
        _token("19.24", 380, 762, 449, 31),
        _token("Sunscreen SPF 50,50", 104, 798, 355, 44),
        _token("608.00", 558, 807, 635, 33),
        _token("607.96", 370, 821, 450, 32),
        _token("1270.00", 547, 865, 636, 32),
        _token("Gross Amount", 110, 894, 261, 35),
        _token("1370.00", 548, 920, 637, 33),
        _token("NET AMOUNT", 111, 952, 239, 36),
    ]
    text = "\n".join(t.text for t in tokens)
    bill = extract_bill(text, "pharmacy.jpg", 0.97, tokens, 700.0, 1234.0)
    assert [i.amount for i in bill.line_items] == [29, 56, 577, 608]
    # Gross and Net disagree by one OCR digit; reconcile with the printed items.
    assert bill.printed_total == 1270
