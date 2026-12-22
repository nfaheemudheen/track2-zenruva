"""Turn OCR output (text + word boxes) into a structured medical bill.

The parser is layout-aware: descriptions sit in the left column, amounts in the
right column, and header labels sit beside their values. It understands the
three bill families in the dataset (clinic receipts, pharmacy till rolls and lab
invoices) and falls back to line-based parsing when only raw text is available.
"""
from __future__ import annotations

import itertools
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from difflib import SequenceMatcher, get_close_matches

from .config import (
    CONSULTATION_KEYWORDS,
    DIAGNOSTIC_KEYWORDS,
    EXCLUDED_KEYWORDS,
    PHARMACY_KEYWORDS,
    PROVIDER_ALIASES,
)
from .layout import OCRDocument, OCRToken, TextLine
from .model import ClaimsModel, get_model

MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}

NUM = r"\d[\d,]*(?:\.\d{1,2})?"
DATE_NUM_RE = re.compile(r"(?<![\d/.-])(\d{1,2})\s*[/.\-]\s*(\d{1,2})\s*[/.\-]\s*(\d{2,4})(?![\d/.-])")
DATE_MONTH_RE = re.compile(
    r"(?<![\d/.-])(\d{1,2})[\s\-./]+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|"
    r"Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t|tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)[\s\-.,/]+(\d{2,4})(?!\d)",
    re.IGNORECASE,
)
DATE_ISO_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
MONEY_RE = re.compile(r"(?<![\d.])(\d[\d,]*(?:\.\d{1,2})?)(?![\d])")
AMOUNT_TOKEN_RE = re.compile(r"^\s*(?:Rs\.?\s*)?(\d[\d,]*(?:\.\d{1,2})?)\s*(?:/-|-)?\s*$", re.IGNORECASE)
# "1560/-" is often OCR'd as "15601-" when the slash is read as a '1'.
SLASH_AS_ONE_RE = re.compile(r"^\s*(?:Rs\.?\s*)?(\d[\d,]*(?:\.\d{1,2})?)1-\s*$", re.IGNORECASE)
# A date whose separator between day and month was dropped, e.g. "16/11/2026" -> "1611/2026".
DATE_COMPACT_RE = re.compile(r"(?<![\d/.-])(\d{2})(\d{2})[/.\-](\d{2,4})(?![\d/.-])")

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100000, "lakhs": 100000, "million": 1000000}
_NUMBER_WORDS = sorted(set(_UNITS) | set(_SCALES) | {"and"}, key=len, reverse=True)


@dataclass
class LineItem:
    description: str
    category: str
    qty: int
    amount: float
    raw_amount: str | None = None

    def to_dict(self) -> dict:
        return {
            "description": self.description,
            "category": self.category,
            "qty": self.qty,
            "amount": money(self.amount),
        }


@dataclass
class ExtractedBill:
    file: str
    bill_type: str | None = None
    provider_name: str | None = None
    bill_number: str | None = None
    bill_date: str | None = None
    patient_name: str | None = None
    doctor_name: str | None = None
    line_items: list[LineItem] = field(default_factory=list)
    printed_total: float | None = None
    prescription_attached: bool | None = None
    ocr_confidence: float = 1.0
    warnings: list[str] = field(default_factory=list)
    raw_text: str = ""

    def to_audit_dict(self) -> dict:
        return {
            "file": self.file,
            "bill_type": self.bill_type,
            "provider_name": self.provider_name,
            "bill_number": self.bill_number,
            "bill_date": self.bill_date,
            "patient_name": self.patient_name,
            "doctor_name": self.doctor_name,
            "line_items": [item.to_dict() for item in self.line_items],
            "printed_total": money(self.printed_total) if self.printed_total is not None else None,
            "prescription_attached": self.prescription_attached,
            "ocr_confidence": round(float(self.ocr_confidence), 3),
            "warnings": list(self.warnings),
        }


def money(value: float | int | None) -> float | int | None:
    if value is None:
        return None
    value = round(float(value), 2)
    if abs(value - round(value)) < 1e-9:
        return int(round(value))
    return value


def _clean_line(line: str) -> str:
    line = unicodedata.normalize("NFKC", line)
    line = line.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    return re.sub(r"\s+", " ", line).strip()


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _parse_amount(token: str) -> float | None:
    token = token.replace(",", "").replace("Rs.", "").replace("Rs", "").replace("/-", "")
    token = token.strip().rstrip("-").strip()
    try:
        return round(float(token), 2)
    except ValueError:
        return None


def _parse_amount_token(text: str) -> float | None:
    raw = text or ""
    m = SLASH_AS_ONE_RE.match(raw)
    if m:
        return _parse_amount(m.group(1))
    m = AMOUNT_TOKEN_RE.match(raw)
    if not m:
        return None
    return _parse_amount(m.group(1))


def _is_amount_token(token: OCRToken) -> bool:
    return _parse_amount_token(token.text) is not None


def _smart_name(value: str, model: ClaimsModel | None = None) -> str:
    value = re.sub(r"\s+", " ", value or "").strip(" :;,-")
    if not value:
        return ""

    value = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", value)
    value = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", value)
    value = re.sub(r"\s+", " ", value).strip()

    words = model.name_words if model else set()

    if words:
        corrected = []

        for word in value.split():
            key = word.lower()

            if key in words:
                corrected.append(key.capitalize())
                continue

            candidates = [
                candidate for candidate in words
                if len(candidate) >= 3
                and len(candidate) == len(key)
                and sum(a != b for a, b in zip(candidate, key)) == 1
            ]

            if len(candidates) == 1:
                corrected.append(candidates[0].capitalize())
            else:
                corrected.append(word)

        value = " ".join(corrected)

        if " " not in value and len(value) >= 10 and value.isalpha():
            segmented = _segment_lexicon(value.lower(), words)
            if segmented:
                value = " ".join(w.capitalize() for w in segmented)

    return value

def _segment_lexicon(text: str, words: set[str]) -> list[str] | None:
    n = len(text)
    max_len = max((len(w) for w in words), default=0)
    dp: list[list[str] | None] = [None] * (n + 1)
    dp[0] = []
    for i in range(n):
        if dp[i] is None:
            continue
        for j in range(i + 1, min(n, i + max_len) + 1):
            piece = text[i:j]
            if piece in words and (dp[j] is None or len(dp[i]) + 1 < len(dp[j])):
                dp[j] = dp[i] + [piece]
    return dp[n]


# ---------------------------------------------------------------------------
# Provider and bill family
# ---------------------------------------------------------------------------

def _detect_provider(doc: OCRDocument, model: ClaimsModel) -> tuple[str | None, str | None]:
    lines = [line.text for line in doc.lines]
    header = " ".join(lines[:14])
    header_key = _norm_key(header)
    compact_header = _compact(header)
    for alias, (canonical, bill_type) in model.providers.items():
        compact_alias = _compact(alias)
        if compact_alias and compact_alias in compact_header:
            return canonical, bill_type
    best: tuple[float, str, str] | None = None
    for alias, (canonical, bill_type) in model.providers.items():
        tokens = alias.split()
        hits = sum(1 for tok in tokens if re.search(rf"\b{re.escape(tok)}\b", header_key))
        score = hits / max(len(tokens), 1)
        ratio = SequenceMatcher(None, alias, header_key[: max(len(alias) + 25, 40)]).ratio()
        ratio = max(ratio, score)
        if score >= 0.75 or ratio >= 0.86:
            if best is None or ratio > best[0]:
                best = (ratio, canonical, bill_type)
    if best:
        return best[1], best[2]
    for line in lines[:6]:
        if not line or re.fullmatch(r"[-=_*#.\s]+", line):
            continue
        if re.search(r"\b(invoice|bill|receipt|tax|cash|opd)\b", line, re.I):
            continue
        if re.match(r"^(ph|gstin|dl|reg|no\.?|date|time)\b", line, re.I):
            continue
        letters = re.sub(r"[^A-Za-z& ]", "", line).strip()
        if len(letters) >= 4:
            if letters.isupper():
                letters = " ".join(w.capitalize() for w in letters.split())
            return letters, None
    return None, None


def _infer_bill_type(text: str, provider_type: str | None) -> str:
    low = _compact(text)
    if provider_type:
        return provider_type
    if any(k in low for k in ("sampleid", "pathology", "diagnostics", "testservice", "labinvoice")):
        return "lab"
    if any(k in low for k in ("taxinvoice", "dlno", "rxno", "patient", "gstincluded")):
        return "pharmacy"
    if any(k in low for k in ("opdbill", "cashbill", "billreceipt", "particulars", "consultation")):
        return "clinic"
    return "clinic"


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------

def _to_date(year: int, month: int, day: int) -> str | None:
    if year < 100:
        year = 2000 + year if year < 70 else 1900 + year
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _repair_month_word(word: str) -> str:
    low = word.lower()
    if low in MONTHS:
        return word
    for candidate in (low.replace("1", "l"), low.replace("1", "i"), low.replace("l", "i")):
        if candidate in MONTHS:
            return word[0] + candidate[1:] if word[0].isupper() else candidate
    close = get_close_matches(low, MONTHS.keys(), n=1, cutoff=0.85)
    if close:
        return word[0] + close[0][1:] if word[0].isupper() else close[0]
    return word


def _repair_date_text(text: str) -> str:
    text = re.sub(r"(?i)\b[A-Za-z][A-Za-z1]{2,8}\b", lambda m: _repair_month_word(m.group(0)), text)
    # Restore the missing day/month separator in compact numeric dates ("1611/2026").
    return DATE_COMPACT_RE.sub(lambda m: f"{m.group(1)}/{m.group(2)}/{m.group(3)}", text)


def parse_date_token(token: str) -> str | None:
    token = _repair_date_text(token.strip())
    m = DATE_ISO_RE.search(token)
    if m:
        return _to_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = DATE_MONTH_RE.search(token)
    if m:
        return _to_date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
    m = DATE_NUM_RE.search(token)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        first = _to_date(y, b, a)
        second = _to_date(y, a, b)
        if a > 12 and b <= 12:
            return first
        if b > 12 and a <= 12:
            return second
        return first or second
    return None


def _extract_date_from_text(text: str) -> str | None:
    text = _repair_date_text(text)
    m = DATE_ISO_RE.search(text)
    if m:
        return _to_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = DATE_MONTH_RE.search(text)
    if m:
        return _to_date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))
    m = DATE_NUM_RE.search(text)
    if m:
        return parse_date_token(m.group(0))
    m = DATE_COMPACT_RE.search(text)
    if m:
        return parse_date_token(m.group(0))
    return None


def _find_bill_date(doc: OCRDocument) -> str | None:
    lines = [line.text for line in doc.lines]
    date_label_re = re.compile(r"\b(?:invoice\s*date|bill\s*date|date\s*of\s*bill|dated|date)\b", re.I)
    for line in lines:
        if date_label_re.search(line) and not re.search(r"\b(date\s*of\s*birth|dob|exp|expiry)\b", line, re.I):
            parsed = _extract_date_from_text(line)
            if parsed:
                return parsed
    for line in lines:
        if re.search(r"\b(?:bill|bi[il1]{1,2})\b", line, re.I):
            parsed = _extract_date_from_text(line)
            if parsed:
                return parsed
    skip = re.compile(
        r"\b(batch|exp|expiry|gstin|ph\s*:|reg\.?\s*no|dl\s*no|sample\s*id|age\s*/|age\s*/\s*gender|time\s*:)\b",
        re.I,
    )
    for line in lines:
        if skip.search(line):
            # A line like "Time: 1l:03 8/9/2026" still carries the bill date.
            if re.search(r"\d{1,2}\s*[/.\-]\s*\d{1,2}\s*[/.\-]\s*\d{2,4}", line) and "time" in line.lower():
                parsed = _extract_date_from_text(line)
                if parsed:
                    return parsed
            continue
        parsed = _extract_date_from_text(line)
        if parsed:
            return parsed
    return None


# ---------------------------------------------------------------------------
# Header fields
# ---------------------------------------------------------------------------

def _normalise_invoice_number(raw: str) -> str:
    raw = re.sub(r"^[^A-Za-z0-9]+", "", (raw or "").strip()).strip(":;,.-")
    if raw.upper().startswith("INV"):
        m = re.match(
            r"^INV[I1l|]?\s*[/\\|]?\s*(\d{2})\s*[-–]?\s*(\d{2})\s*[/\\|]?\s*([0-9I1l|]{4,6})$",
            raw,
            re.I,
        )
        if m:
            tail = re.sub(r"[Il|]", "1", m.group(3))
            # OCR sometimes turns the slash before a zero-padded serial into "1".
            if len(tail) == 6 and tail.startswith("10"):
                tail = tail[1:]
            return f"INV/{m.group(1)}-{m.group(2)}/{tail}"
    return raw


def _find_bill_number(doc: OCRDocument) -> str | None:
    tokens = sorted(doc.tokens, key=lambda t: (t.yc, t.x0))
    med_h = doc.median_height
    inline_patterns = [
        re.compile(r"(?:bill|bi[il1]{1,2})\s*[:;]\s*([A-Za-z0-9][A-Za-z0-9/\-]*)", re.I),
        re.compile(r"invoice\s*no\.?\s*[:;\-]\s*([A-Za-z0-9][A-Za-z0-9/\-]*)", re.I),
        re.compile(r"^\s*no\.?\s*[:;\-]?\s*([A-Za-z0-9][A-Za-z0-9/\-]*)", re.I),
    ]
    label_only = re.compile(r"^(?:invoice\s*no\.?|invoice\s*number|bill\s*no\.?|bill\s*number|bill|bi[il1]{1,2}|no\.?)\s*[:\-]?$", re.I)
    for tok in tokens:
        text = tok.text.strip()
        for pat in inline_patterns:
            m = pat.search(text)
            if m:
                value = m.group(1).strip(".,;:")
                if value and value.lower() not in {"date", "time", "patient"}:
                    return _normalise_invoice_number(value)
        if label_only.match(text):
            right = _right_token(doc, tok, max_dy=1.1 * med_h)
            if right:
                value = right.text.strip().lstrip(":;- ").strip()
                value = re.split(r"\s+", value)[0] if value else ""
                if value and not re.fullmatch(r"\d{1,2}[:/.-]\d{1,2}.*", value) and value.lower() not in {"date", "time", "patient"}:
                    return _normalise_invoice_number(value)
    # Last-resort: an invoice-style identifier printed near the top.
    for tok in tokens[:80]:
        text = tok.text.strip().lstrip(":?; ")
        if re.match(r"^(?:INV[A-Za-z0-9/\-]+|CS/\d[A-Za-z0-9/\-]*|OP-\d[A-Za-z0-9/\-]*|B\d{4,})$", text):
            return _normalise_invoice_number(text)
    return None


def _right_token(doc: OCRDocument, label: OCRToken, max_dy: float | None = None) -> OCRToken | None:
    med_h = doc.median_height
    dy_limit = max_dy if max_dy is not None else 1.15 * med_h
    # OCR boxes for a label and its value can overlap slightly on the same row.
    min_x = label.x0 + 0.35 * max(label.x1 - label.x0, 8.0)
    candidates = [
        t for t in doc.tokens
        if t is not label and t.x0 >= min_x and abs(t.yc - label.yc) <= dy_limit
    ]
    # Prefer a value on the same visual row, then the nearest column to the right;
    # this avoids jumping into a second header column on the same line.
    same_row = [t for t in candidates if abs(t.yc - label.yc) <= 0.65 * med_h]
    pool = same_row or candidates
    pool.sort(key=lambda t: (t.x0, abs(t.yc - label.yc)))
    return pool[0] if pool else None


def _clean_patient_value(value: str) -> str:
    value = value.strip().lstrip(":;- ").strip()
    value = re.split(
        r"\s+(?:Age\s*/?\s*(?:Sex|Gender)|Date\s*:|Invoice\s|Sample\s*ID|Referred\s+by|Phone|Ph\s*:|Mobile)\b",
        value,
        maxsplit=1,
        flags=re.I,
    )[0]
    value = re.split(r"\s*:\s*\d", value, maxsplit=1)[0]
    return value.strip(" :;,-")


def _find_patient_name(doc: OCRDocument, model: ClaimsModel) -> str | None:
    tokens = sorted(doc.tokens, key=lambda t: (t.yc, t.x0))
    inline = re.compile(r"^(?:patient(?:\s*name)?|name)\s*[:\-]\s*(.+)$", re.I)
    label_only = re.compile(r"^(?:patient(?:\s*name)?|name)\s*[:\-]?$", re.I)
    for tok in tokens:
        m = inline.match(tok.text.strip())
        if m:
            value = _clean_patient_value(m.group(1))
            if value and not re.search(r"\b(?:hospital|clinic|medical|pharmacy|labs?)\b", value, re.I):
                return _smart_name(value, model)
        if label_only.match(tok.text.strip()):
            right = _right_token(doc, tok, max_dy=1.2 * doc.median_height)
            if right:
                value = _clean_patient_value(right.text)
                if value and not re.search(r"\b(?:hospital|clinic|medical|pharmacy|labs?|invoice|date)\b", value, re.I):
                    return _smart_name(value, model)
    return None


def _clean_doctor_value(value: str) -> str:
    value = value.strip().lstrip(":;- ").strip()
    value = re.split(r"\s+(?:Rx\b|Patient\b|Age\b|Time\b|Sample\b)|\s*[,;]\s*", value, maxsplit=1, flags=re.I)[0]
    return value.strip(" :;,-")


def _normalise_doctor(value: str | None) -> str | None:
    if not value:
        return None
    value = _clean_doctor_value(value)
    if not value or value.upper() in {"SELF", "NONE", "NA", "N/A", "-"}:
        return None
    value = re.sub(r"^dr\.?\s*", "", value, flags=re.I)
    value = re.sub(r"\.\s*(?=[A-Za-z])", ". ", value)
    value = re.sub(r"\s+", " ", value).strip()
    if not value:
        return None
    return "Dr. " + value


def _find_doctor(doc: OCRDocument, bill_type: str) -> tuple[str | None, str | None]:
    tokens = sorted(doc.tokens, key=lambda t: (t.yc, t.x0))
    med_h = doc.median_height
    for tok in tokens:
        text = tok.text.strip()
        m = re.match(r"^dr\s*[:\-]\s*(.+)$", text, re.I)
        if m:
            raw = _clean_doctor_value(m.group(1))
            return _normalise_doctor(raw), raw
        m = re.match(r"^(?:referred\s+by|ref\.?\s*by)\s*[:\-]\s*(.+)$", text, re.I)
        if m:
            raw = _clean_doctor_value(m.group(1))
            return _normalise_doctor(raw), raw
    for tok in tokens:
        text = tok.text.strip()
        if re.match(r"^(?:dr|referred\s+by|ref\.?\s*by)\s*[:\-]?$", text, re.I):
            right = _right_token(doc, tok, max_dy=1.1 * med_h)
            if right:
                raw = _clean_doctor_value(right.text)
                return _normalise_doctor(raw), raw
    # Clinic letterhead: "Dr.A.Kulkarni" in the top header.
    for tok in tokens[:40]:
        m = re.match(r"^(Dr\.?\s*[A-Z][A-Za-z.]*\s*[A-Za-z\-]+)$", tok.text.strip())
        if m:
            raw = m.group(1)
            return _normalise_doctor(raw), None
    return None, None


def _find_rx_number(doc: OCRDocument) -> str | None:
    tokens = sorted(doc.tokens, key=lambda t: (t.yc, t.x0))
    inline = re.compile(r"rx\s*(?:no\.?|number)?\s*[:\-]\s*([A-Za-z0-9/\-]+)", re.I)
    label_only = re.compile(r"^rx\s*(?:no\.?|number)?\s*[:\-]?$", re.I)
    for tok in tokens:
        text = tok.text.strip()
        m = inline.search(text)
        if m:
            value = m.group(1).strip()
            if value.lower() not in {"seen", "yes", "no", "attached"}:
                return value
        if label_only.match(text):
            right = _right_token(doc, tok, max_dy=1.1 * doc.median_height)
            if right:
                value = right.text.strip().lstrip(":;- ").split()[0]
                if value and value.lower() not in {"seen", "yes", "no", "attached"}:
                    return value
    return None


def _clinic_prescription_status(doc: OCRDocument) -> bool | None:
    compact = doc.compact_text
    negative_patterns = (
        "noprescription", "withoutprescription", "prescriptionnotattached",
        "prescriptionno", "notprescription",
    )
    for pattern in negative_patterns:
        if pattern in compact:
            return False
    positive_patterns = (
        "medicinesasperprescription", "medicineasperprescription", "prescriptionattached",
        "prescriptionseen", "prescriptionyes", "prescriptionenclosed", "rxseen",
        "rxattached", "medicinesprescribed",
    )
    for pattern in positive_patterns:
        if pattern in compact:
            return True
    return None


# ---------------------------------------------------------------------------
# Item categories
# ---------------------------------------------------------------------------

def _contains_keyword(desc_norm: str, desc_compact: str, keywords: tuple[str, ...]) -> bool:
    for keyword in keywords:
        kn = _norm_key(keyword)
        kc = _compact(keyword)
        if (kn and kn in desc_norm) or (kc and kc in desc_compact):
            return True
    return False


def classify_item(description: str, bill_type: str, model: ClaimsModel | None = None) -> str:
    model = model or get_model()
    desc_norm = _norm_key(description)
    desc_compact = _compact(description)
    if _contains_keyword(desc_norm, desc_compact, model.consultation_keywords):
        return "consultation"
    if _contains_keyword(desc_norm, desc_compact, model.diagnostic_keywords):
        return "diagnostics"
    if _contains_keyword(desc_norm, desc_compact, model.excluded_keywords):
        return "excluded"
    if bill_type == "lab":
        return "diagnostics"
    if bill_type == "pharmacy":
        return "pharmacy"
    return "pharmacy"


def _clean_description(desc: str) -> str:
    desc = re.sub(r"\s+", " ", desc).strip(" -:|")
    return desc


def _split_qty(description: str) -> tuple[str, int]:
    desc = description.strip()
    qty = 1
    m = re.search(r"\s*(?:[xX×?]|\bqty\s*[:=]?)\s*(\d{1,3})\s*$", desc)
    if m:
        qty = int(m.group(1))
        desc = desc[: m.start()].strip()
    return _clean_description(desc), qty


# ---------------------------------------------------------------------------
# Spatial table parsing (primary path, used with real OCR tokens)
# ---------------------------------------------------------------------------

_HEADER_COMPACT = {
    "item", "items", "qty", "quantity", "batch", "exp", "expiry", "rate", "amount",
    "particulars", "sno", "code", "testservice", "amountrs", "amountinrs", "description",
}


def _is_header_token(tok: OCRToken) -> bool:
    compact = _compact(tok.text)
    return compact in _HEADER_COMPACT or compact.startswith("amount") or compact.startswith("testservice")


def _find_label_y(doc: OCRDocument, predicate, after_y: float | None = None, before_y: float | None = None) -> float | None:
    values = []
    for tok in doc.tokens:
        if after_y is not None and tok.yc <= after_y:
            continue
        if before_y is not None and tok.yc >= before_y:
            continue
        if predicate(tok):
            values.append(tok.yc)
    return min(values) if values else None


def _group_desc_tokens(tokens: list[OCRToken], med_h: float) -> list[tuple[str, float]]:
    """Merge left-column tokens on the same visual row into descriptions."""
    ordered = sorted(tokens, key=lambda t: (t.yc, t.x0))
    rows: list[list[OCRToken]] = []
    centers: list[float] = []
    tol = max(10.0, 0.6 * med_h)
    for tok in ordered:
        placed = False
        for idx, center in enumerate(centers):
            if abs(tok.yc - center) <= tol:
                rows[idx].append(tok)
                centers[idx] = sum(t.yc for t in rows[idx]) / len(rows[idx])
                placed = True
                break
        if not placed:
            rows.append([tok])
            centers.append(tok.yc)
    result: list[tuple[str, float]] = []
    for row in sorted(rows, key=lambda r: min(t.yc for t in r)):
        row_sorted = sorted(row, key=lambda t: t.x0)
        text = _clean_description(" ".join(t.text for t in row_sorted))
        yc = sum(t.yc for t in row) / len(row)
        if text:
            result.append((text, yc))
    return result


def _pair_items(descs: list[tuple[str, float]], amounts: list[OCRToken]) -> list[tuple[str, float, OCRToken | None]]:
    descs = sorted(descs, key=lambda d: d[1])
    amounts = sorted(amounts, key=lambda t: (t.yc, t.x0))
    paired: list[tuple[str, float, OCRToken | None]] = []
    if len(amounts) == len(descs):
        for (desc, yc), amt in zip(descs, amounts):
            paired.append((desc, yc, amt))
        return paired
    # Fallback: nearest amount row for each description, one-to-one.
    if len(amounts) > len(descs):
        amounts = amounts[: len(descs)]
        return [(desc, yc, amt) for (desc, yc), amt in zip(descs, amounts)]
    used: set[int] = set()
    for desc, yc in descs:
        best_idx = None
        best_dist = None
        for idx, amt in enumerate(amounts):
            if idx in used:
                continue
            dist = abs(amt.yc - yc)
            if best_dist is None or dist < best_dist:
                best_idx, best_dist = idx, dist
        amt = None
        if best_idx is not None:
            used.add(best_idx)
            amt = amounts[best_idx]
        paired.append((desc, yc, amt))
    return paired


def _pharmacy_qty(doc: OCRDocument, desc_yc: float, desc_text: str) -> tuple[str, int]:
    text, qty = _split_qty(desc_text)
    if qty != 1:
        return text, qty
    med_h = doc.median_height
    candidates = []
    for tok in doc.tokens:
        if not re.fullmatch(r"\d{1,3}", tok.text.strip()):
            continue
        if not (0.28 * doc.width <= tok.x0 <= 0.56 * doc.width):
            continue
        if abs(tok.yc - desc_yc) <= 0.85 * med_h:
            candidates.append(tok)
    if candidates:
        candidates.sort(key=lambda t: (abs(t.yc - desc_yc), t.x0))
        return text, int(candidates[0].text.strip())
    return text, qty


def _spatial_table_region(
    doc: OCRDocument,
    header_pred,
    summary_pred,
) -> tuple[float, float] | None:
    header_ys = [t.yc for t in doc.tokens if header_pred(t)]
    if not header_ys:
        return None
    header_bottom = max(header_ys)
    summary_candidates = [t for t in doc.tokens if t.yc > header_bottom and summary_pred(t)]
    summary_top = min((t.y0 for t in summary_candidates), default=doc.height)
    return header_bottom, summary_top


def _amount_column_x(doc: OCRDocument, default_ratio: float = 0.70) -> float:
    """Locate the right-hand Amount header so Rate values are never read as amounts."""
    headers = [
        t for t in doc.tokens
        if _compact(t.text).startswith("amount") and t.x0 > 0.50 * doc.width and not _is_amount_token(t)
    ]
    if headers:
        return max(t.x0 for t in headers)
    return default_ratio * doc.width


def _right_amount_tokens(doc: OCRDocument, region_tokens: list[OCRToken]) -> list[OCRToken]:
    col_x = _amount_column_x(doc)
    margin = 0.05 * doc.width
    return [
        t for t in region_tokens
        if t.x0 >= col_x - margin and _is_amount_token(t)
    ]


def _parse_pharmacy_items_spatial(doc: OCRDocument) -> list[LineItem]:
    region = _spatial_table_region(
        doc,
        lambda t: _compact(t.text) in {"item", "qty", "quantity", "batch", "exp", "rate", "amount"},
        lambda t: _compact(t.text).startswith(("grossamount", "netamount", "netpayable", "subtotal", "total")),
    )
    if not region:
        return []
    start_y, end_y = region
    med_h = doc.median_height
    region_tokens = [t for t in doc.tokens if start_y + 0.1 * med_h < t.yc < end_y]

    desc_tokens = [
        t for t in region_tokens
        if t.x0 < 0.52 * doc.width and re.search(r"[A-Za-z]", t.text) and not _is_header_token(t)
        and not re.fullmatch(r"\d{1,3}", t.text.strip())
    ]
    descs = _group_desc_tokens(desc_tokens, med_h)
    amount_tokens = _right_amount_tokens(doc, region_tokens)
    items: list[LineItem] = []
    for desc, yc, amt in _pair_items(descs, amount_tokens):
        clean_desc, qty = _pharmacy_qty(doc, yc, desc)
        items.append(
            LineItem(
                description=clean_desc,
                category="pharmacy",
                qty=qty,
                amount=_parse_amount_token(amt.text) if amt else 0.0,
                raw_amount=amt.text if amt else None,
            )
        )
    return items


def _parse_clinic_items_spatial(doc: OCRDocument) -> list[LineItem]:
    region = _spatial_table_region(
        doc,
        lambda t: _compact(t.text) in {"particulars", "sno"} or _compact(t.text).startswith("amount"),
        lambda t: _compact(t.text).startswith(("total", "grandtotal", "receivedwith")),
    )
    if not region:
        return []
    start_y, end_y = region
    med_h = doc.median_height
    region_tokens = [t for t in doc.tokens if start_y - 0.2 * med_h < t.yc < end_y]
    desc_tokens = [
        t for t in region_tokens
        if t.x0 < 0.52 * doc.width and re.search(r"[A-Za-z]", t.text) and not _is_header_token(t)
        and not re.fullmatch(r"\d{1,3}", t.text.strip())
    ]
    descs = _group_desc_tokens(desc_tokens, med_h)
    amount_tokens = _right_amount_tokens(doc, region_tokens)
    items: list[LineItem] = []
    for desc, yc, amt in _pair_items(descs, amount_tokens):
        clean_desc, qty = _split_qty(desc)
        items.append(
            LineItem(
                description=clean_desc,
                category="pharmacy",
                qty=qty,
                amount=_parse_amount_token(amt.text) if amt else 0.0,
                raw_amount=amt.text if amt else None,
            )
        )
    return items


def _parse_lab_items_spatial(doc: OCRDocument) -> list[LineItem]:
    region = _spatial_table_region(
        doc,
        lambda t: _compact(t.text) in {"code", "testservice"} or _compact(t.text).startswith("testservice"),
        lambda t: _compact(t.text).startswith(("grossamount", "netpayable", "netamount", "total", "discount")),
    )
    if not region:
        return []
    start_y, end_y = region
    med_h = doc.median_height
    region_tokens = [t for t in doc.tokens if start_y + 0.1 * med_h < t.yc < end_y]

    code_tokens = [
        t for t in region_tokens
        if re.fullmatch(r"[A-Z]{1,2}\d{2,5}", t.text.strip())
    ]
    desc_tokens = [
        t for t in region_tokens
        if 0.12 * doc.width <= t.x0 < 0.60 * doc.width
        and re.search(r"[A-Za-z]", t.text)
        and not _is_header_token(t)
        and not re.fullmatch(r"[A-Z]{1,2}\d{2,5}", t.text.strip())
        and not re.fullmatch(r"\d{1,3}", t.text.strip())
    ]
    descs = _group_desc_tokens(desc_tokens, med_h)
    amount_tokens = _right_amount_tokens(doc, region_tokens)
    # Align codes/descriptions by row order when counts allow.
    items: list[LineItem] = []
    for desc, yc, amt in _pair_items(descs, amount_tokens):
        items.append(
            LineItem(
                description=desc,
                category="diagnostics",
                qty=1,
                amount=_parse_amount_token(amt.text) if amt else 0.0,
                raw_amount=amt.text if amt else None,
            )
        )
    return items


# ---------------------------------------------------------------------------
# Line-based fallback parsing (used when OCR text has no word boxes)
# ---------------------------------------------------------------------------

def _parse_pharmacy_items_lines(lines: list[str]) -> list[LineItem]:
    items: list[LineItem] = []
    start = None
    for i, line in enumerate(lines):
        if re.search(r"\bitem\b", line, re.I) and (
            re.search(r"\bqty\b", line, re.I) or re.search(r"\bamount\b", line, re.I)
        ):
            start = i + 1
            break
        if re.match(r"^\s*item\s*$", line, re.I):
            start = i + 1
            break
    if start is None:
        for i, line in enumerate(lines):
            if re.search(r"\b(?:bill|patient|dr|rx\s*no)\b", line, re.I):
                start = i + 1
    if start is None:
        start = 0
    end = len(lines)
    for i in range(start, len(lines)):
        if re.match(r"^\s*(?:gross\s*amount|net\s*amount|net\s*payable|sub\s*total|total)\b", lines[i], re.I):
            end = i
            break
    region = lines[start:end]
    # OCR often flattens the right-hand columns in visual order rather than
    # reading order. In particular, a pharmacy row may arrive as
    # ``... batch 06/28 29.00`` followed by a separate ``2.92`` rate line.
    # Capture one or two trailing values so the first value can be used as the
    # amount in that layout, while retaining support for ``rate amount`` rows.
    first_re = re.compile(
        rf"^(?P<desc>[A-Za-z].+?)\s+(?P<qty>\d{{1,3}})\s+(?P<batch>[A-Z0-9]{{4,}}?)\s*"
        rf"(?P<exp>\d{{2}}\s*/\s*\d{{2}})(?:\s+(?P<values>{NUM}(?:\s+{NUM})?))?\s*$"
    )
    rate_amount_re = re.compile(rf"^(?P<rate>{NUM})\s+(?P<amount>{NUM})\s*$")
    amount_only_re = re.compile(rf"^(?P<amount>{NUM})\s*$")
    pending: dict | None = None
    skip_orphan_rate = False
    for raw in region:
        line = raw.strip()
        if not line or re.fullmatch(r"[-=_*#.\s]+", line):
            continue
        if re.search(r"\b(qty|batch|exp|rate|amount|item)\b", line, re.I) and not re.search(r"\d", line):
            continue
        if re.match(r"^(?:rate\s+)?amount\s*$", line, re.I):
            continue
        m = first_re.match(line)
        if m:
            if pending is not None:
                items.append(_line_item_from_pending(pending))
            values = (m.group("values") or "").split()
            # With two values the conventional order is rate then amount. With
            # one value, the amount is more reliable because OCR commonly emits
            # the rate on the following line after the amount column.
            amount_text = values[-1] if len(values) == 2 else (values[0] if values else None)
            pending = {"desc": _clean_description(m.group("desc")), "qty": int(m.group("qty")),
                       "amount": _parse_amount(amount_text) if amount_text else None,
                       "raw": amount_text}
            if pending["amount"] is not None:
                items.append(_line_item_from_pending(pending))
                pending = None
                skip_orphan_rate = len(values) == 1
            continue
        m = rate_amount_re.match(line) or amount_only_re.match(line)
        if m and pending is None and skip_orphan_rate:
            # This is the rate line that follows a row whose amount was already
            # captured from the preceding line.
            skip_orphan_rate = False
            continue
        if m and pending is not None:
            pending["amount"] = _parse_amount(m.groupdict().get("amount") or m.group(1))
            pending["raw"] = m.groupdict().get("amount") or m.group(1)
            items.append(_line_item_from_pending(pending))
            pending = None
            continue
        m = re.match(rf"^(?P<desc>[A-Za-z].+?)\s+(?P<qty>\d{{1,3}})\s+(?P<amount>{NUM})\s*$", line)
        if m and pending is None:
            items.append(LineItem(_clean_description(m.group("desc")), "pharmacy", int(m.group("qty")),
                                  _parse_amount(m.group("amount")) or 0.0, m.group("amount")))
    if pending is not None:
        items.append(_line_item_from_pending(pending))
    return items


def _line_item_from_pending(pending: dict) -> LineItem:
    return LineItem(
        description=pending["desc"],
        category="pharmacy",
        qty=int(pending.get("qty", 1)),
        amount=float(pending.get("amount") or 0.0),
        raw_amount=pending.get("raw"),
    )


def _parse_clinic_items_lines(lines: list[str]) -> list[LineItem]:
    start = None
    for i, line in enumerate(lines):
        if re.search(r"\bparticulars\b", line, re.I):
            start = i + 1
            break
    if start is None:
        for i, line in enumerate(lines):
            if re.search(r"\bs\.?\s*no\b", line, re.I):
                start = i + 1
                break
    if start is None:
        return []
    end = len(lines)
    for i in range(start, len(lines)):
        if re.match(r"^\s*(?:total|grand\s+total|received\s+with)\b", lines[i], re.I):
            end = i
            break
    region = lines[start:end]
    row_re = re.compile(rf"^\s*(?P<idx>\d{{1,2}})\s+(?P<desc>.+?)\s+(?:Rs\.?\s*)?(?P<amount>{NUM})\s*(?:/-)?\s*$")
    desc_only_re = re.compile(r"^\s*(?P<idx>\d{1,2})\s+(?P<desc>[A-Za-z].+?)\s*$")
    amount_only_re = re.compile(rf"^\s*(?:Rs\.?\s*)?(?P<amount>{NUM})\s*(?:/-)?\s*$")
    items: list[LineItem] = []
    pending: dict | None = None
    # Some OCR engines emit a description together with the column header
    # (``Specialist consultation Amount (Rs.)``), then put that description's
    # amount on the following numbered row. Keep the description aside until
    # the next amount-bearing row arrives.
    deferred_descs: list[str] = []
    for raw in region:
        line = raw.strip()
        if not line or re.fullmatch(r"[-=_*#.\s]+", line):
            continue
        inline_amount_header = re.search(r"\bamount\s*\(?rs\.?\)?\b", line, re.I)
        if inline_amount_header and re.search(r"[A-Za-z]", line[:inline_amount_header.start()]):
            prefix = _clean_description(line[:inline_amount_header.start()])
            if prefix:
                deferred_descs.append(prefix)
            continue
        if re.search(r"\b(particulars|amount\s*\(?rs|s\.?\s*no)\b", line, re.I):
            continue
        m = row_re.match(line)
        if m:
            if pending is not None:
                items.append(_line_item_from_pending(pending))
            desc, qty = _split_qty(m.group("desc"))
            amount = _parse_amount(m.group("amount")) or 0.0
            if deferred_descs:
                deferred = deferred_descs.pop(0)
                items.append(LineItem(deferred, "pharmacy", 1, amount, m.group("amount")))
                pending = {"desc": desc, "qty": qty}
            else:
                items.append(LineItem(desc, "pharmacy", qty, amount, m.group("amount")))
                pending = None
            continue
        m = amount_only_re.match(line)
        if m and pending is not None:
            pending["amount"] = _parse_amount(m.group("amount"))
            pending["raw"] = m.group("amount")
            items.append(_line_item_from_pending(pending))
            pending = None
            continue
        m = desc_only_re.match(line)
        if m:
            if pending is not None:
                items.append(_line_item_from_pending(pending))
            desc, qty = _split_qty(m.group("desc"))
            pending = {"desc": desc, "qty": qty}
    if pending is not None:
        items.append(_line_item_from_pending(pending))
    return items


def _parse_lab_items_lines(lines: list[str]) -> list[LineItem]:
    start = None
    for i, line in enumerate(lines):
        if re.search(r"\bcode\b", line, re.I) and re.search(r"\b(?:test|service)\b", line, re.I):
            start = i + 1
            break
    if start is None:
        for i, line in enumerate(lines):
            if re.search(r"\btest\s*/\s*service\b", line, re.I):
                start = i + 1
                break
    if start is None:
        return []
    end = len(lines)
    for i in range(start, len(lines)):
        if re.match(r"^\s*(?:gross\s+amount|net\s+payable|amount\s+in\s+words|discount)\b", lines[i], re.I):
            end = i
            break
    region = lines[start:end]
    code_re = re.compile(rf"^\s*(?P<code>[A-Z]{{1,2}}\d{{2,5}})\s+(?P<desc>.+?)\s+(?:Rs\.?\s*)?(?P<amount>{NUM})\s*$")
    plain_re = re.compile(rf"^\s*(?P<desc>[A-Za-z][A-Za-z0-9 ()/.,+\-]+?)\s+(?P<amount>{NUM})\s*$")
    amount_only_re = re.compile(rf"^\s*(?:Rs\.?\s*)?(?P<amount>{NUM})\s*$")
    items: list[LineItem] = []
    pending_desc: str | None = None
    for raw in region:
        line = raw.strip()
        if not line or re.fullmatch(r"[-=_*#.\s]+", line):
            continue
        if re.search(r"\b(?:test\s*/\s*service|amount\s*\(?rs|code)\b", line, re.I):
            continue
        m = code_re.match(line) or plain_re.match(line)
        if m and not re.search(r"\b(?:gross|discount|net|total)\b", m.group("desc"), re.I):
            items.append(LineItem(_clean_description(m.group("desc")), "diagnostics", 1,
                                  _parse_amount(m.group("amount")) or 0.0, m.group("amount")))
            pending_desc = None
            continue
        m = amount_only_re.match(line)
        if m and pending_desc:
            items.append(LineItem(pending_desc, "diagnostics", 1, _parse_amount(m.group("amount")) or 0.0, m.group("amount")))
            pending_desc = None
            continue
        if re.search(r"[A-Za-z]", line) and not re.search(r"\d", line):
            pending_desc = _clean_description(line)
    return items


# ---------------------------------------------------------------------------
# Totals
# ---------------------------------------------------------------------------

def _amount_from_words(text: str) -> float | None:
    lowered = (text or "").lower()
    for match in re.finditer(r"(?:\brupees\s*|\brs\.?\s*)([a-z][a-z\s]*?)\s*only\b", lowered):
        words = re.sub(r"[^a-z]+", "", match.group(1))
        if not words:
            continue
        tokens: list[str] = []
        i = 0
        ok = True
        while i < len(words):
            for word in _NUMBER_WORDS:
                if words.startswith(word, i):
                    tokens.append(word)
                    i += len(word)
                    break
            else:
                ok = False
                break
        if not ok or not tokens:
            continue
        total = 0
        current = 0
        for word in tokens:
            if word == "and":
                continue
            if word in _UNITS:
                current += _UNITS[word]
            elif word == "hundred":
                current = (current or 1) * 100
            elif word in _SCALES:
                total += (current or 1) * _SCALES[word]
                current = 0
        return float(total + current)
    return None


def _total_label_priority(compact: str) -> int | None:
    if compact.startswith(("netamount", "netpayable")):
        return 0
    if compact.startswith("grossamount") or compact == "gross":
        return 1
    if compact.startswith(("grandtotal", "billtotal", "total")):
        return 2
    return None


def _total_candidates_from_tokens(doc: OCRDocument) -> list[tuple[int, float, OCRToken]]:
    med_h = doc.median_height
    labels: list[tuple[int, OCRToken]] = []
    for tok in doc.tokens:
        compact = _compact(tok.text)
        priority = _total_label_priority(compact)
        if priority is not None and not re.search(r"\b(?:items|paid)\b", tok.text, re.I):
            labels.append((priority, tok))
    candidates: list[tuple[int, float, OCRToken]] = []
    inline_ids: set[int] = set()
    for priority, label in labels:
        # Amount printed inside the same token: "TOTAL 452/-", "Gross Amount 661.00".
        remainder = re.sub(
            r"^(?:net\s*amount|net\s*payable|gross\s*amount|grand\s*total|bill\s*total|total|gross)\s*[:\-]?\s*",
            "",
            label.text.strip(),
            flags=re.I,
        )
        if remainder and remainder != label.text.strip():
            value = _parse_amount_token(remainder)
            if value is not None:
                candidates.append((priority, value, label))
                inline_ids.add(id(label))
    labels = [pair for pair in labels if id(pair[1]) not in inline_ids]
    if not labels:
        return candidates

    # Summary labels (including Discount) anchor the bottom region. Values in the
    # right column can sit either above or below their printed label, so pair the
    # labels and amounts in top-to-bottom order rather than by raw vertical gap.
    summary = sorted(
        labels + [(99, t) for t in doc.tokens if _compact(t.text).startswith("discount")],
        key=lambda pair: pair[1].yc,
    )
    label_right = max(t.x1 for _, t in summary)
    anchor_ys = [t.yc for _, t in summary]
    amounts = [
        t for t in doc.tokens
        if _is_amount_token(t)
        and t.x0 >= label_right - 8
        and any(abs(t.yc - y) <= 1.35 * med_h for y in anchor_ys)
    ]
    amounts.sort(key=lambda t: (t.yc, t.x0))
    if len(amounts) >= len(summary):
        paired = list(zip(summary, amounts[-len(summary):]))
    else:
        used: set[int] = set()
        paired = []
        for label_pair in summary:
            nearest = [
                (abs(t.yc - label_pair[1].yc), idx)
                for idx, t in enumerate(amounts)
                if idx not in used
            ]
            if nearest:
                _, idx = min(nearest)
                used.add(idx)
                paired.append((label_pair, amounts[idx]))
    for (priority, label), amt in paired:
        if priority == 99:
            continue
        value = _parse_amount_token(amt.text)
        if value is not None:
            candidates.append((priority, value, label))
    return candidates


def _find_total_from_tokens(doc: OCRDocument, line_sum: float | None = None) -> float | None:
    candidates = _total_candidates_from_tokens(doc)
    if not candidates:
        return None
    words_total = _amount_from_words(doc.text)
    if (
        line_sum is not None
        and len({round(c[1], 2) for c in candidates}) > 1
        and not any("discount" in _compact(t.text) for t in doc.tokens)
        and (words_total is None or abs(words_total - line_sum) <= 0.99)
    ):
        # When Gross/Net totals conflict (and no discount / words total explains
        # the difference), prefer the OCR reading that reconciles with the line
        # items rather than a single-character misread.
        matching = [c for c in candidates if abs(c[1] - line_sum) <= 0.99]
        if matching:
            matching.sort(key=lambda c: (c[0], c[2].yc))
            return matching[0][1]
    candidates.sort(key=lambda c: (c[0], c[2].yc))
    return candidates[0][1]


def _find_labeled_amount_lines(lines: list[str], labels: tuple[str, ...]) -> float | None:
    for label in labels:
        pattern = re.compile(rf"\b{label}\b\s*[:\-]?\s*(?:Rs\.?\s*)?({NUM})?", re.I)
        for i, line in enumerate(lines):
            m = pattern.search(line)
            if not m:
                continue
            if m.group(1):
                value = _parse_amount(m.group(1))
                if value is not None:
                    return value
            for nxt in lines[i + 1 : i + 3]:
                nxt = nxt.strip()
                if not nxt:
                    continue
                m2 = re.fullmatch(rf"(?:Rs\.?\s*)?({NUM})\s*(?:/-)?", nxt)
                if m2:
                    return _parse_amount(m2.group(1))
                break
    return None


def _find_total(doc: OCRDocument, line_sum: float | None = None) -> float | None:
    if doc.tokens and any(t.x1 > t.x0 + 10 for t in doc.tokens):
        numeric = _find_total_from_tokens(doc, line_sum=line_sum)
    else:
        numeric = None
    if numeric is not None:
        return numeric
    lines = [line.text for line in doc.lines]
    numeric = _find_labeled_amount_lines(
        lines,
        (r"net\s*amount", r"net\s*payable", r"grand\s*total", r"bill\s*total", r"amount\s*payable", r"total"),
    )
    if numeric is not None:
        return numeric
    words = _amount_from_words(doc.text)
    if words is not None:
        return words
    return _find_labeled_amount_lines(lines, (r"gross\s*amount", r"gross"))


def _amount_candidates(item: LineItem) -> list[float]:
    values: list[float] = [round(float(item.amount), 2)]
    raw = (item.raw_amount or "").strip()
    if not raw:
        return values
    clean = raw.replace(",", "").replace("Rs.", "").replace("Rs", "").strip()
    clean = clean.replace("/-", "").strip()
    # "91/-" misread as "911-" / "911": the slash became a trailing 1.
    m = re.match(r"^(\d+)1-?$", clean)
    if m:
        values.append(float(m.group(1)))
    # O/0 and l/1 confusions.
    fixed = re.sub(r"[Oo]", "0", clean)
    fixed = re.sub(r"[lI|]", "1", fixed)
    fixed = fixed.rstrip("-")
    parsed = _parse_amount(fixed)
    if parsed is not None and parsed not in values:
        values.append(parsed)
    return values


def _repair_amounts(items: list[LineItem], total: float | None, tolerance: float = 0.99) -> bool:
    if total is None or not items:
        return False
    current = round(sum(i.amount for i in items), 2)
    if abs(current - total) <= tolerance:
        return False
    candidate_lists = [_amount_candidates(item) for item in items]
    if any(len(c) <= 1 for c in candidate_lists) and not any(len(c) > 1 for c in candidate_lists):
        return False
    # Search combinations with at least one repaired value; keep the smallest change set.
    best: tuple[int, list[float]] | None = None
    for combo in itertools.product(*candidate_lists):
        if all(abs(a - b) < 1e-9 for a, b in zip(combo, (float(i.amount) for i in items))):
            continue
        if abs(round(sum(combo), 2) - total) <= tolerance:
            changes = sum(1 for a, i in zip(combo, items) if abs(a - float(i.amount)) > 1e-9)
            if best is None or changes < best[0]:
                best = (changes, list(combo))
    if best is None:
        return False
    for item, value in zip(items, best[1]):
        item.amount = round(float(value), 2)
    return True


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_bill(
    text: str,
    filename: str,
    ocr_confidence: float = 1.0,
    tokens: list[OCRToken] | None = None,
    width: float = 0.0,
    height: float = 0.0,
    image_path: str | None = None,
) -> ExtractedBill:
    model = get_model()
    if tokens:
        doc = OCRDocument.from_tokens(tokens, width=width or None, height=height or None, text=text or None)
    else:
        doc = OCRDocument.from_text(text or "")
    lines = [_clean_line(line.text) for line in doc.lines]
    lines = [line for line in lines if line]
    bill = ExtractedBill(file=filename, ocr_confidence=ocr_confidence, raw_text=text or doc.text)

    if not lines:
        bill.warnings.append("empty OCR text")
        return bill

    bill.provider_name, provider_type = _detect_provider(doc, model)
    bill.bill_type = _infer_bill_type(doc.text, provider_type)
    bill.bill_number = _find_bill_number(doc)
    bill.bill_date = _find_bill_date(doc)
    bill.patient_name = _find_patient_name(doc, model)
    bill.doctor_name, raw_dr = _find_doctor(doc, bill.bill_type)

    rx_number = _find_rx_number(doc)

    # Secondary OCR recovery for pharmacy prescription details.
    if (
        bill.bill_type == "pharmacy"
        and image_path
        and (bill.doctor_name is None or rx_number is None)
    ):
        try:
            from .local_ocr import run_table_crop_ocr

            header_docs = run_table_crop_ocr(
                image_path,
                0,
                int(height * 0.45),
            )

            for header_doc in header_docs:
                recovered_doctor, recovered_raw = _find_doctor(
                    header_doc,
                    bill.bill_type,
                )
                recovered_rx = _find_rx_number(header_doc)

                if bill.doctor_name is None and recovered_doctor:
                    bill.doctor_name = recovered_doctor
                    raw_dr = recovered_raw

                if rx_number is None and recovered_rx:
                    rx_number = recovered_rx

                if bill.doctor_name and rx_number:
                    break

            if bill.doctor_name and rx_number:
                bill.warnings.append(
                    "prescription details recovered using secondary OCR"
                )

        except Exception as exc:
            bill.warnings.append(
                f"secondary prescription OCR unavailable: {exc}"
            )

    rx_seen = "rxseen" in doc.compact_text or "rxattached" in doc.compact_text
    if bill.bill_type == "pharmacy":
        if bill.doctor_name is None:
            bill.prescription_attached = False
        else:
            bill.prescription_attached = bool(rx_number or rx_seen)
    elif bill.bill_type == "clinic":
        bill.prescription_attached = _clinic_prescription_status(doc)
    else:
        bill.prescription_attached = None

    use_spatial = bool(tokens) and any(t.x1 > t.x0 + 10 for t in tokens)
    if bill.bill_type == "pharmacy":
        items = _parse_pharmacy_items_spatial(doc) if use_spatial else _parse_pharmacy_items_lines(lines)
    elif bill.bill_type == "lab":
        items = _parse_lab_items_spatial(doc) if use_spatial else _parse_lab_items_lines(lines)
    else:
        items = _parse_clinic_items_spatial(doc) if use_spatial else _parse_clinic_items_lines(lines)
        if not items and use_spatial:
            items = _parse_pharmacy_items_spatial(doc)
        elif not items:
            items = _parse_pharmacy_items_lines(lines)

    bill.line_items = items
    item_sum = round(sum(i.amount for i in items), 2) if items else None
    bill.printed_total = _find_total(doc, line_sum=item_sum)

    # Secondary OCR recovery for incomplete pharmacy tables.
    if (
        bill.bill_type == "pharmacy"
        and image_path
        and bill.printed_total is not None
        and use_spatial
    ):
        region = _spatial_table_region(
            doc,
            lambda t: _compact(t.text) in {
                "item", "items", "qty", "quantity", "batch",
                "exp", "expiry", "rate", "amount"
            },
            lambda t: _compact(t.text).startswith(
                ("grossamount", "netamount", "netpayable", "subtotal", "total")
            ),
        )

        if region:
            start_y, end_y = region
            med_h = doc.median_height

            header_tokens = [
                t for t in doc.tokens
                if _compact(t.text) in {
                    "item", "items", "qty", "quantity", "batch",
                    "exp", "expiry", "rate", "amount"
                }
            ]
            summary_tokens = [
                t for t in doc.tokens
                if t.yc > start_y
                and _compact(t.text).startswith(
                    ("grossamount", "netamount", "netpayable", "subtotal", "total")
                )
            ]

            if header_tokens and summary_tokens:
                crop_top = max(
                    0,
                    int(min(t.y0 for t in header_tokens) - 2 * med_h)
                )
                crop_bottom = min(
                    int(height),
                    int(max(t.y1 for t in summary_tokens) + 3 * med_h)
                )

                try:
                    from .local_ocr import run_table_crop_ocr

                    secondary_docs = run_table_crop_ocr(
                        image_path,
                        crop_top,
                        crop_bottom,
                    )

                    best_items = None
                    best_error = None

                    for secondary_doc in secondary_docs:
                        recovered = _parse_pharmacy_items_spatial(secondary_doc)
                        recovered = [
                            item for item in recovered
                            if item.description.strip() and item.amount > 0
                        ]

                        if not recovered:
                            continue

                        recovered_sum = round(
                            sum(item.amount for item in recovered), 2
                        )
                        error = abs(recovered_sum - bill.printed_total)

                        if error > model.policy.total_tolerance:
                            continue

                        if best_items is None or (
                            len(recovered) > len(best_items)
                            or (
                                len(recovered) == len(best_items)
                                and error < best_error
                            )
                        ):
                            best_items = recovered
                            best_error = error

                    if best_items is not None and len(best_items) > len(items):
                        bill.line_items = best_items
                        bill.warnings.append(
                            "incomplete pharmacy items recovered using secondary OCR"
                        )

                except Exception as exc:
                    bill.warnings.append(
                        f"secondary pharmacy OCR unavailable: {exc}"
                    )

    for item in bill.line_items:
        item.category = classify_item(item.description, bill.bill_type, model)

    if _repair_amounts(bill.line_items, bill.printed_total, tolerance=model.policy.total_tolerance):
        bill.warnings.append("one or more OCR-read line amounts were reconciled to the printed total")

    if not bill.provider_name:
        bill.warnings.append("provider name not found")
    if not bill.bill_number:
        bill.warnings.append("bill number not found")
    if not bill.bill_date:
        bill.warnings.append("bill date not found")
    if not bill.patient_name:
        bill.warnings.append("patient name not found")
    if bill.printed_total is None:
        bill.warnings.append("printed total not found")
    if not bill.line_items:
        bill.warnings.append("no line items parsed")
    else:
        for item in bill.line_items:
            if item.amount <= 0:
                bill.warnings.append(f"missing amount for item: {item.description}")
    return bill
