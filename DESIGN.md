# Design Note — Zenruva Claims (Track 2: Smart OPD Claims)

## 1. Problem and approach

Employees submit phone photos of clinic receipts, pharmacy till rolls and lab invoices.
The system must read each photo, pull out the claim fields and line items, and decide
what the policy pays with reasons a human can verify.

Our approach is a hybrid **OCR → layout-aware extraction → sample-trained configuration
→ deterministic policy engine**, wrapped in a reviewer-facing web app:

* **On-device RapidOCR (PP-OCR ONNX)** is the OCR engine. It returns full text plus
  word-level bounding boxes and confidences, which is what makes multi-column receipts
  readable, and it runs locally without any cloud account, API key or credentials.
* The same token/box structure feeds the layout-aware extractor for both cached sample
  OCR and live local OCR runs, so behaviour is consistent.
* **No LLM guesses at adjudication.** The policy engine is deterministic and every
  reason string maps to a supplied policy rule. This keeps decisions auditable and
  reproducible.
* **Test folder untouched by the model.** `model/claims_model.json` is built exclusively from the 25
  labelled bills in `bills/sample/`. `bills/test/` is never read by the model builder, never cached and never
  used for training or tuning (the frontend picker only lists/serves those images for the user's own testing).
  On the sample set the pipeline scores **60.0 / 60** (fields 20/20, amounts 15/15, decisions 25/25) with real OCR output.

## 2. Reading bills

### 2.1 OCR layer (`src/ocr_engine.py`, `src/local_ocr.py`, `src/layout.py`)

Images are EXIF-rotated, converted to RGB, upscaled when the short edge is under
650 px, and capped at 2400 px on the long edge. RapidOCR (PP-OCR ONNX models) runs
on-device and returns full text, word boxes and average confidence. Word boxes are
normalised into `OCRToken` objects (`text, x0, y0, x1, y1, confidence`), grouped into
visual lines with a tight tolerance (0.55 × median box height), and kept alongside
the raw text.

`auto` mode reuses the cached raw OCR of the supplied **sample** bills and runs
on-device OCR for any new upload; `local` mode always runs RapidOCR and `cache` mode
reads only the sample cache. User uploads are never matched against the sample cache.

### 2.2 Layout-aware extraction (`src/extractor.py`)

Naive line joining fails on these photos because OCR reading order interleaves
columns. Instead the extractor uses geometry:

* **Header fields** — `_right_token` finds the value printed to the right of a label
  (`Name:`, `No.`, `Invoice No`, `Dr:`, `Rx No`) on the same visual row. Provider is
  normalised through the sample-trained registry, with a title-cased header fallback
  for unseen providers. Bill family (clinic / pharmacy / lab) follows the provider
  registry or header keywords.
* **Pharmacy tables** — description tokens in the left column are grouped into rows and
  paired with right-column amount tokens by vertical order; quantities are read from
  the qty column beside each description.
* **Clinic tables** — `S.No | Particulars | Amount` rows are paired left-to-right,
  handling rows where the S.No is missing and descriptions wrap.
* **Lab tables** — `Code | Test / Service | Amount` rows; two-column header boxes
  (`Invoice No` / `Invoice Date`, `Patient` / `Age`) stay separate thanks to tight row
  grouping.
* **OCR repairs** — common confusions are repaired with explicit, testable rules:
  `Bill`/`Bi1l` label variants; `91/-` read as `911-`; `INVI26-27/05244` → `INV/26-27/05244`;
  concatenated patient names segmented with the sample name vocabulary; amounts
  reconciled to the printed total only when a single plausible character confusion
  explains the difference (and a warning is recorded).
* **Totals** — `Net Amount` / `Net Payable` / `Gross Amount` / `Grand Total` labels are
  read spatially. When the numeric total is garbled by OCR (e.g. `-/0h8`), the amount
  in words (`Rupees Eight Hundred Forty only`) recovers the printed total.
* **Prescription signal** — pharmacy bills require a doctor and an Rx number
  (`Dr: SELF` means none); clinic bills are read from the note under the items
  (`No prescription` → false, `Medicines as per prescription (attached)` → true,
  absent → unknown).

### 2.3 Line-based fallback

If only raw text is available (e.g. a text-only OCR response), regex-based parsers for
the three bill families take over. This keeps the extractor usable with any OCR
provider and gives the test suite a fast path for synthetic inputs.

## 3. Blurry photos and handwritten bills

* **Blurry / low-resolution photos**: preprocessing upscales small images before OCR;
  the OCR layer averages word confidence. If critical fields are missing/unreadable or
  average confidence falls below the configured floor (0.45), the claim is routed to
  `manual_review` with the exact missing fields named rather than guessing.
* **Handwritten bills**: handwritten clinic receipts are the hardest case. We rely on
  RapidOCR's word boxes plus layout constraints (labels beside values, amounts in the
  right column) and amount-in-words recovery for the total. When handwriting defeats
  OCR (e.g. the total is unreadable and no words backup exists, or a line item cannot
  be read), the bill is not silently approved: missing fields or a total/line-item
  mismatch send it to `manual_review` with eligible amount 0. If an amount is a
  plausible single-character OCR confusion and reconciles to the printed total, it is
  repaired with a visible warning in the audit trail so a reviewer can double-check.
* **Ambiguity is surfaced, not hidden**: every warning (reconciled amount, missing
  provider, low confidence) appears in the audit JSON and the frontend card.

## 4. Model trained only on `bills/sample/`

`python -m src.build_model` runs extraction + adjudication over the 25 sample bills and
labels and writes `model/claims_model.json`:

| Component | Learned from sample |
|---|---|
| Provider registry | canonical provider name → bill family (12 sample providers) |
| Name vocabulary | patient-name words for splitting concatenated OCR names |
| Category lexicons | consultation / diagnostics / pharmacy / excluded terms, validated against sample line items |
| Policy thresholds | period, ₹1,000 consultation cap, ₹0.99 reconciliation tolerance, confidence floor |
| Validation metrics | field accuracy, total match, eligible amount match, decision match, mismatches |

The artifact records its provenance (`trained_on.dataset = "bills/sample"`,
`bills = 25`) and current validation is 100% on every metric with zero mismatches.
Runtime loads this artifact via `src/model.py`; policy defaults remain as a fallback
if the artifact is absent.

## 5. Adjudication (`src/policy_engine.py`)

Precedence is deliberate so results are explainable:

1. **Missing / unclear critical fields** (provider, bill number, date, patient, printed
   total, line items, or low OCR confidence) → `manual_review`, eligible 0.
2. **Printed total does not match the sum of line items** → `manual_review`, eligible 0,
   reason `printed total does not match line items`. This is checked before coverage
   because a wrong total makes any payout unsafe.
3. **Duplicate submission** (same normalised provider + bill number already seen in the
   batch) → `reject`, eligible 0, reason `duplicate bill submission`; the first copy is
   adjudicated normally.
4. **Date outside 1 Apr 2026 – 31 Mar 2027 inclusive** → `reject`, eligible 0, reason
   `bill date outside policy period`.
5. **Coverage**: consultations capped at ₹1,000 per bill (`consultation capped at Rs. 1000`);
   diagnostics in full; pharmacy only with a prescription (`medicines need a prescription`);
   supplements/cosmetics/toiletries never covered (`supplements and cosmetics are not covered`).
   Eligible is capped at the printed total. Zero eligible → `reject`; fully covered →
   `approve` with no reasons; otherwise `partial` with the deduction reasons.

## 6. How a reviewer sees *why*

* **CLI**: `--audit output/audit_sample.json` writes, per bill, the prediction, OCR
  source/confidence/warnings, extracted bill (line items with category, qty, amount,
  prescription flag) and the decision's checks (line-item sum vs printed total,
  duplicate key, per-category totals and allowed amounts, reasons).
* **Frontend** (`python app.py`): clicking the upload area opens a picker gallery
  showing **only the images under `bills/test`** (images are served read-only from
  `/api/test-image/...`, and `/api/test-images` lists them); the user selects one or
  many and analyzes them. Device photos can still be drag-dropped. Each result card
  shows the bill image, decision badge, eligible payout, extracted fields, and
  plain-language reason chips. The expandable **Audit details** panel lists every line
  item with its category pill, a coverage breakdown (allowed vs total per category), a
  decision trace, OCR confidence and warnings, and the raw OCR text. Batch-level
  duplicate detection and CSV/ZIP export in the scorer's exact columns support
  submission and spot-checking. This picker/frontend does not feed the model-building
  or calibration path; the artifact remains sample-only.

## 7. Cost and operations

* On-device RapidOCR: free, ~3–8 s per bill on CPU, with no cloud account, API key
  or service credentials required.
* Everything runs locally with Flask; no bill data leaves the machine.

## 8. Limitations and next steps

* OCR accuracy depends on photo quality and handwriting; low-confidence or unreadable
  bills are routed to `manual_review`.
* Unseen provider names rely on header title-casing and keyword bill-family detection.
* Handwritten totals with no numeric or words backup route to `manual_review` by design.
* With labelled data beyond the sample set, the lexicon and provider registry can be
  extended by re-running `python -m src.build_model` against a different labelled folder
  without changing runtime code.
