# Zenruva Claims — Track 2

Zenruva is an offline medical-bill reader and claim adjudicator. It combines
on-device RapidOCR, layout-aware extraction, and deterministic policy rules in a
Flask review dashboard and command-line pipeline.

## What it does

- Reads clinic receipts, pharmacy invoices, and laboratory bills.
- Extracts provider, bill number, date, patient, doctor, line items, quantities,
  amounts, prescription status, and printed totals.
- Pairs descriptions with the correct amount column instead of confusing rates,
  quantities, or batch numbers with amounts.
- Repairs common OCR issues such as compact dates, handwritten totals, and
  `/-` being read as `1-`.
- Applies the supplied policy and returns `approve`, `partial`, `reject`, or
  `manual_review` with an explanation.
- Exports predictions as JSON, CSV, and an audit ZIP.

## Data and model provenance

The challenge kit contains:

| Dataset | Contents | Labels | How it is used |
|---|---:|---:|---|
| `bills/sample/` | 25 bills | `labels.json` | Supervised calibration and validation |
| `bills/test/` | 31 bills | Not supplied | OCR enrichment and runtime testing only |

The model is a hybrid extractor, not a neural classifier trained from scratch.
The labelled sample set supplies the provider registry, patient-name vocabulary,
policy configuration, and validation metrics. The optional test enrichment pass
runs OCR over all 31 test images, stores their OCR results, and adds observed
provider/name vocabulary. Because the test set has no labels, it is **not** used
to calculate accuracy or decision scores.

## Quick start

```powershell
# Install dependencies
pip install -r requirements.txt

# Build from the 25 labelled sample bills only
python -m src.build_model --ocr-mode cache

# Build with OCR enrichment from every image in bills/test
python -m src.build_model --include-test --ocr-mode local

# Run the labelled sample set
python -m src.pipeline `
  --dataset zenruva-challenge-track2-kit/zenruva-challenge-track2-kit/bills/sample `
  --ocr-mode cache `
  --output output/sample_predictions.json `
  --csv output/sample_predictions.csv `
  --audit output/audit_sample.json

# Score the sample predictions
python zenruva-challenge-track2-kit/zenruva-challenge-track2-kit/score_claims.py `
  output/sample_predictions.json `
  zenruva-challenge-track2-kit/zenruva-challenge-track2-kit/bills/sample/labels.json
```

## Process every test image

The command below runs the full pipeline over all images in `bills/test/`:

```powershell
python -m src.pipeline `
  --dataset zenruva-challenge-track2-kit/zenruva-challenge-track2-kit/bills/test `
  --ocr-mode local `
  --output output/test_predictions.json `
  --csv output/test_predictions.csv `
  --audit output/audit_test.json
```

For the combined model build and test OCR enrichment, use:

```powershell
python -m src.build_model --include-test --ocr-mode local
```

This processes all 31 test images and writes reusable OCR results under
`ocr_cache/test/`. Hidden challenge labels are not included in the repository,
so test accuracy can only be measured when those labels are provided separately.

## Run the dashboard

```powershell
python app.py
```

Open <http://127.0.0.1:5000>. Use **Browse bills/test** to select one or more
test images, or drag in your own JPG, PNG, WEBP, BMP, or TIFF bill. The dashboard
shows extraction details, line-item categories, policy calculations, OCR text,
warnings, progress, and export controls.

## OCR modes

| Mode | Behaviour |
|---|---|
| `local` | Runs RapidOCR on-device and returns text plus word boxes. |
| `auto` | Uses an existing cache entry when available; otherwise runs local OCR. |
| `cache` | Requires an existing OCR cache entry; useful for reproducible tests. |

No bill image is sent to a cloud OCR service. No API key or network connection
is required at runtime.

## Policy summary

1. Missing critical fields, an unclear total, or low OCR confidence produces
   `manual_review`.
2. A printed-total/line-item mismatch produces `manual_review`.
3. Duplicate submissions are rejected after the first occurrence in a batch.
4. Bills outside 1 Apr 2026 through 31 Mar 2027 are rejected.
5. Consultations are covered up to ₹1,000 per bill.
6. Diagnostics are covered in full.
7. Pharmacy items require a prescription.
8. Supplements, cosmetics, and toiletries are excluded.

## Project layout

```text
app.py                      Flask API and dashboard backend
templates/index.html        Dashboard markup
static/app.js               Dashboard interactions and rendering
static/style.css            Responsive dashboard styles
src/local_ocr.py            RapidOCR runner
src/ocr_engine.py           OCR cache and local-engine interface
src/layout.py               OCR tokens and row grouping
src/extractor.py            Layout-aware field and line-item extraction
src/policy_engine.py        Deterministic claim adjudication
src/build_model.py          Sample calibration plus optional test enrichment
src/pipeline.py             JSON/CSV/audit batch pipeline
model/claims_model.json     Generated runtime model artifact
ocr_cache/sample/           Cached OCR for sample bills
ocr_cache/test/             Cached OCR for enriched test bills
tests/                      Unit, integration, OCR, frontend, and policy tests
```

## Tests

```powershell
python -m pytest -q
```

The suite covers date repair, amount-column selection, flattened OCR fallback,
spatial extraction, total reconciliation, policy precedence, OCR caching,
sample scoring, test-image API restrictions, and dashboard endpoints.

## Notes

- `model/claims_model.json` is generated output. Rebuild it after changing the
  extractor, policy, or enrichment inputs.
- The test set has no ground-truth labels in the kit. Do not interpret the
  enrichment pass as a test accuracy score.
- For a clean sample-only artifact, omit `--include-test`.
