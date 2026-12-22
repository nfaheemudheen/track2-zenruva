# Track 2: Smart OPD claims

**The problem.** Employees upload photos of clinic and pharmacy bills to claim outpatient (OPD) expenses. Someone reads each bill, types in the details and checks it against the policy by hand. It is slow, error-prone and easy to game.

**Your job.** Build a tool that reads a bill photo, pulls out the details and decides what the policy pays, with clear reasons a human can check.

The photos are like the real thing: clinic receipts (some filled in by hand), pharmacy till rolls and lab invoices, taken on a phone at an angle, with stamps, folds and shadows. Dates are printed in many formats; always give them as `YYYY-MM-DD`.

## What's in this kit
| Path | What it is |
|---|---|
| `bills/sample/` | 25 bill photos plus `labels.json` with the expected answers |
| `bills/test/` | 31 bill photos without answers. We score your results on these. |
| `score_claims.py` | Scores a `predictions.json` file against labels |

## The policy (keep it simple)
- Policy period: 1 April 2026 to 31 March 2027. Bills outside it are rejected.
- Consultations are covered up to ₹1,000 per visit.
- Diagnostics and lab tests are covered in full.
- Medicines are covered only with a prescription. A pharmacy bill shows this with a doctor's name and an Rx number ("Dr: SELF" means none). A clinic bill notes it under the items.
- Supplements, cosmetics and toiletries are not covered.
- If the printed total doesn't match the line items, send it for manual review and pay nothing for now.
- The same bill submitted twice is rejected.
- If nothing on a bill is covered, it is rejected.

Decisions: `approve`, `partial`, `reject` or `manual_review`.

## What to submit
1. `predictions.json` for every bill in `bills/test/` (format at the top of `score_claims.py`)
2. Your code (GitHub link)
3. A one-page design note and a 2 to 3 minute demo video

Check yourself on the sample set first:
```
python3 score_claims.py my_sample_predictions.json bills/sample/labels.json
```

## Judging (100)
- **60:** auto score on the hidden test labels (fields 20, eligible amount 15, decision 25)
- **25:** design note: how you read bills, how you'd handle a blurry photo or a handwritten bill, and how a reviewer sees *why* a decision was made
- **15:** demo and code quality

Any approach is welcome: OCR plus rules, a vision model, or both. If you use an AI service, say which one and what it costs per bill.

All clinics, people and bills here are fictional.
