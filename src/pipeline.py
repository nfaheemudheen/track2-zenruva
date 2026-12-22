"""End-to-end CLI: OCR -> extraction -> policy engine -> predictions.

Examples
--------
On-device OCR (uses the bundled sample OCR cache for the sample bills when
present, and runs OxOCR for any new image):
    python -m src.pipeline --dataset .../bills/sample --ocr-mode auto \
        --output output/sample_predictions.json --csv output/sample_predictions.csv

Re-run OCR with OxOCR on every image:
    python -m src.pipeline --dataset <folder> --ocr-mode local \
        --output predictions.json --csv predictions.csv --audit output/audit.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .config import DECISIONS
from .extractor import ExtractedBill, extract_bill, money
from .model import get_model
from .policy_engine import adjudicate, duplicate_key
from .ocr_engine import OCRClient, OCRResult

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
PREDICTION_COLUMNS = [
    "file",
    "bill_date",
    "bill_number",
    "patient_name",
    "provider_name",
    "printed_total",
    "eligible_amount",
    "decision",
    "reasons",
]


def discover_images(dataset: Path) -> list[Path]:
    if dataset.is_file():
        return [dataset]
    files = [
        p for p in dataset.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    return sorted(files, key=lambda p: (p.parent.name, p.name))


def prediction_record(bill: ExtractedBill, decision, ocr: OCRResult) -> dict:
    return {
        "file": bill.file,
        "bill_date": bill.bill_date,
        "bill_number": bill.bill_number,
        "patient_name": bill.patient_name,
        "provider_name": bill.provider_name,
        "printed_total": money(bill.printed_total),
        "eligible_amount": money(decision.eligible_amount),
        "decision": decision.decision,
        "reasons": list(decision.reasons),
    }


def write_predictions_json(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_predictions_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=PREDICTION_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = dict(record)
            row["reasons"] = "; ".join(record.get("reasons") or [])
            writer.writerow(row)


def validate_records(records: list[dict], expected_files: list[str]) -> list[str]:
    errors: list[str] = []
    seen = [r.get("file") for r in records]
    if len(seen) != len(set(seen)):
        errors.append("duplicate file entries in predictions")
    missing = sorted(set(expected_files) - set(seen))
    extra = sorted(set(seen) - set(expected_files))
    if missing:
        errors.append(f"missing predictions for: {missing}")
    if extra:
        errors.append(f"unexpected file entries: {extra}")
    for r in records:
        f = r.get("file")
        if not r.get("bill_date"):
            errors.append(f"{f}: missing bill_date")
        for key in ("printed_total", "eligible_amount"):
            if not isinstance(r.get(key), (int, float)):
                errors.append(f"{f}: {key} is not numeric")
        if r.get("decision") not in DECISIONS:
            errors.append(f"{f}: invalid decision {r.get('decision')!r}")
        if not isinstance(r.get("reasons"), list):
            errors.append(f"{f}: reasons must be a list")
    return errors


def process_dataset(
    dataset: str | Path,
    output_json: str | Path,
    output_csv: str | Path | None = None,
    audit_path: str | Path | None = None,
    cache_dir: str | Path | None = "ocr_cache",
    ocr_mode: str = "auto",
    write_cache: bool = False,
    verbose: bool = True,
) -> list[dict]:
    dataset = Path(dataset)
    images = discover_images(dataset)
    if not images:
        raise SystemExit(f"No bill images found under {dataset}")
    client = OCRClient(cache_dir=cache_dir, mode=ocr_mode)
    policy = get_model().policy

    records: list[dict] = []
    audit: list[dict] = []
    seen_keys: set[str] = set()
    sources: dict[str, int] = {}

    for image_path in images:
        ocr = client.extract_text(image_path, write_cache=write_cache)
        sources[ocr.source] = sources.get(ocr.source, 0) + 1
        bill = extract_bill(
            ocr.text,
            image_path.name,
            ocr.confidence,
            ocr.tokens,
            ocr.width,
            ocr.height,
            image_path=str(image_path),
        )
        bill.warnings.extend(ocr.warnings)
        key = duplicate_key(bill)
        decision = adjudicate(bill, seen_bill_keys=seen_keys, policy=policy)
        if key and key not in seen_keys:
            seen_keys.add(key)
        record = prediction_record(bill, decision, ocr)
        records.append(record)
        audit.append(
            {
                "prediction": record,
                "ocr": {
                    "source": ocr.source,
                    "confidence": ocr.confidence,
                    "warnings": ocr.warnings,
                },
                "bill": bill.to_audit_dict(),
                "decision": decision.to_dict(),
            }
        )
        if verbose:
            reasons = "; ".join(record["reasons"]) if record["reasons"] else "-"
            print(
                f"{record['file']:>14} | {str(record['bill_date']):10} | "
                f"{str(record['printed_total']):>8} | {str(record['eligible_amount']):>8} | "
                f"{record['decision']:<13} | {reasons}"
            )

    errors = validate_records(records, [p.name for p in images])
    if errors:
        raise SystemExit("Prediction validation failed:\n - " + "\n - ".join(errors))

    write_predictions_json(records, Path(output_json))
    if output_csv:
        write_predictions_csv(records, Path(output_csv))
    if audit_path:
        Path(audit_path).parent.mkdir(parents=True, exist_ok=True)
        Path(audit_path).write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if verbose:
        counts: dict[str, int] = {}
        for r in records:
            counts[r["decision"]] = counts.get(r["decision"], 0) + 1
        print(f"\nProcessed {len(records)} bills from {dataset}")
        print(f"OCR sources: {sources}")
        print(f"Decisions: {counts}")
        print(f"Wrote {output_json}" + (f" and {output_csv}" if output_csv else ""))
    return records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track 2 OPD claims pipeline (on-device OCR + Python)")
    parser.add_argument("--dataset", required=True, help="Bill image file or directory")
    parser.add_argument("--output", required=True, help="Output predictions JSON path")
    parser.add_argument("--csv", help="Optional output predictions CSV path")
    parser.add_argument("--audit", help="Optional detailed audit JSON path")
    parser.add_argument("--cache-dir", default="ocr_cache", help="Directory containing cached OCR transcripts")
    parser.add_argument("--ocr-mode", choices=["auto", "cache", "local"], default="auto")
    parser.add_argument("--write-cache", action="store_true", help="Persist local OCR output to the cache")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    process_dataset(
        dataset=args.dataset,
        output_json=args.output,
        output_csv=args.csv,
        audit_path=args.audit,
        cache_dir=args.cache_dir,
        ocr_mode=args.ocr_mode,
        write_cache=args.write_cache,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
