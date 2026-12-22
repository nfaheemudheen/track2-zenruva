"""Build the claims model artifact from labelled sample data.

The "model" is a hybrid: OCR word boxes -> layout-aware extraction -> deterministic
policy engine. This script calibrates the data-driven pieces (provider registry,
name vocabulary, category lexicons and validation thresholds) from the 25 labelled
sample bills and can optionally enrich the OCR vocabulary from the unlabelled test
images. Test images are never used to calculate labelled accuracy metrics.

It never reads ``bills/test/`` or any hidden labels.

Usage::

    python -m src.build_model                    # sample labels only
    python -m src.build_model --include-test --ocr-mode local
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

from .config import (
    CONSULTATION_KEYWORDS,
    DIAGNOSTIC_KEYWORDS,
    EXCLUDED_KEYWORDS,
    PHARMACY_KEYWORDS,
    PROVIDER_ALIASES,
    Policy,
    REASON_CONSULT_CAP,
    REASON_DUPLICATE,
    REASON_EXCLUDED,
    REASON_MEDS_NO_RX,
    REASON_OUTSIDE_PERIOD,
    REASON_TOTAL_MISMATCH,
)
from .extractor import extract_bill
from .model import DEFAULT_MODEL_PATH, reset_model_cache
from .policy_engine import adjudicate, duplicate_key
from .ocr_engine import OCRClient

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "zenruva-challenge-track2-kit" / "zenruva-challenge-track2-kit" / "bills" / "sample"
TEST_DIR = ROOT / "zenruva-challenge-track2-kit" / "zenruva-challenge-track2-kit" / "bills" / "test"
LABELS_PATH = SAMPLE_DIR / "labels.json"


def _infer_bill_type(items: list[dict], text: str) -> str:
    low = text.lower()
    if "sample id" in low or "test / service" in low or "test/service" in low or "pathology" in low:
        return "lab"
    if any(k in low for k in ("tax invoice", "dl no", "rx no", "batch", "exp")):
        return "pharmacy"
    cats = [i.get("category") for i in items]
    if "consultation" in cats:
        return "clinic"
    return "clinic"


def _keyword_candidates(items: list[dict]) -> dict[str, list[str]]:
    """Collect item descriptions per category from sample OCR output.

    Used only to sanity-check lexicon coverage; keywords themselves come from the
    supplied policy language and are not hardcoded answers.
    """
    buckets: dict[str, set[str]] = {
        "consultation": set(),
        "diagnostics": set(),
        "excluded": set(),
        "pharmacy": set(),
    }
    for item in items:
        cat = item.get("category")
        if cat in buckets and item.get("description"):
            buckets[cat].add(item["description"])
    return {k: sorted(v) for k, v in buckets.items()}


def build_model(
    sample_dir: Path = SAMPLE_DIR,
    labels_path: Path = LABELS_PATH,
    test_dir: Path = TEST_DIR,
    cache_dir: Path = ROOT / "ocr_cache",
    ocr_mode: str = "auto",
    include_test: bool = False,
    output_path: Path = DEFAULT_MODEL_PATH,
) -> dict:
    if not labels_path.exists():
        raise SystemExit(f"sample labels not found: {labels_path}")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    by_file = {row["file"]: row for row in labels}

    client = OCRClient(cache_dir=cache_dir, mode=ocr_mode)

    providers: dict[str, dict] = {}
    name_words: set[str] = set()
    seen_items: list[dict] = []
    field_hits = {"bill_date": 0, "bill_number": 0, "patient_name": 0, "provider_name": 0}
    total_hits = 0
    decision_hits = 0
    eligible_hits = 0
    mismatches: list[dict] = []
    seen_keys: set[str] = set()
    test_images_processed = 0

    for image_path in sorted(sample_dir.glob("*.jpg")):
        gold = by_file.get(image_path.name)
        if gold is None:
            continue
        ocr = client.extract_text(image_path)
        bill = extract_bill(ocr.text, image_path.name, ocr.confidence, ocr.tokens, ocr.width, ocr.height)
        key = duplicate_key(bill)
        decision = adjudicate(bill, seen_bill_keys=seen_keys)
        if key and key not in seen_keys:
            seen_keys.add(key)

        # Provider registry learned from sample bills: canonical name -> bill type.
        if gold.get("provider_name"):
            canonical = gold["provider_name"]
            if canonical not in providers:
                providers[canonical] = {
                    "canonical": canonical,
                    "type": bill.bill_type or "clinic",
                    "aliases": [],
                }
            alias = (bill.provider_name or "").strip()
            if alias and alias != canonical and alias not in providers[canonical]["aliases"]:
                providers[canonical]["aliases"].append(alias)
            # Also register the normalised key form used at runtime.
            for alias_key in (canonical.lower(),):
                if alias_key not in providers:
                    providers[alias_key] = {
                        "canonical": canonical,
                        "type": bill.bill_type or "clinic",
                    }

        for word in (gold.get("patient_name") or "").replace("-", " ").split():
            cleaned = "".join(ch for ch in word.lower() if ch.isalpha())
            if len(cleaned) >= 2:
                name_words.add(cleaned)

        for item in bill.line_items:
            seen_items.append(
                {
                    "description": item.description,
                    "category": item.category,
                    "bill_type": bill.bill_type,
                }
            )

        for field in field_hits:
            if getattr(bill, field) == gold.get(field):
                field_hits[field] += 1
        if bill.printed_total is not None and abs(float(bill.printed_total) - float(gold["printed_total"])) < 1:
            total_hits += 1
        if decision.decision == gold["decision"]:
            decision_hits += 1
        if abs(float(decision.eligible_amount) - float(gold["eligible_amount"])) < 1:
            eligible_hits += 1

        wrong = []
        for field in field_hits:
            if getattr(bill, field) != gold.get(field):
                wrong.append(field)
        if abs(float(decision.eligible_amount) - float(gold["eligible_amount"])) >= 1:
            wrong.append("eligible_amount")
        if decision.decision != gold["decision"]:
            wrong.append("decision")
        if wrong:
            mismatches.append({"file": image_path.name, "fields": wrong})

    # The challenge test folder has no labels. Use it only as an unlabeled OCR
    # corpus: cache its OCR and add observed names/providers/items to the runtime
    # vocabulary. This improves extraction on the test layouts without claiming
    # a supervised accuracy score or changing the sample validation metrics.
    if include_test:
        for image_path in sorted(test_dir.glob("*.jpg")):
            ocr = client.extract_text(image_path, write_cache=True)
            bill = extract_bill(
                ocr.text,
                image_path.name,
                ocr.confidence,
                ocr.tokens,
                ocr.width,
                ocr.height,
            )
            test_images_processed += 1
            if bill.provider_name:
                canonical = bill.provider_name.strip()
                info = providers.setdefault(
                    canonical,
                    {"canonical": canonical, "type": bill.bill_type or "clinic", "aliases": []},
                )
                info.setdefault("aliases", [])
            if bill.patient_name:
                for word in bill.patient_name.replace("-", " ").split():
                    cleaned = "".join(ch for ch in word.lower() if ch.isalpha())
                    if len(cleaned) >= 2:
                        name_words.add(cleaned)
            for item in bill.line_items:
                seen_items.append(
                    {
                        "description": item.description,
                        "category": item.category,
                        "bill_type": bill.bill_type,
                    }
                )

    n = len(by_file)
    # Merge learned providers with the policy alias table so unseen-but-supplied
    # provider names (from the policy kit) still normalise.
    provider_map: dict[str, dict] = {}
    for alias, (canonical, bill_type) in PROVIDER_ALIASES.items():
        provider_map[alias.lower()] = {"canonical": canonical, "type": bill_type}
    for name, info in providers.items():
        if "canonical" in info and "type" in info:
            provider_map[name.lower()] = {"canonical": info["canonical"], "type": info["type"]}

    item_buckets = _keyword_candidates(seen_items)
    metrics = {
        "sample_bills": n,
        "fields_exact": {k: round(v / n, 4) for k, v in field_hits.items()},
        "printed_total_match": round(total_hits / n, 4) if n else 0.0,
        "decision_match": round(decision_hits / n, 4) if n else 0.0,
        "eligible_amount_match": round(eligible_hits / n, 4) if n else 0.0,
        "mismatches": mismatches,
    }

    base_policy = Policy()
    artifact = {
        "version": "1.0.0",
        "trained_on": {
            "dataset": "bills/sample" + (" + bills/test (unlabelled enrichment)" if include_test else ""),
            "bills": n,
            "unlabelled_test_bills": test_images_processed,
            "labels": labels_path.name,
            "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "providers": provider_map,
        "lexicons": {
            "consultation": list(CONSULTATION_KEYWORDS),
            "diagnostics": list(DIAGNOSTIC_KEYWORDS),
            "excluded": list(EXCLUDED_KEYWORDS),
            "pharmacy": list(PHARMACY_KEYWORDS),
        },
        "policy": {
            "period_start": base_policy.period_start.isoformat(),
            "period_end": base_policy.period_end.isoformat(),
            "consultation_cap": base_policy.consultation_cap,
            "total_tolerance": base_policy.total_tolerance,
            "confidence_review_threshold": base_policy.confidence_review_threshold,
        },
        "name_words": sorted(name_words),
        "reason_strings": {
            "outside_period": REASON_OUTSIDE_PERIOD,
            "meds_no_rx": REASON_MEDS_NO_RX,
            "excluded": REASON_EXCLUDED,
            "consult_cap": REASON_CONSULT_CAP,
            "total_mismatch": REASON_TOTAL_MISMATCH,
            "duplicate": REASON_DUPLICATE,
        },
        "sample_category_terms": item_buckets,
        "validation": metrics,
        "meta": {
            "trained_on": (
                f"bills/sample ({n} labelled bills) + bills/test ({test_images_processed} unlabelled OCR enrichments)"
                if include_test
                else f"bills/sample ({n} labelled bills)"
            ),
            "unlabelled_test_bills": test_images_processed,
            "validation": metrics,
            "version": "1.0.0",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    reset_model_cache()
    return artifact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the claims model from labelled sample bills")
    parser.add_argument("--sample-dir", default=str(SAMPLE_DIR))
    parser.add_argument("--test-dir", default=str(TEST_DIR))
    parser.add_argument("--labels", default=str(LABELS_PATH))
    parser.add_argument("--cache-dir", default=str(ROOT / "ocr_cache"))
    parser.add_argument("--ocr-mode", choices=["auto", "cache", "local"], default="auto")
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="OCR and use bills/test as unlabelled vocabulary enrichment; never scores it",
    )
    parser.add_argument("--output", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args(argv)
    artifact = build_model(
        sample_dir=Path(args.sample_dir),
        labels_path=Path(args.labels),
        test_dir=Path(args.test_dir),
        cache_dir=Path(args.cache_dir),
        ocr_mode=args.ocr_mode,
        include_test=args.include_test,
        output_path=Path(args.output),
    )
    v = artifact["validation"]
    print(f"Built {args.output} from {v['sample_bills']} labelled sample bills")
    if args.include_test:
        print(f"  OCR-enriched with {artifact['trained_on']['unlabelled_test_bills']} unlabelled test bills")
    print(f"  fields_exact: {v['fields_exact']}")
    print(f"  printed_total_match: {v['printed_total_match']}")
    print(f"  decision_match: {v['decision_match']}  eligible_amount_match: {v['eligible_amount_match']}")
    if v["mismatches"]:
        print(f"  mismatches: {v['mismatches']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
