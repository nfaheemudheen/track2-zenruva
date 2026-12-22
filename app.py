"""Zenruva OPD Claims - web frontend backend.

Flask app that lets a reviewer pick bill photos from ``bills/test/`` (or drag
photos in), runs OCR with the on-device OxOCR engine, extracts the bill,
applies the policy and returns a full explanation for every decision.

Run:
    python app.py
    # open http://127.0.0.1:5000
"""
from __future__ import annotations

import io
import json
import tempfile
import threading
import uuid
import zipfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file

from src.extractor import extract_bill, money
from src.model import get_model
from src.pipeline import PREDICTION_COLUMNS, discover_images, prediction_record
from src.policy_engine import adjudicate, duplicate_key
from src.ocr_engine import OCRError, OCRClient

ROOT = Path(__file__).resolve().parent
KIT = ROOT / "zenruva-challenge-track2-kit" / "zenruva-challenge-track2-kit"
SAMPLE_DIR = KIT / "bills" / "sample"
TEST_DIR = KIT / "bills" / "test"
CACHE_DIR = ROOT / "ocr_cache"
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB per image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024

# Per-batch duplicate tracking (batch_id -> {"seen": set[str], "lock": Lock}).
_BATCHES: dict[str, dict] = {}
_BATCHES_LOCK = threading.Lock()


def _get_client() -> OCRClient:
    # On-device OxOCR for every bill (sample files, test files and uploads).
    return OCRClient(cache_dir=CACHE_DIR, mode="local")


def _batch_state(batch_id: str | None, reset: bool) -> tuple[str, set[str]]:
    batch_id = batch_id or uuid.uuid4().hex
    with _BATCHES_LOCK:
        if reset or batch_id not in _BATCHES:
            _BATCHES[batch_id] = {"seen": set(), "lock": threading.Lock()}
        return batch_id, _BATCHES[batch_id]["seen"]


def _analyze_path(
    image_path: Path,
    display_name: str,
    client: OCRClient,
    seen_keys: set[str],
    model,
) -> dict:
    ocr = client.extract_text(image_path)
    bill = extract_bill(
        ocr.text,
        display_name,
        ocr.confidence,
        ocr.tokens,
        ocr.width,
        ocr.height,
        image_path=str(image_path),
    )
    bill.warnings.extend(ocr.warnings)
    key = duplicate_key(bill)
    decision = adjudicate(bill, seen_bill_keys=seen_keys, policy=model.policy)
    if key and key not in seen_keys:
        seen_keys.add(key)
    record = prediction_record(bill, decision, ocr)
    return {
        "file": display_name,
        "prediction": record,
        "bill": bill.to_audit_dict(),
        "decision": decision.to_dict(),
        "ocr": {
            "source": ocr.source,
            "confidence": round(float(ocr.confidence), 3),
            "warnings": list(ocr.warnings),
            "token_count": len(ocr.tokens),
            "text": ocr.text,
        },
    }


def _analyze_file(
    image_path: Path,
    display_name: str,
    batch_id: str | None,
    reset: bool,
) -> dict:
    model = get_model()
    client = _get_client()
    batch_id, seen = _batch_state(batch_id, reset)
    with _BATCHES_LOCK:
        state = _BATCHES.get(batch_id)
    lock = state["lock"] if state else threading.Lock()
    with lock:
        result = _analyze_path(image_path, display_name, client, seen, model)
    result["batch_id"] = batch_id
    result["model"] = {
        "version": model.meta.get("version") if isinstance(model.meta, dict) else None,
        "trained_on": "bills/sample",
    }
    return result


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/brand-logo.png")
def brand_logo():
    logo = ROOT / "templates" / "zenruva_logo.png"
    if not logo.exists():
        return jsonify({"error": "logo not found"}), 404
    return send_file(logo, mimetype="image/png", max_age=3600)


@app.route("/api/status")
def api_status():
    client = _get_client()
    model = get_model()
    status = client.engine_status()
    status["model"] = {
        "version": (model.meta or {}).get("version", "1.0.0") if isinstance(model.meta, dict) else "1.0.0",
        "trained_on": "25 labelled sample bills (bills/sample)",
        "validation": (model.meta or {}).get("validation") if isinstance(model.meta, dict) else None,
    }
    status["policy"] = {
        "period_start": model.policy.period_start.isoformat(),
        "period_end": model.policy.period_end.isoformat(),
        "consultation_cap": model.policy.consultation_cap,
    }
    status["samples"] = sorted(p.name for p in SAMPLE_DIR.glob("*.jpg")) if SAMPLE_DIR.exists() else []
    status["test_images"] = sorted(p.name for p in TEST_DIR.glob("*.jpg")) if TEST_DIR.exists() else []
    return jsonify(status)


def _list_images(folder: Path) -> list[dict]:
    if not folder.exists():
        return []
    return [
        {"name": p.name, "url": f"/api/test-image/{p.name}"}
        for p in sorted(folder.glob("*.jpg"))
        if p.suffix.lower() in ALLOWED_SUFFIXES
    ]


@app.route("/api/test-images")
def api_test_images():
    """List the bill images available under bills/test for the upload picker."""
    images = _list_images(TEST_DIR)
    return jsonify({"images": images, "count": len(images), "folder": "bills/test"})


@app.route("/api/test-image/<path:name>")
def api_test_image(name: str):
    # Serve only test bill images from the supplied test folder.
    safe = Path(name).name
    target = TEST_DIR / safe
    if not safe.startswith("bill_") or not target.exists() or target.suffix.lower() not in ALLOWED_SUFFIXES:
        return jsonify({"error": "test image not found"}), 404
    return send_file(target)


@app.route("/api/sample-image/<path:name>")
def api_sample_image(name: str):
    # Serve only sample images (never test bills).
    safe = Path(name).name
    target = SAMPLE_DIR / safe
    if not safe.startswith("bill_") or not target.exists() or target.suffix.lower() not in ALLOWED_SUFFIXES:
        return jsonify({"error": "sample not found"}), 404
    return send_file(target)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    batch_id = request.form.get("batch_id") or None
    reset = request.form.get("reset", "0") == "1"
    sample_files: list[str] = []
    test_files: list[str] = []
    if request.is_json:
        payload = request.get_json(silent=True) or {}
        batch_id = payload.get("batch_id") or batch_id
        reset = bool(payload.get("reset")) or reset
        sample_files = [str(s) for s in (payload.get("sample_files") or [])]
        test_files = [str(s) for s in (payload.get("test_files") or [])]
    else:
        for field, bucket in (("sample_files", sample_files), ("test_files", test_files)):
            raw = request.form.get(field)
            if raw:
                try:
                    bucket.extend(str(s) for s in json.loads(raw))
                except Exception:
                    pass

    results: list[dict] = []
    reset_pending = reset

    for folder, names in ((TEST_DIR, test_files), (SAMPLE_DIR, sample_files)):
        for name in names:
            safe = Path(name).name
            target = folder / safe
            if not safe.startswith("bill_") or not target.exists():
                continue
            try:
                result = _analyze_file(target, safe, batch_id, reset_pending)
                reset_pending = False
                batch_id = result.get("batch_id") or batch_id
                results.append(result)
            except OCRError as exc:
                results.append({"file": safe, "error": str(exc)})

    uploads = request.files.getlist("files") if not request.is_json else []
    if not uploads and not sample_files and not test_files:
        uploads = request.files.getlist("files")
    for i, storage in enumerate(uploads):
        original = Path(storage.filename or f"upload_{i + 1}.jpg").name
        suffix = Path(original).suffix.lower() or ".jpg"
        if suffix not in ALLOWED_SUFFIXES:
            results.append({"file": original, "error": "unsupported file type (use JPG, PNG, WEBP, BMP or TIFF)"})
            continue
        data = storage.read()
        if not data:
            results.append({"file": original, "error": "empty file"})
            continue
        if len(data) > MAX_UPLOAD_BYTES:
            results.append({"file": original, "error": "file is larger than 15 MB"})
            continue
        tmp_dir = Path(tempfile.mkdtemp(prefix="zenruva_upload_"))
        tmp_path = tmp_dir / f"upload_{uuid.uuid4().hex[:8]}{suffix}"
        tmp_path.write_bytes(data)
        try:
            result = _analyze_file(tmp_path, original, batch_id, reset_pending)
            reset_pending = False
            batch_id = result.get("batch_id") or batch_id
            results.append(result)
        except OCRError as exc:
            results.append({"file": original, "error": str(exc)})
        except Exception as exc:  # keep the batch alive if one bill fails
            results.append({"file": original, "error": f"could not analyze bill: {exc}"})
        finally:
            try:
                tmp_path.unlink(missing_ok=True)
                tmp_dir.rmdir()
            except Exception:
                pass

    if not results:
        return jsonify({"error": "no bill images were provided"}), 400
    return jsonify({"results": results, "batch_id": batch_id})


@app.route("/api/export/csv", methods=["POST"])
def api_export_csv():
    payload = request.get_json(silent=True) or {}
    records = [r.get("prediction") for r in (payload.get("results") or []) if r.get("prediction")]
    import csv

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=PREDICTION_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for record in records:
        row = dict(record)
        row["reasons"] = "; ".join(record.get("reasons") or [])
        writer.writerow(row)
    data = io.BytesIO(buf.getvalue().encode("utf-8-sig"))
    return send_file(
        data,
        mimetype="text/csv",
        as_attachment=True,
        download_name="zenruva_claim_predictions.csv",
    )


@app.route("/api/export/zip", methods=["POST"])
def api_export_zip():
    """Bundle predictions.json + predictions.csv into a zip for submission."""
    payload = request.get_json(silent=True) or {}
    records = [r.get("prediction") for r in (payload.get("results") or []) if r.get("prediction")]
    import csv

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=PREDICTION_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for record in records:
        row = dict(record)
        row["reasons"] = "; ".join(record.get("reasons") or [])
        writer.writerow(row)
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.json", json.dumps(records, indent=2, ensure_ascii=False) + "\n")
        zf.writestr("predictions.csv", buf.getvalue())
    mem.seek(0)
    return send_file(
        mem,
        mimetype="application/zip",
        as_attachment=True,
        download_name="zenruva_predictions.zip",
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
