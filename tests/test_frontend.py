import io
import json
from pathlib import Path

import pytest

import app as webapp

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "zenruva-challenge-track2-kit" / "zenruva-challenge-track2-kit"
SAMPLE_DIR = KIT / "bills" / "sample"


@pytest.fixture()
def client():
    webapp.app.config["TESTING"] = True
    with webapp.app.test_client() as test_client:
        yield test_client


def test_index_page_renders_upload_ui(client):
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "zenruva" in html.lower()
    assert 'id="dropzone"' in html
    assert "bills/test" in html
    assert 'id="library"' in html
    assert "Analyze bills" in html
    assert 'id="splash"' in html
    assert "/brand-logo.png" in html
    # Branding is just "zenruva"; the engine pill / tagline / claims suffix are gone.
    assert "Zenruva Claims" not in html
    assert "Smart OPD bill adjudication" not in html
    assert "enginePill" not in html
    # The picker lists test bills only; sample quick-picks are gone.
    assert "data-sample" not in html


def test_brand_logo_served_from_templates(client):
    res = client.get("/brand-logo.png")
    assert res.status_code == 200
    assert res.mimetype == "image/png"
    assert res.data == (ROOT / "templates" / "zenruva_logo.png").read_bytes()


def test_test_images_endpoint_lists_only_test_folder(client):
    res = client.get("/api/test-images")
    assert res.status_code == 200
    data = res.get_json()
    names = [img["name"] for img in data["images"]]
    expected = sorted(p.name for p in webapp.TEST_DIR.glob("*.jpg"))
    assert names == expected
    assert data["count"] == len(expected) == 31
    assert all(name.startswith("bill_") for name in names)
    assert all(img["url"] == f"/api/test-image/{img['name']}" for img in data["images"])


def test_test_image_route_serves_test_bill_and_blocks_traversal(client):
    first = sorted(p.name for p in webapp.TEST_DIR.glob("*.jpg"))[0]
    ok = client.get(f"/api/test-image/{first}")
    assert ok.status_code == 200
    assert ok.mimetype == "image/jpeg"
    live = client.get(f"/api/test-image/{first}").data
    assert live == (webapp.TEST_DIR / first).read_bytes()
    assert client.get("/api/test-image/..%2Fsample%2Fbill_001.jpg").status_code == 404
    assert client.get("/api/test-image/not_a_bill.jpg").status_code == 404


def test_analyze_test_files_reads_from_test_folder(client, monkeypatch):
    first = sorted(p.name for p in webapp.TEST_DIR.glob("*.jpg"))[0]
    seen_paths = []

    def fake_analyze_file(image_path, display_name, batch_id, reset):
        seen_paths.append(image_path)
        return {
            "file": display_name,
            "batch_id": "batch-1",
            "prediction": {"file": display_name, "decision": "approve", "eligible_amount": 100, "reasons": []},
        }

    monkeypatch.setattr(webapp, "_analyze_file", fake_analyze_file)
    res = client.post(
        "/api/analyze",
        data={"reset": "1", "test_files": json.dumps([first])},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    results = res.get_json()["results"]
    assert len(results) == 1
    assert results[0]["file"] == first
    assert seen_paths == [webapp.TEST_DIR / first]


def test_status_reports_model_and_engine(client):
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.get_json()
    assert data["engine"] in {"local_rapidocr", "cache_only"}
    assert data["model"]["trained_on"].startswith("25 labelled sample bills")
    assert data["policy"]["consultation_cap"] == 1000.0
    assert len(data["samples"]) == 25
    assert all(name.startswith("bill_") for name in data["samples"])


def test_analyze_sample_files_returns_full_audit(client):
    res = client.post(
        "/api/analyze",
        data={"reset": "1", "sample_files": json.dumps(["bill_006.jpg", "bill_001.jpg"])},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert len(data["results"]) == 2
    first, second = data["results"]
    assert first["prediction"]["decision"] == "approve"
    assert first["prediction"]["eligible_amount"] == 210
    assert first["prediction"]["reasons"] == []
    assert first["bill"]["line_items"][0]["category"] == "diagnostics"
    assert second["prediction"]["decision"] == "partial"
    assert second["prediction"]["eligible_amount"] == 230
    assert second["prediction"]["reasons"] == ["medicines need a prescription"]
    assert second["decision"]["checks"]["consultation_allowed"] == 230
    assert second["ocr"]["text"]


def test_duplicate_bill_in_same_batch_is_rejected(client):
    res = client.post(
        "/api/analyze",
        data={"reset": "1", "sample_files": json.dumps(["bill_006.jpg", "bill_006.jpg"])},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    results = res.get_json()["results"]
    assert results[0]["prediction"]["decision"] == "approve"
    assert results[1]["prediction"]["decision"] == "reject"
    assert results[1]["prediction"]["eligible_amount"] == 0
    assert results[1]["prediction"]["reasons"] == ["duplicate bill submission"]


def test_upload_image_runs_ocr_and_returns_prediction(client):
    image = (SAMPLE_DIR / "bill_013.jpg").read_bytes()
    res = client.post(
        "/api/analyze",
        data={"reset": "1", "files": (io.BytesIO(image), "my_chemist_bill.jpg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    result = res.get_json()["results"][0]
    assert "error" not in result
    assert result["file"] == "my_chemist_bill.jpg"
    assert result["prediction"]["provider_name"] == "Green Cross Chemists"
    assert result["prediction"]["decision"] == "partial"
    assert result["prediction"]["eligible_amount"] == 44
    assert result["prediction"]["reasons"] == ["supplements and cosmetics are not covered"]


def test_upload_rejects_unsupported_file_type(client):
    res = client.post(
        "/api/analyze",
        data={"reset": "1", "files": (io.BytesIO(b"not an image"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    result = res.get_json()["results"][0]
    assert "error" in result
    assert "unsupported" in result["error"]


def test_export_csv_matches_scorer_columns(client):
    res = client.post(
        "/api/analyze",
        data={"reset": "1", "sample_files": json.dumps(["bill_001.jpg"])},
        content_type="multipart/form-data",
    )
    results = res.get_json()["results"]
    export = client.post("/api/export/csv", json={"results": results})
    assert export.status_code == 200
    text = export.get_data().decode("utf-8-sig")
    lines = [line for line in text.splitlines() if line.strip()]
    assert lines[0] == "file,bill_date,bill_number,patient_name,provider_name,printed_total,eligible_amount,decision,reasons"
    assert lines[1].startswith("bill_001.jpg,2027-03-10,OP-36433,Kavya Iyer,Sri Sai Clinic,454,230,partial,")


def test_export_zip_contains_json_and_csv(client):
    import zipfile

    res = client.post(
        "/api/analyze",
        data={"reset": "1", "sample_files": json.dumps(["bill_006.jpg"])},
        content_type="multipart/form-data",
    )
    results = res.get_json()["results"]
    export = client.post("/api/export/zip", json={"results": results})
    assert export.status_code == 200
    with zipfile.ZipFile(io.BytesIO(export.get_data())) as zf:
        assert sorted(zf.namelist()) == ["predictions.csv", "predictions.json"]
        records = json.loads(zf.read("predictions.json"))
        assert records[0]["decision"] == "approve"


def test_sample_image_route_only_serves_sample_bills(client):
    ok = client.get("/api/sample-image/bill_001.jpg")
    assert ok.status_code == 200
    blocked = client.get("/api/sample-image/..%2Ftest%2Fbill_101.jpg")
    assert blocked.status_code == 404
