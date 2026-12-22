from pathlib import Path

import pytest

from src.layout import OCRToken
from src.ocr_engine import OCRError, OCRClient, OCRResult


def make_image(path: Path):
    from PIL import Image

    img = Image.new("RGB", (300, 200), "white")
    img.save(path, format="JPEG")
    return path


def make_bill_image(tmp_path: Path, dataset: str, name: str) -> Path:
    folder = tmp_path / dataset
    folder.mkdir(parents=True, exist_ok=True)
    return make_image(folder / name)


def test_cache_roundtrip_with_tokens(tmp_path):
    cache = tmp_path / "cache"
    img = make_bill_image(tmp_path, "sample", "bill_001.jpg")
    client = OCRClient(cache_dir=cache, mode="cache")
    assert client.read_cache(img) is None
    tokens = [OCRToken("TOTAL", 10, 20, 60, 34, 0.9), OCRToken("454/-", 500, 20, 560, 34, 0.95)]
    client.write_cache(img, OCRResult(text="TOTAL 454/-", confidence=0.9, source="local_rapidocr", tokens=tokens, width=800, height=1000))
    got = client.read_cache(img)
    assert got is not None
    assert got.text == "TOTAL 454/-"
    assert got.confidence == 0.9
    assert len(got.tokens) == 2
    assert got.tokens[1].text == "454/-"
    assert got.width == 800
    assert client.extract_text(img).text == "TOTAL 454/-"


def test_cache_mode_missing_raises(tmp_path):
    img = make_bill_image(tmp_path, "sample", "bill_999.jpg")
    client = OCRClient(cache_dir=tmp_path / "empty", mode="cache")
    with pytest.raises(OCRError):
        client.extract_text(img)


def test_auto_uses_cache_when_present(tmp_path):
    img = make_bill_image(tmp_path, "sample", "bill_001.jpg")
    client = OCRClient(cache_dir=tmp_path / "cache", mode="auto")
    client.write_cache(img, OCRResult(text="cached text", confidence=1.0, source="cache"))
    result = client.extract_text(img)
    assert result.source == "cache"
    assert result.text == "cached text"


def test_auto_uses_local_ocr_for_new_images(tmp_path, monkeypatch):
    # A new upload (no cache entry) must be read by on-device OCR.
    img = make_bill_image(tmp_path, "uploads", "new_bill.jpg")
    client = OCRClient(cache_dir=tmp_path / "cache", mode="auto")
    tokens = [OCRToken("Sri Sai Clinic", 10, 10, 200, 30, 0.9)]
    monkeypatch.setattr(
        client, "call_local",
        lambda path: OCRResult(text="Sri Sai Clinic", confidence=0.91, source="local_rapidocr", tokens=tokens, width=800, height=1000),
    )
    result = client.extract_text(img)
    assert result.source == "local_rapidocr"
    assert result.tokens[0].text == "Sri Sai Clinic"


def test_unknown_ocr_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        OCRClient(cache_dir=tmp_path / "cache", mode="remote")
