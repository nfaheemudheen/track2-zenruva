"""Offline OCR engine (RapidOCR / PP-OCR ONNX models).

This local engine reads the uploaded image on-device and returns word/box
tokens for the layout-aware extractor.
"""
from __future__ import annotations

from pathlib import Path

from .layout import OCRDocument, OCRToken

_ENGINE = None


def _get_engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _ENGINE = RapidOCR()
    return _ENGINE


def _load_image(image_path: Path):
    from PIL import Image, ImageOps
    import numpy as np

    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        min_dim = min(w, h)
        max_dim = max(w, h)
        if min_dim < 650:
            scale = min(2.0, 950.0 / max(min_dim, 1))
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        elif max_dim > 2400:
            scale = 2400.0 / max_dim
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        return np.array(img), img.size


def run_local_ocr(image_path: str | Path) -> tuple[str, float, list[OCRToken], float, float]:
    """Run on-device OCR and return (text, confidence, tokens, width, height)."""
    path = Path(image_path)
    try:
        arr, (width, height) = _load_image(path)
    except Exception as exc:
        raise RuntimeError(f"could not read image {path.name}: {exc}") from exc

    try:
        engine = _get_engine()
        result, _ = engine(arr)
    except Exception as exc:
        raise RuntimeError(f"local OCR failed on {path.name}: {exc}") from exc

    tokens: list[OCRToken] = []
    scores: list[float] = []
    for item in result or []:
        try:
            box, text, score = item[0], str(item[1]).strip(), float(item[2])
        except Exception:
            continue
        if not text:
            continue
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        tokens.append(OCRToken(text=text, x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys), confidence=score))
        scores.append(score)
    confidence = round(sum(scores) / len(scores), 4) if scores else 0.0
    doc = OCRDocument.from_tokens(tokens, width=width, height=height)
    return doc.text, confidence, tokens, float(width), float(height)
