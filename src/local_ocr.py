"""Offline OCR engine using OxOCR / PP-OCR ONNX models."""

from __future__ import annotations

from pathlib import Path

from .layout import OCRDocument, OCRToken




def _get_model_dir() -> Path:
    """Resolve the local PP-OCRv6 model directory."""
    import os

    configured = os.getenv("OXOCR_MODEL_DIR")
    if configured:
        return Path(configured).expanduser().resolve()

    return Path(__file__).resolve().parent.parent / "models"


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
            img = img.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.LANCZOS
            )
        elif max_dim > 2400:
            scale = 2400.0 / max_dim
            img = img.resize(
                (max(1, int(w * scale)), max(1, int(h * scale))),
                Image.Resampling.LANCZOS
            )

        return img.copy(), img.size


def run_local_ocr(
    image_path: str | Path
) -> tuple[str, float, list[OCRToken], float, float]:

    path = Path(image_path)

    try:
        import oxocr
        image, (width, height) = _load_image(path)
    except Exception as exc:
        raise RuntimeError(
            f"could not read image {path.name}: {exc}"
        ) from exc

    try:
        result = oxocr.ocr(
            image,
            model="ppocrv6_small",
            model_dir=_get_model_dir(),
        )
    except Exception as exc:
        raise RuntimeError(
            f"local OCR failed on {path.name}: {exc}"
        ) from exc

    tokens: list[OCRToken] = []
    scores: list[float] = []

    for item in result.items:
        try:
            text = str(item.text).strip()
            score = float(item.score)
            points = item.box.points

            if not text:
                continue

            xs = [float(pt[0]) for pt in points]
            ys = [float(pt[1]) for pt in points]

            tokens.append(
                OCRToken(
                    text=text,
                    x0=min(xs),
                    y0=min(ys),
                    x1=max(xs),
                    y1=max(ys),
                    confidence=score
                )
            )

            scores.append(score)

        except Exception:
            continue

    confidence = (
        round(sum(scores) / len(scores), 4)
        if scores else 0.0
    )

    doc = OCRDocument.from_tokens(
        tokens,
        width=width,
        height=height
    )

    return (
        doc.text,
        confidence,
        tokens,
        float(width),
        float(height)
    )

def run_table_crop_ocr(
    image_path: str | Path,
    top: float,
    bottom: float,
) -> list[OCRDocument]:
    """Run enhanced OCR on a cropped bill table at several small angles."""
    import oxocr
    from PIL import Image, ImageEnhance

    path = Path(image_path)
    image, (width, height) = _load_image(path)

    top = max(0, int(top))
    bottom = min(height, int(bottom))

    if bottom <= top:
        return []

    crop = image.crop((0, top, width, bottom))
    documents: list[OCRDocument] = []

    for angle in (0, 3, -3, 5.5, -5.5):
        try:
            rotated = crop.rotate(
                angle,
                expand=True,
                resample=Image.Resampling.BICUBIC,
            )

            rotated = rotated.resize(
                (rotated.width * 2, rotated.height * 2),
                Image.Resampling.LANCZOS,
            )
            rotated = ImageEnhance.Contrast(rotated).enhance(1.5)
            rotated = ImageEnhance.Sharpness(rotated).enhance(2.0)

            result = oxocr.ocr(
                rotated,
                model="ppocrv6_small",
            model_dir=_get_model_dir(),
            )

            tokens: list[OCRToken] = []

            for item in result.items:
                try:
                    text = str(item.text).strip()
                    if not text:
                        continue

                    points = item.box.points
                    xs = [float(point[0]) for point in points]
                    ys = [float(point[1]) for point in points]

                    tokens.append(
                        OCRToken(
                            text=text,
                            x0=min(xs),
                            y0=min(ys),
                            x1=max(xs),
                            y1=max(ys),
                            confidence=float(item.score),
                        )
                    )
                except Exception:
                    continue

            if tokens:
                documents.append(
                    OCRDocument.from_tokens(
                        tokens,
                        width=rotated.width,
                        height=rotated.height,
                    )
                )

        except Exception:
            continue

    return documents
