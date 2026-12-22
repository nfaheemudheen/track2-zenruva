"""OCR client: on-device RapidOCR with optional sample OCR cache.

* ``local`` mode runs RapidOCR (PP-OCR ONNX models) on-device, returning word
  and bounding-box tokens for the layout-aware extractor.
* ``cache`` is used for fast, reproducible sample validation from cached OCR
  results.
* ``auto`` serves a cached OCR result for the supplied sample bills when
  present, and runs local OCR for any new image.
"""
from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path

from .layout import OCRToken


class OCRError(RuntimeError):
    """Raised when OCR cannot be completed."""


@dataclass
class OCRResult:
    text: str
    confidence: float = 1.0
    source: str = "cache"
    warnings: list[str] = field(default_factory=list)
    tokens: list[OCRToken] = field(default_factory=list)
    width: float = 0.0
    height: float = 0.0

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
            "source": self.source,
            "warnings": list(self.warnings),
            "tokens": [t.to_dict() for t in self.tokens],
            "width": round(float(self.width), 1),
            "height": round(float(self.height), 1),
        }


class OCRClient:
    def __init__(
        self,
        cache_dir: str | Path | None = "ocr_cache",
        mode: str = "auto",
    ) -> None:
        if mode not in {"auto", "cache", "local"}:
            raise ValueError("mode must be auto, cache or local")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.mode = mode
        self.last_source: str | None = None

    # ------------------------------------------------------------------ cache
    def _cache_base(self, image_path: Path) -> Path | None:
        if self.cache_dir is None:
            return None
        dataset = image_path.parent.name
        return self.cache_dir / dataset / image_path.stem

    def cache_path(self, image_path: Path) -> Path | None:
        if self.cache_dir is None:
            return None
        base = self._cache_base(image_path)
        assert base is not None
        for suffix in (".json", ".txt"):
            candidate = base.with_suffix(suffix)
            if candidate.exists():
                return candidate
        if self.cache_dir.exists():
            for pattern in (f"*/{image_path.stem}.json", f"*/{image_path.stem}.txt"):
                matches = sorted(self.cache_dir.glob(pattern))
                if matches:
                    return matches[0]
        return base.with_suffix(".json")

    def read_cache(self, image_path: Path) -> OCRResult | None:
        path = self.cache_path(image_path)
        if path is None or not path.exists():
            return None
        if path.suffix == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return None
            tokens = [OCRToken.from_dict(t) for t in data.get("tokens", []) if isinstance(t, dict)]
            return OCRResult(
                text=str(data.get("text", "")),
                confidence=float(data.get("confidence", 1.0)),
                source=str(data.get("source", "cache")),
                warnings=list(data.get("warnings") or []),
                tokens=tokens,
                width=float(data.get("width", 0.0) or 0.0),
                height=float(data.get("height", 0.0) or 0.0),
            )
        text = path.read_text(encoding="utf-8")
        confidence = 1.0
        meta_path = path.with_suffix(".meta.json")
        if meta_path.exists():
            try:
                confidence = float(json.loads(meta_path.read_text(encoding="utf-8")).get("confidence", 1.0))
            except Exception:
                pass
        return OCRResult(text=text, confidence=confidence, source="cache")

    def write_cache(self, image_path: Path, result: OCRResult) -> None:
        base = self._cache_base(image_path)
        if base is None:
            return
        path = base.with_suffix(".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ engine
    def has_local_ocr(self) -> bool:
        return importlib.util.find_spec("rapidocr_onnxruntime") is not None

    def engine_status(self) -> dict:
        if self.has_local_ocr():
            engine = "local_rapidocr"
            label = "On-device RapidOCR"
        else:
            engine = "cache_only"
            label = "Sample OCR cache only"
        return {"engine": engine, "label": label}

    def call_local(self, image_path: Path) -> OCRResult:
        try:
            from .local_ocr import run_local_ocr
        except Exception as exc:
            raise OCRError("local OCR engine is not installed") from exc
        try:
            text, confidence, tokens, width, height = run_local_ocr(image_path)
        except Exception as exc:
            raise OCRError(str(exc)) from exc
        return OCRResult(
            text=text,
            confidence=confidence,
            source="local_rapidocr",
            tokens=tokens,
            width=width,
            height=height,
        )

    # ------------------------------------------------------------------ public
    def extract_text(self, image_path: str | Path, write_cache: bool = False) -> OCRResult:
        image_path = Path(image_path)
        if self.mode == "cache":
            cached = self.read_cache(image_path)
            if cached is None:
                raise OCRError(f"no OCR cache entry for {image_path.name}")
            self.last_source = cached.source
            return cached

        if self.mode == "local":
            result = self.call_local(image_path)
            if write_cache:
                self.write_cache(image_path, result)
            self.last_source = result.source
            return result

        # auto: prefer a bundled raw OCR cache for the supplied sample bills,
        # otherwise run local OCR.
        cached = self.read_cache(image_path)
        if cached is not None:
            self.last_source = cached.source
            return cached

        if not self.has_local_ocr():
            raise OCRError(f"{image_path.name}: local OCR engine unavailable")
        result = self.call_local(image_path)
        if write_cache:
            self.write_cache(image_path, result)
        self.last_source = result.source
        return result
