"""Spatial OCR primitives shared by the local OCR engine and extractor.

RapidOCR returns word/phrase boxes. Keeping those boxes lets the extractor read
multi-column receipts
correctly: amounts line up in a right-hand column, descriptions in a left-hand
column, and header labels sit beside their values even when OCR reading order
interleaves two columns.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import median


@dataclass
class OCRToken:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    confidence: float = 1.0

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "x0": round(float(self.x0), 1),
            "y0": round(float(self.y0), 1),
            "x1": round(float(self.x1), 1),
            "y1": round(float(self.y1), 1),
            "confidence": round(float(self.confidence), 4),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "OCRToken":
        return cls(
            text=str(data.get("text", "")).strip(),
            x0=float(data.get("x0", 0.0)),
            y0=float(data.get("y0", 0.0)),
            x1=float(data.get("x1", 0.0)),
            y1=float(data.get("y1", 0.0)),
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass
class TextLine:
    tokens: list[OCRToken]
    y0: float
    y1: float

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def text(self) -> str:
        return " ".join(t.text for t in sorted(self.tokens, key=lambda t: (t.x0, t.y0)) if t.text).strip()


@dataclass
class OCRDocument:
    tokens: list[OCRToken] = field(default_factory=list)
    width: float = 1000.0
    height: float = 1400.0
    lines: list[TextLine] = field(default_factory=list)
    text: str = ""

    @classmethod
    def from_tokens(
        cls,
        tokens: list[OCRToken],
        width: float | None = None,
        height: float | None = None,
        text: str | None = None,
    ) -> "OCRDocument":
        clean = [t for t in tokens if t.text and t.text.strip()]
        clean = [OCRToken(t.text.strip(), t.x0, t.y0, t.x1, t.y1, t.confidence) for t in clean]
        if width is None:
            width = max((t.x1 for t in clean), default=1000.0)
        if height is None:
            height = max((t.y1 for t in clean), default=1400.0)
        doc = cls(tokens=clean, width=float(width), height=float(height))
        doc.lines = _group_lines(clean)
        doc.text = text if text is not None else "\n".join(line.text for line in doc.lines)
        return doc

    @classmethod
    def from_text(cls, text: str) -> "OCRDocument":
        raw_lines = [line.strip() for line in (text or "").splitlines()]
        tokens: list[OCRToken] = []
        lines: list[TextLine] = []
        for i, line in enumerate(raw_lines):
            if not line:
                continue
            y0 = i * 24.0
            tok = OCRToken(line, 0.0, y0, max(100.0, len(line) * 9.0), y0 + 18.0, 1.0)
            tokens.append(tok)
            lines.append(TextLine([tok], y0, y0 + 18.0))
        height = max((line.y1 for line in lines), default=1400.0) + 24.0
        return cls(tokens=tokens, width=1200.0, height=height, lines=lines, text="\n".join(raw_lines))

    @property
    def median_height(self) -> float:
        heights = [t.height for t in self.tokens]
        return float(median(heights)) if heights else 24.0

    @property
    def compact_text(self) -> str:
        return re.sub(r"[^a-z0-9]+", "", self.text.lower())

    def tokens_in_y(self, y0: float, y1: float) -> list[OCRToken]:
        return [t for t in self.tokens if y0 <= t.yc <= y1]


def _group_lines(tokens: list[OCRToken], tolerance_ratio: float = 0.55) -> list[TextLine]:
    if not tokens:
        return []
    med_h = float(median([t.height for t in tokens]))
    tol = max(8.0, tolerance_ratio * med_h)
    ordered = sorted(tokens, key=lambda t: (t.yc, t.x0))
    groups: list[list[OCRToken]] = []
    centers: list[float] = []
    for tok in ordered:
        best_idx = None
        best_dist = None
        for idx, center in enumerate(centers):
            dist = abs(tok.yc - center)
            if dist <= tol and (best_dist is None or dist < best_dist):
                best_idx, best_dist = idx, dist
        if best_idx is None:
            groups.append([tok])
            centers.append(tok.yc)
        else:
            groups[best_idx].append(tok)
            centers[best_idx] = sum(t.yc for t in groups[best_idx]) / len(groups[best_idx])
    lines = [
        TextLine(sorted(g, key=lambda t: t.x0), min(t.y0 for t in g), max(t.y1 for t in g))
        for g in groups
    ]
    lines.sort(key=lambda line: (line.y0, line.tokens[0].x0 if line.tokens else 0.0))
    return lines
