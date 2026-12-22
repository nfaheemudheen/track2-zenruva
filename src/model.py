"""Runtime loader for the sample-trained claims model artifact.

The "model" in this solution is a hybrid OCR + layout extraction + deterministic
policy configuration. ``python -m src.build_model`` calibrates it using ONLY the
25 labelled sample bills and writes ``model/claims_model.json``. Runtime code
loads that artifact; if it is absent, policy-derived defaults from ``config.py``
are used so the package remains importable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .config import (
    CONSULTATION_KEYWORDS,
    DIAGNOSTIC_KEYWORDS,
    EXCLUDED_KEYWORDS,
    PHARMACY_KEYWORDS,
    PROVIDER_ALIASES,
    Policy,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "model" / "claims_model.json"


@dataclass
class ClaimsModel:
    providers: dict[str, tuple[str, str]] = field(default_factory=lambda: dict(PROVIDER_ALIASES))
    consultation_keywords: tuple[str, ...] = CONSULTATION_KEYWORDS
    diagnostic_keywords: tuple[str, ...] = DIAGNOSTIC_KEYWORDS
    excluded_keywords: tuple[str, ...] = EXCLUDED_KEYWORDS
    pharmacy_keywords: tuple[str, ...] = PHARMACY_KEYWORDS
    name_words: set[str] = field(default_factory=set)
    policy: Policy = field(default_factory=Policy)
    meta: dict = field(default_factory=dict)

    def provider_for_key(self, key: str) -> tuple[str, str] | None:
        return self.providers.get(key)


_CACHED: ClaimsModel | None = None
_CACHED_PATH: Path | None = None


def reset_model_cache() -> None:
    global _CACHED, _CACHED_PATH
    _CACHED = None
    _CACHED_PATH = None


def _policy_from_dict(data: dict) -> Policy:
    def _date(value: str | None, fallback: date) -> date:
        try:
            return date.fromisoformat(value) if value else fallback
        except ValueError:
            return fallback

    base = Policy()
    return Policy(
        period_start=_date(data.get("period_start"), base.period_start),
        period_end=_date(data.get("period_end"), base.period_end),
        consultation_cap=float(data.get("consultation_cap", base.consultation_cap)),
        total_tolerance=float(data.get("total_tolerance", base.total_tolerance)),
        confidence_review_threshold=float(
            data.get("confidence_review_threshold", base.confidence_review_threshold)
        ),
    )


def load_model(path: str | Path | None = None) -> ClaimsModel:
    global _CACHED, _CACHED_PATH
    target = Path(path) if path else DEFAULT_MODEL_PATH
    if _CACHED is not None and _CACHED_PATH == target:
        return _CACHED

    model = ClaimsModel()
    if target.exists():
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        providers: dict[str, tuple[str, str]] = {}
        for key, value in (data.get("providers") or {}).items():
            if isinstance(value, dict):
                canonical = value.get("canonical") or value.get("name")
                bill_type = value.get("type") or value.get("bill_type")
            elif isinstance(value, (list, tuple)) and len(value) >= 2:
                canonical, bill_type = value[0], value[1]
            else:
                continue
            if canonical and bill_type:
                providers[str(key).lower()] = (str(canonical), str(bill_type))
        if providers:
            model.providers = providers
        lex = data.get("lexicons") or {}
        if lex.get("consultation"):
            model.consultation_keywords = tuple(str(x) for x in lex["consultation"])
        if lex.get("diagnostics"):
            model.diagnostic_keywords = tuple(str(x) for x in lex["diagnostics"])
        if lex.get("excluded"):
            model.excluded_keywords = tuple(str(x) for x in lex["excluded"])
        if lex.get("pharmacy"):
            model.pharmacy_keywords = tuple(str(x) for x in lex["pharmacy"])
        if data.get("policy"):
            model.policy = _policy_from_dict(data["policy"])
        model.name_words = {str(w).lower() for w in (data.get("name_words") or []) if str(w).strip()}
        model.meta = data.get("meta") or {
            "trained_on": data.get("trained_on"),
            "validation": data.get("validation"),
            "version": data.get("version"),
        }
    _CACHED = model
    _CACHED_PATH = target
    return model


def get_model() -> ClaimsModel:
    return load_model()
