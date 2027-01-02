"""Deterministic, zero-LLM query-intent classifier and RRF lane weight profiles.

Routes queries into one of three bounded RRF lane weight profiles before
fusion in ``recall_pool._apply_suppression_rrf_and_freshness``:

- ``identifier_exact``: structural code identifiers, paths, CLI flags,
  uppercase environment variables, or quoted verbatim literals. Elevates
  keyword and QA keyword lanes above the topic lane.
- ``temporal``: queries whose ``classify_temporal_intent`` mode is
  ``latest``, ``historical``, or ``time_range`` (when not
  ``identifier_exact``). Balances QA and vector lanes against stale topics.
- ``general``: open-ended conceptual or natural-language queries. Preserves
  the baseline RRF lane weights ``(0.5, 1.0, 1.0, 1.0, 2.0)``.

Pure Python stdlib + structural helpers from ``v3core.tokenizer`` and
``v3core.claim_recall.classify_temporal_intent``. Contains zero
dataset-specific literals, zero third-party dependencies, and zero LLM calls.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .claim_recall import TemporalIntent, classify_temporal_intent
from .tokenizer import (
    _CJK_SPLIT_RE,
    _CLI_FLAG_RE,
    _HAS_ALNUM_RE,
    _NON_CJK_CHUNK_SPLIT_RE,
    _split_camel,
    _strip_wrapping_quotes_and_punct,
    has_cjk,
)

INTENT_IDENTIFIER_EXACT = "identifier_exact"
INTENT_TEMPORAL = "temporal"
INTENT_GENERAL = "general"

VALID_INTENT_PROFILES: tuple[str, ...] = (
    INTENT_IDENTIFIER_EXACT,
    INTENT_TEMPORAL,
    INTENT_GENERAL,
)

TEMPORAL_TRIGGER_MODES: frozenset[str] = frozenset({
    "latest",
    "historical",
    "time_range",
})

# Strict numeric bounds for RRF lane weights (applied to defaults & config overrides).
MIN_RRF_LANE_WEIGHT: float = 0.05
MAX_RRF_LANE_WEIGHT: float = 4.0

_WEIGHT_KEYS: tuple[str, ...] = ("kw", "qa_kw", "qa_vec", "vec", "topic")

# Structural identifier regexes (strictly syntactic, zero domain/dataset literals).
_BACKTICK_SPAN_RE = re.compile(r"`([^`\r\n]*\S[^`\r\n]*)`")
_DOUBLE_QUOTED_RE = re.compile(r'"([^"\r\n]{2,})"')
_SINGLE_QUOTED_RE = re.compile(
    r"(?:^|[\s(\[:,=])'([^'\r\n]{2,})'(?:$|[\s)\]\.,;:!?])"
)
_SNAKE_OR_ENV_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9]*_[A-Za-z0-9_]+$")
_ENV_DOLLAR_RE = re.compile(r"^\$[A-Z][A-Z0-9_]+$")
_DOTTED_IDENT_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)+$"
)
_ASCII_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*$")
_DOUBLE_COLON_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)+$")
_KV_ASSIGN_RE = re.compile(r"^[A-Za-z_-][A-Za-z0-9_.-]*=[A-Za-z0-9_./:-]+$")
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://\S+$")


@dataclass(frozen=True)
class RrfWeightProfile:
    """Bounded 5-tuple of RRF lane weights ``(kw, qa_kw, qa_vec, vec, topic)``."""

    kw: float
    qa_kw: float
    qa_vec: float
    vec: float
    topic: float

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (self.kw, self.qa_kw, self.qa_vec, self.vec, self.topic)

    def as_dict(self) -> dict[str, float]:
        return {
            "kw": self.kw,
            "qa_kw": self.qa_kw,
            "qa_vec": self.qa_vec,
            "vec": self.vec,
            "topic": self.topic,
        }


DEFAULT_RRF_WEIGHT_PROFILES: dict[str, RrfWeightProfile] = {
    INTENT_GENERAL: RrfWeightProfile(
        kw=0.5,
        qa_kw=1.0,
        qa_vec=1.0,
        vec=1.0,
        topic=2.0,
    ),
    INTENT_IDENTIFIER_EXACT: RrfWeightProfile(
        kw=1.8,
        qa_kw=2.0,
        qa_vec=1.0,
        vec=1.0,
        topic=1.0,
    ),
    INTENT_TEMPORAL: RrfWeightProfile(
        kw=0.6,
        qa_kw=1.4,
        qa_vec=1.4,
        vec=1.2,
        topic=1.2,
    ),
}


@dataclass(frozen=True)
class QueryIntentClassification:
    """Deterministic classification result for a single recall query."""

    profile: str
    temporal_intent: TemporalIntent
    matched_signals: tuple[str, ...] = ()


def _is_slashed_path(token: str) -> bool:
    """Detect file or URL paths while avoiding natural-language slashes (e.g. ``and/or``, ``CN/EN``)."""
    if not token or ("/" not in token and "\\" not in token):
        return False
    if _URL_SCHEME_RE.match(token):
        return True
    if "\\" in token:
        parts = [p for p in token.split("\\") if p]
        return len(parts) >= 2 and all(_HAS_ALNUM_RE.search(p) for p in parts)
    # Forward-slash paths
    if token.startswith(("/", "./", "../", "~/")):
        stripped = token.lstrip("./~")
        return bool(stripped and _HAS_ALNUM_RE.search(stripped))
    parts = [p for p in token.split("/") if p]
    if len(parts) < 2:
        return False
    if not all(_HAS_ALNUM_RE.search(p) for p in parts):
        return False
    # 3+ path segments (e.g. src/v3core/recall_pool.py) -> unambiguously a path.
    if len(parts) >= 3:
        return True
    # 2 segments: require technical path cue (dot extension, underscore, hyphen, or digit)
    # so prose pairs like "and/or", "yes/no", "CN/EN", "read/write" stay general.
    return any(
        ("." in p or "_" in p or "-" in p or any(ch.isdigit() for ch in p))
        for p in parts
    )


def _is_cli_flag(token: str) -> bool:
    """Detect CLI flags like ``--max-chars``, ``--split=dev``, or short ``-v``."""
    if not token or not _CLI_FLAG_RE.match(token):
        return False
    if token.startswith("--"):
        return True
    # Single-dash flag: allow single-letter flag (e.g. -v, -k) or -x=val
    return (len(token) == 2 and token[1].isalpha()) or (
        len(token) >= 4 and token[1].isalpha() and token[2] == "="
    )


def has_exact_identifier_signal(query: str) -> tuple[str, ...]:
    """Return deterministic tuple of structural identifier signals found in ``query``.

    Strictly syntactic — uses only general structural patterns and never
    matches domain- or dataset-specific literal names.
    """
    q = str(query or "").strip()
    if not q:
        return ()

    signals: list[str] = []

    def _add(sig: str) -> None:
        if sig not in signals:
            signals.append(sig)

    # 1. Backticked code spans and quoted verbatim literals.
    if _BACKTICK_SPAN_RE.search(q):
        _add("backtick_literal")
    for m in _DOUBLE_QUOTED_RE.finditer(q):
        if m.group(1).strip():
            _add("quoted_literal")
            break
    else:
        for m in _SINGLE_QUOTED_RE.finditer(q):
            if m.group(1).strip():
                _add("quoted_literal")
                break

    # 2. Split CJK vs non-CJK runs so bilingual queries without spaces around
    #    identifiers (e.g. "请问recall_pool.py的作用") isolate tokens cleanly.
    for seg in _CJK_SPLIT_RE.split(q):
        if not seg or has_cjk(seg):
            continue
        for raw_piece in _NON_CJK_CHUNK_SPLIT_RE.split(seg):
            raw_stripped = raw_piece.strip()
            if not raw_stripped:
                continue
            # Check $ENV_VAR before punctuation stripping removes '$'.
            if _ENV_DOLLAR_RE.match(raw_stripped.rstrip(".,;:!?`'\"")):
                _add("env_var")
                continue

            piece = _strip_wrapping_quotes_and_punct(raw_stripped)
            if not piece or not _HAS_ALNUM_RE.search(piece):
                continue

            if _is_cli_flag(piece):
                _add("cli_flag")
                continue

            if _KV_ASSIGN_RE.match(piece):
                _add("kv_assignment")
                continue

            if _is_slashed_path(piece):
                _add("slashed_path")
                continue

            if _DOUBLE_COLON_RE.match(piece):
                _add("scoped_symbol")
                continue

            if _DOTTED_IDENT_RE.match(piece):
                _add("dotted_path")
                continue

            if _SNAKE_OR_ENV_RE.match(piece):
                if piece.isupper():
                    _add("env_var")
                else:
                    _add("snake_case")
                continue

            if _ASCII_WORD_RE.match(piece) and len(_split_camel(piece)) > 1:
                _add("camel_case")
                continue

    return tuple(signals)


def classify_query_intent(query: str) -> QueryIntentClassification:
    """Classify a query into ``identifier_exact``, ``temporal``, or ``general``.

    Always evaluates ``classify_temporal_intent(query)`` once (with safe
    fallback to ``TemporalIntent(mode="normal")``) so callers can reuse the
    single temporal classification in post-RRF decay without re-running it.
    """
    q = str(query or "").strip()
    try:
        temporal_intent = classify_temporal_intent(q)
    except Exception:
        temporal_intent = TemporalIntent()

    id_signals = has_exact_identifier_signal(q)
    if id_signals:
        return QueryIntentClassification(
            profile=INTENT_IDENTIFIER_EXACT,
            temporal_intent=temporal_intent,
            matched_signals=id_signals,
        )

    if temporal_intent.mode in TEMPORAL_TRIGGER_MODES:
        return QueryIntentClassification(
            profile=INTENT_TEMPORAL,
            temporal_intent=temporal_intent,
            matched_signals=(f"temporal:{temporal_intent.mode}",),
        )

    return QueryIntentClassification(
        profile=INTENT_GENERAL,
        temporal_intent=temporal_intent,
        matched_signals=(),
    )


def _validate_weight(raw: Any) -> float | None:
    """Validate a single lane weight is a finite non-bool float within strict bounds."""
    if isinstance(raw, bool):
        return None
    if not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    if not math.isfinite(val):
        return None
    if val < MIN_RRF_LANE_WEIGHT or val > MAX_RRF_LANE_WEIGHT:
        return None
    return round(val, 6)


def _extract_overrides_table(config: Any) -> Mapping[str, Any] | None:
    """Extract optional ``rrf_weight_profiles`` mapping from ``RecallRunState.config``."""
    if config is None:
        return None
    if isinstance(config, Mapping):
        recall_section = config.get("recall")
        if isinstance(recall_section, Mapping):
            table = recall_section.get("rrf_weight_profiles")
            if isinstance(table, Mapping):
                return table
        top_table = config.get("rrf_weight_profiles")
        if isinstance(top_table, Mapping):
            return top_table
        return None
    # Support typed config objects exposing ``.recall`` or ``.rrf_weight_profiles``.
    recall_attr = getattr(config, "recall", None)
    if recall_attr is not None:
        if isinstance(recall_attr, Mapping):
            table = recall_attr.get("rrf_weight_profiles")
            if isinstance(table, Mapping):
                return table
        else:
            table = getattr(recall_attr, "rrf_weight_profiles", None)
            if isinstance(table, Mapping):
                return table
    top_attr = getattr(config, "rrf_weight_profiles", None)
    if isinstance(top_attr, Mapping):
        return top_attr
    return None


def resolve_rrf_weight_profile(
    profile: str,
    config: Any = None,
) -> RrfWeightProfile:
    """Resolve effective bounded RRF weights for ``profile`` with optional config overrides.

    Any malformed, non-numeric, NaN/Inf, boolean, or out-of-bounds override
    safely falls back to the default profile without raising.
    """
    canonical = profile if profile in DEFAULT_RRF_WEIGHT_PROFILES else INTENT_GENERAL
    default_weights = DEFAULT_RRF_WEIGHT_PROFILES[canonical]

    overrides = _extract_overrides_table(config)
    if not overrides or canonical not in overrides:
        return default_weights

    spec = overrides.get(canonical)
    if isinstance(spec, Mapping):
        resolved: dict[str, float] = default_weights.as_dict()
        for key, raw_val in spec.items():
            if key not in _WEIGHT_KEYS:
                continue
            valid = _validate_weight(raw_val)
            if valid is None:
                return default_weights
            resolved[key] = valid
        return RrfWeightProfile(
            kw=resolved["kw"],
            qa_kw=resolved["qa_kw"],
            qa_vec=resolved["qa_vec"],
            vec=resolved["vec"],
            topic=resolved["topic"],
        )

    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes, bytearray)):
        if len(spec) != 5:
            return default_weights
        parsed: list[float] = []
        for raw_val in spec:
            valid = _validate_weight(raw_val)
            if valid is None:
                return default_weights
            parsed.append(valid)
        return RrfWeightProfile(
            kw=parsed[0],
            qa_kw=parsed[1],
            qa_vec=parsed[2],
            vec=parsed[3],
            topic=parsed[4],
        )

    return default_weights


__all__ = [
    "DEFAULT_RRF_WEIGHT_PROFILES",
    "INTENT_GENERAL",
    "INTENT_IDENTIFIER_EXACT",
    "INTENT_TEMPORAL",
    "MAX_RRF_LANE_WEIGHT",
    "MIN_RRF_LANE_WEIGHT",
    "QueryIntentClassification",
    "RrfWeightProfile",
    "TEMPORAL_TRIGGER_MODES",
    "VALID_INTENT_PROFILES",
    "classify_query_intent",
    "has_exact_identifier_signal",
    "resolve_rrf_weight_profile",
]
