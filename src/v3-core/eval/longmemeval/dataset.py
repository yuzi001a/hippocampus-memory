"""LongMemEval dataset loader and SHA-256 verifier.

External-source-only for full LongMemEval / LongMemEval-V2 datasets:
  * Raw third-party dataset files are NEVER committed to git.
  * Every external file is verified against an expected 64-char SHA-256
    digest before parsing, failing closed with ``LongMemEvalSourceError``.
  * Normalizes all raw LongMemEval question types into the five canonical
    abilities:
      1. ``single_session_extraction``
      2. ``multi_session_reasoning``
      3. ``knowledge_updates``
      4. ``temporal_reasoning``
      5. ``abstention``

Standard library only — zero external dependencies, zero network calls.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
from typing import Any


ABILITIES: tuple[str, ...] = (
    "single_session_extraction",
    "multi_session_reasoning",
    "knowledge_updates",
    "temporal_reasoning",
    "abstention",
)

_RAW_TYPE_TO_ABILITY: dict[str, str] = {
    "single-session-user": "single_session_extraction",
    "single-session-assistant": "single_session_extraction",
    "single-session-preference": "single_session_extraction",
    "single_session_extraction": "single_session_extraction",
    "multi-session": "multi_session_reasoning",
    "multi_session_reasoning": "multi_session_reasoning",
    "knowledge-update": "knowledge_updates",
    "knowledge_updates": "knowledge_updates",
    "temporal-reasoning": "temporal_reasoning",
    "temporal_reasoning": "temporal_reasoning",
    "abstention": "abstention",
    "abs": "abstention",
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class LongMemEvalSourceError(ValueError):
    """Raised when a LongMemEval source file is missing, malformed, or fails SHA-256."""


@dataclasses.dataclass(frozen=True)
class LongMemEvalTurn:
    role: str
    content: str
    has_answer: bool = False


@dataclasses.dataclass(frozen=True)
class LongMemEvalSession:
    session_id: str
    date: str
    turns: tuple[LongMemEvalTurn, ...]


@dataclasses.dataclass(frozen=True)
class LongMemEvalQuestion:
    question_id: str
    question_type: str
    ability: str
    question: str
    answer: str
    question_date: str
    sessions: tuple[LongMemEvalSession, ...]
    answer_session_ids: tuple[str, ...]
    stale_session_ids: tuple[str, ...]
    is_abstention: bool
    source_hash: str


@dataclasses.dataclass(frozen=True)
class LongMemEvalDataset:
    source_path: str
    source_sha256: str
    source_bytes: int
    questions: tuple[LongMemEvalQuestion, ...]
    ability_counts: dict[str, int]
    session_count: int
    turn_count: int


def sha256_file(path: str) -> str:
    """Return the 64-char lower-hex SHA-256 digest of ``path``."""
    if not os.path.isfile(path):
        raise LongMemEvalSourceError(f"LongMemEval source file not found: {path!r}")
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(64 * 1024), b""):
                h.update(chunk)
    except OSError as exc:
        raise LongMemEvalSourceError(
            f"LongMemEval source file unreadable: {path!r} (io error)"
        ) from exc
    return h.hexdigest()


def verify_source(path: str, expected_sha256: str) -> str:
    """Verify ``path`` against ``expected_sha256``; fail closed on mismatch."""
    if not expected_sha256 or not isinstance(expected_sha256, str):
        raise LongMemEvalSourceError(
            "verify_source: expected_sha256 must be a non-empty 64-char hex digest"
        )
    expected = expected_sha256.strip().lower()
    if not _SHA256_RE.fullmatch(expected):
        raise LongMemEvalSourceError(
            "verify_source: expected_sha256 must be a 64-char hex digest"
        )
    actual = sha256_file(path)
    if actual != expected:
        raise LongMemEvalSourceError(
            f"LongMemEval SHA-256 mismatch for {os.path.basename(path)!r}: "
            f"expected {expected!r}, got {actual!r}"
        )
    return actual


def normalize_ability(
    question_type: str,
    *,
    question_id: str = "",
    is_abstention: bool = False,
) -> str:
    """Map raw LongMemEval question_type / flags to one of the 5 canonical abilities."""
    if is_abstention or str(question_id).endswith("_abs"):
        return "abstention"
    key = str(question_type or "").strip().lower()
    if key in _RAW_TYPE_TO_ABILITY:
        return _RAW_TYPE_TO_ABILITY[key]
    raise LongMemEvalSourceError(
        f"Unsupported LongMemEval question_type={question_type!r} (question_id={question_id!r})"
    )


def _canonical_row_hash(raw: dict[str, Any]) -> str:
    blob = json.dumps(
        {
            "question_id": raw.get("question_id"),
            "question_type": raw.get("question_type"),
            "question": raw.get("question"),
            "answer": raw.get("answer"),
            "answer_session_ids": raw.get("answer_session_ids") or [],
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _parse_question(raw: Any, idx: int) -> LongMemEvalQuestion:
    if not isinstance(raw, dict):
        raise LongMemEvalSourceError(f"LongMemEval item[{idx}] must be a JSON object")
    qid = str(raw.get("question_id") or "").strip()
    if not qid:
        raise LongMemEvalSourceError(f"LongMemEval item[{idx}] missing non-empty 'question_id'")
    qtype = str(raw.get("question_type") or "").strip()
    question_text = str(raw.get("question") or "").strip()
    if not question_text:
        raise LongMemEvalSourceError(f"LongMemEval item {qid!r} missing non-empty 'question'")
    answer_text = str(raw.get("answer") if raw.get("answer") is not None else "")
    qdate = str(raw.get("question_date") or "")

    raw_sids = raw.get("haystack_session_ids") or []
    raw_dates = raw.get("haystack_dates") or []
    raw_sessions = raw.get("haystack_sessions") or []
    if not isinstance(raw_sids, list) or not isinstance(raw_sessions, list):
        raise LongMemEvalSourceError(
            f"LongMemEval item {qid!r} haystack_session_ids/haystack_sessions must be lists"
        )
    if len(raw_sids) != len(raw_sessions):
        raise LongMemEvalSourceError(
            f"LongMemEval item {qid!r} haystack_session_ids length ({len(raw_sids)}) "
            f"!= haystack_sessions length ({len(raw_sessions)})"
        )

    sessions: list[LongMemEvalSession] = []
    for s_idx, (sid, raw_turns) in enumerate(zip(raw_sids, raw_sessions)):
        sid_str = str(sid)
        sdate = str(raw_dates[s_idx]) if s_idx < len(raw_dates) else ""
        if not isinstance(raw_turns, list):
            raise LongMemEvalSourceError(
                f"LongMemEval item {qid!r} session {sid_str!r} turns must be a list"
            )
        turns: list[LongMemEvalTurn] = []
        for t_idx, t in enumerate(raw_turns):
            if not isinstance(t, dict):
                raise LongMemEvalSourceError(
                    f"LongMemEval item {qid!r} session {sid_str!r} turn[{t_idx}] must be an object"
                )
            turns.append(
                LongMemEvalTurn(
                    role=str(t.get("role") or "user"),
                    content=str(t.get("content") or ""),
                    has_answer=bool(t.get("has_answer", False)),
                )
            )
        sessions.append(
            LongMemEvalSession(session_id=sid_str, date=sdate, turns=tuple(turns))
        )

    ans_sids = tuple(str(x) for x in (raw.get("answer_session_ids") or []) if x)
    stale_sids = tuple(str(x) for x in (raw.get("stale_session_ids") or []) if x)
    is_abs = bool(raw.get("is_abstention", False)) or qid.endswith("_abs") or qtype.lower() == "abstention"
    ability = normalize_ability(qtype, question_id=qid, is_abstention=is_abs)

    return LongMemEvalQuestion(
        question_id=qid,
        question_type=qtype or ability,
        ability=ability,
        question=question_text,
        answer=answer_text,
        question_date=qdate,
        sessions=tuple(sessions),
        answer_session_ids=ans_sids,
        stale_session_ids=stale_sids,
        is_abstention=(ability == "abstention"),
        source_hash=_canonical_row_hash(raw),
    )


def load_longmemeval(
    path: str,
    *,
    expected_sha256: str | None = None,
    require_sha256: bool = True,
) -> LongMemEvalDataset:
    """Load and validate a LongMemEval JSON file.

    When ``require_sha256`` is True (default), ``expected_sha256`` MUST be
    provided and MUST match the file's SHA-256 digest (fail-closed).
    """
    if require_sha256:
        actual_sha = verify_source(path, expected_sha256 or "")
    else:
        actual_sha = sha256_file(path)
        if expected_sha256:
            verify_source(path, expected_sha256)

    source_bytes = os.path.getsize(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        raise LongMemEvalSourceError(
            f"LongMemEval invalid JSON in {os.path.basename(path)!r}: "
            f"line {exc.lineno} col {exc.colno}"
        ) from None

    if isinstance(raw, dict) and isinstance(raw.get("questions"), list):
        items = raw["questions"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise LongMemEvalSourceError(
            "LongMemEval JSON root must be a list of questions or an object with 'questions'"
        )

    if not items:
        raise LongMemEvalSourceError(
            f"LongMemEval dataset {os.path.basename(path)!r} contains zero questions"
        )

    questions = tuple(_parse_question(item, idx) for idx, item in enumerate(items))
    seen_ids: set[str] = set()
    for q in questions:
        if q.question_id in seen_ids:
            raise LongMemEvalSourceError(
                f"Duplicate LongMemEval question_id: {q.question_id!r}"
            )
        seen_ids.add(q.question_id)

    ability_counts: dict[str, int] = {ab: 0 for ab in ABILITIES}
    session_count = 0
    turn_count = 0
    for q in questions:
        ability_counts[q.ability] = ability_counts.get(q.ability, 0) + 1
        session_count += len(q.sessions)
        turn_count += sum(len(s.turns) for s in q.sessions)

    return LongMemEvalDataset(
        source_path=os.path.abspath(path),
        source_sha256=actual_sha,
        source_bytes=int(source_bytes),
        questions=questions,
        ability_counts=ability_counts,
        session_count=session_count,
        turn_count=turn_count,
    )


__all__ = [
    "ABILITIES",
    "LongMemEvalDataset",
    "LongMemEvalQuestion",
    "LongMemEvalSession",
    "LongMemEvalSourceError",
    "LongMemEvalTurn",
    "load_longmemeval",
    "normalize_ability",
    "sha256_file",
    "verify_source",
]
