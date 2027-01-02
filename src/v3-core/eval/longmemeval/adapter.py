"""Production recall adapter for the LongMemEval offline harness.

Exercises the real production ``v3core.prefetch.prefetch_to_context_block``
facade (via ``RecallV2Engine``) over an isolated in-memory PG stub populated
from each question's haystack sessions — zero network calls, zero PostgreSQL
dependency, zero raw memory payload leakage in serialized outputs.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import gc
import hashlib
import json
import math
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .dataset import LongMemEvalQuestion
from .metrics import classify_case_failure


_ASCII_TOKEN_RE = re.compile(r"[a-z0-9_]{2,}")
_ZH_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_EMBED_DIM = 64


def embed_bilingual_text(text: str, dim: int = _EMBED_DIM) -> list[float]:
    """Deterministic bilingual bag-of-ngrams unit vector (stdlib-only)."""
    vec = [0.0] * dim
    raw = str(text or "").strip().lower()
    if not raw:
        return vec
    features: list[tuple[str, float]] = []
    for tok in _ASCII_TOKEN_RE.findall(raw):
        features.append((f"w:{tok}", 1.5))
    for run in _ZH_RUN_RE.findall(raw):
        if len(run) == 1:
            features.append((f"c:{run}", 0.8))
        else:
            for ch in run:
                features.append((f"c:{ch}", 0.4))
            for i in range(len(run) - 1):
                features.append((f"bg:{run[i : i + 2]}", 2.0))
    if not features:
        return vec
    for feat, weight in features:
        digest = hashlib.sha1(feat.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if (digest[2] & 1) == 0 else -1.0
        vec[bucket] += sign * weight
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return vec
    return [round(v / norm, 6) for v in vec]


def _parse_vec(raw: Any) -> list[float]:
    if isinstance(raw, (list, tuple)):
        return [float(x) for x in raw]
    s = str(raw or "").strip()
    if s.startswith("[") and s.endswith("]"):
        return [float(x) for x in json.loads(s)]
    return []


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(dot / (na * nb))


def _ilike_match(text: str, pattern: str) -> bool:
    needle = str(pattern or "").strip("%").lower()
    if not needle:
        return False
    return needle in str(text or "").lower()


def _parse_session_dt(raw: str, fallback_idx: int) -> _dt.datetime:
    text = str(raw or "").strip()
    if text:
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
            try:
                return _dt.datetime.strptime(text[:19], fmt).replace(tzinfo=_dt.timezone.utc)
            except ValueError:
                continue
    return _dt.datetime(2026, 1, 1, tzinfo=_dt.timezone.utc) + _dt.timedelta(days=fallback_idx)


class _InMemoryLongMemPg:
    """Minimal duck-typed PG surface compatible with ``v3core.prefetch``."""

    def __init__(self, qa_pairs: list[dict[str, Any]]) -> None:
        self.qa_pairs = list(qa_pairs)
        self.topics: list[dict[str, Any]] = []
        self.observation_notes: list[dict[str, Any]] = []
        self.yin_paragraphs: list[dict[str, Any]] = []
        self._pool = self

    def lease(self, timeout: float | None = 5.0):
        conn = self._connect()

        class _Lease:
            def __init__(self, c: Any) -> None:
                self.connection = c

            def close(self) -> None:
                pass

            def __enter__(self) -> "_Lease":
                return self

            def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
                self.close()
                return False

        return _Lease(conn)

    def is_connected(self) -> bool:
        return True

    def get_conn(self) -> "_InMemoryLongMemConn":
        return self._connect()

    def _connect(self) -> "_InMemoryLongMemConn":
        return _InMemoryLongMemConn(self)

    def __enter__(self) -> "_InMemoryLongMemPg":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return False


class _InMemoryLongMemCursor:
    def __init__(self, store: _InMemoryLongMemPg) -> None:
        self._store = store
        self._rows: list[tuple[Any, ...]] = []

    def __enter__(self) -> "_InMemoryLongMemCursor":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        q_low = " ".join(str(sql or "").split()).lower()
        p = list(params) if isinstance(params, (list, tuple)) else ([] if params is None else [params])

        if "to_regclass" in q_low:
            self._rows = [(None,)]
            return

        if q_low.startswith("select exists"):
            if "from qa_pairs" in q_low:
                self._rows = [(bool(self._store.qa_pairs),)]
            else:
                self._rows = [(False,)]
            return

        if "select count(*)" in q_low and "from qa_pairs" in q_low:
            qas = self._store.qa_pairs
            max_id = max((int(r["id"]) for r in qas), default=0)
            self._rows = [(len(qas), max_id)]
            return

        if "select p, count(*) from qa_pairs" in q_low and "unnest" in q_low:
            patterns = list(p[0] or []) if p else []
            out = []
            for pat in patterns:
                cnt = sum(
                    1
                    for r in self._store.qa_pairs
                    if _ilike_match(r.get("question", ""), pat)
                    or _ilike_match(r.get("answer", ""), pat)
                )
                out.append((pat, cnt))
            self._rows = out
            return

        if "from qa_pairs" in q_low and "ilike" in q_low and "embedding <=>" not in q_low:
            term_pat = p[0] if p else ""
            lim = int(p[-1]) if p and isinstance(p[-1], int) else 20
            matched = []
            for r in self._store.qa_pairs:
                if _ilike_match(r.get("question", ""), term_pat) or _ilike_match(
                    r.get("answer", ""), term_pat
                ):
                    matched.append(
                        (int(r["id"]), r.get("timestamp"), r.get("question", ""), r.get("answer", ""))
                    )
            matched.sort(key=lambda row: row[0])
            self._rows = matched[: max(lim, 0)]
            return

        if "from qa_pairs" in q_low and "embedding <=>" in q_low:
            q_vec = _parse_vec(p[0] if p else [])
            lim = int(p[-1]) if p and isinstance(p[-1], int) else 20
            scored = []
            for r in self._store.qa_pairs:
                emb = r.get("embedding")
                if emb is None:
                    continue
                cos = _cosine(q_vec, emb)
                if cos > 0.15:
                    scored.append(
                        (cos, int(r["id"]), r.get("timestamp"), r.get("question", ""), r.get("answer", ""))
                    )
            scored.sort(key=lambda item: (-item[0], item[1]))
            self._rows = [
                (qid, ts, qq, qa, cos) for cos, qid, ts, qq, qa in scored[: max(lim, 0)]
            ]
            return

        self._rows = []

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class _InMemoryLongMemConn:
    def __init__(self, store: _InMemoryLongMemPg) -> None:
        self._store = store

    def cursor(self) -> _InMemoryLongMemCursor:
        return _InMemoryLongMemCursor(self._store)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        pass


@dataclasses.dataclass(frozen=True)
class LongMemEvalCaseRecord:
    """Typed, privacy-safe output for one LongMemEval question."""

    question_id: str
    question_type: str
    ability: str
    gold_session_ids: tuple[str, ...]
    stale_session_ids: tuple[str, ...]
    is_abstention: bool
    ranked_session_ids: tuple[str, ...]
    selected_session_ids: tuple[str, ...]
    context_block_length: int
    trace_id: str
    elapsed_ms: float
    status: str
    failure_label: str
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question_type": self.question_type,
            "ability": self.ability,
            "gold_session_ids": list(self.gold_session_ids),
            "stale_session_ids": list(self.stale_session_ids),
            "is_abstention": bool(self.is_abstention),
            "ranked_session_ids": list(self.ranked_session_ids),
            "selected_session_ids": list(self.selected_session_ids),
            "context_block_length": int(self.context_block_length),
            "trace_id": self.trace_id,
            "elapsed_ms": round(float(self.elapsed_ms), 4),
            "status": self.status,
            "failure_label": self.failure_label,
            "error": self.error,
        }


def _build_qa_rows(question: LongMemEvalQuestion) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build deterministic qa_pairs rows from a question's haystack sessions.

    Returns ``(qa_rows, qa_id_to_session_id)`` where ``qa_id_to_session_id``
    maps ``"qa:<id>"`` (and bare ``"<id>"``) back to the source ``session_id``.
    """
    rows: list[dict[str, Any]] = []
    id_to_session: dict[str, str] = {}
    row_id = 1
    for s_idx, sess in enumerate(question.sessions):
        ts = _parse_session_dt(sess.date, s_idx)
        turns = list(sess.turns)
        if not turns:
            continue
        i = 0
        while i < len(turns):
            q_turn = turns[i]
            a_turn = turns[i + 1] if (i + 1) < len(turns) else None
            q_text = q_turn.content
            a_text = a_turn.content if a_turn is not None else q_turn.content
            combined = f"{sess.date} {q_text}\n{a_text}".strip()
            rows.append(
                {
                    "id": row_id,
                    "session_id": sess.session_id,
                    "timestamp": ts,
                    "question": q_text,
                    "answer": a_text,
                    "embedding": embed_bilingual_text(combined),
                }
            )
            id_to_session[f"qa:{row_id}"] = sess.session_id
            id_to_session[str(row_id)] = sess.session_id
            row_id += 1
            i += 2 if a_turn is not None else 1
    return rows, id_to_session


def _extract_session_ids(
    trace_summary: Mapping[str, Any],
    id_to_session: Mapping[str, str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve ranked and selected candidate IDs back to unique session IDs."""
    def _resolve(raw_ids: Sequence[Any]) -> tuple[str, ...]:
        seen: set[str] = set()
        out: list[str] = []
        for raw in raw_ids:
            key = str(raw or "")
            sid = id_to_session.get(key)
            if sid is None and key.startswith("qa:"):
                sid = id_to_session.get(key[3:])
            if sid and sid not in seen:
                seen.add(sid)
                out.append(sid)
        return tuple(out)

    ranked_raw = list(trace_summary.get("ranked_candidate_ids") or [])
    selected_raw = list(trace_summary.get("selected_candidate_ids") or [])
    if not ranked_raw:
        ranked_raw = selected_raw
    return _resolve(ranked_raw), _resolve(selected_raw)


def _run_production_prefetch(
    question: LongMemEvalQuestion,
    *,
    limit: int,
    tmp_dir: Path,
) -> tuple[tuple[str, ...], tuple[str, ...], int, str]:
    """Run ``v3core.prefetch.prefetch_to_context_block`` against the in-memory PG."""
    import v3core.config as v3_config
    import v3core.prefetch as _prefetch_module
    import v3core.topic_recall as v3_topic_recall

    qa_rows, id_to_session = _build_qa_rows(question)
    pg = _InMemoryLongMemPg(qa_rows)
    q_emb = embed_bilingual_text(question.question)

    observed_traces: list[Any] = []
    original_prefetch = _prefetch_module.prefetch

    def _observe_prefetch(*args: Any, **kwargs: Any) -> Any:
        result = original_prefetch(*args, **kwargs)
        holder = kwargs.get("trace_out")
        if isinstance(holder, list) and holder:
            observed_traces.append(holder[0])
        return result

    orig_cfg = v3_config._resolve_data_dir
    orig_tr = v3_topic_recall._resolve_data_dir
    v3_config._resolve_data_dir = lambda cfg=None, _d=tmp_dir: _d
    v3_topic_recall._resolve_data_dir = lambda cfg=None, _d=tmp_dir: _d
    _prefetch_module.prefetch = _observe_prefetch
    try:
        cfg = {
            "basePath": str(tmp_dir),
            "prefetch": {
                "dual_path": True,
                "rrf_k": 60,
                "include_message_vector": False,
                "include_topic": False,
                "include_notes": False,
                "include_yin": False,
            },
        }
        ctx = _prefetch_module.prefetch_to_context_block(
            question.question,
            limit=limit,
            config=cfg,
            card_index={},
            pg=pg,
            q_emb=q_emb,
            is_new_session=False,
            pg_was_connected=True,
            core=None,
            max_chars=4000,
        )
    finally:
        _prefetch_module.prefetch = original_prefetch
        v3_config._resolve_data_dir = orig_cfg
        v3_topic_recall._resolve_data_dir = orig_tr

    engine_trace = observed_traces[0] if observed_traces else None
    if engine_trace is None:
        return (), (), len(ctx or ""), f"lme-{question.question_id}"

    try:
        engine_trace.finish()
    except Exception:
        pass

    snapshots = getattr(engine_trace, "candidate_snapshots", {}) or {}
    selected_cids = list(getattr(engine_trace, "final_selected_ids", []) or [])
    all_cids = list(selected_cids) + [
        cid for cid in snapshots.keys() if cid not in set(selected_cids)
    ]

    def _map_cids(cids: Sequence[str]) -> tuple[str, ...]:
        seen: set[str] = set()
        out: list[str] = []
        for cid in cids:
            snap = snapshots.get(cid)
            source_id = getattr(snap, "source_id", "") if snap is not None else ""
            sid = id_to_session.get(str(source_id)) or id_to_session.get(str(cid))
            if sid is None:
                m = re.search(r"(\d+)$", str(source_id or cid))
                if m:
                    sid = id_to_session.get(m.group(1))
            if sid and sid not in seen:
                seen.add(sid)
                out.append(sid)
        return tuple(out)

    ranked_sids = _map_cids(all_cids)
    selected_sids = _map_cids(selected_cids)
    trace_id = str(getattr(engine_trace, "trace_id", "") or f"lme-{question.question_id}")
    return ranked_sids, selected_sids, len(ctx or ""), trace_id


def run_question(
    question: LongMemEvalQuestion,
    *,
    limit: int = 10,
    top_k_pass: int = 5,
    recall_fn: Callable[[LongMemEvalQuestion, int], Mapping[str, Any]] | None = None,
) -> LongMemEvalCaseRecord:
    """Execute one LongMemEval question through the production recall adapter."""
    t0 = time.perf_counter()
    try:
        if recall_fn is not None:
            out = recall_fn(question, limit)
            ranked = tuple(str(x) for x in (out.get("ranked_session_ids") or ()))
            selected = tuple(
                str(x) for x in (out.get("selected_session_ids") or ranked[:limit])
            )
            ctx_len = int(out.get("context_block_length", 0))
            trace_id = str(out.get("trace_id") or f"lme-{question.question_id}")
        else:
            with tempfile.TemporaryDirectory(
                prefix="v3core_lme_", ignore_cleanup_errors=True
            ) as tmp_root:
                ranked, selected, ctx_len, trace_id = _run_production_prefetch(
                    question, limit=limit, tmp_dir=Path(tmp_root)
                )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        status = "ok"
        error = ""
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ranked = ()
        selected = ()
        ctx_len = 0
        trace_id = f"lme-{question.question_id}"
        status = "error"
        error = type(exc).__name__

    label = classify_case_failure(
        ability=question.ability,
        gold_session_ids=question.answer_session_ids,
        stale_session_ids=question.stale_session_ids,
        ranked_session_ids=ranked,
        is_abstention=question.is_abstention,
        status=status,
        top_k=top_k_pass,
    )
    return LongMemEvalCaseRecord(
        question_id=question.question_id,
        question_type=question.question_type,
        ability=question.ability,
        gold_session_ids=question.answer_session_ids,
        stale_session_ids=question.stale_session_ids,
        is_abstention=question.is_abstention,
        ranked_session_ids=ranked,
        selected_session_ids=selected,
        context_block_length=ctx_len,
        trace_id=trace_id,
        elapsed_ms=elapsed_ms,
        status=status,
        failure_label=label,
        error=error,
    )


def run_questions(
    questions: Sequence[LongMemEvalQuestion],
    *,
    limit: int = 10,
    top_k_pass: int = 5,
    recall_fn: Callable[[LongMemEvalQuestion, int], Mapping[str, Any]] | None = None,
) -> list[LongMemEvalCaseRecord]:
    """Run a sequence of LongMemEval questions and return typed case records."""
    records = [
        run_question(q, limit=limit, top_k_pass=top_k_pass, recall_fn=recall_fn)
        for q in questions
    ]
    gc.collect()
    return records


__all__ = [
    "LongMemEvalCaseRecord",
    "embed_bilingual_text",
    "run_question",
    "run_questions",
]
