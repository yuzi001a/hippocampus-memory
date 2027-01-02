"""Long-observation derived index v1: parent/child union recall helpers.

docs/LONG-OBSERVATION-INDEX.md §8. Parent candidates come from
observation_notes.embedding; child candidates from the additive
observation_embedding_chunks sidecar joined to the parent. A child hit maps
to the FULL parent content; candidates group by (observation_id,
observation_version) with score=max(parent/child cosine). The sidecar table
is optional: absent -> parent-only legacy path (migration-first safe).

Extracted from ``v3core.recall_pool`` (Stage 1b). Patchable hooks
(``_has_observation_embedding_chunks_table``, ``_is_real_pg_cursor``) are
resolved lazily through ``v3core.recall_pool`` (via ``hooks``) so existing
test monkeypatches continue to intercept runtime calls.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Collection

from .types import RecallHit


def _parse_note_dt_utc(ts: Any) -> datetime | None:
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts.astimezone(timezone.utc) if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
    s = str(ts).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _coerce_suppressed_int_ids(suppressed_ids: Collection[Any] | None) -> list[int]:
    if not suppressed_ids:
        return []
    out: list[int] = []
    for raw in suppressed_ids:
        try:
            out.append(int(raw))
        except (TypeError, ValueError):
            continue
    return sorted(set(out))


def _resolve_hooks(hooks: Any = None) -> Any:
    """Resolve the recall_pool facade lazily to avoid import cycles."""
    if hooks is not None:
        return hooks
    from . import recall_pool as _rp

    return _rp


_OBSERVATION_CHILD_LIMIT_FACTOR = 4
_OBSERVATION_NOTE_COSINE_FLOOR = 0.30

_OBS_EMBED_CHUNKS_CACHE_TTL_S = 30.0
_OBS_EMBED_CHUNKS_CACHE: dict[str, tuple[float, bool]] = {}
_OBS_EMBED_CHUNKS_CACHE_LOCK = threading.Lock()


def _has_observation_embedding_chunks_table(cur: Any, *, hooks: Any = None) -> bool:
    h = _resolve_hooks(hooks)
    dsn_key = str(getattr(getattr(cur, "connection", None), "dsn", "") or "")
    real_pg = h._is_real_pg_cursor(cur) and bool(dsn_key)
    if real_pg:
        now = time.monotonic()
        with _OBS_EMBED_CHUNKS_CACHE_LOCK:
            cached = _OBS_EMBED_CHUNKS_CACHE.get(dsn_key)
            if cached is not None and (now - cached[0]) < _OBS_EMBED_CHUNKS_CACHE_TTL_S:
                return cached[1]
    cur.execute("SELECT to_regclass('observation_embedding_chunks')")
    present = bool((cur.fetchone() or [None])[0])
    if real_pg:
        with _OBS_EMBED_CHUNKS_CACHE_LOCK:
            _OBS_EMBED_CHUNKS_CACHE[dsn_key] = (time.monotonic(), present)
    return present


def _execute_observation_notes_query(
    cur: Any,
    emb_str: str,
    obs_lim: int,
    *,
    suppressed_ids: Collection[Any] | None = None,
    hooks: Any = None,
) -> list:
    """Query newest-per-day observation_notes, filtering M03-suppressed IDs before capping.

    On real PostgreSQL, decouples the calendar-day pool from ``obs_lim`` so older
    high-cosine notes are not starved by recent low-cosine days, and picks the
    newest version per day before ranking by cosine.
    """
    h = _resolve_hooks(hooks)
    sup_ints = _coerce_suppressed_int_ids(suppressed_ids)
    if h._is_real_pg_cursor(cur):
        day_pool = max(int(obs_lim or 3) * 12, 90)
        if sup_ints:
            cur.execute(
                "WITH latest_per_day AS ("
                " SELECT DISTINCT ON (created_at::date) id, version, content, "
                "  1 - (embedding <=> %s::vector) AS cosine, created_at, source_qa_range "
                " FROM observation_notes WHERE embedding IS NOT NULL AND NOT (id = ANY(%s)) "
                " ORDER BY created_at::date DESC, created_at DESC, id DESC "
                " LIMIT %s"
                ") "
                "SELECT id, version, content, cosine, created_at, source_qa_range "
                "FROM latest_per_day "
                "ORDER BY cosine DESC, created_at DESC, id DESC LIMIT %s",
                (emb_str, sup_ints, day_pool, obs_lim),
            )
        else:
            cur.execute(
                "WITH latest_per_day AS ("
                " SELECT DISTINCT ON (created_at::date) id, version, content, "
                "  1 - (embedding <=> %s::vector) AS cosine, created_at, source_qa_range "
                " FROM observation_notes WHERE embedding IS NOT NULL "
                " ORDER BY created_at::date DESC, created_at DESC, id DESC "
                " LIMIT %s"
                ") "
                "SELECT id, version, content, cosine, created_at, source_qa_range "
                "FROM latest_per_day "
                "ORDER BY cosine DESC, created_at DESC, id DESC LIMIT %s",
                (emb_str, day_pool, obs_lim),
            )
    else:
        if sup_ints:
            cur.execute(
                "SELECT DISTINCT ON (created_at::date) id, version, content, "
                " 1 - (embedding <=> %s::vector) AS cosine, created_at, source_qa_range "
                " FROM observation_notes WHERE embedding IS NOT NULL AND NOT (id = ANY(%s)) "
                " ORDER BY created_at::date DESC, created_at DESC, id DESC LIMIT %s",
                (emb_str, sup_ints, obs_lim),
            )
        else:
            cur.execute(
                "SELECT DISTINCT ON (created_at::date) id, version, content, "
                " 1 - (embedding <=> %s::vector) AS cosine, created_at, source_qa_range "
                " FROM observation_notes WHERE embedding IS NOT NULL "
                " ORDER BY created_at::date DESC, created_at DESC, id DESC LIMIT %s",
                (emb_str, obs_lim),
            )
    return list(cur.fetchall() or [])


def _fetch_observation_child_candidates(
    cur,
    emb_str: str,
    limit: int,
    *,
    suppressed_ids: Collection[Any] | None = None,
    hooks: Any = None,
) -> list:
    """Fetch sidecar child candidates; [] when the table is absent.

    Never raises: pre-migration runtimes fall back to the parent-only path.
    All SQL is parameterized (SQL-safe); source_sha256 is validated in Python
    by the merge step, never interpolated.
    """
    h = _resolve_hooks(hooks)
    try:
        if not h._has_observation_embedding_chunks_table(cur):
            return []
        _child_limit = max(int(limit or 0), 3) * _OBSERVATION_CHILD_LIMIT_FACTOR
        sup_ints = _coerce_suppressed_int_ids(suppressed_ids)
        if sup_ints:
            cur.execute(
                "SELECT c.observation_id, n.version, n.content, n.created_at, "
                " 1 - (c.embedding <=> %s::vector) AS cosine, "
                " c.source_sha256, c.representation_version, n.source_qa_range "
                "FROM observation_embedding_chunks c "
                "JOIN observation_notes n ON n.id = c.observation_id "
                "WHERE c.embedding IS NOT NULL AND n.embedding IS NOT NULL "
                "  AND c.observation_version = n.version "
                "  AND NOT (c.observation_id = ANY(%s)) "
                "ORDER BY c.embedding <=> %s::vector LIMIT %s",
                (emb_str, sup_ints, emb_str, _child_limit),
            )
        else:
            cur.execute(
                "SELECT c.observation_id, n.version, n.content, n.created_at, "
                " 1 - (c.embedding <=> %s::vector) AS cosine, "
                " c.source_sha256, c.representation_version, n.source_qa_range "
                "FROM observation_embedding_chunks c "
                "JOIN observation_notes n ON n.id = c.observation_id "
                "WHERE c.embedding IS NOT NULL AND n.embedding IS NOT NULL "
                "  AND c.observation_version = n.version "
                "ORDER BY c.embedding <=> %s::vector LIMIT %s",
                (emb_str, emb_str, _child_limit),
            )
        return list(cur.fetchall() or [])
    except Exception:
        return []


def _merge_observation_note_hits(parent_rows, child_rows, *, limit: int) -> list:
    """Group parent/child observation candidates into one hit per parent.

    Returns RecallHit list (full parent content, cosine=max lane score),
    newest-per-day, ordered by cosine desc, capped at max(limit, 3) with the
    standing 0.30 note floor applied. Child rows are eligible only when their
    source_sha256 equals the sha256 of the CURRENT parent content, their
    representation version is current, and the score is usable. Planner module
    absent -> parent-only legacy merge.
    """
    import hashlib as _hashlib
    try:
        from .observation_chunks import (
            OBSERVATION_REPRESENTATION_VERSION as _OBS_VERSION,
            merge_observation_recall_hits as _merge_hits,
        )
    except Exception:
        _OBS_VERSION = None  # type: ignore[assignment]
        _merge_hits = None  # type: ignore[assignment]

    _cap = max(int(limit or 0), 3)
    _cands: list[dict] = []
    _created: dict[tuple, object] = {}
    _qa_ranges: dict[tuple, object] = {}
    for _row in parent_rows or []:
        _nid, _ver, _content, _cos = _row[0], _row[1], _row[2], _row[3]
        _ts = _row[4] if len(_row) > 4 else None
        _qrange = _row[5] if len(_row) > 5 else None
        try:
            _sim = float(_cos) if _cos is not None else float("-inf")
        except (TypeError, ValueError):
            _sim = float("-inf")
        _cands.append({
            "observation_id": _nid, "observation_version": _ver,
            "cosine": _sim, "content": _content or "", "kind": "parent",
        })
        _created.setdefault((_nid, _ver), _ts)
        if _qrange is not None:
            _qa_ranges.setdefault((_nid, _ver), _qrange)
    for _row in child_rows or []:
        try:
            _cid, _cver, _ccontent = _row[0], _row[1], _row[2]
            _cts, _ccos, _csha, _crep = _row[3], _row[4], _row[5], _row[6]
            _cqrange = _row[7] if len(_row) > 7 else None
        except (IndexError, TypeError, ValueError):
            continue
        if not (_ccontent or ""):
            continue
        if _OBS_VERSION is not None and _crep != _OBS_VERSION:
            continue
        try:
            _actual = _hashlib.sha256(
                (_ccontent or "").encode("utf-8")).hexdigest()
        except Exception:
            continue
        if not _csha or _csha != _actual:
            continue
        try:
            _csim = float(_ccos) if _ccos is not None else float("-inf")
        except (TypeError, ValueError):
            continue
        if _csim == float("-inf"):
            continue
        _cands.append({
            "observation_id": _cid, "observation_version": _cver,
            "cosine": _csim, "content": _ccontent or "", "kind": "child",
        })
        _created.setdefault((_cid, _cver), _cts)
        if _cqrange is not None:
            _qa_ranges.setdefault((_cid, _cver), _cqrange)

    if _merge_hits is not None:
        _merged = _merge_hits(_cands)
    else:  # parent-only legacy merge (group + max, no child lane)
        _groups: dict[tuple, dict] = {}
        for _c in _cands:
            if _c.get("kind") != "parent":
                continue
            _k = (_c.get("observation_id"), _c.get("observation_version"))
            _g = _groups.get(_k)
            if _g is None or _c["cosine"] > _g["cosine"]:
                _groups[_k] = {
                    "observation_id": _k[0], "observation_version": _k[1],
                    "cosine": _c["cosine"], "content": _c.get("content") or "",
                }
        _merged = sorted(
            _groups.values(),
            key=lambda _e: (-_e["cosine"], str(_e["observation_id"]),
                            str(_e["observation_version"])),
        )

    # newest-per-day (existing DISTINCT ON date semantics), then cap+floor.
    def _day(_ts) -> object:
        try:
            if _ts is None:
                return None
            if hasattr(_ts, "date") and not isinstance(_ts, str):
                return _ts.date().isoformat()
            return str(_ts)[:10]
        except Exception:
            return None

    _best: dict[object, dict] = {}
    _nos: list[dict] = []
    for _e in _merged:
        _k = (_e.get("observation_id"), _e.get("observation_version"))
        _ts = _created.get(_k)
        _d = _day(_ts)
        if _d is None:
            _nos.append(_e)
            continue
        _prev = _best.get(_d)
        if _prev is None:
            _best[_d] = _e
            continue
        # Always enforce newest same-day observation version priority regardless
        # of whether a stale same-day note matched via the child chunk lane.
        # Cosine and canonical identity only break exact timestamp ties.
        _pts = _created.get(
            (_prev.get("observation_id"), _prev.get("observation_version")))
        _new_dt = _parse_note_dt_utc(_ts)
        _prev_dt = _parse_note_dt_utc(_pts)
        if _new_dt is not None and _prev_dt is not None:
            if _new_dt > _prev_dt:
                _best[_d] = _e
            elif _new_dt == _prev_dt:
                _new_tie = (
                    float(_e.get("cosine", 0) or 0),
                    str(_e.get("observation_id") or ""),
                    str(_e.get("observation_version") or ""),
                )
                _prev_tie = (
                    float(_prev.get("cosine", 0) or 0),
                    str(_prev.get("observation_id") or ""),
                    str(_prev.get("observation_version") or ""),
                )
                if _new_tie > _prev_tie:
                    _best[_d] = _e
        elif _new_dt is not None and _prev_dt is None:
            _best[_d] = _e
        elif _new_dt is None and _prev_dt is None:
            try:
                if _ts is not None and (_pts is None or _ts >= _pts):
                    _best[_d] = _e
            except Exception:
                if float(_e.get("cosine", 0) or 0) > float(_prev.get("cosine", 0) or 0):
                    _best[_d] = _e
    _daily = sorted(
        list(_best.values()),
        key=lambda _e: (-_e.get("cosine", 0), str(_e.get("observation_id")),
                        str(_e.get("observation_version"))),
    )
    _out: list = []
    # P0-B4 deterministic-ordering: this slice is a top-k cut (``_cap``), so a
    # tie on cosine used to be decided by collection order.  The secondary key
    # is the SAME canonical identity ``_daily`` above already uses for this
    # candidate family, and only decides exact ties.
    for _e in list(_daily) + sorted(
            _nos,
            key=lambda _x: (-_x.get("cosine", 0),
                            str(_x.get("observation_id")),
                            str(_x.get("observation_version"))),
    )[:max(_cap - len(_daily), 0)]:
        if len(_out) >= _cap:
            break
        try:
            _sim = float(_e.get("cosine") or 0)
        except (TypeError, ValueError):
            continue
        if _sim < _OBSERVATION_NOTE_COSINE_FLOOR:
            continue
        _ver = _e.get("observation_version")
        _full = _e.get("content") or ""
        _ts_val = _created.get((_e.get("observation_id"), _ver))
        _qrange_val = _qa_ranges.get((_e.get("observation_id"), _ver))
        _created_str = (
            _ts_val.isoformat()
            if hasattr(_ts_val, "isoformat")
            else (str(_ts_val) if _ts_val else "")
        )
        _out.append(RecallHit(
            source_id=f"note:{_ver}",
            title=f"记忆印·{_ver}",
            content_preview=(_full or "")[:500],
            content=_full,  # 2026-08-08: 全文通道 — 子行命中也回全量 parent
            category="note",
            tags=[],
            cosine=_sim,
            rrf_score=0.0,
            kind="note",
            created_at=_created_str,
            source_qa_range=_qrange_val,
        ))
    return _out
