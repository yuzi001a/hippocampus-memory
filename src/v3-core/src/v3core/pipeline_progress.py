"""Read-only progress for the memory pipeline across the health surfaces."""
from __future__ import annotations

import json
import os
import time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def _marker_count(directory: Path | None) -> int | None:
    if directory is None:
        return None
    try:
        with os.scandir(directory) as entries:
            return sum(
                entry.name.endswith(".json") and entry.is_file(follow_symlinks=False)
                for entry in entries
            )
    except FileNotFoundError:
        return 0
    except OSError:
        return None


def _oldest_marker_age_s(directory: Path | None, *, now_ts: float | None = None) -> float | None:
    if directory is None:
        return None
    ref_now = time.time() if now_ts is None else float(now_ts)
    oldest_mtime: float | None = None
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.name.endswith(".json") and entry.is_file(follow_symlinks=False):
                    mt = entry.stat(follow_symlinks=False).st_mtime
                    if oldest_mtime is None or mt < oldest_mtime:
                        oldest_mtime = mt
    except FileNotFoundError:
        return 0.0
    except OSError:
        return None
    if oldest_mtime is None:
        return 0.0
    return round(max(0.0, ref_now - oldest_mtime), 2)


def _timestamp(value: Any) -> str | None:
    try:
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if not isinstance(value, datetime):
            return None
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat()
    except (OverflowError, ValueError):
        return None


def _observer_cursor(base_path: Path | None, config: Any) -> tuple[int | None, str | None]:
    if base_path is None:
        return None, None
    cfg = config if hasattr(config, "get") else {}
    observer = cfg.get("observer")
    configured = observer.get("state_path") if isinstance(observer, Mapping) else None
    configured = configured or cfg.get("observer_state_path")
    try:
        configured_base = cfg.get("basePath")
        if configured and configured_base:
            if Path(configured_base).expanduser().resolve() != base_path.resolve():
                configured = None
        path = Path(configured).expanduser() if configured else base_path / "observer_state.json"
        state = json.loads(path.read_text(encoding="utf-8"))
        cursor = state.get("last_qa_id") if isinstance(state, dict) else None
        if isinstance(cursor, str):
            cursor = int(cursor)
        if type(cursor) is int and cursor >= 0:
            return cursor, _timestamp(state.get("updated_at"))
    except (OSError, RuntimeError, ValueError, TypeError):
        pass
    return None, None


def _row(conn: Any, sql: str, params: tuple = (), *, columns: int = 1) -> tuple:
    unavailable = (None,) * columns
    if conn is None:
        return unavailable
    try:
        cur = conn.cursor()
        try:
            cur.execute(sql, params)
            row = cur.fetchone()
        finally:
            cur.close()
        return tuple(row) if row is not None and len(row) == columns else unavailable
    except Exception:
        if getattr(conn, "autocommit", False) is not True:
            with suppress(Exception):
                conn.rollback()
        return unavailable


def _coverage(considered: int | None, embedded: int | None) -> dict[str, int | None]:
    missing = None
    if considered is not None and embedded is not None:
        missing = considered - embedded
    return {
        "rows_considered": considered,
        "rows_with_embedding": embedded,
        "rows_missing_embedding": missing,
    }


_QA_SEARCH_CONDITION = "q.answer IS NOT NULL AND q.session_id NOT LIKE '%%.trajectory%%'"
_DELIVERY_SEARCH_CONDITION = "content <> ''"


def _qa_progress(conn: Any) -> tuple[int | None, int | None, int | None]:
    has_chunks, = _row(conn, "SELECT to_regclass('public.qa_embedding_chunks') IS NOT NULL")
    embedding = "q.embedding IS NOT NULL"
    if has_chunks is True:
        embedding += (
            " OR EXISTS (SELECT 1 FROM public.qa_embedding_chunks AS c "
            "WHERE c.qa_id = q.id AND c.embedding IS NOT NULL)"
        )
    total, considered, embedded = _row(
        conn,
        "SELECT COUNT(*), "
        f"COUNT(*) FILTER (WHERE {_QA_SEARCH_CONDITION}), "
        f"COUNT(*) FILTER (WHERE {_QA_SEARCH_CONDITION} AND ({embedding})) "
        "FROM public.qa_pairs AS q",
        columns=3,
    )
    if total is None:
        total, = _row(conn, "SELECT COUNT(*) FROM public.qa_pairs")
    return total, considered, embedded if has_chunks is not None else None


def collect_pipeline_progress(
    base_path: Path | None, conn: Any = None, *, config: Any = None,
) -> dict[str, Any]:
    """Sample local markers and PG aggregates using only the caller's connection.

    Missing or unreadable sources yield None. Each counter describes its own
    source because a pending marker can coexist with a committed row.
    """
    journal = base_path / "j" if base_path is not None else None
    live_dir = journal / "pending_live_buffer" if journal is not None else None
    pending_qa_dir = journal / "pending_qa" if journal is not None else None
    live = _marker_count(live_dir)
    live_age_s = _oldest_marker_age_s(live_dir)
    pending_qa = _marker_count(pending_qa_dir)
    pending_qa_age_s = _oldest_marker_age_s(pending_qa_dir)
    observer_last_qa, observer_updated_at = _observer_cursor(base_path, config)
    observer_backlog = None
    if observer_last_qa is not None:
        observer_backlog, = _row(
            conn, "SELECT COUNT(*) FROM public.qa_pairs WHERE id > %s", (observer_last_qa,),
        )

    raw_messages, = _row(conn, "SELECT COUNT(*) FROM public.conversation_stream")
    qa_total, qa_considered, qa_embedded = _qa_progress(conn)
    explicit_total, explicit_considered, explicit_embedded = _row(
        conn,
        "SELECT COUNT(*), COUNT(*) FILTER (WHERE status = 'active'), "
        "COUNT(embedding) FILTER (WHERE status = 'active') FROM public.explicit_memories",
        columns=3,
    )
    if explicit_total is None:
        explicit_total, = _row(conn, "SELECT COUNT(*) FROM public.explicit_memories")
    delivery_total, delivery_considered, delivery_embedded = _row(
        conn,
        f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {_DELIVERY_SEARCH_CONDITION}), "
        f"COUNT(embedding) FILTER (WHERE {_DELIVERY_SEARCH_CONDITION}) FROM public.assistant_deliveries",
        columns=3,
    )
    if delivery_total is None:
        delivery_total, = _row(conn, "SELECT COUNT(*) FROM public.assistant_deliveries")
    topic_considered, topic_embedded = _row(
        conn, "SELECT COUNT(*), COUNT(embedding) FROM public.topics WHERE status = 'active'", columns=2,
    )
    note_total, latest_note_at = _row(
        conn, "SELECT COUNT(*), MAX(created_at) FROM public.observation_notes", columns=2,
    )
    topic_state = {}
    if conn is not None:
        from .topic_v2 import _read_pg_topic_v2_state_summary

        saved_topic_state = _read_pg_topic_v2_state_summary(conn)
        if saved_topic_state.get("pg_state_present"):
            topic_state = saved_topic_state

    maintenance = {}
    from ._deadline import foreground_signal_enabled
    if conn is not None and getattr(conn, "autocommit", False) is True and foreground_signal_enabled():
        from .managed_backfill import status
        try:
            maintenance["managed_backfill"] = {"jobs": status(conn)}
        except Exception:
            maintenance["managed_backfill"] = {"available": False}

    return {
        **maintenance,
        "received": {
            "pending_live_markers": live,
            "oldest_pending_live_age_s": live_age_s,
        },
        "durably_stored": {
            "conversation_stream": raw_messages,
            "explicit_memories": explicit_total,
            "assistant_deliveries": delivery_total,
        },
        "processed": {
            "pending_qa_markers": pending_qa,
            "oldest_pending_qa_age_s": pending_qa_age_s,
            "qa_pairs": qa_total,
            "observation_notes": note_total,
            "observer": {
                "last_qa_id": observer_last_qa,
                "cursor_updated_at": observer_updated_at,
                "qa_rows_after_cursor": observer_backlog,
                "last_note_at": _timestamp(latest_note_at),
            },
            "topic_v2": {
                "last_qa_id": topic_state.get("last_qa_id"),
                "updated_at": _timestamp(topic_state.get("updated_at")),
                "qa_head_id": topic_state.get("qa_head_id"),
                "backlog": topic_state.get("backlog"),
                "oldest_backlog_at": _timestamp(topic_state.get("oldest_backlog_at")),
                "reprocess_count": topic_state.get("reprocess_count"),
                "dead_letter_count": topic_state.get("dead_letter_count"),
            },
        },
        "searchable": {
            "qa_pairs": _coverage(qa_considered, qa_embedded),
            "topics": _coverage(topic_considered, topic_embedded),
            "explicit_memories": _coverage(explicit_considered, explicit_embedded),
            "assistant_deliveries": _coverage(delivery_considered, delivery_embedded),
        },
        "accounting": {
            "markers_and_rows_may_overlap": True,
            "non_additive_pairs": [
                ["received.pending_live_markers", "durably_stored.conversation_stream"],
                ["processed.pending_qa_markers", "processed.qa_pairs"],
            ],
        },
    }
