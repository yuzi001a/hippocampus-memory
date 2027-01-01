"""Internal persistence acknowledgment and sync receipt helpers for V3Core.

Owns canonical sync_turn receipt initialization and status recording,
live-buffer enqueue acknowledgment with PG attribution conflict checks,
and receipt-to-bridge ACK status / source_id extraction.
"""
from __future__ import annotations

import logging
from typing import Any

from .bridge_contract import LEGACY_HOST
from .memory_scope import has_table_scope_columns
from .reliability.redaction import sanitize_text

logger = logging.getLogger("v3core")


def _safe_err(e: BaseException, max_len: int = 80) -> str:
    return sanitize_text(str(e), max_len=max_len)


def new_sync_receipt(host: str | None = None, *, ok: bool = True) -> dict[str, Any]:
    """Initialize the canonical per-event sync_turn receipt dictionary."""
    call_host = str(host or "").strip()
    return {
        "ok": ok,
        "host": call_host or LEGACY_HOST,
        "accepted": [],
        "duplicate": [],
        "conflict": [],
        "rejected": [],
        "incomplete": [],
        "held": [],
        "events": {},
        "source_ids": {},
    }


def record_receipt_status(receipt: dict[str, Any], event_id: str, status: str) -> bool:
    """Record one event outcome into a sync_turn receipt.

    Returns ``True`` when the event is durable/accepted (``accepted`` or
    ``duplicate``) and ``False`` when ingest failed (``conflict`` or
    ``rejected``).
    """
    receipt["events"][event_id] = status
    if status == "conflict":
        receipt["ok"] = False
        receipt["conflict"].append(event_id)
        return False
    if status == "rejected":
        receipt["ok"] = False
        receipt["rejected"].append(event_id)
        return False
    if status == "duplicate":
        receipt["duplicate"].append(event_id)
        return True
    receipt["accepted"].append(event_id)
    return True


def enqueue_and_record_event(
    core: Any,
    receipt: dict[str, Any],
    *,
    session_id: str,
    msg_id: str,
    content: str,
    role: str,
    turn_id: str,
    timestamp: Any = None,
    tool_calls: Any = None,
    tool_results: Any = None,
    host: str = "",
    item: Any = None,
    catch_error_label: str | None = None,
) -> tuple[str, bool]:
    """Enqueue a live message through ``core._enqueue_live_message_status`` and update ``receipt``.

    Invokes ``core._enqueue_live_message_status`` with positional leading
    arguments so instance-level monkeypatches on ``V3Core`` intercept calls
    identically.
    """
    if catch_error_label:
        try:
            status = core._enqueue_live_message_status(
                session_id,
                msg_id,
                content,
                role,
                turn_id,
                timestamp=timestamp,
                tool_calls=tool_calls,
                tool_results=tool_results,
                host=host,
                item=item,
            )
        except Exception as exc:
            logger.warning(
                "%s (不阻塞): %s",
                catch_error_label,
                _safe_err(exc, 120),
            )
            status = "rejected"
    else:
        status = core._enqueue_live_message_status(
            session_id,
            msg_id,
            content,
            role,
            turn_id,
            timestamp=timestamp,
            tool_calls=tool_calls,
            tool_results=tool_results,
            host=host,
            item=item,
        )
    ok = record_receipt_status(receipt, msg_id, status)
    return status, ok


def check_pg_event_attribution_conflict(
    core: Any,
    host: str,
    session_id: str,
    event_id: str,
    attr: tuple[str, str, str],
) -> str | None:
    """Check durable PG truth for cross-process scoped attribution conflicts."""
    if not any(attr):
        return None
    pg = getattr(core, "_pg", None)
    if pg is None:
        return None
    host_key = str(host or "").strip() or LEGACY_HOST
    from . import _lease_pg_store

    try:
        with _lease_pg_store(pg) as conn:
            if not conn:
                return None
            with conn.cursor() as cur:
                try:
                    cur.execute("SELECT to_regclass('public.conversation_stream')")
                    trow = cur.fetchone()
                    if not trow or not trow[0]:
                        return None
                except Exception:
                    return None
                if not has_table_scope_columns(cur, "conversation_stream"):
                    return "schema_required"
                cur.execute(
                    "SELECT COALESCE(scope, ''), COALESCE(project_id, ''), COALESCE(agent_id, '') "
                    "FROM conversation_stream WHERE host = %s AND session_id = %s AND event_id = %s LIMIT 1",
                    (host_key, session_id, event_id),
                )
                row = cur.fetchone()
                if row is None:
                    return None
                existing = (
                    str(row[0] or "").strip().lower(),
                    str(row[1] or "").strip(),
                    str(row[2] or "").strip(),
                )
                return "durable" if existing == attr else "conflict"
    except Exception:
        return None


def enqueue_live_message_status(
    core: Any,
    session_id: str,
    msg_id: str,
    content: str,
    role: str,
    turn_id: str,
    timestamp: Any = None,
    tool_calls: Any = None,
    tool_results: Any = None,
    host: str = "",
    item: Any = None,
) -> str:
    """Accept a live message and report WHICH state held.

    Returns ``duplicate`` / ``accepted`` / ``conflict`` / ``rejected``.
    """
    live = core.live_buffer
    _host_turn = ""
    _session_source = ""
    _attribution = None
    try:
        if item is not None and len(item) > 9:
            _host_turn = str(item[9] or "")
        if item is not None and len(item) > 10:
            _session_source = str(item[10] or "")
        if item is not None and len(item) > 11:
            _attribution = item[11]
    except Exception:
        _host_turn = ""
        _session_source = ""
        _attribution = None
    probe = getattr(live, "event_status", None)
    if callable(probe):
        _state = None
        try:
            if item is not None:
                _state = probe(
                    session_id,
                    msg_id,
                    host=host,
                    item=item,
                    attribution=_attribution,
                )
            else:
                _state = probe(
                    session_id,
                    msg_id,
                    host=host,
                    attribution=_attribution,
                )
        except TypeError:
            try:
                if item is not None:
                    _state = probe(session_id, msg_id, host=host, item=item)
                else:
                    _state = probe(session_id, msg_id, host=host)
            except Exception:
                _state = None
        except Exception:
            _state = None
        if _state == "conflict":
            return "conflict"
        if _state in ("durable", "pending"):
            return "duplicate"
    if isinstance(_attribution, (tuple, list)) and any(_attribution):
        _pg_state = core._check_pg_event_attribution_conflict(
            host, session_id, msg_id, tuple(_attribution)
        )
        if _pg_state == "conflict":
            return "conflict"
        if _pg_state == "schema_required":
            return "rejected"
        if _pg_state == "durable":
            return "duplicate"
    checker = getattr(live, "has_durable_marker", None)
    if callable(checker):
        try:
            _marker = checker(
                session_id,
                msg_id,
                content,
                role,
                turn_id,
                timestamp,
                tool_calls or [],
                tool_results or [],
                host=host,
            )
        except TypeError:
            try:
                _marker = checker(
                    session_id,
                    msg_id,
                    content,
                    role,
                    turn_id,
                    timestamp,
                    tool_calls or [],
                    tool_results or [],
                )
            except Exception:
                _marker = None
        except Exception:
            _marker = None
        if _marker is True:
            return "duplicate"
    try:
        _ok = live.enqueue(
            session_id,
            msg_id,
            content,
            role,
            turn_id,
            timestamp=timestamp,
            tool_calls=tool_calls or [],
            tool_results=tool_results or [],
            host=host or "",
            host_turn=_host_turn,
            session_source=_session_source,
            attribution=_attribution,
        )
    except TypeError:
        try:
            _ok = live.enqueue(
                session_id,
                msg_id,
                content,
                role,
                turn_id,
                timestamp=timestamp,
                tool_calls=tool_calls or [],
                tool_results=tool_results or [],
                host=host or "",
                host_turn=_host_turn,
            )
        except TypeError:
            _ok = live.enqueue(
                session_id,
                msg_id,
                content,
                role,
                turn_id,
                timestamp=timestamp,
                tool_calls=tool_calls or [],
                tool_results=tool_results or [],
            )
    if _ok is False:
        if callable(probe):
            try:
                if (
                    probe(
                        session_id,
                        msg_id,
                        host=host,
                        item=item,
                        attribution=_attribution,
                    )
                    == "conflict"
                ):
                    return "conflict"
            except Exception:
                pass
        return "rejected"
    return "accepted"


def enqueue_live_message(
    core: Any,
    session_id: str,
    msg_id: str,
    content: str,
    role: str,
    turn_id: str,
    timestamp: Any = None,
    tool_calls: Any = None,
    tool_results: Any = None,
    host: str = "",
) -> bool:
    """Accept a live message only when its canonical identity is new.

    Thin backward-compatible wrapper over ``core._enqueue_live_message_status``.
    """
    _status = core._enqueue_live_message_status(
        session_id,
        msg_id,
        content,
        role,
        turn_id,
        timestamp=timestamp,
        tool_calls=tool_calls,
        tool_results=tool_results,
        host=host,
    )
    return _status != "rejected"


def event_status_from_receipt(receipt: Any, event_id: str) -> str:
    """Per-event status from a sync_turn receipt (legacy cores -> accepted)."""
    if not isinstance(receipt, dict):
        return "accepted"
    events = receipt.get("events")
    if isinstance(events, dict) and event_id in events:
        value = events[event_id]
        if isinstance(value, str):
            # sync_turn 用 rejected 表示"持久化没接受" -> ACK 里说 retryable
            return "retryable" if value == "rejected" else value
    if receipt.get("ok") is False:
        return "failed"
    return "accepted"


def source_id_from_receipt(receipt: Any, event_id: str) -> str | None:
    """Extract the per-event source_id from a sync_turn receipt when present."""
    if not isinstance(receipt, dict):
        return None
    source_ids = receipt.get("source_ids")
    if isinstance(source_ids, dict):
        value = source_ids.get(event_id)
        if isinstance(value, str) and value:
            return value
    return None
