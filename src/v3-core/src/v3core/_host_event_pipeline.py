# -*- coding: utf-8 -*-
"""Single-pass host-event snapshot classification pipeline for ``V3Core.sync_turn``.

Internal module (stdlib only) that replaces the duplicate pre-scan + main-loop
``classify_host_event`` calls, inline tool-role tuple checks, and inline
``_todo_snapshot_synthetic`` detection in ``V3Core.sync_turn``.

Monkeypatch contract
--------------------
``v3core.host_events.classify_host_event`` and
``v3core.assistant_delivery.write_delivery`` are always resolved through their
module attributes at call time so test spies and monkeypatches continue to work.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from . import assistant_delivery as _assistant_delivery
from . import host_events as _host_events
from .assistant_delivery import DeliveryAccumulator
from .bridge_contract import LEGACY_HOST as _LEGACY_HOST


def is_todo_snapshot_synthetic(msg: Any) -> bool:
    """Return True when ``msg`` is a rolling-compactor synthetic todo snapshot."""
    return isinstance(msg, dict) and msg.get("_todo_snapshot_synthetic") is True


def is_tool_host_event(kind: str, role: str = "") -> bool:
    """Return True for tool rows according to the ``host_events`` contract."""
    if kind == _host_events.HOST_EVENT_NORMAL_TOOL:
        return True
    return (role or "").strip().lower() in _host_events._TOOL_ROLES


@dataclass(frozen=True)
class ClassifiedHostRow:
    """Single classified message row produced by :func:`classify_snapshot`."""

    index: int
    message: dict[str, Any]
    role: str
    content: str
    key: str
    reliable: bool
    cursor_key: str
    kind: str
    row_host: str
    todo_snapshot_synthetic: bool
    session_source: str = ""
    timestamp: Any = None

    @property
    def is_tool(self) -> bool:
        return is_tool_host_event(self.kind, self.role)


@dataclass
class SnapshotClassification:
    """Single-pass classification output and snapshot-level fingerprint inputs."""

    rows: list[ClassifiedHostRow] = field(default_factory=list)
    reliable_fps: set[tuple[str, str, str, str]] = field(default_factory=set)
    reliable_user_fps: set[tuple[str, str, str, str]] = field(default_factory=set)
    reliable_session_fps: set[tuple[str, str, str]] = field(default_factory=set)
    provider_user_ts_epochs: dict[tuple[str, str], list[tuple[float, str]]] = field(default_factory=dict)
    provider_user_digests: dict[tuple[str, str], str] = field(default_factory=dict)
    last_real_user_idx: int = -1


def classify_snapshot(
    messages: Sequence[Any],
    *,
    call_host: str = "",
    legacy_host: str = _LEGACY_HOST,
    stable_message_key: Callable[[dict[str, Any]], tuple[str, bool]] | None = None,
    content_digest: Callable[[str], str] | None = None,
    is_provider_event_key: Callable[[str, bool], bool] | None = None,
    parse_timestamp: Callable[[Any], Any] | None = None,
) -> SnapshotClassification:
    """Classify a message snapshot in a single pass and collect fingerprint inputs.

    Non-dict elements and messages without a stable key are skipped without
    invoking ``v3core.host_events.classify_host_event``. Every valid message
    is classified exactly once.
    """
    if (
        stable_message_key is None
        or content_digest is None
        or is_provider_event_key is None
        or parse_timestamp is None
    ):
        from . import (
            _assistant_content_digest,
            _is_provider_event_key,
            _parse_msg_timestamp,
            _stable_message_key,
        )

        stable_message_key = stable_message_key or _stable_message_key
        content_digest = content_digest or _assistant_content_digest
        is_provider_event_key = is_provider_event_key or _is_provider_event_key
        parse_timestamp = parse_timestamp or _parse_msg_timestamp

    result = SnapshotClassification()
    norm_call_host = str(call_host or "").strip()
    scan_anchor = ""
    scan_user_digest = ""

    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        key, reliable = stable_message_key(msg)
        if not key:
            continue

        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content", ""))
        session_source = str(msg.get("session_source") or msg.get("source") or "").strip()
        row_host = str(msg.get("host") or norm_call_host or legacy_host).strip()
        kind = _host_events.classify_host_event(
            role=role,
            content=content,
            display_kind=msg.get("display_kind"),
            session_source=msg.get("session_source") or msg.get("source"),
            host=row_host,
        )
        cursor_host = str(msg.get("host") or norm_call_host or "").strip()
        cursor_key = (
            f"{cursor_host}|{key}"
            if (cursor_host and cursor_host != legacy_host)
            else key
        )
        parsed_ts = parse_timestamp(msg.get("timestamp"))
        todo_synthetic = is_todo_snapshot_synthetic(msg)

        result.rows.append(
            ClassifiedHostRow(
                index=idx,
                message=msg,
                role=role,
                content=content,
                key=key,
                reliable=reliable,
                cursor_key=cursor_key,
                kind=kind,
                row_host=row_host,
                todo_snapshot_synthetic=todo_synthetic,
                session_source=session_source,
                timestamp=parsed_ts,
            )
        )

        if kind == _host_events.HOST_EVENT_REAL_USER:
            if content.strip():
                scan_anchor = f"u:{key}"
                scan_user_digest = content_digest(content)
                result.last_real_user_idx = idx
                if is_provider_event_key(key, reliable):
                    result.provider_user_digests[(row_host, scan_user_digest)] = key
                    if parsed_ts is not None:
                        result.provider_user_ts_epochs.setdefault(
                            (row_host, scan_user_digest), []
                        ).append((parsed_ts.timestamp(), key))
        elif kind in _assistant_delivery.BOUNDARY_KINDS:
            scan_anchor = f"b:{key}"
            scan_user_digest = ""

        if reliable and role == "assistant" and content.strip():
            digest = content_digest(content)
            result.reliable_fps.add((row_host, scan_anchor, role, digest))
            if scan_user_digest:
                result.reliable_user_fps.add((row_host, scan_user_digest, role, digest))
            result.reliable_session_fps.add((row_host, role, digest))

    return result


__all__ = [
    "ClassifiedHostRow",
    "DeliveryAccumulator",
    "SnapshotClassification",
    "classify_snapshot",
    "is_todo_snapshot_synthetic",
    "is_tool_host_event",
]
