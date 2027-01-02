"""Internal mixin: Turn ingestion, LiveBuffer enqueue, QA pairing, and signal wrappers for V3Core."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .memory_scope import ReadContext

logger = logging.getLogger("v3core")


def _v3core():
    import v3core

    return v3core


@dataclass
class _SyncTurnSnapshotState:
    """Mutable snapshot-local state shared across ``sync_turn`` stages."""

    receipt: dict
    session_turn: str
    prior_seen: set[str]
    session_rel_fps_map: dict
    session_user_fps_map: dict
    session_digest_map: dict
    session_provider_u_ts_map: dict
    session_provider_u_digest_map: dict
    session_fb_fps_map: dict
    known_provider_user_ts_epochs: dict[tuple[str, str], list[tuple[float, str]]]
    known_fallback_fps: dict[tuple[str, str, str, str], str]
    snapshot_reliable_fps: set[tuple[str, str, str, str]]
    snapshot_reliable_user_fps: set[tuple[str, str, str, str]]
    snapshot_reliable_session_fps: set[tuple[str, str, str]]
    snapshot_provider_user_ts_epochs: dict[tuple[str, str], list[tuple[float, str]]]
    snapshot_provider_user_digests: dict[tuple[str, str], str]
    reliable_segment_fps: set[tuple[str, str, str, str]]
    reliable_user_fps: set[tuple[str, str, str, str]]
    reliable_session_fps: set[tuple[str, str, str]]
    provider_user_digests_all: dict[tuple[str, str], str]
    last_real_user_idx: int
    processed_this_call: set[str] = field(default_factory=set)
    processed_attributions: dict[str, tuple[str, str, str]] = field(default_factory=dict)
    source_ingest_failed: bool = False
    struct_anchor: dict | None = None
    struct_boundary: bool = False
    delivery_groups: list = field(default_factory=list)
    open_delivery: Any = None
    snapshot_fallback_fps: dict[tuple[str, str, str, str], str] = field(default_factory=dict)
    promoted_fallback_fps: set[tuple[str, str, str, str]] = field(default_factory=set)
    segment_anchor: str = ""
    segment_user_digest: str = ""
    segment_user_content: str = ""
    segment_is_new_user: bool = False


class _SyncTurnMixin:
    """Turn ingestion, LiveBuffer enqueue, QA pairing, and signal port wrappers for V3Core."""

    def _resolve_msg_trusted_attribution(self, msg: dict) -> tuple[str, str, str]:
        """Return normalized trusted ``(scope, project_id, agent_id)`` for one event.

        Only ``serve.py``'s validated ``_trusted_attribution`` or this Core's
        bound ``ReadContext.from_config(...)`` can grant attribution; request
        fields alone on an unscoped profile stay ``("", "", "")``.
        """
        raw = msg.get("_trusted_attribution") if isinstance(msg, Mapping) else None
        if isinstance(raw, Mapping):
            return (
                str(raw.get("scope") or "").strip().lower(),
                str(raw.get("project_id") or "").strip(),
                str(raw.get("agent_id") or "").strip(),
            )
        cfg = getattr(self, "_config", None) or getattr(self, "config", None)
        configured = ReadContext.from_config(cfg)
        if not configured.project_id and not configured.agent_id:
            return ("", "", "")
        req_scope = str(msg.get("scope") or "").strip().lower() if isinstance(msg, Mapping) else ""
        msg_sid = str(msg.get("session_id") or "").strip() if isinstance(msg, Mapping) else ""
        eff_scope, err = _v3core().resolve_scoped_write_scope(
            cfg, configured, req_scope, session_id=msg_sid
        )
        if err:
            eff_scope, _ = _v3core().resolve_scoped_write_scope(
                cfg, configured, "", session_id=msg_sid
            )
        return (eff_scope, configured.project_id, configured.agent_id)

    def _check_pg_event_attribution_conflict(
        self,
        host: str,
        session_id: str,
        event_id: str,
        attr: tuple[str, str, str],
    ) -> str | None:
        """Check durable PG truth for cross-process scoped attribution conflicts."""
        if not any(attr):
            return None
        pg = getattr(self, "_pg", None)
        if pg is None:
            return None
        host_key = str(host or "").strip() or "legacy"
        try:
            with _v3core()._lease_pg_store(pg) as conn:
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
                    if not _v3core().has_table_scope_columns(cur, "conversation_stream"):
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

    def _enqueue_live_message_status(self, session_id: str, msg_id: str,
                                     content: str, role: str, turn_id: str,
                                     timestamp=None, tool_calls=None,
                                     tool_results=None, host: str = "",
                                     item=None) -> str:
        """Accept a live message and report WHICH state held.

        Returns ``duplicate`` / ``accepted`` / ``conflict`` / ``rejected``.
        """
        live = self.live_buffer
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
                        session_id, msg_id, host=host, item=item,
                        attribution=_attribution,
                    )
                else:
                    _state = probe(
                        session_id, msg_id, host=host,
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
            _pg_state = self._check_pg_event_attribution_conflict(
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
                _marker = checker(session_id, msg_id, content, role, turn_id,
                                  timestamp, tool_calls or [], tool_results or [],
                                  host=host)
            except TypeError:
                try:
                    _marker = checker(session_id, msg_id, content, role, turn_id,
                                      timestamp, tool_calls or [], tool_results or [])
                except Exception:
                    _marker = None
            except Exception:
                _marker = None
            if _marker is True:
                return "duplicate"
        try:
            _ok = live.enqueue(
                session_id, msg_id, content, role, turn_id,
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
                    session_id, msg_id, content, role, turn_id,
                    timestamp=timestamp,
                    tool_calls=tool_calls or [],
                    tool_results=tool_results or [],
                    host=host or "",
                    host_turn=_host_turn,
                )
            except TypeError:
                _ok = live.enqueue(
                    session_id, msg_id, content, role, turn_id,
                    timestamp=timestamp,
                    tool_calls=tool_calls or [],
                    tool_results=tool_results or [],
                )
        if _ok is False:
            if callable(probe):
                try:
                    if probe(session_id, msg_id, host=host, item=item, attribution=_attribution) == "conflict":
                        return "conflict"
                except Exception:
                    pass
            return "rejected"
        return "accepted"

    def _enqueue_live_message(self, session_id: str, msg_id: str,
                              content: str, role: str, turn_id: str,
                              timestamp=None, tool_calls=None,
                              tool_results=None, host: str = ""):
        """Accept a live message only when its canonical identity is new.

        Thin backward-compatible wrapper over
        ``_enqueue_live_message_status`` (True / False as before).
        """
        _status = self._enqueue_live_message_status(
            session_id, msg_id, content, role, turn_id,
            timestamp=timestamp, tool_calls=tool_calls,
            tool_results=tool_results, host=host,
        )
        return _status != "rejected"

    # ── sync_turn stage helpers ──

    @staticmethod
    def _sync_turn_sanitize_messages(messages: list[dict]) -> list[dict]:
        """Stage 1a: Strip recalled-memory anti-echo envelopes before Pass 1/2."""
        from .anti_echo import strip_anti_echo_envelopes, strip_anti_echo_in_value

        sanitized: list[dict] = []
        for raw_m in messages:
            if not isinstance(raw_m, dict):
                sanitized.append(raw_m)
                continue
            clean_m = dict(raw_m)
            if "content" in clean_m and clean_m["content"] is not None:
                clean_c, had_c = strip_anti_echo_envelopes(str(clean_m["content"]))
                if had_c:
                    clean_m["content"] = clean_c
            for tfield in ("tool_calls", "tool_results", "tool_result"):
                if tfield in clean_m and clean_m[tfield]:
                    clean_tv, had_tv = strip_anti_echo_in_value(clean_m[tfield])
                    if had_tv:
                        clean_m[tfield] = clean_tv
            sanitized.append(clean_m)
        return sanitized

    def _sync_turn_init_snapshot_state(
        self,
        session_id: str,
        messages: list[dict],
        call_host: str,
        context: Any,
        receipt: dict,
    ) -> _SyncTurnSnapshotState:
        """Stage 1b: Advance turn counter, freeze delta cursor, and pre-scan snapshot fingerprints."""
        from .bridge_contract import LEGACY_HOST as _BC_LEGACY_HOST
        from .host_events import (
            HOST_EVENT_ASYNC_BOUNDARY,
            HOST_EVENT_NEW_ROOT,
            HOST_EVENT_REAL_USER,
            classify_host_event,
        )

        vc = _v3core()
        with self._qa_lock:
            context.turn += 1
            session_turn = str(context.turn)
            self._get_context_pending(context, call_host)
            prior_seen = set(context.synced_message_ids)

        session_rel_fps_map = getattr(self, "_reliable_assistant_fps", None)
        if not isinstance(session_rel_fps_map, dict):
            session_rel_fps_map = {}
            self._reliable_assistant_fps = session_rel_fps_map
        session_user_fps_map = getattr(self, "_reliable_user_content_fps", None)
        if not isinstance(session_user_fps_map, dict):
            session_user_fps_map = {}
            self._reliable_user_content_fps = session_user_fps_map
        session_digest_map = getattr(self, "_reliable_session_digests", None)
        if not isinstance(session_digest_map, dict):
            session_digest_map = {}
            self._reliable_session_digests = session_digest_map
        session_provider_u_ts_map = getattr(self, "_provider_user_ts_epochs", None)
        if not isinstance(session_provider_u_ts_map, dict):
            session_provider_u_ts_map = {}
            self._provider_user_ts_epochs = session_provider_u_ts_map
        session_provider_u_digest_map = getattr(self, "_provider_user_digests", None)
        if not isinstance(session_provider_u_digest_map, dict):
            session_provider_u_digest_map = {}
            self._provider_user_digests = session_provider_u_digest_map
        session_fb_fps_map = getattr(self, "_fallback_assistant_fps", None)
        if not isinstance(session_fb_fps_map, dict):
            session_fb_fps_map = {}
            self._fallback_assistant_fps = session_fb_fps_map

        with self._qa_lock:
            known_reliable_fps: set[tuple[str, str, str, str]] = set(
                session_rel_fps_map.get(session_id) or ()
            )
            known_reliable_user_fps: set[tuple[str, str, str, str]] = set(
                session_user_fps_map.get(session_id) or ()
            )
            known_reliable_session_fps: set[tuple[str, str, str]] = set(
                session_digest_map.get(session_id) or ()
            )
            known_provider_user_ts_epochs: dict[tuple[str, str], list[tuple[float, str]]] = {
                k: [
                    (float(item[0]), str(item[1] or ""))
                    if isinstance(item, tuple)
                    else (float(item), "")
                    for item in v
                ]
                for k, v in (session_provider_u_ts_map.get(session_id) or {}).items()
            }
            raw_known_pu_dig = session_provider_u_digest_map.get(session_id)
            if isinstance(raw_known_pu_dig, dict):
                known_provider_user_digests: dict[tuple[str, str], str] = dict(raw_known_pu_dig)
            else:
                known_provider_user_digests = {k: "" for k in (raw_known_pu_dig or ())}
            known_fallback_fps: dict[tuple[str, str, str, str], str] = dict(
                session_fb_fps_map.get(session_id) or {}
            )

        snapshot_reliable_fps: set[tuple[str, str, str, str]] = set()
        snapshot_reliable_user_fps: set[tuple[str, str, str, str]] = set()
        snapshot_reliable_session_fps: set[tuple[str, str, str]] = set()
        snapshot_provider_user_ts_epochs: dict[tuple[str, str], list[tuple[float, str]]] = {}
        snapshot_provider_user_digests: dict[tuple[str, str], str] = {}
        scan_anchor = ""
        scan_user_digest = ""
        last_real_user_idx = -1

        for sidx, smsg in enumerate(messages):
            if not isinstance(smsg, dict):
                continue
            srole = str(smsg.get("role", ""))
            skey, srel = vc._stable_message_key(smsg)
            if not skey:
                continue
            scontent = str(smsg.get("content", ""))
            srow_host = str(smsg.get("host") or call_host or _BC_LEGACY_HOST).strip()
            skind = classify_host_event(
                role=srole,
                content=scontent,
                display_kind=smsg.get("display_kind"),
                session_source=smsg.get("session_source") or smsg.get("source"),
                host=srow_host,
            )
            if skind == HOST_EVENT_REAL_USER:
                if scontent.strip():
                    scan_anchor = f"u:{skey}"
                    scan_user_digest = vc._assistant_content_digest(scontent)
                    last_real_user_idx = sidx
                    if vc._is_provider_event_key(skey, srel):
                        su_host = str(smsg.get("host") or call_host or _BC_LEGACY_HOST).strip()
                        snapshot_provider_user_digests[(su_host, scan_user_digest)] = skey
                        su_dt = vc._parse_msg_timestamp(smsg.get("timestamp"))
                        if su_dt is not None:
                            snapshot_provider_user_ts_epochs.setdefault(
                                (su_host, scan_user_digest), []
                            ).append((su_dt.timestamp(), skey))
            elif skind in (HOST_EVENT_ASYNC_BOUNDARY, HOST_EVENT_NEW_ROOT):
                scan_anchor = f"b:{skey}"
                scan_user_digest = ""
            if srel and srole == "assistant" and scontent.strip():
                shost = str(smsg.get("host") or call_host or _BC_LEGACY_HOST).strip()
                sdigest = vc._assistant_content_digest(scontent)
                snapshot_reliable_fps.add((shost, scan_anchor, srole, sdigest))
                if scan_user_digest:
                    snapshot_reliable_user_fps.add((shost, scan_user_digest, srole, sdigest))
                snapshot_reliable_session_fps.add((shost, srole, sdigest))

        return _SyncTurnSnapshotState(
            receipt=receipt,
            session_turn=session_turn,
            prior_seen=prior_seen,
            session_rel_fps_map=session_rel_fps_map,
            session_user_fps_map=session_user_fps_map,
            session_digest_map=session_digest_map,
            session_provider_u_ts_map=session_provider_u_ts_map,
            session_provider_u_digest_map=session_provider_u_digest_map,
            session_fb_fps_map=session_fb_fps_map,
            known_provider_user_ts_epochs=known_provider_user_ts_epochs,
            known_fallback_fps=known_fallback_fps,
            snapshot_reliable_fps=snapshot_reliable_fps,
            snapshot_reliable_user_fps=snapshot_reliable_user_fps,
            snapshot_reliable_session_fps=snapshot_reliable_session_fps,
            snapshot_provider_user_ts_epochs=snapshot_provider_user_ts_epochs,
            snapshot_provider_user_digests=snapshot_provider_user_digests,
            reliable_segment_fps=known_reliable_fps | snapshot_reliable_fps,
            reliable_user_fps=known_reliable_user_fps | snapshot_reliable_user_fps,
            reliable_session_fps=known_reliable_session_fps | snapshot_reliable_session_fps,
            provider_user_digests_all={
                **known_provider_user_digests,
                **snapshot_provider_user_digests,
            },
            last_real_user_idx=last_real_user_idx,
        )

    def _sync_turn_track_real_user(
        self,
        session_id: str,
        msg: dict,
        msg_idx: int,
        key: str,
        reliable: bool,
        cursor_key: str,
        content: str,
        row_host: str,
        state: _SyncTurnSnapshotState,
    ) -> bool:
        """Stage 2a: Resolve REAL_USER anchor and suppress ts/fallback user shadows.

        Returns True when the message was suppressed as a duplicate shadow.
        """
        if not content.strip():
            return False
        vc = _v3core()
        u_digest = vc._assistant_content_digest(content)
        if (
            not vc._is_provider_event_key(key, reliable)
            and cursor_key not in state.prior_seen
            and cursor_key not in state.processed_this_call
        ):
            u_suppressed = False
            u_canonical_id = ""
            u_dt = vc._parse_msg_timestamp(msg.get("timestamp"))
            if key.startswith("ts:") and u_dt is not None:
                u_ep = u_dt.timestamp()
                ep_key = (row_host, u_digest)
                for cand_ep, cand_eid in reversed((
                    *state.known_provider_user_ts_epochs.get(ep_key, ()),
                    *state.snapshot_provider_user_ts_epochs.get(ep_key, ()),
                )):
                    if abs(cand_ep - u_ep) <= 0.01:
                        u_suppressed = True
                        u_canonical_id = str(cand_eid or "").strip()
                        break
                if not u_suppressed:
                    pg_chk = getattr(self, "_pg", None) or getattr(self, "pg", None)
                    if pg_chk is not None:
                        find_u_fn = getattr(pg_chk, "find_reliable_user_event_id", None)
                        if callable(find_u_fn):
                            try:
                                found_u_eid = find_u_fn(
                                    session_id,
                                    content,
                                    host=row_host,
                                    timestamp=u_dt,
                                )
                                found_u_eid_str = str(found_u_eid or "").strip()
                                if found_u_eid_str:
                                    u_suppressed = True
                                    u_canonical_id = found_u_eid_str
                                    state.snapshot_provider_user_ts_epochs.setdefault(
                                        ep_key, []
                                    ).append((u_ep, u_canonical_id))
                                    state.snapshot_provider_user_digests[ep_key] = u_canonical_id
                                    state.provider_user_digests_all[ep_key] = u_canonical_id
                            except Exception:
                                u_suppressed = False
                                u_canonical_id = ""
                        elif callable(getattr(pg_chk, "has_reliable_user_message", None)):
                            try:
                                u_suppressed = bool(
                                    pg_chk.has_reliable_user_message(
                                        session_id,
                                        content,
                                        host=row_host,
                                        timestamp=u_dt,
                                    )
                                )
                            except Exception:
                                u_suppressed = False
            elif not reliable and msg_idx < state.last_real_user_idx:
                dig_key = (row_host, u_digest)
                if dig_key in state.provider_user_digests_all:
                    u_suppressed = True
                    u_canonical_id = str(state.provider_user_digests_all.get(dig_key) or "").strip()
                if not u_suppressed:
                    pg_chk = getattr(self, "_pg", None) or getattr(self, "pg", None)
                    if pg_chk is not None:
                        find_u_fn = getattr(pg_chk, "find_reliable_user_event_id", None)
                        if callable(find_u_fn):
                            try:
                                found_u_eid = find_u_fn(
                                    session_id,
                                    content,
                                    host=row_host,
                                    timestamp=None,
                                )
                                found_u_eid_str = str(found_u_eid or "").strip()
                                if found_u_eid_str:
                                    u_suppressed = True
                                    u_canonical_id = found_u_eid_str
                                    state.snapshot_provider_user_digests[dig_key] = u_canonical_id
                                    state.provider_user_digests_all[dig_key] = u_canonical_id
                            except Exception:
                                u_suppressed = False
                                u_canonical_id = ""
                        elif callable(getattr(pg_chk, "has_reliable_user_message", None)):
                            try:
                                u_suppressed = bool(
                                    pg_chk.has_reliable_user_message(
                                        session_id,
                                        content,
                                        host=row_host,
                                        timestamp=None,
                                    )
                                )
                            except Exception:
                                u_suppressed = False
            if u_suppressed:
                resolved_anchor_id = u_canonical_id or key
                state.struct_anchor = {
                    "msg_id": resolved_anchor_id,
                    "turn": str(msg.get("turn_id") or ""),
                }
                state.struct_boundary = False
                state.segment_anchor = f"u:{resolved_anchor_id}"
                state.segment_user_digest = u_digest
                state.segment_user_content = content
                state.segment_is_new_user = False
                if state.open_delivery is not None and state.open_delivery.event_ids:
                    state.delivery_groups.append(state.open_delivery)
                state.open_delivery = None
                u_attr = self._resolve_msg_trusted_attribution(msg)
                state.receipt["duplicate"].append(key)
                state.receipt["events"][key] = "duplicate"
                state.processed_this_call.add(cursor_key)
                state.processed_attributions[cursor_key] = u_attr
                return True

        anchor_msg_id = key
        if not vc._is_provider_event_key(key, reliable):
            u_dt_seen = vc._parse_msg_timestamp(msg.get("timestamp"))
            if key.startswith("ts:") and u_dt_seen is not None:
                u_ep_seen = u_dt_seen.timestamp()
                ep_key_seen = (row_host, u_digest)
                for cand_ep, cand_eid in reversed((
                    *state.known_provider_user_ts_epochs.get(ep_key_seen, ()),
                    *state.snapshot_provider_user_ts_epochs.get(ep_key_seen, ()),
                )):
                    if abs(cand_ep - u_ep_seen) <= 0.01:
                        cand_eid_str = str(cand_eid or "").strip()
                        if cand_eid_str:
                            anchor_msg_id = cand_eid_str
                        break
            elif not reliable and msg_idx < state.last_real_user_idx:
                cand_eid_str = str(
                    state.provider_user_digests_all.get((row_host, u_digest)) or ""
                ).strip()
                if cand_eid_str:
                    anchor_msg_id = cand_eid_str
        state.struct_anchor = {
            "msg_id": anchor_msg_id,
            "turn": str(msg.get("turn_id") or ""),
        }
        state.struct_boundary = False
        state.segment_anchor = f"u:{anchor_msg_id}"
        state.segment_user_digest = u_digest
        state.segment_user_content = content
        state.segment_is_new_user = (
            cursor_key not in state.prior_seen and cursor_key not in state.processed_this_call
        )
        return False

    def _sync_turn_suppress_fallback_assistant(
        self,
        session_id: str,
        msg: dict,
        msg_idx: int,
        key: str,
        cursor_key: str,
        role: str,
        content: str,
        row_host: str,
        state: _SyncTurnSnapshotState,
    ) -> bool:
        """Stage 2b: Suppress unreliable fallback assistant rows shadowed by reliable ones."""
        vc = _v3core()
        fb_digest = vc._assistant_content_digest(content)
        fb_suppressed = (
            (row_host, state.segment_anchor, role, fb_digest) in state.reliable_segment_fps
            or (
                bool(state.segment_user_digest)
                and (row_host, state.segment_user_digest, role, fb_digest) in state.reliable_user_fps
            )
            or (
                not state.segment_is_new_user
                and (row_host, role, fb_digest) in state.reliable_session_fps
            )
        )
        if not fb_suppressed and (not state.segment_is_new_user or msg_idx < state.last_real_user_idx):
            pg_chk = getattr(self, "_pg", None) or getattr(self, "pg", None)
            if pg_chk is not None and callable(getattr(pg_chk, "has_reliable_assistant_content", None)):
                chk_uid = state.segment_anchor[2:] if state.segment_anchor.startswith("u:") else ""
                try:
                    fb_suppressed = bool(
                        pg_chk.has_reliable_assistant_content(
                            session_id,
                            content,
                            host=row_host,
                            anchor_user_event_id=chk_uid,
                            anchor_user_content=state.segment_user_content,
                        )
                    )
                except Exception:
                    fb_suppressed = False
        if fb_suppressed:
            fb_attr = self._resolve_msg_trusted_attribution(msg)
            state.receipt["duplicate"].append(key)
            state.receipt["events"][key] = "duplicate"
            state.processed_this_call.add(cursor_key)
            state.processed_attributions[cursor_key] = fb_attr
            return True
        return False

    def _sync_turn_try_promote_fallback_assistant(
        self,
        session_id: str,
        context: Any,
        msg: dict,
        key: str,
        cursor_key: str,
        role: str,
        content: str,
        row_host: str,
        msg_attr: tuple[str, str, str],
        state: _SyncTurnSnapshotState,
    ) -> bool:
        """Stage 2c: Promote an earlier fallback assistant event to its canonical reliable key."""
        vc = _v3core()
        rel_digest = vc._assistant_content_digest(content)
        rel_fp_key = (row_host, state.segment_anchor, role, rel_digest)
        prior_fb_key = (
            state.known_fallback_fps.get(rel_fp_key)
            or state.snapshot_fallback_fps.get(rel_fp_key)
        )
        anchor_uid = state.segment_anchor[2:] if state.segment_anchor.startswith("u:") else ""
        cand_fb_keys: list[str] = []
        if prior_fb_key:
            cand_fb_keys.append(prior_fb_key)
        elif anchor_uid:
            raw_h = hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()
            cand_fb_keys.append(f"fb:assistant|{raw_h}")
            if content != content.strip():
                cand_fb_keys.append(f"fb:assistant|{rel_digest}")
        promoted_fb_key = ""
        rel_ts = vc._parse_msg_timestamp(msg.get("timestamp"))
        lb = getattr(self, "_live_buffer", None)
        for cfb in cand_fb_keys:
            if lb is not None and callable(getattr(lb, "promote_pending_event_id", None)):
                try:
                    if lb.promote_pending_event_id(
                        session_id,
                        cfb,
                        key,
                        host=row_host,
                        timestamp=rel_ts,
                    ):
                        promoted_fb_key = cfb
                        break
                except Exception:
                    pass
            pg_target = getattr(self, "_pg", None) or getattr(self, "pg", None)
            if pg_target is not None and callable(getattr(pg_target, "promote_fallback_event_id", None)):
                try:
                    if pg_target.promote_fallback_event_id(
                        session_id,
                        cfb,
                        key,
                        host=row_host,
                        anchor_user_event_id=anchor_uid,
                        timestamp=rel_ts,
                    ):
                        promoted_fb_key = cfb
                        break
                except Exception:
                    pass
        if not (promoted_fb_key or prior_fb_key):
            return False

        matched_fb = promoted_fb_key or prior_fb_key
        with self._qa_lock:
            p_cur = self._get_context_pending(context, row_host)
            if isinstance(p_cur, dict):
                m_ids = p_cur.get("a_event_ids")
                if isinstance(m_ids, list) and matched_fb in m_ids:
                    m_ids[m_ids.index(matched_fb)] = key
        if state.open_delivery is not None and matched_fb in state.open_delivery.event_ids:
            d_idx = state.open_delivery.event_ids.index(matched_fb)
            state.open_delivery.event_ids[d_idx] = key
            if d_idx < len(state.open_delivery.segments) and state.open_delivery.segments[d_idx][0] == matched_fb:
                state.open_delivery.segments[d_idx] = (key, state.open_delivery.segments[d_idx][1])
        state.receipt["duplicate"].append(key)
        state.receipt["events"][key] = "duplicate"
        state.processed_this_call.add(cursor_key)
        state.processed_attributions[cursor_key] = msg_attr
        state.snapshot_reliable_fps.add(rel_fp_key)
        if state.segment_user_digest:
            state.snapshot_reliable_user_fps.add((row_host, state.segment_user_digest, role, rel_digest))
        state.snapshot_reliable_session_fps.add((row_host, role, rel_digest))
        state.promoted_fallback_fps.add(rel_fp_key)
        state.snapshot_fallback_fps.pop(rel_fp_key, None)
        return True

    def _sync_turn_classify_and_track_message(
        self,
        session_id: str,
        context: Any,
        msg: dict,
        msg_idx: int,
        key: str,
        reliable: bool,
        cursor_key: str,
        role: str,
        content: str,
        row_host: str,
        state: _SyncTurnSnapshotState,
    ) -> tuple[str, tuple[str, str, str], bool]:
        """Stage 2: Per-message structural classification, delivery grouping, and attribution check.

        Returns ``(kind, msg_attr, already_handled)``.
        """
        from . import assistant_delivery as _assistant_delivery
        from .host_events import (
            HOST_EVENT_ASYNC_BOUNDARY,
            HOST_EVENT_NEW_ROOT,
            HOST_EVENT_NORMAL_ASSISTANT,
            HOST_EVENT_REAL_USER,
            classify_host_event,
        )

        vc = _v3core()
        kind = classify_host_event(
            role=role,
            content=content,
            display_kind=msg.get("display_kind"),
            session_source=msg.get("session_source") or msg.get("source"),
            host=row_host,
        )
        if kind == HOST_EVENT_REAL_USER:
            if self._sync_turn_track_real_user(
                session_id, msg, msg_idx, key, reliable, cursor_key, content, row_host, state
            ):
                return (kind, ("", "", ""), True)
        elif kind in (HOST_EVENT_ASYNC_BOUNDARY, HOST_EVENT_NEW_ROOT):
            state.struct_boundary = True
            state.segment_anchor = f"b:{key}"
            state.segment_user_digest = ""
            state.segment_user_content = ""
            state.segment_is_new_user = False

        if not reliable and role == "assistant" and content.strip():
            if self._sync_turn_suppress_fallback_assistant(
                session_id, msg, msg_idx, key, cursor_key, role, content, row_host, state
            ):
                return (kind, ("", "", ""), True)

        if kind in (HOST_EVENT_ASYNC_BOUNDARY, HOST_EVENT_NEW_ROOT):
            if state.open_delivery is not None and state.open_delivery.event_ids:
                state.delivery_groups.append(state.open_delivery)
            state.open_delivery = _assistant_delivery.DeliveryGroup(
                trigger_event_id=key,
                trigger_kind=kind,
                host=row_host,
                session_id=session_id,
                started_at=vc._parse_msg_timestamp(msg.get("timestamp")),
            )
        elif kind == HOST_EVENT_REAL_USER:
            if state.open_delivery is not None and state.open_delivery.event_ids:
                state.delivery_groups.append(state.open_delivery)
            state.open_delivery = None
        elif kind == HOST_EVENT_NORMAL_ASSISTANT and state.open_delivery is not None:
            if content.strip():
                state.open_delivery.event_ids.append(key)
                state.open_delivery.segments.append((key, content))
                state.open_delivery.content = (
                    f"{state.open_delivery.content}\n{content}"
                    if state.open_delivery.content else content
                )

        msg_attr = self._resolve_msg_trusted_attribution(msg)
        if cursor_key in state.prior_seen or cursor_key in state.processed_this_call:
            prev_attr = state.processed_attributions.get(
                cursor_key,
                getattr(context, "synced_message_attributions", {}).get(cursor_key, ("", "", "")),
            )
            if msg_attr != prev_attr:
                state.source_ingest_failed = True
                state.receipt["ok"] = False
                state.receipt["conflict"].append(key)
                state.receipt["events"][key] = "conflict"
                return (kind, msg_attr, True)
            state.receipt["duplicate"].append(key)
            state.receipt["events"][key] = "duplicate"
            state.processed_this_call.add(cursor_key)
            state.processed_attributions[cursor_key] = msg_attr
            return (kind, msg_attr, True)

        if (
            reliable
            and role == "assistant"
            and content.strip()
            and kind == HOST_EVENT_NORMAL_ASSISTANT
        ):
            if self._sync_turn_try_promote_fallback_assistant(
                session_id, context, msg, key, cursor_key, role, content, row_host, msg_attr, state
            ):
                return (kind, msg_attr, True)

        state.processed_attributions[cursor_key] = msg_attr
        return (kind, msg_attr, False)

    def _sync_turn_handle_boundary(
        self,
        session_id: str,
        context: Any,
        msg: dict,
        key: str,
        cursor_key: str,
        row_host: str,
        call_host: str,
        kind: str,
        content: str,
        msg_session_source: str,
        msg_attr: tuple[str, str, str],
        state: _SyncTurnSnapshotState,
    ) -> None:
        """Stage 3a: Close previous pending QA and durably enqueue an autonomous boundary."""
        from . import assistant_delivery as _assistant_delivery

        vc = _v3core()
        b_host = str(msg.get("host") or call_host or "").strip()
        with self._qa_lock:
            b_pending = self._get_context_pending(context, b_host)
        if b_pending is not None and b_pending.get("q"):
            if not b_pending.get("a"):
                state.receipt["incomplete"].append(b_pending.get("q_msg_id") or "")
            else:
                try:
                    self._submit_flush(session_id, b_pending)
                except Exception as e_boundary:
                    logger.warning(
                        "sync_turn autonomous-boundary flush 失败 (不阻塞): %s",
                        vc._safe_err(e_boundary),
                    )
        with self._qa_lock:
            self._set_context_pending(context, b_host, None)

        b_ts = vc._parse_msg_timestamp(msg.get("timestamp"))
        b_role = _assistant_delivery.host_event_role(kind)
        b_item = (
            session_id, key, content, b_role, state.session_turn,
            b_ts, [], [], row_host,
            str(msg.get("turn_id") or ""),
            msg_session_source, msg_attr,
        )
        try:
            b_status = self._enqueue_live_message_status(
                session_id, key, content, b_role, state.session_turn,
                timestamp=b_ts, tool_calls=[], tool_results=[],
                host=row_host, item=b_item,
            )
        except Exception as e_b_src:
            logger.warning(
                "sync_turn boundary source enqueue 失败 (不阻塞): %s",
                vc._safe_err(e_b_src)[:120],
            )
            b_status = "rejected"
        state.receipt["events"][key] = b_status
        if b_status == "conflict":
            state.source_ingest_failed = True
            state.receipt["ok"] = False
            state.receipt["conflict"].append(key)
            return
        if b_status == "rejected":
            state.source_ingest_failed = True
            state.receipt["ok"] = False
            state.receipt["rejected"].append(key)
            return
        if b_status == "duplicate":
            state.receipt["duplicate"].append(key)
        else:
            state.receipt["accepted"].append(key)
        state.processed_this_call.add(cursor_key)
        state.processed_attributions[cursor_key] = msg_attr

    def _sync_turn_enqueue_and_pair_user(
        self,
        session_id: str,
        context: Any,
        msg: dict,
        msg_id: str,
        cursor_key: str,
        content: str,
        role: str,
        msg_ts: Any,
        msg_tools: list,
        msg_tool_results: list,
        msg_host: str,
        call_host: str,
        msg_item: tuple,
        msg_attr: tuple[str, str, str],
        state: _SyncTurnSnapshotState,
    ) -> None:
        """Stage 3b: Enqueue user message to LiveBuffer, flush prior pending QA, and open new QA."""
        from .host_events import extract_oob_payload

        vc = _v3core()
        q_text = extract_oob_payload(content) or content
        status = self._enqueue_live_message_status(
            session_id, msg_id, content, role, state.session_turn,
            timestamp=msg_ts, tool_calls=msg_tools,
            tool_results=msg_tool_results, host=msg_host,
            item=msg_item,
        )
        state.receipt["events"][msg_id] = status
        if status == "conflict":
            state.source_ingest_failed = True
            state.receipt["ok"] = False
            state.receipt["conflict"].append(msg_id)
            return
        if status == "rejected":
            state.source_ingest_failed = True
            state.receipt["ok"] = False
            state.receipt["rejected"].append(msg_id)
            return
        if status == "duplicate":
            state.receipt["duplicate"].append(msg_id)
            state.processed_this_call.add(cursor_key)
            state.processed_attributions[cursor_key] = msg_attr
            return
        state.receipt["accepted"].append(msg_id)

        p_host = msg_host or call_host
        with self._qa_lock:
            pending = self._get_context_pending(context, p_host)
        if pending is not None and pending.get("q"):
            if not pending.get("a"):
                state.receipt["incomplete"].append(pending.get("q_msg_id") or "")
            try:
                self._submit_flush(session_id, pending)
            except Exception as e:
                err_msg = vc._safe_err(e)
                logger.warning("sync_turn flush pending 失败 (不阻塞): %s", err_msg)
                try:
                    from .config import _resolve_data_dir

                    lost_dir = str(_resolve_data_dir(self._config) / "j" / "_pending_lost")
                    os.makedirs(lost_dir, exist_ok=True)
                    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                    fname = f"{session_id[:12]}_{ts_str}.json"
                    dump = {
                        "session_id": session_id,
                        "failed_at": ts_str,
                        "error": err_msg,
                        "pending": pending,
                    }
                    with open(os.path.join(lost_dir, fname), "w", encoding="utf-8") as f:
                        json.dump(dump, f, ensure_ascii=False, indent=2)
                except Exception:
                    pass

        pending = {
            "q": q_text,
            "a": "",
            "q_msg_id": msg_id,
            "q_turn": state.session_turn,
            "q_event_turn": str(msg.get("turn_id") or ""),
            "host": msg_host,
            "q_ts": datetime.now(timezone.utc),
            "tool_calls": [],
            "tool_results": [],
            "a_event_ids": [],
        }
        if any(msg_attr):
            pending["attribution"] = {
                "scope": msg_attr[0],
                "project_id": msg_attr[1],
                "agent_id": msg_attr[2],
            }
        try:
            state.receipt["source_ids"][msg_id] = self._qa_source_id(
                session_id, state.session_turn, msg_id, host=msg_host
            )
        except Exception:
            pass
        with self._qa_lock:
            self._set_context_pending(context, p_host, pending)
        state.processed_this_call.add(cursor_key)
        state.processed_attributions[cursor_key] = msg_attr

    def _sync_turn_enqueue_and_pair_assistant(
        self,
        session_id: str,
        context: Any,
        msg: dict,
        msg_id: str,
        reliable: bool,
        cursor_key: str,
        content: str,
        role: str,
        msg_ts: Any,
        msg_tools: list,
        msg_tool_results: list,
        msg_host: str,
        row_host: str,
        call_host: str,
        msg_item: tuple,
        msg_attr: tuple[str, str, str],
        state: _SyncTurnSnapshotState,
    ) -> None:
        """Stage 3c: Enqueue assistant message to LiveBuffer and pair in-place or via late derivation."""
        from .bridge_contract import LEGACY_HOST as _BC_LEGACY_HOST
        from .bridge_contract import qa_pairing_decision as _qa_pairing_decision

        vc = _v3core()
        status = self._enqueue_live_message_status(
            session_id, msg_id, content, role, state.session_turn,
            timestamp=msg_ts, tool_calls=msg_tools,
            tool_results=msg_tool_results, host=msg_host,
            item=msg_item,
        )
        state.receipt["events"][msg_id] = status
        if status == "conflict":
            state.source_ingest_failed = True
            state.receipt["ok"] = False
            state.receipt["conflict"].append(msg_id)
            return
        if status == "rejected":
            state.source_ingest_failed = True
            state.receipt["ok"] = False
            state.receipt["rejected"].append(msg_id)
            return
        if not reliable and content.strip():
            state.snapshot_fallback_fps[
                (row_host, state.segment_anchor, role, vc._assistant_content_digest(content))
            ] = msg_id
        is_dup = (status == "duplicate")

        late_recovery_host = bool(msg_host) and msg_host != _BC_LEGACY_HOST
        if not late_recovery_host:
            if is_dup:
                state.receipt["duplicate"].append(msg_id)
                state.processed_this_call.add(cursor_key)
                return
            state.receipt["accepted"].append(msg_id)
            p_host = msg_host or call_host
            hold_orphan = False
            no_pending = False
            with self._qa_lock:
                pending = self._get_context_pending(context, p_host)
                pairing = _qa_pairing_decision(
                    role="assistant",
                    event_turn_id=msg.get("turn_id"),
                    pending_turn_id=(pending or {}).get("q_event_turn") if isinstance(pending, dict) else None,
                    pending_has_answer=bool((pending or {}).get("a")) if isinstance(pending, dict) else False,
                    pending_has_question=bool((pending or {}).get("q")) if isinstance(pending, dict) else False,
                )
                if pairing == "hold_orphan":
                    hold_orphan = True
                elif pending is None:
                    no_pending = True
                elif isinstance(pending, dict) and any(pending.get("attribution") or ()) and (
                    msg_attr != (
                        str((pending.get("attribution") or {}).get("scope") or "").strip().lower(),
                        str((pending.get("attribution") or {}).get("project_id") or "").strip(),
                        str((pending.get("attribution") or {}).get("agent_id") or "").strip(),
                    )
                ):
                    hold_orphan = True
                else:
                    if pending["a"]:
                        pending["a"] += "\n" + content
                    else:
                        pending["a"] = content
                    tc = msg.get("tool_calls") or []
                    if isinstance(tc, list) and tc:
                        pending["tool_calls"].extend(tc)
            if hold_orphan:
                state.receipt["held"].append(msg_id)
                state.processed_this_call.add(cursor_key)
                return
            if no_pending:
                state.processed_this_call.add(cursor_key)
                return
            state.processed_this_call.add(cursor_key)
            return

        if is_dup:
            state.receipt["duplicate"].append(msg_id)
        else:
            state.receipt["accepted"].append(msg_id)
        p_host = msg_host or call_host
        handled_append = False
        append_status = "applied"
        with self._qa_lock:
            pending = self._get_context_pending(context, p_host)
            pairing = _qa_pairing_decision(
                role="assistant",
                event_turn_id=msg.get("turn_id"),
                pending_turn_id=(pending or {}).get("q_event_turn") if isinstance(pending, dict) else None,
                pending_has_answer=bool((pending or {}).get("a")) if isinstance(pending, dict) else False,
                pending_has_question=bool((pending or {}).get("q")) if isinstance(pending, dict) else False,
            )
            anchor_ok = (
                not state.struct_boundary
                and (
                    not state.struct_anchor
                    or not isinstance(pending, dict)
                    or not pending.get("q_msg_id")
                    or state.struct_anchor.get("msg_id") == pending.get("q_msg_id")
                )
            )
            if pairing == "append" and anchor_ok and pending is not None and (
                not (isinstance(pending, dict) and pending.get("attribution"))
                or msg_attr == (
                    str((pending.get("attribution") or {}).get("scope") or "").strip().lower(),
                    str((pending.get("attribution") or {}).get("project_id") or "").strip(),
                    str((pending.get("attribution") or {}).get("agent_id") or "").strip(),
                )
            ):
                members = pending.get("a_event_ids")
                if not isinstance(members, list):
                    members = []
                    pending["a_event_ids"] = members
                if is_dup and msg_id in members:
                    append_status = "already_merged"
                elif (
                    pending.get("a")
                    and any(str(m).startswith("fb:assistant|") for m in members)
                    and content.strip() == str(pending.get("a") or "").strip()
                ):
                    for mi, mv in enumerate(members):
                        if str(mv).startswith("fb:assistant|"):
                            members[mi] = msg_id
                            break
                    append_status = "already_merged"
                else:
                    if pending.get("a"):
                        pending["a"] += "\n" + content
                    else:
                        pending["a"] = content
                    tc = msg.get("tool_calls") or []
                    if isinstance(tc, list) and tc:
                        pending["tool_calls"].extend(tc)
                    if msg_id not in members:
                        members.append(msg_id)
                handled_append = True
        if handled_append:
            state.receipt.setdefault("derivation", {})[msg_id] = append_status
            state.processed_this_call.add(cursor_key)
            return

        late_status = None
        if msg.get("turn_id"):
            try:
                late_status = self._resolve_late_assistant_derivation(
                    session_id=session_id, host=msg_host, msg_id=msg_id,
                    content=content, event_turn=msg.get("turn_id"),
                    timestamp=msg_ts,
                )
            except Exception as e_late:
                logger.warning(
                    "sync_turn late derivation 失败 (非阻塞): %s",
                    vc._safe_err(e_late)[:120],
                )
                late_status = None
        if not late_status and state.struct_anchor and not state.struct_boundary:
            try:
                late_status = self._resolve_late_assistant_derivation(
                    session_id=session_id, host=msg_host, msg_id=msg_id,
                    content=content, event_turn=msg.get("turn_id"),
                    timestamp=msg_ts,
                    anchor_event_id=state.struct_anchor.get("msg_id") or "",
                )
            except Exception as e_struct:
                logger.warning(
                    "sync_turn structural continuation 失败 (非阻塞): %s",
                    vc._safe_err(e_struct)[:120],
                )
                late_status = None
        if late_status:
            state.receipt.setdefault("derivation", {})[msg_id] = late_status
            state.processed_this_call.add(cursor_key)
            return
        if pairing == "hold_orphan":
            state.receipt["held"].append(msg_id)
        state.processed_this_call.add(cursor_key)

    def _sync_turn_enqueue_other_role(
        self,
        session_id: str,
        msg_id: str,
        reliable: bool,
        cursor_key: str,
        content: str,
        role: str,
        msg_ts: Any,
        msg_tools: list,
        msg_tool_results: list,
        msg_host: str,
        row_host: str,
        msg_item: tuple,
        msg_attr: tuple[str, str, str],
        state: _SyncTurnSnapshotState,
    ) -> None:
        """Stage 3d: Enqueue non-user/non-assistant live message to LiveBuffer."""
        vc = _v3core()
        status = self._enqueue_live_message_status(
            session_id, msg_id, content, role, state.session_turn,
            timestamp=msg_ts, tool_calls=msg_tools,
            tool_results=msg_tool_results, host=msg_host,
            item=msg_item,
        )
        state.receipt["events"][msg_id] = status
        if status == "conflict":
            state.source_ingest_failed = True
            state.receipt["ok"] = False
            state.receipt["conflict"].append(msg_id)
            return
        if status == "rejected":
            state.source_ingest_failed = True
            state.receipt["ok"] = False
            state.receipt["rejected"].append(msg_id)
            return
        if status == "duplicate":
            state.receipt["duplicate"].append(msg_id)
        else:
            state.receipt["accepted"].append(msg_id)
        if not reliable and content.strip():
            state.snapshot_fallback_fps[
                (row_host, state.segment_anchor, role, vc._assistant_content_digest(content))
            ] = msg_id
        state.processed_this_call.add(cursor_key)
        state.processed_attributions[cursor_key] = msg_attr

    def _sync_turn_commit_snapshot(
        self,
        session_id: str,
        context: Any,
        messages: list[dict],
        state: _SyncTurnSnapshotState,
    ) -> None:
        """Stage 4: Commit delta cursor, persist autonomous deliveries, reset watchdog, trigger observer."""
        from . import assistant_delivery as _assistant_delivery

        vc = _v3core()
        # End-of-snapshot cursor commit (A): ONLY now do we advance the
        # authoritative delta cursor.  Until this point, ``prior_seen``
        # is what the algorithm consults for "already accepted".
        with self._qa_lock:
            context.synced_message_ids.update(state.processed_this_call)
            if hasattr(context, "synced_message_attributions"):
                for ck in state.processed_this_call:
                    if ck in state.processed_attributions:
                        context.synced_message_attributions[ck] = state.processed_attributions[ck]
            if state.snapshot_reliable_fps:
                cur_fps = state.session_rel_fps_map.setdefault(session_id, set())
                if len(cur_fps) > 512:
                    cur_fps.clear()
                cur_fps.update(state.snapshot_reliable_fps)
            if state.snapshot_reliable_user_fps:
                cur_ufps = state.session_user_fps_map.setdefault(session_id, set())
                if len(cur_ufps) > 512:
                    cur_ufps.clear()
                cur_ufps.update(state.snapshot_reliable_user_fps)
            if state.snapshot_reliable_session_fps:
                cur_sfps = state.session_digest_map.setdefault(session_id, set())
                if len(cur_sfps) > 512:
                    cur_sfps.clear()
                cur_sfps.update(state.snapshot_reliable_session_fps)
            if state.snapshot_provider_user_ts_epochs:
                cur_pu_ts = state.session_provider_u_ts_map.setdefault(session_id, {})
                if len(cur_pu_ts) > 512:
                    cur_pu_ts.clear()
                for pu_k, pu_entries in state.snapshot_provider_user_ts_epochs.items():
                    dst_entries = cur_pu_ts.setdefault(pu_k, [])
                    for pu_ep, pu_eid in pu_entries:
                        matched_idx = next(
                            (
                                i
                                for i, item in enumerate(dst_entries)
                                if abs((float(item[0]) if isinstance(item, tuple) else float(item)) - pu_ep) <= 0.01
                            ),
                            None,
                        )
                        if matched_idx is None:
                            dst_entries.append((pu_ep, pu_eid))
                        elif pu_eid:
                            dst_entries[matched_idx] = (pu_ep, pu_eid)
                    if len(dst_entries) > 32:
                        cur_pu_ts[pu_k] = dst_entries[-32:]
            if state.snapshot_provider_user_digests:
                cur_pu_dig = state.session_provider_u_digest_map.get(session_id)
                if not isinstance(cur_pu_dig, dict):
                    cur_pu_dig = {}
                    state.session_provider_u_digest_map[session_id] = cur_pu_dig
                if len(cur_pu_dig) > 512:
                    cur_pu_dig.clear()
                cur_pu_dig.update(state.snapshot_provider_user_digests)
            if state.snapshot_fallback_fps or state.promoted_fallback_fps:
                cur_fb_fps = state.session_fb_fps_map.setdefault(session_id, {})
                if len(cur_fb_fps) > 512:
                    cur_fb_fps.clear()
                cur_fb_fps.update(state.snapshot_fallback_fps)
                for pfp in state.promoted_fallback_fps:
                    cur_fb_fps.pop(pfp, None)

        # ── P0-C2: persist derived autonomous deliveries (idempotent) ──
        try:
            if state.open_delivery is not None and state.open_delivery.event_ids:
                state.delivery_groups.append(state.open_delivery)
            if state.delivery_groups and not state.source_ingest_failed:
                delivery_pg = self._pg or self.pg
                delivery_embed_cfg = vc.safe_embed_cfg(self._config) if self._config else None
                for dg in state.delivery_groups:
                    try:
                        _assistant_delivery.write_delivery(
                            delivery_pg, dg, strict=True, embed_cfg=delivery_embed_cfg
                        )
                    except Exception as e_del:
                        logger.warning(
                            "sync_turn delivery write 失败 (非阻塞): %s",
                            vc._safe_err(e_del)[:120],
                        )
        except Exception as e_delivery:
            logger.warning(
                "sync_turn delivery derivation failed (non-blocking): %s",
                vc._safe_err(e_delivery)[:120],
            )

        if not state.source_ingest_failed:
            context.synced_count = len(messages)
        context.checkpoint_count += 1

        # ── watchdog timer: 60s 自动排空 pending QA ──
        try:
            if self._qa_flush_timer:
                self._qa_flush_timer.cancel()
            self._qa_flush_timer = threading.Timer(60.0, self._flush_all_pending_qa)
            self._qa_flush_timer.daemon = True
            self._qa_flush_timer.start()
        except Exception:
            pass

        # ── 观察者触发链 (P1: sync_turn 末尾旁路检查 — 四信号触发, 失败不阻塞热路径) ──
        try:
            on_topics_commit = self._notify_topic_recall_invalidation
            runtime = getattr(self, "_runtime", None)
            observer_service = getattr(runtime, "observer_service", None)
            if observer_service is not None:
                observer_service.trigger(
                    config=self._config,
                    on_topics_commit=on_topics_commit,
                )
            else:
                from .observer import maybe_observe

                if self._pg_pool is not None:
                    maybe_observe(
                        self._config,
                        pool=self._pg_pool,
                        on_topics_commit=on_topics_commit,
                    )
                else:
                    maybe_observe(self._config, on_topics_commit=on_topics_commit)
        except Exception:
            pass

    def sync_turn(self, session_id: str, messages: list[dict] | None = None,
                   host: str | None = None) -> dict | None:
        # B01: returns a per-event receipt so the transport layer can ACK
        # truthfully.  Legacy callers that ignore the return value are
        # unaffected (previously returned None).
        """每轮 turn 调用 — 入队 live buffer + 就地 QA 配对 + 写 qa_pairs

        Phase v4 改造:
          - 沿用原逻辑: enqueue 到 live_buffer (写 v3_messages)
          - 新增: 就地追踪 user→assistant 配对, 当新 user 消息到达时
                  flush 上一个 QA 对 (算 embedding + 写 qa_pairs)
          - 不依赖 mapper cron (mapper 仍可做历史积压回填, 走 ON CONFLICT DO NOTHING)

        状态:
          - _pending_qa[session_id] = {
                "q": str, "a": str,
                "q_msg_id": str, "q_turn": str, "q_ts": datetime,
                "tool_calls": list, "tool_results": list
            }

        配对规则:
          - role=user: 触发 flush (上回合配对) → reset pending → 存新 q
          - role=assistant: 追加到 pending.a
          - tool/function 消息: 不进 pending, 但记到 tool_calls/tool_results (给下个 q 配)
        """
        from .bridge_contract import LEGACY_HOST as _BC_LEGACY_HOST
        from .host_events import (
            HOST_EVENT_ASYNC_BOUNDARY,
            HOST_EVENT_CONTINUATION,
            HOST_EVENT_CONTROL,
            HOST_EVENT_NEW_ROOT,
            HOST_EVENT_NORMAL_TOOL,
            HOST_EVENT_TERMINAL,
        )

        vc = _v3core()
        call_host = str(host or "").strip()
        receipt: dict = {
            "ok": True,
            "host": call_host or _BC_LEGACY_HOST,
            "accepted": [],
            "duplicate": [],
            "conflict": [],
            "rejected": [],
            "incomplete": [],
            "held": [],
            "events": {},
            "source_ids": {},
        }
        if not session_id or not messages:
            if not session_id:
                logger.warning("sync_turn 收到空 session_id, 跳过")
            if not messages:
                logger.warning("sync_turn 收到空 messages (session=%s), 跳过", session_id or "?")
            return receipt
        if (
            getattr(self, "_core_fenced", False)
            or not getattr(self, "_core_accepting", True)
            or getattr(self, "_core_closed", False)
        ):
            receipt["ok"] = False
            return receipt

        # Stage 1: Anti-echo sanitization and snapshot/cursor initialization.
        messages = self._sync_turn_sanitize_messages(messages)
        self._active_session_id = session_id
        context = self.get_session_context(session_id)
        if context is None:
            return None
        state = self._sync_turn_init_snapshot_state(
            session_id, messages, call_host, context, receipt
        )

        # Stage 2 & 3: Per-message classification, attribution, LiveBuffer enqueue, and QA pairing.
        for msg_idx, msg in enumerate(messages):
            role = str(msg.get("role", ""))
            key, reliable = vc._stable_message_key(msg)
            cursor_key = key
            cursor_host = str(msg.get("host") or host or "").strip()
            if cursor_key and cursor_host and cursor_host != _BC_LEGACY_HOST:
                cursor_key = f"{cursor_host}|{cursor_key}"
            if not key:
                continue

            content = str(msg.get("content", ""))
            row_host = str(msg.get("host") or call_host or _BC_LEGACY_HOST).strip()
            kind, msg_attr, already_handled = self._sync_turn_classify_and_track_message(
                session_id, context, msg, msg_idx, key, reliable,
                cursor_key, role, content, row_host, state,
            )
            if already_handled:
                continue

            if msg.get("_todo_snapshot_synthetic") is True:
                state.processed_this_call.add(cursor_key)
                continue
            if kind == HOST_EVENT_NORMAL_TOOL or role in ("tool", "tool_call", "tool_result", "function"):
                t_host = str(msg.get("host") or call_host or "").strip()
                with self._qa_lock:
                    t_pending = self._get_context_pending(context, t_host)
                    if t_pending is not None:
                        tc = msg.get("tool_calls") or []
                        tr = msg.get("tool_result") or msg.get("tool_results") or []
                        if isinstance(tc, list) and tc:
                            t_pending["tool_calls"].extend(tc)
                        if isinstance(tr, list) and tr:
                            t_pending["tool_results"].extend(tr)
                state.processed_this_call.add(cursor_key)
                continue
            if not content and kind not in (HOST_EVENT_ASYNC_BOUNDARY, HOST_EVENT_NEW_ROOT):
                state.processed_this_call.add(cursor_key)
                continue
            if kind in (HOST_EVENT_CONTINUATION, HOST_EVENT_CONTROL, HOST_EVENT_TERMINAL):
                state.processed_this_call.add(cursor_key)
                continue

            msg_session_source = str(msg.get("session_source") or msg.get("source") or "").strip()
            if kind in (HOST_EVENT_ASYNC_BOUNDARY, HOST_EVENT_NEW_ROOT):
                self._sync_turn_handle_boundary(
                    session_id, context, msg, key, cursor_key, row_host, call_host,
                    kind, content, msg_session_source, msg_attr, state,
                )
                continue

            msg_id = key
            msg_ts = vc._parse_msg_timestamp(msg.get("timestamp"))
            msg_tools = msg.get("tool_calls") or []
            msg_tool_results = msg.get("tool_results") or msg.get("tool_result") or []
            msg_host = str(msg.get("host") or call_host or "").strip()
            msg_item = (
                session_id, msg_id, content, role, state.session_turn,
                msg_ts, msg_tools, msg_tool_results, msg_host,
                str(msg.get("turn_id") or ""),
                msg_session_source, msg_attr,
            )

            if role == "user":
                self._sync_turn_enqueue_and_pair_user(
                    session_id, context, msg, msg_id, cursor_key, content, role,
                    msg_ts, msg_tools, msg_tool_results, msg_host, call_host,
                    msg_item, msg_attr, state,
                )
            elif role == "assistant":
                self._sync_turn_enqueue_and_pair_assistant(
                    session_id, context, msg, msg_id, reliable, cursor_key, content, role,
                    msg_ts, msg_tools, msg_tool_results, msg_host, row_host, call_host,
                    msg_item, msg_attr, state,
                )
            else:
                self._sync_turn_enqueue_other_role(
                    session_id, msg_id, reliable, cursor_key, content, role,
                    msg_ts, msg_tools, msg_tool_results, msg_host, row_host,
                    msg_item, msg_attr, state,
                )

        # Stage 4: End-of-snapshot cursor commit, autonomous-delivery derivation, watchdog & observer.
        self._sync_turn_commit_snapshot(session_id, context, messages, state)
        return receipt

    def ingest_signals(self, signals) -> int:
        """Phase 3 入口 — 接收标准化 Signal 列表, 路由到对应处理路径.

        当前实现：仅记录日志 + 累加计数 (placeholder)。Phase 4 会把
        turn / session_end / feedback 信号真正接到现有 pipeline
        (live_buffer / j_writer / extract_from_session)。

        返回实际处理的 signal 数 (供调用方核对)。
        """
        from .signals import Signal
        if not signals:
            return 0
        n = 0
        for sig in signals:
            if not isinstance(sig, Signal):
                continue
            n += 1
            try:
                logger.debug(
                    "ingest_signal source=%s type=%s subject=%s",
                    sig.source, sig.type, sig.subject,
                )
            except Exception:
                pass
        return n

    # ── Port-friendly wrappers (Phase 4 — 六边形端口) ──
    # 这些方法不替换现有 sync_turn/on_session_end 等;
    # 只是给 HermesInputAdapter 一个稳定的入口, 让 plugin 改造时
    # 不必关心 core 内部细节.

    def ingest_turn(self, signal: Any) -> None:
        """Port-friendly wrapper for sync_turn.

        Signal.payload 形状 (来源: hermes_turn_to_signal):
          {
            "role": "user" | "assistant",
            "content": str,
            "turn_id": int,
          }
        Signal.subject = session_id
        """
        from .signals import Signal
        if not isinstance(signal, Signal):
            return
        payload = signal.payload or {}
        role = str(payload.get("role", ""))
        content = str(payload.get("content", "") or "")
        session_id = str(signal.subject or "")
        if not session_id:
            return
        # 构造 messages 形状, 复用现有 sync_turn (写 live_buffer + j trace)
        messages = [{"id": payload.get("turn_id", 0), "role": role, "content": content}]
        try:
            self.sync_turn(session_id=session_id, messages=messages)
        except Exception as e:
            logger.warning("ingest_turn 失败: %s", _v3core()._safe_err(e))

    def ingest_session_end(self, signal: Any) -> None:
        """Port-friendly wrapper — session_end 信号.

        当前实现: 占位. session_end 真正的提炼逻辑在 plugin 的
        on_session_end 里 (extract_from_session); 未来可迁到这里.
        """
        try:
            logger.debug(
                "ingest_session_end subject=%s source=%s",
                signal.subject if signal else "", signal.source if signal else "",
            )
        except Exception:
            pass

    def ingest_session_start(self, signal: Any) -> None:
        """Port-friendly wrapper — session_start 信号.

        当前实现: 占位. session_start 在 plugin 里通常调用
        switch_session; 未来可迁到这里.
        """
        try:
            logger.debug(
                "ingest_session_start subject=%s payload=%s",
                signal.subject if signal else "",
                (signal.payload or {}) if signal else {},
            )
        except Exception:
            pass

    def ingest_feedback(self, signal: Any) -> None:
        """Port-friendly wrapper — feedback 信号.

        当前实现: 占位. 未来可在此处落一张 feedback 卡到碑库.
        """
        try:
            logger.debug(
                "ingest_feedback subject=%s payload_keys=%s",
                signal.subject if signal else "",
                list((signal.payload or {}).keys()) if signal else [],
            )
        except Exception:
            pass
