from __future__ import annotations

import contextlib
import threading
from types import SimpleNamespace

import pytest

import v3core
from v3core import V3Core, _persistence_ack
from v3core.bridge_contract import LEGACY_HOST, ack_from_receipt
from v3core.serve import build_handler


def test_new_sync_receipt_canonical_shape():
    r_default = _persistence_ack.new_sync_receipt()
    assert r_default == {
        "ok": True,
        "host": LEGACY_HOST,
        "accepted": [],
        "duplicate": [],
        "conflict": [],
        "rejected": [],
        "incomplete": [],
        "held": [],
        "events": {},
        "source_ids": {},
    }

    r_custom = _persistence_ack.new_sync_receipt("  hermes  ", ok=False)
    assert r_custom["ok"] is False
    assert r_custom["host"] == "hermes"


def test_record_receipt_status_transitions():
    receipt = _persistence_ack.new_sync_receipt("hermes")

    assert _persistence_ack.record_receipt_status(receipt, "e1", "accepted") is True
    assert _persistence_ack.record_receipt_status(receipt, "e2", "duplicate") is True
    assert receipt["ok"] is True
    assert receipt["accepted"] == ["e1"]
    assert receipt["duplicate"] == ["e2"]

    assert _persistence_ack.record_receipt_status(receipt, "e3", "rejected") is False
    assert receipt["ok"] is False
    assert receipt["rejected"] == ["e3"]

    assert _persistence_ack.record_receipt_status(receipt, "e4", "conflict") is False
    assert receipt["ok"] is False
    assert receipt["conflict"] == ["e4"]

    assert receipt["events"] == {
        "e1": "accepted",
        "e2": "duplicate",
        "e3": "rejected",
        "e4": "conflict",
    }


def test_enqueue_and_record_event_delegates_positionally_and_handles_boundary_error():
    calls: list[tuple[tuple, dict]] = []

    class _Core:
        def _enqueue_live_message_status(self, *args, **kwargs):
            calls.append((args, kwargs))
            if args[1] == "boom":
                raise RuntimeError("disk full")
            return "accepted"

    core = _Core()
    receipt = _persistence_ack.new_sync_receipt("hermes")

    status, ok = _persistence_ack.enqueue_and_record_event(
        core,
        receipt,
        session_id="s1",
        msg_id="m1",
        content="hello",
        role="user",
        turn_id="1",
        host="hermes",
    )
    assert (status, ok) == ("accepted", True)
    assert calls[0][0] == ("s1", "m1", "hello", "user", "1")
    assert receipt["accepted"] == ["m1"]

    # Boundary mode catches exceptions and records rejected
    b_status, b_ok = _persistence_ack.enqueue_and_record_event(
        core,
        receipt,
        session_id="s1",
        msg_id="boom",
        content="",
        role="host_event",
        turn_id="1",
        host="hermes",
        catch_error_label="boundary test",
    )
    assert (b_status, b_ok) == ("rejected", False)
    assert receipt["ok"] is False
    assert receipt["rejected"] == ["boom"]
    assert receipt["events"]["boom"] == "rejected"

    # Without catch_error_label, exceptions propagate
    with pytest.raises(RuntimeError, match="disk full"):
        _persistence_ack.enqueue_and_record_event(
            core,
            receipt,
            session_id="s1",
            msg_id="boom",
            content="hi",
            role="user",
            turn_id="1",
            host="hermes",
        )


def test_check_pg_event_attribution_conflict_branches(monkeypatch):
    class _FakeCursor:
        def __init__(self, regclass, row):
            self._regclass = regclass
            self._row = row
            self._last_sql = ""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            self._last_sql = sql

        def fetchone(self):
            if "to_regclass" in self._last_sql:
                return (self._regclass,)
            return self._row

    class _FakeConn:
        def __init__(self, regclass, row):
            self._cur = _FakeCursor(regclass, row)

        def cursor(self):
            return self._cur

    class _FakePg:
        def __init__(self, conn):
            self._conn = conn

        def _connect(self):
            return self._conn

    # Empty attribution or missing pg -> None
    core_no_pg = SimpleNamespace(_pg=None)
    assert _persistence_ack.check_pg_event_attribution_conflict(core_no_pg, "h", "s", "e", ("", "", "")) is None
    assert _persistence_ack.check_pg_event_attribution_conflict(core_no_pg, "h", "s", "e", ("project", "p1", "")) is None

    # Missing table -> None
    core_no_tbl = SimpleNamespace(_pg=_FakePg(_FakeConn(None, None)))
    assert _persistence_ack.check_pg_event_attribution_conflict(core_no_tbl, "h", "s", "e", ("project", "p1", "")) is None

    # Missing scope columns -> schema_required
    monkeypatch.setattr(_persistence_ack, "has_table_scope_columns", lambda cur, tbl: False)
    core_no_cols = SimpleNamespace(_pg=_FakePg(_FakeConn("conversation_stream", None)))
    assert (
        _persistence_ack.check_pg_event_attribution_conflict(core_no_cols, "h", "s", "e", ("project", "p1", ""))
        == "schema_required"
    )

    # With scope columns: no row -> None, matching -> durable, mismatch -> conflict
    monkeypatch.setattr(_persistence_ack, "has_table_scope_columns", lambda cur, tbl: True)
    core_none = SimpleNamespace(_pg=_FakePg(_FakeConn("conversation_stream", None)))
    assert _persistence_ack.check_pg_event_attribution_conflict(core_none, "h", "s", "e", ("project", "p1", "")) is None

    core_match = SimpleNamespace(_pg=_FakePg(_FakeConn("conversation_stream", ("project", "p1", ""))))
    assert (
        _persistence_ack.check_pg_event_attribution_conflict(core_match, "h", "s", "e", ("project", "p1", ""))
        == "durable"
    )

    core_conflict = SimpleNamespace(_pg=_FakePg(_FakeConn("conversation_stream", ("project", "p2", ""))))
    assert (
        _persistence_ack.check_pg_event_attribution_conflict(core_conflict, "h", "s", "e", ("project", "p1", ""))
        == "conflict"
    )


def test_enqueue_live_message_status_and_wrapper():
    class _FakeLive:
        def __init__(self, *, status=None, marker=False, enqueue_ok=True, recheck=None):
            self._status = status
            self._marker = marker
            self._enqueue_ok = enqueue_ok
            self._recheck = recheck
            self._probe_calls = 0

        def event_status(self, session_id, msg_id, host="", item=None, attribution=None):
            self._probe_calls += 1
            if self._probe_calls > 1 and self._recheck is not None:
                return self._recheck
            return self._status

        def has_durable_marker(self, *args, **kwargs):
            return self._marker

        def enqueue(self, *args, **kwargs):
            return self._enqueue_ok

    def _make_core(live, pg_state=None):
        core = V3Core.__new__(V3Core)
        core._live_buffer = live
        core._check_pg_event_attribution_conflict = lambda *a, **k: pg_state
        return core

    # event_status -> conflict / duplicate
    assert _make_core(_FakeLive(status="conflict"))._enqueue_live_message_status("s", "m", "c", "user", "1") == "conflict"
    assert _make_core(_FakeLive(status="durable"))._enqueue_live_message_status("s", "m", "c", "user", "1") == "duplicate"
    assert _make_core(_FakeLive(status="pending"))._enqueue_live_message_status("s", "m", "c", "user", "1") == "duplicate"

    # PG attribution check via item[11]
    scoped_item = ("s", "m", "c", "user", "1", None, [], [], "h", "", "", ("project", "p1", ""))
    assert (
        _make_core(_FakeLive(), pg_state="conflict")._enqueue_live_message_status(
            "s", "m", "c", "user", "1", item=scoped_item
        )
        == "conflict"
    )
    assert (
        _make_core(_FakeLive(), pg_state="schema_required")._enqueue_live_message_status(
            "s", "m", "c", "user", "1", item=scoped_item
        )
        == "rejected"
    )
    assert (
        _make_core(_FakeLive(), pg_state="durable")._enqueue_live_message_status(
            "s", "m", "c", "user", "1", item=scoped_item
        )
        == "duplicate"
    )

    # Durable marker -> duplicate
    assert _make_core(_FakeLive(marker=True))._enqueue_live_message_status("s", "m", "c", "user", "1") == "duplicate"

    # Enqueue False -> rejected, or conflict when re-probed as conflict
    assert _make_core(_FakeLive(enqueue_ok=False))._enqueue_live_message_status("s", "m", "c", "user", "1") == "rejected"
    assert (
        _make_core(_FakeLive(enqueue_ok=False, recheck="conflict"))._enqueue_live_message_status(
            "s", "m", "c", "user", "1"
        )
        == "conflict"
    )

    # Enqueue True -> accepted, and _enqueue_live_message wrapper returns bool
    ok_core = _make_core(_FakeLive(enqueue_ok=True))
    assert ok_core._enqueue_live_message_status("s", "m", "c", "user", "1") == "accepted"
    assert ok_core._enqueue_live_message("s", "m", "c", "user", "1") is True

    rej_core = _make_core(_FakeLive(enqueue_ok=False))
    assert rej_core._enqueue_live_message("s", "m", "c", "user", "1") is False


def test_sync_turn_returns_failed_receipt_when_context_is_none():
    core = V3Core.__new__(V3Core)
    core._qa_lock = threading.RLock()
    core._core_fenced = False
    core._core_accepting = True
    core._core_closed = False
    core.get_session_context = lambda sid: None

    receipt = core.sync_turn("sess-missing", [{"id": "m1", "role": "user", "content": "hi"}], host="hermes")
    assert isinstance(receipt, dict)
    assert receipt["ok"] is False
    assert receipt["host"] == "hermes"
    assert receipt["events"] == {}
    assert receipt["accepted"] == []
    assert _persistence_ack.event_status_from_receipt(receipt, "m1") == "failed"

    ack = ack_from_receipt({
        "status": _persistence_ack.event_status_from_receipt(receipt, "m1"),
        "event_id": "m1",
        "host": "hermes",
    })
    assert ack["ok"] is False
    assert ack["status"] == "failed"


def test_receipt_to_bridge_ack_and_serve_wrapper_parity():
    handler_cls = build_handler(SimpleNamespace())

    # Non-dict / missing event_id receipts fail closed
    assert _persistence_ack.event_status_from_receipt(None, "e1") == "failed"
    assert handler_cls._event_status_from_receipt(None, "e1") == "failed"
    assert _persistence_ack.event_status_from_receipt({"ok": True, "events": {}}, "e1") == "failed"
    assert handler_cls._event_status_from_receipt({"ok": True, "events": {}}, "e1") == "failed"
    assert _persistence_ack.source_id_from_receipt(None, "e1") is None
    assert handler_cls._source_id_from_receipt(None, "e1") is None

    # Rejected maps to retryable for bridge_contract.ack_from_receipt
    rec_rej = {"ok": False, "events": {"e1": "rejected"}, "source_ids": {"e1": "src-1"}}
    assert _persistence_ack.event_status_from_receipt(rec_rej, "e1") == "retryable"
    assert handler_cls._event_status_from_receipt(rec_rej, "e1") == "retryable"
    assert _persistence_ack.source_id_from_receipt(rec_rej, "e1") == "src-1"
    assert handler_cls._source_id_from_receipt(rec_rej, "e1") == "src-1"

    ack = ack_from_receipt({
        "status": handler_cls._event_status_from_receipt(rec_rej, "e1"),
        "event_id": "e1",
        "host": "hermes",
        "source_id": handler_cls._source_id_from_receipt(rec_rej, "e1"),
    })
    assert ack["ok"] is False
    assert ack["status"] == "retryable"
    assert ack["source_id"] == "src-1"

    # Failed receipt without per-event entry -> failed
    rec_fail = {"ok": False, "events": {}}
    assert _persistence_ack.event_status_from_receipt(rec_fail, "e1") == "failed"
    assert handler_cls._event_status_from_receipt(rec_fail, "e1") == "failed"


def test_public_exports_and_bridge_contract_purity():
    from pathlib import Path

    assert callable(v3core._safe_err)
    sanitized = v3core._safe_err(RuntimeError("Bearer sk-secret-token-1234567890"))
    assert "redacted" in sanitized.lower()
    assert "sk-secret-token" not in sanitized

    bc_src = (
        Path(__file__).resolve().parents[1] / "src" / "v3core" / "bridge_contract.py"
    ).read_text(encoding="utf-8")
    for forbidden in ("import psycopg2", "import requests", "import urllib", "import http"):
        assert forbidden not in bc_src
