# -*- coding: utf-8 -*-
"""Deterministic unit tests for LiveBuffer in-process backoff redrive and shared health gating."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from v3core.ingest import LiveBuffer
from v3core.pipeline_progress import (
    DEFAULT_LIVE_PENDING_DEGRADED_AGE_S,
    collect_live_pending_health,
)
from v3core.serve import build_handler


class _FlakyPg:
    """In-memory fake PG store with controllable outage toggle."""

    def __init__(self, *, fail_mode: bool = True, err_factory=None) -> None:
        self.fail_mode = fail_mode
        self.err_factory = err_factory or (
            lambda: ConnectionError("server closed the connection unexpectedly")
        )
        self.attempts = 0
        self.inserted: list[tuple[str, str, dict]] = []
        self._lock = threading.Lock()

    def is_connected(self) -> bool:
        return not self.fail_mode

    def insert_message(self, source_id: str, content: str, embedding=None, metadata=None):
        with self._lock:
            self.attempts += 1
            if self.fail_mode:
                raise self.err_factory()
            self.inserted.append((source_id, content, dict(metadata or {})))
            return True


def _wait_until(predicate, *, timeout: float = 5.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


def test_outage_longer_than_0_6s_recovers_in_process_without_restart(tmp_path):
    """A running LiveBuffer recovers automatically after a >0.6s PG outage without restart."""
    pg = _FlakyPg(fail_mode=True)
    cfg = {
        "basePath": str(tmp_path),
        "ingest": {
            "live_buffer": {
                "batch": 4,
                "flush_sec": 30.0,
                "redrive_base_backoff_sec": 0.05,
                "redrive_max_backoff_sec": 0.2,
                "redrive_reconcile_sec": 0.1,
                "redrive_jitter_ratio": 0.0,
            }
        },
    }
    buf = LiveBuffer(pg=pg, config=cfg)
    buf._embed_cfg = {}
    reconnect_calls = 0

    def _counting_reconnect() -> bool:
        nonlocal reconnect_calls
        reconnect_calls += 1
        return False

    buf._try_reconnect = _counting_reconnect  # type: ignore[method-assign]
    try:
        assert buf.enqueue("sess-outage", "ev-1", "first message", "user", "t1", host="dsh") is True
        assert buf.enqueue("sess-outage", "ev-2", "second message", "assistant", "t1", host="dsh") is True

        pending_dir = tmp_path / "j" / "pending_live_buffer"
        # Wait until initial 1+3 inline attempts fail (>0.6s outage) and backoff schedule populates
        assert _wait_until(
            lambda: len(buf._backoff_schedule) == 2 and reconnect_calls >= 1,
            timeout=5.0,
        ), f"backoff schedule not populated: {buf._backoff_schedule}"

        # Snapshot disk marker bytes and mtimes during outage to verify raw-source immutability
        pending_files = sorted(pending_dir.glob("*.json"))
        assert len(pending_files) == 2
        before_snapshot = {
            p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in pending_files
        }
        # Verify backoff metadata is tracked in memory per job_id
        with buf._pending_jobs_lock:
            for entry in buf._backoff_schedule.values():
                assert entry["attempts"] >= 1
                assert entry["last_error_class"] == "ConnectionError"
                assert isinstance(entry["next_retry_mono"], float)

        # Let at least one backoff redrive cycle fire while PG is still down
        first_attempts = sum(e["attempts"] for e in buf._backoff_schedule.values())
        assert _wait_until(
            lambda: sum(e["attempts"] for e in buf._backoff_schedule.values()) > first_attempts,
            timeout=5.0,
        )
        # Disk markers MUST remain byte-for-byte untouched and unedited
        after_snapshot = {
            p.name: (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(pending_dir.glob("*.json"))
        }
        assert after_snapshot == before_snapshot

        # Now PostgreSQL recovers — same LiveBuffer instance must drain automatically
        pg.fail_mode = False
        assert _wait_until(
            lambda: len(pg.inserted) == 2 and list(pending_dir.glob("*.json")) == [],
            timeout=5.0,
        ), f"pending markers failed to drain: inserted={pg.inserted}, files={list(pending_dir.glob('*.json'))}"

        assert sorted(r[0] for r in pg.inserted) == [
            "live/sess-outage/ev-1",
            "live/sess-outage/ev-2",
        ]
        # Accepted tombstones exist and in-memory backoff schedule is cleared
        accepted_dir = tmp_path / "j" / "accepted_live_buffer" / "dsh"
        assert len(list(accepted_dir.glob("*.json"))) == 2
        assert buf._backoff_schedule == {}
        assert buf._pending_jobs == set()
    finally:
        buf.shutdown(timeout=1.0)


def test_backoff_delay_grows_exponentially_and_is_capped(tmp_path, monkeypatch):
    """Per-event backoff increments attempts and caps delay at redrive_max_backoff_sec."""
    cfg = {
        "basePath": str(tmp_path),
        "ingest": {
            "live_buffer": {
                "redrive_base_backoff_sec": 1.0,
                "redrive_max_backoff_sec": 4.0,
                "redrive_jitter_ratio": 0.0,
            }
        },
    }
    buf = LiveBuffer(pg=None, config=cfg)
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    try:
        item = ("s-exp", "m-exp", "hello", "user", "1", None, None, None, "dsh", "", "", ("", "", ""))
        now = 1000.0
        monkeypatch.setattr("v3core.ingest.time.monotonic", lambda: now)

        e1 = buf._schedule_backoff(item, error_class="OperationalError")
        e2 = buf._schedule_backoff(item, error_class="OperationalError")
        e3 = buf._schedule_backoff(item, error_class="TimeoutError")
        e4 = buf._schedule_backoff(item, error_class="TimeoutError")

        assert e1["attempts"] == 1 and e1["next_retry_mono"] == pytest.approx(1001.0)
        assert e2["attempts"] == 2 and e2["next_retry_mono"] == pytest.approx(1002.0)
        assert e3["attempts"] == 3 and e3["next_retry_mono"] == pytest.approx(1004.0)
        assert e4["attempts"] == 4 and e4["next_retry_mono"] == pytest.approx(1004.0)
        assert e4["last_error_class"] == "TimeoutError"
    finally:
        buf.shutdown(timeout=0.2)


def test_missing_pg_schedules_backoff_and_recovers_after_reconnect(tmp_path):
    """When _pg is None, _flush schedules backoff and drains once _try_reconnect succeeds."""
    pg = _FlakyPg(fail_mode=False)
    cfg = {
        "basePath": str(tmp_path),
        "ingest": {
            "live_buffer": {
                "redrive_base_backoff_sec": 0.05,
                "redrive_max_backoff_sec": 0.1,
                "redrive_reconcile_sec": 0.1,
                "redrive_jitter_ratio": 0.0,
            }
        },
    }
    buf = LiveBuffer(pg=None, config=cfg)
    buf._embed_cfg = {}
    allow_reconnect = {"ok": False}

    def _fake_reconnect() -> bool:
        if allow_reconnect["ok"]:
            buf._pg = pg
            return True
        return False

    buf._try_reconnect = _fake_reconnect  # type: ignore[method-assign]
    try:
        assert buf.enqueue("s-nopg", "e-1", "buffered during missing pg", "user", "1", host="pi") is True
        assert _wait_until(
            lambda: any(e["last_error_class"] == "PgUnavailable" for e in buf._backoff_schedule.values()),
            timeout=3.0,
        )
        allow_reconnect["ok"] = True
        pending_dir = tmp_path / "j" / "pending_live_buffer"
        assert _wait_until(
            lambda: len(pg.inserted) == 1 and list(pending_dir.glob("*.json")) == [],
            timeout=3.0,
        )
        assert pg.inserted[0][0] == "live/s-nopg/e-1"
    finally:
        buf.shutdown(timeout=1.0)


def test_periodic_disk_reconcile_drains_post_startup_marker(tmp_path):
    """A marker written to j/pending_live_buffer/ after startup is reconciled and drained."""
    pg = _FlakyPg(fail_mode=False)
    cfg = {
        "basePath": str(tmp_path),
        "ingest": {
            "live_buffer": {
                "redrive_base_backoff_sec": 0.05,
                "redrive_max_backoff_sec": 0.1,
                "redrive_reconcile_sec": 0.08,
                "redrive_jitter_ratio": 0.0,
            }
        },
    }
    buf = LiveBuffer(pg=pg, config=cfg)
    buf._embed_cfg = {}
    try:
        # Start writer with a dummy item so _run loop is active
        assert buf.enqueue("s-rec", "e-boot", "boot", "user", "1", host="dsh") is True
        assert _wait_until(lambda: len(pg.inserted) == 1, timeout=3.0)

        # Write a brand new pending marker directly to disk after startup
        stranded_item = ("s-rec", "e-disk", "from disk", "user", "2", None, None, None, "dsh", "", "", ("", "", ""))
        assert buf._persist_live_item(stranded_item) is True

        pending_dir = tmp_path / "j" / "pending_live_buffer"
        assert _wait_until(
            lambda: len(pg.inserted) == 2 and list(pending_dir.glob("*.json")) == [],
            timeout=3.0,
        )
        assert pg.inserted[1][0] == "live/s-rec/e-disk"
    finally:
        buf.shutdown(timeout=1.0)


def test_enqueue_pending_event_starts_writer_unless_fenced(tmp_path, monkeypatch):
    """Replaying a pending event keeps True return and starts writer if stopped and not fenced."""
    cfg = {"basePath": str(tmp_path)}
    buf = LiveBuffer(pg=None, config=cfg)
    start_calls = 0

    def _record_start():
        nonlocal start_calls
        start_calls += 1

    monkeypatch.setattr(buf, "_start_writer", _record_start)
    try:
        assert buf.enqueue("s-pend", "e-1", "hello", "user", "1", host="dsh") is True
        assert start_calls == 1
        assert buf.event_status("s-pend", "e-1", host="dsh") == "pending"

        # Replay while writer is still None -> returns True and starts writer
        assert buf.enqueue("s-pend", "e-1", "hello", "user", "1", host="dsh") is True
        assert start_calls == 2

        # Once fenced, enqueue rejects and does not start writer
        buf._fenced = True
        assert buf.enqueue("s-pend", "e-1", "hello", "user", "1", host="dsh") is False
        assert start_calls == 2
    finally:
        buf.shutdown(timeout=0.2)


def test_fenced_buffer_never_redrives_to_pg(tmp_path):
    """Shutdown/fencing stops backoff redrive from writing to PostgreSQL."""
    pg = _FlakyPg(fail_mode=True)
    cfg = {
        "basePath": str(tmp_path),
        "ingest": {
            "live_buffer": {
                "redrive_base_backoff_sec": 0.05,
                "redrive_max_backoff_sec": 0.1,
                "redrive_reconcile_sec": 0.05,
                "redrive_jitter_ratio": 0.0,
            }
        },
    }
    buf = LiveBuffer(pg=pg, config=cfg)
    buf._embed_cfg = {}
    assert buf.enqueue("s-fence", "e-1", "should not write after fence", "user", "1", host="dsh") is True
    assert _wait_until(lambda: len(buf._backoff_schedule) == 1, timeout=3.0)

    buf.shutdown(timeout=1.0)
    pg.fail_mode = False
    attempts_at_shutdown = pg.attempts
    time.sleep(0.25)
    assert pg.inserted == []
    assert pg.attempts == attempts_at_shutdown
    assert len(list((tmp_path / "j" / "pending_live_buffer").glob("*.json"))) == 1


def test_collect_live_pending_health_helper(tmp_path):
    """Shared read-only helper computes count, oldest age, threshold, and degraded flag without PG."""
    # Missing directory -> 0 markers, not degraded
    empty = collect_live_pending_health(tmp_path, config={"ingest": {"live_buffer": {"pending_degraded_age_s": 10.0}}})
    assert empty == {
        "pending_live_markers": 0,
        "oldest_pending_live_age_s": 0.0,
        "degraded_age_threshold_s": 10.0,
        "degraded": False,
    }

    # Default threshold when unconfigured
    default_res = collect_live_pending_health(tmp_path)
    assert default_res["degraded_age_threshold_s"] == DEFAULT_LIVE_PENDING_DEGRADED_AGE_S

    pending_dir = tmp_path / "j" / "pending_live_buffer"
    pending_dir.mkdir(parents=True)
    fresh = pending_dir / "fresh.json"
    fresh.write_text('{"job_id":"fresh"}\n', encoding="utf-8")
    now_ts = time.time()
    os.utime(fresh, (now_ts - 2.0, now_ts - 2.0))

    under = collect_live_pending_health(tmp_path, degraded_age_s=10.0, now_ts=now_ts)
    assert under["pending_live_markers"] == 1
    assert under["oldest_pending_live_age_s"] == pytest.approx(2.0, abs=0.1)
    assert under["degraded"] is False

    old = pending_dir / "old.json"
    old.write_text('{"job_id":"old"}\n', encoding="utf-8")
    os.utime(old, (now_ts - 25.0, now_ts - 25.0))

    over = collect_live_pending_health(tmp_path, degraded_age_s=10.0, now_ts=now_ts)
    assert over["pending_live_markers"] == 2
    assert over["oldest_pending_live_age_s"] == pytest.approx(25.0, abs=0.1)
    assert over["degraded"] is True


def test_handle_v3_health_degrades_on_aged_pending_markers_and_recovers(tmp_path, monkeypatch):
    """handle_v3_health reports live_pending_degraded and DEGRADED summary, then OK after drain."""
    from v3core.tools import health as health_mod

    pending_dir = tmp_path / "j" / "pending_live_buffer"
    pending_dir.mkdir(parents=True)
    marker = pending_dir / "stranded.json"
    marker.write_text('{"job_id":"stranded"}\n', encoding="utf-8")
    old_ts = time.time() - 30.0
    os.utime(marker, (old_ts, old_ts))

    # Minimal healthy stub for non-pending checks so summary transitions purely on live_pending
    class _StubCur:
        def execute(self, sql, params=()):
            self._sql = str(sql).lower()

        def fetchone(self):
            if "to_regclass" in self._sql:
                return (True,)
            if "count(*)" in self._sql and "filter" in self._sql:
                return (0, 0, 0)
            if "count(*)" in self._sql:
                return (0,)
            return (1,)

        def fetchall(self):
            return []

        def close(self):
            pass

    class _StubConn:
        autocommit = True
        closed = False

        def cursor(self):
            return _StubCur()

        def rollback(self):
            pass

        def close(self):
            pass

    class _StubPool:
        def lease(self, timeout=None):
            class _Ctx:
                def __enter__(self_inner):
                    return _StubConn()

                def __exit__(self_inner, *a):
                    return False

            return _Ctx()

    cfg = {
        "basePath": str(tmp_path),
        "storage": {"pg": {"host": "127.0.0.1", "port": 55432, "database": "stub"}},
        "ingest": {"live_buffer": {"pending_degraded_age_s": 10.0}},
        "e1": {"enabled": False},
        "llm": {"provider": ""},
    }

    # Patch unrelated checks that need full DB/observer/prefetch state so we isolate live_pending gating
    monkeypatch.setattr(health_mod, "_prefetch_lease_probe", lambda view: (True, None))
    monkeypatch.setattr(
        "v3core.recall_pool.recall_pool",
        lambda *a, **kw: {"hits": [], "meta": {}},
        raising=False,
    )
    # Create an observer_state.json so observer is not stalled (0 qa rows after cursor)
    (tmp_path / "observer_state.json").write_text(
        json.dumps({"last_qa_id": 0, "updated_at": "2027-01-01T00:00:00+00:00"}),
        encoding="utf-8",
    )

    raw_degraded = health_mod.handle_v3_health({}, effective_config=cfg, pool=_StubPool())
    res_degraded = json.loads(raw_degraded)
    assert res_degraded["checks"]["live_pending"]["pending_live_markers"] == 1
    assert res_degraded["checks"]["live_pending"]["oldest_pending_live_age_s"] >= 10.0
    assert res_degraded["checks"]["live_pending"]["degraded"] is True
    assert res_degraded["live_pending_degraded"] is True
    if res_degraded["healthy"]:
        assert res_degraded["summary"].startswith("DEGRADED:")
        assert "checks.live_pending" in res_degraded["summary"]

    # Drain the marker -> live_pending_degraded clears
    marker.unlink()
    raw_ok = health_mod.handle_v3_health({}, effective_config=cfg, pool=_StubPool())
    res_ok = json.loads(raw_ok)
    assert res_ok["checks"]["live_pending"]["pending_live_markers"] == 0
    assert res_ok["checks"]["live_pending"]["oldest_pending_live_age_s"] == 0.0
    assert res_ok["checks"]["live_pending"]["degraded"] is False
    assert res_ok["live_pending_degraded"] is False
    if res_ok["healthy"] and not res_ok["evidence_chain_degraded"] and not res_ok["data_hygiene_degraded"]:
        assert res_ok["summary"] == "OK"


def test_http_get_health_reports_pending_live_markers_and_degraded_flag(tmp_path):
    """GET /health exposes pending_live_markers, oldest_pending_live_age_s, and live_pending_degraded."""
    pending_dir = tmp_path / "j" / "pending_live_buffer"
    pending_dir.mkdir(parents=True)
    marker = pending_dir / "aged.json"
    marker.write_text('{"job_id":"aged"}\n', encoding="utf-8")
    old_ts = time.time() - 25.0
    os.utime(marker, (old_ts, old_ts))

    class _FakeCore:
        pg = None
        config = {
            "basePath": str(tmp_path),
            "ingest": {"live_buffer": {"pending_degraded_age_s": 5.0}},
        }

        def _get_base_path(self) -> Path:
            return tmp_path

    handler_cls = build_handler(_FakeCore())
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            body_outage = json.loads(resp.read().decode("utf-8"))
        assert body_outage["ok"] is True
        assert "pg" in body_outage and "embed" in body_outage and "core" in body_outage
        assert body_outage["pending_live_markers"] == 1
        assert body_outage["oldest_pending_live_age_s"] >= 20.0
        assert body_outage["live_pending_degraded"] is True

        # Drain marker -> /health returns healthy non-degraded metrics
        marker.unlink()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            body_recovered = json.loads(resp.read().decode("utf-8"))
        assert body_recovered["ok"] is True
        assert body_recovered["pending_live_markers"] == 0
        assert body_recovered["oldest_pending_live_age_s"] == 0.0
        assert body_recovered["live_pending_degraded"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_non_test_mode_livebuffer_writer_ignores_later_test_mode_toggle(tmp_path, monkeypatch):
    """A LiveBuffer created outside TEST mode must not trigger os._exit(70) if V3CORE_TEST_MODE is enabled later."""
    from v3core.ingest import LiveBuffer

    monkeypatch.delenv("V3CORE_TEST_MODE", raising=False)
    monkeypatch.delenv("V3CORE_CONFIG", raising=False)

    exits: list[int] = []
    monkeypatch.setattr(os, "_exit", lambda code: exits.append(code))

    cfg = {
        "basePath": str(tmp_path),
        "ingest": {
            "live_buffer": {
                "batch": 4,
                "flush_sec": 30.0,
                "redrive_base_backoff_sec": 0.05,
                "redrive_max_backoff_sec": 0.1,
                "redrive_reconcile_sec": 0.05,
                "redrive_jitter_ratio": 0.0,
            }
        },
    }
    buf = LiveBuffer(pg=None, config=cfg)
    buf._embed_cfg = {}
    try:
        assert buf.enqueue("s-iso", "m-iso-1", "isolation check", "user", 1) is True
        monkeypatch.setenv("V3CORE_TEST_MODE", "1")
        monkeypatch.delenv("V3CORE_CONFIG", raising=False)
        time.sleep(0.35)
        assert exits == []
    finally:
        buf.shutdown(timeout=1.0)

