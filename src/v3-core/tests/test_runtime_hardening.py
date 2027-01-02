"""Unit tests for runtime hardening:
1. _topic_v2_worker_loop retries on skipped_reason == 'pg_advisory_lock_busy'.
2. ObserverService.trigger never strands displaced synchronous callers.
3. E1Service._after_release_handler logs invalidation errors via _safe_err without NameError.
4. PgAdvisoryLock.release rolls back aborted non-autocommit transactions before unlock.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

from v3core import V3Core
from v3core.daemon import PgAdvisoryLock, advisory_lock_key
from v3core.runtime_services import E1Service, ObserverService


# ---------------------------------------------------------------------------
# 1. _topic_v2_worker_loop: pg_advisory_lock_busy retry & bounded backoff
# ---------------------------------------------------------------------------


def test_topic_v2_worker_retries_after_pg_advisory_lock_busy():
    core = V3Core.__new__(V3Core)
    core._config = {"prefetch": {"topic_v2_mode": True}}
    core._topic_v2_retry_base_s = 0.005
    core._topic_v2_recovery_cooldown_s = 0.02
    core._topic_v2_recovery_max_s = 0.05
    core._topic_v2_max_recovery_cycles = 3
    core._topic_v2_stop_requested = False

    calls = {"n": 0}
    succeeded = threading.Event()

    def _busy_then_ok(**kwargs):
        calls["n"] += 1
        if calls["n"] <= 2:
            return {
                "processed_qas": 0,
                "topics_touched": 0,
                "skipped_reason": "pg_advisory_lock_busy",
            }
        succeeded.set()
        return {"processed_qas": 1, "topics_touched": 1}

    core.consolidate_topics_v2 = _busy_then_ok  # type: ignore[method-assign]
    try:
        core._on_live_flush([{"id": 1}])
        assert succeeded.wait(timeout=1.5), "worker did not retry after pg_advisory_lock_busy"
        assert core.wait_topic_v2_idle(timeout=1.0)
        assert calls["n"] == 3
        assert core._topic_v2_pending_recovery is False
        assert core._topic_v2_paused_reason == ""
    finally:
        core._stop_topic_v2_worker(timeout=1.0)


def test_topic_v2_worker_busy_lock_schedules_bounded_recovery():
    core = V3Core.__new__(V3Core)
    core._config = {"prefetch": {"topic_v2_mode": True}}
    core._topic_v2_retry_base_s = 0.005
    core._topic_v2_recovery_cooldown_s = 0.02
    core._topic_v2_recovery_max_s = 0.05
    core._topic_v2_max_recovery_cycles = 2
    core._topic_v2_paused_probe_interval_s = 0.05
    core._topic_v2_stop_requested = False

    calls = {"n": 0}
    saw_pending_recovery = {"v": False}

    def _always_busy(**kwargs):
        calls["n"] += 1
        return {
            "processed_qas": 0,
            "topics_touched": 0,
            "skipped_reason": "pg_advisory_lock_busy",
        }

    core.consolidate_topics_v2 = _always_busy  # type: ignore[method-assign]
    try:
        core._on_live_flush([{"id": 10}])
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if getattr(core, "_topic_v2_pending_recovery", False):
                saw_pending_recovery["v"] = True
            if calls["n"] >= 5:
                break
            time.sleep(0.005)
        assert saw_pending_recovery["v"] is True, "worker never scheduled lock-busy backoff"
        # Lock-busy contention MUST NOT exhaust the recovery budget or pause the worker.
        assert core._topic_v2_paused_reason == ""
        assert calls["n"] >= 5
    finally:
        core._stop_topic_v2_worker(timeout=1.0)


def test_topic_v2_worker_paused_probe_recovers_after_exhaustion():
    core = V3Core.__new__(V3Core)
    core._config = {"prefetch": {"topic_v2_mode": True}}
    core._topic_v2_retry_base_s = 0.005
    core._topic_v2_recovery_cooldown_s = 0.015
    core._topic_v2_recovery_max_s = 0.02
    core._topic_v2_max_recovery_cycles = 1
    core._topic_v2_paused_probe_interval_s = 0.04
    core._topic_v2_stop_requested = False

    state = {"fail": True, "calls": 0, "saw_paused": False}

    def _flaky(**kwargs):
        state["calls"] += 1
        if state["fail"]:
            raise RuntimeError("transient outage")
        return {"processed_qas": 1, "topics_touched": 1}

    core.consolidate_topics_v2 = _flaky  # type: ignore[method-assign]
    try:
        core._on_live_flush([{"id": 11}])
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if getattr(core, "_topic_v2_paused_reason", "") == "recovery_budget_exhausted":
                state["saw_paused"] = True
                state["fail"] = False
            if state["saw_paused"] and getattr(core, "_topic_v2_paused_reason", "") == "":
                break
            time.sleep(0.005)
        assert state["saw_paused"] is True, "worker never paused after exhausting recovery budget"
        assert core._topic_v2_paused_reason == "", "paused recovery probe failed to clear pause state"
    finally:
        core._stop_topic_v2_worker(timeout=1.0)


def test_rollback_connection_issues_sql_rollback_under_autocommit():
    from v3core.pg_pool import rollback_connection

    class _Cur:
        def __init__(self, log: list[str]) -> None:
            self._log = log

        def execute(self, sql: str) -> None:
            self._log.append(f"sql:{sql}")

        def close(self) -> None:
            self._log.append("cur:close")

    class _FakeStatus:
        def __init__(self, in_tx: bool) -> None:
            self.in_transaction = in_tx

    class _FakeConn:
        def __init__(self, autocommit: bool, in_tx: bool) -> None:
            self.autocommit = autocommit
            self.status = _FakeStatus(in_tx)
            self.log: list[str] = []

        def cursor(self) -> _Cur:
            return _Cur(self.log)

        def rollback(self) -> None:
            self.log.append("driver:rollback")

    # Active manual BEGIN under autocommit=True -> SQL ROLLBACK + cursor close.
    c_active = _FakeConn(autocommit=True, in_tx=True)
    rollback_connection(c_active)
    assert c_active.log == ["sql:ROLLBACK", "cur:close"]

    # Idle autocommit=True -> zero round-trips.
    c_idle = _FakeConn(autocommit=True, in_tx=False)
    rollback_connection(c_idle)
    assert c_idle.log == []

    # Non-autocommit -> driver-level rollback().
    c_tx = _FakeConn(autocommit=False, in_tx=True)
    rollback_connection(c_tx)
    assert c_tx.log == ["driver:rollback"]


# ---------------------------------------------------------------------------
# 2. ObserverService.trigger: concurrent synchronous callers never strand
# ---------------------------------------------------------------------------


class _FakeLockProvider:
    def __init__(self) -> None:
        self.connection = object()
        self.acquired = 0
        self.released = 0

    def acquire(self) -> dict[str, Any]:
        self.acquired += 1
        return {"granted": True, "owner": "test:1"}

    def release(self) -> None:
        self.released += 1


def test_observer_service_concurrent_triggers_never_strand_displaced_caller():
    svc = ObserverService(config={}, pool=None)
    svc._lock_provider = _FakeLockProvider()

    cb1_started = threading.Event()
    release_cb1 = threading.Event()
    results: dict[str, dict[str, Any]] = {}

    def _cb1(_conn: Any) -> int:
        cb1_started.set()
        release_cb1.wait(timeout=5.0)
        return 101

    def _cb2(_conn: Any) -> int:
        return 102

    def _cb3(_conn: Any) -> int:
        return 103

    t0 = time.monotonic()
    try:
        t1 = threading.Thread(
            target=lambda: results.__setitem__(
                "c1", svc.trigger(work_callback=_cb1, wait_timeout=60.0)
            )
        )
        t1.start()
        assert cb1_started.wait(timeout=2.0), "worker did not start first callback"

        # Submit caller 2 while worker is busy executing caller 1 -> lands in _pending.
        t2 = threading.Thread(
            target=lambda: results.__setitem__(
                "c2", svc.trigger(work_callback=_cb2, wait_timeout=60.0)
            )
        )
        t2.start()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            with svc._state_lock:
                if svc._pending is not None:
                    break
            time.sleep(0.005)
        assert svc._pending is not None

        # Submit caller 3 while caller 2 is still pending -> displaces caller 2.
        t3 = threading.Thread(
            target=lambda: results.__setitem__(
                "c3", svc.trigger(work_callback=_cb3, wait_timeout=60.0)
            )
        )
        t3.start()

        # Caller 2 MUST wake up immediately without waiting for cb1 or the 60s timeout.
        t2.join(timeout=2.0)
        assert not t2.is_alive(), "displaced synchronous caller stranded on _done"
        assert results["c2"]["ran"] is False
        assert results["c2"]["status"] == "superseded"
        assert results["c2"]["reason"] == "superseded"
        assert results["c2"]["skipped"] is True

        # Now unblock cb1 so c1 and c3 both finish cleanly.
        release_cb1.set()
        t1.join(timeout=2.0)
        t3.join(timeout=2.0)
        assert not t1.is_alive()
        assert not t3.is_alive()
        assert results["c1"]["ran"] is True
        assert results["c1"]["status"] == "executed"
        assert results["c3"]["ran"] is True
        assert results["c3"]["status"] == "executed"
        assert (time.monotonic() - t0) < 5.0
    finally:
        release_cb1.set()
        svc.close(timeout=2.0)


# ---------------------------------------------------------------------------
# 3. E1Service._after_release_handler: _safe_err imported & lock-free execution
# ---------------------------------------------------------------------------


def test_e1_after_release_handler_logs_safe_err_without_name_error(
    tmp_path: Path, caplog
):
    lock_free_during_cb = {"ok": False}

    def _failing_invalidation() -> None:
        # Verify _execution_lock is NOT held by the current thread when cb runs:
        # a helper thread must be able to acquire it non-blockingly.
        acquired_elsewhere = {"ok": False}

        def _probe() -> None:
            got = svc._execution_lock.acquire(blocking=False)
            if got:
                acquired_elsewhere["ok"] = True
                svc._execution_lock.release()

        probe_t = threading.Thread(target=_probe)
        probe_t.start()
        probe_t.join(timeout=1.0)
        lock_free_during_cb["ok"] = acquired_elsewhere["ok"]
        raise RuntimeError("cache blowup Bearer super-secret-token-xyz")

    svc = E1Service(
        config={},
        pool=None,
        state_dir=tmp_path,
        on_topics_commit=_failing_invalidation,
    )
    svc.mark_topics_commit()

    with caplog.at_level(logging.WARNING, logger="v3core.runtime_services"):
        # Must NOT raise NameError (or RuntimeError)
        svc._after_release_handler()

    assert lock_free_during_cb["ok"] is True, "on_topics_commit ran while holding _execution_lock"
    assert svc._pending_topics_dirty is False
    warning_messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("cache invalidation failed" in m for m in warning_messages)
    assert all("super-secret-token-xyz" not in m for m in warning_messages)


# ---------------------------------------------------------------------------
# 4. PgAdvisoryLock.release: rollback aborted tx before unlock, autocommit & closed safety
# ---------------------------------------------------------------------------


class _FakeCursor:
    def __init__(self, conn: "_FakePgConn") -> None:
        self._conn = conn
        self._last_row: tuple[Any, ...] | None = None

    def execute(self, sql: str, params: tuple | None = None) -> None:
        if self._conn.closed:
            raise RuntimeError("connection already closed")
        if self._conn.aborted:
            raise RuntimeError(
                "current transaction is aborted, commands ignored until end of transaction block"
            )
        self._conn.executed.append((sql, params))
        if "pg_try_advisory_lock" in sql:
            self._conn.lock_held = True
            self._last_row = (True,)
        elif "pg_advisory_unlock" in sql:
            self._conn.lock_held = False
            self._last_row = (True,)
        else:
            self._last_row = (1,)

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._last_row

    def close(self) -> None:
        pass


class _FakePgConn:
    def __init__(self, *, autocommit: bool = False, closed: int = 0) -> None:
        self.autocommit = autocommit
        self.closed = closed
        self.aborted = False
        self.lock_held = False
        self.rollback_calls = 0
        self.executed: list[tuple[str, tuple | None]] = []

    def cursor(self) -> _FakeCursor:
        if self.closed:
            raise RuntimeError("connection already closed")
        return _FakeCursor(self)

    def rollback(self) -> None:
        if self.closed:
            raise RuntimeError("connection already closed")
        self.rollback_calls += 1
        self.aborted = False

    def close(self) -> None:
        self.closed = 1


class _FakeLease:
    def __init__(self, conn: _FakePgConn) -> None:
        self.connection = conn
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_pg_advisory_lock_release_rolls_back_aborted_tx_on_shared_lease():
    conn = _FakePgConn(autocommit=False)
    lease = _FakeLease(conn)
    lock = PgAdvisoryLock(conn_factory=lambda: conn, name="e1_singleton")

    acq = lock.acquire_on_lease(lease, release_lease=False)
    assert acq["granted"] is True
    assert conn.lock_held is True
    assert lock._release_on_close is False

    # Simulate an aborted SQL transaction on the shared connection.
    conn.aborted = True

    lock.release()

    assert conn.rollback_calls == 1
    assert conn.aborted is False
    assert conn.lock_held is False
    assert lease.closed is False
    expected_key = advisory_lock_key("e1_singleton")
    assert any(
        "pg_advisory_unlock(hashtext(%s))" in sql and params == (expected_key,)
        for sql, params in conn.executed
    )

    # Idempotent second release must be a no-op.
    lock.release()
    assert conn.rollback_calls == 1


def test_pg_advisory_lock_release_skips_rollback_when_autocommit_or_closed():
    # Case A: autocommit=True -> unlock runs without rollback()
    conn_ac = _FakePgConn(autocommit=True)
    lease_ac = _FakeLease(conn_ac)
    lock_ac = PgAdvisoryLock(conn_factory=lambda: conn_ac, name="e1_singleton")
    assert lock_ac.acquire_on_lease(lease_ac, release_lease=False)["granted"] is True
    lock_ac.release()
    assert conn_ac.rollback_calls == 0
    assert conn_ac.lock_held is False
    assert lease_ac.closed is False

    # Case B: connection already closed -> no rollback, no error, lease still closed when release_lease=True
    conn_closed = _FakePgConn(autocommit=False)
    lease_closed = _FakeLease(conn_closed)
    lock_closed = PgAdvisoryLock(conn_factory=lambda: conn_closed, name="e1_singleton")
    assert lock_closed.acquire_on_lease(lease_closed, release_lease=True)["granted"] is True
    conn_closed.closed = 1
    lock_closed.release()
    assert conn_closed.rollback_calls == 0
    assert lease_closed.closed is True
    # Idempotent repeat
    lock_closed.release()
