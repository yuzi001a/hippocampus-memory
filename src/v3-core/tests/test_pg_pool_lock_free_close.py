# -*- coding: utf-8 -*-
"""Unit tests verifying PgPool never invokes conn.close() while holding self._cond."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
if str(V3CORE_SRC) not in sys.path:
    sys.path.insert(0, str(V3CORE_SRC))

from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
from v3core.pg_pool import PgPool, PoolClosed, PoolShutdownTimeout, PoolTimeout


class _FakeCursor:
    def __init__(self, conn: "_BlockingCloseConn") -> None:
        self._conn = conn

    def execute(self, sql, params=None):
        text = str(sql)
        self._conn.executed.append(text)
        if self._conn.fail_reset and "DISCARD" in text.upper():
            raise RuntimeError("simulated reset failure")
        if self._conn.fail_statement_timeout and "statement_timeout" in text:
            raise RuntimeError("simulated SET statement_timeout failure")

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _BlockingCloseConn:
    """Fake PG connection whose close() can block on threading.Event gates."""

    def __init__(
        self,
        *,
        block_close: bool = False,
        fail_reset: bool = False,
        fail_statement_timeout: bool = False,
        fail_autocommit: bool = False,
        autocommit: bool = True,
    ) -> None:
        self._autocommit = autocommit
        self.fail_autocommit = fail_autocommit
        self.closed = False
        self.close_calls = 0
        self.executed: list[str] = []
        self.fail_reset = fail_reset
        self.fail_statement_timeout = fail_statement_timeout
        self.close_entered = threading.Event()
        self.allow_close = threading.Event()
        if not block_close:
            self.allow_close.set()

    @property
    def autocommit(self) -> bool:
        return self._autocommit

    @autocommit.setter
    def autocommit(self, value: bool) -> None:
        if self.fail_autocommit:
            raise RuntimeError("simulated autocommit normalize failure")
        self._autocommit = value

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def get_transaction_status(self) -> int:
        return 0

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        self.close_calls += 1
        self.close_entered.set()
        assert self.allow_close.wait(timeout=5.0), "timed out waiting to unblock conn.close()"
        self.closed = True


def _run_with_timeout(fn: Callable[[], object], timeout: float = 1.0):
    """Run fn in a daemon thread and assert it finishes within timeout (proving no lock stall)."""
    result: list[object] = []
    error: list[BaseException] = []
    done = threading.Event()

    def _target() -> None:
        try:
            result.append(fn())
        except BaseException as exc:
            error.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    assert done.wait(timeout=timeout), "operation blocked on self._cond while conn.close() was running"
    if error:
        raise error[0]
    return result[0] if result else None


def test_idle_eviction_closes_outside_lock():
    created: list[_BlockingCloseConn] = []
    idx = 0

    def _connect() -> _BlockingCloseConn:
        nonlocal idx
        idx += 1
        # First connection will be expired and block inside close().
        conn = _BlockingCloseConn(block_close=(idx == 1))
        created.append(conn)
        return conn

    pool = PgPool(connect=_connect, max_connections=4, min_connections=0, max_idle_age=0.05)

    lease1 = pool.lease(timeout=1.0)
    lease2 = pool.lease(timeout=1.0)
    lease1.close()  # conn1 enters idle

    # Age conn1 past max_idle_age.
    time.sleep(0.08)

    lease_a_holder: list[object] = []
    lease_a_err: list[BaseException] = []

    def _evicting_lease() -> None:
        try:
            lease_a_holder.append(pool.lease(timeout=1.0))
        except BaseException as exc:
            lease_a_err.append(exc)

    evict_thread = threading.Thread(target=_evicting_lease, daemon=True)
    evict_thread.start()

    assert created[0].close_entered.wait(timeout=2.0), "expected conn1 to enter close() during eviction"

    # While conn1.close() is blocked, concurrent stats(), lease(), and _release_lease() must not block.
    st = _run_with_timeout(pool.stats)
    assert st["evicted_idle"] == 1
    assert st["closed"] == 1

    lease3 = _run_with_timeout(lambda: pool.lease(timeout=1.0))
    _run_with_timeout(lease2.close)
    lease3.close()

    # Unblock conn1.close() and verify evicting lease succeeds.
    created[0].allow_close.set()
    evict_thread.join(timeout=2.0)
    assert not evict_thread.is_alive()
    assert not lease_a_err
    assert len(lease_a_holder) == 1
    assert created[0].closed is True

    lease_a_holder[0].close()
    pool.shutdown(timeout=2.0)


def test_idle_eviction_closes_expired_conns_even_when_lease_raises_timeout():
    created: list[_BlockingCloseConn] = []

    def _connect() -> _BlockingCloseConn:
        conn = _BlockingCloseConn()
        created.append(conn)
        return conn

    # connect_timeout > deadline.remaining() forces lease() to wait instead of creating
    # when another connection is in_use, then raise PrefetchDeadlineExceeded after evicting idle.
    pool = PgPool(
        connect=_connect,
        max_connections=2,
        min_connections=0,
        connect_timeout=5.0,
        max_idle_age=0.05,
    )

    lease1 = pool.lease(timeout=1.0)
    lease2 = pool.lease(timeout=1.0)
    lease1.close()  # conn1 enters idle; conn2 stays in_use

    time.sleep(0.08)

    short_deadline = PrefetchDeadline(budget_s=0.08)
    with pytest.raises(PrefetchDeadlineExceeded):
        pool.lease(timeout=1.0, deadline=short_deadline)

    assert created[0].closed is True
    assert created[0].close_calls == 1
    st = pool.stats()
    assert st["evicted_idle"] == 1
    assert st["closed"] == 1

    lease2.close()
    pool.shutdown(timeout=2.0)


def test_failed_session_reset_closes_outside_lock():
    created: list[_BlockingCloseConn] = []
    idx = 0

    def _connect() -> _BlockingCloseConn:
        nonlocal idx
        idx += 1
        conn = _BlockingCloseConn(block_close=(idx == 1), fail_reset=(idx == 1))
        created.append(conn)
        return conn

    pool = PgPool(connect=_connect, max_connections=3, min_connections=0)
    lease1 = pool.lease(timeout=1.0)
    lease2 = pool.lease(timeout=1.0)

    release_thread = threading.Thread(target=lease1.close, daemon=True)
    release_thread.start()

    assert created[0].close_entered.wait(timeout=2.0), "expected conn1 to enter close() after reset failure"

    # While conn1.close() is blocked, stats(), lease(), and lease2.close() must proceed freely.
    st = _run_with_timeout(pool.stats)
    assert st["in_use"] == 2  # conn1 still counted in_use until close completes
    assert st["closed"] == 0

    lease3 = _run_with_timeout(lambda: pool.lease(timeout=1.0))
    _run_with_timeout(lease2.close)
    lease3.close()

    # Unblock conn1.close() and verify slot and counters update cleanly.
    created[0].allow_close.set()
    release_thread.join(timeout=2.0)
    assert not release_thread.is_alive()
    assert created[0].closed is True

    st_after = pool.stats()
    assert st_after["in_use"] == 0
    assert st_after["closed"] == 1

    pool.shutdown(timeout=2.0)


def test_discard_unready_lease_closes_outside_lock_and_blocks_shutdown_until_done():
    created: list[_BlockingCloseConn] = []
    conn2_created = threading.Event()
    idx = 0

    def _connect() -> _BlockingCloseConn:
        nonlocal idx
        idx += 1
        # conn1 is healthy; conn2 fails SET statement_timeout and blocks in close().
        conn = _BlockingCloseConn(
            block_close=(idx == 2),
            fail_statement_timeout=(idx == 2),
        )
        created.append(conn)
        if idx == 2:
            conn2_created.set()
        return conn

    pool = PgPool(connect=_connect, max_connections=3, min_connections=0, connect_timeout=1.0)
    lease1 = pool.lease(timeout=1.0)

    err_holder: list[BaseException] = []

    def _unready_lease() -> None:
        try:
            pool.lease(timeout=1.0, deadline=PrefetchDeadline(budget_s=5.0))
        except BaseException as exc:
            err_holder.append(exc)

    unready_thread = threading.Thread(target=_unready_lease, daemon=True)
    unready_thread.start()

    assert conn2_created.wait(timeout=2.0), "expected conn2 to be created"
    assert created[1].close_entered.wait(timeout=2.0), "expected unready conn2 to enter close()"

    # Concurrent stats(), lease(), and lease1.close() must not block.
    st = _run_with_timeout(pool.stats)
    assert st["in_use"] == 2
    lease3 = _run_with_timeout(lambda: pool.lease(timeout=1.0))
    _run_with_timeout(lease1.close)
    lease3.close()

    # shutdown() must NOT return before conn2.close() finishes.
    with pytest.raises(PoolShutdownTimeout):
        pool.shutdown(timeout=0.05)

    created[1].allow_close.set()
    unready_thread.join(timeout=2.0)
    assert not unready_thread.is_alive()
    assert len(err_holder) == 1
    assert created[1].closed is True

    # Now shutdown completes immediately.
    pool.shutdown(timeout=2.0)
    assert pool.stats()["in_use"] == 0


def test_shutdown_drains_and_closes_idle_outside_lock():
    created: list[_BlockingCloseConn] = []
    idx = 0

    def _connect() -> _BlockingCloseConn:
        nonlocal idx
        idx += 1
        conn = _BlockingCloseConn(block_close=(idx == 1))
        created.append(conn)
        return conn

    pool = PgPool(connect=_connect, max_connections=3, min_connections=0)
    lease1 = pool.lease(timeout=1.0)
    lease2 = pool.lease(timeout=1.0)
    lease1.close()  # conn1 enters idle; conn2 remains active

    shutdown_err: list[BaseException] = []

    def _do_shutdown() -> None:
        try:
            pool.shutdown(timeout=5.0)
        except BaseException as exc:
            shutdown_err.append(exc)

    shutdown_thread = threading.Thread(target=_do_shutdown, daemon=True)
    shutdown_thread.start()

    assert created[0].close_entered.wait(timeout=2.0), "expected shutdown() to enter conn1.close()"

    # While shutdown() is blocked closing idle conn1:
    # 1. stats() must not block and must show idle drained & closed incremented.
    st = _run_with_timeout(pool.stats)
    assert st["idle"] == 0
    assert st["in_use"] == 1
    assert st["closed"] == 1

    # 2. lease() must immediately raise PoolClosed without blocking.
    with pytest.raises(PoolClosed):
        _run_with_timeout(lambda: pool.lease(timeout=1.0))

    # 3. Active lease2.close() must not block and must close conn2.
    _run_with_timeout(lease2.close)
    assert created[1].closed is True

    # Unblock idle conn1.close(); shutdown() should now finish cleanly.
    created[0].allow_close.set()
    shutdown_thread.join(timeout=2.0)
    assert not shutdown_thread.is_alive()
    assert not shutdown_err
    assert created[0].closed is True
    assert pool.stats()["in_use"] == 0
    assert pool.stats()["closed"] == 2


def test_normalize_delivery_failure_closes_outside_lock():
    created: list[_BlockingCloseConn] = []
    idx = 0

    def _connect() -> _BlockingCloseConn:
        nonlocal idx
        idx += 1
        if idx == 1:
            # New connection with autocommit=False and failing setter triggers _normalize_delivery error.
            conn = _BlockingCloseConn(block_close=True, fail_autocommit=True, autocommit=False)
        else:
            conn = _BlockingCloseConn()
        created.append(conn)
        return conn

    pool = PgPool(connect=_connect, max_connections=2, min_connections=0)
    err_holder: list[BaseException] = []

    def _failing_lease() -> None:
        try:
            pool.lease(timeout=1.0)
        except BaseException as exc:
            err_holder.append(exc)

    t = threading.Thread(target=_failing_lease, daemon=True)
    t.start()

    assert created[0].close_entered.wait(timeout=2.0)

    # Concurrent stats() and lease() on the other slot proceed without blocking.
    _run_with_timeout(pool.stats)
    lease2 = _run_with_timeout(lambda: pool.lease(timeout=1.0))
    _run_with_timeout(lease2.close)

    # shutdown() waits until the creating slot's close finishes.
    with pytest.raises(PoolShutdownTimeout):
        pool.shutdown(timeout=0.05)

    created[0].allow_close.set()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert len(err_holder) == 1
    assert created[0].closed is True

    pool.shutdown(timeout=2.0)
    assert pool.stats()["closed"] >= 2
