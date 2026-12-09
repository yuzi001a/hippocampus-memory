"""Pin one physical session; never mistake probe/cleanup failures for ownership."""
import contextlib
import contextvars

import pytest

from v3core.memory_scope import _held_advisory_connection, pg_advisory_lock
from v3core.pg_store import PgEmbedStore


class _Conn:
    def __init__(self, *rows):
        self.rows = iter(rows)
        self.sql = []
        self.closed = False

    def cursor(self):
        assert not self.closed
        return _Cursor(self)

    def execute(self, sql, params):
        self.sql.append((sql, params))

    def fetchone(self):
        row = next(self.rows)
        if isinstance(row, Exception):
            raise row
        return row

    def close(self):
        self.closed = True


class _Cursor:
    def __init__(self, conn):
        self.execute = conn.execute
        self.fetchone = conn.fetchone

    def close(self):
        pass


class _OneSlot:
    def __init__(self, *rows):
        self.conn = _Conn(*rows)
        self.borrows = 0
        self.returns = []
        self.busy = False

    @contextlib.contextmanager
    def lease(self, *, timeout):
        assert not self.busy, "a second physical lease would deadlock"
        self.busy = True
        self.borrows += 1
        try:
            yield self.conn
        finally:
            self.returns.append("discard" if self.conn.closed else "recycle")
            self.busy = False


def test_strict_unavailable_never_enters_body():
    class BrokenPool:
        def lease(self, timeout):
            raise TimeoutError("pool exhausted")

    for pg in (BrokenPool(), None):
        with pytest.raises(RuntimeError, match="obtain advisory lock session"):
            with pg_advisory_lock(pg, "topic-v2", strict=True):
                pytest.fail("failed lease must not permit a write")


@pytest.mark.parametrize("row", [None, (), (None,), ("f",), (1,), (True, 42), RuntimeError("lost acquisition reply")])
def test_strict_ambiguous_acquisition_discards_before_lease_return(row):
    pool = _OneSlot(row)
    with pytest.raises(RuntimeError):
        with pg_advisory_lock(pool, "topic-v2", strict=True):
            pytest.fail("ambiguous acquisition must not permit a write")
    assert pool.returns == ["discard"]
    assert _held_advisory_connection(pool) is None


def test_strict_contention_does_not_unlock_someone_elses_lock():
    pool = _OneSlot((False,))
    with pg_advisory_lock(pool, "topic-v2", strict=True) as acquired:
        assert acquired is False
        assert _held_advisory_connection(pool) is None
    assert len(pool.conn.sql) == 1 and "pg_try_advisory_lock" in pool.conn.sql[0][0]
    assert pool.returns == ["recycle"]


def test_strict_pins_one_session_and_unlocks_on_body_exception():
    from v3core.topic_v2 import _pg_conn_ctx

    pool = _OneSlot((True,), (True,))
    with pytest.raises(ValueError, match="write failed"):
        with pg_advisory_lock(pool, "topic-v2", strict=True) as acquired:
            assert acquired is True
            assert _held_advisory_connection(pool) is pool.conn
            assert _held_advisory_connection(object()) is None
            with _pg_conn_ctx(pool) as conn:
                assert conn is pool.conn
            ctx = contextvars.copy_context()
            # PG session locks are reentrant: do not issue a second SELECT.
            with pg_advisory_lock(pool, "topic-v2", strict=True) as nested:
                assert nested is False
            raise ValueError("write failed")
    assert pool.conn.sql == [
        ("SELECT pg_try_advisory_lock(hashtext(%s))", ("topic-v2",)),
        ("SELECT pg_advisory_unlock(hashtext(%s))", ("topic-v2",)),
    ]
    assert pool.borrows == 1
    assert pool.returns == ["recycle"]
    assert _held_advisory_connection(pool) is None
    assert ctx.run(_held_advisory_connection, pool) is None


@pytest.mark.parametrize("row", [(False,), None, RuntimeError("lost unlock reply")])
def test_strict_failed_unlock_discards_before_lease_return(row):
    pool = _OneSlot((True,), row)
    with pytest.raises(RuntimeError):
        with pg_advisory_lock(pool, "topic-v2", strict=True) as acquired:
            assert acquired is True
    assert pool.returns == ["discard"]
    assert _held_advisory_connection(pool) is None


def test_strict_unpooled_store_uses_and_closes_private_session(monkeypatch):
    pg = PgEmbedStore()
    conn = _OneSlot((True,), (True,)).conn
    monkeypatch.setattr(pg, "open_side_connection", lambda: conn)
    monkeypatch.setattr(pg, "_connect", lambda: pytest.fail("shared cached session must not be used"))
    with pg_advisory_lock(pg, "topic-v2", strict=True) as acquired:
        assert acquired and _held_advisory_connection(pg) is conn
    assert conn.closed
    assert _held_advisory_connection(pg) is None
