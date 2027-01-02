from __future__ import annotations

import logging

import pytest

from v3core import vector_recall


class _CatalogCursor:
    def __init__(self, records):
        self.records = records
        self.statements = []
        self.last_statement = ""

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, statement, params=None):
        self.last_statement = str(statement)
        self.statements.append((self.last_statement, params))

    def fetchall(self):
        if self.last_statement.startswith("SELECT tbl.oid"):
            return self.records
        return []


class _CatalogConnection:
    def __init__(self, records, *, autocommit=False, transaction_status=0):
        self.records = records
        self.autocommit = autocommit
        self.transaction_status = transaction_status
        self.cursors = []

    def get_transaction_status(self):
        return self.transaction_status

    def cursor(self):
        cursor = _CatalogCursor(self.records)
        self.cursors.append(cursor)
        return cursor


def test_configure_small_dataset_sets_max_index_lists_and_restores_autocommit():
    conn = _CatalogConnection(
        [
            (10, 6, "CREATE INDEX a USING ivfflat (embedding vector_cosine_ops) WITH (lists='100')"),
            # The same table can have several IVFFlat indexes; its estimate is
            # counted once, while the maximum list count is selected.
            (10, 6, "CREATE INDEX b USING ivfflat (embedding vector_cosine_ops) WITH (lists=64)"),
            (11, 9, "CREATE INDEX c USING ivfflat (embedding vector_cosine_ops) WITH (lists=20)"),
        ]
    )

    vector_recall.configure_connection_recall(conn)

    statements = [statement for cursor in conn.cursors for statement, _ in cursor.statements]
    assert "SET ivfflat.probes = 100" in statements
    assert conn.autocommit is False


def test_configure_does_not_override_probes_for_large_dataset(monkeypatch):
    conn = _CatalogConnection([], autocommit=True)
    monkeypatch.setattr(vector_recall, "_ivfflat_stats", lambda _conn: (20_000, 100))

    vector_recall.configure_connection_recall(conn, small_rows=20_000)

    statements = [statement for cursor in conn.cursors for statement, _ in cursor.statements]
    assert not any(statement.startswith("SET ivfflat.probes") for statement in statements)


def test_configure_skips_connection_already_in_transaction():
    conn = _CatalogConnection([], autocommit=False, transaction_status=2)

    vector_recall.configure_connection_recall(conn)

    assert conn.cursors == []
    assert conn.autocommit is False


class _FallbackCursor:
    def __init__(self, connection, *, primary_rows=None, fail_on_retry=None):
        self.connection = connection
        self.statements = []
        self.query_count = 0
        self._primary_rows = primary_rows
        self._fail_on_retry = fail_on_retry
        self._rows = []
        self._row = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, statement, _params=None):
        self.statements.append(str(statement))
        if str(statement).startswith("SELECT yin_version"):
            self.query_count += 1
            if self.query_count == 1:
                self._rows = [] if self._primary_rows is None else list(self._primary_rows)
            else:
                if self._fail_on_retry is not None:
                    raise self._fail_on_retry
                self._rows = [("y1", "s1", "body", 0.9)]
        elif str(statement).startswith("SELECT EXISTS"):
            self._row = (True,)

    def fetchall(self):
        return self._rows

    def fetchone(self):
        return self._row


class _FallbackConnection:
    autocommit = True

    def __init__(self):
        self.commits = 0
        self.rollbacks = 0
        self.transaction_status = 0
        self.cleanup_statements = []

    def get_transaction_status(self):
        return self.transaction_status

    def cursor(self):
        conn = self

        class _CleanupCursor:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def execute(self, statement, _params=None):
                conn.cleanup_statements.append(str(statement))

        return _CleanupCursor()

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def test_nonempty_ann_autocommit_skips_begin_and_commit():
    conn = _FallbackConnection()
    expected = [("y0", "s0", "fast", 0.95)]
    cur = _FallbackCursor(conn, primary_rows=expected)
    sql = "SELECT yin_version FROM yin_paragraphs ORDER BY embedding <=> %s::vector LIMIT 3"

    rows, used_fallback = vector_recall.query_with_exact_fallback(
        cur, sql, ("[]",), table="yin_paragraphs", context="unit-fast"
    )

    assert rows == expected
    assert used_fallback is False
    assert cur.statements == [sql]
    assert conn.commits == 0
    assert conn.rollbacks == 0
    assert conn.cleanup_statements == []


def test_empty_ann_retries_in_owned_transaction_and_warns_with_context(caplog):
    conn = _FallbackConnection()
    cur = _FallbackCursor(conn)
    sql = "SELECT yin_version FROM yin_paragraphs ORDER BY embedding <=> %s::vector LIMIT 3"

    with caplog.at_level(logging.WARNING, logger="v3core.vector_recall"):
        rows, used_fallback = vector_recall.query_with_exact_fallback(
            cur, sql, ("[]",), table="yin_paragraphs", context="unit-yin"
        )

    assert rows == [("y1", "s1", "body", 0.9)]
    assert used_fallback is True
    assert cur.statements == [
        sql,
        "BEGIN",
        "SET LOCAL enable_indexscan = off",
        "SET LOCAL enable_seqscan = on",
        sql,
        "SELECT EXISTS (SELECT 1 FROM yin_paragraphs)",
        "COMMIT",
    ]
    assert conn.commits == 0
    assert conn.rollbacks == 0
    assert any("table=yin_paragraphs context=unit-yin" in record.getMessage() for record in caplog.records)


def test_owned_fallback_rolls_back_on_retry_error():
    conn = _FallbackConnection()
    cur = _FallbackCursor(conn, fail_on_retry=RuntimeError("retry boom"))
    sql = "SELECT yin_version FROM yin_paragraphs ORDER BY embedding <=> %s::vector LIMIT 3"

    with pytest.raises(RuntimeError, match="retry boom"):
        vector_recall.query_with_exact_fallback(
            cur, sql, ("[]",), table="yin_paragraphs", context="unit-rollback"
        )

    assert cur.statements == [
        sql,
        "BEGIN",
        "SET LOCAL enable_indexscan = off",
        "SET LOCAL enable_seqscan = on",
        sql,
    ]
    assert conn.cleanup_statements == ["ROLLBACK"]
    assert "COMMIT" not in cur.statements
    assert conn.commits == 0
    assert conn.rollbacks == 0


def test_fallback_does_not_commit_an_existing_transaction():
    conn = _FallbackConnection()
    conn.transaction_status = 2
    cur = _FallbackCursor(conn)
    sql = "SELECT yin_version FROM yin_paragraphs ORDER BY embedding <=> %s::vector LIMIT 3"

    rows, used_fallback = vector_recall.query_with_exact_fallback(
        cur, sql, ("[]",), table="yin_paragraphs", context="existing-tx"
    )

    assert rows
    assert used_fallback is True
    assert cur.statements[0] == sql
    assert "BEGIN" not in cur.statements
    assert "COMMIT" not in cur.statements
    assert conn.commits == 0


def test_fallback_does_not_rollback_existing_transaction_on_retry_error():
    conn = _FallbackConnection()
    conn.transaction_status = 2
    cur = _FallbackCursor(conn, fail_on_retry=RuntimeError("caller tx boom"))
    sql = "SELECT yin_version FROM yin_paragraphs ORDER BY embedding <=> %s::vector LIMIT 3"

    with pytest.raises(RuntimeError, match="caller tx boom"):
        vector_recall.query_with_exact_fallback(
            cur, sql, ("[]",), table="yin_paragraphs", context="existing-tx-err"
        )

    assert "BEGIN" not in cur.statements
    assert "COMMIT" not in cur.statements
    assert conn.cleanup_statements == []
    assert conn.commits == 0
    assert conn.rollbacks == 0


def test_fallback_rejects_untrusted_table_identifier_before_query():
    conn = _FallbackConnection()
    cur = _FallbackCursor(conn)

    with pytest.raises(ValueError, match="unsupported vector fallback table"):
        vector_recall.query_with_exact_fallback(
            cur,
            "SELECT 1",
            (),
            table="yin_paragraphs; DROP SCHEMA public CASCADE",
        )

    assert cur.statements == []


def test_connection_factory_wrapper_configures_new_connection(monkeypatch):
    created = object()
    configured = []
    monkeypatch.setattr(
        vector_recall,
        "configure_connection_recall",
        lambda conn: configured.append(conn),
    )

    wrapped = vector_recall.with_recall_configuration(lambda: created)

    assert wrapped() is created
    assert configured == [created]


class _PoolFakeCursor:
    def __init__(self, conn):
        self.conn = conn
        self.last_statement = ""

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def execute(self, statement, _params=None):
        sql = str(statement)
        self.last_statement = sql
        self.conn.statements.append(sql)
        if sql == "DISCARD ALL":
            self.conn.probes = 1
        elif sql.startswith("SET ivfflat.probes = "):
            if self.conn.fail_on_set is not None:
                raise self.conn.fail_on_set
            self.conn.probes = int(sql.split("=", 1)[1].strip())
        elif sql.startswith("SELECT tbl.oid"):
            self.conn.catalog_queries += 1

    def fetchall(self):
        if self.last_statement.startswith("SELECT tbl.oid"):
            return list(self.conn.records)
        return []


class _PoolFakeConnection:
    def __init__(self, records, *, fail_on_set=None):
        self.records = records
        self.fail_on_set = fail_on_set
        self.autocommit = False
        self.transaction_status = 0
        self.closed = False
        self.probes = 1
        self.catalog_queries = 0
        self.statements: list[str] = []

    def get_transaction_status(self):
        return self.transaction_status

    def rollback(self):
        self.transaction_status = 0

    def cursor(self):
        return _PoolFakeCursor(self)

    def close(self):
        self.closed = True


def test_pg_pool_after_reset_reapplies_probes_and_caches_catalog_lookup():
    from v3core.pg_pool import PgPool

    records = [
        (10, 6, "CREATE INDEX a USING ivfflat (embedding vector_cosine_ops) WITH (lists=100)"),
    ]
    created: list[_PoolFakeConnection] = []

    def _raw_connect():
        conn = _PoolFakeConnection(records)
        created.append(conn)
        return conn

    connect_with_recall = vector_recall.with_recall_configuration(_raw_connect, cache_ttl=300.0)
    pool = PgPool(
        connect=connect_with_recall,
        after_reset=connect_with_recall.after_reset,
        max_connections=2,
        min_connections=0,
    )
    try:
        with pool.lease() as lease1:
            conn1 = lease1.connection
            assert conn1.probes == 100
            assert conn1.catalog_queries == 1

        # DISCARD ALL ran before after_reset reapplied SET ivfflat.probes = 100
        assert conn1.probes == 100
        assert conn1.catalog_queries == 1
        discard_idx = conn1.statements.index("DISCARD ALL")
        assert conn1.statements[discard_idx + 1] == "SET ivfflat.probes = 100"

        # Reusing the same pooled connection keeps probes=100 without re-querying pg_index.
        with pool.lease() as lease2:
            assert lease2.connection is conn1
            assert lease2.connection.probes == 100

        assert conn1.probes == 100
        assert conn1.catalog_queries == 1
        assert len(created) == 1
    finally:
        pool.shutdown()


def test_pg_pool_after_reset_refreshes_probe_decision_after_ttl_expiry(monkeypatch):
    from v3core.pg_pool import PgPool

    now = [1000.0]
    monkeypatch.setattr(vector_recall.time, "monotonic", lambda: now[0])

    records = [
        (10, 50, "CREATE INDEX a USING ivfflat (embedding vector_cosine_ops) WITH (lists=100)"),
    ]
    conn = _PoolFakeConnection(records)
    connect_with_recall = vector_recall.with_recall_configuration(
        lambda: conn,
        small_rows=20_000,
        cache_ttl=60.0,
    )
    pool = PgPool(
        connect=connect_with_recall,
        after_reset=connect_with_recall.after_reset,
        max_connections=1,
        min_connections=0,
    )
    try:
        with pool.lease() as lease1:
            assert lease1.connection.probes == 100
        assert conn.catalog_queries == 1
        assert conn.probes == 100

        # Simulate table growth past small_rows and advance clock past TTL.
        conn.records = [
            (10, 25_000, "CREATE INDEX a USING ivfflat (embedding vector_cosine_ops) WITH (lists=100)"),
        ]
        now[0] += 61.0

        with pool.lease():
            pass
        assert conn.catalog_queries == 2
        assert conn.probes == 1

        # Subsequent release within the new TTL window skips catalog lookup and leaves probes=1.
        now[0] += 10.0
        with pool.lease():
            pass
        assert conn.catalog_queries == 2
        assert conn.probes == 1
    finally:
        pool.shutdown()


def test_pg_pool_after_reset_ignores_non_pgvector_error_and_reuses_connection():
    from v3core.pg_pool import PgPool

    class ProgrammingError(Exception):
        pass

    class UndefinedObject(ProgrammingError):
        pass

    records = [
        (10, 6, "CREATE INDEX a USING ivfflat (embedding vector_cosine_ops) WITH (lists=100)"),
    ]
    conn = _PoolFakeConnection(records)
    connect_with_recall = vector_recall.with_recall_configuration(lambda: conn, cache_ttl=300.0)
    pool = PgPool(
        connect=connect_with_recall,
        after_reset=connect_with_recall.after_reset,
        max_connections=1,
        min_connections=0,
    )
    try:
        with pool.lease() as lease1:
            assert lease1.connection is conn
            # Simulate a non-pgvector server rejecting SET ivfflat.probes on release.
            conn.fail_on_set = UndefinedObject('unrecognized configuration parameter "ivfflat.probes"')

        # Non-pgvector error is ignored and the healthy connection returns to idle.
        assert pool.stats()["idle"] == 1
        assert pool.stats()["closed"] == 0
    finally:
        pool.shutdown()


def test_pg_pool_after_reset_discards_broken_connection_fail_closed():
    from v3core.pg_pool import PgPool

    class OperationalError(Exception):
        pass

    records = [
        (10, 6, "CREATE INDEX a USING ivfflat (embedding vector_cosine_ops) WITH (lists=100)"),
    ]
    conn = _PoolFakeConnection(records)
    connect_with_recall = vector_recall.with_recall_configuration(lambda: conn, cache_ttl=300.0)
    pool = PgPool(
        connect=connect_with_recall,
        after_reset=connect_with_recall.after_reset,
        max_connections=1,
        min_connections=0,
    )
    try:
        with pool.lease() as lease1:
            assert lease1.connection is conn
            conn.fail_on_set = OperationalError("server closed the connection unexpectedly")

        # Broken connection must be discarded fail-closed instead of returning to idle.
        assert conn.closed is True
        assert pool.stats()["idle"] == 0
        assert pool.stats()["closed"] == 1
    finally:
        pool.shutdown()


def test_pg_pool_after_reset_discards_connection_closed_during_hook():
    from v3core.pg_pool import PgPool

    conn = _PoolFakeConnection([])

    def _closing_hook(c):
        c.closed = True

    pool = PgPool(
        connect=lambda: conn,
        after_reset=_closing_hook,
        max_connections=1,
        min_connections=0,
    )
    try:
        with pool.lease():
            pass
        assert pool.stats()["idle"] == 0
        assert pool.stats()["closed"] == 1
    finally:
        pool.shutdown()


def test_pg_pool_rejects_non_callable_after_reset():
    from v3core.pg_pool import PgPool

    with pytest.raises(TypeError, match="after_reset"):
        PgPool(connect=lambda: None, max_connections=1, after_reset="invalid")  # type: ignore[arg-type]


def test_reapply_connection_recall_restores_autocommit_and_skips_transaction():
    conn = _CatalogConnection([], autocommit=False, transaction_status=0)
    assert vector_recall.reapply_connection_recall(conn, 64) is True
    statements = [statement for cursor in conn.cursors for statement, _ in cursor.statements]
    assert statements == ["SET ivfflat.probes = 64"]
    assert conn.autocommit is False

    tx_conn = _CatalogConnection([], autocommit=False, transaction_status=2)
    assert vector_recall.reapply_connection_recall(tx_conn, 64) is False
    assert tx_conn.cursors == []
    assert tx_conn.autocommit is False

