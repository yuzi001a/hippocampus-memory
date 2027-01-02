# -*- coding: utf-8 -*-
"""Unit tests for statement_timeout coalescing and split-lease keyword snapshot scans."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
if str(V3CORE_SRC) not in sys.path:
    sys.path.insert(0, str(V3CORE_SRC))

from v3core import recall_pool as rp
from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
from v3core.pg_pool import (
    DEFAULT_STATEMENT_TIMEOUT_COALESCE_MS,
    PgPool,
    _is_lightweight_txn_control_sql,
)
from v3core.vector_recall import query_with_exact_fallback


class _RecordingCursor:
    def __init__(self, conn: "_RecordingConn") -> None:
        self.connection = conn
        self._last_sql = ""
        self._last_params = None

    def execute(self, sql, params=None):
        text = str(sql)
        self._last_sql = text
        self._last_params = params
        self.connection.executed.append(text)
        hook = self.connection.on_execute
        if hook is not None:
            hook(text, params, self.connection)

    def executemany(self, sql, seq_of_params):
        text = str(sql)
        self._last_sql = text
        self.connection.executed.append(text)

    def callproc(self, procname, params=None):
        self.connection.executed.append(f"CALL {procname}")

    def fetchone(self):
        if "SELECT EXISTS" in self._last_sql:
            return (True,)
        return (1,)

    def fetchall(self):
        if self.connection.fetchall_results:
            return self.connection.fetchall_results.pop(0)
        return []

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _RecordingConn:
    def __init__(self, *, on_execute=None, fetchall_results=None) -> None:
        self.autocommit = True
        self.closed = False
        self.executed: list[str] = []
        self.on_execute = on_execute
        self.fetchall_results = list(fetchall_results or [])
        self._in_txn = False

    def cursor(self):
        return _RecordingCursor(self)

    def get_transaction_status(self):
        return 2 if self._in_txn else 0

    def rollback(self):
        self._in_txn = False
        self.executed.append("ROLLBACK_METHOD")

    def close(self):
        self.closed = True


def _timeout_cmds(executed: list[str]) -> list[str]:
    return [sql for sql in executed if sql.startswith("SET statement_timeout")]


def test_lightweight_txn_control_matcher():
    assert _is_lightweight_txn_control_sql("BEGIN") is True
    assert _is_lightweight_txn_control_sql("  begin; ") is True
    assert _is_lightweight_txn_control_sql("BEGIN READ ONLY") is True
    assert _is_lightweight_txn_control_sql("COMMIT") is True
    assert _is_lightweight_txn_control_sql("ROLLBACK") is True
    assert _is_lightweight_txn_control_sql("SET LOCAL enable_indexscan = off") is True
    assert _is_lightweight_txn_control_sql("SET LOCAL enable_seqscan = on;") is True
    # Multi-statement or non-txn-control SQL must NOT be skipped
    assert _is_lightweight_txn_control_sql("BEGIN; SELECT 1") is False
    assert _is_lightweight_txn_control_sql("SET statement_timeout = 100") is False
    assert _is_lightweight_txn_control_sql("SELECT 1") is False
    assert _is_lightweight_txn_control_sql(None) is False


def test_first_query_skips_redundant_statement_timeout_on_new_and_idle_lease():
    conns: list[_RecordingConn] = []

    def _connect():
        c = _RecordingConn()
        conns.append(c)
        return c

    pool = PgPool(connect=_connect, max_connections=2, min_connections=0, connect_timeout=5.0)
    try:
        # 1) New connection path
        dl1 = PrefetchDeadline(budget_s=6.5)
        with pool.lease(deadline=dl1) as lease:
            assert lease.statement_timeout_applied_at is not None
            with lease.connection.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        assert len(_timeout_cmds(conns[0].executed)) == 1
        assert "DISCARD ALL" in conns[0].executed

        # 2) Idle reuse path
        conns[0].executed.clear()
        dl2 = PrefetchDeadline(budget_s=6.5)
        with pool.lease(deadline=dl2) as lease:
            assert lease.statement_timeout_applied_at is not None
            with lease.connection.cursor() as cur:
                cur.execute("SELECT 2")
                cur.fetchone()
        assert len(conns) == 1
        assert len(_timeout_cmds(conns[0].executed)) == 1
        assert "DISCARD ALL" in conns[0].executed
    finally:
        pool.shutdown(timeout=2.0)


def test_query_with_exact_fallback_coalesces_timeout_updates_and_skips_txn_control():
    # Simulate ANN returning empty rows -> triggers exact fallback sequence:
    # BEGIN, ANN SELECT, SET LOCAL enable_indexscan = off, SET LOCAL enable_seqscan = on,
    # retry SELECT, SELECT EXISTS, COMMIT (7 SQL commands total).
    created: list[_RecordingConn] = []

    def _connect():
        c = _RecordingConn(fetchall_results=[[], [("row1",)]])
        created.append(c)
        return c

    pool = PgPool(connect=_connect, max_connections=2, min_connections=0, connect_timeout=5.0)
    try:
        dl = PrefetchDeadline(budget_s=6.5)
        with pool.lease(deadline=dl) as lease:
            with lease.connection.cursor() as cur:
                rows, used_fallback = query_with_exact_fallback(
                    cur,
                    "SELECT id FROM topics ORDER BY embedding <=> %s::vector LIMIT 5",
                    ("[0.1]",),
                    table="topics",
                    context="test_coalesce",
                )
        assert used_fallback is True
        assert rows == [("row1",)]
        # Only the initial lease-setup SET statement_timeout was sent (0 refreshes).
        assert len(_timeout_cmds(created[0].executed)) == 1
    finally:
        pool.shutdown(timeout=2.0)


def test_query_with_exact_fallback_refreshes_once_on_drift_and_skips_set_local_and_commit(monkeypatch):
    fake_now = [1000.0]

    def _fake_monotonic() -> float:
        return fake_now[0]

    monkeypatch.setattr("v3core._deadline.time.monotonic", _fake_monotonic)
    monkeypatch.setattr("v3core.pg_pool.time.monotonic", _fake_monotonic)

    created: list[_RecordingConn] = []

    def _on_execute(sql: str, params, conn: _RecordingConn):
        # Simulate the initial ANN query taking 150ms (> 100ms coalesce threshold)
        if sql.startswith("SELECT id FROM topics") and len(conn.fetchall_results) == 2:
            fake_now[0] += (DEFAULT_STATEMENT_TIMEOUT_COALESCE_MS + 50) / 1000.0

    def _connect():
        c = _RecordingConn(on_execute=_on_execute, fetchall_results=[[], [("row1",)]])
        created.append(c)
        return c

    pool = PgPool(connect=_connect, max_connections=2, min_connections=0, connect_timeout=5.0)
    try:
        dl = PrefetchDeadline(budget_s=6.5)
        with pool.lease(deadline=dl) as lease:
            with lease.connection.cursor() as cur:
                rows, used_fallback = query_with_exact_fallback(
                    cur,
                    "SELECT id FROM topics ORDER BY embedding <=> %s::vector LIMIT 5",
                    ("[0.1]",),
                    table="topics",
                    context="test_drift",
                )
        assert used_fallback is True
        assert rows == [("row1",)]
        # 1 initial SET on lease setup + 1 refresh before retry SELECT (SET LOCAL & COMMIT skipped).
        timeouts = _timeout_cmds(created[0].executed)
        assert len(timeouts) == 2
        # Verify SET LOCAL statements ran BEFORE the refresh (not triggering their own refreshes)
        idx_set_local = created[0].executed.index("SET LOCAL enable_indexscan = off")
        idx_second_timeout = [
            i for i, s in enumerate(created[0].executed) if s.startswith("SET statement_timeout")
        ][1]
        assert idx_second_timeout > idx_set_local
    finally:
        pool.shutdown(timeout=2.0)


def test_tight_deadline_refreshes_timeout_and_expired_deadline_fails_before_db(monkeypatch):
    fake_now = [2000.0]

    def _fake_monotonic() -> float:
        return fake_now[0]

    monkeypatch.setattr("v3core._deadline.time.monotonic", _fake_monotonic)
    monkeypatch.setattr("v3core.pg_pool.time.monotonic", _fake_monotonic)

    created: list[_RecordingConn] = []

    def _connect():
        c = _RecordingConn()
        created.append(c)
        return c

    pool = PgPool(connect=_connect, max_connections=2, min_connections=1, connect_timeout=5.0)
    try:
        # Tight 80ms budget: half remaining budget clamps effective threshold below 100ms
        dl = PrefetchDeadline(budget_s=0.08)
        with pool.lease(deadline=dl) as lease:
            with lease.connection.cursor() as cur:
                cur.execute("SELECT 1")
                assert len(_timeout_cmds(created[0].executed)) == 1
                # Advance 35ms (remaining=45ms, threshold=min(100, 22)=22ms -> must refresh!)
                fake_now[0] += 0.035
                cur.execute("SELECT 2")
                assert len(_timeout_cmds(created[0].executed)) == 2
                assert 44 <= lease.statement_timeout_ms <= 45

                # Advance past deadline: even lightweight BEGIN and fetchone fail immediately
                fake_now[0] += 0.060
                before_count = len(created[0].executed)
                with pytest.raises(PrefetchDeadlineExceeded):
                    cur.execute("BEGIN")
                with pytest.raises(PrefetchDeadlineExceeded):
                    cur.fetchone()
                # Zero DB commands executed after deadline expired
                assert len(created[0].executed) == before_count
    finally:
        pool.shutdown(timeout=2.0)


class _SnapshotFakeCursor:
    def __init__(self, conn: "_SnapshotFakeConn") -> None:
        self.connection = conn
        self._last_sql = ""
        self._last_params = None

    def execute(self, sql, params=None):
        self._last_sql = str(sql)
        self._last_params = params
        self.connection.executed.append(self._last_sql)

    def fetchone(self):
        sql = self._last_sql.lower()
        if "from qa_pairs" in sql and "count(*)" in sql:
            rows = self.connection.qa_rows
            max_id = max((r[0] for r in rows), default=0)
            return (len(rows), max_id)
        if "from topics" in sql and "count(*)" in sql:
            rows = self.connection.topic_rows
            max_tid = max((r[0] for r in rows), default="")
            return (len(rows), max_tid, "2026-12-08T00:00:00Z")
        if "information_schema.columns" in sql:
            return (0,)
        if "to_regclass" in sql:
            return (None,)
        return (0,)

    def fetchall(self):
        sql = self._last_sql.lower()
        if sql.lstrip().startswith("with "):
            raise RuntimeError("fake cursor does not emulate combined CTE")
        if "unnest(" in sql and "qa_pairs" in sql and "group by p" in sql:
            pats = self._last_params[0] if self._last_params else []
            out = []
            for p in pats:
                needle = str(p).strip("%").lower()
                cnt = sum(
                    1 for r in self.connection.qa_rows
                    if needle in (r[2] or "").lower() or needle in (r[3] or "").lower()
                )
                out.append((p, cnt))
            return out
        if "from qa_pairs" in sql and "question, answer" in sql:
            if "where id >" in sql:
                min_id = self._last_params[0] if self._last_params else 0
                return [r for r in self.connection.qa_rows if r[0] > min_id]
            if "ilike" in sql:
                pat = str(self._last_params[0]).strip("%").lower() if self._last_params else ""
                return [
                    (r[0], r[1], r[2], r[3])
                    for r in self.connection.qa_rows
                    if pat in (r[2] or "").lower() or pat in (r[3] or "").lower()
                ]
            return list(self.connection.qa_rows)
        if "from topics" in sql and "topic_id, title, summary, body" in sql:
            if "keywords" in sql and "ilike" not in sql:
                return list(self.connection.topic_rows)
            # Topic SQL fallback
            terms = []
            if self._last_params:
                for p in self._last_params:
                    if isinstance(p, str) and p.startswith("%") and p.endswith("%"):
                        t = p.strip("%").lower()
                        if t not in terms:
                            terms.append(t)
            matched = []
            for r in self.connection.topic_rows:
                hay = f"{r[1]} {r[2]} {r[3]} {' '.join(r[4] or [])}".lower()
                if any(t in hay for t in terms):
                    matched.append((r[0], r[1], r[2], r[3]))
            return matched
        return []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _SnapshotFakeConn:
    def __init__(self, qa_rows, topic_rows) -> None:
        self.autocommit = True
        self.closed = False
        self.qa_rows = qa_rows
        self.topic_rows = topic_rows
        self.executed: list[str] = []

    def cursor(self):
        return _SnapshotFakeCursor(self)

    def rollback(self):
        pass

    def close(self):
        self.closed = True


def test_warm_qa_and_topic_snapshot_lookups_release_pool_lease_before_matching(monkeypatch):
    qa_rows = [
        (10, "2026-12-08", "Alpha beta gamma", "Delta epsilon connection pool", "s1"),
        (11, "2026-12-08", "Unrelated question", "Nothing here", "s1"),
    ]
    topic_rows = [
        ("t_01", "Alpha Topic", "Summary beta", "Body gamma delta epsilon", ["alpha", "pool"]),
        ("t_02", "Other Topic", "Other summary", "Other body", ["other"]),
    ]

    pool = PgPool(
        connect=lambda: _SnapshotFakeConn(qa_rows, topic_rows),
        max_connections=2,
        min_connections=0,
        connect_timeout=5.0,
    )
    try:
        fake_pg = SimpleNamespace(pool=pool, lease=pool.lease, is_connected=lambda: True)
        monkeypatch.setattr(rp, "_pg_is_connected", lambda pg, deadline=None: True)
        monkeypatch.setattr(rp, "_is_real_pg_cursor", lambda cur: True)
        monkeypatch.setattr(rp, "_maybe_expand_query", lambda q, *a, **k: q)
        monkeypatch.setattr(rp, "_active_memory_reader_for", lambda *a, **k: None)

        # Warm both snapshots first
        assert rp.warm_qa_snapshot(fake_pg, {"prefetch": {"qa_snapshot_min_terms": 2}}) is True
        assert rp.warm_topic_snapshot(fake_pg, {"prefetch": {"qa_snapshot_min_terms": 2}}) is True
        assert len(pool._in_use) == 0

        in_use_during_qa_lookup: list[int] = []
        in_use_during_topic_lookup: list[int] = []

        orig_qa_lookup = rp._qa_snapshot_lookup
        orig_topic_lookup = rp._topic_snapshot_lookup

        def _spy_qa_lookup(*args, **kwargs):
            in_use_during_qa_lookup.append(len(pool._in_use))
            return orig_qa_lookup(*args, **kwargs)

        def _spy_topic_lookup(*args, **kwargs):
            in_use_during_topic_lookup.append(len(pool._in_use))
            return orig_topic_lookup(*args, **kwargs)

        monkeypatch.setattr(rp, "_qa_snapshot_lookup", _spy_qa_lookup)
        monkeypatch.setattr(rp, "_topic_snapshot_lookup", _spy_topic_lookup)

        hits, _ = rp.recall_pool(
            "alpha beta gamma delta epsilon",
            pg=fake_pg,
            config={"prefetch": {"qa_snapshot_min_terms": 2}},
            include_keyword=True,
            include_card_vector=False,
            include_topic=True,
            include_yin=False,
            include_notes=False,
            rerank_top_n=None,
            limit=5,
            telemetry_source="",
        )
        assert in_use_during_qa_lookup == [0]
        assert in_use_during_topic_lookup == [0]
        assert len(pool._in_use) == 0
        hit_ids = {h.source_id for h in hits}
        assert "qa_10" in hit_ids
        assert "topic_t_01" in hit_ids
    finally:
        pool.shutdown(timeout=2.0)


def test_cold_snapshot_build_releases_lease_before_lowercasing_and_matches_sql_fallback(monkeypatch):
    qa_rows = [
        (10, "2026-12-08", "Alpha beta gamma", "Delta epsilon connection pool", "s1"),
        (11, "2026-12-08", "Another gamma note", "Beta testing details", "s1"),
    ]
    topic_rows = [
        ("t_01", "Alpha Topic", "Summary beta", "Body gamma delta epsilon", ["alpha", "pool"]),
    ]

    pool = PgPool(
        connect=lambda: _SnapshotFakeConn(qa_rows, topic_rows),
        max_connections=2,
        min_connections=0,
        connect_timeout=5.0,
    )
    try:
        fake_pg = SimpleNamespace(pool=pool, lease=pool.lease, is_connected=lambda: True)
        monkeypatch.setattr(rp, "_pg_is_connected", lambda pg, deadline=None: True)
        monkeypatch.setattr(rp, "_is_real_pg_cursor", lambda cur: True)
        monkeypatch.setattr(rp, "_maybe_expand_query", lambda q, *a, **k: q)
        monkeypatch.setattr(rp, "_active_memory_reader_for", lambda *a, **k: None)

        in_use_during_qa_prep: list[int] = []
        orig_prep = rp._prep_qa_snapshot_rows

        def _spy_prep(*args, **kwargs):
            in_use_during_qa_prep.append(len(pool._in_use))
            return orig_prep(*args, **kwargs)

        monkeypatch.setattr(rp, "_prep_qa_snapshot_rows", _spy_prep)

        # 1) Cold snapshot path: lowercasing runs with 0 connections in_use
        snap_hits, _ = rp.recall_pool(
            "alpha beta gamma delta epsilon",
            pg=fake_pg,
            config={"prefetch": {"qa_snapshot_min_terms": 2}},
            include_keyword=True,
            include_card_vector=False,
            include_topic=True,
            include_yin=False,
            include_notes=False,
            rerank_top_n=None,
            limit=5,
            telemetry_source="",
        )
        assert in_use_during_qa_prep == [0]
        assert len(pool._in_use) == 0

        # 2) Snapshot failure -> short-lived fallback lease acquires, fetches, releases
        lease_count = [0]
        orig_lease = pool.lease

        def _counting_lease(*args, **kwargs):
            lease_count[0] += 1
            return orig_lease(*args, **kwargs)

        fake_pg_fb = SimpleNamespace(pool=pool, lease=_counting_lease, is_connected=lambda: True)
        monkeypatch.setattr(rp, "_qa_snapshot_lookup", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        monkeypatch.setattr(rp, "_topic_snapshot_lookup", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))

        fb_hits, _ = rp.recall_pool(
            "alpha beta gamma delta epsilon",
            pg=fake_pg_fb,
            config={"prefetch": {"qa_snapshot_min_terms": 2}},
            include_keyword=True,
            include_card_vector=False,
            include_topic=True,
            include_yin=False,
            include_notes=False,
            rerank_top_n=None,
            limit=5,
            telemetry_source="",
        )
        # Lease 1 (metadata) + Lease 2 (SQL fallback) acquired and released cleanly
        assert lease_count[0] >= 2
        assert len(pool._in_use) == 0
        assert {h.source_id for h in fb_hits} == {h.source_id for h in snap_hits}
    finally:
        pool.shutdown(timeout=2.0)
