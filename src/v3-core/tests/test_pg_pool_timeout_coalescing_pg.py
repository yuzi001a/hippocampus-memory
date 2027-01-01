# -*- coding: utf-8 -*-
"""Real-PostgreSQL integration tests for statement_timeout coalescing and split-lease snapshots.

Opt-in via ``HIPPOCAMPUS_CI_PG_DSN`` (disposable loopback CI database).
Creates an isolated schema per test module and drops it on teardown.
"""
from __future__ import annotations

import re
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from _pg_dsn import require_pg_test_dsn

pytestmark = pytest.mark.pg_integration

_TEST_DSN, _parsed_dsn = require_pg_test_dsn(
    "HIPPOCAMPUS_CI_PG_DSN",
    skip_context="pg_pool timeout coalescing & split-lease real-PG integration test",
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from v3core import recall_pool as rp
from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
from v3core.pg_pool import DEFAULT_STATEMENT_TIMEOUT_COALESCE_MS, PgPool
from v3core.vector_recall import query_with_exact_fallback


def _connect_real():
    import psycopg2._psycopg as _psycopg

    return _psycopg._connect(_TEST_DSN)


class _SpyCursor:
    """Wraps a real psycopg2 cursor to count SET statement_timeout commands."""

    def __init__(self, real_cur, executed: list[str]) -> None:
        self._real = real_cur
        self._executed = executed

    def execute(self, operation, params=None):
        self._executed.append(str(operation))
        if params is None:
            return self._real.execute(operation)
        return self._real.execute(operation, params)

    def __enter__(self):
        self._real.__enter__()
        return self

    def __exit__(self, *args):
        return self._real.__exit__(*args)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _SpyConnection:
    """Wraps a real psycopg2 connection to record executed SQL statements."""

    def __init__(self, real_conn, executed: list[str]) -> None:
        self._real = real_conn
        self._executed = executed

    def cursor(self, *args, **kwargs):
        return _SpyCursor(self._real.cursor(*args, **kwargs), self._executed)

    @property
    def autocommit(self):
        return self._real.autocommit

    @autocommit.setter
    def autocommit(self, value):
        self._real.autocommit = value

    @property
    def closed(self):
        return self._real.closed

    def close(self):
        return self._real.close()

    def rollback(self):
        return self._real.rollback()

    def get_transaction_status(self):
        return self._real.get_transaction_status()

    def __getattr__(self, name):
        return getattr(self._real, name)


def test_real_pg_coalesced_timeout_and_discard_all_reset():
    executed: list[str] = []

    def _connect():
        return _SpyConnection(_connect_real(), executed)

    pool = PgPool(connect=_connect, max_connections=2, min_connections=0, connect_timeout=5.0)
    try:
        # 1) Newly acquired deadline lease: first query does not send a second SET statement_timeout
        dl = PrefetchDeadline(budget_s=6.5)
        with pool.lease(deadline=dl) as lease:
            with lease.connection.cursor() as cur:
                cur.execute("SHOW statement_timeout")
                active_timeout = cur.fetchone()[0]
                assert active_timeout != "0"
                cur.execute("BEGIN")
                cur.execute("SET LOCAL enable_indexscan = off")
                cur.execute("SELECT 1")
                assert cur.fetchone()[0] == 1
                cur.execute("COMMIT")
        set_timeouts = [s for s in executed if s.startswith("SET statement_timeout")]
        assert len(set_timeouts) == 1
        assert "DISCARD ALL" in executed

        # 2) Subsequent non-deadline lease observes reset session state (no leaked timeout)
        with pool.lease() as lease:
            with lease.connection.cursor() as cur:
                cur.execute("SHOW statement_timeout")
                reset_timeout = cur.fetchone()[0]
                assert reset_timeout == "0"
    finally:
        pool.shutdown(timeout=2.0)


def test_real_pg_tight_deadline_refresh_and_statement_timeout_enforcement():
    executed: list[str] = []

    def _connect():
        return _SpyConnection(_connect_real(), executed)

    pool = PgPool(connect=_connect, max_connections=2, min_connections=1, connect_timeout=5.0)
    try:
        dl = PrefetchDeadline(budget_s=0.45)
        with pool.lease(deadline=dl) as lease:
            with lease.connection.cursor() as cur:
                cur.execute("SELECT 1")
                assert cur.fetchone()[0] == 1
                # Sleep past coalescing threshold so the next SQL refreshes statement_timeout
                time.sleep((DEFAULT_STATEMENT_TIMEOUT_COALESCE_MS + 40) / 1000.0)
                cur.execute("SELECT 2")
                assert cur.fetchone()[0] == 2
                set_timeouts = [s for s in executed if s.startswith("SET statement_timeout")]
                assert len(set_timeouts) == 2

                # A query that exceeds the remaining tight timeout must raise PrefetchDeadlineExceeded
                with pytest.raises(PrefetchDeadlineExceeded):
                    cur.execute("SELECT pg_sleep(2)")
    finally:
        pool.shutdown(timeout=2.0)


def test_real_pg_split_lease_snapshot_parity(monkeypatch):
    schema = f"split_lease_pg_{uuid.uuid4().hex}"
    setup_conn = _connect_real()
    setup_conn.autocommit = True
    try:
        with setup_conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA "{schema}"')
            cur.execute(f'SET search_path TO "{schema}", public')
            cur.execute(
                """
                CREATE TABLE qa_pairs (
                    id SERIAL PRIMARY KEY,
                    timestamp TEXT,
                    question TEXT,
                    answer TEXT,
                    session_id TEXT,
                    scope TEXT,
                    project_id TEXT,
                    agent_id TEXT
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE topics (
                    topic_id TEXT PRIMARY KEY,
                    title TEXT,
                    summary TEXT,
                    body TEXT,
                    keywords TEXT[],
                    status TEXT DEFAULT 'active',
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                )
                """
            )
            cur.execute(
                "INSERT INTO qa_pairs (timestamp, question, answer, session_id) VALUES "
                "('2026-12-08', 'How does coalescing work?', 'PgPool coalesces statement_timeout updates.', 's1'), "
                "('2026-12-08', 'Other topic', 'Unrelated content', 's1')"
            )
            cur.execute(
                "INSERT INTO topics (topic_id, title, summary, body, keywords, status) VALUES "
                "('t_coalesce', 'Timeout Coalescing', 'Reduces round trips', 'PgPool skips redundant SET statement_timeout.', ARRAY['coalescing', 'pgpool'], 'active')"
            )

        def _connect():
            conn = _connect_real()
            conn.autocommit = True
            with conn.cursor() as c:
                c.execute(f'SET search_path TO "{schema}", public')
            return conn

        def _after_reset(conn):
            with conn.cursor() as c:
                c.execute(f'SET search_path TO "{schema}", public')

        pool = PgPool(
            connect=_connect,
            max_connections=2,
            min_connections=0,
            connect_timeout=5.0,
            after_reset=_after_reset,
        )
        try:
            fake_pg = SimpleNamespace(pool=pool, lease=pool.lease, is_connected=lambda: True)
            monkeypatch.setattr(rp, "_maybe_expand_query", lambda q, *a, **k: q)
            monkeypatch.setattr(rp, "_active_memory_reader_for", lambda *a, **k: None)

            assert rp.warm_qa_snapshot(fake_pg, {"prefetch": {"qa_snapshot_min_terms": 2}}) is True
            assert rp.warm_topic_snapshot(fake_pg, {"prefetch": {"qa_snapshot_min_terms": 2}}) is True
            assert len(pool._in_use) == 0

            in_use_seen: list[int] = []
            orig_qa_lookup = rp._qa_snapshot_lookup

            def _spy_qa(*args, **kwargs):
                in_use_seen.append(len(pool._in_use))
                return orig_qa_lookup(*args, **kwargs)

            monkeypatch.setattr(rp, "_qa_snapshot_lookup", _spy_qa)

            snap_hits, _ = rp.recall_pool(
                "coalescing pgpool timeout updates",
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
            assert in_use_seen == [0]
            assert len(pool._in_use) == 0

            # Parity with SQL fallback when snapshots are disabled
            sql_hits, _ = rp.recall_pool(
                "coalescing pgpool timeout updates",
                pg=fake_pg,
                config={"prefetch": {"qa_snapshot_min_terms": 0}},
                include_keyword=True,
                include_card_vector=False,
                include_topic=True,
                include_yin=False,
                include_notes=False,
                rerank_top_n=None,
                limit=5,
                telemetry_source="",
            )
            assert len(pool._in_use) == 0
            assert {h.source_id for h in snap_hits} == {h.source_id for h in sql_hits}
            assert "qa_1" in {h.source_id for h in snap_hits}
            assert "topic_t_coalesce" in {h.source_id for h in snap_hits}
        finally:
            pool.shutdown(timeout=2.0)
    finally:
        with setup_conn.cursor() as cur:
            cur.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
        setup_conn.close()
