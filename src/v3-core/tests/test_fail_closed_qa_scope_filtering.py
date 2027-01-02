# -*- coding: utf-8 -*-
"""Regression tests for centralized fail-closed QA scope filtering and cache isolation."""
from __future__ import annotations

import contextlib
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
for _p in (str(_CORE_SRC), str(_CORE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v3core import memory_scope as ms  # noqa: E402
from v3core import recall_pool as rp  # noqa: E402
from v3core.evidence_selection import (  # noqa: E402
    PgBoundedComplementProvider,
    fetch_bounded_complements,
)
from v3core.memory_scope import (  # noqa: E402
    ReadContext,
    qa_scope_sql_filter,
    read_context_cache_key,
    resolve_qa_scope_sql_filter,
)
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.recall_snapshots import (  # noqa: E402
    _qa_scope_where_clause,
    _qa_snapshot_fetch_raw,
    _qa_snapshot_is_warm,
    _qa_snapshot_load,
    warm_qa_snapshot,
)
from v3core.revision_guard import mixed_summary_fallback_units  # noqa: E402


class _DummyConn:
    autocommit = True
    closed = False

    def cursor(self):
        class _Cur:
            def execute(self, sql, params=None):
                return None

            def fetchone(self):
                return (0, 0)

            def fetchall(self):
                return []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return _Cur()

    def rollback(self):
        pass

    def close(self):
        self.closed = True


class _FakeQaDB:
    """In-memory qa_pairs table recording every executed SQL statement."""

    def __init__(self, rows: list[tuple]) -> None:
        # Row format: (id, timestamp, question, answer, session_id, scope, project_id)
        self.rows = list(rows)
        self.executed: list[tuple[str, tuple]] = []

    def _filter(self, sql: str, params: tuple) -> list[tuple]:
        s = " ".join(str(sql).split())
        if "WHERE FALSE" in s or "AND FALSE" in s:
            return []
        out = list(self.rows)
        p_idx = 0
        if "WHERE id > %s" in s:
            cutoff = int(params[p_idx])
            p_idx += 1
            out = [r for r in out if r[0] > cutoff]
        if "project_id = %s" in s:
            proj = params[p_idx]
            p_idx += 1
            out = [r for r in out if r[5] == "global" or (r[5] == "project" and r[6] == proj)]
        elif "scope IS NULL" in s:
            out = [r for r in out if r[5] in (None, "", "global")]
        return out

    def cursor(self):
        db = self

        class _Cur:
            def __init__(self):
                self._one = None
                self._all = []

            def execute(self, sql, params=None):
                s = " ".join(str(sql).split())
                p = tuple(params) if params is not None else ()
                db.executed.append((s, p))
                matched = db._filter(s, p)
                if s.startswith("SELECT count(*), COALESCE(max(id), 0)"):
                    cnt = len(matched)
                    max_id = max((r[0] for r in matched), default=0)
                    self._one = (cnt, max_id)
                    self._all = [self._one]
                else:
                    self._all = [(r[0], r[1], r[2], r[3], r[4]) for r in matched]
                    self._one = self._all[0] if self._all else None

            def fetchone(self):
                return self._one

            def fetchall(self):
                return list(self._all)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return _Cur()


# ── Requirement 1: centralized helper in memory_scope.py ─────────────────────


@pytest.mark.parametrize(
    "reader",
    [
        ReadContext(project_id="proj-a"),
        ReadContext(agent_id="agent-a"),
        ReadContext(session_id="sess-a"),
        ReadContext(unrestricted=True, include_scopes=("project",)),
    ],
)
def test_resolve_qa_scope_sql_filter_fails_closed_for_scoped_readers(monkeypatch, reader):
    monkeypatch.setattr(ms, "has_table_scope_columns", lambda cur, table: False)
    res_missing = resolve_qa_scope_sql_filter(object(), reader, alias="q")
    assert res_missing.fail_closed is True
    assert res_missing.has_scope_columns is False
    assert res_missing.sql == "FALSE"
    assert res_missing.params == ()

    monkeypatch.setattr(ms, "has_table_scope_columns", lambda cur, table: True)
    res_present = resolve_qa_scope_sql_filter(object(), reader, alias="q")
    expected_sql, expected_params = qa_scope_sql_filter(reader, alias="q")
    assert res_present.fail_closed is False
    assert res_present.has_scope_columns is True
    assert res_present.sql == expected_sql
    assert res_present.params == tuple(expected_params)


@pytest.mark.parametrize("reader", [None, ReadContext(unrestricted=True)])
def test_resolve_qa_scope_sql_filter_preserves_legacy_readers(monkeypatch, reader):
    monkeypatch.setattr(ms, "has_table_scope_columns", lambda cur, table: False)
    res_missing = resolve_qa_scope_sql_filter(object(), reader, alias="q")
    assert res_missing.fail_closed is False
    assert res_missing.has_scope_columns is False
    assert res_missing.sql == ""
    assert res_missing.params == ()

    monkeypatch.setattr(ms, "has_table_scope_columns", lambda cur, table: True)
    res_present = resolve_qa_scope_sql_filter(object(), reader, alias="q")
    expected_sql, expected_params = qa_scope_sql_filter(reader, alias="q")
    assert res_present.fail_closed is False
    assert res_present.has_scope_columns is True
    assert res_present.sql == expected_sql
    assert res_present.params == tuple(expected_params)


# ── Requirement 2: recall_snapshots.py fail-closed & unpoisoned cache ────────


def test_qa_scope_where_clause_fails_closed_for_scoped_and_preserves_legacy(monkeypatch):
    rc_a = ReadContext(project_id="proj-a")

    # Patch via memory_scope
    monkeypatch.setattr(ms, "has_table_scope_columns", lambda cur, table: False)
    assert _qa_scope_where_clause(object(), rc_a) == (" WHERE FALSE", ())
    assert _qa_scope_where_clause(object(), None) == ("", ())
    assert _qa_scope_where_clause(object(), ReadContext(unrestricted=True)) == ("", ())

    # Patch via recall_pool hook
    monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: True)
    where_sql, params = _qa_scope_where_clause(object(), rc_a)
    assert "project_id = %s" in where_sql
    assert params == ("proj-a",)


def test_qa_snapshot_fetch_raw_and_load_fail_closed_without_poisoning_cache(monkeypatch):
    db = _FakeQaDB([
        (1, "2026-12-01", "global q", "global a", "s0", "global", None),
        (2, "2026-12-01", "proj a q", "proj a a", "sa", "project", "proj-a"),
        (3, "2026-12-01", "proj b secret", "proj b secret a", "sb", "project", "proj-b"),
    ])
    pool = PgPool(connect=_DummyConn, max_connections=2, min_connections=0)
    rc_a = ReadContext(project_id="proj-a")
    scope_key_a = read_context_cache_key(rc_a)
    try:
        # Transient catalog error / unmigrated table -> has_table_scope_columns returns False
        monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: False)
        cur = db.cursor()

        raw = _qa_snapshot_fetch_raw(pool, cur, (3, 3), read_context=rc_a)
        assert raw is None
        assert db.executed == []
        assert _qa_snapshot_is_warm(pool, scope_key=scope_key_a) is False

        snap = _qa_snapshot_load(None, pool, cur, (3, 3), {}, read_context=rc_a)
        assert snap is None
        assert db.executed == []
        assert _qa_snapshot_is_warm(pool, scope_key=scope_key_a) is False
        lru = getattr(pool, "_prefetch_qa_snapshot_lru")
        slot_a = lru[scope_key_a]
        assert slot_a["rows"] is None
        assert slot_a["in_flight"] is None

        # Subsequent healthy read populates cleanly with only global + proj-a rows
        monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: True)
        snap_ok = _qa_snapshot_load(None, pool, cur, (2, 2), {}, read_context=rc_a)
        assert snap_ok is not None
        assert [r[0] for r in snap_ok["rows"]] == [1, 2]
        assert _qa_snapshot_is_warm(pool, scope_key=scope_key_a) is True

        # A later transient catalog error on version bump must not wipe or poison warm proj-a rows
        db.executed.clear()
        monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: False)
        raw_transient = _qa_snapshot_fetch_raw(pool, cur, (3, 4), read_context=rc_a)
        assert raw_transient is None
        assert db.executed == []
        assert [r[0] for r in slot_a["rows"]] == [1, 2]
        assert slot_a["in_flight"] is None
    finally:
        pool.shutdown(timeout=2.0)


def test_warm_qa_snapshot_fails_closed_for_scoped_reader(monkeypatch):
    db = _FakeQaDB([
        (1, "2026-12-01", "proj b secret", "proj b a", "sb", "project", "proj-b"),
    ])
    pool = PgPool(connect=_DummyConn, max_connections=2, min_connections=0)
    rc_a = ReadContext(project_id="proj-a")

    class _FakeConn:
        def cursor(self):
            return db.cursor()

        def rollback(self):
            pass

    @contextlib.contextmanager
    def _fake_lease(pg, timeout=5, deadline=None):
        yield _FakeConn()

    monkeypatch.setattr(rp, "_lease_pg_connection", _fake_lease)
    monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: False)
    try:
        warmed = warm_qa_snapshot(SimpleNamespace(pool=pool), {}, read_context=rc_a)
        assert warmed is False
        assert db.executed == []
        assert _qa_snapshot_is_warm(pool, scope_key=read_context_cache_key(rc_a)) is False
    finally:
        pool.shutdown(timeout=2.0)


def test_qa_snapshot_fail_closed_releases_in_flight_handle_for_waiting_followers(monkeypatch):
    db = _FakeQaDB([
        (1, "2026-12-01", "proj b secret", "proj b a", "sb", "project", "proj-b"),
    ])
    pool = PgPool(connect=_DummyConn, max_connections=2, min_connections=0)
    rc_a = ReadContext(project_id="proj-a")
    scope_key_a = read_context_cache_key(rc_a)

    leader_entered = threading.Event()
    release_leader = threading.Event()

    def _blocking_has_scope(cur, table):
        leader_entered.set()
        release_leader.wait(timeout=3.0)
        return False

    monkeypatch.setattr(rp, "has_table_scope_columns", _blocking_has_scope)

    results: dict[str, object] = {}

    def _run_leader():
        results["leader"] = _qa_snapshot_load(None, pool, db.cursor(), (1, 1), {}, read_context=rc_a)

    def _run_follower():
        results["follower"] = _qa_snapshot_load(None, pool, db.cursor(), (1, 1), {}, read_context=rc_a)

    try:
        t_leader = threading.Thread(target=_run_leader, daemon=True)
        t_leader.start()
        assert leader_entered.wait(timeout=2.0), "leader did not reach scope check"

        t_follower = threading.Thread(target=_run_follower, daemon=True)
        t_follower.start()
        # Give follower a brief moment to observe in_flight and enter wait
        threading.Event().wait(0.05)

        release_leader.set()
        t_leader.join(timeout=2.0)
        t_follower.join(timeout=2.0)

        assert not t_leader.is_alive(), "leader deadlocked"
        assert not t_follower.is_alive(), "follower deadlocked waiting on aborted in_flight handle"
        assert results["leader"] is None
        assert results["follower"] is None
        assert db.executed == []
        slot_a = getattr(pool, "_prefetch_qa_snapshot_lru")[scope_key_a]
        assert slot_a["in_flight"] is None
        assert slot_a["rows"] is None
    finally:
        release_leader.set()
        pool.shutdown(timeout=2.0)


@pytest.mark.parametrize("reader", [None, ReadContext(unrestricted=True)])
def test_qa_snapshot_legacy_readers_continue_working_without_scope_columns(monkeypatch, reader):
    db = _FakeQaDB([
        (1, "2026-12-01", "legacy q1", "legacy a1", "s1", None, None),
        (2, "2026-12-01", "legacy q2", "legacy a2", "s2", None, None),
    ])
    pool = PgPool(connect=_DummyConn, max_connections=2, min_connections=0)
    monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: False)
    try:
        snap = _qa_snapshot_load(None, pool, db.cursor(), (2, 2), {}, read_context=reader)
        assert snap is not None
        assert [r[0] for r in snap["rows"]] == [1, 2]
    finally:
        pool.shutdown(timeout=2.0)


# ── Requirement 3: evidence_selection.py fail-closed & no fabricated global ──


class _FakeAdjacentQaPg:
    def __init__(self, rows: list[tuple]) -> None:
        self.rows = list(rows)
        self.executed: list[tuple[str, tuple]] = []

    @contextlib.contextmanager
    def lease(self, timeout=2.0):
        pg = self

        class _Cur:
            def __init__(self):
                self._one = None
                self._all = []

            def execute(self, sql, params=None):
                s = " ".join(str(sql).split())
                p = tuple(params) if params is not None else ()
                pg.executed.append((s, p))
                if "to_regclass('public.qa_pairs')" in s:
                    self._one = ("public.qa_pairs", None)
                    self._all = [self._one]
                else:
                    self._all = list(pg.rows)
                    self._one = self._all[0] if self._all else None

            def fetchone(self):
                return self._one

            def fetchall(self):
                return list(self._all)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        yield SimpleNamespace(cursor=lambda: _Cur(), autocommit=True, rollback=lambda: None)


def test_evidence_selection_adjacent_qas_fails_closed_for_scoped_reader(monkeypatch):
    monkeypatch.setattr(ms, "has_table_scope_columns", lambda cur, table: False)
    pg = _FakeAdjacentQaPg([
        (201, 202, "2026-12-01", "proj-b secret q", "proj-b secret a", "sess-shared", None, None, None),
    ])
    anchor = SimpleNamespace(source_id="qa_201", kind="qa")
    rc_a = ReadContext(project_id="proj-a")

    provider = PgBoundedComplementProvider(pg, reader=rc_a)
    accepted, decisions = fetch_bounded_complements([anchor], reader=rc_a, provider=provider)
    assert accepted == []
    assert decisions == []
    # Only the to_regclass check ran; no unfiltered SELECT against public.qa_pairs was issued
    assert len(pg.executed) == 1
    assert "to_regclass('public.qa_pairs')" in pg.executed[0][0]


@pytest.mark.parametrize("reader", [None, ReadContext(unrestricted=True)])
def test_evidence_selection_adjacent_qas_preserves_legacy_without_fabricating_global(monkeypatch, reader):
    monkeypatch.setattr(ms, "has_table_scope_columns", lambda cur, table: False)
    pg = _FakeAdjacentQaPg([
        (201, 202, "2026-12-01", "legacy adjacent q", "legacy adjacent a", "sess-legacy", None, None, None),
    ])
    anchor = SimpleNamespace(source_id="qa_201", kind="qa")

    provider = PgBoundedComplementProvider(pg, reader=reader)
    accepted, decisions = fetch_bounded_complements([anchor], reader=reader, provider=provider)
    assert [c.source_id for c in accepted] == ["qa_202"]
    assert accepted[0].memory_scope is None
    assert decisions[0]["status"] == "accepted"


# ── Requirement 4: revision_guard.py fail-closed ─────────────────────────────


class _FakeFallbackQaPg:
    def __init__(self, rows: list[tuple]) -> None:
        self.rows = list(rows)
        self.executed: list[tuple[str, tuple]] = []

    @contextlib.contextmanager
    def lease(self, timeout=2.0):
        pg = self

        class _Cur:
            def __init__(self):
                self._one = None
                self._all = []

            def execute(self, sql, params=None):
                s = " ".join(str(sql).split())
                p = tuple(params) if params is not None else ()
                pg.executed.append((s, p))
                if "to_regclass('public.qa_pairs')" in s:
                    self._one = ("public.qa_pairs", None)
                    self._all = [self._one]
                else:
                    self._all = list(pg.rows)
                    self._one = self._all[0] if self._all else None

            def fetchone(self):
                return self._one

            def fetchall(self):
                return list(self._all)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        yield SimpleNamespace(cursor=lambda: _Cur())


def test_revision_guard_mixed_summary_fallback_fails_closed_for_scoped_reader(monkeypatch):
    monkeypatch.setattr(ms, "has_table_scope_columns", lambda cur, table: False)
    pg = _FakeFallbackQaPg([
        (303, "2026-12-01", "proj-b secret q", "proj-b secret a", "sess-b"),
    ])
    rc_a = ReadContext(project_id="proj-a")

    units = mixed_summary_fallback_units(pg, affected_qa_ids=[303], reader=rc_a)
    assert units == []
    # Only to_regclass ran; no unfiltered qa_pairs query was executed
    assert len(pg.executed) == 1
    assert "to_regclass('public.qa_pairs')" in pg.executed[0][0]


@pytest.mark.parametrize("reader", [None, ReadContext(unrestricted=True)])
def test_revision_guard_mixed_summary_fallback_preserves_legacy_readers(monkeypatch, reader):
    monkeypatch.setattr(ms, "has_table_scope_columns", lambda cur, table: False)
    pg = _FakeFallbackQaPg([
        (303, "2026-12-01", "legacy q", "legacy a", "sess-legacy"),
    ])

    units = mixed_summary_fallback_units(pg, affected_qa_ids=[303], reader=reader)
    assert [u["source_id"] for u in units] == ["qa_303"]
    assert units[0]["qa_id"] == 303
