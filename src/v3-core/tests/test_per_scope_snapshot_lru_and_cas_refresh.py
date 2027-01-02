# -*- coding: utf-8 -*-
"""Unit tests for per-scope QA snapshot LRU and lock-free CAS TopicRecallCache refresh."""
from __future__ import annotations

import contextlib
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
if str(V3CORE_SRC) not in sys.path:
    sys.path.insert(0, str(V3CORE_SRC))

from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
from v3core.memory_scope import ReadContext, read_context_cache_key
from v3core.pg_pool import PgPool
from v3core import recall_pool as rp
from v3core.revision_guard import invalidate_recall_caches
from v3core.topic_recall_cache import TopicRecallCache, TopicRecallCacheCloseTimeout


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


class _ScopedFakeDB:
    """In-memory scoped qa_pairs table that evaluates project/global scope predicates."""

    def __init__(self, rows: list[tuple]) -> None:
        # Row format: (id, timestamp, question, answer, session_id, scope, project_id)
        self.rows = list(rows)
        self.executed: list[tuple[str, tuple]] = []

    def _filter(self, sql: str, params: tuple) -> list[tuple]:
        s = " ".join(str(sql).split())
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


def test_per_scope_lru_retains_alternating_scopes_and_evicts_lru(monkeypatch):
    monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: True)
    db = _ScopedFakeDB([
        (1, "2026-12-01", "global q", "global a", "s0", "global", None),
        (2, "2026-12-01", "proj a q", "proj a a", "sa", "project", "proj-a"),
        (3, "2026-12-01", "proj b q", "proj b a", "sb", "project", "proj-b"),
    ])
    pool = PgPool(connect=_DummyConn, max_connections=2, min_connections=0)
    try:
        rc_a = ReadContext(project_id="proj-a")
        rc_b = ReadContext(project_id="proj-b")
        cur = db.cursor()

        # First load for scope A (rows 1, 2)
        snap_a1 = rp._qa_snapshot_load(None, pool, cur, (2, 2), {}, read_context=rc_a)
        assert snap_a1 is not None
        assert [r[0] for r in snap_a1["rows"]] == [1, 2]

        # First load for scope B (rows 1, 3)
        snap_b1 = rp._qa_snapshot_load(None, pool, cur, (2, 3), {}, read_context=rc_b)
        assert snap_b1 is not None
        assert [r[0] for r in snap_b1["rows"]] == [1, 3]
        assert snap_a1 is not snap_b1
        assert snap_a1["lock"] is not snap_b1["lock"]
        assert snap_a1["term_cache"] is not snap_b1["term_cache"]

        # Alternating back to A and B must hit warm snapshots with ZERO SQL queries
        db.executed.clear()
        snap_a2 = rp._qa_snapshot_load(None, pool, cur, (2, 2), {}, read_context=rc_a)
        snap_b2 = rp._qa_snapshot_load(None, pool, cur, (2, 3), {}, read_context=rc_b)
        assert snap_a2 is snap_a1
        assert snap_b2 is snap_b1
        assert db.executed == []

        # Per-scope warm checks are isolated
        assert rp._qa_snapshot_is_warm(pool, scope_key=read_context_cache_key(rc_a)) is True
        assert rp._qa_snapshot_is_warm(pool, scope_key=read_context_cache_key(rc_b)) is True
        assert rp._qa_snapshot_is_warm(pool, scope_key=read_context_cache_key(ReadContext(project_id="proj-c"))) is False

        # Bounded LRU eviction: cap=2, touch A so B is LRU, add C -> B is evicted, A and C remain
        monkeypatch.setattr(rp, "_QA_SNAPSHOT_MAX_SCOPES", 2)
        _ = rp._qa_snapshot_cache_for_pool(pool, (2, 2), preserve_on_mismatch=True, scope_key=read_context_cache_key(rc_a))
        rc_c = ReadContext(project_id="proj-c")
        _ = rp._qa_snapshot_cache_for_pool(pool, (1, 1), preserve_on_mismatch=True, scope_key=read_context_cache_key(rc_c))
        lru = getattr(pool, "_prefetch_qa_snapshot_lru")
        assert len(lru) == 2
        assert read_context_cache_key(rc_a) in lru
        assert read_context_cache_key(rc_c) in lru
        assert read_context_cache_key(rc_b) not in lru

        # invalidate_recall_caches clears every slot in the LRU
        cleared = invalidate_recall_caches(pool)
        assert cleared["qa_snapshot"] is True
        assert len(lru) == 0
        assert snap_a1["rows"] is None
        assert rp._qa_snapshot_is_warm(pool, scope_key=read_context_cache_key(rc_a)) is False
    finally:
        pool.shutdown(timeout=2.0)


def test_scoped_insert_does_not_reload_other_scope_and_uses_incremental_delta(monkeypatch):
    monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: True)
    db = _ScopedFakeDB([
        (1, "2026-12-01", "global q", "global a", "s0", "global", None),
        (2, "2026-12-01", "proj a q1", "proj a a1", "sa", "project", "proj-a"),
        (3, "2026-12-01", "proj b q1", "proj b a1", "sb", "project", "proj-b"),
    ])
    pool = PgPool(connect=_DummyConn, max_connections=2, min_connections=0)
    try:
        rc_a = ReadContext(project_id="proj-a")
        rc_b = ReadContext(project_id="proj-b")

        class _FakeConn:
            def cursor(self):
                return db.cursor()

            def rollback(self):
                pass

        @contextlib.contextmanager
        def _fake_lease(pg, timeout=5, deadline=None):
            yield _FakeConn()

        monkeypatch.setattr(rp, "_lease_pg_connection", _fake_lease)
        fake_pg = SimpleNamespace(pool=pool, is_connected=lambda: True)
        cfg = {"prefetch": {"qa_snapshot_min_terms": 5}}

        # Warm both scopes independently without evicting each other
        assert rp.warm_qa_snapshot(fake_pg, cfg, read_context=rc_a) is True
        assert rp.warm_qa_snapshot(fake_pg, cfg, read_context=rc_b) is True
        assert rp._qa_snapshot_is_warm(pool, scope_key=read_context_cache_key(rc_a)) is True
        assert rp._qa_snapshot_is_warm(pool, scope_key=read_context_cache_key(rc_b)) is True

        # Insert a row into scope A only -> scope B's version is unchanged, ZERO reload for B
        db.rows.append((4, "2026-12-02", "proj a q2", "proj a a2", "sa", "project", "proj-a"))
        db.executed.clear()
        assert rp.warm_qa_snapshot(fake_pg, cfg, read_context=rc_b) is True
        # Only the scoped version COUNT/MAX query ran; no SELECT rows query
        assert len(db.executed) == 1
        assert db.executed[0][0].startswith("SELECT count(*), COALESCE(max(id), 0) FROM qa_pairs WHERE")
        assert db.executed[0][1] == ("proj-b",)

        # Now insert a row into scope B -> scope B must take the incremental delta path (WHERE id > 3 AND ...)
        db.rows.append((5, "2026-12-02", "proj b q2", "proj b a2", "sb", "project", "proj-b"))
        db.executed.clear()
        assert rp.warm_qa_snapshot(fake_pg, cfg, read_context=rc_b) is True
        assert len(db.executed) == 2
        assert db.executed[0][0].startswith("SELECT count(*), COALESCE(max(id), 0) FROM qa_pairs WHERE")
        assert "WHERE id > %s AND" in db.executed[1][0]
        assert db.executed[1][1] == (3, "proj-b")

        lru = getattr(pool, "_prefetch_qa_snapshot_lru")
        slot_b = lru[read_context_cache_key(rc_b)]
        assert [r[0] for r in slot_b["rows"]] == [1, 3, 5]
        # Scope A still has its untouched warm rows [1, 2]
        slot_a = lru[read_context_cache_key(rc_a)]
        assert [r[0] for r in slot_a["rows"]] == [1, 2]
    finally:
        pool.shutdown(timeout=2.0)


def test_recall_pool_version_query_uses_qa_scope_sql_filter(monkeypatch):
    monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: True)
    db = _ScopedFakeDB([
        (1, "2026-12-01", "global alpha", "global beta", "s0", "global", None),
        (2, "2026-12-01", "proj a alpha", "proj a beta", "sa", "project", "proj-a"),
    ])
    pool = PgPool(connect=_DummyConn, max_connections=2, min_connections=0)
    try:
        class _FakeConn:
            def cursor(self):
                return db.cursor()

            def rollback(self):
                pass

        @contextlib.contextmanager
        def _fake_lease(pg, timeout=5, deadline=None):
            yield _FakeConn()

        monkeypatch.setattr(rp, "_lease_pg_connection", _fake_lease)
        monkeypatch.setattr(rp, "_pg_is_connected", lambda pg, deadline=None: True)
        monkeypatch.setattr(rp, "_is_real_pg_cursor", lambda cur: False)
        fake_pg = SimpleNamespace(pool=pool, is_connected=lambda: True)

        # Warm unscoped slot so short query uses snapshot path
        assert rp.warm_qa_snapshot(fake_pg, {"prefetch": {"qa_snapshot_min_terms": 5}}) is True
        db.executed.clear()

        rp.recall_pool(
            "alpha",
            pg=fake_pg,
            config={"prefetch": {"qa_snapshot_min_terms": 5}},
            include_keyword=True,
            include_card_vector=False,
            include_topic=False,
            include_yin=False,
            include_notes=False,
            rerank_top_n=None,
            limit=5,
            telemetry_source="",
        )
        ver_queries = [sql for sql, _ in db.executed if sql.startswith("SELECT count(*), COALESCE(max(id), 0) FROM qa_pairs")]
        assert ver_queries
        assert "WHERE (" in ver_queries[0]
        assert "scope IS NULL" in ver_queries[0]
    finally:
        pool.shutdown(timeout=2.0)


def test_qa_snapshot_load_lock_wait_raises_prefetch_deadline_exceeded(monkeypatch):
    monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: True)
    pool = PgPool(connect=_DummyConn, max_connections=2, min_connections=0)
    try:
        rc_a = ReadContext(project_id="proj-a")
        rc_b = ReadContext(project_id="proj-b")
        slot_a = rp._qa_snapshot_cache_for_pool(
            pool, (1, 1), preserve_on_mismatch=True, scope_key=read_context_cache_key(rc_a)
        )
        assert slot_a is not None
        lock_acquired = threading.Event()
        release_lock = threading.Event()

        def _hold_scope_a_lock():
            with slot_a["lock"]:
                lock_acquired.set()
                release_lock.wait(timeout=5.0)

        holder = threading.Thread(target=_hold_scope_a_lock, daemon=True)
        holder.start()
        assert lock_acquired.wait(timeout=2.0)
        try:
            cur = _ScopedFakeDB([]).cursor()
            t0 = time.monotonic()
            with pytest.raises(PrefetchDeadlineExceeded) as ei:
                rp._qa_snapshot_load(
                    None,
                    pool,
                    cur,
                    (1, 1),
                    {},
                    deadline=PrefetchDeadline(budget_s=0.08),
                    read_context=rc_a,
                )
            elapsed = time.monotonic() - t0
            assert "qa_snapshot_load lock" in ei.value.context
            assert elapsed < 1.0

            # Meanwhile, a different scope (rc_b) is NOT blocked by rc_a's lock
            snap_b = rp._qa_snapshot_load(
                None,
                pool,
                cur,
                (0, 0),
                {},
                deadline=PrefetchDeadline(budget_s=1.0),
                read_context=rc_b,
            )
            assert snap_b is not None
        finally:
            release_lock.set()
            holder.join(timeout=2.0)
    finally:
        pool.shutdown(timeout=2.0)


class _FakeTopicRecall:
    def __init__(self, topics: list[dict], *, load_hook=None) -> None:
        self._topics_to_load = list(topics)
        self._topics: list[dict] = []
        self._load_hook = load_hook

    def _ensure_loaded(self) -> None:
        if self._load_hook is not None:
            self._load_hook(self)
        self._topics = list(self._topics_to_load)

    def _load_from_source(self) -> None:
        if self._load_hook is not None:
            self._load_hook(self)
        self._topics = list(self._topics_to_load)


def test_topic_recall_cache_first_tick_skips_redundant_reload_when_count_unchanged():
    loads = 0
    tick_seen = threading.Event()
    wait_calls = 0

    class _ControllableCache(TopicRecallCache):
        def _count_active(self) -> int | None:
            return 3

        def _new_topic_recall(self):
            nonlocal loads
            loads += 1
            return _FakeTopicRecall([{"id": 1}, {"id": 2}, {"id": 3}])

    # Replace _stop.wait so we can fire the 60s tick immediately after lazy load
    allow_tick = threading.Event()
    cache = _ControllableCache(pool=None)
    try:
        # Stop the auto-started refresher sleeping 60s and run a controlled loop tick
        cache._stop.set()
        cache.refresher_thread.join(timeout=2.0)
        cache._stop.clear()
        cache._closed = False

        # Lazy load populates _topic_recall_count = 3
        tr1 = cache.get_topic_recall()
        assert tr1 is not None
        assert loads == 1
        assert cache._topic_recall_count == 3

        orig_wait = cache._stop.wait

        def _fast_wait(timeout=None):
            nonlocal wait_calls
            wait_calls += 1
            if wait_calls == 1:
                allow_tick.wait(timeout=2.0)
                return False
            tick_seen.set()
            cache._stop.set()
            return True

        cache._stop.wait = _fast_wait  # type: ignore[method-assign]
        t = threading.Thread(target=cache._refresh_loop, daemon=True)
        cache.refresher_thread = t
        t.start()
        allow_tick.set()
        assert tick_seen.wait(timeout=2.0)
        t.join(timeout=2.0)

        # Zero redundant reloads on the 60s tick because count matched (3 == 3)
        assert loads == 1
        assert cache.get_topic_recall() is tr1
    finally:
        cache.close(timeout=2.0)


def test_topic_recall_cache_slow_refresh_does_not_block_foreground_readers():
    load_started = threading.Event()
    allow_load_finish = threading.Event()
    publish_done = threading.Event()
    active_count = 2
    created: list[_FakeTopicRecall] = []

    class _SlowRefreshCache(TopicRecallCache):
        def _count_active(self) -> int | None:
            return active_count

        def _new_topic_recall(self):
            idx = len(created)
            if idx == 0:
                obj = _FakeTopicRecall([{"id": 1}, {"id": 2}])
            else:
                def _slow_hook(_self):
                    load_started.set()
                    allow_load_finish.wait(timeout=5.0)
                obj = _FakeTopicRecall([{"id": 1}, {"id": 2}, {"id": 3}], load_hook=_slow_hook)
            created.append(obj)
            return obj

    cache = _SlowRefreshCache(pool=None)
    try:
        cache._stop.set()
        cache.refresher_thread.join(timeout=2.0)
        cache._stop.clear()
        cache._closed = False

        initial = cache.get_topic_recall()
        assert initial is created[0]
        assert cache._topic_recall_count == 2

        # Bump active count so refresh triggers
        active_count = 3
        wait_calls = 0

        def _one_tick_wait(timeout=None):
            nonlocal wait_calls
            wait_calls += 1
            if wait_calls == 1:
                return False
            publish_done.set()
            cache._stop.set()
            return True

        cache._stop.wait = _one_tick_wait  # type: ignore[method-assign]
        t = threading.Thread(target=cache._refresh_loop, daemon=True)
        cache.refresher_thread = t
        t.start()

        assert load_started.wait(timeout=2.0)

        # Foreground get_topic_recall must return immediately without blocking on slow refresh
        t0 = time.monotonic()
        fg_result = cache.get_topic_recall()
        elapsed = time.monotonic() - t0
        assert fg_result is initial
        assert elapsed < 0.2

        allow_load_finish.set()
        assert publish_done.wait(timeout=2.0)
        t.join(timeout=2.0)

        # After refresh finishes with matching version, new snapshot is published
        assert cache.get_topic_recall() is created[1]
        assert cache._topic_recall_count == 3
    finally:
        allow_load_finish.set()
        cache.close(timeout=2.0)


def test_topic_recall_cache_invalidate_during_off_lock_refresh_discards_stale_result():
    load_started = threading.Event()
    allow_load_finish = threading.Event()
    tick_done = threading.Event()
    active_count = 2
    created: list[_FakeTopicRecall] = []

    class _RaceCache(TopicRecallCache):
        def _count_active(self) -> int | None:
            return active_count

        def _new_topic_recall(self):
            idx = len(created)
            if idx == 0:
                obj = _FakeTopicRecall([{"id": 1}, {"id": 2}])
            elif idx == 1:
                def _slow_hook(_self):
                    load_started.set()
                    allow_load_finish.wait(timeout=5.0)
                obj = _FakeTopicRecall([{"id": 1}, {"id": 2}, {"id": 3}], load_hook=_slow_hook)
            else:
                obj = _FakeTopicRecall([{"id": 1}, {"id": 2}, {"id": 3}, {"id": 4}])
            created.append(obj)
            return obj

    cache = _RaceCache(pool=None)
    try:
        cache._stop.set()
        cache.refresher_thread.join(timeout=2.0)
        cache._stop.clear()
        cache._closed = False

        initial = cache.get_topic_recall()
        assert initial is created[0]

        active_count = 3
        wait_calls = 0

        def _one_tick_wait(timeout=None):
            nonlocal wait_calls
            wait_calls += 1
            if wait_calls == 1:
                return False
            tick_done.set()
            cache._stop.set()
            return True

        cache._stop.wait = _one_tick_wait  # type: ignore[method-assign]
        t = threading.Thread(target=cache._refresh_loop, daemon=True)
        cache.refresher_thread = t
        t.start()

        assert load_started.wait(timeout=2.0)

        # Invalidate while off-lock refresh is in flight -> bumps version to 1 and drops snapshot
        cache.invalidate()
        assert cache.version == 1

        # Allow stale refresh to finish — CAS must discard created[1]
        allow_load_finish.set()
        assert tick_done.wait(timeout=2.0)
        t.join(timeout=2.0)

        assert cache._topic_recall is None
        assert cache._stale is True

        # Next foreground get_topic_recall loads fresh post-invalidation snapshot created[2]
        fresh = cache.get_topic_recall()
        assert fresh is created[2]
        assert cache._topic_recall_count == 4
        assert cache._stale is False
    finally:
        allow_load_finish.set()
        cache.close(timeout=2.0)


def test_topic_recall_cache_close_timeout_preserved_during_slow_refresh():
    load_started = threading.Event()
    release_load = threading.Event()

    class _HangingRefreshCache(TopicRecallCache):
        def _count_active(self) -> int | None:
            return 5

        def _new_topic_recall(self):
            def _hang(_self):
                load_started.set()
                release_load.wait(timeout=5.0)
            return _FakeTopicRecall([{"id": 1}], load_hook=_hang)

    cache = _HangingRefreshCache(pool=None)
    try:
        cache._stop.set()
        cache.refresher_thread.join(timeout=2.0)
        cache._stop.clear()
        cache._closed = False

        cache._stop.wait = lambda timeout=None: False  # type: ignore[method-assign]
        t = threading.Thread(target=cache._refresh_loop, daemon=True)
        cache.refresher_thread = t
        t.start()

        assert load_started.wait(timeout=2.0)

        # close(timeout=0.05) must raise TopicRecallCacheCloseTimeout because refresher is still alive
        with pytest.raises(TopicRecallCacheCloseTimeout):
            cache.close(timeout=0.05)
        assert cache.closed is True

        # Releasing the slow load allows retryable close() to join cleanly
        release_load.set()
        cache.close(timeout=2.0)
        assert not t.is_alive()
    finally:
        release_load.set()
        try:
            cache.close(timeout=2.0)
        except TopicRecallCacheCloseTimeout:
            pass
