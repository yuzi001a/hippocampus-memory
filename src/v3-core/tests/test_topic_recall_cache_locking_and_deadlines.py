# -*- coding: utf-8 -*-
"""Unit & concurrency tests for TopicRecallCache locking, deadline propagation,
watermark timeout handling, _LOAD_LOCK deadline bounding, and bounded
_load_edges_for_pg fallback queries.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from v3core import recall_pool
from v3core._deadline import (
    DeadlinePoolView,
    PrefetchDeadline,
    PrefetchDeadlineExceeded,
)
from v3core import topic_recall as tr_mod
from v3core.topic_recall import (
    GRAPH_FALLBACK_MAX_FROM_NODES,
    GRAPH_FALLBACK_MAX_GROUP_FANOUT,
    GRAPH_FALLBACK_MAX_INPUT_EDGES,
    GRAPH_FALLBACK_MAX_OUTPUT_EDGES,
    TopicRecall,
)
from v3core.topic_recall_cache import TopicRecallCache


def _stop_refresher(cache: TopicRecallCache) -> None:
    cache._stop.set()
    cache.refresher_thread.join(timeout=2.0)
    cache._stop.clear()
    cache._closed = False


class _RecordingTopicRecall:
    def __init__(
        self,
        topics: list[dict],
        *,
        on_ensure=None,
        on_load_from_source=None,
    ) -> None:
        self._topics = list(topics)
        self._on_ensure = on_ensure
        self._on_load_from_source = on_load_from_source
        self.ensure_deadlines: list[Any] = []
        self.source_deadlines: list[Any] = []

    def _ensure_loaded(self, *, deadline=None) -> None:
        self.ensure_deadlines.append(deadline)
        if self._on_ensure is not None:
            self._on_ensure(self, deadline)

    def _load_from_source(self, *, deadline=None) -> None:
        self.source_deadlines.append(deadline)
        if self._on_load_from_source is not None:
            self._on_load_from_source(self, deadline)


class _StmtTimeoutError(Exception):
    pgcode = "57014"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Deadline propagation from _resolve_topic_recall -> TopicRecallCache
# ─────────────────────────────────────────────────────────────────────────────


def test_resolve_topic_recall_propagates_deadline_on_cold_load_and_reload():
    created: list[_RecordingTopicRecall] = []

    class _Cache(TopicRecallCache):
        def _count_active(self):
            return 2

        def _new_topic_recall(self):
            obj = _RecordingTopicRecall([{"id": "t1"}, {"id": "t2"}])
            created.append(obj)
            return obj

    cache = _Cache(pool=None)
    try:
        _stop_refresher(cache)
        core = SimpleNamespace(topic_recall_cache=cache)

        dl1 = PrefetchDeadline(budget_s=5.0)
        tr1 = recall_pool._resolve_topic_recall(core, None, None, deadline=dl1)
        assert tr1 is created[0]
        assert created[0].ensure_deadlines == [dl1]

        # Post-invalidation reload must also receive the caller's deadline
        cache.invalidate()
        dl2 = PrefetchDeadline(budget_s=4.0)
        tr2 = recall_pool._resolve_topic_recall(core, None, None, deadline=dl2)
        assert tr2 is created[1]
        assert created[1].source_deadlines == [dl2]
    finally:
        cache.close(timeout=2.0)


def test_get_topic_recall_expired_deadline_fails_fast_without_loading():
    constructed = 0

    class _Cache(TopicRecallCache):
        def _new_topic_recall(self):
            nonlocal constructed
            constructed += 1
            return _RecordingTopicRecall([{"id": "t1"}])

    cache = _Cache(pool=None)
    try:
        _stop_refresher(cache)
        expired = PrefetchDeadline(deadline=time.monotonic() - 0.1)
        with pytest.raises(PrefetchDeadlineExceeded):
            cache.get_topic_recall(deadline=expired)
        assert constructed == 0
        assert cache._topic_recall is None
    finally:
        cache.close(timeout=2.0)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Off-lock single-flight & bounded concurrent wait
# ─────────────────────────────────────────────────────────────────────────────


def test_concurrent_caller_respects_deadline_while_leader_reloads():
    load_started = threading.Event()
    release_load = threading.Event()
    created: list[_RecordingTopicRecall] = []

    class _SlowCache(TopicRecallCache):
        def _count_active(self):
            return 1

        def _new_topic_recall(self):
            def _slow(_self, _dl):
                load_started.set()
                release_load.wait(timeout=5.0)

            obj = _RecordingTopicRecall([{"id": "t1"}], on_ensure=_slow)
            created.append(obj)
            return obj

    cache = _SlowCache(pool=None)
    try:
        _stop_refresher(cache)
        leader_out: list[Any] = []

        def _leader():
            leader_out.append(cache.get_topic_recall(deadline=PrefetchDeadline(budget_s=5.0)))

        t_leader = threading.Thread(target=_leader, daemon=True)
        t_leader.start()
        assert load_started.wait(timeout=2.0)

        # Concurrent foreground caller with tight deadline must fail fast, not stall
        t0 = time.monotonic()
        with pytest.raises(PrefetchDeadlineExceeded):
            cache.get_topic_recall(deadline=PrefetchDeadline(budget_s=0.08))
        elapsed = time.monotonic() - t0
        assert elapsed < 0.4

        # Self._lock must NOT be held during slow load -> close(timeout=0.0) / lock check succeeds
        assert cache._lock.acquire(blocking=False)
        cache._lock.release()

        # Release leader and verify single-flight completed cleanly
        release_load.set()
        t_leader.join(timeout=2.0)
        assert len(created) == 1
        assert leader_out == [created[0]]
        assert cache.get_topic_recall() is created[0]
    finally:
        release_load.set()
        cache.close(timeout=2.0)


def test_single_flight_shares_load_across_concurrent_callers():
    load_started = threading.Event()
    release_load = threading.Event()
    created: list[_RecordingTopicRecall] = []

    class _SlowCache(TopicRecallCache):
        def _count_active(self):
            return 1

        def _new_topic_recall(self):
            def _slow(_self, _dl):
                load_started.set()
                release_load.wait(timeout=5.0)

            obj = _RecordingTopicRecall([{"id": "t1"}], on_ensure=_slow)
            created.append(obj)
            return obj

    cache = _SlowCache(pool=None)
    try:
        _stop_refresher(cache)
        results: list[Any] = [None, None]

        def _run(idx: int):
            results[idx] = cache.get_topic_recall(deadline=PrefetchDeadline(budget_s=5.0))

        t0 = threading.Thread(target=_run, args=(0,), daemon=True)
        t0.start()
        assert load_started.wait(timeout=2.0)

        t1 = threading.Thread(target=_run, args=(1,), daemon=True)
        t1.start()
        time.sleep(0.03)
        release_load.set()

        t0.join(timeout=2.0)
        t1.join(timeout=2.0)
        assert len(created) == 1
        assert results[0] is created[0]
        assert results[1] is created[0]
    finally:
        release_load.set()
        cache.close(timeout=2.0)


def test_invalidate_and_close_do_not_block_during_slow_get_topic_recall():
    load_started = threading.Event()
    release_load = threading.Event()

    class _SlowCache(TopicRecallCache):
        def _count_active(self):
            return 1

        def _new_topic_recall(self):
            def _slow(_self, _dl):
                load_started.set()
                release_load.wait(timeout=5.0)

            return _RecordingTopicRecall([{"id": "t1"}], on_ensure=_slow)

    cache = _SlowCache(pool=None)
    try:
        _stop_refresher(cache)
        t_leader = threading.Thread(target=cache.get_topic_recall, daemon=True)
        t_leader.start()
        assert load_started.wait(timeout=2.0)

        # invalidate() must not stall behind slow load
        t0 = time.monotonic()
        cache.invalidate()
        assert time.monotonic() - t0 < 0.2
        assert cache.version == 1

        # close(timeout=0.0) must not stall behind slow load
        t1 = time.monotonic()
        cache.close(timeout=0.0)
        assert time.monotonic() - t1 < 0.2
        assert cache.closed is True

        release_load.set()
        t_leader.join(timeout=2.0)
        assert cache._topic_recall is None
    finally:
        release_load.set()
        cache.close(timeout=2.0)


def test_leader_pde_does_not_poison_cache_for_subsequent_caller():
    attempts = 0

    class _FlakyLeaderCache(TopicRecallCache):
        def _count_active(self):
            return 1

        def _new_topic_recall(self):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                def _fail(_self, _dl):
                    raise PrefetchDeadlineExceeded("leader timed out")
                return _RecordingTopicRecall([], on_ensure=_fail)
            return _RecordingTopicRecall([{"id": "t_ok"}])

    cache = _FlakyLeaderCache(pool=None)
    try:
        _stop_refresher(cache)
        with pytest.raises(PrefetchDeadlineExceeded):
            cache.get_topic_recall(deadline=PrefetchDeadline(budget_s=1.0))
        assert cache._in_flight is None
        assert cache._topic_recall is None

        tr = cache.get_topic_recall(deadline=PrefetchDeadline(budget_s=2.0))
        assert tr is not None
        assert len(tr._topics) == 1
    finally:
        cache.close(timeout=2.0)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Watermark deadline handling & off-lock execution
# ─────────────────────────────────────────────────────────────────────────────


def test_watermark_forwards_deadline_runs_off_lock_and_propagates_timeout():
    seen_lease_kwargs: list[dict] = []
    lock_was_free_during_watermark = False
    fail_with_stmt_timeout = False

    class _FakeCur:
        def execute(self, sql, params=None):
            if fail_with_stmt_timeout:
                raise _StmtTimeoutError("canceling statement due to statement timeout")

        def fetchone(self):
            return (2, "2027-01-01 00:00:00+00", "t2")

        def close(self):
            pass

    class _FakePool:
        def lease(self, timeout=None, *, deadline=None):
            nonlocal lock_was_free_during_watermark
            seen_lease_kwargs.append({"timeout": timeout, "deadline": deadline})
            if cache._lock.acquire(blocking=False):
                lock_was_free_during_watermark = True
                cache._lock.release()
            return SimpleNamespace(
                connection=SimpleNamespace(cursor=lambda: _FakeCur()),
                close=lambda: None,
            )

    cache = TopicRecallCache(pool=_FakePool(), config=None)
    try:
        _stop_refresher(cache)
        cache._new_topic_recall = lambda: _RecordingTopicRecall([{"id": "t1"}, {"id": "t2"}])  # type: ignore[method-assign]

        dl = PrefetchDeadline(budget_s=5.0)
        tr = cache.get_topic_recall(deadline=dl)
        assert tr is not None
        assert lock_was_free_during_watermark is True
        assert len(seen_lease_kwargs) == 1
        assert seen_lease_kwargs[0]["deadline"] is dl
        assert seen_lease_kwargs[0]["timeout"] is not None
        assert cache._topic_recall_watermark == (2, "2027-01-01 00:00:00+00", "t2")

        # Statement timeout on watermark must propagate PrefetchDeadlineExceeded
        # while still publishing the loaded snapshot for subsequent callers
        cache.invalidate()
        fail_with_stmt_timeout = True
        dl2 = PrefetchDeadline(budget_s=5.0)
        with pytest.raises(PrefetchDeadlineExceeded):
            cache.get_topic_recall(deadline=dl2)
        assert cache._topic_recall is not None
    finally:
        cache.close(timeout=2.0)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Module-global _LOAD_LOCK deadline bounding
# ─────────────────────────────────────────────────────────────────────────────


def test_ensure_loaded_respects_deadline_when_global_load_lock_held(tmp_path: Path):
    holder_acquired = threading.Event()
    release_holder = threading.Event()

    def _hold_lock():
        tr_mod._LOAD_LOCK.acquire()
        try:
            holder_acquired.set()
            release_holder.wait(timeout=5.0)
        finally:
            tr_mod._LOAD_LOCK.release()

    t = threading.Thread(target=_hold_lock, daemon=True)
    t.start()
    try:
        assert holder_acquired.wait(timeout=2.0)

        tr1 = TopicRecall(embed_cfg=None, pool=None)
        tr1._cache_dir = tmp_path
        t0 = time.monotonic()
        with pytest.raises(PrefetchDeadlineExceeded):
            tr1._ensure_loaded(deadline=PrefetchDeadline(budget_s=0.06))
        assert time.monotonic() - t0 < 0.35

        # Also works when deadline is bound via DeadlinePoolView without explicit kwarg
        tr2 = TopicRecall(
            embed_cfg=None,
            pool=DeadlinePoolView(SimpleNamespace(lease=lambda **kw: None), PrefetchDeadline(budget_s=0.06)),
        )
        tr2._cache_dir = tmp_path
        t1 = time.monotonic()
        with pytest.raises(PrefetchDeadlineExceeded):
            tr2._ensure_loaded()
        assert time.monotonic() - t1 < 0.35
    finally:
        release_holder.set()
        t.join(timeout=2.0)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Bounded _load_edges_for_pg fallback query
# ─────────────────────────────────────────────────────────────────────────────


def test_load_edges_for_pg_bounds_v3_graph_edges_fallback_query():
    executed: list[tuple[str, Any]] = []

    class _FakeCur:
        def __init__(self):
            self._rows: list[tuple] = []

        def execute(self, sql, params=None):
            executed.append((sql, params))
            q = " ".join(sql.split()).lower()
            if "to_regclass('public.topic_edges')" in q:
                self._rows = [(None,)]
            elif "to_regclass('public.v3_graph_edges')" in q:
                self._rows = [("public.v3_graph_edges", "public.v3_graph_nodes")]
            elif "from public.v3_graph_edges" in q:
                self._rows = [("t1", "t2", 3.0)]
            else:
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _FakePg:
        def rollback(self):
            pass

    tr = TopicRecall(embed_cfg=None, pool=None)
    tr._topics = [{"id": "t1"}, {"id": "t2"}, {"id": "t3"}]
    edges = tr._load_edges_for_pg(_FakeCur(), _FakePg(), deadline=PrefetchDeadline(budget_s=5.0))
    assert edges == [("t1", "t2", 3.0)]

    graph_queries = [
        (sql, params)
        for sql, params in executed
        if "from public.v3_graph_edges" in sql.lower()
    ]
    assert len(graph_queries) == 1
    sql, params = graph_queries[0]
    sql_low = " ".join(sql.split()).lower()
    assert "source_id = any(%s)" in sql_low
    assert "having count(*) between 2 and %s" in sql_low
    assert "order by weight desc" in sql_low
    assert sql_low.count("limit %s") == 3
    assert params == (
        ["t1", "t2", "t3"],
        GRAPH_FALLBACK_MAX_INPUT_EDGES,
        GRAPH_FALLBACK_MAX_GROUP_FANOUT,
        GRAPH_FALLBACK_MAX_FROM_NODES,
        GRAPH_FALLBACK_MAX_OUTPUT_EDGES,
    )


def test_load_edges_for_pg_propagates_statement_timeout_and_skips_when_no_topics(monkeypatch, tmp_path: Path):
    monkeypatch.setattr("v3core.topic_recall.DB_PATH", lambda: str(tmp_path / "nonexistent.db"))
    executed: list[str] = []

    class _TimeoutCur:
        def __init__(self):
            self._rows: list[tuple] = []

        def execute(self, sql, params=None):
            executed.append(sql)
            q = " ".join(sql.split()).lower()
            if "to_regclass('public.topic_edges')" in q:
                self._rows = [(None,)]
            elif "to_regclass('public.v3_graph_edges')" in q:
                self._rows = [("public.v3_graph_edges", "public.v3_graph_nodes")]
            elif "from public.v3_graph_edges" in q:
                raise _StmtTimeoutError("canceling statement due to statement timeout")

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _FakePg:
        def rollback(self):
            pass

    # Empty topics skips v3_graph_edges fallback entirely
    tr_empty = TopicRecall(embed_cfg=None, pool=None)
    tr_empty._topics = []
    assert tr_empty._load_edges_for_pg(_TimeoutCur(), _FakePg(), deadline=PrefetchDeadline(budget_s=5.0)) == []
    assert not any("v3_graph_edges" in q.lower() for q in executed)

    # Non-empty topics propagates statement timeout as PrefetchDeadlineExceeded
    tr = TopicRecall(embed_cfg=None, pool=None)
    tr._topics = [{"id": "t1"}, {"id": "t2"}]
    with pytest.raises(PrefetchDeadlineExceeded):
        tr._load_edges_for_pg(_TimeoutCur(), _FakePg(), deadline=PrefetchDeadline(budget_s=5.0))
