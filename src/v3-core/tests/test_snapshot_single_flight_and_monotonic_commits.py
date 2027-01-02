# -*- coding: utf-8 -*-
"""Tests for lease-free single-flight snapshot coalescing and monotonic commits."""
from __future__ import annotations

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


class _CoordinatedFakeCursor:
    def __init__(self, conn: "_CoordinatedFakeConn") -> None:
        self._conn = conn
        self.connection = conn
        self._one = None
        self._all: list = []

    def execute(self, sql: str, params=None):
        s = " ".join(str(sql).split())
        state = self._conn.state
        with state["lock"]:
            state["executed"].append(s)

        if "FROM qa_pairs" in s and s.startswith("SELECT count(*), COALESCE(max(id), 0)"):
            rows = state["qa_rows"]
            if params and "project_id = %s" in s:
                proj = params[0]
                rows = [r for r in rows if len(r) < 6 or r[5] == "global" or (r[5] == "project" and r[6] == proj)]
            cnt = len(rows)
            max_id = max((r[0] for r in rows), default=0)
            self._one = (cnt, max_id)
            self._all = [self._one]
        elif "FROM qa_pairs" in s and "WHERE id > %s" in s:
            with state["lock"]:
                state["qa_delta_scans"] += 1
            cutoff = int(params[0]) if params else 0
            rows = [r[:5] for r in state["qa_rows"] if r[0] > cutoff]
            self._all = rows
            self._one = rows[0] if rows else None
        elif "FROM qa_pairs" in s and "SELECT id, timestamp, question, answer, session_id" in s:
            with state["lock"]:
                state["qa_full_scans"] += 1
            hook = state.get("on_qa_scan")
            if hook is not None:
                hook(s, params)
            rows = state["qa_rows"]
            if params and "project_id = %s" in s:
                proj = params[0]
                rows = [r for r in rows if len(r) < 6 or r[5] == "global" or (r[5] == "project" and r[6] == proj)]
            self._all = [r[:5] for r in rows]
            self._one = self._all[0] if self._all else None
        elif "FROM topics" in s and "SELECT COUNT(*)" in s:
            trows = state["topic_rows"]
            cnt = len(trows)
            max_id = max((r[0] for r in trows), default="")
            self._one = (cnt, max_id, state.get("topic_updated_at", "2026-12-08T00:00:00Z"))
            self._all = [self._one]
        elif "FROM topics" in s and "SELECT topic_id, title, summary, body, keywords" in s:
            with state["lock"]:
                state["topic_full_scans"] += 1
            hook = state.get("on_topic_scan")
            if hook is not None:
                hook(s, params)
            self._all = list(state["topic_rows"])
            self._one = self._all[0] if self._all else None
        elif "assistant_deliveries" in s:
            hook = state.get("on_delivery_query")
            if hook is not None:
                hook(s, params)
            self._all = []
            self._one = None
        else:
            self._all = []
            self._one = None

    def fetchone(self):
        return self._one

    def fetchall(self):
        return list(self._all)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _CoordinatedFakeConn:
    def __init__(self, state: dict) -> None:
        self.autocommit = True
        self.closed = False
        self.state = state

    def cursor(self):
        return _CoordinatedFakeCursor(self)

    def rollback(self):
        pass

    def close(self):
        self.closed = True


def _make_state(qa_rows, topic_rows, **hooks) -> dict:
    state = {
        "lock": threading.Lock(),
        "executed": [],
        "qa_rows": list(qa_rows),
        "topic_rows": list(topic_rows),
        "qa_full_scans": 0,
        "qa_delta_scans": 0,
        "topic_full_scans": 0,
        "topic_updated_at": "2026-12-08T00:00:00Z",
    }
    state.update(hooks)
    return state


def test_concurrent_qa_and_topic_misses_coalesce_to_single_scan_with_zero_pool_leases_during_wait(monkeypatch):
    qa_rows = [
        (10, "2026-12-08", "Alpha beta gamma", "Delta epsilon connection pool", "s1"),
        (11, "2026-12-08", "Unrelated question", "Nothing here", "s1"),
    ]
    topic_rows = [
        ("t_01", "Alpha Topic", "Summary beta", "Body gamma delta epsilon", ["alpha", "pool"]),
    ]

    leader_in_qa_prep = threading.Event()
    release_qa_prep = threading.Event()
    leader_in_topic_scan = threading.Event()
    release_topic_scan = threading.Event()

    in_use_during_wait: list[int] = []
    in_use_during_prep: list[int] = []
    followers_waiting = threading.Event()
    wait_counter = [0]
    wait_lock = threading.Lock()

    n_workers = 5

    def _on_topic_scan(sql, params):
        leader_in_topic_scan.set()
        release_topic_scan.wait(timeout=5.0)

    state = _make_state(qa_rows, topic_rows, on_topic_scan=_on_topic_scan)
    pool = PgPool(
        connect=lambda: _CoordinatedFakeConn(state),
        max_connections=n_workers,
        min_connections=0,
        connect_timeout=5.0,
    )
    try:
        fake_pg = SimpleNamespace(pool=pool, lease=pool.lease, is_connected=lambda: True)
        monkeypatch.setattr(rp, "_pg_is_connected", lambda pg, deadline=None: True)
        monkeypatch.setattr(rp, "_is_real_pg_cursor", lambda cur: True)
        monkeypatch.setattr(rp, "_maybe_expand_query", lambda q, *a, **k: q)
        monkeypatch.setattr(rp, "_active_memory_reader_for", lambda *a, **k: None)

        orig_prep = rp._prep_qa_snapshot_rows

        def _spy_prep(*args, **kwargs):
            in_use_during_prep.append(len(pool._in_use))
            leader_in_qa_prep.set()
            release_qa_prep.wait(timeout=5.0)
            return orig_prep(*args, **kwargs)

        orig_wait = rp._wait_for_snapshot_in_flight

        def _spy_wait(in_flight, *, bound, context):
            if "qa_snapshot" in context:
                # Poll briefly for leader's Lease 1 to finish exiting if needed
                in_use_during_wait.append(len(pool._in_use))
                with wait_lock:
                    wait_counter[0] += 1
                    if wait_counter[0] >= n_workers - 1:
                        followers_waiting.set()
            return orig_wait(in_flight, bound=bound, context=context)

        monkeypatch.setattr(rp, "_prep_qa_snapshot_rows", _spy_prep)
        monkeypatch.setattr(rp, "_wait_for_snapshot_in_flight", _spy_wait)

        # Allow topic scan to proceed immediately once leader hits QA prep
        results: list[set[str]] = []
        errors: list[BaseException] = []
        res_lock = threading.Lock()

        def _worker(is_leader: bool):
            try:
                if not is_leader:
                    assert leader_in_qa_prep.wait(timeout=5.0)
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
                with res_lock:
                    results.append({h.source_id for h in hits})
            except BaseException as exc:
                with res_lock:
                    errors.append(exc)

        release_topic_scan.set()
        leader_t = threading.Thread(target=_worker, args=(True,), daemon=True)
        leader_t.start()
        assert leader_in_qa_prep.wait(timeout=5.0)

        followers = [
            threading.Thread(target=_worker, args=(False,), daemon=True)
            for _ in range(n_workers - 1)
        ]
        for t in followers:
            t.start()

        assert followers_waiting.wait(timeout=5.0)
        # All followers are waiting in _qa_snapshot_build_from_raw and leader is in prep:
        # ZERO PgPool connections must be in use!
        assert len(pool._in_use) == 0

        release_qa_prep.set()
        leader_t.join(timeout=5.0)
        for t in followers:
            t.join(timeout=5.0)

        assert not errors, f"Worker errors: {errors}"
        assert len(results) == n_workers
        for hit_ids in results:
            assert "qa_10" in hit_ids
            assert "topic_t_01" in hit_ids

        # Only ONE QA full scan and ONE topic full scan executed across all N concurrent misses!
        assert state["qa_full_scans"] == 1
        assert state["topic_full_scans"] == 1
        assert in_use_during_prep == [0]
        assert all(n == 0 for n in in_use_during_wait)
        assert len(pool._in_use) == 0
    finally:
        release_qa_prep.set()
        release_topic_scan.set()
        pool.shutdown(timeout=2.0)


def test_concurrent_topic_warmup_coalesces_to_single_scan_with_zero_pool_leases_during_wait(monkeypatch):
    topic_rows = [
        ("t_01", "Alpha Topic", "Summary beta", "Body gamma", ["alpha"]),
        ("t_02", "Beta Topic", "Summary delta", "Body epsilon", ["beta"]),
    ]

    in_scan = threading.Event()
    release_scan = threading.Event()
    wait_entered = threading.Event()
    in_use_during_wait: list[int] = []
    n_workers = 4
    waiters = [0]
    w_lock = threading.Lock()

    def _on_topic_scan(sql, params):
        in_scan.set()
        release_scan.wait(timeout=5.0)

    state = _make_state([], topic_rows, on_topic_scan=_on_topic_scan)
    pool = PgPool(
        connect=lambda: _CoordinatedFakeConn(state),
        max_connections=n_workers,
        min_connections=0,
        connect_timeout=5.0,
    )
    try:
        fake_pg = SimpleNamespace(pool=pool, lease=pool.lease, is_connected=lambda: True)
        orig_wait = rp._wait_for_snapshot_in_flight

        def _spy_wait(in_flight, *, bound, context):
            with w_lock:
                waiters[0] += 1
                if waiters[0] >= n_workers - 1:
                    wait_entered.set()
            # Wait for the event; verify pool._in_use drops to 0 once leader releases Lease 1
            res = orig_wait(in_flight, bound=bound, context=context)
            in_use_during_wait.append(len(pool._in_use))
            return res

        monkeypatch.setattr(rp, "_wait_for_snapshot_in_flight", _spy_wait)

        outcomes: list[bool] = []
        o_lock = threading.Lock()

        def _worker(is_leader: bool):
            if not is_leader:
                assert in_scan.wait(timeout=5.0)
            ok = rp.warm_topic_snapshot(fake_pg, {"prefetch": {"qa_snapshot_min_terms": 2}})
            with o_lock:
                outcomes.append(ok)

        leader = threading.Thread(target=_worker, args=(True,), daemon=True)
        leader.start()
        assert in_scan.wait(timeout=5.0)

        followers = [threading.Thread(target=_worker, args=(False,), daemon=True) for _ in range(n_workers - 1)]
        for t in followers:
            t.start()

        assert wait_entered.wait(timeout=5.0)
        # Only the leader holds 1 lease during its SQL scan; all 3 followers released their leases!
        assert len(pool._in_use) == 1

        release_scan.set()
        leader.join(timeout=5.0)
        for t in followers:
            t.join(timeout=5.0)

        assert outcomes == [True] * n_workers
        assert state["topic_full_scans"] == 1
        assert all(n == 0 for n in in_use_during_wait)
        assert len(pool._in_use) == 0
    finally:
        release_scan.set()
        pool.shutdown(timeout=2.0)


def test_out_of_order_slow_fetch_cannot_overwrite_newer_qa_or_topic_snapshot():
    qa_rows_v1 = [
        (1, "2026-12-01", "Old Q1", "Old A1", "s1"),
        (2, "2026-12-01", "Old Q2", "Old A2", "s1"),
    ]
    qa_rows_v2 = [
        (1, "2026-12-01", "Old Q1", "Old A1", "s1"),
        (2, "2026-12-01", "Old Q2", "Old A2", "s1"),
        (3, "2026-12-02", "New Q3", "New A3", "s2"),
    ]
    topic_rows_v1 = [("t_01", "Old Topic", "Old Sum", "Old Body", ["old"])]
    topic_rows_v2 = [
        ("t_01", "Old Topic", "Old Sum", "Old Body", ["old"]),
        ("t_02", "New Topic", "New Sum", "New Body", ["new"]),
    ]

    state_v1 = _make_state(qa_rows_v1, topic_rows_v1)
    state_v2 = _make_state(qa_rows_v2, topic_rows_v2)
    pool = PgPool(connect=lambda: _CoordinatedFakeConn(state_v1), max_connections=2, min_connections=0)
    try:
        cur_v1 = _CoordinatedFakeConn(state_v1).cursor()
        cur_v2 = _CoordinatedFakeConn(state_v2).cursor()

        # --- QA out-of-order test ---
        slow_qa_fetch = rp._qa_snapshot_fetch_raw(pool, cur_v1, (2, 2))
        assert slow_qa_fetch is not None and slow_qa_fetch[0] == "full"
        qa_cache = slow_qa_fetch[1]
        # Release slow leader's in_flight slot so a newer fetch can run and commit first
        rp._release_snapshot_in_flight(slow_qa_fetch)

        fast_qa_fetch = rp._qa_snapshot_fetch_raw(pool, cur_v2, (3, 3))
        assert fast_qa_fetch is not None and fast_qa_fetch[0] == "full"
        fast_qa_snap = rp._qa_snapshot_build_from_raw((3, 3), fast_qa_fetch)
        assert fast_qa_snap is not None
        assert qa_cache["version"] == (3, 3)
        assert [r[0] for r in qa_cache["rows"]] == [1, 2, 3]
        assert qa_cache["write_seq"] == 2

        # Slow fetch (fetch_seq=1) now tries to commit (2, 2) -> MUST be rejected
        rp._qa_snapshot_build_from_raw((2, 2), slow_qa_fetch)
        assert qa_cache["version"] == (3, 3)
        assert [r[0] for r in qa_cache["rows"]] == [1, 2, 3]
        assert qa_cache["write_seq"] == 2

        # --- Topic out-of-order test ---
        v1_t = (1, "t_01", "2026-12-01")
        v2_t = (2, "t_02", "2026-12-02")
        slow_topic_fetch = rp._topic_snapshot_fetch_raw(pool, cur_v1, v1_t)
        assert slow_topic_fetch is not None and slow_topic_fetch[0] == "full"
        topic_cache = slow_topic_fetch[1]
        rp._release_snapshot_in_flight(slow_topic_fetch)

        fast_topic_fetch = rp._topic_snapshot_fetch_raw(pool, cur_v2, v2_t)
        assert fast_topic_fetch is not None and fast_topic_fetch[0] == "full"
        fast_topic_snap = rp._topic_snapshot_build_from_raw(v2_t, fast_topic_fetch)
        assert fast_topic_snap is not None
        assert topic_cache["version"] == v2_t
        assert [r[0] for r in topic_cache["rows"]] == ["t_01", "t_02"]
        assert topic_cache["write_seq"] == 2

        # Slow topic fetch (fetch_seq=1) now tries to commit v1_t -> MUST be rejected
        rp._topic_snapshot_build_from_raw(v1_t, slow_topic_fetch)
        assert topic_cache["version"] == v2_t
        assert [r[0] for r in topic_cache["rows"]] == ["t_01", "t_02"]
        assert topic_cache["write_seq"] == 2
    finally:
        pool.shutdown(timeout=2.0)


def test_delete_fallback_with_decreasing_row_count_still_commits():
    rows_5 = [
        (1, "2026-12-01", "Q1", "A1", "s1"),
        (2, "2026-12-01", "Q2", "A2", "s1"),
        (3, "2026-12-01", "Q3", "A3", "s1"),
        (4, "2026-12-01", "Q4", "A4", "s1"),
        (5, "2026-12-01", "Q5", "A5", "s1"),
    ]
    state = _make_state(rows_5, [])
    pool = PgPool(connect=lambda: _CoordinatedFakeConn(state), max_connections=2, min_connections=0)
    try:
        cur = _CoordinatedFakeConn(state).cursor()
        f1 = rp._qa_snapshot_fetch_raw(pool, cur, (5, 5))
        s1 = rp._qa_snapshot_build_from_raw((5, 5), f1)
        assert s1 is not None
        assert s1["version"] == (5, 5)
        assert [r[0] for r in s1["rows"]] == [1, 2, 3, 4, 5]
        assert s1["write_seq"] == 1

        # Delete row 1 -> version becomes (4, 5)
        state["qa_rows"].pop(0)
        f2 = rp._qa_snapshot_fetch_raw(pool, cur, (4, 5))
        assert f2 is not None and f2[0] == "full"
        s2 = rp._qa_snapshot_build_from_raw((4, 5), f2)
        assert s2 is not None
        assert s2["version"] == (4, 5)
        assert [r[0] for r in s2["rows"]] == [2, 3, 4, 5]
        assert s2["write_seq"] == 2
        assert state["qa_full_scans"] == 2
    finally:
        pool.shutdown(timeout=2.0)


def test_pre_invalidation_in_flight_fetch_cannot_repopulate_cleared_caches():
    qa_rows = [(1, "2026-12-01", "Q1", "A1", "s1")]
    topic_rows = [("t_01", "Topic 1", "Sum 1", "Body 1", ["k1"])]
    state = _make_state(qa_rows, topic_rows)
    pool = PgPool(connect=lambda: _CoordinatedFakeConn(state), max_connections=2, min_connections=0)
    try:
        cur = _CoordinatedFakeConn(state).cursor()

        qa_fetch = rp._qa_snapshot_fetch_raw(pool, cur, (1, 1))
        topic_fetch = rp._topic_snapshot_fetch_raw(pool, cur, (1, "t_01", "2026-12-01"))
        assert qa_fetch is not None and qa_fetch[0] == "full"
        assert topic_fetch is not None and topic_fetch[0] == "full"

        qa_slot = qa_fetch[1]
        topic_slot = topic_fetch[1]
        qa_handle = qa_fetch[3]
        topic_handle = topic_fetch[3]

        # Revision invalidation runs while both fetches are in flight
        cleared = invalidate_recall_caches(pool)
        assert cleared["qa_snapshot"] is True
        assert cleared["topic_snapshot"] is True
        assert qa_slot["invalidation_epoch"] >= 1
        assert topic_slot["invalidation_epoch"] >= 1
        assert qa_slot["in_flight"] is None
        assert topic_slot["in_flight"] is None
        assert qa_handle.event.is_set()
        assert topic_handle.event.is_set()

        # Pre-invalidation builds must be rejected and leave slots empty
        assert rp._qa_snapshot_build_from_raw((1, 1), qa_fetch) is None
        assert qa_slot["rows"] is None
        assert qa_slot["version"] is None

        assert rp._topic_snapshot_build_from_raw((1, "t_01", "2026-12-01"), topic_fetch) is None
        assert topic_slot["rows"] is None
        assert topic_slot["version"] is None
    finally:
        pool.shutdown(timeout=2.0)


def test_leader_exception_or_deadline_clears_in_flight_and_unblocks_followers(monkeypatch):
    qa_rows = [(10, "2026-12-08", "Alpha beta gamma", "Delta epsilon", "s1")]
    topic_rows = [("t_01", "Alpha Topic", "Sum", "Body", ["alpha"])]

    # Case 1: Leader hits PrefetchDeadlineExceeded between QA fetch and QA build in recall_pool
    in_delivery = threading.Event()
    release_delivery = threading.Event()

    def _fail_delivery_for_leader(sql, params):
        in_delivery.set()
        release_delivery.wait(timeout=5.0)
        raise PrefetchDeadlineExceeded("simulated deadline after QA fetch", context="delivery")

    state = _make_state(qa_rows, topic_rows, on_delivery_query=_fail_delivery_for_leader)
    pool = PgPool(
        connect=lambda: _CoordinatedFakeConn(state),
        max_connections=4,
        min_connections=0,
        connect_timeout=5.0,
    )
    try:
        fake_pg = SimpleNamespace(pool=pool, lease=pool.lease, is_connected=lambda: True)
        monkeypatch.setattr(rp, "_pg_is_connected", lambda pg, deadline=None: True)
        monkeypatch.setattr(rp, "_is_real_pg_cursor", lambda cur: True)
        monkeypatch.setattr(rp, "_maybe_expand_query", lambda q, *a, **k: q)
        monkeypatch.setattr(rp, "_active_memory_reader_for", lambda *a, **k: None)

        leader_exc: list[BaseException] = []

        def _leader():
            try:
                rp.recall_pool(
                    "alpha beta gamma delta epsilon",
                    pg=fake_pg,
                    config={"prefetch": {"qa_snapshot_min_terms": 2}},
                    include_keyword=True,
                    include_card_vector=False,
                    include_topic=False,
                    include_yin=False,
                    include_notes=False,
                    rerank_top_n=None,
                    limit=5,
                    telemetry_source="",
                )
            except BaseException as exc:
                leader_exc.append(exc)

        t_leader = threading.Thread(target=_leader, daemon=True)
        t_leader.start()
        assert in_delivery.wait(timeout=5.0)

        # Follower observes leader's in_flight handle and gets a wait token
        cur_f = _CoordinatedFakeConn(state).cursor()
        wait_res = rp._qa_snapshot_fetch_raw(pool, cur_f, (1, 10))
        assert wait_res is not None and wait_res[0] == "wait"
        qa_slot = wait_res[1]

        follower_done = threading.Event()
        follower_result: list = []

        def _follower():
            res = rp._qa_snapshot_build_from_raw((1, 10), wait_res)
            follower_result.append(res)
            follower_done.set()

        t_follower = threading.Thread(target=_follower, daemon=True)
        t_follower.start()

        # Release leader so it raises PrefetchDeadlineExceeded before _qa_snapshot_build_from_raw
        release_delivery.set()
        t_leader.join(timeout=5.0)
        assert len(leader_exc) == 1
        assert isinstance(leader_exc[0], PrefetchDeadlineExceeded)

        # Follower MUST unblock cleanly without deadlock, and in_flight MUST be cleared
        assert follower_done.wait(timeout=5.0)
        t_follower.join(timeout=5.0)
        assert follower_result == [None]
        assert qa_slot["in_flight"] is None

        # Case 2: Follower with tight PrefetchDeadline raises PrefetchDeadlineExceeded without disturbing leader
        leader_fetch = rp._qa_snapshot_fetch_raw(pool, cur_f, (1, 10))
        assert leader_fetch is not None and leader_fetch[0] == "full"
        follower_wait = rp._qa_snapshot_fetch_raw(pool, cur_f, (1, 10))
        assert follower_wait is not None and follower_wait[0] == "wait"

        with pytest.raises(PrefetchDeadlineExceeded) as ei:
            rp._qa_snapshot_build_from_raw(
                (1, 10),
                follower_wait,
                deadline=PrefetchDeadline(budget_s=0.05),
            )
        assert "qa_snapshot_load wait" in ei.value.context
        # Leader handle must still be intact and able to commit
        assert qa_slot["in_flight"] is leader_fetch[3]
        built = rp._qa_snapshot_build_from_raw((1, 10), leader_fetch)
        assert built is not None
        assert qa_slot["in_flight"] is None
        assert qa_slot["version"] == (1, 10)
    finally:
        release_delivery.set()
        pool.shutdown(timeout=2.0)


def test_per_scope_single_flight_isolation(monkeypatch):
    monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, table: True)
    qa_rows = [
        (1, "2026-12-01", "global q", "global a", "s0", "global", None),
        (2, "2026-12-01", "proj a q", "proj a a", "sa", "project", "proj-a"),
        (3, "2026-12-01", "proj b q", "proj b a", "sb", "project", "proj-b"),
    ]
    state = _make_state(qa_rows, [])
    pool = PgPool(connect=lambda: _CoordinatedFakeConn(state), max_connections=2, min_connections=0)
    try:
        rc_a = ReadContext(project_id="proj-a")
        rc_b = ReadContext(project_id="proj-b")
        cur = _CoordinatedFakeConn(state).cursor()

        # Scope A claims leader and pauses before build
        fetch_a = rp._qa_snapshot_fetch_raw(pool, cur, (2, 2), read_context=rc_a)
        assert fetch_a is not None and fetch_a[0] == "full"

        # Scope B must NOT wait on Scope A and must build immediately with its own rows
        fetch_b = rp._qa_snapshot_fetch_raw(pool, cur, (2, 3), read_context=rc_b)
        assert fetch_b is not None and fetch_b[0] == "full"
        snap_b = rp._qa_snapshot_build_from_raw((2, 3), fetch_b, read_context=rc_b)
        assert snap_b is not None
        assert [r[0] for r in snap_b["rows"]] == [1, 3]

        # Scope A finishes independently without leaking into Scope B
        snap_a = rp._qa_snapshot_build_from_raw((2, 2), fetch_a, read_context=rc_a)
        assert snap_a is not None
        assert [r[0] for r in snap_a["rows"]] == [1, 2]
        assert snap_a is not snap_b
    finally:
        pool.shutdown(timeout=2.0)
