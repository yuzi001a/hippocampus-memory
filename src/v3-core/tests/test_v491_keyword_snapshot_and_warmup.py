# -*- coding: utf-8 -*-
"""v4.9.1 tests: PgPool wait-for-idle admission, incremental QA snapshot, warm short-query reuse & warmup yield."""
from __future__ import annotations

import logging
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
from v3core.config_model import V3Config
from v3core.pg_pool import PgPool
from v3core import recall_pool as rp


class _FakeConn:
    autocommit = True
    closed = False

    def cursor(self):
        class _Cur:
            def execute(self, sql, params=None):
                return None

            def fetchone(self):
                return (0, 0)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return _Cur()

    def close(self):
        self.closed = True


def test_pg_pool_waits_for_in_use_connection_instead_of_connect_admission_suicide():
    pool = PgPool(connect=_FakeConn, max_connections=4, min_connections=0, connect_timeout=5.0)
    try:
        # 1) Truly cold empty pool (in_use=0, idle=0, creating=0) still fails fast at admission
        with pytest.raises(PrefetchDeadlineExceeded) as ei:
            pool.lease(deadline=PrefetchDeadline(budget_s=2.0))
        assert ei.value.context == "physical connection admission"

        # 2) When 1 connection is in_use (and idle=0), a tighter-than-connect_timeout deadline
        #    must wait for the active lease to return to idle rather than self-destructing.
        held = pool.lease(timeout=2.0)
        assert pool.stats()["in_use"] == 1
        assert pool.stats()["idle"] == 0

        def _release_soon():
            time.sleep(0.05)
            held.close()

        t = threading.Thread(target=_release_soon, daemon=True)
        t.start()
        try:
            with pool.lease(timeout=2.0, deadline=PrefetchDeadline(budget_s=2.0)) as reused:
                assert reused.connection is not None
        finally:
            t.join(timeout=2.0)
    finally:
        pool.shutdown(timeout=2.0)


def test_qa_snapshot_incremental_delta_sync_and_delete_fallback():
    pool = PgPool(connect=_FakeConn, max_connections=2, min_connections=0, connect_timeout=5.0)
    try:
        executed_sql: list[str] = []
        rows_db = [
            (1, "2026-12-01", "Q1", "A1", "s1"),
            (2, "2026-12-01", "Q2", "A2", "s1"),
            (3, "2026-12-01", "Q3", "A3", "s1"),
        ]

        class _Cur:
            def __init__(self):
                self._res = []

            def execute(self, sql, params=None):
                s = " ".join(str(sql).split())
                executed_sql.append(s)
                if "WHERE id >" in s and params:
                    cutoff = int(params[0])
                    self._res = [r for r in rows_db if r[0] > cutoff]
                else:
                    self._res = list(rows_db)

            def fetchall(self):
                return list(self._res)

        cur = _Cur()
        snap1 = rp._qa_snapshot_load(None, pool, cur, (3, 3), {})
        assert snap1 is not None
        assert len(snap1["rows"]) == 3
        assert executed_sql[-1].endswith("FROM qa_pairs")

        # Append 2 new rows -> must use incremental WHERE id > 3, NOT full reload
        rows_db.extend([
            (4, "2026-12-02", "Q4", "A4", "s2"),
            (5, "2026-12-02", "Q5", "A5", "s2"),
        ])
        executed_sql.clear()
        snap2 = rp._qa_snapshot_load(None, pool, cur, (5, 5), {})
        assert snap2 is not None
        assert [r[0] for r in snap2["rows"]] == [1, 2, 3, 4, 5]
        assert len(executed_sql) == 1
        assert "WHERE id >" in executed_sql[0]

        # Delete 1 row -> count drops (4, 5), must fall back to full reload
        rows_db.pop(0)
        executed_sql.clear()
        snap3 = rp._qa_snapshot_load(None, pool, cur, (4, 5), {})
        assert snap3 is not None
        assert [r[0] for r in snap3["rows"]] == [2, 3, 4, 5]
        assert len(executed_sql) == 1
        assert "WHERE id >" not in executed_sql[0]
    finally:
        pool.shutdown(timeout=2.0)


def test_recall_pool_reuses_warm_qa_snapshot_for_short_queries(monkeypatch):
    pool = PgPool(connect=_FakeConn, max_connections=2, min_connections=0, connect_timeout=5.0)
    try:
        assert rp._qa_snapshot_is_warm(pool) is False
        # Seed warm QA snapshot on pool
        slot = rp._qa_snapshot_cache_for_pool(pool, (1, 10))
        slot["rows"] = [
            (10, "2026-12-08", "PgPool 热身", "连接池复用空闲连接", "s1", "pgpool 热身", "连接池复用空闲连接")
        ]
        assert rp._qa_snapshot_is_warm(pool) is True

        class _PgCur:
            def execute(self, sql, params=None):
                self._sql = str(sql)

            def fetchone(self):
                if "qa_pairs" in getattr(self, "_sql", ""):
                    return (1, 10)
                return (0, "", "epoch")

            def fetchall(self):
                return []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class _PgConn:
            def cursor(self):
                return _PgCur()

            def rollback(self):
                pass

        import contextlib

        @contextlib.contextmanager
        def _fake_lease(pg, timeout=5, deadline=None):
            yield _PgConn()

        snap_calls = []
        monkeypatch.setattr(rp, "_lease_pg_connection", _fake_lease)
        monkeypatch.setattr(rp, "_pg_is_connected", lambda pg, deadline=None: True)
        monkeypatch.setattr(rp, "_is_real_pg_cursor", lambda cur: False)
        monkeypatch.setattr(rp, "_qa_snapshot_load", lambda *a, **k: snap_calls.append(True) or slot)
        monkeypatch.setattr(
            rp,
            "_qa_snapshot_lookup",
            lambda *a, **k: ({"pgpool": 1}, [[(10, "2026-12-08", "PgPool 热身", "连接池复用空闲连接", "s1")]]),
        )
        fake_pg = SimpleNamespace(pool=pool, is_connected=lambda: True)

        # Short 1-term query with default qa_snapshot_min_terms=5 reuses warm snapshot
        hits, _ = rp.recall_pool(
            "PgPool",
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
        assert snap_calls == [True]
        assert any(h.source_id == "qa_10" for h in hits)

        # qa_snapshot_min_terms=0 still disables snapshot even when warm
        snap_calls.clear()
        rp.recall_pool(
            "PgPool",
            pg=fake_pg,
            config={"prefetch": {"qa_snapshot_min_terms": 0}},
            include_keyword=True,
            include_card_vector=False,
            include_topic=False,
            include_yin=False,
            include_notes=False,
            rerank_top_n=None,
            limit=5,
            telemetry_source="",
        )
        assert snap_calls == []
    finally:
        pool.shutdown(timeout=2.0)


def test_warmup_yields_to_user_recall_and_logs_warning_on_stage_error(tmp_path: Path, monkeypatch, caplog):
    from v3core import V3Core

    pool = PgPool(connect=_FakeConn, max_connections=4, min_connections=0, connect_timeout=5.0)
    try:
        cfg = V3Config(mode="local", base_path=str(tmp_path), pg=None)
        core = V3Core(effective_config=cfg, pg_pool=pool)
        core._pg = SimpleNamespace(pool=pool, lease=pool.lease, is_connected=lambda: True)

        # Force Stage 5 (fast_lane prefetch) to fail and check WARNING + stage_errors
        seen_fast_lane: list[bool] = []

        def _failing_prefetch(q, limit=5, fmt="list", *, deadline=None, fast_lane=False, record_telemetry=True):
            seen_fast_lane.append(fast_lane)
            raise RuntimeError("simulated prefetch stage error")

        monkeypatch.setattr(core, "prefetch", _failing_prefetch)
        monkeypatch.setattr(rp, "warm_topic_snapshot", lambda *a, **k: True)

        report_box: list[dict] = []
        caplog.set_level(logging.WARNING, logger="v3core")

        # Hold user recall priority briefly while warmup runs in background
        with core._user_recall_priority():
            t = threading.Thread(
                target=lambda: report_box.append(core.warmup_recall_paths(budget_s=5.0)),
                daemon=True,
            )
            t.start()
            time.sleep(0.08)
        t.join(timeout=5.0)

        assert len(report_box) == 1
        rep = report_box[0]
        assert rep["ok"] is True
        assert rep["yielded_to_user"] is True
        assert rep["yield_count"] >= 1
        assert rep["topic_snapshot_warmed"] is True
        assert rep["prefetch_warmed"] is False
        assert seen_fast_lane == [True]
        assert "prefetch" in rep["stage_errors"]
        assert any(
            r.levelno == logging.WARNING and "stage=prefetch failed" in r.getMessage()
            for r in caplog.records
        )
    finally:
        pool.shutdown(timeout=2.0)
