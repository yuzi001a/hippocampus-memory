# -*- coding: utf-8 -*-
"""v4.8.0 tests: recall latency telemetry, CRL fast-lane, DM01/DM04 Topic V2 freshness, explicit_memories backfill & topic hygiene."""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
if str(V3CORE_SRC) not in sys.path:
    sys.path.insert(0, str(V3CORE_SRC))

from v3core.config_model import from_legacy_dict
from v3core.crl import (
    CognitiveEvent,
    CognitiveRecallLoop,
    RecallPolicy,
    V3CoreMemoryRetriever,
    new_crl_state,
    policy_from_config,
)
from v3core.recall_telemetry import RecallLatencyTracker, RecallTimingRecord, get_recall_telemetry


def test_recall_latency_tracker_percentiles_cap_and_pii_safety():
    tracker = RecallLatencyTracker(capacity=5)
    for i in range(1, 8):
        tracker.record(
            RecallTimingRecord(
                total_ms=float(i * 100),
                embed_ms=20.0,
                keyword_ms=10.0,
                vector_ms=30.0,
                topic_ms=5.0,
                yin_notes_ms=0.0 if i % 2 == 0 else 15.0,
                fusion_ms=2.0,
                rerank_ms=0.0 if i % 2 == 0 else 40.0,
                fast_lane=(i % 2 == 0),
                hit_count=3,
                timed_out=(i == 7),
                rerank_skipped=(i % 2 == 0),
                source="crl" if i % 2 == 0 else "prefetch",
            )
        )
    snap = tracker.snapshot()
    # Ring buffer capped at 5 -> records 3,4,5,6,7 (300..700ms)
    assert snap["sample_count"] == 5
    assert snap["fast_lane_count"] == 2
    assert snap["timeout_count"] == 1
    assert snap["rerank_skipped_count"] == 2
    assert snap["stages"]["total_ms"]["p50_ms"] == 500.0
    assert snap["stages"]["total_ms"]["max_ms"] == 700.0
    assert snap["stages"]["total_ms"]["p95_ms"] >= 660.0
    assert len(snap["recent"]) == 5
    for rec in snap["recent"]:
        assert "query" not in rec


def test_query_embedding_whitespace_normalization_hits_cache(monkeypatch):
    from v3core import embedding as emb_mod

    emb_mod._EMBED_CACHE.clear()
    calls = []

    def _fake_call(text, cfg, **kw):
        calls.append(text)
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(emb_mod, "call_embedding", _fake_call)
    cfg = {"endpoint": "http://127.0.0.1:9999/v1/embeddings", "model": "bge-m3", "dim": 3}
    tok = lambda s: len(s.split())
    v1 = emb_mod.call_query_embedding("  PgPool   超时 \n 排查  ", cfg, cache=True, tokenizer_override=tok)
    v2 = emb_mod.call_query_embedding("PgPool 超时 排查", cfg, cache=True, tokenizer_override=tok)
    assert v1 == [0.1, 0.2, 0.3]
    assert v2 == [0.1, 0.2, 0.3]
    assert calls == ["PgPool 超时 排查", "PgPool 超时 排查"]


def test_recall_pool_fast_lane_skips_rerank_yin_notes_and_records_telemetry(monkeypatch):
    from v3core import recall_pool as rp

    tracker = get_recall_telemetry()
    tracker.reset()

    rerank_called = []
    monkeypatch.setattr(rp, "_rerank", lambda *a, **k: rerank_called.append(True) or a[1])

    class _FakeTopicRecall:
        def match(self, query, top_k=5, query_embedding=None, deadline=None):
            return [(0.88, {"id": "t_fast1", "title": "PgPool 排障", "summary": "排空队列后重建", "body": "PgPool 排空队列后重建连接池"})]

    fake_core = SimpleNamespace(_topic_recall=_FakeTopicRecall())
    timings: dict[str, float] = {}
    hits, pg_fail = rp.recall_pool(
        "PgPool 排障",
        pg=None,
        q_emb=[0.1, 0.2],
        include_keyword=False,
        include_topic=True,
        include_yin=True,
        include_notes=True,
        rerank_top_n=1,
        rerank_cfg={"endpoint": "http://127.0.0.1:9999/rerank"},
        limit=5,
        core=fake_core,
        fast_lane=True,
        stage_timings=timings,
        telemetry_source="crl",
    )
    assert pg_fail is False
    assert len(hits) == 1
    assert hits[0].source_id == "topic_t_fast1"
    assert rerank_called == []
    assert timings["rerank_ms"] == 0.0
    assert timings["total_ms"] >= 0.0

    snap = tracker.snapshot()
    assert snap["sample_count"] == 1
    assert snap["fast_lane_count"] == 1
    assert snap["rerank_skipped_count"] == 1


def test_crl_fast_lane_config_and_legacy_retriever_fallback():
    assert RecallPolicy().fast_lane is True
    cfg = from_legacy_dict({"prefetch": {"crl_fast_lane": False}})
    assert cfg.prefetch.crl_fast_lane is False
    assert policy_from_config(cfg).fast_lane is False

    seen_fast = []

    class _FakeCore:
        def prefetch(self, query, limit=5, deadline=None, fast_lane=False):
            seen_fast.append(fast_lane)
            return [{"source_id": "topic_t1", "title": "T1", "content": "PgPool 连接池策略", "kind": "topic", "score": 0.9}]

    loop = CognitiveRecallLoop(V3CoreMemoryRetriever(_FakeCore()), policy_from_config({"prefetch": {"crl_fast_lane": True}}))
    d = loop.evaluate(CognitiveEvent(event_type="EXPLICIT_MEMORY_CUE", query="PgPool 策略", event_id="ev_fl"), state=new_crl_state(), now=10.0)
    assert d.triggered is True
    assert seen_fast == [True]

    # Legacy core.prefetch without fast_lane kwarg still works via TypeError fallback
    class _LegacyCore:
        def prefetch(self, query, limit=5, deadline=None):
            return [{"source_id": "topic_t2", "title": "T2", "content": "legacy ok", "kind": "topic", "score": 0.8}]

    d2 = CognitiveRecallLoop(V3CoreMemoryRetriever(_LegacyCore()), RecallPolicy(fast_lane=True)).evaluate(
        CognitiveEvent(event_type="EXPLICIT_MEMORY_CUE", query="legacy ok", event_id="ev_leg"),
        state=new_crl_state(),
        now=20.0,
    )
    assert d2.triggered is True


def test_dm01_and_dm04_respect_topic_v2_freshness(tmp_path: Path):
    from v3core.reliability.health import HealthService, STATUS_OK, STATUS_WARN

    now_epoch = 1_800_000_000.0
    stale_iso = "2020-01-01T00:00:00+00:00"
    fresh_iso = "2027-01-15T10:00:00+00:00"

    class _Cur:
        def __init__(self, tv2_updated):
            self._tv2_updated = tv2_updated
            self._res = None

        def execute(self, sql, params=None):
            s = " ".join(str(sql).lower().split())
            if "from public.topics" in s:
                self._res = (1029, stale_iso)
            elif "from information_schema.tables" in s and "topic_v2_state" in s:
                self._res = (1,)
            elif "from public.topic_v2_state" in s:
                self._res = (self._tv2_updated, 19834)
            elif "from public.qa_pairs" in s:
                self._res = (5,)
            elif "from public.yin_paragraphs" in s:
                self._res = (fresh_iso,)
            elif "from public.observation_notes" in s:
                self._res = (fresh_iso,)
            else:
                self._res = (0,)

        def fetchone(self):
            return self._res

        def close(self):
            pass

    class _Conn:
        def __init__(self, tv2_updated):
            self._tv2_updated = tv2_updated

        def cursor(self):
            return _Cur(self._tv2_updated)

        def rollback(self):
            pass

    svc = HealthService(base_path=tmp_path, now=now_epoch)
    checks_ok = []
    sections_ok = {}
    svc._collect_derived_memory(checks_ok, sections_ok, conn=_Conn(fresh_iso), allow_pg=True)
    by_id_ok = {c.check_id: c for c in checks_ok}
    assert by_id_ok["DM01_topics"].status == STATUS_OK
    assert by_id_ok["DM01_topics"].evidence["last_topic_v2_at"] == fresh_iso
    assert by_id_ok["DM04_derived_last"].status == STATUS_OK

    # When BOTH observer and Topic V2 are stale, DM01/DM04 still warn
    checks_warn = []
    sections_warn = {}
    svc._collect_derived_memory(checks_warn, sections_warn, conn=_Conn(stale_iso), allow_pg=True)
    by_id_warn = {c.check_id: c for c in checks_warn}
    assert by_id_warn["DM01_topics"].status == STATUS_WARN
    assert by_id_warn["DM04_derived_last"].status == STATUS_WARN


def test_explicit_memories_backfill_canonical_text_and_sql():
    from v3core.tools.embedding_backfill import CANONICAL_TABLES, _row_text, _select_sql

    assert "explicit_memories" in CANONICAL_TABLES
    spec = CANONICAL_TABLES["explicit_memories"]
    assert spec["pk"] == "memory_id"
    assert spec["vec_col"] == "embedding"
    assert spec["model_col"] == "embed_model"
    assert _row_text("explicit_memories", {"memory_id": "m1", "content": "用户偏好深色模式"}) == "用户偏好深色模式"

    sql = _select_sql(spec, include_nonretryable=False, table="explicit_memories", reembed_mismatched=True)
    assert "FROM public.explicit_memories" in sql
    assert "ORDER BY t.memory_id" in sql


def test_inspect_topic_hygiene_bloat_and_missing_table_fail_open():
    from v3core.topic_v2 import inspect_topic_hygiene

    assert inspect_topic_hygiene(None)["available"] is False

    class _Cur:
        def __init__(self):
            self._rows = []
            self._one = None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).lower().split())
            if "to_regclass('public.topic_claims')" in s:
                self._one = ("public.topic_claims",)
            elif "count(distinct topic_id)" in s:
                self._one = (3, 55, 10, 1, 22)
            elif "left join public.topics" in s:
                self._rows = [("t_big", "巨型主题", 45, 5)]
            elif "max(cnt)" in s:
                self._one = (45,)
            elif "having count(*)" in s:
                self._one = (1,)

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._rows

    class _FakePg:
        @contextlib.contextmanager
        def lease(self, timeout=5.0):
            yield SimpleNamespace(connection=SimpleNamespace(cursor=lambda: _Cur()))

    res = inspect_topic_hygiene(_FakePg(), bloat_claim_threshold=40)
    assert res["available"] is True
    assert res["bloated_topic_count"] == 1
    assert res["bloated_topics"][0]["topic_id"] == "t_big"
    assert res["max_active_claims_in_topic"] == 45
    assert res["effective_at_count"] == 22


def test_internal_prefetch_budget_and_warmup_config_resolution():
    from v3core._deadline import (
        DEFAULT_WARMUP_BUDGET_SECONDS,
        INTERNAL_PREFETCH_BUDGET_SECONDS,
        resolve_internal_prefetch_budget,
        resolve_warmup_settings,
    )
    from v3core.config_model import validate_config

    assert resolve_internal_prefetch_budget(None) == INTERNAL_PREFETCH_BUDGET_SECONDS
    assert resolve_warmup_settings(None) == (True, DEFAULT_WARMUP_BUDGET_SECONDS)

    cfg = from_legacy_dict(
        {
            "prefetch": {
                "internal_budget_seconds": 11.5,
                "warmup_on_init": False,
                "warmup_budget_seconds": 22.0,
            }
        }
    )
    assert cfg.prefetch.internal_budget_seconds == 11.5
    assert cfg.prefetch.warmup_on_init is False
    assert cfg.prefetch.warmup_budget_seconds == 22.0
    assert resolve_internal_prefetch_budget(cfg) == 11.5
    assert resolve_warmup_settings(cfg) == (False, 22.0)

    # Bool / negative / NaN values fail closed back to defaults
    bad_dict = {
        "prefetch": {
            "internal_budget_seconds": True,
            "warmup_on_init": "false",
            "warmup_budget_seconds": -5.0,
        }
    }
    assert resolve_internal_prefetch_budget(bad_dict) == INTERNAL_PREFETCH_BUDGET_SECONDS
    assert resolve_warmup_settings(bad_dict) == (False, DEFAULT_WARMUP_BUDGET_SECONDS)

    bad_cfg = from_legacy_dict(
        {"prefetch": {"internal_budget_seconds": -1, "warmup_budget_seconds": 0}}
    )
    warnings = validate_config(bad_cfg)
    assert any("prefetch.internal_budget_seconds" in w for w in warnings)
    assert any("prefetch.warmup_budget_seconds" in w for w in warnings)


def test_core_warmup_recall_paths_prewarms_pg_pool_without_polluting_telemetry(tmp_path: Path):
    import threading
    from v3core import V3Core
    from v3core._deadline import PrefetchDeadline
    from v3core.config_model import V3Config
    from v3core.pg_pool import PgPool

    created_conns = []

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

    def _connect():
        c = _FakeConn()
        created_conns.append(c)
        return c

    pool = PgPool(connect=_connect, max_connections=4, min_connections=0, connect_timeout=5.0)
    try:
        assert pool.stats()["idle"] == 0
        topic_cache_calls = []

        class _FakeTopicCache:
            def get_topic_recall(self):
                topic_cache_calls.append(True)
                return None

        runtime = SimpleNamespace(topic_recall_cache=_FakeTopicCache())
        cfg = V3Config(mode="local", base_path=str(tmp_path), pg=None)
        core = V3Core(effective_config=cfg, pg_pool=pool, runtime=runtime)
        core._pg = SimpleNamespace(pool=pool, lease=pool.lease, is_connected=lambda: True)

        tracker = get_recall_telemetry()
        tracker.reset()

        report = core.warmup_recall_paths(budget_s=15.0)
        assert report["ok"] is True
        assert report["pool_warmed"] == 2
        assert report["topic_recall_warmed"] is True
        assert report["prefetch_warmed"] is True
        assert pool.stats()["idle"] == 2
        assert len(created_conns) == 2
        assert topic_cache_calls == [True]

        # Even with remaining <= connect_timeout (2.0 <= 5.0), idle connection succeeds immediately!
        with pool.lease(deadline=PrefetchDeadline(budget_s=2.0)) as lease:
            assert lease.connection is not None

        # Warmup must NOT pollute telemetry or session injection dedupe
        assert tracker.snapshot()["sample_count"] == 0
        assert core._session_contexts == {}

        # Stop event aborts cleanly
        stop_ev = threading.Event()
        stop_ev.set()
        aborted = core.warmup_recall_paths(budget_s=15.0, stop_event=stop_ev)
        assert aborted["aborted"] is True
        assert aborted["ok"] is False
    finally:
        pool.shutdown(timeout=2.0)


def test_data_hygiene_detects_unpaired_empty_qa_future_yin_and_fb_ratio():
    from v3core.data_hygiene import collect_data_hygiene

    def _make_conn(
        *,
        qa_total: int = 10,
        qa_empty: int = 0,
        empty_candidates: list[tuple[int, str, str]] | None = None,
        stream_assistant_exists: dict[str, bool] | None = None,
        fallback_shadow_counts: dict[int, int] | None = None,
        cs_assistant_total: int = 20,
        cs_fb_count: int = 0,
        yin_future: int = 0,
        last_qa_id: int = 100,
        dead_letter_count: int = 0,
        max_qa_id: int = 100,
    ):
        exists_map = dict(stream_assistant_exists or {})
        shadow_map = dict(fallback_shadow_counts or {})

        class _Cur:
            def __init__(self):
                self._one = None
                self._all = []

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql, params=None):
                s = " ".join(str(sql).split())
                self._one = None
                self._all = []
                if "to_regclass(" in s:
                    self._one = ("present",)
                elif "COUNT(*) FILTER (WHERE COALESCE(BTRIM(answer), '') = '')" in s:
                    self._one = (qa_total, qa_empty)
                elif "SELECT id, source_id, session_id FROM public.qa_pairs" in s:
                    self._all = list(empty_candidates or [])
                elif "SELECT EXISTS (" in s:
                    ev = str(params[2]) if params and len(params) >= 3 else ""
                    self._one = (bool(exists_map.get(ev, False)),)
                elif "q2.source_id NOT LIKE" in s:
                    qid = int(params[0]) if params else 0
                    self._one = (int(shadow_map.get(qid, 0)),)
                elif "event_id LIKE 'fb:assistant|" in s:
                    self._one = (cs_assistant_total, cs_fb_count)
                elif "FROM public.yin WHERE created_at >" in s:
                    self._one = (yin_future,)
                elif "FROM public.topic_v2_state" in s:
                    self._one = (last_qa_id, dead_letter_count)
                elif "SELECT COALESCE(MAX(id), 0) FROM public.qa_pairs" in s:
                    self._one = (max_qa_id,)

            def fetchone(self):
                return self._one

            def fetchall(self):
                return self._all

        class _Conn:
            autocommit = True

            def cursor(self):
                return _Cur()

        return _Conn()

    # (a) Healthy baseline
    healthy = collect_data_hygiene(_make_conn())
    assert healthy["status"] == "ok"
    assert healthy["degraded"] is False
    assert healthy["warnings"] == []

    # (b) Consecutive unanswered user turns (empty QA, but NO assistant in stream window) -> ok
    unanswered = collect_data_hygiene(
        _make_conn(
            qa_total=12,
            qa_empty=4,
            empty_candidates=[(201, "qa_sync/hermes/s1/e1", "s1")],
            stream_assistant_exists={"e1": False},
        )
    )
    assert unanswered["status"] == "ok"
    assert unanswered["degraded"] is False
    assert unanswered["checks"]["empty_answer_qa"]["recent_empty_with_stream_assistant"] == 0

    # (c) Real pairing bug (empty QA WITH unmerged assistant in stream window) -> degraded
    broken = collect_data_hygiene(
        _make_conn(
            qa_total=12,
            qa_empty=2,
            empty_candidates=[
                (201, "qa_sync/hermes/s1/e1", "s1"),
                (202, "qa_sync/hermes/s1/e2", "s1"),
            ],
            stream_assistant_exists={"e1": True, "e2": True},
        )
    )
    assert broken["status"] == "degraded"
    assert broken["degraded"] is True
    assert broken["checks"]["empty_answer_qa"]["recent_empty_with_stream_assistant"] == 2

    # (d) Future yin.created_at -> degraded
    future_yin = collect_data_hygiene(_make_conn(yin_future=1))
    assert future_yin["status"] == "degraded"
    assert future_yin["degraded"] is True

    # (e) fb:assistant duplicate spike -> warn (not degraded)
    fb_warn = collect_data_hygiene(_make_conn(cs_assistant_total=20, cs_fb_count=5))
    assert fb_warn["status"] == "warn"
    assert fb_warn["degraded"] is False
    assert fb_warn["checks"]["fb_assistant_duplicates"]["fb_ratio"] == 0.25

    # (f) empty-answer ts:/fb: shadow QA matching an answered canonical QA -> warn
    ts_shadow_warn = collect_data_hygiene(
        _make_conn(
            qa_total=12,
            qa_empty=1,
            empty_candidates=[(20343, "qa_sync/hermes/s1/ts:2026-12-21T16:45:00+00:00|user", "s1")],
            stream_assistant_exists={"ts:2026-12-21T16:45:00+00:00|user": False},
            fallback_shadow_counts={20343: 1},
        )
    )
    assert ts_shadow_warn["status"] == "warn"
    assert ts_shadow_warn["degraded"] is False
    assert ts_shadow_warn["checks"]["empty_answer_qa"]["status"] == "warn"
    assert ts_shadow_warn["checks"]["empty_answer_qa"]["recent_empty_fallback_shadow"] == 1
    assert ts_shadow_warn["warnings"] == ["empty_answer_qa:fallback_shadow=1"]


def test_qa_vector_recall_skips_empty_string_answers(monkeypatch):
    from v3core import recall_pool as rp
    from v3core.memory_scope import ReadContext

    executed_sql: list[str] = []

    class _FakeCur:
        def __init__(self, mode: str):
            self._mode = mode
            self._one = None
            self._all = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            executed_sql.append(s)
            self._one = None
            self._all = []
            if "pg_attribute" in s:
                self._one = (True,)
            elif "to_regclass('public.qa_embedding_chunks')" in s:
                self._one = (None,)
            elif "to_regclass('public.derived_memory_invalidations')" in s:
                self._one = (None,)
            elif "FROM public.qa_pairs q" in s:
                self._all = [
                    (1, "2026-12-17", "Q-empty", "", "s1", "project", "p1", "", 0.95),
                    (2, "2026-12-17", "Q-valid", "A-valid", "s1", "project", "p1", "", 0.90),
                ]
            elif "FROM qa_pairs WHERE embedding IS NOT NULL" in s:
                self._all = [
                    (1, "2026-12-17", "Q-empty", "   ", 0.95),
                    (2, "2026-12-17", "Q-valid", "A-valid", 0.90),
                ]

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._all

    class _FakeConn:
        def __init__(self, mode: str):
            self._mode = mode

        def cursor(self):
            return _FakeCur(self._mode)

    @contextlib.contextmanager
    def _fake_lease(pg):
        yield _FakeConn("ok")

    monkeypatch.setattr(rp, "_lease_pg_connection", _fake_lease)
    monkeypatch.setattr(rp, "_pg_is_connected", lambda pg, deadline=None: True)
    monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, tbl: True)

    fake_pg = SimpleNamespace(is_connected=lambda: True)
    ctx = ReadContext(project_id="p1")
    scoped_hits = rp._search_scoped_qa_vector(fake_pg, [1.0, 0.0], ctx, limit=5)
    assert [h.source_id for h in scoped_hits] == ["qa_2"]
    assert any("NULLIF(BTRIM(q.answer), '') IS NOT NULL" in s for s in executed_sql)

    executed_sql.clear()
    hits, pg_fail = rp.recall_pool(
        "test query",
        pg=fake_pg,
        q_emb=[1.0, 0.0],
        include_keyword=False,
        include_card_vector=True,
        include_topic=False,
        include_yin=False,
        include_notes=False,
        limit=5,
        fast_lane=True,
    )
    assert pg_fail is False
    assert [h.source_id for h in hits] == ["qa_2"]
    assert any("NULLIF(BTRIM(answer), '') IS NOT NULL" in s for s in executed_sql)


def test_async_query_embed_overlaps_keyword_lane_and_records_embed_ms(monkeypatch):
    import time
    import pytest
    from v3core import recall_pool as rp

    tracker = get_recall_telemetry()
    tracker.reset()

    class _SlowKwIndex:
        def search_keyword(self, query, limit=10):
            time.sleep(0.12)
            return []

    class _FakeCur:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            self._one = (None,) if "to_regclass(" in s else None
            self._all = [(9, "2026-12-17", "Q-async", "A-async", 0.92)] if "FROM qa_pairs" in s else []

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._all

    class _FakeConn:
        def cursor(self):
            return _FakeCur()

    @contextlib.contextmanager
    def _fake_lease(pg):
        yield _FakeConn()

    monkeypatch.setattr(rp, "_lease_pg_connection", _fake_lease)
    monkeypatch.setattr(rp, "_pg_is_connected", lambda pg, deadline=None: True)
    monkeypatch.setattr(rp, "has_table_scope_columns", lambda cur, tbl: False)

    def _slow_embed():
        time.sleep(0.12)
        return [1.0, 0.0]

    t0 = time.perf_counter()
    hits, pg_fail = rp.recall_pool(
        "async overlap test",
        card_index=_SlowKwIndex(),
        pg=SimpleNamespace(is_connected=lambda: True),
        q_emb=None,
        q_emb_future=rp.AsyncQueryEmbed(_slow_embed),
        include_keyword=True,
        include_card_vector=True,
        include_topic=False,
        include_yin=False,
        include_notes=False,
        limit=5,
        fast_lane=True,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert pg_fail is False
    assert [h.source_id for h in hits] == ["qa_9"]
    assert elapsed_ms < 220.0, f"expected parallel overlap (<220ms), got {elapsed_ms:.1f}ms"
    snap = tracker.snapshot()
    assert snap["stages"]["embed_ms"]["max_ms"] >= 100.0

    # ValueError propagates; RuntimeError degrades gracefully to (None, embed_ms)
    def _bad_val():
        raise ValueError("bad config")

    with pytest.raises(ValueError, match="bad config"):
        rp.AsyncQueryEmbed(_bad_val).resolve()

    def _transient_err():
        raise RuntimeError("network blip")

    val, ems = rp.AsyncQueryEmbed(_transient_err).resolve()
    assert val is None and ems >= 0.0


def test_qa_snapshot_automaton_single_scan_and_cap_matches_nested_reference():
    from v3core import recall_pool as rp

    terms = [f"kw{i:02d}" for i in range(36)] + ["KW01", "kw02", "crossboundary", "rarehit"]
    rows = []
    scan_rows = []
    by_id = {}
    for rid in range(1, 201):
        q = f"question {rid} kw{rid % 18:02d}"
        if rid == 50:
            a = ""
        elif rid == 51:
            a = None
        elif rid == 60:
            q = "prefix cross"
            a = "boundary suffix"
        elif rid == 70:
            a = "rarehit body"
        else:
            a = f"answer {rid} kw{(rid + 3) % 36:02d}"
        sess = "sess.trajectory" if rid % 25 == 0 else "sess-main"
        q_low = q.lower()
        a_low = (a or "").lower()
        entry = (rid, "2026-12-17", q, a, sess, q_low, a_low)
        rows.append(entry)
        is_elig = a is not None and (".trajectory" not in sess)
        qa_low = f"{q_low}\x00{a_low}" if q_low and a_low else (q_low or a_low)
        scan_rows.append((rid, is_elig, qa_low))
        by_id[rid] = entry

    snap = {"rows": rows, "scan_rows": scan_rows, "by_id": by_id, "ids_sorted": True}
    matched_auto: dict = {}
    freq_auto, rows_auto = rp._qa_snapshot_lookup(
        snap,
        terms,
        rare_limit=4,
        per_term_limit=5,
        freq_limit=12,
        tail_quota=2,
        matched_terms_out=matched_auto,
    )

    freq_nested, elig_nested, matched_nested = rp._qa_snapshot_lookup_nested(
        snap,
        terms,
        rare_limit=4,
        per_term_limit=5,
        freq_limit=12,
    )
    assert freq_auto == freq_nested
    assert freq_auto["crossboundary"] == 0  # must NOT match across q/a \x00 boundary
    for idx, term in enumerate(terms):
        tl = term.lower()
        freq = freq_nested[tl]
        cap = 4 if freq <= 3 else max(5, min(freq, 12))
        expected_ids = sorted(elig_nested[idx], reverse=True)[: cap + 2]
        assert [r[0] for r in rows_auto[idx]] == expected_ids
        for rid in expected_ids:
            assert matched_auto[rid] == matched_nested[rid]


def test_has_table_scope_columns_ttl_cache_and_mock_bypass(monkeypatch):
    from v3core import memory_scope as ms

    ms.clear_table_scope_columns_cache()
    monkeypatch.setattr(ms, "_is_real_pg_cursor", lambda cur: True)
    calls = []

    class _Cur:
        def __init__(self, dsn: str):
            self.connection = SimpleNamespace(dsn=dsn, autocommit=True)

        def execute(self, sql, params=None):
            calls.append((self.connection.dsn, params))

        def fetchone(self):
            return (True,)

    # Real DSN -> cached on 2nd call
    c_real = _Cur("host=127.0.0.1 dbname=test")
    assert ms.has_table_scope_columns(c_real, "qa_pairs") is True
    assert ms.has_table_scope_columns(c_real, "qa_pairs") is True
    assert len(calls) == 1

    ms.clear_table_scope_columns_cache()
    assert ms.has_table_scope_columns(c_real, "qa_pairs") is True
    assert len(calls) == 2

    # Empty DSN (mock) -> bypasses cache every call
    c_mock = _Cur("")
    assert ms.has_table_scope_columns(c_mock, "qa_pairs") is True
    assert ms.has_table_scope_columns(c_mock, "qa_pairs") is True
    assert len(calls) == 4


def test_qa_snapshot_incremental_term_cache_matches_nested_across_delta_append():
    from v3core import recall_pool as rp
    from v3core.pg_pool import PgPool

    def _make_entry(rid: int, q: str, a: str, sess: str = "sess-main"):
        return (rid, "2026-12-22", q, a, sess, q.lower(), a.lower())

    rows = [
        _make_entry(i, f"question {i}", f"answer {i} " + ("alpha " if i % 3 == 0 else "beta"))
        for i in range(1, 21)
    ]

    class _Cur:
        def __init__(self, current_rows):
            self._rows = current_rows
            self._res = []

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            if "SELECT id, timestamp, question, answer, session_id FROM qa_pairs WHERE id >" in s:
                min_id = int(params[0]) if params else 0
                self._res = [(r[0], r[1], r[2], r[3], r[4]) for r in self._rows if r[0] > min_id]
            elif "SELECT id, timestamp, question, answer, session_id FROM qa_pairs" in s:
                self._res = [(r[0], r[1], r[2], r[3], r[4]) for r in self._rows]
            elif "to_regclass" in s or "information_schema" in s:
                self._res = [(False,)]
            else:
                self._res = []

        def fetchall(self):
            return list(self._res)

        def fetchone(self):
            return self._res[0] if self._res else None

    pool = PgPool(connect=lambda: None, max_connections=2, min_connections=0)
    try:
        cur1 = _Cur(rows)
        snap1 = rp._qa_snapshot_load(None, pool, cur1, (20, 20), {})
        terms = ["alpha", "ALPHA", "beta", "gamma"]
        m1: dict = {}
        f1, r1 = rp._qa_snapshot_lookup(
            snap1, terms, rare_limit=4, per_term_limit=5, freq_limit=12, tail_quota=1, matched_terms_out=m1
        )
        assert "alpha" in snap1["term_cache"] and "beta" in snap1["term_cache"]
        nf1, nel1, nm1 = rp._qa_snapshot_lookup_nested(
            snap1, terms, rare_limit=4, per_term_limit=5, freq_limit=12
        )
        assert f1 == nf1
        for i in range(len(terms)):
            assert [x[0] for x in r1[i]] == sorted(nel1[i], reverse=True)[: (4 if nf1[terms[i].lower()] <= 3 else max(5, min(nf1[terms[i].lower()], 12))) + 1]
            for x in r1[i]:
                assert m1[x[0]] == nm1[x[0]]

        # Incremental delta append: term_cache MUST be preserved and advance on delta rows
        rows2 = list(rows) + [
            _make_entry(21, "question 21", "answer 21 alpha gamma"),
            _make_entry(22, "question 22", "answer 22 beta"),
        ]
        cur2 = _Cur(rows2)
        snap2 = rp._qa_snapshot_load(None, pool, cur2, (22, 22), {})
        assert snap2["term_cache"]  # preserved across incremental append
        m2: dict = {}
        f2, r2 = rp._qa_snapshot_lookup(
            snap2, terms, rare_limit=4, per_term_limit=5, freq_limit=12, tail_quota=1, matched_terms_out=m2
        )
        nf2, nel2, nm2 = rp._qa_snapshot_lookup_nested(
            snap2, terms, rare_limit=4, per_term_limit=5, freq_limit=12
        )
        assert f2 == nf2
        for i in range(len(terms)):
            assert [x[0] for x in r2[i]] == sorted(nel2[i], reverse=True)[: (4 if nf2[terms[i].lower()] <= 3 else max(5, min(nf2[terms[i].lower()], 12))) + 1]
            for x in r2[i]:
                assert m2[x[0]] == nm2[x[0]]

        # Full reload (shrunk count) clears term_cache
        cur3 = _Cur(rows[:5])
        snap3 = rp._qa_snapshot_load(None, pool, cur3, (5, 5), {})
        assert snap3["term_cache"] == {}
    finally:
        pool.shutdown()


def test_recall_pool_parallel_vector_and_yin_notes_overlap_and_writer_reserve(monkeypatch):
    import time
    from v3core import recall_pool as rp
    from v3core.pg_pool import PgPool
    from v3core.recall_telemetry import RecallLatencyTracker

    class _FakeCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            if "FROM qa_pairs WHERE embedding IS NOT NULL" in s:
                time.sleep(0.08)
                self._rows = [(99, "2026-12-22", "Q99", "A99", 0.91)]
            elif "FROM observation_notes" in s:
                time.sleep(0.08)
                self._rows = [(7, "v7", "obs note 7", 0.85, "2026-12-22T00:00:00Z", None)]
            else:
                self._rows = []

        def fetchall(self):
            return list(self._rows)

        def fetchone(self):
            return (False,)

    class _FakeConn:
        autocommit = True

        def cursor(self):
            return _FakeCur()

        def rollback(self):
            pass

        def close(self):
            pass

    pool = PgPool(connect=lambda: _FakeConn(), max_connections=4, min_connections=0)

    class _FakeStore:
        def __init__(self, p):
            self.pool = p

        def is_connected(self):
            return True

        def lease(self, timeout=5.0):
            return self.pool.lease(timeout=timeout)

        def search(self, q_emb, kind="message", limit=10):
            return [{"source_id": "m1", "title": "t1", "content": "msg1", "cosine": 0.8}]

        def search_effective(self, q_emb, limit=10):
            return []

    monkeypatch.setattr(rp, "_has_qa_embedding_chunks_table", lambda cur: False)
    monkeypatch.setattr(rp, "_has_observation_embedding_chunks_table", lambda cur: False)
    monkeypatch.setattr("v3core.yin_pool.search_yin", lambda *a, **k: [])
    monkeypatch.setattr("v3core.derived_suppression.table_installed", lambda cur: False)

    tracker = RecallLatencyTracker()
    monkeypatch.setattr("v3core.recall_telemetry.get_recall_telemetry", lambda: tracker)

    pg = _FakeStore(pool)
    try:
        t0 = time.perf_counter()
        hits, pg_fail = rp.recall_pool(
            "hello",
            pg=pg,
            q_emb=[0.1, 0.2, 0.3],
            include_keyword=False,
            include_card_vector=True,
            include_topic=False,
            include_message_vector=True,
            include_effective=True,
            include_yin=True,
            include_notes=True,
            limit=5,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert pg_fail is False
        sids = {h.source_id for h in hits}
        assert "qa_99" in sids
        assert "note:v7" in sids
        assert elapsed_ms < 145.0, f"expected parallel overlap (<145ms), got {elapsed_ms:.1f}ms"
        assert pool._worker_reserved == 0
        snap = tracker.snapshot()
        assert snap["stages"]["yin_notes_ms"]["max_ms"] >= 60.0
    finally:
        pool.shutdown()


def test_has_observation_embedding_chunks_table_ttl_cache_and_mock_bypass(monkeypatch):
    from v3core import recall_pool as rp

    with rp._OBS_EMBED_CHUNKS_CACHE_LOCK:
        rp._OBS_EMBED_CHUNKS_CACHE.clear()
    monkeypatch.setattr(rp, "_is_real_pg_cursor", lambda cur: True)
    calls = []

    class _Cur:
        def __init__(self, dsn: str):
            self.connection = SimpleNamespace(dsn=dsn, autocommit=True)

        def execute(self, sql, params=None):
            calls.append(self.connection.dsn)

        def fetchone(self):
            return (True,)

    c_real = _Cur("host=127.0.0.1 dbname=test")
    assert rp._has_observation_embedding_chunks_table(c_real) is True
    assert rp._has_observation_embedding_chunks_table(c_real) is True
    assert len(calls) == 1

    c_mock = _Cur("")
    assert rp._has_observation_embedding_chunks_table(c_mock) is True
    assert rp._has_observation_embedding_chunks_table(c_mock) is True
    assert len(calls) == 3
