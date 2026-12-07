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
            elif "to_regclass('public.topic_v2_state')" in s:
                self._res = ("public.topic_v2_state",)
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
