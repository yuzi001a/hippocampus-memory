# -*- coding: utf-8 -*-
"""v4.9.0 tests: claim-aware structured topic recall and quantitative A/B benchmark."""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
EVAL_PKG_ROOT = REPO_ROOT / "src" / "v3-core"
for _p in (str(V3CORE_SRC), str(EVAL_PKG_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v3core.claim_recall import (
    enrich_topic_hits_with_claims,
    fetch_active_claims_for_topics,
    format_claim_enriched_topic_content,
    select_relevant_claims,
)
from v3core.config_model import from_legacy_dict
from v3core.types import RecallHit


def test_select_relevant_claims_excludes_superseded_and_ranks_by_relevance_and_temporal_cues():
    claims = [
        {
            "claim_id": "c_stale",
            "topic_id": "t_1",
            "claim_text": "PgPool 超时直接重连单连接",
            "kind": "decision",
            "status": "superseded",
            "effective_at": "2026-10-01T00:00:00+00:00",
            "updated_at": "2026-10-01T00:00:00+00:00",
            "evidence_qa_ids": [1, 2, 3],
        },
        {
            "claim_id": "c_retracted",
            "topic_id": "t_1",
            "claim_text": "PgPool 可以关闭连接池",
            "kind": "rule",
            "status": "retracted",
            "effective_at": None,
            "updated_at": "2026-10-02T00:00:00+00:00",
            "evidence_qa_ids": [],
        },
        {
            "claim_id": "c_noise",
            "topic_id": "t_1",
            "claim_text": "每周五例行备份检查",
            "kind": "fact",
            "status": "active",
            "effective_at": None,
            "updated_at": "2026-11-01T00:00:00+00:00",
            "evidence_qa_ids": [50],
        },
        {
            "claim_id": "c_rel",
            "topic_id": "t_1",
            "claim_text": "PgPool 租约超时需先排空队列再重建连接池",
            "kind": "decision",
            "status": "active",
            "effective_at": "2026-12-01T00:00:00+00:00",
            "updated_at": "2026-12-01T00:00:00+00:00",
            "evidence_qa_ids": [19810, 19811],
        },
    ]

    selected = select_relevant_claims("什么时候决定 PgPool 超时先排空队列", claims, max_claims=2)
    assert [c["claim_id"] for c in selected] == ["c_rel", "c_noise"]
    assert all(c["status"] == "active" for c in selected)

    block = format_claim_enriched_topic_content("PgPool", "连接池治理", selected)
    assert "核心结论 (Active Claims):" in block
    assert "PgPool 租约超时需先排空队列再重建连接池" in block
    assert "effective: 2026-12-01" in block
    assert "qa: #19810,#19811" in block
    assert "直接重连单连接" not in block

    assert format_claim_enriched_topic_content("PgPool", "", [], fallback_body="RAW_BODY") == "RAW_BODY"


def test_claim_recall_missing_table_fail_open_and_recall_pool_integration():
    cfg = from_legacy_dict({"prefetch": {"claim_aware_topic_recall": False}})
    assert cfg.prefetch.claim_aware_topic_recall is False
    assert from_legacy_dict({}).prefetch.claim_aware_topic_recall is True

    # Missing table -> fail-open {}
    class _MissingCur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            self._one = (None, None)

        def fetchone(self):
            return self._one

    class _MissingPg:
        @contextlib.contextmanager
        def lease(self, timeout=5.0):
            yield SimpleNamespace(connection=SimpleNamespace(cursor=lambda: _MissingCur()))

    assert fetch_active_claims_for_topics(_MissingPg(), ["t_1"]) == {}

    # Present table -> enriches RecallHit and TopicRecall.enrich_matches_with_claims
    class _ActiveCur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).lower().split())
            if "to_regclass('public.topic_claims')" in s:
                self._one = ("public.topic_claims", "public.topic_claim_evidence")
            else:
                self._rows = [
                    (
                        "cl_1",
                        "t_abc",
                        "NATS JetStream 用于跨进程异步队列",
                        "decision",
                        "active",
                        "2026-12-05T00:00:00+00:00",
                        "2026-12-05T00:00:00+00:00",
                        [19833],
                    )
                ]

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._rows

    class _ActivePg:
        def is_connected(self):
            return True

        @contextlib.contextmanager
        def lease(self, timeout=5.0):
            yield SimpleNamespace(connection=SimpleNamespace(cursor=lambda: _ActiveCur()))

    hit = RecallHit(
        source_id="topic_t_abc",
        title="队列架构",
        content_preview="旧截断文本",
        content="旧截断文本",
        category="topic",
        tags=[],
        cosine=0.9,
        rrf_score=1.2,
        kind="topic",
    )
    count = enrich_topic_hits_with_claims("NATS JetStream 队列", [hit], _ActivePg())
    assert count == 1
    assert "NATS JetStream 用于跨进程异步队列" in hit.content
    assert "qa: #19833" in hit.content
    assert len(getattr(hit, "active_claims", [])) == 1

    from v3core.topic_recall import TopicRecall

    tr = TopicRecall(pool=_ActivePg())
    enriched_matches = tr.enrich_matches_with_claims(
        "NATS JetStream",
        [(0.91, {"id": "t_abc", "title": "队列架构", "summary": "摘要", "body": "旧正文"})],
    )
    assert len(enriched_matches) == 1
    assert "NATS JetStream 用于跨进程异步队列" in enriched_matches[0][1]["body"]


def test_benchmark_v490_offline_ab_improves_density_and_eliminates_stale_leaks():
    from eval.locomo_recall_v2.benchmark_v490 import run_offline_ab_benchmark

    report = run_offline_ab_benchmark()
    b = report["baseline"]
    o = report["optimized"]
    assert b["stale_claim_leak_rate"] > 0.0
    assert o["stale_claim_leak_rate"] == 0.0
    assert o["active_fact_recall"] >= b["active_fact_recall"]
    assert o["facts_per_1k_chars"] > b["facts_per_1k_chars"]
    assert o["rerank_calls"] == 0
    assert report["delta"]["rerank_calls_saved"] == b["queries"]
