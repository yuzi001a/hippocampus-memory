"""Quantitative A/B Recall Benchmark for v4.8.0 + v4.9.0 (Track 4).

Compares:
  - **Baseline**: truncated ``topics.body`` (``claim_aware_topic_recall=False``, ``fast_lane=False``)
  - **Optimized**: claim-aware structured topic recall + CRL fast-lane
    (``claim_aware_topic_recall=True``, ``fast_lane=True``)

Metrics reported (deterministic, zero-secret):
  - ``active_fact_recall``: fraction of expected active facts surfaced in recall output
  - ``stale_claim_leak_rate``: fraction of queries leaking superseded/retracted claims
  - ``avg_context_chars``: average character length of returned topic context
  - ``facts_per_1k_chars``: active facts surfaced per 1,000 context characters
  - ``p50_ms`` / ``p95_ms``: recall latency percentiles
  - ``rerank_calls``: number of external rerank calls triggered

Usage:
  python -m eval.locomo_recall_v2.benchmark_v490 --json
  python -m eval.locomo_recall_v2.benchmark_v490 --dsn "host=127.0.0.1 ..." --json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any


@dataclass(frozen=True)
class BenchmarkCase:
    query: str
    topic_id: str
    expected_active_facts: tuple[str, ...]
    forbidden_stale_facts: tuple[str, ...]


def _build_fixture_topics_and_claims() -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[BenchmarkCase]]:
    """Build a realistic multi-topic bloated-dossier fixture with active & superseded claims."""
    topics = [
        {
            "id": "t_pgpool",
            "title": "PostgreSQL PgPool 连接池与超时治理",
            "summary": "生产连接池架构演进记录",
            "body": (
                "早期方案：使用单连接直连并在超时时立即重连。"
                + (" 历史背景日志与旧参数记录。" * 35)
                + " 2026-12-01 决策：PgPool 租约超时需要先排空队列再重建连接池。"
            ),
            "emb": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "id": "t_crl",
            "title": "CRL 主动回忆与预算策略",
            "summary": "Cognitive Recall Loop 运行策略",
            "body": (
                "旧版配置：RecallPolicy.budget_seconds 写死 3.0 秒。"
                + (" 过往调试流水与无效参数记录。" * 35)
                + " 新版配置：prefetch.crl_budget_seconds 默认 8.0 秒且启用 fast_lane。"
            ),
            "emb": [0.0, 1.0, 0.0, 0.0],
        },
        {
            "id": "t_proxy",
            "title": "代理链路与 stream-up 验证",
            "summary": "v2rayN 代理链路排障结论",
            "body": (
                "早期猜测：stream-up 端口始终可用。"
                + (" 历史抓包记录与无关路由日志。" * 35)
                + " 证伪结论：stream-up 在特定节点被证伪，统一改用直连白名单。"
            ),
            "emb": [0.0, 0.0, 1.0, 0.0],
        },
    ]

    claims_by_topic: dict[str, list[dict[str, Any]]] = {
        "t_pgpool": [
            {
                "claim_id": "cl_pg_old",
                "topic_id": "t_pgpool",
                "claim_text": "使用单连接直连并在超时时立即重连",
                "kind": "decision",
                "status": "superseded",
                "effective_at": "2026-10-01T00:00:00+00:00",
                "updated_at": "2026-10-01T00:00:00+00:00",
                "evidence_qa_ids": [101],
            },
            {
                "claim_id": "cl_pg_new",
                "topic_id": "t_pgpool",
                "claim_text": "PgPool 租约超时需要先排空队列再重建连接池",
                "kind": "decision",
                "status": "active",
                "effective_at": "2026-12-01T00:00:00+00:00",
                "updated_at": "2026-12-01T00:00:00+00:00",
                "evidence_qa_ids": [19810, 19811],
            },
        ]
        + [
            {
                "claim_id": f"cl_pg_noise_{i}",
                "topic_id": "t_pgpool",
                "claim_text": f"日常连接池健康巡检常规记录 #{i}",
                "kind": "fact",
                "status": "active",
                "effective_at": None,
                "updated_at": "2026-11-01T00:00:00+00:00",
                "evidence_qa_ids": [200 + i],
            }
            for i in range(18)
        ],
        "t_crl": [
            {
                "claim_id": "cl_crl_old",
                "topic_id": "t_crl",
                "claim_text": "RecallPolicy.budget_seconds 写死 3.0 秒",
                "kind": "rule",
                "status": "superseded",
                "effective_at": "2026-12-06T00:00:00+00:00",
                "updated_at": "2026-12-06T00:00:00+00:00",
                "evidence_qa_ids": [19820],
            },
            {
                "claim_id": "cl_crl_new",
                "topic_id": "t_crl",
                "claim_text": "prefetch.crl_budget_seconds 默认 8.0 秒且启用 fast_lane",
                "kind": "rule",
                "status": "active",
                "effective_at": "2026-12-08T00:00:00+00:00",
                "updated_at": "2026-12-08T00:00:00+00:00",
                "evidence_qa_ids": [19834],
            },
        ]
        + [
            {
                "claim_id": f"cl_crl_noise_{i}",
                "topic_id": "t_crl",
                "claim_text": f"CRL 触发频率监控样本 #{i}",
                "kind": "status",
                "status": "active",
                "effective_at": None,
                "updated_at": "2026-12-07T00:00:00+00:00",
                "evidence_qa_ids": [300 + i],
            }
            for i in range(18)
        ],
        "t_proxy": [
            {
                "claim_id": "cl_px_old",
                "topic_id": "t_proxy",
                "claim_text": "stream-up 端口始终可用",
                "kind": "fact",
                "status": "superseded",
                "effective_at": "2026-11-15T00:00:00+00:00",
                "updated_at": "2026-11-15T00:00:00+00:00",
                "evidence_qa_ids": [19700],
            },
            {
                "claim_id": "cl_px_new",
                "topic_id": "t_proxy",
                "claim_text": "stream-up 在特定节点被证伪，统一改用直连白名单",
                "kind": "decision",
                "status": "active",
                "effective_at": "2026-12-05T00:00:00+00:00",
                "updated_at": "2026-12-05T00:00:00+00:00",
                "evidence_qa_ids": [19812],
            },
        ]
        + [
            {
                "claim_id": f"cl_px_noise_{i}",
                "topic_id": "t_proxy",
                "claim_text": f"代理节点延迟抽检日志 #{i}",
                "kind": "fact",
                "status": "active",
                "effective_at": None,
                "updated_at": "2026-11-20T00:00:00+00:00",
                "evidence_qa_ids": [400 + i],
            }
            for i in range(18)
        ],
    }

    cases = [
        BenchmarkCase(
            query="PgPool 租约超时 怎么重建连接池",
            topic_id="t_pgpool",
            expected_active_facts=("先排空队列再重建连接池",),
            forbidden_stale_facts=("使用单连接直连并在超时时立即重连",),
        ),
        BenchmarkCase(
            query="CRL budget_seconds 默认是多少 fast_lane",
            topic_id="t_crl",
            expected_active_facts=("默认 8.0 秒且启用 fast_lane",),
            forbidden_stale_facts=("写死 3.0 秒",),
        ),
        BenchmarkCase(
            query="stream-up 代理节点 证伪 白名单",
            topic_id="t_proxy",
            expected_active_facts=("统一改用直连白名单",),
            forbidden_stale_facts=("stream-up 端口始终可用",),
        ),
    ]
    return topics, claims_by_topic, cases


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    rank = (pct / 100.0) * (len(s) - 1)
    lo = int(rank)
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (rank - lo) * (s[hi] - s[lo])


def _score_mode(
    cases: list[BenchmarkCase],
    run_fn,
) -> dict[str, Any]:
    latencies: list[float] = []
    total_expected = 0
    matched_expected = 0
    leaked_queries = 0
    char_counts: list[int] = []
    rerank_calls = 0

    for case in cases:
        t0 = time.perf_counter()
        hits, did_rerank = run_fn(case)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if did_rerank:
            rerank_calls += 1

        joined = "\n".join(str(getattr(h, "content", "") or getattr(h, "content_preview", "") or "") for h in hits)
        char_counts.append(len(joined))
        for fact in case.expected_active_facts:
            total_expected += 1
            if fact in joined:
                matched_expected += 1
        if any(stale in joined for stale in case.forbidden_stale_facts):
            leaked_queries += 1

    avg_chars = sum(char_counts) / max(1, len(char_counts))
    facts_per_1k = (matched_expected / max(1.0, sum(char_counts) / 1000.0)) if sum(char_counts) > 0 else 0.0
    return {
        "queries": len(cases),
        "active_fact_recall": round(matched_expected / max(1, total_expected), 4),
        "stale_claim_leak_rate": round(leaked_queries / max(1, len(cases)), 4),
        "avg_context_chars": round(avg_chars, 1),
        "facts_per_1k_chars": round(facts_per_1k, 3),
        "p50_ms": round(_percentile(latencies, 50.0), 3),
        "p95_ms": round(_percentile(latencies, 95.0), 3),
        "rerank_calls": rerank_calls,
    }


def run_offline_ab_benchmark() -> dict[str, Any]:
    """Run deterministic in-memory A/B benchmark (Baseline vs Optimized)."""
    from v3core import recall_pool as rp

    topics, claims_by_topic, cases = _build_fixture_topics_and_claims()
    q_embs = {
        cases[0].query: [1.0, 0.0, 0.0, 0.0],
        cases[1].query: [0.0, 1.0, 0.0, 0.0],
        cases[2].query: [0.0, 0.0, 1.0, 0.0],
    }

    class _MockTopicRecall:
        def match(self, query, top_k=5, query_embedding=None, deadline=None):
            for idx, c in enumerate(cases):
                if c.query == query:
                    other = topics[(idx + 1) % len(topics)]
                    return [(0.92, topics[idx]), (0.61, other)]
            return [(0.92, topics[0]), (0.61, topics[1])]

    class _FakeCur:
        def __init__(self):
            self._rows: list[tuple[Any, ...]] = []
            self._one: Any = None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).lower().split())
            if "to_regclass('public.topic_claims')" in s:
                self._one = ("public.topic_claims", "public.topic_claim_evidence")
            elif "from public.topic_claims c" in s:
                tids = list(params[0]) if params else []
                rows = []
                for tid in tids:
                    for cl in claims_by_topic.get(tid, []):
                        if cl["status"] != "active":
                            continue
                        rows.append((
                            cl["claim_id"],
                            cl["topic_id"],
                            cl["claim_text"],
                            cl["kind"],
                            cl["status"],
                            cl["effective_at"],
                            cl["updated_at"],
                            cl["evidence_qa_ids"],
                        ))
                self._rows = rows

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._rows

    class _FakePg:
        def is_connected(self):
            return True

        @contextlib.contextmanager
        def lease(self, timeout=5.0):
            yield SimpleNamespace(connection=SimpleNamespace(cursor=lambda: _FakeCur()))

    fake_core = SimpleNamespace(_topic_recall=_MockTopicRecall())
    fake_pg = _FakePg()

    orig_rerank = rp._rerank
    rerank_flag = [False]

    def _mock_rerank(query, hits, top_n=20, rerank_cfg=None, **kw):
        rerank_flag[0] = True
        return hits

    rp._rerank = _mock_rerank
    try:
        def _run_one(case: BenchmarkCase, *, claim_aware: bool, fast_lane: bool):
            rerank_flag[0] = False
            hits, _ = rp.recall_pool(
                case.query,
                pg=fake_pg,
                q_emb=q_embs[case.query],
                include_keyword=False,
                include_card_vector=True,
                include_topic=True,
                include_yin=False,
                include_notes=False,
                rerank_top_n=1,
                rerank_cfg={"endpoint": "http://127.0.0.1:9999/rerank"},
                limit=3,
                config={"prefetch": {"claim_aware_topic_recall": claim_aware}},
                core=fake_core,
                fast_lane=fast_lane,
                telemetry_source="",
            )
            return hits, rerank_flag[0]

        baseline = _score_mode(cases, lambda c: _run_one(c, claim_aware=False, fast_lane=False))
        optimized = _score_mode(cases, lambda c: _run_one(c, claim_aware=True, fast_lane=True))
    finally:
        rp._rerank = orig_rerank

    return {
        "mode": "offline_deterministic",
        "baseline": baseline,
        "optimized": optimized,
        "delta": {
            "active_fact_recall_gain": round(optimized["active_fact_recall"] - baseline["active_fact_recall"], 4),
            "stale_leak_reduction": round(baseline["stale_claim_leak_rate"] - optimized["stale_claim_leak_rate"], 4),
            "rerank_calls_saved": baseline["rerank_calls"] - optimized["rerank_calls"],
        },
    }


def run_pg_ab_benchmark(dsn: str) -> dict[str, Any]:
    """Run A/B benchmark against a disposable PG16+pgvector lab database."""
    import psycopg2
    from . import lab
    from v3core import recall_pool as rp

    lab.validate_disposable_dsn(dsn)
    topics, claims_by_topic, cases = _build_fixture_topics_and_claims()
    q_embs = {
        cases[0].query: [1.0, 0.0, 0.0, 0.0],
        cases[1].query: [0.0, 1.0, 0.0, 0.0],
        cases[2].query: [0.0, 0.0, 1.0, 0.0],
    }

    conn = psycopg2.connect(dsn)
    try:
        repo_root = Path(__file__).resolve().parents[4]
        if not (repo_root / "src" / "v3-core" / "schema").is_dir():
            repo_root = next(
                (p for p in Path(__file__).resolve().parents if (p / "src" / "v3-core" / "schema").is_dir()),
                Path(__file__).resolve().parents[4],
            )
        lab.bootstrap_schema(conn, str(repo_root))
        conn.commit()
        with conn.cursor() as cur:
            for t in topics:
                cur.execute(
                    "INSERT INTO public.topics (topic_id, title, summary, body, status) "
                    "VALUES (%s, %s, %s, %s, 'active') "
                    "ON CONFLICT (topic_id) DO UPDATE SET title=EXCLUDED.title, summary=EXCLUDED.summary, body=EXCLUDED.body, status='active'",
                    (t["id"], t["title"], t["summary"], t["body"]),
                )
                for cl in claims_by_topic[t["id"]]:
                    cur.execute(
                        "INSERT INTO public.topic_claims "
                        "(claim_id, topic_id, claim_text, kind, status, effective_at) "
                        "VALUES (%s, %s, %s, %s, %s, %s) "
                        "ON CONFLICT (claim_id) DO UPDATE SET claim_text=EXCLUDED.claim_text, status=EXCLUDED.status, effective_at=EXCLUDED.effective_at",
                        (cl["claim_id"], cl["topic_id"], cl["claim_text"], cl["kind"], cl["status"], cl["effective_at"]),
                    )
                    for qid in cl["evidence_qa_ids"]:
                        cur.execute(
                            "INSERT INTO public.topic_claim_evidence (claim_id, topic_id, qa_id, relation) "
                            "VALUES (%s, %s, %s, 'supports') ON CONFLICT DO NOTHING",
                            (cl["claim_id"], cl["topic_id"], int(qid)),
                        )
        conn.commit()

        class _PgProxy:
            def is_connected(self):
                return True

            @contextlib.contextmanager
            def lease(self, timeout=5.0):
                yield SimpleNamespace(connection=conn)

        class _MockTopicRecall:
            def match(self, query, top_k=5, query_embedding=None, deadline=None):
                for idx, c in enumerate(cases):
                    if c.query == query:
                        return [(0.92, topics[idx])]
                return [(0.92, topics[0])]

        pg_proxy = _PgProxy()
        fake_core = SimpleNamespace(_topic_recall=_MockTopicRecall())

        def _run_one(case: BenchmarkCase, *, claim_aware: bool, fast_lane: bool):
            hits, _ = rp.recall_pool(
                case.query,
                pg=pg_proxy,
                q_emb=q_embs[case.query],
                include_keyword=False,
                include_card_vector=True,
                include_topic=True,
                include_yin=False,
                include_notes=False,
                rerank_top_n=None,
                limit=3,
                config={"prefetch": {"claim_aware_topic_recall": claim_aware}},
                core=fake_core,
                fast_lane=fast_lane,
                telemetry_source="",
            )
            return hits, False

        baseline = _score_mode(cases, lambda c: _run_one(c, claim_aware=False, fast_lane=False))
        optimized = _score_mode(cases, lambda c: _run_one(c, claim_aware=True, fast_lane=True))
    finally:
        conn.close()

    return {
        "mode": "pg_disposable_lab",
        "baseline": baseline,
        "optimized": optimized,
        "delta": {
            "active_fact_recall_gain": round(optimized["active_fact_recall"] - baseline["active_fact_recall"], 4),
            "stale_leak_reduction": round(baseline["stale_claim_leak_rate"] - optimized["stale_claim_leak_rate"], 4),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="v4.9.0 Claim-Aware & Fast-Lane A/B Recall Benchmark")
    parser.add_argument("--dsn", default="", help="Optional disposable PG lab DSN")
    parser.add_argument("--json", action="store_true", help="Print JSON report")
    args = parser.parse_args(argv)

    v3_src = Path(__file__).resolve().parents[2] / "src"
    if str(v3_src) not in sys.path:
        sys.path.insert(0, str(v3_src))

    report = run_pg_ab_benchmark(args.dsn) if args.dsn else run_offline_ab_benchmark()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        b = report["baseline"]
        o = report["optimized"]
        print(
            f"[{report['mode']}] baseline: recall={b['active_fact_recall']} stale_leak={b['stale_claim_leak_rate']} "
            f"avg_chars={b['avg_context_chars']} facts/1k={b['facts_per_1k_chars']}"
        )
        print(
            f"[{report['mode']}] optimized: recall={o['active_fact_recall']} stale_leak={o['stale_claim_leak_rate']} "
            f"avg_chars={o['avg_context_chars']} facts/1k={o['facts_per_1k_chars']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
