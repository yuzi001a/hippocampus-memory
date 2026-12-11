# -*- coding: utf-8 -*-
"""Regression suite for P1 correctness/async issues & P2 hardening in Topic V2."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import pytest

from _topic_writer_fake import CLAIM_TABLE_PROBE, CLAIMS_SCHEMA, LEGACY_SCHEMA, topic_writer_probe  # noqa: E402
from v3core import recall_pool as rp_mod  # noqa: E402
from v3core.topic_v2 import (  # noqa: E402
    TopicClaim,
    TopicConsolidatorV2,
    TopicDossier,
    apply_topic_v2_ranking_guard,
    consolidate_pg_incremental,
    encode_topic_v2_header,
    enforce_topic_v2_post_rerank_order,
    parse_topic_v2_header,
    strip_topic_v2_header,
)


def _utc(hours_ago: float) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _embed(text: str) -> list[float]:
    vec = [0.0] * 128
    low = str(text or "").lower()
    buckets = [
        (0, ("定时", "任务", "调度", "cron", "scheduler", "event-scheduler")),
        (1, ("数据库", "连接池", "pgbouncer", "postgres", "pool")),
        (2, ("主题", "界面", "darkmode", "theme", "ui")),
        (3, ("鉴权", "认证", "oauth", "token", "auth")),
        (4, ("部署", "容器", "k8s", "helm")),
    ]
    for idx, kws in buckets:
        if any(k in low for k in kws):
            for j in range(12):
                vec[idx * 16 + j] += 2.0
    for i in range(max(len(low) - 1, 1)):
        h = int.from_bytes(hashlib.blake2b(low[i : i + 2].encode("utf-8"), digest_size=4).digest(), "little")
        vec[80 + (h % 48)] += 0.3
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# ---------------------------------------------------------------------------
# P1-1: Rerank must NOT overturn Topic V2 freshness demotion
# ---------------------------------------------------------------------------

def test_p1_rerank_cannot_overturn_topic_v2_freshness_guard(monkeypatch):
    class _StubPg:
        def lease(self, timeout=5.0):
            raise AssertionError("PG should not be hit in unit stub")

    fresh_header = encode_topic_v2_header(
        TopicConsolidatorV2(embed_fn=_embed).consolidate_qa_stream(
            [
                {
                    "id": 10,
                    "timestamp": _utc(48),
                    "question": "定时任务最初用什么？",
                    "answer": "早期使用 Cron-Worker-V1。",
                },
                {
                    "id": 20,
                    "timestamp": _utc(1),
                    "question": "定时任务现在用什么？",
                    "answer": "正式废弃 Cron-Worker-V1，改为 Event-Scheduler-V2。",
                },
            ]
        )[0][0]
    )

    superseded_qa = rp_mod.RecallHit(
        source_id="qa_10",
        kind="qa",
        title="定时任务最初用什么？",
        content="早期使用 Cron-Worker-V1。",
        content_preview="早期使用 Cron-Worker-V1。",
        rrf_score=0.05,
        created_at=_utc(48),
    )
    stale_topic_header = (
        '<!-- topic_v2:{"v":2,"last_qa":10,"last_at":"2026-11-26T00:00:00Z",'
        '"active_qas":[10],"superseded_qas":[]} -->'
    )
    stale_topic = rp_mod.RecallHit(
        source_id="topic_tv2_old_cron_10",
        kind="topic",
        title="定时任务调度",
        content=f"{stale_topic_header}\n- 当前结论：使用 Cron-Worker-V1 进行轮询调度。",
        content_preview=f"{stale_topic_header}\n- 当前结论：使用 Cron-Worker-V1 进行轮询调度。",
        rrf_score=0.06,
        created_at=_utc(48),
    )
    fresh_topic = rp_mod.RecallHit(
        source_id="topic_tv2_sched_20",
        kind="topic",
        title="定时任务调度",
        content=f"{fresh_header}\n- 当前结论：正式采用 Event-Scheduler-V2。",
        content_preview=f"{fresh_header}\n- 当前结论：正式采用 Event-Scheduler-V2。",
        rrf_score=0.04,
        created_at=_utc(1),
    )
    active_qa = rp_mod.RecallHit(
        source_id="qa_20",
        kind="qa",
        title="定时任务现在用什么？",
        content="正式废弃 Cron-Worker-V1，改为 Event-Scheduler-V2。",
        content_preview="正式废弃 Cron-Worker-V1，改为 Event-Scheduler-V2。",
        rrf_score=0.045,
        created_at=_utc(1),
    )

    scored = [superseded_qa, stale_topic, fresh_topic, active_qa]
    guard = apply_topic_v2_ranking_guard(scored, query="现在定时任务采用什么方案？")
    assert set(guard["demoted_sids"]) == {"qa_10", "topic_tv2_old_cron_10"}

    # Simulate Rerank returning higher cosine for stale topic & superseded QA than active hits!
    for h in scored:
        if h.source_id in ("qa_10", "topic_tv2_old_cron_10"):
            h.cosine = 0.99
        else:
            h.cosine = 0.72
    reranked_raw = sorted(scored, key=lambda h: -h.cosine)
    assert reranked_raw[0].source_id in ("qa_10", "topic_tv2_old_cron_10")

    enforced = enforce_topic_v2_post_rerank_order(
        reranked_raw,
        demoted_sids=guard["demoted_sids"],
        is_historical=guard["is_historical"],
    )
    enforced_ids = [h.source_id for h in enforced]
    assert enforced_ids[:2] == ["topic_tv2_sched_20", "qa_20"] or set(enforced_ids[:2]) == {
        "topic_tv2_sched_20",
        "qa_20",
    }
    assert enforced_ids.index("qa_20") < enforced_ids.index("qa_10")
    assert enforced_ids.index("topic_tv2_sched_20") < enforced_ids.index("topic_tv2_old_cron_10")


# ---------------------------------------------------------------------------
# P1-2: Cross-topic max QA ID must NOT demote unrelated Topic A
# P1-3: Unrelated long-term Yin / Note must NOT be demoted indiscriminately
# ---------------------------------------------------------------------------

def test_p1_cross_topic_isolation_and_scoped_yin_note_demotion():
    consolidator = TopicConsolidatorV2(embed_fn=_embed)
    dossiers, _ = consolidator.consolidate_qa_stream(
        [
            {
                "id": 90,
                "timestamp": _utc(96),
                "question": "数据库连接池最初用什么？",
                "answer": "早期采用 DirectConn-V0 直连模式。",
            },
            {
                "id": 100,
                "timestamp": _utc(72),
                "question": "数据库连接池现在采用什么？",
                "answer": "正式废弃 DirectConn-V0，改为 PgBouncer 连接池。",
            },
            {
                "id": 200,
                "timestamp": _utc(1),
                "question": "前端界面默认主题配色选什么？",
                "answer": "UI 启用 DarkMode 深色主题，废止 LightTheme-Legacy，改为 DarkMode-V2。",
            },
        ]
    )
    topic_a = next(d for d in dossiers if d.last_evidence_qa_id == 100)
    assert 90 in topic_a.superseded_qa_ids()

    hit_topic_a = rp_mod.RecallHit(
        source_id=f"topic_{topic_a.topic_id}",
        kind="topic",
        title=topic_a.title,
        content=topic_a.render_current_body(include_header=True),
        content_preview=topic_a.render_current_body(include_header=True)[:500],
        rrf_score=0.050,
        created_at=_utc(72),
    )
    hit_qa_100 = rp_mod.RecallHit(
        source_id="qa_100",
        kind="qa",
        title="数据库连接池现在采用什么？",
        content="正式废弃 DirectConn-V0，改为 PgBouncer 连接池。",
        content_preview="正式废弃 DirectConn-V0，改为 PgBouncer 连接池。",
        rrf_score=0.048,
        created_at=_utc(72),
    )
    hit_qa_200 = rp_mod.RecallHit(
        source_id="qa_200",
        kind="qa",
        title="前端界面默认主题配色选什么？",
        content="UI 启用 DarkMode 深色主题。",
        content_preview="UI 启用 DarkMode 深色主题。",
        rrf_score=0.040,
        created_at=_utc(1),
    )
    hit_unrelated_yin = rp_mod.RecallHit(
        source_id="yin:v1",
        kind="yin",
        title="长期沟通风格偏好",
        content="用户喜欢直白简练的技术结论，避免冗余表格和空话。",
        content_preview="用户喜欢直白简练的技术结论，避免冗余表格和空话。",
        rrf_score=0.049,
        created_at=_utc(120),
    )
    hit_related_stale_note = rp_mod.RecallHit(
        source_id="note:v_db_old",
        kind="note",
        title="数据库连接池旧观察笔记",
        content="早期观察：PostgreSQL 暂未部署 PgBouncer 连接池，沿用 DirectConn-V0。",
        content_preview="早期观察：PostgreSQL 暂未部署 PgBouncer 连接池，沿用 DirectConn-V0。",
        rrf_score=0.047,
        created_at=_utc(90),
        source_qa_range="[90,95)",
    )
    hit_unlinked_note = rp_mod.RecallHit(
        source_id="note:v_unlinked",
        kind="note",
        title="数据库监控观察笔记",
        content="PostgreSQL PgBouncer 指标采集正常。",
        content_preview="PostgreSQL PgBouncer 指标采集正常。",
        rrf_score=0.046,
        created_at=_utc(90),
        source_qa_range=None,
    )

    scored = [
        hit_topic_a,
        hit_qa_100,
        hit_qa_200,
        hit_unrelated_yin,
        hit_related_stale_note,
        hit_unlinked_note,
    ]
    guard = apply_topic_v2_ranking_guard(scored, query="PostgreSQL PgBouncer 连接池现在配置如何？")

    assert guard["demoted_topics"] == 0, "Topic A must NOT be demoted by unrelated QA 200"
    assert hit_topic_a.rrf_score == 0.050
    assert "yin:v1" not in guard["demoted_sids"], "Unrelated long-term yin must NOT be demoted"
    assert hit_unrelated_yin.rrf_score == 0.049
    # Multi-topic observation notes must NOT be whole-demoted merely from coarse source_qa_range
    assert "note:v_db_old" not in guard["demoted_sids"]
    assert "note:v_unlinked" not in guard["demoted_sids"]


# ---------------------------------------------------------------------------
# P1-4: _on_live_flush must be non-blocking & async worker shuts down cleanly
# ---------------------------------------------------------------------------

def test_p1_on_live_flush_non_blocking_async_and_shutdown(monkeypatch):
    import v3core
    from v3core.config_model import from_legacy_dict

    core = v3core.V3Core.__new__(v3core.V3Core)
    core._config = from_legacy_dict({})
    caller_tid = threading.get_ident()
    worker_tids: list[int] = []
    started = threading.Event()
    release = threading.Event()

    def slow_consolidate(**kwargs):
        worker_tids.append(threading.get_ident())
        started.set()
        release.wait(timeout=2.0)
        return {"upserted_topics": 1}

    monkeypatch.setattr(core, "consolidate_topics_v2", slow_consolidate)

    t0 = time.monotonic()
    core._on_live_flush([("sess1", "m1", "msg", "user")])
    elapsed = time.monotonic() - t0
    assert elapsed < 0.1, f"_on_live_flush blocked caller thread for {elapsed:.3f}s"

    assert started.wait(timeout=2.0)
    assert worker_tids and worker_tids[0] != caller_tid
    release.set()
    assert core.wait_topic_v2_idle(timeout=2.0)
    core._stop_topic_v2_worker(timeout=1.0)


# ---------------------------------------------------------------------------
# P1-5: LLM failure must NOT advance watermark; explicit skip DOES advance
# ---------------------------------------------------------------------------

def test_p1_llm_failure_does_not_skip_qa_permanently():
    calls = {"11": 0}

    def flaky_llm(messages):
        payload = json.loads(messages[-1]["content"])
        qid = payload["qa_id"]
        if qid == 10:
            return json.dumps(
                {
                    "action": "create",
                    "target_topic_id": "",
                    "topic_title": "Cache",
                    "update_type": "add",
                    "claim_text": "Initial Cache-V1",
                    "keywords": ["Cache-V1"],
                }
            )
        if qid == 11:
            calls["11"] += 1
            if calls["11"] == 1:
                return "{invalid json from transient outage"
            return json.dumps(
                {
                    "action": "attach",
                    "target_topic_id": payload["candidate_topics"][0]["topic_id"],
                    "topic_title": "Cache",
                    "update_type": "evolve",
                    "claim_text": "Migrated to Cache-V2",
                    "replaces_text": "Cache-V1",
                    "keywords": ["Cache-V2"],
                }
            )
        return json.dumps({"action": "skip", "update_type": "skip"})

    consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=flaky_llm)
    qas = [
        {"id": 10, "timestamp": _utc(5), "question": "Cache?", "answer": "Use Cache-V1."},
        {"id": 11, "timestamp": _utc(2), "question": "Cache update?", "answer": "Switch Cache-V1 to Cache-V2."},
        {"id": 12, "timestamp": _utc(1), "question": "Bye?", "answer": "Thanks!"},
    ]

    dossiers1, rep1 = consolidator.consolidate_qa_stream(qas)
    assert rep1.max_qa_id == 10
    assert rep1.failed_qa_ids == (11,)

    # Retry from watermark=10: must recover QA 11 and then explicitly advance through skip QA 12.
    pending = [q for q in qas if q["id"] > rep1.max_qa_id]
    dossiers2, rep2 = consolidator.consolidate_qa_stream(pending, existing_dossiers=dossiers1)
    assert rep2.failed_qa_ids == ()
    assert rep2.max_qa_id == 12
    assert len(dossiers2) == 1
    assert "Cache-V2" in dossiers2[0].render_current_body(include_header=False)
    assert "Cache-V1" not in dossiers2[0].render_current_body(include_header=False)


# ---------------------------------------------------------------------------
# P2-1, P2-2, P2-3, P2-4, P2-5, P2-6 hardening checks
# ---------------------------------------------------------------------------

def test_p2_legacy_body_preserved_and_selective_supersession():
    consolidator = TopicConsolidatorV2(embed_fn=_embed)
    dossiers = consolidator.seed_from_legacy_topics(
        [
            {
                "topic_id": "t_multi",
                "title": "平台基础设施",
                "summary": "平台核心配置总览",
                "body": (
                    "- 当前结论：数据库连接池存在 PgBouncer 锁等待问题\n"
                    "- 当前结论：鉴权采用 Static-Token-V1\n"
                    "- 当前结论：部署架构采用 K8s Helm Chart\n"
                ),
                "keywords": ["PgBouncer", "Static-Token-V1", "Helm"],
            }
        ]
    )
    assert len(dossiers) == 1
    assert len(dossiers[0].current_claims) >= 3

    updated, _ = consolidator.consolidate_qa_stream(
        [
            {
                "id": 50,
                "timestamp": _utc(1),
                "question": "鉴权怎么改了？",
                "answer": "正式废弃 Static-Token-V1，改为 OAuth2-PKCE-V2 作为唯一当前方案。",
            }
        ],
        existing_dossiers=dossiers,
    )
    body = updated[0].render_current_body(include_header=False)
    assert "OAuth2-PKCE-V2" in body
    assert "PgBouncer" in body
    assert "Helm" in body
    assert "Static-Token-V1" not in body


def test_p2_null_session_id_embed_model_updated_at_and_replay_idempotency(tmp_path):
    store_qas = [
        {"id": 1, "session_id": None, "timestamp": _utc(4), "question": "调度?", "answer": "用 Cron-Worker-V1"},
        {"id": 2, "session_id": "s.trajectory.1", "timestamp": _utc(3), "question": "skip?", "answer": "skip"},
    ]
    executed_sqls: list[tuple[str, Any]] = []

    class _FakeCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            executed_sqls.append((" ".join(str(sql).split()), params))
            q = " ".join(str(sql).split()).lower()
            if (probe := topic_writer_probe(q, params, LEGACY_SCHEMA)) is not None:
                self._rows = [probe]
                return
            if q.startswith("select topic_id, title"):
                self._rows = []
            elif "from qa_pairs" in q:
                wm = int(params[0])
                self._rows = [
                    (r["id"], r["timestamp"], r["question"], r["answer"])
                    for r in store_qas
                    if r["id"] > wm and (r["session_id"] or "") != "s.trajectory.1"
                ]
            else:
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _FakeConn:
        autocommit = True

        def cursor(self):
            return _FakeCur()

    class _FakePg:
        def _connect(self):
            return _FakeConn()

        @contextlib.contextmanager
        def lease(self, timeout=10.0):
            yield _FakeConn()

    pg = _FakePg()
    res = consolidate_pg_incremental(
        pg,
        embed_fn=_embed,
        llm_fn=None,
        state_dir=tmp_path,
        dry_run=False,
        embed_model="fp-v1",
        backfill_history=True,
    )
    assert res["new_last_qa_id"] == 1
    assert res["upserted_topics"] == 1
    assert any("coalesce(session_id, '')" in s.lower() for s, _ in executed_sqls)
    assert any("embed_model" in s.lower() and "updated_at = now()" in s.lower() for s, _ in executed_sqls)

    # Simulate crash recovery where state_dir/topic_v2_state.json stayed at 0 while dossiers saved qa_id=1.
    (tmp_path / "topic_v2_state.json").write_text(json.dumps({"last_qa_id": 0}), encoding="utf-8")
    res_replay = consolidate_pg_incremental(
        pg,
        embed_fn=_embed,
        llm_fn=None,
        state_dir=tmp_path,
        dry_run=False,
        embed_model="fp-v1",
        backfill_history=True,
    )
    assert res_replay["new_last_qa_id"] == 1
    assert res_replay["upserted_topics"] == 0, "Replay must be idempotent when dossier already has qa_id=1"

    # Changing embed_model fingerprint must trigger dossier re-embedding + upsert.
    res_reembed = consolidate_pg_incremental(
        pg,
        embed_fn=_embed,
        llm_fn=None,
        state_dir=tmp_path,
        dry_run=False,
        embed_model="fp-v2",
    )
    assert res_reembed["upserted_topics"] == 1


def test_p2_chain_recall_strips_header_and_filters_superseded_entries(monkeypatch):
    header = (
        '<!-- topic_v2:{"v":2,"last_qa":20,"last_at":"2026-11-28T01:00:00Z",'
        '"active_qas":[20],"superseded_qas":[10]} -->'
    )

    class _FakeCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if "from topics" in q and "select embedding" in q:
                self._rows = [(json.dumps(_embed("调度")),)]
            elif "from topics" in q:
                self._rows = [
                    ("tv2_sched", "调度器", f"{header}\n- 当前结论：Event-Scheduler-V2", 0.92, f"{header}\n- 当前结论：Event-Scheduler-V2"),
                ]
            elif "from topic_entries" in q:
                self._rows = [
                    ("tv2_sched", "早期方案?", "使用 Cron-Worker-V1", 0.88, 10),
                    ("tv2_sched", "当前方案?", "改为 Event-Scheduler-V2", 0.91, 20),
                ]
            else:
                self._rows = []

        def fetchall(self):
            return list(self._rows)

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _FakeConn:
        def cursor(self):
            return _FakeCur()

        def close(self):
            pass

    class _FakePg:
        def _connect(self):
            return _FakeConn()

        @contextlib.contextmanager
        def lease(self, timeout=10.0):
            yield _FakeConn()

    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda pg, deadline=None: True)
    out = rp_mod.chain_recall(
        "现在定时任务用什么？",
        pg=_FakePg(),
        q_emb=_embed("定时任务"),
        config={"prefetch": {"topic_v2_mode": True}},
    )
    assert out["type"] == "chain"
    assert "<!-- topic_v2:" not in out["anchor"]["content_preview"]
    assert all("<!-- topic_v2:" not in c["content_preview"] for c in out["cards"])
    traces = out["traces"]["tv2_sched"]
    assert [t["source_qa_id"] for t in traces] == [20]


def test_p2_deterministic_skips_trivial_chitchat_noise_and_keeps_header_compact():
    consolidator = TopicConsolidatorV2(embed_fn=_embed)
    dossiers, report = consolidator.consolidate_qa_stream(
        [
            {"id": 1, "timestamp": _utc(3), "question": "你好", "answer": "你好"},
            {"id": 2, "timestamp": _utc(2), "question": "收到吗？", "answer": "好的，明白了！"},
            {
                "id": 3,
                "timestamp": _utc(1),
                "question": "数据库连接池采用什么？",
                "answer": "生产环境确认使用 PgBouncer 连接池管理 PostgreSQL 连接。",
            },
        ]
    )
    assert len(dossiers) == 1
    assert report.created_topics == 1
    assert report.skipped_qas == 2
    hdr = encode_topic_v2_header(dossiers[0])
    assert len(hdr) < 260
    assert parse_topic_v2_header(hdr)["v"] == 2
    assert "<!-- topic_v2:" not in strip_topic_v2_header(f"{hdr}\nhello")


# ---------------------------------------------------------------------------
# Round-2 Review Fixes: P1-1, P1-2, P1-3 and P2-1..P2-4 regressions
# ---------------------------------------------------------------------------

def test_p1_1_llm_missing_action_or_invalid_update_type_fails_for_retry():
    calls = {"11": 0, "12": 0}

    def bad_then_good_llm(messages):
        payload = json.loads(messages[-1]["content"])
        qid = payload["qa_id"]
        if qid == 10:
            return json.dumps(
                {
                    "action": "create",
                    "topic_title": "数据库连接池",
                    "update_type": "add",
                    "claim_text": "使用 PgBouncer",
                    "keywords": ["PgBouncer"],
                }
            )
        if qid == 11:
            calls["11"] += 1
            if calls["11"] == 1:
                # Valid JSON but missing explicit "action" -> must NOT silently skip!
                return json.dumps({"topic_title": "数据库连接池", "claim_text": "采用 PgBouncer"})
            return json.dumps(
                {
                    "action": "attach",
                    "target_topic_id": payload["candidate_topics"][0]["topic_id"],
                    "topic_title": "数据库连接池",
                    "update_type": "evolve",
                    "claim_text": "改用 PgBouncer-V2",
                    "replaces_text": "PgBouncer",
                }
            )
        calls["12"] += 1
        if calls["12"] == 1:
            # Invalid update_type on create/attach -> must NOT silently downgrade to "add"!
            return json.dumps(
                {
                    "action": "create",
                    "topic_title": "日志",
                    "update_type": "bogus_mode",
                    "claim_text": "Loki",
                }
            )
        return json.dumps({"action": "skip", "update_type": "skip"})

    consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=bad_then_good_llm)
    qas = [
        {"id": 10, "timestamp": _utc(5), "question": "连接池?", "answer": "PgBouncer"},
        {"id": 11, "timestamp": _utc(3), "question": "升级?", "answer": "PgBouncer-V2"},
        {"id": 12, "timestamp": _utc(1), "question": "日志?", "answer": "Loki"},
    ]
    dossiers1, rep1 = consolidator.consolidate_qa_stream(qas)
    assert rep1.max_qa_id == 10
    assert rep1.failed_qa_ids == (11,)

    # Retry QA 11 succeeds, then QA 12 fails on invalid update_type (watermark stops at 11).
    dossiers2, rep2 = consolidator.consolidate_qa_stream(
        [q for q in qas if q["id"] > rep1.max_qa_id], existing_dossiers=dossiers1
    )
    assert rep2.max_qa_id == 11
    assert rep2.failed_qa_ids == (12,)

    # Retry QA 12 returns explicit skip -> watermark advances cleanly to 12.
    dossiers3, rep3 = consolidator.consolidate_qa_stream(
        [q for q in qas if q["id"] > rep2.max_qa_id], existing_dossiers=dossiers2
    )
    assert rep3.failed_qa_ids == ()
    assert rep3.max_qa_id == 12
    assert "PgBouncer-V2" in dossiers3[0].render_current_body(include_header=False)


def test_p1_2_same_platform_distinct_subtopics_not_demoted():
    consolidator = TopicConsolidatorV2(embed_fn=_embed)
    dossiers, _ = consolidator.consolidate_qa_stream(
        [
            {
                "id": 100,
                "timestamp": _utc(48),
                "question": "PostgreSQL 连接池怎么配置？",
                "answer": "PostgreSQL 连接池采用 PgBouncer 复用连接。",
            },
            {
                "id": 105,
                "timestamp": _utc(36),
                "question": "Docker 容器如何编排部署？",
                "answer": "Docker 生产部署使用 Compose 进行多服务编排。",
            },
            {
                "id": 108,
                "timestamp": _utc(24),
                "question": "Hermes 消息路由规则是什么？",
                "answer": "Hermes 消息路由按频道分发会话流量。",
            },
        ]
    )
    t_pg_pool = next(d for d in dossiers if d.last_evidence_qa_id == 100)
    t_docker = next(d for d in dossiers if d.last_evidence_qa_id == 105)
    t_hermes = next(d for d in dossiers if d.last_evidence_qa_id == 108)

    scored = [
        rp_mod.RecallHit(
            source_id=f"topic_{t_pg_pool.topic_id}",
            kind="topic",
            title=t_pg_pool.title,
            content=t_pg_pool.render_current_body(include_header=True),
            content_preview=t_pg_pool.render_current_body(include_header=True)[:500],
            rrf_score=0.050,
            created_at=_utc(48),
        ),
        rp_mod.RecallHit(
            source_id="qa_200",
            kind="qa",
            title="PostgreSQL 数据库备份用什么？",
            content="PostgreSQL 全量增量备份与归档使用 WAL-G。",
            content_preview="PostgreSQL 全量增量备份与归档使用 WAL-G。",
            rrf_score=0.048,
            created_at=_utc(2),
        ),
        rp_mod.RecallHit(
            source_id=f"topic_{t_docker.topic_id}",
            kind="topic",
            title=t_docker.title,
            content=t_docker.render_current_body(include_header=True),
            content_preview=t_docker.render_current_body(include_header=True)[:500],
            rrf_score=0.049,
            created_at=_utc(36),
        ),
        rp_mod.RecallHit(
            source_id="qa_201",
            kind="qa",
            title="Docker 网络隔离模式怎么选？",
            content="Docker 宿主机直连网络改用 macvlan 网卡驱动。",
            content_preview="Docker 宿主机直连网络改用 macvlan 网卡驱动。",
            rrf_score=0.047,
            created_at=_utc(2),
        ),
        rp_mod.RecallHit(
            source_id=f"topic_{t_hermes.topic_id}",
            kind="topic",
            title=t_hermes.title,
            content=t_hermes.render_current_body(include_header=True),
            content_preview=t_hermes.render_current_body(include_header=True)[:500],
            rrf_score=0.046,
            created_at=_utc(24),
        ),
        rp_mod.RecallHit(
            source_id="qa_202",
            kind="qa",
            title="Hermes 记忆插件开关在哪里配？",
            content="Hermes 记忆存储插件通过 explicit_opt_in 启停。",
            content_preview="Hermes 记忆存储插件通过 explicit_opt_in 启停。",
            rrf_score=0.045,
            created_at=_utc(1),
        ),
    ]
    guard = apply_topic_v2_ranking_guard(scored, query="PostgreSQL Docker Hermes 当前配置")
    assert guard["demoted_topics"] == 0, f"Shared platform name must not cross-demote distinct subtopics: {guard}"

    # Verify recall NEVER guesses topic membership from unconsolidated QAs via keywords:
    # both Topic V2 and the unconsolidated newer QA stay un-demoted until LLM establishes supersession.
    scored_unconsolidated = [
        scored[0],
        rp_mod.RecallHit(
            source_id="qa_250",
            kind="qa",
            title="PostgreSQL 连接池改用什么？",
            content="PostgreSQL 连接池改为内置连接池架构。",
            content_preview="PostgreSQL 连接池改为内置连接池架构。",
            rrf_score=0.040,
            created_at=_utc(1),
        ),
    ]
    guard_unconsolidated = apply_topic_v2_ranking_guard(
        scored_unconsolidated, query="PostgreSQL 连接池现在用什么？"
    )
    assert guard_unconsolidated["demoted_topics"] == 0
    assert "qa_250" not in guard_unconsolidated["demoted_sids"]


def test_p1_3_first_time_legacy_migration_reembeds_before_stamping_fingerprint(tmp_path):
    legacy_old_vec = [1.0] + [0.0] * 127
    pg_rows: dict[str, tuple[str, list[float] | None]] = {}
    embed_calls: list[str] = []

    def tracking_embed(text: str) -> list[float]:
        embed_calls.append(text)
        return _embed(text)

    class _FakeCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if (probe := topic_writer_probe(q, params, LEGACY_SCHEMA)) is not None:
                self._rows = [probe]
                return
            if q.startswith("select topic_id, title"):
                self._rows = [
                    (
                        "legacy_t1",
                        "调度系统",
                        "使用 Cron-Worker-V1",
                        "使用 Cron-Worker-V1 进行周期调度。",
                        ["Cron-Worker-V1"],
                        "active",
                        legacy_old_vec,
                        "",
                    )
                ]
            elif "from qa_pairs" in q:
                self._rows = []
            elif q.startswith("insert into topics"):
                tid, _t, _s, _b, _k, _st, fp, emb_str = params
                pg_rows[tid] = (fp, json.loads(emb_str))

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _FakeConn:
        autocommit = True

        def cursor(self):
            return _FakeCur()

    class _FakePg:
        def _connect(self):
            return _FakeConn()

        @contextlib.contextmanager
        def lease(self, timeout=10.0):
            yield _FakeConn()

    res = consolidate_pg_incremental(
        _FakePg(),
        embed_fn=tracking_embed,
        llm_fn=None,
        state_dir=tmp_path,
        dry_run=False,
        embed_model="new-model-fp-v2",
        backfill_history=True,
    )
    assert res["upserted_topics"] == 1
    assert len(embed_calls) >= 1, "Legacy migration must recompute vector when embed_model differs"
    assert pg_rows["legacy_t1"][0] == "new-model-fp-v2"
    assert pg_rows["legacy_t1"][1] != legacy_old_vec

    # Failure guard: if embed_fn fails (returns []) during migration, fingerprint must stay unset.
    sub_dir = tmp_path / "fail_embed"
    pg_rows.clear()
    res_fail = consolidate_pg_incremental(
        _FakePg(),
        embed_fn=lambda _txt: [],
        llm_fn=None,
        state_dir=sub_dir,
        dry_run=False,
        embed_model="new-model-fp-v2",
        backfill_history=True,
    )
    assert res_fail["upserted_topics"] == 0
    assert pg_rows == {}
    assert not (sub_dir / "topic_v2_dossiers.json").exists()


def test_p2_1_newer_note_not_demoted_by_older_topic_v2():
    consolidator = TopicConsolidatorV2(embed_fn=_embed)
    dossiers, _ = consolidator.consolidate_qa_stream(
        [
            {
                "id": 40,
                "timestamp": "2026-11-10T08:00:00Z",
                "question": "日志采集最初用什么？",
                "answer": "早期使用 Syslog-V0 采集日志。",
            },
            {
                "id": 50,
                "timestamp": "2026-11-20T08:00:00Z",
                "question": "日志采集方案？",
                "answer": "正式废弃 Syslog-V0，改为 Fluentd-Agent 采集容器日志。",
            },
        ]
    )
    topic = dossiers[0]
    assert 40 in topic.superseded_qa_ids()
    scored = [
        rp_mod.RecallHit(
            source_id=f"topic_{topic.topic_id}",
            kind="topic",
            title=topic.title,
            content=topic.render_current_body(include_header=True),
            content_preview=topic.render_current_body(include_header=True)[:500],
            rrf_score=0.050,
            created_at="2026-11-20T08:00:00Z",
        ),
        rp_mod.RecallHit(
            source_id="note:v_newer",
            kind="note",
            title="最新日志采集观察",
            content="观察结论：Fluentd-Agent 已在边缘集群灰度替换为 Vector。",
            content_preview="观察结论：Fluentd-Agent 已在边缘集群灰度替换为 Vector。",
            rrf_score=0.049,
            created_at="2026-11-27T09:00:00Z",
            source_qa_range="[40,60)",
        ),
        rp_mod.RecallHit(
            source_id="note:v_older",
            kind="note",
            title="旧日志采集观察",
            content="早期观察：Syslog-V0 正在测试中。",
            content_preview="早期观察：Syslog-V0 正在测试中。",
            rrf_score=0.048,
            created_at="2026-11-15T09:00:00Z",
            source_qa_range="[40,45)",
        ),
    ]
    guard = apply_topic_v2_ranking_guard(scored, query="日志采集方案现在怎样？")
    assert "note:v_newer" not in guard["demoted_sids"]
    assert scored[1].rrf_score == 0.049
    # Coarse source_qa_range must not whole-demote multi-topic observation notes either
    assert "note:v_older" not in guard["demoted_sids"]


def test_p2_2_chain_recall_backfills_after_filtering_superseded_entries(monkeypatch):
    header = (
        '<!-- topic_v2:{"v":2,"last_qa":20,"last_at":"2026-11-28T01:00:00Z",'
        '"active_qas":[20],"superseded_qas":[10,11]} -->'
    )
    seen_entry_queries: list[tuple[str, Any]] = []

    class _FakeCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if "from topics" in q and "select embedding" in q:
                self._rows = [(json.dumps(_embed("调度")),)]
            elif "from topics" in q:
                self._rows = [
                    ("tv2_sched", "调度器", f"{header}\n- 当前结论：Event-Scheduler-V2", 0.92, f"{header}\n- 当前结论：Event-Scheduler-V2"),
                ]
            elif "from topic_entries" in q:
                seen_entry_queries.append((q, params))
                all_rows = [
                    ("tv2_sched", "旧方案1", "Cron-Worker-V1", 0.95, 10),
                    ("tv2_sched", "旧方案2", "Cron-Worker-V1.5", 0.93, 11),
                    ("tv2_sched", "当前方案", "Event-Scheduler-V2", 0.89, 20),
                ]
                if "source_qa_id = any" in q:
                    excl = set(params[2] or [])
                    lim = int(params[-1])
                    self._rows = [r for r in all_rows if r[4] not in excl][:lim]
                else:
                    lim = int(params[-1])
                    self._rows = all_rows[:lim]

        def fetchall(self):
            return list(self._rows)

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _FakeConn:
        def cursor(self):
            return _FakeCur()

        def close(self):
            pass

    class _FakePg:
        def _connect(self):
            return _FakeConn()

    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda pg, deadline=None: True)
    out = rp_mod.chain_recall(
        "现在定时任务用什么？",
        pg=_FakePg(),
        q_emb=_embed("定时任务"),
        traces_per_card=2,
        config={"prefetch": {"topic_v2_mode": True}},
    )
    assert seen_entry_queries and "source_qa_id = any" in seen_entry_queries[0][0]
    traces = out["traces"]["tv2_sched"]
    assert [t["source_qa_id"] for t in traces] == [20]


def test_p2_3_async_worker_drains_backlog_retries_and_shutdown_flushes(monkeypatch):
    import v3core
    from v3core.config_model import from_legacy_dict

    core = v3core.V3Core.__new__(v3core.V3Core)
    core._config = from_legacy_dict({})
    core._topic_v2_retry_base_s = 0.01

    state = {"remaining": 45, "failed_once": False, "calls": 0}

    def fake_consolidate(*, dry_run=False, batch_limit=20, **kw):
        state["calls"] += 1
        if state["calls"] == 1 and not state["failed_once"]:
            state["failed_once"] = True
            return {"processed_qas": 1, "failed_qa_ids": [99]}
        take = min(batch_limit, state["remaining"])
        state["remaining"] -= take
        return {"processed_qas": take, "failed_qa_ids": []}

    monkeypatch.setattr(core, "consolidate_topics_v2", fake_consolidate)

    core._on_live_flush([("sess", "m1", "msg", "user")])
    assert core.wait_topic_v2_idle(timeout=3.0)
    assert state["remaining"] == 0, "Worker must keep draining full batches & retry transient failures"

    # Simulate LiveBuffer final flush during shutdown path before _stop_topic_v2_worker runs.
    state["remaining"] = 5
    core._core_closed = True
    core._on_live_flush([("sess", "m2", "msg", "user")])
    assert core.wait_topic_v2_idle(timeout=2.0)
    assert state["remaining"] == 0
    core._stop_topic_v2_worker(timeout=1.0)


def test_p2_4_deterministic_preserves_short_user_directives():
    consolidator = TopicConsolidatorV2(embed_fn=_embed)
    dossiers, report = consolidator.consolidate_qa_stream(
        [
            {"id": 1, "timestamp": _utc(4), "question": "偏好", "answer": "不要用表格。"},
            {"id": 2, "timestamp": _utc(3), "question": "语言", "answer": "以后用中文回答。"},
            {"id": 3, "timestamp": _utc(2), "question": "权限", "answer": "不要自动发邮件。"},
            {"id": 4, "timestamp": _utc(1), "question": "收到？", "answer": "好的！"},
        ]
    )
    assert report.created_topics == 3
    assert report.skipped_qas == 1
    combined = "\n".join(d.render_current_body(include_header=False) for d in dossiers)
    assert "不要用表格" in combined
    assert "以后用中文回答" in combined
    assert "不要自动发邮件" in combined


# ---------------------------------------------------------------------------
# Round-3 Review Fixes: P1-1, P1-2, P2-1, P2-3 end-to-end regressions
# ---------------------------------------------------------------------------

def test_r3_p1_1_plain_english_and_cjk_subtopics_do_not_cross_demote():
    consolidator = TopicConsolidatorV2(embed_fn=_embed)
    dossiers, _ = consolidator.consolidate_qa_stream(
        [
            {
                "id": 300,
                "timestamp": _utc(48),
                "question": "PostgreSQL database connection pool config?",
                "answer": "PostgreSQL database connection pool uses connection pooling limits.",
            },
            {
                "id": 310,
                "timestamp": _utc(36),
                "question": "Python 用户认证采用什么方案？",
                "answer": "Python 用户认证采用独立令牌验证机制。",
            },
            {
                "id": 320,
                "timestamp": _utc(30),
                "question": "人工智能 OPC 社区建设的目标是什么？",
                "answer": "人工智能 OPC 社区建设聚焦开源生态与开发者协作。",
            },
        ]
    )
    t_pg = next(d for d in dossiers if d.last_evidence_qa_id == 300)
    t_py = next(d for d in dossiers if d.last_evidence_qa_id == 310)
    t_ai = next(d for d in dossiers if d.last_evidence_qa_id == 320)

    scored_cross = [
        rp_mod.RecallHit(
            source_id=f"topic_{t_pg.topic_id}",
            kind="topic",
            title=t_pg.title,
            content=t_pg.render_current_body(include_header=True),
            content_preview=t_pg.render_current_body(include_header=True)[:500],
            rrf_score=0.050,
            created_at=_utc(48),
        ),
        rp_mod.RecallHit(
            source_id="qa_400",
            kind="qa",
            title="PostgreSQL database backup plan?",
            content="PostgreSQL database backup runs nightly snapshot archiving.",
            content_preview="PostgreSQL database backup runs nightly snapshot archiving.",
            rrf_score=0.048,
            created_at=_utc(2),
        ),
        rp_mod.RecallHit(
            source_id=f"topic_{t_py.topic_id}",
            kind="topic",
            title=t_py.title,
            content=t_py.render_current_body(include_header=True),
            content_preview=t_py.render_current_body(include_header=True)[:500],
            rrf_score=0.049,
            created_at=_utc(36),
        ),
        rp_mod.RecallHit(
            source_id="qa_410",
            kind="qa",
            title="Python 用户权限怎么控制？",
            content="Python 用户权限按部门隔离管理。",
            content_preview="Python 用户权限按部门隔离管理。",
            rrf_score=0.047,
            created_at=_utc(1),
        ),
        rp_mod.RecallHit(
            source_id=f"topic_{t_ai.topic_id}",
            kind="topic",
            title=t_ai.title,
            content=t_ai.render_current_body(include_header=True),
            content_preview=t_ai.render_current_body(include_header=True)[:500],
            rrf_score=0.051,
            created_at=_utc(30),
        ),
        rp_mod.RecallHit(
            source_id="qa_420",
            kind="qa",
            title="人工智能模型部署架构怎么选？",
            content="人工智能模型部署采用多卡推理集群与动态批处理。",
            content_preview="人工智能模型部署采用多卡推理集群与动态批处理。",
            rrf_score=0.046,
            created_at=_utc(1),
        ),
    ]
    guard_cross = apply_topic_v2_ranking_guard(scored_cross, query="PostgreSQL Python 人工智能 当前配置")
    assert guard_cross["demoted_topics"] == 0, f"Unrelated topics must NEVER cross-demote: {guard_cross}"

    # Verify LLM-driven evolution (Python 认证 Session -> JWT) uses explicit claim_id + superseded_qas
    # rather than read-side lexical overlap guessing.
    llm_calls: list[dict] = []

    def _auth_llm(messages):
        payload = json.loads(messages[-1]["content"])
        llm_calls.append(payload)
        if payload["qa_id"] == 501:
            return json.dumps(
                {
                    "action": "create",
                    "target_topic_id": "",
                    "topic_title": "Python 认证方案",
                    "update_type": "add",
                    "claim_text": "Python 认证使用 Session",
                    "replaces_text": "",
                    "reason": "",
                    "keywords": ["Python", "认证", "Session"],
                },
                ensure_ascii=False,
            )
        cand = payload["candidate_topics"][0]
        old_cid = cand["active_claims"][0]["claim_id"]
        return json.dumps(
            {
                "action": "attach",
                "target_topic_id": cand["topic_id"],
                "topic_title": "Python 认证方案",
                "update_type": "evolve",
                "claim_text": "Python 认证改用 JWT",
                "replaces_claim_ids": [old_cid],
                "replaces_text": "Session",
                "reason": "无状态扩展需求",
                "keywords": ["Python", "认证", "JWT"],
            },
            ensure_ascii=False,
        )

    llm_consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=_auth_llm)
    auth_dossiers, auth_rep = llm_consolidator.consolidate_qa_stream(
        [
            {
                "id": 501,
                "timestamp": _utc(48),
                "question": "Python 认证用什么？",
                "answer": "Python 认证使用 Session。",
            },
            {
                "id": 502,
                "timestamp": _utc(1),
                "question": "Python 认证方案有调整吗？",
                "answer": "我们决定改成 JWT 认证。",
            },
        ]
    )
    assert len(auth_dossiers) == 1
    assert auth_rep.superseded_claims == 1
    auth_topic = auth_dossiers[0]
    assert auth_topic.active_qa_ids() == [502]
    assert auth_topic.superseded_qa_ids() == [501]
    assert any("JWT" in c.text for c in auth_topic.current_claims)
    assert any("Session" in s.text for s in auth_topic.superseded_claims)

    scored_auth = [
        rp_mod.RecallHit(
            source_id=f"topic_{auth_topic.topic_id}",
            kind="topic",
            title=auth_topic.title,
            content=auth_topic.render_current_body(include_header=True),
            content_preview=auth_topic.render_current_body(include_header=True)[:500],
            rrf_score=0.050,
            created_at=_utc(1),
        ),
        rp_mod.RecallHit(
            source_id="qa_501",
            kind="qa",
            title="Python 认证用什么？",
            content="Python 认证使用 Session。",
            content_preview="Python 认证使用 Session。",
            rrf_score=0.055,
            created_at=_utc(48),
        ),
        rp_mod.RecallHit(
            source_id="qa_502",
            kind="qa",
            title="Python 认证方案有调整吗？",
            content="我们决定改成 JWT 认证。",
            content_preview="我们决定改成 JWT 认证。",
            rrf_score=0.052,
            created_at=_utc(1),
        ),
    ]
    guard_auth = apply_topic_v2_ranking_guard(scored_auth, query="Python 认证现在用什么？")
    assert guard_auth["demoted_sids"] == ["qa_501"]
    assert scored_auth[1].rrf_score < scored_auth[0].rrf_score
    assert scored_auth[1].rrf_score < scored_auth[2].rrf_score


def test_r3_p1_2_real_recall_note_and_yin_propagate_created_at_and_protect_newer(monkeypatch):
    from v3core import topic_recall as tr_mod
    from v3core import yin_pool as yp_mod

    ts_old_note = datetime(2026, 11, 15, 9, 0, tzinfo=timezone.utc)
    ts_topic = "2026-11-20T08:00:00Z"
    ts_newer = datetime(2026, 11, 27, 9, 0, tzinfo=timezone.utc)

    # 1. Verify _merge_observation_note_hits propagates created_at AND source_qa_range onto RecallHit
    merged_hits = rp_mod._merge_observation_note_hits(
        [
            (101, "v_new", "日志采集边缘集群已灰度切换到 Vector", 0.92, ts_newer, "[40,60)"),
            (100, "v_old", "日志采集早期仍在评估方案", 0.85, ts_old_note, "[40,45)"),
        ],
        [],
        limit=5,
    )
    by_sid = {h.source_id: h for h in merged_hits}
    assert by_sid["note:v_new"].created_at == ts_newer.isoformat()
    assert by_sid["note:v_new"].source_qa_range == "[40,60)"
    assert by_sid["note:v_old"].created_at == ts_old_note.isoformat()
    assert by_sid["note:v_old"].source_qa_range == "[40,45)"

    # 2. Verify yin_pool.search_yin propagates created_at
    class _YinCur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            pass

        def fetchall(self):
            return [("y_20261127", "偏好", "日志采集保持结构化输出", 0.94, ts_newer)]

    class _YinConn:
        def cursor(self):
            return _YinCur()

    monkeypatch.setattr(
        yp_mod,
        "query_with_exact_fallback",
        lambda cur, sql, params, **kw: ([("y_20261127", "偏好", "日志采集保持结构化输出", 0.94, ts_newer)], False),
    )
    yin_res = yp_mod.search_yin(_embed("日志采集"), keyword="", pg=_YinConn(), limit=3)
    assert yin_res[0]["created_at"] == ts_newer.isoformat()

    # 3. End-to-end recall_pool -> real apply_topic_v2_ranking_guard (NO hand-built RecallHits)
    # Also validates P2-1 fix: tz-aware TIMESTAMPTZ created_at applies real UTC half-life decay cleanly.
    topic_header = (
        '<!-- topic_v2:{"v":2,"last_qa":50,"last_at":"2026-11-20T08:00:00Z",'
        '"active_qas":[50],"superseded_qas":[40]} -->'
    )

    class _FakeTopicCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if "from observation_notes" in q:
                self._rows = [
                    (101, "v_new", "日志采集边缘集群已切换 Fluentd-Agent 灰度替代方案", 0.88, ts_newer, "[40,60)"),
                    (100, "v_old", "早期观察日志采集使用 Syslog-V0", 0.86, ts_old_note, "[40,45)"),
                ]
            elif "from yin_paragraphs" in q:
                self._rows = [("y_20261127", "logging", "Fluentd-Agent 日志采集近期实践记录", 0.89, ts_newer)]
            else:
                self._rows = []

        def fetchall(self):
            return list(self._rows)

    class _FakePoolConn:
        def cursor(self):
            return _FakeTopicCur()

        def close(self):
            pass

    class _FakePg:
        def _connect(self):
            return _FakePoolConn()

    class _FakeTopicRecall:
        def __init__(self, *a, **kw):
            pass

        def match(self, query, top_k=5, query_embedding=None, deadline=None):
            return [
                (
                    0.91,
                    {
                        "id": "tv2_log_50",
                        "title": "日志采集架构",
                        "body": f"{topic_header}\n- 当前结论：使用 Fluentd-Agent 采集容器日志。",
                        "summary": "使用 Fluentd-Agent",
                    },
                )
            ]

    monkeypatch.setattr(tr_mod, "TopicRecall", _FakeTopicRecall)
    monkeypatch.setattr(
        yp_mod,
        "search_yin",
        lambda qemb, keyword="", pg=None, limit=3: [
            {
                "yin_version": "y_20261127",
                "section": "logging",
                "content": "Fluentd-Agent 日志采集近期实践记录",
                "score": 0.89,
                "matched_by": "vector",
                "created_at": ts_newer.isoformat(),
            }
        ],
    )
    monkeypatch.setattr(rp_mod, "_fetch_observation_child_candidates", lambda cur, emb_str, lim: [])

    results, _rp_meta = rp_mod.recall_pool(
        "日志采集 Fluentd-Agent 现在情况？",
        pg=_FakePg(),
        q_emb=_embed("日志采集 Fluentd-Agent"),
        include_keyword=False,
        include_topic=True,
        include_yin=True,
        include_notes=True,
        limit=10,
        config={"prefetch": {"topic_v2_mode": True}},
    )
    by_res = {h.source_id: h for h in results}
    assert by_res["note:v_new"].created_at == ts_newer.isoformat()
    assert by_res["yin:y_20261127#logging"].created_at == ts_newer.isoformat()
    assert by_res["note:v_old"].created_at == ts_old_note.isoformat()
    assert "<!-- topic_v2:" not in by_res["topic_tv2_log_50"].content
    # Newer note & yin must stay un-demoted while older note IS demoted below topic & newer hits
    idx_ids = [h.source_id for h in results]
    assert idx_ids.index("note:v_new") < idx_ids.index("note:v_old")
    assert idx_ids.index("yin:y_20261127#logging") < idx_ids.index("note:v_old")
    assert idx_ids.index("topic_tv2_log_50") < idx_ids.index("note:v_old")

    # 4. Undated note/yin (created_at="") without superseded identifiers must fail safe and NOT be demoted
    undated_yin = rp_mod.RecallHit(
        source_id="yin:undated",
        kind="yin",
        title="日志",
        content="Fluentd-Agent 补充原则说明",
        content_preview="Fluentd-Agent 补充原则说明",
        rrf_score=0.055,
        created_at="",
    )
    topic_only = rp_mod.RecallHit(
        source_id="topic_tv2_log_50",
        kind="topic",
        title="日志采集架构",
        content=f"{topic_header}\n- 当前结论：Fluentd-Agent",
        content_preview=f"{topic_header}\n- 当前结论：Fluentd-Agent",
        rrf_score=0.050,
        created_at=ts_topic,
    )
    guard_undated = apply_topic_v2_ranking_guard([undated_yin, topic_only], query="日志采集 Fluentd-Agent")
    assert "yin:undated" not in guard_undated["demoted_sids"]


def test_r3_p2_1_real_v3core_shutdown_drains_final_live_buffer_flush(monkeypatch):
    import queue as _queue
    import v3core
    from v3core.config_model import from_legacy_dict

    core = v3core.V3Core.__new__(v3core.V3Core)
    core._config = from_legacy_dict({})
    core._core_lock = threading.Lock()
    core._core_closed = False
    core._core_fenced = False
    core._core_accepting = True
    core._core_generation = 0
    core._runtime = None
    core._topic_refresher_stop = threading.Event()
    core._topic_refresher_thread = None
    core._qa_flush_timer = None
    core._flush_worker = None
    core._flush_queue = _queue.Queue()
    core._qa_stop = threading.Event()
    core._e1_scheduler = None
    core._spill_all_pending_qa_to_durable = lambda: None
    core._flush_all_pending_qa = lambda timeout=0: None

    events_order: list[str] = []

    class _FakePg:
        def close(self):
            events_order.append("pg_close")

    class _FakeLiveBuffer:
        def shutdown(self, timeout=1.0):
            events_order.append("live_buffer_flush")
            # Real V3Core.shutdown has ALREADY set _core_closed=True & _core_fenced=True here!
            assert core._core_closed is True and core._core_fenced is True
            core._on_live_flush([("sess", "m_final", "final msg", "user")])

    core._pg = _FakePg()
    core._live_buffer = _FakeLiveBuffer()

    consolidate_calls: list[int] = []

    def fake_consolidate(**kw):
        events_order.append("consolidate")
        consolidate_calls.append(1)
        return {"processed_qas": 1, "failed_qa_ids": []}

    monkeypatch.setattr(core, "consolidate_topics_v2", fake_consolidate)

    core.shutdown(timeout=2.0)
    assert len(consolidate_calls) == 1, "Final LiveBuffer flush during real shutdown MUST execute consolidate_topics_v2"
    assert events_order.index("consolidate") < events_order.index("pg_close")

    # After shutdown finishes, _topic_v2_stop_requested prevents restarting worker on late flush.
    core._on_live_flush([("sess", "m_late", "late msg", "user")])
    assert len(consolidate_calls) == 1


def test_r3_p2_3_state_dir_file_lock_fails_closed_on_contention(tmp_path: Path):
    import pytest
    from v3core.topic_v2 import _state_dir_file_lock

    lock_path = tmp_path / ".topic_v2.lock"
    lock_path.write_bytes(b"0")
    holder = open(lock_path, "r+b")
    try:
        try:
            import fcntl  # type: ignore

            fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            import msvcrt  # type: ignore

            holder.seek(0)
            msvcrt.locking(holder.fileno(), msvcrt.LK_NBLCK, 1)

        with pytest.raises(TimeoutError, match="failed to acquire file lock"):
            with _state_dir_file_lock(tmp_path, timeout=0.08):
                pytest.fail("Must NOT enter locked body when OS file lock is held")
    finally:
        try:
            import fcntl  # type: ignore

            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
        except ImportError:
            try:
                import msvcrt  # type: ignore

                holder.seek(0)
                msvcrt.locking(holder.fileno(), msvcrt.LK_UNLCK, 1)
            except Exception:
                pass
        holder.close()


def test_r4_p2_1_tz_aware_note_applies_utc_half_life_decay(monkeypatch):
    """P2-1: TIMESTAMPTZ created_at on observation notes must not raise TypeError in time decay."""
    now_utc = datetime.now(timezone.utc)
    ts_fresh = now_utc - timedelta(days=1)
    ts_old = now_utc - timedelta(days=90)

    class _Cur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if "from observation_notes" in q:
                # Give the older note a slightly higher raw cosine so ONLY working half-life decay
                # can push the fresher tz-aware note above the 90-day-old tz-aware note.
                self._rows = [
                    (201, "v_old_tz", "部署观察笔记：早期策略", 0.90, ts_old, None),
                    (202, "v_fresh_tz", "部署观察笔记：最新策略", 0.88, ts_fresh, None),
                ]
            else:
                self._rows = []

        def fetchall(self):
            return list(self._rows)

    class _Conn:
        def cursor(self):
            return _Cur()

        def close(self):
            pass

    class _Pg:
        def _connect(self):
            return _Conn()

    monkeypatch.setattr(rp_mod, "_fetch_observation_child_candidates", lambda cur, emb_str, lim: [])
    results, _meta = rp_mod.recall_pool(
        "部署策略",
        pg=_Pg(),
        q_emb=_embed("部署策略"),
        include_keyword=False,
        include_topic=False,
        include_yin=False,
        include_notes=True,
        limit=5,
        config={"prefetch": {"topic_v2_mode": True, "half_life_days": 30}},
    )
    by_sid = {h.source_id: h for h in results}
    assert by_sid["note:v_fresh_tz"].rrf_score > by_sid["note:v_old_tz"].rrf_score
    assert results[0].source_id == "note:v_fresh_tz"


def test_r5_p1_1a_replaces_claim_ids_is_strict_and_ambiguous_text_does_not_wipe_sibling_claims():
    """P1-1A: Explicit replaces_claim_ids must NOT fall through to text matching on sibling claims."""
    dossier = TopicDossier(
        topic_id="tv2_auth_1",
        title="Python 认证方案",
        current_claims=[
            TopicClaim(claim_id="c1", text="认证方式使用 Session", kind="decision", evidence_qa_ids=[10]),
            TopicClaim(
                claim_id="c2",
                text="Session Cookie 设置 HttpOnly 和 Secure",
                kind="rule",
                evidence_qa_ids=[11],
            ),
        ],
        keywords=["Python", "认证", "Session"],
        last_evidence_qa_id=11,
        last_evidence_at="2026-11-20T08:00:00Z",
    )

    def _strict_id_llm(messages):
        return json.dumps(
            {
                "action": "attach",
                "target_topic_id": "tv2_auth_1",
                "topic_title": "Python 认证方案",
                "update_type": "evolve",
                "claim_text": "认证方式改用 JWT",
                "replaces_claim_ids": ["c1"],
                "replaces_text": "Session",
                "reason": "无状态扩展需求",
                "keywords": ["Python", "认证", "JWT"],
            },
            ensure_ascii=False,
        )

    consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=_strict_id_llm)
    out, rep = consolidator.consolidate_qa_stream(
        [
            {
                "id": 12,
                "timestamp": "2026-11-25T08:00:00Z",
                "question": "认证方案有变吗？",
                "answer": "我们把认证方式从 Session 改为 JWT。",
            }
        ],
        existing_dossiers=[dossier],
    )
    assert rep.superseded_claims == 1
    active_ids = {c.claim_id for c in out[0].current_claims}
    assert "c1" not in active_ids
    assert "c2" in active_ids, "Sibling Session Cookie rule must NOT be wiped when LLM only replaced c1"
    assert any("JWT" in c.text for c in out[0].current_claims)
    assert out[0].superseded_qa_ids() == [10]

    # When replaces_claim_ids is omitted and replaces_text ambiguously matches >1 primary claims,
    # refuse to blindly wipe both sibling claims.
    dossier_ambig = TopicDossier(
        topic_id="tv2_auth_2",
        title="Python 认证方案",
        current_claims=[
            TopicClaim(claim_id="c1", text="认证方式使用 Session", kind="decision", evidence_qa_ids=[20]),
            TopicClaim(
                claim_id="c2",
                text="Session Cookie 设置 HttpOnly 和 Secure",
                kind="rule",
                evidence_qa_ids=[21],
            ),
        ],
        keywords=["Python", "认证", "Session"],
        last_evidence_qa_id=21,
        last_evidence_at="2026-11-20T08:00:00Z",
    )

    def _no_id_ambig_llm(messages):
        return json.dumps(
            {
                "action": "attach",
                "target_topic_id": "tv2_auth_2",
                "topic_title": "Python 认证方案",
                "update_type": "evolve",
                "claim_text": "认证方式改用 JWT",
                "replaces_text": "Session",
                "reason": "无状态扩展需求",
                "keywords": ["Python", "认证", "JWT"],
            },
            ensure_ascii=False,
        )

    consolidator2 = TopicConsolidatorV2(embed_fn=_embed, llm_fn=_no_id_ambig_llm)
    out2, rep2 = consolidator2.consolidate_qa_stream(
        [
            {
                "id": 22,
                "timestamp": "2026-11-25T08:00:00Z",
                "question": "认证方案有变吗？",
                "answer": "我们把认证方式从 Session 改为 JWT。",
            }
        ],
        existing_dossiers=[dossier_ambig],
    )
    assert rep2.superseded_claims == 0
    assert {"c1", "c2"}.issubset({c.claim_id for c in out2[0].current_claims})


def test_r5_p1_1b_empty_claim_text_missing_target_or_invalid_target_topic_id_fails_for_retry():
    """P1-1B & invalid target_topic_id: reject incomplete LLM JSON so watermark does NOT advance."""
    existing = TopicDossier(
        topic_id="tv2_sched_1",
        title="定时任务调度",
        current_claims=[
            TopicClaim(claim_id="c1", text="使用 Cron-Worker-V1", kind="decision", evidence_qa_ids=[1]),
        ],
        keywords=["定时任务", "Cron-Worker-V1"],
        last_evidence_qa_id=1,
        last_evidence_at="2026-11-20T08:00:00Z",
    )

    bad_payloads = [
        # 1. Empty claim_text on evolve -> must NOT drop old claim without adding replacement
        {
            "action": "attach",
            "target_topic_id": "tv2_sched_1",
            "topic_title": "定时任务调度",
            "update_type": "evolve",
            "claim_text": "",
            "replaces_claim_ids": ["c1"],
            "replaces_text": "Cron-Worker-V1",
            "reason": "淘汰旧调度器",
            "keywords": ["定时任务"],
        },
        # 2. Evolve missing both replaces_claim_ids and replaces_text
        {
            "action": "attach",
            "target_topic_id": "tv2_sched_1",
            "topic_title": "定时任务调度",
            "update_type": "evolve",
            "claim_text": "改用 Event-Scheduler-V2",
            "replaces_text": "",
            "reason": "升级",
            "keywords": ["Event-Scheduler-V2"],
        },
        # 3. Invalid hallucinated target_topic_id on attach -> must NOT attach to candidates[0]
        {
            "action": "attach",
            "target_topic_id": "tv2_nonexistent_999",
            "topic_title": "定时任务调度",
            "update_type": "add",
            "claim_text": "补充配置参数",
            "replaces_text": "",
            "reason": "",
            "keywords": ["定时任务"],
        },
    ]

    for idx, payload in enumerate(bad_payloads, start=10):
        fresh_copy = TopicDossier.from_dict(existing.to_dict())
        consolidator = TopicConsolidatorV2(
            embed_fn=_embed,
            llm_fn=lambda _msgs, p=payload: json.dumps(p, ensure_ascii=False),
        )
        out, rep = consolidator.consolidate_qa_stream(
            [
                {
                    "id": idx,
                    "timestamp": "2026-11-25T08:00:00Z",
                    "question": "定时任务调度更新？",
                    "answer": "定时任务调度改为 Event-Scheduler-V2。",
                }
            ],
            existing_dossiers=[fresh_copy],
        )
        assert rep.failed_qa_ids == (idx,), f"Expected failure for payload #{idx}: {rep}"
        assert rep.updated_topics == 0 and rep.created_topics == 0 and rep.superseded_claims == 0
        assert rep.max_qa_id == 1, "Watermark must NOT advance past existing last_evidence_qa_id=1"
        assert [c.claim_id for c in out[0].current_claims] == ["c1"], "Old claim must stay intact on validation failure"


def test_r5_p1_2_observation_note_not_whole_demoted_by_sparse_source_qa_range():
    """P1-2: Multi-topic Observation Note whose sparse [min,max) range covers a superseded QA stays un-demoted."""
    header = (
        '<!-- topic_v2:{"v":2,"last_qa":8,"last_at":"2026-11-25T08:00:00Z",'
        '"active_qas":[8],"superseded_qas":[5]} -->'
    )
    topic_hit = rp_mod.RecallHit(
        source_id="topic_tv2_sched_8",
        kind="topic",
        title="定时任务调度",
        content=f"{header}\n- 当前结论：Event-Scheduler-V2",
        content_preview=f"{header}\n- 当前结论：Event-Scheduler-V2",
        rrf_score=0.055,
        created_at="2026-11-25T08:00:00Z",
    )
    superseded_qa = rp_mod.RecallHit(
        source_id="qa_5",
        kind="qa",
        title="定时任务旧方案",
        content="早期采用 Cron-Worker-V1。",
        content_preview="早期采用 Cron-Worker-V1。",
        rrf_score=0.054,
        created_at="2026-11-10T08:00:00Z",
    )
    multi_topic_note = rp_mod.RecallHit(
        source_id="note:v_multi_topic",
        kind="note",
        title="综合观察笔记",
        content="记录 QA 1、7、9：包含安全规范与部署清单（未实际包含 QA 5）。",
        content_preview="记录 QA 1、7、9：包含安全规范与部署清单（未实际包含 QA 5）。",
        rrf_score=0.052,
        created_at="2026-11-18T08:00:00Z",
        source_qa_range="[1,10)",
    )
    guard = apply_topic_v2_ranking_guard(
        [topic_hit, superseded_qa, multi_topic_note],
        query="定时任务与部署规范现状",
    )
    assert guard["demoted_sids"] == ["qa_5"]
    assert multi_topic_note.rrf_score == 0.052


# ---------------------------------------------------------------------------
# PR #70: Three-layer PG claims persistence, lossless JSON migration,
# unbounded Recall hydration, relevance-ranked active_claims, and Worker recovery
# ---------------------------------------------------------------------------

def test_pr70_pg_claims_transactional_sync_and_lossless_json_migration(tmp_path: Path):
    """Lossless JSON->PG backfill writes topic_claims & topic_claim_evidence transactionally."""
    from v3core.topic_v2 import SupersededClaim, save_dossiers

    state_dir = tmp_path / "pr70_mig"
    state_dir.mkdir(parents=True, exist_ok=True)
    # Pre-PR#70 dossier JSON: SupersededClaim has no claim_id yet.
    pre_dossier = TopicDossier(
        topic_id="tv2_mig_1",
        title="部署编排方案",
        current_claims=[
            TopicClaim(claim_id="c_2_1", text="使用 Kubernetes-V2", kind="decision", evidence_qa_ids=[2]),
        ],
        superseded_claims=[
            SupersededClaim(
                text="早期使用 Manual-Script-V0",
                replaced_by_claim_id="c_2_1",
                reason="自动化升级",
                superseded_at="2026-11-20T08:00:00Z",
                evidence_qa_ids=[1],
                claim_id="",
            )
        ],
        keywords=["部署", "Kubernetes-V2"],
        last_evidence_qa_id=2,
        last_evidence_at="2026-11-20T08:00:00Z",
        embed_model="fp-1",
        embedding=_embed("部署编排方案 Kubernetes-V2"),
    )
    save_dossiers(state_dir / "topic_v2_dossiers.json", [pre_dossier])
    (state_dir / "topic_v2_state.json").write_text(
        json.dumps({"last_qa_id": 2}), encoding="utf-8"
    )

    claims_tbl: dict[str, dict] = {}
    evidence_tbl: set[tuple[str, str, int, str]] = set()
    tx_events: list[str] = []

    class _FakeClaimsCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if (probe := topic_writer_probe(q, params, CLAIMS_SCHEMA)) is not None:
                self._rows = [probe]
                return
            if q.startswith("select topic_id, title") and "from topics" in q:
                # The legacy JSON belongs to a still-live parent with no claims yet.
                self._rows = [(pre_dossier.topic_id, pre_dossier.title, pre_dossier.summary,
                               "", pre_dossier.keywords, "active", pre_dossier.embedding, "fp-1")]
            elif q.startswith("select claim_id, topic_id, claim_text"):
                self._rows = [
                    (cid, c["topic_id"], c["text"], c["kind"], c["status"],
                     c["replaced_by"], c.get("reason", ""), c["updated"], c.get("superseded"))
                    for cid, c in claims_tbl.items() if c["topic_id"] in params[0]
                ]
            elif q.startswith("select claim_id, qa_id, relation"):
                self._rows = [(cid, qid, rel) for cid, tid, qid, rel in evidence_tbl
                              if tid in params[0] and rel == "supports"]
            elif "from qa_pairs" in q:
                self._rows = []
            elif q == "begin":
                tx_events.append("BEGIN")
            elif q == "commit":
                tx_events.append("COMMIT")
            elif "insert into public.topic_claims" in q:
                if "'active'" in q:
                    cid, tid, ctext, ckind, _upd = params
                    claims_tbl[cid] = {
                        "topic_id": tid,
                        "text": ctext,
                        "kind": ckind,
                        "status": "active",
                        "replaced_by": "",
                        "updated": _upd,
                    }
                else:
                    scid, tid, ctext, ckind, rep_by, sreason, _upd, _sup = params
                    claims_tbl[scid] = {
                        "topic_id": tid,
                        "text": ctext,
                        "status": "superseded",
                        "replaced_by": rep_by,
                        "kind": ckind,
                        "reason": sreason,
                        "updated": _upd,
                        "superseded": _sup,
                    }
            elif "insert into public.topic_claim_evidence" in q:
                cid, tid, qid = params
                rel = "supersedes" if "'supersedes'" in q else "supports"
                evidence_tbl.add((cid, tid, int(qid), rel))
            else:
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _FakeConn:
        autocommit = True

        def cursor(self):
            return _FakeClaimsCur()

        def close(self):
            pass

    class _FakePg:
        def _connect(self):
            return _FakeConn()

    res = consolidate_pg_incremental(
        _FakePg(),
        embed_fn=_embed,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        embed_model="fp-1",
    )
    assert res["migrated_claim_topics"] == 1
    assert res["upserted_claims"] == 2
    assert tx_events == ["BEGIN", "COMMIT"]
    assert "c_2_1" in claims_tbl and claims_tbl["c_2_1"]["status"] == "active"
    sup_entries = [v for k, v in claims_tbl.items() if v["status"] == "superseded"]
    assert len(sup_entries) == 1 and sup_entries[0]["replaced_by"] == "c_2_1"
    sup_cid = next(k for k, v in claims_tbl.items() if v["status"] == "superseded")
    assert ("c_2_1", "tv2_mig_1", 2, "supports") in evidence_tbl
    assert (sup_cid, "tv2_mig_1", 1, "supports") in evidence_tbl
    assert (sup_cid, "tv2_mig_1", 2, "supersedes") in evidence_tbl

    # Second run is a clean idempotent no-op (migrated_claim_topics == 0).
    res2 = consolidate_pg_incremental(
        _FakePg(),
        embed_fn=_embed,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        embed_model="fp-1",
    )
    assert res2["migrated_claim_topics"] == 0
    assert res2["upserted_claims"] == 0


def test_pr70_pg_superseded_qa_hydration_lifts_header_budget_cap(monkeypatch):
    """Recall hydrates superseded QA IDs from PG even when truncated from the 32-item header."""
    from v3core import topic_v2 as tv2_mod

    monkeypatch.setattr(
        tv2_mod,
        "fetch_pg_superseded_qa_ids",
        lambda pg, qids: {5} & set(qids),
    )

    # Header has empty superseded_qas (simulating truncation or missing parent topic in top-K).
    header = (
        '<!-- topic_v2:{"v":2,"last_qa":99,"last_at":"2026-11-28T08:00:00Z",'
        '"active_qas":[99],"superseded_qas":[]} -->'
    )
    qa_old = rp_mod.RecallHit(
        source_id="qa_5",
        kind="qa",
        title="早期方案",
        content="使用 Legacy-Engine-V0",
        content_preview="使用 Legacy-Engine-V0",
        rrf_score=0.060,
        created_at="2026-10-01T08:00:00Z",
    )
    qa_cur = rp_mod.RecallHit(
        source_id="qa_99",
        kind="qa",
        title="当前方案",
        content="使用 Modern-Engine-V5",
        content_preview="使用 Modern-Engine-V5",
        rrf_score=0.055,
        created_at="2026-11-28T08:00:00Z",
    )
    topic_hit = rp_mod.RecallHit(
        source_id="topic_tv2_eng_99",
        kind="topic",
        title="引擎选型",
        content=f"{header}\n- 当前结论：使用 Modern-Engine-V5",
        content_preview=f"{header}\n- 当前结论：使用 Modern-Engine-V5",
        rrf_score=0.052,
        created_at="2026-11-28T08:00:00Z",
    )

    guard = apply_topic_v2_ranking_guard(
        [qa_old, qa_cur, topic_hit],
        query="当前引擎选型是什么？",
        extra_superseded_qa_ids=tv2_mod.fetch_pg_superseded_qa_ids(object(), [5, 99]),
    )
    assert guard["demoted_sids"] == ["qa_5"]
    assert qa_old.rrf_score < topic_hit.rrf_score
    assert qa_old.rrf_score < qa_cur.rrf_score


def test_pr70_phase1_selects_relevant_active_claims_beyond_8():
    """Topics with >16 active claims still surface relevant older claims to LLM Phase 1."""
    claims = [
        TopicClaim(
            claim_id=f"c_{i}",
            text=f"常规配置项 Alpha-{i} 保持默认参数",
            kind="fact",
            evidence_qa_ids=[i],
        )
        for i in range(1, 20)
    ]
    claims.insert(
        0,
        TopicClaim(
            claim_id="c_target_early",
            text="分布式缓存早期使用 Memcached-Pool-X 节点",
            kind="decision",
            evidence_qa_ids=[100],
        ),
    )
    dossier = TopicDossier(
        topic_id="tv2_big_1",
        title="分布式基础设施配置",
        current_claims=claims,
        keywords=["分布式", "缓存", "Memcached-Pool-X"],
        last_evidence_qa_id=100,
    )
    seen_payloads: list[dict] = []

    def _capture_llm(messages):
        payload = json.loads(messages[-1]["content"])
        seen_payloads.append(payload)
        return json.dumps(
            {
                "action": "attach",
                "target_topic_id": "tv2_big_1",
                "topic_title": "分布式基础设施配置",
                "update_type": "evolve",
                "claim_text": "分布式缓存改用 Redis-Cluster-V7",
                "replaces_claim_ids": ["c_target_early"],
                "replaces_text": "Memcached-Pool-X",
                "reason": "持久化与集群分片",
                "keywords": ["分布式", "缓存", "Redis-Cluster-V7"],
            },
            ensure_ascii=False,
        )

    consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=_capture_llm)
    out, rep = consolidator.consolidate_qa_stream(
        [
            {
                "id": 200,
                "timestamp": "2026-11-28T09:00:00Z",
                "question": "Memcached-Pool-X 缓存还用吗？",
                "answer": "Memcached-Pool-X 已切换为 Redis-Cluster-V7。",
            }
        ],
        existing_dossiers=[dossier],
    )
    assert len(seen_payloads) == 1
    sent_claim_ids = [c["claim_id"] for c in seen_payloads[0]["candidate_topics"][0]["active_claims"]]
    assert len(sent_claim_ids) == 16
    assert "c_target_early" in sent_claim_ids
    assert rep.superseded_claims == 1
    assert "c_target_early" not in {c.claim_id for c in out[0].current_claims}


def test_pr70_worker_auto_recovers_after_immediate_retry_exhaustion():
    """Worker schedules automatic background recovery after 3 failed attempts with no new flush."""
    from v3core import V3Core

    core = V3Core.__new__(V3Core)
    core._config = {"prefetch": {"topic_v2_mode": True}}
    core._topic_v2_retry_base_s = 0.01
    core._topic_v2_recovery_cooldown_s = 0.06
    core._topic_v2_recovery_max_s = 0.2
    core._topic_v2_stop_requested = False

    attempts = {"n": 0}
    recovered_ev = threading.Event()

    def _flaky_consolidate(**kwargs):
        attempts["n"] += 1
        # Fail the first 3 attempts (exhausting immediate retries), then succeed on auto-recovery!
        if attempts["n"] <= 3:
            return {"processed_qas": 1, "failed_qa_ids": [999]}
        recovered_ev.set()
        return {"processed_qas": 1, "failed_qa_ids": []}

    core.consolidate_topics_v2 = _flaky_consolidate  # type: ignore[method-assign]
    try:
        core._on_live_flush([{"id": 999}])
        # Immediate burst finishes and wait_topic_v2_idle returns promptly (does not block on cooldown).
        assert core.wait_topic_v2_idle(timeout=1.0)
        assert attempts["n"] >= 3
        # WITHOUT any second _on_live_flush, automatic recovery wakes up and clears the failure!
        assert recovered_ev.wait(timeout=2.0), f"Worker failed to auto-recover; attempts={attempts['n']}"
        assert core.wait_topic_v2_idle(timeout=1.0)
        assert getattr(core, "_topic_v2_pending_recovery", False) is False
    finally:
        core._stop_topic_v2_worker(timeout=1.0)


def test_pr71_first_boot_defaults_to_max_qa_without_backfill_and_degrades_observably(
    tmp_path: Path, caplog, monkeypatch
):
    """B2 + B4: First boot without state initializes watermark to MAX(qa_pairs.id); missing PG tables warn + degrade."""
    import logging
    import psycopg2
    from v3core import distribution_cli as dcli
    from v3core import topic_v2 as tv2_mod

    # 1. Missing PG claims/state tables + pre-existing historical QAs [10, 25]
    llm_calls: list[int] = []
    hist_qas = [
        (10, "2026-10-01T08:00:00Z", "历史问题 1", "历史答案 1"),
        (25, "2026-11-01T08:00:00Z", "历史问题 2", "历史答案 2"),
    ]

    class _DegradedCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if (probe := topic_writer_probe(q, params, LEGACY_SCHEMA)) is not None:
                self._rows = [probe]
                return
            if "to_regclass('public.topic_v2_state')" in q:
                self._rows = [(None,)]
            elif "coalesce(max(id), 0) from qa_pairs" in q:
                self._rows = [(max(r[0] for r in hist_qas),)]
            elif "from qa_pairs" in q and "where id > %s" in q:
                min_id = int(params[0])
                self._rows = [r for r in hist_qas if r[0] > min_id]
            else:
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _DegradedConn:
        def cursor(self):
            return _DegradedCur()

        def close(self):
            pass

    class _DegradedPg:
        def _connect(self):
            return _DegradedConn()

    def _counting_llm(messages):
        payload = json.loads(messages[-1]["content"])
        llm_calls.append(int(payload["qa_id"]))
        return json.dumps(
            {
                "action": "create",
                "topic_title": "新主题",
                "update_type": "add",
                "claim_text": "新结论",
                "keywords": ["新结论"],
            },
            ensure_ascii=False,
        )

    tv2_mod._WARNED_MISSING_PG_CLAIMS = False
    state_dir = tmp_path / "first_boot_degraded"
    with caplog.at_level(logging.WARNING, logger="v3core.topic_v2"):
        res_init = consolidate_pg_incremental(
            _DegradedPg(),
            embed_fn=_embed,
            llm_fn=_counting_llm,
            state_dir=state_dir,
            dry_run=False,
            embed_model="fp-1",
        )
    assert res_init["previous_last_qa_id"] == 25
    assert res_init["new_last_qa_id"] == 25
    assert res_init["initialized_baseline"] is True
    assert res_init["claims_store"] == "degraded"
    assert llm_calls == [], "First boot must NOT backfill pre-existing historical QAs without backfill_history=True"
    assert any("degraded" in rec.message.lower() for rec in caplog.records)

    # New QA arriving AFTER baseline initialization IS consolidated normally.
    hist_qas.append((26, "2026-11-28T08:00:00Z", "新问题 26", "采用 Redis-Cache-V3。"))
    res_next = consolidate_pg_incremental(
        _DegradedPg(),
        embed_fn=_embed,
        llm_fn=_counting_llm,
        state_dir=state_dir,
        dry_run=False,
        embed_model="fp-1",
    )
    assert res_next["previous_last_qa_id"] == 25
    assert res_next["new_last_qa_id"] == 26
    assert res_next["claims_store"] == "degraded"
    assert llm_calls == [26]

    # 2. doctor --dsn checks topic_claims, topic_claim_evidence, topic_v2_state
    checked_tables: list[str] = []

    class _DocCur:
        def __init__(self):
            self._row = (1,)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if "information_schema.tables" in q and params:
                checked_tables.append(str(params[0]))
                self._row = None if str(params[0]).startswith("topic_") else (1,)
            else:
                self._row = (1,)

        def fetchone(self):
            return self._row

    class _DocConn:
        def cursor(self):
            return _DocCur()

        def close(self):
            pass

    monkeypatch.setattr(psycopg2, "connect", lambda **_kw: _DocConn())
    probe = dcli._doctor_probe_database("postgresql://user:pass@127.0.0.1:5432/testdb")
    for tbl in ("topic_claims", "topic_claim_evidence", "topic_v2_state"):
        assert tbl in checked_tables
        assert probe["required_tables"][tbl] is False


def test_pr71_config_backfill_wiring_doctor_warning_and_incomplete_qa_guard(
    tmp_path: Path, monkeypatch, capsys
):
    """Verify PrefetchConfig.topic_v2_backfill_history, doctor missing-table warning, and pending empty-answer QA guard."""
    from types import SimpleNamespace
    from v3core import distribution_cli as dcli
    from v3core.config_model import PrefetchConfig, from_legacy_dict

    # 1. PrefetchConfig & from_legacy_dict wiring
    assert PrefetchConfig().topic_v2_backfill_history is False
    assert from_legacy_dict({}).prefetch.topic_v2_backfill_history is False
    assert (
        from_legacy_dict({"prefetch": {"topic_v2_backfill_history": True}}).prefetch.topic_v2_backfill_history
        is True
    )
    assert (
        from_legacy_dict({"topic_v2": {"backfill_history": True}}).prefetch.topic_v2_backfill_history
        is True
    )

    # 2. doctor --dsn promotes missing required_tables into warnings + warn exit code (rc == 1)
    monkeypatch.setattr(dcli, "_doctor_resolve_config", lambda _p: ("cfg.yaml", {}, True, None))
    monkeypatch.setattr(
        dcli,
        "_doctor_probe_database",
        lambda _dsn: {
            "skipped": None,
            "target": "postgresql://127.0.0.1:5432/test",
            "reachable": True,
            "pgvector": {"installed": True, "version": "0.7.0"},
            "required_tables": {
                "qa_pairs": True,
                "topic_claims": False,
                "topic_claim_evidence": False,
                "topic_v2_state": False,
            },
        },
    )
    rc = dcli._doctor(SimpleNamespace(profile="default", static=False, dsn="postgresql://127.0.0.1:5432/test"))
    assert rc == 1
    doc_report = json.loads(capsys.readouterr().out)
    assert doc_report["status"] == "warn"
    assert any("topic_claims" in w for w in doc_report["warnings"])

    # 3. Pending recent empty-answer QA (id=10) halts watermark before 10 even when id=11 has an answer;
    # once id=10 answer arrives, both 10 and 11 consolidate cleanly; stale abandoned empty row (>grace) skips.
    now = datetime.now(timezone.utc)
    rows = [
        (10, now - timedelta(seconds=10), "问题 10", ""),
        (11, now - timedelta(seconds=5), "问题 11", "使用 Kafka-V4 方案。"),
    ]

    class _PendingCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if (probe := topic_writer_probe(q, params, LEGACY_SCHEMA)) is not None:
                self._rows = [probe]
                return
            if "to_regclass" in q:
                self._rows = [(None,)]
            elif "from qa_pairs" in q and "where id > %s" in q:
                min_id = int(params[0])
                self._rows = [r for r in rows if r[0] > min_id]
            else:
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _PendingConn:
        def cursor(self):
            return _PendingCur()

        def close(self):
            pass

    class _PendingPg:
        def _connect(self):
            return _PendingConn()

    state_dir = tmp_path / "pending_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "topic_v2_state.json").write_text(json.dumps({"last_qa_id": 9}), encoding="utf-8")

    r_hold = consolidate_pg_incremental(
        _PendingPg(),
        embed_fn=_embed,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        pending_answer_grace_s=900.0,
    )
    assert r_hold["pending_incomplete_qa_ids"] == [10]
    assert r_hold["new_last_qa_id"] == 9
    assert r_hold["processed_qas"] == 0

    # Late assistant derivation completes qa_10's answer:
    rows[0] = (10, now - timedelta(seconds=10), "问题 10", "使用 Pulsar-V3 方案。")
    r_done = consolidate_pg_incremental(
        _PendingPg(),
        embed_fn=_embed,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        pending_answer_grace_s=900.0,
    )
    assert r_done["pending_incomplete_qa_ids"] == []
    assert r_done["processed_qas"] == 2
    assert r_done["new_last_qa_id"] == 11

    # Abandoned empty row older than grace window does NOT deadlock watermark:
    rows.append((12, now - timedelta(hours=2), "废弃空问 12", ""))
    rows.append((13, now - timedelta(seconds=2), "问题 13", "使用 Redis-V8 方案。"))
    r_skip_old = consolidate_pg_incremental(
        _PendingPg(),
        embed_fn=_embed,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        pending_answer_grace_s=900.0,
    )
    assert r_skip_old["pending_incomplete_qa_ids"] == []
    assert r_skip_old["new_last_qa_id"] == 13
    assert r_skip_old["processed_qas"] == 1


def test_pr71_r2_baseline_retry_after_pg_outage_and_zero_state_file(tmp_path: Path):
    """P1-1 & P2:
    1) _ensure_topic_v2_baseline must NOT lock _topic_v2_baseline_checked=True when PG is down;
       once PG recovers, subsequent live_buffer / _ensure_topic_v2_baseline retries and pins baseline.
    2) A legacy topic_v2_state.json containing {"last_qa_id": 0} without baseline_initialized=True
       must NOT trigger full historical backfill when backfill_history=False.
    """
    from types import SimpleNamespace
    from v3core import V3Core

    # 1. V3Core baseline retry across transient PG outage
    class _OutageCur:
        def __init__(self, max_id: int):
            self._max_id = max_id
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if "to_regclass" in q:
                self._rows = [(None,)]
            elif "coalesce(max(id), 0)" in q:
                self._rows = [(self._max_id,)]
            elif "coalesce(min(id), 0)" in q:
                self._rows = [(0,)]
            else:
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _OutageConn:
        def __init__(self, max_id: int):
            self._max_id = max_id

        def cursor(self):
            return _OutageCur(self._max_id)

        def commit(self):
            pass

        def close(self):
            pass

    class _FlakyPg:
        def __init__(self):
            self.connected = False

        def is_connected(self):
            return self.connected

        def _connect(self):
            if not self.connected:
                raise RuntimeError("pg down")
            return _OutageConn(max_id=42)

    data_dir = tmp_path / "core_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    core = V3Core.__new__(V3Core)
    core._config = SimpleNamespace(
        base_path=str(data_dir),
        data_dir=str(data_dir),
        prefetch=SimpleNamespace(
            topic_v2_enabled=True,
            topic_v2_backfill_history=False,
        ),
    )
    core._pg = _FlakyPg()
    core._pg_pool = None
    core._live_buffer = None
    core._pg_was_connected = False
    core._topic_v2_baseline_checked = False

    core._ensure_topic_v2_baseline()
    assert core._topic_v2_baseline_checked is False, "PG outage must not lock baseline flag"
    assert not (data_dir / "topic_v2_state.json").exists()

    core._pg.connected = True
    core._ensure_topic_v2_baseline()
    assert core._topic_v2_baseline_checked is True
    pinned = json.loads((data_dir / "topic_v2_state.json").read_text(encoding="utf-8"))
    assert pinned["last_qa_id"] == 42
    assert pinned["baseline_initialized"] is True

    # 2. Legacy zero-watermark {"last_qa_id": 0} without baseline_initialized
    legacy_dir = tmp_path / "legacy_zero"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / "topic_v2_state.json").write_text(json.dumps({"last_qa_id": 0}), encoding="utf-8")

    now = datetime.now(timezone.utc)
    hist_rows = [
        (1, now - timedelta(minutes=10), "历史 1", "历史答案 1"),
        (2, now - timedelta(minutes=8), "历史 2", "历史答案 2"),
        (3, now - timedelta(minutes=5), "历史 3", "历史答案 3"),
    ]

    class _ZeroCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if (probe := topic_writer_probe(q, params, LEGACY_SCHEMA)) is not None:
                self._rows = [probe]
                return
            if "to_regclass" in q:
                self._rows = [(None,)]
            elif "coalesce(max(id), 0)" in q:
                self._rows = [(3,)]
            elif "coalesce(min(id), 0)" in q:
                self._rows = [(0,)]
            elif "from qa_pairs" in q and "where id > %s" in q:
                min_id = int(params[0])
                self._rows = [r for r in hist_rows if r[0] > min_id]
            else:
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _ZeroConn:
        def cursor(self):
            return _ZeroCur()

        def close(self):
            pass

    class _ZeroPg:
        def _connect(self):
            return _ZeroConn()

    res_zero = consolidate_pg_incremental(
        _ZeroPg(),
        embed_fn=_embed,
        llm_fn=None,
        state_dir=legacy_dir,
        dry_run=False,
        backfill_history=False,
    )
    assert res_zero["initialized_baseline"] is True
    assert res_zero["processed_qas"] == 0
    assert res_zero["new_last_qa_id"] == 3
    saved_zero = json.loads((legacy_dir / "topic_v2_state.json").read_text(encoding="utf-8"))
    assert saved_zero["baseline_initialized"] is True
    assert saved_zero["last_qa_id"] == 3


def test_pr71_r3_flush_defers_qa_when_baseline_uninitialized_and_late_merge_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P1-1 & P1-2 unit regressions:
    1) _flush_pending_qa must defer QA insertion (fail-closed) when Topic V2 baseline
       watermark cannot be initialized and backfill_history=False.
    2) _late_merge_into_qa must roll back the QA answer update and return None (not
       'completed_late' / no remember()) if enqueueing topic_v2_state fails.
    """
    from types import SimpleNamespace
    import v3core.topic_v2 as tv2_mod
    from v3core import V3Core

    data_dir = tmp_path / "r3_unit"
    data_dir.mkdir(parents=True, exist_ok=True)
    core = V3Core.__new__(V3Core)
    core._config = SimpleNamespace(
        base_path=str(data_dir),
        data_dir=str(data_dir),
        embed=None,
        embedding=None,
        prefetch=SimpleNamespace(
            topic_v2_mode=True,
            topic_v2_enabled=True,
            topic_v2_backfill_history=False,
        ),
    )
    core._fenced = False
    core._pg_pool = None
    core._live_buffer = None
    core._topic_v2_baseline_checked = False
    core._schema_readiness = lambda conn: None
    core._is_core_fenced = lambda: False
    core._qa_source_id = lambda s, t, m, host="": f"{s}:{t}:{m}"

    inserted_qa_sqls: list[str] = []

    class _FlushCur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if "insert into qa_pairs" in q:
                inserted_qa_sqls.append(q)

        def fetchone(self):
            return None

    class _FlushConn:
        def cursor(self):
            return _FlushCur()

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    class _FlushPg:
        def is_connected(self):
            return True

        def _connect(self):
            return _FlushConn()

    core._pg = _FlushPg()
    monkeypatch.setattr(
        tv2_mod,
        "ensure_topic_v2_baseline_watermark",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("baseline failed")),
    )

    core._flush_pending_qa(
        "sess_r3_unit",
        {"q": "测试问题", "a": "测试回答", "q_turn": "1", "q_msg_id": "m1"},
    )
    assert inserted_qa_sqls == [], "QA insert must be deferred when baseline init fails"
    assert core._topic_v2_baseline_checked is False

    # 2. _late_merge_into_qa atomic rollback when topic_v2_state UPDATE fails
    rollback_called = {"n": 0}
    remember_called = {"n": 0}

    class _FailRequeueCur:
        def __init__(self):
            self._rows = []
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if q.startswith("update qa_pairs"):
                self.rowcount = 1
                self._rows = []
            elif "to_regclass('public.topic_v2_state')" in q:
                self.rowcount = 0
                self._rows = [("public.topic_v2_state",)]
            elif "update public.topic_v2_state" in q:
                raise RuntimeError("simulated deadlock on topic_v2_state")
            else:
                self.rowcount = 0
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _FailRequeueConn:
        autocommit = False

        def cursor(self):
            return _FailRequeueCur()

        def commit(self):
            raise AssertionError("commit must not run when requeue failed")

        def rollback(self):
            rollback_called["n"] += 1

        def close(self):
            pass

    class _FailRequeuePg:
        def _connect(self):
            return _FailRequeueConn()

    core._pg = _FailRequeuePg()
    res_late = core._late_merge_into_qa(
        pg=core._pg,
        qa_row=(99, "", [], "问题 99"),
        msg_id="msg_99",
        content="迟到回答 99",
        remember=lambda: remember_called.__setitem__("n", remember_called["n"] + 1),
    )
    assert res_late is None
    assert rollback_called["n"] >= 1
    assert remember_called["n"] == 0


def test_pr71_r4_late_merge_zero_row_enqueue_rolls_back(tmp_path: Path):
    """P1: _late_merge_into_qa must treat 0-row UPDATE on public.topic_v2_state as failure,
    roll back qa_pairs answer, return None, and avoid calling remember().
    """
    from types import SimpleNamespace
    from v3core import V3Core

    data_dir = tmp_path / "r4_unit"
    data_dir.mkdir(parents=True, exist_ok=True)
    core = V3Core.__new__(V3Core)
    core._config = SimpleNamespace(
        base_path=str(data_dir),
        data_dir=str(data_dir),
        embed=None,
        embedding=None,
        prefetch=SimpleNamespace(
            topic_v2_mode=True,
            topic_v2_enabled=True,
            topic_v2_backfill_history=False,
        ),
    )
    core._topic_v2_baseline_checked = True

    rollback_called = {"n": 0}
    remember_called = {"n": 0}

    class _ZeroRowCur:
        def __init__(self):
            self._rows = []
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if q.startswith("update qa_pairs"):
                self.rowcount = 1
                self._rows = []
            elif "to_regclass('public.topic_v2_state')" in q:
                self.rowcount = 0
                self._rows = [("public.topic_v2_state",)]
            elif "update public.topic_v2_state" in q:
                self.rowcount = 0
                self._rows = []
            else:
                self.rowcount = 0
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _ZeroRowConn:
        autocommit = False

        def cursor(self):
            return _ZeroRowCur()

        def commit(self):
            raise AssertionError("commit must not run when topic_v2_state updated 0 rows")

        def rollback(self):
            rollback_called["n"] += 1

        def close(self):
            pass

    class _ZeroRowPg:
        def _connect(self):
            return _ZeroRowConn()

    core._pg = _ZeroRowPg()
    res = core._late_merge_into_qa(
        pg=core._pg,
        qa_row=(101, "", [], "问题 101"),
        msg_id="msg_101",
        content="迟到回答 101",
        remember=lambda: remember_called.__setitem__("n", remember_called["n"] + 1),
    )
    assert res is None
    assert rollback_called["n"] >= 1
    assert remember_called["n"] == 0


def test_pr72_stable_claim_id_ignores_evidence_qa_growth_and_superseded_kind():
    """B5 + SupersededClaim.kind:
    1) _stable_claim_id must not change when additional supporting QA IDs are attached.
    2) SupersededClaim preserves original TopicClaim.kind (e.g. 'rule') through apply_note & round-trip.
    """
    from v3core.topic_v2 import Phase1Note, _stable_claim_id

    cid1 = _stable_claim_id("t1", "", "Use Redis-Cluster-V7。", "active", [10])
    cid2 = _stable_claim_id("t1", "", "Use Redis-Cluster-V7", "active", [10, 15, 22])
    assert cid1 == cid2

    consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=None)
    dossier = TopicDossier(
        topic_id="t_rule",
        title="缓存规则",
        current_claims=[
            TopicClaim(
                claim_id="c_rule_1",
                text="禁止使用 Memcached-V1",
                kind="rule",
                evidence_qa_ids=[1],
                updated_at="2026-11-28T00:00:00Z",
            )
        ],
        last_evidence_qa_id=1,
    )
    note = Phase1Note(
        action="attach",
        target_topic_id="t_rule",
        topic_title="缓存规则",
        update_type="correct",
        claim_text="禁止使用 Redis-V6",
        replaces_text="Memcached-V1",
        reason="规则变更",
        keywords=["Redis-V6"],
        evidence_qa_id=2,
        timestamp="2026-11-28T01:00:00Z",
        replaces_claim_ids=("c_rule_1",),
    )
    consolidator.apply_note(note, [dossier])
    assert len(dossier.superseded_claims) == 1
    assert dossier.superseded_claims[0].kind == "rule"
    reloaded = TopicDossier.from_dict(dossier.to_dict())
    assert reloaded.superseded_claims[0].kind == "rule"


def test_pr72_worker_stops_on_deterministic_error_and_bounds_recovery_cycles():
    """B3 worker guard:
    1) Deterministic error (401) halts worker immediately without 3x burst or recovery,
       while a transient ValueError (upstream decode error) retries normally.
    2) Transient failed_qa_ids stops scheduling auto-recovery after max_recovery_cycles,
       and repeated _on_live_flush() calls during/after backoff do NOT reset recovery budget.
    3) Manual reset_topic_v2_worker_recovery(wake=True) restores processing once cleared.
    """
    from v3core import V3Core

    # 1. Deterministic 401 exception halts immediately
    core1 = V3Core.__new__(V3Core)
    core1._config = {"prefetch": {"topic_v2_mode": True}}
    core1._topic_v2_retry_base_s = 0.01
    core1._topic_v2_recovery_cooldown_s = 0.03
    core1._topic_v2_recovery_max_s = 0.1
    core1._topic_v2_max_recovery_cycles = 3
    core1._topic_v2_stop_requested = False

    calls1 = {"n": 0}

    def _det_err(**kwargs):
        calls1["n"] += 1
        raise ValueError("401 invalid api key")

    core1.consolidate_topics_v2 = _det_err  # type: ignore[method-assign]
    try:
        core1._on_live_flush([{"id": 1}])
        assert core1.wait_topic_v2_idle(timeout=1.0)
        time.sleep(0.08)
        assert calls1["n"] == 1
        assert core1._topic_v2_pending_recovery is False
        assert core1._topic_v2_paused_reason.startswith("deterministic_error:")
        # New flush must not bypass deterministic pause
        core1._on_live_flush([{"id": 2}])
        time.sleep(0.05)
        assert calls1["n"] == 1
    finally:
        core1._stop_topic_v2_worker(timeout=1.0)

    # 1b. Transient bare ValueError from upstream SDK must NOT trigger deterministic abort
    core1b = V3Core.__new__(V3Core)
    core1b._config = {"prefetch": {"topic_v2_mode": True}}
    core1b._topic_v2_retry_base_s = 0.005
    core1b._topic_v2_recovery_cooldown_s = 0.02
    core1b._topic_v2_recovery_max_s = 0.05
    core1b._topic_v2_max_recovery_cycles = 2
    core1b._topic_v2_stop_requested = False

    calls1b = {"n": 0}
    ok_1b = threading.Event()

    def _transient_val_err(**kwargs):
        calls1b["n"] += 1
        if calls1b["n"] == 1:
            raise ValueError("upstream response truncated at char 400")
        ok_1b.set()
        return {"processed_qas": 1, "failed_qa_ids": []}

    core1b.consolidate_topics_v2 = _transient_val_err  # type: ignore[method-assign]
    try:
        core1b._on_live_flush([{"id": 10}])
        assert ok_1b.wait(timeout=1.0)
        assert core1b.wait_topic_v2_idle(timeout=1.0)
        assert calls1b["n"] == 2
        assert core1b._topic_v2_paused_reason == ""
    finally:
        core1b._stop_topic_v2_worker(timeout=1.0)

    # 2. Bounded recovery cycles on persistent failed_qa_ids + flush coalescing
    core2 = V3Core.__new__(V3Core)
    core2._config = {"prefetch": {"topic_v2_mode": True}}
    core2._topic_v2_retry_base_s = 0.005
    core2._topic_v2_recovery_cooldown_s = 0.03
    core2._topic_v2_recovery_max_s = 0.06
    core2._topic_v2_max_recovery_cycles = 2
    core2._topic_v2_stop_requested = False

    calls2 = {"n": 0}
    should_succeed = {"v": False}
    recovered_ev = threading.Event()

    def _always_fail(**kwargs):
        calls2["n"] += 1
        if should_succeed["v"]:
            recovered_ev.set()
            return {"processed_qas": 1, "failed_qa_ids": []}
        return {"processed_qas": 1, "failed_qa_ids": [777]}

    core2.consolidate_topics_v2 = _always_fail  # type: ignore[method-assign]
    try:
        core2._on_live_flush([{"id": 777}])
        # Wait until initial 3-attempt burst finishes and worker enters backoff
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not getattr(core2, "_topic_v2_pending_recovery", False):
            time.sleep(0.005)
        assert core2._topic_v2_pending_recovery is True

        # Fire multiple new flushes DURING backoff: must NOT reset recovery_cycles or trigger 3x bursts
        for i in range(4):
            core2._on_live_flush([{"id": 800 + i}])
            time.sleep(0.004)

        deadline2 = time.monotonic() + 2.0
        while time.monotonic() < deadline2:
            if getattr(core2, "_topic_v2_paused_reason", "") == "recovery_budget_exhausted":
                break
            time.sleep(0.01)
        assert core2._topic_v2_paused_reason == "recovery_budget_exhausted"
        assert core2._topic_v2_pending_recovery is False

        # Additional flushes AFTER exhaustion must remain bounded
        for i in range(3):
            core2._on_live_flush([{"id": 900 + i}])
            time.sleep(0.01)
        # 3 initial immediate attempts + 2 coalesced single-probe recovery wakes = 5
        assert calls2["n"] == 5

        # 3. Manual reset restores worker once fault is resolved
        should_succeed["v"] = True
        core2.reset_topic_v2_worker_recovery(wake=True)
        assert recovered_ev.wait(timeout=1.0)
        assert core2.wait_topic_v2_idle(timeout=1.0)
        assert calls2["n"] == 6
        assert core2._topic_v2_paused_reason == ""
    finally:
        core2._stop_topic_v2_worker(timeout=1.0)


def test_pr72_poison_qa_dead_letter_unblocks_queue_while_transient_never_dead_letters(
    tmp_path: Path,
):
    """B3 poison QA quarantine:
    - Deterministic invalid Phase 1 JSON on qa_10 across max_qa_failures=3 dead-letters qa_10
      and unblocks qa_11.
    - Transient 503 error on qa_20 across 4 calls never dead-letters qa_20.
    """
    now = datetime.now(timezone.utc)
    rows = [
        (10, now - timedelta(minutes=5), "毒丸问题 10", "毒丸回答 10"),
        (11, now - timedelta(minutes=3), "正常问题 11", "正常采用 Kafka-V4。"),
        (20, now - timedelta(minutes=2), "瞬态问题 20", "瞬态回答 20"),
        (21, now - timedelta(minutes=1), "解包异常 21", "解包回答 21"),
    ]

    class _DlCur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if (probe := topic_writer_probe(q, params, LEGACY_SCHEMA)) is not None:
                self._rows = [probe]
                return
            if "to_regclass" in q:
                self._rows = [(None,)]
            elif "from qa_pairs" in q and "where id > %s" in q:
                min_id = int(params[0])
                self._rows = [r for r in rows if r[0] > min_id]
            else:
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _DlConn:
        def cursor(self):
            return _DlCur()

        def close(self):
            pass

    class _DlPg:
        def _connect(self):
            return _DlConn()

    state_dir = tmp_path / "dl_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "topic_v2_state.json").write_text(
        json.dumps({"last_qa_id": 9, "baseline_initialized": True}),
        encoding="utf-8",
    )

    def _poison_then_ok(messages: list[dict[str, str]]) -> str:
        content = messages[-1]["content"]
        if '"qa_id": 10' in content:
            return "not-valid-json"
        if '"qa_id": 20' in content:
            raise RuntimeError("503 service unavailable")
        if '"qa_id": 21' in content:
            raise ValueError("upstream response truncated at char 401")
        return json.dumps(
            {
                "action": "create",
                "topic_id": "",
                "title": "消息队列",
                "summary": "正常采用 Kafka-V4。",
                "keywords": ["Kafka-V4"],
                "update_type": "add",
                "claim_text": "正常采用 Kafka-V4。",
                "claim_kind": "decision",
                "replaces_claim_ids": [],
                "supersede_reason": "",
                "confidence": 0.9,
                "reason": "ok",
            },
            ensure_ascii=False,
        )

    pg = _DlPg()
    for _ in range(2):
        r = consolidate_pg_incremental(
            pg, embed_fn=_embed, llm_fn=_poison_then_ok, state_dir=state_dir, max_qa_failures=3
        )
        assert r["failed_qa_ids"] == [10]
        assert r["dead_letter_qa_ids"] == []
        assert r["new_last_qa_id"] == 9

    r3 = consolidate_pg_incremental(
        pg, embed_fn=_embed, llm_fn=_poison_then_ok, state_dir=state_dir, max_qa_failures=3
    )
    assert r3["newly_dead_lettered_qa_ids"] == [10]
    assert r3["dead_letter_qa_ids"] == [10]
    assert r3["new_last_qa_id"] == 10
    assert r3["failed_qa_ids"] == []

    # Call 4 processes qa_11 cleanly and halts on transient 503 for qa_20 (never dead-lettering 20)
    for _ in range(4):
        r4 = consolidate_pg_incremental(
            pg, embed_fn=_embed, llm_fn=_poison_then_ok, state_dir=state_dir, max_qa_failures=3
        )
        assert r4["new_last_qa_id"] == 11
        assert r4["failed_qa_ids"] == [20]
        assert r4["dead_letter_qa_ids"] == [10]

    # Advance past qa_20 so qa_21 (bare ValueError with 'char 401' from upstream) is tested across 4 calls:
    # must NEVER dead-letter
    rows.pop(2)
    (state_dir / "topic_v2_state.json").write_text(
        json.dumps({"last_qa_id": 20, "baseline_initialized": True, "dead_letter_qa_ids": [10]}),
        encoding="utf-8",
    )
    for _ in range(4):
        r5 = consolidate_pg_incremental(
            pg, embed_fn=_embed, llm_fn=_poison_then_ok, state_dir=state_dir, max_qa_failures=3
        )
        assert r5["new_last_qa_id"] == 20
        assert r5["failed_qa_ids"] == [21]
        assert r5["dead_letter_qa_ids"] == [10]
        assert r5["newly_dead_lettered_qa_ids"] == []

    from v3core.topic_v2 import _is_deterministic_llm_error

    assert _is_deterministic_llm_error(RuntimeError("HTTP 401 Unauthorized")) is True
    assert _is_deterministic_llm_error(RuntimeError("403 Forbidden")) is True
    assert _is_deterministic_llm_error(ValueError("upstream response truncated at char 401")) is False
    assert _is_deterministic_llm_error(ValueError("upstream response truncated at char 403")) is False
    assert _is_deterministic_llm_error(ValueError("bad request id parse error")) is False

    class _StatusErr(Exception):
        status_code = 403

    class _CodeErr(Exception):
        code = "invalid_api_key"

    assert _is_deterministic_llm_error(_StatusErr("forbidden")) is True
    assert _is_deterministic_llm_error(_CodeErr("auth failed")) is True


def test_pr72_degraded_recall_hydrates_superseded_qas_from_local_dossiers(tmp_path: Path):
    """Degraded fallback: when PG is None or broken, fetch_pg_superseded_qa_ids reads local dossiers."""
    from v3core.topic_v2 import SupersededClaim, fetch_pg_superseded_qa_ids, save_dossiers

    d = TopicDossier(
        topic_id="t_deg",
        title="降级召回",
        current_claims=[
            TopicClaim(
                claim_id="c_cur",
                text="当前使用 PG-16。",
                kind="decision",
                evidence_qa_ids=[6, 7],
            )
        ],
        superseded_claims=[
            SupersededClaim(
                text="旧方案 MySQL-5.7。",
                replaced_by_claim_id="c_cur",
                reason="升级",
                evidence_qa_ids=[5, 7],
                claim_id="sc_old",
            )
        ],
        last_evidence_qa_id=7,
    )
    save_dossiers(tmp_path / "topic_v2_dossiers.json", [d])

    assert fetch_pg_superseded_qa_ids(None, [5, 6, 7], state_dir=tmp_path) == {5}

    class _BrokenPg:
        def _connect(self):
            raise RuntimeError("pg unreachable")

    assert fetch_pg_superseded_qa_ids(_BrokenPg(), [5, 6, 7], state_dir=tmp_path) == {5}


# ---------------------------------------------------------------------------
# Phase 1 output budget & failure diagnostics.
#
# The distill call used to run with a hardcoded 800-token completion budget while
# the channel bills reasoning tokens against the same budget: long answers came
# back empty or half-written, failed JSON parsing, and were then dead-lettered by
# the per-QA failure counter without a single log line explaining why.
# ---------------------------------------------------------------------------


def test_phase1_budget_is_resolved_not_hardcoded_800():
    from v3core.topic_v2 import (
        _PHASE1_DEFAULT_MAX_TOKENS,
        make_gateway_llm_fn,
        resolve_phase1_max_tokens,
    )

    assert _PHASE1_DEFAULT_MAX_TOKENS > 800
    assert resolve_phase1_max_tokens(None) == _PHASE1_DEFAULT_MAX_TOKENS
    assert resolve_phase1_max_tokens({}) == _PHASE1_DEFAULT_MAX_TOKENS
    assert resolve_phase1_max_tokens({"topic_v2": {"llm_max_tokens": 1500}}) == 1500
    # A typo or a non-positive value must fall back, never switch the cap off.
    assert resolve_phase1_max_tokens({"topic_v2": {"llm_max_tokens": "nope"}}) == _PHASE1_DEFAULT_MAX_TOKENS
    assert resolve_phase1_max_tokens({"topic_v2": {"llm_max_tokens": 0}}) == _PHASE1_DEFAULT_MAX_TOKENS
    assert resolve_phase1_max_tokens(SimpleNamespace(topic_v2={"llm_max_tokens": 1234})) == 1234

    llm_cfg = {"model": "test-model", "api_key": "test-key"}
    assert make_gateway_llm_fn({"topic_v2": {"llm_max_tokens": 1500}}, llm_cfg=llm_cfg).max_tokens == 1500
    assert make_gateway_llm_fn(None, llm_cfg=llm_cfg).max_tokens == _PHASE1_DEFAULT_MAX_TOKENS
    # An explicit value still wins over both the config knob and the default.
    assert make_gateway_llm_fn({"topic_v2": {"llm_max_tokens": 1500}}, llm_cfg=llm_cfg, max_tokens=900).max_tokens == 900


def test_phase1_truncated_reply_is_logged_and_stays_retryable(caplog):
    class _BudgetExhaustedLLM:
        """Reproduces the observed production failure: reasoning ate the whole budget."""

        last_response_meta = {
            "finish_reason": "length",
            "text_chars": 0,
            "completion_tokens": 800,
            "reasoning_tokens": 800,
            "max_tokens": 800,
        }

        def __call__(self, messages):
            return ""

    consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=_BudgetExhaustedLLM())
    with caplog.at_level("WARNING", logger="v3core.topic_v2"):
        note = consolidator._distill_with_llm(4242, "问题", "答案", _utc(0), [])

    assert note is None
    # Budget truncation must not consume the per-QA dead-letter budget.
    assert consolidator._last_llm_failure_kind == "transient"
    joined = " ".join(r.getMessage() for r in caplog.records)
    assert "not parseable JSON" in joined
    assert "qa_id=4242" in joined
    assert "finish_reason=length" in joined
    assert "reasoning_tokens=800" in joined


def test_phase1_malformed_reply_without_truncation_stays_deterministic(caplog):
    class _ProseLLM:
        last_response_meta = {
            "finish_reason": "stop",
            "text_chars": 42,
            "completion_tokens": 20,
            "reasoning_tokens": 0,
            "max_tokens": 2600,
        }

        def __call__(self, messages):
            return "抱歉，这个请求我无法处理。"

    consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=_ProseLLM())
    with caplog.at_level("WARNING", logger="v3core.topic_v2"):
        note = consolidator._distill_with_llm(4243, "问题", "答案", _utc(0), [])

    assert note is None
    assert consolidator._last_llm_failure_kind == "deterministic"
    joined = " ".join(r.getMessage() for r in caplog.records)
    assert "not parseable JSON" in joined and "qa_id=4243" in joined


def test_gateway_adapter_records_finish_reason_metadata_without_body():
    from v3core.topic_v2 import GatewayLLMAdapter

    class _Res:
        ok = True
        text = '{"action":"skip"}'
        finish_reason = "stop"
        latency = 0.1
        adaptive_fallback_used = False
        usage = {
            "prompt_tokens": 10,
            "completion_tokens": 12,
            "completion_tokens_details": {"reasoning_tokens": 7},
        }

    adapter = GatewayLLMAdapter({"model": "m", "api_key": "k"}, max_tokens=2600)
    import v3core.llm_gateway as _gw

    original = _gw.invoke_simple
    try:
        _gw.invoke_simple = lambda *a, **k: _Res()
        assert adapter([{"role": "user", "content": "x"}]) == '{"action":"skip"}'
    finally:
        _gw.invoke_simple = original

    meta = adapter.last_response_meta
    assert meta["finish_reason"] == "stop"
    assert meta["completion_tokens"] == 12
    assert meta["reasoning_tokens"] == 7
    assert meta["max_tokens"] == 2600
    assert "text" not in meta  # diagnostics carry sizes, never the body


def test_config_error_is_classified_deterministic():
    """A missing/blank model name never self-heals; it must not burn the recovery budget."""
    from v3core.topic_v2 import _is_deterministic_error, _is_deterministic_llm_error

    exc = RuntimeError("config_error: 未配置模型 (observer.model / llm.model)")
    assert _is_deterministic_llm_error(exc) is True
    assert _is_deterministic_error(exc) is True
    # Ordinary transport blips must stay transient.
    assert _is_deterministic_llm_error(TimeoutError("read timeout")) is False
    assert _is_deterministic_llm_error(ValueError("Expecting value: line 1 column 5401")) is False


# ---------------------------------------------------------------------------
# Routing embeddings must stay inside the model window.
#
# One over-long QA (18.8k chars) made the embedding provider answer 400, which the
# topic worker reports as a worker-level failure: five recovery cycles, then a pause
# of all topic consolidation.  Routing only needs the head of the text, so oversized
# input is clamped instead of killing the worker.
# ---------------------------------------------------------------------------


def test_routing_input_char_limit_derives_from_the_model_window():
    from v3core.topic_v2 import _routing_input_char_limit

    assert _routing_input_char_limit(None) == 8192 - 512
    assert _routing_input_char_limit({}) == 8192 - 512
    assert _routing_input_char_limit({"max_input_tokens": 1000, "chunk_safety_margin": 200}) == 800
    # A pathological config must not collapse the budget to zero.
    assert _routing_input_char_limit({"max_input_tokens": 100, "chunk_safety_margin": 512}) == 256
    assert _routing_input_char_limit({"max_input_tokens": "nope", "chunk_safety_margin": "nope"}) == 8192 - 512


def test_routing_embed_fn_clamps_oversized_text(monkeypatch):
    import v3core.embedding as emb_mod

    from v3core.topic_v2 import make_routing_embed_fn

    seen: dict[str, int] = {}

    def _fake_call(text, embed_cfg, **kwargs):
        seen["len"] = len(text)
        return [0.25] * 8

    monkeypatch.setattr(emb_mod, "call_embedding", _fake_call)
    fn = make_routing_embed_fn(
        {"endpoint": "http://x", "model": "m", "max_input_tokens": 1000, "chunk_safety_margin": 200}
    )

    assert fn("字" * 5000) == [0.25] * 8
    assert seen["len"] == 800, "oversized text must be clamped to the model window"

    assert fn("short") == [0.25] * 8
    assert seen["len"] == 5, "short text must pass through untouched"


def test_phase1_budget_resolved_from_v3config():
    from v3core.config_model import from_legacy_dict
    from v3core.topic_v2 import make_gateway_llm_fn, resolve_phase1_max_tokens

    cfg = from_legacy_dict({"topic_v2": {"llm_max_tokens": 4200}})
    assert resolve_phase1_max_tokens(cfg) == 4200
    assert make_gateway_llm_fn(cfg, llm_cfg={"model": "m", "api_key": "k"}).max_tokens == 4200


def test_phase1_truncation_covers_responses_and_anthropic_and_output_tokens_details():
    from v3core.topic_v2 import GatewayLLMAdapter

    for finish_reason in ("length", "incomplete", "max_tokens"):
        class _TruncatedLLM:
            last_response_meta = {
                "finish_reason": finish_reason,
                "text_chars": 32,
                "completion_tokens": 8000,
                "reasoning_tokens": 0,
                "max_tokens": 8000,
            }

            def __call__(self, messages):
                return '{"action":"create","claim_text":"半截'

        consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=_TruncatedLLM())
        assert consolidator._distill_with_llm(4244, "问题", "答案", _utc(0), []) is None
        assert consolidator._last_llm_failure_kind == "transient", finish_reason
        assert consolidator._last_llm_failure_reason == "truncation", finish_reason

    class _ResponsesRes:
        ok = True
        text = '{"action":"skip"}'
        finish_reason = "completed"
        latency = 0.1
        adaptive_fallback_used = False
        usage = {
            "input_tokens": 10,
            "output_tokens": 20,
            "output_tokens_details": {"reasoning_tokens": 11},
        }

    adapter = GatewayLLMAdapter({"model": "m", "api_key": "k"}, max_tokens=2600)
    import v3core.llm_gateway as _gw

    original = _gw.invoke_simple
    try:
        _gw.invoke_simple = lambda *a, **k: _ResponsesRes()
        assert adapter([{"role": "user", "content": "x"}]) == '{"action":"skip"}'
    finally:
        _gw.invoke_simple = original
    assert adapter.last_response_meta["reasoning_tokens"] == 11


def test_phase1_persistent_truncation_dead_letters_after_bounded_retries(tmp_path: Path):
    rows = [
        (10, _utc(3), "问题10", "一直超预算的回答"),
        (11, _utc(2), "问题11", "采用 Kafka-V4。"),
        (20, _utc(1), "问题20", "临时 503 的问题"),
    ]

    class _TruncCur:
        def __init__(self):
            self._res = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            p = list(params or ())
            if (probe := topic_writer_probe(q, params, LEGACY_SCHEMA)) is not None:
                self._res = [probe]
                return
            if "from information_schema.tables" in q or "to_regclass" in q:
                self._res = [(0,)]
            elif "from qa_pairs" in q and "where id >" in q:
                wm, lim = int(p[0]), int(p[1])
                self._res = [r for r in rows if r[0] > wm][:lim]
            else:
                self._res = []

        def fetchall(self):
            return list(self._res)

        def fetchone(self):
            return self._res[0] if self._res else None

    class _TruncConn:
        autocommit = False

        def cursor(self):
            return _TruncCur()

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    class _TruncPg:
        def _connect(self):
            return _TruncConn()

    class _AlwaysTruncOr503LLM:
        def __init__(self):
            self.last_response_meta: dict = {}

        def __call__(self, messages: list[dict[str, str]]) -> str:
            content = messages[-1]["content"]
            if '"qa_id": 10' in content:
                self.last_response_meta = {
                    "finish_reason": "length",
                    "text_chars": 0,
                    "completion_tokens": 8000,
                    "reasoning_tokens": 8000,
                    "max_tokens": 8000,
                }
                return ""
            if '"qa_id": 20' in content:
                self.last_response_meta = {}
                raise RuntimeError("503 service unavailable")
            self.last_response_meta = {"finish_reason": "stop", "text_chars": 64}
            return json.dumps(
                {
                    "action": "create",
                    "topic_id": "",
                    "title": "消息队列",
                    "summary": "采用 Kafka-V4。",
                    "keywords": ["Kafka-V4"],
                    "update_type": "add",
                    "claim_text": "采用 Kafka-V4。",
                    "claim_kind": "decision",
                    "replaces_claim_ids": [],
                    "supersede_reason": "",
                    "confidence": 0.9,
                    "reason": "ok",
                },
                ensure_ascii=False,
            )

    state_dir = tmp_path / "trunc_dl_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "topic_v2_state.json").write_text(
        json.dumps({"last_qa_id": 9, "baseline_initialized": True}),
        encoding="utf-8",
    )

    pg = _TruncPg()
    llm = _AlwaysTruncOr503LLM()
    for _ in range(3):
        r = consolidate_pg_incremental(
            pg,
            embed_fn=_embed,
            llm_fn=llm,
            state_dir=state_dir,
            max_qa_failures=2,
            max_truncation_failures=4,
        )
        assert r["failed_qa_ids"] == [10]
        assert r["dead_letter_qa_ids"] == []
        assert r["new_last_qa_id"] == 9

    r4 = consolidate_pg_incremental(
        pg,
        embed_fn=_embed,
        llm_fn=llm,
        state_dir=state_dir,
        max_qa_failures=2,
        max_truncation_failures=4,
    )
    assert r4["newly_dead_lettered_qa_ids"] == [10]
    assert r4["dead_letter_qa_ids"] == [10]
    assert r4["new_last_qa_id"] == 10
    assert r4["failed_qa_ids"] == []

    for _ in range(5):
        r_after = consolidate_pg_incremental(
            pg,
            embed_fn=_embed,
            llm_fn=llm,
            state_dir=state_dir,
            max_qa_failures=2,
            max_truncation_failures=4,
        )
        assert r_after["new_last_qa_id"] == 11
        assert r_after["failed_qa_ids"] == [20]
        assert r_after["dead_letter_qa_ids"] == [10]
        assert r_after["newly_dead_lettered_qa_ids"] == []


def test_routing_input_char_limit_honors_explicit_zero_margin():
    from v3core.topic_v2 import _routing_input_char_limit

    assert _routing_input_char_limit({"max_input_tokens": 1000, "chunk_safety_margin": 0}) == 1000
    assert _routing_input_char_limit({"max_input_tokens": 1000, "chunk_safety_margin": -10}) == 1000
# ---------------------------------------------------------------------------
# action=skip 是权威字段：残留的 update_type（旧版 schema 的枚举里根本没有 "skip"）不该把
# 一条正常 QA 判成确定性失败。生产事故：qa 19756 在 2026-12-03 连着三次返回
# {"action":"skip","update_type":"add"}，三次都被判 deterministic，第三次之后永久死信。
# ---------------------------------------------------------------------------


def test_p1_skip_with_leftover_update_type_is_consumed_not_failed():
    def llm_skip_with_add(messages):
        payload = json.loads(messages[-1]["content"])
        if payload["qa_id"] == 10:
            return json.dumps(
                {
                    "action": "create",
                    "topic_title": "会话压缩窗口",
                    "update_type": "add",
                    "claim_text": "按 648 窗压缩",
                    "keywords": ["压缩"],
                }
            )
        # action 说 skip，却带了一个非 skip 的 update_type —— 自相矛盾但按 skip 消费
        return json.dumps({"action": "skip", "update_type": "add", "claim_text": "无关闲聊"})

    consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=llm_skip_with_add)
    qas = [
        {"id": 10, "timestamp": _utc(3), "question": "压缩窗口?", "answer": "按 648 窗压缩"},
        {"id": 11, "timestamp": _utc(2), "question": "在吗", "answer": "在"},
    ]
    _, report = consolidator.consolidate_qa_stream(qas)

    assert report.max_qa_id == 11, "skip 必须被消费掉，水位要推进"
    assert report.failed_qa_ids == (), f"skip 不该算失败: {report.failed_qa_ids}"
    assert report.deterministic_failed_qa_ids == ()


def test_p1_attach_without_update_type_is_still_a_failure():
    """放宽 skip 不等于放宽 attach：缺 update_type 的 attach 仍要重试，不能静默降级。"""

    def llm_missing_utype(messages):
        payload = json.loads(messages[-1]["content"])
        if payload["qa_id"] == 10:
            return json.dumps(
                {"action": "create", "topic_title": "部署", "update_type": "add", "claim_text": "蓝绿部署"}
            )
        return json.dumps(
            {"action": "attach", "target_topic_id": payload["candidate_topics"][0]["topic_id"], "claim_text": "回滚到 v1"}
        )

    consolidator = TopicConsolidatorV2(embed_fn=_embed, llm_fn=llm_missing_utype)
    qas = [
        {"id": 10, "timestamp": _utc(3), "question": "部署方式?", "answer": "蓝绿部署"},
        {"id": 11, "timestamp": _utc(2), "question": "怎么回滚?", "answer": "回滚到 v1"},
    ]
    _, report = consolidator.consolidate_qa_stream(qas)

    assert report.max_qa_id == 10
    assert report.failed_qa_ids == (11,)


def test_topic_v2_inspect_and_health_snapshot_surface_dead_letters_and_worker_state(tmp_path: Path):
    import v3core
    from v3core.config_model import from_legacy_dict
    from v3core.topic_v2 import get_topic_v2_health_snapshot, inspect_dossiers_summary

    state_dir = tmp_path / "tv2_obs"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "topic_v2_state.json").write_text(
        json.dumps(
            {
                "last_qa_id": 42,
                "updated_at": "2026-12-05T00:00:00Z",
                "failed_qa_ids": [43],
                "reprocess_qa_ids": [12],
                "dead_letter_qa_ids": [7, 9],
                "qa_failure_counts": {"43": 2},
                "qa_truncation_counts": {"44": 3},
            }
        ),
        encoding="utf-8",
    )

    summary = inspect_dossiers_summary(state_dir)
    assert summary["last_qa_id"] == 42
    assert summary["claims_store"] == "local_only"
    assert summary["dead_letter_qa_ids"] == [7, 9]
    assert summary["failed_qa_ids"] == [43]
    assert summary["reprocess_qa_ids"] == [12]
    assert summary["qa_failure_counts"] == {"43": 2}
    assert summary["qa_truncation_counts"] == {"44": 3}

    cfg_on = from_legacy_dict({"basePath": str(state_dir)})
    snap_deg = get_topic_v2_health_snapshot(cfg_on, state_dir=state_dir)
    assert snap_deg["enabled"] is True
    assert snap_deg["status"] == "degraded"
    assert snap_deg["dead_letter_count"] == 2
    assert snap_deg["dead_letter_qa_ids"] == [7, 9]

    core = v3core.V3Core.__new__(v3core.V3Core)
    core._config = cfg_on
    core._pg = None
    core._topic_v2_paused_reason = "recovery_budget_exhausted"
    core._topic_v2_pending_recovery = False
    snap_paused = core.get_topic_v2_status()
    assert snap_paused["status"] == "paused"
    assert snap_paused["worker"]["paused"] is True
    assert snap_paused["worker"]["paused_reason"] == "recovery_budget_exhausted"

    cfg_off = from_legacy_dict({"basePath": str(state_dir), "prefetch": {"topic_v2_mode": False}})
    snap_off = get_topic_v2_health_snapshot(cfg_off, state_dir=state_dir)
    assert snap_off["enabled"] is False
    assert snap_off["status"] == "disabled"

    clean_dir = tmp_path / "tv2_clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    (clean_dir / "topic_v2_state.json").write_text(json.dumps({"last_qa_id": 10}), encoding="utf-8")
    snap_ok = get_topic_v2_health_snapshot(from_legacy_dict({"basePath": str(clean_dir)}), state_dir=clean_dir)
    assert snap_ok["status"] == "ok"


def test_topic_v2_retry_dead_letter_qas_and_cli(tmp_path: Path, capsys):
    from v3core.topic_v2 import main as tv2_main, retry_dead_letter_qas

    state_dir = tmp_path / "tv2_retry"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "topic_v2_state.json").write_text(
        json.dumps(
            {
                "last_qa_id": 50,
                "baseline_initialized": True,
                "failed_qa_ids": [10],
                "reprocess_qa_ids": [5],
                "dead_letter_qa_ids": [10, 20],
                "qa_failure_counts": {"10": 3, "20": 1},
                "qa_truncation_counts": {"20": 6},
            }
        ),
        encoding="utf-8",
    )

    dry = retry_dead_letter_qas(None, state_dir, [10, 999], dry_run=True)
    assert dry["dry_run"] is True
    assert dry["retried_qa_ids"] == [10]
    assert dry["not_in_dead_letter"] == [999]
    assert dry["remaining_dead_letter_qa_ids"] == [10, 20]

    assert tv2_main(["--inspect-dead-letters", "--state-dir", str(state_dir), "--json"]) == 0
    out_inspect = json.loads(capsys.readouterr().out)
    assert out_inspect["dead_letter_qa_ids"] == [10, 20]

    assert tv2_main(["--retry-dead-letter", "10", "--state-dir", str(state_dir), "--json"]) == 0
    out_retry = json.loads(capsys.readouterr().out)
    assert out_retry["retried_qa_ids"] == [10]
    assert out_retry["remaining_dead_letter_qa_ids"] == [20]
    assert out_retry["reprocess_qa_ids"] == [5, 10]

    persisted = json.loads((state_dir / "topic_v2_state.json").read_text(encoding="utf-8"))
    assert persisted["dead_letter_qa_ids"] == [20]
    assert persisted["reprocess_qa_ids"] == [5, 10]
    assert "10" not in persisted["qa_failure_counts"]

    all_res = retry_dead_letter_qas(None, state_dir, all_dead_letters=True)
    assert all_res["retried_qa_ids"] == [20]
    assert all_res["remaining_dead_letter_qa_ids"] == []
    assert all_res["reprocess_qa_ids"] == [5, 10, 20]


def test_v3_topic_maintain_resets_paused_worker_on_success(tmp_path: Path):
    import v3core
    from v3core.config_model import from_legacy_dict
    from v3core.tools.topic_maintain_tool import handle_v3_topic_maintain

    class _MinCur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if (probe := topic_writer_probe(q, params, LEGACY_SCHEMA)) is not None:
                self._rows = [probe]
                return
            self._rows = []

        def fetchall(self):
            return []

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _MinConn:
        def cursor(self):
            return _MinCur()

        def commit(self):
            pass

    class _MinPool:
        @contextlib.contextmanager
        def lease(self, timeout=10.0):
            yield SimpleNamespace(connection=_MinConn())

    core = v3core.V3Core.__new__(v3core.V3Core)
    core._config = from_legacy_dict(
        {"basePath": str(tmp_path), "storage": {"embed": {"endpoint": "http://fake", "model": "m"}}}
    )
    core._topic_v2_wake = threading.Event()

    # 1) reset_worker=False must NOT clear paused state, and must not wake a paused worker.
    core._topic_v2_paused_reason = "recovery_budget_exhausted"
    core._topic_v2_pending_recovery = True
    core._topic_v2_recovery_reset = False
    raw_no_reset = handle_v3_topic_maintain(
        {"dry_run": False, "reset_worker": False},
        core=core,
        pool=_MinPool(),
        embed_fn=_embed,
        llm_fn=None,
    )
    res_no_reset = json.loads(raw_no_reset)
    assert res_no_reset["engine"] == "topic_v2"
    assert res_no_reset["worker_recovery_reset"] is False
    assert res_no_reset["worker_woken"] is False
    assert core._topic_v2_paused_reason == "recovery_budget_exhausted"
    assert core._topic_v2_wake.is_set() is False

    # 2) reset_worker=False on a non-paused worker wakes it without claiming recovery_reset.
    core._topic_v2_paused_reason = ""
    core._topic_v2_pending_recovery = False
    raw_wake_only = handle_v3_topic_maintain(
        {"dry_run": False, "reset_worker": False},
        core=core,
        pool=_MinPool(),
        embed_fn=_embed,
        llm_fn=None,
    )
    res_wake_only = json.loads(raw_wake_only)
    assert res_wake_only["worker_recovery_reset"] is False
    assert res_wake_only["worker_woken"] is True
    assert core._topic_v2_wake.is_set() is True

    # 3) reset_worker=True explicitly resets paused state AND wakes with wake=True.
    core._topic_v2_wake.clear()
    core._topic_v2_paused_reason = "recovery_budget_exhausted"
    core._topic_v2_pending_recovery = True
    core._topic_v2_recovery_reset = False
    raw = handle_v3_topic_maintain(
        {"dry_run": False, "reset_worker": True},
        core=core,
        pool=_MinPool(),
        embed_fn=_embed,
        llm_fn=None,
    )
    res = json.loads(raw)
    assert res["engine"] == "topic_v2"
    assert res["worker_recovery_reset"] is True
    assert res["worker_woken"] is True
    assert core._topic_v2_paused_reason == ""
    assert core._topic_v2_pending_recovery is False
    assert core._topic_v2_recovery_reset is True
    assert core._topic_v2_wake.is_set() is True


def test_topic_v2_health_snapshot_stale_backlog_degrades(tmp_path: Path):
    from datetime import datetime, timezone
    from v3core.topic_v2 import get_topic_v2_health_snapshot

    state_dir = tmp_path / "tv2_stale"
    state_dir.mkdir(parents=True, exist_ok=True)
    now_dt = datetime(2026, 12, 6, 8, 0, 0, tzinfo=timezone.utc)
    oldest_dt = datetime(2026, 12, 6, 7, 40, 0, tzinfo=timezone.utc)  # 20 min ago

    class _Cur:
        def __init__(self, state_ref):
            self._s = state_ref
            self._row = None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if "to_regclass('public.topic_claims')" in q:
                self._row = ("topic_claims", "topic_claim_evidence")
            elif "to_regclass('public.topic_v2_state')" in q:
                self._row = ("topic_v2_state",)
            elif "from public.topic_v2_state" in q:
                self._row = (10, [], [], [], now_dt)
            elif "max(id)" in q:
                self._row = (11,)
            elif "count(*)" in q and "min(" in q:
                self._row = (1, self._s["oldest"])
            else:
                self._row = (0,)

        def fetchone(self):
            return self._row

    class _Conn:
        autocommit = True

        def __init__(self, state_ref):
            self._s = state_ref

        def cursor(self):
            return _Cur(self._s)

    class _Pool:
        def __init__(self, state_ref):
            self._s = state_ref

        @contextlib.contextmanager
        def lease(self, timeout=10.0):
            yield SimpleNamespace(connection=_Conn(self._s))

    pg_state = {"oldest": oldest_dt}
    pg = _Pool(pg_state)
    snap_stale = get_topic_v2_health_snapshot(
        {"basePath": str(state_dir)}, pg=pg, state_dir=state_dir, now=now_dt
    )
    assert snap_stale["status"] == "degraded"
    assert snap_stale["stale_backlog"] is True
    assert snap_stale["backlog"] == 1
    assert snap_stale["backlog_age_s"] == 1200.0
    assert "stale_backlog" in snap_stale["degraded_reasons"]

    # Custom threshold > 20 min keeps it ok.
    snap_custom = get_topic_v2_health_snapshot(
        {"basePath": str(state_dir), "topic_v2": {"backlog_stale_minutes": 30}},
        pg=pg,
        state_dir=state_dir,
        now=now_dt,
    )
    assert snap_custom["status"] == "ok"
    assert snap_custom["stale_backlog"] is False

    # Recent backlog (5 min ago) keeps default 15 min threshold ok.
    pg_state["oldest"] = datetime(2026, 12, 6, 7, 55, 0, tzinfo=timezone.utc)
    snap_fresh = get_topic_v2_health_snapshot(
        {"basePath": str(state_dir)}, pg=pg, state_dir=state_dir, now=now_dt
    )
    assert snap_fresh["status"] == "ok"
    assert snap_fresh["stale_backlog"] is False
    assert snap_fresh["backlog_age_s"] == 300.0


def test_topic_v2_worker_fallback_poll_wakes_without_event(tmp_path: Path):
    import v3core
    from v3core.config_model import from_legacy_dict

    core = v3core.V3Core.__new__(v3core.V3Core)
    core._config = from_legacy_dict(
        {"basePath": str(tmp_path), "prefetch": {"topic_v2_mode": True}}
    )
    core._topic_v2_poll_interval_s = 0.03
    core._topic_v2_retry_base_s = 0.01

    pending_calls = {"n": 0}
    consolidate_done = threading.Event()
    consolidate_calls = {"n": 0}

    def _fake_pending():
        pending_calls["n"] += 1
        return pending_calls["n"] == 1

    def _fake_consolidate(**kwargs):
        consolidate_calls["n"] += 1
        consolidate_done.set()
        return {"processed_qas": 1, "failed_qa_ids": []}

    core._has_topic_v2_pending_work = _fake_pending
    core.consolidate_topics_v2 = _fake_consolidate
    core._ensure_topic_v2_worker()
    try:
        assert consolidate_done.wait(timeout=2.0), "fallback poll should wake worker without wake_ev.set()"
        assert consolidate_calls["n"] == 1
        assert core.wait_topic_v2_idle(timeout=1.0)
    finally:
        core._stop_topic_v2_worker(timeout=1.0)


def test_flush_pending_qa_wakes_topic_v2_worker(tmp_path: Path):
    import v3core
    from v3core.config_model import from_legacy_dict

    core = v3core.V3Core.__new__(v3core.V3Core)
    core._config = from_legacy_dict(
        {"basePath": str(tmp_path), "prefetch": {"topic_v2_mode": True}}
    )
    core._core_fenced = False
    core._topic_v2_baseline_checked = True
    core._qa_durability_lock = threading.RLock()
    core._topic_v2_wake = threading.Event()

    class _Cur:
        def __init__(self):
            self._row = None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            self._row = None

        def fetchone(self):
            return self._row

    class _Conn:
        def cursor(self):
            return _Cur()

        def commit(self):
            pass

        def rollback(self):
            pass

    class _Pg:
        def is_connected(self):
            return True

        def _connect(self):
            return _Conn()

        @contextlib.contextmanager
        def lease(self, timeout=10.0):
            yield SimpleNamespace(connection=_Conn())

    core._pg_pool = _Pg()
    core._pg = core._pg_pool
    core.schema_status = lambda: None
    core._schema_readiness = lambda conn: None
    core._ack_qa_pending = lambda *a, **kw: None
    core._mark_qa_embedding_started = lambda *a, **kw: None
    core._mark_qa_embedding_failure = lambda *a, **kw: None

    # Empty answer should NOT wake worker.
    core._flush_pending_qa("s1", {"q": "hello", "a": "", "q_turn": 1, "q_msg_id": "m1"})
    assert core._topic_v2_wake.is_set() is False

    # Completed QA insert should wake worker immediately.
    core._flush_pending_qa("s1", {"q": "hello", "a": "world", "q_turn": 2, "q_msg_id": "m2"})
    assert core._topic_v2_wake.is_set() is True


def test_retry_dead_letter_qas_wakes_core_and_cli_run_now(tmp_path: Path, monkeypatch, capsys):
    from v3core.topic_v2 import main as tv2_main, retry_dead_letter_qas

    state_dir = tmp_path / "tv2_wake_retry"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "topic_v2_state.json").write_text(
        json.dumps(
            {
                "last_qa_id": 50,
                "baseline_initialized": True,
                "failed_qa_ids": [],
                "reprocess_qa_ids": [],
                "dead_letter_qa_ids": [10, 20],
            }
        ),
        encoding="utf-8",
    )

    core_stub = SimpleNamespace(
        _topic_v2_paused_reason="recovery_budget_exhausted",
        _reset_calls=[],
    )

    def _reset(*, wake=False):
        core_stub._reset_calls.append(wake)
        core_stub._topic_v2_paused_reason = ""
        return True

    core_stub.reset_topic_v2_worker_recovery = _reset
    res = retry_dead_letter_qas(None, state_dir, [10], core=core_stub, wake=True)
    assert res["retried_qa_ids"] == [10]
    assert res["worker_woken"] is True
    assert core_stub._reset_calls == [True]

    called = {"consolidate": 0}
    monkeypatch.setattr("v3core.config.resolve_config", lambda: SimpleNamespace(pg={"host": "h"}, embed={"endpoint": "http://e", "model": "m"}))
    monkeypatch.setattr("v3core.embedding.safe_embed_cfg", lambda cfg: {"endpoint": "http://e", "model": "m", "_fingerprint": "fp"})
    monkeypatch.setattr("v3core.pg_store.PgEmbedStore", lambda cfg: object())
    monkeypatch.setattr("v3core.topic_v2.make_routing_embed_fn", lambda cfg: _embed)
    monkeypatch.setattr("v3core.topic_v2.make_gateway_llm_fn", lambda cfg: None)

    def _fake_consolidate(pg, **kw):
        called["consolidate"] += 1
        return {"processed_qas": 1, "reprocessed_qa_ids": [20], "new_last_qa_id": 50}

    monkeypatch.setattr("v3core.topic_v2.consolidate_pg_incremental", _fake_consolidate)
    rc = tv2_main(["--retry-dead-letter", "20", "--run-now", "--state-dir", str(state_dir), "--json"])
    assert rc == 0
    assert called["consolidate"] == 1
    out = json.loads(capsys.readouterr().out)
    assert out["retried_qa_ids"] == [20]
    assert out["consolidation"]["reprocessed_qa_ids"] == [20]


def test_v3_topic_correct_pg_edit_correct_claim_merge_create_delete(tmp_path: Path):
    from v3core.tools.topic_correct import handle_v3_topic_correct

    topics_db: dict[str, dict] = {}
    claims_db: dict[str, dict] = {}
    ev_db: list[tuple[str, str, int, str]] = []
    entries_db: list[dict] = []
    invalidations = {"n": 0}

    class _Cur:
        def __init__(self):
            self._one = None
            self._many = []
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            sl = s.lower()
            p = tuple(params or ())
            self._one = None
            self._many = []
            self.rowcount = 0
            if (probe := topic_writer_probe(sl, params, CLAIMS_SCHEMA)) is not None:
                self._one = probe
                return
            if s in ("BEGIN", "COMMIT", "ROLLBACK"):
                return
            if "select to_regclass(%s)" in sl:
                self._one = (p[0],)
                return
            if sl.startswith("select ") and "from public.topics where topic_id = %s" in sl:
                row = topics_db.get(p[0])
                if row:
                    if "select title from public.topics" in sl:
                        self._one = (row["title"],)
                    elif "select title, summary, body, keywords, status from public.topics" in sl:
                        self._one = (row["title"], row["summary"], row["body"], row["keywords"], row["status"])
                    elif "select title, summary, body, keywords from public.topics" in sl:
                        self._one = (row["title"], row["summary"], row["body"], row["keywords"])
                    elif "select topic_id, title, summary, body, keywords, status from public.topics" in sl:
                        self._one = (row["topic_id"], row["title"], row["summary"], row["body"], row["keywords"], row["status"])
                    else:
                        self._one = (row["topic_id"], row["title"], row["summary"], row["body"], row["keywords"])
                return
            if "from public.topic_claims" in sl and "where topic_id = any(%s)" in sl:
                tids = set(p[0])
                self._many = [
                    (c["claim_id"], c["topic_id"], c["claim_text"], c["kind"], c["status"],
                     c["replaced_by_claim_id"], c["supersede_reason"], c["updated_at"], c["superseded_at"])
                    for c in claims_db.values()
                    if c["topic_id"] in tids
                ]
                return
            if "from public.topic_claim_evidence" in sl and "where topic_id = any(%s)" in sl:
                tids = set(p[0])
                self._many = [(cid, qid, rel) for (cid, tid, qid, rel) in ev_db if tid in tids and rel == "supports"]
                return
            if sl.startswith("insert into public.topics"):
                tid, title, summary, body, kw, status, fp, emb_str = p
                prev = topics_db.get(tid, {})
                topics_db[tid] = {
                    "topic_id": tid, "title": title, "summary": summary, "body": body,
                    "keywords": list(kw), "status": status,
                    "embed_model": fp or prev.get("embed_model", ""),
                    "embedding": emb_str if emb_str is not None else prev.get("embedding"),
                }
                self.rowcount = 1
                return
            if sl.startswith("insert into public.topic_claims"):
                if "values (%s, %s, %s, %s, 'active'" in sl:
                    cid, tid, ctext, ckind, _upd = p
                    claims_db[cid] = {
                        "claim_id": cid, "topic_id": tid, "claim_text": ctext, "kind": ckind,
                        "status": "active", "replaced_by_claim_id": "", "supersede_reason": "",
                        "updated_at": "2026-12-06T00:00:00Z", "superseded_at": None,
                    }
                else:
                    cid, tid, ctext, ckind, rep_by, reason, _u, _s = p
                    claims_db[cid] = {
                        "claim_id": cid, "topic_id": tid, "claim_text": ctext, "kind": ckind,
                        "status": "superseded", "replaced_by_claim_id": rep_by, "supersede_reason": reason,
                        "updated_at": "2026-12-06T00:00:00Z", "superseded_at": "2026-12-06T00:00:00Z",
                    }
                self.rowcount = 1
                return
            if sl.startswith("insert into public.topic_claim_evidence"):
                cid, tid, qid = p
                rel = "supersedes" if "'supersedes'" in sl else "supports"
                tup = (cid, tid, qid, rel)
                if tup not in ev_db:
                    ev_db.append(tup)
                return
            if "select coalesce(max(seq), 0) from public.topic_entries" in sl:
                seqs = [e["seq"] for e in entries_db if e["topic_id"] == p[0]]
                self._one = (max(seqs) if seqs else 0,)
                return
            if sl.startswith("insert into public.topic_entries"):
                entries_db.append({"topic_id": p[0], "seq": p[1], "question": p[4], "answer": p[5]})
                return
            if "select count(*) from public.topic_entries" in sl:
                self._one = (sum(1 for e in entries_db if e["topic_id"] == p[0]),)
                return
            if sl.startswith("update public.topic_entries set topic_id"):
                for e in entries_db:
                    if e["topic_id"] == p[1]:
                        e["topic_id"] = p[0]
                return
            if sl.startswith("update public.topic_claims set topic_id"):
                for c in claims_db.values():
                    if c["topic_id"] == p[1]:
                        c["topic_id"] = p[0]
                return
            if sl.startswith("delete from public.topic_claim_evidence e"):
                return
            if sl.startswith("update public.topic_claim_evidence set topic_id"):
                ev_db[:] = [(cid, p[0] if tid == p[1] else tid, qid, rel) for (cid, tid, qid, rel) in ev_db]
                return
            if sl.startswith("delete from public.topic_entries"):
                entries_db[:] = [e for e in entries_db if e["topic_id"] != p[0]]
                return
            if sl.startswith("delete from public.topic_claim_evidence"):
                ev_db[:] = [e for e in ev_db if e[1] != p[0]]
                return
            if sl.startswith("delete from public.topic_claims"):
                for k in [k for k, v in claims_db.items() if v["topic_id"] == p[0]]:
                    del claims_db[k]
                return
            if sl.startswith("delete from public.topics"):
                topics_db.pop(p[0], None)
                return

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    class _Conn:
        autocommit = True

        def cursor(self):
            return _Cur()

    class _Pool:
        @contextlib.contextmanager
        def lease(self, timeout=10.0):
            yield SimpleNamespace(connection=_Conn())

    cfg = {"basePath": str(tmp_path)}
    core = SimpleNamespace(_notify_topic_recall_invalidation=lambda: invalidations.__setitem__("n", invalidations["n"] + 1))
    pool = _Pool()

    # 1. Create
    r_create = json.loads(handle_v3_topic_correct(
        {"action": "create", "title": "部署策略", "summary": "使用 Docker Compose", "body": "默认使用 Docker Compose 部署"},
        pool=pool, core=core, effective_config=cfg, embed_fn=_embed, embed_model="fp1", runtime_context=True,
    ))
    assert r_create["success"] is True and r_create["engine"] == "pg_topic_v2"
    tid = r_create["topic_id"]
    assert tid in topics_db and invalidations["n"] == 1

    # 2. Edit body preserving <!-- topic_v2:... --> header
    r_edit = json.loads(handle_v3_topic_correct(
        {"action": "edit", "topic_id": tid, "field": "body", "new_content": "改用 Compose V2"},
        pool=pool, core=core, effective_config=cfg, embed_fn=_embed, embed_model="fp1", runtime_context=True,
    ))
    assert r_edit["success"] is True
    assert "<!-- topic_v2:" in topics_db[tid]["body"]
    assert "改用 Compose V2" in topics_db[tid]["body"]

    # 3. correct_claim supersedes active claim and writes replacement
    r_corr = json.loads(handle_v3_topic_correct(
        {"action": "correct_claim", "topic_id": tid, "old_claim_text": "Docker Compose",
         "new_claim_text": "生产环境改用 Kubernetes", "reason": "架构升级"},
        pool=pool, core=core, effective_config=cfg, embed_fn=_embed, embed_model="fp1", runtime_context=True,
    ))
    assert r_corr["success"] is True
    assert claims_db[r_corr["superseded_claim_id"]]["status"] == "superseded"
    assert claims_db[r_corr["new_claim_id"]]["status"] == "active"
    assert "Kubernetes" in topics_db[tid]["body"]

    # 4. Create second topic, merge into first, then delete
    r_src = json.loads(handle_v3_topic_correct(
        {"action": "create", "title": "旧容器", "summary": "Swarm", "body": "旧 Swarm 方案"},
        pool=pool, core=core, effective_config=cfg, embed_fn=_embed, embed_model="fp1", runtime_context=True,
    ))
    src_tid = r_src["topic_id"]
    r_merge = json.loads(handle_v3_topic_correct(
        {"action": "merge", "topic_id": tid, "source_topic_id": src_tid},
        pool=pool, core=core, effective_config=cfg, embed_fn=_embed, embed_model="fp1", runtime_context=True,
    ))
    assert r_merge["success"] is True and src_tid not in topics_db
    r_del = json.loads(handle_v3_topic_correct(
        {"action": "delete", "topic_id": tid},
        pool=pool, core=core, effective_config=cfg, runtime_context=True,
    ))
    assert r_del["success"] is True and tid not in topics_db


def test_assistant_delivery_write_embeds_and_vector_candidates_recall(monkeypatch):
    from v3core.assistant_delivery import DeliveryGroup, vector_delivery_candidates, write_delivery
    from v3core.embed_failures import EmbedOutcome, EmbedOutcomeStatus

    store_rows: dict[str, dict] = {}
    embed_calls: list[str] = []

    class _Cur:
        def __init__(self):
            self._one = None
            self._many = []
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            sl = " ".join(str(sql).split()).lower()
            p = tuple(params or ())
            self._one = None
            self._many = []
            self.rowcount = 0
            if sl.startswith("insert into assistant_deliveries"):
                sid = p[0]
                if sid in store_rows:
                    self.rowcount = 0
                else:
                    store_rows[sid] = {
                        "source_id": sid, "host": p[1], "session_id": p[2],
                        "trigger_event_id": p[3], "trigger_kind": p[4],
                        "content": p[5], "event_ids": p[6], "started_at": p[7],
                        "embedding": None, "embed_model": "",
                    }
                    self.rowcount = 1
            elif "from assistant_deliveries where source_id=%s for update" in sl:
                r = store_rows.get(p[0])
                if r:
                    self._one = (r["host"], r["session_id"], r["trigger_event_id"],
                                 r["trigger_kind"], r["content"], r["event_ids"], r["started_at"])
            elif sl.startswith("update assistant_deliveries set embedding="):
                r = store_rows.get(p[2])
                if r:
                    r["embedding"] = p[0]
                    r["embed_model"] = p[1]
                    self.rowcount = 1
            elif "from public.assistant_deliveries" in sl and "embedding <=>" in sl:
                self._many = [
                    (r["source_id"], r["trigger_kind"], r["content"], "2026-12-06T00:00:00Z", 0.88)
                    for r in store_rows.values() if r["embedding"] is not None
                ]

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    class _Conn:
        def cursor(self):
            return _Cur()

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    class _Pg:
        def _connect(self):
            return _Conn()

    def _fake_embed_for_write(text, embed_cfg, **kw):
        embed_calls.append(text)
        return EmbedOutcome(
            status=EmbedOutcomeStatus.OK,
            vector=[0.6, 0.8],
            error_class="",
            retryable=False,
            marker_recorded=False,
        )

    monkeypatch.setattr("v3core.embed_failures.embed_for_write", _fake_embed_for_write)
    grp = DeliveryGroup(
        trigger_event_id="ev1",
        trigger_kind="ASYNC_BOUNDARY",
        host="h1",
        session_id="s1",
        event_ids=["a1"],
        segments=[("a1", "定时任务已完成每日巡检")],
        content="定时任务已完成每日巡检",
    )
    ecfg = {"endpoint": "http://fake", "model": "bge", "_fingerprint": "fp-bge"}
    assert write_delivery(_Pg(), grp, strict=True, embed_cfg=ecfg) is True
    assert len(embed_calls) == 1
    assert store_rows[grp.source_id]["embedding"] is not None
    assert store_rows[grp.source_id]["embed_model"] == "fp-bge"

    # Idempotent replay must NOT re-embed.
    assert write_delivery(_Pg(), grp, strict=True, embed_cfg=ecfg) is True
    assert len(embed_calls) == 1

    cur = _Cur()
    hits = vector_delivery_candidates(cur, "[0.6,0.8]", limit=5, min_cosine=0.35)
    assert len(hits) == 1
    assert hits[0]["source_id"] == grp.source_id
    assert hits[0]["cosine"] == 0.88


def test_v441_delivery_backfill_and_v3_health_visibility(tmp_path, monkeypatch):
    from v3core.assistant_delivery import backfill_delivery_embeddings
    from v3core.embed_failures import EmbedOutcome, EmbedOutcomeStatus
    from v3core.tools.health import handle_v3_health

    rows = [
        {"id": 1, "source_id": "delivery/h1/s1/e1", "content": "  第一条交付结果  ", "embedding": None, "embed_model": ""},
        {"id": 2, "source_id": "delivery/h1/s1/e2", "content": "第二条交付结果", "embedding": "[0.1,0.2]", "embed_model": "old-fp"},
    ]
    resolved_markers: list[tuple[str, str]] = []

    class _Cur:
        def __init__(self):
            self._one = None
            self._many = []
            self.description = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            sl = " ".join(str(sql).split()).lower()
            p = params or ()
            self._one = None
            self._many = []
            self.description = []
            if "from public.assistant_deliveries t" in sl:
                exp = p["expected_model"]
                if "embed_model" in sl and "<>" in sl:
                    matched = [r for r in rows if r["embedding"] is None or (r["embed_model"] or "") != exp]
                else:
                    matched = [r for r in rows if r["embedding"] is None]
                if "for update skip locked" in sl:
                    hit = next((r for r in matched if r["id"] == p["pk"]), None)
                    if hit is not None:
                        self._one = (hit["content"], hit["source_id"])
                else:
                    cols = ("id", "source_id", "content", "embedding", "embed_model")
                    self.description = [(c,) for c in (*cols, "_marker_id")]
                    after_key = p["after_key"]
                    if after_key is not None:
                        matched = [r for r in matched if r["id"] > after_key]
                    self._many = [
                        tuple(r[c] for c in cols) + (r["source_id"],) for r in matched[:p["limit"]]
                    ]
            elif sl.startswith("update public.assistant_deliveries set embedding="):
                vec_str, fp, pk = p
                for r in rows:
                    if r["id"] == pk:
                        r["embedding"] = vec_str
                        r["embed_model"] = fp
            elif "select to_regclass('public.assistant_deliveries')" in sl:
                self._one = ("assistant_deliveries",)
            elif "from public.assistant_deliveries" in sl and "filter" in sl:
                tot = len(rows)
                emb = sum(1 for r in rows if r["embedding"] is not None)
                miss = sum(1 for r in rows if r["embedding"] is None and r["content"].strip())
                self._one = (tot, emb, miss)
            elif "from public.assistant_deliveries" in sl and "group by 1" in sl:
                dist: dict[str, int] = {}
                for r in rows:
                    if r["embedding"] is not None:
                        k = r["embed_model"] or ""
                        dist[k] = dist.get(k, 0) + 1
                self._many = list(dist.items())

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

        def close(self):
            pass

    class _Conn:
        def cursor(self):
            return _Cur()

        def commit(self):
            pass

        def rollback(self):
            pass

        def close(self):
            pass

    class _Pg:
        def is_connected(self):
            return True

        def _connect(self):
            return _Conn()

        @contextlib.contextmanager
        def lease(self, timeout=10.0):
            yield SimpleNamespace(connection=_Conn())

    monkeypatch.setattr(
        "v3core.embed_failures.embed_for_write",
        lambda txt, cfg, **kw: EmbedOutcome(
            status=EmbedOutcomeStatus.OK,
            vector=[0.6, 0.8],
            error_class="",
            retryable=False,
            marker_recorded=False,
            model_fingerprint=cfg.get("_fingerprint", ""),
        ),
    )
    monkeypatch.setattr(
        "v3core.embed_failures.resolve_embedding_failures_for_entity",
        lambda conn, *, entity_table, entity_id: resolved_markers.append((entity_table, entity_id)),
    )

    from v3core.embedding import safe_embed_cfg
    cfg = {"basePath": str(tmp_path), "storage": {"embed": {"endpoint": "http://fake", "model": "bge-m3", "dim": 1024}}}
    fp_new = safe_embed_cfg(cfg)["_fingerprint"]
    ecfg = {"endpoint": "http://fake", "model": "bge-m3", "_fingerprint": fp_new}
    # Dry-run selects NULL row without mutating
    dry = backfill_delivery_embeddings(_Pg(), ecfg, apply=False)
    assert dry["selected"] == 1 and dry["repaired"] == 0
    assert rows[0]["embedding"] is None

    # Apply repairs NULL row and resolves failure marker keyed by source_id
    res1 = backfill_delivery_embeddings(_Pg(), ecfg, apply=True)
    assert res1["selected"] == 1 and res1["repaired"] == 1
    assert rows[0]["embed_model"] == fp_new
    assert ("assistant_deliveries", "delivery/h1/s1/e1") in resolved_markers

    # Re-embed mismatched repairs old-fp row
    res2 = backfill_delivery_embeddings(_Pg(), ecfg, apply=True, reembed_mismatched=True)
    assert res2["selected"] == 1 and res2["repaired"] == 1
    assert rows[1]["embed_model"] == fp_new

    # v3_health check #15 reports ok once all rows embedded with matching fingerprint
    from v3core.tools import health as health_mod
    monkeypatch.setattr(health_mod, "_prefetch_self_check", lambda *a, **k: {"working": True, "hit_count": 0})
    monkeypatch.setattr(health_mod, "_read_observer_state", lambda cfg: {"last_qa_id": 0})
    monkeypatch.setattr("v3core.llmstatus.build_llm_check", lambda cfg: {"degraded": False})
    monkeypatch.setattr("v3core.topic_v2.get_topic_v2_health_snapshot", lambda *a, **k: {"status": "ok"})
    # Ensure check #15 runs cleanly via a minimal cursor wrapper for earlier health queries
    class _HealthCur(_Cur):
        def execute(self, sql, params=None):
            sl = " ".join(str(sql).split()).lower()
            super().execute(sql, params)
            if self._one is None and not self._many:
                if "count(*)" in sl and "from topics" in sl:
                    self._one = (0,)
                elif "count(*)" in sl:
                    self._one = (0,)
                elif "group by 1" in sl and "from topics" in sl:
                    self._many = []
    class _HealthConn(_Conn):
        def cursor(self):
            return _HealthCur()
    class _HealthLease:
        def __init__(self):
            self.connection = _HealthConn()
        def __enter__(self):
            return self.connection
        def __exit__(self, *a):
            return False
        def close(self):
            pass
        def cursor(self):
            return self.connection.cursor()
        def rollback(self):
            pass
    class _HealthPg(_Pg):
        def _connect(self):
            return _HealthConn()
        def lease(self, timeout=10.0):
            return _HealthLease()

    h_out = json.loads(handle_v3_health({}, pool=_HealthPg(), effective_config=cfg))
    assert h_out["checks"]["assistant_deliveries"]["status"] == "ok"
    assert h_out["checks"]["assistant_deliveries"]["missing_embedding"] == 0
    assert h_out["checks"]["assistant_deliveries"]["mismatched_model"] == 0


def test_v450_topic_claims_effective_at_and_timeline_query(tmp_path):
    from v3core.tools.api_get import handle_v3_get
    from v3core.tools.topic_correct import handle_v3_topic_correct
    from v3core.topic_v2 import (
        SupersededClaim,
        TopicClaim,
        TopicDossier,
        _load_dossiers_from_pg_claims,
        _sync_dossiers_to_pg_claims,
        query_topic_claims_timeline,
    )

    # 1. Dataclass round-trip + PG sync/load when effective_at column exists
    d = TopicDossier(
        topic_id="t_eff_1",
        title="部署演进",
        summary="v2",
        current_claims=[
            TopicClaim(
                claim_id="c2", text="生产改用 K8s", kind="decision",
                evidence_qa_ids=[2], updated_at="2026-02-01T00:00:00+00:00",
                effective_at="2026-02-10T00:00:00+00:00",
            )
        ],
        superseded_claims=[
            SupersededClaim(
                text="使用 Docker Compose", replaced_by_claim_id="c2", reason="扩容",
                superseded_at="2026-02-01T00:00:00+00:00", evidence_qa_ids=[1],
                claim_id="c1", kind="decision", effective_at="2026-01-01T00:00:00+00:00",
            )
        ],
    )
    rt = TopicDossier.from_dict(d.to_dict())
    assert rt.current_claims[0].effective_at == "2026-02-10T00:00:00+00:00"
    assert rt.superseded_claims[0].effective_at == "2026-01-01T00:00:00+00:00"

    stored_claims: dict[str, tuple] = {}

    class _EffCur:
        def __init__(self):
            self._one = None
            self._many = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            sl = " ".join(str(sql).split()).lower()
            p = tuple(params or ())
            self._one = None
            self._many = []
            if "information_schema.columns" in sl and "effective_at" in sl:
                self._one = (1,)
            elif "to_regclass('public.topic_claims')" in sl:
                self._one = ("public.topic_claims", "public.topic_claim_evidence")
            elif "to_regclass(" in sl:
                self._one = ("public.topic_v2_state",)
            elif sl.startswith("insert into public.topic_claims"):
                if "'active'" in sl:
                    cid, tid, ctext, ckind, upd_dt, eff_dt = p
                    stored_claims[cid] = (cid, tid, ctext, ckind, "active", "", "", upd_dt, None, eff_dt)
                else:
                    scid, tid, ctext, ckind, rep_by, reason, upd_dt, sup_dt, eff_dt = p
                    stored_claims[scid] = (scid, tid, ctext, ckind, "superseded", rep_by, reason, upd_dt, sup_dt, eff_dt)
            elif "from public.topic_claims" in sl and "where topic_id = any(%s)" in sl:
                tids = set(p[0])
                self._many = [row for row in stored_claims.values() if row[1] in tids]
            elif "from public.topic_claim_evidence" in sl:
                self._many = []
            elif "from public.topics where topic_id = %s" in sl:
                self._one = ("t_eff_1", "部署演进", "v2", "", [], "active")

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    class _EffConn:
        autocommit = True

        def cursor(self):
            return _EffCur()

    class _EffPool:
        @contextlib.contextmanager
        def lease(self, timeout=10.0):
            yield SimpleNamespace(connection=_EffConn())

    cur = _EffCur()
    assert _sync_dossiers_to_pg_claims(cur, [d]) == 2
    rec, _ = _load_dossiers_from_pg_claims(cur, [{"topic_id": "t_eff_1", "title": "部署演进", "summary": "v2", "body": "", "keywords": [], "status": "active"}])
    assert len(rec) == 1
    assert rec[0].current_claims[0].effective_at == "2026-02-10T00:00:00Z"
    assert rec[0].superseded_claims[0].effective_at == "2026-01-01T00:00:00Z"

    # 2. Timeline query under basis='effective' vs basis='recorded' + handle_v3_get(target='topic_timeline')
    pool = _EffPool()
    tl_jan = query_topic_claims_timeline(
        pool, "t_eff_1", as_of="2026-01-15T00:00:00+00:00", basis="effective",
    )
    assert tl_jan["success"] is True
    assert [c["claim_id"] for c in tl_jan["active_at_as_of"]] == ["c1"]
    assert [c["claim_id"] for c in tl_jan["future_claims"]] == ["c2"]

    tl_iv = json.loads(handle_v3_get(
        {
            "target": "topic_timeline",
            "topic_id": "t_eff_1",
            "from_ts": "2026-01-01T00:00:00+00:00",
            "to_ts": "2026-02-20T00:00:00+00:00",
            "basis": "effective",
        },
        pool=pool, effective_config={"basePath": str(tmp_path)}, runtime_context=True,
    ))
    assert tl_iv["success"] is True
    assert len(tl_iv["claims_in_interval"]) == 2
    assert any(ev["event"] == "claim_superseded" for ev in tl_iv["events"])

    # 3. v3_topic_correct rejects naive effective_at
    bad_cc = json.loads(handle_v3_topic_correct(
        {"action": "create", "title": "测试", "summary": "测试摘要", "effective_at": "2026-02-01T00:00:00"},
        pool=pool, effective_config={"basePath": str(tmp_path)}, runtime_context=True,
    ))
    assert bad_cc["success"] is False


def test_source_cursor_uses_only_this_batch_not_event_time_or_dossier_max():
    """A newer dossier or an older source timestamp is not an ingest receipt."""
    calls = []

    def llm(messages):
        qid = json.loads(messages[-1]["content"])["qa_id"]
        calls.append(qid)
        if qid == 20 and calls.count(20) == 1:
            raise TimeoutError("temporary model outage")
        return json.dumps({"action": "skip", "update_type": "skip"})

    # ID gaps are normal (rollbacks / trajectory filtering). A backdated import
    # must not jump the retry, nor may an unrelated dossier seed the cursor.
    rows = [
        {"id": i, "timestamp": _utc(age), "question": "Which meeting?", "answer": "Friday."}
        for i, age in [(12, 1), (20, 2), (31, 3)]
    ]
    existing = [TopicDossier(topic_id="unrelated", title="Other", last_evidence_qa_id=99)]
    cons = TopicConsolidatorV2(embed_fn=_embed, llm_fn=llm)
    _, first = cons.consolidate_qa_stream(rows, existing, source_cursor=7)
    assert (calls, first.max_qa_id, first.failed_qa_ids) == ([12, 20], 12, (20,))
    _, second = cons.consolidate_qa_stream(
        [q for q in rows if q["id"] > first.max_qa_id], existing, source_cursor=first.max_qa_id
    )
    assert (calls, second.max_qa_id, second.failed_qa_ids) == ([12, 20, 20, 31], 31, ())


@pytest.mark.parametrize(
    "catalog,failed_read",
    [
        ((None, None), None),
        (("topic_claims", None), "incomplete"),
        ((None, "topic_claim_evidence"), "incomplete"),
        (None, "catalog read failed"),
        (CLAIMS_SCHEMA, "claim read failed"),
    ],
    ids=["legacy-schema", "missing-evidence", "missing-claims", "catalog-error", "claim-error"],
)
def test_admin_legacy_dossier_requires_confirmed_catalog_state(tmp_path, catalog, failed_read):
    """An actually pre-claims DB may use its only JSON copy; SQL faults are not migrations."""
    from v3core.tools.topic_correct import _read_admin_topics

    path = tmp_path / "topic_v2_dossiers.json"
    dossier = TopicDossier(
        topic_id="old", title="Legacy", current_claims=[
            TopicClaim(claim_id="old-1", text="Original deployment decision", evidence_qa_ids=[17])
        ],
    )
    save = json.dumps([dossier.to_dict()]).encode()
    path.write_bytes(save)

    class Cursor:
        def execute(self, sql, params=None):
            query = " ".join(sql.lower().split())
            if query == CLAIM_TABLE_PROBE:
                if catalog is None:
                    raise RuntimeError("catalog read failed")
                self.row = catalog
            elif query.startswith("select topic_id, title") and "from public.topics" in query:
                self.row = ("old", "Legacy", "", "", [], "active")
            elif "information_schema.columns" in query:
                self.row = None
            elif "from public.topic_claims" in query:
                raise RuntimeError("claim read failed")
            else:
                raise AssertionError(f"unexpected query: {query}")

        def fetchone(self):
            return self.row

    if failed_read:
        with pytest.raises(RuntimeError, match=f"(?i){failed_read}"):
            _read_admin_topics(Cursor(), ["old"], path)
    else:
        rows, loaded, legacy = _read_admin_topics(Cursor(), ["old"], path)
        assert rows["old"][0] == "old"
        assert legacy is not None and loaded["old"].current_claims[0].evidence_qa_ids == [17]
    assert path.read_bytes() == save
