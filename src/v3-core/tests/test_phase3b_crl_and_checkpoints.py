# -*- coding: utf-8 -*-
"""Phase 3B tests: Cognitive Recall Loop (CRL), Session Checkpoints, and LoCoMo Topic V2 bootstrap."""
from __future__ import annotations

import contextlib
import http.client
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
EVAL_PKG_ROOT = REPO_ROOT / "src" / "v3-core"
for _p in (str(V3CORE_SRC), str(EVAL_PKG_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v3core import V3Core
from v3core.bridge_contract import CAPABILITIES, get_bridge_capabilities
from v3core.crl import (
    CRL_EVENT_TYPES,
    CognitiveEvent,
    CognitiveRecallLoop,
    InMemoryRetriever,
    RecallPolicy,
    detect_from_text,
    detect_from_tool_observation,
    new_crl_state,
    policy_from_config,
)
from v3core.injector import MemoryInjector
from v3core.serve import build_handler
from v3core.session_checkpoint import (
    SessionCheckpoint,
    extract_checkpoint_from_messages,
    list_checkpoints,
    load_latest_checkpoint,
    save_checkpoint,
)


def _sample_items():
    return [
        {
            "source_id": "qa_sync/s0/1",
            "title": "PostgreSQL 连接池超时排查",
            "content": "此前在 PgPool 租约超时时发现需要先排空队列再重建连接池。",
            "kind": "qa",
            "score": 0.92,
        },
        {
            "source_id": "exp_001",
            "title": "部署策略",
            "content": "生产环境统一采用 NATS JetStream 与 PostgreSQL 16。",
            "kind": "explicit",
            "score": 0.88,
        },
        {
            "source_id": "topic_t_abc123",
            "title": "v3 记忆链",
            "content": "Topic V2 启用三层结构化巩固与 stale_backlog 降级。",
            "kind": "topic",
            "score": 0.85,
        },
    ]


def test_crl_seven_events_and_policy_limits():
    assert len(CRL_EVENT_TYPES) == 7
    retriever = InMemoryRetriever(_sample_items())
    policy = RecallPolicy(
        enabled=True,
        max_auto_recalls_per_turn=2,
        cooldown_seconds=30.0,
        default_limit=3,
    )
    loop = CognitiveRecallLoop(retriever, policy=policy)
    state = new_crl_state()

    # 1. First auto-recall triggers
    d1 = loop.evaluate(
        CognitiveEvent(event_type="HYPOTHESIS_CONFLICT", query="PgPool 超时", turn_id="t1", event_id="ev1"),
        state=state,
        now=100.0,
    )
    assert d1.triggered is True
    assert d1.reason == "ok"
    assert "[CRL 主动回忆 | HYPOTHESIS_CONFLICT]" in d1.block
    assert state["auto_recalls_in_turn"] == 1

    # 2. Duplicate event_id is ignored
    d_dup = loop.evaluate(
        CognitiveEvent(event_type="HYPOTHESIS_CONFLICT", query="PgPool 超时", turn_id="t1", event_id="ev1"),
        state=state,
        now=150.0,
    )
    assert d_dup.triggered is False
    assert d_dup.reason == "duplicate_event"

    # 3. Cooldown active within 30s
    d_cool = loop.evaluate(
        CognitiveEvent(event_type="NEW_ENTITY", query="JetStream", turn_id="t1", event_id="ev2"),
        state=state,
        now=110.0,
    )
    assert d_cool.triggered is False
    assert d_cool.reason == "cooldown_active"

    # 4. After cooldown, 2nd auto-recall in same turn triggers
    d2 = loop.evaluate(
        CognitiveEvent(event_type="HIGH_IMPACT_DECISION", query="JetStream", turn_id="t1", event_id="ev3"),
        state=state,
        now=135.0,
    )
    assert d2.triggered is True
    assert state["auto_recalls_in_turn"] == 2

    # 5. 3rd auto-recall in same turn blocked by max_auto_recalls_per_turn=2
    d3 = loop.evaluate(
        CognitiveEvent(event_type="PHASE_CHANGE", query="Topic V2", turn_id="t1", event_id="ev4"),
        state=state,
        now=200.0,
    )
    assert d3.triggered is False
    assert d3.reason == "turn_budget_exhausted"

    # 6. EXPLICIT_MEMORY_CUE bypasses turn budget & cooldown
    d_explicit = loop.evaluate(
        CognitiveEvent(event_type="EXPLICIT_MEMORY_CUE", query="Topic V2", turn_id="t1", event_id="ev5"),
        state=state,
        now=201.0,
    )
    assert d_explicit.triggered is True
    assert d_explicit.bypassed_limits is True

    # 7. Already injected fingerprint is deduplicated
    d_fp = loop.evaluate(
        CognitiveEvent(event_type="CONTEXT_GROWTH", query="Topic V2", turn_id="t2", event_id="ev6"),
        state=state,
        now=300.0,
    )
    assert d_fp.triggered is False
    assert d_fp.reason == "duplicate_results"


def test_crl_fail_open_on_retriever_error_and_timeout():
    class _ExplodingRetriever:
        def recall(self, query, *, limit=3, session_id="", deadline=None):
            raise RuntimeError("pg down")

    loop = CognitiveRecallLoop(_ExplodingRetriever(), RecallPolicy())
    st = new_crl_state()
    d = loop.evaluate(CognitiveEvent(event_type="TOOL_OBSERVATION", query="PgPool 超时"), state=st, now=10.0)
    assert d.triggered is False
    assert d.reason == "retriever_error"

    class _SlowRetriever:
        def recall(self, query, *, limit=3, session_id="", deadline=None):
            time.sleep(0.08)
            deadline.check(context="slow")
            return _sample_items()

    loop_slow = CognitiveRecallLoop(_SlowRetriever(), RecallPolicy(budget_seconds=0.05))
    d_to = loop_slow.evaluate(CognitiveEvent(event_type="TOOL_OBSERVATION", query="PgPool 超时"), state=new_crl_state(), now=10.0)
    assert d_to.triggered is False
    assert d_to.reason == "retriever_timeout"


def test_crl_zero_llm_detectors():
    evs_err = detect_from_tool_observation("pytest", "AssertionError: schema mismatch", is_error=True, session_id="s1", turn_id="t1")
    assert len(evs_err) == 1
    assert evs_err[0].event_type == "HYPOTHESIS_CONFLICT"

    evs_ent = detect_from_tool_observation(
        "rg",
        "Found match in src/v3-core/src/v3core/crl.py and topic t_deadbeef for PR #85 with detailed context output exceeding 120 characters for detection.",
        session_id="s1",
        turn_id="t1",
    )
    assert len(evs_ent) == 1
    assert evs_ent[0].event_type == "NEW_ENTITY"

    assert detect_from_tool_observation("echo", "ok") == []
    assert detect_from_text("还记得我们上次定的 PgPool 策略吗？")[0].event_type == "EXPLICIT_MEMORY_CUE"
    assert detect_from_text("我们决定切换到 NATS JetStream")[0].event_type == "HIGH_IMPACT_DECISION"
    assert detect_from_text("现在进入下一阶段 Phase 3B")[0].event_type == "PHASE_CHANGE"


def test_session_checkpoint_extraction_local_persistence_and_pg_fallback(tmp_path: Path):
    msgs = [
        {"role": "user", "content": "请完成阶段三 B 的 CRL 与 Session Checkpoint 实现"},
        {"role": "assistant", "content": "已完成 schema/session_checkpoints.sql，决定统一采用双写（PG + 本地原子 JSON）。\n下一步：接入 MemoryInjector。\n待确认：是否需要保留 v1 pre_compress 接口？"},
        {"role": "tool", "content": "日志详情 <ref:sess_a/2> 与 qa_sync/sess_a/1"},
    ]
    cp = extract_checkpoint_from_messages("sess_a", msgs, parent_session_id="sess_0", host="hermes", trigger="pre_compress")
    assert "阶段三 B" in cp.goal
    assert cp.decisions
    assert cp.completed_steps
    assert cp.next_steps
    assert cp.open_questions
    assert any("session_checkpoints.sql" in e for e in cp.active_entities)
    assert "<ref:sess_a/2>" in cp.evidence_refs

    # Fake PG without session_checkpoints table -> falls back cleanly to local JSON
    class _MissingTableCur:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=None): self._row = (None,)
        def fetchone(self): return self._row

    class _FakePg:
        @contextlib.contextmanager
        def lease(self, timeout=5.0):
            yield SimpleNamespace(connection=SimpleNamespace(cursor=lambda: _MissingTableCur(), autocommit=True))

    res = save_checkpoint(cp, pg=_FakePg(), state_dir=tmp_path)
    assert res["success"] is True
    assert res["local_saved"] is True
    assert res["pg_saved"] is False

    loaded = load_latest_checkpoint("sess_a", pg=_FakePg(), state_dir=tmp_path)
    assert loaded is not None
    assert loaded.checkpoint_id == cp.checkpoint_id
    assert "[任务检查点恢复]" in loaded.format_context_block()

    # Parent handoff resolution
    handed = load_latest_checkpoint("sess_child", state_dir=tmp_path, parent_session_id="sess_a", include_parent=True)
    assert handed is not None
    assert handed.checkpoint_id == cp.checkpoint_id

    listed = list_checkpoints("sess_a", state_dir=tmp_path, limit=5)
    assert len(listed) == 1


def test_v3core_injector_tools_and_http_bridge_phase3b(tmp_path: Path):
    from v3core.config_model import V3Config

    cfg = V3Config(mode="local", base_path=str(tmp_path), pg=None)
    core = V3Core(effective_config=cfg)
    core.prefetch = lambda q, limit=5, deadline=None: _sample_items()[:limit]

    # Save checkpoint on parent session and hand off to child session
    saved = core.save_session_checkpoint(
        "sess_parent",
        goal="完成 Phase 3B 发布",
        summary="CRL 与 checkpoint 引擎就绪",
        decisions=["保持 pre_compress v1 契约"],
        next_steps=["运行全量 CI 并合并"],
        trigger="pre_compress",
    )
    assert saved["success"] is True
    core.switch_session("sess_child", parent_session_id="sess_parent")

    inj = MemoryInjector(core)
    inj._get_identity = lambda ctx=None: ""
    inj._get_situation = lambda ctx=None: ""
    inj._format_first_round_block = lambda sid, **kw: ("", [])
    inj._get_recall = lambda q, **kw: ""
    block1 = inj.build_context("下一步计划", session_id="sess_child")
    assert "[任务检查点恢复]" in block1
    assert "完成 Phase 3B 发布" in block1

    # Second call in same session deduplicates same checkpoint_id
    block2 = inj.build_context("下一步计划", session_id="sess_child")
    assert "[任务检查点恢复]" not in block2

    # Newer checkpoint invalidates dedupe and injects again
    saved2 = core.save_session_checkpoint("sess_child", goal="发布前最终回归", summary="4/4 CI 绿灯")
    assert saved2["success"] is True
    block3 = inj.build_context("继续", session_id="sess_child")
    assert "发布前最终回归" in block3

    # Tools: v3_manage(checkpoint / crl_evaluate) & v3_get(checkpoint / crl_status)
    from v3core.tools.api_get import handle_v3_get
    from v3core.tools.api_manage import handle_v3_manage

    m_cp = json.loads(handle_v3_manage(
        {"action": "checkpoint", "session_id": "sess_tool", "goal": "工具检查点", "summary": "OK"},
        core=core,
    ))
    assert m_cp["success"] is True

    g_cp = json.loads(handle_v3_get({"target": "checkpoint", "session_id": "sess_tool"}, core=core))
    assert g_cp["success"] is True
    assert g_cp["checkpoint"]["goal"] == "工具检查点"

    m_crl = json.loads(handle_v3_manage(
        {"action": "crl_evaluate", "session_id": "sess_tool", "event_type": "EXPLICIT_MEMORY_CUE", "query": "PgPool 超时", "turn_id": "t9"},
        core=core,
    ))
    assert m_crl["success"] is True
    assert m_crl["decision"]["triggered"] is True

    g_crl = json.loads(handle_v3_get({"target": "crl_status", "session_id": "sess_tool"}, core=core))
    assert g_crl["success"] is True
    assert g_crl["stats"]["evaluated"] >= 1

    # Bridge capabilities + HTTP endpoints
    caps = get_bridge_capabilities()
    assert caps["capabilities"]["crl"] == "v1"
    assert caps["capabilities"]["checkpoints"] == "v1"

    from http.server import ThreadingHTTPServer

    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(core))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/checkpoints", body=json.dumps({"session_id": "sess_http", "goal": "HTTP 检查点"}), headers={"Content-Type": "application/json"})
        r1 = json.loads(conn.getresponse().read().decode("utf-8"))
        assert r1["ok"] is True

        conn.request("GET", "/checkpoints?session_id=sess_http")
        r2 = json.loads(conn.getresponse().read().decode("utf-8"))
        assert r2["ok"] is True
        assert r2["checkpoint"]["goal"] == "HTTP 检查点"

        conn.request("POST", "/crl/evaluate", body=json.dumps({"session_id": "sess_http", "event_type": "EXPLICIT_MEMORY_CUE", "query": "JetStream"}), headers={"Content-Type": "application/json"})
        r3 = json.loads(conn.getresponse().read().decode("utf-8"))
        assert r3["ok"] is True
        assert r3["decision"]["triggered"] is True
        conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_locomo_lab_compose_bootstrap_expands_topic_v2_and_phase3b_sidecars():
    from eval.locomo_recall_v2 import lab

    sql = lab._compose_bootstrap_sql(str(REPO_ROOT))
    assert "CREATE TABLE IF NOT EXISTS public.topic_claims" in sql
    assert "effective_at" in sql
    assert "CREATE TABLE IF NOT EXISTS public.memory_relations" in sql
    assert "CREATE TABLE IF NOT EXISTS public.derived_memory_invalidations" in sql
    assert "CREATE TABLE IF NOT EXISTS public.session_checkpoints" in sql


def test_crl_budget_config_and_timeout_does_not_poison_seen_ids():
    from v3core.config_model import from_legacy_dict, validate_config

    assert RecallPolicy().budget_seconds == 8.0
    assert policy_from_config(None).budget_seconds == 8.0

    cfg = from_legacy_dict({"prefetch": {"crl_budget_seconds": 10.5}})
    assert cfg.prefetch.crl_budget_seconds == 10.5
    assert policy_from_config(cfg).budget_seconds == 10.5
    assert policy_from_config({"prefetch": {"crl_budget_seconds": 12}}).budget_seconds == 12.0

    for bad in (0, -3, True, "bad"):
        assert policy_from_config({"prefetch": {"crl_budget_seconds": bad}}).budget_seconds == 8.0

    bad_cfg = from_legacy_dict({"prefetch": {"crl_budget_seconds": -2}})
    assert any("crl_budget_seconds" in w for w in validate_config(bad_cfg))

    class _SometimesSlowRetriever:
        def recall(self, query, *, limit=3, session_id="", deadline=None):
            if deadline is not None and deadline.budget_s < 0.2:
                time.sleep(0.08)
                deadline.check(context="slow_crl")
            return _sample_items()[:limit]

    st = new_crl_state()
    ev = CognitiveEvent(
        event_type="HYPOTHESIS_CONFLICT",
        query="PgPool 超时",
        turn_id="t1",
        event_id="ev_retry",
    )
    d_to = CognitiveRecallLoop(
        _SometimesSlowRetriever(),
        RecallPolicy(budget_seconds=0.05),
    ).evaluate(ev, state=st, now=10.0)
    assert d_to.triggered is False
    assert d_to.reason == "retriever_timeout"
    assert st["stats"]["evaluated"] == 1
    assert st["stats"]["skipped_by_reason"]["retriever_timeout"] == 1
    assert st["seen_event_ids"] == []

    # Retrying the same event_id with sufficient budget succeeds
    d_ok = CognitiveRecallLoop(
        _SometimesSlowRetriever(),
        RecallPolicy(budget_seconds=1.0),
    ).evaluate(ev, state=st, now=11.0)
    assert d_ok.triggered is True
    assert d_ok.reason == "ok"
    assert st["seen_event_ids"] == ["ev_retry"]

    # Third call with same event_id is now deduplicated
    d_dup = CognitiveRecallLoop(
        _SometimesSlowRetriever(),
        RecallPolicy(budget_seconds=1.0),
    ).evaluate(ev, state=st, now=12.0)
    assert d_dup.triggered is False
    assert d_dup.reason == "duplicate_event"


def test_crl_state_persists_across_tools_http_and_hermes_provider(tmp_path: Path):
    from v3core.config_model import V3Config
    from v3core.tools.api_get import handle_v3_get
    from v3core.tools.api_manage import handle_v3_manage

    cfg = V3Config(mode="local", base_path=str(tmp_path), pg=None)
    core = V3Core(effective_config=cfg)
    core.prefetch = lambda q, limit=5, deadline=None: _sample_items()[:limit]

    # 1. Omitted session_id + empty _active_session_id -> must read/write same __default__ state
    r1 = json.loads(handle_v3_manage(
        {
            "action": "crl_evaluate",
            "event_type": "HYPOTHESIS_CONFLICT",
            "query": "PgPool 超时",
            "turn_id": "t1",
            "event_id": "e1",
        },
        core=core,
    ))
    assert r1["success"] is True
    assert r1["decision"]["triggered"] is True

    r2 = json.loads(handle_v3_manage(
        {
            "action": "crl_evaluate",
            "event_type": "NEW_ENTITY",
            "query": "JetStream",
            "turn_id": "t1",
            "event_id": "e2",
        },
        core=core,
    ))
    assert r2["decision"]["triggered"] is False
    assert r2["decision"]["reason"] == "cooldown_active"

    r3 = json.loads(handle_v3_manage(
        {
            "action": "crl_evaluate",
            "event_type": "HYPOTHESIS_CONFLICT",
            "query": "PgPool 超时",
            "turn_id": "t1",
            "event_id": "e1",
        },
        core=core,
    ))
    assert r3["decision"]["triggered"] is False
    assert r3["decision"]["reason"] == "duplicate_event"

    st = json.loads(handle_v3_get({"target": "crl_status"}, core=core))
    assert st["success"] is True
    assert st["budget_seconds"] == 8.0
    assert st["auto_recalls_in_turn"] == 1
    assert st["stats"]["evaluated"] == 3
    assert st["stats"]["triggered"] == 1
    assert st["stats"]["skipped_by_reason"]["cooldown_active"] == 1
    assert st["stats"]["skipped_by_reason"]["duplicate_event"] == 1

    # 2. Per-call budget_seconds override via v3_manage
    def _slow_prefetch(q, limit=5, deadline=None):
        if deadline is not None and deadline.budget_s < 0.2:
            time.sleep(0.08)
            deadline.check(context="slow_tool")
        return [{
            "source_id": "slow_recovered_1",
            "title": "慢速恢复记忆",
            "content": "预算放大后成功召回",
            "kind": "topic",
            "score": 0.91,
        }]

    core.prefetch = _slow_prefetch
    r_to = json.loads(handle_v3_manage(
        {
            "action": "crl_evaluate",
            "event_type": "EXPLICIT_MEMORY_CUE",
            "query": "Topic V2",
            "event_id": "e_budget",
            "budget_seconds": 0.05,
        },
        core=core,
    ))
    assert r_to["decision"]["triggered"] is False
    assert r_to["decision"]["reason"] == "retriever_timeout"

    r_ok = json.loads(handle_v3_manage(
        {
            "action": "crl_evaluate",
            "event_type": "EXPLICIT_MEMORY_CUE",
            "query": "Topic V2",
            "event_id": "e_budget",
            "budget_seconds": 1.0,
        },
        core=core,
    ))
    assert r_ok["decision"]["triggered"] is True
    assert r_ok["decision"]["reason"] == "ok"

    # 3. HTTP Bridge POST /crl/evaluate + POST /tool v3_get(crl_status) without session_id
    from http.server import ThreadingHTTPServer

    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(core))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/crl/evaluate",
            body=json.dumps({
                "event_type": "EXPLICIT_MEMORY_CUE",
                "query": "NATS JetStream",
                "budget_seconds": 1.0,
            }),
            headers={"Content-Type": "application/json"},
        )
        hr1 = json.loads(conn.getresponse().read().decode("utf-8"))
        assert hr1["ok"] is True

        conn.request(
            "POST",
            "/tool",
            body=json.dumps({"name": "v3_get", "args": {"target": "crl_status"}}),
            headers={"Content-Type": "application/json"},
        )
        hr2 = json.loads(conn.getresponse().read().decode("utf-8"))
        assert hr2["ok"] is True
        hr2_res = json.loads(hr2["result"])
        assert hr2_res["stats"]["evaluated"] >= 6
        assert hr2_res["budget_seconds"] == 8.0
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
