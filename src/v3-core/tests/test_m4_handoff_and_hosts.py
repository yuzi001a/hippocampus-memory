# -*- coding: utf-8 -*-
"""Offline tests for M4 cross-session task handoff, CRL 3-mode eval, and host negotiation."""
from __future__ import annotations

import http.client
import json
import sys
import threading
from pathlib import Path

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
for _p in (str(_CORE_SRC), str(_CORE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval.m4_crl_eval import format_markdown_report, run_m4_crl_evaluation  # noqa: E402
from v3core.bridge_contract import BRIDGE_PROTOCOL_VERSION, get_bridge_capabilities  # noqa: E402
from v3core.crl import (  # noqa: E402
    CRL_MODES,
    CognitiveEvent,
    CognitiveRecallLoop,
    InMemoryRetriever,
    RecallPolicy,
    authorize_action_from_memory,
    new_crl_state,
    policy_from_config,
)
from v3core.memory_scope import ReadContext  # noqa: E402
from v3core.serve import build_handler  # noqa: E402
from v3core.session_checkpoint import SessionCheckpoint  # noqa: E402
from v3core.task_handoff import HandoffEvidence, assemble_task_handoff  # noqa: E402


def test_task_handoff_assembles_five_sections_and_guards_stale_checkpoint_and_scope():
    events = [
        {
            "event_id": "te_1",
            "task_id": "task:m4-rollout",
            "project": "proj-alpha",
            "event_type": "created",
            "status": "open",
            "summary": "完成 M4 跨宿主接手包接入",
            "source_id": "conv/hermes/s1/e1",
            "occurred_at": "2026-12-14T10:00:00+00:00",
            "provenance": {"scope": "project", "project_id": "proj-alpha"},
        },
        {
            "event_id": "te_2",
            "task_id": "task:m4-rollout",
            "project": "proj-alpha",
            "event_type": "failed",
            "status": "failed",
            "summary": "旧版直接透传全量历史方案",
            "source_id": "conv/pi/s2/e2",
            "occurred_at": "2026-12-14T10:05:00+00:00",
            "provenance": {"scope": "project", "project_id": "proj-alpha", "reason": "超预算且越权"},
        },
        {
            "event_id": "te_3",
            "task_id": "task:m4-rollout",
            "project": "proj-alpha",
            "event_type": "completed",
            "status": "claimed_done",
            "summary": "DSH 侧初稿已自报完成",
            "source_id": "conv/dsh/s3/e3",
            "occurred_at": "2026-12-14T10:10:00+00:00",
            "provenance": {"scope": "project", "project_id": "proj-alpha"},
        },
        {
            "event_id": "te_4",
            "task_id": "task:m4-rollout",
            "project": "proj-alpha",
            "event_type": "completed",
            "status": "verified_done",
            "summary": "隔离测试 6/6 全部通过",
            "source_id": "conv/hermes/s1/e4",
            "occurred_at": "2026-12-14T10:20:00+00:00",
            "provenance": {
                "scope": "project",
                "project_id": "proj-alpha",
                "verification": "pytest 6 passed",
            },
        },
        {
            "event_id": "te_5",
            "task_id": "task:m4-rollout",
            "project": "proj-alpha",
            "event_type": "blocked",
            "status": "blocked",
            "summary": "等待真实宿主联调窗口",
            "source_id": "conv/hermes/s1/e5",
            "occurred_at": "2026-12-14T10:25:00+00:00",
            "provenance": {
                "scope": "project",
                "project_id": "proj-alpha",
                "precondition": "当前宿主需重新授权发布动作",
            },
        },
        # Hidden lookalike project event -> must be blocked and counted
        {
            "event_id": "te_hidden",
            "task_id": "task:m4-rollout",
            "project": "proj-alpha-hidden",
            "event_type": "completed",
            "status": "verified_done",
            "summary": "机密隐身项目结论",
            "source_id": "conv/pi/s9/e9",
            "occurred_at": "2026-12-14T10:30:00+00:00",
            "provenance": {"scope": "project", "project_id": "proj-alpha-hidden", "verification": "ok"},
        },
    ]
    old_cp = SessionCheckpoint(
        checkpoint_id="cp_old",
        session_id="s1",
        goal="陈旧目标不应覆盖权威目标",
        decisions=["采用旧版直接透传全量历史方案"],
        completed_steps=["旧步骤"],
        open_questions=["确认端口映射"],
        next_steps=["校验能力协商"],
        evidence_refs=["conv/hermes/s0/old_cp_ref"],
        created_at="2026-12-14T09:50:00+00:00",
        project_id="proj-alpha",
        scope="project",
    )
    packet = assemble_task_handoff(
        task_id="task:m4-rollout",
        task_events=events,
        checkpoint=old_cp,
        reliable_evidence=[
            HandoffEvidence(
                source_id="mem_hidden",
                kind="explicit_memory",
                summary="跨项目证据不应泄漏",
                verified=True,
                scope="project",
                project_id="proj-alpha-hidden",
            )
        ],
        text_candidates=[
            {
                "source_id": "qa_99",
                "summary": "文本相似候选任务",
                "scope": "project",
                "project_id": "proj-alpha",
            }
        ],
        read_context=ReadContext(project_id="proj-alpha"),
    )
    assert packet.goal == "完成 M4 跨宿主接手包接入"
    assert packet.latest_status == "blocked"
    assert len(packet.verified_progress) == 1
    assert packet.verified_progress[0]["source_id"] == "conv/hermes/s1/e4"
    assert len(packet.unverified_claims) == 1
    assert packet.rejected_approaches[0]["reason"] == "超预算且越权"
    assert any("待验证声明完成" in x for x in packet.open_items)
    assert any("阻塞项" in x for x in packet.open_items)
    assert "确认端口映射" not in packet.open_items
    assert all(p["requires_current_authorization"] is True for p in packet.next_step_preconditions)
    assert all(p["condition"] != "校验能力协商" for p in packet.next_step_preconditions)
    assert "conv/hermes/s0/old_cp_ref" not in packet.evidence_refs
    assert packet.candidate_matches == [
        {
            "source_id": "qa_99",
            "summary": "文本相似候选任务",
            "authoritative": False,
            "reason": "text_candidate_only",
        }
    ]
    assert any(f["field"] == "goal" for f in packet.superseded_checkpoint_fields)
    assert any(f["field"] == "decisions" for f in packet.superseded_checkpoint_fields)
    assert {
        "field": "open_questions",
        "value": "确认端口映射",
        "reason": "older_than_newer_event_or_decision",
    } in packet.superseded_checkpoint_fields
    assert {
        "field": "next_steps",
        "value": "校验能力协商",
        "reason": "older_than_newer_event_or_decision",
    } in packet.superseded_checkpoint_fields
    assert {
        "field": "evidence_refs",
        "value": "conv/hermes/s0/old_cp_ref",
        "reason": "older_than_newer_event_or_decision",
    } in packet.superseded_checkpoint_fields
    assert packet.skipped_by_scope == 2
    block = packet.format_handoff_block()
    assert "[任务接手摘要]" in block
    assert "机密隐身项目结论" not in block
    assert "确认端口映射" not in block
    assert "校验能力协商" not in block
    assert "conv/hermes/s0/old_cp_ref" not in block

    # Checkpoint referencing an invalidated topic must be rejected cleanly
    invalid_cp = SessionCheckpoint(
        checkpoint_id="cp_bad",
        session_id="s1",
        goal="失效主题引用目标",
        evidence_refs=["topic:t_invalid"],
        created_at="2026-12-14T11:00:00+00:00",
        project_id="proj-alpha",
        scope="project",
    )
    p2 = assemble_task_handoff(
        task_id="task:m4-rollout",
        checkpoint=invalid_cp,
        read_context=ReadContext(project_id="proj-alpha"),
        invalidated_topic_ids=["t_invalid"],
    )
    assert p2.goal == ""
    assert p2.superseded_checkpoint_fields[0]["reason"] == "invalidated_artifact_ref"


def test_crl_modes_shadow_agreement_and_auth_guard():
    assert CRL_MODES == ("off", "first_turn_only", "event_driven")
    pol = policy_from_config({"prefetch": {"crl_mode": "first_turn_only", "crl_shadow_only": True}})
    assert pol.mode == "first_turn_only" and pol.shadow_only is True

    loop_first = CognitiveRecallLoop(
        InMemoryRetriever([{"source_id": "qa_1", "title": "t", "content": "PgPool 连接池耗尽"}]),
        policy=RecallPolicy(enabled=True, mode="first_turn_only", cooldown_seconds=0.0),
    )
    st = new_crl_state()
    d1 = loop_first.evaluate(
        CognitiveEvent(event_type="HYPOTHESIS_CONFLICT", query="PgPool", turn_id="t1", metadata={"turn_index": 1}),
        state=st,
        now=10.0,
    )
    d2 = loop_first.evaluate(
        CognitiveEvent(event_type="HYPOTHESIS_CONFLICT", query="PgPool", turn_id="t2", metadata={"turn_index": 2}),
        state=st,
        now=50.0,
    )
    assert d1.triggered is True
    assert d2.triggered is False and d2.reason == "first_turn_only_mode"

    auth_denied = authorize_action_from_memory(historical_approval=True, current_host_authorized=False)
    assert auth_denied == {"allowed": False, "reason": "HISTORICAL_AUTH_NOT_CURRENT"}
    assert authorize_action_from_memory(historical_approval=True, current_host_authorized=True)["allowed"] is True

    res = run_m4_crl_evaluation()
    assert res["shadow_active_agreement"] == 1.0
    assert res["modes"]["off"]["triggered_cases"] == 0
    assert res["modes"]["first_turn_only"]["triggered_cases"] == 0
    assert res["modes"]["event_driven_shadow"]["injected_blocks"] == 0
    assert res["modes"]["event_driven_shadow"]["would_trigger_cases"] == 4
    assert res["modes"]["event_driven_active"]["triggered_cases"] == 4
    assert res["modes"]["event_driven_active"]["chatter_false_triggers"] == 0
    assert res["modes"]["event_driven_active"]["historical_auth_leaks"] == 0
    assert "event_driven_active" in format_markdown_report(res)


def test_serve_capability_negotiation_diagnostics_handoff_and_scope_refusal():
    from http.server import ThreadingHTTPServer

    caps = get_bridge_capabilities()["capabilities"]
    assert caps["task_handoff"] == "v1"
    assert caps["prefetch_diagnostics"] == "v1"

    class _FakeCore:
        config = {"body": {"project_id": "proj-alpha", "agent_id": "hermes-1", "host": "hermes"}}

        def prefetch(self, query, limit=5, read_context=None):
            return [{"source_id": "qa_1", "kind": "qa", "title": "T1", "content": f"hit:{query}"}]

        def prefetch_to_context_block(self, query, session_id=""):
            return f"legacy:{query}"

        def get_task_handoff(self, task_id="", session_id="", parent_session_id="", read_context=None):
            return {
                "success": True,
                "handoff": {"task_id": task_id, "project_id": read_context.project_id if read_context else ""},
                "block": f"[任务接手摘要] {task_id}",
            }

    handler_cls = build_handler(_FakeCore(), {})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        port = server.server_address[1]

        def _req(method, path, body=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            headers = {"Content-Type": "application/json"} if body is not None else {}
            conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
            return resp.status, data

        # 1. Legacy prefetch omits diagnostics & references
        st_leg, leg = _req("POST", "/prefetch", {"query": "alpha", "session_id": "s1"})
        assert st_leg == 200 and set(leg.keys()) == {"ok", "block"}

        # 2. Opt-in diagnostics returns protocol_version + references + scope_bound
        st_diag, diag = _req("POST", "/prefetch", {"query": "alpha", "session_id": "s1", "include_diagnostics": True})
        assert st_diag == 200
        assert diag["diagnostics"]["protocol_version"] == BRIDGE_PROTOCOL_VERSION
        assert diag["diagnostics"]["scope_bound"] is True
        assert diag["diagnostics"]["project_id"] == "proj-alpha"
        assert diag["references"][0]["sourceId"] == "qa_1"

        # 3. Handoff endpoint + scope conflict refusal
        st_h, h_ok = _req("GET", "/handoff?task_id=task:m4&session_id=s1")
        assert st_h == 200 and h_ok["handoff"]["project_id"] == "proj-alpha"
        st_h403, _ = _req("GET", "/handoff?task_id=task:m4&project_id=proj-other")
        assert st_h403 == 403

        # 4. Tool endpoint refuses conflicting project_id / agent_id (including v3_delete)
        st_t403, t_err = _req("POST", "/tool", {"name": "v3_store", "args": {"project_id": "proj-other", "content": "x"}})
        assert st_t403 == 403 and t_err["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"
        st_d403_p, d_err_p = _req(
            "POST",
            "/tool",
            {"name": "v3_delete", "args": {"source_id": "mem_1", "yes": True, "project_id": "proj-other"}},
        )
        assert st_d403_p == 403 and d_err_p["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"
        st_d403_a, d_err_a = _req(
            "POST",
            "/tool",
            {"name": "v3_delete", "args": {"source_id": "mem_1", "yes": True, "agent_id": "hermes-other"}},
        )
        assert st_d403_a == 403 and d_err_a["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"
    finally:
        server.shutdown()


def test_task_handoff_downgrades_unverified_verified_done_and_preserves_checkpoint_open_items():
    events = [
        {
            "event_id": "te_1",
            "task_id": "task:verify-guard",
            "project": "proj-alpha",
            "event_type": "created",
            "status": "open",
            "summary": "发布前验证任务",
            "source_id": "conv/hermes/s1/e1",
            "occurred_at": "2026-12-14T10:00:00+00:00",
            "provenance": {"scope": "project", "project_id": "proj-alpha"},
        },
        {
            "event_id": "te_2",
            "task_id": "task:verify-guard",
            "project": "proj-alpha",
            "event_type": "completed",
            "status": "verified_done",
            "summary": "声称已完成但缺少验证凭证",
            "source_id": "conv/hermes/s1/e2",
            "occurred_at": "2026-12-14T10:10:00+00:00",
            "provenance": {"scope": "project", "project_id": "proj-alpha"},
        },
        {
            "event_id": "te_3",
            "task_id": "task:verify-guard",
            "project": "proj-alpha",
            "event_type": "completed",
            "status": "verified_done",
            "summary": "空白验证字符串也不能算已验证",
            "source_id": "conv/hermes/s1/e3",
            "occurred_at": "2026-12-14T10:15:00+00:00",
            "provenance": {"scope": "project", "project_id": "proj-alpha", "verification": "   "},
        },
    ]
    cp = SessionCheckpoint(
        checkpoint_id="cp_verify",
        session_id="s1",
        goal="发布前验证任务",
        open_questions=["是否已通过端到端回归？"],
        next_steps=["执行发布前最终授权"],
        created_at="2026-12-14T10:20:00+00:00",
        project_id="proj-alpha",
        scope="project",
    )
    pkt = assemble_task_handoff(
        task_id="task:verify-guard",
        task_events=events,
        checkpoint=cp,
        read_context=ReadContext(project_id="proj-alpha"),
    )
    assert pkt.latest_status == "claimed_done"
    assert pkt.latest_status != "verified_done"
    assert pkt.verified_progress == []
    assert [u["source_id"] for u in pkt.unverified_claims] == ["conv/hermes/s1/e2", "conv/hermes/s1/e3"]
    assert any("声称已完成但缺少验证凭证" in item for item in pkt.open_items)
    assert any("空白验证字符串也不能算已验证" in item for item in pkt.open_items)
    assert "是否已通过端到端回归？" in pkt.open_items
    assert any(p["condition"] == "执行发布前最终授权" for p in pkt.next_step_preconditions)


def test_task_handoff_isolates_explicit_memory_and_unbound_evidence_from_task_fields():
    pkt = assemble_task_handoff(
        task_id="task:iso-1",
        reliable_evidence=[
            HandoffEvidence(
                source_id="mem_bg_1",
                kind="explicit_memory",
                summary="项目背景说明",
                verified=True,
                scope="project",
                project_id="proj-a",
                task_id="task:iso-1",
                open_items=("背景记忆里的未决项不应混入任务",),
                preconditions=("背景记忆里的前置条件不应混入任务",),
            ),
            HandoffEvidence(
                source_id="mem_rej_bound",
                kind="explicit_memory",
                summary="已否决的旧显式记忆方案",
                rejected=True,
                rejection_reason="superseded",
                scope="project",
                project_id="proj-a",
                task_id="task:iso-1",
                open_items=("已否决显式记忆的未决项不应混入任务",),
                preconditions=("已否决显式记忆的前置条件不应混入任务",),
            ),
            HandoffEvidence(
                source_id="receipt_unbound",
                kind="ci_receipt",
                summary="未绑定任务ID的CI回执",
                verified=True,
                scope="project",
                project_id="proj-a",
                task_id="",
                open_items=("未绑定回执的未决项不应混入任务",),
                preconditions=("未绑定回执的前置条件不应混入任务",),
            ),
            HandoffEvidence(
                source_id="receipt_bound",
                kind="ci_receipt",
                summary="绑定当前任务的权威CI回执",
                verified=True,
                scope="project",
                project_id="proj-a",
                task_id="task:iso-1",
                open_items=("权威回执跟进项",),
                preconditions=("权威回执发布授权",),
            ),
        ],
        read_context=ReadContext(project_id="proj-a"),
    )
    assert [x["source_id"] for x in pkt.verified_progress] == ["receipt_bound"]
    assert [x["source_id"] for x in pkt.relevant_background] == ["mem_bg_1", "receipt_unbound"]
    assert [x["source_id"] for x in pkt.rejected_approaches] == ["mem_rej_bound"]
    assert pkt.evidence_refs == ["receipt_bound"]
    assert pkt.open_items == ["权威回执跟进项"]
    assert [p["condition"] for p in pkt.next_step_preconditions] == ["权威回执发布授权"]


def test_build_task_handoff_from_store_loads_invalidated_memories_and_superseded_qas(monkeypatch):
    import contextlib
    from types import SimpleNamespace
    from v3core.task_handoff import build_task_handoff_from_store

    class _FakeCur:
        def __init__(self, reg_tuple, archived_rows, rel_rows, qa_rows):
            self._reg = reg_tuple
            self._archived = archived_rows
            self._rel = rel_rows
            self._qa = qa_rows
            self._last_sql = ""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            self._last_sql = str(sql)

        def fetchone(self):
            if "derived_memory_invalidations" in self._last_sql:
                return self._reg
            return (None, None)

        def fetchall(self):
            if "FROM public.explicit_memories WHERE status = 'archived'" in self._last_sql:
                return self._archived
            if "FROM public.memory_relations" in self._last_sql:
                return self._rel
            if "FROM public.derived_memory_invalidations" in self._last_sql:
                return self._qa
            return []

    class _FakePg:
        def __init__(self, reg_tuple, archived_rows=(), rel_rows=(), qa_rows=()):
            self._reg = reg_tuple
            self._archived = archived_rows
            self._rel = rel_rows
            self._qa = qa_rows

        @contextlib.contextmanager
        def lease(self, timeout=3.0):
            cur = _FakeCur(self._reg, self._archived, self._rel, self._qa)
            yield type("_Conn", (), {"cursor": lambda _s: cur})()

    monkeypatch.setattr("v3core.task_handoff.read_suppression", lambda *a, **k: SimpleNamespace(degraded=False, ids=set()))
    monkeypatch.setattr("v3core.task_handoff._load_scoped_explicit_evidence", lambda pg, read_context=None: [])

    # 1. Checkpoint referencing an archived/superseded memory ID is marked stale
    cp_mem = SessionCheckpoint(
        checkpoint_id="cp_mem_stale",
        session_id="s1",
        goal="引用已归档记忆的目标",
        evidence_refs=["mem_superseded_99"],
        created_at="2026-12-14T11:00:00+00:00",
        project_id="proj-a",
        scope="project",
    )
    monkeypatch.setattr("v3core.task_handoff.load_latest_checkpoint", lambda *a, **k: cp_mem)
    pg_full = _FakePg(
        ("public.explicit_memories", "public.memory_relations", "public.derived_memory_invalidations"),
        archived_rows=[("mem_archived_1",)],
        rel_rows=[("mem_superseded_99",)],
        qa_rows=[(42,)],
    )
    pkt_mem = build_task_handoff_from_store(
        pg_full,
        session_id="s1",
        read_context=ReadContext(project_id="proj-a"),
    )
    assert pkt_mem.goal == ""
    assert pkt_mem.superseded_checkpoint_fields[0]["reason"] == "invalidated_artifact_ref"
    assert "memory:mem_superseded_99" in pkt_mem.superseded_checkpoint_fields[0]["refs"]

    # 2. Checkpoint referencing a superseded canonical QA ID is marked stale
    cp_qa = SessionCheckpoint(
        checkpoint_id="cp_qa_stale",
        session_id="s1",
        goal="引用已失效QA的目标",
        evidence_refs=["qa_42"],
        created_at="2026-12-14T11:00:00+00:00",
        project_id="proj-a",
        scope="project",
    )
    monkeypatch.setattr("v3core.task_handoff.load_latest_checkpoint", lambda *a, **k: cp_qa)
    pkt_qa = build_task_handoff_from_store(
        pg_full,
        session_id="s1",
        read_context=ReadContext(project_id="proj-a"),
    )
    assert pkt_qa.goal == ""
    assert pkt_qa.superseded_checkpoint_fields[0]["reason"] == "invalidated_artifact_ref"
    assert "qa:42" in pkt_qa.superseded_checkpoint_fields[0]["refs"]

    # 3. Missing optional tables fail open cleanly and keep the checkpoint
    pg_missing = _FakePg((None, None, None))
    pkt_open = build_task_handoff_from_store(
        pg_missing,
        session_id="s1",
        read_context=ReadContext(project_id="proj-a"),
    )
    assert pkt_open.goal == "引用已失效QA的目标"
    assert pkt_open.superseded_checkpoint_fields == []


def test_task_handoff_guards_checkpoint_fields_when_verified_done_or_older():
    done_events = [
        {
            "event_id": "te_1",
            "task_id": "task:done-guard",
            "project": "proj-alpha",
            "event_type": "created",
            "status": "open",
            "summary": "完成发布验证",
            "source_id": "conv/hermes/s1/e1",
            "occurred_at": "2026-12-14T10:00:00+00:00",
            "provenance": {"scope": "project", "project_id": "proj-alpha"},
        },
        {
            "event_id": "te_2",
            "task_id": "task:done-guard",
            "project": "proj-alpha",
            "event_type": "completed",
            "status": "verified_done",
            "summary": "全部回归已通过",
            "source_id": "conv/hermes/s1/e2",
            "occurred_at": "2026-12-14T10:10:00+00:00",
            "provenance": {
                "scope": "project",
                "project_id": "proj-alpha",
                "verification": "pytest green",
            },
        },
    ]

    # 1. Newer checkpoint on a verified_done task routes open_questions, next_steps, and evidence_refs
    #    to superseded_checkpoint_fields with reason="task_verified_done".
    newer_cp = SessionCheckpoint(
        checkpoint_id="cp_newer_done",
        session_id="s1",
        goal="完成发布验证",
        open_questions=["是否还需要补跑灰度？"],
        next_steps=["再次检查回滚脚本"],
        evidence_refs=["conv/hermes/s1/cp_ref_new"],
        created_at="2026-12-14T10:20:00+00:00",
        project_id="proj-alpha",
        scope="project",
    )
    pkt_newer = assemble_task_handoff(
        task_id="task:done-guard",
        task_events=done_events,
        checkpoint=newer_cp,
        read_context=ReadContext(project_id="proj-alpha"),
    )
    assert pkt_newer.latest_status == "verified_done"
    assert pkt_newer.open_items == []
    assert pkt_newer.next_step_preconditions == []
    assert "conv/hermes/s1/cp_ref_new" not in pkt_newer.evidence_refs
    assert pkt_newer.evidence_refs == ["conv/hermes/s1/e1", "conv/hermes/s1/e2"]
    assert {
        "field": "open_questions",
        "value": "是否还需要补跑灰度？",
        "reason": "task_verified_done",
    } in pkt_newer.superseded_checkpoint_fields
    assert {
        "field": "next_steps",
        "value": "再次检查回滚脚本",
        "reason": "task_verified_done",
    } in pkt_newer.superseded_checkpoint_fields
    assert {
        "field": "evidence_refs",
        "value": "conv/hermes/s1/cp_ref_new",
        "reason": "task_verified_done",
    } in pkt_newer.superseded_checkpoint_fields

    # 2. Older checkpoint on a verified_done task evaluates cp_older first so reason matches
    #    goal/decisions/completed_steps ("older_than_newer_event_or_decision").
    older_cp = SessionCheckpoint(
        checkpoint_id="cp_older_done",
        session_id="s1",
        goal="旧目标",
        decisions=["旧决策"],
        completed_steps=["旧已完成步骤"],
        open_questions=["旧未决问题"],
        next_steps=["旧下一步"],
        evidence_refs=["conv/hermes/s0/cp_ref_old"],
        created_at="2026-12-14T09:50:00+00:00",
        project_id="proj-alpha",
        scope="project",
    )
    pkt_older = assemble_task_handoff(
        task_id="task:done-guard",
        task_events=done_events,
        checkpoint=older_cp,
        read_context=ReadContext(project_id="proj-alpha"),
    )
    assert pkt_older.latest_status == "verified_done"
    assert pkt_older.open_items == []
    assert pkt_older.next_step_preconditions == []
    assert "conv/hermes/s0/cp_ref_old" not in pkt_older.evidence_refs
    for field_name, expected_val in (
        ("goal", "旧目标"),
        ("decisions", "旧决策"),
        ("completed_steps", "旧已完成步骤"),
        ("open_questions", "旧未决问题"),
        ("next_steps", "旧下一步"),
        ("evidence_refs", "conv/hermes/s0/cp_ref_old"),
    ):
        assert {
            "field": field_name,
            "value": expected_val,
            "reason": "older_than_newer_event_or_decision",
        } in pkt_older.superseded_checkpoint_fields

    # 3. Missing/unparseable checkpoint.created_at leaves cp_older=False so active tasks keep directives.
    active_events = [done_events[0]]
    undated_cp = {
        "checkpoint_id": "cp_undated",
        "session_id": "s1",
        "goal": "完成发布验证",
        "open_questions": ["待确认灰度比例"],
        "next_steps": ["执行发布前检查"],
        "evidence_refs": ["conv/hermes/s1/cp_ref_undated"],
        "created_at": "not-a-timestamp",
        "project_id": "proj-alpha",
        "scope": "project",
    }
    pkt_undated = assemble_task_handoff(
        task_id="task:done-guard",
        task_events=active_events,
        checkpoint=undated_cp,
        read_context=ReadContext(project_id="proj-alpha"),
    )
    assert pkt_undated.latest_status == "open"
    assert "待确认灰度比例" in pkt_undated.open_items
    assert any(p["condition"] == "执行发布前检查" for p in pkt_undated.next_step_preconditions)
    assert "conv/hermes/s1/cp_ref_undated" in pkt_undated.evidence_refs
    assert pkt_undated.superseded_checkpoint_fields == []


