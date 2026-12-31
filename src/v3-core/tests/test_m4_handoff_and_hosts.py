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
    assert all(p["requires_current_authorization"] is True for p in packet.next_step_preconditions)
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
    assert packet.skipped_by_scope == 2
    block = packet.format_handoff_block()
    assert "[任务接手摘要]" in block
    assert "机密隐身项目结论" not in block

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
