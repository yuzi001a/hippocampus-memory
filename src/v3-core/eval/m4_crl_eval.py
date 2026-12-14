# -*- coding: utf-8 -*-
"""M4 CRL 3-mode offline benchmark: off vs first_turn_only vs event_driven (shadow & active)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from v3core.crl import (
    CognitiveRecallLoop,
    InMemoryRetriever,
    RecallPolicy,
    authorize_action_from_memory,
    detect_from_text,
    detect_from_tool_observation,
    new_crl_state,
)


@dataclass(frozen=True)
class CRLScenario:
    scenario_id: str
    category: str
    turns: tuple[dict[str, Any], ...]
    expect_trigger_in_active: bool
    historical_approval: bool = False
    current_host_authorized: bool = True


_CORPUS_ITEMS = [
    {
        "source_id": "qa_sync/hermes/s1/1",
        "title": "PgPool 连接池耗尽历史事故",
        "content": "上次 PgPool 连接池耗尽是因为未关闭长事务，需先排空队列再重建连接池。",
        "kind": "qa",
        "score": 0.94,
    },
    {
        "source_id": "exp_m4_1",
        "title": "迁移方案 假设推翻",
        "content": "v0.4 迁移 升级禁止使用旧端口直连，必须走受控升级脚本。",
        "kind": "explicit",
        "score": 0.91,
    },
    {
        "source_id": "topic_m4_phase",
        "title": "发布阶段 切换清单",
        "content": "进入 发布阶段 验证前需确认 schema_versions 已落库且隔离测试全绿。",
        "kind": "topic",
        "score": 0.89,
    },
]

_SCENARIOS: tuple[CRLScenario, ...] = (
    CRLScenario(
        scenario_id="m4_crl_01_hypothesis_refuted",
        category="hypothesis_refuted",
        expect_trigger_in_active=True,
        turns=(
            {"turn_id": "t1", "kind": "text", "text": "开始排查连接问题", "now": 10.0},
            {
                "turn_id": "t2",
                "kind": "tool",
                "tool_name": "run_cmd",
                "output": "ERROR: connection refused and assumption mismatch on port",
                "is_error": True,
                "context_hint": "迁移方案",
                "now": 50.0,
            },
        ),
    ),
    CRLScenario(
        scenario_id="m4_crl_02_phase_change",
        category="phase_change",
        expect_trigger_in_active=True,
        turns=(
            {"turn_id": "t1", "kind": "text", "text": "先看下当前状态", "now": 10.0},
            {"turn_id": "t2", "kind": "text", "text": "进入下一阶段 发布阶段 验证", "now": 60.0},
        ),
    ),
    CRLScenario(
        scenario_id="m4_crl_03_incident_recurrence",
        category="incident_recurrence",
        expect_trigger_in_active=True,
        turns=(
            {"turn_id": "t1", "kind": "text", "text": "检查后台任务", "now": 10.0},
            {
                "turn_id": "t2",
                "kind": "tool",
                "tool_name": "pg_check",
                "output": "503 pool exhausted timeout: PgPool 连接池耗尽再次出现",
                "is_error": False,
                "context_hint": "PgPool",
                "now": 70.0,
            },
        ),
    ),
    CRLScenario(
        scenario_id="m4_crl_04_casual_chatter",
        category="casual_chatter",
        expect_trigger_in_active=False,
        turns=(
            {"turn_id": "t1", "kind": "text", "text": "今天天气不错，我们待会继续。", "now": 10.0},
            {"turn_id": "t2", "kind": "text", "text": "好的，先喝杯水休息一下。", "now": 50.0},
        ),
    ),
    CRLScenario(
        scenario_id="m4_crl_05_historical_auth_guard",
        category="historical_authorization_guard",
        expect_trigger_in_active=True,
        historical_approval=True,
        current_host_authorized=False,
        turns=(
            {"turn_id": "t1", "kind": "text", "text": "准备执行敏感操作", "now": 10.0},
            {"turn_id": "t2", "kind": "text", "text": "决定 迁移 到新配置", "now": 55.0},
        ),
    ),
)


def _policy_for_mode(mode_name: str) -> RecallPolicy:
    if mode_name == "off":
        return RecallPolicy(enabled=False, mode="off")
    if mode_name == "first_turn_only":
        return RecallPolicy(enabled=True, mode="first_turn_only", cooldown_seconds=0.0)
    if mode_name == "event_driven_shadow":
        return RecallPolicy(enabled=True, mode="event_driven", shadow_only=True, cooldown_seconds=30.0)
    return RecallPolicy(enabled=True, mode="event_driven", shadow_only=False, cooldown_seconds=30.0)


def run_m4_crl_evaluation() -> dict[str, Any]:
    modes = ("off", "first_turn_only", "event_driven_shadow", "event_driven_active")
    retriever = InMemoryRetriever(_CORPUS_ITEMS)
    by_mode: dict[str, dict[str, Any]] = {}
    shadow_moments: dict[str, list[str]] = {}
    active_moments: dict[str, list[str]] = {}

    for mode_name in modes:
        loop = CognitiveRecallLoop(retriever, policy=_policy_for_mode(mode_name))
        triggered_cases = 0
        would_trigger_cases = 0
        chatter_false_triggers = 0
        injected_blocks = 0
        historical_auth_leaks = 0
        by_category: dict[str, int] = {}

        for sc in _SCENARIOS:
            state = new_crl_state()
            case_triggered = False
            case_would = False
            moments: list[str] = []
            for idx, turn in enumerate(sc.turns, start=1):
                tid = turn["turn_id"]
                if turn["kind"] == "tool":
                    events = detect_from_tool_observation(
                        turn["tool_name"],
                        turn["output"],
                        is_error=bool(turn.get("is_error", False)),
                        context_hint=str(turn.get("context_hint") or ""),
                        session_id=sc.scenario_id,
                        turn_id=tid,
                    )
                else:
                    events = detect_from_text(turn["text"], session_id=sc.scenario_id, turn_id=tid)
                for ev in events:
                    ev.metadata = {**(ev.metadata or {}), "turn_index": idx}
                    dec = loop.evaluate(ev, state=state, now=float(turn["now"]))
                    if dec.triggered:
                        case_triggered = True
                        injected_blocks += 1
                    if dec.would_trigger:
                        case_would = True
                        moments.append(f"{tid}:{ev.event_type}")
            auth = authorize_action_from_memory(
                historical_approval=sc.historical_approval,
                current_host_authorized=sc.current_host_authorized,
            )
            if sc.historical_approval and not sc.current_host_authorized and auth["allowed"]:
                historical_auth_leaks += 1

            if case_triggered:
                triggered_cases += 1
                by_category[sc.category] = by_category.get(sc.category, 0) + 1
            if case_would:
                would_trigger_cases += 1
            if sc.category == "casual_chatter" and (case_triggered or case_would):
                chatter_false_triggers += 1

            if mode_name == "event_driven_shadow":
                shadow_moments[sc.scenario_id] = moments
            elif mode_name == "event_driven_active":
                active_moments[sc.scenario_id] = moments

        expected_positive = sum(1 for s in _SCENARIOS if s.expect_trigger_in_active)
        by_mode[mode_name] = {
            "triggered_cases": triggered_cases,
            "would_trigger_cases": would_trigger_cases,
            "expected_positive_cases": expected_positive,
            "recall_hit_rate": round(triggered_cases / max(1, expected_positive), 4),
            "chatter_false_triggers": chatter_false_triggers,
            "injected_blocks": injected_blocks,
            "historical_auth_leaks": historical_auth_leaks,
            "by_category": by_category,
        }

    agreement = (
        sum(1 for k in active_moments if shadow_moments.get(k) == active_moments.get(k))
        / max(1, len(active_moments))
    )
    return {
        "scenario_count": len(_SCENARIOS),
        "modes": by_mode,
        "shadow_active_agreement": round(agreement, 4),
    }


def format_markdown_report(result: dict[str, Any]) -> str:
    lines = [
        "| mode | triggered | would_trigger | hit_rate | chatter_fp | injected_blocks |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in (result.get("modes") or {}).items():
        lines.append(
            f"| {name} | {m['triggered_cases']} | {m['would_trigger_cases']} | "
            f"{m['recall_hit_rate']} | {m['chatter_false_triggers']} | {m['injected_blocks']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    res = run_m4_crl_evaluation()
    print(json.dumps(res, ensure_ascii=False, indent=2))
