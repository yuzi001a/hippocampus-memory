"""I01 — deterministic QA pairing (raw → recall-ready, no LLM).

The state machine merges consecutive user rows into one question and
consecutive assistant rows into one answer. Orphans never become QA pairs
("宁可只保存 raw"). Source identity survives into qa_pairs.source_id.
"""
from __future__ import annotations

import importlib

import pytest

from v3core.importers import KIND_RAW, ImportItem


def _pairing():
    return importlib.import_module("v3core.importers.qa_pairing")


def _item(role: str, text: str, *, sid: str = "s1", eid: str = "e1",
          host: str = "hermes", ts: str = "2026-06-01T00:00:00Z",
          provenance: dict | None = None) -> ImportItem:
    return ImportItem(
        kind=KIND_RAW,
        source_system=host,
        source_ref=sid,
        text=text,
        role=role,
        occurred_at=ts,
        provenance=dict(provenance) if provenance is not None else {},
        host=host,
        event_id=eid,
        identity_kind="native",
    )


def _items(seq, sid="s1", host="hermes"):
    return [
        _item(role, text, sid=sid, eid=f"e{i}", host=host)
        for i, (role, text) in enumerate(seq, start=1)
    ]


# ── the table ─────────────────────────────────────────────────────────


def test_single_exchange():
    p = _pairing().pair_items(_items([("user", "q1"), ("assistant", "a1")]))
    assert len(p) == 1
    assert p[0].question == "q1"
    assert p[0].answer == "a1"


def test_consecutive_users_merge_into_one_question():
    p = _pairing().pair_items(
        _items([("user", "q1"), ("user", "q2"), ("assistant", "a1")])
    )
    assert len(p) == 1
    assert p[0].question == "q1\n\nq2"


def test_consecutive_assistants_merge_into_one_answer():
    p = _pairing().pair_items(
        _items([("user", "q1"), ("assistant", "a1"), ("assistant", "a2")])
    )
    assert len(p) == 1
    assert p[0].answer == "a1\n\na2"


def test_two_turns_two_pairs():
    p = _pairing().pair_items(
        _items(
            [
                ("user", "q1"),
                ("assistant", "a1"),
                ("user", "q2"),
                ("assistant", "a2"),
            ]
        )
    )
    assert [x.question for x in p] == ["q1", "q2"]


def test_orphan_user_no_pair():
    p = _pairing().pair_items(_items([("user", "q1"), ("assistant", "a1"), ("user", "q2")]))
    assert len(p) == 1  # q2 has no answer → raw only


def test_orphan_assistant_no_pair():
    p = _pairing().pair_items(_items([("assistant", "a0"), ("user", "q1"), ("assistant", "a1")]))
    assert len(p) == 1
    assert p[0].question == "q1"


def test_no_items_no_pairs():
    assert _pairing().pair_items([]) == []


def test_groups_are_per_session():
    a = _items([("user", "q1"), ("assistant", "a1")], sid="s1")
    b = _items([("user", "q1"), ("assistant", "a1")], sid="s2", host="dsh")
    p = _pairing().pair_items(a + b)
    assert len(p) == 2
    assert {x.session_id for x in p} == {"s1", "s2"}


# ── identity ──────────────────────────────────────────────────────────


def test_source_id_format_and_traceability():
    p = _pairing().pair_items(_items([("user", "q1"), ("assistant", "a1")]))
    assert p[0].source_id == "qa_import/hermes/s1/e1"
    assert p[0].q_event_id == "e1"
    assert p[0].host == "hermes"
    assert p[0].session_id == "s1"


def test_turn_id_ordinal():
    p = _pairing().pair_items(
        _items([("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2")])
    )
    assert [x.turn_id for x in p] == [1, 2]


def test_question_timestamp_from_first_user():
    items = _items(
        [
            ("user", "q1"),
            ("user", "q2"),
            ("assistant", "a1"),
        ]
    )
    items[0].occurred_at = "2026-06-01T10:00:00Z"
    items[1].occurred_at = "2026-06-01T10:05:00Z"
    items[2].occurred_at = "2026-06-01T10:10:00Z"
    p = _pairing().pair_items(items)
    assert p[0].occurred_at == "2026-06-01T10:00:00Z"


# ── real fixture integration ──────────────────────────────────────────


def test_hermes_fixture_pairing_end_to_end():
    from v3core.importers.hermes_sessions import HermesSessionImporter

    imp = HermesSessionImporter()
    imp.reset_excluded_counts()
    from pathlib import Path

    db = Path(__file__).resolve().parent / "fixtures" / "i01" / "hermes" / "state.db"
    items = list(imp.parse(db))
    pairs = _pairing().pair_items(items)
    # s1: q(银杏) → a(记住了 + 上下文继续 + 盘位表第3版) merged
    #     q(好，继续) → a(部署 + 归档) merged
    # s2: q(steer 先停一下) → a(好，停了)
    assert len(pairs) == 3
    ginkgo = next(x for x in pairs if "银杏" in x.question)
    assert "记住了" in ginkgo.answer
    assert "上下文继续" in ginkgo.answer
    assert "盘位表更新到第 3 版" in ginkgo.answer  # consecutive asst merge
    cont = next(x for x in pairs if "好，继续" in x.question)
    assert "部署" in cont.answer
    assert "归档" in cont.answer
    steer = next(x for x in pairs if "先停一下" in x.question)
    assert steer.answer == "好，停了。"


# ── branch-aware ordering & aborted/errored assistant filtering ───────


def test_branch_aware_ordering_follows_effective_parent_id_with_identical_timestamps():
    same_ts = "2026-10-02T18:00:00Z"
    # Intentionally shuffled order + abandoned branch + identical timestamps
    items = [
        _item("assistant", "a2_new", host="pi", sid="s_br", eid="a2_new", ts=same_ts,
              provenance={"effective_parent_id": "u2_new"}),
        _item("user", "u2_old", host="pi", sid="s_br", eid="u2_old", ts=same_ts,
              provenance={"effective_parent_id": "a1"}),
        _item("assistant", "a2_old", host="pi", sid="s_br", eid="a2_old", ts=same_ts,
              provenance={"effective_parent_id": "u2_old"}),
        _item("assistant", "a1", host="pi", sid="s_br", eid="a1", ts=same_ts,
              provenance={"effective_parent_id": "u1"}),
        _item("user", "u1", host="pi", sid="s_br", eid="u1", ts=same_ts,
              provenance={"effective_parent_id": None}),
        _item("user", "u2_new", host="pi", sid="s_br", eid="u2_new", ts="2026-10-02T18:00:01Z",
              provenance={"effective_parent_id": "a1"}),
    ]
    # Make a2_new the latest leaf
    items[0].occurred_at = "2026-10-02T18:00:02Z"

    pairs = _pairing().pair_items(items)
    assert [(x.question, x.answer) for x in pairs] == [
        ("u1", "a1"),
        ("u2_new", "a2_new"),
    ]


def test_branch_aware_ordering_uses_parent_id_fallback_when_no_effective_parent():
    same_ts = "2026-10-02T18:00:00Z"
    items = [
        _item("assistant", "a1", host="pi", sid="s_pid", eid="a1", ts=same_ts,
              provenance={"parent_id": "u1"}),
        _item("user", "u1", host="pi", sid="s_pid", eid="u1", ts=same_ts,
              provenance={"parent_id": None}),
    ]
    pairs = _pairing().pair_items(items)
    assert [(x.question, x.answer) for x in pairs] == [("u1", "a1")]


def test_branch_aware_ordering_cycle_and_dangling_fallback():
    cyclic = [
        _item("user", "q1", host="pi", sid="s_cyc", eid="u1", ts="2026-10-02T18:00:01Z",
              provenance={"parent_id": "a1"}),
        _item("assistant", "a1", host="pi", sid="s_cyc", eid="a1", ts="2026-10-02T18:00:02Z",
              provenance={"parent_id": "u1"}),
    ]
    pairs_cyc = _pairing().pair_items(cyclic)
    assert [(x.question, x.answer) for x in pairs_cyc] == [("q1", "a1")]

    dangling = [
        _item("user", "q1", host="pi", sid="s_dng", eid="u1", ts="2026-10-02T18:00:01Z",
              provenance={"parent_id": None}),
        _item("assistant", "a1", host="pi", sid="s_dng", eid="a1", ts="2026-10-02T18:00:02Z",
              provenance={"parent_id": "nonexistent"}),
    ]
    pairs_dng = _pairing().pair_items(dangling)
    assert [(x.question, x.answer) for x in pairs_dng] == [("q1", "a1")]


def test_final_answer_excludes_aborted_error_and_error_message_replies():
    items = [
        _item("user", "q_aborted", host="pi", sid="s_fail", eid="u1", ts="2026-10-02T18:00:01Z"),
        _item("assistant", "partial", host="pi", sid="s_fail", eid="a1", ts="2026-10-02T18:00:02Z",
              provenance={"stop_reason": "aborted"}),
        _item("user", "q_error", host="pi", sid="s_fail", eid="u2", ts="2026-10-02T18:00:03Z"),
        _item("assistant", "boom", host="pi", sid="s_fail", eid="a2", ts="2026-10-02T18:00:04Z",
              provenance={"stop_reason": "error"}),
        _item("user", "q_errmsg", host="pi", sid="s_fail", eid="u3", ts="2026-10-02T18:00:05Z"),
        _item("assistant", "truncated", host="pi", sid="s_fail", eid="a3", ts="2026-10-02T18:00:06Z",
              provenance={"stop_reason": "stop", "error_message": "connection reset"}),
        _item("user", "q_recovered", host="pi", sid="s_fail", eid="u4", ts="2026-10-02T18:00:07Z"),
        _item("assistant", "partial retry", host="pi", sid="s_fail", eid="a4a", ts="2026-10-02T18:00:08Z",
              provenance={"stop_reason": "aborted"}),
        _item("assistant", "good answer", host="pi", sid="s_fail", eid="a4b", ts="2026-10-02T18:00:09Z",
              provenance={"stop_reason": "stop"}),
    ]
    pairs = _pairing().pair_items(items)
    assert len(pairs) == 1
    assert pairs[0].question == "q_recovered"
    assert pairs[0].answer == "good answer"


def test_pi_fixture_pairing_end_to_end():
    from pathlib import Path
    from v3core.importers.pi_sessions import PiSessionImporter

    session = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "i01"
        / "pi"
        / "--C--work--migration-project--"
        / "2026-10-02T17-31-41-982Z_01a0fdab-fc1d-74a7-80f2-31beea48a420.jsonl"
    )
    imp = PiSessionImporter()
    imp.reset_excluded_counts()
    items = list(imp.parse(session))
    pairs = _pairing().pair_items(items)

    assert len(pairs) == 3
    assert [p.turn_id for p in pairs] == [1, 2, 3]
    assert "存储迁移" in pairs[0].question
    assert "银杏" in pairs[0].answer
    assert "盘位清单" in pairs[1].question
    assert "盘位核对表-2026.xlsx" in pairs[1].answer
    assert "下周硬件" in pairs[2].question
    assert "冻结在这一版" in pairs[2].answer


def test_pi_branched_session_with_aborted_reply_end_to_end(tmp_path):
    import json
    from v3core.importers.pi_sessions import PiSessionImporter

    same_ts = "2026-10-02T19:00:00.000Z"
    records = [
        {"type": "session", "version": 3, "id": "pi-e2e-branch", "timestamp": same_ts, "cwd": "/tmp"},
        {"type": "message", "id": "u1", "parentId": None, "timestamp": same_ts,
         "message": {"role": "user", "content": "What is the codename?"}},
        {"type": "message", "id": "a1_abort", "parentId": "u1", "timestamp": same_ts,
         "message": {"role": "assistant", "content": [{"type": "text", "text": "Um..."}], "stopReason": "aborted"}},
        {"type": "message", "id": "a1_ok", "parentId": "a1_abort", "timestamp": same_ts,
         "message": {"role": "assistant", "content": [{"type": "text", "text": "North Star."}], "stopReason": "stop"}},
        # Abandoned branch
        {"type": "message", "id": "u2_old", "parentId": "a1_ok", "timestamp": same_ts,
         "message": {"role": "user", "content": "Wrong branch question"}},
        {"type": "message", "id": "a2_old", "parentId": "u2_old", "timestamp": same_ts,
         "message": {"role": "assistant", "content": [{"type": "text", "text": "Wrong branch answer"}], "stopReason": "stop"}},
        # Active branch
        {"type": "custom", "customType": "note", "id": "c_mid", "parentId": "a1_ok", "timestamp": same_ts},
        {"type": "message", "id": "u2_new", "parentId": "c_mid", "timestamp": same_ts,
         "message": {"role": "user", "content": "Which region?"}},
        {"type": "message", "id": "a2_err", "parentId": "u2_new", "timestamp": same_ts,
         "message": {"role": "assistant", "content": [{"type": "text", "text": "err"}], "stopReason": "error", "errorMessage": "timeout"}},
        {"type": "message", "id": "a2_new", "parentId": "a2_err", "timestamp": same_ts,
         "message": {"role": "assistant", "content": [{"type": "text", "text": "us-west-2"}], "stopReason": "stop"}},
    ]
    jsonl = tmp_path / "pi_branch_e2e.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    imp = PiSessionImporter()
    imp.reset_excluded_counts()
    items = list(imp.parse(jsonl))
    pairs = _pairing().pair_items(items)

    assert [(p.question, p.answer) for p in pairs] == [
        ("What is the codename?", "North Star."),
        ("Which region?", "us-west-2"),
    ]
    assert imp.excluded_counts.get("skipped_abandoned_branch", 0) == 2
    assert imp.excluded_counts.get("skipped_aborted", 0) == 2
