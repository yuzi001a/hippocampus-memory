# -*- coding: utf-8 -*-
"""Focused unit tests for the single-pass host-event pipeline and DeliveryAccumulator.

All tests run completely offline without PostgreSQL.
"""
from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

import pytest

import v3core
from v3core import V3Core, _safe_err
from v3core import _host_event_pipeline as pipeline
from v3core import assistant_delivery as AD
from v3core import host_events as HE
from v3core.ingest import LiveBuffer


@pytest.fixture()
def isolated_core(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Lightweight V3Core with local durable LiveBuffer and no PG/observer."""
    import v3core.observer as obs_mod

    monkeypatch.setattr(obs_mod, "maybe_observe", lambda *a, **k: None)
    base = tmp_path / "pipeline-core"
    core = V3Core(profile="default")
    cfg = {"basePath": str(base)}
    core._config = cfg
    buf = LiveBuffer(pg=None, config=cfg)
    buf._start_writer = lambda: None
    core._live_buffer = buf
    core._pg = None
    try:
        yield core
    finally:
        timer = getattr(core, "_qa_flush_timer", None)
        if timer:
            timer.cancel()
        try:
            core.shutdown(timeout=0.2)
        except Exception:
            pass
        shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------------------
# 1. Single-pass classify_host_event call count spy
# ---------------------------------------------------------------------------


def test_sync_turn_calls_classify_host_event_once_per_valid_message(
    isolated_core: V3Core,
    monkeypatch: pytest.MonkeyPatch,
):
    """V3Core.sync_turn must invoke classify_host_event exactly once per valid message."""
    real_classify = HE.classify_host_event
    calls: list[dict] = []

    def spy_classify(*, role, content, display_kind=None, session_source=None, host=None):
        calls.append(
            {
                "role": role,
                "content": content,
                "display_kind": display_kind,
                "session_source": session_source,
                "host": host,
            }
        )
        return real_classify(
            role=role,
            content=content,
            display_kind=display_kind,
            session_source=session_source,
            host=host,
        )

    monkeypatch.setattr(HE, "classify_host_event", spy_classify)

    messages = [
        {"id": "m1", "role": "user", "content": "Hello world", "timestamp": "2026-10-04T01:00:00Z"},
        {"id": "m2", "role": "tool", "content": "tool output", "tool_calls": [{"name": "read"}]},
        {"id": "m3", "role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY]"},
        {"id": "m4", "role": "user", "content": "todo snapshot", "_todo_snapshot_synthetic": True},
        {"id": "m5", "role": "assistant", "content": "Hi there!", "timestamp": "2026-10-04T01:00:05Z"},
        {"id": "m6", "role": "user", "content": "[ASYNC DELEGATION BATCH COMPLETE — d1]"},
        {"id": "m7", "role": "assistant", "content": "Async report ready"},
        "not-a-dict-should-be-skipped",
    ]

    receipt = isolated_core.sync_turn("sess-single-pass", messages, host="hermes")
    assert receipt is not None
    assert receipt["ok"] is True
    # 7 valid dict messages; the non-dict entry is skipped without classifying.
    assert len(calls) == 7
    assert [c["content"] for c in calls] == [m["content"] for m in messages[:-1]]
    assert all(c["host"] == "hermes" for c in calls)


def test_classify_snapshot_forwards_row_host_to_classify_host_event():
    """Non-hermes hosts must not trigger Hermes text-prefix classification."""
    messages = [
        {"id": "u1", "role": "user", "content": "[ASYNC DELEGATION BATCH COMPLETE — d1]"},
        {
            "id": "u2",
            "role": "user",
            "content": "[ASYNC DELEGATION BATCH COMPLETE — d2]",
            "host": "hermes",
        },
    ]
    snap = pipeline.classify_snapshot(messages, call_host="codex")
    assert len(snap.rows) == 2
    assert snap.rows[0].row_host == "codex"
    assert snap.rows[0].kind == HE.HOST_EVENT_REAL_USER
    assert snap.rows[1].row_host == "hermes"
    assert snap.rows[1].kind == HE.HOST_EVENT_ASYNC_BOUNDARY


# ---------------------------------------------------------------------------
# 2. Direct unit tests for classify_snapshot
# ---------------------------------------------------------------------------


def test_classify_snapshot_builds_rows_and_fingerprints_in_single_pass():
    ts_u1 = "2026-10-04T02:00:00+00:00"
    ts_u2 = "2026-10-04T02:01:00+00:00"
    messages = [
        "skip-me",
        {"id": "u1", "role": " USER ", "content": "First question", "timestamp": ts_u1},
        {"id": "a1", "role": "Assistant", "content": "First answer", "timestamp": "2026-10-04T02:00:10+00:00"},
        {"id": "b1", "role": "user", "content": "[IMPORTANT: Background process p1 completed]"},
        {"id": "a2", "role": "assistant", "content": "Background result"},
        {"id": "u2", "role": "user", "content": "Second question", "timestamp": ts_u2},
        {"role": "assistant", "content": "Fallback answer without id or ts"},
    ]

    snap = pipeline.classify_snapshot(messages, call_host="hermes")

    assert len(snap.rows) == 6
    assert [r.index for r in snap.rows] == [1, 2, 3, 4, 5, 6]
    assert snap.rows[0].role == "user"
    assert snap.rows[0].kind == HE.HOST_EVENT_REAL_USER
    assert snap.rows[0].cursor_key == "hermes|u1"
    assert snap.rows[0].row_host == "hermes"
    assert snap.rows[0].reliable is True
    assert snap.rows[0].todo_snapshot_synthetic is False

    assert snap.rows[1].role == "assistant"
    assert snap.rows[1].kind == HE.HOST_EVENT_NORMAL_ASSISTANT

    assert snap.rows[2].kind == HE.HOST_EVENT_ASYNC_BOUNDARY
    assert snap.rows[5].reliable is False
    assert snap.rows[5].key.startswith("fb:assistant|")

    # Last real user index points to messages[5] ("u2")
    assert snap.last_real_user_idx == 5

    # Provider user digests and timestamp epochs recorded for u1 and u2
    d_u1 = v3core._assistant_content_digest("First question")
    d_u2 = v3core._assistant_content_digest("Second question")
    assert snap.provider_user_digests[("hermes", d_u1)] == "u1"
    assert snap.provider_user_digests[("hermes", d_u2)] == "u2"
    assert snap.provider_user_ts_epochs[("hermes", d_u1)] == [
        (datetime(2026, 10, 4, 2, 0, 0, tzinfo=timezone.utc).timestamp(), "u1")
    ]

    # Reliable assistant fingerprints recorded for a1 (under u:u1) and a2 (under b:b1),
    # while fallback assistant row is NOT in reliable_fps.
    d_a1 = v3core._assistant_content_digest("First answer")
    d_a2 = v3core._assistant_content_digest("Background result")
    d_fb = v3core._assistant_content_digest("Fallback answer without id or ts")
    assert ("hermes", "u:u1", "assistant", d_a1) in snap.reliable_fps
    assert ("hermes", "b:b1", "assistant", d_a2) in snap.reliable_fps
    assert ("hermes", d_u1, "assistant", d_a1) in snap.reliable_user_fps
    assert ("hermes", "assistant", d_a1) in snap.reliable_session_fps
    assert ("hermes", "assistant", d_a2) in snap.reliable_session_fps
    assert ("hermes", "assistant", d_fb) not in snap.reliable_session_fps


# ---------------------------------------------------------------------------
# 3. _todo_snapshot_synthetic detection & sync_turn handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "msg,expected",
    [
        ({"role": "user", "content": "x", "_todo_snapshot_synthetic": True}, True),
        ({"role": "user", "content": "x", "_todo_snapshot_synthetic": False}, False),
        ({"role": "user", "content": "x", "_todo_snapshot_synthetic": 1}, False),
        ({"role": "user", "content": "x", "_todo_snapshot_synthetic": "true"}, False),
        ({"role": "user", "content": "x"}, False),
        ("not-a-dict", False),
    ],
)
def test_is_todo_snapshot_synthetic_strict_bool(msg, expected):
    assert pipeline.is_todo_snapshot_synthetic(msg) is expected


def test_sync_turn_acknowledges_todo_snapshot_synthetic_without_enqueuing(
    isolated_core: V3Core,
):
    msgs = [
        {"id": "todo-1", "role": "user", "content": "Synthetic todo list", "_todo_snapshot_synthetic": True},
    ]
    receipt = isolated_core.sync_turn("sess-todo", msgs, host="hermes")
    assert receipt is not None
    assert receipt["ok"] is True
    assert receipt["accepted"] == []
    assert receipt["events"] == {}

    ctx = isolated_core.get_session_context("sess-todo")
    assert "hermes|todo-1" in ctx.synced_message_ids

    # Replay is an idempotent duplicate
    receipt2 = isolated_core.sync_turn("sess-todo", msgs, host="hermes")
    assert receipt2["duplicate"] == ["todo-1"]


# ---------------------------------------------------------------------------
# 4. Tool-role classification parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw_role", ["tool", "tool_call", "tool_result", "function", "TOOL", " Function "])
def test_tool_role_classification_parity(raw_role: str):
    snap = pipeline.classify_snapshot(
        [{"id": f"t-{raw_role}", "role": raw_role, "content": "payload"}],
        call_host="hermes",
    )
    assert len(snap.rows) == 1
    row = snap.rows[0]
    assert row.role in HE._TOOL_ROLES
    assert row.kind == HE.HOST_EVENT_NORMAL_TOOL
    assert row.is_tool is True
    assert pipeline.is_tool_host_event(row.kind, row.role) is True


def test_sync_turn_collects_tool_context_for_all_tool_roles(isolated_core: V3Core):
    msgs = [
        {"id": "u1", "role": "user", "content": "Run checks"},
        {"id": "t1", "role": "tool", "content": "r1", "tool_calls": [{"name": "bash"}]},
        {"id": "t2", "role": "tool_call", "content": "r2", "tool_calls": [{"name": "grep"}]},
        {"id": "t3", "role": "tool_result", "content": "r3", "tool_results": [{"ok": True}]},
        {"id": "t4", "role": "function", "content": "r4", "tool_result": [{"code": 0}]},
    ]
    receipt = isolated_core.sync_turn("sess-tools", msgs, host="hermes")
    assert receipt["ok"] is True
    assert receipt["accepted"] == ["u1"]

    ctx = isolated_core.get_session_context("sess-tools")
    pending = isolated_core._get_context_pending(ctx, "hermes")
    assert pending is not None
    assert pending["tool_calls"] == [{"name": "bash"}, {"name": "grep"}]
    assert pending["tool_results"] == [{"ok": True}, {"code": 0}]
    for tid in ("t1", "t2", "t3", "t4"):
        assert f"hermes|{tid}" in ctx.synced_message_ids


# ---------------------------------------------------------------------------
# 5. DeliveryAccumulator transitions & fallback-ID promotion
# ---------------------------------------------------------------------------


def test_delivery_accumulator_transitions_and_transparency():
    t0 = datetime(2026, 10, 4, 3, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 10, 4, 3, 5, 0, tzinfo=timezone.utc)
    acc = AD.DeliveryAccumulator(session_id="s1", default_host="hermes")

    # Assistant before any boundary is ignored
    acc.observe(kind=HE.HOST_EVENT_NORMAL_ASSISTANT, event_id="a0", content="orphan")
    assert acc.open_group is None

    # Empty boundary followed by another boundary is discarded
    acc.observe(kind=HE.HOST_EVENT_ASYNC_BOUNDARY, event_id="b-empty", started_at=t0)
    assert acc.open_group is not None
    acc.observe(kind=HE.HOST_EVENT_NEW_ROOT, event_id="b1", started_at=t1)

    # Transparent rows do not close or append
    acc.observe(kind=HE.HOST_EVENT_CONTROL, event_id="c1", content="[System: note]")
    acc.observe(kind=HE.HOST_EVENT_CONTINUATION, event_id="k1", content="[STILL IN PROGRESS]")
    acc.observe(kind=HE.HOST_EVENT_TERMINAL, event_id="term1", content="Operation interrupted")
    acc.observe(kind=HE.HOST_EVENT_NORMAL_TOOL, event_id="tool1", content="tool out")
    acc.observe(kind=HE.HOST_EVENT_NORMAL_ASSISTANT, event_id="a-empty", content="   ")

    # Contiguous non-empty assistant rows append
    acc.observe(kind=HE.HOST_EVENT_NORMAL_ASSISTANT, event_id="a1", content="Part 1")
    acc.observe(kind=HE.HOST_EVENT_NORMAL_ASSISTANT, event_id="a2", content="Part 2")

    # Real user closes the open group
    acc.observe(kind=HE.HOST_EVENT_REAL_USER, event_id="u1", content="Thanks")
    assert acc.open_group is None

    groups = acc.finalize()
    assert len(groups) == 1
    g = groups[0]
    assert g.trigger_event_id == "b1"
    assert g.trigger_kind == HE.HOST_EVENT_NEW_ROOT
    assert g.host == "hermes"
    assert g.session_id == "s1"
    assert g.started_at == t1
    assert g.event_ids == ["a1", "a2"]
    assert g.segments == [("a1", "Part 1"), ("a2", "Part 2")]
    assert g.content == "Part 1\nPart 2"

    # finalize() is idempotent
    assert acc.finalize() == groups


def test_delivery_accumulator_promote_event_id():
    acc = AD.DeliveryAccumulator(session_id="s-promo", default_host="hermes")
    assert acc.promote_event_id("fb:assistant|123", "prov-1") is False

    acc.open_boundary(trigger_event_id="b1", trigger_kind=HE.HOST_EVENT_ASYNC_BOUNDARY)
    acc.append_assistant(event_id="fb:assistant|123", content="Autonomous output")
    assert acc.promote_event_id("fb:assistant|missing", "prov-1") is False
    assert acc.promote_event_id("fb:assistant|123", "prov-1") is True

    groups = acc.finalize()
    assert len(groups) == 1
    assert groups[0].event_ids == ["prov-1"]
    assert groups[0].segments == [("prov-1", "Autonomous output")]
    assert groups[0].content == "Autonomous output"


def test_sync_turn_delivery_write_uses_module_attribute_and_is_non_blocking(
    isolated_core: V3Core,
    monkeypatch: pytest.MonkeyPatch,
):
    written: list[AD.DeliveryGroup] = []

    def spy_write_delivery(pg, group, *, strict=False, authoritative=False, embed_cfg=None, embed_policy=None):
        written.append(group)
        raise RuntimeError("simulated db error password=secret-token")

    monkeypatch.setattr(AD, "write_delivery", spy_write_delivery)

    msgs = [
        {"id": "b1", "role": "user", "content": "[ASYNC DELEGATION BATCH COMPLETE — d1]"},
        {"id": "a1", "role": "assistant", "content": "Autonomous summary"},
    ]
    # Error in write_delivery must NOT fail sync_turn
    receipt = isolated_core.sync_turn("sess-del-err", msgs, host="hermes")
    assert receipt is not None
    assert receipt["ok"] is True
    assert len(written) == 1
    assert written[0].trigger_event_id == "b1"
    assert written[0].event_ids == ["a1"]
    assert written[0].segments == [("a1", "Autonomous summary")]


# ---------------------------------------------------------------------------
# 6. Public API & two-arg / three-arg sync_turn compatibility
# ---------------------------------------------------------------------------


def test_sync_turn_two_arg_and_three_arg_and_public_symbols(isolated_core: V3Core):
    # Public symbols remain exported
    assert hasattr(v3core, "V3Core")
    assert hasattr(v3core, "_safe_err")
    assert callable(_safe_err)
    assert "secret" not in _safe_err(RuntimeError("postgresql://user:secret@localhost/db"))

    # Two-argument call (legacy fallback used by v3-hermes-plugin)
    r2 = isolated_core.sync_turn(
        "sess-compat-2",
        [{"id": "m1", "role": "user", "content": "Two arg call"}],
    )
    assert r2 is not None
    assert r2["ok"] is True
    assert r2["accepted"] == ["m1"]

    # Three-argument call with host keyword (primary path in v3-hermes-plugin)
    r3 = isolated_core.sync_turn(
        "sess-compat-3",
        [{"id": "m2", "role": "user", "content": "Three arg call"}],
        host="hermes",
    )
    assert r3 is not None
    assert r3["ok"] is True
    assert r3["host"] == "hermes"
    assert r3["accepted"] == ["m2"]
