"""Offline deterministic tests for 4.23.4:
  - Part A: fb:assistant| reverse-order promotion & whitespace shadow dedupe
  - Part B: PII-free delivery baseline observability (v3_get + v3_health)
  - Part C: 6-scenario isolated acceptance harness (--offline + prod guards)
"""
from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

_V3CORE_ROOT = Path(__file__).resolve().parents[1]
if str(_V3CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(_V3CORE_ROOT))


# ── Part A: fb:assistant| reverse-order promotion & double-answer guard ─────

def test_reverse_order_fb_assistant_promotes_in_livebuffer_before_flush(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pend: flushed_qa.append((sid, dict(pend))) or True)

    # Turn 1 arrives before Hermes stamps _row_id/timestamp on assistant message
    r1 = core.sync_turn(
        "s-rev-lb",
        [
            {"_row_id": 1001, "role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1-reply"},
        ],
        host="hermes",
    )
    assert r1["ok"] is True

    # Turn 2 reloads Turn 1 WITH numeric _row_id=1002 while Turn 1 is still pending in LiveBuffer
    r2 = core.sync_turn(
        "s-rev-lb",
        [
            {"_row_id": 1001, "role": "user", "content": "Q1"},
            {"_row_id": 1002, "role": "assistant", "content": "A1-reply"},
            {"_row_id": 1003, "role": "user", "content": "Q2"},
            {"_row_id": 1004, "role": "assistant", "content": "A2-reply"},
        ],
        host="hermes",
    )
    assert r2["ok"] is True

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    event_ids = [str(m.get("event_id") or "") for m in captured_meta]
    assert event_ids == ["1001", "1002", "1003", "1004"]
    assert not any(eid.startswith("fb:") for eid in event_ids)
    assert len(flushed_qa) == 1
    assert flushed_qa[0][1]["a"] == "A1-reply"
    assert flushed_qa[0][1]["a_event_ids"] == ["1002"]


def test_reverse_order_fb_assistant_promotes_in_pg_across_restart(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    promoted_calls: list[dict] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

        def promote_fallback_event_id(
            self,
            session_id,
            fb_event_id,
            canonical_event_id,
            *,
            host="",
            anchor_user_event_id="",
            timestamp=None,
        ):
            promoted_calls.append(
                {
                    "session_id": session_id,
                    "fb_event_id": fb_event_id,
                    "canonical_event_id": canonical_event_id,
                    "host": host,
                    "anchor_user_event_id": anchor_user_event_id,
                }
            )
            return True

    # Simulate fresh V3Core after restart (no in-memory _fallback_assistant_fps)
    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf

    r = core.sync_turn(
        "s-rev-pg",
        [
            {"_row_id": 2001, "role": "user", "content": "Q1"},
            {"_row_id": 2002, "role": "assistant", "content": "A1-reply"},
        ],
        host="hermes",
    )
    assert r["ok"] is True
    assert len(promoted_calls) == 1
    assert promoted_calls[0]["anchor_user_event_id"] == "2001"
    assert promoted_calls[0]["canonical_event_id"] == "2002"
    assert promoted_calls[0]["fb_event_id"].startswith("fb:assistant|")

    # Only Q1 (2001) should be enqueued as new; 2002 was promoted from existing fb row
    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)
    assert [str(m.get("event_id") or "") for m in captured_meta] == ["2001"]


def test_fb_shadow_dedupe_normalizes_whitespace(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf

    core.sync_turn(
        "s-ws-dedupe",
        [
            {"_row_id": 3001, "role": "user", "content": "Q1"},
            {"_row_id": 3002, "role": "assistant", "content": "A1-reply"},
            {"role": "assistant", "content": "A1-reply\n"},
        ],
        host="hermes",
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    assert [str(m.get("event_id") or "") for m in captured_meta] == ["3001", "3002"]


def test_late_merge_into_qa_does_not_double_identical_fb_answer():
    from v3core import V3Core

    core = V3Core.__new__(V3Core)
    remembered = []
    res = core._late_merge_into_qa(
        pg=object(),
        qa_row=(99, "A1-reply", ["fb:assistant|deadbeef"], "Q1"),
        msg_id="1002",
        content="A1-reply\n",
        remember=lambda: remembered.append(True),
    )
    assert res == "already_merged"
    assert remembered == [True]


# ── Part B: PII-free delivery baseline observability ────────────────────────

def test_delivery_baseline_records_receipts_and_is_pii_free(tmp_path):
    from v3core import V3Core
    from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
    from v3core.delivery_baseline import get_delivery_baseline_tracker
    from v3core.tools.api_get import V3_GET_SCHEMA, handle_v3_get
    from v3core.tools.health import handle_v3_health

    assert "delivery_baseline" in V3_GET_SCHEMA["parameters"]["properties"]["target"]["enum"]

    tracker = get_delivery_baseline_tracker()
    tracker.reset()

    (tmp_path / "identity_block.md").write_text("SECRET_MEMORY_TOKEN_XYZ 身份核心", encoding="utf-8")

    core = V3Core.__new__(V3Core)
    core._config = {"basePath": str(tmp_path), "inject": {"max_chars": 10000}}
    core._active_session_id = "s-obs-1"
    core._session_contexts = {}
    core._injector = None
    core._pg_pool = None
    core._pg = None
    core._pg_was_connected = False
    core._identity_block = None
    core._identity_block_mtime = 0.0
    core._situation_overview = None
    core._situation_overview_mtime = 0.0
    core._derived_context_status = {}
    core._get_base_path = lambda: tmp_path
    core._store = SimpleNamespace(get_index=lambda: {"files": {}})
    def _prefetch_block(query, session_id="", *, max_chars=None, deadline=None, read_context=None, trace=None, **_kw):
        text = "SECRET_MEMORY_TOKEN_XYZ 回答内容"
        if trace is not None and callable(getattr(trace, "injection_position", None)):
            trace.injection_position(
                "qa_sync/hermes/s-obs-1/1",
                position=1,
                char_offset=0,
                char_len=len(text),
                unit_kind="qa",
            )
        return text

    core.prefetch_to_context_block = _prefetch_block

    secret_query = "SECRET_QUERY_PII_ABC"
    out = core.build_memory_context(secret_query, session_id="s-obs-1")
    assert "SECRET_MEMORY_TOKEN_XYZ" in out

    # Timeout path also records a degraded receipt before re-raising PDE
    expired = PrefetchDeadline(budget_s=0.0)
    with pytest.raises(PrefetchDeadlineExceeded):
        core.build_memory_context(secret_query, session_id="s-obs-1", deadline=expired)

    api_res = json.loads(
        handle_v3_get({"target": "delivery_baseline", "session_id": "s-obs-1", "limit": 5}, core=core)
    )
    assert api_res["success"] is True
    assert api_res["summary"]["sample_count"] == 2
    assert api_res["summary"]["timeout_count"] == 1
    assert api_res["summary"]["degraded_count"] == 1
    non_timeout = [r for r in api_res["recent"] if not r["timed_out"]][0]
    assert non_timeout["delivered_unit_count"] >= 2
    assert "qa" in non_timeout["admitted_layers"]
    assert "identity" in non_timeout["admitted_layers"]
    assert "qa_sync/hermes/s-obs-1/1" in non_timeout["admitted_source_ids"]
    serialized = json.dumps(api_res, ensure_ascii=False)
    assert secret_query not in serialized
    assert "SECRET_MEMORY_TOKEN_XYZ" not in serialized

    health_res = json.loads(handle_v3_health({}, core=core, effective_config=core._config))
    assert "delivery_baseline" in health_res["checks"]
    assert health_res["checks"]["delivery_baseline"]["sample_count"] == 2


def test_build_memory_context_degrades_to_base_layers_on_query_recall_timeout(tmp_path):
    from v3core import V3Core
    from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
    from v3core.delivery_baseline import get_delivery_baseline_tracker
    from v3core.tools.api_get import handle_v3_get

    tracker = get_delivery_baseline_tracker()
    tracker.reset()

    (tmp_path / "identity_block.md").write_text("身份核心：稳态锚点", encoding="utf-8")

    core = V3Core.__new__(V3Core)
    core._config = {"basePath": str(tmp_path), "inject": {"max_chars": 10000}}
    core._active_session_id = "s-timeout-fallback"
    core._session_contexts = {}
    core._injector = None
    core._pg_pool = None
    core._pg = None
    core._pg_was_connected = False
    core._identity_block = None
    core._identity_block_mtime = 0.0
    core._situation_overview = None
    core._situation_overview_mtime = 0.0
    core._derived_context_status = {}
    core._get_base_path = lambda: tmp_path
    core._store = SimpleNamespace(get_index=lambda: {"files": {}})

    def _timeout_prefetch(query, session_id="", *, max_chars=None, deadline=None, read_context=None, trace=None, **_kw):
        raise PrefetchDeadlineExceeded("sql timeout", deadline=deadline, context="SQL")

    core.prefetch_to_context_block = _timeout_prefetch

    # Turn 1: identity base layer is available -> degrade gracefully instead of returning 0 chars
    out = core.build_memory_context(
        "query 1",
        session_id="s-timeout-fallback",
        deadline=PrefetchDeadline(budget_s=6.5),
    )
    assert "身份核心：稳态锚点" in out

    # Turn 2 on same session: identity deduped -> no base layer left -> must raise PDE
    with pytest.raises(PrefetchDeadlineExceeded):
        core.build_memory_context(
            "query 2",
            session_id="s-timeout-fallback",
            deadline=PrefetchDeadline(budget_s=6.5),
        )

    api_res = json.loads(
        handle_v3_get({"target": "delivery_baseline", "session_id": "s-timeout-fallback", "limit": 5}, core=core)
    )
    assert api_res["summary"]["sample_count"] == 2
    assert api_res["summary"]["timeout_count"] == 2
    assert api_res["summary"]["empty_delivery_count"] == 1
    non_empty = [r for r in api_res["recent"] if r["delivered_chars"] > 0]
    assert len(non_empty) == 1
    first_rec = non_empty[0]
    assert first_rec["delivered_chars"] > 0
    assert first_rec["timed_out"] is True
    assert first_rec["timeout_context"] == "SQL"
    assert first_rec["degraded"] is True
    assert "prefetch_deadline_exceeded" in first_rec["degraded_reasons"]
    assert "identity" in first_rec["admitted_layers"]


# ── Part C: 6-scenario acceptance harness & production safety guards ────────

def test_acceptance_harness_prod_guards_and_offline_6_scenarios(tmp_path):
    from eval.review_acceptance_harness import (
        run_acceptance,
        validate_isolated_base_path,
        validate_isolated_dsn,
    )

    with pytest.raises(ValueError):
        validate_isolated_dsn("host=10.0.0.5 port=55441 dbname=test")
    with pytest.raises(ValueError):
        validate_isolated_dsn("host=127.0.0.1 port=5433 dbname=test")
    with pytest.raises(ValueError):
        validate_isolated_dsn("host=127.0.0.1 port=55441 dbname=v3embeddings")
    with pytest.raises(ValueError):
        validate_isolated_base_path(Path.home() / ".v3-core" / "profiles" / "default")

    ok_fields = validate_isolated_dsn("host=127.0.0.1 port=55441 dbname=accept_tmp user=postgres")
    assert ok_fields["port"] == "55441"
    assert validate_isolated_base_path(tmp_path) == tmp_path.resolve()

    report = run_acceptance(mode="offline")
    assert report["verdict"] == "PASS", json.dumps(report, ensure_ascii=False, indent=2)
    assert report["passed_count"] == 6
    assert report["failed_count"] == 0
    assert len(report["scenarios"]) == 6
    assert all(s["passed"] is True for s in report["scenarios"])
    summary = report["delivery_baseline_summary"]
    assert summary["admitted_layers"].get("qa", 0) >= 1
    assert summary["admitted_layers"].get("identity", 0) >= 1
    assert summary["degraded_count"] == 1
    assert summary["max_delivered_chars"] < 5000


def test_real_llm_factory_uses_gateway_adapter(monkeypatch):
    from eval import review_acceptance_harness as rah
    from v3core import topic_v2 as tv

    captured: list[dict] = []
    stub_adapter = lambda msgs: "{}"
    monkeypatch.setattr(
        tv,
        "make_gateway_llm_fn",
        lambda cfg: captured.append(dict(cfg)) or stub_adapter,
    )
    factory = rah._real_llm_factory({"llm": {"model": "test-m"}})
    assert captured == [{"llm": {"model": "test-m"}}]
    assert factory("s1") is stub_adapter


def test_fb_shadow_suppressed_when_user_anchor_loses_row_id_or_boundary_intervenes(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pend: flushed_qa.append((sid, dict(pend))) or True)

    core.sync_turn(
        "s-drift",
        [
            {"_row_id": 1211562, "role": "user", "content": "Q1-drift"},
            {"_row_id": 1211570, "role": "assistant", "content": "A1-drift"},
        ],
        host="hermes",
    )
    # Turn 2: U1 lost _row_id and A1 appears as metadata-less fb shadow before U2
    core.sync_turn(
        "s-drift",
        [
            {"role": "user", "content": "Q1-drift"},
            {"role": "assistant", "content": "A1-drift"},
            {"_row_id": 1211571, "role": "user", "content": "Q2-drift"},
            {"_row_id": 1211572, "role": "assistant", "content": "A2-drift"},
        ],
        host="hermes",
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    event_ids = [str(m.get("event_id") or "") for m in captured_meta]
    assert not any(eid.startswith("fb:assistant|") for eid in event_ids)
    assert "1211562" in event_ids and "1211570" in event_ids
    assert "1211571" in event_ids and "1211572" in event_ids


def test_fb_shadow_suppressed_across_restart_via_pg_check(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    pg_checks: list[dict] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

        def has_reliable_assistant_content(
            self,
            session_id,
            content,
            *,
            host="",
            anchor_user_event_id="",
            anchor_user_content="",
        ):
            pg_checks.append({"sid": session_id, "content": content, "host": host})
            return content.strip() == "A0-before-restart"

    # Fresh V3Core simulating post-restart empty in-memory caches
    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf

    core.sync_turn(
        "s-restart-pg",
        [
            {"role": "assistant", "content": "A0-before-restart"},
            {"_row_id": 1211562, "role": "user", "content": "Q1"},
            {"_row_id": 1211570, "role": "assistant", "content": "A1"},
        ],
        host="hermes",
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    assert len(pg_checks) == 1
    assert [str(m.get("event_id") or "") for m in captured_meta] == ["1211562", "1211570"]


def test_fb_legitimate_cross_turn_identical_reply_not_suppressed_across_two_turns(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

        def has_reliable_assistant_content(self, *_a, **_kw):
            return False

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf

    core.sync_turn(
        "s-two-turn-ok",
        [
            {"_row_id": 2001, "role": "user", "content": "Q1"},
            {"_row_id": 2002, "role": "assistant", "content": "OK"},
        ],
        host="hermes",
    )
    core.sync_turn(
        "s-two-turn-ok",
        [
            {"_row_id": 2001, "role": "user", "content": "Q1"},
            {"_row_id": 2002, "role": "assistant", "content": "OK"},
            {"_row_id": 2003, "role": "user", "content": "Q2"},
            {"role": "assistant", "content": "OK"},
        ],
        host="hermes",
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    event_ids = [str(m.get("event_id") or "") for m in captured_meta]
    assert len(event_ids) == 4
    assert event_ids[-1].startswith("fb:assistant|")


def test_hermes_re_serialized_ts_user_and_fb_assistant_pair_creates_zero_phantom_empty_qa(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pend: flushed_qa.append((sid, dict(pend))) or True)

    t1 = "2026-12-21T16:45:00.123456+00:00"
    t2 = "2026-12-21T16:46:00.123456+00:00"
    t3 = "2026-12-21T16:47:00.123456+00:00"

    # Turn 1: numeric IDs + timestamps
    core.sync_turn(
        "s-ts-phantom",
        [
            {"_row_id": 1211702, "role": "user", "content": "重启完成", "timestamp": t1},
            {"_row_id": 1211711, "role": "assistant", "content": "A1-reply", "timestamp": t1},
        ],
        host="hermes",
    )
    # Turn 2: Turn 1 re-serialized without _row_id (user keeps timestamp -> ts:, assistant loses -> fb:)
    core.sync_turn(
        "s-ts-phantom",
        [
            {"role": "user", "content": "重启完成", "timestamp": t1},
            {"role": "assistant", "content": "A1-reply"},
            {"_row_id": 1211712, "role": "user", "content": "Q2", "timestamp": t2},
            {"_row_id": 1211713, "role": "assistant", "content": "A2-reply", "timestamp": t2},
        ],
        host="hermes",
    )
    # Turn 3: Turn 2 re-serialized without _row_id + new Turn 3
    core.sync_turn(
        "s-ts-phantom",
        [
            {"role": "user", "content": "Q2", "timestamp": t2},
            {"role": "assistant", "content": "A2-reply"},
            {"_row_id": 1211714, "role": "user", "content": "Q3", "timestamp": t3},
            {"_row_id": 1211715, "role": "assistant", "content": "A3-reply", "timestamp": t3},
        ],
        host="hermes",
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    event_ids = [str(m.get("event_id") or "") for m in captured_meta]
    assert not any(eid.startswith(("ts:", "fb:")) for eid in event_ids)
    assert event_ids == ["1211702", "1211711", "1211712", "1211713", "1211714", "1211715"]
    assert len(flushed_qa) == 2
    assert [(p["q_msg_id"], p["q"], p["a"]) for _, p in flushed_qa] == [
        ("1211702", "重启完成", "A1-reply"),
        ("1211712", "Q2", "A2-reply"),
    ]
    assert all(p["a"].strip() for _, p in flushed_qa)


def test_cross_restart_ts_user_and_fb_assistant_pair_creates_zero_phantom_empty_qa(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []
    t0 = "2026-12-21T16:40:00.100000+00:00"
    t1 = "2026-12-21T16:45:00.200000+00:00"

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

        def has_reliable_user_message(self, session_id, content, *, host="", timestamp=None):
            return content.strip() == "Q0-before-restart" and timestamp is not None

        def has_reliable_assistant_content(self, session_id, content, *, host="", anchor_user_event_id="", anchor_user_content=""):
            return content.strip() == "A0-before-restart"

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pend: flushed_qa.append((sid, dict(pend))) or True)

    core.sync_turn(
        "s-restart-ts",
        [
            {"role": "user", "content": "Q0-before-restart", "timestamp": t0},
            {"role": "assistant", "content": "A0-before-restart"},
            {"_row_id": 1211702, "role": "user", "content": "Q1", "timestamp": t1},
            {"_row_id": 1211711, "role": "assistant", "content": "A1", "timestamp": t1},
        ],
        host="hermes",
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    assert [str(m.get("event_id") or "") for m in captured_meta] == ["1211702", "1211711"]
    assert flushed_qa == []
    ctx = core.get_session_context("s-restart-ts", create=False)
    open_pending = core._get_context_pending(ctx, "hermes")
    assert open_pending is not None
    assert open_pending["q_msg_id"] == "1211702"
    assert open_pending["a"] == "A1"


def test_pure_ts_host_without_provider_ids_still_pairs_repeated_questions(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

        def has_reliable_user_message(self, *_a, **_kw):
            return False

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pend: flushed_qa.append((sid, dict(pend))) or True)

    t1 = "2026-12-21T16:45:00+00:00"
    t2 = "2026-12-21T16:46:00+00:00"
    core.sync_turn(
        "s-pure-ts",
        [
            {"role": "user", "content": "继续", "timestamp": t1},
            {"role": "assistant", "content": "好的1", "timestamp": t1},
        ],
        host="purets",
    )
    core.sync_turn(
        "s-pure-ts",
        [
            {"role": "user", "content": "继续", "timestamp": t1},
            {"role": "assistant", "content": "好的1", "timestamp": t1},
            {"role": "user", "content": "继续", "timestamp": t2},
            {"role": "assistant", "content": "好的2", "timestamp": t2},
        ],
        host="purets",
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    assert len([m for m in captured_meta if m.get("role") == "user"]) == 2
    assert len(flushed_qa) == 1
    assert flushed_qa[0][1]["q"] == "继续"
    assert flushed_qa[0][1]["a"] == "好的1"
    ctx = core.get_session_context("s-pure-ts", create=False)
    open_pending = core._get_context_pending(ctx, "purets")
    assert open_pending is not None and open_pending["a"] == "好的2"


def test_delivery_baseline_aggregates_m2_shadow_diffs_pii_free():
    from v3core.delivery_baseline import (
        DeliveryBaselineTracker,
        build_receipt_from_trace,
        create_delivery_trace,
    )
    from v3core.recall_pool import RecallHit, recall_pool

    class _FakeCur:
        def execute(self, *a, **kw):
            pass

        def fetchall(self):
            return []

        def fetchone(self):
            return (False,)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeConn:
        autocommit = True

        def cursor(self):
            return _FakeCur()

    class _FakePg:
        def is_connected(self):
            return True

        def lease(self, timeout=5.0):
            @contextmanager
            def _ctx():
                yield _FakeConn()
            return _ctx()

        def search(self, *a, **kw):
            return [
                {"source_id": "m1", "title": "t1", "content": "SECRET_RAW_TEXT dup", "cosine": 0.9},
                {"source_id": "m1", "title": "t1", "content": "SECRET_RAW_TEXT dup", "cosine": 0.85},
            ]

    trace, sink = create_delivery_trace(max_chars=10000, limit=5)
    hits, pg_fail = recall_pool(
        "SECRET_USER_QUERY",
        pg=_FakePg(),
        q_emb=[0.1, 0.2],
        include_keyword=False,
        include_card_vector=False,
        include_topic=False,
        include_yin=False,
        include_notes=False,
        include_message_vector=True,
        limit=5,
        config={"prefetch": {"m2_shadow_mode": True}},
        trace=sink,
    )
    assert pg_fail is False and hits
    rec = build_receipt_from_trace(trace, session_id="s-m2-shadow", char_budget=10000, delivered_chars=500)
    tracker = DeliveryBaselineTracker()
    tracker.record(rec)
    summary = tracker.summary()
    m2 = summary["m2_shadow"]
    assert m2["sample_count"] == 1
    assert "SECRET_USER_QUERY" not in json.dumps(summary)
    assert "SECRET_RAW_TEXT" not in json.dumps(summary)
