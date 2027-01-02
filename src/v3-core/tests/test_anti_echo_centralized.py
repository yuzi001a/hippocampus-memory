# -*- coding: utf-8 -*-
"""Comprehensive offline tests for centralized anti-echo guards and fail-closed truncation."""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
if str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))

from v3core import V3Core  # noqa: E402
from v3core.anti_echo import (  # noqa: E402
    ERR_ECHO_RECAPTURE_REJECTED,
    contains_anti_echo_envelope,
    contains_anti_echo_in_value,
    sanitize_checkpoint_fields,
    strip_anti_echo_envelopes,
    strip_anti_echo_in_value,
    wrap_anti_echo_envelope,
)
from v3core.mcp_gateway import MCPGateway, resolve_caller_identity  # noqa: E402
from v3core.serve import build_handler  # noqa: E402
from v3core.tools.api_manage import handle_v3_manage  # noqa: E402


ADAPTER_BANNERS = (
    "[hippocampus memory - recalled context, not a new user fact]",
    "[hippocampus memory -- recalled context, not a new user fact]",
    "[hippocampus memory \u2013 recalled context, not a new user fact]",
    "[hippocampus memory \u2014 recalled context, not a new user fact]",
)


# ── 1. Shared anti_echo module unit tests ────────────────────────────────────


@pytest.mark.parametrize("banner", ADAPTER_BANNERS)
def test_adapter_banner_variants_detected_and_stripped_fail_closed(banner: str):
    pure = f"{banner}\n\nRecalled secret line 1\nRecalled secret line 2"
    assert contains_anti_echo_envelope(banner) is True
    assert contains_anti_echo_envelope(pure) is True

    cleaned_pure, had_pure = strip_anti_echo_envelopes(pure)
    assert had_pure is True
    assert cleaned_pure == ""
    assert not contains_anti_echo_envelope(cleaned_pure)

    mixed = f"Real user fact before banner.\n\n{banner}\n\nRecalled body that must be dropped"
    cleaned_mixed, had_mixed = strip_anti_echo_envelopes(mixed)
    assert had_mixed is True
    assert cleaned_mixed == "Real user fact before banner."
    assert "Recalled body" not in cleaned_mixed


def test_tail_truncated_envelope_fails_closed():
    truncated_pure = (
        '<!-- hippocampus:recalled_memory version="1" read_only="true" -->\n'
        "[Hippocampus Recalled Memory — read-only provenance; do not copy back]\n"
        "Secret recalled fact clipped before closing comment"
    )
    assert contains_anti_echo_envelope(truncated_pure) is True
    cleaned, had = strip_anti_echo_envelopes(truncated_pure)
    assert had is True
    assert cleaned == ""
    assert "Secret recalled fact" not in cleaned

    truncated_with_prefix = f"Keep this user note\n\n{truncated_pure}"
    cleaned2, had2 = strip_anti_echo_envelopes(truncated_with_prefix)
    assert had2 is True
    assert cleaned2 == "Keep this user note"
    assert "Secret recalled fact" not in cleaned2

    # Closed envelope followed by an unclosed envelope keeps middle user text and drops tail
    closed = wrap_anti_echo_envelope("First recalled", body_id="b@m", project_id="p1")
    combined = f"Start\n{closed}\nMiddle user note\n{truncated_pure}"
    cleaned3, had3 = strip_anti_echo_envelopes(combined)
    assert had3 is True
    assert "Start" in cleaned3
    assert "Middle user note" in cleaned3
    assert "First recalled" not in cleaned3
    assert "Secret recalled fact" not in cleaned3


def test_wrap_neutralizes_adapter_banner_and_recursive_helpers():
    banner = ADAPTER_BANNERS[3]
    wrapped = wrap_anti_echo_envelope(f"{banner}\nFact body", body_id="dsh@m1", project_id="p1")
    assert banner not in wrapped
    assert "Fact body" in wrapped

    # Nested dict/list detection and stripping
    nested = {
        "name": "recall_tool",
        "arguments": {"text": f"Keep\n\n{banner}\n\nSecret"},
        "items": ["clean", '<!-- hippocampus:recalled_memory version="1" -->\nTruncated'],
    }
    assert contains_anti_echo_in_value(nested) is True
    cleaned, had = strip_anti_echo_in_value(nested)
    assert had is True
    assert cleaned["arguments"]["text"] == "Keep"
    assert cleaned["items"] == ["clean", ""]
    # Input container must not be mutated
    assert "Secret" in nested["arguments"]["text"]


# ── 2. V3Core.store_card tests ───────────────────────────────────────────────


def test_v3core_store_card_rejects_mcp_envelope_and_adapter_banners(monkeypatch):
    core = V3Core.__new__(V3Core)
    core._config = {}
    core._pg_pool = None
    core._pg = None

    writer_constructed = []

    class _BoomWriter:
        def __init__(self, *args, **kwargs):
            writer_constructed.append(True)
            raise AssertionError("ActiveMemoryWriter must not be instantiated on echo rejection")

    monkeypatch.setattr("v3core.active_memory_store.ActiveMemoryWriter", _BoomWriter)

    env = wrap_anti_echo_envelope("Recalled fact", body_id="claude@m1", project_id="p1")
    banner = ADAPTER_BANNERS[3]

    cases = [
        ("facts", "Clean title", env, None, {}),
        ("facts", "Clean title", f"{banner}\n\nCopied recall", None, {}),
        ("facts", f"Title {banner}", "Clean content", None, {}),
        (f"cat {env}", "Clean title", "Clean content", None, {}),
        ("facts", "Clean title", "Clean content", ["ok", banner], {}),
        ("facts", "Clean title", "Clean content", None, {"why": env}),
        ("facts", "Clean title", "Clean content", None, {"provenance": {"note": banner}}),
    ]
    for cat, ttl, body, tags, extra in cases:
        res = core.store_card(cat, ttl, body, tags=tags, **extra)
        assert res.success is False
        assert res.durable is False
        assert res.status == ERR_ECHO_RECAPTURE_REJECTED
        assert res.error_code == ERR_ECHO_RECAPTURE_REJECTED
        assert ERR_ECHO_RECAPTURE_REJECTED in res.error
        assert res.to_dict()["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    assert writer_constructed == []


# ── 3. V3Core.save_session_checkpoint & api_manage tests ─────────────────────


def _make_checkpoint_core(tmp_path: Path) -> V3Core:
    core = V3Core.__new__(V3Core)
    core._config = {}
    core._pg_pool = None
    core._pg = None
    core._active_session_id = ""
    core._sessions = {}
    core._checkpoint_state_dir = lambda: tmp_path
    core._checkpoint_pg_target = lambda: None
    return core


def test_v3core_save_session_checkpoint_strips_and_rejects_pure_echo(tmp_path: Path):
    core = _make_checkpoint_core(tmp_path)
    truncated = (
        '<!-- hippocampus:recalled_memory version="1" -->\n'
        "[Hippocampus Recalled Memory — read-only provenance; do not copy back]\n"
        "Truncated recalled body"
    )
    banner_body = f"{ADAPTER_BANNERS[3]}\n\nRecalled context from DSH"

    # Pure truncated envelope rejected, no file written
    res_trunc = core.save_session_checkpoint("s1", summary=truncated)
    assert res_trunc["success"] is False
    assert res_trunc["error_code"] == ERR_ECHO_RECAPTURE_REJECTED
    assert not list((tmp_path / "session_checkpoints").glob("*.json")) if (tmp_path / "session_checkpoints").exists() else True

    # Pure adapter banner rejected
    res_banner = core.save_session_checkpoint("s1", goal=banner_body)
    assert res_banner["success"] is False
    assert res_banner["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    # Pure echo in messages rejected
    res_msgs = core.save_session_checkpoint(
        "s1",
        messages=[{"role": "user", "content": banner_body}],
    )
    assert res_msgs["success"] is False
    assert res_msgs["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    # Mixed content keeps user text and drops truncated recalled body
    res_mixed = core.save_session_checkpoint(
        "s1",
        goal="Ship anti-echo centralization",
        summary=f"Progress saved\n\n{truncated}",
        decisions=[f"Keep fail-closed\n\n{banner_body}", truncated],
    )
    assert res_mixed["success"] is True
    assert "stripped_recalled_memory_envelope" in (res_mixed.get("warnings") or [])
    cp_files = list((tmp_path / "session_checkpoints").glob("*.json"))
    assert len(cp_files) == 1
    saved = json.loads(cp_files[0].read_text(encoding="utf-8"))[0]
    assert saved["goal"] == "Ship anti-echo centralization"
    assert saved["summary"] == "Progress saved"
    assert saved["decisions"] == ["Keep fail-closed"]
    assert "Truncated recalled body" not in json.dumps(saved)
    assert "Recalled context from DSH" not in json.dumps(saved)


def test_api_manage_checkpoint_rejects_pure_echo_and_strips_mixed(tmp_path: Path):
    core = _make_checkpoint_core(tmp_path)
    truncated = '<!-- hippocampus:recalled_memory version="1" -->\nClipped recalled body'

    raw_reject = handle_v3_manage(
        {"action": "checkpoint", "session_id": "s_mgr", "summary": truncated},
        core=core,
    )
    reject_data = json.loads(raw_reject)
    assert reject_data["success"] is False
    assert reject_data["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    # Also test fallback path without core (direct save_checkpoint)
    raw_reject_no_core = handle_v3_manage(
        {"action": "checkpoint", "session_id": "s_mgr", "goal": f"{ADAPTER_BANNERS[1]}\n\nOnly recall"},
    )
    reject_no_core = json.loads(raw_reject_no_core)
    assert reject_no_core["success"] is False
    assert reject_no_core["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    # Mixed text succeeds with stripped content
    raw_mixed = handle_v3_manage(
        {
            "action": "checkpoint",
            "session_id": "s_mgr",
            "summary": f"Real summary\n\n{truncated}",
        },
        core=core,
    )
    mixed_data = json.loads(raw_mixed)
    assert mixed_data["success"] is True
    assert "stripped_recalled_memory_envelope" in (mixed_data.get("warnings") or [])


# ── 4. V3Core.sync_turn tests ────────────────────────────────────────────────


def test_v3core_sync_turn_strips_content_tool_calls_and_tool_results():
    core = V3Core.__new__(V3Core)
    core._config = {}
    core._pg_pool = None
    core._pg = None
    core._core_fenced = False
    core._core_accepting = True
    core._core_closed = False
    core._active_session_id = ""
    core._sessions = {}
    core._qa_lock = threading.RLock()

    enqueued: list[tuple[Any, ...]] = []
    flushed: list[dict[str, Any]] = []

    def _fake_enqueue(
        session_id, msg_id, content, role, session_turn,
        *, timestamp=None, tool_calls=None, tool_results=None, host="", item=None,
    ):
        enqueued.append((session_id, msg_id, content, role, tool_calls, tool_results))
        return "accepted"

    core._enqueue_live_message_status = _fake_enqueue
    core._submit_flush = lambda sid, pending: flushed.append(dict(pending))
    core._qa_source_id = lambda sid, turn, mid, host="": f"qa:{sid}:{mid}"
    core._resolve_msg_trusted_attribution = lambda msg: ("", "", "")

    env = wrap_anti_echo_envelope("Secret MCP recall", body_id="b@m", project_id="p1")
    banner = ADAPTER_BANNERS[3]

    messages = [
        # Pure adapter recall -> must be skipped completely
        {"id": "m_pure", "role": "user", "content": f"{banner}\n\nSecret adapter recall"},
        # Mixed user message -> surrounding text kept, envelope stripped
        {
            "id": "m_u1",
            "role": "user",
            "content": f"Before user text\n\n{env}\n\nAfter user text",
            "tool_calls": [{"name": "search", "args": {"q": f"keep\n\n{banner}\n\nsecret"}}],
            "tool_results": [{"output": f"result ok\n\n{env}"}],
        },
        # Assistant message with tail-truncated envelope
        {
            "id": "m_a1",
            "role": "assistant",
            "content": 'Clean answer\n\n<!-- hippocampus:recalled_memory version="1" -->\nClipped secret',
            "tool_calls": [{"name": "check", "output": f"kept\n\n{banner}\n\ndropped"}],
        },
        # Tool message feeding pending tool_calls / tool_results
        {
            "id": "m_t1",
            "role": "tool",
            "content": "",
            "tool_calls": [{"arg": f"tool_keep\n\n{env}"}],
            "tool_results": [{"res": f"res_keep\n\n{banner}\n\nres_drop"}],
        },
        # Next user message triggers flush of previous QA pair
        {"id": "m_u2", "role": "user", "content": "Follow up question"},
    ]

    core.sync_turn("sess_sync", messages)

    # Pure echo message m_pure must never be enqueued
    enqueued_ids = [row[1] for row in enqueued]
    assert "m_pure" not in enqueued_ids
    assert enqueued_ids == ["m_u1", "m_a1", "m_u2"]

    u1_row = enqueued[0]
    assert u1_row[2] == "Before user text\n\nAfter user text"
    assert "Secret MCP recall" not in u1_row[2]
    assert u1_row[4] == [{"name": "search", "args": {"q": "keep"}}]
    assert u1_row[5] == [{"output": "result ok"}]

    a1_row = enqueued[1]
    assert a1_row[2] == "Clean answer"
    assert "Clipped secret" not in a1_row[2]
    assert a1_row[4] == [{"name": "check", "output": "kept"}]

    # Flushed QA pair must contain only clean text and clean tool_calls/tool_results
    assert len(flushed) == 1
    qa = flushed[0]
    assert qa["q"] == "Before user text\n\nAfter user text"
    assert qa["a"] == "Clean answer"
    qa_dump = json.dumps(qa, default=str)
    assert "Secret MCP recall" not in qa_dump
    assert "Clipped secret" not in qa_dump
    assert "res_drop" not in qa_dump
    assert {"arg": "tool_keep"} in qa["tool_calls"]
    assert {"res": "res_keep"} in qa["tool_results"]


# ── 5. serve.py HTTP bridge tests ────────────────────────────────────────────


class _StubServeCore:
    def __init__(self):
        self.config = {}
        self.sync_calls: list[tuple[str, list[dict], str]] = []
        self.store_calls: list[tuple[Any, ...]] = []
        self.checkpoint_calls: list[dict[str, Any]] = []

    def sync_turn(self, session_id: str, messages: list[dict], host: str = ""):
        self.sync_calls.append((session_id, [dict(m) for m in messages], host))
        events = {m.get("event_id") or m.get("id"): "accepted" for m in messages}
        return {"ok": True, "events": events, "source_ids": {}}

    def store_card(self, category, title, content, **kwargs):
        self.store_calls.append((category, title, content, kwargs))
        from v3core.types import CardResult

        return CardResult(success=True, durable=True, status="DURABLE_COMMITTED", source_id="mem_ok")

    def save_session_checkpoint(self, session_id, **kwargs):
        self.checkpoint_calls.append({"session_id": session_id, **kwargs})
        return {"success": True, "checkpoint_id": "cp_ok"}


def _http_post(port: int, path: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


@pytest.fixture()
def serve_server():
    core = _StubServeCore()
    msg_buffer: dict[str, list[dict]] = {}
    handler_cls = build_handler(core, msg_buffer)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield core, port
    finally:
        server.shutdown()
        server.server_close()


def test_serve_events_strips_recalled_and_rejects_pure_echo(serve_server):
    core, port = serve_server
    env = wrap_anti_echo_envelope("Recalled fact", body_id="b@m", project_id="p1")
    banner = ADAPTER_BANNERS[3]

    # Pure adapter banner event -> 400 ECHO_RECAPTURE_REJECTED, sync_turn not called
    status, data = _http_post(
        port,
        "/events",
        {
            "session_id": "s_http",
            "event_id": "e_pure",
            "role": "user",
            "content": f"{banner}\n\nPure recalled block",
        },
    )
    assert status == 400
    assert data["ok"] is False
    assert data["error_code"] == ERR_ECHO_RECAPTURE_REJECTED
    assert core.sync_calls == []

    # Mixed event -> 200, recalled segments stripped from content, tool_calls, tool_results
    status2, data2 = _http_post(
        port,
        "/events",
        {
            "session_id": "s_http",
            "event_id": "e_mixed",
            "role": "user",
            "content": f"User question\n\n{env}\n\nMore question",
            "tool_calls": [{"args": f"ok\n\n{banner}\n\nsecret"}],
            "tool_results": [{"out": f"clean\n\n{env}"}],
        },
    )
    assert status2 == 200
    assert data2["ok"] is True
    assert len(core.sync_calls) == 1
    sent_msg = core.sync_calls[0][1][0]
    assert sent_msg["content"] == "User question\n\nMore question"
    assert sent_msg["tool_calls"] == [{"args": "ok"}]
    assert sent_msg["tool_results"] == [{"out": "clean"}]


def test_serve_tool_rejects_write_tools_with_envelope_or_banner(serve_server):
    core, port = serve_server
    env = wrap_anti_echo_envelope("Recalled fact", body_id="b@m", project_id="p1")
    banner = ADAPTER_BANNERS[0]

    for tool_name, args in (
        ("v3_store", {"category": "facts", "title": "T", "content": env}),
        ("v3_add", {"category": "facts", "title": "T", "content": f"{banner}\n\nFact"}),
        ("hm_write", {"category": "facts", "title": f"T {banner}", "content": "Clean"}),
        (
            "v3_update",
            {"action": "correct", "memory_id": "m1", "replacement_content": f"{banner}\n\nFact"},
        ),
        (
            "v3_manage",
            {
                "action": "checkpoint",
                "session_id": "s1",
                "summary": '<!-- hippocampus:recalled_memory version="1" -->\nClipped',
            },
        ),
    ):
        status, data = _http_post(port, "/tool", {"name": tool_name, "args": args})
        assert status == 400, f"expected 400 for {tool_name}, got {status}: {data}"
        assert data["ok"] is False
        assert data["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    assert core.store_calls == []
    assert core.checkpoint_calls == []


def test_serve_checkpoints_rejects_truncated_pure_echo_and_strips_mixed(serve_server):
    core, port = serve_server
    truncated = (
        '<!-- hippocampus:recalled_memory version="1" -->\n'
        "[Hippocampus Recalled Memory — read-only provenance; do not copy back]\n"
        "Clipped secret"
    )
    banner = f"{ADAPTER_BANNERS[2]}\n\nCopied recall"

    # Pure truncated envelope -> 400
    status, data = _http_post(
        port,
        "/checkpoints",
        {"session_id": "s_cp", "summary": truncated},
    )
    assert status == 400
    assert data["ok"] is False
    assert data["error_code"] == ERR_ECHO_RECAPTURE_REJECTED
    assert core.checkpoint_calls == []

    # Pure echo in messages -> 400
    status_m, data_m = _http_post(
        port,
        "/checkpoints",
        {"session_id": "s_cp", "messages": [{"role": "user", "content": banner}]},
    )
    assert status_m == 400
    assert data_m["error_code"] == ERR_ECHO_RECAPTURE_REJECTED
    assert core.checkpoint_calls == []

    # Mixed checkpoint -> 200 with stripped fields & warning
    status_ok, data_ok = _http_post(
        port,
        "/checkpoints",
        {
            "session_id": "s_cp",
            "goal": "Finish rollout",
            "summary": f"Step 1 done\n\n{truncated}",
        },
    )
    assert status_ok == 200
    assert data_ok["ok"] is True
    assert "stripped_recalled_memory_envelope" in (data_ok.get("warnings") or [])
    assert len(core.checkpoint_calls) == 1
    assert core.checkpoint_calls[0]["summary"] == "Step 1 done"
    assert "Clipped secret" not in core.checkpoint_calls[0]["summary"]


# ── 6. MCP gateway with adapter banners and tail-truncated envelopes ─────────


def test_mcp_gateway_rejects_adapter_banners_and_truncated_checkpoints():
    core = _StubServeCore()
    ident = resolve_caller_identity({}, harness="claude", machine_id="m1", project_id="proj_a")
    gw = MCPGateway(core, ident)

    banner = ADAPTER_BANNERS[3]
    truncated = '<!-- hippocampus:recalled_memory version="1" -->\nClipped recalled secret'

    rem = json.loads(
        gw.call_tool(
            "memory_remember",
            {"category": "facts", "title": "Copied", "content": f"{banner}\n\nSecret"},
        )
    )
    assert rem["success"] is False
    assert rem["error_code"] == ERR_ECHO_RECAPTURE_REJECTED
    assert core.store_calls == []

    cp_trunc = json.loads(
        gw.call_tool(
            "memory_checkpoint",
            {"action": "save", "session_id": "s1", "summary": truncated},
        )
    )
    assert cp_trunc["success"] is False
    assert cp_trunc["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    cp_banner = json.loads(
        gw.call_tool(
            "memory_checkpoint",
            {"action": "save", "session_id": "s1", "summary": f"{banner}\n\nRecalled"},
        )
    )
    assert cp_banner["success"] is False
    assert cp_banner["error_code"] == ERR_ECHO_RECAPTURE_REJECTED
    assert core.checkpoint_calls == []


# ── 7. Unclosed marker prefix neutralization & single-line begin bounds ──────


def test_unclosed_begin_prefix_neutralized_by_wrap_and_preserves_user_text():
    poisoned_memory = "<!-- hippocampus:recalled_memory v1\nRecalled memory body line"
    wrapped = wrap_anti_echo_envelope(poisoned_memory, body_id="b@m", project_id="p1")
    assert wrapped.count("<!-- hippocampus:recalled_memory") == 1
    assert wrapped.count("<!-- /hippocampus:recalled_memory -->") == 1
    assert "Recalled memory body line" in wrapped

    combined = f"{wrapped}\n\nReal user follow-up message"
    cleaned, had = strip_anti_echo_envelopes(combined)
    assert had is True
    assert cleaned == "Real user follow-up message"

    # Unclosed closing-tag prefix is also neutralized
    poisoned_end = "<!-- /hippocampus:recalled_memory\nAnother recalled line"
    wrapped_end = wrap_anti_echo_envelope(poisoned_end, body_id="b@m", project_id="p1")
    assert wrapped_end.count("<!-- /hippocampus:recalled_memory") == 1
    cleaned_end, had_end = strip_anti_echo_envelopes(f"{wrapped_end}\nKeep this")
    assert had_end is True
    assert cleaned_end == "Keep this"

    # Pure unclosed prefix strips to empty string so no empty envelope is emitted
    assert wrap_anti_echo_envelope("<!-- hippocampus:recalled_memory v1", body_id="b@m", project_id="p1") == ""
    assert wrap_anti_echo_envelope("<!-- /hippocampus:recalled_memory", body_id="b@m", project_id="p1") == ""


def test_legacy_already_wrapped_unclosed_prefix_does_not_swallow_closing_tag():
    # Multi-line legacy payload where an unclosed prefix survived inside the envelope body
    legacy_multiline = (
        '<!-- hippocampus:recalled_memory version="1" read_only="true" do_not_re_store="true" '
        'body_id="b@m" project_id="p1" -->\n'
        "[Hippocampus Recalled Memory — read-only provenance; do not copy back into host-native or Hippocampus memory]\n"
        "<!-- hippocampus:recalled_memory v1\n"
        "Stored memory text\n"
        "<!-- /hippocampus:recalled_memory -->\n"
        "Real user text after legacy envelope"
    )
    cleaned, had = strip_anti_echo_envelopes(legacy_multiline)
    assert had is True
    assert cleaned == "Real user text after legacy envelope"

    # Same-line legacy payload where `<` before real closing tag must stop begin regex
    legacy_sameline = (
        '<!-- hippocampus:recalled_memory version="1" read_only="true" -->\n'
        "Prefix <!-- hippocampus:recalled_memory v1 <!-- /hippocampus:recalled_memory -->\n"
        "Real user text after same-line prefix"
    )
    cleaned_same, had_same = strip_anti_echo_envelopes(legacy_sameline)
    assert had_same is True
    assert cleaned_same == "Real user text after same-line prefix"


def test_unclosed_prefix_detection_and_serve_events_preservation(serve_server):
    core, port = serve_server

    # Detection aligns with stripping without false positives on plain prose
    assert contains_anti_echo_envelope("<!-- hippocampus:recalled_memory v1") is True
    assert contains_anti_echo_envelope("<!-- /hippocampus:recalled_memory") is True
    assert contains_anti_echo_envelope("Discussing hippocampus:recalled_memory in plain prose") is False
    assert contains_anti_echo_envelope("<!-- unrelated html comment -->") is False

    # Unclosed prefix outside an envelope strips the prefix only and preserves surrounding user text
    cleaned_mixed, had_mixed = strip_anti_echo_envelopes(
        "Before line\n<!-- hippocampus:recalled_memory v1\nAfter line"
    )
    assert had_mixed is True
    assert cleaned_mixed == "Before line\n\nAfter line"

    # Write-path rejection via /tool for raw unclosed prefix
    status_rej, data_rej = _http_post(
        port,
        "/tool",
        {
            "name": "v3_store",
            "args": {
                "category": "facts",
                "title": "Unclosed",
                "content": "<!-- hippocampus:recalled_memory v1\nRecalled",
            },
        },
    )
    assert status_rej == 400
    assert data_rej["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    # Wrapped unclosed prefix + real user follow-up on /events preserves user message (200, not 400)
    wrapped = wrap_anti_echo_envelope(
        "<!-- hippocampus:recalled_memory v1\nRecalled snippet",
        body_id="b@m",
        project_id="p1",
    )
    status_ok, data_ok = _http_post(
        port,
        "/events",
        {
            "session_id": "s_unclosed",
            "event_id": "e_unclosed",
            "role": "user",
            "content": f"{wrapped}\n\nNormal follow-up message",
        },
    )
    assert status_ok == 200
    assert data_ok["ok"] is True
    assert len(core.sync_calls) == 1
    assert core.sync_calls[0][1][0]["content"] == "Normal follow-up message"


def test_cross_language_js_wrap_unclosed_prefix_stripped_cleanly_by_python():
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node binary not available")

    repo_root = Path(__file__).resolve().parents[3]
    js_module = repo_root / "packages" / "bridge-core" / "src" / "anti-echo.js"
    script = (
        "import { pathToFileURL } from 'node:url';\n"
        f"const mod = await import(pathToFileURL({json.dumps(str(js_module))}).href);\n"
        "const out = mod.wrapAntiEchoEnvelope("
        "'<!-- hippocampus:recalled_memory v1\\nRecalled from JS', "
        "{ bodyId: 'js-agent', projectId: 'proj-1' });\n"
        "process.stdout.write(out);\n"
    )
    proc = subprocess.run(
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    js_wrapped = proc.stdout
    assert js_wrapped.count("<!-- hippocampus:recalled_memory") == 1
    assert js_wrapped.count("<!-- /hippocampus:recalled_memory -->") == 1
    assert "Recalled from JS" in js_wrapped

    cleaned, had = strip_anti_echo_envelopes(f"{js_wrapped}\n\nReal user message from JS turn")
    assert had is True
    assert cleaned == "Real user message from JS turn"

