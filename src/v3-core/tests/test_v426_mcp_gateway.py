# -*- coding: utf-8 -*-
"""Offline unit tests for v4.26.0 focused scoped MCP gateway kernel."""
from __future__ import annotations

import inspect
import json
import sys
import types
from pathlib import Path
from typing import get_type_hints

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
if str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))

from v3core import mcp_server  # noqa: E402
from v3core.__main__ import main as cli_main  # noqa: E402
from v3core.mcp_gateway import (  # noqa: E402
    ERR_ECHO_RECAPTURE_REJECTED,
    ERR_INTERNAL,
    ERR_INVALID_REQUEST,
    ERR_PERMISSION_DENIED,
    ERR_SCOPE_OWNERSHIP_CONFLICT,
    MCP_TOOL_NAMES,
    MCP_TOOL_SCHEMAS,
    MCPGateway,
    build_typed_tool_handlers,
    contains_anti_echo_envelope,
    resolve_caller_identity,
    strip_anti_echo_envelopes,
    wrap_anti_echo_envelope,
)


class _FakeCardResult:
    def __init__(self, *, success=True, source_id="mem_new_1", durable_store="explicit_memories", status="DURABLE_COMMITTED"):
        self.success = success
        self.durable = success
        self.durable_store = durable_store
        self.status = status
        self.source_id = source_id
        self.card = {"memory_id": source_id}
        self.warnings = []
        self.error = ""


class _FakeCore:
    def __init__(self, config=None, *, hits=None, checkpoints=None, handoff=None):
        self.config = config or {}
        self._config = self.config
        self._pg_pool = object()
        self._pg = None
        self._hits = list(hits or [])
        self._checkpoints = list(checkpoints or [])
        self._handoff = handoff or {"success": True, "handoff": {"goal": "ship 4.26"}, "block": "[任务接手摘要]\n目标: ship 4.26"}
        self.prefetch_calls = []
        self.store_calls = []
        self.checkpoint_save_calls = []

    def prefetch(self, query, limit=5, **kwargs):
        self.prefetch_calls.append((query, limit, kwargs))
        return list(self._hits)

    def store_card(self, category, title, content, **kwargs):
        self.store_calls.append((category, title, content, kwargs))
        return _FakeCardResult()

    def save_session_checkpoint(self, session_id, **kwargs):
        self.checkpoint_save_calls.append((session_id, kwargs))
        return {"success": True, "checkpoint_id": "cp_test_1", "session_id": session_id}

    def get_latest_session_checkpoint(self, session_id, **kwargs):
        for cp in self._checkpoints:
            if cp.get("session_id") == session_id:
                return dict(cp)
        return None

    def get_task_handoff(self, **kwargs):
        return dict(self._handoff)


# ── 1. Identity & Profile Pinning ────────────────────────────────────────────


def test_resolve_caller_identity_pinning_and_conflicts():
    unscoped_cfg = {}
    ident = resolve_caller_identity(
        unscoped_cfg,
        harness="Codex CLI",
        machine_id="Work-PC_01",
        project_id="proj_a",
        permission_tier="scoped_write",
    )
    assert ident.harness == "codex-cli"
    assert ident.machine_id == "work-pc_01"
    assert ident.body_id == "codex-cli@work-pc_01"
    assert ident.effective_agent_id == "codex-cli@work-pc_01"
    assert ident.project_id == "proj_a"
    assert not ident.is_unscoped

    scoped_cfg = {"body": {"project_id": "proj_pinned", "agent_id": "hermes@node1"}}
    ident2 = resolve_caller_identity(scoped_cfg, harness="hermes", machine_id="node1")
    assert ident2.project_id == "proj_pinned"
    assert ident2.effective_agent_id == "hermes@node1"

    with pytest.raises(ValueError, match="conflicts with active profile project_id"):
        resolve_caller_identity(scoped_cfg, project_id="other_proj")

    with pytest.raises(ValueError, match="conflicts with active profile agent_id"):
        resolve_caller_identity(scoped_cfg, agent_id="other_agent")

    with pytest.raises(ValueError, match="permission_tier"):
        resolve_caller_identity(unscoped_cfg, permission_tier="admin")

    with pytest.raises(ValueError, match="allow_unscoped"):
        resolve_caller_identity(unscoped_cfg, permission_tier="scoped_write", allow_unscoped=True)

    with pytest.raises(ValueError, match="allow_unscoped"):
        resolve_caller_identity(scoped_cfg, permission_tier="full", allow_unscoped=True)

    unscoped_full = resolve_caller_identity(unscoped_cfg, permission_tier="full", allow_unscoped=True)
    assert unscoped_full.is_unscoped is True
    assert unscoped_full.effective_agent_id == ""


# ── 2. Anti-Spoofing & Permission Matrix ─────────────────────────────────────


def test_call_tool_rejects_spoofed_identity_keys():
    core = _FakeCore()
    ident = resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a")
    gw = MCPGateway(core, ident)
    for bad_key in ("project_id", "agent_id", "body_id", "host", "harness", "machine_id", "permission_tier", "tier"):
        res = json.loads(gw.call_tool("memory_status", {bad_key: "spoofed"}))
        assert res["success"] is False
        assert res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    unknown = json.loads(gw.call_tool("v3_store", {}))
    assert unknown["success"] is False
    assert unknown["error_code"] == ERR_INVALID_REQUEST


def test_three_tier_permission_matrix():
    core = _FakeCore(hits=[{"source_id": "qa_1", "title": "T1", "content": "fact 1"}])

    ro_ident = resolve_caller_identity({}, harness="agy", machine_id="m1", project_id="proj_a", permission_tier="read_only")
    ro_gw = MCPGateway(core, ro_ident)

    # read_only allows recall, checkpoint(get), handoff, status
    rec = json.loads(ro_gw.call_tool("memory_recall", {"query": "fact", "include_checkpoint": False}))
    assert rec["success"] is True
    assert rec["read_only"] is True
    assert "<!-- hippocampus:recalled_memory" in rec["envelope_text"]

    st = json.loads(ro_gw.call_tool("memory_status"))
    assert st["success"] is True
    assert st["caller"]["writable_scopes"] == []

    # read_only forbids all writes/mutations
    rem = json.loads(ro_gw.call_tool("memory_remember", {"category": "facts", "title": "T", "content": "C"}))
    assert rem["success"] is False
    assert rem["error_code"] == ERR_PERMISSION_DENIED
    assert rem["durable"] is False

    corr = json.loads(ro_gw.call_tool("memory_correct", {"memory_id": "mem_1", "replacement_content": "new"}))
    assert corr["success"] is False
    assert corr["error_code"] == ERR_PERMISSION_DENIED

    cp_save = json.loads(ro_gw.call_tool("memory_checkpoint", {"action": "save", "session_id": "s1", "goal": "g"}))
    assert cp_save["success"] is False
    assert cp_save["error_code"] == ERR_PERMISSION_DENIED
    assert core.store_calls == []
    assert core.checkpoint_save_calls == []

    # scoped_write allows project/agent/session writes, forbids global
    sw_ident = resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a", permission_tier="scoped_write")
    sw_gw = MCPGateway(core, sw_ident)

    sw_global = json.loads(sw_gw.call_tool("memory_remember", {"category": "facts", "title": "G", "content": "Global", "scope": "global"}))
    assert sw_global["success"] is False
    assert sw_global["error_code"] == ERR_PERMISSION_DENIED

    sw_proj = json.loads(sw_gw.call_tool("memory_remember", {"category": "decisions", "title": "D", "content": "Use PG"}))
    assert sw_proj["success"] is True
    assert sw_proj["scope"] == "project"
    assert sw_proj["project_id"] == "proj_a"
    assert sw_proj["body_id"] == "codex@m1"
    sent_prov = core.store_calls[-1][3]["provenance"]
    assert sent_prov["scope"] == "project"
    assert sent_prov["project_id"] == "proj_a"
    assert sent_prov["agent_id"] == "codex@m1"
    assert sent_prov["body_id"] == "codex@m1"

    # full allows global writes
    full_ident = resolve_caller_identity({}, harness="hermes", machine_id="m1", project_id="proj_a", permission_tier="full")
    full_gw = MCPGateway(core, full_ident)
    fg = json.loads(full_gw.call_tool("memory_remember", {"category": "rules", "title": "R", "content": "Always verify", "scope": "global"}))
    assert fg["success"] is True
    assert fg["scope"] == "global"


# ── 3. Anti-Echo Envelope & Self-Recapture Filter ────────────────────────────


def test_anti_echo_envelope_roundtrip_and_recapture_rejection():
    core = _FakeCore(hits=[{"source_id": "qa_9", "title": "Rule", "content": "Never leak"}])
    ident = resolve_caller_identity({}, harness="claude", machine_id="m2", project_id="proj_a")
    gw = MCPGateway(core, ident)

    wrapped = wrap_anti_echo_envelope("Secret fact", identity=ident)
    assert contains_anti_echo_envelope(wrapped) is True
    cleaned, had = strip_anti_echo_envelopes(f"User note\n\n{wrapped}\n\nNext step")
    assert had is True
    assert cleaned == "User note\n\nNext step"
    assert not contains_anti_echo_envelope(cleaned)

    rec = json.loads(gw.call_tool("memory_recall", {"query": "leak", "include_checkpoint": False}))
    env = rec["envelope_text"]
    assert contains_anti_echo_envelope(env)

    # Reject echoed recall in memory_remember and memory_correct
    rem = json.loads(gw.call_tool("memory_remember", {"category": "facts", "title": "Echo", "content": env}))
    assert rem["success"] is False
    assert rem["error_code"] == ERR_ECHO_RECAPTURE_REJECTED
    assert core.store_calls == []

    corr = json.loads(gw.call_tool("memory_correct", {"memory_id": "mem_1", "replacement_content": env}))
    assert corr["success"] is False
    assert corr["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    # Pure-echo checkpoint save is rejected
    cp_pure = json.loads(gw.call_tool("memory_checkpoint", {"action": "save", "session_id": "s1", "summary": env}))
    assert cp_pure["success"] is False
    assert cp_pure["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    # Mixed checkpoint save strips envelope and warns
    cp_mix = json.loads(gw.call_tool("memory_checkpoint", {
        "action": "save",
        "session_id": "s1",
        "goal": "Finish PR",
        "summary": f"Observed:\n{env}\nReady to test",
    }))
    assert cp_mix["success"] is True
    assert "stripped_recalled_memory_envelope" in cp_mix["warnings"]
    saved_kwargs = core.checkpoint_save_calls[-1][1]
    assert not contains_anti_echo_envelope(saved_kwargs["summary"])
    assert "Ready to test" in saved_kwargs["summary"]


def test_anti_echo_hardened_headers_scanner_and_wrapper():
    ident = resolve_caller_identity({}, harness="claude", machine_id="m2", project_id="proj_a")

    # ASCII hyphen, double-hyphen, en-dash, and em-dash headers are all detected and stripped
    for sep in ("-", "--", "\u2013", "\u2014"):
        hdr = f"[Hippocampus Recalled Memory {sep} read-only provenance; do not copy back]"
        assert contains_anti_echo_envelope(hdr) is True
        cleaned, had = strip_anti_echo_envelopes(f"Keep me\n{hdr}\nStill here")
        assert had is True
        assert not contains_anti_echo_envelope(cleaned)
        assert "Keep me" in cleaned
        assert "Still here" in cleaned

    # Nested envelopes are stripped completely
    inner = wrap_anti_echo_envelope("Inner secret", identity=ident)
    nested = (
        '<!-- hippocampus:recalled_memory version="1" -->\n'
        f"Outer prefix\n{inner}\nOuter suffix\n"
        "<!-- /hippocampus:recalled_memory -->"
    )
    cleaned, had = strip_anti_echo_envelopes(f"Before\n{nested}\nAfter")
    assert had is True
    assert cleaned == "Before\n\nAfter"
    assert "Outer prefix" not in cleaned
    assert "Inner secret" not in cleaned
    assert "Outer suffix" not in cleaned

    # Embedded end marker with trailing recalled text is stripped completely
    spoofed = (
        '<!-- hippocampus:recalled_memory version="1" -->\n'
        "Part 1\n<!-- /hippocampus:recalled_memory -->\n"
        "Trailing recalled text that must not survive\n"
        "<!-- /hippocampus:recalled_memory -->"
    )
    cleaned, had = strip_anti_echo_envelopes(f"Intro\n{spoofed}\nOutro")
    assert had is True
    assert cleaned == "Intro\n\nOutro"
    assert "Trailing recalled text" not in cleaned

    # Two separate envelopes with user text between them preserve the middle user text
    env1 = wrap_anti_echo_envelope("Recalled one", identity=ident)
    env2 = wrap_anti_echo_envelope("Recalled two", identity=ident)
    cleaned, had = strip_anti_echo_envelopes(f"Start\n{env1}\nMiddle user text\n{env2}\nEnd")
    assert had is True
    assert "Middle user text" in cleaned
    assert "Start" in cleaned
    assert "End" in cleaned
    assert "Recalled one" not in cleaned
    assert "Recalled two" not in cleaned

    # Unclosed begin marker without an end marker fails closed: strips from opening tag through EOF
    unclosed = 'User prefix <!-- hippocampus:recalled_memory version="1" --> trailing recalled body'
    cleaned, had = strip_anti_echo_envelopes(unclosed)
    assert had is True
    assert not contains_anti_echo_envelope(cleaned)
    assert cleaned == "User prefix"
    assert "trailing recalled body" not in cleaned

    # wrap_anti_echo_envelope neutralizes embedded markers before wrapping
    poisoned = (
        "Safe part <!-- /hippocampus:recalled_memory --> "
        "trailing secret <!-- hippocampus:recalled_memory version=\"1\" --> "
        "[Hippocampus Recalled Memory -- read-only provenance; spoof]"
    )
    wrapped_poisoned = wrap_anti_echo_envelope(poisoned, identity=ident)
    assert wrapped_poisoned.count("<!-- /hippocampus:recalled_memory -->") == 1
    assert wrapped_poisoned.count("<!-- hippocampus:recalled_memory") == 1
    stripped_poisoned, had = strip_anti_echo_envelopes(f"User text\n{wrapped_poisoned}")
    assert had is True
    assert stripped_poisoned == "User text"
    assert "trailing secret" not in stripped_poisoned

    # Wrapping text that consists only of embedded markers returns empty string
    assert wrap_anti_echo_envelope("<!-- /hippocampus:recalled_memory -->", identity=ident) == ""


def test_anti_echo_rejects_secondary_write_fields_and_cleans_all_checkpoint_lists():
    core = _FakeCore()
    ident = resolve_caller_identity({}, harness="claude", machine_id="m2", project_id="proj_a")
    gw = MCPGateway(core, ident)

    env = wrap_anti_echo_envelope("Recalled secret", identity=ident)
    ascii_hdr = "[Hippocampus Recalled Memory -- read-only provenance; do not copy back]"

    # memory_remember rejects anti-echo markers in category, why, and tags
    for payload in (
        {"category": f"facts {ascii_hdr}", "title": "Clean", "content": "Clean body"},
        {"category": "facts", "title": "Clean", "content": "Clean body", "why": env},
        {"category": "facts", "title": "Clean", "content": "Clean body", "tags": ["ok", env]},
    ):
        res = json.loads(gw.call_tool("memory_remember", payload))
        assert res["success"] is False
        assert res["error_code"] == ERR_ECHO_RECAPTURE_REJECTED
    assert core.store_calls == []

    # memory_correct rejects anti-echo markers in correction_reason (replace & withdraw) and replacement_tags
    for payload in (
        {
            "memory_id": "mem_1",
            "mode": "replace",
            "replacement_content": "Clean replacement",
            "correction_reason": env,
        },
        {
            "memory_id": "mem_1",
            "mode": "withdraw",
            "correction_reason": ascii_hdr,
        },
        {
            "memory_id": "mem_1",
            "mode": "replace",
            "replacement_content": "Clean replacement",
            "replacement_tags": ["clean_tag", env],
        },
    ):
        res = json.loads(gw.call_tool("memory_correct", payload))
        assert res["success"] is False
        assert res["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    # memory_checkpoint(action="save") rejects pure-echo in active_entities or evidence_refs
    for pure_payload in (
        {"action": "save", "session_id": "s1", "active_entities": [env]},
        {"action": "save", "session_id": "s1", "evidence_refs": [env]},
    ):
        res = json.loads(gw.call_tool("memory_checkpoint", pure_payload))
        assert res["success"] is False
        assert res["error_code"] == ERR_ECHO_RECAPTURE_REJECTED
    assert core.checkpoint_save_calls == []

    # memory_checkpoint(action="save") strips mixed envelopes in active_entities and evidence_refs
    cp_mixed = json.loads(gw.call_tool("memory_checkpoint", {
        "action": "save",
        "session_id": "s1",
        "active_entities": [f"ServiceA\n{env}", env],
        "evidence_refs": ["ref://commit/1", f"{env}\nref://commit/2"],
    }))
    assert cp_mixed["success"] is True
    assert "stripped_recalled_memory_envelope" in cp_mixed["warnings"]
    saved_kwargs = core.checkpoint_save_calls[-1][1]
    assert saved_kwargs["active_entities"] == ["ServiceA"]
    assert saved_kwargs["evidence_refs"] == ["ref://commit/1", "ref://commit/2"]
    assert all(not contains_anti_echo_envelope(v) for v in saved_kwargs["active_entities"])
    assert all(not contains_anti_echo_envelope(v) for v in saved_kwargs["evidence_refs"])


# ── 4. Scoped Ownership & Timeline Guards (4.25.1 Parity) ────────────────────


def test_memory_correct_and_timeline_enforce_4251_ownership(monkeypatch):
    import v3core.active_memory_store as ams

    fake_rows = {
        "mem_legacy_default": {"memory_id": "mem_legacy_default", "provenance": {"source": "cli"}},
        "mem_global": {"memory_id": "mem_global", "provenance": {"scope": "global"}},
        "mem_proj_a": {"memory_id": "mem_proj_a", "provenance": {"scope": "project", "project_id": "proj_a"}},
        "mem_proj_b": {"memory_id": "mem_proj_b", "provenance": {"scope": "project", "project_id": "proj_b"}},
        "mem_agent_other": {"memory_id": "mem_agent_other", "provenance": {"scope": "agent", "agent_id": "cursor@m9"}},
    }
    writer_calls = []

    class _FakeReader:
        def __init__(self, **kwargs):
            pass

        def get_by_memory_id(self, mid):
            return fake_rows.get(mid)

        def read_version(self, mid, **kwargs):
            row = fake_rows.get(mid)
            if row is None:
                return {"success": False, "error_code": "NOT_FOUND", "error": "missing"}
            return {"success": True, "memory": dict(row), "versions": [dict(row)]}

    class _FakeWriter:
        def __init__(self, **kwargs):
            pass

        def correct(self, mid, **kwargs):
            writer_calls.append((mid, kwargs))
            return {"success": True, "old_memory_id": mid, "new_memory_id": mid + "_v2"}

    monkeypatch.setattr(ams, "ActiveMemoryReader", _FakeReader)
    monkeypatch.setattr(ams, "ActiveMemoryWriter", _FakeWriter)

    core = _FakeCore()
    sw_ident = resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a", permission_tier="scoped_write")
    sw_gw = MCPGateway(core, sw_ident)

    # Timeline: blocks legacy default, other project, other agent, and unscoped topic
    for blocked_id in ("mem_legacy_default", "mem_proj_b", "mem_agent_other"):
        res = json.loads(sw_gw.call_tool("memory_timeline", {"target": "memory", "memory_id": blocked_id}))
        assert res["success"] is False
        assert res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    topic_res = json.loads(sw_gw.call_tool("memory_timeline", {"target": "topic", "topic_id": "t_123"}))
    assert topic_res["success"] is False
    assert topic_res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # Timeline: allows explicit global and own project
    for ok_id in ("mem_global", "mem_proj_a"):
        res = json.loads(sw_gw.call_tool("memory_timeline", {"target": "memory", "memory_id": ok_id}))
        assert res["success"] is True
        assert res["memory"]["memory_id"] == ok_id

    # Correct: scoped_write blocks legacy default, global, other project, other agent
    for blocked_id, expected_code in (
        ("mem_legacy_default", ERR_SCOPE_OWNERSHIP_CONFLICT),
        ("mem_global", ERR_PERMISSION_DENIED),
        ("mem_proj_b", ERR_SCOPE_OWNERSHIP_CONFLICT),
        ("mem_agent_other", ERR_SCOPE_OWNERSHIP_CONFLICT),
    ):
        res = json.loads(sw_gw.call_tool("memory_correct", {"memory_id": blocked_id, "replacement_content": "updated"}))
        assert res["success"] is False
        assert res["error_code"] == expected_code
    assert writer_calls == []

    # Correct: scoped_write succeeds on own project
    ok_corr = json.loads(sw_gw.call_tool("memory_correct", {"memory_id": "mem_proj_a", "replacement_content": "updated"}))
    assert ok_corr["success"] is True
    assert len(writer_calls) == 1

    # Correct: full tier can mutate global, still blocked on other project
    full_ident = resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a", permission_tier="full")
    full_gw = MCPGateway(core, full_ident)
    fg_corr = json.loads(full_gw.call_tool("memory_correct", {"memory_id": "mem_global", "replacement_content": "updated global"}))
    assert fg_corr["success"] is True
    fb_corr = json.loads(full_gw.call_tool("memory_correct", {"memory_id": "mem_proj_b", "replacement_content": "hack"}))
    assert fb_corr["success"] is False
    assert fb_corr["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT


def test_checkpoint_cross_project_and_sibling_visibility(monkeypatch):
    import v3core.session_checkpoint as sc

    stored = [
        sc.SessionCheckpoint(checkpoint_id="cp_legacy", session_id="shared_sid", goal="legacy", scope="session"),
        sc.SessionCheckpoint(checkpoint_id="cp_proj_b", session_id="shared_sid", project_id="proj_b", agent_id="cursor@m3", scope="project", goal="beta"),
        sc.SessionCheckpoint(checkpoint_id="cp_proj_a_sib", session_id="other_sid", project_id="proj_a", agent_id="hermes@m0", scope="project", goal="alpha shared"),
        sc.SessionCheckpoint(checkpoint_id="cp_agent_other", session_id="shared_sid", project_id="proj_a", agent_id="cursor@m3", scope="agent", goal="private other"),
    ]

    monkeypatch.setattr(sc, "list_checkpoints", lambda *a, **kw: [
        c for c in stored
        if (not kw.get("project_id") or c.project_id == kw["project_id"])
        and (not kw.get("scope") or c.scope == kw["scope"])
    ])

    core = _FakeCore()
    ident = resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a")
    gw = MCPGateway(core, ident)

    listed = json.loads(gw.call_tool("memory_checkpoint", {"action": "list", "session_id": "*"}))
    assert listed["success"] is True
    assert [c["checkpoint_id"] for c in listed["checkpoints"]] == ["cp_proj_a_sib"]

    got = json.loads(gw.call_tool("memory_checkpoint", {"action": "get", "session_id": "shared_sid"}))
    assert got["success"] is True
    assert got["checkpoint"]["checkpoint_id"] == "cp_proj_a_sib"
    assert contains_anti_echo_envelope(got["envelope_block"])


# ── 5. Typed Schema, FastMCP Registration & CLI Contract ─────────────────────


def test_typed_tool_handlers_match_schemas_and_fastmcp_registration(monkeypatch):
    core = _FakeCore()
    ident = resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a")
    gw = MCPGateway(core, ident)

    handlers = build_typed_tool_handlers(gw)
    assert tuple(name for name, _, _ in handlers) == MCP_TOOL_NAMES
    assert len(handlers) == 7

    for name, desc, fn in handlers:
        schema = MCP_TOOL_SCHEMAS[name]
        assert desc == schema["description"]
        sig = inspect.signature(fn)
        hints = get_type_hints(fn)
        props = schema["parameters"]["properties"]
        assert list(sig.parameters.keys()) == list(props.keys())
        for pname in props:
            assert pname in hints

    # Mock mcp.server.fastmcp.FastMCP to verify _build_mcp_server without installing mcp SDK
    added = []

    class _FakeFastMCP:
        def __init__(self, server_name):
            self.server_name = server_name

        def add_tool(self, fn, name="", description=""):
            added.append((name, description, fn))

    fake_mcp_mod = types.ModuleType("mcp")
    fake_server_mod = types.ModuleType("mcp.server")
    fake_fastmcp_mod = types.ModuleType("mcp.server.fastmcp")
    fake_fastmcp_mod.FastMCP = _FakeFastMCP
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp_mod)
    monkeypatch.setitem(sys.modules, "mcp.server", fake_server_mod)
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", fake_fastmcp_mod)

    _, names = mcp_server._build_mcp_server(core, identity=ident)
    assert tuple(names) == MCP_TOOL_NAMES
    assert [n for n, _, _ in added] == list(MCP_TOOL_NAMES)

    ro_ident = resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a", permission_tier="read_only")
    with pytest.raises(ValueError, match="legacy_tools=True is forbidden"):
        mcp_server._build_mcp_server(core, identity=ro_ident, legacy_tools=True)


def test_cli_mcp_parser_forwards_identity_and_tier_flags(monkeypatch):
    captured = {}

    def _fake_run_mcp(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(mcp_server, "run_mcp", _fake_run_mcp)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "v3-core",
            "mcp",
            "--profile", "scoped_pilot",
            "--harness", "codex",
            "--machine", "devbox",
            "--project", "proj_x",
            "--agent", "codex@devbox",
            "--session", "sess_9",
            "--tier", "read_only",
        ],
    )
    cli_main()
    assert captured == {
        "profile": "scoped_pilot",
        "harness": "codex",
        "machine_id": "devbox",
        "project_id": "proj_x",
        "agent_id": "codex@devbox",
        "session_id": "sess_9",
        "permission_tier": "read_only",
        "allow_unscoped": False,
        "legacy_tools": False,
    }


def test_active_memory_reader_for_unwraps_pool_backed_pg_store():
    from v3core import recall_pool
    from v3core._deadline import PrefetchDeadline, bind_store_deadline
    from v3core.pg_pool import PgPool
    from v3core.pg_store import PgEmbedStore

    pool = PgPool(connect=lambda: None, min_connections=0, max_connections=1)
    pooled_store = PgEmbedStore({}, pool=pool)
    reader = recall_pool._active_memory_reader_for(pooled_store, None)
    assert reader is not None
    assert reader._pool is pool
    assert reader._pg is pooled_store

    bound_store = bind_store_deadline(pooled_store, PrefetchDeadline(budget_s=5.0))
    bound_reader = recall_pool._active_memory_reader_for(bound_store, None)
    assert bound_reader is not None
    assert bound_reader._pool is bound_store.pool
    assert bound_reader._pg is bound_store

    unpooled_store = PgEmbedStore({}, pool=None)
    unpooled_reader = recall_pool._active_memory_reader_for(unpooled_store, None)
    assert unpooled_reader is not None
    assert unpooled_reader._pool is None
    assert unpooled_reader._pg is unpooled_store


# ── 6. ActiveMemoryReader & MCPGateway Timeline Scope Isolation ──────────────


def _make_timeline_row(
    memory_id: str,
    *,
    provenance: dict,
    title: str = "",
    content: str = "",
    status: str = "active",
    created_at: str = "2026-01-01T00:00:00+00:00",
) -> dict:
    return {
        "memory_id": memory_id,
        "source_id": memory_id,
        "category": "decisions",
        "title": title or f"Title-{memory_id}",
        "tags": [f"tag-{memory_id}"],
        "content": content or f"Secret content of {memory_id}",
        "content_preview": content or f"Secret content of {memory_id}",
        "provenance": dict(provenance),
        "status": status,
        "created_at": created_at,
        "updated_at": created_at,
        "embedding": None,
        "embed_model": None,
        "kind": "active_memory",
    }


def _make_timeline_edge(
    relation_id: str,
    from_id: str,
    to_id: str | None,
    *,
    recorded_at: str,
    effective_at: str | None = None,
    relation_type: str = "supersedes",
) -> dict:
    return {
        "relation_id": relation_id,
        "relation_type": relation_type,
        "from_memory_id": from_id,
        "to_memory_id": to_id,
        "correction_id": f"cor_{relation_id}",
        "authority": "user_explicit",
        "correction_reason": "update",
        "correction_source_id": None,
        "provenance": "explicit_tool_request",
        "effective_at": effective_at,
        "recorded_at": recorded_at,
        "request": {},
    }


def _make_timeline_chain(rows: list[dict], edges: list[dict]) -> dict:
    edge_by_from = {e["from_memory_id"]: e for e in edges if e.get("from_memory_id")}
    terminal = rows[-1]
    withdrawn = any(
        e.get("from_memory_id") == terminal["memory_id"]
        and e.get("relation_type") == "withdraws"
        for e in edges
    )
    if withdrawn or terminal.get("status") != "active":
        current_id = None
        current_row = None
        current_status = "withdrawn" if withdrawn else "archived"
    else:
        current_id = terminal["memory_id"]
        current_row = terminal
        current_status = "active"

    versions = []
    for row in rows:
        vid = row["memory_id"]
        is_cur = current_id is not None and vid == current_id
        versions.append({
            "memory_id": vid,
            "label": "current" if is_cur else "superseded",
            "is_current": is_cur,
            "status": row["status"],
            "category": row["category"],
            "title": row["title"],
            "content": row["content"],
            "tags": row["tags"],
            "provenance": row["provenance"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "transition": edge_by_from.get(vid),
        })
    return {
        "versions": versions,
        "edges": list(edges),
        "current_memory_id": current_id,
        "current_row": current_row,
        "current_status": current_status,
    }


class _MultiChainFakeSnapshot:
    def __init__(self, chains_by_member: dict[str, dict], rows_by_id: dict[str, dict]):
        self._chains = chains_by_member
        self._rows = rows_by_id

    def read_one(self, memory_id: str):
        row = self._rows.get(memory_id)
        return dict(row) if row is not None else None

    def read_chain(self, memory_id: str):
        return self._chains.get(memory_id)

    def read_edge_by_from(self, memory_id: str):
        chain = self._chains.get(memory_id)
        if not chain:
            return None
        for edge in chain.get("edges", []):
            if edge.get("from_memory_id") == memory_id:
                return dict(edge)
        return None


def _install_fake_snapshot(monkeypatch, chains: list[dict]):
    import contextlib
    import v3core.active_memory_store as ams

    rows_by_id: dict[str, dict] = {}
    chains_by_member: dict[str, dict] = {}
    for ch in chains:
        for v in ch["versions"]:
            vid = v["memory_id"]
            rows_by_id[vid] = _make_timeline_row(
                vid,
                provenance=v["provenance"],
                title=v["title"],
                content=v["content"],
                status=v["status"],
                created_at=v["created_at"],
            )
            chains_by_member[vid] = ch

    snap = _MultiChainFakeSnapshot(chains_by_member, rows_by_id)

    @contextlib.contextmanager
    def _factory(*_a, **_kw):
        yield snap

    monkeypatch.setattr(ams, "_read_snapshot", _factory)


def _build_scope_fixture_chains() -> list[dict]:
    # 1) Owned proj_a chain with declared effective_at (T0 -> T1)
    a1 = _make_timeline_row(
        "mem_a_v1",
        provenance={"scope": "project", "project_id": "proj_a"},
        title="AlphaV1",
        content="alpha v1 payload",
        status="archived",
        created_at="2026-01-10T00:00:00+00:00",
    )
    a2 = _make_timeline_row(
        "mem_a_v2",
        provenance={"scope": "project", "project_id": "proj_a"},
        title="AlphaV2",
        content="alpha v2 payload",
        status="active",
        created_at="2026-01-20T00:00:00+00:00",
    )
    ch_a = _make_timeline_chain(
        [a1, a2],
        [_make_timeline_edge(
            "rel_a_12", "mem_a_v1", "mem_a_v2",
            recorded_at="2026-01-20T00:00:00+00:00",
            effective_at="2026-01-15T00:00:00+00:00",
        )],
    )

    # 2) Foreign proj_b chain with NULL effective_at -> EFFECTIVE_TIME_INDETERMINATE
    b1 = _make_timeline_row(
        "mem_b_v1",
        provenance={"scope": "project", "project_id": "proj_b"},
        title="BetaSecretTitle",
        content="beta confidential payload",
        status="archived",
        created_at="2026-01-10T00:00:00+00:00",
    )
    b2 = _make_timeline_row(
        "mem_b_v2",
        provenance={"scope": "project", "project_id": "proj_b"},
        title="BetaSecretV2",
        content="beta v2 confidential payload",
        status="active",
        created_at="2026-01-20T00:00:00+00:00",
    )
    ch_b = _make_timeline_chain(
        [b1, b2],
        [_make_timeline_edge(
            "rel_b_12", "mem_b_v1", "mem_b_v2",
            recorded_at="2026-01-20T00:00:00+00:00",
            effective_at=None,
        )],
    )

    # 3) Legacy default unscoped chain with NULL effective_at -> EFFECTIVE_TIME_INDETERMINATE
    d1 = _make_timeline_row(
        "mem_legacy_v1",
        provenance={"source": "legacy_cli"},
        title="LegacyDefaultSecret",
        content="legacy default confidential payload",
        status="archived",
        created_at="2026-01-10T00:00:00+00:00",
    )
    d2 = _make_timeline_row(
        "mem_legacy_v2",
        provenance={"source": "legacy_cli"},
        title="LegacyDefaultV2",
        content="legacy default v2 confidential payload",
        status="active",
        created_at="2026-01-20T00:00:00+00:00",
    )
    ch_legacy = _make_timeline_chain(
        [d1, d2],
        [_make_timeline_edge(
            "rel_legacy_12", "mem_legacy_v1", "mem_legacy_v2",
            recorded_at="2026-01-20T00:00:00+00:00",
            effective_at=None,
        )],
    )

    # 4) Mixed chain: owned proj_a row superseded by unreadable proj_b row
    m1 = _make_timeline_row(
        "mem_mix_a1",
        provenance={"scope": "project", "project_id": "proj_a"},
        title="MixAlphaHead",
        content="alpha head",
        status="archived",
        created_at="2026-01-10T00:00:00+00:00",
    )
    m2 = _make_timeline_row(
        "mem_mix_b2",
        provenance={"scope": "project", "project_id": "proj_b"},
        title="MixBetaLeak",
        content="beta leaked successor",
        status="active",
        created_at="2026-01-20T00:00:00+00:00",
    )
    ch_mix = _make_timeline_chain(
        [m1, m2],
        [_make_timeline_edge(
            "rel_mix_12", "mem_mix_a1", "mem_mix_b2",
            recorded_at="2026-01-20T00:00:00+00:00",
            effective_at="2026-01-15T00:00:00+00:00",
        )],
    )

    return [ch_a, ch_b, ch_legacy, ch_mix]


def test_active_memory_reader_scope_filtering_all_modes(monkeypatch):
    from v3core.active_memory_store import ActiveMemoryReader, ERR_EFFECTIVE_TIME_INDETERMINATE
    from v3core.memory_scope import ReadContext

    _install_fake_snapshot(monkeypatch, _build_scope_fixture_chains())
    reader = ActiveMemoryReader(pg=object())
    ctx_a = ReadContext(project_id="proj_a")

    # 1) Foreign and legacy indeterminate queries fail closed with zero leaked fields
    for forbidden_id, secret_marker in (
        ("mem_b_v1", "BetaSecretTitle"),
        ("mem_legacy_v1", "LegacyDefaultSecret"),
    ):
        for kwargs in (
            {"mode": "current"},
            {"mode": "history"},
            {"as_of": "2026-01-18T00:00:00+00:00", "basis": "effective"},
            {
                "from_ts": "2026-01-05T00:00:00+00:00",
                "to_ts": "2026-01-25T00:00:00+00:00",
                "basis": "effective",
            },
        ):
            res = reader.read_version(forbidden_id, read_context=ctx_a, **kwargs)
            assert res["success"] is False
            assert res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
            assert res["requested"] is None
            assert res["memory"] is None
            assert "segments" not in res
            assert "timeline" not in res
            assert "history" not in res
            assert "indeterminate_edge" not in res
            assert secret_marker not in json.dumps(res)

    # 2) Owned proj_a memory succeeds across current, history, as_of, and interval (with leading gap memory=None)
    res_cur = reader.read_version("mem_a_v1", mode="current", read_context=ctx_a)
    assert res_cur["success"] is True
    assert res_cur["resolved_memory_id"] == "mem_a_v2"

    res_hist = reader.read_version("mem_a_v1", mode="history", read_context=ctx_a)
    assert res_hist["success"] is True
    assert len(res_hist["history"]["versions"]) == 2

    res_as_of = reader.read_version(
        "mem_a_v1",
        as_of="2026-01-12T00:00:00+00:00",
        basis="effective",
        read_context=ctx_a,
    )
    assert res_as_of["success"] is True
    assert res_as_of["resolved_memory_id"] == "mem_a_v1"

    res_iv = reader.read_version(
        "mem_a_v1",
        from_ts="2026-01-05T00:00:00+00:00",
        to_ts="2026-01-25T00:00:00+00:00",
        basis="effective",
        read_context=ctx_a,
    )
    assert res_iv["success"] is True
    assert res_iv["segments"][0]["memory"] is None
    assert res_iv["segments"][0]["status"] == "absent"
    assert [s["memory_id"] for s in res_iv["segments"]] == [None, "mem_a_v1", "mem_a_v2"]

    # 3) Owned head with unreadable chain member fails closed in every mode
    for kwargs in (
        {"mode": "current"},
        {"mode": "history"},
        {"as_of": "2026-01-12T00:00:00+00:00", "basis": "effective"},
        {
            "from_ts": "2026-01-05T00:00:00+00:00",
            "to_ts": "2026-01-25T00:00:00+00:00",
            "basis": "effective",
        },
    ):
        res_mix = reader.read_version("mem_mix_a1", read_context=ctx_a, **kwargs)
        assert res_mix["success"] is False
        assert res_mix["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert "MixBetaLeak" not in json.dumps(res_mix)

    # 4) Missing memory still returns NOT_FOUND
    res_missing = reader.read_version("mem_does_not_exist", read_context=ctx_a)
    assert res_missing["success"] is False
    assert res_missing["error_code"] == "NOT_FOUND"

    # 5) Unscoped call (no filter) preserves diagnostic EFFECTIVE_TIME_INDETERMINATE payload
    res_unscoped = reader.read_version(
        "mem_b_v1",
        as_of="2026-01-18T00:00:00+00:00",
        basis="effective",
    )
    assert res_unscoped["success"] is False
    assert res_unscoped["error_code"] == ERR_EFFECTIVE_TIME_INDETERMINATE
    assert res_unscoped["requested"]["memory_id"] == "mem_b_v1"
    assert res_unscoped["indeterminate_edge"]["relation_id"] == "rel_b_12"


def test_mcp_gateway_memory_timeline_scope_isolation_and_interval_modes(monkeypatch):
    from v3core.active_memory_store import ERR_EFFECTIVE_TIME_INDETERMINATE

    _install_fake_snapshot(monkeypatch, _build_scope_fixture_chains())
    core = _FakeCore()

    scoped_ident = resolve_caller_identity(
        {}, harness="codex", machine_id="m1", project_id="proj_a", permission_tier="scoped_write",
    )
    scoped_gw = MCPGateway(core, scoped_ident)

    unscoped_ident = resolve_caller_identity(
        {}, harness="hermes", machine_id="m1", permission_tier="full", allow_unscoped=True,
    )
    unscoped_gw = MCPGateway(core, unscoped_ident)

    # 1) Scoped proj_a caller querying foreign proj_b & legacy default indeterminate timelines
    for forbidden_id, leak_tokens in (
        ("mem_b_v1", ("BetaSecretTitle", "beta confidential", "tag-mem_b_v1", "rel_b_12")),
        ("mem_legacy_v1", ("LegacyDefaultSecret", "legacy default", "tag-mem_legacy_v1", "rel_legacy_12")),
    ):
        for args in (
            {
                "target": "memory",
                "memory_id": forbidden_id,
                "as_of": "2026-01-18T00:00:00+00:00",
                "basis": "effective",
            },
            {
                "target": "memory",
                "memory_id": forbidden_id,
                "from_ts": "2026-01-05T00:00:00+00:00",
                "to_ts": "2026-01-25T00:00:00+00:00",
                "basis": "effective",
            },
        ):
            raw = scoped_gw.call_tool("memory_timeline", args)
            res = json.loads(raw)
            assert res["success"] is False
            assert res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
            assert "requested" not in res
            assert "segments" not in res
            assert "timeline" not in res
            assert "indeterminate_edge" not in res
            for tok in leak_tokens:
                assert tok not in raw

    # 2) Scoped proj_a caller querying owned proj_a memory in all modes including interval with gap
    cur = json.loads(scoped_gw.call_tool("memory_timeline", {
        "target": "memory", "memory_id": "mem_a_v1", "mode": "current",
    }))
    assert cur["success"] is True
    assert cur["resolved_memory_id"] == "mem_a_v2"

    hist = json.loads(scoped_gw.call_tool("memory_timeline", {
        "target": "memory", "memory_id": "mem_a_v1", "mode": "history",
    }))
    assert hist["success"] is True
    assert len(hist["history"]["versions"]) == 2

    as_of = json.loads(scoped_gw.call_tool("memory_timeline", {
        "target": "memory",
        "memory_id": "mem_a_v1",
        "as_of": "2026-01-12T00:00:00+00:00",
        "basis": "effective",
    }))
    assert as_of["success"] is True
    assert as_of["resolved_memory_id"] == "mem_a_v1"

    iv = json.loads(scoped_gw.call_tool("memory_timeline", {
        "target": "memory",
        "memory_id": "mem_a_v1",
        "from_ts": "2026-01-05T00:00:00+00:00",
        "to_ts": "2026-01-25T00:00:00+00:00",
        "basis": "effective",
    }))
    assert iv["success"] is True
    assert iv["segments"][0]["memory"] is None
    assert [s["memory_id"] for s in iv["segments"]] == [None, "mem_a_v1", "mem_a_v2"]
    assert iv["segments"][1]["memory"]["memory_id"] == "mem_a_v1"
    assert iv["segments"][2]["memory"]["memory_id"] == "mem_a_v2"

    # 3) Scoped proj_a caller querying owned memory with unreadable row in history chain
    mix = json.loads(scoped_gw.call_tool("memory_timeline", {
        "target": "memory", "memory_id": "mem_mix_a1", "mode": "current",
    }))
    assert mix["success"] is False
    assert mix["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # 4) Missing memory still returns NOT_FOUND
    missing = json.loads(scoped_gw.call_tool("memory_timeline", {
        "target": "memory", "memory_id": "mem_unknown_404",
    }))
    assert missing["success"] is False
    assert missing["error_code"] == "NOT_FOUND"

    # 5) Unscoped full-tier caller is denied project-scoped mem_b_v1 (fail-closed)
    #    while still receiving EFFECTIVE_TIME_INDETERMINATE diagnostics for legacy unscoped mem_legacy_v1
    for args in (
        {
            "target": "memory",
            "memory_id": "mem_b_v1",
            "as_of": "2026-01-18T00:00:00+00:00",
            "basis": "effective",
        },
        {
            "target": "memory",
            "memory_id": "mem_b_v1",
            "from_ts": "2026-01-05T00:00:00+00:00",
            "to_ts": "2026-01-25T00:00:00+00:00",
            "basis": "effective",
        },
    ):
        raw_ub = unscoped_gw.call_tool("memory_timeline", args)
        res_ub = json.loads(raw_ub)
        assert res_ub["success"] is False
        assert res_ub["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert "requested" not in res_ub
        assert "segments" not in res_ub
        assert "timeline" not in res_ub
        assert "indeterminate_edge" not in res_ub
        for tok in ("BetaSecretTitle", "beta confidential", "tag-mem_b_v1", "rel_b_12"):
            assert tok not in raw_ub

    u_as_of = json.loads(unscoped_gw.call_tool("memory_timeline", {
        "target": "memory",
        "memory_id": "mem_legacy_v1",
        "as_of": "2026-01-18T00:00:00+00:00",
        "basis": "effective",
    }))
    assert u_as_of["success"] is False
    assert u_as_of["error_code"] == ERR_EFFECTIVE_TIME_INDETERMINATE
    assert u_as_of["requested"]["memory_id"] == "mem_legacy_v1"
    assert u_as_of["indeterminate_edge"]["relation_id"] == "rel_legacy_12"
    assert u_as_of["timeline"]["versions"]

    u_iv = json.loads(unscoped_gw.call_tool("memory_timeline", {
        "target": "memory",
        "memory_id": "mem_legacy_v1",
        "from_ts": "2026-01-05T00:00:00+00:00",
        "to_ts": "2026-01-25T00:00:00+00:00",
        "basis": "effective",
    }))
    assert u_iv["success"] is False
    assert u_iv["error_code"] == ERR_EFFECTIVE_TIME_INDETERMINATE
    assert u_iv["requested"]["memory_id"] == "mem_legacy_v1"
    assert u_iv["indeterminate_edge"]["relation_id"] == "rel_legacy_12"


def test_mcp_gateway_memory_timeline_post_read_defense_in_depth(monkeypatch):
    import v3core.active_memory_store as ams

    owned_row = _make_timeline_row("mem_a", provenance={"scope": "project", "project_id": "proj_a"})
    foreign_row = _make_timeline_row(
        "mem_b",
        provenance={"scope": "project", "project_id": "proj_b"},
        title="ForeignSecret",
        content="must never leak",
    )
    responses = {}

    class _LeakyReader:
        def __init__(self, **kwargs):
            pass

        def read_version(self, mid, **kwargs):
            # Deliberately ignores visibility_check to test gateway post-read guard
            return dict(responses[mid])

    monkeypatch.setattr(ams, "ActiveMemoryReader", _LeakyReader)
    core = _FakeCore()
    ident = resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a")
    gw = MCPGateway(core, ident)

    # 1) success=False EFFECTIVE_TIME_INDETERMINATE with foreign requested
    responses["case_indet_foreign"] = {
        "success": False,
        "error_code": "EFFECTIVE_TIME_INDETERMINATE",
        "requested": foreign_row,
        "timeline": {"versions": [{"memory_id": "mem_b", "label": "indeterminate"}], "edges": []},
    }
    raw1 = gw.call_tool("memory_timeline", {"target": "memory", "memory_id": "case_indet_foreign"})
    r1 = json.loads(raw1)
    assert r1["success"] is False
    assert r1["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
    assert "ForeignSecret" not in raw1

    # 2) success=False with foreign provenance inside timeline["versions"]
    responses["case_indet_tl"] = {
        "success": False,
        "error_code": "EFFECTIVE_TIME_INDETERMINATE",
        "requested": owned_row,
        "timeline": {"versions": [owned_row, foreign_row], "edges": []},
    }
    r2 = json.loads(gw.call_tool("memory_timeline", {"target": "memory", "memory_id": "case_indet_tl"}))
    assert r2["success"] is False
    assert r2["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # 3) success=True interval with memory=None gap + owned segment["memory"] -> allowed
    responses["case_iv_ok"] = {
        "success": True,
        "requested": owned_row,
        "memory": owned_row,
        "segments": [
            {"memory_id": None, "status": "absent", "memory": None},
            {"memory_id": "mem_a", "status": "active", "memory": owned_row},
        ],
    }
    r3 = json.loads(gw.call_tool("memory_timeline", {"target": "memory", "memory_id": "case_iv_ok"}))
    assert r3["success"] is True
    assert len(r3["segments"]) == 2

    # 4) success=True interval with foreign segment["memory"] -> blocked
    responses["case_iv_bad"] = {
        "success": True,
        "requested": owned_row,
        "memory": owned_row,
        "segments": [
            {"memory_id": "mem_a", "status": "active", "memory": owned_row},
            {"memory_id": "mem_b", "status": "active", "memory": foreign_row},
        ],
    }
    r4 = json.loads(gw.call_tool("memory_timeline", {"target": "memory", "memory_id": "case_iv_bad"}))
    assert r4["success"] is False
    assert r4["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # 5) success=True history dict with foreign row in history["versions"] -> blocked
    responses["case_hist_bad"] = {
        "success": True,
        "requested": owned_row,
        "current": owned_row,
        "memory": owned_row,
        "history": {"versions": [owned_row, foreign_row], "edges": []},
    }
    r5 = json.loads(gw.call_tool("memory_timeline", {"target": "memory", "memory_id": "case_hist_bad"}))
    assert r5["success"] is False
    assert r5["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT


# ── 7. Legacy Tools Fail-Closed Validation & Startup Logging ─────────────────


def _install_fake_fastmcp(monkeypatch):
    added = []
    run_calls = []

    class _FakeFastMCP:
        def __init__(self, server_name):
            self.server_name = server_name

        def add_tool(self, fn, name="", description=""):
            added.append((name, description, fn))

        def run(self, transport="stdio"):
            run_calls.append(transport)

    fake_mcp_mod = types.ModuleType("mcp")
    fake_server_mod = types.ModuleType("mcp.server")
    fake_fastmcp_mod = types.ModuleType("mcp.server.fastmcp")
    fake_fastmcp_mod.FastMCP = _FakeFastMCP
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp_mod)
    monkeypatch.setitem(sys.modules, "mcp.server", fake_server_mod)
    monkeypatch.setitem(sys.modules, "mcp.server.fastmcp", fake_fastmcp_mod)
    return added, run_calls


def test_build_mcp_server_legacy_tools_requires_unscoped_full(monkeypatch):
    from v3core.mcp_gateway import MCPCallerIdentity

    added, _ = _install_fake_fastmcp(monkeypatch)
    core = _FakeCore()

    rejected_identities = [
        None,
        resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a", permission_tier="read_only"),
        resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a", permission_tier="scoped_write"),
        resolve_caller_identity({}, harness="codex", machine_id="m1", permission_tier="scoped_write"),
        resolve_caller_identity({}, harness="codex", machine_id="m1", permission_tier="full", allow_unscoped=False),
        resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a", permission_tier="full"),
        MCPCallerIdentity(
            harness="codex",
            machine_id="m1",
            project_id="proj_a",
            agent_id="",
            permission_tier="full",
            allow_unscoped=True,
        ),
        MCPCallerIdentity(
            harness="codex",
            machine_id="m1",
            project_id="",
            agent_id="codex@m1",
            permission_tier="full",
            allow_unscoped=True,
        ),
    ]

    for bad_ident in rejected_identities:
        with pytest.raises(ValueError) as exc_info:
            mcp_server._build_mcp_server(core, identity=bad_ident, legacy_tools=True)
        msg = str(exc_info.value)
        assert "legacy_tools=True is forbidden" in msg
        assert "--tier full --allow-unscoped" in msg
        assert "7 focused" in msg
    assert added == []

    unscoped_full = resolve_caller_identity(
        {},
        harness="codex",
        machine_id="m1",
        permission_tier="full",
        allow_unscoped=True,
    )
    assert unscoped_full.is_unscoped is True
    _, tool_names = mcp_server._build_mcp_server(core, identity=unscoped_full, legacy_tools=True)
    assert len(tool_names) == 13
    assert set(tool_names) == mcp_server._EXPOSED_TOOLS
    assert len(added) == 13


def test_run_mcp_legacy_tools_fails_closed_before_stdio_bind(monkeypatch):
    import v3core

    _, run_calls = _install_fake_fastmcp(monkeypatch)
    shutdown_calls = []

    class _StubV3Core:
        def __init__(self, profile="default"):
            self.profile = profile
            self.config = {"body": {"project_id": "proj_pinned"}} if profile == "scoped_profile" else {}

        def initialize(self):
            return None

        def shutdown(self):
            shutdown_calls.append(self.profile)

    monkeypatch.setattr(v3core, "V3Core", _StubV3Core)

    disallowed_cases = [
        {"profile": "default", "permission_tier": "read_only", "allow_unscoped": False, "legacy_tools": True},
        {"profile": "default", "permission_tier": "scoped_write", "allow_unscoped": False, "legacy_tools": True},
        {"profile": "default", "permission_tier": "full", "allow_unscoped": False, "legacy_tools": True},
        {"profile": "default", "permission_tier": "full", "allow_unscoped": True, "project_id": "proj_a", "legacy_tools": True},
        {"profile": "default", "permission_tier": "full", "allow_unscoped": True, "agent_id": "codex@m1", "legacy_tools": True},
        {"profile": "scoped_profile", "permission_tier": "full", "allow_unscoped": True, "legacy_tools": True},
    ]

    for kwargs in disallowed_cases:
        with pytest.raises(SystemExit) as exc_info:
            mcp_server.run_mcp(**kwargs)
        assert exc_info.value.code != 0

    assert run_calls == []
    assert len(shutdown_calls) == len(disallowed_cases)


def test_run_mcp_startup_logging_legacy_unscoped_vs_focused(monkeypatch, caplog):
    import logging
    import v3core

    _, run_calls = _install_fake_fastmcp(monkeypatch)

    class _StubV3Core:
        def __init__(self, profile="default"):
            self.profile = profile
            self.config = {}

        def initialize(self):
            return None

        def shutdown(self):
            return None

    monkeypatch.setattr(v3core, "V3Core", _StubV3Core)

    # 1) Legacy unscoped full mode logs mode=legacy_unscoped, scope_mode=unscoped, and warning
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="v3core.mcp_server"):
        mcp_server.run_mcp(
            profile="default",
            harness="codex",
            machine_id="m1",
            permission_tier="full",
            allow_unscoped=True,
            legacy_tools=True,
        )
    assert run_calls == ["stdio"]
    info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    warn_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    all_msgs = "\n".join(r.getMessage() for r in caplog.records)
    assert any("mode=legacy_unscoped" in m and "scope_mode=unscoped" in m for m in info_msgs)
    assert "scope_mode=scoped" not in all_msgs
    assert any(
        "mode=legacy_unscoped" in m and "anti-echo" in m and "scope isolation" in m
        for m in warn_msgs
    )

    # 2) Focused scoped mode logs mode=focused and scope_mode=scoped without legacy warning
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="v3core.mcp_server"):
        mcp_server.run_mcp(
            profile="default",
            harness="codex",
            machine_id="m1",
            project_id="proj_a",
            permission_tier="scoped_write",
            allow_unscoped=False,
            legacy_tools=False,
        )
    assert run_calls == ["stdio", "stdio"]
    info_msgs2 = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    warn_msgs2 = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("mode=focused" in m and "scope_mode=scoped" in m and "project_id=proj_a" in m for m in info_msgs2)
    assert not any("mode=legacy_unscoped" in m for m in warn_msgs2)


def test_cli_mcp_help_documents_legacy_tools_unscoped_full_requirement(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["v3-core", "mcp", "--help"])
    with pytest.raises(SystemExit) as exc_info:
        cli_main()
    assert exc_info.value.code == 0
    help_text = capsys.readouterr().out
    assert "--legacy-tools" in help_text
    assert "--tier full --allow-unscoped" in help_text
    assert "unscoped profile" in help_text


def test_call_tool_invalid_and_missing_arguments_return_invalid_request():
    core = _FakeCore()
    ident = resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a")
    gw = MCPGateway(core, ident)

    # Unknown keyword argument -> ERR_INVALID_REQUEST (not unhandled TypeError)
    res_unknown = json.loads(gw.call_tool("memory_status", {"bogus_kwarg": "val"}))
    assert res_unknown["success"] is False
    assert res_unknown["error_code"] == ERR_INVALID_REQUEST

    # Missing required argument on memory_recall -> ERR_INVALID_REQUEST
    res_missing = json.loads(gw.call_tool("memory_recall", {}))
    assert res_missing["success"] is False
    assert res_missing["error_code"] == ERR_INVALID_REQUEST

    # Missing required arguments on memory_remember -> ERR_INVALID_REQUEST
    res_missing_rem = json.loads(gw.call_tool("memory_remember", {"category": "facts"}))
    assert res_missing_rem["success"] is False
    assert res_missing_rem["error_code"] == ERR_INVALID_REQUEST

    # Non-mapping arguments -> ERR_INVALID_REQUEST
    res_non_map = json.loads(gw.call_tool("memory_status", ["not", "a", "dict"]))  # type: ignore[arg-type]
    assert res_non_map["success"] is False
    assert res_non_map["error_code"] == ERR_INVALID_REQUEST


def test_store_query_exceptions_return_sanitized_internal_errors(monkeypatch):
    import v3core.session_checkpoint as sc
    import v3core.task_handoff as th
    import v3core.topic_v2 as tv2

    dsn_secret = "supersecret_pg_pass_99"
    db_exc = RuntimeError(f"postgresql://hippo:{dsn_secret}@db.internal:5432/hippo connection failed")

    # 1) memory_checkpoint(action="list") catches store failure without leaking secret
    monkeypatch.setattr(sc, "list_checkpoints", lambda *_a, **_kw: (_ for _ in ()).throw(db_exc))
    core = _FakeCore()
    ident = resolve_caller_identity({}, harness="codex", machine_id="m1", project_id="proj_a")
    gw = MCPGateway(core, ident)

    raw_cp = gw.call_tool("memory_checkpoint", {"action": "list", "session_id": "*"})
    res_cp = json.loads(raw_cp)
    assert res_cp["success"] is False
    assert res_cp["error_code"] == ERR_INTERNAL
    assert dsn_secret not in raw_cp

    # 2) memory_handoff fallback store path (core without get_task_handoff) catches store failure
    class _FallbackCore:
        def __init__(self):
            self.config = {}
            self._config = {}
            self._pg_pool = object()
            self._pg = None

    monkeypatch.setattr(th, "build_task_handoff_from_store", lambda *_a, **_kw: (_ for _ in ()).throw(db_exc))
    fb_gw = MCPGateway(_FallbackCore(), ident)
    raw_ho = fb_gw.call_tool("memory_handoff", {"task_id": "task_1"})
    res_ho = json.loads(raw_ho)
    assert res_ho["success"] is False
    assert res_ho["error_code"] == ERR_INTERNAL
    assert dsn_secret not in raw_ho

    # 3) memory_timeline(target="topic") catches store failure without leaking secret
    monkeypatch.setattr(tv2, "query_topic_claims_timeline", lambda *_a, **_kw: (_ for _ in ()).throw(db_exc))
    unscoped_ident = resolve_caller_identity(
        {}, harness="hermes", machine_id="m1", permission_tier="full", allow_unscoped=True,
    )
    unscoped_gw = MCPGateway(core, unscoped_ident)
    raw_tl = unscoped_gw.call_tool("memory_timeline", {"target": "topic", "topic_id": "topic_99"})
    res_tl = json.loads(raw_tl)
    assert res_tl["success"] is False
    assert res_tl["error_code"] == ERR_INTERNAL
    assert res_tl["topic_id"] == "topic_99"
    assert dsn_secret not in raw_tl


def test_pinned_session_conflict_checks_across_gateway_and_typed_handlers(monkeypatch):
    import v3core.session_checkpoint as sc

    core = _FakeCore(hits=[{"source_id": "qa_1", "title": "T", "content": "fact"}])
    pinned_ident = resolve_caller_identity(
        {},
        harness="codex",
        machine_id="m1",
        project_id="proj_a",
        session_id="sess_pinned",
        permission_tier="scoped_write",
    )
    gw = MCPGateway(core, pinned_ident)
    typed_handlers = {name: fn for name, _, fn in build_typed_tool_handlers(gw)}

    # 1) MCPCallerIdentity.resolve_session_id & to_read_context
    assert pinned_ident.resolve_session_id("") == "sess_pinned"
    assert pinned_ident.resolve_session_id("   ") == "sess_pinned"
    assert pinned_ident.resolve_session_id("sess_pinned") == "sess_pinned"
    assert pinned_ident.resolve_session_id("  sess_pinned  ") == "sess_pinned"
    with pytest.raises(ValueError, match="conflicts with server-pinned session_id"):
        pinned_ident.resolve_session_id("sess_other")
    with pytest.raises(ValueError, match="conflicts with server-pinned session_id"):
        pinned_ident.to_read_context(session_id="sess_other")
    assert pinned_ident.to_read_context(session_id="").session_id == "sess_pinned"
    assert pinned_ident.to_read_context(session_id="sess_pinned").session_id == "sess_pinned"

    # _get_scoped_checkpoint fails closed on direct conflicting call
    with pytest.raises(ValueError, match="conflicts with server-pinned session_id"):
        gw._get_scoped_checkpoint(session_id="sess_other")

    # 2) Conflicting session_id rejected with ERR_SCOPE_OWNERSHIP_CONFLICT across call_tool AND typed handlers
    for invoke in (
        lambda tool, kwargs: json.loads(gw.call_tool(tool, kwargs)),
        lambda tool, kwargs: json.loads(typed_handlers[tool](**kwargs)),
    ):
        rec_err = invoke("memory_recall", {"query": "fact", "session_id": "sess_other", "include_checkpoint": False})
        assert rec_err["success"] is False
        assert rec_err["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

        rem_err = invoke(
            "memory_remember",
            {
                "category": "facts",
                "title": "T",
                "content": "C",
                "scope": "session",
                "session_id": "sess_other",
            },
        )
        assert rem_err["success"] is False
        assert rem_err["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert rem_err["durable"] is False

        for cp_args in (
            {"action": "get", "session_id": "sess_other"},
            {"action": "save", "session_id": "sess_other", "goal": "g"},
            {"action": "list", "session_id": "sess_other"},
            {"action": "list", "session_id": "*"},
        ):
            cp_err = invoke("memory_checkpoint", cp_args)
            assert cp_err["success"] is False
            assert cp_err["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

        ho_err = invoke("memory_handoff", {"session_id": "sess_other"})
        assert ho_err["success"] is False
        assert ho_err["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    assert core.prefetch_calls == []
    assert core.store_calls == []
    assert core.checkpoint_save_calls == []

    # 3) Matching and whitespace-only session_id succeed and resolve to pinned session_id
    monkeypatch.setattr(sc, "list_checkpoints", lambda *a, **kw: [])
    for ok_sid in ("", "   ", "sess_pinned", " sess_pinned "):
        rec_ok = json.loads(gw.call_tool("memory_recall", {"query": "fact", "session_id": ok_sid, "include_checkpoint": False}))
        assert rec_ok["success"] is True
        assert core.prefetch_calls[-1][2]["read_context"].session_id == "sess_pinned"

        rem_ok = json.loads(
            gw.call_tool(
                "memory_remember",
                {"category": "facts", "title": "T", "content": "C", "scope": "session", "session_id": ok_sid},
            )
        )
        assert rem_ok["success"] is True
        assert core.store_calls[-1][3]["provenance"]["session_id"] == "sess_pinned"

        cp_save_ok = json.loads(
            gw.call_tool("memory_checkpoint", {"action": "save", "session_id": ok_sid, "goal": "g"})
        )
        assert cp_save_ok["success"] is True
        assert core.checkpoint_save_calls[-1][0] == "sess_pinned"

        cp_list_ok = json.loads(gw.call_tool("memory_checkpoint", {"action": "list", "session_id": ok_sid}))
        assert cp_list_ok["success"] is True
        assert cp_list_ok["session_id"] == "sess_pinned"

        ho_ok = json.loads(gw.call_tool("memory_handoff", {"session_id": ok_sid}))
        assert ho_ok["success"] is True

    # 4) Unpinned identity preserves caller session_id and wildcard checkpoint listing
    unpinned_ident = resolve_caller_identity(
        {},
        harness="codex",
        machine_id="m1",
        project_id="proj_a",
        permission_tier="scoped_write",
    )
    unpinned_gw = MCPGateway(core, unpinned_ident)
    assert unpinned_ident.to_read_context(session_id="sess_dyn").session_id == "sess_dyn"
    cp_wild = json.loads(unpinned_gw.call_tool("memory_checkpoint", {"action": "list", "session_id": "*"}))
    assert cp_wild["success"] is True
    assert cp_wild["session_id"] == "*"


def test_pinned_session_visibility_and_mutation_isolation(monkeypatch):
    import v3core.active_memory_store as ams
    import v3core.session_checkpoint as sc
    from v3core.mcp_gateway import (
        _can_mutate_explicit_memory,
        _is_checkpoint_visible,
        _is_explicit_memory_visible,
    )

    pinned_ident = resolve_caller_identity(
        {},
        harness="codex",
        machine_id="m1",
        project_id="proj_a",
        session_id="sess_a",
        permission_tier="scoped_write",
    )
    unpinned_ident = resolve_caller_identity(
        {},
        harness="codex",
        machine_id="m1",
        project_id="proj_a",
        permission_tier="scoped_write",
    )

    prov_sess_a = {"scope": "session", "project_id": "proj_a", "agent_id": "codex@m1", "session_id": "sess_a"}
    prov_sess_b = {"scope": "session", "project_id": "proj_a", "agent_id": "codex@m1", "session_id": "sess_b"}
    prov_sess_missing = {"scope": "session", "project_id": "proj_a", "agent_id": "codex@m1"}

    # _is_explicit_memory_visible: pinned identity cannot read sess_b even if caller passes session_id="sess_b"
    assert _is_explicit_memory_visible(prov_sess_a, pinned_ident) is True
    assert _is_explicit_memory_visible(prov_sess_a, pinned_ident, session_id="sess_a") is True
    assert _is_explicit_memory_visible(prov_sess_b, pinned_ident) is False
    assert _is_explicit_memory_visible(prov_sess_b, pinned_ident, session_id="sess_b") is False
    assert _is_explicit_memory_visible(prov_sess_b, unpinned_ident, session_id="sess_b") is True

    # _can_mutate_explicit_memory: pinned identity cannot mutate another session's session-scoped memory
    ok_a, _, _ = _can_mutate_explicit_memory(prov_sess_a, pinned_ident)
    assert ok_a is True
    ok_b, code_b, _ = _can_mutate_explicit_memory(prov_sess_b, pinned_ident)
    assert ok_b is False
    assert code_b == ERR_SCOPE_OWNERSHIP_CONFLICT
    ok_m, code_m, _ = _can_mutate_explicit_memory(prov_sess_missing, pinned_ident)
    assert ok_m is False
    assert code_m == ERR_SCOPE_OWNERSHIP_CONFLICT
    # Unpinned identity keeps existing project/agent ownership behavior
    ok_unpinned, _, _ = _can_mutate_explicit_memory(prov_sess_b, unpinned_ident)
    assert ok_unpinned is True

    # End-to-end memory_correct rejects mutating another session's session-scoped memory
    fake_rows = {
        "mem_sess_a": {"memory_id": "mem_sess_a", "provenance": prov_sess_a},
        "mem_sess_b": {"memory_id": "mem_sess_b", "provenance": prov_sess_b},
    }
    writer_calls = []

    class _FakeReader:
        def __init__(self, **kwargs):
            pass

        def get_by_memory_id(self, mid):
            return fake_rows.get(mid)

    class _FakeWriter:
        def __init__(self, **kwargs):
            pass

        def correct(self, mid, **kwargs):
            writer_calls.append((mid, kwargs))
            return {"success": True, "old_memory_id": mid, "new_memory_id": mid + "_v2"}

    monkeypatch.setattr(ams, "ActiveMemoryReader", _FakeReader)
    monkeypatch.setattr(ams, "ActiveMemoryWriter", _FakeWriter)

    gw = MCPGateway(_FakeCore(), pinned_ident)
    res_b = json.loads(gw.call_tool("memory_correct", {"memory_id": "mem_sess_b", "replacement_content": "hijack"}))
    assert res_b["success"] is False
    assert res_b["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
    assert writer_calls == []

    res_a = json.loads(gw.call_tool("memory_correct", {"memory_id": "mem_sess_a", "replacement_content": "valid"}))
    assert res_a["success"] is True
    assert len(writer_calls) == 1

    # _is_checkpoint_visible: pinned identity hides other sessions' session-scoped checkpoints, keeps own & project-scoped
    cp_sess_a = sc.SessionCheckpoint(
        checkpoint_id="cp_a", session_id="sess_a", project_id="proj_a", agent_id="codex@m1", scope="session", goal="a"
    )
    cp_sess_b = sc.SessionCheckpoint(
        checkpoint_id="cp_b", session_id="sess_b", project_id="proj_a", agent_id="codex@m1", scope="session", goal="b"
    )
    cp_proj_b = sc.SessionCheckpoint(
        checkpoint_id="cp_proj", session_id="sess_b", project_id="proj_a", agent_id="hermes@m0", scope="project", goal="p"
    )
    assert _is_checkpoint_visible(cp_sess_a.to_dict(), pinned_ident) is True
    assert _is_checkpoint_visible(cp_sess_b.to_dict(), pinned_ident) is False
    assert _is_checkpoint_visible(cp_proj_b.to_dict(), pinned_ident) is True
    assert _is_checkpoint_visible(cp_sess_b.to_dict(), unpinned_ident) is True




