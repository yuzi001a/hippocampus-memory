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
