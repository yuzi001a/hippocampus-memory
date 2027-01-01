# -*- coding: utf-8 -*-
"""Regression tests for fail-closed scope guards in handoff, checkpoint, and MCP paths."""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
for _p in (str(_CORE_SRC), str(_CORE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v3core.mcp_gateway import (  # noqa: E402
    ERR_INVALID_REQUEST,
    ERR_SCOPE_UNAVAILABLE,
    MCPCallerIdentity,
    MCPGateway,
)
from v3core.mcp_http import (  # noqa: E402
    MCPTokenEntry,
    MCPTokenRegistry,
    build_mcp_http_handler,
)
from v3core.memory_scope import ERR_SCOPE_OWNERSHIP_CONFLICT, ReadContext  # noqa: E402
from v3core.serve import build_handler  # noqa: E402
from v3core.session_checkpoint import (  # noqa: E402
    SessionCheckpoint,
    load_latest_checkpoint,
    save_checkpoint,
)
from v3core.task_handoff import (  # noqa: E402
    HandoffEvidence,
    _is_item_visible,
    _load_scoped_explicit_evidence,
    assemble_task_handoff,
)
from v3core.tools.api_get import handle_v3_get  # noqa: E402


# ── Requirement 1 & 6: _handle_handoff scope lock & no TypeError retry ───────


def test_v3_get_handoff_rejects_widening_or_conflicting_scope_axes():
    seen: list[ReadContext] = []

    class _ProjOnlyCore:
        config = {"body": {"project_id": "proj-a"}}
        _active_session_id = "sess-a"

        def get_task_handoff(self, task_id="", session_id="", parent_session_id="", read_context=None):
            seen.append(read_context)
            return {
                "success": True,
                "handoff": {"task_id": task_id, "project_id": read_context.project_id},
                "block": "[handoff]",
            }

    # Widening empty agent_id axis must fail closed
    widen_agent = json.loads(
        handle_v3_get(
            {"target": "handoff", "task_id": "t1", "agent_id": "agent-secret"},
            core=_ProjOnlyCore(),
        )
    )
    assert widen_agent["success"] is False
    assert widen_agent["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # Conflicting project_id must fail closed
    conflict_proj = json.loads(
        handle_v3_get(
            {"target": "handoff", "task_id": "t1", "project_id": "proj-b"},
            core=_ProjOnlyCore(),
        )
    )
    assert conflict_proj["success"] is False
    assert conflict_proj["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # Matching configured project_id with no extra axes succeeds
    ok = json.loads(
        handle_v3_get(
            {"target": "handoff", "task_id": "t1", "project_id": "proj-a"},
            core=_ProjOnlyCore(),
        )
    )
    assert ok["success"] is True
    assert len(seen) == 1
    assert seen[0].project_id == "proj-a"
    assert seen[0].agent_id == ""


def test_v3_get_handoff_unscoped_profile_rejects_caller_scope_widening():
    class _UnscopedCore:
        config = {}
        _active_session_id = "sess-u"

        def get_task_handoff(self, task_id="", session_id="", parent_session_id="", read_context=None):
            return {"success": True, "handoff": {}, "block": ""}

    denied_proj = json.loads(
        handle_v3_get(
            {"target": "handoff", "project_id": "proj-secret"},
            core=_UnscopedCore(),
        )
    )
    assert denied_proj["success"] is False
    assert denied_proj["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    denied_agent = json.loads(
        handle_v3_get(
            {"target": "handoff", "agent_id": "agent-secret"},
            core=_UnscopedCore(),
        )
    )
    assert denied_agent["success"] is False
    assert denied_agent["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT


def test_v3_get_handoff_fails_closed_on_typeerror_without_unscoped_retry():
    calls = 0

    class _LegacyHandoffCore:
        config = {"body": {"project_id": "proj-a"}}
        _active_session_id = "sess-a"

        def get_task_handoff(self, task_id="", session_id="", parent_session_id=""):
            nonlocal calls
            calls += 1
            return {"success": True, "handoff": {"leaked": True}, "block": "LEAK"}

    res = json.loads(
        handle_v3_get({"target": "handoff", "task_id": "t1"}, core=_LegacyHandoffCore())
    )
    assert res["success"] is False
    assert res["error_code"] == "SCOPE_UNAVAILABLE"
    assert calls == 0


# ── Requirement 2: _is_item_visible for None reader & GET /handoff ───────────


def test_is_item_visible_none_reader_excludes_scoped_items():
    # Allowed for default unscoped reader (reader=None)
    assert _is_item_visible(None) is True
    assert _is_item_visible(None, scope="global") is True
    assert _is_item_visible(None, scope="GLOBAL") is True

    # Excluded for default unscoped reader
    assert _is_item_visible(None, scope="project", project_id="proj-a") is False
    assert _is_item_visible(None, project_id="proj-a") is False
    assert _is_item_visible(None, scope="agent", agent_id="ag-1") is False
    assert _is_item_visible(None, agent_id="ag-1") is False
    assert _is_item_visible(None, scope="session", session_id="sess-1") is False
    assert _is_item_visible(None, session_id="sess-1") is False
    assert _is_item_visible(None, scope="project") is False

    # Explicit unrestricted reader still sees scoped items
    assert _is_item_visible(ReadContext(unrestricted=True), scope="project", project_id="proj-a") is True


def test_get_handoff_unscoped_excludes_project_agent_session_memories():
    evidence = [
        HandoffEvidence(source_id="m_global", kind="explicit_memory", summary="Global fact", verified=True, scope="global"),
        HandoffEvidence(source_id="m_legacy", kind="explicit_memory", summary="Legacy fact", verified=True),
        HandoffEvidence(source_id="m_proj", kind="explicit_memory", summary="Proj secret", verified=True, scope="project", project_id="proj-a"),
        HandoffEvidence(source_id="m_agent", kind="explicit_memory", summary="Agent secret", verified=True, scope="agent", agent_id="ag-1"),
        HandoffEvidence(source_id="m_sess", kind="explicit_memory", summary="Session secret", verified=True, scope="session", session_id="s-1"),
    ]

    class _UnscopedServeCore:
        config = {}

        def get_task_handoff(self, task_id="", session_id="", parent_session_id="", read_context=None):
            assert read_context is None
            pkt = assemble_task_handoff(
                task_id=task_id,
                reliable_evidence=evidence,
                read_context=read_context,
            )
            return {"success": True, "handoff": pkt.to_dict(), "block": pkt.format_handoff_block()}

    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(_UnscopedServeCore(), {}))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("GET", "/handoff?task_id=t1")
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 200
        bg_ids = {item["source_id"] for item in body["handoff"]["relevant_background"]}
        assert bg_ids == {"m_global", "m_legacy"}
        assert body["handoff"]["skipped_by_scope"] == 3
        assert "Proj secret" not in body["block"]
        assert "Agent secret" not in body["block"]
        assert "Session secret" not in body["block"]
    finally:
        server.shutdown()
        server.server_close()


# ── Requirement 3: SQL scope predicates in _load_scoped_explicit_evidence ────


def test_load_scoped_explicit_evidence_pushes_sql_scope_predicates_before_limit():
    executed: list[tuple[str, tuple]] = []

    class _FakeCur:
        def __init__(self, has_rel: bool):
            self._has_rel = has_rel
            self._step = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            if self._step > 0:
                executed.append((sql, tuple(params or ())))
            self._step += 1

        def fetchone(self):
            return ("public.explicit_memories", "public.memory_relations" if self._has_rel else None)

        def fetchall(self):
            return []

    class _FakePg:
        def __init__(self, has_rel: bool = True):
            self._has_rel = has_rel

        @contextlib.contextmanager
        def lease(self, timeout=3.0):
            cur = _FakeCur(self._has_rel)
            yield type("_Conn", (), {"cursor": lambda _s: cur})()

    # 1. None reader -> filters to NULL / global before LIMIT 50
    _load_scoped_explicit_evidence(_FakePg(has_rel=True), read_context=None)
    sql_none, params_none = executed[-1]
    assert "WHERE " in sql_none and sql_none.index("WHERE ") < sql_none.index("LIMIT 50")
    assert "= 'global'" in sql_none and "IS NULL" in sql_none
    assert params_none == ()

    # 2. Scoped project reader -> pushes project_id param before LIMIT 50
    _load_scoped_explicit_evidence(_FakePg(has_rel=True), read_context=ReadContext(project_id="proj-a"))
    sql_proj, params_proj = executed[-1]
    assert "WHERE " in sql_proj and sql_proj.index("WHERE ") < sql_proj.index("LIMIT 50")
    assert "m.provenance->>'project_id'" in sql_proj
    assert params_proj == ("proj-a",)

    # 3. Without memory_relations table -> no alias, pushes agent_id & session_id
    _load_scoped_explicit_evidence(
        _FakePg(has_rel=False),
        read_context=ReadContext(agent_id="ag-1", session_id="s-1"),
    )
    sql_ag, params_ag = executed[-1]
    assert "WHERE " in sql_ag and sql_ag.index("WHERE ") < sql_ag.index("LIMIT 50")
    assert "m.provenance" not in sql_ag
    assert "provenance->>'agent_id'" in sql_ag
    assert "provenance->>'session_id'" in sql_ag
    assert params_ag == ("ag-1", "s-1")


# ── Requirement 4 & 5: Checkpoint scope isolation (PG + local JSON + HTTP) ───


def test_load_latest_checkpoint_enforces_project_and_agent_in_local_json(tmp_path: Path):
    save_checkpoint(
        SessionCheckpoint(
            checkpoint_id="cp_b",
            session_id="sess-b",
            goal="Secret Project B goal",
            project_id="proj-b",
            agent_id="agent-b",
            scope="project",
        ),
        state_dir=tmp_path,
    )
    save_checkpoint(
        SessionCheckpoint(
            checkpoint_id="cp_a",
            session_id="sess-a",
            goal="Project A goal",
            project_id="proj-a",
            agent_id="agent-a",
            scope="session",
        ),
        state_dir=tmp_path,
    )

    # proj-a caller querying sess-b must NOT see proj-b checkpoint
    assert load_latest_checkpoint("sess-b", state_dir=tmp_path, project_id="proj-a") is None
    # agent-a caller querying sess-b must NOT see agent-b checkpoint
    assert load_latest_checkpoint("sess-b", state_dir=tmp_path, agent_id="agent-a") is None
    # Matching scope sees its own checkpoint
    own = load_latest_checkpoint("sess-a", state_dir=tmp_path, project_id="proj-a", agent_id="agent-a")
    assert own is not None and own.checkpoint_id == "cp_a"


def test_load_latest_checkpoint_enforces_project_and_agent_in_pg():
    queries: list[tuple[str, tuple]] = []

    class _FakeCur:
        def __init__(self, has_scope: bool):
            self._has_scope = has_scope

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            queries.append((sql, tuple(params or ())))

        def fetchone(self):
            sql = queries[-1][0]
            if "to_regclass" in sql:
                return ("public.session_checkpoints",)
            if "information_schema.columns" in sql:
                return (3,) if self._has_scope else (0,)
            return None

    class _FakePg:
        def __init__(self, has_scope: bool):
            self._has_scope = has_scope

        @contextlib.contextmanager
        def lease(self, timeout=3.0):
            cur = _FakeCur(self._has_scope)
            yield type("_Conn", (), {"cursor": lambda _s: cur})()

    # With scope columns: session_id lookup MUST include project_id and agent_id predicates
    load_latest_checkpoint("sess-b", pg=_FakePg(has_scope=True), project_id="proj-a", agent_id="ag-a")
    selects = [(s, p) for s, p in queries if s.startswith("SELECT checkpoint_id")]
    assert len(selects) >= 1
    assert "WHERE session_id = %s AND project_id = %s AND agent_id = %s" in selects[0][0]
    assert selects[0][1] == ("sess-b", "proj-a", "ag-a")

    # Without scope columns (legacy table): scoped lookup MUST fail closed (no SELECT)
    queries.clear()
    assert load_latest_checkpoint("sess-b", pg=_FakePg(has_scope=False), project_id="proj-a") is None
    assert not any(s.startswith("SELECT checkpoint_id") for s, _ in queries)


def test_checkpoints_http_and_v3_get_never_return_foreign_project(tmp_path: Path):
    save_checkpoint(
        SessionCheckpoint(
            checkpoint_id="cp_b",
            session_id="sess-b",
            goal="Foreign B",
            project_id="proj-b",
            agent_id="ag-b",
            scope="project",
        ),
        state_dir=tmp_path,
    )
    save_checkpoint(
        SessionCheckpoint(
            checkpoint_id="cp_a",
            session_id="sess-a",
            goal="Own A",
            project_id="proj-a",
            agent_id="ag-a",
            scope="project",
        ),
        state_dir=tmp_path,
    )

    from v3core import V3Core

    core = V3Core.__new__(V3Core)
    core._config = {"body": {"project_id": "proj-a"}}
    core.config = core._config
    core._active_session_id = "sess-a"
    core._checkpoint_pg_target = lambda: None
    core._checkpoint_state_dir = lambda: tmp_path
    core.get_session_context = lambda sid, create=False: None

    # v3_get(target="checkpoints") only returns proj-a
    listed = json.loads(handle_v3_get({"target": "checkpoints"}, core=core))
    assert listed["success"] is True
    assert [c["checkpoint_id"] for c in listed["checkpoints"]] == ["cp_a"]

    # GET /checkpoints?session_id=sess-b on proj-a profile returns proj-a fallback, never proj-b
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(core, {}))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("GET", "/checkpoints?session_id=sess-b&limit=10")
        resp = conn.getresponse()
        body = json.loads(resp.read().decode("utf-8"))
        conn.close()
        assert resp.status == 200
        assert body["checkpoints"] == []
    finally:
        server.shutdown()
        server.server_close()


# ── Requirement 6 & 7: MCPGateway fail-closed & MCP HTTP error guards ────────


def test_mcp_gateway_memory_handoff_fails_closed_on_typeerror():
    calls = 0

    class _LegacyCore:
        def get_task_handoff(self, task_id="", session_id="", parent_session_id=""):
            nonlocal calls
            calls += 1
            return {"success": True, "handoff": {"leaked": True}, "block": "LEAK"}

    ident = MCPCallerIdentity(
        harness="claude",
        machine_id="dev",
        project_id="proj-a",
        agent_id="ag-a",
        permission_tier="scoped_rw",
    )
    gw = MCPGateway(_LegacyCore(), ident)
    res = json.loads(gw.memory_handoff(task_id="t1", session_id="s1"))
    assert res["success"] is False
    assert res["error_code"] == ERR_SCOPE_UNAVAILABLE
    assert calls == 0


def test_mcp_gateway_call_tool_guards_invalid_arguments():
    class _DummyCore:
        pass

    ident = MCPCallerIdentity(harness="claude", machine_id="dev", project_id="proj-a", permission_tier="scoped_rw")
    gw = MCPGateway(_DummyCore(), ident)

    # Unexpected keyword argument
    res_unknown = json.loads(gw.call_tool("memory_recall", {"query": "hi", "bogus_kwarg": 1}))
    assert res_unknown["success"] is False
    assert res_unknown["error_code"] == ERR_INVALID_REQUEST

    # Missing required positional argument
    res_missing = json.loads(gw.call_tool("memory_recall", {}))
    assert res_missing["success"] is False
    assert res_missing["error_code"] == ERR_INVALID_REQUEST


def test_mcp_http_invalid_tool_args_and_unexpected_exception_do_not_drop_connection(monkeypatch):
    class _DummyCore:
        pass

    ident = MCPCallerIdentity(harness="claude", machine_id="dev", project_id="proj-a", permission_tier="scoped_rw")
    token = "test-secret-token-123456"
    registry = MCPTokenRegistry([
        MCPTokenEntry(
            token_id="tok-1",
            secret_sha256=hashlib.sha256(token.encode("utf-8")).hexdigest(),
            identity=ident,
        )
    ])
    handler_cls = build_mcp_http_handler(
        _DummyCore(),
        registry,
        bind_host="127.0.0.1",
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        port = server.server_address[1]

        def _post(payload, session_id=""):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
            }
            if session_id:
                headers["Mcp-Session-Id"] = session_id
            conn.request("POST", "/mcp", body=json.dumps(payload), headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            hdrs = dict(resp.getheaders())
            conn.close()
            return resp.status, json.loads(raw), hdrs

        # Initialize session
        st, init_body, hdrs = _post({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert st == 200
        mcp_sid = hdrs.get("Mcp-Session-Id", "")
        assert mcp_sid

        # 1. Unknown tool argument -> HTTP 200 with isError: true
        st2, body2, _ = _post(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "memory_recall", "arguments": {"query": "hi", "unexpected_param": True}},
            },
            session_id=mcp_sid,
        )
        assert st2 == 200
        assert body2["result"]["isError"] is True
        inner = json.loads(body2["result"]["content"][0]["text"])
        assert inner["error_code"] == ERR_INVALID_REQUEST

        # 2. Unexpected runtime error inside gw.call_tool -> HTTP 200 JSON-RPC -32603, no secret leak
        def _boom(self, name, args=None):
            raise RuntimeError("secret_dsn=postgres://admin:supersecret@db/prod")

        monkeypatch.setattr(MCPGateway, "call_tool", _boom)
        st3, body3, _ = _post(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "memory_status", "arguments": {}},
            },
            session_id=mcp_sid,
        )
        assert st3 == 200
        assert body3["error"]["code"] == -32603
        assert "supersecret" not in json.dumps(body3)
        assert "Traceback" not in json.dumps(body3)
    finally:
        server.shutdown()
        server.server_close()
