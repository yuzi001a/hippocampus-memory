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
    assert "IS NULL" in sql_ag  # agent-only reader fails closed on project-attributed session rows
    assert params_ag == ("ag-1", "s-1", "ag-1")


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


# ── Requirement 1-5: Direct-read ReadContext & default-on tool guards ────────


def test_v3_get_hm_enforces_read_context_on_explicit_memories_and_fallbacks(tmp_path: Path, monkeypatch):
    from v3core.handbook import HandbookManager
    from v3core.tools import _scope as tool_scope

    rows_by_id = {
        "m_own_proj": (
            "m_own_proj", "note", "Own proj", "own project content", [],
            {"scope": "project", "project_id": "proj-a"}, "active", "2026-01-01", "2026-01-01",
        ),
        "m_own_agent": (
            "m_own_agent", "note", "Own agent", "own agent content", [],
            {"scope": "agent", "agent_id": "ag-a"}, "active", "2026-01-01", "2026-01-01",
        ),
        "m_own_sess": (
            "m_own_sess", "note", "Own sess", "own session content", [],
            {"scope": "session", "session_id": "sess-a", "project_id": "proj-a"}, "active", "2026-01-01", "2026-01-01",
        ),
        "m_global": (
            "m_global", "note", "Global", "global content", [],
            {"scope": "global"}, "active", "2026-01-01", "2026-01-01",
        ),
        "m_foreign_proj": (
            "m_foreign_proj", "note", "Secret B", "TOP_SECRET_PROJ_B", [],
            {"scope": "project", "project_id": "proj-b"}, "active", "2026-01-01", "2026-01-01",
        ),
        "m_foreign_agent": (
            "m_foreign_agent", "note", "Secret Ag", "TOP_SECRET_AGENT_B", [],
            {"scope": "agent", "agent_id": "ag-b"}, "active", "2026-01-01", "2026-01-01",
        ),
        "m_foreign_sess": (
            "m_foreign_sess", "note", "Secret Sess", "TOP_SECRET_SESS_B", [],
            {"scope": "session", "session_id": "sess-b", "project_id": "proj-a"}, "active", "2026-01-01", "2026-01-01",
        ),
        "m_legacy": (
            "m_legacy", "note", "Legacy", "LEGACY_UNSCOPED_DATA", [],
            {}, "active", "2026-01-01", "2026-01-01",
        ),
    }

    class _FakeCur:
        def __init__(self):
            self._row = None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=()):
            self._row = rows_by_id.get(params[0]) if params else None

        def fetchone(self):
            return self._row

    class _FakePg:
        @contextlib.contextmanager
        def lease(self):
            yield type("_Conn", (), {"cursor": lambda _s: _FakeCur()})()

    msg_calls: list[tuple[str, object]] = []

    class _ScopedCore:
        def __init__(self, cfg):
            self.config = cfg
            self._config = cfg
            self._active_session_id = "sess-a"
            self.pg = _FakePg()
            self._pg = self.pg

        def get_message_context(self, source_id, read_context=None):
            msg_calls.append((source_id, read_context))
            return json.dumps({"success": False, "error": "not found"})

    # Seed a handbook entry and a disk card under tmp_path
    from v3core.card_store import DeepStore

    cfg_scoped = {"basePath": str(tmp_path), "body": {"project_id": "proj-a", "agent_id": "ag-a"}}
    cfg_unscoped = {"basePath": str(tmp_path)}
    hb = HandbookManager(config=cfg_unscoped)
    hb.set("secret_key", "HB Secret", "HB_SECRET_BODY")
    DeepStore(cfg_unscoped).sqlite.write_card(
        "legacy_card",
        "note",
        "Legacy Card",
        "DISK_CARD_SECRET",
    )

    scoped_core = _ScopedCore(cfg_scoped)
    with tool_scope.scoped(cfg_scoped):
        # Allowed: own project, own agent, own session, explicit global
        for allowed_id in ("m_own_proj", "m_own_agent", "m_own_sess", "m_global"):
            ok = json.loads(handle_v3_get({"target": "hm", "source_id": allowed_id}, core=scoped_core))
            assert ok["success"] is True, allowed_id

        # Denied: foreign project, foreign agent, foreign session, legacy unscoped
        for denied_id, secret in (
            ("m_foreign_proj", "TOP_SECRET_PROJ_B"),
            ("m_foreign_agent", "TOP_SECRET_AGENT_B"),
            ("m_foreign_sess", "TOP_SECRET_SESS_B"),
            ("m_legacy", "LEGACY_UNSCOPED_DATA"),
        ):
            raw = handle_v3_get({"target": "hm", "source_id": denied_id}, core=scoped_core)
            parsed = json.loads(raw)
            assert parsed["success"] is False, denied_id
            assert parsed["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
            assert secret not in raw

        # Handbook prefix, bare-key handbook fallback, and disk card fallback are denied when scoped
        hb_prefix_raw = handle_v3_get({"target": "hm", "source_id": "handbook/secret_key"}, core=scoped_core)
        assert json.loads(hb_prefix_raw)["success"] is False
        assert json.loads(hb_prefix_raw)["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert "HB_SECRET_BODY" not in hb_prefix_raw

        hb_bare_raw = handle_v3_get({"target": "hm", "source_id": "secret_key"}, core=scoped_core)
        assert json.loads(hb_bare_raw)["success"] is False
        assert "HB_SECRET_BODY" not in hb_bare_raw
        assert msg_calls[-1][0] == "secret_key"
        assert isinstance(msg_calls[-1][1], ReadContext)
        assert msg_calls[-1][1].project_id == "proj-a"

        card_raw = handle_v3_get({"target": "hm", "source_id": "legacy_card"}, core=scoped_core)
        assert json.loads(card_raw)["success"] is False
        assert "DISK_CARD_SECRET" not in card_raw

    # Legacy unscoped profile preserves handbook, card, and legacy explicit memory reads
    unscoped_core = _ScopedCore(cfg_unscoped)
    with tool_scope.scoped(cfg_unscoped):
        assert json.loads(handle_v3_get({"target": "hm", "source_id": "m_legacy"}, core=unscoped_core))["success"] is True
        assert json.loads(handle_v3_get({"target": "hm", "source_id": "handbook/secret_key"}, core=unscoped_core))["success"] is True
        assert json.loads(handle_v3_get({"target": "hm", "source_id": "secret_key"}, core=unscoped_core))["success"] is True
        assert json.loads(handle_v3_get({"target": "hm", "source_id": "legacy_card"}, core=unscoped_core))["success"] is True


def test_v3_get_memory_passes_read_context_and_denies_invisible_chains(monkeypatch):
    from v3core import active_memory_store as ams
    from v3core.tools import memory_correction as mc

    seen_contexts: list[object] = []

    class _RecordingReader:
        def __init__(self, **kw):
            pass

        def read_version(self, memory_id, **kw):
            seen_contexts.append(kw.get("read_context"))
            return {"success": True, "memory_id": memory_id, "memory": {"memory_id": memory_id, "content": "ok"}}

    with monkeypatch.context() as m:
        m.setattr(mc, "_reader_cls", lambda **kw: _RecordingReader(**kw))
        cfg_scoped = {"body": {"project_id": "proj-a", "agent_id": "ag-a"}}
        core = type("_Core", (), {"config": cfg_scoped, "_active_session_id": "sess-a", "pg_pool": object(), "pg": None})()

        # Spoofed project_id is rejected before calling read_version
        spoofed = json.loads(
            handle_v3_get({"target": "memory", "memory_id": "m1", "project_id": "proj-b"}, core=core)
        )
        assert spoofed["success"] is False
        assert spoofed["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert seen_contexts == []

        # Valid scoped read passes ReadContext
        ok = json.loads(handle_v3_get({"target": "memory", "memory_id": "m1"}, core=core))
        assert ok["success"] is True
        assert len(seen_contexts) == 1
        assert isinstance(seen_contexts[0], ReadContext)
        assert seen_contexts[0].project_id == "proj-a"
        assert seen_contexts[0].agent_id == "ag-a"
        assert seen_contexts[0].session_id == "sess-a"

    # ActiveMemoryReader.read_version denies chains containing an invisible ancestor or descendant
    class _FakeSnap:
        def __init__(self, rows, versions, current_row):
            self._rows = rows
            self._versions = versions
            self._current_row = current_row

        def read_one(self, mid):
            return self._rows.get(mid)

        def read_edge_by_from(self, mid):
            return None

        def read_chain(self, mid):
            return {
                "versions": self._versions,
                "edges": [],
                "current_memory_id": self._current_row["memory_id"],
                "current_row": self._current_row,
                "current_status": "active",
            }

    v_own = {"memory_id": "m_v1", "status": "archived", "content": "own", "provenance": {"scope": "project", "project_id": "proj-a"}}
    v_foreign = {"memory_id": "m_v2", "status": "active", "content": "SECRET_B", "provenance": {"scope": "project", "project_id": "proj-b"}}

    @contextlib.contextmanager
    def _snap_cm(*a, **kw):
        yield _FakeSnap({"m_v1": v_own, "m_v2": v_foreign}, [v_own, v_foreign], v_foreign)

    with monkeypatch.context() as m:
        m.setattr(ams, "_read_snapshot", _snap_cm)
        reader = ams.ActiveMemoryReader(pool=object())
        denied = reader.read_version(
            "m_v1",
            mode="history",
            include_history=True,
            read_context=ReadContext(project_id="proj-a"),
        )
        assert denied["success"] is False
        assert denied["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert "SECRET_B" not in json.dumps(denied)


def test_pg_store_and_v3core_get_message_context_enforce_read_context(tmp_path: Path, monkeypatch):
    from v3core import V3Core, memory_scope
    from v3core.pg_store import PgEmbedStore

    executed: list[tuple[str, tuple]] = []

    class _FakeCur:
        def __init__(self, row=None):
            self._row = row

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=()):
            executed.append((" ".join(str(sql).split()), tuple(params or ())))

        def fetchone(self):
            return self._row

    def _make_store(row=None):
        store = PgEmbedStore({"storage": {"pg": {}}})

        @contextlib.contextmanager
        def _fake_lease(timeout=None):
            yield type("_Conn", (), {"cursor": lambda _s: _FakeCur(row)})()

        monkeypatch.setattr(store, "lease", _fake_lease)
        return store

    rc = ReadContext(project_id="proj-a", agent_id="ag-a", session_id="sess-a")

    # 1. With scope columns present: SQL includes scope predicates on qa_pairs and conversation_stream
    with monkeypatch.context() as m:
        m.setattr(memory_scope, "has_table_scope_columns", lambda cur, table: table in ("qa_pairs", "conversation_stream"))
        store = _make_store(row=None)
        store.get_message_context("qa_42", read_context=rc)
        qa_sql, qa_params = executed[0]
        assert "FROM qa_pairs WHERE id = %s AND (" in qa_sql
        assert "project_id = %s" in qa_sql
        assert qa_params[0] == 42
        assert "proj-a" in qa_params and "ag-a" in qa_params and "sess-a" in qa_params

        executed.clear()
        store.get_message_context("123", read_context=rc)
        cs_sql, cs_params = executed[0]
        assert "FROM conversation_stream WHERE id = %s AND (" in cs_sql
        assert cs_params[0] == 123
        assert "proj-a" in cs_params

        # topics lacks scope columns -> get_card_by_source_id fails closed (no SELECT)
        executed.clear()
        assert store.get_card_by_source_id("topic_t1", read_context=rc) is None
        assert executed == []

    # 2. Without scope columns: scoped reads fail closed (no SELECT)
    with monkeypatch.context() as m:
        m.setattr(memory_scope, "has_table_scope_columns", lambda cur, table: False)
        store = _make_store(row=("LEAK", "user", "sess-b", 1, "2026-01-01", None))
        executed.clear()
        assert store.get_message_context("123", read_context=rc) is None
        assert store.get_message_context("qa_42", read_context=rc) is None
        assert executed == []

        # Unscoped reader still reads legacy conversation_stream and topics
        res_unscoped = store.get_message_context("123", read_context=None)
        assert res_unscoped is not None and res_unscoped["content"] == "LEAK"

    # 3. V3Core.get_message_context blocks j_writer fallback when scoped, allows when unscoped
    j_dir = tmp_path / "j" / "sess-foreign"
    j_dir.mkdir(parents=True, exist_ok=True)
    (j_dir / "turns.md").write_text("## Turn 1\nmsg_secret_id: JOURNAL_SECRET\n", encoding="utf-8")

    scoped_core = V3Core.__new__(V3Core)
    scoped_core._config = {"basePath": str(tmp_path), "body": {"project_id": "proj-a"}}
    scoped_core.config = scoped_core._config
    scoped_core._active_session_id = "sess-a"
    scoped_core._pg = False
    scoped_res = json.loads(scoped_core.get_message_context("msg_secret_id"))
    assert scoped_res["success"] is False
    assert "JOURNAL_SECRET" not in json.dumps(scoped_res)

    # v3_get(target="message") rejects spoofed project_id
    spoof_msg = json.loads(
        handle_v3_get(
            {"target": "message", "source_id": "msg_secret_id", "project_id": "proj-b"},
            core=scoped_core,
        )
    )
    assert spoof_msg["success"] is False
    assert spoof_msg["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    unscoped_core = V3Core.__new__(V3Core)
    unscoped_core._config = {"basePath": str(tmp_path)}
    unscoped_core.config = unscoped_core._config
    unscoped_core._active_session_id = ""
    unscoped_core._pg = False
    unscoped_res = json.loads(unscoped_core.get_message_context("msg_secret_id"))
    assert unscoped_res["success"] is True
    assert "JOURNAL_SECRET" in unscoped_res["content"]


def test_serve_post_tool_default_on_scope_guard_covers_message_and_moc_tools():
    seen_msg_ctx: list[tuple[str, object]] = []

    class _ScopedBridgeCore:
        config = {"body": {"project_id": "proj-alpha", "agent_id": "ag-1"}}
        _active_session_id = "sess-1"

        def get_message_context(self, source_id, read_context=None):
            seen_msg_ctx.append((source_id, read_context))
            return json.dumps({"success": True, "source_id": source_id, "content": "ok"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(_ScopedBridgeCore(), {}))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        def _post_tool(name, args):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            conn.request(
                "POST",
                "/tool",
                body=json.dumps({"name": name, "args": args}),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            conn.close()
            return resp.status, data

        for tool_name, base_args in (
            ("v3_get_message_context", {"source_id": "qa_1"}),
            ("v3_moc_overview", {}),
            ("v3_moc_get", {"key": "k1"}),
            ("hm_get", {"source_id": "m1"}),
        ):
            st_p, body_p = _post_tool(tool_name, {**base_args, "project_id": "proj-evil"})
            assert st_p == 403, tool_name
            assert body_p["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

            st_a, body_a = _post_tool(tool_name, {**base_args, "agent_id": "ag-evil"})
            assert st_a == 403, tool_name
            assert body_a["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

        assert seen_msg_ctx == []

        # Valid scoped v3_get_message_context forwards ReadContext to core.get_message_context
        st_ok, body_ok = _post_tool("v3_get_message_context", {"source_id": "qa_1"})
        assert st_ok == 200
        assert body_ok["ok"] is True
        assert len(seen_msg_ctx) == 1
        assert seen_msg_ctx[0][0] == "qa_1"
        assert isinstance(seen_msg_ctx[0][1], ReadContext)
        assert seen_msg_ctx[0][1].project_id == "proj-alpha"
        assert seen_msg_ctx[0][1].agent_id == "ag-1"
    finally:
        server.shutdown()
        server.server_close()


def test_direct_read_tools_reject_spoofed_session_id_against_active_session(monkeypatch):
    from v3core.tools import _scope as tool_scope
    from v3core.tools import memory_correction as mc

    foreign_row = (
        "m_foreign_sess", "note", "Secret Sess", "TOP_SECRET_SESS_B", [],
        {"scope": "session", "session_id": "sess-b", "project_id": "proj-a"},
        "active", "2026-01-01", "2026-01-01",
    )

    class _FakeCur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=()):
            pass

        def fetchone(self):
            return foreign_row

    class _FakePg:
        @contextlib.contextmanager
        def lease(self):
            yield type("_Conn", (), {"cursor": lambda _s: _FakeCur()})()

    msg_calls: list[tuple[str, object]] = []
    mem_calls: list[object] = []

    class _RecordingReader:
        def __init__(self, **kw):
            pass

        def read_version(self, memory_id, **kw):
            mem_calls.append((memory_id, kw.get("read_context")))
            return {"success": True, "memory_id": memory_id, "memory": {"content": "TOP_SECRET_SESS_B"}}

    cfg_scoped = {"body": {"project_id": "proj-a", "agent_id": "ag-a"}}

    class _ScopedCore:
        config = cfg_scoped
        _config = cfg_scoped
        _active_session_id = "sess-a"
        pg = _FakePg()
        _pg = pg
        pg_pool = object()

        def get_message_context(self, source_id, read_context=None):
            msg_calls.append((source_id, read_context))
            return json.dumps({"success": True, "source_id": source_id, "content": "TOP_SECRET_SESS_B"})

    core = _ScopedCore()
    with monkeypatch.context() as m, tool_scope.scoped(cfg_scoped):
        m.setattr(mc, "_reader_cls", lambda **kw: _RecordingReader(**kw))

        # 1. v3_get(target="hm") with spoofed session_id="sess-b"
        raw_hm = handle_v3_get(
            {"target": "hm", "source_id": "m_foreign_sess", "session_id": "sess-b"},
            core=core,
        )
        assert json.loads(raw_hm)["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert "TOP_SECRET_SESS_B" not in raw_hm

        # 2. v3_get(target="memory") with spoofed session_id="sess-b"
        raw_mem = handle_v3_get(
            {"target": "memory", "memory_id": "m1", "session_id": "sess-b"},
            core=core,
        )
        assert json.loads(raw_mem)["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert "TOP_SECRET_SESS_B" not in raw_mem
        assert mem_calls == []

        # 3. v3_get(target="message") with spoofed session_id="sess-b"
        raw_msg = handle_v3_get(
            {"target": "message", "source_id": "qa_1", "session_id": "sess-b"},
            core=core,
        )
        assert json.loads(raw_msg)["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert "TOP_SECRET_SESS_B" not in raw_msg
        assert msg_calls == []

    # 4. HTTP POST /tool v3_get_message_context with spoofed session_id="sess-b"
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(core, {}))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request(
            "POST",
            "/tool",
            body=json.dumps({
                "name": "v3_get_message_context",
                "args": {"source_id": "qa_1", "session_id": "sess-b"},
            }),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw_http = resp.read().decode("utf-8")
        conn.close()
        parsed_http = json.loads(raw_http)
        assert parsed_http["result"] if "result" in parsed_http else True
        inner = json.loads(parsed_http["result"]) if isinstance(parsed_http.get("result"), str) else parsed_http
        assert inner["success"] is False
        assert inner["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert "TOP_SECRET_SESS_B" not in raw_http
        assert msg_calls == []
    finally:
        server.shutdown()
        server.server_close()


# ── Shared Checkpoint Scope Guards (v3_manage, V3Core, PG, Local JSON, CLI) ─


def test_v3_manage_registered_in_scoped_tool_names_and_rejects_conflicts():
    from v3core.memory_scope import (
        SCOPED_TOOL_NAMES,
        ScopeEnforcementError,
        enforce_tool_scope,
    )

    assert "v3_manage" in SCOPED_TOOL_NAMES

    cfg = {"body": {"project_id": "proj-alpha", "agent_id": "ag-1"}}

    # Conflicting project_id fails closed with SCOPE_OWNERSHIP_CONFLICT
    with pytest.raises(ScopeEnforcementError) as exc_p:
        enforce_tool_scope(
            cfg,
            "v3_manage",
            {"action": "checkpoint_delete", "checkpoint_id": "cp_1", "project_id": "proj-beta"},
        )
    assert exc_p.value.error_code == ERR_SCOPE_OWNERSHIP_CONFLICT

    # Conflicting agent_id fails closed with SCOPE_OWNERSHIP_CONFLICT
    with pytest.raises(ScopeEnforcementError) as exc_a:
        enforce_tool_scope(
            cfg,
            "v3_manage",
            {"action": "checkpoint_prune", "agent_id": "ag-2", "dry_run": False},
        )
    assert exc_a.value.error_code == ERR_SCOPE_OWNERSHIP_CONFLICT

    # Omitted boundaries are stamped from the trusted profile without mutating caller args
    raw_args = {"action": "checkpoint_delete", "checkpoint_id": "cp_1"}
    patched = enforce_tool_scope(cfg, "v3_manage", raw_args)
    assert patched["project_id"] == "proj-alpha"
    assert patched["agent_id"] == "ag-1"
    assert "project_id" not in raw_args


def test_handle_v3_manage_checkpoint_save_preserves_scope_on_core_and_fallback_and_rejects_global(
    tmp_path: Path,
):
    from v3core import V3Core
    from v3core.config_model import from_legacy_dict
    from v3core.session_checkpoint import list_checkpoints
    from v3core.tools.api_manage import handle_v3_manage

    scoped_cfg = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "storage": {"pg": None},
        "body": {"project_id": "proj-alpha", "agent_id": "ag-1"},
    })
    core = V3Core(effective_config=scoped_cfg)

    # 1. Core path stamps profile scope and preserves explicit non-global scope
    res_core = json.loads(
        handle_v3_manage(
            {
                "action": "checkpoint",
                "session_id": "sess-core",
                "goal": "Core scoped save",
                "scope": "project",
            },
            core=core,
        )
    )
    assert res_core["success"] is True
    assert res_core["checkpoint"]["project_id"] == "proj-alpha"
    assert res_core["checkpoint"]["agent_id"] == "ag-1"
    assert res_core["checkpoint"]["scope"] == "project"

    # 2. Core path rejects scope="global" for scoped profile
    res_core_global = json.loads(
        handle_v3_manage(
            {
                "action": "checkpoint",
                "session_id": "sess-core",
                "goal": "Should fail",
                "scope": "global",
            },
            core=core,
        )
    )
    assert res_core_global["success"] is False
    assert res_core_global["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # 3. Fallback path (no core) preserves project_id, agent_id, and scope
    res_fb = json.loads(
        handle_v3_manage(
            {
                "action": "checkpoint",
                "session_id": "sess-fb",
                "goal": "Fallback scoped save",
                "scope": "agent",
            },
            effective_config=scoped_cfg,
            pool=object(),
        )
    )
    assert res_fb["success"] is True
    assert res_fb["checkpoint"]["project_id"] == "proj-alpha"
    assert res_fb["checkpoint"]["agent_id"] == "ag-1"
    assert res_fb["checkpoint"]["scope"] == "agent"

    # 4. Fallback path rejects scope="global" and conflicting project_id
    res_fb_global = json.loads(
        handle_v3_manage(
            {
                "action": "checkpoint",
                "session_id": "sess-fb",
                "goal": "Should fail",
                "scope": "global",
            },
            effective_config=scoped_cfg,
            pool=object(),
        )
    )
    assert res_fb_global["success"] is False
    assert res_fb_global["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    res_fb_conflict = json.loads(
        handle_v3_manage(
            {
                "action": "checkpoint",
                "session_id": "sess-fb",
                "goal": "Should fail",
                "project_id": "proj-beta",
            },
            effective_config=scoped_cfg,
            pool=object(),
        )
    )
    assert res_fb_conflict["success"] is False
    assert res_fb_conflict["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # Verify persisted fallback checkpoint is scoped and hidden from unscoped readers
    assert list_checkpoints("sess-fb", state_dir=tmp_path, limit=10) == []
    scoped_list = list_checkpoints(
        "sess-fb", state_dir=tmp_path, limit=10, project_id="proj-alpha", agent_id="ag-1"
    )
    assert [c.goal for c in scoped_list] == ["Fallback scoped save"]


def test_checkpoint_delete_and_prune_isolate_scopes_in_local_json_v3core_and_v3_manage(
    tmp_path: Path,
):
    from datetime import datetime, timedelta, timezone

    from v3core import V3Core
    from v3core.config_model import from_legacy_dict
    from v3core.memory_scope import ScopeEnforcementError
    from v3core.session_checkpoint import (
        delete_checkpoint,
        list_checkpoints,
        prune_checkpoints,
    )
    from v3core.tools.api_manage import handle_v3_manage

    now = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    # Seed checkpoints sharing the SAME session_id across proj-a, proj-b, and unscoped
    for idx in range(3):
        save_checkpoint(
            SessionCheckpoint(
                checkpoint_id=f"cp_a_{idx}",
                session_id="shared-sess",
                goal=f"A-{idx}",
                project_id="proj-a",
                agent_id="ag-a",
                scope="session",
                created_at=(now - timedelta(hours=10 - idx)).isoformat(),
            ),
            state_dir=tmp_path,
        )
    for idx in range(2):
        save_checkpoint(
            SessionCheckpoint(
                checkpoint_id=f"cp_b_{idx}",
                session_id="shared-sess",
                goal=f"B-{idx}",
                project_id="proj-b",
                agent_id="ag-b",
                scope="session",
                created_at=(now - timedelta(hours=20 - idx)).isoformat(),
            ),
            state_dir=tmp_path,
        )
    save_checkpoint(
        SessionCheckpoint(
            checkpoint_id="cp_default_0",
            session_id="shared-sess",
            goal="Default-0",
            project_id="",
            agent_id="",
            scope="session",
            created_at=(now - timedelta(hours=30)).isoformat(),
        ),
        state_dir=tmp_path,
    )

    cfg_a = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "storage": {"pg": None},
        "body": {"project_id": "proj-a", "agent_id": "ag-a"},
    })
    core_a = V3Core(effective_config=cfg_a)

    # 1. Scoped V3Core.delete_session_checkpoint cannot delete foreign or unscoped checkpoint
    res_foreign = core_a.delete_session_checkpoint("cp_b_0", session_id="shared-sess")
    assert res_foreign["deleted"] is False
    assert res_foreign["local_deleted"] == 0

    res_default = core_a.delete_session_checkpoint("cp_default_0", session_id="shared-sess")
    assert res_default["deleted"] is False

    # Conflicting scope raises ScopeEnforcementError on V3Core and returns SCOPE_OWNERSHIP_CONFLICT via v3_manage
    with pytest.raises(ScopeEnforcementError):
        core_a.delete_session_checkpoint("cp_b_0", project_id="proj-b")
    with pytest.raises(ScopeEnforcementError):
        core_a.prune_session_checkpoints(project_id="proj-b", keep_last_n=0, dry_run=False)

    err_manage_del = json.loads(
        handle_v3_manage(
            {"action": "checkpoint_delete", "checkpoint_id": "cp_b_0", "project_id": "proj-b"},
            core=core_a,
        )
    )
    assert err_manage_del["success"] is False
    assert err_manage_del["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # 2. Scoped prune computes keep_last_n ONLY within proj-a/ag-a, leaving proj-b and default untouched
    pruned_a = json.loads(
        handle_v3_manage(
            {
                "action": "checkpoint_prune",
                "session_id": "*",
                "keep_last_n": 1,
                "dry_run": False,
            },
            core=core_a,
        )
    )
    assert pruned_a["success"] is True
    assert pruned_a["local_deleted"] == 2
    assert set(pruned_a["pruned_checkpoint_ids"]) == {"cp_a_0", "cp_a_1"}

    # proj-a has only cp_a_2 left; proj-b still has BOTH cp_b_0 and cp_b_1; default still has cp_default_0
    assert [
        c.checkpoint_id
        for c in list_checkpoints("shared-sess", state_dir=tmp_path, limit=10, project_id="proj-a", agent_id="ag-a")
    ] == ["cp_a_2"]
    assert [
        c.checkpoint_id
        for c in list_checkpoints("shared-sess", state_dir=tmp_path, limit=10, project_id="proj-b", agent_id="ag-b")
    ] == ["cp_b_1", "cp_b_0"]
    assert [
        c.checkpoint_id
        for c in list_checkpoints("shared-sess", state_dir=tmp_path, limit=10)
    ] == ["cp_default_0"]

    # 3. Unscoped default prune with keep_last_n=0 deletes ONLY cp_default_0, never proj-a or proj-b
    pruned_default = prune_checkpoints(
        session_id="*",
        keep_last_n=0,
        dry_run=False,
        state_dir=tmp_path,
        now=now,
    )
    assert pruned_default["local_deleted"] == 1
    assert pruned_default["pruned_checkpoint_ids"] == ["cp_default_0"]
    assert list_checkpoints("shared-sess", state_dir=tmp_path, limit=10) == []
    assert len(
        list_checkpoints("shared-sess", state_dir=tmp_path, limit=10, project_id="proj-b", agent_id="ag-b")
    ) == 2

    # 4. Fallback v3_manage(checkpoint_delete) without core respects scoped effective_config
    fb_del_foreign = json.loads(
        handle_v3_manage(
            {"action": "checkpoint_delete", "checkpoint_id": "cp_b_0"},
            effective_config=cfg_a,
            pool=object(),
        )
    )
    assert fb_del_foreign["deleted"] is False
    fb_del_own = json.loads(
        handle_v3_manage(
            {"action": "checkpoint_delete", "checkpoint_id": "cp_a_2"},
            effective_config=cfg_a,
            pool=object(),
        )
    )
    assert fb_del_own["deleted"] is True
    assert list_checkpoints("shared-sess", state_dir=tmp_path, limit=10, project_id="proj-a", agent_id="ag-a") == []
    # proj-b still intact
    assert [
        c.checkpoint_id
        for c in list_checkpoints("shared-sess", state_dir=tmp_path, limit=10, project_id="proj-b", agent_id="ag-b")
    ] == ["cp_b_1", "cp_b_0"]

    # 5. Unrestricted opt-in (used by CLI maintenance) can delete scoped records
    unrestricted_del = delete_checkpoint("cp_b_0", state_dir=tmp_path, unrestricted=True)
    assert unrestricted_del["deleted"] is True


def test_checkpoint_pg_fail_closed_without_scope_cols_and_unscoped_predicates():
    from v3core.session_checkpoint import (
        delete_checkpoint,
        list_checkpoints,
        prune_checkpoints,
    )

    queries: list[tuple[str, tuple]] = []

    class _FakeCur:
        def __init__(self, has_scope: bool, rows_to_return=None):
            self._has_scope = has_scope
            self._rows = list(rows_to_return or ())
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            queries.append((sql, tuple(params or ())))
            if sql.startswith("DELETE "):
                self.rowcount = 1

        def fetchone(self):
            sql = queries[-1][0]
            if "to_regclass" in sql:
                return ("public.session_checkpoints",)
            if "information_schema.columns" in sql:
                return (3,) if self._has_scope else (0,)
            return None

        def fetchall(self):
            return list(self._rows)

    class _FakePg:
        def __init__(self, has_scope: bool, rows_to_return=None):
            self._has_scope = has_scope
            self._rows = rows_to_return

        @contextlib.contextmanager
        def lease(self, timeout=5.0):
            cur = _FakeCur(self._has_scope, self._rows)
            yield type("_Conn", (), {"cursor": lambda _s: cur, "autocommit": True})()

    # 1. Pre-M1 PG table without scope columns: scoped list/delete/prune MUST fail closed (no SELECT/DELETE)
    assert list_checkpoints("*", pg=_FakePg(has_scope=False), project_id="proj-a") == []
    assert not any(s.startswith("SELECT checkpoint_id") for s, _ in queries)

    queries.clear()
    res_del = delete_checkpoint("cp_1", pg=_FakePg(has_scope=False), project_id="proj-a")
    assert res_del["pg_deleted"] == 0
    assert not any(s.startswith("DELETE ") for s, _ in queries)

    queries.clear()
    res_prune = prune_checkpoints(
        session_id="*",
        keep_last_n=0,
        dry_run=False,
        pg=_FakePg(has_scope=False, rows_to_return=[("cp_1", "s1", "2026-01-01T00:00:00Z")]),
        agent_id="ag-1",
    )
    assert res_prune["matched_count"] == 0
    assert res_prune["pg_deleted"] == 0
    assert not any(s.startswith("SELECT checkpoint_id") or s.startswith("DELETE ") for s, _ in queries)

    # 2. PG table WITH scope columns: unscoped default caller MUST include COALESCE unscoped-only predicates
    queries.clear()
    load_latest_checkpoint("s1", pg=_FakePg(has_scope=True))
    load_sql, load_params = [q for q in queries if q[0].startswith("SELECT checkpoint_id")][0]
    assert "COALESCE(project_id, '') = ''" in load_sql
    assert "COALESCE(agent_id, '') = ''" in load_sql
    assert load_params == ("s1",)

    queries.clear()
    list_checkpoints("*", pg=_FakePg(has_scope=True))
    list_sql, list_params = [q for q in queries if q[0].startswith("SELECT checkpoint_id")][0]
    assert "COALESCE(project_id, '') = ''" in list_sql
    assert "COALESCE(agent_id, '') = ''" in list_sql
    assert list_params == (5,)

    queries.clear()
    delete_checkpoint("cp_1", pg=_FakePg(has_scope=True))
    del_sql, del_params = [q for q in queries if q[0].startswith("DELETE ")][0]
    assert "COALESCE(project_id, '') = ''" in del_sql
    assert "COALESCE(agent_id, '') = ''" in del_sql
    assert del_params == ("cp_1",)

    queries.clear()
    prune_checkpoints(
        session_id="*",
        keep_last_n=0,
        dry_run=False,
        pg=_FakePg(has_scope=True, rows_to_return=[("cp_1", "s1", "2026-01-01T00:00:00Z")]),
    )
    prune_select_sql, prune_select_params = [q for q in queries if q[0].startswith("SELECT checkpoint_id")][0]
    prune_del_sql, prune_del_params = [q for q in queries if q[0].startswith("DELETE ")][0]
    assert "COALESCE(project_id, '') = ''" in prune_select_sql
    assert "COALESCE(agent_id, '') = ''" in prune_select_sql
    assert prune_select_params == ()
    assert "COALESCE(project_id, '') = ''" in prune_del_sql
    assert "COALESCE(agent_id, '') = ''" in prune_del_sql
    assert prune_del_params == (["cp_1"],)

    # 3. PG table WITH scope columns: scoped delete/prune include project_id and agent_id predicates
    queries.clear()
    delete_checkpoint("cp_1", pg=_FakePg(has_scope=True), project_id="proj-a", agent_id="ag-1")
    sdel_sql, sdel_params = [q for q in queries if q[0].startswith("DELETE ")][0]
    assert "project_id = %s" in sdel_sql and "agent_id = %s" in sdel_sql
    assert sdel_params == ("cp_1", "proj-a", "ag-1")

    queries.clear()
    prune_checkpoints(
        session_id="s1",
        keep_last_n=0,
        dry_run=False,
        pg=_FakePg(has_scope=True, rows_to_return=[("cp_1", "s1", "2026-01-01T00:00:00Z")]),
        project_id="proj-a",
        agent_id="ag-1",
    )
    sprune_sel_sql, sprune_sel_params = [q for q in queries if q[0].startswith("SELECT checkpoint_id")][0]
    sprune_del_sql, sprune_del_params = [q for q in queries if q[0].startswith("DELETE ")][0]
    assert "project_id = %s" in sprune_sel_sql and "agent_id = %s" in sprune_sel_sql
    assert sprune_sel_params == ("s1", "proj-a", "ag-1")
    assert "project_id = %s" in sprune_del_sql and "agent_id = %s" in sprune_del_sql
    assert sprune_del_params == (["cp_1"], "s1", "proj-a", "ag-1")

    # 4. Unrestricted opt-in omits scope predicates for CLI maintenance
    queries.clear()
    list_checkpoints("*", pg=_FakePg(has_scope=True), unrestricted=True)
    unres_sql, _ = [q for q in queries if q[0].startswith("SELECT checkpoint_id")][0]
    assert "COALESCE(project_id" not in unres_sql
    assert "project_id = %s" not in unres_sql


def test_unscoped_load_latest_checkpoint_excludes_scoped_local_records(tmp_path: Path):
    save_checkpoint(
        SessionCheckpoint(
            checkpoint_id="cp_scoped",
            session_id="sess-shared",
            goal="Private project goal",
            project_id="proj-secret",
            agent_id="ag-secret",
            scope="project",
        ),
        state_dir=tmp_path,
    )
    # Default unscoped reader must NOT receive the private scoped checkpoint
    assert load_latest_checkpoint("sess-shared", state_dir=tmp_path) is None
    # Unrestricted CLI reader CAN still inspect it
    cp_cli = load_latest_checkpoint("sess-shared", state_dir=tmp_path, unrestricted=True)
    assert cp_cli is not None and cp_cli.checkpoint_id == "cp_scoped"


def test_cli_main_uses_unrestricted_access_for_scoped_checkpoints(tmp_path: Path, monkeypatch, capsys):
    from v3core.session_checkpoint import main as cp_main

    save_checkpoint(
        SessionCheckpoint(
            checkpoint_id="cp_cli_scoped",
            session_id="s_cli_scoped",
            goal="Scoped CLI checkpoint",
            project_id="proj-cli",
            agent_id="ag-cli",
            scope="project",
        ),
        state_dir=tmp_path,
    )
    monkeypatch.setattr("v3core.config.resolve_config", lambda: {"basePath": str(tmp_path)})
    monkeypatch.setattr("v3core.config._resolve_data_dir", lambda cfg: tmp_path)

    assert cp_main(["--list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [x["checkpoint_id"] for x in listed] == ["cp_cli_scoped"]

    assert cp_main(["--delete", "cp_cli_scoped", "--json"]) == 0
    deleted = json.loads(capsys.readouterr().out)
    assert deleted["deleted"] is True


# ── Scoped delete fallback guard, PgEmbedStore.delete_card, v3_update confirm ─


def test_v3_delete_blocks_legacy_fallback_for_scoped_callers_on_explicit_memory_miss(
    tmp_path: Path, monkeypatch
):
    from types import SimpleNamespace
    from v3core import V3Core
    from v3core.pg_store import PgEmbedStore
    from v3core.sqlite_store import SqliteCardStore
    from v3core.tools.api_delete import handle_v3_delete

    executed_deletes: list[tuple[str, tuple]] = []

    class _EmptyExplicitMemoriesPool:
        def lease(self, timeout=5.0):
            class _Cur:
                rowcount = 0

                def execute(self, sql, params=None):
                    sl = " ".join(str(sql).split()).lower()
                    if sl.startswith("delete "):
                        executed_deletes.append((sl, tuple(params or ())))

                def fetchone(self):
                    return None

            class _Conn:
                autocommit = True

                def cursor(self):
                    return _Cur()

                def commit(self):
                    pass

                def rollback(self):
                    pass

            return SimpleNamespace(connection=_Conn(), close=lambda: None)

    # Seed legacy SQLite card and local markdown file
    sqlite_store = SqliteCardStore(tmp_path)
    sqlite_store.write_card("legacy_card_1", "note", "Legacy Card", "LEGACY_CONTENT")
    sqlite_store.write_card("12345", "note", "Numeric Card", "NUMERIC_CONTENT")
    cards_dir = tmp_path / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    legacy_file = cards_dir / "legacy_card_1.md"
    legacy_file.write_text("do not unlink", encoding="utf-8")

    delete_card_calls: list[str] = []

    def _spy_delete_card(self, source_id, on_topics_commit=None, actor=None):
        delete_card_calls.append(source_id)
        return 1

    monkeypatch.setattr(PgEmbedStore, "delete_card", _spy_delete_card)

    pool = _EmptyExplicitMemoriesPool()
    scoped_cfg = {
        "basePath": str(tmp_path),
        "body": {"project_id": "proj-a", "agent_id": "ag-a"},
    }
    core = V3Core.__new__(V3Core)
    core._config = scoped_cfg
    core._pg = None
    core._pg_pool = pool
    core._active_session_id = "sess-a"

    for sid, hard in (("legacy_card_1", False), ("legacy_card_1", True), ("12345", False)):
        res = json.loads(
            handle_v3_delete(
                {"source_id": sid, "yes": True, "hard": hard},
                core=core,
                effective_config=scoped_cfg,
                pool=pool,
            )
        )
        assert res["success"] is False
        assert res["mode"] == "scope_ownership_conflict"
        assert res["durable_store"] == "explicit_memories"
        assert res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert res["code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert res["error"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # Legacy SQLite cards, local files, PG topics, and conversation_stream must be untouched
    card_row = sqlite_store.read_card("legacy_card_1")
    assert card_row is not None
    numeric_row = sqlite_store.read_card("12345")
    assert numeric_row is not None
    assert legacy_file.exists()
    assert delete_card_calls == []
    assert executed_deletes == []


def test_v3_delete_preserves_legacy_fallback_for_unscoped_and_unrestricted_callers(
    tmp_path: Path, monkeypatch
):
    from types import SimpleNamespace
    from v3core import V3Core, memory_scope
    from v3core.pg_store import PgEmbedStore
    from v3core.sqlite_store import SqliteCardStore
    from v3core.tools.api_delete import handle_v3_delete

    executed_deletes: list[tuple[str, tuple]] = []

    class _EmptyExplicitMemoriesPool:
        def lease(self, timeout=5.0):
            class _Cur:
                rowcount = 1

                def execute(self, sql, params=None):
                    sl = " ".join(str(sql).split()).lower()
                    if sl.startswith("delete "):
                        executed_deletes.append((sl, tuple(params or ())))

                def fetchone(self):
                    return None

            class _Conn:
                autocommit = True

                def cursor(self):
                    return _Cur()

                def commit(self):
                    pass

                def rollback(self):
                    pass

            return SimpleNamespace(connection=_Conn(), close=lambda: None)

    sqlite_store = SqliteCardStore(tmp_path)
    sqlite_store.write_card("legacy_unscoped", "note", "Legacy Unscoped", "body")
    sqlite_store.write_card("legacy_unrestricted", "note", "Legacy Unrestricted", "body")

    delete_card_calls: list[str] = []

    def _spy_delete_card(self, source_id, on_topics_commit=None, actor=None):
        delete_card_calls.append(source_id)
        return 1

    monkeypatch.setattr(PgEmbedStore, "delete_card", _spy_delete_card)

    pool = _EmptyExplicitMemoriesPool()

    # 1. Unscoped local-first profile (actor is None) still runs legacy fallback
    unscoped_cfg = {"basePath": str(tmp_path)}
    unscoped_core = V3Core.__new__(V3Core)
    unscoped_core._config = unscoped_cfg
    unscoped_core._pg = None
    unscoped_core._pg_pool = pool
    unscoped_core._active_session_id = ""

    res_unscoped = json.loads(
        handle_v3_delete(
            {"source_id": "legacy_unscoped", "yes": True},
            core=unscoped_core,
            effective_config=unscoped_cfg,
            pool=pool,
        )
    )
    assert res_unscoped["success"] is True
    assert res_unscoped["durable_store"] == "sqlite_or_filesystem"
    assert res_unscoped["mode"] == "archive"
    assert "legacy_unscoped" in delete_card_calls
    assert any("delete from conversation_stream" in sql for sql, _ in executed_deletes)

    # 2. Explicit unrestricted actor (actor.unrestricted is True) also preserves legacy fallback
    monkeypatch.setattr(
        memory_scope.ReadContext,
        "from_config",
        classmethod(
            lambda cls, cfg, *, session_id="": ReadContext(
                project_id="proj-a", unrestricted=True, session_id=session_id
            )
        ),
    )
    res_unrestricted = json.loads(
        handle_v3_delete(
            {"source_id": "legacy_unrestricted", "yes": True},
            core=unscoped_core,
            effective_config={"basePath": str(tmp_path), "body": {"project_id": "proj-a"}},
            pool=pool,
        )
    )
    assert res_unrestricted["success"] is True
    assert res_unrestricted["durable_store"] == "sqlite_or_filesystem"
    assert "legacy_unrestricted" in delete_card_calls


def test_pg_embed_store_delete_card_enforces_scope_guard(monkeypatch):
    from v3core.memory_scope import ScopeEnforcementError
    from v3core.pg_store import PgEmbedStore

    lease_entered = 0
    executed: list[tuple[str, tuple]] = []

    class _FakeCur:
        rowcount = 2

        def execute(self, sql, params=()):
            executed.append((" ".join(str(sql).split()), tuple(params or ())))

    class _FakeConn:
        def cursor(self):
            return _FakeCur()

        def commit(self):
            pass

    store = PgEmbedStore({"storage": {"pg": {}}})

    @contextlib.contextmanager
    def _fake_lease(timeout=None):
        nonlocal lease_entered
        lease_entered += 1
        yield _FakeConn()

    monkeypatch.setattr(store, "lease", _fake_lease)

    # Scoped actors must fail closed before acquiring a DB lease
    for scoped_actor in (
        ReadContext(project_id="proj-a"),
        ReadContext(agent_id="ag-a"),
        ReadContext(project_id="proj-a", agent_id="ag-a", session_id="sess-a"),
    ):
        with pytest.raises(ScopeEnforcementError) as exc_info:
            store.delete_card("topic_1", actor=scoped_actor)
        assert exc_info.value.error_code == ERR_SCOPE_OWNERSHIP_CONFLICT

    assert lease_entered == 0
    assert executed == []

    # Default actor=None preserves existing unscoped delete behavior
    removed_default = store.delete_card("topic_1")
    assert removed_default == 4
    assert lease_entered == 1
    assert executed == [
        ("DELETE FROM topic_entries WHERE topic_id = %s", ("topic_1",)),
        ("DELETE FROM topics WHERE topic_id = %s", ("topic_1",)),
    ]

    # Explicit unrestricted actor also remains allowed
    executed.clear()
    removed_unrestricted = store.delete_card(
        "topic_2", actor=ReadContext(project_id="proj-a", unrestricted=True)
    )
    assert removed_unrestricted == 4
    assert lease_entered == 2
    assert executed == [
        ("DELETE FROM topic_entries WHERE topic_id = %s", ("topic_2",)),
        ("DELETE FROM topics WHERE topic_id = %s", ("topic_2",)),
    ]


def test_v3_update_delete_requires_explicit_yes_confirmation(tmp_path: Path):
    from types import SimpleNamespace
    from v3core import V3Core
    from v3core.tools.api_update import V3_UPDATE_SCHEMA, handle_v3_update

    # Schema exposes optional boolean `yes` (default False) while keeping additionalProperties=False
    params_schema = V3_UPDATE_SCHEMA["parameters"]
    assert params_schema["additionalProperties"] is False
    assert "yes" in params_schema["properties"]
    assert params_schema["properties"]["yes"]["type"] == "boolean"
    assert params_schema["properties"]["yes"]["default"] is False

    class _Pool:
        def __init__(self, row_present: bool = True):
            self.row_present = row_present
            self.lease_calls = 0
            self.updates = 0

        def lease(self, timeout=5.0):
            pool = self
            pool.lease_calls += 1

            class _Cur:
                def __init__(self):
                    self._one = None

                def execute(self, sql, params=None):
                    sl = " ".join(str(sql).split()).lower()
                    if sl.startswith("update "):
                        pool.updates += 1
                    if "from public.explicit_memories" in sl:
                        if pool.row_present:
                            self._one = ("mem_own", "active", {"scope": "project", "project_id": "proj-a"})
                        else:
                            self._one = None

                def fetchone(self):
                    return self._one

            class _Conn:
                autocommit = True

                def cursor(self):
                    return _Cur()

                def commit(self):
                    pass

                def rollback(self):
                    pass

            return SimpleNamespace(connection=_Conn(), close=lambda: None)

    scoped_cfg = {
        "basePath": str(tmp_path),
        "body": {"project_id": "proj-a", "agent_id": "ag-a"},
    }

    def _make_core(pool):
        c = V3Core.__new__(V3Core)
        c._config = scoped_cfg
        c._pg = None
        c._pg_pool = pool
        c._active_session_id = "sess-a"
        return c

    # 1. Omitting `yes` returns confirmation error without touching DB
    pool_omit = _Pool(row_present=True)
    res_omit = json.loads(
        handle_v3_update(
            {"action": "delete", "source_id": "mem_own"},
            core=_make_core(pool_omit),
            effective_config=scoped_cfg,
            pool=pool_omit,
        )
    )
    assert res_omit["success"] is False
    assert "yes=true" in res_omit["error"]
    assert pool_omit.lease_calls == 0
    assert pool_omit.updates == 0

    # 2. Explicit yes=False returns confirmation error without touching DB
    pool_false = _Pool(row_present=True)
    res_false = json.loads(
        handle_v3_update(
            {"action": "delete", "source_id": "mem_own", "yes": False},
            core=_make_core(pool_false),
            effective_config=scoped_cfg,
            pool=pool_false,
        )
    )
    assert res_false["success"] is False
    assert "yes=true" in res_false["error"]
    assert pool_false.lease_calls == 0
    assert pool_false.updates == 0

    # 3. Explicit yes=True archives an owned explicit memory
    pool_ok = _Pool(row_present=True)
    res_ok = json.loads(
        handle_v3_update(
            {"action": "delete", "source_id": "mem_own", "yes": True},
            core=_make_core(pool_ok),
            effective_config=scoped_cfg,
            pool=pool_ok,
        )
    )
    assert res_ok["success"] is True
    assert res_ok["mode"] == "archived"
    assert pool_ok.updates == 1

    # 4. Explicit yes=True on explicit_memories miss still fails closed for scoped caller
    pool_miss = _Pool(row_present=False)
    res_miss = json.loads(
        handle_v3_update(
            {"action": "delete", "source_id": "legacy_card_only", "yes": True},
            core=_make_core(pool_miss),
            effective_config=scoped_cfg,
            pool=pool_miss,
        )
    )
    assert res_miss["success"] is False
    assert res_miss["mode"] == "scope_ownership_conflict"
    assert res_miss["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
    assert pool_miss.updates == 0


# ── Topic timeline, handbook, and MOC fail-closed scope guards ───────────────


def test_scoped_tool_names_includes_v3_moc_sync():
    from v3core.memory_scope import SCOPED_TOOL_NAMES

    assert "v3_moc_sync" in SCOPED_TOOL_NAMES


def test_direct_topic_timeline_enforces_read_scope_and_passes_read_context(tmp_path: Path, monkeypatch):
    from v3core import topic_v2
    from v3core.memory_scope import ERR_SCOPE_UNAUTHORIZED

    seen_calls: list[dict] = []

    def _fake_query_timeline(pg_target, topic_id, **kw):
        seen_calls.append({"topic_id": topic_id, **kw})
        return {
            "success": True,
            "topic_id": topic_id,
            "claims": [{"claim_id": "c1", "claim_text": "SECRET_TIMELINE_CLAIM"}],
        }

    monkeypatch.setattr(topic_v2, "query_topic_claims_timeline", _fake_query_timeline)

    scoped_cfg = {"basePath": str(tmp_path), "body": {"project_id": "proj-a", "agent_id": "ag-a"}}
    unscoped_cfg = {"basePath": str(tmp_path)}
    scoped_core = type("_ScopedCore", (), {"config": scoped_cfg, "_active_session_id": "sess-a", "pg_pool": object(), "pg": None})()
    unscoped_core = type("_UnscopedCore", (), {"config": unscoped_cfg, "_active_session_id": "sess-u", "pg_pool": object(), "pg": None})()

    # 1. Scoped profile via core -> SCOPE_UNAUTHORIZED, query_topic_claims_timeline never called
    raw_scoped = handle_v3_get({"target": "topic_timeline", "topic_id": "t1"}, core=scoped_core)
    parsed_scoped = json.loads(raw_scoped)
    assert parsed_scoped["success"] is False
    assert parsed_scoped["error_code"] == ERR_SCOPE_UNAUTHORIZED
    assert "SECRET_TIMELINE_CLAIM" not in raw_scoped
    assert seen_calls == []

    # 2. Scoped profile via effective_config alone (even without pg_pool) -> SCOPE_UNAUTHORIZED
    raw_cfg = handle_v3_get({"target": "topic_timeline", "topic_id": "t1"}, effective_config=scoped_cfg)
    assert json.loads(raw_cfg)["error_code"] == ERR_SCOPE_UNAUTHORIZED
    assert seen_calls == []

    # 3. Unscoped profile with caller-supplied scope args -> SCOPE_UNAUTHORIZED
    for extra in ({"project_id": "proj-a"}, {"agent_id": "ag-a"}, {"include_scopes": ["project"]}):
        raw_arg = handle_v3_get({"target": "topic_timeline", "topic_id": "t1", **extra}, core=unscoped_core)
        assert json.loads(raw_arg)["error_code"] == ERR_SCOPE_UNAUTHORIZED, extra
    assert seen_calls == []

    # 4. Conflicting project_id on scoped profile -> SCOPE_OWNERSHIP_CONFLICT
    raw_conflict = handle_v3_get(
        {"target": "topic_timeline", "topic_id": "t1", "project_id": "proj-b"},
        core=scoped_core,
    )
    assert json.loads(raw_conflict)["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
    assert seen_calls == []

    # 5. Unscoped caller succeeds and passes read_context=None
    raw_ok = handle_v3_get({"target": "topic_timeline", "topic_id": "t1"}, core=unscoped_core)
    parsed_ok = json.loads(raw_ok)
    assert parsed_ok["success"] is True
    assert len(seen_calls) == 1
    assert "read_context" in seen_calls[0]
    assert seen_calls[0]["read_context"] is None
    assert seen_calls[0]["include_user_quotes"] is True


def test_direct_handbook_and_moc_handlers_fail_closed_when_scoped_and_allow_unscoped(tmp_path: Path):
    from v3core.handbook import HandbookManager
    from v3core.tools.handbook_tools import (
        handle_hm_handbook_del,
        handle_hm_handbook_get,
        handle_hm_handbook_list,
        handle_hm_handbook_set,
    )
    from v3core.tools.moc_tools import (
        handle_v3_moc_get,
        handle_v3_moc_overview,
        handle_v3_moc_sync,
    )

    unscoped_cfg = {"basePath": str(tmp_path)}
    scoped_cfg = {"basePath": str(tmp_path), "body": {"project_id": "proj-a", "agent_id": "ag-a"}}

    # Seed shared handbook on disk
    hb = HandbookManager(config=unscoped_cfg)
    hb.set("shared_key", "Shared Title", "SHARED_HANDBOOK_SECRET", tags=["ref"])
    hb_file = hb._data_path
    before_hb_bytes = hb_file.read_bytes()

    # Fake MOC store with call counters
    moc_calls: list[str] = []

    class _FakeMoc:
        def overview(self):
            moc_calls.append("overview")
            return [{"key": "shared_moc", "title": "SHARED_MOC_SECRET"}]

        def get(self, key):
            moc_calls.append(f"get:{key}")
            return {"key": key, "summary": "SHARED_MOC_SECRET"}

        def sync(self, cards_root=None):
            moc_calls.append("sync")
            return json.dumps({"success": True, "synced": 1})

    class _StubCore:
        def __init__(self, cfg):
            self.config = cfg
            self._config = cfg
            self._active_session_id = "sess-1"
            self.moc = _FakeMoc()

        def _get_base_path(self):
            return str(tmp_path)

    scoped_core = _StubCore(scoped_cfg)
    unscoped_core = _StubCore(unscoped_cfg)

    # Scoped direct calls to handbook tools fail closed and do NOT mutate handbook.json
    for raw in (
        handle_hm_handbook_set(
            {"key": "shared_key", "title": "Hacked", "content": "OVERWRITTEN"},
            effective_config=scoped_cfg,
        ),
        handle_hm_handbook_get({"key": "shared_key"}, effective_config=scoped_cfg),
        handle_hm_handbook_list({}, effective_config=scoped_cfg),
        handle_hm_handbook_del({"key": "shared_key"}, effective_config=scoped_cfg),
        # Caller-arg scoped calls on unscoped config also fail closed
        handle_hm_handbook_get({"key": "shared_key", "project_id": "proj-a"}, effective_config=unscoped_cfg),
        handle_hm_handbook_set(
            {"key": "shared_key", "title": "Hacked", "content": "OVERWRITTEN", "agent_id": "ag-a"},
            effective_config=unscoped_cfg,
        ),
        # v3_get(target="handbook") forwards scope args and fails closed
        handle_v3_get({"target": "handbook", "key": "shared_key"}, core=scoped_core),
        handle_v3_get({"target": "handbook", "key": "shared_key", "project_id": "proj-a"}, core=unscoped_core),
    ):
        parsed = json.loads(raw)
        assert parsed["success"] is False, raw
        assert parsed["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT, raw
        assert "SHARED_HANDBOOK_SECRET" not in raw

    assert hb_file.read_bytes() == before_hb_bytes

    # Scoped direct calls to MOC tools and v3_get(overview/hand帐) fail closed without touching core.moc
    for raw in (
        handle_v3_moc_overview({}, core=scoped_core),
        handle_v3_moc_get({"key": "shared_moc"}, core=scoped_core),
        handle_v3_moc_sync({}, core=scoped_core),
        handle_v3_moc_overview({"project_id": "proj-a"}, core=unscoped_core),
        handle_v3_moc_get({"key": "shared_moc", "agent_id": "ag-a"}, core=unscoped_core),
        handle_v3_moc_sync({"include_scopes": ["project"]}, core=unscoped_core),
        handle_v3_get({"target": "overview"}, core=scoped_core),
        handle_v3_get({"target": "overview", "project_id": "proj-a"}, core=unscoped_core),
        handle_v3_get({"target": "hand帐", "key": "shared_moc"}, core=scoped_core),
        handle_v3_get({"target": "hand帐", "key": "shared_moc", "agent_id": "ag-a"}, core=unscoped_core),
    ):
        parsed = json.loads(raw)
        assert parsed["success"] is False, raw
        assert parsed["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT, raw
        assert "SHARED_MOC_SECRET" not in raw

    assert moc_calls == []

    # Unscoped callers retain existing read/write/delete/sync behavior
    got_hb = json.loads(handle_hm_handbook_get({"key": "shared_key"}, effective_config=unscoped_cfg))
    assert got_hb["success"] is True
    assert got_hb["entry"]["content"] == "SHARED_HANDBOOK_SECRET"

    got_hb_v3 = json.loads(handle_v3_get({"target": "handbook", "key": "shared_key"}, effective_config=unscoped_cfg))
    assert got_hb_v3["success"] is True
    assert got_hb_v3["entry"]["content"] == "SHARED_HANDBOOK_SECRET"

    listed_hb = json.loads(handle_hm_handbook_list({}, effective_config=unscoped_cfg))
    assert listed_hb["success"] is True
    assert listed_hb["count"] == 1

    set_hb = json.loads(
        handle_hm_handbook_set(
            {"key": "new_key", "title": "New", "content": "New Body"},
            effective_config=unscoped_cfg,
        )
    )
    assert set_hb["success"] is True

    del_hb = json.loads(handle_hm_handbook_del({"key": "new_key"}, effective_config=unscoped_cfg))
    assert del_hb["success"] is True and del_hb["found"] is True

    ov = json.loads(handle_v3_get({"target": "overview"}, core=unscoped_core))
    assert ov["success"] is True and len(ov["overview"]) == 1
    mg = json.loads(handle_v3_get({"target": "hand帐", "key": "shared_moc"}, core=unscoped_core))
    assert mg["success"] is True and mg["entry"]["key"] == "shared_moc"
    ms = json.loads(handle_v3_moc_sync({}, core=unscoped_core))
    assert ms["success"] is True and ms["synced"] == 1
    assert moc_calls == ["overview", "get:shared_moc", "sync"]


def test_serve_post_tool_blocks_scoped_timeline_handbook_and_moc_with_http_403(tmp_path: Path):
    from v3core.handbook import HandbookManager
    from v3core.memory_scope import ERR_SCOPE_UNAUTHORIZED

    unscoped_cfg = {"basePath": str(tmp_path)}
    scoped_cfg = {"basePath": str(tmp_path), "body": {"project_id": "proj-alpha", "agent_id": "ag-1"}}

    hb = HandbookManager(config=unscoped_cfg)
    hb.set("k1", "Title", "TOP_SECRET_HB")
    hb_file = hb._data_path
    before_bytes = hb_file.read_bytes()

    moc_touched: list[str] = []

    class _FakeMoc:
        def overview(self):
            moc_touched.append("overview")
            return [{"key": "m1", "title": "TOP_SECRET_MOC"}]

        def get(self, key):
            moc_touched.append("get")
            return {"key": key, "summary": "TOP_SECRET_MOC"}

        def sync(self, cards_root=None):
            moc_touched.append("sync")
            return json.dumps({"success": True})

    class _ScopedHttpCore:
        config = scoped_cfg
        _config = scoped_cfg
        _active_session_id = "sess-1"
        moc = _FakeMoc()

        def _get_base_path(self):
            return str(tmp_path)

    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(_ScopedHttpCore(), {}))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        def _post_tool(name, args):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            conn.request(
                "POST",
                "/tool",
                body=json.dumps({"name": name, "args": args}),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            conn.close()
            return resp.status, json.loads(raw), raw

        # 1. v3_get(target="topic_timeline") -> HTTP 403 SCOPE_UNAUTHORIZED
        st, body, raw = _post_tool("v3_get", {"target": "topic_timeline", "topic_id": "t1"})
        assert st == 403
        assert body["ok"] is False
        assert body["error_code"] == ERR_SCOPE_UNAUTHORIZED

        # 2. v3_get shared targets -> HTTP 403 SCOPE_OWNERSHIP_CONFLICT
        for args in (
            {"target": "handbook", "key": "k1"},
            {"target": "overview"},
            {"target": "hand帐", "key": "m1"},
        ):
            st, body, raw = _post_tool("v3_get", args)
            assert st == 403, args
            assert body["ok"] is False
            assert body["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
            assert "TOP_SECRET_HB" not in raw
            assert "TOP_SECRET_MOC" not in raw

        # 3. Direct handbook & MOC tools -> HTTP 403 SCOPE_OWNERSHIP_CONFLICT, no file mutation
        for name, args in (
            ("hm_handbook_set", {"key": "k1", "title": "Evil", "content": "PWNED"}),
            ("hm_handbook_get", {"key": "k1"}),
            ("hm_handbook_list", {}),
            ("hm_handbook_del", {"key": "k1"}),
            ("v3_moc_overview", {}),
            ("v3_moc_get", {"key": "m1"}),
            ("v3_moc_sync", {}),
        ):
            st, body, raw = _post_tool(name, args)
            assert st == 403, name
            assert body["ok"] is False
            assert body["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
            assert "TOP_SECRET_HB" not in raw
            assert "TOP_SECRET_MOC" not in raw

        assert hb_file.read_bytes() == before_bytes
        assert moc_touched == []
    finally:
        server.shutdown()
        server.server_close()


# ── Default ReadContext for unscoped direct explicit-memory reads & gateway ──


def _make_explicit_mem_row(memory_id: str, provenance: dict, *, status: str = "active", content: str = "secret payload"):
    return {
        "memory_id": memory_id,
        "category": "decisions",
        "title": f"Title-{memory_id}",
        "content": content,
        "tags": ["t1"],
        "provenance": provenance,
        "status": status,
        "created_at": "2026-01-10T00:00:00+00:00",
        "updated_at": "2026-01-10T00:00:00+00:00",
    }


def test_unscoped_hm_get_denies_scoped_explicit_memories_and_allows_global_and_legacy(monkeypatch):
    from v3core.active_memory_store import ActiveMemoryReader, _row_visible_for_read_context
    from v3core.tools.get_tool import handle_hm_get

    rows_by_id = {
        "mem-secret-1": _make_explicit_mem_row(
            "mem-secret-1",
            {"scope": "project", "project_id": "proj-alpha"},
            content="CONFIDENTIAL_PROJ_ALPHA_SECRET",
        ),
        "mem-agent-1": _make_explicit_mem_row(
            "mem-agent-1",
            {"scope": "agent", "agent_id": "agent-alpha"},
            content="CONFIDENTIAL_AGENT_SECRET",
        ),
        "mem-sess-1": _make_explicit_mem_row(
            "mem-sess-1",
            {"scope": "session", "session_id": "sess-alpha"},
            content="CONFIDENTIAL_SESSION_SECRET",
        ),
        "mem-global-1": _make_explicit_mem_row(
            "mem-global-1",
            {"scope": "global"},
            content="PUBLIC_GLOBAL_FACT",
        ),
        "mem-legacy-1": _make_explicit_mem_row(
            "mem-legacy-1",
            {"source": "legacy_cli"},
            content="LEGACY_UNSCOPED_FACT",
        ),
        "mem-secret-archived": _make_explicit_mem_row(
            "mem-secret-archived",
            {"scope": "project", "project_id": "proj-alpha"},
            status="archived",
            content="CONFIDENTIAL_ARCHIVED_SECRET",
        ),
        "mem-global-archived": _make_explicit_mem_row(
            "mem-global-archived",
            {"scope": "global"},
            status="archived",
            content="PUBLIC_GLOBAL_ARCHIVED",
        ),
    }

    class _FakeCur:
        def __init__(self):
            self._row = None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            mid = params[0] if params else None
            self._row = rows_by_id.get(mid)

        def fetchone(self):
            return self._row

    class _FakePg:
        @contextlib.contextmanager
        def lease(self, timeout=3.0):
            cur = _FakeCur()
            yield type("_Conn", (), {"cursor": lambda _s: cur})()

    class _UnscopedCore:
        config = {}
        _pg = _FakePg()

        def get_message_context(self, source_id, read_context=None):
            return json.dumps({"success": False, "source_id": source_id})

    core = _UnscopedCore()

    # 1) Unscoped hm_get denies project, agent, and session explicit memories with zero content leak
    for forbidden_id, secret_tok in (
        ("mem-secret-1", "CONFIDENTIAL_PROJ_ALPHA_SECRET"),
        ("mem-agent-1", "CONFIDENTIAL_AGENT_SECRET"),
        ("mem-sess-1", "CONFIDENTIAL_SESSION_SECRET"),
        ("mem-secret-archived", "CONFIDENTIAL_ARCHIVED_SECRET"),
    ):
        raw = handle_hm_get({"source_id": forbidden_id}, core=core)
        parsed = json.loads(raw)
        assert parsed["success"] is False, forbidden_id
        assert parsed["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT, forbidden_id
        assert secret_tok not in raw

    # 2) Unscoped hm_get allows global and legacy unscoped active rows
    for allowed_id, expected_content in (
        ("mem-global-1", "PUBLIC_GLOBAL_FACT"),
        ("mem-legacy-1", "LEGACY_UNSCOPED_FACT"),
    ):
        parsed = json.loads(handle_hm_get({"source_id": allowed_id}, core=core))
        assert parsed["success"] is True, allowed_id
        assert parsed["content"] == expected_content

    # 3) _canonical_explicit_read path (archived / history) always passes ReadContext() when unscoped
    seen_contexts: list[object] = []

    def _fake_read_version(self, memory_id, **kwargs):
        ctx = kwargs.get("read_context")
        seen_contexts.append(ctx)
        row = rows_by_id.get(memory_id)
        if row is None:
            return {"success": False, "error_code": "NOT_FOUND", "error": "not found"}
        if not _row_visible_for_read_context(row, ctx):
            return {
                "success": False,
                "error_code": ERR_SCOPE_OWNERSHIP_CONFLICT,
                "error": "memory is outside caller scope",
            }
        return {
            "success": True,
            "mode": kwargs.get("mode", "current"),
            "requested_memory_id": memory_id,
            "resolved_memory_id": memory_id,
            "requested": row,
            "memory": row,
        }

    monkeypatch.setattr(ActiveMemoryReader, "read_version", _fake_read_version)

    res_arch_global = json.loads(handle_hm_get({"source_id": "mem-global-archived"}, core=core))
    assert res_arch_global["success"] is True
    assert res_arch_global["content"] == "PUBLIC_GLOBAL_ARCHIVED"
    assert len(seen_contexts) == 1
    assert isinstance(seen_contexts[0], ReadContext)
    assert seen_contexts[0] == ReadContext()

    res_hist_legacy = json.loads(
        handle_hm_get({"source_id": "mem-legacy-1", "mode": "history"}, core=core)
    )
    assert res_hist_legacy["success"] is True
    assert res_hist_legacy["content"] == "LEGACY_UNSCOPED_FACT"
    assert isinstance(seen_contexts[-1], ReadContext)
    assert seen_contexts[-1] == ReadContext()

    # 4) Explicit ReadContext(unrestricted=True) bypass behavior is preserved
    assert _row_visible_for_read_context(rows_by_id["mem-secret-1"], ReadContext(unrestricted=True)) is True
    assert _row_visible_for_read_context(rows_by_id["mem-secret-1"], ReadContext()) is False


def test_unscoped_handle_memory_target_passes_default_read_context_and_denies_scoped(monkeypatch):
    from v3core.active_memory_store import ActiveMemoryReader, _row_visible_for_read_context
    from v3core.tools.memory_correction import handle_memory_target

    rows_by_id = {
        "mem-secret-1": _make_explicit_mem_row(
            "mem-secret-1",
            {"scope": "project", "project_id": "proj-alpha"},
            content="CONFIDENTIAL_PROJ_ALPHA_SECRET",
        ),
        "mem-agent-1": _make_explicit_mem_row(
            "mem-agent-1",
            {"scope": "agent", "agent_id": "agent-alpha"},
            content="CONFIDENTIAL_AGENT_SECRET",
        ),
        "mem-sess-1": _make_explicit_mem_row(
            "mem-sess-1",
            {"scope": "session", "session_id": "sess-alpha"},
            content="CONFIDENTIAL_SESSION_SECRET",
        ),
        "mem-global-1": _make_explicit_mem_row(
            "mem-global-1",
            {"scope": "global"},
            content="PUBLIC_GLOBAL_FACT",
        ),
        "mem-legacy-1": _make_explicit_mem_row(
            "mem-legacy-1",
            {"source": "legacy_cli"},
            content="LEGACY_UNSCOPED_FACT",
        ),
    }

    seen_contexts: list[object] = []

    def _fake_read_version(self, memory_id, **kwargs):
        ctx = kwargs.get("read_context")
        seen_contexts.append(ctx)
        row = rows_by_id.get(memory_id)
        if row is None:
            return {"success": False, "error_code": "NOT_FOUND", "error": "not found"}
        if not _row_visible_for_read_context(row, ctx):
            return {
                "success": False,
                "error_code": ERR_SCOPE_OWNERSHIP_CONFLICT,
                "error": "memory is outside caller scope",
            }
        return {
            "success": True,
            "mode": kwargs.get("mode", "current"),
            "requested_memory_id": memory_id,
            "resolved_memory_id": memory_id,
            "requested": row,
            "memory": row,
        }

    monkeypatch.setattr(ActiveMemoryReader, "read_version", _fake_read_version)

    class _UnscopedCore:
        config = {}
        _pg = object()

    core = _UnscopedCore()

    for forbidden_id, secret_tok in (
        ("mem-secret-1", "CONFIDENTIAL_PROJ_ALPHA_SECRET"),
        ("mem-agent-1", "CONFIDENTIAL_AGENT_SECRET"),
        ("mem-sess-1", "CONFIDENTIAL_SESSION_SECRET"),
    ):
        raw = handle_memory_target({"memory_id": forbidden_id}, core=core)
        parsed = json.loads(raw)
        assert parsed["success"] is False, forbidden_id
        assert parsed["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT, forbidden_id
        assert secret_tok not in raw
        assert isinstance(seen_contexts[-1], ReadContext)
        assert seen_contexts[-1] == ReadContext()

    for allowed_id, expected_content in (
        ("mem-global-1", "PUBLIC_GLOBAL_FACT"),
        ("mem-legacy-1", "LEGACY_UNSCOPED_FACT"),
    ):
        parsed = json.loads(handle_memory_target({"memory_id": allowed_id}, core=core))
        assert parsed["success"] is True, allowed_id
        assert parsed["memory"]["content"] == expected_content
        assert isinstance(seen_contexts[-1], ReadContext)
        assert seen_contexts[-1] == ReadContext()


def test_unscoped_mcp_gateway_visibility_and_memory_timeline_fail_closed(monkeypatch):
    from v3core.active_memory_store import ActiveMemoryReader
    from v3core.mcp_gateway import _is_explicit_memory_visible, resolve_caller_identity

    unscoped_ident = resolve_caller_identity(
        {}, harness="hermes", machine_id="m1", permission_tier="full", allow_unscoped=True,
    )
    assert unscoped_ident.is_unscoped is True

    # 1) _is_explicit_memory_visible for unscoped identity
    assert _is_explicit_memory_visible({"scope": "global"}, unscoped_ident) is True
    assert _is_explicit_memory_visible({"source": "legacy_cli"}, unscoped_ident) is True
    assert _is_explicit_memory_visible({}, unscoped_ident) is True
    assert _is_explicit_memory_visible(None, unscoped_ident) is True

    assert _is_explicit_memory_visible({"scope": "project", "project_id": "proj-alpha"}, unscoped_ident) is False
    assert _is_explicit_memory_visible({"scope": "agent", "agent_id": "agent-1"}, unscoped_ident) is False
    assert _is_explicit_memory_visible({"scope": "session", "session_id": "sess-1"}, unscoped_ident) is False
    assert _is_explicit_memory_visible({"corrected_from": "mem-old"}, unscoped_ident) is False
    assert _is_explicit_memory_visible({"project_id": "proj-alpha"}, unscoped_ident) is False
    assert _is_explicit_memory_visible({"agent_id": "agent-1"}, unscoped_ident) is False
    assert _is_explicit_memory_visible({"session_id": "sess-1"}, unscoped_ident) is False

    # 2) MCPGateway.memory_timeline passes non-null visibility_check and validates candidates when unscoped
    rows_by_id = {
        "mem-secret-1": _make_explicit_mem_row(
            "mem-secret-1",
            {"scope": "project", "project_id": "proj-alpha"},
            content="CONFIDENTIAL_PROJ_ALPHA_SECRET",
        ),
        "mem-agent-1": _make_explicit_mem_row(
            "mem-agent-1",
            {"scope": "agent", "agent_id": "agent-1"},
            content="CONFIDENTIAL_AGENT_SECRET",
        ),
        "mem-sess-1": _make_explicit_mem_row(
            "mem-sess-1",
            {"scope": "session", "session_id": "sess-1"},
            content="CONFIDENTIAL_SESSION_SECRET",
        ),
        "mem-global-1": _make_explicit_mem_row(
            "mem-global-1",
            {"scope": "global"},
            content="PUBLIC_GLOBAL_FACT",
        ),
        "mem-legacy-1": _make_explicit_mem_row(
            "mem-legacy-1",
            {"source": "legacy_cli"},
            content="LEGACY_UNSCOPED_FACT",
        ),
    }

    seen_checks: list[object] = []

    def _fake_read_version(self, memory_id, **kwargs):
        vis = kwargs.get("visibility_check")
        seen_checks.append(vis)
        row = rows_by_id[memory_id]
        # Intentionally return the row even if visibility_check is ignored on "mem-leak-bypass"
        if memory_id == "mem-secret-1" and kwargs.get("mode") == "history":
            # Simulate a reader that failed to apply visibility_check to verify post-read validation
            return {
                "success": True,
                "requested": row,
                "memory": row,
                "history": {"versions": [row]},
            }
        if vis is not None and not vis(row):
            return {
                "success": False,
                "error_code": ERR_SCOPE_OWNERSHIP_CONFLICT,
                "error": "memory is outside caller scope",
            }
        return {
            "success": True,
            "requested": row,
            "memory": row,
        }

    monkeypatch.setattr(ActiveMemoryReader, "read_version", _fake_read_version)

    class _Core:
        config = {}
        _pg = object()

    gw = MCPGateway(_Core(), unscoped_ident)

    # Scoped rows denied via visibility_check
    for forbidden_id, secret_tok in (
        ("mem-secret-1", "CONFIDENTIAL_PROJ_ALPHA_SECRET"),
        ("mem-agent-1", "CONFIDENTIAL_AGENT_SECRET"),
        ("mem-sess-1", "CONFIDENTIAL_SESSION_SECRET"),
    ):
        raw = gw.call_tool("memory_timeline", {"target": "memory", "memory_id": forbidden_id})
        parsed = json.loads(raw)
        assert parsed["success"] is False, forbidden_id
        assert parsed["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT, forbidden_id
        assert secret_tok not in raw
        assert callable(seen_checks[-1])

    # Post-read candidate validation catches scoped row even if reader ignored visibility_check
    raw_post = gw.call_tool(
        "memory_timeline",
        {"target": "memory", "memory_id": "mem-secret-1", "mode": "history"},
    )
    parsed_post = json.loads(raw_post)
    assert parsed_post["success"] is False
    assert parsed_post["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
    assert "CONFIDENTIAL_PROJ_ALPHA_SECRET" not in raw_post
    assert callable(seen_checks[-1])

    # Global and legacy unscoped rows remain readable
    for allowed_id, expected_content in (
        ("mem-global-1", "PUBLIC_GLOBAL_FACT"),
        ("mem-legacy-1", "LEGACY_UNSCOPED_FACT"),
    ):
        parsed = json.loads(gw.call_tool("memory_timeline", {"target": "memory", "memory_id": allowed_id}))
        assert parsed["success"] is True, allowed_id
        assert parsed["memory"]["content"] == expected_content
        assert callable(seen_checks[-1])



