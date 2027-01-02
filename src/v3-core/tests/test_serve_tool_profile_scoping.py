"""MCP_TOOL_PROFILE_SCOPING_LOST — the /tool + MCP dispatcher must stay core-scoped.

`serve._dispatch_tool` is the shared dispatcher behind both the HTTP `/tool`
route and the stdio MCP server. For every tool except `v3_prefetch` and
`v3_get_message_context` it called `tools.handle_tool_call(name, args)` with no
core-scoped kwargs, so the tool implementations each fell back to a bare
`resolve_config()` — i.e. the **default** profile — instead of the profile the
host actually booted.

The Hermes provider states the contract explicitly (v3hermes/provider.py):
"其余工具也必须复用当前 Runtime-backed Core/Pool；不能让 handler 内部再无参
构造 V3Core 或重新 resolve 生产配置." and passes
`core=`, `effective_config=`, `pool=`, `pg_pool=`, `runtime_context=True`.

Observable consequence before the fix: an MCP server started with
`--profile b02-canary` answered `v3_status` with the default profile's PG
(`5433/v3embeddings`, 121 cards) instead of the booted profile's
(`55510/b02canary`, 0 cards).
"""

import json
from types import SimpleNamespace

import pytest

from v3core import serve
from v3core.config_model import from_legacy_dict


class FakeCore:
    """Minimal core exposing the scoped values a real V3Core owns."""

    def __init__(self, config, pool=None, pg_pool=None):
        self.config = config
        self.pg_pool = pool
        if pg_pool is not None:
            self._pg_pool = pg_pool


@pytest.fixture()
def captured(monkeypatch):
    """Capture the kwargs the dispatcher forwards into tools.handle_tool_call."""
    seen = {}

    def fake_handle_tool_call(name, args, **kw):
        seen["name"] = name
        seen["args"] = args
        seen["kw"] = kw
        return json.dumps({"success": True, "echo": name})

    from v3core import tools as tools_pkg
    monkeypatch.setattr(tools_pkg, "handle_tool_call", fake_handle_tool_call)
    return seen


def test_dispatcher_forwards_core_scoped_config(captured):
    cfg = {"storage": {"pg": {"database": "b02canary", "port": 55510}}}
    pool = object()
    core = FakeCore(config=cfg, pool=pool)

    serve._dispatch_tool(core, "v3_status", {})

    kw = captured["kw"]
    assert kw.get("effective_config") is cfg, (
        "dispatcher dropped effective_config → tool would re-resolve the default profile"
    )
    assert kw.get("pool") is pool
    assert kw.get("pg_pool") is pool
    assert kw.get("core") is core


@pytest.mark.parametrize("pg_configured", [True, False])
def test_status_uses_bound_profile_with_unavailable_pg(tmp_path, pg_configured):
    base = tmp_path / "profile"
    outbox = base / "j" / "pending_live_buffer"
    outbox.mkdir(parents=True)
    (outbox / "queued.json").write_text("private message", encoding="utf-8")
    (outbox / "uncommitted.tmp").write_text("", encoding="utf-8")
    (outbox / "directory.json").mkdir()
    cursor_file = base / "custom_cursor.json"
    cursor_file.write_text(
        '{"last_qa_id": "81", "updated_at": "2026-12-10T01:00:00Z", "known_sessions": ["private"]}',
        encoding="utf-8",
    )
    storage = {"pg": {"database": "status_target"}} if pg_configured else {}
    config = from_legacy_dict({
        "basePath": str(base),
        "observer": {"state_path": str(cursor_file)},
        "storage": storage,
    })
    connections = []

    def open_side_connection():
        connections.append("attempted")
        return None

    core = SimpleNamespace(
        _get_base_path=lambda: base,
        config=config,
        pg_pool=None,
        pg=SimpleNamespace(open_side_connection=open_side_connection),
    )
    handler_cls = serve.build_handler(core)
    handler = object.__new__(handler_cls)
    handler.path = "/status"
    handler.headers = {"Host": "127.0.0.1:39090"}
    responses = []
    handler._send_json = lambda code, payload: responses.append((code, payload))

    handler.do_GET()

    [(code, payload)] = responses
    assert code == 200
    assert len(connections) == int(pg_configured)
    progress = payload["pipeline_progress"]
    assert progress["received"]["pending_live_markers"] == 1
    assert progress["durably_stored"]["conversation_stream"] is None
    assert progress["processed"]["observer"] == {
        "last_qa_id": 81,
        "cursor_updated_at": "2026-12-10T01:00:00+00:00",
        "qa_rows_after_cursor": None,
        "last_note_at": None,
    }
    assert "private" not in json.dumps(payload)


def test_dispatcher_marks_runtime_backed_calls(captured):
    core = FakeCore(config={"storage": {}}, pool=object())
    serve._dispatch_tool(core, "v3_search", {"query": "x"})
    assert captured["kw"].get("runtime_context") is True, (
        "a pool-backed core must be marked runtime-backed so tools never fall back"
    )


def test_dispatcher_legacy_core_without_pool_is_not_marked_runtime(captured):
    """A core with no pool must keep the legacy fallback path (no hard failure)."""
    core = FakeCore(config={"storage": {}}, pool=None)
    serve._dispatch_tool(core, "v3_status", {})
    kw = captured["kw"]
    assert kw.get("effective_config") is core.config
    assert kw.get("runtime_context") is False
    assert kw.get("pool") is None


def test_dispatcher_survives_core_without_scoped_attrs(captured):
    """Bare fakes (tests, offline tooling) must not crash the dispatcher."""

    class Bare:
        pass

    serve._dispatch_tool(Bare(), "v3_status", {})
    assert captured["name"] == "v3_status"
    assert captured["kw"].get("effective_config") is None


def test_prefetch_route_still_uses_the_core(monkeypatch):
    """v3_prefetch keeps its direct core call (unchanged by this fix)."""
    called = {}

    class Core:
        config = {"storage": {}}
        pg_pool = None

        def prefetch(self, query, limit=5):
            called["q"] = query
            called["limit"] = limit
            return []

    from v3core import prefetch as prefetch_mod
    monkeypatch.setattr(prefetch_mod, "format_prefetch", lambda r, f: "ok")
    out = serve._dispatch_tool(Core(), "v3_prefetch", {"query": "hello", "limit": 3})
    assert out == "ok"
    assert called == {"q": "hello", "limit": 3}


def _invoke_handler(core, method: str, path: str, body: dict | None = None):
    """Drive serve._Handler directly in-process without opening a socket."""
    handler_cls = serve.build_handler(core, {})
    handler = object.__new__(handler_cls)
    handler.path = path
    handler.headers = (
        {"Host": "127.0.0.1:39090", "Content-Type": "application/json"}
        if body is not None
        else {"Host": "127.0.0.1:39090"}
    )
    responses: list[tuple[int, dict]] = []
    handler._send_json = lambda code, payload: responses.append((code, payload))
    if method == "GET":
        handler.do_GET()
    else:
        handler._read_body = lambda: body
        handler.do_POST()
    assert len(responses) == 1
    return responses[0]


def test_get_checkpoints_with_limit_enforces_profile_scope_and_rejects_conflicts(tmp_path):
    from v3core import V3Core
    from v3core.session_checkpoint import SessionCheckpoint, save_checkpoint

    # Seed checkpoints across multiple projects, agents, and unscoped rows.
    for cp in (
        SessionCheckpoint(
            checkpoint_id="cp_alpha_1",
            session_id="s-alpha-1",
            goal="alpha-1 goal",
            project_id="proj-alpha",
            agent_id="ag-1",
            scope="project",
        ),
        SessionCheckpoint(
            checkpoint_id="cp_alpha_2",
            session_id="s-alpha-2",
            goal="alpha-2 goal",
            project_id="proj-alpha",
            agent_id="ag-2",
            scope="agent",
        ),
        SessionCheckpoint(
            checkpoint_id="cp_beta_1",
            session_id="s-beta-1",
            goal="beta-1 goal",
            project_id="proj-beta",
            agent_id="ag-1",
            scope="project",
        ),
        SessionCheckpoint(
            checkpoint_id="cp_unscoped",
            session_id="s-unscoped",
            goal="unscoped goal",
            project_id="",
            agent_id="",
            scope="session",
        ),
    ):
        assert save_checkpoint(cp, state_dir=tmp_path)["success"] is True

    scoped_cfg = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "storage": {"pg": None},
        "body": {"project_id": "proj-alpha", "agent_id": "ag-1"},
    })
    scoped_core = V3Core(effective_config=scoped_cfg)

    # Wildcard listing with limit MUST return only checkpoints matching the profile's project_id & agent_id.
    code, payload = _invoke_handler(scoped_core, "GET", "/checkpoints?session_id=*&limit=20")
    assert code == 200
    assert payload["ok"] is True
    assert [c["checkpoint_id"] for c in payload["checkpoints"]] == ["cp_alpha_1"]

    # Matching explicit scope params succeed.
    code_match, payload_match = _invoke_handler(
        scoped_core,
        "GET",
        "/checkpoints?session_id=*&limit=20&project_id=proj-alpha&agent_id=ag-1",
    )
    assert code_match == 200
    assert [c["checkpoint_id"] for c in payload_match["checkpoints"]] == ["cp_alpha_1"]

    # Conflicting project_id or agent_id fails closed with 403 SCOPE_OWNERSHIP_CONFLICT.
    code_p, err_p = _invoke_handler(
        scoped_core,
        "GET",
        "/checkpoints?session_id=*&limit=20&project_id=proj-beta",
    )
    assert code_p == 403
    assert err_p["ok"] is False
    assert err_p["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"

    code_a, err_a = _invoke_handler(
        scoped_core,
        "GET",
        "/checkpoints?session_id=*&limit=20&agent_id=ag-2",
    )
    assert code_a == 403
    assert err_a["ok"] is False
    assert err_a["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"

    # Unscoped profile continues to work normally and sees all checkpoints.
    unscoped_cfg = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "storage": {"pg": None},
    })
    unscoped_core = V3Core(effective_config=unscoped_cfg)
    code_u, payload_u = _invoke_handler(unscoped_core, "GET", "/checkpoints?session_id=*&limit=20")
    assert code_u == 200
    assert {c["checkpoint_id"] for c in payload_u["checkpoints"]} == {
        "cp_alpha_1",
        "cp_alpha_2",
        "cp_beta_1",
        "cp_unscoped",
    }


def test_post_prefetch_profile_scoped_never_falls_back_to_unscoped_on_type_error(monkeypatch):
    from v3core import prefetch as prefetch_mod

    unscoped_calls: list[tuple] = []

    class _TypeErrorPrefetchCore:
        config = {"body": {"project_id": "proj-alpha", "agent_id": "ag-1"}}

        def prefetch(self, query, limit=5, read_context=None):
            raise TypeError("unexpected internal type error")

        def prefetch_to_context_block(self, query, session_id="", **opts):
            unscoped_calls.append((query, session_id))
            return "UNSCOPED_LEAK"

    # 1. profile_scoped (caller_scoped=False) when core.prefetch raises TypeError -> fail closed, never unscoped fallback.
    code, payload = _invoke_handler(
        _TypeErrorPrefetchCore(),
        "POST",
        "/prefetch",
        {"query": "sensitive query", "session_id": "s1"},
    )
    assert code == 500
    assert payload["ok"] is False
    assert payload.get("error_code") == "SCOPE_VALIDATION_FAILED"
    assert unscoped_calls == []

    # 2. profile_scoped when format_scoped_recall raises TypeError -> fail closed, never unscoped fallback.
    class _FormatErrorCore:
        config = {"body": {"project_id": "proj-alpha", "agent_id": "ag-1"}}

        def prefetch(self, query, limit=5, read_context=None):
            return [{"source_id": "qa_1", "title": "t", "content": "c"}]

        def prefetch_to_context_block(self, query, session_id="", **opts):
            unscoped_calls.append((query, session_id))
            return "UNSCOPED_LEAK"

    monkeypatch.setattr(
        prefetch_mod,
        "format_scoped_recall",
        lambda hits, config=None: (_ for _ in ()).throw(TypeError("format mismatch")),
    )
    code_fmt, payload_fmt = _invoke_handler(
        _FormatErrorCore(),
        "POST",
        "/prefetch",
        {"query": "sensitive query", "session_id": "s1"},
    )
    assert code_fmt == 500
    assert payload_fmt["ok"] is False
    assert unscoped_calls == []

    # 3. profile_scoped when core.prefetch is missing -> fail closed, never unscoped fallback.
    class _MissingPrefetchCore:
        config = {"body": {"project_id": "proj-alpha", "agent_id": "ag-1"}}

        def prefetch_to_context_block(self, query, session_id="", **opts):
            unscoped_calls.append((query, session_id))
            return "UNSCOPED_LEAK"

    code_miss, payload_miss = _invoke_handler(
        _MissingPrefetchCore(),
        "POST",
        "/prefetch",
        {"query": "sensitive query", "session_id": "s1"},
    )
    assert code_miss == 500
    assert payload_miss["ok"] is False
    assert payload_miss["error_code"] == "SCOPE_VALIDATION_FAILED"
    assert unscoped_calls == []

    # 4. Unscoped profile still uses prefetch_to_context_block normally.
    class _UnscopedCore:
        config = {}

        def prefetch_to_context_block(self, query, session_id="", **opts):
            unscoped_calls.append((query, session_id))
            return f"ok:{query}"

    code_u, payload_u = _invoke_handler(
        _UnscopedCore(),
        "POST",
        "/prefetch",
        {"query": "hello", "session_id": "s-unscoped"},
    )
    assert code_u == 200
    assert payload_u == {"ok": True, "block": "ok:hello"}
    assert unscoped_calls == [("hello", "s-unscoped")]


def test_post_tool_fails_closed_on_scope_validation_exception(monkeypatch):
    from v3core import memory_scope

    dispatched: list[tuple] = []
    monkeypatch.setattr(
        serve,
        "_dispatch_tool",
        lambda core, name, args: dispatched.append((name, dict(args))) or json.dumps({"success": True}),
    )
    monkeypatch.setattr(
        memory_scope.ReadContext,
        "from_config",
        classmethod(lambda cls, cfg, session_id="": (_ for _ in ()).throw(RuntimeError("config parse boom"))),
    )

    core = FakeCore(config={"body": {"project_id": "proj-alpha"}})
    code, payload = _invoke_handler(
        core,
        "POST",
        "/tool",
        {"name": "v3_store", "args": {"content": "x"}},
    )
    assert code == 500
    assert payload["ok"] is False
    assert dispatched == []


def test_post_tool_v3_delete_rejects_spoofed_scope(monkeypatch):
    dispatched: list[tuple] = []
    monkeypatch.setattr(
        serve,
        "_dispatch_tool",
        lambda core, name, args: dispatched.append((name, dict(args))) or json.dumps({"success": True}),
    )
    core = FakeCore(config={"body": {"project_id": "proj-alpha", "agent_id": "ag-1"}})
    code_p, err_p = _invoke_handler(
        core,
        "POST",
        "/tool",
        {"name": "v3_delete", "args": {"source_id": "mem_1", "yes": True, "project_id": "proj-beta"}},
    )
    assert code_p == 403
    assert err_p["ok"] is False
    assert err_p["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"

    code_a, err_a = _invoke_handler(
        core,
        "POST",
        "/tool",
        {"name": "v3_delete", "args": {"source_id": "mem_1", "yes": True, "agent_id": "ag-2"}},
    )
    assert code_a == 403
    assert err_a["ok"] is False
    assert err_a["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"
    assert dispatched == []


def test_post_prefetch_unscoped_runtime_error_not_mislabeled_as_scope_validation():
    class _FailingUnscopedCore:
        config = {}

        def prefetch_to_context_block(self, query, session_id="", **opts):
            raise RuntimeError("pg backend timeout")

    code, payload = _invoke_handler(
        _FailingUnscopedCore(),
        "POST",
        "/prefetch",
        {"query": "hello", "session_id": "s-unscoped"},
    )
    assert code == 500
    assert payload["ok"] is False
    assert payload.get("error_code") != "SCOPE_VALIDATION_FAILED"


