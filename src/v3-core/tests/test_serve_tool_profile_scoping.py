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
