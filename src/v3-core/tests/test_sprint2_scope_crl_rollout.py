# -*- coding: utf-8 -*-
"""Offline unit tests for Sprint 2: scope leak closure, CRL shadow telemetry, handoff tool, and health probes."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
if str(V3CORE_SRC) not in sys.path:
    sys.path.insert(0, str(V3CORE_SRC))

from v3core import V3Core  # noqa: E402
from v3core.config_model import from_legacy_dict, validate_config  # noqa: E402
from v3core.crl import get_crl_telemetry, policy_from_config  # noqa: E402
from v3core.memory_scope import (  # noqa: E402
    ERR_SCOPE_OWNERSHIP_CONFLICT,
    ReadContext,
    resolve_scoped_write_scope,
)
from v3core.serve import build_handler  # noqa: E402
from v3core.tools.api_get import V3_GET_SCHEMA, handle_v3_get  # noqa: E402
from v3core.tools.health import handle_v3_health  # noqa: E402
from v3core.tools.search import handle_v3_search  # noqa: E402


def test_config_preserves_crl_mode_shadow_only_and_validates():
    cfg = from_legacy_dict({
        "prefetch": {
            "crl_mode": "first_turn_only",
            "crl_shadow_only": True,
        },
        "body": {
            "project_id": "proj-alpha",
            "default_scope": "project",
        },
    })
    assert cfg.prefetch.crl_mode == "first_turn_only"
    assert cfg.prefetch.crl_shadow_only is True
    pol = policy_from_config(cfg)
    assert pol.mode == "first_turn_only"
    assert pol.shadow_only is True
    assert validate_config(cfg) == [] or all("crl_mode" not in w and "default_scope" not in w for w in validate_config(cfg))

    bad_cfg = from_legacy_dict({
        "prefetch": {"crl_mode": "bogus_mode"},
        "body": {"default_scope": "universe"},
    })
    warns = validate_config(bad_cfg)
    assert any("crl_mode" in w for w in warns)
    assert any("body.default_scope" in w for w in warns)


def test_crl_shadow_mode_records_pii_free_telemetry_and_status(tmp_path: Path):
    get_crl_telemetry().reset()
    cfg = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "prefetch": {"crl_mode": "event_driven", "crl_shadow_only": True},
    })
    core = V3Core(effective_config=cfg)
    core.prefetch = lambda q, limit=5, deadline=None, fast_lane=False: [
        {"source_id": "qa_1", "title": "PgPool", "content": "排空队列后重建连接池", "kind": "qa", "score": 0.9}
    ]
    dec = core.observe_tool_result(
        "pytest",
        "AssertionError: PgPool 队列超时",
        session_id="sess-shadow",
        turn_id="t1",
        is_error=True,
    )
    assert dec["triggered"] is False
    assert dec["would_trigger"] is True
    assert dec["shadow_only"] is True
    assert dec["block"] == ""

    st = core.get_crl_status(session_id="sess-shadow")
    assert st["mode"] == "event_driven"
    assert st["shadow_only"] is True
    assert st["shadow_event_count"] == 1
    assert st["stats"]["would_trigger"] == 1
    assert st["stats"]["triggered"] == 0
    assert st["stats"]["injected"] == 0

    proc = json.loads(handle_v3_get({"target": "crl_status", "session_id": "*"}, effective_config=cfg, core=core))
    assert proc["success"] is True
    assert proc["session_id"] == "*"
    assert proc["mode"] == "event_driven"
    assert proc["shadow_only"] is True
    assert proc["stats"]["would_trigger"] == 1
    assert proc["stats"]["injected"] == 0
    assert proc["stats"]["shadow_only_evaluated"] == 1
    assert len(proc["recent"]) == 1
    assert "query" not in proc["recent"][0]
    assert "PgPool" not in json.dumps(proc["recent"][0], ensure_ascii=False)


def test_scoped_write_scope_resolution_and_serve_closure(monkeypatch):
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    import v3core.serve as serve_mod

    cfg_proj = {"body": {"project_id": "proj-a", "agent_id": "ag-1"}}
    rc_proj = ReadContext.from_config(cfg_proj)
    assert resolve_scoped_write_scope(cfg_proj, rc_proj, "") == ("project", "")
    assert resolve_scoped_write_scope(cfg_proj, rc_proj, "global") == ("", ERR_SCOPE_OWNERSHIP_CONFLICT)

    cfg_ag = {"body": {"project_id": "proj-a", "agent_id": "ag-1", "default_scope": "agent"}}
    assert resolve_scoped_write_scope(cfg_ag, ReadContext.from_config(cfg_ag), "") == ("agent", "")

    cfg_agent_only = {"body": {"agent_id": "ag-1"}}
    assert resolve_scoped_write_scope(cfg_agent_only, ReadContext.from_config(cfg_agent_only), "project") == (
        "", ERR_SCOPE_OWNERSHIP_CONFLICT
    )

    seen_dispatch: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        serve_mod,
        "_dispatch_tool",
        lambda core, name, args: seen_dispatch.append((name, dict(args))) or json.dumps({"success": True}),
    )

    fake_core = SimpleNamespace(config=cfg_ag, pg_pool=object())
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(fake_core, {}))
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        def _post(path: str, payload: dict):
            c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
            c.request("POST", path, body=json.dumps(payload), headers={"Content-Type": "application/json"})
            r = c.getresponse()
            data = json.loads(r.read().decode("utf-8"))
            c.close()
            return r.status, data

        st_ok, _ = _post("/tool", {"name": "v3_store", "args": {"category": "note", "title": "t", "content": "c"}})
        assert st_ok == 200
        assert seen_dispatch[-1][1]["scope"] == "agent"
        assert seen_dispatch[-1][1]["project_id"] == "proj-a"
        assert seen_dispatch[-1][1]["agent_id"] == "ag-1"

        st_403, err = _post("/tool", {
            "name": "v3_store",
            "args": {"category": "note", "title": "t", "content": "c", "scope": "global"},
        })
        assert st_403 == 403 and err["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
    finally:
        server.shutdown()


def test_trusted_msg_attribution_respects_default_scope_and_never_global(tmp_path: Path):
    cfg = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "body": {"project_id": "proj-a", "agent_id": "ag-1", "default_scope": "agent"},
    })
    core = V3Core(effective_config=cfg)
    assert core._resolve_msg_trusted_attribution({"role": "user", "content": "hi"}) == ("agent", "proj-a", "ag-1")
    assert core._resolve_msg_trusted_attribution({"role": "user", "content": "hi", "scope": "global"}) == (
        "agent", "proj-a", "ag-1"
    )


def test_handle_v3_search_scoped_skips_unscoped_topic_recall(monkeypatch):
    import v3core.topic_recall as tr_mod

    monkeypatch.setattr(tr_mod, "TopicRecall", lambda *a, **k: (_ for _ in ()).throw(AssertionError("unscoped TopicRecall called")))

    seen_calls: list[tuple] = []

    class _ScopedCore:
        def search_cards(self, query, category=None, limit=10, *, read_context=None):
            seen_calls.append((query, category, limit, read_context))
            return [{"source_id": "mem_1", "title": "Scoped"}]

    cfg = from_legacy_dict({"body": {"project_id": "proj-a", "agent_id": "ag-1"}})
    res = json.loads(handle_v3_search(
        {"query": "hello", "limit": 4},
        effective_config=cfg,
        core=_ScopedCore(),
    ))
    assert res["success"] is True
    assert res["source"] == "scoped_recall"
    assert res["scope_bound"] is True
    assert len(seen_calls) == 1
    assert seen_calls[0][3].project_id == "proj-a"

    # Unscoped profile still reaches TopicRecall path
    called_unscoped = []
    monkeypatch.setattr(
        tr_mod,
        "TopicRecall",
        lambda *a, **k: SimpleNamespace(match=lambda q, top_k=10: called_unscoped.append(q) or [(0.9, {"id": "t1", "title": "T1", "summary": "S", "body": "B"})]),
    )
    res_u = json.loads(handle_v3_search(
        {"query": "hello"},
        effective_config=from_legacy_dict({"storage": {"embed": {"endpoint": "http://127.0.0.1:9999/v1/embeddings", "model": "bge-m3"}}}),
    ))
    assert res_u["success"] is True and res_u["source"] == "v2_topic"
    assert called_unscoped == ["hello"]


def test_handle_v3_get_search_forwards_scope_and_preserves_unscoped(monkeypatch):
    import v3core.tools.search as search_mod
    import v3core.topic_recall as tr_mod

    forwarded_args: list[dict] = []
    real_handle_v3_search = search_mod.handle_v3_search

    def _spy_handle_v3_search(args: dict, **kw) -> str:
        forwarded_args.append(dict(args))
        return real_handle_v3_search(args, **kw)

    monkeypatch.setattr(search_mod, "handle_v3_search", _spy_handle_v3_search)
    monkeypatch.setattr(
        tr_mod,
        "TopicRecall",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("unscoped TopicRecall called")),
    )

    seen_calls: list[tuple] = []

    class _ScopedCore:
        def search_cards(self, query, category=None, limit=10, *, read_context=None):
            seen_calls.append((query, category, limit, read_context))
            return [{"source_id": "mem_scoped", "title": "Scoped"}]

    cfg_scoped = from_legacy_dict({"body": {"project_id": "proj-a", "agent_id": "ag-1"}})
    res_scoped = json.loads(handle_v3_get(
        {
            "target": "search",
            "query": "hello",
            "category": "decision",
            "limit": 4,
            "project_id": "proj-a",
            "agent_id": "ag-1",
            "session_id": "sess-99",
            "include_scopes": ["project", "session"],
        },
        effective_config=cfg_scoped,
        core=_ScopedCore(),
    ))
    assert res_scoped["success"] is True
    assert res_scoped["source"] == "scoped_recall"
    assert res_scoped["scope_bound"] is True
    assert forwarded_args[-1] == {
        "query": "hello",
        "category": "decision",
        "limit": 4,
        "project_id": "proj-a",
        "agent_id": "ag-1",
        "session_id": "sess-99",
        "include_scopes": ["project", "session"],
    }
    assert len(seen_calls) == 1
    assert seen_calls[0][0] == "hello"
    assert seen_calls[0][1] == "decision"
    assert seen_calls[0][2] == 4
    assert seen_calls[0][3].project_id == "proj-a"
    assert seen_calls[0][3].agent_id == "ag-1"
    assert seen_calls[0][3].session_id == "sess-99"

    # Unscoped call without scope keys must not inject None scope keys and
    # must reach the exact same TopicRecall path as direct handle_v3_search.
    called_unscoped: list[str] = []
    monkeypatch.setattr(
        tr_mod,
        "TopicRecall",
        lambda *a, **k: SimpleNamespace(
            match=lambda q, top_k=10: called_unscoped.append(q)
            or [(0.9, {"id": "t1", "title": "T1", "summary": "S", "body": "B"})]
        ),
    )
    unscoped_cfg = from_legacy_dict(
        {"storage": {"embed": {"endpoint": "http://127.0.0.1:9999/v1/embeddings", "model": "bge-m3"}}}
    )
    res_get_u = json.loads(handle_v3_get(
        {"target": "search", "query": "hello"},
        effective_config=unscoped_cfg,
    ))
    res_direct_u = json.loads(real_handle_v3_search(
        {"query": "hello"},
        effective_config=unscoped_cfg,
    ))
    assert forwarded_args[-1] == {"query": "hello", "category": None, "limit": 10}
    for scope_key in ("project_id", "agent_id", "session_id", "include_scopes"):
        assert scope_key not in forwarded_args[-1]
    assert res_get_u == res_direct_u
    assert res_get_u["success"] is True and res_get_u["source"] == "v2_topic"
    assert called_unscoped == ["hello", "hello"]


def test_v3_get_handoff_target_and_scope_refusal():
    assert "handoff" in V3_GET_SCHEMA["parameters"]["properties"]["target"]["enum"]
    assert V3_GET_SCHEMA["parameters"]["required"] == ["target"]

    seen = []

    class _Core:
        config = {"body": {"project_id": "proj-alpha", "agent_id": "hermes-1"}}
        _active_session_id = "sess-active"

        def get_task_handoff(self, task_id="", session_id="", parent_session_id="", read_context=None):
            seen.append((task_id, session_id, parent_session_id, read_context))
            return {
                "success": True,
                "handoff": {"task_id": task_id, "project_id": read_context.project_id},
                "block": f"[任务接手摘要] {task_id}",
            }

    ok = json.loads(handle_v3_get(
        {"target": "handoff", "task_id": "task:42"},
        core=_Core(),
    ))
    assert ok["success"] is True
    assert ok["handoff"]["project_id"] == "proj-alpha"
    assert seen[0][1] == "sess-active"

    denied = json.loads(handle_v3_get(
        {"target": "handoff", "task_id": "task:42", "project_id": "proj-other"},
        core=_Core(),
    ))
    assert denied["success"] is False
    assert denied["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT


def test_v3_health_exposes_scope_and_crl_checks(tmp_path: Path):
    get_crl_telemetry().reset()
    cfg_unscoped = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "storage": {"pg": None},
        "prefetch": {"crl_mode": "event_driven", "crl_shadow_only": True},
    })
    res_u = json.loads(handle_v3_health({}, effective_config=cfg_unscoped))
    assert res_u["checks"]["scope"]["mode"] == "unscoped"
    assert res_u["checks"]["scope"]["e1_paused_by_scope"] is False
    assert res_u["checks"]["crl"]["mode"] == "event_driven"
    assert res_u["checks"]["crl"]["shadow_only"] is True

    cfg_scoped = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "storage": {"pg": None},
        "body": {"project_id": "proj-a", "agent_id": "ag-1", "default_scope": "project"},
        "prefetch": {"scoped_qa_recall": True, "crl_shadow_only": True},
    })
    res_s = json.loads(handle_v3_health({}, effective_config=cfg_scoped))
    assert res_s["checks"]["scope"]["mode"] == "scoped"
    assert res_s["checks"]["scope"]["project_id"] == "proj-a"
    assert res_s["checks"]["scope"]["default_scope"] == "project"
    assert res_s["checks"]["scope"]["scoped_qa_recall"] is True
    assert res_s["checks"]["scope"]["e1_paused_by_scope"] is True
