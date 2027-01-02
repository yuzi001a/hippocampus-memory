# -*- coding: utf-8 -*-
"""Unit and integration tests for shared HTTP token identity & permission-tier authz.

Covers:
  - Header identity conflict checks (``X-Hippocampus-*`` and ``Mcp-Session-Id``)
  - Centralized ``permission_tier`` enforcement (``read_only``, ``scoped_write``, ``full``)
    across every authenticated ``GET`` and ``POST`` route in ``v3core.serve``
  - Scope validation, omitted-field filling, and fail-closed HTTP 403 on conflicts
    (including ``project_id``, ``agent_id``, ``session_id``, ``parent_session_id``,
    ``harness``/``host``, nested ``provenance``, and duplicate query parameters)
  - Token scope enforcement on unscoped server profiles (``core.config == {}``)
  - Body and query ``session_id`` binding through ``session_binder`` without headers
  - Unauthenticated local bridge compatibility & zero secret leakage in responses/logs
"""
from __future__ import annotations

import json
import logging
import socket
import threading
from pathlib import Path
from typing import Any

import pytest

from v3core import http_authz, serve
from v3core.config_model import from_legacy_dict
from v3core.mcp_gateway import MCPCallerIdentity
from v3core.mcp_http import MCPTokenRegistry


class _RecordingCore:
    """In-memory stub core recording all handler invocations for authz assertions."""

    def __init__(self, *, config: Any = None) -> None:
        self.config = {} if config is None else config
        self._config = self.config
        self.pg = None
        self.pg_pool = None
        self.sync_calls: list[tuple[str, list[dict], str]] = []
        self.prefetch_calls: list[dict[str, Any]] = []
        self.unscoped_prefetch_calls: list[tuple[str, str]] = []
        self.checkpoint_saves: list[dict[str, Any]] = []
        self.checkpoint_gets: list[dict[str, Any]] = []
        self.checkpoint_lists: list[dict[str, Any]] = []
        self.handoff_calls: list[dict[str, Any]] = []
        self.crl_calls: list[dict[str, Any]] = []

    def _get_base_path(self):
        return None

    def sync_turn(self, session_id: str, messages: list[dict], host: str = "legacy"):
        self.sync_calls.append((session_id, [dict(m) for m in messages], host))
        events = {m["id"]: "accepted" for m in messages if m.get("id")}
        return {"events": events, "source_ids": {k: f"src-{k}" for k in events}}

    def prefetch_to_context_block(self, query: str, session_id: str = "", **opts) -> str:
        self.unscoped_prefetch_calls.append((query, session_id))
        return f"unscoped:{query}"

    def prefetch(self, query: str, limit: int = 5, read_context=None, **opts):
        self.prefetch_calls.append({
            "query": query,
            "limit": limit,
            "read_context": read_context,
        })
        return [{"source_id": "qa_1", "title": "ScopedHit", "content": f"hit:{query}"}]

    def save_session_checkpoint(self, session_id: str, **kwargs):
        self.checkpoint_saves.append({"session_id": session_id, **kwargs})
        return {"success": True, "checkpoint_id": "cp_saved", "session_id": session_id}

    def get_latest_session_checkpoint(self, session_id: str, **kwargs):
        self.checkpoint_gets.append({"session_id": session_id, **kwargs})
        return {"checkpoint_id": "cp_latest", "session_id": session_id}

    def list_session_checkpoints(self, session_id: str, **kwargs):
        self.checkpoint_lists.append({"session_id": session_id, **kwargs})
        return [{"checkpoint_id": "cp_list_1", "session_id": session_id}]

    def get_task_handoff(self, **kwargs):
        self.handoff_calls.append(dict(kwargs))
        return {"handoff": {"goal": "ok"}, "block": "handoff-block"}

    def evaluate_crl_event(self, event, **kwargs):
        self.crl_calls.append({"kind": "event", "event": dict(event), **kwargs})
        return {"triggered": False, "reason": "ok"}

    def observe_tool_result(self, tool_name, tool_output, **kwargs):
        self.crl_calls.append({"kind": "tool", "tool_name": tool_name, **kwargs})
        return {"triggered": False, "reason": "ok"}


def _raw_http(
    port: int,
    method: str,
    path: str,
    *,
    headers: list[str] | None = None,
    body: dict | None = None,
) -> tuple[int, dict[str, str], dict]:
    body_bytes = json.dumps(body).encode("utf-8") if body is not None else b""
    hdr_lines = [f"{method} {path} HTTP/1.1", f"Host: 127.0.0.1:{port}"]
    if body is not None:
        hdr_lines.append("Content-Type: application/json")
        hdr_lines.append(f"Content-Length: {len(body_bytes)}")
    if headers:
        hdr_lines.extend(headers)
    hdr_lines.append("Connection: close")
    raw_req = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("utf-8") + body_bytes

    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
        sock.sendall(raw_req)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    raw = b"".join(chunks)
    head, _, resp_body = raw.partition(b"\r\n\r\n")
    head_lines = head.decode("iso-8859-1").split("\r\n")
    status = int(head_lines[0].split(" ", 2)[1])
    resp_headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    try:
        payload = json.loads(resp_body.decode("utf-8"))
    except Exception:
        payload = {"raw": resp_body.decode("utf-8", errors="replace")}
    return status, resp_headers, payload


@pytest.fixture()
def multi_token_server(tmp_path: Path, monkeypatch):
    """Spin up an unscoped-profile serve.py server with multi-tier Bearer tokens."""
    tokens = {
        "ro_a": "secret-ro-proj-a-111111",
        "sw_a": "secret-sw-proj-a-222222",
        "sw_b": "secret-sw-proj-b-333333",
        "full_a": "secret-full-proj-a-444444",
        "full_unscoped": "secret-full-unscoped-555555",
    }
    tokens_file = tmp_path / "tokens.json"
    tokens_file.write_text(
        json.dumps({
            "tokens": [
                {
                    "token_id": "tok_ro_a",
                    "token": tokens["ro_a"],
                    "permission_tier": "read_only",
                    "project_id": "proj-a",
                    "agent_id": "agent-a",
                    "session_id": "sess-a",
                    "harness": "dsh",
                },
                {
                    "token_id": "tok_sw_a",
                    "token": tokens["sw_a"],
                    "permission_tier": "scoped_write",
                    "project_id": "proj-a",
                    "agent_id": "agent-a",
                    "session_id": "sess-a",
                    "harness": "dsh",
                },
                {
                    "token_id": "tok_sw_b",
                    "token": tokens["sw_b"],
                    "permission_tier": "scoped_write",
                    "project_id": "proj-b",
                    "agent_id": "agent-b",
                    "harness": "pi",
                },
                {
                    "token_id": "tok_full_a",
                    "token": tokens["full_a"],
                    "permission_tier": "full",
                    "project_id": "proj-a",
                    "agent_id": "agent-a",
                    "session_id": "sess-full-a",
                    "harness": "dsh",
                },
                {
                    "token_id": "tok_full_unscoped",
                    "token": tokens["full_unscoped"],
                    "permission_tier": "full",
                    "allow_unscoped": True,
                    "harness": "mcp",
                },
            ]
        }),
        encoding="utf-8",
    )

    core = _RecordingCore(config={})
    msg_buffer: dict[str, list[dict]] = {}
    dispatched_tools: list[dict[str, Any]] = []

    def _spy_dispatch_tool(c, name, args, *, effective_config=None):
        dispatched_tools.append({
            "name": name,
            "args": dict(args),
            "effective_config": effective_config,
        })
        return json.dumps({"success": True, "tool": name, "args": args})

    monkeypatch.setattr(serve, "_dispatch_tool", _spy_dispatch_tool)

    registry = MCPTokenRegistry.load_from_file(tokens_file, config=core.config, profile="default")
    handler_cls = serve.build_handler(core, msg_buffer, registry=registry, require_auth=True)
    server = serve._BoundedThreadingHTTPServer(("127.0.0.1", 0), handler_cls, max_workers=8)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        yield {
            "port": port,
            "core": core,
            "msg_buffer": msg_buffer,
            "dispatched_tools": dispatched_tools,
            "tokens": tokens,
        }
    finally:
        server.shutdown()
        server.server_close()
        server.drain_active_requests(timeout=0.5)
        t.join(timeout=2.0)


# ── Unit tests for http_authz helpers ────────────────────────────────────────


def test_check_header_identity_conflicts_covers_all_headers():
    identity = MCPCallerIdentity(
        harness="dsh",
        machine_id="box1",
        project_id="proj-a",
        agent_id="agent-a",
        session_id="sess-a",
        permission_tier="read_only",
    )
    # Matching headers pass
    assert http_authz.check_header_identity_conflicts(
        {
            "X-Hippocampus-Project": "proj-a",
            "X-Hippocampus-Agent": "agent-a",
            "X-Hippocampus-Harness": "DSH",
            "X-Hippocampus-Session": "sess-a",
            "Mcp-Session-Id": "sess-a",
        },
        identity,
        check_mcp_session_id=True,
    ) == ""

    # Each conflicting header is rejected
    for hdr, val in (
        ("X-Hippocampus-Project", "proj-b"),
        ("X-Hippocampus-Agent", "agent-b"),
        ("X-Hippocampus-Harness", "pi"),
        ("X-Hippocampus-Session", "sess-b"),
        ("Mcp-Session-Id", "sess-b"),
    ):
        err = http_authz.check_header_identity_conflicts(
            {hdr: val},
            identity,
            check_mcp_session_id=True,
        )
        assert err, f"expected conflict for {hdr}={val}"

    # Mcp-Session-Id is ignored when check_mcp_session_id=False (mcp_http mode)
    assert http_authz.check_header_identity_conflicts(
        {"Mcp-Session-Id": "mcp_generated_uuid"},
        identity,
        check_mcp_session_id=False,
    ) == ""


def test_effective_config_for_identity_supports_dict_v3config_and_conflict():
    identity = MCPCallerIdentity(
        harness="dsh",
        machine_id="box1",
        project_id="proj-a",
        agent_id="agent-a",
        permission_tier="scoped_write",
    )

    # Dict overlay does not mutate original
    orig_dict = {"mode": "local"}
    eff_dict, err = http_authz.effective_config_for_identity(orig_dict, identity)
    assert err is None
    assert orig_dict == {"mode": "local"}
    assert eff_dict["body"]["project_id"] == "proj-a"
    assert eff_dict["body"]["agent_id"] == "agent-a"
    assert eff_dict["body"]["host"] == "dsh"

    # V3Config overlay preserves dataclass type without mutating original
    orig_cfg = from_legacy_dict({"mode": "local", "storage": {"pg": None}})
    eff_cfg, err_cfg = http_authz.effective_config_for_identity(orig_cfg, identity)
    assert err_cfg is None
    assert orig_cfg.body.project_id == ""
    assert eff_cfg.body.project_id == "proj-a"
    assert eff_cfg.body.agent_id == "agent-a"
    assert eff_cfg.body.host == "dsh"

    # Conflicting base profile fails closed with 403
    _, conflict_err = http_authz.effective_config_for_identity(
        {"body": {"project_id": "proj-other"}},
        identity,
    )
    assert conflict_err is not None
    assert conflict_err[0] == 403


# ── Integration tests: read_only token ───────────────────────────────────────


def test_read_only_token_blocked_on_all_mutating_routes_and_write_tools(multi_token_server, caplog):
    port = multi_token_server["port"]
    core = multi_token_server["core"]
    msg_buffer = multi_token_server["msg_buffer"]
    dispatched = multi_token_server["dispatched_tools"]
    tok_ro = multi_token_server["tokens"]["ro_a"]
    auth = [f"Authorization: Bearer {tok_ro}"]

    with caplog.at_level(logging.INFO, logger="v3core.serve"):
        # 1. POST /events -> 403, no buffer mutation, no sync_turn
        st, _, payload = _raw_http(
            port,
            "POST",
            "/events",
            headers=auth,
            body={"host": "dsh", "session_id": "sess-a", "event_id": "e1", "role": "user", "content": "hi"},
        )
        assert st == 403
        assert payload["ok"] is False
        assert payload["error_code"] == "PERMISSION_DENIED"
        assert msg_buffer == {}
        assert core.sync_calls == []

        # 2. POST /checkpoints -> 403, no save_session_checkpoint
        st, _, payload = _raw_http(
            port,
            "POST",
            "/checkpoints",
            headers=auth,
            body={"session_id": "sess-a", "goal": "blocked"},
        )
        assert st == 403
        assert payload["error_code"] == "PERMISSION_DENIED"
        assert core.checkpoint_saves == []

        # 3. POST /crl/evaluate -> 403, no evaluate_crl_event / observe_tool_result
        for crl_body in (
            {"session_id": "sess-a", "event_type": "EXPLICIT_MEMORY_CUE", "query": "test"},
            {"session_id": "sess-a", "tool_name": "bash", "tool_output": "error"},
        ):
            st, _, payload = _raw_http(port, "POST", "/crl/evaluate", headers=auth, body=crl_body)
            assert st == 403
            assert payload["error_code"] == "PERMISSION_DENIED"
        assert core.crl_calls == []

        # 4. POST /tool mutating/write/update/delete/rebuild/checkpoint/admin tools -> 403, _dispatch_tool never called
        for tool_name, tool_args in (
            ("v3_store", {"category": "facts", "title": "t", "content": "c"}),
            ("v3_add", {"category": "facts", "title": "t", "content": "c"}),
            ("hm_write", {"category": "facts", "title": "t", "content": "c"}),
            ("v3_update", {"action": "correct", "memory_id": "m1", "replacement_content": "new"}),
            ("v3_update", {"action": "rebuild", "correction_id": "c1"}),
            ("v3_delete", {"source_id": "s1", "yes": True}),
            ("v3_manage", {"action": "checkpoint", "session_id": "sess-a", "goal": "g"}),
            ("v3_manage", {"action": "checkpoint_delete", "checkpoint_id": "cp1"}),
            ("v3_manage", {"action": "crl_evaluate", "event_type": "X", "query": "q"}),
            ("v3_topic_correct", {"topic_id": "t1"}),
            ("hm_handbook_set", {"handbook_key": "k", "value": "v"}),
            ("v3_moc_sync", {}),
        ):
            st, _, payload = _raw_http(
                port,
                "POST",
                "/tool",
                headers=auth,
                body={"name": tool_name, "args": tool_args},
            )
            assert st == 403, (tool_name, tool_args)
            assert payload["ok"] is False
            assert payload["error_code"] == "PERMISSION_DENIED"
        assert dispatched == []

        # 5. Read-only endpoints & read tools SUCCEED within pinned scope (and fill omitted fields)
        st, _, _ = _raw_http(port, "GET", "/status", headers=auth)
        assert st == 200

        st, _, payload = _raw_http(port, "GET", "/checkpoints", headers=auth)
        assert st == 200
        assert payload["session_id"] == "sess-a"
        assert core.checkpoint_gets[-1]["project_id"] == "proj-a"
        assert core.checkpoint_gets[-1]["agent_id"] == "agent-a"

        st, _, _ = _raw_http(port, "GET", "/handoff", headers=auth)
        assert st == 200
        assert core.handoff_calls[-1]["session_id"] == "sess-a"
        assert core.handoff_calls[-1]["read_context"].project_id == "proj-a"
        assert core.handoff_calls[-1]["read_context"].agent_id == "agent-a"

        st, _, _ = _raw_http(port, "POST", "/prefetch", headers=auth, body={"query": "hello"})
        assert st == 200
        assert core.unscoped_prefetch_calls == []
        assert len(core.prefetch_calls) == 1
        rctx = core.prefetch_calls[0]["read_context"]
        assert rctx is not None
        assert rctx.project_id == "proj-a"
        assert rctx.agent_id == "agent-a"
        assert rctx.session_id == "sess-a"
        assert rctx.host == "dsh"

        st, _, _ = _raw_http(
            port,
            "POST",
            "/tool",
            headers=auth,
            body={"name": "v3_search", "args": {"query": "hello"}},
        )
        assert st == 200
        assert len(dispatched) == 1
        assert dispatched[0]["args"]["project_id"] == "proj-a"
        assert dispatched[0]["args"]["agent_id"] == "agent-a"
        assert dispatched[0]["args"]["session_id"] == "sess-a"

        # Zero secret leakage in logs
        all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert tok_ro not in all_logs


# ── Integration tests: cross-tenant scope & header conflict checks ───────────


def test_scoped_token_rejects_header_query_body_and_parent_session_conflicts(multi_token_server):
    port = multi_token_server["port"]
    core = multi_token_server["core"]
    dispatched = multi_token_server["dispatched_tools"]
    tok_sw = multi_token_server["tokens"]["sw_a"]
    auth = [f"Authorization: Bearer {tok_sw}"]

    # 1. Conflicting X-Hippocampus-* and Mcp-Session-Id headers -> 403 on GET and POST
    for bad_hdr in (
        "X-Hippocampus-Project: proj-b",
        "X-Hippocampus-Agent: agent-b",
        "X-Hippocampus-Harness: pi",
        "X-Hippocampus-Session: sess-b",
        "Mcp-Session-Id: sess-b",
    ):
        st_g, _, p_g = _raw_http(port, "GET", "/status", headers=[*auth, bad_hdr])
        assert st_g == 403, bad_hdr
        assert p_g["ok"] is False

        st_p, _, p_p = _raw_http(
            port,
            "POST",
            "/prefetch",
            headers=[*auth, bad_hdr],
            body={"query": "hi"},
        )
        assert st_p == 403, bad_hdr
        assert p_p["ok"] is False

    # 2. Query conflicts on GET /checkpoints and GET /handoff (including parent_session_id, wildcard *, duplicate params)
    for bad_path in (
        "/checkpoints?session_id=sess-b",
        "/checkpoints?session_id=*&limit=5",
        "/checkpoints?session_id=sess-a&parent_session_id=sess-b",
        "/checkpoints?session_id=sess-a&project_id=proj-b",
        "/checkpoints?session_id=sess-a&agent_id=agent-b",
        "/checkpoints?session_id=sess-a&harness=pi",
        "/checkpoints?session_id=sess-a&session_id=sess-b",
        "/handoff?session_id=sess-b",
        "/handoff?session_id=sess-a&parent_session_id=sess-b",
        "/handoff?project_id=proj-b",
        "/handoff?agent_id=agent-b",
    ):
        st, _, payload = _raw_http(port, "GET", bad_path, headers=auth)
        assert st == 403, bad_path
        assert payload["ok"] is False
    assert core.checkpoint_gets == []
    assert core.checkpoint_lists == []
    assert core.handoff_calls == []

    # 3. Body conflicts on POST /events, /prefetch, /tool, /crl/evaluate, /checkpoints
    for path, bad_body in (
        ("/events", {"host": "dsh", "session_id": "sess-b", "event_id": "e1", "role": "user", "content": "x"}),
        ("/events", {"host": "pi", "session_id": "sess-a", "event_id": "e1", "role": "user", "content": "x"}),
        ("/events", {"host": "dsh", "session_id": "sess-a", "project_id": "proj-b", "event_id": "e1", "role": "user", "content": "x"}),
        ("/events", {"host": "dsh", "session_id": "sess-a", "agent_id": "agent-b", "event_id": "e1", "role": "user", "content": "x"}),
        ("/prefetch", {"query": "hi", "session_id": "sess-b"}),
        ("/prefetch", {"query": "hi", "project_id": "proj-b"}),
        ("/prefetch", {"query": "hi", "agent_id": "agent-b"}),
        ("/tool", {"name": "v3_store", "args": {"category": "f", "title": "t", "content": "c", "project_id": "proj-b"}}),
        ("/tool", {"name": "v3_store", "args": {"category": "f", "title": "t", "content": "c", "agent_id": "agent-b"}}),
        ("/tool", {"name": "v3_store", "args": {"category": "f", "title": "t", "content": "c", "session_id": "sess-b"}}),
        ("/tool", {"name": "v3_store", "args": {"category": "f", "title": "t", "content": "c", "provenance": {"project_id": "proj-b"}}}),
        ("/crl/evaluate", {"session_id": "sess-b", "event_type": "CUE", "query": "q"}),
        ("/checkpoints", {"session_id": "sess-b", "goal": "g"}),
        ("/checkpoints", {"session_id": "sess-a", "parent_session_id": "sess-b", "goal": "g"}),
        ("/checkpoints", {"session_id": "sess-a", "project_id": "proj-b", "goal": "g"}),
    ):
        st, _, payload = _raw_http(port, "POST", path, headers=auth, body=bad_body)
        assert st == 403, (path, bad_body)
        assert payload["ok"] is False
    assert core.sync_calls == []
    assert core.prefetch_calls == []
    assert dispatched == []
    assert core.crl_calls == []
    assert core.checkpoint_saves == []


# ── Integration tests: scoped_write vs full permission tiers ─────────────────


def test_scoped_write_and_full_tiers_enforce_global_and_admin_boundaries(multi_token_server):
    port = multi_token_server["port"]
    core = multi_token_server["core"]
    dispatched = multi_token_server["dispatched_tools"]
    auth_sw = [f"Authorization: Bearer {multi_token_server['tokens']['sw_a']}"]
    auth_full = [f"Authorization: Bearer {multi_token_server['tokens']['full_a']}"]
    auth_unscoped = [f"Authorization: Bearer {multi_token_server['tokens']['full_unscoped']}"]

    # scoped_write: blocked on scope="global" writes across events, checkpoints, and tool
    for path, body in (
        ("/events", {"event_id": "e_g", "role": "user", "content": "hi", "scope": "global"}),
        ("/checkpoints", {"goal": "g", "scope": "global"}),
        ("/tool", {"name": "v3_store", "args": {"category": "f", "title": "t", "content": "c", "scope": "global"}}),
    ):
        st, _, payload = _raw_http(port, "POST", path, headers=auth_sw, body=body)
        assert st == 403, (path, body)
        assert payload["error_code"] == "PERMISSION_DENIED"

    # scoped_write: blocked on unscoped administrative tools/actions
    for tool_name, tool_args in (
        ("v3_update", {"action": "rebuild", "correction_id": "c1"}),
        ("v3_update", {"action": "organize", "organize_action": "apply"}),
        ("v3_update", {"action": "propagate", "correction_id": "c1"}),
        ("v3_manage", {"action": "import_seed", "memory_files": ["/tmp/x"]}),
        ("v3_manage", {"action": "import_full", "source": "md", "source_path": "/tmp/x"}),
        ("v3_moc_sync", {}),
        ("hm_handbook_set", {"handbook_key": "k", "value": "v"}),
        ("v2_topic_edit", {"topic_id": "t1"}),
    ):
        st, _, payload = _raw_http(
            port,
            "POST",
            "/tool",
            headers=auth_sw,
            body={"name": tool_name, "args": tool_args},
        )
        assert st == 403, (tool_name, tool_args)
        assert payload["error_code"] == "PERMISSION_DENIED"

    # scoped_write: succeeds on scoped POST /events, POST /checkpoints, POST /crl/evaluate, POST /tool
    # with omitted session_id / project_id / agent_id / host filled from token identity
    st, _, _ = _raw_http(
        port,
        "POST",
        "/events",
        headers=auth_sw,
        body={"event_id": "e_ok", "role": "user", "content": "hello"},
    )
    assert st == 200
    assert len(core.sync_calls) == 1
    sid, msgs, host = core.sync_calls[0]
    assert sid == "sess-a"
    assert host == "dsh"
    assert msgs[0]["_trusted_attribution"] == {
        "scope": "project",
        "project_id": "proj-a",
        "agent_id": "agent-a",
    }

    st, _, _ = _raw_http(port, "POST", "/checkpoints", headers=auth_sw, body={"goal": "save-me"})
    assert st == 200
    assert core.checkpoint_saves[-1]["session_id"] == "sess-a"
    assert core.checkpoint_saves[-1]["project_id"] == "proj-a"
    assert core.checkpoint_saves[-1]["agent_id"] == "agent-a"

    st, _, _ = _raw_http(
        port,
        "POST",
        "/crl/evaluate",
        headers=auth_sw,
        body={"event_type": "EXPLICIT_MEMORY_CUE", "query": "test"},
    )
    assert st == 200
    assert core.crl_calls[-1]["session_id"] == "sess-a"

    st, _, _ = _raw_http(
        port,
        "POST",
        "/tool",
        headers=auth_sw,
        body={"name": "v3_store", "args": {"category": "facts", "title": "t", "content": "c"}},
    )
    assert st == 200
    assert dispatched[-1]["args"]["project_id"] == "proj-a"
    assert dispatched[-1]["args"]["agent_id"] == "agent-a"
    assert dispatched[-1]["args"]["session_id"] == "sess-a"
    assert dispatched[-1]["args"]["scope"] == "project"

    # full token (scoped to proj-a): allowed to perform explicit scope="global" write on unscoped profile
    st, _, _ = _raw_http(
        port,
        "POST",
        "/tool",
        headers=auth_full,
        body={"name": "v3_store", "args": {"category": "facts", "title": "g", "content": "global", "scope": "global"}},
    )
    assert st == 200
    assert dispatched[-1]["args"]["scope"] == "global"
    assert dispatched[-1]["args"]["project_id"] == "proj-a"

    # full token (scoped to proj-a): STILL blocked when conflicting with pinned project_id
    st, _, _ = _raw_http(
        port,
        "POST",
        "/tool",
        headers=auth_full,
        body={"name": "v3_store", "args": {"category": "facts", "title": "g", "content": "bad", "project_id": "proj-b"}},
    )
    assert st == 403

    # full unscoped token: allowed on administrative tools
    st, _, _ = _raw_http(
        port,
        "POST",
        "/tool",
        headers=auth_unscoped,
        body={"name": "v3_update", "args": {"action": "rebuild", "correction_id": "c1"}},
    )
    assert st == 200


# ── Integration tests: body/query session_id binding via session_binder ──────


def test_body_and_query_session_id_bound_in_session_binder_without_headers(multi_token_server):
    port = multi_token_server["port"]
    auth_b = [f"Authorization: Bearer {multi_token_server['tokens']['sw_b']}"]
    auth_unscoped = [f"Authorization: Bearer {multi_token_server['tokens']['full_unscoped']}"]

    # Token B uses body session_id="sess-body-only" WITHOUT any session headers -> binds to tok_sw_b
    st, _, _ = _raw_http(
        port,
        "POST",
        "/prefetch",
        headers=auth_b,
        body={"query": "hello", "session_id": "sess-body-only"},
    )
    assert st == 200

    # Another token tries to use the same session_id via body OR query without headers -> 403
    st_body, _, p_body = _raw_http(
        port,
        "POST",
        "/prefetch",
        headers=auth_unscoped,
        body={"query": "hijack", "session_id": "sess-body-only"},
    )
    assert st_body == 403
    assert p_body["ok"] is False

    st_query, _, p_query = _raw_http(
        port,
        "GET",
        "/checkpoints?session_id=sess-body-only",
        headers=auth_unscoped,
    )
    assert st_query == 403
    assert p_query["ok"] is False

    # Same token B can reuse its own bound session via query without headers -> 200
    st_own, _, _ = _raw_http(
        port,
        "GET",
        "/checkpoints?session_id=sess-body-only",
        headers=auth_b,
    )
    assert st_own == 200

    # Health and root discovery remain unauthenticated
    st_h, _, _ = _raw_http(port, "GET", "/health")
    assert st_h == 200
    st_r, _, _ = _raw_http(port, "GET", "/")
    assert st_r == 200
