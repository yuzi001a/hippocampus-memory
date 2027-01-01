# -*- coding: utf-8 -*-
"""Offline loopback tests for v4.26.1 Streamable HTTP MCP gateway transport."""
from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
if str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))

from v3core import mcp_http  # noqa: E402
from v3core.__main__ import main as cli_main  # noqa: E402
from v3core.mcp_gateway import (  # noqa: E402
    ERR_ECHO_RECAPTURE_REJECTED,
    ERR_PERMISSION_DENIED,
    MCP_TOOL_NAMES,
    contains_anti_echo_envelope,
)
from v3core.mcp_http import (  # noqa: E402
    MCPTokenRegistry,
    build_mcp_http_handler,
)


class _FakeCardResult:
    def __init__(self, *, success=True, source_id="mem_http_1"):
        self.success = success
        self.durable = success
        self.durable_store = "explicit_memories"
        self.status = "DURABLE_COMMITTED" if success else "DURABLE_FAILED"
        self.source_id = source_id
        self.card = {"memory_id": source_id}
        self.warnings = []
        self.error = ""


class _FakeCore:
    def __init__(self, config=None):
        self.config = config or {}
        self._config = self.config
        self._pg_pool = object()
        self._pg = None
        self.store_calls = []

    def prefetch(self, query, limit=5, **kwargs):
        return [{"source_id": "qa_http_1", "title": "HTTP", "content": "Streamable HTTP fact"}]

    def store_card(self, category, title, content, **kwargs):
        self.store_calls.append((category, title, content, kwargs))
        return _FakeCardResult()

    def save_session_checkpoint(self, session_id, **kwargs):
        return {"success": True, "checkpoint_id": "cp_http_1", "session_id": session_id}

    def get_latest_session_checkpoint(self, session_id, **kwargs):
        return None

    def get_task_handoff(self, **kwargs):
        return {"success": True, "handoff": {"goal": "http"}, "block": "goal: http"}


def _http_req(port: int, method: str, path: str, body: dict | list | str | None = None, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        hdrs = dict(headers or {})
        raw: bytes | None = None
        if body is not None:
            if isinstance(body, str):
                raw = body.encode("utf-8")
            else:
                raw = json.dumps(body).encode("utf-8")
                hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read().decode("utf-8")
        return resp.status, dict(resp.getheaders()), data
    finally:
        conn.close()


def test_token_registry_loading_and_validation(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TEST_HTTP_TOK_1", "secret-alpha-123")
    tokens_json = tmp_path / "tokens.json"
    tokens_json.write_text(
        json.dumps({
            "tokens": [
                {
                    "token_id": "codex_a",
                    "token_env": "TEST_HTTP_TOK_1",
                    "harness": "codex",
                    "machine_id": "m1",
                    "project_id": "proj_a",
                    "permission_tier": "scoped_write",
                },
                {
                    "token_id": "agy_ro",
                    "token": "secret-ro-456",
                    "harness": "antigravity",
                    "machine_id": "m2",
                    "project_id": "proj_a",
                    "permission_tier": "read_only",
                },
            ]
        }),
        encoding="utf-8",
    )

    reg = MCPTokenRegistry.load_from_file(tokens_json, config={})
    assert reg.token_count == 2
    e1 = reg.authenticate("secret-alpha-123")
    assert e1 is not None
    assert e1.token_id == "codex_a"
    assert e1.identity.body_id == "codex@m1"
    assert e1.identity.permission_tier == "scoped_write"
    assert reg.authenticate("wrong-token") is None

    # Duplicate token secret rejected
    with pytest.raises(ValueError, match="duplicate token secret"):
        MCPTokenRegistry.from_definitions(
            [
                {"token_id": "t1", "token": "same"},
                {"token_id": "t2", "token": "same"},
            ],
            config={},
        )

    # Profile project_id conflict rejected
    with pytest.raises(ValueError, match="conflicts with active profile project_id"):
        MCPTokenRegistry.from_single_token(
            "tok-1",
            config={"body": {"project_id": "pinned_proj"}},
            project_id="other_proj",
        )


def test_streamable_http_security_and_jsonrpc_lifecycle():
    core = _FakeCore()
    reg = MCPTokenRegistry.from_definitions(
        [
            {
                "token_id": "sw_client",
                "token": "tok-sw-secret",
                "harness": "codex",
                "machine_id": "m1",
                "project_id": "proj_a",
                "permission_tier": "scoped_write",
            },
            {
                "token_id": "ro_client",
                "token": "tok-ro-secret",
                "harness": "antigravity",
                "machine_id": "m2",
                "project_id": "proj_a",
                "permission_tier": "read_only",
            },
        ],
        config={},
    )
    handler_cls = build_mcp_http_handler(core, reg, bind_host="127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        # 1) /health is sanitized (no raw secrets)
        st, _, data = _http_req(port, "GET", "/health")
        assert st == 200
        assert "tok-sw-secret" not in data
        assert "tok-ro-secret" not in data
        health = json.loads(data)
        assert health["ok"] is True
        assert health["transport"] == "streamable_http"
        assert health["token_count"] == 2

        # 2) GET /mcp -> 405
        st, _, _ = _http_req(port, "GET", "/mcp")
        assert st == 405

        # 3) Missing / invalid Bearer -> 401
        st, _, _ = _http_req(port, "POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"})
        assert st == 401
        st, _, _ = _http_req(
            port, "POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Authorization": "Bearer bad-secret"},
        )
        assert st == 401

        # 4) Browser Origin -> 403, non-loopback Host -> 403, bad Content-Type -> 415
        st, _, _ = _http_req(
            port, "POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Authorization": "Bearer tok-sw-secret", "Origin": "https://evil.example"},
        )
        assert st == 403
        st, _, _ = _http_req(
            port, "POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Authorization": "Bearer tok-sw-secret", "Host": "evil.example:39091"},
        )
        assert st == 403
        st, _, _ = _http_req(
            port, "POST", "/mcp", "not json",
            headers={"Authorization": "Bearer tok-sw-secret", "Content-Type": "text/plain"},
        )
        assert st == 415

        # 5) Conflicting X-Hippocampus-Project header -> 403
        st, _, _ = _http_req(
            port, "POST", "/mcp", {"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"Authorization": "Bearer tok-sw-secret", "X-Hippocampus-Project": "other_proj"},
        )
        assert st == 403

        # 6) Full initialize -> notifications/initialized -> tools/list -> tools/call lifecycle
        sw_hdrs = {"Authorization": "Bearer tok-sw-secret"}
        st, resp_hdrs, data = _http_req(
            port, "POST", "/mcp",
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            headers=sw_hdrs,
        )
        assert st == 200
        mcp_sid = resp_hdrs.get("Mcp-Session-Id") or resp_hdrs.get("mcp-session-id")
        assert mcp_sid and mcp_sid.startswith("mcp_")
        sw_hdrs["Mcp-Session-Id"] = mcp_sid

        st, _, data = _http_req(
            port, "POST", "/mcp",
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=sw_hdrs,
        )
        assert st == 202
        assert data == ""

        st, _, data = _http_req(
            port, "POST", "/mcp",
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            headers=sw_hdrs,
        )
        assert st == 200
        sw_tools = [x["name"] for x in json.loads(data)["result"]["tools"]]
        assert tuple(sw_tools) == MCP_TOOL_NAMES

        # Recall returns anti-echo envelope
        st, _, data = _http_req(
            port, "POST", "/mcp",
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "memory_recall", "arguments": {"query": "HTTP"}}},
            headers=sw_hdrs,
        )
        assert st == 200
        call_res = json.loads(data)["result"]
        assert call_res["isError"] is False
        rec_payload = json.loads(call_res["content"][0]["text"])
        assert contains_anti_echo_envelope(rec_payload["envelope_text"])

        # Feeding recalled envelope back into memory_remember fails closed
        st, _, data = _http_req(
            port, "POST", "/mcp",
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "memory_remember", "arguments": {"category": "facts", "title": "Echo", "content": rec_payload["envelope_text"]}}},
            headers=sw_hdrs,
        )
        assert st == 200
        echo_call = json.loads(data)["result"]
        assert echo_call["isError"] is True
        assert json.loads(echo_call["content"][0]["text"])["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

        # 7) read_only client: tools/list omits write tools, tools/call refuses writes, cross-token session hijacking -> 403
        ro_hdrs = {"Authorization": "Bearer tok-ro-secret"}
        st, _, _ = _http_req(
            port, "POST", "/mcp",
            {"jsonrpc": "2.0", "id": 5, "method": "ping"},
            headers={**ro_hdrs, "Mcp-Session-Id": mcp_sid},
        )
        assert st == 403

        st, _, data = _http_req(
            port, "POST", "/mcp",
            {"jsonrpc": "2.0", "id": 6, "method": "tools/list"},
            headers=ro_hdrs,
        )
        assert st == 200
        ro_tools = [x["name"] for x in json.loads(data)["result"]["tools"]]
        assert "memory_remember" not in ro_tools
        assert "memory_correct" not in ro_tools
        assert "memory_recall" in ro_tools

        st, _, data = _http_req(
            port, "POST", "/mcp",
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "memory_remember", "arguments": {"category": "facts", "title": "T", "content": "C"}}},
            headers=ro_hdrs,
        )
        assert st == 200
        ro_call = json.loads(data)["result"]
        assert ro_call["isError"] is True
        assert json.loads(ro_call["content"][0]["text"])["error_code"] == ERR_PERMISSION_DENIED

        # 8) DELETE /mcp closes session; subsequent use returns 404
        st, _, _ = _http_req(port, "DELETE", "/mcp", headers={**ro_hdrs, "Mcp-Session-Id": mcp_sid})
        assert st == 403
        st, _, _ = _http_req(port, "DELETE", "/mcp", headers=sw_hdrs)
        assert st == 204
        st, _, _ = _http_req(
            port, "POST", "/mcp",
            {"jsonrpc": "2.0", "id": 8, "method": "ping"},
            headers=sw_hdrs,
        )
        assert st == 404
    finally:
        server.shutdown()
        server.server_close()


def test_cli_mcp_http_parser_forwards_flags(monkeypatch):
    captured = {}

    def _fake_run_mcp_http(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(mcp_http, "run_mcp_http", _fake_run_mcp_http)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "v3-core",
            "mcp",
            "--transport", "http",
            "--profile", "scoped_pilot",
            "--host", "127.0.0.1",
            "--port", "39095",
            "--tokens-file", "/tmp/tokens.yaml",
            "--token-env", "CUSTOM_TOK",
            "--harness", "codex",
            "--tier", "read_only",
            "--ready-json",
        ],
    )
    cli_main()
    assert captured["profile"] == "scoped_pilot"
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 39095
    assert captured["tokens_file"] == "/tmp/tokens.yaml"
    assert captured["token_env"] == "CUSTOM_TOK"
    assert captured["harness"] == "codex"
    assert captured["permission_tier"] == "read_only"
    assert captured["ready_json"] is True


def _raw_http_req(port: int, method: str, path: str, header_lines: list[str], body: str = "") -> tuple[int, dict[str, str], str]:
    body_bytes = body.encode("utf-8")
    lines = [f"{method} {path} HTTP/1.1"]
    lines.extend(header_lines)
    if body:
        lines.append(f"Content-Length: {len(body_bytes)}")
    lines.append("Connection: close")
    raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body_bytes
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(raw_req)
        chunks: list[bytes] = []
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            chunks.append(chunk)
    raw_resp = b"".join(chunks).decode("utf-8", errors="replace")
    head, _, resp_body = raw_resp.partition("\r\n\r\n")
    head_lines = head.split("\r\n")
    status_code = int(head_lines[0].split(" ", 2)[1])
    resp_headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status_code, resp_headers, resp_body


def test_host_and_port_validation_strict_loopback():
    # Valid loopback hosts & ports
    for valid_host in (
        "127.0.0.1",
        "127.0.0.1:39091",
        "localhost",
        "localhost:39091",
        "LOCALHOST:1",
        "[::1]",
        "[::1]:39091",
        "[::1]:65535",
    ):
        assert mcp_http._is_allowed_host(valid_host, "127.0.0.1") is True

    # Invalid suffixes, non-numeric / out-of-range ports, and empty Host on loopback
    for invalid_host in (
        "",
        "   ",
        "[::1].evil.com",
        "[::1]:evil",
        "[::1]:0",
        "[::1]:65536",
        "[::1]:",
        "[::1",
        "localhost:evil.com",
        "localhost:0",
        "localhost:65536",
        "localhost:",
        "localhost:80:90",
        "127.0.0.1:abc",
        "evil.example:39091",
    ):
        assert mcp_http._is_allowed_host(invalid_host, "127.0.0.1") is False
        assert mcp_http._is_allowed_host(invalid_host, "::1") is False

    # Non-loopback bind_host still skips loopback Host checks
    assert mcp_http._is_allowed_host("", "0.0.0.0") is True
    assert mcp_http._is_allowed_host("example.com:8443", "0.0.0.0") is True


def test_duplicate_and_empty_security_headers_rejected():
    core = _FakeCore()
    reg = MCPTokenRegistry.from_definitions(
        [
            {
                "token_id": "sw_client",
                "token": "tok-sw-secret",
                "harness": "codex",
                "machine_id": "m1",
                "project_id": "proj_a",
                "agent_id": "agent_a",
                "permission_tier": "scoped_write",
            },
        ],
        config={},
    )
    # Unit-test plain mapping fallback for _check_header_identity_conflicts
    identity = reg.entries[0].identity
    assert mcp_http._check_header_identity_conflicts({"X-Hippocampus-Project": "proj_a"}, identity) == ""
    assert "conflicts" in mcp_http._check_header_identity_conflicts(
        {"X-Hippocampus-Project": ["proj_a", "other_proj"]}, identity
    )
    assert "conflicts" in mcp_http._check_header_identity_conflicts(
        {"x-hippocampus-harness": ["codex", "claude"]}, identity
    )
    assert "conflicts" in mcp_http._check_header_identity_conflicts(
        {"X-Hippocampus-Agent": ["agent_a", "evil_agent"]}, identity
    )

    handler_cls = build_mcp_http_handler(
        core,
        reg,
        bind_host="127.0.0.1",
        allowed_origins=("https://allowed.example",),
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    ping_body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"})
    try:
        # Missing Host header -> 403
        st, _, _ = _raw_http_req(port, "GET", "/health", [])
        assert st == 403

        # Empty Host header -> 403
        st, _, _ = _raw_http_req(port, "GET", "/health", ["Host: "])
        assert st == 403

        # Spoofed IPv6 suffix / non-numeric port Host headers -> 403
        for bad_host in ("[::1].evil.com", "localhost:evil.com"):
            st, _, _ = _raw_http_req(port, "GET", "/health", [f"Host: {bad_host}"])
            assert st == 403

        # Duplicate Host headers -> 403
        st, _, _ = _raw_http_req(
            port,
            "GET",
            "/health",
            [f"Host: 127.0.0.1:{port}", "Host: evil.example"],
        )
        assert st == 403
        st, _, _ = _raw_http_req(
            port,
            "GET",
            "/health",
            [f"Host: 127.0.0.1:{port}", f"Host: localhost:{port}"],
        )
        assert st == 403

        # Duplicate Origin headers (allowlisted first, evil second; empty first, evil second) -> 403
        st, _, _ = _raw_http_req(
            port,
            "POST",
            "/mcp",
            [
                f"Host: 127.0.0.1:{port}",
                "Origin: https://allowed.example",
                "Origin: https://evil.example",
                "Authorization: Bearer tok-sw-secret",
                "Content-Type: application/json",
            ],
            ping_body,
        )
        assert st == 403
        st, _, _ = _raw_http_req(
            port,
            "POST",
            "/mcp",
            [
                f"Host: 127.0.0.1:{port}",
                "Origin: ",
                "Origin: https://evil.example",
                "Authorization: Bearer tok-sw-secret",
                "Content-Type: application/json",
            ],
            ping_body,
        )
        assert st == 403

        # Duplicate Authorization headers -> 401
        st, _, _ = _raw_http_req(
            port,
            "POST",
            "/mcp",
            [
                f"Host: 127.0.0.1:{port}",
                "Authorization: Bearer tok-sw-secret",
                "Authorization: Bearer other-secret",
                "Content-Type: application/json",
            ],
            ping_body,
        )
        assert st == 401

        # Duplicate X-Hippocampus-* headers (matching first, conflicting second) -> 403
        for hdr_name, good_val, bad_val in (
            ("X-Hippocampus-Project", "proj_a", "other_proj"),
            ("X-Hippocampus-Harness", "codex", "other_harness"),
            ("X-Hippocampus-Agent", "agent_a", "other_agent"),
        ):
            st, _, _ = _raw_http_req(
                port,
                "POST",
                "/mcp",
                [
                    f"Host: 127.0.0.1:{port}",
                    "Authorization: Bearer tok-sw-secret",
                    "Content-Type: application/json",
                    f"{hdr_name}: {good_val}",
                    f"{hdr_name}: {bad_val}",
                ],
                ping_body,
            )
            assert st == 403

        # Valid single headers still succeed
        st, _, data = _raw_http_req(
            port,
            "POST",
            "/mcp",
            [
                f"Host: 127.0.0.1:{port}",
                "Origin: https://allowed.example",
                "Authorization: Bearer tok-sw-secret",
                "Content-Type: application/json",
                "X-Hippocampus-Project: proj_a",
                "X-Hippocampus-Harness: codex",
                "X-Hippocampus-Agent: agent_a",
            ],
            ping_body,
        )
        assert st == 200
        assert json.loads(data)["result"] == {}
    finally:
        server.shutdown()
        server.server_close()


def test_session_quotas_isolation_and_read_at_capacity(monkeypatch):
    monkeypatch.setattr(mcp_http, "MAX_HTTP_SESSIONS", 4)
    monkeypatch.setattr(mcp_http, "MAX_HTTP_SESSIONS_PER_TOKEN", 2)

    core = _FakeCore()
    reg = MCPTokenRegistry.from_definitions(
        [
            {"token_id": "tok_a", "token": "secret-a", "harness": "codex", "machine_id": "m1", "project_id": "proj_a"},
            {"token_id": "tok_b", "token": "secret-b", "harness": "codex", "machine_id": "m2", "project_id": "proj_a"},
            {"token_id": "tok_c", "token": "secret-c", "harness": "codex", "machine_id": "m3", "project_id": "proj_a"},
        ],
        config={},
    )
    handler_cls = build_mcp_http_handler(core, reg, bind_host="127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    def _init(secret: str) -> tuple[int, str | None, str]:
        st, hdrs, body = _http_req(
            port,
            "POST",
            "/mcp",
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            headers={"Authorization": f"Bearer {secret}"},
        )
        sid = hdrs.get("Mcp-Session-Id") or hdrs.get("mcp-session-id")
        return st, sid, body

    def _ping(secret: str, sid: str) -> int:
        st, _, _ = _http_req(
            port,
            "POST",
            "/mcp",
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            headers={"Authorization": f"Bearer {secret}", "Mcp-Session-Id": sid},
        )
        return st

    try:
        # Fill global capacity (4) with tok_a (2) and tok_b (2)
        st, a1, _ = _init("secret-a")
        assert st == 200 and a1
        st, a2, _ = _init("secret-a")
        assert st == 200 and a2
        st, b1, _ = _init("secret-b")
        assert st == 200 and b1
        st, b2, _ = _init("secret-b")
        assert st == 200 and b2

        # /health at full capacity must NOT evict any active session
        st, _, data = _http_req(port, "GET", "/health")
        assert st == 200
        assert json.loads(data)["active_sessions"] == 4

        # Read calls (ping) at full capacity must NOT evict any active session (even oldest)
        assert _ping("secret-a", a1) == 200
        assert _ping("secret-a", a2) == 200
        assert _ping("secret-b", b1) == 200
        assert _ping("secret-b", b2) == 200

        # Refresh a1 so a2 is tok_a's oldest session, then initialize a3:
        # tok_a rolls over only its own oldest session (a2) and does not evict tok_b
        assert _ping("secret-a", a1) == 200
        st, a3, _ = _init("secret-a")
        assert st == 200 and a3
        assert _ping("secret-a", a2) == 404
        assert _ping("secret-a", a1) == 200
        assert _ping("secret-a", a3) == 200
        assert _ping("secret-b", b1) == 200
        assert _ping("secret-b", b2) == 200

        # tok_c cannot evict other tokens' active sessions when global capacity is full
        st, c1, _ = _init("secret-c")
        assert st in (429, 503)
        assert c1 is None

        # Existing sessions from tok_a and tok_b remain intact
        assert _ping("secret-a", a1) == 200
        assert _ping("secret-a", a3) == 200
        assert _ping("secret-b", b1) == 200
        assert _ping("secret-b", b2) == 200
    finally:
        server.shutdown()
        server.server_close()


def test_jsonrpc_batch_size_and_initialize_rejection():
    core = _FakeCore()
    reg = MCPTokenRegistry.from_single_token("tok-batch", config={}, harness="codex", project_id="proj_a")
    handler_cls = build_mcp_http_handler(core, reg, bind_host="127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    hdrs = {"Authorization": "Bearer tok-batch"}
    try:
        # Batch at exact limit succeeds
        ok_batch = [{"jsonrpc": "2.0", "id": i, "method": "ping"} for i in range(mcp_http.MAX_JSONRPC_BATCH_SIZE)]
        st, _, data = _http_req(port, "POST", "/mcp", ok_batch, headers=hdrs)
        assert st == 200
        assert len(json.loads(data)) == mcp_http.MAX_JSONRPC_BATCH_SIZE

        # Oversized batch rejected with HTTP 400 and JSON-RPC error -32600
        too_big = [{"jsonrpc": "2.0", "id": i, "method": "ping"} for i in range(mcp_http.MAX_JSONRPC_BATCH_SIZE + 1)]
        st, _, data = _http_req(port, "POST", "/mcp", too_big, headers=hdrs)
        assert st == 400
        assert json.loads(data)["error"]["code"] == -32600

        # initialize inside a batch (solo or mixed) rejected with HTTP 400 and -32600, creating no session
        for bad_batch in (
            [{"jsonrpc": "2.0", "id": 1, "method": "initialize"}],
            [
                {"jsonrpc": "2.0", "id": 1, "method": "ping"},
                {"jsonrpc": "2.0", "id": 2, "method": "initialize"},
            ],
        ):
            st, resp_hdrs, data = _http_req(port, "POST", "/mcp", bad_batch, headers=hdrs)
            assert st == 400
            assert json.loads(data)["error"]["code"] == -32600
            assert "Mcp-Session-Id" not in resp_hdrs
            assert "mcp-session-id" not in resp_hdrs

        st, _, health_data = _http_req(port, "GET", "/health")
        assert st == 200
        assert json.loads(health_data)["active_sessions"] == 0
    finally:
        server.shutdown()
        server.server_close()
