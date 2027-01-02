# -*- coding: utf-8 -*-
"""Shared local HTTP transport and unified bridge contract tests.

Covers:
  - Zero-dependency stdlib-only constraint on ``v3core.http_transport``
  - Shared ``BoundedLocalHTTPServer`` inheritance for both ``serve.py`` and ``mcp_http.py``
  - Staged Bearer authentication (``--token-env``, ``--tokens-file``, ``--require-auth``) in ``serve.py``
  - Optional session-to-token binding in ``serve.py``
  - Symmetric ``strict_unscoped_caller`` rejection on ``POST /events`` vs ``POST /prefetch``
  - Unified ``--ready-json`` schema in both ``serve.py`` and ``mcp_http.py``
  - Active request draining before ``core.shutdown()`` in ``mcp_http.py``
"""
from __future__ import annotations

import ast
import json
import logging
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

from v3core import __main__ as cli_main
from v3core import http_transport, mcp_http, serve
from v3core.bridge_contract import BRIDGE_PROTOCOL_VERSION
from v3core.mcp_http import BoundedMCPHTTPServer, MCPTokenRegistry


class _StubCore:
    def __init__(self, *, config: dict | None = None, slow_event: threading.Event | None = None) -> None:
        self.config = config if config is not None else {}
        self._config = self.config
        self.pg = None
        self.pg_pool = None
        self._slow_event = slow_event
        self.prefetch_entered = threading.Event()
        self.prefetch_finished_at: float | None = None
        self.shutdown_called = threading.Event()
        self.shutdown_at: float | None = None
        self.sync_calls: list[tuple[str, list[dict], str]] = []

    def initialize(self) -> None:
        pass

    def _get_base_path(self):
        return None

    def sync_turn(self, session_id, messages, host="legacy"):
        self.sync_calls.append((session_id, list(messages), host))
        events = {m["id"]: "accepted" for m in messages if m.get("id")}
        return {"events": events, "source_ids": {k: f"src-{k}" for k in events}}

    def prefetch_to_context_block(self, query: str, session_id: str = "", **opts) -> str:
        return f"block:{query}"

    def prefetch(self, query: str, limit: int = 5, **kwargs):
        self.prefetch_entered.set()
        if self._slow_event is not None:
            self._slow_event.wait(timeout=5.0)
        self.prefetch_finished_at = time.monotonic()
        return [{"source_id": "qa_1", "title": "T", "content": "C"}]

    def get_latest_session_checkpoint(self, session_id: str, **kwargs):
        return {"checkpoint_id": "cp_1", "session_id": session_id}

    def get_task_handoff(self, **kwargs):
        return {"handoff": {"goal": "g"}, "block": "b"}

    def shutdown(self, timeout: float | None = 1.0) -> None:
        self.shutdown_at = time.monotonic()
        self.shutdown_called.set()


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


def test_http_transport_uses_only_stdlib_modules():
    src_path = Path(http_transport.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    stdlib_names = set(sys.stdlib_module_names)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "http_transport must not depend on internal v3core modules"
            if node.module:
                imported.add(node.module.split(".", 1)[0])
    non_stdlib = imported - stdlib_names
    assert not non_stdlib, f"http_transport imported non-stdlib modules: {sorted(non_stdlib)}"


def test_both_servers_subclass_bounded_local_http_server_and_keep_protocol_version():
    assert issubclass(serve._BoundedThreadingHTTPServer, http_transport.BoundedLocalHTTPServer)
    assert issubclass(BoundedMCPHTTPServer, http_transport.BoundedLocalHTTPServer)
    assert BRIDGE_PROTOCOL_VERSION == "b01.1"


def test_serve_unscoped_profile_rejects_client_project_and_agent_on_events_matching_prefetch():
    core = _StubCore(config={})
    handler_cls = serve.build_handler(core, {})
    server = serve._BoundedThreadingHTTPServer(("127.0.0.1", 0), handler_cls, max_workers=4)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        # Unscoped POST /events with project_id -> 403
        st_ev_p, _, body_ev_p = _raw_http(
            port,
            "POST",
            "/events",
            body={
                "host": "pi",
                "session_id": "s1",
                "event_id": "e1",
                "role": "user",
                "content": "hello",
                "project_id": "proj-spoof",
            },
        )
        assert st_ev_p == 403
        assert body_ev_p["ok"] is False

        # Unscoped POST /events with agent_id -> 403
        st_ev_a, _, body_ev_a = _raw_http(
            port,
            "POST",
            "/events",
            body={
                "host": "pi",
                "session_id": "s1",
                "event_id": "e2",
                "role": "user",
                "content": "hello",
                "agent_id": "agent-spoof",
            },
        )
        assert st_ev_a == 403
        assert body_ev_a["ok"] is False
        assert core.sync_calls == []

        # Symmetric check: unscoped POST /prefetch with project_id / agent_id -> 403
        st_pf_p, _, body_pf_p = _raw_http(
            port,
            "POST",
            "/prefetch",
            body={"query": "hello", "session_id": "s1", "project_id": "proj-spoof"},
        )
        assert st_pf_p == 403
        assert body_pf_p["ok"] is False

        st_pf_a, _, body_pf_a = _raw_http(
            port,
            "POST",
            "/prefetch",
            body={"query": "hello", "session_id": "s1", "agent_id": "agent-spoof"},
        )
        assert st_pf_a == 403
        assert body_pf_a["ok"] is False

        # Unscoped POST /events WITHOUT project_id/agent_id still succeeds
        st_ok, _, body_ok = _raw_http(
            port,
            "POST",
            "/events",
            body={
                "host": "pi",
                "session_id": "s1",
                "event_id": "e3",
                "role": "user",
                "content": "hello clean",
            },
        )
        assert st_ok == 200
        assert body_ok["ok"] is True
    finally:
        server.shutdown()
        server.server_close()
        server.drain_active_requests(timeout=0.5)
        t.join(timeout=2.0)


def test_serve_bearer_auth_and_session_binding_without_secret_leaks(tmp_path: Path, caplog):
    secret_a = "super-secret-serve-token-alpha-999"
    secret_b = "super-secret-serve-token-beta-888"
    tokens_file = tmp_path / "tokens.json"
    tokens_file.write_text(
        json.dumps({
            "tokens": [
                {"token_id": "tok_a", "token": secret_a, "permission_tier": "full", "allow_unscoped": True},
                {"token_id": "tok_b", "token": secret_b, "permission_tier": "full", "allow_unscoped": True},
            ]
        }),
        encoding="utf-8",
    )

    core = _StubCore(config={})
    registry = MCPTokenRegistry.load_from_file(tokens_file, config=core.config, profile="default")
    handler_cls = serve.build_handler(core, {}, registry=registry, require_auth=True)
    server = serve._BoundedThreadingHTTPServer(("127.0.0.1", 0), handler_cls, max_workers=4)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        with caplog.at_level(logging.INFO, logger="v3core.serve"):
            # Missing Authorization header -> 401 + WWW-Authenticate: Bearer on protected endpoints
            for method, path, body in (
                ("GET", "/status", None),
                ("GET", "/checkpoints?session_id=s1", None),
                ("GET", "/handoff?session_id=s1", None),
                ("POST", "/prefetch", {"query": "hi", "session_id": "s1"}),
                ("POST", "/events", {"host": "pi", "session_id": "s1", "event_id": "e1", "role": "user", "content": "hi"}),
            ):
                st, hdrs, payload = _raw_http(port, method, path, body=body)
                assert st == 401, (method, path)
                assert hdrs.get("www-authenticate") == "Bearer"
                assert payload["ok"] is False

            # Invalid Bearer token -> 401 + WWW-Authenticate: Bearer, never echoed
            bad_tok = "wrong-secret-token-should-not-appear"
            st_bad, hdrs_bad, body_bad = _raw_http(
                port,
                "POST",
                "/prefetch",
                headers=[f"Authorization: Bearer {bad_tok}"],
                body={"query": "hi", "session_id": "s1"},
            )
            assert st_bad == 401
            assert hdrs_bad.get("www-authenticate") == "Bearer"
            assert bad_tok not in json.dumps(body_bad)

            # Duplicate Authorization header -> 401
            st_dup, hdrs_dup, _ = _raw_http(
                port,
                "POST",
                "/prefetch",
                headers=[f"Authorization: Bearer {secret_a}", f"Authorization: Bearer {secret_b}"],
                body={"query": "hi", "session_id": "s1"},
            )
            assert st_dup == 401
            assert hdrs_dup.get("www-authenticate") == "Bearer"

            # Valid Bearer token with session binding -> 200
            st_ok, _, body_ok = _raw_http(
                port,
                "POST",
                "/prefetch",
                headers=[f"Authorization: Bearer {secret_a}", "Mcp-Session-Id: sess-bound-1"],
                body={"query": "hi", "session_id": "s1"},
            )
            assert st_ok == 200
            assert body_ok == {"ok": True, "block": "block:hi"}

            # Same token reusing bound session -> 200
            st_same, _, _ = _raw_http(
                port,
                "GET",
                "/status",
                headers=[f"Authorization: Bearer {secret_a}", "Mcp-Session-Id: sess-bound-1"],
            )
            assert st_same == 200

            # Different token reusing tok_a's bound session -> 403
            st_cross, _, body_cross = _raw_http(
                port,
                "POST",
                "/prefetch",
                headers=[f"Authorization: Bearer {secret_b}", "Mcp-Session-Id: sess-bound-1"],
                body={"query": "hi", "session_id": "s1"},
            )
            assert st_cross == 403
            assert body_cross["ok"] is False

            # Zero secret leakage in logs
            all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
            for secret in (secret_a, secret_b, bad_tok):
                assert secret not in all_logs
    finally:
        server.shutdown()
        server.server_close()
        server.drain_active_requests(timeout=0.5)
        t.join(timeout=2.0)


def test_serve_cli_forwards_auth_flags(monkeypatch):
    captured: dict = {}

    def _fake_serve(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(serve, "serve", _fake_serve)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "v3core",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--profile",
            "test-prof",
            "--token-env",
            "MY_SERVE_TOK",
            "--tokens-file",
            "/tmp/tokens.json",
            "--require-auth",
            "--ready-json",
        ],
    )
    cli_main.main()
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 0
    assert captured["profile"] == "test-prof"
    assert captured["token_env"] == "MY_SERVE_TOK"
    assert captured["tokens_file"] == "/tmp/tokens.json"
    assert captured["require_auth"] is True
    assert captured["ready_json"] is True


def test_serve_token_env_and_require_auth_startup_enforcement(monkeypatch):
    import v3core

    core = _StubCore(config={})
    monkeypatch.setattr(v3core, "V3Core", lambda profile="default": core)
    monkeypatch.delenv("MISSING_SERVE_TOKEN", raising=False)

    # --token-env pointing to empty/missing env var exits with code 2 and shuts down core
    with pytest.raises(SystemExit) as excinfo:
        serve.serve(host="127.0.0.1", port=0, profile="default", token_env="MISSING_SERVE_TOKEN")
    assert excinfo.value.code == 2
    assert core.shutdown_called.is_set()


def test_mcp_http_ready_json_includes_event_ready_and_drains_before_core_shutdown(monkeypatch, capsys):
    import v3core

    slow_gate = threading.Event()
    fake_core = _StubCore(config={}, slow_event=slow_gate)
    server_holder: dict[str, BoundedMCPHTTPServer] = {}
    server_ready = threading.Event()
    orig_bounded = mcp_http.BoundedMCPHTTPServer

    class _SpyMCPServer(orig_bounded):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            server_holder["server"] = self
            server_ready.set()

    monkeypatch.setattr(v3core, "V3Core", lambda profile="default": fake_core)
    monkeypatch.setattr(mcp_http, "BoundedMCPHTTPServer", _SpyMCPServer)
    monkeypatch.setenv("TEST_MCP_DRAIN_TOKEN", "mcp-drain-secret-123")

    response_holder: list[tuple[int, dict]] = []
    errors: list[Exception] = []

    def _driver():
        try:
            assert server_ready.wait(timeout=3.0)
            srv = server_holder["server"]
            port = srv.server_address[1]
            st, _, _ = _raw_http(port, "GET", "/health")
            assert st == 200

            def _call_slow_tool():
                code, _, data = _raw_http(
                    port,
                    "POST",
                    "/mcp",
                    headers=["Authorization: Bearer mcp-drain-secret-123"],
                    body={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "memory_recall", "arguments": {"query": "drain check"}},
                    },
                )
                response_holder.append((code, data))

            req_t = threading.Thread(target=_call_slow_tool, daemon=True)
            req_t.start()
            assert fake_core.prefetch_entered.wait(timeout=3.0)

            # Initiate shutdown while the MCP tool call is in-flight, then release it within drain window
            threading.Thread(target=srv.shutdown, daemon=True).start()
            time.sleep(0.15)
            slow_gate.set()
            req_t.join(timeout=3.0)
        except Exception as exc:
            slow_gate.set()
            errors.append(exc)

    driver = threading.Thread(target=_driver, daemon=True)
    driver.start()

    mcp_http.run_mcp_http(
        profile="test-mcp",
        host="127.0.0.1",
        port=0,
        token_env="TEST_MCP_DRAIN_TOKEN",
        harness="codex",
        project_id="proj_drain",
        ready_json=True,
        drain_timeout=1.5,
    )
    driver.join(timeout=3.0)

    assert not errors, f"driver errors: {errors}"
    out = capsys.readouterr().out.strip().splitlines()
    ready_lines = [json.loads(line) for line in out if line.strip().startswith("{")]
    assert ready_lines, f"expected ready-json line in stdout, got {out!r}"
    ready = ready_lines[0]
    assert ready["event"] == "ready"
    assert ready["ok"] is True
    assert ready["transport"] == "streamable_http"
    assert ready["host"] == "127.0.0.1"
    assert isinstance(ready["port"], int) and ready["port"] > 0
    assert isinstance(ready["pid"], int) and ready["pid"] > 0
    assert ready["endpoint"] == "/mcp"
    assert ready["profile"] == "test-mcp"
    assert ready["token_count"] == 1

    # Active MCP request finished BEFORE core.shutdown() ran
    assert len(response_holder) == 1
    assert response_holder[0][0] == 200
    assert fake_core.shutdown_called.is_set()
    assert fake_core.prefetch_finished_at is not None and fake_core.shutdown_at is not None
    assert fake_core.prefetch_finished_at <= fake_core.shutdown_at


def test_shared_body_reader_contract_and_socket_timeout_restoration():
    import io

    assert mcp_http._HTTPBodyError is http_transport.HTTPBodyError
    assert mcp_http.MAX_HTTP_BODY_BYTES == http_transport.MAX_HTTP_BODY_BYTES == 4 * 1024 * 1024

    class _FakeConn:
        def __init__(self, initial: float | None = 7.5) -> None:
            self.current = initial
            self.history: list[float | None] = []

        def gettimeout(self) -> float | None:
            return self.current

        def settimeout(self, val: float | None) -> None:
            self.current = val
            self.history.append(val)

    # 1) Valid fixed-length read restores original socket timeout in finally
    conn_ok = _FakeConn(7.5)
    body = http_transport.read_request_body(
        io.BytesIO(b'{"ok":true}'),
        {"Content-Length": "11"},
        connection=conn_ok,
        timeout=2.0,
    )
    assert body == b'{"ok":true}'
    assert conn_ok.current == 7.5
    assert conn_ok.history[-1] == 7.5

    # 2) Oversized body raises HTTPBodyError(413) and restores original socket timeout
    conn_413 = _FakeConn(None)
    with pytest.raises(http_transport.HTTPBodyError) as exc_413:
        http_transport.read_request_body(
            io.BytesIO(b""),
            {"Content-Length": str(http_transport.MAX_HTTP_BODY_BYTES + 1)},
            connection=conn_413,
            timeout=None,
        )
    assert exc_413.value.status == 413
    assert conn_413.current is None

    # 3) Incomplete body raises HTTPBodyError(400) and restores original socket timeout
    conn_400 = _FakeConn(5.0)
    with pytest.raises(http_transport.HTTPBodyError) as exc_400:
        http_transport.read_request_body(
            io.BytesIO(b"abc"),
            {"Content-Length": "10"},
            connection=conn_400,
            timeout=1.0,
        )
    assert exc_400.value.status == 400
    assert conn_400.current == 5.0
