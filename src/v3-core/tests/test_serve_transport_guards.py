# -*- coding: utf-8 -*-
"""Offline loopback tests for Host and Origin transport guards in v3core.serve."""
from __future__ import annotations

import json
import socket
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from v3core import serve


class _FakeCore:
    def __init__(self, base_path: Path):
        self._base_path = base_path
        self.config = {"mode": "local", "basePath": str(base_path), "storage": {"pg": None}}
        self.pg = None
        self.pg_pool = None

    def _get_base_path(self) -> Path:
        return self._base_path

    def prefetch_to_context_block(self, query: str, session_id: str = "", **opts) -> str:
        return f"block:{query}"

    def get_latest_session_checkpoint(self, session_id: str, **kwargs):
        return {"checkpoint_id": "cp_1", "session_id": session_id, "goal": "secret-goal"}

    def get_task_handoff(self, **kwargs):
        return {"handoff": {"goal": "secret-handoff"}, "block": "goal: secret-handoff"}


def _raw_http_req(
    port: int,
    method: str,
    path: str,
    header_lines: list[str],
    body: str = "",
) -> tuple[int, dict[str, str], str]:
    body_bytes = body.encode("utf-8")
    lines = [f"{method} {path} HTTP/1.1"]
    lines.extend(header_lines)
    if body_bytes and not any(h.lower().startswith("content-length:") for h in header_lines):
        lines.append(f"Content-Length: {len(body_bytes)}")
    lines.append("Connection: close")
    req = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body_bytes

    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(req)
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
    headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip()] = v.strip()
    return status, headers, resp_body.decode("utf-8", errors="replace")


def _start_bridge(tmp_path: Path, *, bind_host: str = "127.0.0.1"):
    core = _FakeCore(tmp_path)
    handler_cls = serve.build_handler(core, {}, bind_host=bind_host)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port


def test_has_disallowed_origin_inspects_all_values():
    assert serve._has_disallowed_origin(None) is False
    assert serve._has_disallowed_origin({}) is False
    assert serve._has_disallowed_origin({"Origin": ""}) is False
    assert serve._has_disallowed_origin({"Origin": "   "}) is False
    assert serve._has_disallowed_origin({"Origin": "https://evil.example"}) is True
    assert serve._has_disallowed_origin({"origin": ["", "https://evil.example"]}) is True
    assert serve._has_disallowed_origin({"Origin": ["   ", ""]}) is False


def test_valid_loopback_hosts_succeed_on_get_and_post(tmp_path: Path):
    server, port = _start_bridge(tmp_path, bind_host="127.0.0.1")
    prefetch_body = json.dumps({"query": "hello", "session_id": "s1"})
    try:
        for valid_host in (
            f"127.0.0.1:{port}",
            f"localhost:{port}",
            f"[::1]:{port}",
            "127.0.0.1",
            "localhost",
            "[::1]",
        ):
            st, _, data = _raw_http_req(port, "GET", "/health", [f"Host: {valid_host}"])
            assert st == 200, valid_host
            assert json.loads(data)["ok"] is True

            st, _, data = _raw_http_req(
                port,
                "POST",
                "/prefetch",
                [f"Host: {valid_host}", "Content-Type: application/json"],
                prefetch_body,
            )
            assert st == 200, valid_host
            assert json.loads(data) == {"ok": True, "block": "block:hello"}
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(
    "path",
    [
        "/health",
        "/status",
        "/",
        "/checkpoints?session_id=s1",
        "/handoff?session_id=s1",
    ],
)
def test_get_routes_reject_missing_malformed_non_loopback_and_duplicate_host(tmp_path: Path, path: str):
    server, port = _start_bridge(tmp_path, bind_host="127.0.0.1")
    try:
        # Missing Host header -> 403
        st, _, data = _raw_http_req(port, "GET", path, [])
        assert st == 403
        assert json.loads(data)["ok"] is False
        assert "secret-" not in data

        # Empty, non-loopback, and malformed Host headers -> 403
        for bad_host in (
            "",
            "evil.example",
            f"evil.example:{port}",
            "[::1].evil.com",
            "localhost:evil.com",
            "127.0.0.1:99999",
        ):
            st, _, data = _raw_http_req(port, "GET", path, [f"Host: {bad_host}"])
            assert st == 403, (path, bad_host)
            assert json.loads(data)["ok"] is False
            assert "secret-" not in data

        # Duplicate Host headers (valid + evil, valid + valid) -> 403
        for dup_hosts in (
            [f"Host: 127.0.0.1:{port}", "Host: evil.example"],
            [f"Host: 127.0.0.1:{port}", f"Host: localhost:{port}"],
        ):
            st, _, data = _raw_http_req(port, "GET", path, dup_hosts)
            assert st == 403, (path, dup_hosts)
            assert json.loads(data)["error"] == "duplicate Host header"
            assert "secret-" not in data
    finally:
        server.shutdown()
        server.server_close()


def test_post_routes_reject_missing_malformed_non_loopback_and_duplicate_host(tmp_path: Path):
    server, port = _start_bridge(tmp_path, bind_host="127.0.0.1")
    body = json.dumps({"query": "hello", "session_id": "s1"})
    try:
        # Missing Host header -> 403 (even before Content-Type check)
        st, _, data = _raw_http_req(
            port,
            "POST",
            "/prefetch",
            ["Content-Type: text/plain"],
            body,
        )
        assert st == 403
        assert json.loads(data)["error"] == "disallowed Host header"

        # Non-loopback and malformed Host headers -> 403
        for bad_host in ("", "evil.example", f"evil.example:{port}", "[::1].evil.com", "localhost:evil.com"):
            st, _, data = _raw_http_req(
                port,
                "POST",
                "/prefetch",
                [f"Host: {bad_host}", "Content-Type: application/json"],
                body,
            )
            assert st == 403, bad_host
            assert json.loads(data)["error"] == "disallowed Host header"

        # Duplicate Host headers -> 403
        for dup_hosts in (
            [f"Host: 127.0.0.1:{port}", "Host: evil.example", "Content-Type: application/json"],
            [f"Host: 127.0.0.1:{port}", f"Host: localhost:{port}", "Content-Type: application/json"],
        ):
            st, _, data = _raw_http_req(port, "POST", "/prefetch", dup_hosts, body)
            assert st == 403, dup_hosts
            assert json.loads(data)["error"] == "duplicate Host header"
    finally:
        server.shutdown()
        server.server_close()


def test_single_and_duplicate_origin_headers_rejected_on_get_and_post(tmp_path: Path):
    server, port = _start_bridge(tmp_path, bind_host="127.0.0.1")
    body = json.dumps({"query": "hello", "session_id": "s1"})
    try:
        origin_cases = (
            ["Origin: https://evil.example"],
            ["Origin: ", "Origin: https://evil.example"],
            ["Origin: https://a.example", "Origin: https://b.example"],
        )
        for origin_headers in origin_cases:
            for get_path in ("/health", "/checkpoints?session_id=s1", "/handoff?session_id=s1"):
                st, _, data = _raw_http_req(
                    port,
                    "GET",
                    get_path,
                    [f"Host: 127.0.0.1:{port}", *origin_headers],
                )
                assert st == 403, (get_path, origin_headers)
                assert json.loads(data)["error"] == "cross-origin requests are not allowed"
                assert "secret-" not in data

            st, _, data = _raw_http_req(
                port,
                "POST",
                "/prefetch",
                [f"Host: 127.0.0.1:{port}", "Content-Type: application/json", *origin_headers],
                body,
            )
            assert st == 403, origin_headers
            assert json.loads(data)["error"] == "cross-origin requests are not allowed"
    finally:
        server.shutdown()
        server.server_close()


def test_non_loopback_bind_host_allows_remote_host_but_blocks_origin_and_duplicate_host(tmp_path: Path):
    server, port = _start_bridge(tmp_path, bind_host="0.0.0.0")
    body = json.dumps({"query": "hello", "session_id": "s1"})
    try:
        # Non-loopback Host allowed when bind_host is 0.0.0.0
        st, _, data = _raw_http_req(port, "GET", "/health", [f"Host: bridge.internal:{port}"])
        assert st == 200
        assert json.loads(data)["ok"] is True

        st, _, data = _raw_http_req(
            port,
            "POST",
            "/prefetch",
            [f"Host: bridge.internal:{port}", "Content-Type: application/json"],
            body,
        )
        assert st == 200
        assert json.loads(data) == {"ok": True, "block": "block:hello"}

        # Duplicate Host still rejected with 403
        st, _, data = _raw_http_req(
            port,
            "GET",
            "/health",
            [f"Host: bridge.internal:{port}", "Host: other.internal"],
        )
        assert st == 403
        assert json.loads(data)["error"] == "duplicate Host header"

        # Single and duplicate Origin still rejected with 403 on GET and POST
        for origin_headers in (
            ["Origin: https://evil.example"],
            ["Origin: ", "Origin: https://evil.example"],
        ):
            st, _, data = _raw_http_req(
                port,
                "GET",
                "/health",
                [f"Host: bridge.internal:{port}", *origin_headers],
            )
            assert st == 403
            assert json.loads(data)["error"] == "cross-origin requests are not allowed"

            st, _, data = _raw_http_req(
                port,
                "POST",
                "/prefetch",
                [f"Host: bridge.internal:{port}", "Content-Type: application/json", *origin_headers],
                body,
            )
            assert st == 403
            assert json.loads(data)["error"] == "cross-origin requests are not allowed"
    finally:
        server.shutdown()
        server.server_close()


def test_in_process_handler_without_headers_fails_closed_with_403(tmp_path: Path):
    core = _FakeCore(tmp_path)
    handler_cls = serve.build_handler(core, {})
    assert handler_cls.bind_host == "127.0.0.1"

    handler = object.__new__(handler_cls)
    handler.path = "/health"
    responses: list[tuple[int, dict]] = []
    handler._send_json = lambda code, payload: responses.append((code, payload))

    handler.do_GET()
    assert responses == [(403, {"ok": False, "error": "disallowed Host header"})]

    responses.clear()
    handler.path = "/prefetch"
    handler.do_POST()
    assert responses == [(403, {"ok": False, "error": "disallowed Host header"})]
