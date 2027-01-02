# -*- coding: utf-8 -*-
"""Regression tests for MCP HTTP hardening, stdio SIGTERM, and checkpoint read guards."""
from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
if str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))

from v3core import mcp_http, mcp_server  # noqa: E402
from v3core.mcp_gateway import (  # noqa: E402
    ERR_INTERNAL,
    MCPCallerIdentity,
    MCPGateway,
)
from v3core.mcp_http import (  # noqa: E402
    BoundedMCPHTTPServer,
    MCPTokenRegistry,
    build_mcp_http_handler,
)
from v3core.session_checkpoint import (  # noqa: E402
    SessionCheckpoint,
    list_checkpoints,
    save_checkpoint,
)


class _FakeCore:
    def __init__(self, config=None, *, slow_event: threading.Event | None = None, entered_cb=None):
        self.config = config or {}
        self._config = self.config
        self._pg_pool = None
        self._pg = None
        self._slow_event = slow_event
        self._entered_cb = entered_cb

    def prefetch(self, query, limit=5, **kwargs):
        if self._entered_cb is not None:
            self._entered_cb()
        if self._slow_event is not None:
            self._slow_event.wait(timeout=5.0)
        return [{"source_id": "qa_harden_1", "title": "Hardening", "content": "Recall hit preserved"}]

    def get_latest_session_checkpoint(self, session_id, **kwargs):
        return None


def _make_registry(token: str = "secret-harden-tok") -> MCPTokenRegistry:
    return MCPTokenRegistry.from_single_token(
        token,
        config={},
        harness="codex",
        machine_id="m1",
        project_id="proj_harden",
        permission_tier="scoped_write",
    )


def _read_raw_http_response(sock: socket.socket, timeout: float = 3.0) -> tuple[int, str, bytes]:
    sock.settimeout(timeout)
    chunks: list[bytes] = []
    while True:
        try:
            data = sock.recv(4096)
        except TimeoutError:
            break
        if not data:
            break
        chunks.append(data)
    raw = b"".join(chunks)
    assert b"\r\n\r\n" in raw, f"expected HTTP response headers, got {raw!r}"
    head, body = raw.split(b"\r\n\r\n", 1)
    status_line = head.split(b"\r\n", 1)[0].decode("latin-1")
    status = int(status_line.split(" ", 2)[1])
    return status, head.decode("latin-1"), body


def _start_bounded_server(
    core: _FakeCore,
    reg: MCPTokenRegistry,
    *,
    timeout: float = 5.0,
    max_workers: int = 8,
) -> tuple[BoundedMCPHTTPServer, int]:
    handler_cls = build_mcp_http_handler(core, reg, bind_host="127.0.0.1", timeout=timeout)
    server = BoundedMCPHTTPServer(("127.0.0.1", 0), handler_cls, max_workers=max_workers)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def test_handler_timeout_configuration_and_validation():
    core = _FakeCore()
    reg = _make_registry()
    default_cls = build_mcp_http_handler(core, reg)
    assert default_cls.timeout == mcp_http.DEFAULT_MCP_HTTP_TIMEOUT_S

    custom_cls = build_mcp_http_handler(core, reg, timeout=0.75)
    assert custom_cls.timeout == pytest.approx(0.75)

    with pytest.raises(ValueError):
        build_mcp_http_handler(core, reg, timeout=0)
    with pytest.raises(ValueError):
        build_mcp_http_handler(core, reg, timeout=-1.0)


def test_stalled_post_body_returns_408_and_closes_within_timeout():
    core = _FakeCore()
    reg = _make_registry("tok-408")
    server, port = _start_bounded_server(core, reg, timeout=0.25)
    try:
        t0 = time.monotonic()
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            req = (
                f"POST /mcp HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer tok-408\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: 100\r\n"
                f"\r\n"
                f"{{\"jsonrpc\":"
            ).encode("utf-8")
            sock.sendall(req)
            status, head, body = _read_raw_http_response(sock, timeout=3.0)
        elapsed = time.monotonic() - t0
        assert status == 408
        assert "connection: close" in head.lower()
        parsed = json.loads(body.decode("utf-8"))
        assert parsed["ok"] is False
        assert "timed out" in parsed["error"].lower()
        assert elapsed < 2.0
    finally:
        server.shutdown()
        server.server_close()


def test_trickle_post_body_hits_overall_deadline_with_408():
    core = _FakeCore()
    reg = _make_registry("tok-trickle")
    server, port = _start_bounded_server(core, reg, timeout=0.3)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            headers = (
                f"POST /mcp HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer tok-trickle\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: 80\r\n"
                f"\r\n"
            ).encode("utf-8")
            sock.sendall(headers)
            # Trickle 1 byte every 0.08s; overall 0.3s deadline should abort before 80 bytes arrive.
            for _ in range(10):
                try:
                    sock.sendall(b" ")
                except OSError:
                    break
                time.sleep(0.08)
            status, _head, body = _read_raw_http_response(sock, timeout=3.0)
        assert status == 408
        assert json.loads(body.decode("utf-8"))["ok"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_chunked_post_valid_jsonrpc_succeeds():
    core = _FakeCore()
    reg = _make_registry("tok-chunked")
    server, port = _start_bounded_server(core, reg, timeout=3.0)
    try:
        payload = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}).encode("utf-8")
        part1 = payload[:12]
        part2 = payload[12:]
        chunked_body = (
            f"{len(part1):x};ext=val\r\n".encode("ascii")
            + part1
            + b"\r\n"
            + f"{len(part2):X}\r\n".encode("ascii")
            + part2
            + b"\r\n"
            + b"0\r\nX-Trailer: ok\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            req = (
                f"POST /mcp HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer tok-chunked\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"\r\n"
            ).encode("utf-8") + chunked_body
            sock.sendall(req)
            status, _head, body = _read_raw_http_response(sock, timeout=3.0)
        assert status == 200
        resp = json.loads(body.decode("utf-8"))
        assert resp == {"jsonrpc": "2.0", "id": 7, "result": {}}
    finally:
        server.shutdown()
        server.server_close()


def test_chunked_oversized_aborts_early_with_413_and_smuggling_returns_400():
    core = _FakeCore()
    reg = _make_registry("tok-sec")
    server, port = _start_bounded_server(core, reg, timeout=3.0)
    try:
        # 1) Chunk header declaring size > MAX_HTTP_BODY_BYTES aborts immediately with 413
        oversize_hex = f"{mcp_http.MAX_HTTP_BODY_BYTES + 1:x}"
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            req = (
                f"POST /mcp HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer tok-sec\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"\r\n"
                f"{oversize_hex}\r\n"
            ).encode("utf-8")
            sock.sendall(req)
            status, _head, body = _read_raw_http_response(sock, timeout=3.0)
        assert status == 413
        assert json.loads(body.decode("utf-8"))["ok"] is False

        # 2) Both Transfer-Encoding and Content-Length -> HTTP 400 (anti-smuggling)
        raw_payload = b'{"jsonrpc":"2.0","id":1,"method":"ping"}'
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            req = (
                f"POST /mcp HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer tok-sec\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"Content-Length: {len(raw_payload)}\r\n"
                f"\r\n"
            ).encode("utf-8") + raw_payload
            sock.sendall(req)
            status, _head, body = _read_raw_http_response(sock, timeout=3.0)
        assert status == 400
        assert "conflicting" in json.loads(body.decode("utf-8"))["error"].lower()

        # 3) Unsupported Transfer-Encoding -> HTTP 400
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            req = (
                f"POST /mcp HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer tok-sec\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: gzip\r\n"
                f"\r\n"
            ).encode("utf-8")
            sock.sendall(req)
            status, _head, body = _read_raw_http_response(sock, timeout=3.0)
        assert status == 400

        # 4) Malformed chunk size -> HTTP 400
        with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
            req = (
                f"POST /mcp HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer tok-sec\r\n"
                f"Content-Type: application/json\r\n"
                f"Transfer-Encoding: chunked\r\n"
                f"\r\n"
                f"NOTHEX\r\n"
            ).encode("utf-8")
            sock.sendall(req)
            status, _head, body = _read_raw_http_response(sock, timeout=3.0)
        assert status == 400
    finally:
        server.shutdown()
        server.server_close()


def test_bounded_server_returns_503_when_saturated_and_recovers():
    release_event = threading.Event()
    entered_count = 0
    entered_lock = threading.Lock()
    both_entered = threading.Event()

    def _on_enter():
        nonlocal entered_count
        with entered_lock:
            entered_count += 1
            if entered_count >= 2:
                both_entered.set()

    core = _FakeCore(slow_event=release_event, entered_cb=_on_enter)
    reg = _make_registry("tok-cap")
    server, port = _start_bounded_server(core, reg, timeout=5.0, max_workers=2)
    assert server.daemon_threads is True
    assert server.max_workers == 2

    def _call_recall(results_list: list[int]) -> None:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            body = json.dumps({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "memory_recall", "arguments": {"query": "test"}},
            }).encode("utf-8")
            conn.request(
                "POST",
                "/mcp",
                body=body,
                headers={
                    "Authorization": "Bearer tok-cap",
                    "Content-Type": "application/json",
                },
            )
            resp = conn.getresponse()
            resp.read()
            results_list.append(resp.status)
        finally:
            conn.close()

    try:
        slow_statuses: list[int] = []
        t1 = threading.Thread(target=_call_recall, args=(slow_statuses,), daemon=True)
        t2 = threading.Thread(target=_call_recall, args=(slow_statuses,), daemon=True)
        t1.start()
        t2.start()
        assert both_entered.wait(timeout=3.0), "two workers did not enter concurrently"

        # 3rd concurrent request exceeds max_workers=2 -> immediate HTTP 503
        conn3 = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
        try:
            conn3.request("GET", "/health")
            resp3 = conn3.getresponse()
            body3 = resp3.read().decode("utf-8")
            assert resp3.status == 503
            parsed3 = json.loads(body3)
            assert parsed3["ok"] is False
            assert "busy" in parsed3["error"].lower()
        finally:
            conn3.close()

        # Release slow workers and confirm recovery
        release_event.set()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        assert slow_statuses == [200, 200]

        # Wait briefly for semaphore release in worker finally blocks
        conn4 = http.client.HTTPConnection("127.0.0.1", port, timeout=3.0)
        try:
            conn4.request("GET", "/health")
            resp4 = conn4.getresponse()
            resp4.read()
            assert resp4.status == 200
        finally:
            conn4.close()
    finally:
        release_event.set()
        server.shutdown()
        server.server_close()

    with pytest.raises(ValueError):
        BoundedMCPHTTPServer(("127.0.0.1", 0), build_mcp_http_handler(core, reg), max_workers=0, bind_and_activate=False)


def test_run_mcp_stdio_sigterm_calls_shutdown_once_and_restores_handler(monkeypatch):
    import v3core

    events: list[str] = []
    registered: list[tuple[int, object]] = []
    prev_sentinel = object()

    class _StubCore:
        def __init__(self, profile="default"):
            self.profile = profile
            self.config = {}

        def initialize(self):
            events.append("core.initialize")

        def shutdown(self):
            events.append("core.shutdown")

    class _StubMCP:
        def run(self, transport="stdio"):
            events.append(f"mcp.run:{transport}")
            # Simulate SIGTERM arriving on main thread during mcp.run()
            sig_handler = registered[0][1]
            assert callable(sig_handler)
            sig_handler(signal.SIGTERM, None)

    def _fake_signal(signum, handler):
        registered.append((signum, handler))
        if len(registered) == 1:
            return prev_sentinel
        return handler

    monkeypatch.setattr(v3core, "V3Core", _StubCore)
    monkeypatch.setattr(mcp_server, "_build_mcp_server", lambda core, **kw: (_StubMCP(), ["memory_recall"]))
    monkeypatch.setattr(mcp_server.signal, "signal", _fake_signal)

    mcp_server.run_mcp(profile="default", harness="codex", project_id="proj_sig")

    assert events == ["core.initialize", "mcp.run:stdio", "core.shutdown"]
    assert events.count("core.shutdown") == 1
    assert len(registered) == 2
    assert registered[0][0] == signal.SIGTERM
    assert registered[1] == (signal.SIGTERM, prev_sentinel)

    # Non-main-thread ValueError from signal.signal is caught cleanly
    events2: list[str] = []

    class _StubCore2:
        def __init__(self, profile="default"):
            self.config = {}

        def initialize(self):
            events2.append("core.initialize")

        def shutdown(self):
            events2.append("core.shutdown")

    class _ImmediateMCP:
        def run(self, transport="stdio"):
            events2.append(f"mcp.run:{transport}")

    def _raise_val_err(_signum, _handler):
        raise ValueError("signal only works in main thread")

    monkeypatch.setattr(v3core, "V3Core", _StubCore2)
    monkeypatch.setattr(mcp_server, "_build_mcp_server", lambda core, **kw: (_ImmediateMCP(), ["memory_recall"]))
    monkeypatch.setattr(mcp_server.signal, "signal", _raise_val_err)

    mcp_server.run_mcp(profile="default", harness="codex", project_id="proj_sig")
    assert events2 == ["core.initialize", "mcp.run:stdio", "core.shutdown"]


@pytest.mark.skipif(not hasattr(signal, "SIGTERM"), reason="SIGTERM unavailable on platform")
def test_run_mcp_stdio_real_subprocess_sigterm(tmp_path: Path):
    marker_file = tmp_path / "shutdown_marker.txt"
    ready_file = tmp_path / "ready.txt"
    script = f"""
import pathlib, time, v3core
from v3core import mcp_server

marker = pathlib.Path({str(marker_file)!r})
ready = pathlib.Path({str(ready_file)!r})

class _Core:
    def __init__(self, profile="default"):
        self.config = {{}}
    def initialize(self):
        pass
    def shutdown(self):
        with marker.open("a", encoding="utf-8") as fh:
            fh.write("shutdown\\n")

class _MCP:
    def run(self, transport="stdio"):
        ready.write_text("ready", encoding="utf-8")
        time.sleep(30)

v3core.V3Core = _Core
mcp_server._build_mcp_server = lambda core, **kw: (_MCP(), ["memory_recall"])
mcp_server.run_mcp(profile="default", harness="codex", project_id="proj_sub")
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_CORE_SRC)
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, f"child exited early: {proc.stderr.read()}"
            time.sleep(0.02)
        assert ready_file.exists(), "child did not reach mcp.run()"
        proc.send_signal(signal.SIGTERM)
        ret = proc.wait(timeout=5.0)
        assert ret == 0
        lines = marker_file.read_text(encoding="utf-8").strip().splitlines()
        assert lines == ["shutdown"]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


def test_list_checkpoints_skips_malformed_local_records_and_fs_errors(tmp_path: Path, monkeypatch):
    cp_dir = tmp_path / "session_checkpoints"
    cp_dir.mkdir(parents=True, exist_ok=True)
    # Mix valid record, non-dict entries, and record with invalid int type for turn_count
    mixed = [
        "not-a-dict",
        123,
        None,
        {
            "checkpoint_id": "cp_bad_type",
            "session_id": "sess_corrupt",
            "project_id": "proj_x",
            "scope": "session",
            "turn_count": "not_an_int",
            "created_at": "2027-01-01T00:00:05Z",
        },
        {
            "checkpoint_id": "cp_valid_1",
            "session_id": "sess_corrupt",
            "project_id": "proj_x",
            "scope": "session",
            "goal": "valid goal",
            "turn_count": 3,
            "created_at": "2027-01-01T00:00:01Z",
        },
    ]
    (cp_dir / "sess_corrupt.json").write_text(json.dumps(mixed), encoding="utf-8")

    # Also write a completely invalid JSON file for wildcard listing
    (cp_dir / "broken.json").write_text("{not valid json", encoding="utf-8")

    rows = list_checkpoints("sess_corrupt", pg=None, state_dir=tmp_path, limit=5, project_id="proj_x")
    assert len(rows) == 1
    assert rows[0].checkpoint_id == "cp_valid_1"
    assert rows[0].goal == "valid goal"

    all_rows = list_checkpoints("*", pg=None, state_dir=tmp_path, limit=5, project_id="proj_x")
    assert len(all_rows) == 1
    assert all_rows[0].checkpoint_id == "cp_valid_1"

    # Simulate filesystem OSError during directory glob
    def _boom_glob(self, pattern):
        raise PermissionError("permission denied on /secret/path")

    monkeypatch.setattr(Path, "glob", _boom_glob)
    assert list_checkpoints("*", pg=None, state_dir=tmp_path, limit=5) == []


def test_memory_recall_degrades_gracefully_on_corrupted_checkpoint_and_storage_error(tmp_path: Path):
    # 1) Corrupted local checkpoint record on disk -> memory_recall still returns hits with checkpoint: None
    cp_dir = tmp_path / "session_checkpoints"
    cp_dir.mkdir(parents=True, exist_ok=True)
    (cp_dir / "sess_bad.json").write_text(
        json.dumps([{"checkpoint_id": "cp_bad", "session_id": "sess_bad", "turn_count": "NaN"}]),
        encoding="utf-8",
    )
    core = _FakeCore(config={"basePath": str(tmp_path)})
    ident = MCPCallerIdentity(
        harness="codex",
        machine_id="m1",
        project_id="proj_harden",
        agent_id="codex@m1",
        session_id="sess_bad",
        permission_tier="scoped_write",
    )
    gw = MCPGateway(core, ident)
    res_json = json.loads(gw.memory_recall("test query", format="json"))
    assert res_json["success"] is True
    assert res_json["checkpoint"] is None
    assert res_json["hit_count"] == 1
    assert len(res_json["items"]) == 1
    assert res_json["items"][0]["source_id"] == "qa_harden_1"

    # 2) Direct storage exception from _get_scoped_checkpoint -> memory_recall degrades gracefully
    def _raise_storage(**kwargs):
        raise RuntimeError("postgresql://user:supersecret@localhost:5433/db failed")

    gw._get_scoped_checkpoint = _raise_storage  # type: ignore[method-assign]
    res2 = json.loads(gw.memory_recall("test query", format="json"))
    assert res2["success"] is True
    assert res2["checkpoint"] is None
    assert res2["hit_count"] == 1
    assert len(res2["items"]) == 1


def test_memory_checkpoint_get_returns_structured_redacted_internal_error():
    core = _FakeCore()
    ident = MCPCallerIdentity(
        harness="codex",
        machine_id="m1",
        project_id="proj_harden",
        agent_id="codex@m1",
        session_id="sess_err",
        permission_tier="scoped_write",
    )
    gw = MCPGateway(core, ident)

    def _raise_secret_err(**kwargs):
        raise RuntimeError("pg failed with postgresql://admin:topsecret@127.0.0.1:5432/v3 Bearer secret-tok-999")

    gw._get_scoped_checkpoint = _raise_secret_err  # type: ignore[method-assign]
    raw = gw.memory_checkpoint(action="get", session_id="sess_err")
    parsed = json.loads(raw)
    assert parsed["success"] is False
    assert parsed["error_code"] == ERR_INTERNAL
    assert "checkpoint get failed:" in parsed["error"]
    assert "topsecret" not in parsed["error"]
    assert "secret-tok-999" not in parsed["error"]
