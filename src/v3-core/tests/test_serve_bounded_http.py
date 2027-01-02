"""Regression tests for bounded HTTP server, socket timeouts, and timed drain in v3core.serve."""
from __future__ import annotations

import json
import logging
import os
import signal
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

from v3core import serve as serve_mod


class _StubCore:
    """Minimal fake V3Core for testing HTTP server lifecycle and concurrency."""

    def __init__(self, *, sync_hook=None) -> None:
        self.config = {}
        self.pg = None
        self.pg_pool = None
        self._sync_hook = sync_hook
        self.initialized = False
        self.shutdown_called = threading.Event()
        self.shutdown_at: float | None = None

    def initialize(self) -> None:
        self.initialized = True

    def _get_base_path(self):
        return None

    def sync_turn(self, session_id, messages, host="legacy"):
        if self._sync_hook is not None:
            self._sync_hook(session_id, messages, host)
        events = {m["id"]: "accepted" for m in messages if m.get("id")}
        return {"events": events, "source_ids": {k: f"src-{k}" for k in events}}

    def shutdown(self, timeout: float | None = 1.0) -> None:
        self.shutdown_at = time.monotonic()
        self.shutdown_called.set()


def _http_get(port: int, path: str = "/health", timeout: float = 3.0) -> tuple[int, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(body)
        except Exception:
            payload = {"raw": body}
        return exc.code, payload


def _http_post(port: int, path: str, payload: dict, timeout: float = 3.0) -> tuple[int, dict]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            data = json.loads(body)
        except Exception:
            data = {"raw": body}
        return exc.code, data


def _read_all_until_close(sock: socket.socket, timeout: float = 2.0) -> bytes:
    sock.settimeout(timeout)
    chunks: list[bytes] = []
    while True:
        try:
            chunk = sock.recv(4096)
        except ConnectionResetError:
            break
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _wait_for_active_empty(server, timeout: float = 2.0) -> tuple[int, int]:
    """Poll until server worker teardown finishes clearing active tracking sets."""
    deadline = time.monotonic() + timeout
    while True:
        with server._active_lock:
            n_sockets = len(server._active_sockets)
            n_threads = len(server._active_threads)
        if n_sockets == 0 and n_threads == 0:
            return 0, 0
        if time.monotonic() >= deadline:
            return n_sockets, n_threads
        time.sleep(0.01)


def test_default_handler_timeout_and_override():
    core = _StubCore()
    assert serve_mod._Handler.timeout == 10.0

    default_cls = serve_mod.build_handler(core)
    assert default_cls.timeout == 10.0

    legacy_cls = serve_mod.build_handler(core, {})
    assert legacy_cls.timeout == 10.0

    custom_cls = serve_mod.build_handler(core, {}, socket_timeout=0.5)
    assert custom_cls.timeout == 0.5

    no_timeout_cls = serve_mod.build_handler(core, {}, socket_timeout=None)
    assert no_timeout_cls.timeout is None

    with pytest.raises(ValueError):
        serve_mod.build_handler(core, {}, socket_timeout=0)


def test_stalled_post_body_times_out_with_408_and_closes_connection(caplog):
    """Acceptance criterion 1: stalled POST /events with Content-Length: 1024 times out and closes."""
    core = _StubCore()
    handler_cls = serve_mod.build_handler(core, {}, socket_timeout=0.25)
    server = serve_mod._BoundedThreadingHTTPServer(("127.0.0.1", 0), handler_cls, max_workers=4)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()

    try:
        with caplog.at_level(logging.WARNING, logger="v3core.serve"):
            t0 = time.monotonic()
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                sock.sendall(
                    b"POST /events HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    b"X-Secret-Header: super-secret-value\r\n"
                    b"Content-Length: 1024\r\n"
                    b"\r\n"
                )
                raw_resp = _read_all_until_close(sock, timeout=2.0)
            elapsed = time.monotonic() - t0

        assert elapsed >= 0.2
        assert elapsed < 1.5
        assert b"408" in raw_resp.splitlines()[0]
        body_bytes = raw_resp.split(b"\r\n\r\n", 1)[1]
        payload = json.loads(body_bytes.decode("utf-8"))
        assert payload["ok"] is False
        assert "timeout" in payload["error"].lower()

        # Zero-PII logging: warning logged, no header secret leaked
        assert any("超时" in rec.getMessage() or "timed out" in rec.getMessage().lower() for rec in caplog.records)
        assert all("super-secret-value" not in rec.getMessage() for rec in caplog.records)

        # Worker slot must be released so subsequent requests succeed
        assert _wait_for_active_empty(server, timeout=2.0) == (0, 0)
        status, health = _http_get(port, "/health")
        assert status == 200
        assert health["ok"] is True
        assert _wait_for_active_empty(server, timeout=2.0) == (0, 0)
    finally:
        server.shutdown()
        server.server_close()
        server.drain_active_requests(timeout=0.5)
        thread.join(timeout=2.0)


@pytest.mark.skipif(not hasattr(signal, "SIGTERM"), reason="SIGTERM not supported on this platform")
def test_sigterm_shutdown_force_closes_stalled_client_and_runs_core_shutdown(monkeypatch):
    """Acceptance criterion 2: SIGTERM while client stalls mid-body finishes within drain budget."""
    fake_core = _StubCore()
    server_holder: dict[str, object] = {}
    server_ready = threading.Event()
    server_close_called = threading.Event()
    shutdown_calls: list[float] = []
    orig_server_cls = serve_mod._BoundedThreadingHTTPServer

    class _SpyBoundedServer(orig_server_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            server_holder["server"] = self
            server_ready.set()

        def shutdown(self):
            shutdown_calls.append(time.monotonic())
            return super().shutdown()

        def server_close(self):
            server_close_called.set()
            return super().server_close()

    import v3core

    monkeypatch.setattr(v3core, "V3Core", lambda profile="default": fake_core)
    monkeypatch.setattr(serve_mod, "_BoundedThreadingHTTPServer", _SpyBoundedServer)

    stalled_socket_closed = threading.Event()
    sigterm_sent_at: list[float] = []
    client_errors: list[Exception] = []

    def _driver():
        try:
            assert server_ready.wait(timeout=3.0)
            srv = server_holder["server"]
            port = srv.server_address[1]
            # Wait briefly until serve_forever is listening
            status, _ = _http_get(port, "/health", timeout=2.0)
            assert status == 200
            assert _wait_for_active_empty(srv, timeout=2.0) == (0, 0)

            # Open stalled mid-body client with long socket_timeout (10s) so only drain can unblock it
            sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
            try:
                sock.sendall(
                    b"POST /events HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Content-Type: application/json\r\n"
                    b"Content-Length: 1024\r\n"
                    b"\r\n"
                    b'{"partial":'
                )
                # Give server worker a moment to enter _read_body()
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    with srv._active_lock:
                        if srv._active_sockets:
                            break
                    time.sleep(0.02)

                # Send SIGTERM twice to verify idempotent threading.Event guard
                sigterm_sent_at.append(time.monotonic())
                os.kill(os.getpid(), signal.SIGTERM)
                os.kill(os.getpid(), signal.SIGTERM)

                # Confirm the stalled client socket is closed by server drain
                _read_all_until_close(sock, timeout=2.5)
                stalled_socket_closed.set()
            finally:
                sock.close()
        except Exception as exc:
            client_errors.append(exc)

    driver = threading.Thread(target=_driver, daemon=True)
    driver.start()

    serve_mod.serve(
        host="127.0.0.1",
        port=0,
        profile="default",
        socket_timeout=10.0,
        drain_timeout=0.4,
    )
    finished_at = time.monotonic()
    driver.join(timeout=3.0)

    assert not client_errors, f"driver failed: {client_errors}"
    assert sigterm_sent_at, "SIGTERM was never sent"
    elapsed_after_sigterm = finished_at - sigterm_sent_at[0]

    assert server_close_called.is_set()
    assert fake_core.shutdown_called.is_set()
    assert stalled_socket_closed.is_set()
    # Must complete well within the drain budget + poll interval (< 2.0s, never 10s timeout)
    assert elapsed_after_sigterm < 2.0
    # One call from _on_sigterm + one call in finally: (duplicate SIGTERM did not spawn a 3rd)
    assert len(shutdown_calls) <= 2


def test_inflight_request_within_drain_window_completes_before_core_shutdown(monkeypatch):
    """Acceptance criterion 3: in-flight request finishing within 1.0s drain window completes before core.shutdown()."""
    request_started = threading.Event()
    request_finished_at: list[float] = []

    def _slow_sync(_session_id, _messages, _host):
        request_started.set()
        time.sleep(0.25)
        request_finished_at.append(time.monotonic())

    fake_core = _StubCore(sync_hook=_slow_sync)
    server_holder: dict[str, object] = {}
    server_ready = threading.Event()
    orig_server_cls = serve_mod._BoundedThreadingHTTPServer

    class _SpyBoundedServer(orig_server_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            server_holder["server"] = self
            server_ready.set()

    import v3core

    monkeypatch.setattr(v3core, "V3Core", lambda profile="default": fake_core)
    monkeypatch.setattr(serve_mod, "_BoundedThreadingHTTPServer", _SpyBoundedServer)

    response_holder: list[tuple[int, dict]] = []
    errors: list[Exception] = []

    def _driver():
        try:
            assert server_ready.wait(timeout=3.0)
            srv = server_holder["server"]
            port = srv.server_address[1]
            status, _ = _http_get(port, "/health", timeout=2.0)
            assert status == 200

            def _do_request():
                res = _http_post(
                    port,
                    "/events",
                    {
                        "session_id": "s-drain",
                        "event_id": "e-drain-1",
                        "host": "pi",
                        "role": "user",
                        "content": "hello drain",
                    },
                    timeout=3.0,
                )
                response_holder.append(res)

            req_thread = threading.Thread(target=_do_request, daemon=True)
            req_thread.start()
            assert request_started.wait(timeout=2.0)

            # Trigger shutdown while the 0.25s request is in flight (within 1.0s drain window)
            threading.Thread(target=srv.shutdown, daemon=True).start()
            req_thread.join(timeout=3.0)
        except Exception as exc:
            errors.append(exc)

    driver = threading.Thread(target=_driver, daemon=True)
    driver.start()

    serve_mod.serve(
        host="127.0.0.1",
        port=0,
        profile="default",
        socket_timeout=5.0,
        drain_timeout=1.0,
    )
    driver.join(timeout=3.0)

    assert not errors, f"driver failed: {errors}"
    assert len(response_holder) == 1
    status, payload = response_holder[0]
    assert status == 200
    assert payload["ok"] is True
    assert fake_core.shutdown_called.is_set()
    assert request_finished_at and fake_core.shutdown_at is not None
    assert request_finished_at[0] <= fake_core.shutdown_at


def test_concurrency_cap_returns_503_when_saturated_and_recovers():
    """Acceptance criterion 4: server caps active workers at max_workers and returns 503 when saturated."""
    entered_count = 0
    entered_lock = threading.Lock()
    both_entered = threading.Event()
    release_workers = threading.Event()
    peak_active = 0

    def _blocking_sync(_session_id, _messages, _host):
        nonlocal entered_count, peak_active
        with entered_lock:
            entered_count += 1
            if entered_count > peak_active:
                peak_active = entered_count
            if entered_count >= 2:
                both_entered.set()
        release_workers.wait(timeout=5.0)

    core = _StubCore(sync_hook=_blocking_sync)
    handler_cls = serve_mod.build_handler(core, {}, socket_timeout=5.0)
    server = serve_mod._BoundedThreadingHTTPServer(("127.0.0.1", 0), handler_cls, max_workers=2)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()

    results: list[tuple[int, dict]] = []
    workers: list[threading.Thread] = []

    def _send_blocking_event(idx: int):
        res = _http_post(
            port,
            "/events",
            {
                "session_id": f"s-cap-{idx}",
                "event_id": f"e-cap-{idx}",
                "host": "pi",
                "role": "user",
                "content": f"msg {idx}",
            },
            timeout=5.0,
        )
        results.append(res)

    try:
        for i in range(2):
            t = threading.Thread(target=_send_blocking_event, args=(i,), daemon=True)
            workers.append(t)
            t.start()

        assert both_entered.wait(timeout=3.0)
        with server._active_lock:
            assert len(server._active_threads) == 2

        # 3rd concurrent request must be rejected fast with 503 Service Unavailable
        t0 = time.monotonic()
        status_503, payload_503 = _http_get(port, "/health", timeout=2.0)
        elapsed_503 = time.monotonic() - t0
        assert status_503 == 503
        assert payload_503["ok"] is False
        assert elapsed_503 < 1.0
        with server._active_lock:
            assert len(server._active_threads) == 2

        # Release held workers and verify server recovers cleanly
        release_workers.set()
        for t in workers:
            t.join(timeout=3.0)

        assert peak_active == 2
        assert len(results) == 2
        assert all(code == 200 and body["ok"] is True for code, body in results)
        assert _wait_for_active_empty(server, timeout=2.0) == (0, 0)

        status_ok, payload_ok = _http_get(port, "/health", timeout=2.0)
        assert status_ok == 200
        assert payload_ok["ok"] is True
    finally:
        release_workers.set()
        server.shutdown()
        server.server_close()
        server.drain_active_requests(timeout=1.0)
        thread.join(timeout=2.0)
