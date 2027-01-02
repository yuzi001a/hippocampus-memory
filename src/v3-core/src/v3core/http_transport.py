"""Shared zero-dependency stdlib local HTTP transport primitives.

Provides the common server lifecycle, security guards, Bearer token
verification, session-to-token binding, and ``--ready-json`` payload builder
shared by ``v3core.serve`` and ``v3core.mcp_http``.

Zero external dependencies: uses only Python standard library modules.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Mapping, Optional, Sequence

logger = logging.getLogger("v3core.http_transport")

# Shared bounded local HTTP server defaults.
DEFAULT_SOCKET_TIMEOUT_S: float = 10.0
DEFAULT_MAX_WORKERS: int = 64
DEFAULT_SHUTDOWN_DRAIN_S: float = 1.0
MAX_HTTP_BODY_BYTES: int = 4 * 1024 * 1024
BODY_READ_CHUNK_BYTES: int = 65536
MAX_CHUNK_HEADER_LINE_BYTES: int = 8192
MAX_CHUNK_TRAILER_LINES: int = 64

# Shared bounded session-to-token binding defaults.
MAX_HTTP_SESSIONS: int = 256
MAX_HTTP_SESSIONS_PER_TOKEN: int = 32
SESSION_IDLE_TTL_S: float = 6 * 3600.0

LOOPBACK_HOSTS: frozenset[str] = frozenset({
    "127.0.0.1",
    "localhost",
    "::1",
    "[::1]",
})


def hash_secret(raw: str) -> str:
    """Return the SHA-256 hex digest of a raw secret string."""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def is_valid_port(port_str: str) -> bool:
    """Return True if ``port_str`` is an ASCII decimal integer in 1..65535."""
    if not port_str or not port_str.isascii() or not port_str.isdigit():
        return False
    port = int(port_str)
    return 1 <= port <= 65535


def extract_host_name(host_header: str) -> str:
    """Extract and lowercase the hostname portion of a Host header."""
    raw = str(host_header or "").strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        if end == -1:
            return ""
        host = raw[: end + 1]
        suffix = raw[end + 1 :]
        if not suffix:
            return host
        if suffix.startswith(":") and is_valid_port(suffix[1:]):
            return host
        return ""
    if "]" in raw:
        return ""
    colon_count = raw.count(":")
    if colon_count == 0:
        return raw
    if colon_count == 1:
        host, port_str = raw.split(":", 1)
        if host and is_valid_port(port_str):
            return host
        return ""
    return ""


def is_allowed_host(host_header: str, bind_host: str) -> bool:
    """Validate Host header against DNS-rebinding when bound to loopback."""
    if str(bind_host or "").strip().lower() not in LOOPBACK_HOSTS:
        return True
    if not str(host_header or "").strip():
        return False
    return extract_host_name(host_header) in LOOPBACK_HOSTS


def is_allowed_origin(origin_header: str, allowed_origins: Sequence[str] = ()) -> bool:
    """Validate a single Origin header against an explicit allowlist."""
    origin = str(origin_header or "").strip()
    if not origin:
        return True
    allowset = {str(x).strip() for x in (allowed_origins or ()) if str(x).strip()}
    return origin in allowset


def get_header_values(headers: Any, name: str) -> list[str]:
    """Return all values for ``name`` (case-insensitive) across stdlib or mapping headers."""
    if headers is None:
        return []
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        values = get_all(name)
        return [str(v) for v in values if v is not None] if values else []
    if isinstance(headers, Mapping):
        target = name.lower()
        found: list[str] = []
        for k, v in headers.items():
            if str(k).lower() == target and v is not None:
                if isinstance(v, (list, tuple)):
                    found.extend(str(item) for item in v if item is not None)
                else:
                    found.append(str(v))
        return found
    get_one = getattr(headers, "get", None)
    if callable(get_one):
        val = get_one(name)
        return [str(val)] if val is not None else []
    return []


def has_disallowed_origin(headers: Any, allowed_origins: Sequence[str] = ()) -> bool:
    """Return True if any Origin header value is not allowed."""
    for origin in get_header_values(headers, "Origin"):
        if not is_allowed_origin(origin, allowed_origins):
            return True
    return False


def check_transport_guards(
    headers: Any,
    *,
    bind_host: str,
    allowed_origins: Sequence[str] = (),
    origin_error: str = "disallowed Origin header",
) -> tuple[int, str] | None:
    """Validate Host and Origin headers (including duplicates).

    Returns ``None`` when valid, or ``(403, error_message)`` on rejection.
    """
    host_values = get_header_values(headers, "Host")
    if len(host_values) > 1:
        return 403, "duplicate Host header"
    host_header = host_values[0] if host_values else ""
    if not is_allowed_host(host_header, bind_host):
        return 403, "disallowed Host header"
    if has_disallowed_origin(headers, allowed_origins):
        return 403, origin_error
    return None


def extract_bearer_token(headers: Any) -> tuple[str | None, tuple[int, str] | None]:
    """Extract a Bearer token from the Authorization header.

    Returns ``(raw_token, None)`` on success or ``(None, (401, error_message))``
    without ever echoing the secret value.
    """
    auth_values = get_header_values(headers, "Authorization")
    if len(auth_values) > 1:
        return None, (401, "duplicate Authorization header")
    auth = str(auth_values[0] if auth_values else "").strip()
    if not auth.lower().startswith("bearer "):
        return None, (401, "missing Bearer token")
    raw_token = auth[7:].strip()
    if not raw_token:
        return None, (401, "missing Bearer token")
    return raw_token, None


def verify_bearer_token(headers: Any, registry: Any) -> tuple[Any | None, tuple[int, str] | None]:
    """Verify Authorization Bearer token against a token registry (e.g. MCPTokenRegistry).

    Returns ``(entry, None)`` on success or ``(None, (401, error_message))``.
    Never logs or echoes raw credentials.
    """
    raw_token, err = extract_bearer_token(headers)
    if err is not None:
        return None, err
    assert raw_token is not None
    entry = registry.authenticate(raw_token) if registry is not None else None
    if entry is None:
        return None, (401, "invalid Bearer token")
    return entry, None


def constant_time_digest_match(expected_hex: str, candidate_raw: str) -> bool:
    """Compare a SHA-256 hex digest against a raw candidate secret in constant time."""
    return hmac.compare_digest(expected_hex, hash_secret(candidate_raw))


def build_ready_payload(
    *,
    host: str,
    port: int,
    profile: str,
    pid: int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a unified ``--ready-json`` payload shared by local HTTP servers.

    Always includes ``event: "ready"``, ``host``, ``port``, ``pid``, and
    ``profile``, merged with server-specific metadata from ``extra``.
    """
    payload: dict[str, Any] = {
        "event": "ready",
        "host": str(host),
        "port": int(port),
        "pid": int(os.getpid() if pid is None else pid),
        "profile": str(profile),
    }
    if extra:
        for k, v in extra.items():
            if k == "event":
                continue
            payload[k] = v
    return payload


class HTTPBodyError(Exception):
    """Structured HTTP body read/framing error with status code and safe message."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)


def set_socket_timeout(connection: Any, timeout_s: float | None) -> None:
    """Safely update socket timeout on a handler connection if present."""
    if connection is None:
        return
    try:
        connection.settimeout(timeout_s)
    except OSError:
        pass


def read_exact_with_deadline(
    rfile: Any,
    length: int,
    deadline: float,
    *,
    connection: Any = None,
    chunk_bytes: int = BODY_READ_CHUNK_BYTES,
) -> bytes:
    """Read exactly ``length`` bytes from ``rfile`` within a monotonic ``deadline``."""
    buf = bytearray()
    read_fn = getattr(rfile, "read1", rfile.read)
    step = max(1, int(chunk_bytes))
    while len(buf) < length:
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            raise TimeoutError("request body read timed out")
        set_socket_timeout(connection, remaining_s)
        to_read = min(length - len(buf), step)
        chunk = read_fn(to_read)
        if not chunk:
            raise HTTPBodyError(400, "incomplete request body")
        buf.extend(chunk)
    return bytes(buf)


def readline_with_deadline(
    rfile: Any,
    deadline: float,
    *,
    connection: Any = None,
    max_len: int = MAX_CHUNK_HEADER_LINE_BYTES,
) -> bytes:
    """Read a single CRLF-delimited line from ``rfile`` within a monotonic ``deadline``."""
    remaining_s = deadline - time.monotonic()
    if remaining_s <= 0:
        raise TimeoutError("request body read timed out")
    set_socket_timeout(connection, remaining_s)
    line = rfile.readline(max_len + 1)
    if len(line) > max_len:
        raise HTTPBodyError(400, "chunked header line too long")
    return line


def read_chunked_body(
    rfile: Any,
    deadline: float,
    *,
    connection: Any = None,
    max_bytes: int = MAX_HTTP_BODY_BYTES,
    empty_error: str = "non-empty JSON body required",
) -> bytes:
    """Read an HTTP/1.1 ``Transfer-Encoding: chunked`` body within ``deadline`` and ``max_bytes``."""
    chunks: list[bytes] = []
    total_bytes = 0
    while True:
        line = readline_with_deadline(rfile, deadline, connection=connection)
        if not line or not line.endswith(b"\r\n"):
            raise HTTPBodyError(400, "malformed chunked encoding")
        size_part = line[:-2].split(b";", 1)[0].strip()
        if not size_part or not all(c in b"0123456789abcdefABCDEF" for c in size_part):
            raise HTTPBodyError(400, "invalid chunk size")
        chunk_size = int(size_part, 16)
        if chunk_size == 0:
            trailer_lines = 0
            while True:
                tline = readline_with_deadline(rfile, deadline, connection=connection)
                if tline == b"\r\n":
                    break
                if not tline or not tline.endswith(b"\r\n"):
                    raise HTTPBodyError(400, "malformed chunked trailer")
                trailer_lines += 1
                if trailer_lines > MAX_CHUNK_TRAILER_LINES:
                    raise HTTPBodyError(400, "too many chunked trailer headers")
            break
        if total_bytes + chunk_size > max_bytes:
            raise HTTPBodyError(413, "request body exceeds 4MB limit")
        data = read_exact_with_deadline(rfile, chunk_size, deadline, connection=connection)
        crlf = read_exact_with_deadline(rfile, 2, deadline, connection=connection)
        if crlf != b"\r\n":
            raise HTTPBodyError(400, "malformed chunk terminator")
        chunks.append(data)
        total_bytes += chunk_size
    raw = b"".join(chunks)
    if not raw:
        raise HTTPBodyError(400, empty_error)
    return raw


def read_request_body(
    rfile: Any,
    headers: Any,
    *,
    connection: Any = None,
    timeout: float | None = DEFAULT_SOCKET_TIMEOUT_S,
    default_timeout: float = DEFAULT_SOCKET_TIMEOUT_S,
    max_bytes: int = MAX_HTTP_BODY_BYTES,
    empty_error: str = "non-empty JSON body required",
) -> bytes:
    """Validate RFC 9112 framing headers and read a deadline-bounded HTTP request body.

    Enforces:
      - Rejects conflicting ``Transfer-Encoding`` and ``Content-Length`` headers (400).
      - Rejects duplicate ``Content-Length`` headers (400).
      - Rejects unsupported ``Transfer-Encoding`` codings (400; only ``chunked`` is allowed).
      - Rejects bodies exceeding ``max_bytes`` before reading the full payload (413).
      - Enforces a single monotonic total-body deadline across chunked reads (``TimeoutError``).
      - Restores the original socket timeout in a ``finally`` block.
    """
    te_values = get_header_values(headers, "Transfer-Encoding")
    cl_values = get_header_values(headers, "Content-Length")

    if te_values and cl_values:
        raise HTTPBodyError(400, "conflicting Transfer-Encoding and Content-Length headers")
    if len(cl_values) > 1:
        raise HTTPBodyError(400, "duplicate Content-Length header")

    orig_timeout: float | None = None
    has_orig_timeout = False
    if connection is not None and callable(getattr(connection, "gettimeout", None)):
        try:
            orig_timeout = connection.gettimeout()
            has_orig_timeout = True
        except OSError:
            pass

    body_timeout = float(timeout) if timeout is not None else float(default_timeout)
    deadline = time.monotonic() + max(0.001, body_timeout)
    try:
        if te_values:
            codings = [
                part.strip().lower()
                for val in te_values
                for part in val.split(",")
                if part.strip()
            ]
            if codings != ["chunked"]:
                raise HTTPBodyError(400, "unsupported Transfer-Encoding; only chunked is supported")
            return read_chunked_body(
                rfile,
                deadline,
                connection=connection,
                max_bytes=max_bytes,
                empty_error=empty_error,
            )

        if not cl_values:
            raise HTTPBodyError(400, empty_error)
        raw_cl = cl_values[0].strip()
        if not raw_cl or not raw_cl.isascii() or not raw_cl.isdigit():
            raise HTTPBodyError(400, empty_error)
        length = int(raw_cl)
        if length <= 0:
            raise HTTPBodyError(400, empty_error)
        if length > max_bytes:
            raise HTTPBodyError(413, "request body exceeds 4MB limit")
        return read_exact_with_deadline(rfile, length, deadline, connection=connection)
    finally:
        if has_orig_timeout:
            set_socket_timeout(connection, orig_timeout)
        elif timeout is not None:
            set_socket_timeout(connection, float(timeout))


class SessionTokenBinder:
    """Thread-safe bounded session-to-token binding table.

    Binds a client session identifier to the authenticating ``token_id`` and
    rejects cross-token reuse with HTTP 403.
    """

    def __init__(
        self,
        *,
        max_sessions: int = MAX_HTTP_SESSIONS,
        max_sessions_per_token: int = MAX_HTTP_SESSIONS_PER_TOKEN,
        idle_ttl_s: float = SESSION_IDLE_TTL_S,
    ) -> None:
        self._max_sessions = max(1, int(max_sessions))
        self._max_per_token = max(1, min(int(max_sessions_per_token), self._max_sessions))
        self._idle_ttl_s = max(1.0, float(idle_ttl_s))
        self._sessions: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    @property
    def active_sessions(self) -> int:
        with self._lock:
            self._prune_expired_locked(time.monotonic())
            return len(self._sessions)

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            sid
            for sid, meta in self._sessions.items()
            if (now - float(meta.get("last_seen", 0.0))) > self._idle_ttl_s
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def bind_or_validate(self, session_id: str, token_id: str) -> tuple[int, str]:
        """Bind ``session_id`` to ``token_id`` if unseen, or validate ownership.

        Returns ``(200, "")`` on success, ``(403, error)`` on cross-token reuse,
        or ``(503, error)`` if the global session table is full.
        """
        sid = str(session_id or "").strip()
        if not sid:
            return 200, ""
        now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            meta = self._sessions.get(sid)
            if meta is not None:
                if meta.get("token_id") != token_id:
                    return 403, "session belongs to another token"
                meta["last_seen"] = now
                return 200, ""

            token_sessions = [
                (k, v)
                for k, v in self._sessions.items()
                if v.get("token_id") == token_id
            ]
            while len(token_sessions) >= self._max_per_token:
                oldest_sid, _ = min(
                    token_sessions,
                    key=lambda kv: float(kv[1].get("last_seen", 0.0)),
                )
                self._sessions.pop(oldest_sid, None)
                token_sessions = [(k, v) for k, v in token_sessions if k != oldest_sid]

            if len(self._sessions) >= self._max_sessions:
                return 503, "maximum active HTTP sessions reached"

            self._sessions[sid] = {
                "token_id": token_id,
                "last_seen": now,
            }
            return 200, ""

    def close(self, session_id: str, *, token_id: str) -> int:
        """Close a bound session; returns 204, 400, 403, or 404."""
        sid = str(session_id or "").strip()
        if not sid:
            return 400
        with self._lock:
            self._prune_expired_locked(time.monotonic())
            meta = self._sessions.get(sid)
            if meta is None:
                return 404
            if meta.get("token_id") != token_id:
                return 403
            self._sessions.pop(sid, None)
            return 204


class BoundedLocalHTTPServer(ThreadingHTTPServer):
    """Stdlib ThreadingHTTPServer with bounded workers, 503 shedding, and timed drain."""

    block_on_close = False
    daemon_threads = True

    _OVERLOAD_BODY: bytes = b'{"ok": false, "error": "server busy"}'
    _OVERLOAD_RESPONSE: bytes = (
        b"HTTP/1.1 503 Service Unavailable\r\n"
        b"Content-Type: application/json; charset=utf-8\r\n"
        b"Content-Length: "
        + str(len(_OVERLOAD_BODY)).encode("ascii")
        + b"\r\n"
        b"Cache-Control: no-store\r\n"
        b"Connection: close\r\n"
        b"\r\n"
        + _OVERLOAD_BODY
    )

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        bind_and_activate: bool = True,
        *,
        max_workers: int = DEFAULT_MAX_WORKERS,
    ) -> None:
        workers = int(max_workers)
        if workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        self.max_workers = workers
        self._worker_sem = threading.BoundedSemaphore(self.max_workers)
        self._active_lock = threading.Lock()
        self._active_sockets: set[socket.socket] = set()
        self._active_threads: set[threading.Thread] = set()
        self._force_closing = False
        super().__init__(
            server_address,
            RequestHandlerClass,
            bind_and_activate=bind_and_activate,
        )

    def _reject_overloaded(self, request: socket.socket) -> None:
        logger.warning(
            "worker limit reached (%d); rejecting connection with 503",
            self.max_workers,
        )
        try:
            # Drain any already-buffered request bytes without blocking so the
            # peer can read the 503 cleanly instead of hitting a TCP RST.
            request.setblocking(False)
            try:
                request.recv(4096)
            except OSError:
                pass
            request.settimeout(0.5)
            request.sendall(self._OVERLOAD_RESPONSE)
        except OSError:
            pass
        finally:
            try:
                self.shutdown_request(request)
            except Exception:
                pass

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._worker_sem.acquire(blocking=False):
            self._reject_overloaded(request)
            return
        t = threading.Thread(
            target=self.process_request_thread,
            args=(request, client_address),
            daemon=self.daemon_threads,
        )
        with self._active_lock:
            self._active_sockets.add(request)
            self._active_threads.add(t)
        try:
            t.start()
        except Exception:
            with self._active_lock:
                self._active_sockets.discard(request)
                self._active_threads.discard(t)
            self._worker_sem.release()
            self.shutdown_request(request)
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        current = threading.current_thread()
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._active_lock:
                self._active_sockets.discard(request)
                self._active_threads.discard(current)
            self._worker_sem.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        if self._force_closing:
            _, exc, _ = sys.exc_info()
            if isinstance(exc, OSError):
                return
        super().handle_error(request, client_address)

    def drain_active_requests(self, timeout: float = DEFAULT_SHUTDOWN_DRAIN_S) -> int:
        """Wait up to ``timeout`` seconds for active workers, then force-close
        any remaining tracked client sockets.

        Returns the number of client sockets that had to be force-closed.
        """
        try:
            timeout_s = max(0.0, float(timeout))
        except (TypeError, ValueError):
            timeout_s = DEFAULT_SHUTDOWN_DRAIN_S
        deadline = time.monotonic() + timeout_s

        # Phase 1: bounded wait for in-flight requests to complete naturally.
        while True:
            with self._active_lock:
                threads = [
                    t
                    for t in self._active_threads
                    if t.is_alive() and t is not threading.current_thread()
                ]
            if not threads:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            for t in threads:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                t.join(timeout=rem)

        # Phase 2: force-close any still-active client sockets.
        with self._active_lock:
            remaining_sockets = list(self._active_sockets)
        if not remaining_sockets:
            return 0

        self._force_closing = True
        closed_count = 0
        for sock in remaining_sockets:
            closed_count += 1
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        logger.warning(
            "shutdown drain deadline (%.2fs) expired; force-closed %d active client socket(s)",
            timeout_s,
            closed_count,
        )
        return closed_count


__all__ = [
    "BODY_READ_CHUNK_BYTES",
    "BoundedLocalHTTPServer",
    "DEFAULT_MAX_WORKERS",
    "DEFAULT_SHUTDOWN_DRAIN_S",
    "DEFAULT_SOCKET_TIMEOUT_S",
    "HTTPBodyError",
    "LOOPBACK_HOSTS",
    "MAX_CHUNK_HEADER_LINE_BYTES",
    "MAX_CHUNK_TRAILER_LINES",
    "MAX_HTTP_BODY_BYTES",
    "MAX_HTTP_SESSIONS",
    "MAX_HTTP_SESSIONS_PER_TOKEN",
    "SESSION_IDLE_TTL_S",
    "SessionTokenBinder",
    "build_ready_payload",
    "check_transport_guards",
    "constant_time_digest_match",
    "extract_bearer_token",
    "extract_host_name",
    "get_header_values",
    "has_disallowed_origin",
    "hash_secret",
    "is_allowed_host",
    "is_allowed_origin",
    "is_valid_port",
    "read_chunked_body",
    "read_exact_with_deadline",
    "read_request_body",
    "readline_with_deadline",
    "set_socket_timeout",
    "verify_bearer_token",
]
