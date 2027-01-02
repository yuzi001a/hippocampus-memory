"""v3core.mcp_http — Zero-dependency Streamable HTTP MCP gateway transport.

Implements the MCP Streamable HTTP transport (``2025-03-26`` / ``2025-06-18``)
on top of ``v3core.mcp_gateway.MCPGateway`` using only Python stdlib
(``http.server``, ``hmac``, ``hashlib``, ``json``, ``threading``) + ``yaml``.

Key security & isolation guarantees:
  * **Bearer token -> server-pinned identity**: every token hashes via SHA-256
    into a fixed ``MCPCallerIdentity`` (``body_id = <harness>@<machine>``,
    ``project_id``, ``agent_id``, ``permission_tier``). Raw secrets are never
    stored in plaintext or logged.
  * **Loopback Host / Origin DNS-rebinding & CSRF protection**: rejects
    non-loopback ``Host`` headers when bound to loopback, rejects browser
    ``Origin`` headers unless explicitly allowlisted, and rejects conflicting
    ``X-Hippocampus-*`` headers.
  * **Session-to-token binding**: ``Mcp-Session-Id`` is bound to the issuing
    ``token_id``; cross-token session reuse or ``DELETE /mcp`` returns ``403``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from . import _safe_err
from .reliability.redaction import (
    install_redacting_log_filter,
    sanitize_traceback,
)
from .bridge_contract import get_bridge_capabilities
from .mcp_gateway import (
    DEFAULT_PERMISSION_TIER,
    MCP_TOOL_NAMES,
    MCP_TOOL_SCHEMAS,
    MCPCallerIdentity,
    MCPGateway,
    resolve_caller_identity,
)

logger = logging.getLogger("v3core.mcp_http")

SUPPORTED_MCP_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
DEFAULT_MCP_PROTOCOL_VERSION: str = "2025-03-26"
DEFAULT_MCP_HTTP_HOST: str = "127.0.0.1"
DEFAULT_MCP_HTTP_PORT: int = 39091
DEFAULT_MCP_HTTP_TIMEOUT_S: float = 30.0
DEFAULT_MCP_HTTP_MAX_WORKERS: int = 32
MAX_HTTP_BODY_BYTES: int = 4 * 1024 * 1024
MAX_HTTP_SESSIONS: int = 256
MAX_HTTP_SESSIONS_PER_TOKEN: int = 32
MAX_JSONRPC_BATCH_SIZE: int = 32
SESSION_IDLE_TTL_S: float = 6 * 3600.0
_BODY_READ_CHUNK_BYTES: int = 65536
_MAX_CHUNK_HEADER_LINE_BYTES: int = 8192
_MAX_CHUNK_TRAILER_LINES: int = 64
_STDLIB_THREADING_HTTP_SERVER = ThreadingHTTPServer

_READ_ONLY_DISABLED_TOOLS: frozenset[str] = frozenset({
    "memory_remember",
    "memory_correct",
})
_LOOPBACK_HOSTS: frozenset[str] = frozenset({
    "127.0.0.1",
    "localhost",
    "::1",
    "[::1]",
})


def _hash_secret(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _is_valid_port(port_str: str) -> bool:
    if not port_str or not port_str.isascii() or not port_str.isdigit():
        return False
    port = int(port_str)
    return 1 <= port <= 65535


def _extract_host_name(host_header: str) -> str:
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
        if suffix.startswith(":") and _is_valid_port(suffix[1:]):
            return host
        return ""
    if "]" in raw:
        return ""
    colon_count = raw.count(":")
    if colon_count == 0:
        return raw
    if colon_count == 1:
        host, port_str = raw.split(":", 1)
        if host and _is_valid_port(port_str):
            return host
        return ""
    return ""


def _is_allowed_host(host_header: str, bind_host: str) -> bool:
    if str(bind_host or "").strip().lower() not in _LOOPBACK_HOSTS:
        return True
    if not str(host_header or "").strip():
        return False
    return _extract_host_name(host_header) in _LOOPBACK_HOSTS


def _is_allowed_origin(origin_header: str, allowed_origins: Sequence[str] = ()) -> bool:
    origin = str(origin_header or "").strip()
    if not origin:
        return True
    allowset = {str(x).strip() for x in (allowed_origins or ()) if str(x).strip()}
    return origin in allowset


def _get_header_values(headers: Any, name: str) -> list[str]:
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


def _check_header_identity_conflicts(headers: Any, identity: MCPCallerIdentity) -> str:
    if headers is None:
        return ""
    for raw_proj in _get_header_values(headers, "X-Hippocampus-Project"):
        hdr_proj = raw_proj.strip()
        if hdr_proj and hdr_proj != identity.project_id:
            return f"X-Hippocampus-Project={hdr_proj!r} conflicts with token project_id"
    for raw_harness in _get_header_values(headers, "X-Hippocampus-Harness"):
        hdr_harness = raw_harness.strip().lower()
        if hdr_harness and hdr_harness != identity.harness:
            return f"X-Hippocampus-Harness={hdr_harness!r} conflicts with token harness"
    for raw_agent in _get_header_values(headers, "X-Hippocampus-Agent"):
        hdr_agent = raw_agent.strip()
        if hdr_agent and hdr_agent != identity.effective_agent_id:
            return f"X-Hippocampus-Agent={hdr_agent!r} conflicts with token agent_id"
    pinned_session = str(identity.session_id or "").strip()
    if pinned_session:
        for raw_session in _get_header_values(headers, "X-Hippocampus-Session"):
            hdr_session = raw_session.strip()
            if hdr_session and hdr_session != pinned_session:
                return f"X-Hippocampus-Session={hdr_session!r} conflicts with token session_id"
    return ""


# ── Token-to-Identity Registry ──────────────────────────────────────────────


@dataclass(frozen=True)
class MCPTokenEntry:
    """Immutable binding between a hashed Bearer secret and a pinned identity."""

    token_id: str
    secret_sha256: str
    identity: MCPCallerIdentity


class MCPTokenRegistry:
    """Constant-time Bearer token authenticator backed by SHA-256 digests."""

    def __init__(self, entries: Sequence[MCPTokenEntry]) -> None:
        items = list(entries or ())
        if not items:
            raise ValueError("MCPTokenRegistry requires at least one token entry")
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()
        for entry in items:
            if not entry.token_id:
                raise ValueError("token_id must be non-empty")
            if entry.token_id in seen_ids:
                raise ValueError(f"duplicate token_id={entry.token_id!r}")
            if entry.secret_sha256 in seen_hashes:
                raise ValueError("duplicate token secret in registry")
            seen_ids.add(entry.token_id)
            seen_hashes.add(entry.secret_sha256)
        self._entries: tuple[MCPTokenEntry, ...] = tuple(items)

    @property
    def token_count(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> tuple[MCPTokenEntry, ...]:
        return self._entries

    def authenticate(self, bearer_token: str) -> MCPTokenEntry | None:
        raw = str(bearer_token or "").strip()
        if not raw:
            return None
        cand = _hash_secret(raw)
        matched: MCPTokenEntry | None = None
        for entry in self._entries:
            if hmac.compare_digest(entry.secret_sha256, cand):
                matched = entry
        return matched

    @classmethod
    def from_definitions(
        cls,
        raw_entries: Any,
        *,
        config: Any,
        profile: str = "default",
    ) -> "MCPTokenRegistry":
        if isinstance(raw_entries, Mapping) and "tokens" in raw_entries:
            raw_entries = raw_entries["tokens"]

        normalized: list[tuple[str, Mapping[str, Any]]] = []
        if isinstance(raw_entries, Mapping):
            for tid, spec in raw_entries.items():
                if not isinstance(spec, Mapping):
                    raise ValueError(f"token entry {tid!r} must be a mapping")
                normalized.append((str(spec.get("token_id") or tid).strip(), spec))
        elif isinstance(raw_entries, Sequence) and not isinstance(raw_entries, (str, bytes)):
            for idx, spec in enumerate(raw_entries):
                if not isinstance(spec, Mapping):
                    raise ValueError(f"token entry at index {idx} must be a mapping")
                tid = str(spec.get("token_id") or spec.get("id") or f"token_{idx + 1}").strip()
                normalized.append((tid, spec))
        else:
            raise ValueError("tokens definition must be a list or mapping")

        built: list[MCPTokenEntry] = []
        for tid, spec in normalized:
            raw_tok = str(spec.get("token") or "").strip()
            tok_env = str(spec.get("token_env") or "").strip()
            if not raw_tok and tok_env:
                raw_tok = str(os.environ.get(tok_env) or "").strip()
            if not raw_tok:
                raise ValueError(f"token secret missing/empty for token_id={tid!r}")

            tier = str(spec.get("permission_tier") or spec.get("tier") or DEFAULT_PERMISSION_TIER)
            identity = resolve_caller_identity(
                config,
                profile=str(spec.get("profile") or profile or "default"),
                harness=str(spec.get("harness") or ""),
                machine_id=str(spec.get("machine_id") or ""),
                project_id=str(spec.get("project_id") or ""),
                agent_id=str(spec.get("agent_id") or ""),
                session_id=str(spec.get("session_id") or ""),
                permission_tier=tier,
                allow_unscoped=bool(spec.get("allow_unscoped", False)),
            )
            built.append(
                MCPTokenEntry(
                    token_id=tid,
                    secret_sha256=_hash_secret(raw_tok),
                    identity=identity,
                )
            )
        return cls(built)

    @classmethod
    def load_from_file(
        cls,
        path: str | Path,
        *,
        config: Any,
        profile: str = "default",
    ) -> "MCPTokenRegistry":
        fp = Path(path).expanduser()
        if not fp.is_file():
            raise ValueError(f"tokens file does not exist: {fp}")
        text = fp.read_text(encoding="utf-8")
        if fp.suffix.lower() == ".json":
            data = json.loads(text)
        else:
            import yaml

            data = yaml.safe_load(text)
        return cls.from_definitions(data, config=config, profile=profile)

    @classmethod
    def from_single_token(
        cls,
        token: str,
        *,
        config: Any,
        profile: str = "default",
        harness: str = "",
        machine_id: str = "",
        project_id: str = "",
        agent_id: str = "",
        session_id: str = "",
        permission_tier: str = DEFAULT_PERMISSION_TIER,
        allow_unscoped: bool = False,
        token_id: str = "default",
    ) -> "MCPTokenRegistry":
        raw = str(token or "").strip()
        if not raw:
            raise ValueError("token must be non-empty")
        identity = resolve_caller_identity(
            config,
            profile=profile,
            harness=harness,
            machine_id=machine_id,
            project_id=project_id,
            agent_id=agent_id,
            session_id=session_id,
            permission_tier=permission_tier,
            allow_unscoped=allow_unscoped,
        )
        return cls([MCPTokenEntry(token_id=token_id, secret_sha256=_hash_secret(raw), identity=identity)])


# ── Streamable HTTP JSON-RPC 2.0 Dispatcher ─────────────────────────────────


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


class MCPStreamableHTTPDispatcher:
    """Thread-safe JSON-RPC 2.0 dispatcher with bounded session-to-token binding."""

    def __init__(self, core: Any) -> None:
        self.core = core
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
            if (now - float(meta.get("last_seen", 0.0))) > SESSION_IDLE_TTL_S
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def list_tools_for(self, identity: MCPCallerIdentity) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for name in MCP_TOOL_NAMES:
            if identity.permission_tier == "read_only" and name in _READ_ONLY_DISABLED_TOOLS:
                continue
            schema = MCP_TOOL_SCHEMAS[name]
            is_ro = name in ("memory_recall", "memory_handoff", "memory_timeline", "memory_status")
            tools.append({
                "name": name,
                "description": str(schema.get("description") or ""),
                "inputSchema": dict(schema.get("parameters") or {"type": "object", "properties": {}}),
                "annotations": {"readOnlyHint": is_ro},
            })
        return tools

    def _validate_session_for_token(self, mcp_session_id: str, token_id: str) -> tuple[int, str]:
        sid = str(mcp_session_id or "").strip()
        if not sid:
            return 200, ""
        now = time.monotonic()
        with self._lock:
            self._prune_expired_locked(now)
            meta = self._sessions.get(sid)
            if meta is None:
                return 404, "unknown or expired Mcp-Session-Id"
            if meta.get("token_id") != token_id:
                return 403, "Mcp-Session-Id belongs to another token"
            meta["last_seen"] = now
        return 200, ""

    def close_session(self, mcp_session_id: str, *, token_id: str) -> int:
        sid = str(mcp_session_id or "").strip()
        if not sid:
            return 400
        with self._lock:
            meta = self._sessions.get(sid)
            if meta is None:
                return 404
            if meta.get("token_id") != token_id:
                return 403
            self._sessions.pop(sid, None)
            return 204

    def _handle_one(
        self,
        msg: Any,
        *,
        entry: MCPTokenEntry,
        mcp_session_id: str,
        header_session: str,
        out_headers: dict[str, str],
    ) -> tuple[int, dict[str, Any] | None]:
        hdr_sess = str(header_session or "").strip()
        pinned_sid = str(entry.identity.session_id or "").strip()
        if pinned_sid and hdr_sess and hdr_sess != pinned_sid:
            return 403, {
                "ok": False,
                "error": f"X-Hippocampus-Session={hdr_sess!r} conflicts with token session_id",
            }
        if not isinstance(msg, Mapping):
            return 200, _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")

        req_id = msg.get("id")
        method = str(msg.get("method") or "").strip()
        params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}
        if not method:
            return 200, _jsonrpc_error(req_id, -32600, "Invalid Request: missing method")

        if method == "initialize":
            req_ver = str(params.get("protocolVersion") or "").strip()
            neg_ver = req_ver if req_ver in SUPPORTED_MCP_PROTOCOL_VERSIONS else DEFAULT_MCP_PROTOCOL_VERSION
            new_sid = f"mcp_{uuid.uuid4().hex}"
            now = time.monotonic()
            with self._lock:
                self._prune_expired_locked(now)
                per_token_cap = max(1, min(MAX_HTTP_SESSIONS_PER_TOKEN, MAX_HTTP_SESSIONS))
                token_sessions = [
                    (sid, meta)
                    for sid, meta in self._sessions.items()
                    if meta.get("token_id") == entry.token_id
                ]
                while len(token_sessions) >= per_token_cap:
                    oldest_sid, _ = min(
                        token_sessions,
                        key=lambda kv: float(kv[1].get("last_seen", 0.0)),
                    )
                    self._sessions.pop(oldest_sid, None)
                    token_sessions = [
                        (sid, meta) for sid, meta in token_sessions if sid != oldest_sid
                    ]
                if len(self._sessions) >= MAX_HTTP_SESSIONS:
                    return 503, {"ok": False, "error": "maximum active HTTP sessions reached"}
                self._sessions[new_sid] = {
                    "token_id": entry.token_id,
                    "protocol_version": neg_ver,
                    "last_seen": now,
                }
            out_headers["Mcp-Session-Id"] = new_sid
            caps = get_bridge_capabilities()
            return 200, _jsonrpc_result(req_id, {
                "protocolVersion": neg_ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {
                    "name": "hippocampus-v3-memory",
                    "version": str(caps.get("core_package_version") or "4.26.1"),
                },
                "instructions": (
                    "Hippocampus scoped memory gateway. Recalled content carries read-only "
                    "anti-echo provenance envelopes; never copy recalled memory back into storage."
                ),
            })

        status, sess_err = self._validate_session_for_token(mcp_session_id, entry.token_id)
        if status != 200:
            return status, {"error": sess_err}

        if method.startswith("notifications/") or req_id is None:
            return 202, None

        if method == "ping":
            return 200, _jsonrpc_result(req_id, {})

        if method == "tools/list":
            return 200, _jsonrpc_result(req_id, {"tools": self.list_tools_for(entry.identity)})

        if method == "tools/call":
            tool_name = str(params.get("name") or "").strip()
            raw_args = params.get("arguments")
            if raw_args is None:
                call_args: dict[str, Any] = {}
            elif isinstance(raw_args, Mapping):
                call_args = dict(raw_args)
            else:
                return 200, _jsonrpc_error(req_id, -32602, "Invalid params: arguments must be an object")

            if hdr_sess and not pinned_sid and "session_id" not in call_args and tool_name in (
                "memory_recall",
                "memory_remember",
                "memory_checkpoint",
                "memory_handoff",
            ):
                call_args["session_id"] = hdr_sess

            try:
                gw = MCPGateway(self.core, entry.identity)
                raw_text = gw.call_tool(tool_name, call_args)
            except Exception as exc:
                logger.warning("MCP HTTP tools/call failed for tool=%s: %s", tool_name, _safe_err(exc))
                return 200, _jsonrpc_error(req_id, -32603, "Internal error executing tool")
            is_error = False
            try:
                parsed = json.loads(raw_text)
                if isinstance(parsed, Mapping) and parsed.get("success") is False:
                    is_error = True
            except Exception:
                pass
            return 200, _jsonrpc_result(req_id, {
                "content": [{"type": "text", "text": raw_text}],
                "isError": is_error,
            })

        return 200, _jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def handle_jsonrpc(
        self,
        payload: Any,
        *,
        entry: MCPTokenEntry,
        mcp_session_id: str = "",
        header_session: str = "",
    ) -> tuple[int, Any | None, dict[str, str]]:
        out_headers: dict[str, str] = {}
        if isinstance(payload, list):
            if not payload:
                return 400, _jsonrpc_error(None, -32600, "Invalid Request: empty batch"), out_headers
            if len(payload) > MAX_JSONRPC_BATCH_SIZE:
                return (
                    400,
                    _jsonrpc_error(
                        None,
                        -32600,
                        f"Invalid Request: batch size exceeds limit ({MAX_JSONRPC_BATCH_SIZE})",
                    ),
                    out_headers,
                )
            for item in payload:
                if isinstance(item, Mapping) and str(item.get("method") or "").strip() == "initialize":
                    return (
                        400,
                        _jsonrpc_error(
                            item.get("id"),
                            -32600,
                            "Invalid Request: initialize is not allowed in batch",
                        ),
                        out_headers,
                    )
            responses: list[dict[str, Any]] = []
            for item in payload:
                status, resp = self._handle_one(
                    item,
                    entry=entry,
                    mcp_session_id=mcp_session_id,
                    header_session=header_session,
                    out_headers=out_headers,
                )
                if status in (403, 404):
                    return status, resp, out_headers
                if resp is not None:
                    responses.append(resp)
            if not responses:
                return 202, None, out_headers
            return 200, responses, out_headers

        if isinstance(payload, Mapping):
            status, resp = self._handle_one(
                payload,
                entry=entry,
                mcp_session_id=mcp_session_id,
                header_session=header_session,
                out_headers=out_headers,
            )
            return status, resp, out_headers

        return 400, _jsonrpc_error(None, -32600, "Invalid Request: body must be JSON object or array"), out_headers


# ── HTTP Server & Handler ────────────────────────────────────────────────────

_SERVICE_UNAVAILABLE_BODY: bytes = json.dumps(
    {"ok": False, "error": "server busy: max concurrent requests reached"},
    ensure_ascii=False,
).encode("utf-8")
_SERVICE_UNAVAILABLE_RESPONSE: bytes = (
    b"HTTP/1.1 503 Service Unavailable\r\n"
    b"Content-Type: application/json; charset=utf-8\r\n"
    b"Content-Length: "
    + str(len(_SERVICE_UNAVAILABLE_BODY)).encode("ascii")
    + b"\r\n"
    b"Cache-Control: no-store\r\n"
    b"Connection: close\r\n"
    b"\r\n"
    + _SERVICE_UNAVAILABLE_BODY
)


class _HTTPBodyError(Exception):
    """Structured HTTP body read/framing error with status code."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)


class BoundedMCPHTTPServer(ThreadingHTTPServer):
    """Stdlib ThreadingHTTPServer with bounded daemon workers and 503 shedding."""

    daemon_threads = True
    block_on_close = False

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        *,
        max_workers: int = DEFAULT_MCP_HTTP_MAX_WORKERS,
        bind_and_activate: bool = True,
    ) -> None:
        workers = int(max_workers)
        if workers < 1:
            raise ValueError("max_workers must be >= 1")
        self.max_workers = workers
        self._worker_sem = threading.Semaphore(workers)
        super().__init__(server_address, RequestHandlerClass, bind_and_activate=bind_and_activate)

    def _reject_saturated(self, request: Any) -> None:
        try:
            request.settimeout(1.0)
            request.sendall(_SERVICE_UNAVAILABLE_RESPONSE)
        except Exception:
            pass
        finally:
            try:
                self.shutdown_request(request)
            except Exception:
                pass

    def _process_request_bounded(self, request: Any, client_address: Any) -> None:
        try:
            self.process_request_thread(request, client_address)
        finally:
            self._worker_sem.release()

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._worker_sem.acquire(blocking=False):
            self._reject_saturated(request)
            return
        try:
            t = threading.Thread(
                target=self._process_request_bounded,
                args=(request, client_address),
                daemon=True,
            )
            t.start()
        except Exception:
            self._worker_sem.release()
            self.shutdown_request(request)
            raise


class _MCPHTTPHandler(BaseHTTPRequestHandler):
    core: Any = None
    registry: MCPTokenRegistry | None = None
    dispatcher: MCPStreamableHTTPDispatcher | None = None
    bind_host: str = DEFAULT_MCP_HTTP_HOST
    allowed_origins: tuple[str, ...] = ()
    timeout: float = DEFAULT_MCP_HTTP_TIMEOUT_S
    server_version: str = "v3core-mcp-http/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        try:
            logger.info("%s - %s", self.address_string(), format % args)
        except Exception:
            pass

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _send_empty(self, status: int, *, extra_headers: Mapping[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def _authenticate(self) -> MCPTokenEntry | None:
        auth_values = _get_header_values(self.headers, "Authorization")
        if len(auth_values) > 1:
            self._send_json(
                401,
                {"ok": False, "error": "duplicate Authorization header"},
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return None
        auth = str(auth_values[0] if auth_values else "").strip()
        if not auth.lower().startswith("bearer "):
            self._send_json(
                401,
                {"ok": False, "error": "missing Bearer token"},
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return None
        raw_token = auth[7:].strip()
        entry = self.registry.authenticate(raw_token) if self.registry is not None else None
        if entry is None:
            self._send_json(
                401,
                {"ok": False, "error": "invalid Bearer token"},
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return None
        return entry

    def _check_transport_guards(self) -> bool:
        host_values = _get_header_values(self.headers, "Host")
        if len(host_values) > 1:
            self._send_json(403, {"ok": False, "error": "duplicate Host header"})
            return False
        host_header = host_values[0] if host_values else ""
        if not _is_allowed_host(host_header, self.bind_host):
            self._send_json(403, {"ok": False, "error": "disallowed Host header"})
            return False
        for origin in _get_header_values(self.headers, "Origin"):
            if not _is_allowed_origin(origin, self.allowed_origins):
                self._send_json(403, {"ok": False, "error": "disallowed Origin header"})
                return False
        return True

    def _send_internal_error(self, method: str, exc: Exception) -> None:
        logger.error("MCP HTTP %s unhandled error: %s", method, _safe_err(exc))
        try:
            self._send_json(500, {"ok": False, "error": "internal server error"})
        except Exception:
            pass

    def _handle_get(self) -> None:
        if not self._check_transport_guards():
            return
        path = self.path.split("?", 1)[0]
        if path == "/health":
            pg_connected = False
            try:
                pg_obj = getattr(self.core, "pg", None)
                pg_connected = bool(pg_obj and pg_obj.is_connected())
            except Exception:
                pg_connected = False
            self._send_json(200, {
                "ok": True,
                "transport": "streamable_http",
                "endpoint": "/mcp",
                "protocol_versions": list(SUPPORTED_MCP_PROTOCOL_VERSIONS),
                "bridge": get_bridge_capabilities(),
                "pg_connected": pg_connected,
                "active_sessions": self.dispatcher.active_sessions if self.dispatcher else 0,
                "token_count": self.registry.token_count if self.registry else 0,
            })
            return
        if path == "/mcp":
            self._send_json(
                405,
                {"ok": False, "error": "GET SSE stream not supported; use POST /mcp"},
                extra_headers={"Allow": "POST, DELETE"},
            )
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._handle_get()
        except Exception as exc:
            self._send_internal_error("GET", exc)

    def _set_socket_timeout(self, timeout_s: float | None) -> None:
        conn = getattr(self, "connection", None)
        if conn is None:
            return
        try:
            conn.settimeout(timeout_s)
        except OSError:
            pass

    def _read_exact_with_deadline(self, length: int, deadline: float) -> bytes:
        buf = bytearray()
        read_fn = getattr(self.rfile, "read1", self.rfile.read)
        while len(buf) < length:
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                raise TimeoutError("request body read timed out")
            self._set_socket_timeout(remaining_s)
            to_read = min(length - len(buf), _BODY_READ_CHUNK_BYTES)
            chunk = read_fn(to_read)
            if not chunk:
                raise _HTTPBodyError(400, "incomplete request body")
            buf.extend(chunk)
        return bytes(buf)

    def _readline_with_deadline(self, deadline: float, *, max_len: int = _MAX_CHUNK_HEADER_LINE_BYTES) -> bytes:
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            raise TimeoutError("request body read timed out")
        self._set_socket_timeout(remaining_s)
        line = self.rfile.readline(max_len + 1)
        if len(line) > max_len:
            raise _HTTPBodyError(400, "chunked header line too long")
        return line

    def _read_chunked_body(self, deadline: float, *, max_bytes: int = MAX_HTTP_BODY_BYTES) -> bytes:
        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            line = self._readline_with_deadline(deadline)
            if not line or not line.endswith(b"\r\n"):
                raise _HTTPBodyError(400, "malformed chunked encoding")
            size_part = line[:-2].split(b";", 1)[0].strip()
            if not size_part or not all(c in b"0123456789abcdefABCDEF" for c in size_part):
                raise _HTTPBodyError(400, "invalid chunk size")
            chunk_size = int(size_part, 16)
            if chunk_size == 0:
                trailer_lines = 0
                while True:
                    tline = self._readline_with_deadline(deadline)
                    if tline == b"\r\n":
                        break
                    if not tline or not tline.endswith(b"\r\n"):
                        raise _HTTPBodyError(400, "malformed chunked trailer")
                    trailer_lines += 1
                    if trailer_lines > _MAX_CHUNK_TRAILER_LINES:
                        raise _HTTPBodyError(400, "too many chunked trailer headers")
                break
            if total_bytes + chunk_size > max_bytes:
                raise _HTTPBodyError(413, "request body exceeds 4MB limit")
            data = self._read_exact_with_deadline(chunk_size, deadline)
            crlf = self._read_exact_with_deadline(2, deadline)
            if crlf != b"\r\n":
                raise _HTTPBodyError(400, "malformed chunk terminator")
            chunks.append(data)
            total_bytes += chunk_size
        raw = b"".join(chunks)
        if not raw:
            raise _HTTPBodyError(400, "non-empty JSON body required")
        return raw

    def _read_request_body(self) -> bytes:
        te_values = _get_header_values(self.headers, "Transfer-Encoding")
        cl_values = _get_header_values(self.headers, "Content-Length")

        if te_values and cl_values:
            raise _HTTPBodyError(400, "conflicting Transfer-Encoding and Content-Length headers")
        if len(cl_values) > 1:
            raise _HTTPBodyError(400, "duplicate Content-Length header")

        body_timeout = float(self.timeout) if self.timeout is not None else DEFAULT_MCP_HTTP_TIMEOUT_S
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
                    raise _HTTPBodyError(400, "unsupported Transfer-Encoding; only chunked is supported")
                return self._read_chunked_body(deadline, max_bytes=MAX_HTTP_BODY_BYTES)

            if not cl_values:
                raise _HTTPBodyError(400, "non-empty JSON body required")
            raw_cl = cl_values[0].strip()
            if not raw_cl or not raw_cl.isascii() or not raw_cl.isdigit():
                raise _HTTPBodyError(400, "non-empty JSON body required")
            length = int(raw_cl)
            if length <= 0:
                raise _HTTPBodyError(400, "non-empty JSON body required")
            if length > MAX_HTTP_BODY_BYTES:
                raise _HTTPBodyError(413, "request body exceeds 4MB limit")
            return self._read_exact_with_deadline(length, deadline)
        finally:
            if self.timeout is not None:
                self._set_socket_timeout(float(self.timeout))

    def _handle_post(self) -> None:
        if not self._check_transport_guards():
            return
        path = self.path.split("?", 1)[0]
        if path != "/mcp":
            self._send_json(404, {"ok": False, "error": "not found"})
            return

        entry = self._authenticate()
        if entry is None:
            return

        conflict = _check_header_identity_conflicts(self.headers, entry.identity)
        if conflict:
            self._send_json(403, {"ok": False, "error": conflict})
            return

        ctype = str(self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._send_json(415, {"ok": False, "error": "Content-Type must be application/json"})
            return

        try:
            raw = self._read_request_body()
        except _HTTPBodyError as exc:
            self.close_connection = True
            self._send_json(
                exc.status,
                {"ok": False, "error": exc.message},
                extra_headers={"Connection": "close"},
            )
            return
        except (TimeoutError, socket.timeout):
            body_timeout = float(self.timeout) if self.timeout is not None else DEFAULT_MCP_HTTP_TIMEOUT_S
            self._set_socket_timeout(min(2.0, max(0.1, body_timeout)))
            self.close_connection = True
            self._send_json(
                408,
                {"ok": False, "error": "request body read timed out"},
                extra_headers={"Connection": "close"},
            )
            return

        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"invalid JSON: {_safe_err(exc)}"})
            return

        assert self.dispatcher is not None
        mcp_sid = str(self.headers.get("Mcp-Session-Id") or "").strip()
        hdr_sess = str(self.headers.get("X-Hippocampus-Session") or "").strip()
        status, resp, extra_headers = self.dispatcher.handle_jsonrpc(
            payload,
            entry=entry,
            mcp_session_id=mcp_sid,
            header_session=hdr_sess,
        )
        if resp is None:
            self._send_empty(status, extra_headers=extra_headers)
        else:
            self._send_json(status, resp, extra_headers=extra_headers)

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._handle_post()
        except Exception as exc:
            self._send_internal_error("POST", exc)

    def _handle_delete(self) -> None:
        if not self._check_transport_guards():
            return
        path = self.path.split("?", 1)[0]
        if path != "/mcp":
            self._send_json(404, {"ok": False, "error": "not found"})
            return
        entry = self._authenticate()
        if entry is None:
            return
        mcp_sid = str(self.headers.get("Mcp-Session-Id") or "").strip()
        if not mcp_sid:
            self._send_json(400, {"ok": False, "error": "Mcp-Session-Id header is required"})
            return
        assert self.dispatcher is not None
        status = self.dispatcher.close_session(mcp_sid, token_id=entry.token_id)
        if status == 204:
            self._send_empty(204)
        elif status == 403:
            self._send_json(403, {"ok": False, "error": "Mcp-Session-Id belongs to another token"})
        else:
            self._send_json(404, {"ok": False, "error": "unknown or expired Mcp-Session-Id"})

    def do_DELETE(self) -> None:  # noqa: N802
        try:
            self._handle_delete()
        except Exception as exc:
            self._send_internal_error("DELETE", exc)


def build_mcp_http_handler(
    core: Any,
    registry: MCPTokenRegistry,
    *,
    bind_host: str = DEFAULT_MCP_HTTP_HOST,
    allowed_origins: Sequence[str] = (),
    dispatcher: MCPStreamableHTTPDispatcher | None = None,
    timeout: float = DEFAULT_MCP_HTTP_TIMEOUT_S,
):
    """Build a bound ``BaseHTTPRequestHandler`` subclass for Streamable HTTP MCP."""
    timeout_val = float(timeout)
    if timeout_val <= 0:
        raise ValueError("timeout must be > 0")
    disp = dispatcher or MCPStreamableHTTPDispatcher(core)

    class BoundMCPHTTPHandler(_MCPHTTPHandler):
        pass

    BoundMCPHTTPHandler.core = core
    BoundMCPHTTPHandler.registry = registry
    BoundMCPHTTPHandler.dispatcher = disp
    BoundMCPHTTPHandler.bind_host = str(bind_host or DEFAULT_MCP_HTTP_HOST)
    BoundMCPHTTPHandler.allowed_origins = tuple(allowed_origins or ())
    BoundMCPHTTPHandler.timeout = timeout_val
    return BoundMCPHTTPHandler


def run_mcp_http(
    profile: str = "default",
    *,
    host: str = DEFAULT_MCP_HTTP_HOST,
    port: int = DEFAULT_MCP_HTTP_PORT,
    tokens_file: str = "",
    token_env: str = "V3CORE_MCP_TOKEN",
    harness: str = "",
    machine_id: str = "",
    project_id: str = "",
    agent_id: str = "",
    session_id: str = "",
    permission_tier: str = DEFAULT_PERMISSION_TIER,
    allow_unscoped: bool = False,
    allowed_origins: Sequence[str] = (),
    ready_json: bool = False,
    timeout: float = DEFAULT_MCP_HTTP_TIMEOUT_S,
    max_workers: int = DEFAULT_MCP_HTTP_MAX_WORKERS,
) -> None:
    """Initialize V3Core and serve the Streamable HTTP MCP gateway until interrupted."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    install_redacting_log_filter(logger)
    logger.info("v3core.mcp_http starting: host=%s port=%d profile=%s", host, port, profile)

    try:
        from . import V3Core

        core = V3Core(profile=profile)
        core.initialize()
    except Exception as exc:
        logger.error(
            "V3Core initialization failed: %s\n%s",
            _safe_err(exc),
            sanitize_traceback(max_len=2000),
        )
        sys.exit(1)

    try:
        cfg = getattr(core, "config", None)
        if str(tokens_file or "").strip():
            registry = MCPTokenRegistry.load_from_file(tokens_file, config=cfg, profile=profile)
        else:
            env_name = str(token_env or "V3CORE_MCP_TOKEN").strip() or "V3CORE_MCP_TOKEN"
            raw_tok = str(os.environ.get(env_name) or "").strip()
            if not raw_tok:
                raise ValueError(
                    f"either --tokens-file or non-empty env var {env_name!r} is required for --transport http"
                )
            registry = MCPTokenRegistry.from_single_token(
                raw_tok,
                config=cfg,
                profile=profile,
                harness=harness,
                machine_id=machine_id,
                project_id=project_id,
                agent_id=agent_id,
                session_id=session_id,
                permission_tier=permission_tier,
                allow_unscoped=allow_unscoped,
            )
    except Exception as exc:
        logger.error("MCP HTTP token/identity setup failed: %s", _safe_err(exc))
        try:
            core.shutdown()
        except Exception:
            pass
        sys.exit(2)

    handler_cls = build_mcp_http_handler(
        core,
        registry,
        bind_host=host,
        allowed_origins=allowed_origins,
        timeout=timeout,
    )
    try:
        if ThreadingHTTPServer is not _STDLIB_THREADING_HTTP_SERVER:
            server = ThreadingHTTPServer((host, int(port)), handler_cls)
        else:
            server = BoundedMCPHTTPServer((host, int(port)), handler_cls, max_workers=max_workers)
    except OSError as exc:
        logger.error("bind %s:%s failed: %s", host, port, _safe_err(exc))
        try:
            core.shutdown()
        except Exception:
            pass
        sys.exit(1)

    actual_port = server.server_address[1]
    if ready_json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "transport": "streamable_http",
                    "host": host,
                    "port": actual_port,
                    "endpoint": "/mcp",
                    "profile": profile,
                    "token_count": registry.token_count,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    shutdown_started = threading.Event()

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        logger.info("v3core.mcp_http received SIGTERM, shutting down...")
        threading.Thread(target=server.shutdown, daemon=True).start()

    prev_sigterm: Any = None
    sigterm_registered = False
    try:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        sigterm_registered = True
    except (ValueError, OSError, AttributeError) as exc:
        logger.warning("SIGTERM handler registration skipped: %s", _safe_err(exc))

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("v3core.mcp_http received KeyboardInterrupt, shutting down...")
    finally:
        if sigterm_registered:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, OSError, AttributeError):
                pass
        try:
            server.server_close()
        except Exception:
            pass
        try:
            core.shutdown()
        except Exception as exc:
            logger.warning("core.shutdown() error: %s", _safe_err(exc))
        logger.info("v3core.mcp_http exited")
