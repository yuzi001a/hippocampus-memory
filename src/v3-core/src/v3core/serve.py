"""v3-core HTTP serve 模式 — 让外部进程 (Node/dsh 等) 通过 HTTP 调用 v3 记忆能力

零新依赖: 仅用标准库 http.server + json + threading.
线程模型: ThreadingHTTPServer, 每个请求一个 daemon 线程.
"""
from __future__ import annotations
import contextlib
import inspect
import json
import logging
import os
import signal
import socket
import sys
import threading
import traceback
import time
from http.server import BaseHTTPRequestHandler
from typing import Any, Mapping, Optional

from . import _safe_err
from .http_authz import (
    AuthorizedRequest,
    authorize_http_request,
)
from .http_transport import (
    BoundedLocalHTTPServer,
    DEFAULT_MAX_WORKERS,
    DEFAULT_SHUTDOWN_DRAIN_S,
    DEFAULT_SOCKET_TIMEOUT_S,
    HTTPBodyError,
    MAX_HTTP_BODY_BYTES,
    SessionTokenBinder,
    build_ready_payload,
    check_transport_guards,
    get_header_values as _get_header_values,
    has_disallowed_origin as _has_disallowed_origin,
    is_allowed_host as _is_allowed_host,
    read_request_body,
    set_socket_timeout,
    verify_bearer_token,
)
from .reliability.redaction import (
    install_redacting_log_filter,
    sanitize_traceback,
    sanitize_url,
)

logger = logging.getLogger("v3core.serve")

# B01 bounded message buffer.  The buffer is a performance/short-term
# convenience ONLY: durable event identity lives on disk (accepted
# tombstones), so correctness never depends on restoring this state.
MAX_BUFFER_SESSIONS = 32
MAX_BUFFER_EVENTS_PER_SESSION = 500
BUFFER_IDLE_TTL_S = 6 * 3600

DEFAULT_SERVE_TOKEN_ENV: str = "V3CORE_SERVE_TOKEN"


# ── 工具 dispatch: v3hermes handle_tool_call 的等价物 ──
# v3_prefetch / v3_get_message_context 走 core 方法; 其余走 v3core.tools._handle_tool
def _dispatch_tool(core, name: str, args: dict, *, effective_config: Any = None) -> str:
    """把 /tool 请求按 v3hermes.V3HermesProvider.handle_tool_call 的方式转发.

    返回字符串 (与 v3-hermes handle_tool_call 一致).
    """
    if name == "v3_prefetch":
        try:
            from .prefetch import host_prefetch
            if effective_config is not None:
                return host_prefetch(
                    core,
                    args,
                    session_id=args.get("session_id", ""),
                    effective_config=effective_config,
                )
            return host_prefetch(core, args, session_id=args.get("session_id", ""))
        except Exception as e:
            return json.dumps({"success": False, "error": _safe_err(e)}, ensure_ascii=False)
    if name == "v3_get_message_context":
        try:
            from .memory_scope import ScopeEnforcementError, enforce_read_scope

            _cfg = (
                effective_config
                if effective_config is not None
                else (getattr(core, "config", None) or getattr(core, "_config", None))
            )
            _active_sid = str(getattr(core, "_active_session_id", "") or "").strip()
            resolved = enforce_read_scope(
                _cfg,
                session_id=str(args.get("session_id") or "").strip(),
                active_session_id=_active_sid,
                project_id=str(args.get("project_id") or ""),
                agent_id=str(args.get("agent_id") or ""),
                include_scopes=args.get("include_scopes"),
            )
            if resolved.read_context is not None:
                result = core.get_message_context(
                    args.get("source_id", ""),
                    read_context=resolved.read_context,
                )
            else:
                result = core.get_message_context(args.get("source_id", ""))
            return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        except ScopeEnforcementError as e:
            return json.dumps(e.to_tool_payload(), ensure_ascii=False)
        except Exception as e:
            return json.dumps({"success": False, "error": _safe_err(e)}, ensure_ascii=False)
    # 其余走 v3core.tools._handle_tool (与 v3hermes 一致)，并把 core 作用域
    # 一并转发：契约见 v3hermes/provider.py —— 工具内部不得再无参
    # resolve_config()，否则非默认 profile 的 MCP/HTTP 调用会静默落到
    # default profile 的库上（跨 profile 读写错误 DB）。
    from .tools import handle_tool_call as _core_handle_tool
    _cfg = effective_config if effective_config is not None else getattr(core, "config", None)
    _pool = getattr(core, "pg_pool", None)
    if _pool is None:
        _pool = getattr(core, "_pg_pool", None)
    return _core_handle_tool(
        name,
        args,
        core=core,
        effective_config=_cfg,
        pool=_pool,
        pg_pool=_pool,
        runtime_context=_pool is not None,
    )


# ── 健康状态检测 ──
def _check_pg(core) -> bool:
    try:
        return bool(core.pg and core.pg.is_connected())
    except Exception:
        return False


def _check_embed(core) -> bool:
    """Embed 可用性检查：只接受工厂产出的完整配置。"""
    try:
        from .embedding import safe_embed_cfg
        cfg = safe_embed_cfg(core.config)
        if cfg is None:
            return False
        # endpoint 配置存在且 profile 完整才视为 embed 可用; pg 未连则不可用
        if not _check_pg(core):
            return False
        return bool(cfg.get("endpoint"))
    except ValueError as e:
        logger.error("embed 配置不完整，健康检查判定不可用: %s", _safe_err(e)[:160])
        return False
    except Exception:
        return False


# ── HTTP 安全校验 ──
def _is_json_content_type(headers) -> bool:
    """仅接受 application/json（忽略 charset 等参数），阻断浏览器 text/plain 简单请求 CSRF。"""
    raw = (headers.get("Content-Type") or "") if headers is not None else ""
    media_type = raw.split(";", 1)[0].strip().lower()
    return media_type == "application/json"


# ── Handler ──
class _Handler(BaseHTTPRequestHandler):
    # 由 build_handler 注入
    core: Any = None
    msg_buffer: dict[str, list[dict]] = {}
    buffer_last_seen: dict[str, float] = {}
    buffer_lock: threading.RLock = threading.RLock()
    bind_host: str = "127.0.0.1"
    registry: Any = None
    require_auth: bool = False
    session_binder: Optional[SessionTokenBinder] = None
    server_version: str = "v3core-serve/1.0"
    timeout: Optional[float] = DEFAULT_SOCKET_TIMEOUT_S

    # 静音 BaseHTTPServer 默认 access log — 我们有自己的 logger
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        try:
            logger.info("%s - %s", self.address_string(), format % args)
        except Exception:
            pass

    # ── 工具方法 ──
    def _send_json(
        self,
        status: int,
        payload: dict,
        *,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        try:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except Exception as e:
            body = json.dumps({"ok": False, "error": f"encode failed: {_safe_err(e)}"}).encode("utf-8")
            status = 500
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            self.close_connection = True
        except Exception:
            pass

    def _read_body(self) -> Optional[dict]:
        try:
            raw = read_request_body(
                self.rfile,
                self.headers,
                connection=getattr(self, "connection", None),
                timeout=self.timeout,
                default_timeout=DEFAULT_SOCKET_TIMEOUT_S,
                max_bytes=MAX_HTTP_BODY_BYTES,
                empty_error="empty body",
            )
        except HTTPBodyError:
            raise
        except (TimeoutError, socket.timeout) as e:
            self.close_connection = True
            logger.warning("读取请求体超时: %s", _safe_err(e))
            raise
        except Exception as e:
            raise ValueError(f"read body failed: {_safe_err(e)}")
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as e:
            raise ValueError(f"json parse failed: {_safe_err(e)}")
        if not isinstance(data, dict):
            raise ValueError("body must be JSON object")
        return data

    def _check_transport_guards(self) -> bool:
        headers = getattr(self, "headers", None)
        err = check_transport_guards(
            headers,
            bind_host=self.bind_host,
            origin_error="cross-origin requests are not allowed",
        )
        if err is not None:
            status, message = err
            self._send_json(status, {"ok": False, "error": message})
            return False
        return True

    def _authenticate_request(self) -> tuple[bool, Any | None]:
        """Enforce staged Bearer authentication and return ``(ok, token_entry)``."""
        if self.registry is None and not self.require_auth:
            return True, None
        headers = getattr(self, "headers", None)
        entry, err = verify_bearer_token(headers, self.registry)
        if err is not None:
            status, message = err
            self._send_json(
                status,
                {"ok": False, "error": message},
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return False, None
        return True, entry

    def _authorize_request(
        self,
        method: str,
        route: str,
        entry: Any | None,
        *,
        raw_query: Mapping[str, list[str]] | None = None,
        body: Mapping[str, Any] | None = None,
    ) -> AuthorizedRequest | None:
        """Run shared HTTP authorization (headers, permission tier, scope, session binding)."""
        self._current_authz = None
        authz, err = authorize_http_request(
            method=method,
            route=route,
            headers=getattr(self, "headers", None),
            entry=entry,
            base_config=getattr(self.core, "config", None),
            session_binder=getattr(self, "session_binder", None),
            raw_query=raw_query,
            body=body,
        )
        if err is not None:
            status, payload = err
            self._send_json(status, payload)
            return None
        self._current_authz = authz
        return authz

    # ── 路由 ──
    def do_GET(self) -> None:  # noqa: N802
        from urllib.parse import parse_qs, urlparse

        try:
            if not self._check_transport_guards():
                return
            if self.path == "/health" or self.path.startswith("/health?"):
                pg_ok = _check_pg(self.core)
                embed_ok = _check_embed(self.core)
                cfg = getattr(self.core, "config", None) if self.core is not None else None
                payload = {
                    "ok": True,
                    "pg": pg_ok,
                    "embed": embed_ok,
                    "core": "initialized" if self.core is not None else "missing",
                }
                try:
                    from .pipeline_progress import collect_live_pending_health
                    base = (
                        self.core._get_base_path()
                        if (self.core is not None and callable(getattr(self.core, "_get_base_path", None)))
                        else None
                    )
                    live_pending = collect_live_pending_health(base, config=cfg)
                    payload["pending_live_markers"] = live_pending["pending_live_markers"]
                    payload["oldest_pending_live_age_s"] = live_pending["oldest_pending_live_age_s"]
                    payload["live_pending_degraded"] = live_pending["degraded"]
                except Exception as e:
                    logger.warning("/health live_pending 指标采集失败: %s", _safe_err(e))
                    payload["pending_live_markers"] = None
                    payload["oldest_pending_live_age_s"] = None
                    payload["live_pending_degraded"] = False
                try:
                    from .bridge_contract import get_bridge_capabilities
                    payload.update(get_bridge_capabilities())
                except Exception as e:
                    logger.warning("/health capability 注入失败: %s", _safe_err(e))
                try:
                    from .tools.health import collect_sanitized_recall_observability
                    obs = collect_sanitized_recall_observability(cfg)
                    payload["m2"] = obs["m2"]
                    payload["abstention"] = obs["abstention"]
                    payload["delivery_baseline"] = obs["delivery_baseline"]
                    payload["recall_latency"] = obs["recall_latency"]
                except Exception as e:
                    logger.warning("/health recall observability 采集失败: %s", _safe_err(e))
                self._send_json(200, payload)
                return
            if self.path == "/status" or self.path.startswith("/status?"):
                auth_ok, entry = self._authenticate_request()
                if not auth_ok:
                    return
                qs = parse_qs(urlparse(self.path).query)
                authz = self._authorize_request("GET", "/status", entry, raw_query=qs)
                if authz is None:
                    return
                self._handle_status()
                return
            if self.path == "/" or self.path.startswith("/?"):
                self._send_json(200, {
                    "ok": True,
                    "service": "v3core-serve",
                    "endpoints": [
                        "GET /health",
                        "GET /status",
                        "GET /checkpoints",
                        "GET /handoff",
                        "POST /events",
                        "POST /prefetch",
                        "POST /tool",
                        "POST /crl/evaluate",
                        "POST /checkpoints",
                    ],
                })
                return
            if self.path == "/checkpoints" or self.path.startswith("/checkpoints?"):
                auth_ok, entry = self._authenticate_request()
                if not auth_ok:
                    return
                qs = parse_qs(urlparse(self.path).query)
                authz = self._authorize_request("GET", "/checkpoints", entry, raw_query=qs)
                if authz is None:
                    return
                self._handle_get_checkpoints()
                return
            if self.path == "/handoff" or self.path.startswith("/handoff?"):
                auth_ok, entry = self._authenticate_request()
                if not auth_ok:
                    return
                qs = parse_qs(urlparse(self.path).query)
                authz = self._authorize_request("GET", "/handoff", entry, raw_query=qs)
                if authz is None:
                    return
                self._handle_get_handoff()
                return
            self._send_json(404, {"ok": False, "error": f"not found: {sanitize_url(self.path)}"})
        except Exception as e:
            logger.error(
                "GET %s 异常: %s\n%s",
                sanitize_url(self.path),
                _safe_err(e),
                sanitize_traceback(),
            )
            self._send_json(500, {"ok": False, "error": _safe_err(e)})

    def _handle_status(self) -> None:
        from .pipeline_progress import collect_pipeline_progress

        base = self.core._get_base_path() if self.core is not None else None
        cfg = self.core.config if self.core is not None else None
        try:
            with contextlib.ExitStack() as stack:
                conn = None
                if self.core is not None:
                    if self.core.pg_pool is not None:
                        conn = stack.enter_context(self.core.pg.lease(timeout=1.0))
                    elif cfg is not None and cfg.get("storage", {}).get("pg"):
                        conn = self.core.pg.open_side_connection()
                        if conn is not None:
                            stack.callback(conn.close)
                progress = collect_pipeline_progress(base, conn, config=cfg)
        except Exception:
            progress = collect_pipeline_progress(base, config=cfg)
        self._send_json(200, {"ok": True, "pipeline_progress": progress})

    def do_POST(self) -> None:  # noqa: N802
        try:
            if not self._check_transport_guards():
                return
            auth_ok, entry = self._authenticate_request()
            if not auth_ok:
                return
            if not _is_json_content_type(self.headers):
                self._send_json(415, {"ok": False, "error": "Content-Type must be application/json"})
                return
            body = self._read_body()
            if body is None:
                # body 为空但路径已知 — POST 端点都要求 body
                self._send_json(400, {"ok": False, "error": "empty body"})
                return

            if self.path == "/events" or self.path.startswith("/events?"):
                authz = self._authorize_request("POST", "/events", entry, body=body)
                if authz is None:
                    return
                self._handle_events(authz.body if authz.body is not None else body)
                return
            if self.path == "/prefetch" or self.path.startswith("/prefetch?"):
                authz = self._authorize_request("POST", "/prefetch", entry, body=body)
                if authz is None:
                    return
                self._handle_prefetch(authz.body if authz.body is not None else body)
                return
            if self.path == "/tool" or self.path.startswith("/tool?"):
                authz = self._authorize_request("POST", "/tool", entry, body=body)
                if authz is None:
                    return
                self._handle_tool(authz.body if authz.body is not None else body)
                return
            if self.path == "/crl/evaluate" or self.path.startswith("/crl/evaluate?"):
                authz = self._authorize_request("POST", "/crl/evaluate", entry, body=body)
                if authz is None:
                    return
                self._handle_crl_evaluate(authz.body if authz.body is not None else body)
                return
            if self.path == "/checkpoints" or self.path.startswith("/checkpoints?"):
                authz = self._authorize_request("POST", "/checkpoints", entry, body=body)
                if authz is None:
                    return
                self._handle_post_checkpoints(authz.body if authz.body is not None else body)
                return

            self._send_json(404, {"ok": False, "error": f"not found: {sanitize_url(self.path)}"})
        except HTTPBodyError as e:
            self.close_connection = True
            self._send_json(
                e.status,
                {"ok": False, "error": e.message},
                extra_headers={"Connection": "close"},
            )
        except (TimeoutError, socket.timeout):
            body_timeout = float(self.timeout) if self.timeout is not None else DEFAULT_SOCKET_TIMEOUT_S
            set_socket_timeout(getattr(self, "connection", None), min(2.0, max(0.1, body_timeout)))
            self.close_connection = True
            self._send_json(
                408,
                {"ok": False, "error": "request timeout"},
                extra_headers={"Connection": "close"},
            )
        except ValueError as e:
            self._send_json(400, {"ok": False, "error": _safe_err(e)})
        except Exception as e:
            logger.error(
                "POST %s 异常: %s\n%s",
                sanitize_url(self.path),
                _safe_err(e),
                sanitize_traceback(),
            )
            self._send_json(500, {"ok": False, "error": _safe_err(e)})

    # ── 各端点实现 ──
    def _trim_buffer(self) -> None:
        """Bounded growth: idle TTL + per-session cap + session-count cap.

        Never a correctness authority — evicted events are still durable on
        disk, so a re-send is detected as a duplicate rather than re-ingested.
        """
        lock = getattr(self, "buffer_lock", None)
        with (lock if lock is not None else contextlib.nullcontext()):
            now = time.time()
            buf = self.msg_buffer
            last = self.buffer_last_seen
            for sid in [s for s, seen in last.items() if now - seen > BUFFER_IDLE_TTL_S]:
                buf.pop(sid, None)
                last.pop(sid, None)
            for sid, msgs in list(buf.items()):
                if len(msgs) > MAX_BUFFER_EVENTS_PER_SESSION:
                    buf[sid] = msgs[-MAX_BUFFER_EVENTS_PER_SESSION:]
            if len(buf) > MAX_BUFFER_SESSIONS:
                ordered = sorted(last.items(), key=lambda kv: kv[1])
                for sid, _ in ordered[: len(buf) - MAX_BUFFER_SESSIONS]:
                    buf.pop(sid, None)
                    last.pop(sid, None)

    @staticmethod
    def _event_status_from_receipt(receipt, event_id: str) -> str:
        """Per-event status from a sync_turn receipt (fail closed on missing event)."""
        if not isinstance(receipt, dict):
            return "failed"
        events = receipt.get("events")
        if isinstance(events, dict) and event_id in events:
            value = events[event_id]
            if isinstance(value, str):
                # sync_turn 用 rejected 表示"持久化没接受" → ACK 里说 retryable
                return "retryable" if value == "rejected" else value
        return "failed"

    @staticmethod
    def _source_id_from_receipt(receipt, event_id: str):
        if not isinstance(receipt, dict):
            return None
        source_ids = receipt.get("source_ids")
        if isinstance(source_ids, dict):
            value = source_ids.get(event_id)
            if isinstance(value, str) and value:
                return value
        return None

    def _resolve_trusted_event_binding(
        self,
        body: dict,
        *,
        session_id: str,
        event_host: str,
        legacy_host: bool,
        effective_config: Any = None,
        allow_explicit_global: bool = False,
    ) -> tuple[str, dict[str, str] | None, tuple[int, str] | None]:
        """Bind incoming event attribution against the trusted bridge profile or token identity.

        Returns ``(bound_host, trusted_attribution_or_None, error_tuple_or_None)``.
        When the bridge profile or token configures ``project_id`` or ``agent_id``,
        conflicting request fields fail closed with HTTP 403 and omitted fields
        are filled from the trusted scope. Unscoped profiles preserve request
        fields as untrusted metadata only.
        """
        from .memory_scope import VALID_SCOPES, ReadContext

        raw_scope = str(body.get("scope") or "").strip().lower()
        if raw_scope and raw_scope not in VALID_SCOPES:
            return event_host, None, (400, "invalid scope")

        cfg = effective_config if effective_config is not None else getattr(self.core, "config", None)
        configured = ReadContext.from_config(cfg, session_id=session_id)
        bound_host = event_host
        if configured.host:
            if not legacy_host and event_host != configured.host:
                return event_host, None, (403, "host conflicts with the bridge profile")
            if legacy_host:
                bound_host = configured.host

        req_project = str(body.get("project_id") or "").strip()
        req_agent = str(body.get("agent_id") or "").strip()
        profile_scoped = bool(configured.project_id or configured.agent_id)
        if not profile_scoped:
            if req_project or req_agent:
                return bound_host, None, (403, "scope conflicts with the bridge profile")
            return bound_host, None, None

        if req_project and req_project != configured.project_id:
            return bound_host, None, (403, "scope conflicts with the bridge profile")
        if req_agent and req_agent != configured.agent_id:
            return bound_host, None, (403, "scope conflicts with the bridge profile")
        if raw_scope == "global" and not allow_explicit_global:
            return bound_host, None, (403, "scope conflicts with the bridge profile")
        if raw_scope == "project" and not configured.project_id:
            return bound_host, None, (403, "scope conflicts with the bridge profile")
        if raw_scope == "agent" and not configured.agent_id:
            return bound_host, None, (403, "scope conflicts with the bridge profile")

        eff_scope = raw_scope or ("project" if configured.project_id else "agent")
        return (
            bound_host,
            {
                "scope": eff_scope,
                "project_id": configured.project_id,
                "agent_id": configured.agent_id,
            },
            None,
        )

    def _handle_events(self, body: dict) -> None:
        # B01: canonical event identity = (host, session_id, event_id).
        # ``msg_id`` stays a legacy alias for ``event_id``; ``host`` missing
        # means the historical namespace, so old clients keep working.
        from .bridge_contract import STATUS_CONFLICT, ack_from_receipt, normalize_event

        authz: AuthorizedRequest | None = getattr(self, "_current_authz", None)
        try:
            event = normalize_event(body)
        except ValueError as e:
            self._send_json(400, {"ok": False, "error": _safe_err(e)})
            return

        session_id = event["session_id"]
        msg_id = event["event_id"]
        host, trusted_attr, bind_err = self._resolve_trusted_event_binding(
            body,
            session_id=session_id,
            event_host=event["host"],
            legacy_host=bool(event.get("legacy_host")),
            effective_config=authz.effective_config if authz is not None else None,
            allow_explicit_global=bool(authz.allow_explicit_global) if authz is not None else False,
        )
        if bind_err is not None:
            code, err_msg = bind_err
            self._send_json(code, {"ok": False, "error": err_msg})
            return

        content = event["content"]
        role = event["role"]
        turn_id = body.get("turn_id", "")
        # PG conversation_stream.turn_id 是 integer — 容错转换, 非数字置 None
        if turn_id not in (None, ""):
            try:
                turn_id = int(turn_id)
            except (TypeError, ValueError):
                turn_id = None
        timestamp = body.get("timestamp")
        if isinstance(timestamp, (int, float)) and not isinstance(timestamp, bool):
            try:
                from datetime import datetime, timezone
                timestamp = datetime.fromtimestamp(timestamp / 1000.0, tz=timezone.utc).isoformat()
            except (ValueError, OverflowError, OSError):
                timestamp = None
        tool_calls = body.get("tool_calls")
        tool_results = body.get("tool_results")

        from .anti_echo import (
            ERR_ECHO_RECAPTURE_REJECTED,
            strip_anti_echo_envelopes,
            strip_anti_echo_in_value,
        )

        raw_content_nonempty = bool(str(content or "").strip())
        content, had_content_echo = strip_anti_echo_envelopes(content)
        if tool_calls:
            tool_calls, _ = strip_anti_echo_in_value(tool_calls)
        if tool_results:
            tool_results, _ = strip_anti_echo_in_value(tool_results)
        if (
            had_content_echo
            and raw_content_nonempty
            and not str(content or "").strip()
            and not tool_calls
            and not tool_results
        ):
            self._send_json(
                400,
                {
                    "ok": False,
                    "error_code": ERR_ECHO_RECAPTURE_REJECTED,
                    "error": "refusing to ingest pure recalled-memory anti-echo envelope or adapter banner event",
                    "event_id": msg_id,
                    "host": host,
                },
            )
            return

        try:
            # sync_turn 内部负责写 conversation_stream（这里不单独 enqueue，
            # 否则会双写）。事件身份随 msg 一起带给 kin，供 host 作用域判重。
            msg = {
                "id": msg_id,
                "event_id": msg_id,
                "host": host,
                "content": content,
                "role": role,
                "tool_calls": tool_calls or [],
                "tool_results": tool_results or [],
            }
            if turn_id not in (None, ""):
                msg["turn_id"] = str(turn_id)
            if timestamp is not None:
                msg["timestamp"] = timestamp
            for field_name in ("parent_event_id", "project_id", "agent_id", "branch_id", "session_source", "scope"):
                value = body.get(field_name)
                if value not in (None, ""):
                    msg[field_name] = value
            if trusted_attr is not None:
                msg["_trusted_attribution"] = trusted_attr
                msg["scope"] = trusted_attr["scope"]
                if trusted_attr["project_id"]:
                    msg["project_id"] = trusted_attr["project_id"]
                if trusted_attr["agent_id"]:
                    msg["agent_id"] = trusted_attr["agent_id"]

            lock = getattr(self, "buffer_lock", None)
            with (lock if lock is not None else contextlib.nullcontext()):
                buf = self.msg_buffer
                buf.setdefault(session_id, []).append(msg)
                self.buffer_last_seen[session_id] = time.time()
                self._trim_buffer()
                session_snapshot = [m for m in buf.get(session_id, []) if m.get("host") == host]

            receipt = self.core.sync_turn(session_id, session_snapshot, host=host)
            status = self._event_status_from_receipt(receipt, msg_id)
            if status == STATUS_CONFLICT:
                with (lock if lock is not None else contextlib.nullcontext()):
                    sess_msgs = self.msg_buffer.get(session_id)
                    if isinstance(sess_msgs, list):
                        for idx in range(len(sess_msgs) - 1, -1, -1):
                            if sess_msgs[idx] is msg:
                                sess_msgs.pop(idx)
                                break
                ack = ack_from_receipt({
                    "status": STATUS_CONFLICT,
                    "event_id": msg_id,
                    "host": host,
                    "error": "event identity conflicts with existing attribution",
                })
                self._send_json(409, ack)
                return
            ack = ack_from_receipt({
                "status": status,
                "event_id": msg_id,
                "host": host,
                "source_id": self._source_id_from_receipt(receipt, msg_id),
            })
            # 写失败绝不显示成"已经记住": retryable/failed → 503 + ok=false
            self._send_json(200 if ack["ok"] else 503, ack)
        except Exception as e:
            logger.warning("events sync_turn 失败 (session=%s msg=%s): %s",
                           str(session_id)[:30], str(msg_id)[:30], _safe_err(e))
            self._send_json(500, {"ok": False, "error": _safe_err(e)})

    def _handle_prefetch(self, body: dict) -> None:
        query = body.get("query", "")
        if not query:
            self._send_json(400, {"ok": False, "error": "query is required"})
            return
        session_id = body.get("session_id", "")
        include_diagnostics = body.get("include_diagnostics") is True
        authz: AuthorizedRequest | None = getattr(self, "_current_authz", None)
        try:
            from .bridge_contract import BRIDGE_PROTOCOL_VERSION
            from .memory_scope import (
                ERR_SCOPE_VALIDATION_FAILED,
                ScopeEnforcementError,
                enforce_read_scope,
            )

            eff_cfg = authz.effective_config if authz is not None else getattr(self.core, "config", None)
            caller_scoped = any(k in body for k in ("agent_id", "project_id", "include_scopes"))
            try:
                resolved = enforce_read_scope(
                    eff_cfg,
                    session_id=session_id,
                    project_id=str(body.get("project_id") or ""),
                    agent_id=str(body.get("agent_id") or ""),
                    include_scopes=body.get("include_scopes"),
                    caller_scoped=caller_scoped,
                    strict_unscoped_caller=True,
                )
            except ScopeEnforcementError:
                raise
            except Exception as exc:
                logger.warning("prefetch scope validation failed: %s", _safe_err(exc))
                raise ScopeEnforcementError(
                    "scope validation failed",
                    error_code=ERR_SCOPE_VALIDATION_FAILED,
                    http_status=500,
                ) from exc
            configured = resolved.configured
            profile_scoped = resolved.profile_scoped
            read_ctx = resolved.read_context

            from ._deadline import (
                PrefetchDeadline,
                PrefetchDeadlineExceeded,
                foreground_signal_enabled,
                resolve_internal_prefetch_budget,
            )

            def _accepts_kwarg(fn: Any, kw: str) -> bool:
                try:
                    sig = inspect.signature(fn)
                except (TypeError, ValueError):
                    return False
                for p in sig.parameters.values():
                    if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kw:
                        return True
                return False

            _t0 = time.monotonic()
            _raw_trace = None
            _trace_sink = None
            _char_budget = 10000
            _host_val = str(
                getattr(read_ctx, "host", "")
                or getattr(configured, "host", "")
                or body.get("host")
                or ""
            ).strip()
            try:
                from .delivery_baseline import create_delivery_trace
                from .injector import _read_max_chars

                _char_budget = _read_max_chars(self.core)
                _trace_limit = int(body.get("limit") or 5) if read_ctx is not None else 8
                _raw_trace, _trace_sink = create_delivery_trace(
                    max_chars=_char_budget,
                    limit=_trace_limit,
                )
            except Exception:
                _raw_trace = None
                _trace_sink = None

            def _record_delivery(
                *,
                delivered_chars: int,
                timed_out: bool = False,
                timeout_context: str = "",
            ) -> None:
                try:
                    from .delivery_baseline import (
                        build_receipt_from_trace,
                        get_delivery_baseline_tracker,
                    )

                    _derived_status = getattr(self.core, "_derived_context_status", None) or {}
                    _rec = build_receipt_from_trace(
                        _raw_trace,
                        session_id=str(session_id or ""),
                        entry_point="http_prefetch",
                        host=_host_val,
                        scope_mode="scoped" if read_ctx is not None else "unscoped",
                        char_budget=_char_budget,
                        delivered_chars=delivered_chars,
                        derived_context_status=_derived_status,
                        timed_out=timed_out,
                        timeout_context=timeout_context,
                        elapsed_ms=(time.monotonic() - _t0) * 1000.0,
                    )
                    get_delivery_baseline_tracker().record(_rec)
                except Exception:
                    pass

            _prefetch_budget_s = resolve_internal_prefetch_budget(
                getattr(self.core, "config", None)
            )
            opts = {
                "deadline": PrefetchDeadline(
                    budget_s=_prefetch_budget_s,
                    foreground=foreground_signal_enabled(),
                )
            }
            import inspect as _inspect

            def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
                try:
                    params = _inspect.signature(fn).parameters
                    return kwarg in params or any(
                        p.kind is _inspect.Parameter.VAR_KEYWORD for p in params.values()
                    )
                except (TypeError, ValueError):
                    return False

            hits: list[Any] = []
            recall_meta: dict[str, Any] = {}
            try:
                if read_ctx is not None:
                    if not callable(getattr(self.core, "prefetch", None)):
                        raise ScopeEnforcementError(
                            "scoped prefetch is unavailable",
                            error_code=ERR_SCOPE_VALIDATION_FAILED,
                            http_status=500,
                        )
                    try:
                        prefetch_opts = dict(opts) if _accepts_kwarg(self.core.prefetch, "deadline") else {}
                        if _trace_sink is not None and _accepts_kwarg(self.core.prefetch, "trace"):
                            prefetch_opts["trace"] = _trace_sink
                        if _accepts_kwarg(self.core.prefetch, "recall_meta"):
                            prefetch_opts["recall_meta"] = recall_meta
                        hits = self.core.prefetch(
                            query,
                            limit=int(body.get("limit") or 5),
                            read_context=read_ctx,
                            **prefetch_opts,
                        ) or []
                        from .prefetch import format_scoped_recall
                        fmt_opts = (
                            {"trace": _trace_sink}
                            if (_trace_sink is not None and _accepts_kwarg(format_scoped_recall, "trace"))
                            else {}
                        )
                        block = format_scoped_recall(
                            hits,
                            config=getattr(self.core, "config", None),
                            **fmt_opts,
                        )
                    except TypeError as exc:
                        logger.warning("prefetch scoped invocation failed: %s", _safe_err(exc))
                        raise ScopeEnforcementError(
                            _safe_err(exc),
                            error_code=ERR_SCOPE_VALIDATION_FAILED,
                            http_status=500,
                        ) from exc
                else:
                    ctx_opts = dict(opts) if _accepts_kwarg(self.core.prefetch_to_context_block, "deadline") else {}
                    if _trace_sink is not None and _accepts_kwarg(self.core.prefetch_to_context_block, "trace"):
                        ctx_opts["trace"] = _trace_sink
                    if _accepts_kwarg(self.core.prefetch_to_context_block, "recall_meta"):
                        ctx_opts["recall_meta"] = recall_meta
                    block = self.core.prefetch_to_context_block(query, session_id, **ctx_opts)
                    if not recall_meta:
                        last_meta = getattr(self.core, "_last_recall_meta", None)
                        if isinstance(last_meta, dict):
                            recall_meta.update(last_meta)
                    if isinstance(recall_meta.get("hits"), list):
                        hits = list(recall_meta["hits"])

                if not recall_meta:
                    last_meta = getattr(self.core, "_last_recall_meta", None)
                    if isinstance(last_meta, dict):
                        recall_meta.update(last_meta)
            except PrefetchDeadlineExceeded as _pde:
                from .reliability.redaction import query_fingerprint

                _timeout_ctx = str(getattr(_pde, "context", "") or "")
                _record_delivery(
                    delivered_chars=0,
                    timed_out=True,
                    timeout_context=_timeout_ctx,
                )
                logger.warning(
                    "prefetch deadline exceeded (fail-open HTTP 200, %s, elapsed=%.1fms, budget=%.3fs, context=%s)",
                    query_fingerprint(query),
                    (time.monotonic() - _t0) * 1000.0,
                    float(_prefetch_budget_s),
                    _timeout_ctx,
                )
                if not include_diagnostics:
                    self._send_json(200, {"ok": True, "block": ""})
                    return
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "block": "",
                        "references": [],
                        "diagnostics": {
                            "protocol_version": BRIDGE_PROTOCOL_VERSION,
                            "scope_bound": profile_scoped,
                            "project_id": configured.project_id,
                            "agent_id": configured.agent_id,
                            "block_chars": 0,
                            "hit_count": 0,
                            "empty_reason": "deadline_exceeded",
                            "abstention": {
                                "enabled": False,
                                "dropped_count": 0,
                                "surviving_count": 0,
                                "abstained": False,
                                "rerank_ran": False,
                            },
                            "temporal_mode": str(recall_meta.get("temporal_mode") or "normal"),
                        },
                    },
                )
                return

            _record_delivery(delivered_chars=len(block or ""))

            if not include_diagnostics:
                self._send_json(200, {"ok": True, "block": block})
                return

            references: list[dict[str, Any]] = []
            for h in hits:
                sid = str(getattr(h, "source_id", "") or (h.get("source_id") if isinstance(h, dict) else "") or "")
                kind = str(getattr(h, "kind", "") or (h.get("kind") if isinstance(h, dict) else "") or "")
                title = str(getattr(h, "title", "") or (h.get("title") if isinstance(h, dict) else "") or "")
                if sid:
                    ref: dict[str, Any] = {"sourceId": sid, "kind": kind or "memory", "label": title}
                    t_intent = h.get("temporal_intent") if isinstance(h, dict) else getattr(h, "temporal_intent", None)
                    if t_intent:
                        ref["temporal_intent"] = str(t_intent)
                    act_claims = h.get("active_claims") if isinstance(h, dict) else getattr(h, "active_claims", None)
                    if act_claims:
                        ref["active_claims"] = list(act_claims)
                    sup_claims = h.get("superseded_claims") if isinstance(h, dict) else getattr(h, "superseded_claims", None)
                    if sup_claims:
                        ref["superseded_claims"] = list(sup_claims)
                    references.append(ref)

            hit_count = len(hits) if hits else int(recall_meta.get("hit_count") or 0)
            abstention_meta = (
                dict(recall_meta["abstention"])
                if isinstance(recall_meta.get("abstention"), dict)
                else {
                    "enabled": False,
                    "dropped_count": 0,
                    "surviving_count": hit_count,
                    "abstained": False,
                    "rerank_ran": False,
                }
            )
            abstained = bool(abstention_meta.get("abstained"))
            temporal_mode = str(recall_meta.get("temporal_mode") or "normal")
            if block.strip():
                empty_reason = ""
            elif abstained:
                empty_reason = "confidence_abstained"
            else:
                empty_reason = "no_matching_evidence"

            self._send_json(
                200,
                {
                    "ok": True,
                    "block": block,
                    "references": references,
                    "diagnostics": {
                        "protocol_version": BRIDGE_PROTOCOL_VERSION,
                        "scope_bound": profile_scoped,
                        "project_id": configured.project_id,
                        "agent_id": configured.agent_id,
                        "block_chars": len(block),
                        "hit_count": hit_count,
                        "empty_reason": empty_reason,
                        "abstention": abstention_meta,
                        "temporal_mode": temporal_mode,
                    },
                },
            )
        except ScopeEnforcementError as e:
            self._send_json(e.http_status, e.to_http_payload())
        except Exception as e:
            from .reliability.redaction import query_fingerprint

            logger.warning("prefetch 失败 (%s): %s", query_fingerprint(query), _safe_err(e))
            self._send_json(500, {"ok": False, "error": _safe_err(e)})

    def _handle_tool(self, body: dict) -> None:
        name = body.get("name")
        if not name:
            self._send_json(400, {"ok": False, "error": "name is required"})
            return
        args = body.get("args") or {}
        if not isinstance(args, dict):
            self._send_json(400, {"ok": False, "error": "args must be object"})
            return
        authz: AuthorizedRequest | None = getattr(self, "_current_authz", None)
        try:
            from .anti_echo import (
                ERR_ECHO_RECAPTURE_REJECTED,
                contains_anti_echo_in_value,
                sanitize_checkpoint_fields,
            )
            from .memory_scope import (
                SCOPED_WRITE_TOOL_NAMES,
                ScopeEnforcementError,
                enforce_tool_scope,
            )

            tool_name = str(name)
            eff_cfg = authz.effective_config if authz is not None else getattr(self.core, "config", None)
            allow_explicit_global = bool(authz.allow_explicit_global) if authz is not None else False
            req_scope = str(args.get("scope") or "").strip().lower()
            if allow_explicit_global and tool_name in SCOPED_WRITE_TOOL_NAMES and req_scope == "global":
                # Full-tier token on an unscoped server profile explicitly writing global scope:
                # validate identity bindings without letting resolve_scoped_write_scope reject global.
                probe_args = {k: v for k, v in args.items() if k != "scope"}
                args = enforce_tool_scope(
                    eff_cfg,
                    tool_name,
                    probe_args,
                    session_id=str(args.get("session_id") or ""),
                )
                args["scope"] = "global"
            else:
                args = enforce_tool_scope(
                    eff_cfg,
                    tool_name,
                    args,
                    session_id=str(args.get("session_id") or ""),
                )

            # Anti-echo guard for explicit memory write / correction / checkpoint tools
            if tool_name in ("v3_store", "v3_add", "hm_write", "hm_handbook_set"):
                write_probe = {
                    k: args.get(k)
                    for k in ("category", "title", "content", "tags", "why", "provenance", "handbook_key", "value")
                    if k in args
                }
                if contains_anti_echo_in_value(write_probe):
                    self._send_json(
                        400,
                        {
                            "ok": False,
                            "error_code": ERR_ECHO_RECAPTURE_REJECTED,
                            "error": "refusing to write text containing a Hippocampus recalled-memory anti-echo envelope or adapter banner",
                        },
                    )
                    return
            elif tool_name == "v3_update" and str(args.get("action") or "").strip().lower() == "correct":
                corr_probe = {
                    k: args.get(k)
                    for k in ("replacement_content", "replacement_title", "replacement_tags", "correction_reason")
                    if k in args
                }
                if contains_anti_echo_in_value(corr_probe):
                    self._send_json(
                        400,
                        {
                            "ok": False,
                            "error_code": ERR_ECHO_RECAPTURE_REJECTED,
                            "error": "refusing to write correction containing a Hippocampus recalled-memory anti-echo envelope or adapter banner",
                        },
                    )
                    return
            elif tool_name == "v3_manage" and str(args.get("action") or "").strip().lower() == "checkpoint":
                cleaned_args, had_cp_echo, cp_provided, cp_remaining = sanitize_checkpoint_fields(args)
                if had_cp_echo and cp_provided > 0 and not cp_remaining:
                    self._send_json(
                        400,
                        {
                            "ok": False,
                            "error_code": ERR_ECHO_RECAPTURE_REJECTED,
                            "error": "checkpoint save contained only recalled-memory anti-echo envelope or adapter banner text",
                        },
                    )
                    return
                args = cleaned_args

            if authz is not None and authz.entry is not None:
                result = _dispatch_tool(self.core, name, args, effective_config=eff_cfg)
            else:
                result = _dispatch_tool(self.core, name, args)
            # 兼容: 有些 handler 返回 str, 有些 dict — 一律包成字符串
            if not isinstance(result, str):
                try:
                    result = json.dumps(result, ensure_ascii=False)
                except Exception:
                    result = str(result)
            self._send_json(200, {"ok": True, "result": result})
        except ScopeEnforcementError as e:
            self._send_json(e.http_status, e.to_http_payload())
        except Exception as e:
            logger.warning("tool 失败 (name=%s): %s", name, _safe_err(e))
            self._send_json(500, {"ok": False, "error": _safe_err(e)})

    def _handle_crl_evaluate(self, body: dict) -> None:
        session_id = str(body.get("session_id") or "")
        turn_id = body.get("turn_id")
        raw_budget = body.get("budget_seconds")
        if raw_budget is None:
            raw_budget = body.get("budget_s")
        budget_s = None
        if raw_budget is not None and not isinstance(raw_budget, bool):
            try:
                budget_s = float(raw_budget)
            except (TypeError, ValueError):
                budget_s = None
        try:
            if "tool_name" in body:
                dec = self.core.observe_tool_result(
                    str(body.get("tool_name") or ""),
                    str(body.get("tool_output") or ""),
                    session_id=session_id,
                    turn_id=turn_id,
                    is_error=bool(body.get("is_error", False)),
                    context_hint=str(body.get("context_hint") or ""),
                    budget_s=budget_s,
                )
            else:
                dec = self.core.evaluate_crl_event(
                    body,
                    session_id=session_id,
                    turn_id=turn_id,
                    budget_s=budget_s,
                )
            self._send_json(200, {"ok": True, "decision": dec})
        except Exception as e:
            logger.warning("crl/evaluate 失败: %s", _safe_err(e))
            self._send_json(500, {"ok": False, "error": _safe_err(e)})

    def _handle_post_checkpoints(self, body: dict) -> None:
        session_id = str(body.get("session_id") or "").strip()
        if not session_id:
            self._send_json(400, {"ok": False, "error": "session_id is required"})
            return
        authz: AuthorizedRequest | None = getattr(self, "_current_authz", None)
        try:
            from .anti_echo import (
                ERR_ECHO_RECAPTURE_REJECTED,
                sanitize_checkpoint_fields,
                sanitize_checkpoint_messages,
            )
            from .memory_scope import ScopeEnforcementError, enforce_checkpoint_write_scope

            fields = {
                k: body[k]
                for k in ("goal", "summary", "decisions", "completed_steps",
                          "open_questions", "next_steps", "active_entities", "evidence_refs",
                          "agent_id", "project_id", "scope")
                if k in body and body[k] is not None
            }
            eff_cfg = authz.effective_config if authz is not None else getattr(self.core, "config", None)
            allow_explicit_global = bool(authz.allow_explicit_global) if authz is not None else False
            req_scope = str(fields.get("scope") or "").strip().lower()
            if allow_explicit_global and req_scope == "global":
                probe_fields = {k: v for k, v in fields.items() if k != "scope"}
                fields = enforce_checkpoint_write_scope(
                    eff_cfg,
                    probe_fields,
                    session_id=session_id,
                )
                fields["scope"] = "global"
            else:
                fields = enforce_checkpoint_write_scope(
                    eff_cfg,
                    fields,
                    session_id=session_id,
                )
            fields, had_field_echo, field_provided, field_remaining = sanitize_checkpoint_fields(fields)
            clean_messages, had_msg_echo, msg_provided, msg_remaining = sanitize_checkpoint_messages(
                body.get("messages")
            )
            had_any_echo = had_field_echo or had_msg_echo
            provided_any = (field_provided + msg_provided) > 0
            remaining_any = field_remaining or msg_remaining
            if had_any_echo and provided_any and not remaining_any:
                self._send_json(
                    400,
                    {
                        "ok": False,
                        "success": False,
                        "error_code": ERR_ECHO_RECAPTURE_REJECTED,
                        "error": "checkpoint save contained only recalled-memory anti-echo envelope or adapter banner text",
                    },
                )
                return

            res = self.core.save_session_checkpoint(
                session_id,
                messages=clean_messages,
                parent_session_id=str(body.get("parent_session_id") or ""),
                host=str(body.get("host") or "legacy"),
                trigger=str(body.get("trigger") or "manual"),
                **fields,
            )
            if isinstance(res, dict) and res.get("error_code") == ERR_ECHO_RECAPTURE_REJECTED:
                self._send_json(400, {"ok": False, **res})
                return
            if had_any_echo and isinstance(res, dict) and res.get("success", True):
                warns = list(res.get("warnings") or [])
                if "stripped_recalled_memory_envelope" not in warns:
                    warns.append("stripped_recalled_memory_envelope")
                res = {**res, "warnings": warns}
            self._send_json(200, {"ok": bool(res.get("success", True)), **res})
        except ScopeEnforcementError as e:
            self._send_json(e.http_status, e.to_http_payload())
        except Exception as e:
            logger.warning("POST /checkpoints 失败: %s", _safe_err(e))
            self._send_json(500, {"ok": False, "error": _safe_err(e)})

    def _handle_get_checkpoints(self) -> None:
        from urllib.parse import parse_qs, urlparse
        from .memory_scope import ScopeEnforcementError, enforce_read_scope

        authz: AuthorizedRequest | None = getattr(self, "_current_authz", None)

        if authz is not None:
            qp = authz.query_params
            session_id = qp.get("session_id", "")
            parent_session_id = qp.get("parent_session_id", "")
            project_id = qp.get("project_id", "")
            agent_id = qp.get("agent_id", "")
            limit_raw = qp.get("limit", "")
            eff_cfg = authz.effective_config
        else:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            session_id = (qs.get("session_id") or [""])[0].strip()
            parent_session_id = (qs.get("parent_session_id") or [""])[0].strip()
            project_id = (qs.get("project_id") or [""])[0].strip()
            agent_id = (qs.get("agent_id") or [""])[0].strip()
            limit_raw = (qs.get("limit") or [""])[0].strip()
            eff_cfg = getattr(self.core, "config", None)
        if not session_id:
            self._send_json(400, {"ok": False, "error": "session_id query parameter is required"})
            return
        try:
            resolved = enforce_read_scope(
                eff_cfg,
                session_id=session_id,
                project_id=project_id,
                agent_id=agent_id,
            )
            if limit_raw:
                items = self.core.list_session_checkpoints(
                    session_id,
                    limit=int(limit_raw),
                    project_id=resolved.project_id,
                    agent_id=resolved.agent_id,
                )
                self._send_json(200, {"ok": True, "session_id": session_id, "checkpoints": items})
            else:
                cp = self.core.get_latest_session_checkpoint(
                    session_id,
                    parent_session_id=parent_session_id,
                    include_parent=True,
                    project_id=resolved.project_id,
                    agent_id=resolved.agent_id,
                )
                self._send_json(200, {"ok": True, "session_id": session_id, "checkpoint": cp})
        except ScopeEnforcementError as e:
            self._send_json(e.http_status, e.to_http_payload())
        except Exception as e:
            logger.warning("GET /checkpoints 失败: %s", _safe_err(e))
            self._send_json(500, {"ok": False, "error": _safe_err(e)})

    def _handle_get_handoff(self) -> None:
        from urllib.parse import parse_qs, urlparse
        from .memory_scope import ScopeEnforcementError, enforce_read_scope

        authz: AuthorizedRequest | None = getattr(self, "_current_authz", None)

        if authz is not None:
            qp = authz.query_params
            task_id = qp.get("task_id", "")
            session_id = qp.get("session_id", "")
            parent_session_id = qp.get("parent_session_id", "")
            project_id = qp.get("project_id", "")
            agent_id = qp.get("agent_id", "")
            eff_cfg = authz.effective_config
        else:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            task_id = (qs.get("task_id") or [""])[0].strip()
            session_id = (qs.get("session_id") or [""])[0].strip()
            parent_session_id = (qs.get("parent_session_id") or [""])[0].strip()
            project_id = (qs.get("project_id") or [""])[0].strip()
            agent_id = (qs.get("agent_id") or [""])[0].strip()
            eff_cfg = getattr(self.core, "config", None)

        try:
            resolved = enforce_read_scope(
                eff_cfg,
                session_id=session_id,
                project_id=project_id,
                agent_id=agent_id,
                caller_scoped=bool(project_id or agent_id or session_id),
            )
            read_ctx = resolved.read_context
        except ScopeEnforcementError as e:
            self._send_json(e.http_status, e.to_http_payload())
            return

        getter = getattr(self.core, "get_task_handoff", None)
        if not callable(getter):
            self._send_json(501, {"ok": False, "error": "task_handoff unsupported"})
            return
        try:
            res = getter(
                task_id=task_id,
                session_id=session_id,
                parent_session_id=parent_session_id,
                read_context=read_ctx,
            )
            self._send_json(200, {"ok": True, **res})
        except Exception as e:
            logger.warning("GET /handoff 失败: %s", _safe_err(e))
            self._send_json(500, {"ok": False, "error": _safe_err(e)})


class _BoundedThreadingHTTPServer(BoundedLocalHTTPServer):
    """ThreadingHTTPServer with bounded concurrency and two-phase timed drain."""


def _build_serve_token_registry(
    core: Any,
    *,
    profile: str = "default",
    token_env: str = "",
    tokens_file: str = "",
    require_auth: bool = False,
):
    """Resolve optional Bearer token registry for ``v3core serve``."""
    tf = str(tokens_file or "").strip()
    te = str(token_env or "").strip()
    if not tf and not te and not require_auth:
        return None

    from .mcp_http import MCPTokenRegistry
    from .memory_scope import ReadContext

    cfg = getattr(core, "config", None) if core is not None else None
    if tf:
        return MCPTokenRegistry.load_from_file(tf, config=cfg, profile=profile)

    env_name = te or DEFAULT_SERVE_TOKEN_ENV
    raw_tok = str(os.environ.get(env_name) or "").strip()
    if not raw_tok:
        raise ValueError(
            f"Bearer authentication is enabled, but env var {env_name!r} is empty and no --tokens-file was provided"
        )
    configured = ReadContext.from_config(cfg)
    profile_scoped = bool(configured.project_id or configured.agent_id)
    return MCPTokenRegistry.from_single_token(
        raw_tok,
        config=cfg,
        profile=profile,
        permission_tier="scoped_write" if profile_scoped else "full",
        allow_unscoped=not profile_scoped,
    )


def build_handler(
    core,
    msg_buffer=None,
    bind_host: str = "127.0.0.1",
    socket_timeout: Optional[float] = DEFAULT_SOCKET_TIMEOUT_S,
    *,
    registry: Any = None,
    require_auth: bool = False,
    session_binder: Optional[SessionTokenBinder] = None,
):
    """返回一个绑定到指定 core 实例的 Handler 类.

    msg_buffer: per-session 全量消息缓冲 (dict[session_id, list[dict]]);
    不传则内部创建一个空 dict — 仅用于兼容测试场景, 生产 serve() 必传.
    socket_timeout: 单连接 socket 超时秒数 (默认 10.0s, None 表示不设超时).
    """
    if socket_timeout is not None:
        socket_timeout = float(socket_timeout)
        if socket_timeout <= 0:
            raise ValueError(f"socket_timeout must be > 0 or None, got {socket_timeout}")

    auth_active = registry is not None or bool(require_auth)
    effective_binder = session_binder if session_binder is not None else (SessionTokenBinder() if auth_active else None)

    class BoundHandler(_Handler):
        pass
    BoundHandler.core = core
    BoundHandler.msg_buffer = msg_buffer if msg_buffer is not None else {}
    # B01: last-seen map is fresh per bound handler; the buffer itself is
    # injected so callers/tests can observe it.
    BoundHandler.buffer_last_seen = {}
    BoundHandler.buffer_lock = threading.RLock()
    BoundHandler.bind_host = str(bind_host or "127.0.0.1")
    BoundHandler.registry = registry
    BoundHandler.require_auth = bool(require_auth)
    BoundHandler.session_binder = effective_binder
    BoundHandler.timeout = socket_timeout
    return BoundHandler


# ── 入口函数 ──
def serve(
    host: str = "127.0.0.1",
    port: int = 39090,
    profile: str = "default",
    ready_json: bool = False,
    socket_timeout: Optional[float] = DEFAULT_SOCKET_TIMEOUT_S,
    max_workers: int = DEFAULT_MAX_WORKERS,
    drain_timeout: float = DEFAULT_SHUTDOWN_DRAIN_S,
    token_env: str = "",
    tokens_file: str = "",
    require_auth: bool = False,
) -> None:
    """起 HTTP serve 模式 — 阻塞运行直到 KeyboardInterrupt.

    host/port 不从环境变量读 (spec 要求只走参数, 不污染全局配置).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    install_redacting_log_filter(logger)
    logger.info("v3core.serve 启动: host=%s port=%d profile=%s", host, port, profile)

    # 1. 初始化 V3Core
    try:
        from . import V3Core
        core = V3Core(profile=profile)
        core.initialize()
    except Exception as e:
        logger.error(
            "V3Core 初始化失败: %s\n%s",
            _safe_err(e),
            sanitize_traceback(max_len=2000),
        )
        sys.exit(1)

    try:
        registry = _build_serve_token_registry(
            core,
            profile=profile,
            token_env=token_env,
            tokens_file=tokens_file,
            require_auth=require_auth,
        )
    except Exception as e:
        logger.error("v3core.serve Bearer 认证配置失败: %s", _safe_err(e))
        try:
            core.shutdown()
        except Exception:
            pass
        sys.exit(2)

    if registry is None:
        logger.info(
            "v3core.serve running in unauthenticated loopback mode "
            "(deprecated; configure --token-env, --tokens-file, or --require-auth to enforce Bearer auth)"
        )

    # 2. 起 _BoundedThreadingHTTPServer
    #    msg_buffer: per-session 消息缓冲 dict[session_id, list[dict]]，
    #    由 _trim_buffer() 做 TTL/条数/会话数上限裁剪，并由 buffer_lock 保护并发读写。
    msg_buffer: dict[str, list[dict]] = {}
    handler_cls = build_handler(
        core,
        msg_buffer,
        bind_host=host,
        socket_timeout=socket_timeout,
        registry=registry,
        require_auth=bool(require_auth or registry is not None),
    )
    try:
        server = _BoundedThreadingHTTPServer(
            (host, port),
            handler_cls,
            max_workers=max_workers,
        )
    except OSError as e:
        logger.error("绑定 %s:%d 失败: %s", host, port, _safe_err(e))
        try:
            core.shutdown()
        except Exception:
            pass
        sys.exit(1)

    # --port 0 时必须回报实际绑定端口，不能打印 0
    try:
        bound_port = int(server.server_address[1])
    except Exception:
        bound_port = port
    if ready_json:
        try:
            from .bridge_contract import get_bridge_capabilities
            _handshake = get_bridge_capabilities()
        except Exception:
            _handshake = {}
        ready_payload = build_ready_payload(
            host=host,
            port=bound_port,
            profile=profile,
            extra={
                "service": "v3core-serve",
                "endpoints": ["GET /health", "GET /status", "POST /events", "POST /prefetch", "POST /tool"],
                **_handshake,
            },
        )
        print(json.dumps(ready_payload, ensure_ascii=False), flush=True)
    logger.info("HTTP 服务已启动: http://%s:%d  (Ctrl+C 退出)", host, bound_port)
    print(f"v3core-serve listening on http://{host}:{bound_port}", flush=True)
    print(f"  GET  /health  → 健康检查", flush=True)
    print("  GET  /status  → 记忆处理进度", flush=True)
    print(f"  POST /events  → 写消息 + 触发 QA 配对 (sync_turn)", flush=True)
    print(f"  POST /prefetch → 召回上下文块", flush=True)
    print(f"  POST /tool    → 转发到 v3 工具 dispatch", flush=True)

    # 3. 阻塞运行 + 两阶段有界优雅关闭 (SIGTERM 也走同一条 graceful 路径:
    #    停止接受 → 有界等待活跃请求 → 强关残余连接 → core.shutdown() → 退出)
    shutdown_started = threading.Event()

    def _on_sigterm(_signum, _frame):
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        logger.info("收到 SIGTERM, 准备关闭…")
        threading.Thread(target=server.shutdown, daemon=True).start()

    prev_sigterm: Any = None
    sigterm_registered = False
    try:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        sigterm_registered = True
    except Exception as e:
        logger.warning("SIGTERM handler 注册失败: %s", _safe_err(e))
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        logger.info("收到 KeyboardInterrupt, 准备关闭…")
    finally:
        if sigterm_registered:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except Exception:
                pass
        try:
            server.shutdown()
        except Exception as e:
            logger.warning("server.shutdown() 异常: %s", _safe_err(e))
        try:
            server.server_close()
        except Exception as e:
            logger.warning("server_close() 异常: %s", _safe_err(e))
        try:
            server.drain_active_requests(timeout=drain_timeout)
        except Exception as e:
            logger.warning("drain_active_requests() 异常: %s", _safe_err(e))
        try:
            core.shutdown()
        except Exception as e:
            logger.warning("core.shutdown() 异常: %s", _safe_err(e))
        logger.info("v3core.serve 已退出")


if __name__ == "__main__":
    serve()
