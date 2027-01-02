"""Shared HTTP token authorization, header conflict, and scope binding layer.

Centralizes post-authentication authorization for local HTTP servers
(``v3core.serve`` and header identity conflict checks shared with
``v3core.mcp_http``):

  * Header-to-token identity conflict checks (``X-Hippocampus-*`` and
    optional ``Mcp-Session-Id``).
  * Centralized ``permission_tier`` enforcement (``read_only``,
    ``scoped_write``, ``full``) across HTTP routes and ``POST /tool`` calls.
  * Query-parameter and JSON-body scope validation, omitted-field filling
    from ``MCPCallerIdentity``, and fail-closed HTTP 403 on conflicts
    (including ``parent_session_id`` and ``harness``/``host``).
  * Session-to-token binding via ``SessionTokenBinder`` for header, query,
    and body ``session_id`` values so binding cannot be bypassed by omitting
    session headers.

Zero external dependencies: uses only Python stdlib + internal ``v3core``
modules. Never logs or echoes raw Bearer tokens or secrets.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .http_transport import SessionTokenBinder, get_header_values
from .memory_scope import (
    ERR_INVALID_SCOPE,
    ERR_SCOPE_OWNERSHIP_CONFLICT,
    ReadContext,
    VALID_SCOPES,
)

ERR_PERMISSION_DENIED: str = "PERMISSION_DENIED"

# Tools that are strictly read-only and permitted for ``read_only`` tokens
# (subject to caller scope enforcement in ``enforce_tool_scope``).
READ_ONLY_TOOL_NAMES: frozenset[str] = frozenset({
    "v3_status",
    "v3_search",
    "v3_prefetch",
    "v3_get_message_context",
    "v3_get",
    "v3_health",
    "hm_get",
    "hm_status",
    "v3_moc_overview",
    "v3_moc_get",
    "hm_handbook_get",
    "hm_handbook_list",
})

# Tools that perform scoped mutations permitted for ``scoped_write`` tokens
# (subject to scope binding and forbidding ``scope="global"``).
SCOPED_WRITE_ALLOWED_TOOLS: frozenset[str] = frozenset({
    "v3_store",
    "v3_add",
    "hm_write",
    "v3_delete",
    "v3_extract",
})

# Actions on ``v3_update`` permitted for ``scoped_write`` tokens.
# All other actions (organize, dedup, sync, topic_maintain, affinity,
# propagate, rebuild) are unscoped administrative actions requiring ``full``.
SCOPED_WRITE_V3_UPDATE_ACTIONS: frozenset[str] = frozenset({
    "correct",
    "delete",
})

# Actions on ``v3_manage`` permitted for ``scoped_write`` tokens.
# ``import_seed`` and ``import_full`` are unscoped administrative actions
# requiring ``full``.
SCOPED_WRITE_V3_MANAGE_ACTIONS: frozenset[str] = frozenset({
    "checkpoint",
    "checkpoint_delete",
    "checkpoint_prune",
    "crl_evaluate",
    "extract",
})

# Routes that mutate server state / memory / checkpoints / CRL session state.
MUTATING_HTTP_ROUTES: frozenset[str] = frozenset({
    ("POST", "/events"),
    ("POST", "/checkpoints"),
    ("POST", "/crl/evaluate"),
})


@dataclass(frozen=True)
class AuthorizedRequest:
    """Validated, scope-bound request context produced by the authz layer."""

    entry: Any | None
    identity: Any | None
    effective_config: Any
    query_params: dict[str, str]
    body: dict[str, Any] | None
    allow_explicit_global: bool = False


def _err(status: int, message: str, *, error_code: str = "") -> tuple[int, dict[str, Any]]:
    payload: dict[str, Any] = {"ok": False, "error": message}
    if error_code:
        payload["error_code"] = error_code
    return status, payload


def check_header_identity_conflicts(
    headers: Any,
    identity: Any,
    *,
    check_mcp_session_id: bool = False,
) -> str:
    """Validate ``X-Hippocampus-*`` (and optionally ``Mcp-Session-Id``) headers.

    Returns an empty string when valid, or a non-empty error message on conflict.
    Mirrors ``mcp_http._check_header_identity_conflicts`` rules exactly.
    """
    if headers is None or identity is None:
        return ""
    id_project = str(getattr(identity, "project_id", "") or "").strip()
    id_harness = str(getattr(identity, "harness", "") or "").strip().lower()
    id_agent = str(getattr(identity, "effective_agent_id", "") or "").strip()
    pinned_session = str(getattr(identity, "session_id", "") or "").strip()

    for raw_proj in get_header_values(headers, "X-Hippocampus-Project"):
        hdr_proj = raw_proj.strip()
        if hdr_proj and hdr_proj != id_project:
            return f"X-Hippocampus-Project={hdr_proj!r} conflicts with token project_id"
    for raw_harness in get_header_values(headers, "X-Hippocampus-Harness"):
        hdr_harness = raw_harness.strip().lower()
        if hdr_harness and hdr_harness != id_harness:
            return f"X-Hippocampus-Harness={hdr_harness!r} conflicts with token harness"
    for raw_agent in get_header_values(headers, "X-Hippocampus-Agent"):
        hdr_agent = raw_agent.strip()
        if hdr_agent and hdr_agent != id_agent:
            return f"X-Hippocampus-Agent={hdr_agent!r} conflicts with token agent_id"
    if pinned_session:
        for raw_session in get_header_values(headers, "X-Hippocampus-Session"):
            hdr_session = raw_session.strip()
            if hdr_session and hdr_session != pinned_session:
                return f"X-Hippocampus-Session={hdr_session!r} conflicts with token session_id"
        if check_mcp_session_id:
            for raw_mcp_sid in get_header_values(headers, "Mcp-Session-Id"):
                mcp_sid = raw_mcp_sid.strip()
                if mcp_sid and mcp_sid != pinned_session:
                    return f"Mcp-Session-Id={mcp_sid!r} conflicts with token session_id"
    return ""


def effective_config_for_identity(
    base_config: Any,
    identity: Any,
) -> tuple[Any, tuple[int, dict[str, Any]] | None]:
    """Return a non-mutating config overlay bound to ``identity`` when scoped.

    When ``identity`` is ``None`` or ``identity.is_unscoped``, returns
    ``base_config`` unchanged. Fails closed with HTTP 403 if the base profile
    already pins a conflicting ``project_id`` or ``agent_id``.
    """
    if identity is None or bool(getattr(identity, "is_unscoped", False)):
        return base_config, None

    id_project = str(getattr(identity, "project_id", "") or "").strip()
    id_agent = str(getattr(identity, "effective_agent_id", "") or "").strip()
    id_harness = str(getattr(identity, "harness", "") or "").strip().lower()

    configured = ReadContext.from_config(base_config)
    if configured.project_id and id_project and configured.project_id != id_project:
        return None, _err(
            403,
            "token project_id conflicts with the bridge profile",
            error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
        )
    if configured.agent_id and id_agent and configured.agent_id != id_agent:
        return None, _err(
            403,
            "token agent_id conflicts with the bridge profile",
            error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
        )

    eff_project = configured.project_id or id_project
    eff_agent = configured.agent_id or id_agent
    eff_host = configured.host or id_harness

    if base_config is None:
        return {
            "body": {
                "project_id": eff_project,
                "agent_id": eff_agent,
                "host": eff_host,
            }
        }, None

    if isinstance(base_config, Mapping):
        copied = dict(base_config)
        existing_body = copied.get("body")
        body_dict = dict(existing_body) if isinstance(existing_body, Mapping) else {}
        body_dict["project_id"] = eff_project
        body_dict["agent_id"] = eff_agent
        if eff_host:
            body_dict["host"] = eff_host
        copied["body"] = body_dict
        return copied, None

    if dataclasses.is_dataclass(base_config) and hasattr(base_config, "body"):
        from .config_model import BodyIdentityConfig

        existing_body = getattr(base_config, "body", None)
        default_scope = (
            str(getattr(existing_body, "default_scope", "") or "global")
            if existing_body is not None
            else "global"
        )
        new_body = BodyIdentityConfig(
            agent_id=eff_agent,
            project_id=eff_project,
            host=eff_host,
            default_scope=default_scope,
        )
        return dataclasses.replace(base_config, body=new_body), None

    return base_config, None


def _check_tool_permission(
    tool_name: str,
    args: Mapping[str, Any],
    tier: str,
) -> tuple[int, dict[str, Any]] | None:
    """Enforce ``permission_tier`` for ``POST /tool`` before dispatch."""
    t_name = str(tool_name or "").strip()
    if tier == "full":
        return None

    if tier == "read_only":
        if t_name in READ_ONLY_TOOL_NAMES:
            return None
        return _err(
            403,
            f"permission_tier='read_only' forbids tool {t_name!r}",
            error_code=ERR_PERMISSION_DENIED,
        )

    if tier == "scoped_write":
        if t_name in READ_ONLY_TOOL_NAMES:
            return None
        if t_name in SCOPED_WRITE_ALLOWED_TOOLS:
            return None
        if t_name == "v3_update":
            action = str(args.get("action") or "").strip().lower()
            if action in SCOPED_WRITE_V3_UPDATE_ACTIONS:
                return None
            return _err(
                403,
                f"permission_tier='scoped_write' forbids v3_update action={action!r}",
                error_code=ERR_PERMISSION_DENIED,
            )
        if t_name == "v3_manage":
            action = str(args.get("action") or "extract").strip().lower()
            if action in SCOPED_WRITE_V3_MANAGE_ACTIONS:
                return None
            return _err(
                403,
                f"permission_tier='scoped_write' forbids v3_manage action={action!r}",
                error_code=ERR_PERMISSION_DENIED,
            )
        return _err(
            403,
            f"permission_tier='scoped_write' forbids administrative tool {t_name!r}",
            error_code=ERR_PERMISSION_DENIED,
        )

    return _err(
        403,
        f"unsupported permission_tier={tier!r}",
        error_code=ERR_PERMISSION_DENIED,
    )


def _check_scope_value(
    raw_scope: str,
    *,
    tier: str,
    is_write: bool,
) -> tuple[int, dict[str, Any]] | None:
    scope = str(raw_scope or "").strip().lower()
    if not scope:
        return None
    if scope not in VALID_SCOPES:
        return _err(400, "invalid scope", error_code=ERR_INVALID_SCOPE)
    if is_write and scope == "global" and tier != "full":
        return _err(
            403,
            f"permission_tier={tier!r} forbids scope='global' writes",
            error_code=ERR_PERMISSION_DENIED,
        )
    return None


def _validate_mapping_identity(
    data: Mapping[str, Any],
    identity: Any,
    *,
    check_host: bool,
    is_write: bool,
) -> tuple[int, dict[str, Any]] | None:
    """Validate identity/scope fields in a request dict against ``identity``."""
    is_unscoped = bool(getattr(identity, "is_unscoped", False))
    tier = str(getattr(identity, "permission_tier", "") or "").strip().lower()
    id_project = str(getattr(identity, "project_id", "") or "").strip()
    id_agent = str(getattr(identity, "effective_agent_id", "") or "").strip()
    id_session = str(getattr(identity, "session_id", "") or "").strip()
    id_harness = str(getattr(identity, "harness", "") or "").strip().lower()

    # Check scope value & permission tier for global writes.
    scope_err = _check_scope_value(str(data.get("scope") or ""), tier=tier, is_write=is_write)
    if scope_err is not None:
        return scope_err

    # Check harness explicitly whenever provided (even for unscoped tokens).
    req_harness = str(data.get("harness") or "").strip().lower()
    if req_harness and id_harness and req_harness != id_harness:
        return _err(
            403,
            "harness conflicts with token harness",
            error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
        )

    # Check pinned session_id and parent_session_id (applies even if unscoped).
    req_sid = str(data.get("session_id") or "").strip()
    req_parent_sid = str(data.get("parent_session_id") or "").strip()
    if id_session:
        if req_sid and req_sid != id_session:
            return _err(
                403,
                "session_id conflicts with token session_id",
                error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
            )
        if req_parent_sid and req_parent_sid != id_session:
            return _err(
                403,
                "parent_session_id conflicts with token session_id",
                error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
            )

    if not is_unscoped:
        req_project = str(data.get("project_id") or data.get("project") or "").strip()
        if req_project and req_project != id_project:
            return _err(
                403,
                "project_id conflicts with token project_id",
                error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
            )
        req_agent = str(data.get("agent_id") or data.get("agent") or "").strip()
        if req_agent and req_agent != id_agent:
            return _err(
                403,
                "agent_id conflicts with token agent_id",
                error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
            )
        if check_host:
            req_host = str(data.get("host") or "").strip().lower()
            if req_host and id_harness and req_host != id_harness:
                return _err(
                    403,
                    "host conflicts with token harness",
                    error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
                )

    # Inspect nested provenance mapping if present (prevents provenance smuggling).
    prov = data.get("provenance")
    if isinstance(prov, Mapping):
        prov_err = _validate_mapping_identity(
            prov,
            identity,
            check_host=check_host,
            is_write=is_write,
        )
        if prov_err is not None:
            return prov_err

    return None


def _bind_sessions(
    binder: SessionTokenBinder | None,
    token_id: str,
    session_ids: Sequence[str],
) -> tuple[int, dict[str, Any]] | None:
    if binder is None:
        return None
    seen: set[str] = set()
    for raw_sid in session_ids:
        sid = str(raw_sid or "").strip()
        if not sid or sid == "*" or sid in seen:
            continue
        seen.add(sid)
        status, err_msg = binder.bind_or_validate(sid, token_id)
        if status != 200:
            return _err(status, err_msg, error_code=ERR_SCOPE_OWNERSHIP_CONFLICT if status == 403 else "")
    return None


def authorize_http_request(
    *,
    method: str,
    route: str,
    headers: Any,
    entry: Any | None,
    base_config: Any,
    session_binder: SessionTokenBinder | None = None,
    raw_query: Mapping[str, Sequence[str]] | None = None,
    body: Mapping[str, Any] | None = None,
) -> tuple[AuthorizedRequest | None, tuple[int, dict[str, Any]] | None]:
    """Centralized HTTP authorization and scope binding before route dispatch.

    When ``entry is None`` (unauthenticated loopback mode), returns a passthrough
    ``AuthorizedRequest`` with ``base_config`` untouched.
    """
    flat_query: dict[str, str] = {}
    if raw_query:
        for k, vals in raw_query.items():
            if vals:
                flat_query[str(k)] = str(vals[0] or "").strip()

    if entry is None:
        return (
            AuthorizedRequest(
                entry=None,
                identity=None,
                effective_config=base_config,
                query_params=flat_query,
                body=dict(body) if isinstance(body, Mapping) else None,
                allow_explicit_global=False,
            ),
            None,
        )

    identity = getattr(entry, "identity", None)
    if identity is None:
        return None, _err(403, "authenticated token is missing caller identity", error_code=ERR_PERMISSION_DENIED)

    token_id = str(getattr(entry, "token_id", "") or "").strip()
    tier = str(getattr(identity, "permission_tier", "") or "").strip().lower()
    is_unscoped = bool(getattr(identity, "is_unscoped", False))
    id_project = str(getattr(identity, "project_id", "") or "").strip()
    id_agent = str(getattr(identity, "effective_agent_id", "") or "").strip()
    id_session = str(getattr(identity, "session_id", "") or "").strip()
    id_harness = str(getattr(identity, "harness", "") or "").strip().lower()

    # 1. Header identity conflict checks (X-Hippocampus-* and Mcp-Session-Id).
    header_conflict = check_header_identity_conflicts(
        headers,
        identity,
        check_mcp_session_id=True,
    )
    if header_conflict:
        return None, _err(403, header_conflict, error_code=ERR_SCOPE_OWNERSHIP_CONFLICT)

    # 2. Bind header session IDs through session_binder.
    header_sids: list[str] = []
    header_sids.extend(get_header_values(headers, "Mcp-Session-Id"))
    header_sids.extend(get_header_values(headers, "X-Hippocampus-Session"))
    bind_err = _bind_sessions(session_binder, token_id, header_sids)
    if bind_err is not None:
        return None, bind_err

    # 3. Route-level permission tier enforcement.
    method_upper = str(method or "").upper()
    route_key = (method_upper, route)
    if route_key in MUTATING_HTTP_ROUTES and tier == "read_only":
        return None, _err(
            403,
            f"permission_tier='read_only' forbids {method_upper} {route}",
            error_code=ERR_PERMISSION_DENIED,
        )

    # 4. Compute effective scoped config overlay (fails closed on base profile conflict).
    eff_config, cfg_err = effective_config_for_identity(base_config, identity)
    if cfg_err is not None:
        return None, cfg_err

    base_configured = ReadContext.from_config(base_config)
    base_profile_scoped = bool(base_configured.project_id or base_configured.agent_id)
    allow_explicit_global = bool(tier == "full" and not base_profile_scoped)

    sessions_to_bind: list[str] = []

    # 5. Validate & fill query parameters (GET /checkpoints, GET /handoff, GET /status).
    if raw_query:
        for param_name in ("project_id", "agent_id", "session_id", "parent_session_id", "harness", "host"):
            for raw_val in raw_query.get(param_name) or ():
                val = str(raw_val or "").strip()
                if not val:
                    continue
                q_err = _validate_mapping_identity(
                    {param_name: val},
                    identity,
                    check_host=True,
                    is_write=False,
                )
                if q_err is not None:
                    return None, q_err

    if method_upper == "GET" and route in ("/checkpoints", "/handoff"):
        if not is_unscoped:
            if id_project and not flat_query.get("project_id"):
                flat_query["project_id"] = id_project
            if id_agent and not flat_query.get("agent_id"):
                flat_query["agent_id"] = id_agent
        if id_session and not flat_query.get("session_id"):
            flat_query["session_id"] = id_session
        if flat_query.get("session_id"):
            sessions_to_bind.append(flat_query["session_id"])
        if flat_query.get("parent_session_id"):
            sessions_to_bind.append(flat_query["parent_session_id"])

    # 6. Validate & fill JSON body for POST routes.
    patched_body: dict[str, Any] | None = dict(body) if isinstance(body, Mapping) else None
    if method_upper == "POST" and patched_body is not None:
        if route == "/tool":
            tool_name = str(patched_body.get("name") or "").strip()
            if not tool_name:
                return None, _err(400, "name is required")
            raw_args = patched_body.get("args")
            if raw_args is None:
                tool_args: dict[str, Any] = {}
            elif isinstance(raw_args, Mapping):
                tool_args = dict(raw_args)
            else:
                return None, _err(400, "args must be object")

            # Enforce permission tier BEFORE touching args or dispatching tool.
            perm_err = _check_tool_permission(tool_name, tool_args, tier)
            if perm_err is not None:
                return None, perm_err

            is_write_tool = tool_name not in READ_ONLY_TOOL_NAMES
            # Validate both top-level body fields and tool args against identity.
            top_err = _validate_mapping_identity(
                patched_body,
                identity,
                check_host=True,
                is_write=is_write_tool,
            )
            if top_err is not None:
                return None, top_err
            args_err = _validate_mapping_identity(
                tool_args,
                identity,
                check_host=True,
                is_write=is_write_tool,
            )
            if args_err is not None:
                return None, args_err

            # Fill omitted scope fields into tool_args from token identity.
            if not is_unscoped:
                if id_project and not str(tool_args.get("project_id") or "").strip():
                    tool_args["project_id"] = id_project
                if id_agent and not str(tool_args.get("agent_id") or "").strip():
                    tool_args["agent_id"] = id_agent
            if id_session and not str(tool_args.get("session_id") or "").strip():
                tool_args["session_id"] = id_session

            eff_sid = str(tool_args.get("session_id") or patched_body.get("session_id") or "").strip()
            if eff_sid:
                sessions_to_bind.append(eff_sid)
            eff_parent_sid = str(
                tool_args.get("parent_session_id") or patched_body.get("parent_session_id") or ""
            ).strip()
            if eff_parent_sid:
                sessions_to_bind.append(eff_parent_sid)

            patched_body["args"] = tool_args
        else:
            is_write_route = route_key in MUTATING_HTTP_ROUTES
            body_err = _validate_mapping_identity(
                patched_body,
                identity,
                check_host=True,
                is_write=is_write_route,
            )
            if body_err is not None:
                return None, body_err

            if not is_unscoped:
                if id_project and not str(patched_body.get("project_id") or "").strip():
                    patched_body["project_id"] = id_project
                if id_agent and not str(patched_body.get("agent_id") or "").strip():
                    patched_body["agent_id"] = id_agent
                if route in ("/events", "/checkpoints") and id_harness and not str(patched_body.get("host") or "").strip():
                    patched_body["host"] = id_harness
            if id_session and not str(patched_body.get("session_id") or "").strip():
                patched_body["session_id"] = id_session

            eff_sid = str(patched_body.get("session_id") or "").strip()
            if eff_sid:
                sessions_to_bind.append(eff_sid)
            eff_parent_sid = str(patched_body.get("parent_session_id") or "").strip()
            if eff_parent_sid:
                sessions_to_bind.append(eff_parent_sid)

    # 7. Bind concrete body/query session IDs through session_binder.
    sess_bind_err = _bind_sessions(session_binder, token_id, sessions_to_bind)
    if sess_bind_err is not None:
        return None, sess_bind_err

    return (
        AuthorizedRequest(
            entry=entry,
            identity=identity,
            effective_config=eff_config,
            query_params=flat_query,
            body=patched_body,
            allow_explicit_global=allow_explicit_global,
        ),
        None,
    )


__all__ = [
    "AuthorizedRequest",
    "ERR_PERMISSION_DENIED",
    "MUTATING_HTTP_ROUTES",
    "READ_ONLY_TOOL_NAMES",
    "SCOPED_WRITE_ALLOWED_TOOLS",
    "SCOPED_WRITE_V3_MANAGE_ACTIONS",
    "SCOPED_WRITE_V3_UPDATE_ACTIONS",
    "authorize_http_request",
    "check_header_identity_conflicts",
    "effective_config_for_identity",
]
