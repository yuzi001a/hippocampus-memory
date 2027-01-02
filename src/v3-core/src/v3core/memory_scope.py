"""Shared Brain + Local Bodies — scope, ownership, visibility, and PG advisory locks.

Separates shared long-term knowledge (``global`` / ``project``) from local body
execution state (``agent`` / ``session``) while preserving 100% backward
compatibility for legacy unscoped rows and callers.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

logger = logging.getLogger("v3core.memory_scope")

VALID_SCOPES: tuple[str, ...] = ("global", "project", "agent", "session")
DEFAULT_SCOPE: str = "global"
ERR_SCOPE_OWNERSHIP_CONFLICT: str = "SCOPE_OWNERSHIP_CONFLICT"
ERR_SCOPE_UNAUTHORIZED: str = "SCOPE_UNAUTHORIZED"
ERR_SCOPE_VALIDATION_FAILED: str = "SCOPE_VALIDATION_FAILED"
ERR_INVALID_SCOPE: str = "INVALID_SCOPE"

SCOPED_WRITE_TOOL_NAMES: tuple[str, ...] = ("v3_store", "v3_add", "hm_write")
SHARED_ONLY_TOOL_NAMES: tuple[str, ...] = (
    "v3_moc_overview",
    "v3_moc_get",
    "v3_moc_sync",
    "hm_handbook_get",
    "hm_handbook_list",
    "hm_handbook_set",
    "hm_handbook_del",
)
SHARED_ONLY_V3_GET_TARGETS: tuple[str, ...] = ("handbook", "overview", "hand帐")
SCOPED_TOOL_NAMES: tuple[str, ...] = (
    "v3_store",
    "v3_add",
    "hm_write",
    "v3_search",
    "v3_get",
    "v3_get_message_context",
    "v3_moc_overview",
    "v3_moc_get",
    "v3_moc_sync",
    "hm_get",
    "hm_handbook_get",
    "hm_handbook_list",
    "hm_handbook_set",
    "hm_handbook_del",
    "v3_update",
    "v3_delete",
    "v3_manage",
    "v3_topic_correct",
    "v3_prefetch",
)


class ScopeEnforcementError(ValueError):
    """Fail-closed scope enforcement error with zero-PII structured payloads."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = ERR_SCOPE_OWNERSHIP_CONFLICT,
        http_status: int = 403,
    ) -> None:
        super().__init__(message)
        self.message = str(message)
        self.error_code = str(error_code or ERR_SCOPE_OWNERSHIP_CONFLICT)
        self.http_status = int(http_status)

    def to_http_payload(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": self.message,
            "error_code": self.error_code,
        }

    def to_tool_payload(self) -> dict[str, Any]:
        return {
            "success": False,
            "durable": False,
            "status": "DURABLE_FAILED",
            "error": self.error_code,
            "error_code": self.error_code,
            "message": self.message,
        }


@dataclass(frozen=True)
class ResolvedReadScope:
    """Validated read scope binding returned by :func:`enforce_read_scope`."""

    configured: "ReadContext"
    read_context: "ReadContext | None"
    project_id: str
    agent_id: str
    profile_scoped: bool
    caller_scoped: bool


@dataclass
class MemoryScope:
    """Normalized scope & ownership metadata for a memory or checkpoint."""

    scope: str = DEFAULT_SCOPE
    project_id: str = ""
    agent_id: str = ""
    host: str = ""
    session_id: str = ""

    def validate(self) -> "MemoryScope":
        """Fail-closed validation of scope + required boundary identifiers."""
        s = str(self.scope or DEFAULT_SCOPE).strip().lower()
        if s not in VALID_SCOPES:
            raise ValueError(f"无效 scope={self.scope!r}；允许值: {VALID_SCOPES}")
        self.scope = s
        self.project_id = str(self.project_id or "").strip()
        self.agent_id = str(self.agent_id or "").strip()
        self.host = str(self.host or "").strip()
        self.session_id = str(self.session_id or "").strip()

        if s == "project" and not self.project_id:
            raise ValueError("scope='project' 时必须提供非空 project_id")
        if s == "agent" and not self.agent_id:
            raise ValueError("scope='agent' 时必须提供非空 agent_id")
        if s == "session" and not self.session_id:
            raise ValueError("scope='session' 时必须提供非空 session_id")
        return self

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any] | None,
        *,
        default_scope: str = DEFAULT_SCOPE,
    ) -> "MemoryScope":
        """Extract scope metadata from a record, args dict, or nested provenance."""
        if not isinstance(data, Mapping):
            return cls(scope=default_scope)
        prov = data.get("provenance") if isinstance(data.get("provenance"), Mapping) else {}

        def _pick(*keys: str) -> str:
            for k in keys:
                v = data.get(k)
                if v is not None and str(v).strip():
                    return str(v).strip()
            for k in keys:
                v = prov.get(k)
                if v is not None and str(v).strip():
                    return str(v).strip()
            return ""

        raw_scope = _pick("scope") or default_scope
        return cls(
            scope=raw_scope.lower(),
            project_id=_pick("project_id", "project"),
            agent_id=_pick("agent_id", "agent"),
            host=_pick("host", "writer_host"),
            session_id=_pick("session_id"),
        )

    def owner_key(self) -> tuple[str, str]:
        """Use only the boundary checked by is_visible, ignoring writer metadata."""
        self.validate()
        return self.scope, {
            "global": "",
            "project": self.project_id,
            "agent": self.agent_id,
            "session": self.session_id,
        }[self.scope]

    def to_provenance_dict(self) -> dict[str, str]:
        """Return compact non-empty provenance keys (plus explicit scope)."""
        out: dict[str, str] = {"scope": self.scope or DEFAULT_SCOPE}
        if self.project_id:
            out["project_id"] = self.project_id
        if self.agent_id:
            out["agent_id"] = self.agent_id
        if self.host:
            out["host"] = self.host
        if self.session_id:
            out["session_id"] = self.session_id
        return out

    def merge_into_provenance(self, provenance: Mapping[str, Any] | None) -> dict[str, Any]:
        """Return a new provenance dict with validated scope keys merged in."""
        merged = dict(provenance) if isinstance(provenance, Mapping) else {}
        merged.update(self.to_provenance_dict())
        return merged


@dataclass
class ReadContext:
    """Caller / Local Body identity used for read-visibility & mutation checks."""

    agent_id: str = ""
    project_id: str = ""
    session_id: str = ""
    host: str = ""
    include_scopes: tuple[str, ...] | None = None
    unrestricted: bool = False

    @classmethod
    def from_config(cls, cfg: Any, *, session_id: str = "") -> "ReadContext":
        body = None
        if isinstance(cfg, Mapping):
            body = cfg.get("body") or cfg.get("identity")
        elif cfg is not None:
            body = getattr(cfg, "body", None)
        if body is None:
            return cls(session_id=str(session_id or "").strip())
        if isinstance(body, Mapping):
            return cls(
                agent_id=str(body.get("agent_id") or "").strip(),
                project_id=str(body.get("project_id") or "").strip(),
                host=str(body.get("host") or "").strip(),
                session_id=str(session_id or "").strip(),
            )
        return cls(
            agent_id=str(getattr(body, "agent_id", "") or "").strip(),
            project_id=str(getattr(body, "project_id", "") or "").strip(),
            host=str(getattr(body, "host", "") or "").strip(),
            session_id=str(session_id or "").strip(),
        )


def is_visible(record_scope: MemoryScope, reader: ReadContext | None) -> bool:
    """Return True if ``record_scope`` is visible to ``reader``."""
    if reader is None:
        return True
    s = str(record_scope.scope or DEFAULT_SCOPE).strip().lower()
    if reader.include_scopes is not None and s not in reader.include_scopes:
        return False
    if reader.unrestricted:
        return True
    if s == "global":
        return True
    if s == "project":
        return bool(reader.project_id) and reader.project_id == record_scope.project_id
    if s == "agent":
        return bool(reader.agent_id) and reader.agent_id == record_scope.agent_id
    if s == "session":
        rec_session = str(record_scope.session_id or "").strip()
        reader_session = str(reader.session_id or "").strip()
        if not (rec_session and reader_session and reader_session == rec_session):
            return False
        rec_project = str(record_scope.project_id or "").strip()
        reader_project = str(reader.project_id or "").strip()
        if rec_project and reader_project != rec_project:
            return False
        rec_agent = str(record_scope.agent_id or "").strip()
        reader_agent = str(reader.agent_id or "").strip()
        if rec_agent and reader_agent != rec_agent:
            return False
        return True
    return False


def recall_read_context(config: Any, *, session_id: str = "") -> ReadContext | None:
    """Activate scoped recall for a profile with a configured Local Body."""
    reader = ReadContext.from_config(config, session_id=session_id)
    return reader if reader.agent_id or reader.project_id else None


def limits_recall(reader: ReadContext | None) -> bool:
    return reader is not None and (not reader.unrestricted or reader.include_scopes is not None)


def resolve_scoped_write_scope(
    cfg: Any,
    configured: ReadContext,
    requested_scope: str = "",
    *,
    session_id: str = "",
) -> tuple[str, str]:
    """Resolve effective write scope for a scoped profile (never falls back to global)."""
    req = str(requested_scope or "").strip().lower()
    if req:
        if req not in VALID_SCOPES or req == "global":
            return "", ERR_SCOPE_OWNERSHIP_CONFLICT
        if req == "project" and not configured.project_id:
            return "", ERR_SCOPE_OWNERSHIP_CONFLICT
        if req == "agent" and not configured.agent_id:
            return "", ERR_SCOPE_OWNERSHIP_CONFLICT
        return req, ""

    body = None
    if isinstance(cfg, Mapping):
        body = cfg.get("body") or cfg.get("identity")
    elif cfg is not None:
        body = getattr(cfg, "body", None)
    default_scope = ""
    if isinstance(body, Mapping):
        default_scope = str(body.get("default_scope") or "").strip().lower()
    elif body is not None:
        default_scope = str(getattr(body, "default_scope", "") or "").strip().lower()

    eff_sid = str(session_id or configured.session_id or "").strip()
    if default_scope == "session" and eff_sid:
        return "session", ""
    if default_scope == "agent" and configured.agent_id:
        return "agent", ""
    if default_scope == "project" and configured.project_id:
        return "project", ""
    return ("project" if configured.project_id else "agent"), ""


def enforce_read_scope(
    cfg: Any,
    *,
    session_id: str = "",
    active_session_id: str = "",
    project_id: str = "",
    agent_id: str = "",
    include_scopes: Any = None,
    caller_scoped: bool = False,
    strict_unscoped_caller: bool = False,
) -> ResolvedReadScope:
    """Fail-closed read scope resolution shared by HTTP bridge and V3Core.

    When the active profile configures ``project_id`` or ``agent_id``, any
    conflicting caller-supplied boundary fails closed with HTTP 403
    ``SCOPE_OWNERSHIP_CONFLICT``, and omitted boundaries are filled from the
    trusted profile. Unscoped profiles keep working normally when no boundary
    is configured.
    """
    req_sid = str(session_id or "").strip()
    trusted_sid = str(active_session_id or "").strip()
    eff_sid = trusted_sid or req_sid
    configured = ReadContext.from_config(cfg, session_id=eff_sid)
    profile_scoped = bool(configured.project_id or configured.agent_id)
    req_project = str(project_id or "").strip()
    req_agent = str(agent_id or "").strip()
    eff_caller_scoped = bool(caller_scoped or req_project or req_agent or include_scopes is not None)

    normalized_inc: tuple[str, ...] | None = None
    if include_scopes is not None:
        if not isinstance(include_scopes, (list, tuple)) or any(
            scope not in VALID_SCOPES for scope in include_scopes
        ):
            raise ScopeEnforcementError(
                "invalid include_scopes",
                error_code=ERR_INVALID_SCOPE,
                http_status=400,
            )
        normalized_inc = tuple(include_scopes)

    if profile_scoped:
        if (
            (req_project and req_project != configured.project_id)
            or (req_agent and req_agent != configured.agent_id)
            or (trusted_sid and req_sid and req_sid != trusted_sid)
        ):
            raise ScopeEnforcementError(
                "scope conflicts with the bridge profile",
                error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
                http_status=403,
            )
        eff_project = configured.project_id
        eff_agent = configured.agent_id
        read_ctx: ReadContext | None = ReadContext(
            agent_id=eff_agent,
            project_id=eff_project,
            session_id=configured.session_id,
            host=configured.host,
            include_scopes=normalized_inc,
        )
    elif strict_unscoped_caller and eff_caller_scoped:
        if req_project or req_agent:
            raise ScopeEnforcementError(
                "scope conflicts with the bridge profile",
                error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
                http_status=403,
            )
        eff_project = ""
        eff_agent = ""
        read_ctx = ReadContext(
            agent_id="",
            project_id="",
            session_id=configured.session_id,
            host=configured.host,
            include_scopes=normalized_inc,
        )
    else:
        eff_project = req_project
        eff_agent = req_agent
        if eff_caller_scoped:
            read_ctx = ReadContext(
                agent_id=eff_agent,
                project_id=eff_project,
                session_id=configured.session_id,
                host=configured.host,
                include_scopes=normalized_inc,
            )
        else:
            read_ctx = None

    return ResolvedReadScope(
        configured=configured,
        read_context=read_ctx,
        project_id=eff_project,
        agent_id=eff_agent,
        profile_scoped=profile_scoped,
        caller_scoped=eff_caller_scoped,
    )


def enforce_tool_scope(
    cfg: Any,
    tool_name: str,
    args: Mapping[str, Any] | None,
    *,
    session_id: str = "",
) -> dict[str, Any]:
    """Fail-closed tool dispatch scope enforcement shared by HTTP bridge and Hermes.

    Never mutates the caller's ``args`` mapping. Rejects conflicting scope
    parameters with :class:`ScopeEnforcementError` before any tool executes.
    """
    if args is None:
        patched: dict[str, Any] = {}
    elif isinstance(args, Mapping):
        patched = dict(args)
    else:
        raise ScopeEnforcementError(
            "args must be object",
            error_code=ERR_SCOPE_VALIDATION_FAILED,
            http_status=400,
        )

    eff_sid = str(session_id or patched.get("session_id") or "").strip()
    configured = ReadContext.from_config(cfg, session_id=eff_sid)
    profile_scoped = bool(configured.project_id or configured.agent_id)
    req_project = str(patched.get("project_id") or "").strip()
    req_agent = str(patched.get("agent_id") or "").strip()
    caller_scoped = bool(profile_scoped or req_project or req_agent or patched.get("include_scopes") is not None)

    if profile_scoped:
        req_scope = str(patched.get("scope") or "").strip().lower()
        scope_err = ""
        eff_scope = ""
        if tool_name in SCOPED_WRITE_TOOL_NAMES:
            eff_scope, scope_err = resolve_scoped_write_scope(
                cfg,
                configured,
                req_scope,
                session_id=eff_sid,
            )

        if (
            (req_project and req_project != configured.project_id)
            or (req_agent and req_agent != configured.agent_id)
            or scope_err
        ):
            raise ScopeEnforcementError(
                "scope conflicts with the bridge profile",
                error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
                http_status=403,
            )
    else:
        req_scope = ""
        eff_scope = ""

    if caller_scoped:
        if tool_name in SHARED_ONLY_TOOL_NAMES:
            raise ScopeEnforcementError(
                f"{tool_name} is unavailable to scoped callers",
                error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
                http_status=403,
            )
        if tool_name == "v3_get":
            target = str(patched.get("target") or "status").strip()
            if target in SHARED_ONLY_V3_GET_TARGETS:
                raise ScopeEnforcementError(
                    f"v3_get target {target!r} is unavailable to scoped callers",
                    error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
                    http_status=403,
                )
            if target == "topic_timeline":
                raise ScopeEnforcementError(
                    "unauthorized historical topic read",
                    error_code=ERR_SCOPE_UNAUTHORIZED,
                    http_status=403,
                )

    if not profile_scoped:
        return patched

    if configured.project_id and not req_project:
        patched["project_id"] = configured.project_id
    if configured.agent_id and not req_agent:
        patched["agent_id"] = configured.agent_id
    if eff_scope and not req_scope:
        patched["scope"] = eff_scope
    return patched


def enforce_checkpoint_write_scope(
    cfg: Any,
    fields: Mapping[str, Any],
    *,
    session_id: str = "",
) -> dict[str, Any]:
    """Fail-closed scope enforcement for checkpoint writes."""
    patched = dict(fields)
    configured = ReadContext.from_config(cfg, session_id=session_id)
    if not (configured.project_id or configured.agent_id):
        return patched

    req_project = str(patched.get("project_id") or "").strip()
    req_agent = str(patched.get("agent_id") or "").strip()
    req_scope = str(patched.get("scope") or "").strip().lower()
    if (
        (req_project and req_project != configured.project_id)
        or (req_agent and req_agent != configured.agent_id)
        or req_scope == "global"
    ):
        raise ScopeEnforcementError(
            "scope conflicts with the bridge profile",
            error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
            http_status=403,
        )

    if configured.project_id and not req_project:
        patched["project_id"] = configured.project_id
    if configured.agent_id and not req_agent:
        patched["agent_id"] = configured.agent_id
    return patched


def normalize_rerank_scopes(value: Any) -> tuple[str, ...]:
    """Resolve an explicit outbound allowlist. Invalid policies permit nothing."""
    if not isinstance(value, (list, tuple)):
        return ()
    scopes = tuple(str(scope).strip().lower() for scope in value)
    return scopes if all(scope in VALID_SCOPES for scope in scopes) else ()


def can_mutate(record_scope: MemoryScope, actor: ReadContext | None) -> tuple[bool, str]:
    """Check whether ``actor`` may correct or archive a record with ``record_scope``."""
    if actor is None or actor.unrestricted:
        return True, ""
    if record_scope is None:
        return False, ERR_SCOPE_OWNERSHIP_CONFLICT
    s = str(record_scope.scope or "").strip().lower()
    if s == "project":
        rec_project = str(record_scope.project_id or "").strip()
        act_project = str(actor.project_id or "").strip()
        if rec_project and act_project and act_project == rec_project:
            return True, ""
        return False, ERR_SCOPE_OWNERSHIP_CONFLICT
    if s == "agent":
        rec_agent = str(record_scope.agent_id or "").strip()
        act_agent = str(actor.agent_id or "").strip()
        if rec_agent and act_agent and act_agent == rec_agent:
            return True, ""
        return False, ERR_SCOPE_OWNERSHIP_CONFLICT
    if s == "session":
        rec_session = str(record_scope.session_id or "").strip()
        act_session = str(actor.session_id or "").strip()
        if not (rec_session and act_session and act_session == rec_session):
            return False, ERR_SCOPE_OWNERSHIP_CONFLICT
        rec_project = str(record_scope.project_id or "").strip()
        act_project = str(actor.project_id or "").strip()
        if rec_project and act_project != rec_project:
            return False, ERR_SCOPE_OWNERSHIP_CONFLICT
        rec_agent = str(record_scope.agent_id or "").strip()
        act_agent = str(actor.agent_id or "").strip()
        if rec_agent and act_agent != rec_agent:
            return False, ERR_SCOPE_OWNERSHIP_CONFLICT
        return True, ""
    return False, ERR_SCOPE_OWNERSHIP_CONFLICT


def filter_items_by_scope(
    items: Sequence[dict[str, Any]],
    reader: ReadContext | None,
) -> list[dict[str, Any]]:
    """Filter recalled items according to ``reader`` scope boundaries.

    When ``reader`` is ``None``, keep only ``global`` and legacy unscoped
    (missing/empty scope) items, filtering out ``project``, ``agent``, and
    ``session`` items. When ``reader`` is scoped, require an explicit valid
    scope on each item and reject legacy unscoped items instead of defaulting
    to ``"global"``.
    """
    if reader is None:
        kept: list[dict[str, Any]] = []
        for item in items or ():
            if not isinstance(item, dict):
                kept.append(item)
                continue
            meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
            merged: dict[str, Any] = dict(meta)
            merged.update(item)
            rec_scope = MemoryScope.from_mapping(merged, default_scope="")
            if rec_scope.scope in ("", "global"):
                kept.append(dict(item))
        return kept
    if reader.unrestricted and reader.include_scopes is None:
        return [dict(it) if isinstance(it, dict) else it for it in (items or ())]
    kept = []
    for item in items or ():
        if not isinstance(item, dict):
            kept.append(item)
            continue
        meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
        merged = dict(meta)
        merged.update(item)
        rec_scope = MemoryScope.from_mapping(merged, default_scope="")
        if not rec_scope.scope:
            continue
        try:
            rec_scope.validate()
        except ValueError:
            continue
        if is_visible(rec_scope, reader):
            kept.append(item)
    return kept


@dataclass
class _HeldSession:
    store: Any
    connection: Any
    thread_id: int
    active: bool = True


_HELD_SESSIONS: ContextVar[tuple[_HeldSession, ...]] = ContextVar(
    "held_pg_advisory_sessions", default=()
)
# Session locks are reentrant in PG. Never issue a second try-lock on the
# same physical connection for the same key, even in another local thread.
_LOCAL_LOCK_GUARD = threading.Lock()
_LOCAL_LOCKS: set[tuple[int, str]] = set()


def _held_advisory_connection(pg: Any) -> Any:
    """Borrow, never close, the strict writer's pinned connection in this context."""
    for held in reversed(_HELD_SESSIONS.get()):
        if held.active and held.store is pg and held.thread_id == threading.get_ident():
            return held.connection
    return None


def _advisory_bool(conn: Any, sql: str, key: str) -> bool:
    cur = conn.cursor()
    try:
        cur.execute(sql, (key,))
        row = cur.fetchone()
        if row is None or len(row) != 1 or not isinstance(row[0], bool):
            raise RuntimeError("advisory lock query did not return a PostgreSQL boolean")
        return row[0]
    finally:
        close = getattr(cur, "close", None)
        if callable(close):
            close()


@contextlib.contextmanager
def _strict_pg_advisory_lock(pg: Any, key: str):
    from .pg_store import PgEmbedStore

    with contextlib.ExitStack() as stack:
        owned = False
        conn = _held_advisory_connection(pg)
        if conn is None:
            try:
                if isinstance(pg, PgEmbedStore) and pg.pool is None:
                    # Legacy lease() returns a shared cached session (PG locks
                    # are reentrant). Use a private backend for this writer.
                    if getattr(pg, "_closed", False):
                        raise RuntimeError("PG store is closed")
                    conn = pg.open_side_connection()
                    if conn is not None:
                        stack.callback(conn.close)
                        owned = True
                elif callable(getattr(pg, "lease", None)):
                    lease = stack.enter_context(pg.lease(timeout=5.0))
                    conn = getattr(lease, "connection", lease)
                elif callable(getattr(pg, "_connect", None)):
                    conn = pg._connect()
                elif callable(getattr(pg, "cursor", None)):
                    conn = pg
                if conn is None:
                    raise RuntimeError("no PG session available")
            except Exception as exc:
                raise RuntimeError("could not obtain advisory lock session") from exc

        local_key = (id(conn), key)
        with _LOCAL_LOCK_GUARD:
            busy = local_key in _LOCAL_LOCKS
            if not busy:
                _LOCAL_LOCKS.add(local_key)
        if busy:
            yield False
            return

        def discard():
            # PgPool explicitly discards a physically closed connection at
            # lease return. Rollback alone does NOT release a session lock.
            if not owned:
                conn.close()

        try:
            try:
                acquired = _advisory_bool(conn, "SELECT pg_try_advisory_lock(hashtext(%s))", key)
            except BaseException:
                # The server may have acquired the lock before the client
                # lost the result. Never return that session to a pool alive.
                discard()
                raise
            if not acquired:
                yield False
                return

            held = _HeldSession(pg, conn, threading.get_ident())
            token = _HELD_SESSIONS.set((*_HELD_SESSIONS.get(), held))
            try:
                yield True
            finally:
                held.active = False  # invalidate already copied contexts too
                _HELD_SESSIONS.reset(token)
                try:
                    if not _advisory_bool(conn, "SELECT pg_advisory_unlock(hashtext(%s))", key):
                        raise RuntimeError("PostgreSQL did not confirm advisory unlock")
                except BaseException:
                    discard()
                    raise
        finally:
            with _LOCAL_LOCK_GUARD:
                _LOCAL_LOCKS.remove(local_key)


@contextlib.contextmanager
def pg_advisory_lock(pg: Any, lock_key: str, *, strict: bool = False):
    """Cross-body PostgreSQL advisory lock (``pg_try_advisory_lock(hashtext(%s))``).

    Strict writers require a proven boolean result: False means contention;
    connection, probe and unlock errors propagate. Non-strict compatibility
    mode yields ``acquired: bool``. On mock/non-PG connections where
    ``pg_try_advisory_lock`` is unmodeled, yields ``True`` cleanly so offline unit
    tests remain unaffected while real PG deployments serialize multi-body writers.
    """
    if strict:
        with _strict_pg_advisory_lock(pg, str(lock_key)) as acquired:
            yield acquired
        return
    if pg is None:
        yield True
        return

    conn = None
    lease_cm = None
    acquired = False
    unlocked = False
    try:
        lease_fn = getattr(pg, "lease", None)
        if callable(lease_fn):
            lease_cm = pg.lease(timeout=5.0)
            lease_obj = lease_cm.__enter__()
            conn = getattr(lease_obj, "connection", lease_obj)
        elif callable(getattr(pg, "_connect", None)):
            conn = pg._connect()
        elif hasattr(pg, "cursor"):
            conn = pg
    except Exception as exc:
        logger.debug("pg_advisory_lock connect skipped (fail-open): %s", exc)
        yield True
        return

    if conn is None:
        yield True
        return

    lock_executed = False
    try:
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_try_advisory_lock(hashtext(%s))", (str(lock_key),))
                row = cur.fetchone()
                if row is not None and row[0] is not None:
                    acquired = bool(row[0])
                    lock_executed = True
                else:
                    acquired = True
        except Exception as exc:
            logger.debug("pg_advisory_lock probe skipped: %s", exc)
            acquired = True
        yield acquired
    finally:
        if lock_executed and acquired and not unlocked:
            try:
                with conn.cursor() as cur:
                    cur.execute("SELECT pg_advisory_unlock(hashtext(%s))", (str(lock_key),))
                unlocked = True
            except Exception as exc:
                logger.debug("pg_advisory_unlock failed: %s", exc)
        if lease_cm is not None:
            try:
                lease_cm.__exit__(None, None, None)
            except Exception:
                pass


def read_context_cache_key(reader: ReadContext | None) -> tuple:
    """Stable cache-key component isolating recall caches by ReadContext."""
    if reader is None:
        return ("unscoped",)
    return (
        reader.project_id,
        reader.agent_id,
        reader.session_id,
        reader.host,
        reader.include_scopes,
        bool(reader.unrestricted),
    )


def _is_real_pg_cursor(cur: Any) -> bool:
    """Return True only when ``cur`` wraps a real psycopg/psycopg2 cursor."""
    seen: set[int] = set()
    obj = cur
    while obj is not None and id(obj) not in seen:
        seen.add(id(obj))
        cls = type(obj)
        mod = getattr(cls, "__module__", "") or ""
        if mod.startswith("unittest.mock"):
            return False
        if mod == "psycopg" or mod.startswith("psycopg.") or mod.startswith("psycopg2"):
            return True
        nxt = None
        for attr in ("_cursor", "_cur"):
            candidate = getattr(obj, attr, None)
            if candidate is not None and candidate is not obj:
                nxt = candidate
                break
        if nxt is None:
            return False
        obj = nxt
    return False


_SCOPE_COL_CACHE_TTL_S = 30.0
_SCOPE_COL_CACHE: dict[tuple[str, str], tuple[float, bool]] = {}
_SCOPE_COL_CACHE_LOCK = threading.Lock()


def clear_table_scope_columns_cache() -> None:
    """Clear the process-local ``has_table_scope_columns`` TTL cache."""
    with _SCOPE_COL_CACHE_LOCK:
        _SCOPE_COL_CACHE.clear()


def has_table_scope_columns(cur: Any, table: str) -> bool:
    """Return True only when ``public.<table>`` has scope/project_id/agent_id."""
    if not _is_real_pg_cursor(cur):
        return False
    table_key = str(table)
    dsn_key = str(getattr(getattr(cur, "connection", None), "dsn", "") or "")
    if dsn_key:
        now = time.monotonic()
        with _SCOPE_COL_CACHE_LOCK:
            cached = _SCOPE_COL_CACHE.get((dsn_key, table_key))
            if cached is not None and (now - cached[0]) < _SCOPE_COL_CACHE_TTL_S:
                return cached[1]
    try:
        cur.execute(
            """
            SELECT (
                SELECT count(*) FROM pg_attribute
                 WHERE attrelid = to_regclass('public.' || %s)
                   AND attname IN ('scope', 'project_id', 'agent_id')
                   AND NOT attisdropped
            ) = 3
            """,
            (table_key,),
        )
        row = cur.fetchone()
        present = bool(row and row[0] is True)
        if dsn_key:
            with _SCOPE_COL_CACHE_LOCK:
                _SCOPE_COL_CACHE[(dsn_key, table_key)] = (time.monotonic(), present)
        return present
    except Exception:
        conn = getattr(cur, "connection", None)
        if conn is not None and getattr(conn, "autocommit", None) is not True:
            try:
                conn.rollback()
            except Exception:
                pass
        return False


def session_scope_sql_predicate(
    reader: ReadContext,
    *,
    scope_expr: str,
    session_expr: str,
    project_expr: str,
    agent_expr: str,
    already_trimmed_null: bool = False,
) -> tuple[str, tuple[Any, ...]]:
    """Build a parameterized SQL predicate for ``scope = 'session'`` rows.

    Requires ``session_expr = reader.session_id`` plus owner equality whenever
    ``project_expr`` or ``agent_expr`` is populated on the row. Fails closed
    when ``reader`` omits ``project_id`` or ``agent_id`` while the row carries
    one, while preserving visibility for unattributed legacy session-only rows.
    """
    reader_session = str(getattr(reader, "session_id", "") or "").strip()
    if not reader_session:
        return ("FALSE", ())
    reader_project = str(getattr(reader, "project_id", "") or "").strip()
    reader_agent = str(getattr(reader, "agent_id", "") or "").strip()

    parts = [f"{scope_expr} = 'session'", f"{session_expr} = %s"]
    params: list[Any] = [reader_session]

    for col_expr, reader_val in ((project_expr, reader_project), (agent_expr, reader_agent)):
        if already_trimmed_null:
            if reader_val:
                parts.append(f"({col_expr} IS NULL OR {col_expr} = %s)")
                params.append(reader_val)
            else:
                parts.append(f"{col_expr} IS NULL")
        else:
            if reader_val:
                parts.append(f"({col_expr} IS NULL OR btrim({col_expr}) = '' OR {col_expr} = %s)")
                params.append(reader_val)
            else:
                parts.append(f"({col_expr} IS NULL OR btrim({col_expr}) = '')")

    return ("(" + " AND ".join(parts) + ")", tuple(params))


def qa_scope_sql_filter(reader: ReadContext | None, *, alias: str = "") -> tuple[str, tuple[Any, ...]]:
    """Build a parameterized SQL predicate enforcing QA visibility for ``reader``.

    Unscoped readers (``reader is None``) see only NULL/empty/``global`` rows.
    Restricted scoped readers NEVER see NULL/empty legacy rows.
    """
    p = f"{alias}." if alias else ""
    if reader is None:
        return (
            f"({p}scope IS NULL OR btrim({p}scope) = '' OR lower(btrim({p}scope)) = 'global')",
            (),
        )
    allowed = set(reader.include_scopes) if reader.include_scopes is not None else set(VALID_SCOPES)
    if reader.unrestricted:
        if reader.include_scopes is None:
            return ("TRUE", ())
        if not allowed:
            return ("FALSE", ())
        return (f"lower(btrim(COALESCE({p}scope, ''))) = ANY(%s)", (sorted(allowed),))

    clauses: list[str] = []
    params: list[Any] = []
    if "global" in allowed:
        clauses.append(f"{p}scope = 'global'")
    if "project" in allowed and reader.project_id:
        clauses.append(f"({p}scope = 'project' AND {p}project_id = %s)")
        params.append(reader.project_id)
    if "agent" in allowed and reader.agent_id:
        clauses.append(f"({p}scope = 'agent' AND {p}agent_id = %s)")
        params.append(reader.agent_id)
    if "session" in allowed and str(reader.session_id or "").strip():
        sess_sql, sess_params = session_scope_sql_predicate(
            reader,
            scope_expr=f"{p}scope",
            session_expr=f"{p}session_id",
            project_expr=f"{p}project_id",
            agent_expr=f"{p}agent_id",
            already_trimmed_null=False,
        )
        clauses.append(sess_sql)
        params.extend(sess_params)
    if not clauses:
        return ("FALSE", ())
    return ("(" + " OR ".join(clauses) + ")", tuple(params))


@dataclass(frozen=True)
class QaScopeFilterResolution:
    """Result of fail-closed ``qa_pairs`` scope resolution for a cursor and reader.

    - ``fail_closed`` is ``True`` when ``limits_recall(reader)`` is ``True``
      and ``qa_pairs`` scope columns are unavailable (unmigrated schema or
      transient catalog error). Callers must return empty results without
      executing unfiltered SQL or updating per-scope caches.
    - ``has_scope_columns`` reflects whether scope columns were detected.
    - ``sql`` and ``params`` hold the parameterized predicate when
      ``has_scope_columns`` is ``True``, ``("FALSE", ())`` when ``fail_closed``
      is ``True``, or ``("", ())`` for legacy unscoped/unrestricted readers
      when scope columns are absent.
    """

    sql: str
    params: tuple[Any, ...]
    has_scope_columns: bool
    fail_closed: bool


def resolve_qa_scope_sql_filter(
    cursor: Any,
    reader: ReadContext | None = None,
    *,
    alias: str = "",
    table: str = "qa_pairs",
    has_scope_columns: bool | None = None,
) -> QaScopeFilterResolution:
    """Resolve parameterized ``qa_pairs`` scope filtering with fail-closed semantics.

    Matches peer fail-closed contracts in ``claim_recall.py``, ``pg_store.py``,
    and ``recall_pool.py``: scoped readers (``limits_recall(reader) is True``)
    fail closed when ``has_table_scope_columns(cursor, table)`` is ``False``,
    while unscoped/unrestricted legacy readers preserve existing behavior.
    """
    has_scope = (
        bool(has_scope_columns)
        if has_scope_columns is not None
        else bool(has_table_scope_columns(cursor, table))
    )
    if has_scope:
        scope_sql, scope_params = qa_scope_sql_filter(reader, alias=alias)
        return QaScopeFilterResolution(
            sql=scope_sql,
            params=tuple(scope_params),
            has_scope_columns=True,
            fail_closed=False,
        )
    if limits_recall(reader):
        return QaScopeFilterResolution(
            sql="FALSE",
            params=(),
            has_scope_columns=False,
            fail_closed=True,
        )
    return QaScopeFilterResolution(
        sql="",
        params=(),
        has_scope_columns=False,
        fail_closed=False,
    )


__all__ = [
    "VALID_SCOPES",
    "DEFAULT_SCOPE",
    "ERR_SCOPE_OWNERSHIP_CONFLICT",
    "ERR_SCOPE_VALIDATION_FAILED",
    "ERR_INVALID_SCOPE",
    "SCOPED_TOOL_NAMES",
    "SCOPED_WRITE_TOOL_NAMES",
    "ScopeEnforcementError",
    "ResolvedReadScope",
    "MemoryScope",
    "ReadContext",
    "QaScopeFilterResolution",
    "is_visible",
    "limits_recall",
    "can_mutate",
    "filter_items_by_scope",
    "pg_advisory_lock",
    "read_context_cache_key",
    "has_table_scope_columns",
    "session_scope_sql_predicate",
    "qa_scope_sql_filter",
    "resolve_qa_scope_sql_filter",
    "resolve_scoped_write_scope",
    "enforce_read_scope",
    "enforce_tool_scope",
    "enforce_checkpoint_write_scope",
]
