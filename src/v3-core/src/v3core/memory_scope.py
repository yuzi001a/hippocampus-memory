"""Shared Brain + Local Bodies — scope, ownership, visibility, and PG advisory locks.

Separates shared long-term knowledge (``global`` / ``project``) from local body
execution state (``agent`` / ``session``) while preserving 100% backward
compatibility for legacy unscoped rows and callers.
"""
from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

logger = logging.getLogger("v3core.memory_scope")

VALID_SCOPES: tuple[str, ...] = ("global", "project", "agent", "session")
DEFAULT_SCOPE: str = "global"
ERR_SCOPE_OWNERSHIP_CONFLICT: str = "SCOPE_OWNERSHIP_CONFLICT"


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
        return bool(reader.session_id) and reader.session_id == record_scope.session_id
    return False


def can_mutate(record_scope: MemoryScope, actor: ReadContext | None) -> tuple[bool, str]:
    """Check whether ``actor`` may correct or archive a record with ``record_scope``."""
    if actor is None or actor.unrestricted:
        return True, ""
    s = str(record_scope.scope or DEFAULT_SCOPE).strip().lower()
    if s == "agent" and record_scope.agent_id and actor.agent_id != record_scope.agent_id:
        return False, ERR_SCOPE_OWNERSHIP_CONFLICT
    if s == "project" and record_scope.project_id and actor.project_id and actor.project_id != record_scope.project_id:
        return False, ERR_SCOPE_OWNERSHIP_CONFLICT
    return True, ""


def filter_items_by_scope(
    items: Sequence[dict[str, Any]],
    reader: ReadContext | None,
) -> list[dict[str, Any]]:
    """Filter recalled items according to ``reader`` scope boundaries."""
    if reader is None:
        return [dict(it) if isinstance(it, dict) else it for it in (items or ())]
    kept: list[dict[str, Any]] = []
    for item in items or ():
        if not isinstance(item, dict):
            kept.append(item)
            continue
        meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
        merged: dict[str, Any] = dict(meta)
        merged.update(item)
        rec_scope = MemoryScope.from_mapping(merged, default_scope=DEFAULT_SCOPE)
        if is_visible(rec_scope, reader):
            kept.append(item)
    return kept


@contextlib.contextmanager
def pg_advisory_lock(pg: Any, lock_key: str):
    """Cross-body PostgreSQL advisory lock (``pg_try_advisory_lock(hashtext(%s))``).

    Yields ``acquired: bool``. On mock/non-PG connections where
    ``pg_try_advisory_lock`` is unmodeled, yields ``True`` cleanly so offline unit
    tests remain unaffected while real PG deployments serialize multi-body writers.
    """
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


__all__ = [
    "VALID_SCOPES",
    "DEFAULT_SCOPE",
    "ERR_SCOPE_OWNERSHIP_CONFLICT",
    "MemoryScope",
    "ReadContext",
    "is_visible",
    "can_mutate",
    "filter_items_by_scope",
    "pg_advisory_lock",
]
