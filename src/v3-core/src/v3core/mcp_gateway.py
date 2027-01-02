"""v3core.mcp_gateway — Focused, server-pinned scoped MCP gateway kernel.

Implements the Phase 1 (stdio) universal MCP memory gateway contract:
  * 7 focused, strongly-typed tools (replacing the 13-tool union-parameter
    surface for modern MCP clients):
      - memory_recall
      - memory_remember
      - memory_correct
      - memory_checkpoint
      - memory_handoff
      - memory_timeline
      - memory_status
  * Server-pinned caller identity (``body_id = <harness>@<machine_id>``,
    ``project_id``, ``agent_id``, ``permission_tier``). Caller-supplied identity
    or permission overrides in tool arguments are rejected fail-closed.
  * Three-tier permissions:
      - ``read_only``: read-only access (global + own project/agent/session)
      - ``scoped_write``: writes/mutations restricted to own project/agent/session
      - ``full``: also permits explicit ``scope='global'`` writes/corrections
  * Strict 4.25.1-aligned isolation: legacy unscoped ``default`` rows (missing
    ``provenance.scope``) are NEVER visible or mutable by scoped callers.
  * Anti-echo envelope & self-recapture filter: recalled memory carries an
    explicit read-only provenance envelope; writes/corrections reject echoed
    envelopes, and checkpoints strip embedded envelopes safely.

Zero dependency on the optional ``mcp`` SDK so core CI, PG integration tests,
and non-MCP installs remain completely unaffected.
"""
from __future__ import annotations

import inspect
import json
import logging
import re
import socket
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, List, Mapping, Optional, Sequence

from . import _safe_err
from .anti_echo import (
    ANTI_ECHO_END as _ANTI_ECHO_END,
    ANTI_ECHO_HEADER as _ANTI_ECHO_HEADER,
    ANTI_ECHO_VERSION,
    ERR_ECHO_RECAPTURE_REJECTED,
    contains_anti_echo_envelope,
    sanitize_checkpoint_fields,
    strip_anti_echo_envelopes,
    wrap_anti_echo_envelope,
)
from .memory_scope import ERR_SCOPE_OWNERSHIP_CONFLICT, ReadContext
from .reliability.redaction import sanitize_text

logger = logging.getLogger("v3core.mcp_gateway")

PERMISSION_TIERS: tuple[str, ...] = ("read_only", "scoped_write", "full")
DEFAULT_PERMISSION_TIER: str = "scoped_write"

ERR_PERMISSION_DENIED: str = "PERMISSION_DENIED"
ERR_INVALID_REQUEST: str = "INVALID_REQUEST"
ERR_SCOPE_UNAVAILABLE: str = "SCOPE_UNAVAILABLE"
ERR_INTERNAL: str = "INTERNAL_ERROR"

_SPOOFABLE_IDENTITY_KEYS: frozenset[str] = frozenset({
    "project_id",
    "agent_id",
    "body_id",
    "host",
    "harness",
    "machine_id",
    "permission_tier",
    "tier",
})

_VALID_WRITE_SCOPES: frozenset[str] = frozenset({"global", "project", "agent", "session"})
_VALID_CHECKPOINT_SCOPES: frozenset[str] = frozenset({"project", "agent", "session"})


def _sanitize_token(raw: str, *, fallback: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", str(raw or "").strip().lower()).strip(".-_")
    return cleaned or fallback


@dataclass(frozen=True)
class MCPCallerIdentity:
    """Server-pinned identity and permission tier for an MCP gateway session."""

    harness: str
    machine_id: str
    project_id: str = ""
    agent_id: str = ""
    session_id: str = ""
    permission_tier: str = DEFAULT_PERMISSION_TIER
    profile: str = "default"
    allow_unscoped: bool = False

    @property
    def body_id(self) -> str:
        return f"{self.harness}@{self.machine_id}"

    @property
    def is_unscoped(self) -> bool:
        return bool(
            self.allow_unscoped
            and self.permission_tier == "full"
            and not self.project_id
            and not self.agent_id
        )

    @property
    def effective_agent_id(self) -> str:
        if self.is_unscoped:
            return ""
        return self.agent_id or self.body_id

    @property
    def readable_scopes(self) -> tuple[str, ...]:
        if self.is_unscoped:
            return ("global", "project", "agent", "session")
        scopes = ["global"]
        if self.project_id:
            scopes.append("project")
        if self.effective_agent_id:
            scopes.append("agent")
        scopes.append("session")
        return tuple(scopes)

    @property
    def writable_scopes(self) -> tuple[str, ...]:
        if self.permission_tier == "read_only":
            return ()
        scopes: list[str] = []
        if self.permission_tier == "full":
            scopes.append("global")
        if self.project_id:
            scopes.append("project")
        if self.effective_agent_id:
            scopes.append("agent")
        scopes.append("session")
        return tuple(scopes)

    def resolve_session_id(self, session_id: str = "") -> str:
        """Resolve effective session_id, failing closed on conflict with pinned session_id."""
        req_sid = str(session_id or "").strip()
        pinned_sid = str(self.session_id or "").strip()
        if pinned_sid:
            if req_sid and req_sid != pinned_sid:
                raise ValueError(
                    f"session_id={req_sid!r} conflicts with server-pinned session_id"
                )
            return pinned_sid
        return req_sid

    def to_read_context(self, *, session_id: str = "") -> ReadContext | None:
        eff_sid = self.resolve_session_id(session_id)
        if self.is_unscoped:
            return None
        return ReadContext(
            agent_id=self.effective_agent_id,
            project_id=self.project_id,
            session_id=eff_sid,
            host=self.harness,
        )


def resolve_caller_identity(
    config: Any,
    *,
    profile: str = "default",
    harness: str = "",
    machine_id: str = "",
    project_id: str = "",
    agent_id: str = "",
    session_id: str = "",
    permission_tier: str = DEFAULT_PERMISSION_TIER,
    allow_unscoped: bool = False,
) -> MCPCallerIdentity:
    """Resolve and fail-closed validate server-pinned MCP caller identity."""
    tier = str(permission_tier or DEFAULT_PERMISSION_TIER).strip().lower()
    if tier not in PERMISSION_TIERS:
        raise ValueError(f"invalid permission_tier={permission_tier!r}; expected one of {PERMISSION_TIERS}")

    clean_harness = _sanitize_token(harness, fallback="mcp")
    raw_machine = str(machine_id or "").strip()
    if not raw_machine:
        try:
            raw_machine = socket.gethostname()
        except Exception:
            raw_machine = "local"
    clean_machine = _sanitize_token(raw_machine, fallback="local")

    req_project = str(project_id or "").strip()
    req_agent = str(agent_id or "").strip()
    req_session = str(session_id or "").strip()
    eff_profile = str(profile or "default").strip() or "default"

    configured = ReadContext.from_config(config)
    if configured.project_id and req_project and req_project != configured.project_id:
        raise ValueError(
            f"project_id={req_project!r} conflicts with active profile project_id={configured.project_id!r}"
        )
    if configured.agent_id and req_agent and req_agent != configured.agent_id:
        raise ValueError(
            f"agent_id={req_agent!r} conflicts with active profile agent_id={configured.agent_id!r}"
        )

    eff_project = req_project or configured.project_id
    eff_agent_cfg = req_agent or configured.agent_id

    if allow_unscoped:
        if tier != "full" or eff_project or eff_agent_cfg:
            raise ValueError(
                "allow_unscoped requires permission_tier='full' and an unscoped profile without project_id/agent_id"
            )
        eff_agent = ""
    else:
        eff_agent = eff_agent_cfg or f"{clean_harness}@{clean_machine}"

    return MCPCallerIdentity(
        harness=clean_harness,
        machine_id=clean_machine,
        project_id=eff_project,
        agent_id=eff_agent,
        session_id=req_session,
        permission_tier=tier,
        profile=eff_profile,
        allow_unscoped=bool(allow_unscoped),
    )


# ── Strict 4.25.1-aligned ownership & visibility helpers ────────────────────


def _parse_provenance_dict(provenance: Any) -> dict[str, Any]:
    if isinstance(provenance, Mapping):
        return dict(provenance)
    if isinstance(provenance, str) and provenance.strip():
        try:
            parsed = json.loads(provenance)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except Exception:
            return {}
    return {}


def _extract_raw_scope_fields(provenance: Any) -> tuple[str, str, str, str]:
    """Extract ``(raw_scope, project_id, agent_id, session_id)`` WITHOUT defaulting missing scope."""
    prov = _parse_provenance_dict(provenance)
    raw_scope = str(prov.get("scope") or "").strip().lower()
    proj = str(prov.get("project_id") or prov.get("project") or "").strip()
    ag = str(prov.get("agent_id") or prov.get("agent") or "").strip()
    sess = str(prov.get("session_id") or "").strip()
    return raw_scope, proj, ag, sess


def _is_explicit_memory_visible(
    provenance: Any,
    identity: MCPCallerIdentity,
    *,
    session_id: str = "",
) -> bool:
    """Return True iff explicit memory with ``provenance`` is visible to ``identity``."""
    raw_scope, proj, ag, sess = _extract_raw_scope_fields(provenance)
    if identity.is_unscoped:
        if raw_scope == "global":
            return True
        if not raw_scope:
            prov = _parse_provenance_dict(provenance)
            if "corrected_from" in prov:
                return False
            if proj or ag or sess:
                return False
            return True
        return False
    if not raw_scope:
        return False
    if raw_scope == "global":
        return True
    if raw_scope == "project":
        return bool(identity.project_id) and proj == identity.project_id
    if raw_scope == "agent":
        return bool(identity.effective_agent_id) and ag == identity.effective_agent_id
    if raw_scope == "session":
        try:
            eff_sid = identity.resolve_session_id(session_id)
        except ValueError:
            return False
        if not eff_sid or sess != eff_sid:
            return False
        if proj and proj != identity.project_id:
            return False
        if ag and ag != identity.effective_agent_id:
            return False
        return True
    return False


def _collect_timeline_memory_candidates(res: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Collect all explicit-memory records embedded in a ``read_version`` payload.

    Inspects top-level records (``memory``, ``requested``, ``current``, legacy
    ``requested_memory``), ``history["versions"]`` (or list-valued ``history``),
    ``timeline["versions"]`` entries carrying ``provenance``, top-level
    ``versions``, and each non-null ``segment["memory"]`` wrapper. Segments with
    ``memory=None`` (e.g. gaps before creation or after withdrawal) are skipped.
    """
    candidates: list[Mapping[str, Any]] = []
    for key in ("memory", "requested", "current", "requested_memory"):
        val = res.get(key)
        if isinstance(val, Mapping):
            candidates.append(val)

    hist = res.get("history")
    if isinstance(hist, Mapping):
        h_vers = hist.get("versions")
        if isinstance(h_vers, Sequence) and not isinstance(h_vers, (str, bytes)):
            for item in h_vers:
                if isinstance(item, Mapping):
                    candidates.append(item)
    elif isinstance(hist, Sequence) and not isinstance(hist, (str, bytes)):
        for item in hist:
            if isinstance(item, Mapping):
                candidates.append(item)

    tl = res.get("timeline")
    if isinstance(tl, Mapping):
        tl_vers = tl.get("versions")
        if isinstance(tl_vers, Sequence) and not isinstance(tl_vers, (str, bytes)):
            for item in tl_vers:
                if isinstance(item, Mapping) and "provenance" in item:
                    candidates.append(item)
    elif isinstance(tl, Sequence) and not isinstance(tl, (str, bytes)):
        for item in tl:
            if isinstance(item, Mapping) and "provenance" in item:
                candidates.append(item)

    top_vers = res.get("versions")
    if isinstance(top_vers, Sequence) and not isinstance(top_vers, (str, bytes)):
        for item in top_vers:
            if isinstance(item, Mapping):
                candidates.append(item)

    segs = res.get("segments")
    if isinstance(segs, Sequence) and not isinstance(segs, (str, bytes)):
        for seg in segs:
            if not isinstance(seg, Mapping):
                continue
            if "memory" in seg:
                seg_mem = seg.get("memory")
                if seg_mem is None:
                    continue
                if isinstance(seg_mem, Mapping):
                    candidates.append(seg_mem)
                else:
                    # Non-null non-mapping payload cannot be verified — fail closed.
                    candidates.append({})
            else:
                candidates.append(seg)

    return candidates


def _can_mutate_explicit_memory(
    provenance: Any,
    identity: MCPCallerIdentity,
) -> tuple[bool, str, str]:
    """Check whether ``identity`` may replace/withdraw an explicit memory."""
    if identity.permission_tier == "read_only":
        return False, ERR_PERMISSION_DENIED, "permission_tier='read_only' forbids memory mutations"

    raw_scope, proj, ag, sess = _extract_raw_scope_fields(provenance)
    if not raw_scope:
        if identity.is_unscoped:
            return True, "", ""
        return (
            False,
            ERR_SCOPE_OWNERSHIP_CONFLICT,
            "legacy unscoped memory belongs to default profile and cannot be mutated by scoped callers",
        )

    if raw_scope == "global":
        if identity.permission_tier == "full":
            return True, "", ""
        return (
            False,
            ERR_PERMISSION_DENIED,
            "permission_tier='scoped_write' cannot mutate scope='global' memory",
        )

    if raw_scope == "project":
        if identity.is_unscoped or (bool(identity.project_id) and proj == identity.project_id):
            return True, "", ""
        return False, ERR_SCOPE_OWNERSHIP_CONFLICT, "memory belongs to another project"

    if raw_scope == "agent":
        if identity.is_unscoped or (bool(identity.effective_agent_id) and ag == identity.effective_agent_id):
            return True, "", ""
        return False, ERR_SCOPE_OWNERSHIP_CONFLICT, "memory belongs to another agent/body"

    if raw_scope == "session":
        if identity.is_unscoped:
            return True, "", ""
        if proj and proj != identity.project_id:
            return False, ERR_SCOPE_OWNERSHIP_CONFLICT, "session memory belongs to another project"
        if ag and ag != identity.effective_agent_id:
            return False, ERR_SCOPE_OWNERSHIP_CONFLICT, "session memory belongs to another agent/body"
        pinned_sid = str(identity.session_id or "").strip()
        if pinned_sid:
            if not sess or sess != pinned_sid:
                return False, ERR_SCOPE_OWNERSHIP_CONFLICT, "session memory belongs to another session"
            return True, "", ""
        if proj or ag:
            return True, "", ""
        return False, ERR_SCOPE_OWNERSHIP_CONFLICT, "session memory is outside caller ownership"

    return False, ERR_SCOPE_OWNERSHIP_CONFLICT, f"unsupported memory scope={raw_scope!r}"


def _is_checkpoint_visible(cp: Mapping[str, Any], identity: MCPCallerIdentity) -> bool:
    """Return True iff checkpoint ``cp`` is visible to ``identity``."""
    if identity.is_unscoped:
        return True
    cp_scope = str(cp.get("scope") or "").strip().lower()
    cp_proj = str(cp.get("project_id") or "").strip()
    cp_ag = str(cp.get("agent_id") or "").strip()
    if not cp_proj and not cp_ag:
        return False
    if cp_proj and cp_proj != identity.project_id:
        return False
    if cp_scope == "project":
        return bool(identity.project_id) and cp_proj == identity.project_id
    if cp_scope == "agent":
        return bool(identity.effective_agent_id) and cp_ag == identity.effective_agent_id
    if identity.project_id and cp_proj != identity.project_id:
        return False
    if cp_ag and cp_ag != identity.effective_agent_id:
        return False
    pinned_sid = str(identity.session_id or "").strip()
    if pinned_sid:
        cp_sid = str(cp.get("session_id") or "").strip()
        if not cp_sid or cp_sid != pinned_sid:
            return False
    return True


def _json_err(error_code: str, error: str, **extra: Any) -> str:
    payload: dict[str, Any] = {
        "success": False,
        "error_code": error_code,
        "code": error_code,
        "error": sanitize_text(error, max_len=None),
    }
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _json_ok(payload: dict[str, Any]) -> str:
    out = {"success": True, **payload}
    return json.dumps(out, ensure_ascii=False)


# ── Focused 7-tool schema definitions ────────────────────────────────────────


MCP_TOOL_NAMES: tuple[str, ...] = (
    "memory_recall",
    "memory_remember",
    "memory_correct",
    "memory_checkpoint",
    "memory_handoff",
    "memory_timeline",
    "memory_status",
)

MCP_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "memory_recall": {
        "name": "memory_recall",
        "description": (
            "Read-only scoped recall from Hippocampus (global + caller's project/agent/session). "
            "Returns recalled memory wrapped in a read-only anti-echo provenance envelope. "
            "Do NOT re-store recalled content into host-native or Hippocampus memory."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query text (required non-empty)."},
                "limit": {"type": "integer", "description": "Maximum recall hits (1-20, default 5)."},
                "format": {
                    "type": "string",
                    "enum": ["envelope", "json", "context"],
                    "description": "Output format: envelope/json (structured JSON + envelope_text) or context (plain wrapped text).",
                },
                "session_id": {"type": "string", "description": "Optional session identifier for session-scoped recall and checkpoint lookup."},
                "include_checkpoint": {"type": "boolean", "description": "Whether to attach the latest visible checkpoint (default true)."},
                "max_chars": {"type": "integer", "description": "Maximum character budget for formatted recall block (500-20000, default 8000)."},
                "include_diagnostics": {"type": "boolean", "description": "Whether to include recall diagnostics (empty_reason, abstention, temporal_mode) in envelope/json output (default false)."},
            },
            "required": ["query"],
        },
    },
    "memory_remember": {
        "name": "memory_remember",
        "description": (
            "Opt-in durable write into explicit_memories within server-pinned scope boundaries. "
            "Allowed only for explicit user-requested durable facts, preferences, decisions, or rules. "
            "Rejects echoed recall envelopes and enforces permission_tier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "description": "Memory category (e.g. decisions, preferences, facts, rules)."},
                "title": {"type": "string", "description": "Short descriptive title."},
                "content": {"type": "string", "description": "Durable memory body (must not contain recalled-memory envelopes)."},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional list of non-empty tags."},
                "scope": {
                    "type": "string",
                    "enum": ["global", "project", "agent", "session"],
                    "description": "Optional visibility scope (defaults to project if pinned, else agent; 'global' requires permission_tier='full').",
                },
                "session_id": {"type": "string", "description": "Session identifier (required when scope='session' and no session is pinned)."},
                "source_id": {"type": "string", "description": "Optional caller-supplied idempotency/source identifier."},
                "why": {"type": "string", "description": "Optional reason/context for storing this explicit memory."},
            },
            "required": ["category", "title", "content"],
        },
    },
    "memory_correct": {
        "name": "memory_correct",
        "description": (
            "Explicitly replace or withdraw an existing explicit_memories entry by memory_id. "
            "Preserves version history and enforces server-pinned ownership and permission_tier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "Target explicit memory_id to replace or withdraw."},
                "mode": {
                    "type": "string",
                    "enum": ["replace", "withdraw"],
                    "description": "Correction mode: replace (default) or withdraw.",
                },
                "replacement_content": {"type": "string", "description": "New content (required for replace, forbidden for withdraw)."},
                "replacement_title": {"type": "string", "description": "Optional new title (replace only)."},
                "replacement_tags": {"type": "array", "items": {"type": "string"}, "description": "Optional new tags (replace only)."},
                "correction_reason": {"type": "string", "description": "Optional audit reason for the correction."},
                "effective_at": {"type": "string", "description": "Optional timezone-aware ISO-8601 effective timestamp."},
            },
            "required": ["memory_id"],
        },
    },
    "memory_checkpoint": {
        "name": "memory_checkpoint",
        "description": (
            "Save, get, or list scoped SessionCheckpoints for cross-session and cross-host task continuity. "
            "Automatically strips embedded anti-echo recall envelopes on save."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["get", "save", "list"],
                    "description": "Checkpoint operation: get (default), save, or list.",
                },
                "session_id": {"type": "string", "description": "Target session_id (required for save when no session is pinned)."},
                "parent_session_id": {"type": "string", "description": "Optional parent_session_id for continuity handoff."},
                "limit": {"type": "integer", "description": "Maximum checkpoints to return for action='list' (1-20, default 5)."},
                "scope": {
                    "type": "string",
                    "enum": ["project", "agent", "session"],
                    "description": "Checkpoint visibility scope on save (defaults to project if pinned, else session).",
                },
                "goal": {"type": "string", "description": "Task goal (save)."},
                "summary": {"type": "string", "description": "Current progress summary (save)."},
                "decisions": {"type": "array", "items": {"type": "string"}, "description": "Key decisions made (save)."},
                "completed_steps": {"type": "array", "items": {"type": "string"}, "description": "Verified completed steps (save)."},
                "open_questions": {"type": "array", "items": {"type": "string"}, "description": "Open questions or blockers (save)."},
                "next_steps": {"type": "array", "items": {"type": "string"}, "description": "Planned next steps (save)."},
                "active_entities": {"type": "array", "items": {"type": "string"}, "description": "Relevant files/symbols/entities (save)."},
                "evidence_refs": {"type": "array", "items": {"type": "string"}, "description": "Supporting evidence refs (save)."},
                "trigger": {"type": "string", "description": "Checkpoint trigger label (default 'mcp')."},
            },
            "required": [],
        },
    },
    "memory_handoff": {
        "name": "memory_handoff",
        "description": (
            "Assemble a read-only scoped TaskHandoff packet (goal, verified progress, rejected approaches, "
            "open items, preconditions) wrapped with an anti-echo provenance envelope."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task_id": {"type": "string", "description": "Optional task_id to assemble handoff for."},
                "session_id": {"type": "string", "description": "Optional session_id."},
                "parent_session_id": {"type": "string", "description": "Optional parent_session_id."},
                "max_chars": {"type": "integer", "description": "Maximum characters for formatted handoff block (400-10000, default 2400)."},
            },
            "required": [],
        },
    },
    "memory_timeline": {
        "name": "memory_timeline",
        "description": (
            "Read-only point-in-time / interval / version-history inspection for an explicit memory "
            "(or Topic V2 claims timeline when running in unscoped full mode). Enforces caller scope."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "enum": ["memory", "topic"],
                    "description": "Timeline target: memory (default) or topic (unscoped full mode only).",
                },
                "memory_id": {"type": "string", "description": "Explicit memory_id (required when target='memory')."},
                "topic_id": {"type": "string", "description": "Topic V2 topic_id (required when target='topic')."},
                "mode": {
                    "type": "string",
                    "enum": ["current", "history"],
                    "description": "Memory read mode: current (default) or history.",
                },
                "include_history": {"type": "boolean", "description": "Attach version history when mode='current'."},
                "as_of": {"type": "string", "description": "Timezone-aware ISO-8601 point-in-time timestamp."},
                "from_ts": {"type": "string", "description": "Timezone-aware ISO-8601 interval start (paired with to_ts)."},
                "to_ts": {"type": "string", "description": "Timezone-aware ISO-8601 interval end (paired with from_ts)."},
                "basis": {
                    "type": "string",
                    "enum": ["recorded", "effective"],
                    "description": "Timeline basis: recorded or effective.",
                },
                "known_at": {"type": "string", "description": "Topic timeline cutoff timestamp (with as_of + basis='effective')."},
            },
            "required": [],
        },
    },
    "memory_status": {
        "name": "memory_status",
        "description": (
            "Inspect server-pinned MCP caller identity, permission tier, readable/writable scopes, "
            "anti-echo contract, bridge capabilities, and optional runtime health summary."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "include_health": {"type": "boolean", "description": "Include sanitized v3_health summary (default false)."},
            },
            "required": [],
        },
    },
}


class MCPGateway:
    """Transport-agnostic execution kernel for the 7 focused MCP memory tools."""

    def __init__(self, core: Any, identity: MCPCallerIdentity) -> None:
        self.core = core
        self.identity = identity

    def _pool_pg_cfg(self) -> tuple[Any, Any, Any]:
        pool = getattr(self.core, "_pg_pool", None) or getattr(self.core, "pg_pool", None)
        pg = getattr(self.core, "_pg", None) or getattr(self.core, "pg", None)
        cfg = getattr(self.core, "config", None) or getattr(self.core, "_config", None)
        return pool, pg, cfg

    def call_tool(self, name: str, args: Mapping[str, Any] | None = None) -> str:
        """Validate tool name + anti-spoofing invariants, then dispatch."""
        if name not in MCP_TOOL_SCHEMAS:
            return _json_err(ERR_INVALID_REQUEST, f"unknown MCP tool: {name!r}")
        if args is not None and not isinstance(args, Mapping):
            return _json_err(ERR_INVALID_REQUEST, "arguments must be an object")
        raw_args = dict(args or {})
        spoofed = sorted(k for k in raw_args if k in _SPOOFABLE_IDENTITY_KEYS)
        if spoofed:
            return _json_err(
                ERR_SCOPE_OWNERSHIP_CONFLICT,
                f"identity fields are server-pinned and cannot be supplied by caller: {spoofed}",
            )
        fn = getattr(self, name)
        try:
            return fn(**raw_args)
        except TypeError as exc:
            return _json_err(ERR_INVALID_REQUEST, f"invalid arguments for {name}: {_safe_err(exc)}")

    # ── Tool 1: memory_recall ────────────────────────────────────────────────

    def memory_recall(
        self,
        query: str,
        limit: int = 5,
        format: str = "envelope",
        session_id: str = "",
        include_checkpoint: bool = True,
        max_chars: int = 8000,
        include_diagnostics: bool = False,
    ) -> str:
        q = str(query or "").strip()
        if not q:
            return _json_err(ERR_INVALID_REQUEST, "query must be a non-empty string")
        fmt = str(format or "envelope").strip().lower()
        if fmt not in ("envelope", "json", "context"):
            return _json_err(ERR_INVALID_REQUEST, f"invalid format={format!r}; expected envelope/json/context")
        try:
            lim = max(1, min(20, int(limit if limit is not None else 5)))
        except (TypeError, ValueError):
            return _json_err(ERR_INVALID_REQUEST, "limit must be an integer")
        try:
            budget = max(500, min(20000, int(max_chars if max_chars is not None else 8000)))
        except (TypeError, ValueError):
            return _json_err(ERR_INVALID_REQUEST, "max_chars must be an integer")

        try:
            eff_sid = self.identity.resolve_session_id(session_id)
        except ValueError as exc:
            return _json_err(ERR_SCOPE_OWNERSHIP_CONFLICT, str(exc))
        read_ctx = self.identity.to_read_context(session_id=eff_sid)
        _, _, cfg = self._pool_pg_cfg()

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
        try:
            from .delivery_baseline import create_delivery_trace

            _raw_trace, _trace_sink = create_delivery_trace(max_chars=budget, limit=lim)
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
                _host_val = str(getattr(self.identity, "harness", "") or "mcp")
                _rec = build_receipt_from_trace(
                    _raw_trace,
                    session_id=eff_sid,
                    entry_point="mcp_memory_recall",
                    host=_host_val,
                    scope_mode="unscoped" if self.identity.is_unscoped else "scoped",
                    char_budget=budget,
                    delivered_chars=delivered_chars,
                    derived_context_status=_derived_status,
                    timed_out=timed_out,
                    timeout_context=timeout_context,
                    elapsed_ms=(time.monotonic() - _t0) * 1000.0,
                )
                get_delivery_baseline_tracker().record(_rec)
            except Exception:
                pass

        recall_meta: dict[str, Any] = {}
        try:
            import inspect as _inspect

            prefetch_kwargs: dict[str, Any] = {}
            if read_ctx is not None:
                prefetch_kwargs["read_context"] = read_ctx
            if _trace_sink is not None and _accepts_kwarg(self.core.prefetch, "trace"):
                prefetch_kwargs["trace"] = _trace_sink
            if _accepts_kwarg(self.core.prefetch, "recall_meta"):
                prefetch_kwargs["recall_meta"] = recall_meta
            raw_hits = self.core.prefetch(q, lim, **prefetch_kwargs)
            hits = list(raw_hits) if isinstance(raw_hits, Sequence) and not isinstance(raw_hits, (str, bytes)) else []
            if not recall_meta:
                _last_meta = getattr(self.core, "_last_recall_meta", None)
                if isinstance(_last_meta, dict):
                    recall_meta.update(_last_meta)
        except Exception as exc:
            from ._deadline import PrefetchDeadlineExceeded

            if isinstance(exc, PrefetchDeadlineExceeded):
                _record_delivery(
                    delivered_chars=0,
                    timed_out=True,
                    timeout_context=str(getattr(exc, "context", "") or ""),
                )
            return _json_err(ERR_INTERNAL, f"memory_recall failed: {_safe_err(exc)}")

        cp_dict: dict[str, Any] | None = None
        cp_block = ""
        if include_checkpoint and (eff_sid or self.identity.project_id):
            try:
                cp_dict = self._get_scoped_checkpoint(session_id=eff_sid)
            except Exception as exc:
                logger.warning("memory_recall checkpoint lookup failed: %s", _safe_err(exc))
                cp_dict = None
            if cp_dict is not None:
                try:
                    from .session_checkpoint import SessionCheckpoint

                    cp_block = SessionCheckpoint.from_dict(cp_dict).format_context_block(
                        max_chars=min(1800, budget)
                    )
                except Exception:
                    cp_block = ""

        remaining_budget = max(200, budget - (len(cp_block) + 2 if cp_block else 0))
        try:
            from .prefetch import format_scoped_recall

            fmt_kwargs: dict[str, Any] = {"max_chars": remaining_budget, "config": cfg}
            if _trace_sink is not None and _accepts_kwarg(format_scoped_recall, "trace"):
                fmt_kwargs["trace"] = _trace_sink
            recalled_block = format_scoped_recall(hits, **fmt_kwargs)
        except Exception:
            recalled_block = "\n".join(
                f"- [{h.get('title', '')}] {h.get('content') or h.get('content_preview') or ''}"
                for h in hits
                if isinstance(h, Mapping) and (h.get("content") or h.get("content_preview"))
            )[:remaining_budget]

        sections = [s for s in (cp_block, recalled_block) if s and s.strip()]
        combined = "\n\n".join(sections)
        envelope_text = wrap_anti_echo_envelope(combined, identity=self.identity) if combined else ""

        _record_delivery(delivered_chars=len(envelope_text))

        if fmt == "context":
            return envelope_text

        payload: dict[str, Any] = {
            "read_only": True,
            "do_not_re_store": True,
            "anti_echo_version": ANTI_ECHO_VERSION,
            "scope_mode": "unscoped" if self.identity.is_unscoped else "scoped",
            "body_id": self.identity.body_id,
            "project_id": self.identity.project_id,
            "hit_count": len(hits),
            "items": hits,
            "checkpoint": cp_dict,
            "envelope_text": envelope_text,
        }
        if include_diagnostics is True:
            abstention_meta = (
                dict(recall_meta["abstention"])
                if isinstance(recall_meta.get("abstention"), dict)
                else {
                    "enabled": False,
                    "dropped_count": 0,
                    "surviving_count": len(hits),
                    "abstained": False,
                    "rerank_ran": False,
                }
            )
            abstained = bool(abstention_meta.get("abstained"))
            temporal_mode = str(recall_meta.get("temporal_mode") or "normal")
            if hits:
                empty_reason = ""
            elif abstained:
                empty_reason = "confidence_abstained"
            else:
                empty_reason = "no_matching_evidence"
            payload["diagnostics"] = {
                "empty_reason": empty_reason,
                "abstention": abstention_meta,
                "temporal_mode": temporal_mode,
            }
        return _json_ok(payload)

    # ── Tool 2: memory_remember ──────────────────────────────────────────────

    def memory_remember(
        self,
        category: str,
        title: str,
        content: str,
        tags: Optional[List[str]] = None,
        scope: str = "",
        session_id: str = "",
        source_id: str = "",
        why: str = "",
    ) -> str:
        if self.identity.permission_tier == "read_only":
            return _json_err(
                ERR_PERMISSION_DENIED,
                "permission_tier='read_only' forbids memory_remember",
                durable=False,
            )

        cat = str(category or "").strip()
        ttl = str(title or "").strip()
        body = str(content or "").strip()
        if not cat or not ttl or not body:
            return _json_err(ERR_INVALID_REQUEST, "category, title, and content must be non-empty", durable=False)

        if tags is not None:
            if not isinstance(tags, list) or any(not isinstance(t, str) or not t.strip() for t in tags):
                return _json_err(ERR_INVALID_REQUEST, "tags must be a list of non-empty strings", durable=False)

        why_str = str(why or "").strip()
        if (
            contains_anti_echo_envelope(cat)
            or contains_anti_echo_envelope(ttl)
            or contains_anti_echo_envelope(body)
            or contains_anti_echo_envelope(why_str)
            or any(contains_anti_echo_envelope(t) for t in (tags or []))
        ):
            return _json_err(
                ERR_ECHO_RECAPTURE_REJECTED,
                "refusing to store text containing a Hippocampus recalled-memory anti-echo envelope",
                durable=False,
            )

        req_scope = str(scope or "").strip().lower()
        if req_scope and req_scope not in _VALID_WRITE_SCOPES:
            return _json_err(
                ERR_INVALID_REQUEST,
                f"invalid scope={scope!r}; expected one of {sorted(_VALID_WRITE_SCOPES)}",
                durable=False,
            )
        if req_scope == "global" and self.identity.permission_tier != "full":
            return _json_err(
                ERR_PERMISSION_DENIED,
                "scope='global' requires permission_tier='full'",
                durable=False,
            )

        if not req_scope:
            if self.identity.project_id:
                eff_scope = "project"
            elif self.identity.effective_agent_id:
                eff_scope = "agent"
            else:
                eff_scope = "global"
        else:
            eff_scope = req_scope

        if eff_scope == "project" and not self.identity.project_id:
            return _json_err(ERR_SCOPE_OWNERSHIP_CONFLICT, "scope='project' requires a pinned project_id", durable=False)
        if eff_scope == "agent" and not self.identity.effective_agent_id:
            return _json_err(ERR_SCOPE_OWNERSHIP_CONFLICT, "scope='agent' requires a pinned agent_id", durable=False)

        try:
            eff_sid = self.identity.resolve_session_id(session_id)
        except ValueError as exc:
            return _json_err(ERR_SCOPE_OWNERSHIP_CONFLICT, str(exc), durable=False)
        if eff_scope == "session" and not eff_sid:
            return _json_err(ERR_INVALID_REQUEST, "scope='session' requires a non-empty session_id", durable=False)

        prov: dict[str, Any] = {
            "scope": eff_scope,
            "host": self.identity.harness,
            "body_id": self.identity.body_id,
            "mcp_harness": self.identity.harness,
            "mcp_machine": self.identity.machine_id,
            "mcp_permission_tier": self.identity.permission_tier,
        }
        if self.identity.project_id:
            prov["project_id"] = self.identity.project_id
        if self.identity.effective_agent_id:
            prov["agent_id"] = self.identity.effective_agent_id
        if eff_sid:
            prov["session_id"] = eff_sid
        why_str = str(why or "").strip()
        if why_str:
            prov["why"] = why_str

        store_kwargs: dict[str, Any] = {
            "tags": list(tags) if tags is not None else [],
            "provenance": prov,
        }
        sid_arg = str(source_id or "").strip()
        if sid_arg:
            store_kwargs["source_id"] = sid_arg

        try:
            res = self.core.store_card(cat, ttl, str(content), **store_kwargs)
        except Exception as exc:
            return _json_err(ERR_INTERNAL, f"memory_remember failed: {_safe_err(exc)}", durable=False)

        success = bool(getattr(res, "success", False))
        durable = bool(getattr(res, "durable", success))
        card = getattr(res, "card", None)
        res_source_id = str(getattr(res, "source_id", "") or "")
        memory_id = res_source_id or (str(card.get("memory_id") or "") if isinstance(card, Mapping) else "")
        payload: dict[str, Any] = {
            "durable": durable,
            "durable_store": str(getattr(res, "durable_store", "") or ""),
            "status": str(getattr(res, "status", "") or ""),
            "memory_id": memory_id,
            "source_id": res_source_id,
            "scope": eff_scope,
            "project_id": self.identity.project_id,
            "agent_id": self.identity.effective_agent_id,
            "body_id": self.identity.body_id,
            "warnings": [
                sanitize_text(w, max_len=None) if isinstance(w, str) else w
                for w in (getattr(res, "warnings", []) or [])
            ],
        }
        if not success:
            payload["error"] = sanitize_text(
                str(getattr(res, "error", "") or "store_card failed"),
                max_len=None,
            )
            return json.dumps({"success": False, **payload}, ensure_ascii=False)
        return _json_ok(payload)

    # ── Tool 3: memory_correct ───────────────────────────────────────────────

    def memory_correct(
        self,
        memory_id: str,
        mode: str = "replace",
        replacement_content: Optional[str] = None,
        replacement_title: Optional[str] = None,
        replacement_tags: Optional[List[str]] = None,
        correction_reason: str = "",
        effective_at: Optional[str] = None,
    ) -> str:
        if self.identity.permission_tier == "read_only":
            return _json_err(
                ERR_PERMISSION_DENIED,
                "permission_tier='read_only' forbids memory_correct",
                durable=False,
            )

        mid = str(memory_id or "").strip()
        if not mid:
            return _json_err(ERR_INVALID_REQUEST, "memory_id must be a non-empty string", durable=False)

        corr_mode = str(mode or "replace").strip().lower()
        if corr_mode not in ("replace", "withdraw"):
            return _json_err(ERR_INVALID_REQUEST, f"invalid mode={mode!r}; expected replace/withdraw", durable=False)

        if corr_mode == "withdraw":
            if any(x is not None for x in (replacement_content, replacement_title, replacement_tags)):
                return _json_err(
                    ERR_INVALID_REQUEST,
                    "mode='withdraw' forbids replacement_content/replacement_title/replacement_tags",
                    durable=False,
                )
        else:
            if not isinstance(replacement_content, str) or not replacement_content.strip():
                return _json_err(
                    ERR_INVALID_REQUEST,
                    "replacement_content must be a non-empty string for mode='replace'",
                    durable=False,
                )
            if replacement_title is not None and (not isinstance(replacement_title, str) or not replacement_title.strip()):
                return _json_err(ERR_INVALID_REQUEST, "replacement_title cannot be empty when supplied", durable=False)
            if replacement_tags is not None and (
                not isinstance(replacement_tags, list)
                or any(not isinstance(t, str) or not t.strip() for t in replacement_tags)
            ):
                return _json_err(ERR_INVALID_REQUEST, "replacement_tags must be a list of non-empty strings", durable=False)

        if effective_at is not None:
            eff_at_str = str(effective_at).strip()
            try:
                parsed_dt = datetime.fromisoformat(eff_at_str)
            except ValueError:
                return _json_err(ERR_INVALID_REQUEST, "effective_at must be a timezone-aware ISO-8601 timestamp", durable=False)
            if parsed_dt.tzinfo is None or parsed_dt.utcoffset() is None:
                return _json_err(ERR_INVALID_REQUEST, "effective_at must carry a timezone offset", durable=False)
            effective_at = eff_at_str

        if (
            (replacement_content and contains_anti_echo_envelope(replacement_content))
            or (replacement_title and contains_anti_echo_envelope(replacement_title))
            or (correction_reason and contains_anti_echo_envelope(correction_reason))
            or any(contains_anti_echo_envelope(t) for t in (replacement_tags or []))
        ):
            return _json_err(
                ERR_ECHO_RECAPTURE_REJECTED,
                "refusing to write correction containing a Hippocampus recalled-memory anti-echo envelope",
                durable=False,
            )

        pool, pg, cfg = self._pool_pg_cfg()
        if pool is None and pg is None:
            return _json_err(ERR_SCOPE_UNAVAILABLE, "PG pool/connection unavailable for memory_correct", durable=False)

        try:
            from .active_memory_store import ActiveMemoryReader, ActiveMemoryWriter

            reader = ActiveMemoryReader(pool=pool, pg=pg)
            existing = reader.get_by_memory_id(mid)
            if isinstance(existing, Mapping):
                allowed, err_code, err_msg = _can_mutate_explicit_memory(existing.get("provenance"), self.identity)
                if not allowed:
                    return _json_err(err_code, err_msg, memory_id=mid, durable=False)

            writer = ActiveMemoryWriter(pool=pool, pg=pg, config=cfg)
            call_kwargs: dict[str, Any] = {
                "authority": "user_explicit",
                "correction_reason": str(correction_reason or "").strip() or None,
                "effective_at": effective_at,
                "actor_agent_id": None if self.identity.is_unscoped else self.identity.effective_agent_id,
                "actor_project_id": None if self.identity.is_unscoped else self.identity.project_id,
            }
            if corr_mode == "withdraw":
                call_kwargs["mode"] = "withdraw"
            else:
                call_kwargs["mode"] = "replace"
                call_kwargs["replacement_content"] = replacement_content
                if replacement_title is not None:
                    call_kwargs["replacement_title"] = replacement_title
                if replacement_tags is not None:
                    call_kwargs["replacement_tags"] = list(replacement_tags)

            raw_res = writer.correct(mid, **call_kwargs)
            res = dict(raw_res) if isinstance(raw_res, Mapping) else {"success": False, "error": str(raw_res)}
        except Exception as exc:
            return _json_err(ERR_INTERNAL, f"memory_correct failed: {_safe_err(exc)}", memory_id=mid, durable=False)

        if not res.get("success"):
            code = str(res.get("error_code") or res.get("code") or ERR_INTERNAL)
            res.setdefault("error_code", code)
            res.setdefault("code", code)
            res.setdefault("durable", False)
            if isinstance(res.get("error"), str):
                res["error"] = sanitize_text(res["error"], max_len=None)
            if isinstance(res.get("warnings"), list):
                res["warnings"] = [
                    sanitize_text(w, max_len=None) if isinstance(w, str) else w
                    for w in res["warnings"]
                ]
            return json.dumps(res, ensure_ascii=False)

        if self.core is not None:
            notify = getattr(self.core, "_notify_topic_recall_invalidation", None)
            if callable(notify):
                try:
                    notify()
                except Exception:
                    pass
            if not res.get("deduplicated") or res.get("derived_propagation") == "applied":
                req_rebuild = getattr(self.core, "_request_derived_rebuild_async", None)
                if callable(req_rebuild):
                    try:
                        req_rebuild(
                            reason=f"memory_correct:{corr_mode}",
                            coalesce=True,
                            wake_pending=True,
                        )
                    except Exception:
                        pass

        return json.dumps({"success": True, "body_id": self.identity.body_id, **res}, ensure_ascii=False)

    # ── Tool 4: memory_checkpoint ────────────────────────────────────────────

    def _get_scoped_checkpoint(
        self,
        *,
        session_id: str = "",
        parent_session_id: str = "",
    ) -> dict[str, Any] | None:
        eff_sid = self.identity.resolve_session_id(session_id)
        eff_parent = str(parent_session_id or "").strip()
        if self.identity.is_unscoped:
            if not eff_sid:
                return None
            getter = getattr(self.core, "get_latest_session_checkpoint", None)
            if callable(getter):
                cp = getter(eff_sid, parent_session_id=eff_parent, include_parent=True)
                return dict(cp) if isinstance(cp, Mapping) else None
            return None

        pool, pg, cfg = self._pool_pg_cfg()
        pg_target = pool if pool is not None else pg
        state_dir = None
        try:
            from .config import _resolve_data_dir

            if cfg is not None:
                state_dir = _resolve_data_dir(cfg)
        except Exception:
            state_dir = None

        from .session_checkpoint import list_checkpoints

        query_proj = self.identity.project_id
        query_ag = "" if query_proj else self.identity.effective_agent_id

        for cand_sid in (eff_sid, eff_parent):
            if not cand_sid:
                continue
            rows = list_checkpoints(
                cand_sid,
                pg=pg_target,
                state_dir=state_dir,
                limit=20,
                project_id=query_proj,
                agent_id=query_ag,
            )
            for cp_obj in rows:
                d = cp_obj.to_dict()
                if _is_checkpoint_visible(d, self.identity):
                    return d

        if self.identity.project_id:
            rows = list_checkpoints(
                "*",
                pg=pg_target,
                state_dir=state_dir,
                limit=20,
                project_id=self.identity.project_id,
                scope="project",
            )
            for cp_obj in rows:
                d = cp_obj.to_dict()
                if _is_checkpoint_visible(d, self.identity):
                    return d
        return None

    def memory_checkpoint(
        self,
        action: str = "get",
        session_id: str = "",
        parent_session_id: str = "",
        limit: int = 5,
        scope: str = "",
        goal: str = "",
        summary: str = "",
        decisions: Optional[List[str]] = None,
        completed_steps: Optional[List[str]] = None,
        open_questions: Optional[List[str]] = None,
        next_steps: Optional[List[str]] = None,
        active_entities: Optional[List[str]] = None,
        evidence_refs: Optional[List[str]] = None,
        trigger: str = "mcp",
    ) -> str:
        act = str(action or "get").strip().lower()
        if act not in ("get", "save", "list"):
            return _json_err(ERR_INVALID_REQUEST, f"invalid action={action!r}; expected get/save/list")

        try:
            eff_sid = self.identity.resolve_session_id(session_id)
        except ValueError as exc:
            return _json_err(ERR_SCOPE_OWNERSHIP_CONFLICT, str(exc))
        eff_parent = str(parent_session_id or "").strip()

        if act == "save":
            if self.identity.permission_tier == "read_only":
                return _json_err(ERR_PERMISSION_DENIED, "permission_tier='read_only' forbids checkpoint save")
            if not eff_sid:
                return _json_err(ERR_INVALID_REQUEST, "session_id is required for checkpoint save")
            req_scope = str(scope or "").strip().lower()
            if req_scope == "global":
                return _json_err(ERR_SCOPE_OWNERSHIP_CONFLICT, "checkpoints cannot use scope='global'")
            if req_scope and req_scope not in _VALID_CHECKPOINT_SCOPES:
                return _json_err(ERR_INVALID_REQUEST, f"invalid checkpoint scope={scope!r}")

            eff_scope = req_scope or ("project" if self.identity.project_id else "session")
            if eff_scope == "project" and not self.identity.project_id:
                return _json_err(ERR_SCOPE_OWNERSHIP_CONFLICT, "scope='project' requires a pinned project_id")
            if eff_scope == "agent" and not self.identity.effective_agent_id:
                return _json_err(ERR_SCOPE_OWNERSHIP_CONFLICT, "scope='agent' requires a pinned agent_id")

            raw_cp_fields = {
                "goal": goal,
                "summary": summary,
                "decisions": decisions if decisions is not None else [],
                "completed_steps": completed_steps if completed_steps is not None else [],
                "open_questions": open_questions if open_questions is not None else [],
                "next_steps": next_steps if next_steps is not None else [],
                "active_entities": active_entities if active_entities is not None else [],
                "evidence_refs": evidence_refs if evidence_refs is not None else [],
            }
            cleaned_cp, had_any_echo, provided_text_count, remaining_nonempty = sanitize_checkpoint_fields(
                raw_cp_fields
            )
            if had_any_echo and provided_text_count > 0 and not remaining_nonempty:
                return _json_err(
                    ERR_ECHO_RECAPTURE_REJECTED,
                    "checkpoint save contained only recalled-memory anti-echo envelope text",
                )

            clean_goal = cleaned_cp["goal"]
            clean_summary = cleaned_cp["summary"]
            clean_decisions = cleaned_cp["decisions"]
            clean_completed = cleaned_cp["completed_steps"]
            clean_open = cleaned_cp["open_questions"]
            clean_next = cleaned_cp["next_steps"]
            clean_entities = cleaned_cp["active_entities"]
            clean_evidence = cleaned_cp["evidence_refs"]

            warnings: list[str] = []
            if had_any_echo:
                warnings.append("stripped_recalled_memory_envelope")

            try:
                res = self.core.save_session_checkpoint(
                    eff_sid,
                    parent_session_id=eff_parent,
                    host=self.identity.harness,
                    trigger=str(trigger or "mcp").strip() or "mcp",
                    scope=eff_scope,
                    project_id=self.identity.project_id,
                    agent_id=self.identity.effective_agent_id,
                    goal=clean_goal,
                    summary=clean_summary,
                    decisions=clean_decisions,
                    completed_steps=clean_completed,
                    open_questions=clean_open,
                    next_steps=clean_next,
                    active_entities=clean_entities,
                    evidence_refs=clean_evidence,
                )
            except Exception as exc:
                return _json_err(ERR_INTERNAL, f"checkpoint save failed: {_safe_err(exc)}")

            out = dict(res) if isinstance(res, Mapping) else {"success": True}
            out.setdefault("success", True)
            out["scope"] = eff_scope
            out["project_id"] = self.identity.project_id
            out["agent_id"] = self.identity.effective_agent_id
            out["body_id"] = self.identity.body_id
            if warnings:
                existing_warnings = list(out.get("warnings") or [])
                for w in warnings:
                    if w not in existing_warnings:
                        existing_warnings.append(w)
                out["warnings"] = existing_warnings
            return json.dumps(out, ensure_ascii=False)

        if act == "get":
            try:
                cp_dict = self._get_scoped_checkpoint(session_id=eff_sid, parent_session_id=eff_parent)
            except Exception as exc:
                return _json_err(ERR_INTERNAL, f"checkpoint get failed: {_safe_err(exc)}")
            envelope_block = ""
            if cp_dict is not None:
                try:
                    from .session_checkpoint import SessionCheckpoint

                    block = SessionCheckpoint.from_dict(cp_dict).format_context_block(max_chars=1800)
                    envelope_block = wrap_anti_echo_envelope(block, identity=self.identity)
                except Exception:
                    envelope_block = ""
            return _json_ok({
                "read_only": True,
                "do_not_re_store": True,
                "session_id": eff_sid,
                "checkpoint": cp_dict,
                "envelope_block": envelope_block,
            })

        # act == "list"
        try:
            lim = max(1, min(20, int(limit if limit is not None else 5)))
        except (TypeError, ValueError):
            return _json_err(ERR_INVALID_REQUEST, "limit must be an integer")

        pool, pg, cfg = self._pool_pg_cfg()
        pg_target = pool if pool is not None else pg
        state_dir = None
        try:
            from .config import _resolve_data_dir

            if cfg is not None:
                state_dir = _resolve_data_dir(cfg)
        except Exception:
            state_dir = None

        query_sid = eff_sid or "*"
        query_proj = "" if self.identity.is_unscoped else self.identity.project_id
        query_ag = "" if (self.identity.is_unscoped or query_proj) else self.identity.effective_agent_id
        try:
            from .session_checkpoint import list_checkpoints

            rows = list_checkpoints(
                query_sid,
                pg=pg_target,
                state_dir=state_dir,
                limit=min(100, lim * 4),
                project_id=query_proj,
                agent_id=query_ag,
            )
            visible = [
                cp_obj.to_dict()
                for cp_obj in rows
                if _is_checkpoint_visible(cp_obj.to_dict(), self.identity)
            ][:lim]
        except Exception as exc:
            return _json_err(ERR_INTERNAL, f"checkpoint list failed: {_safe_err(exc)}")
        return _json_ok({
            "read_only": True,
            "do_not_re_store": True,
            "session_id": query_sid,
            "count": len(visible),
            "checkpoints": visible,
        })

    # ── Tool 5: memory_handoff ───────────────────────────────────────────────

    def memory_handoff(
        self,
        task_id: str = "",
        session_id: str = "",
        parent_session_id: str = "",
        max_chars: int = 2400,
    ) -> str:
        try:
            budget = max(400, min(10000, int(max_chars if max_chars is not None else 2400)))
        except (TypeError, ValueError):
            return _json_err(ERR_INVALID_REQUEST, "max_chars must be an integer")

        try:
            eff_sid = self.identity.resolve_session_id(session_id)
        except ValueError as exc:
            return _json_err(ERR_SCOPE_OWNERSHIP_CONFLICT, str(exc))
        eff_parent = str(parent_session_id or "").strip()
        eff_task = str(task_id or "").strip()
        read_ctx = self.identity.to_read_context(session_id=eff_sid)

        getter = getattr(self.core, "get_task_handoff", None)
        if callable(getter):
            try:
                res = getter(
                    task_id=eff_task,
                    session_id=eff_sid,
                    parent_session_id=eff_parent,
                    read_context=read_ctx,
                )
            except TypeError:
                return _json_err(
                    ERR_SCOPE_UNAVAILABLE,
                    "memory_handoff requires get_task_handoff to accept read_context",
                )
            except Exception as exc:
                return _json_err(ERR_INTERNAL, f"memory_handoff failed: {_safe_err(exc)}")
            handoff_dict = res.get("handoff") if isinstance(res, Mapping) else {}
            block = str((res.get("block") if isinstance(res, Mapping) else "") or "")[:budget]
        else:
            pool, pg, cfg = self._pool_pg_cfg()
            pg_target = pool if pool is not None else pg
            state_dir = None
            try:
                from .config import _resolve_data_dir

                if cfg is not None:
                    state_dir = _resolve_data_dir(cfg)
            except Exception:
                state_dir = None
            try:
                from .task_handoff import build_task_handoff_from_store

                packet = build_task_handoff_from_store(
                    pg_target,
                    task_id=eff_task,
                    session_id=eff_sid,
                    parent_session_id=eff_parent,
                    read_context=read_ctx,
                    state_dir=state_dir,
                )
                handoff_dict = packet.to_dict()
                block = packet.format_handoff_block(max_chars=budget)
            except Exception as exc:
                return _json_err(ERR_INTERNAL, f"memory_handoff failed: {_safe_err(exc)}")

        envelope_block = wrap_anti_echo_envelope(block, identity=self.identity) if block else ""
        return _json_ok({
            "read_only": True,
            "do_not_re_store": True,
            "handoff": handoff_dict,
            "block": block,
            "envelope_block": envelope_block,
        })

    # ── Tool 6: memory_timeline ──────────────────────────────────────────────

    def memory_timeline(
        self,
        target: str = "memory",
        memory_id: str = "",
        topic_id: str = "",
        mode: str = "current",
        include_history: bool = False,
        as_of: Optional[str] = None,
        from_ts: Optional[str] = None,
        to_ts: Optional[str] = None,
        basis: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> str:
        tgt = str(target or "memory").strip().lower()
        if tgt not in ("memory", "topic"):
            return _json_err(ERR_INVALID_REQUEST, f"invalid target={target!r}; expected memory/topic")

        pool, pg, cfg = self._pool_pg_cfg()
        if tgt == "topic":
            if not self.identity.is_unscoped:
                return _json_err(
                    ERR_SCOPE_OWNERSHIP_CONFLICT,
                    "unscoped topic_timeline is unavailable to scoped MCP callers",
                )
            tid = str(topic_id or "").strip()
            if not tid:
                return _json_err(ERR_INVALID_REQUEST, "topic_id is required when target='topic'")
            pg_target = pool if pool is not None else pg
            state_dir = None
            try:
                from .config import _resolve_data_dir

                if cfg is not None:
                    state_dir = _resolve_data_dir(cfg)
            except Exception:
                state_dir = None
            try:
                from .topic_v2 import query_topic_claims_timeline

                res = query_topic_claims_timeline(
                    pg_target,
                    tid,
                    include_user_quotes=True,
                    as_of=as_of,
                    known_at=known_at,
                    from_ts=from_ts,
                    to_ts=to_ts,
                    basis=str(basis or "recorded"),
                    state_dir=state_dir,
                )
                return json.dumps(res, ensure_ascii=False)
            except Exception as exc:
                return _json_err(ERR_INTERNAL, f"memory_timeline failed: {_safe_err(exc)}", topic_id=tid)

        # tgt == "memory"
        mid = str(memory_id or "").strip()
        if not mid:
            return _json_err(ERR_INVALID_REQUEST, "memory_id is required when target='memory'")
        if pool is None and pg is None:
            return _json_err(ERR_SCOPE_UNAVAILABLE, "PG pool/connection unavailable for memory_timeline")

        visibility_check = lambda row: _is_explicit_memory_visible(  # noqa: E731
            row.get("provenance") if isinstance(row, Mapping) else None,
            self.identity,
        )

        try:
            from .active_memory_store import ActiveMemoryReader

            reader = ActiveMemoryReader(pool=pool, pg=pg)
            read_kwargs: dict[str, Any] = {
                "mode": str(mode or "current"),
                "include_history": bool(include_history),
                "as_of": as_of,
                "basis": basis,
                "from_ts": from_ts,
                "to_ts": to_ts,
                "visibility_check": visibility_check,
            }
            raw_res = reader.read_version(mid, **read_kwargs)
            res = dict(raw_res) if isinstance(raw_res, Mapping) else {"success": False, "error": str(raw_res)}
        except Exception as exc:
            return _json_err(ERR_INTERNAL, f"memory_timeline failed: {_safe_err(exc)}", memory_id=mid)

        candidates = _collect_timeline_memory_candidates(res)
        for cand in candidates:
            if not _is_explicit_memory_visible(cand.get("provenance"), self.identity):
                return _json_err(
                    ERR_SCOPE_OWNERSHIP_CONFLICT,
                    "memory is outside caller scope",
                    memory_id=mid,
                )
        if res.get("success") and not candidates:
            return _json_err(
                ERR_SCOPE_OWNERSHIP_CONFLICT,
                "memory provenance cannot be verified for scoped caller",
                memory_id=mid,
            )
        if not res.get("success"):
            code = str(res.get("error_code") or res.get("code") or ERR_INTERNAL)
            if code == ERR_SCOPE_OWNERSHIP_CONFLICT:
                return _json_err(
                    ERR_SCOPE_OWNERSHIP_CONFLICT,
                    str(res.get("error") or "memory is outside caller scope"),
                    memory_id=mid,
                )
            if code == "EFFECTIVE_TIME_INDETERMINATE" and not candidates:
                return _json_err(
                    ERR_SCOPE_OWNERSHIP_CONFLICT,
                    "memory provenance cannot be verified for scoped caller",
                    memory_id=mid,
                )

        if not res.get("success"):
            code = str(res.get("error_code") or res.get("code") or ERR_INTERNAL)
            res.setdefault("error_code", code)
            res.setdefault("code", code)
            if isinstance(res.get("error"), str):
                res["error"] = sanitize_text(res["error"], max_len=None)
            if isinstance(res.get("warnings"), list):
                res["warnings"] = [
                    sanitize_text(w, max_len=None) if isinstance(w, str) else w
                    for w in res["warnings"]
                ]
            return json.dumps(res, ensure_ascii=False)

        return _json_ok({
            "read_only": True,
            "do_not_re_store": True,
            **res,
        })

    # ── Tool 7: memory_status ────────────────────────────────────────────────

    def memory_status(self, include_health: bool = False) -> str:
        from .bridge_contract import get_bridge_capabilities

        pool, pg, cfg = self._pool_pg_cfg()
        pg_connected = False
        try:
            pg_obj = getattr(self.core, "pg", None) or pg
            pg_connected = bool(pg_obj and pg_obj.is_connected())
        except Exception:
            pg_connected = False

        payload: dict[str, Any] = {
            "gateway_surface": "focused_v1",
            "bridge": get_bridge_capabilities(),
            "caller": {
                "body_id": self.identity.body_id,
                "harness": self.identity.harness,
                "machine_id": self.identity.machine_id,
                "profile": self.identity.profile,
                "permission_tier": self.identity.permission_tier,
                "project_id": self.identity.project_id,
                "agent_id": self.identity.effective_agent_id,
                "session_id": self.identity.session_id,
                "scope_mode": "unscoped" if self.identity.is_unscoped else "scoped",
                "readable_scopes": list(self.identity.readable_scopes),
                "writable_scopes": list(self.identity.writable_scopes),
            },
            "anti_echo": {
                "enabled": True,
                "version": ANTI_ECHO_VERSION,
                "envelope_on_recall": True,
                "reject_echo_on_write": True,
                "strip_echo_on_checkpoint": True,
            },
            "pg_connected": pg_connected,
            "tools": list(MCP_TOOL_NAMES),
        }

        if include_health:
            try:
                from .tools.health import (
                    handle_v3_health,
                    sanitize_abstention_check,
                    sanitize_delivery_baseline_check,
                    sanitize_m2_check,
                    sanitize_recall_latency_check,
                )

                raw_health = handle_v3_health(
                    {},
                    core=self.core,
                    effective_config=cfg,
                    pool=pool,
                    pg_pool=pool,
                    runtime_context=pool is not None,
                )
                parsed = json.loads(raw_health) if isinstance(raw_health, str) else dict(raw_health)
                checks = parsed.get("checks") or {}
                scope_chk = checks.get("scope") or {}
                hygiene_chk = checks.get("data_hygiene") or {}
                latency_chk = checks.get("recall_latency") or {}
                stages = latency_chk.get("stages") or {}
                payload["health"] = {
                    "healthy": bool(parsed.get("healthy", False)),
                    "summary": str(parsed.get("summary") or ""),
                    "core_package_version": str(parsed.get("core_package_version") or ""),
                    "scope_rollout_readiness": scope_chk.get("rollout_readiness"),
                    "data_hygiene_status": hygiene_chk.get("status"),
                    "recall_latency_total_ms": stages.get("total_ms"),
                    "m2": sanitize_m2_check(checks.get("m2")),
                    "abstention": sanitize_abstention_check(checks.get("abstention")),
                    "delivery_baseline": sanitize_delivery_baseline_check(
                        checks.get("delivery_baseline")
                    ),
                    "recall_latency": sanitize_recall_latency_check(latency_chk),
                }
            except Exception as exc:
                payload["health_error"] = _safe_err(exc)

        return _json_ok(payload)


# ── Strongly-typed FastMCP handler builder ──────────────────────────────────


def build_typed_tool_handlers(
    gateway: MCPGateway,
) -> list[tuple[str, str, Callable[..., str]]]:
    """Return 7 focused ``(name, description, callable)`` tuples with exact type hints."""

    def memory_recall(
        query: str,
        limit: int = 5,
        format: str = "envelope",
        session_id: str = "",
        include_checkpoint: bool = True,
        max_chars: int = 8000,
        include_diagnostics: bool = False,
    ) -> str:
        return gateway.memory_recall(
            query=query,
            limit=limit,
            format=format,
            session_id=session_id,
            include_checkpoint=include_checkpoint,
            max_chars=max_chars,
            include_diagnostics=include_diagnostics,
        )

    def memory_remember(
        category: str,
        title: str,
        content: str,
        tags: Optional[List[str]] = None,
        scope: str = "",
        session_id: str = "",
        source_id: str = "",
        why: str = "",
    ) -> str:
        return gateway.memory_remember(
            category=category,
            title=title,
            content=content,
            tags=tags,
            scope=scope,
            session_id=session_id,
            source_id=source_id,
            why=why,
        )

    def memory_correct(
        memory_id: str,
        mode: str = "replace",
        replacement_content: Optional[str] = None,
        replacement_title: Optional[str] = None,
        replacement_tags: Optional[List[str]] = None,
        correction_reason: str = "",
        effective_at: Optional[str] = None,
    ) -> str:
        return gateway.memory_correct(
            memory_id=memory_id,
            mode=mode,
            replacement_content=replacement_content,
            replacement_title=replacement_title,
            replacement_tags=replacement_tags,
            correction_reason=correction_reason,
            effective_at=effective_at,
        )

    def memory_checkpoint(
        action: str = "get",
        session_id: str = "",
        parent_session_id: str = "",
        limit: int = 5,
        scope: str = "",
        goal: str = "",
        summary: str = "",
        decisions: Optional[List[str]] = None,
        completed_steps: Optional[List[str]] = None,
        open_questions: Optional[List[str]] = None,
        next_steps: Optional[List[str]] = None,
        active_entities: Optional[List[str]] = None,
        evidence_refs: Optional[List[str]] = None,
        trigger: str = "mcp",
    ) -> str:
        return gateway.memory_checkpoint(
            action=action,
            session_id=session_id,
            parent_session_id=parent_session_id,
            limit=limit,
            scope=scope,
            goal=goal,
            summary=summary,
            decisions=decisions,
            completed_steps=completed_steps,
            open_questions=open_questions,
            next_steps=next_steps,
            active_entities=active_entities,
            evidence_refs=evidence_refs,
            trigger=trigger,
        )

    def memory_handoff(
        task_id: str = "",
        session_id: str = "",
        parent_session_id: str = "",
        max_chars: int = 2400,
    ) -> str:
        return gateway.memory_handoff(
            task_id=task_id,
            session_id=session_id,
            parent_session_id=parent_session_id,
            max_chars=max_chars,
        )

    def memory_timeline(
        target: str = "memory",
        memory_id: str = "",
        topic_id: str = "",
        mode: str = "current",
        include_history: bool = False,
        as_of: Optional[str] = None,
        from_ts: Optional[str] = None,
        to_ts: Optional[str] = None,
        basis: Optional[str] = None,
        known_at: Optional[str] = None,
    ) -> str:
        return gateway.memory_timeline(
            target=target,
            memory_id=memory_id,
            topic_id=topic_id,
            mode=mode,
            include_history=include_history,
            as_of=as_of,
            from_ts=from_ts,
            to_ts=to_ts,
            basis=basis,
            known_at=known_at,
        )

    def memory_status(include_health: bool = False) -> str:
        return gateway.memory_status(include_health=include_health)

    handlers: list[Callable[..., str]] = [
        memory_recall,
        memory_remember,
        memory_correct,
        memory_checkpoint,
        memory_handoff,
        memory_timeline,
        memory_status,
    ]
    out: list[tuple[str, str, Callable[..., str]]] = []
    for fn in handlers:
        name = fn.__name__
        desc = str(MCP_TOOL_SCHEMAS[name].get("description") or "")
        fn.__doc__ = desc
        out.append((name, desc, fn))
    return out
