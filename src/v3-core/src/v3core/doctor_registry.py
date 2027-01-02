"""Unified composable doctor check registry for ``hippocampus doctor``.

Consolidates read-only diagnostics across all 16 critical runtime and scope
subsystems into 9 composable groups:

    database, schema, indexes, scope, bridge, adapters, backlogs, runtime, providers

Design invariants:
  * Strictly read-only: every database query is a ``SELECT`` executed over a
    single shared ``default_transaction_read_only=on`` connection; zero DDL,
    zero mutations, zero auto-repair.
  * Production boundary: ``_enforce_production_boundary`` and
    ``is_production_target`` are enforced unconditionally before any DB
    connection is opened.
  * Single source of truth: required tables and columns derive directly from
    ``schema_contract.load_contract()``; live pending buffer health reuses
    ``pipeline_progress.collect_live_pending_health()``; QA failure markers
    reuse ``reliability.failure_reader.FailureReader``; canonical indexes
    reuse ``reliability.health.CANONICAL_INDEXES``.
  * Secret & PII redaction: all DSNs, URLs, tokens, API keys, and exceptions
    pass through ``_redact_dsn``, ``_safe_repr``, ``sanitize_text``, and
    ``sanitize_url``.
  * ADR-004 additive-only JSON schema: unified payloads carry
    ``schema_version: "1"``, stable status enums (``ok``, ``warn``, ``fail``,
    ``skip``), and integer ``duration_ms``.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse

from . import schema_contract as _schema_contract
from .bridge_contract import get_bridge_capabilities
from .pipeline_progress import collect_live_pending_health
from .reliability.failure_reader import (
    FailureReader,
    STATUS_MALFORMED,
    STATUS_POISONED,
    STATUS_RETRYABLE,
    STATUS_RETRY_DUE,
    STATUS_STALE_IN_FLIGHT,
    STATUS_STALE_PENDING_DB,
    STATUS_UNRESOLVED,
)
from .reliability.health import (
    CANONICAL_INDEXES,
    REPORT_SCHEMA_VERSION,
    _has_schema_version_row,
    _missing_columns,
    _missing_tables,
)
from .reliability.redaction import (
    is_production_target,
    sanitize_text,
    sanitize_url,
)

# Valid status vocabulary (frozen across doctor surfaces).
STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_FAIL = "fail"
STATUS_SKIP = "skip"

# Minimum supported PostgreSQL major version.
MIN_PG_MAJOR_VERSION = 16

# Ordered group catalog covering all 16 critical runtime & scope subsystems.
DOCTOR_GROUPS: tuple[str, ...] = (
    "database",
    "schema",
    "indexes",
    "scope",
    "bridge",
    "adapters",
    "backlogs",
    "runtime",
    "providers",
)

# Scoped tables audited by scope diagnostics (M1 + explicit memories + checkpoints).
SCOPED_TABLES: tuple[str, ...] = (
    "conversation_stream",
    "qa_pairs",
    "explicit_memories",
    "session_checkpoints",
)

# Session summary marker stale threshold (seconds): 24h.
DEFAULT_SESSION_SUMMARY_STALE_S = 24 * 3600.0


@dataclass(frozen=True)
class DoctorCheckResult:
    """Result of one read-only diagnostic check."""

    id: str
    group: str
    subsystem: str
    status: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)
    remediation: str | None = None
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "group": self.group,
            "subsystem": self.subsystem,
            "status": self.status,
            "detail": self.detail,
            "evidence": self.evidence,
            "duration_ms": int(self.duration_ms),
        }
        if self.remediation:
            payload["remediation"] = self.remediation
        return payload


@dataclass(frozen=True)
class DoctorCheckSpec:
    """Registration entry for a composable doctor check."""

    id: str
    group: str
    subsystem: str
    description: str
    runner: Callable[["DoctorContext"], DoctorCheckResult]
    requires_db: bool = False


class DoctorContext:
    """Shared read-only execution context for a doctor registry run.

    Opens at most ONE read-only PostgreSQL connection per run after enforcing
    the production boundary guard unconditionally.
    """

    def __init__(
        self,
        *,
        dsn: str | None = None,
        static: bool = False,
        profile: str | None = None,
        profile_dir: Path | None = None,
        profiles_dir: Path | None = None,
        timeout: float = 5.0,
        wheel: str | None = None,
        tag: str | None = None,
        runtime_deep: bool = False,
        mcp_tokens_file: str | None = None,
        pi_config_path: str | None = None,
        dsh_config_path: str | None = None,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        now_ts: float | None = None,
    ) -> None:
        self.dsn = dsn
        self.static = bool(static)
        self.env: Mapping[str, str] = os.environ if env is None else env
        self.profile = profile or self.env.get("V3CORE_PROFILE", "default") or "default"
        self.profile_dir = Path(profile_dir).expanduser() if profile_dir is not None else None
        self.profiles_dir = (
            Path(profiles_dir).expanduser()
            if profiles_dir is not None
            else (Path.home() / ".v3-core" / "profiles")
        )
        self.timeout = max(1.0, float(timeout))
        self.wheel = wheel
        self.tag = tag
        self.runtime_deep = bool(runtime_deep)
        self.mcp_tokens_file = mcp_tokens_file
        self.pi_config_path = pi_config_path
        self.dsh_config_path = dsh_config_path
        self.cwd = Path(cwd) if cwd is not None else Path.cwd()
        self.now_ts = float(now_ts) if now_ts is not None else time.time()

        # Lazy DB state — shared across all DB-backed checks in one run.
        self._db_attempted = False
        self._db_conn: Any = None
        self._db_error: str | None = None
        self._db_target: str | None = None
        self._db_skipped_reason: str | None = None
        self._db_parsed: dict[str, Any] | None = None

        # Cached config resolution.
        self._config_resolved = False
        self._config_tuple: tuple[str | None, dict[str, Any] | None, bool, str | None] = (
            None,
            None,
            False,
            None,
        )

    def resolve_base_path(self) -> Path:
        """Resolve the profile data directory without requiring V3CORE_CONFIG."""
        if self.profile_dir is not None:
            return self.profile_dir
        cfg_env = (self.env.get("V3CORE_CONFIG") or self.env.get("V3CORE_CONFIG_PATH") or "").strip()
        if cfg_env:
            return Path(cfg_env).expanduser().parent
        from .distribution_cli import _resolve_profile_dir

        return _resolve_profile_dir(None)

    def get_config_summary(self) -> tuple[str | None, dict[str, Any] | None, bool, str | None]:
        """Resolve and cache the secret-redacted config summary."""
        if not self._config_resolved:
            from .distribution_cli import _doctor_resolve_config

            self._config_tuple = _doctor_resolve_config(self.profile)
            self._config_resolved = True
        return self._config_tuple

    def get_db_connection(self) -> tuple[Any, str | None, str | None, str | None]:
        """Return ``(conn, redacted_target, skipped_reason, error)``.

        Enforces the production boundary before opening any socket and opens at
        most one read-only PostgreSQL connection per ``DoctorContext``.
        """
        if self._db_attempted:
            return (self._db_conn, self._db_target, self._db_skipped_reason, self._db_error)
        self._db_attempted = True

        if self.static:
            self._db_skipped_reason = "static mode"
            return (None, None, self._db_skipped_reason, None)

        if not self.dsn:
            self._db_skipped_reason = "no explicit --dsn supplied"
            return (None, None, self._db_skipped_reason, None)

        from .distribution_cli import (
            _enforce_production_boundary,
            _parse_dsn,
            _redact_dsn,
            _safe_repr,
        )

        try:
            parsed = _parse_dsn(self.dsn)
        except Exception as exc:
            self._db_error = sanitize_text(_safe_repr(exc))
            return (None, None, None, self._db_error)

        self._db_parsed = parsed
        self._db_target = _redact_dsn(parsed)

        # Enforce both production boundary guards unconditionally.
        try:
            _enforce_production_boundary(parsed)
        except SystemExit as exc:
            self._db_error = sanitize_text(_safe_repr(exc))
            return (None, self._db_target, None, self._db_error)

        if is_production_target(
            parsed.get("host"), parsed.get("port"), parsed.get("database")
        ):
            self._db_error = (
                f"REFUSED: target {self._db_target} crosses the production boundary"
            )
            return (None, self._db_target, None, self._db_error)

        try:
            import psycopg2  # type: ignore
        except ImportError as exc:
            self._db_error = f"psycopg2 import failed: {sanitize_text(str(exc))}"
            return (None, self._db_target, None, self._db_error)

        password = (
            parsed.get("password")
            or self.env.get("V3CORE_PG_PASSWORD", "")
            or self.env.get("PGPASSWORD", "")
            or ""
        )
        try:
            conn = psycopg2.connect(
                host=parsed.get("host", ""),
                port=int(parsed.get("port") or 0),
                database=parsed.get("database", ""),
                user=parsed.get("user", ""),
                password=password,
                connect_timeout=max(1, int(self.timeout)),
                options="-c default_transaction_read_only=on",
            )
            # Keep every SELECT independent so a missing-table SELECT error
            # never leaves the shared connection in an aborted transaction.
            try:
                conn.autocommit = True
            except Exception:
                pass
            self._db_conn = conn
        except Exception as exc:
            self._db_error = sanitize_text(_safe_repr(exc))
            self._db_conn = None

        return (self._db_conn, self._db_target, self._db_skipped_reason, self._db_error)

    def close(self) -> None:
        if self._db_conn is not None:
            try:
                self._db_conn.close()
            except Exception:
                pass
            self._db_conn = None


def _rollback_quietly(conn: Any) -> None:
    if conn is not None and getattr(conn, "autocommit", None) is not True:
        rb = getattr(conn, "rollback", None)
        if callable(rb):
            try:
                rb()
            except Exception:
                pass


def _close_quietly(cur: Any) -> None:
    close = getattr(cur, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Shared probe helpers (reused by distribution_cli.py & doctor_full.py)
# ---------------------------------------------------------------------------


def parse_pg_major_version(
    server_version_num: Any = None, server_version_text: Any = None
) -> int | None:
    """Parse PostgreSQL major version integer from ``server_version_num`` or ``version()``."""
    if server_version_num is not None:
        try:
            num = int(str(server_version_num).strip())
            if num >= 10000:
                return num // 10000
        except (TypeError, ValueError):
            pass
    if server_version_text is not None:
        m = re.search(r"PostgreSQL\s+(\d+)", str(server_version_text))
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                pass
    return None


def probe_scope_tables(cur: Any) -> dict[str, Any]:
    """Read-only probe of scope columns on all scoped tables + ``task_events`` presence.

    Checks ``conversation_stream``, ``qa_pairs``, ``explicit_memories``, and
    ``session_checkpoints`` via ``has_table_scope_columns``, plus
    ``public.task_events`` table presence.
    """
    from .memory_scope import has_table_scope_columns

    cs_ready = bool(has_table_scope_columns(cur, "conversation_stream"))
    qa_ready = bool(has_table_scope_columns(cur, "qa_pairs"))
    em_ready = bool(has_table_scope_columns(cur, "explicit_memories"))
    sc_ready = bool(has_table_scope_columns(cur, "session_checkpoints"))

    task_events_ready = False
    try:
        cur.execute("SELECT to_regclass('public.task_events') IS NOT NULL")
        te_row = cur.fetchone()
        task_events_ready = bool(te_row and te_row[0] is True)
    except Exception:
        _rollback_quietly(getattr(cur, "connection", None))
        task_events_ready = False

    return {
        "checked": True,
        "conversation_stream_scope": cs_ready,
        "qa_pairs_scope": qa_ready,
        "explicit_memories_scope": em_ready,
        "session_checkpoints_scope": sc_ready,
        "m1_scope_ready": bool(cs_ready and qa_ready),
        "all_scope_tables_ready": bool(cs_ready and qa_ready and em_ready and sc_ready),
        "task_events_ready": task_events_ready,
    }


def inspect_pending_qa_backlog(
    base_path: Path | None, *, now_ts: float | None = None
) -> dict[str, Any]:
    """Inspect ``j/pending_qa`` via ``FailureReader`` without requiring env vars.

    Returns a redacted summary dict with ``status`` (``ok``/``warn``/``fail``),
    ``detail``, and ``summary`` (compatible with ``qa_embedding_failure_accounting``).
    """
    if base_path is None:
        return {
            "status": STATUS_SKIP,
            "detail": "no profile directory available for j/pending_qa scan",
            "summary": {
                "path": None,
                "exists": False,
                "total": 0,
                "by_status": {},
                "by_error_class": {},
                "stale": 0,
                "active_broken": 0,
                "poisoned": 0,
                "retrying": 0,
                "malformed": 0,
            },
        }

    pending_dir = Path(base_path) / "j" / "pending_qa"
    exists = pending_dir.is_dir()
    reader = FailureReader(pending_dir, now=now_ts)
    ledger = reader.read()
    by_status: dict[str, int] = dict(ledger.get("by_status") or {})
    by_error_class: dict[str, int] = dict(ledger.get("by_error_class") or {})
    total = int(ledger.get("total") or 0)
    stale = int(ledger.get("stale") or 0)

    active_broken = sum(
        int(by_status.get(st, 0))
        for st in (
            STATUS_RETRY_DUE,
            STATUS_STALE_IN_FLIGHT,
            STATUS_STALE_PENDING_DB,
            STATUS_UNRESOLVED,
        )
    )
    poisoned = int(by_status.get(STATUS_POISONED, 0))
    retrying = int(by_status.get(STATUS_RETRYABLE, 0))
    malformed = int(by_status.get(STATUS_MALFORMED, 0))

    summary = {
        "path": str(pending_dir),
        "exists": exists,
        "total": total,
        "by_status": {k: v for k, v in by_status.items() if v > 0},
        "by_error_class": by_error_class,
        "stale": stale,
        "active_broken": active_broken,
        "poisoned": poisoned,
        "retrying": retrying,
        "malformed": malformed,
    }

    if poisoned > 0 or active_broken > 0:
        status = STATUS_FAIL
        parts: list[str] = []
        if poisoned > 0:
            parts.append(f"{poisoned} poisoned")
        if active_broken > 0:
            parts.append(f"{active_broken} active failed/stale")
        detail = f"j/pending_qa has {', '.join(parts)} marker(s) (total={total})"
    elif retrying > 0 or malformed > 0 or stale > 0:
        status = STATUS_WARN
        detail = (
            f"j/pending_qa has retrying={retrying}, malformed={malformed}, "
            f"stale={stale} marker(s) (total={total})"
        )
    else:
        status = STATUS_OK
        detail = f"j/pending_qa clean ({total} marker(s))"

    return {
        "status": status,
        "detail": detail,
        "summary": summary,
    }


def _inspect_session_summary_spool(
    base_path: Path | None, *, now_ts: float | None = None
) -> dict[str, Any]:
    """Read-only inspection of ``j/pending_session_summaries`` marker files."""
    if base_path is None:
        return {
            "status": STATUS_SKIP,
            "detail": "no profile directory available for j/pending_session_summaries scan",
            "summary": {"path": None, "exists": False, "total": 0},
        }
    spool_dir = Path(base_path) / "j" / "pending_session_summaries"
    ref_now = time.time() if now_ts is None else float(now_ts)
    if not spool_dir.is_dir():
        return {
            "status": STATUS_OK,
            "detail": "j/pending_session_summaries empty (directory not present)",
            "summary": {
                "path": str(spool_dir),
                "exists": False,
                "total": 0,
                "failed": 0,
                "malformed": 0,
                "oldest_age_s": 0.0,
            },
        }

    total = 0
    failed = 0
    malformed = 0
    oldest_mtime: float | None = None
    try:
        for marker in sorted(spool_dir.glob("*.json")):
            if not marker.is_file():
                continue
            total += 1
            try:
                mt = marker.stat().st_mtime
                if oldest_mtime is None or mt < oldest_mtime:
                    oldest_mtime = mt
            except OSError:
                pass
            try:
                data = json.loads(marker.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    malformed += 1
                    continue
                st = str(data.get("status") or "").strip().lower()
                if st in ("failed", "poisoned", "error") or data.get("last_error"):
                    failed += 1
            except Exception:
                malformed += 1
    except OSError as exc:
        return {
            "status": STATUS_WARN,
            "detail": f"unable to scan j/pending_session_summaries: {sanitize_text(str(exc))}",
            "summary": {"path": str(spool_dir), "exists": True, "total": total},
        }

    oldest_age_s = 0.0 if oldest_mtime is None else round(max(0.0, ref_now - oldest_mtime), 2)
    summary = {
        "path": str(spool_dir),
        "exists": True,
        "total": total,
        "failed": failed,
        "malformed": malformed,
        "oldest_age_s": oldest_age_s,
    }
    if failed > 0:
        return {
            "status": STATUS_FAIL,
            "detail": f"j/pending_session_summaries has {failed} failed marker(s) (total={total})",
            "summary": summary,
        }
    if malformed > 0 or (total > 0 and oldest_age_s >= DEFAULT_SESSION_SUMMARY_STALE_S):
        return {
            "status": STATUS_WARN,
            "detail": (
                f"j/pending_session_summaries backlog degraded "
                f"(total={total}, malformed={malformed}, oldest_age_s={oldest_age_s})"
            ),
            "summary": summary,
        }
    if total > 0:
        return {
            "status": STATUS_WARN,
            "detail": f"j/pending_session_summaries has {total} pending marker(s)",
            "summary": summary,
        }
    return {
        "status": STATUS_OK,
        "detail": "j/pending_session_summaries clean (0 markers)",
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Individual subsystem checks (16 subsystems across 9 groups)
# ---------------------------------------------------------------------------


def _db_skip_or_fail(
    ctx: DoctorContext, check_id: str, group: str, subsystem: str
) -> tuple[Any, DoctorCheckResult | None]:
    conn, target, skipped_reason, err = ctx.get_db_connection()
    if skipped_reason:
        return None, DoctorCheckResult(
            id=check_id,
            group=group,
            subsystem=subsystem,
            status=STATUS_SKIP,
            detail=f"database probe skipped ({skipped_reason})",
            evidence={"skipped_reason": skipped_reason, "target": target},
        )
    if err or conn is None:
        return None, DoctorCheckResult(
            id=check_id,
            group=group,
            subsystem=subsystem,
            status=STATUS_FAIL,
            detail=f"database connection unavailable: {err or 'unknown error'}",
            evidence={"target": target, "reachable": False, "error": err},
            remediation="Verify --dsn, PostgreSQL availability, and non-production boundary rules.",
        )
    return conn, None


# 1. database / db_reachable
def _check_db_reachable(ctx: DoctorContext) -> DoctorCheckResult:
    conn, early = _db_skip_or_fail(ctx, "db_reachable", "database", "db_reachability")
    if early is not None:
        return early
    cur = conn.cursor()
    try:
        cur.execute("SELECT 1")
        row = cur.fetchone()
        ok = bool(row and row[0] == 1)
    finally:
        _close_quietly(cur)
    if ok:
        return DoctorCheckResult(
            id="db_reachable",
            group="database",
            subsystem="db_reachability",
            status=STATUS_OK,
            detail=f"SELECT 1 succeeded against {ctx._db_target}",
            evidence={"target": ctx._db_target, "reachable": True},
        )
    return DoctorCheckResult(
        id="db_reachable",
        group="database",
        subsystem="db_reachability",
        status=STATUS_FAIL,
        detail="SELECT 1 did not return expected result",
        evidence={"target": ctx._db_target, "reachable": False},
    )


# 2. database / pg_version (PG 16+)
def _check_pg_version(ctx: DoctorContext) -> DoctorCheckResult:
    conn, early = _db_skip_or_fail(ctx, "pg_version", "database", "pg_major_version")
    if early is not None:
        return early
    version_num = None
    version_text = None
    cur = conn.cursor()
    try:
        try:
            cur.execute("SELECT current_setting('server_version_num'), version()")
            row = cur.fetchone()
            if row:
                version_num = row[0]
                version_text = row[1] if len(row) > 1 else None
        except Exception:
            _rollback_quietly(conn)
            cur.execute("SELECT version()")
            row = cur.fetchone()
            if row:
                version_text = row[0]
    finally:
        _close_quietly(cur)

    major = parse_pg_major_version(version_num, version_text)
    evidence = {
        "server_version_num": str(version_num) if version_num is not None else None,
        "server_version": sanitize_text(str(version_text)) if version_text is not None else None,
        "major_version": major,
        "minimum_major_version": MIN_PG_MAJOR_VERSION,
    }
    if major is None:
        return DoctorCheckResult(
            id="pg_version",
            group="database",
            subsystem="pg_major_version",
            status=STATUS_WARN,
            detail="unable to determine PostgreSQL major version",
            evidence=evidence,
            remediation=f"Verify PostgreSQL server is version {MIN_PG_MAJOR_VERSION}+.",
        )
    if major < MIN_PG_MAJOR_VERSION:
        return DoctorCheckResult(
            id="pg_version",
            group="database",
            subsystem="pg_major_version",
            status=STATUS_FAIL,
            detail=(
                f"PostgreSQL major version {major} is below required "
                f"minimum {MIN_PG_MAJOR_VERSION}"
            ),
            evidence=evidence,
            remediation=f"Upgrade PostgreSQL to version {MIN_PG_MAJOR_VERSION} or newer.",
        )
    return DoctorCheckResult(
        id="pg_version",
        group="database",
        subsystem="pg_major_version",
        status=STATUS_OK,
        detail=f"PostgreSQL {major} meets minimum requirement (>= {MIN_PG_MAJOR_VERSION})",
        evidence=evidence,
    )


# 3. database / pgvector_available
def _check_pgvector(ctx: DoctorContext) -> DoctorCheckResult:
    conn, early = _db_skip_or_fail(ctx, "pgvector_available", "database", "pgvector_extension")
    if early is not None:
        return early
    cur = conn.cursor()
    try:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        row = cur.fetchone()
    finally:
        _close_quietly(cur)
    if row and row[0]:
        return DoctorCheckResult(
            id="pgvector_available",
            group="database",
            subsystem="pgvector_extension",
            status=STATUS_OK,
            detail=f"pgvector extension installed (version={row[0]})",
            evidence={"installed": True, "version": str(row[0])},
        )
    return DoctorCheckResult(
        id="pgvector_available",
        group="database",
        subsystem="pgvector_extension",
        status=STATUS_FAIL,
        detail="pgvector extension is not installed",
        evidence={"installed": False, "version": None},
        remediation="Install pgvector and run CREATE EXTENSION IF NOT EXISTS vector; via bootstrap.",
    )


# 4. schema / schema_tables (derived from schema_contract.load_contract().required_tables())
def _check_schema_tables(ctx: DoctorContext) -> DoctorCheckResult:
    conn, early = _db_skip_or_fail(ctx, "schema_tables", "schema", "schema_required_tables")
    if early is not None:
        return early
    contract = _schema_contract.load_contract()
    required = contract.required_tables()
    missing = _missing_tables(conn, required)
    present_map = {t: (t not in missing) for t in required}
    evidence = {
        "contract_version": contract.version,
        "expected_count": len(required),
        "missing": list(missing),
        "required_tables": present_map,
    }
    if missing:
        return DoctorCheckResult(
            id="schema_tables",
            group="schema",
            subsystem="schema_required_tables",
            status=STATUS_FAIL,
            detail=f"{len(missing)} required table(s) missing: {', '.join(missing)}",
            evidence=evidence,
            remediation="Run `hippocampus upgrade --target <DSN> --dry-run` to inspect additive migrations.",
        )
    return DoctorCheckResult(
        id="schema_tables",
        group="schema",
        subsystem="schema_required_tables",
        status=STATUS_OK,
        detail=f"all {len(required)} required schema contract tables present",
        evidence=evidence,
    )


# 5. schema / schema_columns_and_ledger
def _check_schema_columns_and_ledger(ctx: DoctorContext) -> DoctorCheckResult:
    conn, early = _db_skip_or_fail(
        ctx, "schema_columns_and_ledger", "schema", "schema_columns_ledger"
    )
    if early is not None:
        return early
    contract = _schema_contract.load_contract()
    missing_cols = _missing_columns(conn, contract.required_columns())
    applied_versions = [
        v for v in contract.ledger_versions if _has_schema_version_row(conn, v)
    ]
    missing_versions = [
        v for v in contract.ledger_versions if v not in applied_versions
    ]
    evidence = {
        "contract_version": contract.version,
        "missing_columns": {t: list(cols) for t, cols in missing_cols.items()},
        "ledger_applied": applied_versions,
        "ledger_missing": missing_versions,
    }
    if missing_cols:
        flat = ", ".join(
            f"{t}.{c}" for t, cols in sorted(missing_cols.items()) for c in cols
        )
        return DoctorCheckResult(
            id="schema_columns_and_ledger",
            group="schema",
            subsystem="schema_columns_ledger",
            status=STATUS_FAIL,
            detail=f"missing required schema columns: {flat}",
            evidence=evidence,
            remediation="Run `hippocampus upgrade --target <DSN> --dry-run` to apply missing columns.",
        )
    if missing_versions:
        return DoctorCheckResult(
            id="schema_columns_and_ledger",
            group="schema",
            subsystem="schema_columns_ledger",
            status=STATUS_WARN,
            detail=(
                f"schema_versions ledger behind {contract.version}: "
                f"missing {', '.join(missing_versions)}"
            ),
            evidence=evidence,
            remediation="Run `hippocampus upgrade --target <DSN> --dry-run` to reconcile the migration ledger.",
        )
    return DoctorCheckResult(
        id="schema_columns_and_ledger",
        group="schema",
        subsystem="schema_columns_ledger",
        status=STATUS_OK,
        detail=f"all required columns and ledger versions ({contract.version}) verified",
        evidence=evidence,
    )


# 6. indexes / pg_indexes_valid (canonical + pgvector + pg_index.indisvalid)
def _check_pg_indexes_valid(ctx: DoctorContext) -> DoctorCheckResult:
    conn, early = _db_skip_or_fail(ctx, "pg_indexes_valid", "indexes", "pg_indexes_validity")
    if early is not None:
        return early

    observed_indexes: dict[str, dict[str, Any]] = {}
    invalid_indexes: list[str] = []
    not_ready_indexes: list[str] = []
    pgvector_indexes: list[str] = []
    invalid_pgvector_indexes: list[str] = []

    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT c.relname, i.indisvalid, i.indisready, pg_get_indexdef(i.indexrelid) "
            "FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = 'public'"
        )
        rows = cur.fetchall() or []
        for row in rows:
            idx_name = str(row[0])
            indisvalid = bool(row[1])
            indisready = bool(row[2]) if len(row) > 2 else True
            indexdef = str(row[3] or "") if len(row) > 3 else ""
            is_pgvector = any(
                tok in indexdef.lower()
                for tok in ("using ivfflat", "using hnsw", "vector_")
            ) or ("ivfflat" in idx_name.lower() or "hnsw" in idx_name.lower())
            observed_indexes[idx_name] = {
                "indisvalid": indisvalid,
                "indisready": indisready,
                "pgvector": is_pgvector,
            }
            if is_pgvector:
                pgvector_indexes.append(idx_name)
            if not indisvalid:
                invalid_indexes.append(idx_name)
                if is_pgvector:
                    invalid_pgvector_indexes.append(idx_name)
            if not indisready:
                not_ready_indexes.append(idx_name)
    finally:
        _close_quietly(cur)

    missing_canonical = [idx for idx in CANONICAL_INDEXES if idx not in observed_indexes]
    evidence = {
        "total_public_indexes": len(observed_indexes),
        "canonical_expected": list(CANONICAL_INDEXES),
        "missing_canonical": missing_canonical,
        "invalid_indexes": sorted(invalid_indexes),
        "not_ready_indexes": sorted(not_ready_indexes),
        "pgvector_indexes": sorted(pgvector_indexes),
        "invalid_pgvector_indexes": sorted(invalid_pgvector_indexes),
    }

    if invalid_indexes:
        return DoctorCheckResult(
            id="pg_indexes_valid",
            group="indexes",
            subsystem="pg_indexes_validity",
            status=STATUS_FAIL,
            detail=(
                f"{len(invalid_indexes)} invalid index(es) detected "
                f"(pg_index.indisvalid=false): {', '.join(sorted(invalid_indexes))}"
            ),
            evidence=evidence,
            remediation="Rebuild invalid indexes with `REINDEX INDEX CONCURRENTLY <index_name>;`.",
        )
    if missing_canonical:
        return DoctorCheckResult(
            id="pg_indexes_valid",
            group="indexes",
            subsystem="pg_indexes_validity",
            status=STATUS_WARN,
            detail=(
                f"{len(missing_canonical)} canonical index(es) missing: "
                f"{', '.join(missing_canonical)}"
            ),
            evidence=evidence,
            remediation="Run `hippocampus upgrade --target <DSN> --dry-run` to inspect missing indexes.",
        )
    return DoctorCheckResult(
        id="pg_indexes_valid",
        group="indexes",
        subsystem="pg_indexes_validity",
        status=STATUS_OK,
        detail=(
            f"all {len(CANONICAL_INDEXES)} canonical indexes present and "
            f"{len(observed_indexes)} public index(es) valid"
        ),
        evidence=evidence,
    )


# 7. scope / scope_profiles
def _audit_scope_profiles(profiles_dir: Path) -> dict[str, Any]:
    """Read-only multi-profile scope configuration audit (shared with cmd_doctor_scope)."""
    import yaml  # type: ignore

    from .config_model import resolve_scoped_qa_recall
    from .distribution_cli import _safe_repr
    from .memory_scope import ReadContext, normalize_rerank_scopes

    profiles: list[dict[str, Any]] = []
    pg_groups: dict[str, list[str]] = {}
    all_warnings: list[str] = []
    errors: list[str] = []

    if profiles_dir.is_dir():
        for pdir in sorted(profiles_dir.iterdir(), key=lambda p: p.name.lower()):
            if not pdir.is_dir():
                continue
            cfg_path = pdir / "config.yaml"
            if not cfg_path.is_file():
                continue
            try:
                cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            except Exception as exc:
                errors.append(f"{pdir.name}: failed to parse config.yaml: {_safe_repr(exc)}")
                continue
            if not isinstance(cfg, dict):
                errors.append(f"{pdir.name}: config.yaml root is not a mapping")
                continue

            rc = ReadContext.from_config(cfg)
            is_scoped = bool(rc.agent_id or rc.project_id)
            body = cfg.get("body") if isinstance(cfg.get("body"), dict) else {}
            default_scope = str(body.get("default_scope") or "global").strip().lower() or "global"
            scoped_qa_recall = bool(resolve_scoped_qa_recall(cfg))

            storage = cfg.get("storage") if isinstance(cfg.get("storage"), dict) else {}
            pg_cfg = storage.get("pg") if isinstance(storage.get("pg"), dict) else None
            pg_target = None
            if pg_cfg:
                host = str(pg_cfg.get("host") or "").strip()
                port = pg_cfg.get("port") or 5432
                db = str(pg_cfg.get("database") or pg_cfg.get("dbname") or "").strip()
                if host or db:
                    pg_target = f"{host}:{port}/{db}"
                    pg_groups.setdefault(pg_target, []).append(pdir.name)

            rerank_cfg = storage.get("rerank") if isinstance(storage.get("rerank"), dict) else {}
            rerank_configured = bool(str(rerank_cfg.get("endpoint") or "").strip())
            raw_allowed = rerank_cfg.get("allowed_scopes")
            rerank_allowed = list(
                normalize_rerank_scopes(raw_allowed if raw_allowed is not None else ("global",))
            )
            required_scopes = {
                s for s, val in (("project", rc.project_id), ("agent", rc.agent_id)) if val
            }
            rerank_allowed_for_scope = (
                None
                if not rerank_configured
                else (True if not is_scoped else required_scopes.issubset(set(rerank_allowed)))
            )

            pw: list[str] = []
            if is_scoped and not scoped_qa_recall:
                pw.append("scoped_qa_recall_disabled")
            if is_scoped and rerank_configured and rerank_allowed_for_scope is False:
                pw.append("rerank_blocked_by_allowed_scopes")
            for w in pw:
                all_warnings.append(f"{pdir.name}:{w}")

            profiles.append(
                {
                    "profile": pdir.name,
                    "mode": "scoped" if is_scoped else "unscoped",
                    "project_id": rc.project_id,
                    "agent_id": rc.agent_id,
                    "default_scope": default_scope,
                    "scoped_qa_recall": scoped_qa_recall,
                    "rerank_configured": rerank_configured,
                    "rerank_allowed_scopes": rerank_allowed,
                    "rerank_allowed_for_current_scope": rerank_allowed_for_scope,
                    "pg_target": pg_target,
                    "warnings": pw,
                }
            )

    shared_db_groups = {k: v for k, v in pg_groups.items() if len(v) > 1}
    mode_by_name = {p["profile"]: p["mode"] for p in profiles}
    mixed_mode_shared_db = any(
        len({mode_by_name[name] for name in names if name in mode_by_name}) > 1
        for names in shared_db_groups.values()
    )
    return {
        "profiles_dir": str(profiles_dir),
        "profile_count": len(profiles),
        "profiles": profiles,
        "shared_db_groups": shared_db_groups,
        "mixed_mode_shared_db": mixed_mode_shared_db,
        "warnings": all_warnings,
        "errors": errors,
    }


def _check_scope_profiles(ctx: DoctorContext) -> DoctorCheckResult:
    audit = _audit_scope_profiles(ctx.profiles_dir)
    if audit["errors"]:
        status = STATUS_FAIL
        detail = f"scope profile audit found {len(audit['errors'])} error(s)"
    elif audit["warnings"] or audit["mixed_mode_shared_db"]:
        status = STATUS_WARN
        detail = (
            f"scope profile audit: {audit['profile_count']} profile(s), "
            f"{len(audit['warnings'])} warning(s), mixed_mode={audit['mixed_mode_shared_db']}"
        )
    else:
        status = STATUS_OK
        detail = f"scope profile audit clean ({audit['profile_count']} profile(s))"
    return DoctorCheckResult(
        id="scope_profiles",
        group="scope",
        subsystem="scope_profile_config",
        status=status,
        detail=detail,
        evidence=audit,
    )


# 8. scope / scope_tables
def _check_scope_tables(ctx: DoctorContext) -> DoctorCheckResult:
    conn, early = _db_skip_or_fail(ctx, "scope_tables", "scope", "scope_db_columns")
    if early is not None:
        return early
    cur = conn.cursor()
    try:
        db_scope = probe_scope_tables(cur)
    finally:
        _close_quietly(cur)

    missing_scope_tables = [
        tbl
        for tbl, key in (
            ("conversation_stream", "conversation_stream_scope"),
            ("qa_pairs", "qa_pairs_scope"),
            ("explicit_memories", "explicit_memories_scope"),
            ("session_checkpoints", "session_checkpoints_scope"),
        )
        if not db_scope.get(key)
    ]
    if missing_scope_tables:
        return DoctorCheckResult(
            id="scope_tables",
            group="scope",
            subsystem="scope_db_columns",
            status=STATUS_WARN,
            detail=(
                "scope columns missing on table(s): "
                + ", ".join(missing_scope_tables)
            ),
            evidence=db_scope,
            remediation="Apply scope column migrations for all scoped tables before enabling multi-profile scope.",
        )
    if not db_scope.get("task_events_ready"):
        return DoctorCheckResult(
            id="scope_tables",
            group="scope",
            subsystem="scope_db_columns",
            status=STATUS_WARN,
            detail="all scoped table columns present, but public.task_events is missing",
            evidence=db_scope,
            remediation="Apply schema/task_events.sql if task handoff events are enabled.",
        )
    return DoctorCheckResult(
        id="scope_tables",
        group="scope",
        subsystem="scope_db_columns",
        status=STATUS_OK,
        detail=(
            "scope columns verified on conversation_stream, qa_pairs, "
            "explicit_memories, session_checkpoints, and task_events present"
        ),
        evidence=db_scope,
    )


# 9. bridge / bridge_capabilities
def _check_bridge_capabilities(ctx: DoctorContext) -> DoctorCheckResult:
    caps = get_bridge_capabilities()
    protocol = caps.get("bridge_protocol_version")
    capabilities = caps.get("capabilities") or {}
    serve_guards: dict[str, Any] = {}
    serve_error: str | None = None
    try:
        from . import serve as _serve

        serve_guards = {
            "importable": True,
            "default_bind_host": getattr(_serve._Handler, "bind_host", None),
            "has_transport_guards": callable(getattr(_serve._Handler, "_check_transport_guards", None)),
            "has_origin_guard": callable(getattr(_serve, "_has_disallowed_origin", None)),
            "has_json_content_type_guard": callable(getattr(_serve, "_is_json_content_type", None)),
        }
    except Exception as exc:
        serve_error = sanitize_text(f"{type(exc).__name__}: {exc}")
        serve_guards = {"importable": False, "error": serve_error}

    evidence = {
        "handshake": caps,
        "serve": serve_guards,
    }
    if serve_error or not protocol or not capabilities:
        return DoctorCheckResult(
            id="bridge_capabilities",
            group="bridge",
            subsystem="http_bridge_surface",
            status=STATUS_FAIL,
            detail=f"bridge surface incomplete (protocol={protocol!r}, serve_error={serve_error})",
            evidence=evidence,
            remediation="Verify v3core.serve and v3core.bridge_contract are intact.",
        )
    if not (
        serve_guards.get("has_transport_guards")
        and serve_guards.get("has_origin_guard")
        and serve_guards.get("has_json_content_type_guard")
    ):
        return DoctorCheckResult(
            id="bridge_capabilities",
            group="bridge",
            subsystem="http_bridge_surface",
            status=STATUS_WARN,
            detail="v3core.serve transport/CSRF guard helpers incomplete",
            evidence=evidence,
        )
    return DoctorCheckResult(
        id="bridge_capabilities",
        group="bridge",
        subsystem="http_bridge_surface",
        status=STATUS_OK,
        detail=(
            f"bridge protocol {protocol} with {len(capabilities)} capabilities "
            f"and serve transport guards active"
        ),
        evidence=evidence,
    )


# 10. bridge / mcp_http_auth
def _check_mcp_http_auth(ctx: DoctorContext) -> DoctorCheckResult:
    from .mcp_http import MCPTokenRegistry

    tokens_file = (
        ctx.mcp_tokens_file
        or ctx.env.get("V3CORE_MCP_TOKENS_FILE")
        or ""
    ).strip()
    token_env_val = (ctx.env.get("V3CORE_MCP_TOKEN") or "").strip()

    if not tokens_file and not token_env_val:
        return DoctorCheckResult(
            id="mcp_http_auth",
            group="bridge",
            subsystem="mcp_http_auth",
            status=STATUS_WARN,
            detail=(
                "MCP HTTP auth not configured (neither --mcp-tokens-file / "
                "V3CORE_MCP_TOKENS_FILE nor V3CORE_MCP_TOKEN is set)"
            ),
            evidence={
                "configured": False,
                "source": None,
                "token_count": 0,
            },
            remediation="Set V3CORE_MCP_TOKEN or pass --mcp-tokens-file before running `v3core mcp --transport http`.",
        )

    cfg_obj: dict[str, Any] = {}
    if tokens_file:
        fp = Path(tokens_file).expanduser()
        if not fp.is_file():
            return DoctorCheckResult(
                id="mcp_http_auth",
                group="bridge",
                subsystem="mcp_http_auth",
                status=STATUS_FAIL,
                detail=f"MCP HTTP tokens file not found: {fp}",
                evidence={
                    "configured": True,
                    "source": "tokens_file",
                    "path": str(fp),
                    "exists": False,
                },
                remediation="Create the MCP tokens file or point --mcp-tokens-file to a valid file.",
            )
        try:
            registry = MCPTokenRegistry.load_from_file(
                fp, config=cfg_obj, profile=ctx.profile
            )
        except Exception as exc:
            return DoctorCheckResult(
                id="mcp_http_auth",
                group="bridge",
                subsystem="mcp_http_auth",
                status=STATUS_FAIL,
                detail=f"MCP HTTP tokens file invalid: {sanitize_text(str(exc))}",
                evidence={
                    "configured": True,
                    "source": "tokens_file",
                    "path": str(fp),
                    "exists": True,
                    "valid": False,
                },
                remediation="Fix token definitions in the MCP tokens file (each entry needs non-empty token/token_env and valid scope).",
            )
        token_ids = [e.token_id for e in registry.entries]
        return DoctorCheckResult(
            id="mcp_http_auth",
            group="bridge",
            subsystem="mcp_http_auth",
            status=STATUS_OK,
            detail=f"MCP HTTP token registry valid ({registry.token_count} token(s) loaded)",
            evidence={
                "configured": True,
                "source": "tokens_file",
                "path": str(fp),
                "valid": True,
                "token_count": registry.token_count,
                "token_ids": token_ids,
            },
        )

    # Single-token env var path — validate without ever echoing the secret.
    try:
        registry = MCPTokenRegistry.from_single_token(
            token_env_val,
            config=cfg_obj,
            profile=ctx.profile,
            permission_tier="full",
            allow_unscoped=True,
        )
    except Exception as exc:
        return DoctorCheckResult(
            id="mcp_http_auth",
            group="bridge",
            subsystem="mcp_http_auth",
            status=STATUS_FAIL,
            detail=f"V3CORE_MCP_TOKEN validation failed: {sanitize_text(str(exc))}",
            evidence={
                "configured": True,
                "source": "env:V3CORE_MCP_TOKEN",
                "valid": False,
            },
        )
    return DoctorCheckResult(
        id="mcp_http_auth",
        group="bridge",
        subsystem="mcp_http_auth",
        status=STATUS_OK,
        detail="MCP HTTP single-token env auth configured (V3CORE_MCP_TOKEN)",
        evidence={
            "configured": True,
            "source": "env:V3CORE_MCP_TOKEN",
            "valid": True,
            "token_count": registry.token_count,
            "token_ids": [e.token_id for e in registry.entries],
        },
    )


# 11. adapters / host_adapters (Pi + DSH)
def _is_valid_http_url(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = urlparse(value.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def _validate_adapter_config(
    *,
    adapter: str,
    path: Path,
    explicit: bool,
) -> dict[str, Any]:
    """Read-only validator matching ``packages/pi-adapter/src/bridge.js`` and
    ``packages/dsh-adapter/src/config.js`` without leaking secrets or raw text.
    """
    result: dict[str, Any] = {
        "adapter": adapter,
        "path": str(path),
        "explicit": explicit,
        "exists": path.is_file(),
    }
    if not path.is_file():
        result["ok"] = False
        result["reason"] = "unreadable" if explicit else "missing"
        result["severity"] = STATUS_FAIL if explicit else STATUS_WARN
        return result

    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        result["ok"] = False
        result["reason"] = "unreadable"
        result["severity"] = STATUS_FAIL
        return result

    try:
        parsed = json.loads(raw)
    except Exception:
        result["ok"] = False
        result["reason"] = "invalid-json"
        result["severity"] = STATUS_FAIL
        return result

    if not isinstance(parsed, dict):
        result["ok"] = False
        result["reason"] = "not-an-object"
        result["severity"] = STATUS_FAIL
        return result

    if parsed.get("enabled") is not True:
        result["ok"] = False
        result["reason"] = "disabled"
        result["severity"] = STATUS_WARN
        return result

    if adapter == "dsh":
        mode = parsed.get("mode")
        if mode != "external":
            result["ok"] = False
            result["reason"] = "invalid-config"
            result["detail"] = "dsh adapter requires mode='external'"
            result["severity"] = STATUS_FAIL
            return result
        bridge_url = parsed.get("bridgeUrl")
        if not _is_valid_http_url(bridge_url):
            result["ok"] = False
            result["reason"] = "invalid-config"
            result["detail"] = "dsh adapter requires a valid http(s) bridgeUrl"
            result["severity"] = STATUS_FAIL
            return result
        result["ok"] = True
        result["reason"] = "ok"
        result["mode"] = "external"
        result["bridge_url"] = sanitize_url(str(bridge_url).strip().rstrip("/"))
        result["severity"] = STATUS_OK
        return result

    # Pi adapter: mode is "owned" or "external" (default "external").
    mode = "owned" if parsed.get("mode") == "owned" else "external"
    result["mode"] = mode
    if mode == "external":
        bridge_url = parsed.get("bridgeUrl")
        if not _is_valid_http_url(bridge_url):
            result["ok"] = False
            result["reason"] = "invalid-config"
            result["detail"] = "pi external mode requires a valid http(s) bridgeUrl"
            result["severity"] = STATUS_FAIL
            return result
        result["ok"] = True
        result["reason"] = "ok"
        result["bridge_url"] = sanitize_url(str(bridge_url).strip().rstrip("/"))
        result["severity"] = STATUS_OK
        return result

    # Owned mode requires absolute pythonExecutable, absolute coreConfig, non-empty profile.
    py_exe = str(parsed.get("pythonExecutable") or "")
    core_cfg = str(parsed.get("coreConfig") or "")
    profile = str(parsed.get("profile") or "").strip()
    if not (os.path.isabs(py_exe) and os.path.isabs(core_cfg) and profile):
        result["ok"] = False
        result["reason"] = "invalid-config"
        result["detail"] = (
            "pi owned mode requires absolute pythonExecutable, "
            "absolute coreConfig, and non-empty profile"
        )
        result["severity"] = STATUS_FAIL
        return result
    result["ok"] = True
    result["reason"] = "ok"
    result["profile"] = profile
    result["severity"] = STATUS_OK
    return result


def _check_host_adapters(ctx: DoctorContext) -> DoctorCheckResult:
    pi_explicit = bool(
        (ctx.pi_config_path or "").strip()
        or (ctx.env.get("HIPPOCAMPUS_PI_CONFIG") or "").strip()
    )
    pi_path = Path(
        (ctx.pi_config_path or "").strip()
        or (ctx.env.get("HIPPOCAMPUS_PI_CONFIG") or "").strip()
        or str(ctx.cwd / ".pi" / "hippocampus.json")
    ).expanduser()

    dsh_explicit = bool(
        (ctx.dsh_config_path or "").strip()
        or (ctx.env.get("HIPPOCAMPUS_DSH_CONFIG") or "").strip()
    )
    dsh_path = Path(
        (ctx.dsh_config_path or "").strip()
        or (ctx.env.get("HIPPOCAMPUS_DSH_CONFIG") or "").strip()
        or str(ctx.cwd / ".dsh" / "hippocampus.json")
    ).expanduser()

    pi_res = _validate_adapter_config(adapter="pi", path=pi_path, explicit=pi_explicit)
    dsh_res = _validate_adapter_config(adapter="dsh", path=dsh_path, explicit=dsh_explicit)

    severities = [pi_res["severity"], dsh_res["severity"]]
    if STATUS_FAIL in severities:
        status = STATUS_FAIL
        failed_names = [
            f"{r['adapter']}({r['reason']})"
            for r in (pi_res, dsh_res)
            if r["severity"] == STATUS_FAIL
        ]
        detail = f"adapter config invalid: {', '.join(failed_names)}"
        remediation = "Fix invalid JSON or required fields in the reported adapter hippocampus.json."
    elif STATUS_OK in severities and STATUS_WARN in severities:
        status = STATUS_OK
        ok_names = [r["adapter"] for r in (pi_res, dsh_res) if r["severity"] == STATUS_OK]
        detail = f"active adapter config valid: {', '.join(ok_names)}"
        remediation = None
    elif all(s == STATUS_OK for s in severities):
        status = STATUS_OK
        detail = "Pi and DSH adapter configs valid"
        remediation = None
    else:
        status = STATUS_WARN
        detail = (
            f"no active Pi/DSH adapter config found "
            f"(pi={pi_res['reason']}, dsh={dsh_res['reason']})"
        )
        remediation = (
            "Configure .pi/hippocampus.json (or HIPPOCAMPUS_PI_CONFIG) and/or "
            ".dsh/hippocampus.json (or HIPPOCAMPUS_DSH_CONFIG) if using those hosts."
        )

    return DoctorCheckResult(
        id="host_adapters",
        group="adapters",
        subsystem="pi_dsh_adapters",
        status=status,
        detail=detail,
        evidence={"pi": pi_res, "dsh": dsh_res},
        remediation=remediation,
    )


# 12. adapters / hermes_adapter
def _check_hermes_adapter(ctx: DoctorContext) -> DoctorCheckResult:
    from .distribution_cli import (
        _entry_point_presence,
        _plugin_yaml_text,
        _probe_hermes_host_importable,
    )

    plugin_yaml = _plugin_yaml_text()
    ep = _entry_point_presence("hermes_agent.memory_providers", "deep_memory_v3")
    host_importable = _probe_hermes_host_importable()
    hermes_home = (ctx.env.get("HERMES_HOME") or "").strip() or None
    hermes_home_exists = Path(hermes_home).expanduser().exists() if hermes_home else None

    evidence = {
        "plugin_yaml_present": plugin_yaml is not None,
        "entry_point": ep,
        "host_importable": host_importable,
        "hermes_home": hermes_home,
        "hermes_home_exists": hermes_home_exists,
    }
    if plugin_yaml is None or not ep.get("present"):
        return DoctorCheckResult(
            id="hermes_adapter",
            group="adapters",
            subsystem="hermes_adapter",
            status=STATUS_WARN,
            detail="v3hermes plugin.yaml or hermes_agent.memory_providers entry point missing",
            evidence=evidence,
            remediation="Install v3-hermes-plugin alongside v3-core to enable Hermes host integration.",
        )
    if hermes_home and not hermes_home_exists:
        return DoctorCheckResult(
            id="hermes_adapter",
            group="adapters",
            subsystem="hermes_adapter",
            status=STATUS_WARN,
            detail=f"HERMES_HOME points to non-existent path: {hermes_home}",
            evidence=evidence,
        )
    return DoctorCheckResult(
        id="hermes_adapter",
        group="adapters",
        subsystem="hermes_adapter",
        status=STATUS_OK,
        detail="v3hermes plugin.yaml and entry point present",
        evidence=evidence,
    )


# 13. backlogs / spool_backlogs (j/pending_qa, j/pending_live_buffer, j/pending_session_summaries)
def _check_spool_backlogs(ctx: DoctorContext) -> DoctorCheckResult:
    base_path = ctx.resolve_base_path()

    qa_res = inspect_pending_qa_backlog(base_path, now_ts=ctx.now_ts)
    live_res = collect_live_pending_health(base_path, now_ts=ctx.now_ts)
    summary_res = _inspect_session_summary_spool(base_path, now_ts=ctx.now_ts)

    live_status = STATUS_OK
    if live_res.get("degraded"):
        live_status = STATUS_WARN
    elif live_res.get("pending_live_markers") is None:
        live_status = STATUS_WARN

    statuses = [qa_res["status"], live_status, summary_res["status"]]
    if STATUS_FAIL in statuses:
        status = STATUS_FAIL
    elif STATUS_WARN in statuses:
        status = STATUS_WARN
    else:
        status = STATUS_OK

    parts = [
        f"pending_qa={qa_res['status']}(total={qa_res['summary'].get('total', 0)})",
        f"pending_live_buffer={live_status}(markers={live_res.get('pending_live_markers')})",
        f"pending_session_summaries={summary_res['status']}(total={summary_res['summary'].get('total', 0)})",
    ]
    remediation = None
    if status != STATUS_OK:
        remediation = (
            "Inspect spool markers under j/pending_qa, j/pending_live_buffer, and "
            "j/pending_session_summaries, or run `hippocampus diagnose`."
        )

    return DoctorCheckResult(
        id="spool_backlogs",
        group="backlogs",
        subsystem="spool_backlogs",
        status=status,
        detail="; ".join(parts),
        evidence={
            "base_path": str(base_path),
            "pending_qa": qa_res["summary"],
            "pending_live_buffer": live_res,
            "pending_session_summaries": summary_res["summary"],
        },
        remediation=remediation,
    )


# 14. backlogs / db_backlogs (embedding_failures + derived_memory_invalidations)
def _check_db_backlogs(ctx: DoctorContext) -> DoctorCheckResult:
    conn, early = _db_skip_or_fail(ctx, "db_backlogs", "backlogs", "db_failure_backlogs")
    if early is not None:
        return early

    ef_info: dict[str, Any] = {"present": False}
    dmi_info: dict[str, Any] = {"present": False}
    ef_status = STATUS_OK
    dmi_status = STATUS_OK

    cur = conn.cursor()
    try:
        # embedding_failures (strictly read-only SELECT)
        try:
            cur.execute(
                "SELECT "
                "  COUNT(*) FILTER (WHERE resolved_at IS NULL) AS unresolved_total, "
                "  COUNT(*) FILTER (WHERE resolved_at IS NULL AND retryable = true) AS unresolved_retryable, "
                "  COUNT(*) FILTER (WHERE resolved_at IS NULL AND retryable = false) AS unresolved_non_retryable "
                "FROM public.embedding_failures"
            )
            row = cur.fetchone()
            unresolved_total = int(row[0] or 0) if row else 0
            unresolved_retryable = int(row[1] or 0) if row and len(row) > 1 else 0
            unresolved_non_retryable = int(row[2] or 0) if row and len(row) > 2 else 0
            ef_info = {
                "present": True,
                "unresolved_total": unresolved_total,
                "unresolved_retryable": unresolved_retryable,
                "unresolved_non_retryable": unresolved_non_retryable,
            }
            if unresolved_non_retryable > 0:
                ef_status = STATUS_FAIL
            elif unresolved_retryable > 0 or unresolved_total > 0:
                ef_status = STATUS_WARN
        except Exception as exc:
            _rollback_quietly(conn)
            ef_info = {"present": False, "error": sanitize_text(str(exc))}
            ef_status = STATUS_WARN

        # derived_memory_invalidations (strictly read-only SELECT)
        try:
            cur.execute(
                "SELECT state, COUNT(*) "
                "FROM public.derived_memory_invalidations "
                "WHERE resolved_at IS NULL "
                "GROUP BY state"
            )
            rows = cur.fetchall() or []
            by_state: dict[str, int] = {str(r[0]): int(r[1] or 0) for r in rows}
            unresolved_inv = by_state.get("unresolved", 0)
            pending_rebuild = by_state.get("pending_rebuild", 0)
            stale_inv = by_state.get("stale", 0)
            dmi_info = {
                "present": True,
                "by_state": by_state,
                "unresolved": unresolved_inv,
                "pending_rebuild": pending_rebuild,
                "stale": stale_inv,
            }
            if unresolved_inv > 0:
                dmi_status = STATUS_FAIL
            elif pending_rebuild > 0 or stale_inv > 0:
                dmi_status = STATUS_WARN
        except Exception as exc:
            _rollback_quietly(conn)
            dmi_info = {"present": False, "error": sanitize_text(str(exc))}
            dmi_status = STATUS_WARN
    finally:
        _close_quietly(cur)

    if STATUS_FAIL in (ef_status, dmi_status):
        status = STATUS_FAIL
    elif STATUS_WARN in (ef_status, dmi_status):
        status = STATUS_WARN
    else:
        status = STATUS_OK

    detail = (
        f"embedding_failures={ef_status}(unresolved={ef_info.get('unresolved_total', 'n/a')}); "
        f"derived_memory_invalidations={dmi_status}("
        f"stale={dmi_info.get('stale', 'n/a')}, "
        f"pending_rebuild={dmi_info.get('pending_rebuild', 'n/a')}, "
        f"unresolved={dmi_info.get('unresolved', 'n/a')})"
    )
    remediation = None
    if status != STATUS_OK:
        remediation = (
            "Review unresolved rows in public.embedding_failures and "
            "public.derived_memory_invalidations, or run `hippocampus diagnose`."
        )

    return DoctorCheckResult(
        id="db_backlogs",
        group="backlogs",
        subsystem="db_failure_backlogs",
        status=status,
        detail=detail,
        evidence={
            "embedding_failures": ef_info,
            "derived_memory_invalidations": dmi_info,
        },
        remediation=remediation,
    )


# 15a. runtime / runtime_integrity
def _check_runtime_integrity(ctx: DoctorContext) -> DoctorCheckResult:
    try:
        from .distribution_cli import _default_hermes_home
        from .runtime_integrity import approved_from_wheel, build_report
    except Exception as exc:
        return DoctorCheckResult(
            id="runtime_integrity",
            group="runtime",
            subsystem="runtime_integrity",
            status=STATUS_FAIL,
            detail=f"runtime_integrity module unavailable: {sanitize_text(str(exc))}",
            evidence={},
        )

    scope = "full" if ctx.runtime_deep else "critical"
    approved = None
    if ctx.wheel:
        try:
            approved = approved_from_wheel(ctx.wheel, tag=ctx.tag, scope=scope)
        except Exception as exc:
            return DoctorCheckResult(
                id="runtime_integrity",
                group="runtime",
                subsystem="runtime_integrity",
                status=STATUS_FAIL,
                detail=f"approved wheel unreadable: {sanitize_text(str(exc))}",
                evidence={"wheel": ctx.wheel},
            )

    hermes_home = _default_hermes_home()
    report = build_report(hermes_home=hermes_home, approved=approved, scope=scope)
    if report.severity == "error":
        status = STATUS_FAIL
    elif report.severity == "warn":
        status = STATUS_WARN
    else:
        status = STATUS_OK
    return DoctorCheckResult(
        id="runtime_integrity",
        group="runtime",
        subsystem="runtime_integrity",
        status=status,
        detail=f"{report.verdict}: {report.summary}",
        evidence=report.to_dict(),
    )


# 15b. runtime / packaged_resources
def _check_packaged_resources(ctx: DoctorContext) -> DoctorCheckResult:
    from .distribution_cli import _entry_point_presence, _package_sql

    sql_artifacts = (
        "alpha_bootstrap.sql",
        "explicit_memories.sql",
        "memory_relations.sql",
        "derived_memory_invalidations.sql",
        "assistant_deliveries.sql",
        "embedding_failures.sql",
        "qa_embedding_chunks.sql",
        "upgrade_v0_2.sql",
    )
    missing_sql: list[str] = []
    for name in sql_artifacts:
        try:
            _package_sql(name)
        except Exception:
            missing_sql.append(name)

    console_scripts = {
        name: _entry_point_presence("console_scripts", name)
        for name in ("hippocampus", "v3-core")
    }
    evidence = {
        "missing_sql": missing_sql,
        "console_scripts": console_scripts,
    }
    if missing_sql:
        return DoctorCheckResult(
            id="packaged_resources",
            group="runtime",
            subsystem="runtime_integrity",
            status=STATUS_FAIL,
            detail=f"missing packaged SQL artifacts: {', '.join(missing_sql)}",
            evidence=evidence,
            remediation="Reinstall v3-core from a complete wheel or source checkout.",
        )
    return DoctorCheckResult(
        id="packaged_resources",
        group="runtime",
        subsystem="runtime_integrity",
        status=STATUS_OK,
        detail=f"all {len(sql_artifacts)} packaged SQL artifacts present",
        evidence=evidence,
    )


# 16. providers / providers_config
def _check_providers_config(ctx: DoctorContext) -> DoctorCheckResult:
    if ctx.static:
        return DoctorCheckResult(
            id="providers_config",
            group="providers",
            subsystem="provider_configuration",
            status=STATUS_SKIP,
            detail="provider config check skipped (static mode)",
            evidence={"skipped_reason": "static mode"},
        )

    cfg_path, cfg_summary, cfg_parse_ok, cfg_parse_detail = ctx.get_config_summary()

    def _configured(section: str) -> str:
        if not isinstance(cfg_summary, dict):
            return "NOT CONFIGURED"
        node: Any = cfg_summary
        for part in section.split("."):
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                return "NOT CONFIGURED"
        return "CONFIGURED" if (isinstance(node, dict) and node) else "NOT CONFIGURED"

    providers = {
        "embedding": _configured("storage.embed"),
        "llm": _configured("llm"),
        "rerank": _configured("storage.rerank"),
    }
    evidence = {
        "config_path": cfg_path,
        "parsed": cfg_parse_ok,
        "detail": cfg_parse_detail,
        "providers": providers,
    }
    if cfg_parse_ok is False:
        return DoctorCheckResult(
            id="providers_config",
            group="providers",
            subsystem="provider_configuration",
            status=STATUS_WARN,
            detail=f"config not available: {cfg_parse_detail or 'not configured'}",
            evidence=evidence,
            remediation="Create or configure your v3-core config.yaml with provider settings.",
        )
    missing_core = [k for k in ("embedding", "llm") if providers[k] != "CONFIGURED"]
    if missing_core:
        return DoctorCheckResult(
            id="providers_config",
            group="providers",
            subsystem="provider_configuration",
            status=STATUS_WARN,
            detail=f"provider section(s) not configured: {', '.join(missing_core)}",
            evidence=evidence,
        )
    return DoctorCheckResult(
        id="providers_config",
        group="providers",
        subsystem="provider_configuration",
        status=STATUS_OK,
        detail=(
            f"providers: embedding={providers['embedding']}, "
            f"llm={providers['llm']}, rerank={providers['rerank']}"
        ),
        evidence=evidence,
    )


# ---------------------------------------------------------------------------
# Composable Registry
# ---------------------------------------------------------------------------


class DoctorRegistry:
    """Composable registry of read-only doctor checks grouped by subsystem."""

    def __init__(self, specs: Sequence[DoctorCheckSpec] = ()) -> None:
        self._specs: list[DoctorCheckSpec] = list(specs)

    def register(self, spec: DoctorCheckSpec) -> None:
        self._specs.append(spec)

    @property
    def checks(self) -> tuple[DoctorCheckSpec, ...]:
        return tuple(self._specs)

    @property
    def groups(self) -> tuple[str, ...]:
        seen: list[str] = []
        for s in self._specs:
            if s.group not in seen:
                seen.append(s.group)
        return tuple(seen)

    def select(self, groups: Sequence[str] | None = None) -> list[DoctorCheckSpec]:
        if groups is None:
            return list(self._specs)
        requested = [g.strip().lower() for g in groups if str(g).strip()]
        if not requested or "all" in requested:
            return list(self._specs)
        valid = set(self.groups)
        unknown = [g for g in requested if g not in valid]
        if unknown:
            raise ValueError(
                f"unknown doctor group(s): {', '.join(unknown)}; "
                f"valid groups: {', '.join(self.groups)}"
            )
        req_set = set(requested)
        return [s for s in self._specs if s.group in req_set]

    def run(
        self,
        ctx: DoctorContext,
        *,
        groups: Sequence[str] | None = None,
        mode: str = "unified",
    ) -> dict[str, Any]:
        """Execute selected read-only checks over a single shared context."""
        selected = self.select(groups)
        results: list[DoctorCheckResult] = []
        try:
            for spec in selected:
                t0 = time.monotonic()
                try:
                    res = spec.runner(ctx)
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    if res.duration_ms == 0 and elapsed_ms > 0:
                        res = DoctorCheckResult(
                            id=res.id,
                            group=res.group,
                            subsystem=res.subsystem,
                            status=res.status,
                            detail=res.detail,
                            evidence=res.evidence,
                            remediation=res.remediation,
                            duration_ms=elapsed_ms,
                        )
                except Exception as exc:
                    elapsed_ms = int((time.monotonic() - t0) * 1000)
                    res = DoctorCheckResult(
                        id=spec.id,
                        group=spec.group,
                        subsystem=spec.subsystem,
                        status=STATUS_FAIL,
                        detail=f"check failed unexpectedly: {sanitize_text(f'{type(exc).__name__}: {exc}')}",
                        evidence={"error_type": type(exc).__name__},
                        duration_ms=elapsed_ms,
                    )
                results.append(res)
        finally:
            ctx.close()

        summary = {
            STATUS_OK: 0,
            STATUS_WARN: 0,
            STATUS_FAIL: 0,
            STATUS_SKIP: 0,
            "total": len(results),
        }
        for r in results:
            summary[r.status] = summary.get(r.status, 0) + 1

        if summary[STATUS_FAIL] > 0:
            overall = STATUS_FAIL
            exit_code = 2
        elif summary[STATUS_WARN] > 0:
            overall = STATUS_WARN
            exit_code = 1
        else:
            overall = STATUS_OK
            exit_code = 0

        executed_groups: list[str] = []
        for s in selected:
            if s.group not in executed_groups:
                executed_groups.append(s.group)

        subsystems = sorted({r.subsystem for r in results})

        return {
            "schema_version": REPORT_SCHEMA_VERSION,
            "command": "doctor",
            "mode": mode,
            "status": overall,
            "exit_code": exit_code,
            "groups": executed_groups,
            "subsystems_checked": len(subsystems),
            "subsystems": subsystems,
            "summary": summary,
            "checks": [r.to_dict() for r in results],
        }


def build_default_registry() -> DoctorRegistry:
    """Construct the default composable doctor registry (16 subsystems, 9 groups)."""
    return DoctorRegistry(
        (
            # database (3 subsystems)
            DoctorCheckSpec(
                id="db_reachable",
                group="database",
                subsystem="db_reachability",
                description="Verify PostgreSQL reachability via SELECT 1.",
                runner=_check_db_reachable,
                requires_db=True,
            ),
            DoctorCheckSpec(
                id="pg_version",
                group="database",
                subsystem="pg_major_version",
                description="Verify PostgreSQL 16+ major version.",
                runner=_check_pg_version,
                requires_db=True,
            ),
            DoctorCheckSpec(
                id="pgvector_available",
                group="database",
                subsystem="pgvector_extension",
                description="Verify pgvector extension is installed.",
                runner=_check_pgvector,
                requires_db=True,
            ),
            # schema (2 subsystems)
            DoctorCheckSpec(
                id="schema_tables",
                group="schema",
                subsystem="schema_required_tables",
                description="Verify all required tables from schema_contract.load_contract().",
                runner=_check_schema_tables,
                requires_db=True,
            ),
            DoctorCheckSpec(
                id="schema_columns_and_ledger",
                group="schema",
                subsystem="schema_columns_ledger",
                description="Verify required columns and schema_versions ledger.",
                runner=_check_schema_columns_and_ledger,
                requires_db=True,
            ),
            # indexes (1 subsystem)
            DoctorCheckSpec(
                id="pg_indexes_valid",
                group="indexes",
                subsystem="pg_indexes_validity",
                description="Verify canonical & pgvector indexes and pg_index.indisvalid.",
                runner=_check_pg_indexes_valid,
                requires_db=True,
            ),
            # scope (2 subsystems)
            DoctorCheckSpec(
                id="scope_profiles",
                group="scope",
                subsystem="scope_profile_config",
                description="Audit multi-profile scope & shared-DB readiness.",
                runner=_check_scope_profiles,
                requires_db=False,
            ),
            DoctorCheckSpec(
                id="scope_tables",
                group="scope",
                subsystem="scope_db_columns",
                description="Verify scope columns on conversation_stream, qa_pairs, explicit_memories, session_checkpoints, and task_events.",
                runner=_check_scope_tables,
                requires_db=True,
            ),
            # bridge (2 subsystems)
            DoctorCheckSpec(
                id="bridge_capabilities",
                group="bridge",
                subsystem="http_bridge_surface",
                description="Verify v3core.serve transport guards and get_bridge_capabilities().",
                runner=_check_bridge_capabilities,
                requires_db=False,
            ),
            DoctorCheckSpec(
                id="mcp_http_auth",
                group="bridge",
                subsystem="mcp_http_auth",
                description="Verify v3core.mcp_http MCPTokenRegistry authentication config.",
                runner=_check_mcp_http_auth,
                requires_db=False,
            ),
            # adapters (2 subsystems)
            DoctorCheckSpec(
                id="host_adapters",
                group="adapters",
                subsystem="pi_dsh_adapters",
                description="Verify Pi and DSH adapter hippocampus.json configuration health.",
                runner=_check_host_adapters,
                requires_db=False,
            ),
            DoctorCheckSpec(
                id="hermes_adapter",
                group="adapters",
                subsystem="hermes_adapter",
                description="Verify v3hermes plugin.yaml, entry point, and HERMES_HOME.",
                runner=_check_hermes_adapter,
                requires_db=False,
            ),
            # backlogs (2 subsystems)
            DoctorCheckSpec(
                id="spool_backlogs",
                group="backlogs",
                subsystem="spool_backlogs",
                description="Inspect j/pending_qa, j/pending_live_buffer, and j/pending_session_summaries.",
                runner=_check_spool_backlogs,
                requires_db=False,
            ),
            DoctorCheckSpec(
                id="db_backlogs",
                group="backlogs",
                subsystem="db_failure_backlogs",
                description="Inspect embedding_failures and derived_memory_invalidations backlogs.",
                runner=_check_db_backlogs,
                requires_db=True,
            ),
            # runtime (2 subsystems -> total 17 checks covering 16+ subsystems; let's keep 16 distinct subsystems!)
            DoctorCheckSpec(
                id="runtime_integrity",
                group="runtime",
                subsystem="runtime_integrity",
                description="Verify live process v3core runtime integrity and packaged resources.",
                runner=_check_runtime_integrity,
                requires_db=False,
            ),
            DoctorCheckSpec(
                id="packaged_resources",
                group="runtime",
                subsystem="runtime_integrity",
                description="Verify packaged SQL artifacts and console_scripts entry points.",
                runner=_check_packaged_resources,
                requires_db=False,
            ),
            # providers (1 subsystem -> 16 distinct subsystems total!)
            DoctorCheckSpec(
                id="providers_config",
                group="providers",
                subsystem="provider_configuration",
                description="Verify embedding, llm, and rerank provider configuration status.",
                runner=_check_providers_config,
                requires_db=False,
            ),
        )
    )


def run_unified_doctor(
    *,
    groups: Sequence[str] | None = None,
    dsn: str | None = None,
    static: bool = False,
    profile: str | None = None,
    profile_dir: Path | None = None,
    profiles_dir: Path | None = None,
    timeout: float = 5.0,
    wheel: str | None = None,
    tag: str | None = None,
    runtime_deep: bool = False,
    mcp_tokens_file: str | None = None,
    pi_config_path: str | None = None,
    dsh_config_path: str | None = None,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    now_ts: float | None = None,
    registry: DoctorRegistry | None = None,
) -> dict[str, Any]:
    """Run the composable doctor registry for all groups or a selected subset."""
    reg = registry or build_default_registry()
    ctx = DoctorContext(
        dsn=dsn,
        static=static,
        profile=profile,
        profile_dir=profile_dir,
        profiles_dir=profiles_dir,
        timeout=timeout,
        wheel=wheel,
        tag=tag,
        runtime_deep=runtime_deep,
        mcp_tokens_file=mcp_tokens_file,
        pi_config_path=pi_config_path,
        dsh_config_path=dsh_config_path,
        cwd=cwd,
        env=env,
        now_ts=now_ts,
    )
    mode = "groups" if (groups and "all" not in [g.strip().lower() for g in groups]) else "unified"
    return reg.run(ctx, groups=groups, mode=mode)


__all__ = [
    "DOCTOR_GROUPS",
    "MIN_PG_MAJOR_VERSION",
    "SCOPED_TABLES",
    "STATUS_FAIL",
    "STATUS_OK",
    "STATUS_SKIP",
    "STATUS_WARN",
    "DoctorCheckResult",
    "DoctorCheckSpec",
    "DoctorContext",
    "DoctorRegistry",
    "build_default_registry",
    "inspect_pending_qa_backlog",
    "parse_pg_major_version",
    "probe_scope_tables",
    "run_unified_doctor",
]
