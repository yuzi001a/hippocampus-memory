# -*- coding: utf-8 -*-
"""Shared disposable-PostgreSQL DSN resolution and safety guards for v3-core tests.

Each real-PostgreSQL test suite keeps its legacy per-suite environment variable
(e.g. ``HIPPOCAMPUS_TOPIC_V2_TEST_DSN``, ``HIPPOCAMPUS_G6B_TEST_DSN``,
``HP_FIX_PG_DSN``, ``HIPPOCAMPUS_RELIABILITY_TEST_DSN``, ``F2_PG_DSN``) as the
primary lookup, and falls back to the unified ``HIPPOCAMPUS_CI_PG_DSN`` when
the per-suite variable is unset.

Safety guards are ALWAYS enforced before any test connects:
  - host must be a loopback address (127.0.0.1, ::1, localhost, localhost.localdomain)
  - port must never be 5433 (the production PostgreSQL port)
  - database must not be ``v3embeddings`` (the production database name)
  - optional per-suite allowlist (``allowed_databases``) or prefix
    (``required_db_prefix``) guards for destructive suites (F2 / schema upgrade)
"""
from __future__ import annotations

import os
from urllib.parse import unquote, urlparse

import pytest

CI_PG_DSN_ENV = "HIPPOCAMPUS_CI_PG_DSN"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "localhost.localdomain"})
PRODUCTION_PORT = "5433"
PRODUCTION_DB = "v3embeddings"


def parse_pg_dsn(dsn: str) -> dict[str, str]:
    """Parse either a PostgreSQL URI or libpq key=value DSN into a string dict."""
    raw = (dsn or "").strip()
    if not raw:
        return {}

    parsed: dict[str, str] = {}
    try:
        from psycopg2.extensions import parse_dsn as _pg_parse_dsn

        pg_parsed = _pg_parse_dsn(raw)
        if isinstance(pg_parsed, dict):
            parsed = {str(k): str(v) for k, v in pg_parsed.items() if v is not None}
    except Exception:
        parsed = {}

    if not parsed:
        if "://" in raw:
            u = urlparse(raw)
            if u.hostname:
                parsed["host"] = u.hostname
            if u.port is not None:
                parsed["port"] = str(u.port)
            db = (u.path or "").lstrip("/")
            if db:
                parsed["dbname"] = db
            if u.username is not None:
                parsed["user"] = unquote(u.username)
            if u.password is not None:
                parsed["password"] = unquote(u.password)
        else:
            for tok in raw.split():
                if "=" in tok:
                    k, _, v = tok.partition("=")
                    parsed[k.strip()] = v.strip().strip("'\"")

    # Normalize dbname / database aliases so callers can read either key.
    db_val = parsed.get("dbname") or parsed.get("database") or ""
    if db_val:
        parsed["dbname"] = db_val
        parsed["database"] = db_val
    return parsed


def validate_disposable_pg_dsn(
    dsn: str,
    *,
    env_label: str = CI_PG_DSN_ENV,
    forbid_production_db: bool = True,
    allowed_databases: frozenset[str] | None = None,
    required_db_prefix: str | None = None,
) -> tuple[bool, str, dict[str, str]]:
    """Validate that *dsn* points at a safe, loopback, non-production database.

    Returns ``(is_valid, rejection_reason, parsed_dict)``.
    """
    raw = (dsn or "").strip()
    if not raw:
        return False, f"{env_label} is not set", {}

    parsed = parse_pg_dsn(raw)
    host = parsed.get("host", "").strip()
    port = parsed.get("port", "").strip()
    dbname = parsed.get("dbname", "").strip()

    if not host or host.lower() not in LOOPBACK_HOSTS:
        return (
            False,
            f"{env_label} host={host!r} is not loopback (allowed: {sorted(LOOPBACK_HOSTS)})",
            parsed,
        )
    if port == PRODUCTION_PORT:
        return (
            False,
            f"{env_label} targets production port {PRODUCTION_PORT}; refusing to run",
            parsed,
        )
    if forbid_production_db and dbname == PRODUCTION_DB:
        return (
            False,
            f"{env_label} targets production database {PRODUCTION_DB!r}; refusing to run",
            parsed,
        )
    if allowed_databases is not None and dbname not in allowed_databases:
        return (
            False,
            f"{env_label} database {dbname!r} is not in allowed databases {sorted(allowed_databases)}",
            parsed,
        )
    if required_db_prefix is not None and not dbname.startswith(required_db_prefix):
        return (
            False,
            f"{env_label} database {dbname!r} does not start with required prefix {required_db_prefix!r}",
            parsed,
        )
    return True, "", parsed


def resolve_pg_test_dsn(
    primary_env: str,
    *,
    fallback_env: str | None = CI_PG_DSN_ENV,
    forbid_production_db: bool = True,
    allowed_databases: frozenset[str] | None = None,
    required_db_prefix: str | None = None,
) -> tuple[str, str, str, dict[str, str]]:
    """Resolve *primary_env* first, falling back to *fallback_env*.

    Returns ``(dsn, source_env, rejection_reason, parsed_dict)``.
    When neither variable is set, returns ``("", "", "", {})``.
    """
    primary_val = os.environ.get(primary_env, "").strip()
    if primary_val:
        source_env = primary_env
        dsn = primary_val
    elif fallback_env:
        fallback_val = os.environ.get(fallback_env, "").strip()
        if fallback_val:
            source_env = fallback_env
            dsn = fallback_val
        else:
            return "", "", "", {}
    else:
        return "", "", "", {}

    ok, reason, parsed = validate_disposable_pg_dsn(
        dsn,
        env_label=source_env,
        forbid_production_db=forbid_production_db,
        allowed_databases=allowed_databases,
        required_db_prefix=required_db_prefix,
    )
    return dsn, source_env, ("" if ok else reason), parsed


def require_pg_test_dsn(
    primary_env: str,
    *,
    allow_module_level: bool = True,
    fallback_env: str | None = CI_PG_DSN_ENV,
    forbid_production_db: bool = True,
    allowed_databases: frozenset[str] | None = None,
    required_db_prefix: str | None = None,
    skip_context: str = "opt-in disposable-PG integration test",
) -> tuple[str, dict[str, str]]:
    """Resolve and validate a disposable PG DSN or skip cleanly."""
    dsn, source_env, rejection, parsed = resolve_pg_test_dsn(
        primary_env,
        fallback_env=fallback_env,
        forbid_production_db=forbid_production_db,
        allowed_databases=allowed_databases,
        required_db_prefix=required_db_prefix,
    )
    if not dsn:
        env_hint = f"{primary_env} (or {fallback_env})" if fallback_env else primary_env
        pytest.skip(
            f"{env_hint} not set — {skip_context} skipped",
            allow_module_level=allow_module_level,
        )
    if rejection:
        pytest.skip(
            f"{source_env} rejected by safety gate: {rejection}",
            allow_module_level=allow_module_level,
        )
    return dsn, parsed
