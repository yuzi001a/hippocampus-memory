# -*- coding: utf-8 -*-
"""Unit tests for the shared disposable-PG DSN resolver (tests/_pg_dsn.py)."""
from __future__ import annotations

import pytest

from _pg_dsn import (
    CI_PG_DSN_ENV,
    parse_pg_dsn,
    require_pg_test_dsn,
    resolve_pg_test_dsn,
    validate_disposable_pg_dsn,
)


def test_parse_pg_dsn_supports_libpq_and_uri_formats():
    libpq = "host=127.0.0.1 port=55432 dbname=v3test_isolated user=v3test password=pw"
    uri = "postgresql://v3test:pw@127.0.0.1:55432/v3test_isolated"

    p_libpq = parse_pg_dsn(libpq)
    p_uri = parse_pg_dsn(uri)

    for parsed in (p_libpq, p_uri):
        assert parsed["host"] == "127.0.0.1"
        assert parsed["port"] == "55432"
        assert parsed["dbname"] == "v3test_isolated"
        assert parsed["database"] == "v3test_isolated"
        assert parsed["user"] == "v3test"
        assert parsed["password"] == "pw"


def test_resolve_prefers_primary_env_over_ci_fallback(monkeypatch):
    monkeypatch.setenv("HP_FIX_PG_DSN", "postgresql://u:p@127.0.0.1:55444/local_fix")
    monkeypatch.setenv(CI_PG_DSN_ENV, "host=127.0.0.1 port=55432 dbname=v3test_isolated user=v3test password=pw")

    dsn, source_env, rejection, parsed = resolve_pg_test_dsn("HP_FIX_PG_DSN")
    assert source_env == "HP_FIX_PG_DSN"
    assert dsn == "postgresql://u:p@127.0.0.1:55444/local_fix"
    assert rejection == ""
    assert parsed["port"] == "55444"
    assert parsed["dbname"] == "local_fix"


def test_resolve_falls_back_to_ci_dsn_when_primary_unset(monkeypatch):
    monkeypatch.delenv("HIPPOCAMPUS_G6B_TEST_DSN", raising=False)
    monkeypatch.setenv(
        CI_PG_DSN_ENV,
        "host=127.0.0.1 port=55432 dbname=v3test_isolated user=v3test password=pw",
    )

    dsn, source_env, rejection, parsed = resolve_pg_test_dsn("HIPPOCAMPUS_G6B_TEST_DSN")
    assert source_env == CI_PG_DSN_ENV
    assert rejection == ""
    assert parsed["host"] == "127.0.0.1"
    assert parsed["port"] == "55432"
    assert parsed["dbname"] == "v3test_isolated"


def test_resolve_returns_empty_when_neither_env_set(monkeypatch):
    monkeypatch.delenv("HIPPOCAMPUS_RELIABILITY_TEST_DSN", raising=False)
    monkeypatch.delenv(CI_PG_DSN_ENV, raising=False)

    dsn, source_env, rejection, parsed = resolve_pg_test_dsn("HIPPOCAMPUS_RELIABILITY_TEST_DSN")
    assert dsn == ""
    assert source_env == ""
    assert rejection == ""
    assert parsed == {}


@pytest.mark.parametrize(
    "dsn,expect_ok,why",
    [
        ("host=127.0.0.1 port=55432 dbname=v3test_isolated user=v3test", True, "loopback ipv4"),
        ("postgresql://u:p@localhost:55432/v3test_isolated", True, "loopback localhost"),
        ("postgresql://u:p@[::1]:55432/v3test_isolated", True, "loopback ipv6"),
        ("host=127.0.0.1 port=5433 dbname=v3test_isolated user=v3test", False, "production port 5433"),
        ("postgresql://u:p@127.0.0.1:5433/v3test_isolated", False, "production port 5433 uri"),
        ("host=10.0.0.5 port=55432 dbname=v3test_isolated user=v3test", False, "non-loopback ip"),
        ("postgresql://u:p@db.example.com:55432/v3test_isolated", False, "remote hostname"),
        ("port=55432 dbname=v3test_isolated user=v3test", False, "missing host"),
        ("host=127.0.0.1 port=55432 dbname=v3embeddings user=v3test", False, "production dbname"),
    ],
)
def test_validate_disposable_pg_dsn_guards(dsn, expect_ok, why):
    ok, reason, _parsed = validate_disposable_pg_dsn(dsn)
    assert ok is expect_ok, f"{why}: reason={reason!r}"


def test_validate_enforces_allowed_databases_and_prefix():
    ok, _, _ = validate_disposable_pg_dsn(
        "postgresql://u:p@127.0.0.1:55432/f2src",
        allowed_databases=frozenset({"f2src", "f2e2e"}),
    )
    assert ok is True

    ok, reason, _ = validate_disposable_pg_dsn(
        "postgresql://u:p@127.0.0.1:55432/v3test_isolated",
        allowed_databases=frozenset({"f2src", "f2e2e"}),
    )
    assert ok is False
    assert "allowed databases" in reason

    ok, _, _ = validate_disposable_pg_dsn(
        "postgresql://u:p@127.0.0.1:55432/hpmig_ci",
        required_db_prefix="hpmig",
    )
    assert ok is True

    ok, reason, _ = validate_disposable_pg_dsn(
        "postgresql://u:p@127.0.0.1:55432/v3test_isolated",
        required_db_prefix="hpmig",
    )
    assert ok is False
    assert "hpmig" in reason


def test_require_pg_test_dsn_skips_when_unset_or_unsafe(monkeypatch):
    monkeypatch.delenv("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", raising=False)
    monkeypatch.delenv(CI_PG_DSN_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception):
        require_pg_test_dsn("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", allow_module_level=False)

    monkeypatch.setenv(CI_PG_DSN_ENV, "host=127.0.0.1 port=5433 dbname=v3test_isolated")
    with pytest.raises(pytest.skip.Exception, match="5433"):
        require_pg_test_dsn("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", allow_module_level=False)
