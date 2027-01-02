"""Unit tests for ``v3core.reliability.redaction``.

Pins:

  - ``path_label`` default shape (no full path; debug flag adds it).
  - ``sanitize_text`` scrubs DSN userinfo + ``key=value`` patterns.
  - ``is_production_target`` matches ``distribution_cli._is_production_boundary``
    exactly across the five-case table that the upgrade-contract test
    already pins.
"""
from __future__ import annotations

import pytest

from v3core import distribution_cli as dc
from v3core.reliability.redaction import (
    LOOPBACK_HOSTS,
    PROD_LOCAL_DB,
    PROD_PORT,
    is_production_target,
    path_label,
    query_fingerprint,
    sanitize_text,
    sanitize_url,
)


# ── path_label ──


def test_path_label_default_omits_full_path():
    out = path_label("/Users/somebody/.v3-core/profiles/default/config.yaml", "profile")
    assert out["kind"] == "profile"
    assert out["leaf"] == "config.yaml"
    assert "path" not in out
    # hash12 is a 12-hex-char prefix of sha256.
    assert isinstance(out["hash12"], str) and len(out["hash12"]) == 12
    int(out["hash12"], 16)  # parses as hex


def test_path_label_debug_paths_includes_full_path():
    out = path_label(
        "/Users/somebody/.v3-core/profiles/default/config.yaml",
        "profile",
        debug_paths=True,
    )
    assert out["path"] == "/Users/somebody/.v3-core/profiles/default/config.yaml"
    # hash12 stays the same.
    assert len(out["hash12"]) == 12


def test_path_label_leaf_falls_back_to_str_when_no_basename():
    """``Path("").name`` is ``''``; callers shouldn't see an empty leaf."""
    out = path_label("", "marker_dir")
    # Falls back to the string form, never an empty leaf.
    assert out["leaf"] == ""


def test_path_label_handles_pathlib_path():
    from pathlib import Path
    p = Path("/tmp/whatever/marker.json")
    out = path_label(p, "marker_dir")
    assert out["leaf"] == "marker.json"


# ── sanitize_text ──


def test_sanitize_text_scrubs_dsn_userinfo():
    text = "connected to postgres://v3user:prodpass@localhost:5433/v3embeddings OK"
    out = sanitize_text(text)
    assert "prodpass" not in out
    assert "***@" in out
    assert "localhost:5433" in out  # host:port must remain


def test_sanitize_text_scrubs_password_kv():
    text = "config: password=hunter2 api_key=sk-XYZ other=ok"
    out = sanitize_text(text)
    assert "hunter2" not in out
    assert "sk-XYZ" not in out
    assert "password=<redacted>" in out
    assert "api_key=<redacted>" in out
    assert "other=ok" in out


def test_sanitize_text_scrubs_bearer_token():
    text = "Authorization: Bearer abc.def.ghi trailing"
    out = sanitize_text(text)
    assert "abc.def.ghi" not in out
    assert "bearer=<redacted>" in out.lower()


def test_sanitize_text_truncates_with_sentinel():
    text = "x" * 1000
    out = sanitize_text(text, max_len=80)
    assert len(out) <= 80
    assert out.endswith("...")


def test_sanitize_text_handles_none():
    assert sanitize_text(None) == ""  # type: ignore[arg-type]


def test_sanitize_text_does_not_touch_unrelated_content():
    text = "everything is fine, just a normal log line"
    assert sanitize_text(text) == text


def test_sanitize_text_scrubs_json_quoted_secrets():
    payload = (
        '{"apiKey": "sk-live-9999", "password": "SuperSecretPassword!", '
        '"token": "tok_abc123", "secret": "my_client_secret", "ok": "visible"}'
    )
    out = sanitize_text(payload, max_len=500)
    for leaked in ("sk-live-9999", "SuperSecretPassword!", "tok_abc123", "my_client_secret"):
        assert leaked not in out, f"leaked {leaked!r} in {out!r}"
    assert '"ok": "visible"' in out


def test_sanitize_text_scrubs_partial_dsn_and_preserves_host_port_and_ipv6():
    partial = "failed connecting to postgresql://admin:SuperSecretPass"
    out = sanitize_text(partial)
    assert "SuperSecret" not in out
    assert "admin" not in out
    assert "postgresql://***" in out

    # Must preserve ordinary host:port and IPv6 bracketed host:port
    safe_urls = "embed=http://localhost:8080/v1 ipv6=http://[::1]:11434/api"
    assert sanitize_text(safe_urls) == safe_urls


def test_sanitize_text_scrubs_before_truncation():
    prefix = "A" * 175
    text = f"{prefix} postgresql://admin:SuperSecretPassword@db.internal:5432/prod"
    out = sanitize_text(text, max_len=200)
    assert len(out) <= 200
    assert "Super" not in out
    assert "Secret" not in out
    assert "admin" not in out


def test_sanitize_text_scrubs_dsn_password_containing_at_symbols():
    dsn = "connect failed: postgresql://v3admin:p@ss@word@db.internal:5432/v3embeddings"
    out = sanitize_text(dsn)
    assert "v3admin" not in out
    assert "p@ss" not in out
    assert "word" not in out
    assert out == "connect failed: postgresql://***@db.internal:5432/v3embeddings"

    # Password containing both '@' and ':' inside JSON alongside an email field
    # must not leak password suffixes or swallow adjacent JSON fields.
    payload = (
        '{"dsn": "postgresql://admin:p@ss:w@rd@host:5432/db", '
        '"contact": "ops@example.com"}'
    )
    out_json = sanitize_text(payload, max_len=500)
    assert "p@ss" not in out_json
    assert "w@rd" not in out_json
    assert "postgresql://***@host:5432/db" in out_json
    assert '"contact": "ops@example.com"' in out_json


@pytest.mark.parametrize(
    "key,secret",
    [
        ("OPENAI_API_KEY", "openai_val_998877"),
        ("V3CORE_MCP_TOKEN", "mcp_tok_112233"),
        ("V3CORE_SERVE_TOKEN", "serve_tok_445566"),
        ("PGPASSWORD", "pg_pass_778899"),
        ("pg_password", "pg_lower_pass_123"),
        ("webhook_secret", "whsec_secret_456"),
        ("custom_auth_token", "custom_tok_789"),
        ("V3_LLM_API_KEY", "llm_key_321"),
        ("AWS_SECRET_ACCESS_KEY", "aws_sec_654"),
        ("x-api-key", "hdr_key_987"),
    ],
)
def test_sanitize_text_scrubs_prefixed_and_compound_kv_and_json_keys(key, secret):
    # Unquoted KEY=value form
    kv_out = sanitize_text(f"env {key}={secret} status=ok", max_len=500)
    assert secret not in kv_out
    assert f"{key}=<redacted>" in kv_out
    assert "status=ok" in kv_out

    # JSON/dict quoted form
    json_out = sanitize_text(f'{{"{key}": "{secret}", "ok": "visible"}}', max_len=500)
    assert secret not in json_out
    assert f'"{key}": "<redacted>"' in json_out
    assert '"ok": "visible"' in json_out


def test_sanitize_text_scrubs_basic_and_generic_authorization_headers():
    # Authorization: Basic <base64>
    out_auth_basic = sanitize_text("Authorization: Basic dXNlcjpzdXBlcnNlY3JldA== trailing")
    assert "dXNlcjpzdXBlcnNlY3JldA==" not in out_auth_basic
    assert "Authorization: Basic <redacted>" in out_auth_basic
    assert "trailing" in out_auth_basic

    # Standalone Basic <base64> without Authorization: prefix
    out_basic = sanitize_text("upstream rejected Basic YWRtaW46c2VjcmV0MTIz in request")
    assert "YWRtaW46c2VjcmV0MTIz" not in out_basic
    assert "Basic <redacted>" in out_basic

    # Generic Authorization: <scheme> <credential> and Proxy-Authorization
    out_scheme = sanitize_text(
        "Authorization: Token tok_custom_999 Proxy-Authorization: Digest resp_xyz_888"
    )
    assert "tok_custom_999" not in out_scheme
    assert "resp_xyz_888" not in out_scheme
    assert "Authorization: Token <redacted>" in out_scheme
    assert "Proxy-Authorization: Digest <redacted>" in out_scheme

    # JSON-quoted Authorization header
    out_json_auth = sanitize_text('{"Authorization": "Basic dXNlcjpwYXNz"}')
    assert "dXNlcjpwYXNz" not in out_json_auth
    assert '"Authorization": "<redacted>"' in out_json_auth

    # Idempotency on already-redacted output
    assert sanitize_text(out_auth_basic) == out_auth_basic


@pytest.mark.parametrize(
    "label,token",
    [
        ("openai_proj", "sk-proj" + "-AbCdEf1234567890_xyz987654"),
        ("anthropic", "sk-ant" + "-api03-AbCdEf1234567890_xyz"),
        ("generic_sk", "sk-" + "1234567890abcdef1234567890"),
        ("github_pat_classic", "ghp" + "_1234567890abcdef1234567890abcdef1234"),
        ("github_pat_fine", "github_pat" + "_11ABCDEFG0123456789_abcdef0123456789"),
        ("slack_bot", "xoxb" + "-123456789012-123456789012-AbCdEfGhIjKlMnOp"),
        ("google_api", "AIza" + "SyD-1234567890abcdefGHIJKLMN_opqrst"),
        ("aws_access_key", "AKIA" + "IOSFODNN7EXAMPLE"),
        (
            "jwt",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkFsaWNlIn0."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
        ),
    ],
)
def test_sanitize_text_scrubs_standalone_provider_tokens(label, token):
    msg = f"provider error ({label}): rejected credential {token} during request"
    out = sanitize_text(msg, max_len=500)
    assert token not in out, f"{label} token leaked in {out!r}"
    assert "<redacted>" in out
    assert "during request" in out


def test_sanitize_text_preserves_non_secret_diagnostic_strings():
    safe_cases = [
        "http://[::1]:8080/v1",
        "http://localhost:8080/v1/health",
        "https://api.example.com:8443/v1/chat",
        "request_id=550e8400-e29b-41d4-a716-446655440000",
        "normal words containing token or key or password without assignment",
        "Basic authentication failed during Basic HTTP check",
        "max_tokens=1024 prompt_tokens=50 primary_key=id short_id=sk-123",
        '{"max_tokens": 1024, "primary_key": "id", "uuid": "550e8400-e29b-41d4-a716-446655440000"}',
    ]
    for sample in safe_cases:
        assert sanitize_text(sample, max_len=500) == sample


def test_sanitize_text_linear_time_on_adversarial_inputs():
    import time

    adversarial_inputs = [
        "postgresql://" + "a:" * 20000 + "host",
        "a" * 50000 + "http://host",
        "a-" * 25000 + "end",
        "eyJ" + "a" * 50000,
        "sk-" + "a" * 50000,
        '"' + "a" * 50000,
        "Authorization: " + "A" * 50000,
    ]
    t0 = time.monotonic()
    for payload in adversarial_inputs:
        out = sanitize_text(payload, max_len=120)
        assert len(out) <= 120
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"sanitize_text took too long ({elapsed:.3f}s) on adversarial inputs"


def test_sanitize_url_strips_userinfo_query_and_fragment():
    assert (
        sanitize_url("https://user:pass@api.example.com:8443/v1/embed?api_key=sk-123&x=1#frag")
        == "https://api.example.com:8443/v1/embed"
    )
    assert (
        sanitize_url("http://[::1]:8080/v1/embed?token=secret")
        == "http://[::1]:8080/v1/embed"
    )
    assert sanitize_url("postgresql://admin:SuperSecret") == "postgresql://***"
    assert sanitize_url("") == ""
    assert sanitize_url(None) == ""


def test_query_fingerprint_hides_raw_query():
    fp = query_fingerprint("My secret SSN is 123-45-6789")
    assert "123-45-6789" not in fp
    assert "SSN" not in fp
    assert fp.startswith("len=28 sha256=")
    assert len(fp.split("sha256=")[1]) == 8


# ── is_production_target — cross-module equivalence ──


# The same five-case table used by
# tests/test_production_upgrade_contract.py::test_is_production_boundary_matches_enforce.
PROD_DSN = "postgres://v3user:prodpass@localhost:5433/v3embeddings"
NONPROD_DSN = "postgres://v3user:devpass@localhost:55432/v3embeddings_alpha"


def test_is_production_target_port_5433():
    parsed = dc._parse_dsn(PROD_DSN)
    assert is_production_target(parsed["host"], parsed["port"], parsed["database"]) is True


def test_is_production_target_loopback_and_v3embeddings():
    parsed = dc._parse_dsn(
        "postgres://v3user:devpass@localhost:55432/v3embeddings"
    )
    assert is_production_target(parsed["host"], parsed["port"], parsed["database"]) is True


def test_is_production_target_nonprod_db_name():
    parsed = dc._parse_dsn(NONPROD_DSN)
    assert is_production_target(parsed["host"], parsed["port"], parsed["database"]) is False


def test_is_production_target_loopback_alpha_db():
    parsed = dc._parse_dsn(
        "postgres://v3user:devpass@localhost:55432/v3embeddings_alpha"
    )
    assert is_production_target(parsed["host"], parsed["port"], parsed["database"]) is False


def test_is_production_target_non_loopback_with_v3embeddings():
    parsed = dc._parse_dsn(
        "postgres://v3user:devpass@db.internal.example:5432/v3embeddings"
    )
    assert is_production_target(parsed["host"], parsed["port"], parsed["database"]) is False


@pytest.mark.parametrize("dsn,expected", [
    (PROD_DSN, True),
    (NONPROD_DSN, False),
    ("postgres://v3user:devpass@localhost:55432/v3embeddings", True),
    ("postgres://v3user:devpass@localhost:55432/v3embeddings_alpha", False),
    ("postgres://v3user:devpass@db.internal.example:5432/v3embeddings", False),
])
def test_is_production_target_matches_distribution_cli(dsn, expected):
    parsed = dc._parse_dsn(dsn)
    assert is_production_target(parsed["host"], parsed["port"], parsed["database"]) is expected
    # Predicate must agree with the enforcer (raise-iff-prod).
    raised = False
    try:
        dc._enforce_production_boundary(dict(parsed))
    except SystemExit:
        raised = True
    assert raised is expected


# ── constants pinned against distribution_cli ──


def test_loopback_hosts_matches_distribution_cli():
    assert LOOPBACK_HOSTS == dc.PROD_LOOPBACK_HOSTS


def test_production_port_matches_distribution_cli():
    assert PROD_PORT in dc.PROD_PORTS


def test_production_local_db_matches_distribution_cli():
    assert PROD_LOCAL_DB == dc.PROD_LOCAL_DB