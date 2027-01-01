"""Secret / path redaction for the Hippocampus reliability layer.

Three primitives, used by every emitter:

  - ``path_label`` — collapse a filesystem path into a safe ``kind/leaf/hash12``
    triple. Full path only emitted under explicit ``debug_paths=True``.
  - ``sanitize_text`` — scrub DSN credentials and common ``key=value`` /
    bearer-token patterns from arbitrary text (logs, error messages,
    SQL bodies, ...).
  - ``is_production_target`` — predicate that mirrors
    ``distribution_cli._is_production_boundary`` exactly. The two rules are
    OR-ed: port ``5433``, *or* loopback host + database ``v3embeddings``.
    A cross-module test pins the equivalence so the upgrade CLI and the
    health CLI never disagree about whether a target is "production".

Why a *predicate* and not a reuse of ``distribution_cli._is_production_boundary``?
The dispatch explicitly says "不要 import distribution_cli" — coupling the
health module to the upgrade CLI's *implementation* would also couple it to
the upgrade CLI's *enforce* side effect (which raises SystemExit). This
file re-implements the predicate in 8 lines; the cross-module test ensures
both files agree.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit


# Path labels.

# Loopback host names — kept in sync with distribution_cli.PROD_LOOPBACK_HOSTS
# (pinned by a cross-module test).
LOOPBACK_HOSTS: frozenset[str] = frozenset(
    {"localhost", "127.0.0.1", "::1", "0:0:0:0:0:0:0:1"}
)

# Production port — also pinned against distribution_cli.PROD_PORTS = {5433}.
PROD_PORT: int = 5433

# Canonical production database name on loopback hosts.
PROD_LOCAL_DB: str = "v3embeddings"


def path_label(path: str | Path, kind: str, *, debug_paths: bool = False) -> dict[str, Any]:
    """Redact a filesystem path into a safe label triple.

    Default output::

        {"kind": kind, "leaf": "<basename>", "hash12": sha256(str(path))[:12]}

    ``debug_paths=True`` adds a ``"path"`` field with the raw string,
    only enabled when the operator passes an explicit flag.
    """
    p = Path(path)
    out: dict[str, Any] = {
        "kind": kind,
        "leaf": p.name or str(path),
        "hash12": hashlib.sha256(str(path).encode("utf-8", errors="replace")).hexdigest()[:12],
    }
    if debug_paths:
        out["path"] = str(path)
    return out


# Text sanitization.

# DSN userinfo:  scheme://user:password@host  ->  scheme://***@host
_DSN_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://)[^/@\s]+:[^/@\s]*@")

# Partial DSN userinfo without '@' (e.g. already truncated before '@'):
# scheme://user:partial_pass  ->  scheme://***
# Preserves valid host:port (1-5 digit port followed by '/', boundary, or EOL)
# and bracketed IPv6 hosts such as http://[::1]:8080/v1.
_DSN_PARTIAL_USERINFO_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.\-]*://)[^/@\s\[]+:(?![0-9]{1,5}(?:[/\s,;'\"\)\]}]|$))[^/@\s]+"
)

# Common credential key names (unquoted and JSON/dict quoted forms).
_SECRET_KEY_PATTERN = (
    r"password|passwd|pwd|api[_-]?key|access[_-]?token|auth[_-]?token|"
    r"refresh[_-]?token|client[_-]?secret|api[_-]?secret|secret(?:[_-]?key)?|token"
)

# JSON / Python-dict quoted keys: "apiKey": "sk-...", 'password': '...',
# including truncated quoted values missing their closing quote.
_JSON_KV_RE = re.compile(
    rf"""(?i)(["'])({_SECRET_KEY_PATTERN})\1\s*[:=]\s*"""
    r"""(?:(["'])(?:\\.|(?!\3).)*(?:\3|$)|([^\s,;'"{}\[\]&)]+))"""
)

# Unquoted key=value / key: value forms (URL / config / error text).
_KV_RE = re.compile(
    rf"""(?i)\b({_SECRET_KEY_PATTERN})\b\s*[:=]\s*"""
    r"""(?:(["'])(?:\\.|(?!\2).)*(?:\2|$)|([^\s,;'\"&)]+))"""
)

# HTTP Authorization header style: Bearer <token>
_BEARER_RE = re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._\-+/=]+)")


def sanitize_text(text: str, max_len: int = 240) -> str:
    """Scrub DSN userinfo (full or partial), bearer tokens, and secret key/value
    patterns (both unquoted and JSON-quoted).

    Always scrubs the full input string before truncating to ``max_len``
    (default 240 chars). Trailing ``...`` sentinel is appended to mark
    truncation when ``max_len > 3``.
    """
    if text is None:
        return ""
    s = str(text)
    s = _DSN_USERINFO_RE.sub(r"\1***@", s)
    s = _DSN_PARTIAL_USERINFO_RE.sub(r"\1***", s)
    s = _JSON_KV_RE.sub(r"\1\2\1: \1<redacted>\1", s)
    s = _BEARER_RE.sub(r"bearer=<redacted>", s)
    s = _KV_RE.sub(r"\1=<redacted>", s)
    if max_len is not None and len(s) > max_len:
        if max_len <= 3:
            s = s[: max(0, max_len)]
        else:
            s = s[: max_len - 3] + "..."
    return s


def sanitize_url(url: str | None) -> str:
    """Remove userinfo, query parameters, and fragments from a URL.

    Uses only ``urllib.parse`` from the Python standard library. Preserves
    scheme, host, port, and path. Handles partial/malformed credential URLs
    fail-closed without leaking secrets.
    """
    if url is None:
        return ""
    raw = str(url).strip()
    if not raw:
        return ""
    try:
        parsed = urlsplit(raw)
    except ValueError:
        base = raw.split("?", 1)[0].split("#", 1)[0]
        return sanitize_text(base, max_len=len(base) + 32)

    if parsed.scheme and parsed.netloc:
        netloc = parsed.netloc
        if "@" in netloc:
            netloc = netloc.rsplit("@", 1)[1]
        elif ":" in netloc and not netloc.startswith("["):
            # Guard against partial DSN like postgresql://user:secret_pass
            _, maybe_port = netloc.rsplit(":", 1)
            if not (maybe_port.isdigit() and 1 <= int(maybe_port) <= 65535):
                netloc = "***"
        return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))

    # Schemeless URL or bare path (e.g. "user:pass@host/v1?api_key=x")
    path = parsed.path
    if "@" in path:
        head, sep, tail = path.partition("/")
        if "@" in head:
            head = head.rsplit("@", 1)[1]
            path = f"{head}{sep}{tail}" if sep else head
    cleaned = urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
    return sanitize_text(cleaned, max_len=max(240, len(cleaned) + 32))


def query_fingerprint(query: str | None) -> str:
    """Return a PII-free ``len=<n> sha256=<8-hex>`` summary for query logging."""
    s = "" if query is None else str(query)
    digest = hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"len={len(s)} sha256={digest}"


# Production-target predicate.


def is_production_target(host: Any, port: Any, database: Any) -> bool:
    """Return ``True`` if ``(host, port, database)`` describes a production
    target under the same two rules as ``distribution_cli._is_production_boundary``:

      1. ``int(port) == 5433`` — production port, regardless of host.
      2. ``host.lower().strip("[]")`` is one of ``loopback_hosts`` AND
         ``database == "v3embeddings"`` — loopback + canonical prod DB.

    Cross-module equivalence is pinned by ``test_redaction_is_production_*``
    in ``tests/test_reliability_redaction.py`` (the five case table from
    ``test_production_upgrade_contract.test_is_production_boundary_matches_enforce``).
    """
    try:
        p = int(port) if port is not None else 0
    except (TypeError, ValueError):
        p = 0
    if p == PROD_PORT:
        return True
    h = str(host or "").lower().strip("[]")
    d = str(database or "")
    if h in LOOPBACK_HOSTS and d == PROD_LOCAL_DB:
        return True
    return False


__all__ = [
    "LOOPBACK_HOSTS",
    "PROD_PORT",
    "PROD_LOCAL_DB",
    "path_label",
    "query_fingerprint",
    "sanitize_text",
    "sanitize_url",
    "is_production_target",
]