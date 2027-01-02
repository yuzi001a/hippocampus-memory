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
import logging
import re
import sys
import traceback
from collections.abc import Mapping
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
# Scheme length is bounded and username stops deterministically at the first ':'
# (linear time); password matches greedily up to the final '@' before the
# host/port so passwords containing '@' or ':' are masked completely without
# crossing token boundaries.
_DSN_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]{0,31}://)[^/:@\s]+:[^\s/'\"]*@")

# Partial DSN userinfo without '@' (e.g. already truncated before '@'):
# scheme://user:partial_pass  ->  scheme://***
# Preserves valid host:port (1-5 digit port followed by '/', boundary, or EOL)
# and bracketed IPv6 hosts such as http://[::1]:8080/v1.
_DSN_PARTIAL_USERINFO_RE = re.compile(
    r"([a-zA-Z][a-zA-Z0-9+.\-]{0,31}://)[^/:@\s\[]+:(?![0-9]{1,5}(?:[/\s,;'\"\)\]}]|$))[^/@\s]+"
)

# Common credential key suffixes and optional compound/prefixed identifiers
# (e.g. OPENAI_API_KEY, V3CORE_MCP_TOKEN, V3CORE_SERVE_TOKEN, PGPASSWORD,
# pg_password, *_secret, *_token). Bounded prefix length keeps matching linear.
_SECRET_KEY_SUFFIX = (
    r"password|passwd|pwd|api[_-]?key|private[_-]?key|"
    r"secret(?:[_-]?access)?(?:[_-]?key)?|token"
)
_SECRET_KEY_PATTERN = rf"[A-Za-z0-9_-]{{0,64}}(?:{_SECRET_KEY_SUFFIX})"
_JSON_SECRET_KEY_PATTERN = rf"(?:{_SECRET_KEY_PATTERN}|(?:proxy[_-]?)?authorization)"

# JSON / Python-dict quoted keys: "apiKey": "sk-...", 'PGPASSWORD': '...',
# including truncated quoted values missing their closing quote.
_JSON_KV_RE = re.compile(
    rf"""(?i)(["'])({_JSON_SECRET_KEY_PATTERN})\1\s*[:=]\s*"""
    r"""(?:"(?:\\.|[^"\\])*(?:"|$)|'(?:\\.|[^'\\])*(?:'|$)|[^\s,;'"{}\[\]&)]+)"""
)

# Unquoted key=value / key: value forms (URL / config / env / error text).
_KV_RE = re.compile(
    rf"""(?i)(?<![A-Za-z0-9_-])({_SECRET_KEY_PATTERN})(?![A-Za-z0-9_-])[ \t]*[:=][ \t]*"""
    r"""(?:"(?:\\.|[^"\\])*(?:"|$)|'(?:\\.|[^'\\])*(?:'|$)|[^\s,;'"&)]+)"""
)

# HTTP Authorization header style: Bearer <token>
_BEARER_RE = re.compile(r"(?i)\bbearer\s+([A-Za-z0-9._\-+/=]+)")

# HTTP Authorization / Proxy-Authorization headers with any scheme:
#   Authorization: Basic <token>
#   Authorization: <scheme> <credential>
# Runs after _BEARER_RE and ignores already-redacted '<...>' or 'bearer=<redacted>'.
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b((?:proxy-)?authorization[ \t]*[:=][ \t]*)"
    r"([A-Za-z][A-Za-z0-9._-]{0,31})[ \t]+"
    r"([^\s,;'\"<>]+)"
)

# Standalone HTTP Basic credential: Basic <base64> (without Authorization: prefix).
# Uses case-sensitive negative lookaheads to avoid false positives on plain
# English phrases like "Basic authentication" or "Basic HTTP".
_BASIC_AUTH_RE = re.compile(
    r"\b(?i:basic)[ \t]+"
    r"(?![A-Za-z][a-z]*(?:$|[\s,;:'\"\)\]}]))"
    r"(?![A-Z]{2,8}(?:$|[\s,;:'\"\)\]}]))"
    r"[A-Za-z0-9+/]{4,}={0,2}"
    r"(?=$|[\s,;:'\"\)\]}])"
)

# High-confidence standalone provider tokens (unlabeled in logs/exceptions):
#   sk-proj-..., sk-ant-..., sk-..., ghp_..., github_pat_..., xox[baprs]-...,
#   AIza..., AKIA..., and 3-segment JWT eyJ... tokens.
_STANDALONE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"sk-(?:(?:proj|ant)-[A-Za-z0-9_-]{8,}|[A-Za-z0-9_-]{16,})"
    r"|gh[pousr]_[A-Za-z0-9]{16,}"
    r"|github_pat_[A-Za-z0-9_]{16,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|AIza[0-9A-Za-z_-]{20,}"
    r"|AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"
    r"|eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}"
    r")"
)

# URL query-string API key parameters (e.g. ?key=AIza... or &x-api-key=...)
_URL_QUERY_KEY_RE = re.compile(r"(?i)([?&])(key|x-api-key)=([^&\s'\"<>]+)")

# Home-directory path prefixes carrying OS usernames (Unix/macOS and Windows).
_UNIX_HOME_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:Users|home)/[^/\s'\"<>:,;)\]]+")
_WIN_HOME_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s'\"<>:,;)\]]+"
)


def mask_home_paths(text: str | None) -> str:
    """Mask OS home-directory prefixes (``/Users/<name>``, ``/home/<name>``,
    ``C:\\Users\\<name>``, ``C:/Users/<name>``) with ``~`` so personal OS
    usernames do not leak in error messages or tracebacks.
    """
    if text is None:
        return ""
    s = str(text)
    s = _UNIX_HOME_RE.sub("~", s)
    s = _WIN_HOME_RE.sub("~", s)
    return s


def sanitize_text(text: str, max_len: int | None = 240) -> str:
    """Scrub DSN userinfo (full or partial, including passwords containing ``@``),
    HTTP authorization headers (Bearer, Basic, and ``Authorization: <scheme>``),
    secret key/value patterns (unquoted, prefixed/compound, and JSON-quoted),
    URL query keys, standalone provider API keys/JWTs, and OS home-directory prefixes.

    Always scrubs the full input string before truncating to ``max_len``
    (default 240 chars). Trailing ``...`` sentinel is appended to mark
    truncation when ``max_len > 3``.
    """
    if text is None:
        return ""
    s = str(text)
    if "://" in s:
        s = _DSN_USERINFO_RE.sub(r"\1***@", s)
        s = _DSN_PARTIAL_USERINFO_RE.sub(r"\1***", s)
    s = _JSON_KV_RE.sub(r"\1\2\1: \1<redacted>\1", s)
    s = _BEARER_RE.sub(r"bearer=<redacted>", s)
    s = _AUTH_HEADER_RE.sub(r"\1\2 <redacted>", s)
    s = _BASIC_AUTH_RE.sub(r"Basic <redacted>", s)
    s = _URL_QUERY_KEY_RE.sub(r"\1\2=<redacted>", s)
    s = _KV_RE.sub(r"\1=<redacted>", s)
    s = _STANDALONE_TOKEN_RE.sub("<redacted>", s)
    s = mask_home_paths(s)
    if max_len is not None and len(s) > max_len:
        if max_len <= 3:
            s = s[: max(0, max_len)]
        else:
            s = s[: max_len - 3] + "..."
    return s


def sanitize_nested(
    value: Any,
    *,
    max_len: int | None = None,
    _depth: int = 0,
    _max_depth: int = 16,
) -> Any:
    """Recursively scrub all string values inside nested dicts, lists, and tuples.

    Preserves dict keys, JSON scalar types (``int``, ``float``, ``bool``,
    ``None``), and container structure. Fail-open: never raises.
    """
    if _depth > _max_depth:
        return value
    try:
        if isinstance(value, str):
            return sanitize_text(value, max_len=max_len)
        if isinstance(value, Mapping):
            return {
                k: sanitize_nested(v, max_len=max_len, _depth=_depth + 1, _max_depth=_max_depth)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [
                sanitize_nested(item, max_len=max_len, _depth=_depth + 1, _max_depth=_max_depth)
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                sanitize_nested(item, max_len=max_len, _depth=_depth + 1, _max_depth=_max_depth)
                for item in value
            )
        return value
    except Exception:
        return value


def format_safe_exception(
    exc: BaseException | str | None,
    *,
    max_len: int = 240,
    include_type: bool = True,
) -> str:
    """Format an exception into a sanitized summary without leaking secrets or
    OS home-directory usernames.

    When ``include_type`` is ``True`` and ``exc`` is a ``BaseException``,
    formats as ``<ExcType>: <sanitized message>``. Full text is always scrubbed
    before truncation to ``max_len``. Fail-open: never raises.
    """
    if exc is None:
        return ""
    try:
        if isinstance(exc, BaseException):
            raw_msg = str(exc)
            if include_type:
                prefix = f"{type(exc).__name__}: " if raw_msg else type(exc).__name__
                if not raw_msg:
                    return sanitize_text(prefix, max_len=max_len)
                if max_len is not None:
                    budget = max(0, max_len - len(prefix))
                    if budget == 0:
                        return sanitize_text(prefix, max_len=max_len)
                    return prefix + sanitize_text(raw_msg, max_len=budget)
                return prefix + sanitize_text(raw_msg, max_len=None)
            return sanitize_text(raw_msg, max_len=max_len)
        return sanitize_text(str(exc), max_len=max_len)
    except Exception:
        return type(exc).__name__ if isinstance(exc, BaseException) else "<redacted>"


def sanitize_traceback(
    tb_text: str | None = None,
    *,
    max_len: int = 2000,
    limit: int | None = None,
) -> str:
    """Capture (when ``tb_text`` is ``None``) and scrub a Python traceback.

    Scrubs DSN userinfo, bearer tokens, secret key/value pairs, and OS
    home-directory prefixes before truncating to ``max_len``. Fail-open: never
    raises.
    """
    try:
        raw = traceback.format_exc(limit=limit) if tb_text is None else str(tb_text)
        return sanitize_text(raw, max_len=max_len)
    except Exception:
        return "<traceback redacted>"


class RedactingLogFilter(logging.Filter):
    """Stdlib ``logging.Filter`` that scrubs emitted log messages, exception
    info, and stack info using ``sanitize_text`` / ``sanitize_traceback``.

    Fail-open: always returns ``True`` and never raises from ``filter()`` so
    logging guardrails can never crash request handling or host startup.
    """

    def __init__(self, name: str = "", *, max_len: int = 4000) -> None:
        super().__init__(name)
        self.max_len = max_len

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if record.args:
                try:
                    rendered = record.getMessage()
                except Exception:
                    rendered = str(record.msg)
                record.msg = sanitize_text(rendered, max_len=self.max_len)
                record.args = None
            elif record.msg is not None:
                record.msg = sanitize_text(str(record.msg), max_len=self.max_len)

            if record.exc_info:
                exc_info = record.exc_info
                if exc_info is True:
                    exc_info = sys.exc_info()
                if (
                    isinstance(exc_info, tuple)
                    and len(exc_info) == 3
                    and exc_info[0] is not None
                ):
                    raw_tb = "".join(traceback.format_exception(*exc_info))
                    record.exc_text = sanitize_traceback(raw_tb, max_len=self.max_len)
                record.exc_info = None
            elif record.exc_text:
                record.exc_text = sanitize_traceback(record.exc_text, max_len=self.max_len)

            if record.stack_info:
                record.stack_info = sanitize_traceback(record.stack_info, max_len=self.max_len)
        except Exception:
            pass
        return True


def install_redacting_log_filter(
    logger_or_name: logging.Logger | str | None = None,
    *,
    max_len: int = 4000,
) -> RedactingLogFilter:
    """Idempotently attach ``RedactingLogFilter`` to root handlers, the root
    logger, the ``v3core`` logger, and an optional target logger.

    Attaching to root handlers ensures propagated child-logger records are also
    scrubbed at runtime. Fail-open: never raises.
    """
    flt = RedactingLogFilter(max_len=max_len)

    def _attach(target: Any) -> None:
        if target is None:
            return
        filters = getattr(target, "filters", None)
        if filters is not None and any(isinstance(f, RedactingLogFilter) for f in filters):
            return
        add_filter = getattr(target, "addFilter", None)
        if callable(add_filter):
            add_filter(flt)

    try:
        root = logging.getLogger()
        _attach(root)
        for handler in list(root.handlers):
            _attach(handler)
        v3_logger = logging.getLogger("v3core")
        _attach(v3_logger)
        for handler in list(v3_logger.handlers):
            _attach(handler)
        if logger_or_name is not None:
            target_logger = (
                logging.getLogger(logger_or_name)
                if isinstance(logger_or_name, str)
                else logger_or_name
            )
            _attach(target_logger)
            for handler in list(getattr(target_logger, "handlers", [])):
                _attach(handler)
    except Exception:
        pass
    return flt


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
    "RedactingLogFilter",
    "format_safe_exception",
    "install_redacting_log_filter",
    "mask_home_paths",
    "path_label",
    "query_fingerprint",
    "sanitize_nested",
    "sanitize_text",
    "sanitize_traceback",
    "sanitize_url",
    "is_production_target",
]