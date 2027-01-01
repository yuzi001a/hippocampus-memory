# -*- coding: utf-8 -*-
"""Regression tests for explicit --profile-dir config resolution and import pool routing.

Verifies:
  1. ``resolve_config_for_profile_dir`` loads ``<profile_dir>/config.yaml`` and
     ``<profile_dir>/.env`` without mutating ``os.environ`` and without falling
     back to ``_LEGACY_DEFAULT_CONFIG``, global ``.env`` files, or ambient
     ``V3CORE_PG_PASSWORD`` / ``PGPASSWORD``.
  2. Fail-closed errors on missing directory, missing/unreadable ``config.yaml``,
     invalid YAML, non-mapping YAML, missing ``storage.pg``, missing database
     password, and ``V3CORE_TEST_MODE`` (``V3CORE_CONFIG``) conflicts.
  3. ``_build_import_pool(cfg)`` connects using ``cfg.pg.*`` only.
  4. ``_import_auto`` and ``_import`` route writes exclusively to the target
     profile's pool while leaving the default pool empty, write
     ``import_report.json`` to the target profile dir, and reset
     ``importers.install_pool(None)`` afterward.
  5. ``--dry-run`` performs zero DB connections and zero writes.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from v3core import config as cfg_mod
from v3core import distribution_cli as cli
from v3core import importers
from v3core.config import (
    PG_PASSWORD_ENV_VAR,
    resolve_config_for_profile_dir,
)
from v3core.config_model import PGConfig, V3Config

_TARGET_PWD = "[REDACTED]target-pwd-a1b2c3"
_DEFAULT_PWD = "[REDACTED]default-pwd-d4e5f6"
_AMBIENT_PWD = "[REDACTED]ambient-pwd-7890ab"
_GLOBAL_ENV_PWD = "[REDACTED]global-env-pwd-cdef12"


# ── Helpers ───────────────────────────────────────────────────────────────


def _write_profile(
    profile_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 55432,
    database: str = "target_db",
    user: str = "target_user",
    yaml_password: str = "",
    dotenv_lines: list[str] | None = None,
    extra_yaml: str = "",
) -> Path:
    profile_dir.mkdir(parents=True, exist_ok=True)
    yaml_text = (
        f"basePath: {profile_dir}\n"
        f"storage:\n"
        f"  pg:\n"
        f"    host: {host}\n"
        f"    port: {port}\n"
        f"    database: {database}\n"
        f"    user: {user}\n"
        f"    password: '{yaml_password}'\n"
    )
    if extra_yaml:
        yaml_text += extra_yaml
    (profile_dir / "config.yaml").write_text(yaml_text, encoding="utf-8")
    if dotenv_lines is not None:
        (profile_dir / ".env").write_text("\n".join(dotenv_lines) + "\n", encoding="utf-8")
    return profile_dir


def _make_single_message_hermes_root(root: Path, *, text: str = "hello from target import") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "state.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE messages ("
        "  id INTEGER PRIMARY KEY,"
        "  session_id TEXT,"
        "  role TEXT,"
        "  content TEXT,"
        "  timestamp TEXT"
        ")"
    )
    conn.execute(
        "INSERT INTO messages (id, session_id, role, content, timestamp) VALUES (?, ?, ?, ?, ?)",
        (1, "sess-target-1", "user", text, "2026-10-01T12:00:00Z"),
    )
    conn.commit()
    conn.close()
    return root


def _clear_config_env(monkeypatch) -> None:
    for var in (
        PG_PASSWORD_ENV_VAR,
        "PGPASSWORD",
        "V3CORE_CONFIG",
        "V3CORE_DOTENV",
        "V3CORE_HOME",
        "V3CORE_TEST_MODE",
        "HERMES_HOME",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _isolated_fake_home(monkeypatch, tmp_path):
    """Give each test its own fake HOME so session-scoped HOME stays clean."""
    fake_home = tmp_path / "isolated-home"
    fake_home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: fake_home))
    return fake_home


class _RecordingCursor:
    def __init__(self, db_sink: list[tuple[str, tuple]]):
        self._db_sink = db_sink
        self._rowcount = 0

    def execute(self, sql: str, params=None) -> None:
        normalized = " ".join(sql.split())
        self._db_sink.append((normalized, tuple(params) if params else ()))
        self._rowcount = 1

    def fetchone(self):
        return None

    def fetchall(self):
        return []

    @property
    def rowcount(self) -> int:
        return self._rowcount

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _RecordingConnection:
    def __init__(self, dbname: str, sink: dict[str, list[tuple[str, tuple]]], kwargs: dict):
        self.dbname = dbname
        self.kwargs = kwargs
        self._sink = sink.setdefault(dbname, [])
        self.closed = False
        self.autocommit = False

    def cursor(self):
        return _RecordingCursor(self._sink)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


# ── resolve_config_for_profile_dir ────────────────────────────────────────


def test_resolve_config_for_profile_dir_loads_profile_env_without_mutating_os_environ(
    monkeypatch, tmp_path
):
    _clear_config_env(monkeypatch)
    monkeypatch.setenv(PG_PASSWORD_ENV_VAR, _AMBIENT_PWD)
    monkeypatch.setenv("PGPASSWORD", _AMBIENT_PWD)
    monkeypatch.setenv("CUSTOM_EMBED_KEY", "ambient-embed-key")

    # Also plant global .env files in fake HOME to prove they are ignored.
    global_v3 = Path.home() / ".v3-core"
    global_v3.mkdir(parents=True, exist_ok=True)
    (global_v3 / ".env").write_text(
        f"{PG_PASSWORD_ENV_VAR}={_GLOBAL_ENV_PWD}\nPROFILE_ONLY_KEY=from-global\n",
        encoding="utf-8",
    )
    global_hermes = Path.home() / ".hermes"
    global_hermes.mkdir(parents=True, exist_ok=True)
    (global_hermes / ".env").write_text(
        f"{PG_PASSWORD_ENV_VAR}={_GLOBAL_ENV_PWD}\n",
        encoding="utf-8",
    )

    target_dir = _write_profile(
        tmp_path / "alt-profile",
        host="127.0.0.1",
        port=55499,
        database="alt_db",
        user="alt_user",
        yaml_password="",
        dotenv_lines=[
            f"{PG_PASSWORD_ENV_VAR}={_TARGET_PWD}",
            "CUSTOM_EMBED_KEY=profile-embed-key",
            "PROFILE_ONLY_KEY=from-profile",
        ],
        extra_yaml=(
            "  embed:\n"
            "    endpoint: http://embed.invalid/v1\n"
            "    apiKey: ${env:CUSTOM_EMBED_KEY}\n"
            "llm:\n"
            "  api_key: ${env:PROFILE_ONLY_KEY}\n"
        ),
    )

    before_env = dict(os.environ)
    cfg = resolve_config_for_profile_dir(target_dir)

    assert os.environ == before_env, "resolve_config_for_profile_dir must not mutate os.environ"
    assert cfg.pg is not None
    assert cfg.pg.host == "127.0.0.1"
    assert cfg.pg.port == 55499
    assert cfg.pg.database == "alt_db"
    assert cfg.pg.user == "alt_user"
    assert cfg.pg.password == _TARGET_PWD
    assert cfg.embed is not None
    assert cfg.embed.api_key == "profile-embed-key"
    assert cfg.llm.api_key == "from-profile"


def test_resolve_config_for_profile_dir_ignores_ambient_pg_password_and_global_dotenv(
    monkeypatch, tmp_path
):
    _clear_config_env(monkeypatch)
    monkeypatch.setenv(PG_PASSWORD_ENV_VAR, _AMBIENT_PWD)
    monkeypatch.setenv("PGPASSWORD", _AMBIENT_PWD)

    global_v3 = Path.home() / ".v3-core"
    global_v3.mkdir(parents=True, exist_ok=True)
    (global_v3 / ".env").write_text(f"{PG_PASSWORD_ENV_VAR}={_GLOBAL_ENV_PWD}\n", encoding="utf-8")

    # Target profile has empty password in YAML and NO .env file -> must fail closed,
    # never inheriting ambient V3CORE_PG_PASSWORD, PGPASSWORD, or ~/.v3-core/.env.
    target_dir = _write_profile(tmp_path / "no-secret-profile", yaml_password="")

    with pytest.raises(RuntimeError) as exc_info:
        resolve_config_for_profile_dir(target_dir)

    msg = str(exc_info.value)
    assert PG_PASSWORD_ENV_VAR in msg
    assert _AMBIENT_PWD not in msg
    assert _GLOBAL_ENV_PWD not in msg


def test_resolve_config_for_profile_dir_yaml_password_not_overridden_by_ambient_env(
    monkeypatch, tmp_path
):
    _clear_config_env(monkeypatch)
    monkeypatch.setenv(PG_PASSWORD_ENV_VAR, _AMBIENT_PWD)
    monkeypatch.setenv("PGPASSWORD", _AMBIENT_PWD)

    target_dir = _write_profile(tmp_path / "yaml-pwd-profile", yaml_password=_TARGET_PWD)
    cfg = resolve_config_for_profile_dir(target_dir)

    assert cfg.pg is not None
    assert cfg.pg.password == _TARGET_PWD


def test_resolve_config_for_profile_dir_env_placeholder_uses_profile_env_not_ambient(
    monkeypatch, tmp_path
):
    _clear_config_env(monkeypatch)
    monkeypatch.setenv(PG_PASSWORD_ENV_VAR, _AMBIENT_PWD)

    # Placeholder referencing V3CORE_PG_PASSWORD with no profile .env must fail closed.
    target_missing_env = _write_profile(
        tmp_path / "placeholder-no-env",
        yaml_password="${env:V3CORE_PG_PASSWORD}",
    )
    with pytest.raises(RuntimeError):
        resolve_config_for_profile_dir(target_missing_env)

    # With profile .env, placeholder resolves from profile .env.
    target_with_env = _write_profile(
        tmp_path / "placeholder-with-env",
        yaml_password="${env:V3CORE_PG_PASSWORD}",
        dotenv_lines=[f"{PG_PASSWORD_ENV_VAR}={_TARGET_PWD}"],
    )
    cfg = resolve_config_for_profile_dir(target_with_env)
    assert cfg.pg is not None
    assert cfg.pg.password == _TARGET_PWD


@pytest.mark.parametrize(
    "case_name,setup_fn,expected_exc",
    [
        (
            "missing_dir",
            lambda p: p / "does-not-exist",
            FileNotFoundError,
        ),
        (
            "missing_config_yaml",
            lambda p: (p.mkdir(parents=True, exist_ok=True), p)[1],
            FileNotFoundError,
        ),
        (
            "invalid_yaml",
            lambda p: (
                p.mkdir(parents=True, exist_ok=True),
                (p / "config.yaml").write_text("storage:\n  pg: [unclosed\n", encoding="utf-8"),
                p,
            )[2],
            ValueError,
        ),
        (
            "non_mapping_yaml",
            lambda p: (
                p.mkdir(parents=True, exist_ok=True),
                (p / "config.yaml").write_text("- item1\n- item2\n", encoding="utf-8"),
                p,
            )[2],
            ValueError,
        ),
        (
            "empty_yaml",
            lambda p: (
                p.mkdir(parents=True, exist_ok=True),
                (p / "config.yaml").write_text("", encoding="utf-8"),
                p,
            )[2],
            ValueError,
        ),
        (
            "missing_storage_pg",
            lambda p: (
                p.mkdir(parents=True, exist_ok=True),
                (p / "config.yaml").write_text("mode: cloud\n", encoding="utf-8"),
                (p / ".env").write_text(f"{PG_PASSWORD_ENV_VAR}={_TARGET_PWD}\n", encoding="utf-8"),
                p,
            )[3],
            ValueError,
        ),
        (
            "empty_storage_pg",
            lambda p: (
                p.mkdir(parents=True, exist_ok=True),
                (p / "config.yaml").write_text("storage:\n  pg: {}\n", encoding="utf-8"),
                (p / ".env").write_text(f"{PG_PASSWORD_ENV_VAR}={_TARGET_PWD}\n", encoding="utf-8"),
                p,
            )[3],
            ValueError,
        ),
    ],
)
def test_resolve_config_for_profile_dir_fails_closed(
    monkeypatch, tmp_path, case_name, setup_fn, expected_exc
):
    _clear_config_env(monkeypatch)
    target = setup_fn(tmp_path / case_name)
    with pytest.raises(expected_exc):
        resolve_config_for_profile_dir(target)


def test_resolve_config_for_profile_dir_test_mode_conflict_refuses(monkeypatch, tmp_path):
    _clear_config_env(monkeypatch)
    allowed_dir = _write_profile(
        tmp_path / "allowed",
        database="allowed_db",
        dotenv_lines=[f"{PG_PASSWORD_ENV_VAR}={_TARGET_PWD}"],
    )
    other_dir = _write_profile(
        tmp_path / "other",
        database="other_db",
        dotenv_lines=[f"{PG_PASSWORD_ENV_VAR}={_TARGET_PWD}"],
    )
    monkeypatch.setenv("V3CORE_TEST_MODE", "1")
    monkeypatch.setenv("V3CORE_CONFIG", str(allowed_dir / "config.yaml"))

    # Conflicting profile_dir must refuse fail-closed with TestModeConfigError.
    with pytest.raises(cfg_mod.TestModeConfigError):
        resolve_config_for_profile_dir(other_dir)

    # Matching profile_dir succeeds.
    cfg = resolve_config_for_profile_dir(allowed_dir)
    assert cfg.pg is not None
    assert cfg.pg.database == "allowed_db"


def test_resolve_config_for_profile_dir_never_logs_password(monkeypatch, tmp_path, caplog):
    _clear_config_env(monkeypatch)
    target_dir = _write_profile(
        tmp_path / "log-check",
        dotenv_lines=[f"{PG_PASSWORD_ENV_VAR}={_TARGET_PWD}"],
    )
    with caplog.at_level(logging.DEBUG):
        cfg = resolve_config_for_profile_dir(target_dir)
    assert cfg.pg is not None
    assert cfg.pg.password == _TARGET_PWD
    for record in caplog.records:
        assert _TARGET_PWD not in record.getMessage()


# ── _build_import_pool ────────────────────────────────────────────────────


def test_build_import_pool_uses_cfg_pg_and_ignores_ambient_env(monkeypatch):
    _clear_config_env(monkeypatch)
    monkeypatch.setenv(PG_PASSWORD_ENV_VAR, _AMBIENT_PWD)
    monkeypatch.setenv("PGPASSWORD", _AMBIENT_PWD)

    seen_kwargs: list[dict] = []
    sink: dict[str, list[tuple[str, tuple]]] = {}

    import psycopg2

    def _fake_connect(**kwargs):
        seen_kwargs.append(kwargs)
        return _RecordingConnection(kwargs["dbname"], sink, kwargs)

    monkeypatch.setattr(psycopg2, "connect", _fake_connect)

    cfg = V3Config(
        pg=PGConfig(
            host="127.0.0.1",
            port=55488,
            database="explicit_target_db",
            user="explicit_user",
            password=_TARGET_PWD,
        )
    )
    pool, err = cli._build_import_pool(cfg)
    assert err is None
    assert pool is not None
    try:
        lease = pool.lease()
        lease.close()
    finally:
        pool.shutdown()

    assert len(seen_kwargs) == 1
    assert seen_kwargs[0]["host"] == "127.0.0.1"
    assert seen_kwargs[0]["port"] == 55488
    assert seen_kwargs[0]["dbname"] == "explicit_target_db"
    assert seen_kwargs[0]["user"] == "explicit_user"
    assert seen_kwargs[0]["password"] == _TARGET_PWD


def test_build_import_pool_fails_closed_without_pg_or_password(monkeypatch):
    _clear_config_env(monkeypatch)
    monkeypatch.setenv(PG_PASSWORD_ENV_VAR, _AMBIENT_PWD)

    pool, err = cli._build_import_pool(None)
    assert pool is None and err is not None

    pool, err = cli._build_import_pool(V3Config(pg=None))
    assert pool is None and err is not None

    pool, err = cli._build_import_pool(V3Config(pg=PGConfig(password="")))
    assert pool is None and err is not None
    assert _AMBIENT_PWD not in err


# ── Dual-database CLI routing: _import_auto and _import ──────────────────


def test_cli_import_auto_routes_to_target_db_and_leaves_default_empty(
    monkeypatch, tmp_path, capsys
):
    _clear_config_env(monkeypatch)

    # Default profile under fake HOME + ambient V3CORE_PG_PASSWORD pointing to default.
    default_dir = _write_profile(
        Path.home() / ".v3-core" / "profiles" / "default",
        host="127.0.0.1",
        port=55432,
        database="default_db",
        user="default_user",
        dotenv_lines=[f"{PG_PASSWORD_ENV_VAR}={_DEFAULT_PWD}"],
    )
    target_dir = _write_profile(
        tmp_path / "alt-profile",
        host="127.0.0.1",
        port=55433,
        database="target_db",
        user="target_user",
        dotenv_lines=[f"{PG_PASSWORD_ENV_VAR}={_TARGET_PWD}"],
    )
    monkeypatch.setenv(PG_PASSWORD_ENV_VAR, _DEFAULT_PWD)

    hermes_root = _make_single_message_hermes_root(tmp_path / "hermes-src")
    sink: dict[str, list[tuple[str, tuple]]] = {"default_db": [], "target_db": []}
    seen_connects: list[dict] = []

    import psycopg2

    def _fake_connect(**kwargs):
        seen_connects.append(kwargs)
        return _RecordingConnection(kwargs["dbname"], sink, kwargs)

    monkeypatch.setattr(psycopg2, "connect", _fake_connect)

    rc = cli.main(
        [
            "import",
            "auto",
            "--hosts",
            "hermes",
            "--override",
            f"hermes={hermes_root}",
            "--profile-dir",
            str(target_dir),
            "--json",
        ]
    )
    out = capsys.readouterr().out
    payload = json.loads(out)

    assert rc == 0
    assert payload["status"] == "ok"
    assert payload["totals"]["raw_imported"] == 1

    target_inserts = [
        sql for sql, _ in sink["target_db"] if "INSERT INTO public.conversation_stream" in sql
    ]
    default_inserts = [
        sql for sql, _ in sink["default_db"] if "INSERT INTO public.conversation_stream" in sql
    ]
    assert len(target_inserts) == 1
    assert len(default_inserts) == 0
    assert all(c["dbname"] == "target_db" and c["password"] == _TARGET_PWD for c in seen_connects)
    assert (target_dir / "import_report.json").is_file()
    assert not (default_dir / "import_report.json").exists()
    assert importers._current_pool() is None


def test_cli_import_source_routes_to_target_db_and_leaves_default_empty(
    monkeypatch, tmp_path, capsys
):
    _clear_config_env(monkeypatch)

    _write_profile(
        Path.home() / ".v3-core" / "profiles" / "default",
        host="127.0.0.1",
        port=55432,
        database="default_db",
        user="default_user",
        dotenv_lines=[f"{PG_PASSWORD_ENV_VAR}={_DEFAULT_PWD}"],
    )
    target_dir = _write_profile(
        tmp_path / "alt-profile",
        host="127.0.0.1",
        port=55433,
        database="target_db",
        user="target_user",
        dotenv_lines=[f"{PG_PASSWORD_ENV_VAR}={_TARGET_PWD}"],
    )
    monkeypatch.setenv(PG_PASSWORD_ENV_VAR, _DEFAULT_PWD)

    hermes_root = _make_single_message_hermes_root(tmp_path / "hermes-src")
    sink: dict[str, list[tuple[str, tuple]]] = {"default_db": [], "target_db": []}
    seen_connects: list[dict] = []

    import psycopg2

    def _fake_connect(**kwargs):
        seen_connects.append(kwargs)
        return _RecordingConnection(kwargs["dbname"], sink, kwargs)

    monkeypatch.setattr(psycopg2, "connect", _fake_connect)

    rc = cli.main(
        [
            "import",
            "hermes",
            "--root",
            str(hermes_root),
            "--profile-dir",
            str(target_dir),
        ]
    )
    _ = capsys.readouterr()

    assert rc == 0
    target_inserts = [
        sql for sql, _ in sink["target_db"] if "INSERT INTO public.conversation_stream" in sql
    ]
    default_inserts = [
        sql for sql, _ in sink["default_db"] if "INSERT INTO public.conversation_stream" in sql
    ]
    assert len(target_inserts) == 1
    assert len(default_inserts) == 0
    assert all(c["dbname"] == "target_db" and c["password"] == _TARGET_PWD for c in seen_connects)
    assert importers._current_pool() is None


def test_cli_import_without_profile_dir_resolves_active_profile_once(
    monkeypatch, tmp_path, capsys
):
    _clear_config_env(monkeypatch)
    active_dir = _write_profile(
        Path.home() / ".v3-core" / "profiles" / "default",
        host="127.0.0.1",
        port=55432,
        database="active_db",
        user="active_user",
        dotenv_lines=[f"{PG_PASSWORD_ENV_VAR}={_DEFAULT_PWD}"],
    )
    hermes_root = _make_single_message_hermes_root(tmp_path / "hermes-src")
    sink: dict[str, list[tuple[str, tuple]]] = {"active_db": []}

    import psycopg2

    monkeypatch.setattr(
        psycopg2,
        "connect",
        lambda **kw: _RecordingConnection(kw["dbname"], sink, kw),
    )

    resolve_calls = 0
    real_resolve_config = cfg_mod.resolve_config

    def _counting_resolve_config(*args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve_config(*args, **kwargs)

    monkeypatch.setattr(cfg_mod, "resolve_config", _counting_resolve_config)

    rc = cli.main(
        [
            "import",
            "auto",
            "--hosts",
            "hermes",
            "--override",
            f"hermes={hermes_root}",
            "--json",
        ]
    )
    _ = capsys.readouterr()

    assert rc == 0
    assert resolve_calls == 1
    assert any("INSERT INTO public.conversation_stream" in sql for sql, _ in sink["active_db"])
    assert (active_dir / "import_report.json").is_file()
    assert importers._current_pool() is None


def test_cli_import_fails_closed_on_broken_profile_dir_with_zero_writes_and_no_report(
    monkeypatch, tmp_path, capsys
):
    _clear_config_env(monkeypatch)
    monkeypatch.setenv(PG_PASSWORD_ENV_VAR, _AMBIENT_PWD)

    broken_dir = tmp_path / "broken-profile"
    broken_dir.mkdir(parents=True, exist_ok=True)
    # Missing config.yaml
    hermes_root = _make_single_message_hermes_root(tmp_path / "hermes-src")

    connect_called = False
    import psycopg2

    def _must_not_connect(**kwargs):
        nonlocal connect_called
        connect_called = True
        raise AssertionError("psycopg2.connect must not be called on invalid profile config")

    monkeypatch.setattr(psycopg2, "connect", _must_not_connect)

    rc_auto = cli.main(
        [
            "import",
            "auto",
            "--hosts",
            "hermes",
            "--override",
            f"hermes={hermes_root}",
            "--profile-dir",
            str(broken_dir),
            "--json",
        ]
    )
    out_auto = capsys.readouterr().out
    err_auto = json.loads(out_auto)

    assert rc_auto != 0
    assert err_auto["status"] == "error"
    assert _AMBIENT_PWD not in out_auto
    assert not connect_called
    assert not (broken_dir / "import_report.json").exists()
    assert importers._current_pool() is None

    rc_src = cli.main(
        [
            "import",
            "hermes",
            "--root",
            str(hermes_root),
            "--profile-dir",
            str(broken_dir),
        ]
    )
    out_src = capsys.readouterr().out
    err_src = json.loads(out_src)

    assert rc_src != 0
    assert err_src["status"] == "error"
    assert _AMBIENT_PWD not in out_src
    assert not connect_called
    assert importers._current_pool() is None


def test_cli_import_dry_run_performs_zero_connections_and_zero_writes(
    monkeypatch, tmp_path, capsys
):
    _clear_config_env(monkeypatch)
    # Even with a profile dir that lacks config.yaml, --dry-run must not connect or write.
    dry_dir = tmp_path / "dry-profile"
    hermes_root = _make_single_message_hermes_root(tmp_path / "hermes-src")

    import psycopg2

    def _must_not_connect(**kwargs):
        raise AssertionError("dry-run must never call psycopg2.connect")

    monkeypatch.setattr(psycopg2, "connect", _must_not_connect)

    rc_auto = cli.main(
        [
            "import",
            "auto",
            "--hosts",
            "hermes",
            "--override",
            f"hermes={hermes_root}",
            "--profile-dir",
            str(dry_dir),
            "--dry-run",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert rc_auto == 0
    assert payload["dry_run"] is True
    assert payload["totals"]["raw_imported"] == 0
    assert not (dry_dir / "import_report.json").exists()
    assert importers._current_pool() is None

    rc_src = cli.main(
        [
            "import",
            "hermes",
            "--root",
            str(hermes_root),
            "--profile-dir",
            str(dry_dir),
            "--dry-run",
        ]
    )
    assert rc_src == 0
    assert importers._current_pool() is None


def test_cli_import_resets_pool_even_when_importer_raises(monkeypatch, tmp_path, capsys):
    _clear_config_env(monkeypatch)
    target_dir = _write_profile(
        tmp_path / "err-profile",
        database="target_db",
        dotenv_lines=[f"{PG_PASSWORD_ENV_VAR}={_TARGET_PWD}"],
    )
    hermes_root = _make_single_message_hermes_root(tmp_path / "hermes-src")

    def _boom(**kwargs):
        assert importers._current_pool() is not None
        raise RuntimeError("simulated importer crash")

    monkeypatch.setattr(importers, "import_source", _boom)

    rc = cli.main(
        [
            "import",
            "hermes",
            "--root",
            str(hermes_root),
            "--profile-dir",
            str(target_dir),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "simulated importer crash" in out
    assert importers._current_pool() is None
