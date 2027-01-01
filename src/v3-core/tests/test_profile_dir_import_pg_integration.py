# -*- coding: utf-8 -*-
"""Real PostgreSQL 16 dual-database integration test for --profile-dir imports.

Creates two disposable databases on the CI PostgreSQL 16 instance (validated
via ``require_pg_test_dsn``), bootstraps both with ``alpha_bootstrap.sql``,
and runs live CLI imports with ``--profile-dir <target>`` while the default
profile points to ``default_db`` and ambient ``V3CORE_PG_PASSWORD`` is set.

Asserts:
  * target database ``public.conversation_stream`` receives 1 row
  * default database ``public.conversation_stream`` receives 0 rows
  * ``import_report.json`` is written to ``<target>`` (on ``import auto``)
    and never to ``<default>``
"""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from _pg_dsn import require_pg_test_dsn


def _real_pg_connect(**kwargs):
    """Bypass conftest.py's psycopg2.connect block for verified disposable PG16."""
    try:
        from psycopg2._psycopg import connect as real_connect  # type: ignore
        return real_connect(**kwargs)
    except ImportError:
        from psycopg2._psycopg import _connect as real_connect  # type: ignore
        from psycopg2.extensions import make_dsn

        dsn_kwargs = dict(kwargs)
        if "database" in dsn_kwargs and "dbname" not in dsn_kwargs:
            dsn_kwargs["dbname"] = dsn_kwargs.pop("database")
        return real_connect(make_dsn(**dsn_kwargs))


def _bootstrap_sql() -> str:
    from v3core.distribution_cli import _expand_alpha_include, _package_sql

    return _expand_alpha_include(_package_sql("alpha_bootstrap.sql"))


def _create_and_bootstrap_db(admin_params: dict[str, str], dbname: str) -> None:
    admin_conn = _real_pg_connect(
        host=admin_params["host"],
        port=int(admin_params["port"]),
        dbname=admin_params["dbname"],
        user=admin_params["user"],
        password=admin_params["password"],
    )
    admin_conn.autocommit = True
    try:
        with admin_conn.cursor() as cur:
            cur.execute(f'CREATE DATABASE "{dbname}" OWNER "{admin_params["user"]}"')
    finally:
        admin_conn.close()

    conn = _real_pg_connect(
        host=admin_params["host"],
        port=int(admin_params["port"]),
        dbname=dbname,
        user=admin_params["user"],
        password=admin_params["password"],
    )
    try:
        with conn.cursor() as cur:
            cur.execute(_bootstrap_sql())
        conn.commit()
    finally:
        conn.close()


def _drop_db(admin_params: dict[str, str], dbname: str) -> None:
    admin_conn = _real_pg_connect(
        host=admin_params["host"],
        port=int(admin_params["port"]),
        dbname=admin_params["dbname"],
        user=admin_params["user"],
        password=admin_params["password"],
    )
    admin_conn.autocommit = True
    try:
        with admin_conn.cursor() as cur:
            cur.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = %s AND pid <> pg_backend_pid()",
                (dbname,),
            )
            cur.execute(f'DROP DATABASE IF EXISTS "{dbname}"')
    finally:
        admin_conn.close()


def _count_conversation_stream(admin_params: dict[str, str], dbname: str) -> int:
    conn = _real_pg_connect(
        host=admin_params["host"],
        port=int(admin_params["port"]),
        dbname=dbname,
        user=admin_params["user"],
        password=admin_params["password"],
    )
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM public.conversation_stream")
            return int(cur.fetchone()[0])
    finally:
        conn.close()


def _write_profile(
    profile_dir: Path,
    *,
    host: str,
    port: int,
    database: str,
    user: str,
    password: str,
) -> Path:
    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "config.yaml").write_text(
        f"basePath: {profile_dir}\n"
        f"storage:\n"
        f"  pg:\n"
        f"    host: {host}\n"
        f"    port: {port}\n"
        f"    database: {database}\n"
        f"    user: {user}\n"
        f"    password: ''\n",
        encoding="utf-8",
    )
    (profile_dir / ".env").write_text(
        f"V3CORE_PG_PASSWORD={password}\n",
        encoding="utf-8",
    )
    return profile_dir


def _make_single_message_hermes_root(root: Path, *, session_id: str) -> Path:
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
        (1, session_id, "user", "pg16 dual-db profile-dir routing verification", "2026-10-01T12:00:00Z"),
    )
    conn.commit()
    conn.close()
    return root


def _cli_env(fake_home: Path, *, ambient_pg_password: str) -> dict[str, str]:
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ)
    env["HOME"] = str(fake_home)
    env["USERPROFILE"] = str(fake_home)
    env["PYTHONPATH"] = str(src_dir)
    env["V3CORE_PG_PASSWORD"] = ambient_pg_password
    for key in ("V3CORE_CONFIG", "V3CORE_DOTENV", "V3CORE_HOME", "V3CORE_TEST_MODE", "HERMES_HOME", "PGPASSWORD"):
        env.pop(key, None)
    return env


@pytest.mark.pg_integration
def test_live_import_with_profile_dir_writes_only_to_target_pg16_database(tmp_path):
    """Live `import auto` and `import hermes` with --profile-dir insert 1 row in target DB and 0 in default DB."""
    _, parsed = require_pg_test_dsn(
        "HIPPOCAMPUS_CI_PG_DSN",
        allow_module_level=False,
        skip_context="dual-database --profile-dir import PG16 integration test",
    )
    suffix = uuid.uuid4().hex[:8]
    default_db = f"v3test_imp_def_{suffix}"
    target_db = f"v3test_imp_tgt_{suffix}"

    _create_and_bootstrap_db(parsed, default_db)
    _create_and_bootstrap_db(parsed, target_db)
    try:
        fake_home = tmp_path / "home"
        default_profile = _write_profile(
            fake_home / ".v3-core" / "profiles" / "default",
            host=parsed["host"],
            port=int(parsed["port"]),
            database=default_db,
            user=parsed["user"],
            password=parsed["password"],
        )
        target_profile = _write_profile(
            tmp_path / "alt-profile",
            host=parsed["host"],
            port=int(parsed["port"]),
            database=target_db,
            user=parsed["user"],
            password=parsed["password"],
        )

        # Ambient V3CORE_PG_PASSWORD is set to a wrong sentinel to prove the CLI
        # reads credentials from <target_profile>/.env, not ambient os.environ.
        sub_env = _cli_env(fake_home, ambient_pg_password="wrong-ambient-password")

        # 1. Live `hippocampus import auto --profile-dir <target>`
        auto_src = _make_single_message_hermes_root(tmp_path / "hermes-auto", session_id=f"auto-{suffix}")
        auto_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "v3core.distribution_cli",
                "import",
                "auto",
                "--hosts",
                "hermes",
                "--override",
                f"hermes={auto_src}",
                "--profile-dir",
                str(target_profile),
                "--json",
            ],
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert auto_proc.returncode == 0, f"import auto failed: {auto_proc.stdout}\n{auto_proc.stderr}"
        report = json.loads(auto_proc.stdout)
        assert report["status"] == "ok"
        assert report["totals"]["raw_imported"] == 1

        assert _count_conversation_stream(parsed, target_db) == 1
        assert _count_conversation_stream(parsed, default_db) == 0
        assert (target_profile / "import_report.json").is_file()
        assert not (default_profile / "import_report.json").exists()

        # 2. Live `hippocampus import hermes --root ... --profile-dir <target>`
        src_root = _make_single_message_hermes_root(tmp_path / "hermes-direct", session_id=f"direct-{suffix}")
        direct_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "v3core.distribution_cli",
                "import",
                "hermes",
                "--root",
                str(src_root),
                "--profile-dir",
                str(target_profile),
            ],
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert direct_proc.returncode == 0, f"import hermes failed: {direct_proc.stdout}\n{direct_proc.stderr}"
        assert _count_conversation_stream(parsed, target_db) == 2
        assert _count_conversation_stream(parsed, default_db) == 0
    finally:
        _drop_db(parsed, target_db)
        _drop_db(parsed, default_db)
