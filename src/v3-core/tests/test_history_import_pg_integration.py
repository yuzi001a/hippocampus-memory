# -*- coding: utf-8 -*-
"""Isolated PostgreSQL 16 integration tests for history import (`import auto` & single-source).

Verifies against a real disposable PostgreSQL 16 database (never mocked cursors):
  * ``hippocampus import auto`` on fixtures/i01/{hermes,pi,dsh} writes 21 raw
    rows to ``public.conversation_stream`` and 9 rows to ``public.qa_pairs``
    with exit code 0 and zero errors.
  * Direct SQL readback matches per-host raw counts (hermes=9, pi=6, dsh=6),
    non-empty ``event_id``, and 9 QA pairs.
  * Re-running ``hippocampus import auto`` is idempotent: 0 new raw rows, 0 new
    QA pairs, ``status == "ok"``, exit code 0, and unchanged SQL counts.
  * Real PostgreSQL write failures (session read-only transaction) surface
    per-source errors in human output, report ``status == "failed"``, and exit
    with code 1 for both ``import auto`` and single-source ``import <source>``.
"""
from __future__ import annotations

import json
import sys
from contextlib import closing
from pathlib import Path

import pytest

from _pg_dsn import require_pg_test_dsn

pytestmark = pytest.mark.pg_integration

_TEST_DSN, _DSN_PARTS = require_pg_test_dsn(
    "HIPPOCAMPUS_IMPORT_TEST_DSN",
    skip_context="opt-in isolated-PG history import integration",
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import psycopg2  # noqa: E402
from v3core import distribution_cli as dcli  # noqa: E402
from v3core import importers  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402

FIX_ROOT = Path(__file__).resolve().parent / "fixtures" / "i01"
HERMES_FIX = FIX_ROOT / "hermes"
PI_FIX = FIX_ROOT / "pi"
DSH_FIX = FIX_ROOT / "dsh"

_FIXTURE_SESSION_IDS = (
    "sess-ginkgo-a",
    "sess-ginkgo-b",
    "01a0fdab-fc1d-74a7-80f2-31beea48a420",
    "session-60c82e3f-84fe-4f53-94c3-72779343a9a0",
    "session-9a48a9ec-0280-468e-b249-dd405f68ad93",
)


def _resolve_real_connect():
    """Capture real psycopg2.connect before conftest._block_pg_connect patches it."""
    try:
        from psycopg2._psycopg import connect as _real_connect  # type: ignore

        return _real_connect
    except Exception:
        pass
    try:
        from psycopg2._psycopg import _connect as _real_connect  # type: ignore

        return _real_connect
    except Exception:
        pass
    return psycopg2.connect


_REAL_CONNECT = _resolve_real_connect()


def _cleanup_fixture_rows() -> None:
    with closing(_REAL_CONNECT(_TEST_DSN)) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM public.qa_pairs WHERE session_id = ANY(%s)",
                (list(_FIXTURE_SESSION_IDS),),
            )
            cur.execute(
                "DELETE FROM public.conversation_stream WHERE session_id = ANY(%s)",
                (list(_FIXTURE_SESSION_IDS),),
            )
        conn.commit()


def _make_pool(*, read_only: bool = False) -> PgPool:
    # Pass default_transaction_read_only=on as a libpq startup option so PG16
    # sets its GUC reset_val to 'on'; PgPool runs DISCARD ALL on lease release,
    # which would otherwise reset a session-level SET SESSION CHARACTERISTICS.
    if read_only:
        from psycopg2.extensions import make_dsn

        dsn = make_dsn(_TEST_DSN, options="-c default_transaction_read_only=on")
    else:
        dsn = _TEST_DSN

    def _factory():
        return _REAL_CONNECT(dsn)

    return PgPool(_factory, max_connections=4, min_connections=0)


def _readback_counts() -> tuple[int, dict[str, int], int, int]:
    with closing(_REAL_CONNECT(_TEST_DSN)) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM public.conversation_stream "
                "WHERE session_id = ANY(%s)",
                (list(_FIXTURE_SESSION_IDS),),
            )
            raw_total = int(cur.fetchone()[0])

            cur.execute(
                "SELECT host, COUNT(*) FROM public.conversation_stream "
                "WHERE session_id = ANY(%s) GROUP BY host",
                (list(_FIXTURE_SESSION_IDS),),
            )
            by_host = {str(h): int(c) for h, c in cur.fetchall()}

            cur.execute(
                "SELECT COUNT(*) FROM public.conversation_stream "
                "WHERE session_id = ANY(%s) AND (event_id IS NULL OR event_id = '')",
                (list(_FIXTURE_SESSION_IDS),),
            )
            missing_event_id = int(cur.fetchone()[0])

            cur.execute(
                "SELECT COUNT(*) FROM public.qa_pairs WHERE session_id = ANY(%s)",
                (list(_FIXTURE_SESSION_IDS),),
            )
            qa_total = int(cur.fetchone()[0])
    return raw_total, by_host, missing_event_id, qa_total


def test_pg_import_auto_writes_readback_and_idempotency(monkeypatch, tmp_path, capsys):
    """First run inserts 21 raw + 9 QA on PG16; SQL readback matches; second run inserts 0 with exit 0."""
    _cleanup_fixture_rows()
    pool = _make_pool()
    monkeypatch.setattr(dcli, "_build_import_pool", lambda: (pool, None))
    profile_dir = tmp_path / "prof"
    argv = [
        "import",
        "auto",
        "--hosts",
        "hermes,pi,dsh",
        "--override",
        f"hermes={HERMES_FIX}",
        "--override",
        f"pi={PI_FIX}",
        "--override",
        f"dsh={DSH_FIX}",
        "--profile-dir",
        str(profile_dir),
        "--json",
    ]
    try:
        # 1st run: fresh insert
        rc1 = dcli.main(argv)
        out1 = capsys.readouterr().out
        report1 = json.loads(out1)

        assert rc1 == 0, f"expected exit 0 on fresh import, got {rc1}: {report1}"
        assert report1["status"] == "ok", report1
        assert report1["errors"] == [], report1
        for src in report1["sources"]:
            assert src["errors"] == [], src
        assert report1["totals"]["raw_imported"] == 21, report1["totals"]
        assert report1["totals"]["qa_pairs_derived"] == 9, report1["totals"]
        assert report1["totals"]["recall_ready"] is True

        # Direct SQL readback on PG16
        raw_total, by_host, missing_eid, qa_total = _readback_counts()
        assert raw_total == 21
        assert by_host == {"hermes": 9, "pi": 6, "dsh": 6}
        assert missing_eid == 0
        assert qa_total == 9

        # 2nd run: all-deduplicated re-run must still exit 0 with status ok
        rc2 = dcli.main(argv)
        out2 = capsys.readouterr().out
        report2 = json.loads(out2)

        assert rc2 == 0, f"expected exit 0 on idempotent re-run, got {rc2}: {report2}"
        assert report2["status"] == "ok", report2
        assert report2["errors"] == [], report2
        assert report2["totals"]["raw_imported"] == 0, report2["totals"]
        assert report2["totals"]["qa_pairs_derived"] == 0, report2["totals"]
        assert report2["totals"]["duplicates_skipped"] == 30, report2["totals"]

        # SQL readback unchanged after re-run
        raw_total2, by_host2, _, qa_total2 = _readback_counts()
        assert raw_total2 == 21
        assert by_host2 == {"hermes": 9, "pi": 6, "dsh": 6}
        assert qa_total2 == 9
    finally:
        importers.install_pool(None)
        try:
            pool.shutdown(timeout=2.0)
        except Exception:
            pass
        _cleanup_fixture_rows()


def test_pg_import_write_failure_exits_nonzero(monkeypatch, tmp_path, capsys):
    """Real PG16 write failure (read-only session) surfaces errors and exits with code 1."""
    _cleanup_fixture_rows()
    pool = _make_pool(read_only=True)
    monkeypatch.setattr(dcli, "_build_import_pool", lambda: (pool, None))
    profile_dir = tmp_path / "prof_fail"
    try:
        # 1) import auto (human output)
        rc_auto = dcli.main([
            "import",
            "auto",
            "--hosts",
            "hermes,pi,dsh",
            "--override",
            f"hermes={HERMES_FIX}",
            "--override",
            f"pi={PI_FIX}",
            "--override",
            f"dsh={DSH_FIX}",
            "--profile-dir",
            str(profile_dir),
        ])
        human_out = capsys.readouterr().out
        assert rc_auto == 1, f"expected exit 1 on write failure, got {rc_auto}\n{human_out}"
        assert "Errors:" in human_out
        assert "[hermes]" in human_out
        assert "[pi]" in human_out
        assert "[dsh]" in human_out
        assert "Status: FAILED" in human_out

        # Confirm zero rows were written to PG16
        raw_total, _, _, qa_total = _readback_counts()
        assert raw_total == 0
        assert qa_total == 0

        # 2) single-source import (JSON output)
        rc_single = dcli.main([
            "import",
            "hermes",
            "--root",
            str(HERMES_FIX),
            "--profile-dir",
            str(profile_dir),
        ])
        single_out = capsys.readouterr().out
        payload = json.loads(single_out)
        assert rc_single == 1, payload
        assert payload["status"] == "failed", payload
        assert payload["stats"]["raw_messages"] == 0
        assert payload["stats"]["errors"], payload
    finally:
        importers.install_pool(None)
        try:
            pool.shutdown(timeout=2.0)
        except Exception:
            pass
        _cleanup_fixture_rows()


def test_pg_single_source_import_and_idempotency(monkeypatch, tmp_path, capsys):
    """Single-source `import hermes` writes 9 rows on PG16 and exits 0 on both runs."""
    _cleanup_fixture_rows()
    pool = _make_pool()
    monkeypatch.setattr(dcli, "_build_import_pool", lambda: (pool, None))
    profile_dir = tmp_path / "prof_single"
    argv = [
        "import",
        "hermes",
        "--root",
        str(HERMES_FIX),
        "--profile-dir",
        str(profile_dir),
    ]
    try:
        rc1 = dcli.main(argv)
        p1 = json.loads(capsys.readouterr().out)
        assert rc1 == 0, p1
        assert p1["status"] == "ok", p1
        assert p1["stats"]["raw_messages"] == 9, p1
        assert p1["stats"]["errors"] == [], p1

        rc2 = dcli.main(argv)
        p2 = json.loads(capsys.readouterr().out)
        assert rc2 == 0, p2
        assert p2["status"] == "ok", p2
        assert p2["stats"]["raw_messages"] == 0, p2
        assert p2["stats"]["deduped"] == 9, p2
        assert p2["stats"]["errors"] == [], p2
    finally:
        importers.install_pool(None)
        try:
            pool.shutdown(timeout=2.0)
        except Exception:
            pass
        _cleanup_fixture_rows()
