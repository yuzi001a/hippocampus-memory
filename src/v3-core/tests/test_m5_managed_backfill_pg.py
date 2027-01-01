"""Disposable real-PostgreSQL acceptance for the actual managed-backfill CLI."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import os
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest

from v3core import managed_backfill as managed
from v3core._deadline import FOREGROUND_PG_APP, PrefetchDeadline
from v3core.distribution_cli import _package_sql
from v3core.pg_pool import PgPool
from v3core.tools import embedding_backfill as cli
import v3core.config
import v3core.embed_failures
import v3core.embedding
import v3core.pg_store

from _pg_dsn import resolve_pg_test_dsn

_DSN, _DSN_SOURCE, _DSN_REJECTION, _ = resolve_pg_test_dsn("HIPPOCAMPUS_TOPIC_V2_TEST_DSN")
pytestmark = [
    pytest.mark.pg_integration,
    pytest.mark.skipif(
        not _DSN or bool(_DSN_REJECTION),
        reason=_DSN_REJECTION or "explicit disposable PostgreSQL test DSN required",
    ),
]
CFG = {"endpoint": "http://127.0.0.1:1", "model": "fixture", "_fingerprint": "fixture"}

if _DSN:
    import psycopg2
    # Capture only for the validated disposable DB fixture. Keep the default
    # conftest prohibition in place for every normal/production connector.
    from psycopg2 import connect as _test_connect, sql
    from psycopg2.extensions import parse_dsn


def scalar(conn, statement, params=()):
    with conn.cursor() as cur:
        cur.execute(statement, params)
        return cur.fetchone()[0]


@pytest.fixture
def pg():
    try:
        opts = parse_dsn(_DSN)
    except psycopg2.Error:
        pytest.fail("invalid disposable test DSN", pytrace=False)
    host, port = opts.get("host"), opts.get("port", "")
    if (host not in ("127.0.0.1", "::1") or not port.isdigit()
            or not 1024 <= int(port) <= 65535 or int(port) in (5432, 5433)
            or opts.get("service") or opts.get("hostaddr") not in (None, host)
            or opts.get("dbname") not in ("postgres", "v3test_isolated", "hippocampus_m5_lab")):
        pytest.fail("test requires explicit loopback and disposable non-default database/port", pytrace=False)
    name = "hippocampus_m5_test_" + uuid4().hex[:16]
    opts["connect_timeout"] = 5

    def connect():
        conn = _test_connect(**{**opts, "dbname": name})
        conn.autocommit = True
        return conn

    with closing(_test_connect(**opts)) as admin:
        admin.autocommit = True
        with admin.cursor() as cur:
            cur.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(sql.Identifier(name)))
        try:
            with closing(connect()) as conn, conn.cursor() as cur:
                cur.execute("CREATE EXTENSION vector")
                cur.execute("""
                    CREATE TABLE public.conversation_stream(
                        id BIGSERIAL PRIMARY KEY, content TEXT NOT NULL, embedding VECTOR(1024)
                    )
                """)
                cur.execute(_package_sql("embedding_failures.sql"))
                cur.execute("INSERT INTO public.conversation_stream(content) VALUES ('fixture-A'),('fixture-B'),('fixture-C')")
            yield connect
        finally:
            with admin.cursor() as cur:
                cur.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


def fixture_embed(monkeypatch, calls, *, fail_once=False, entered=None, release=None):
    def embed(text, _cfg, **_kw):
        calls.append(text)
        if len(calls) == 1 and fail_once:
            return SimpleNamespace(ok=False, retryable=True, status=SimpleNamespace(value="fixture_offline"),
                                   error_class="fixture")
        if len(calls) == 1 and entered is not None:
            entered.set()
            assert release.wait(5), "operator did not release fixture barrier"
        return SimpleNamespace(ok=True, vector=[1.0] + [0.0] * 1023, model_fingerprint="fixture")

    monkeypatch.setattr(v3core.embed_failures, "embed_for_write", embed)


def test_operator_cli_is_default_off_and_can_resume_to_original_ceiling(pg, monkeypatch, capsys):
    class Store:
        def __init__(self, _cfg):
            pass

        @contextmanager
        def lease(self):
            with closing(pg()) as conn:
                yield conn

        def close(self):
            pass

    calls = []
    fixture_embed(monkeypatch, calls)
    monkeypatch.setattr(v3core.config, "resolve_config", lambda: {})
    monkeypatch.setattr(v3core.pg_store, "PgEmbedStore", Store)
    monkeypatch.setattr(v3core.embedding, "safe_embed_cfg", lambda _cfg: CFG)

    assert cli.main(["--control", "status"]) == 3
    with pytest.raises(SystemExit):
        cli.main(["--control", "install"])
    assert not calls
    for _ in range(2):
        assert cli.main(["--control", "install", "--apply"]) == 0
    assert cli.main(["--control", "status"]) == 0
    assert '"jobs": []' in capsys.readouterr().out
    args = ["--table", "conversation_stream", "--managed-job", "sweep", "--apply"]
    assert cli.main(args + ["--limit", "1"]) == 0
    assert cli.main(["--control", "pause", "--managed-job", "sweep", "--apply"]) == 0
    assert cli.main(args) == 0
    assert calls == ["fixture-A"]
    with closing(pg()) as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO public.conversation_stream(content) VALUES ('late-arrival')")
    assert cli.main(["--control", "resume", "--managed-job", "sweep", "--apply"]) == 0
    assert cli.main(args) == 0
    assert cli.main(["--control", "status", "--managed-job", "sweep"]) == 0
    output = capsys.readouterr().out
    assert all(s not in output for s in ("fixture-A", "fixture-B", "late-arrival", "endpoint", "checkpoint"))
    assert calls == ["fixture-A", "fixture-B", "fixture-C"]
    with closing(pg()) as conn:
        assert scalar(conn, "SELECT COUNT(embedding) FROM public.conversation_stream") == 3
        assert managed.status(conn, "sweep")[0]["phase"] == "exhausted"


def test_foreground_physical_lease_yields_and_returns_unmarked(pg, monkeypatch):
    calls = []
    fixture_embed(monkeypatch, calls)
    pool = PgPool(connect=pg, max_connections=2, min_connections=1)
    try:
        with closing(pg()) as conn:
            managed.install_control(conn)
            with pool.lease():
                assert not managed.foreground_active(conn)
            with pool.lease(deadline=PrefetchDeadline(budget_s=4, foreground=True)) as fg:
                assert scalar(fg.connection, "SELECT current_setting('application_name')") == FOREGROUND_PG_APP
                assert managed.foreground_active(conn)
                stats, state = managed.run(conn, "signal", "conversation_stream", embed_cfg=CFG,
                                           limit=1, max_seconds=0.10)
                assert stats.foreground_yields and not calls and state["phase"] == "budget_reached"
            assert not managed.foreground_active(conn)
            with pool.lease() as reused:
                assert scalar(reused.connection, "SELECT current_setting('application_name')") != FOREGROUND_PG_APP
            stats, _ = managed.run(conn, "signal", "conversation_stream", embed_cfg=CFG, limit=1)
            assert stats.repaired == 1 and calls == ["fixture-A"]
    finally:
        pool.shutdown()


def test_backend_disconnect_after_vector_commit_does_not_repair_twice(pg, monkeypatch):
    calls = []
    fixture_embed(monkeypatch, calls)
    mark = v3core.embed_failures.resolve_embedding_failures_for_entity

    def disconnect(conn, **kw):
        mark(conn, **kw)
        conn.close()

    with closing(pg()) as conn:
        managed.install_control(conn)
        monkeypatch.setattr(v3core.embed_failures, "resolve_embedding_failures_for_entity", disconnect)
        with pytest.raises(psycopg2.Error):
            managed.run(conn, "crash", "conversation_stream", embed_cfg=CFG)
    with closing(pg()) as resumed:
        assert managed.status(resumed, "crash")[0]["phase"] == "interrupted"
        assert scalar(resumed, "SELECT COUNT(embedding) FROM public.conversation_stream") == 1
        monkeypatch.setattr(v3core.embed_failures, "resolve_embedding_failures_for_entity", mark)
        stats, state = managed.run(resumed, "crash", "conversation_stream", embed_cfg=CFG)
        assert state["rows_repaired"] == stats.repaired == 2
        assert scalar(resumed, "SELECT COUNT(embedding) FROM public.conversation_stream") == 3
        assert calls == ["fixture-A", "fixture-B", "fixture-C"]


def test_temporary_provider_failure_keeps_target_and_only_one_worker(pg, monkeypatch):
    calls = []
    fixture_embed(monkeypatch, calls, fail_once=True)
    with closing(pg()) as conn, closing(pg()) as second:
        managed.install_control(conn)
        with managed._single_worker(conn):
            with pytest.raises(managed.ManagedBackfillError, match="worker slot"):
                managed.run(second, "conflict", "conversation_stream", embed_cfg=CFG)
        stats, state = managed.run(conn, "retry", "conversation_stream", embed_cfg=CFG)
        assert stats.stopped_for_retry and state["rows_processed"] == 0 and state["phase"] == "retry_pending"
        stats, _ = managed.run(second, "retry", "conversation_stream", embed_cfg=CFG)
        assert stats.repaired == 3 and calls == ["fixture-A", "fixture-A", "fixture-B", "fixture-C"]


def test_second_host_pauses_after_inflight_write(pg, monkeypatch):
    entered, release = Event(), Event()
    calls = []
    fixture_embed(monkeypatch, calls, entered=entered, release=release)

    def run():
        with closing(pg()) as worker:
            return managed.run(worker, "concurrent", "conversation_stream", embed_cfg=CFG)

    with closing(pg()) as operator, ThreadPoolExecutor(1) as executor:
        managed.install_control(operator)
        future = executor.submit(run)
        try:
            assert entered.wait(5)
            assert managed.status(operator, "concurrent")[0]["worker_active"]
            assert managed.set_paused(operator, "concurrent", True)["paused"]
        finally:
            release.set()
        assert future.result(timeout=5)[1]["phase"] == "paused"
        assert calls == ["fixture-A"]
        managed.set_paused(operator, "concurrent", False)
        assert executor.submit(run).result(timeout=5)[1]["phase"] == "exhausted"
        assert calls == ["fixture-A", "fixture-B", "fixture-C"]
