# -*- coding: utf-8 -*-
"""v4.10.0 tests: 25s warmup budget & skip semantics, _BorrowedPgLease unwrapping, pushed-down QA vector CTE, HTTP Keep-Alive."""
from __future__ import annotations

import logging
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
if str(V3CORE_SRC) not in sys.path:
    sys.path.insert(0, str(V3CORE_SRC))

from v3core._deadline import DEFAULT_WARMUP_BUDGET_SECONDS, PrefetchDeadlineExceeded
from v3core.config_model import V3Config
from v3core.pg_pool import PgPool


class _FakeConn:
    autocommit = True
    closed = False

    def cursor(self):
        class _Cur:
            def execute(self, sql, params=None):
                return None

            def fetchone(self):
                return (0, 0)

            def fetchall(self):
                return []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return _Cur()

    def close(self):
        self.closed = True


def test_warmup_budget_default_25s_and_pde_classified_as_skip_not_error(tmp_path: Path, monkeypatch, caplog):
    from v3core import V3Core

    assert DEFAULT_WARMUP_BUDGET_SECONDS == 25.0
    pool = PgPool(connect=_FakeConn, max_connections=4, min_connections=0, connect_timeout=5.0)
    try:
        cfg = V3Config(mode="local", base_path=str(tmp_path), pg=None)
        core = V3Core(effective_config=cfg, pg_pool=pool)

        # 1) PrefetchDeadlineExceeded in Stage 5 -> stage_skips (NOT stage_errors, NO WARNING)
        def _pde_prefetch(*a, **k):
            raise PrefetchDeadlineExceeded("budget tight", context="physical connection admission")

        monkeypatch.setattr(core, "prefetch", _pde_prefetch)
        caplog.set_level(logging.INFO, logger="v3core")
        rep = core.warmup_recall_paths()
        assert rep["budget_s"] == 25.0
        assert rep["ok"] is True
        assert "prefetch" in rep["stage_skips"]
        assert "prefetch" not in rep["stage_errors"]
        assert not any(
            r.levelno >= logging.WARNING and "stage=prefetch" in r.getMessage()
            for r in caplog.records
        )

        # 2) Real RuntimeError -> stage_errors at WARNING
        caplog.clear()

        def _err_prefetch(*a, **k):
            raise RuntimeError("boom")

        monkeypatch.setattr(core, "prefetch", _err_prefetch)
        rep2 = core.warmup_recall_paths()
        assert "prefetch" in rep2["stage_errors"]
        assert any(
            r.levelno == logging.WARNING and "stage=prefetch failed" in r.getMessage()
            for r in caplog.records
        )
    finally:
        pool.shutdown(timeout=2.0)


def test_pg_store_lease_adapter_unwraps_borrowed_pg_lease():
    from v3core.active_memory_store import ActiveMemoryReader, _acquire_lease
    from v3core.tools.health import _PrefetchPgView

    executed: list[str] = []

    class _RecordingCur:
        def execute(self, sql, params=None):
            executed.append(" ".join(str(sql).split()))

        def fetchall(self):
            return []

        def fetchone(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _RecordingConn:
        closed = False

        def cursor(self):
            return _RecordingCur()

    conn = _RecordingConn()
    view = _PrefetchPgView(conn)
    with _acquire_lease(None, view) as lease:
        assert lease.connection is conn
        with lease.connection.cursor() as cur:
            cur.execute("SELECT 1")

    reader = ActiveMemoryReader(pg=view)
    rows = reader.search_keyword("PgPool", limit=5)
    assert rows == []
    assert any("FROM public.explicit_memories" in s for s in executed)


def test_recall_pool_qa_chunk_vector_sql_pushes_order_by_limit_per_leg(monkeypatch):
    from v3core import recall_pool as rp

    pool = PgPool(connect=_FakeConn, max_connections=2, min_connections=0, connect_timeout=5.0)
    try:
        captured_qa_sql: list[tuple[str, tuple]] = []

        class _VectorCur:
            def __init__(self):
                self._one = None

            def execute(self, sql, params=None):
                s = " ".join(str(sql).split())
                if "to_regclass('public.qa_embedding_chunks')" in s:
                    self._one = ("public.qa_embedding_chunks",)
                elif "WITH qa_base AS" in s:
                    captured_qa_sql.append((s, tuple(params or ())))
                    self._one = None
                else:
                    self._one = None

            def fetchone(self):
                return self._one

            def fetchall(self):
                return []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        class _VectorConn:
            def cursor(self):
                return _VectorCur()

            def rollback(self):
                pass

        import contextlib

        @contextlib.contextmanager
        def _fake_lease(pg, timeout=5, deadline=None):
            yield _VectorConn()

        monkeypatch.setattr(rp, "_lease_pg_connection", _fake_lease)
        monkeypatch.setattr(rp, "_pg_is_connected", lambda pg, deadline=None: True)

        fake_pg = SimpleNamespace(pool=pool, is_connected=lambda: True)
        rp.recall_pool(
            "PgPool vector",
            pg=fake_pg,
            config={},
            q_emb=[0.1, 0.2, 0.3],
            include_keyword=False,
            include_card_vector=True,
            include_topic=False,
            include_yin=False,
            include_notes=False,
            rerank_top_n=None,
            limit=5,
            telemetry_source="",
        )
        assert len(captured_qa_sql) == 1
        sql, params = captured_qa_sql[0]
        assert "WITH qa_base AS" in sql
        assert "chunk_top AS" in sql
        assert sql.count("ORDER BY embedding <=> %s::vector LIMIT %s") == 2
        assert len(params) == 7
    finally:
        pool.shutdown(timeout=2.0)


def test_recall_pool_finds_sqlite_topics_when_pg_is_unavailable(tmp_path):
    from v3core.recall_pool import recall_pool

    topic_db = sqlite3.connect(tmp_path / "v3_topic_full.db")
    try:
        with topic_db:
            topic_db.execute("CREATE TABLE topic_blocks (id TEXT, title TEXT, summary TEXT, body TEXT)")
            topic_db.execute(
                "INSERT INTO topic_blocks VALUES (?, ?, ?, ?)",
                ("fixture", "SQLite fallback", "", "fallbackneedle in a cached topic"),
            )
    finally:
        topic_db.close()

    errors = []
    core = SimpleNamespace(_topic_recall=SimpleNamespace(match=lambda *args, **kwargs: []))
    hits, _ = recall_pool(
        "fallbackneedle",
        config={"basePath": str(tmp_path)},
        core=core,
        include_yin=False,
        include_notes=False,
        rerank_top_n=None,
        telemetry_source="",
        trace=SimpleNamespace(error=errors.append),
    )
    assert [hit.source_id for hit in hits] == ["topic_fixture"]
    assert not errors


def test_embedding_and_rerank_keepalive_session_and_monkeypatch_compat(monkeypatch):
    import requests
    from v3core import embedding as emb_mod
    from v3core import rerank as rr_mod

    # 1) Untouched requests.post -> reuses thread-local Session
    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {}

    fake_sess = SimpleNamespace(calls=[], post=lambda url, **kw: fake_sess.calls.append(url) or _FakeResp())
    emb_mod._HTTP_LOCAL.session = fake_sess
    rr_mod._HTTP_LOCAL.session = fake_sess
    try:
        emb_mod._http_post("http://127.0.0.1:9999/v1/embeddings", json={})
        rr_mod._http_post("http://127.0.0.1:9998/v1/rerank", json={})
        assert fake_sess.calls == [
            "http://127.0.0.1:9999/v1/embeddings",
            "http://127.0.0.1:9998/v1/rerank",
        ]
    finally:
        emb_mod._HTTP_LOCAL.session = None
        rr_mod._HTTP_LOCAL.session = None

    # 2) Monkeypatched requests.post -> delegates to monkeypatched requests.post
    patched_calls: list[str] = []
    monkeypatch.setattr(requests, "post", lambda url, **kw: patched_calls.append(url) or _FakeResp())
    emb_mod._http_post("http://127.0.0.1:9999/patched", json={})
    rr_mod._http_post("http://127.0.0.1:9998/patched", json={})
    assert patched_calls == [
        "http://127.0.0.1:9999/patched",
        "http://127.0.0.1:9998/patched",
    ]
