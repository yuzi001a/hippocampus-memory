"""Canonical identity columns & partial unique index on public.qa_pairs.

Covers:
  1. Additive schema DDL & byte-parity between schema/ and src/v3core/schema/
     for alpha_bootstrap.sql and upgrade_v0_2.sql.
  2. Live sync (_flush_pending_qa, _resolve_late_assistant_derivation) and
     historical import (emit_qa_pairs, emit_qa_pairs_bulk) canonical identity
     persistence and atomic ON CONFLICT DO NOTHING deduplication.
  3. Downstream canonical-first resolution with legacy NULL-column fallback and
     fail-closed SOURCE_AMBIGUOUS preservation (derived_invalidation,
     evidence_resolver, topic_evidence).
  4. Real PostgreSQL 16 integration tests (@pytest.mark.pg_integration):
     live-then-import, import-then-live (with NULL embedding repair), concurrent
     live + import race, and end-to-end derived_invalidation + evidence_resolver
     verification.
"""
from __future__ import annotations

import contextlib
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from _pg_dsn import require_pg_test_dsn

REPO = Path(__file__).resolve().parents[3]
ROOT_SCHEMA = REPO / "src" / "v3-core" / "schema"
PKG_SCHEMA = REPO / "src" / "v3-core" / "src" / "v3core" / "schema"

CANONICAL_INDEX = "qa_pairs_canonical_source_uniq"


def _read_schema_variants(name: str) -> dict[str, str]:
    return {
        "root": (ROOT_SCHEMA / name).read_bytes().replace(b"\r\n", b"\n").decode("utf-8"),
        "packaged": (PKG_SCHEMA / name).read_bytes().replace(b"\r\n", b"\n").decode("utf-8"),
    }


def _ddl_body(text: str) -> str:
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("--")
    )


# ── 1. Schema DDL & parity contracts (offline) ─────────────────────────────


@pytest.mark.parametrize("artifact", ["alpha_bootstrap.sql", "upgrade_v0_2.sql"])
@pytest.mark.parametrize("variant", ["root", "packaged"])
def test_schema_defines_canonical_qa_columns_and_partial_unique_index(artifact: str, variant: str):
    text = _read_schema_variants(artifact)[variant]
    body = _ddl_body(text)

    assert "ADD COLUMN IF NOT EXISTS source_host TEXT" in body
    assert "ADD COLUMN IF NOT EXISTS source_event_id TEXT" in body
    assert f"CREATE UNIQUE INDEX IF NOT EXISTS {CANONICAL_INDEX}" in body
    assert "ON public.qa_pairs (source_host, session_id, source_event_id)" in body
    assert (
        "WHERE source_host IS NOT NULL AND session_id IS NOT NULL AND source_event_id IS NOT NULL"
        in body
    )
    for banned in ("DROP ", "TRUNCATE ", "DELETE FROM", "UPDATE public.qa_pairs"):
        assert banned not in body


@pytest.mark.parametrize("artifact", ["alpha_bootstrap.sql", "upgrade_v0_2.sql"])
def test_schema_copies_are_byte_synchronized(artifact: str):
    variants = _read_schema_variants(artifact)
    assert variants["root"] == variants["packaged"]


def test_upgrade_script_documents_readonly_duplicate_detection_check():
    text = _read_schema_variants("upgrade_v0_2.sql")["root"]
    assert "HAVING COUNT(DISTINCT q.id) > 1" in text
    assert "qa_sync/" in text and "qa_import/" in text


# ── 2. Canonical identity helpers & source_id prefix preservation ──────────


def test_live_qa_canonical_identity_and_legacy_preservation():
    from v3core import V3Core

    assert V3Core._qa_canonical_identity("sess-1", "ev-1", host="hermes") == ("hermes", "ev-1")
    assert V3Core._qa_canonical_identity("sess-1", "ev-1", host="pi") == ("pi", "ev-1")
    # Legacy or empty hosts must stay NULL so partial index leaves them untouched
    assert V3Core._qa_canonical_identity("sess-1", "ev-1", host="") == (None, None)
    assert V3Core._qa_canonical_identity("sess-1", "ev-1", host="legacy") == (None, None)
    assert V3Core._qa_canonical_identity("sess-1", "ev-1", host="LEGACY") == (None, None)
    assert V3Core._qa_canonical_identity("sess-1", "", host="hermes") == (None, None)
    assert V3Core._qa_canonical_identity("", "ev-1", host="hermes") == (None, None)

    # Existing source_id templates remain intact
    assert V3Core._qa_source_id("sess-1", 1, "ev-1", host="hermes") == "qa_sync/hermes/sess-1/ev-1"
    assert (
        V3Core._qa_source_id("sess-1", 3, "1234567890abcdef9999", host="")
        == "qa_sync/sess-1/3/1234567890abcdef"
    )
    assert (
        V3Core._qa_source_id("sess-1", 3, "1234567890abcdef9999", host="legacy")
        == "qa_sync/sess-1/3/1234567890abcdef"
    )


def test_importer_canonical_qa_identity_helper():
    from v3core.importers.qa_pairing import QAPair, _canonical_qa_identity

    canonical = QAPair(
        host="hermes",
        session_id="s1",
        question="q",
        answer="a",
        q_event_id="e1",
        turn_id=1,
        occurred_at="2026-06-01T00:00:00Z",
        source_id="qa_import/hermes/s1/e1",
    )
    assert _canonical_qa_identity(canonical) == ("hermes", "e1")

    for bad_host in ("", "legacy", "unknown", "UNKNOWN"):
        p = QAPair(
            host=bad_host,
            session_id="s1",
            question="q",
            answer="a",
            q_event_id="e1",
            turn_id=1,
            occurred_at=None,
            source_id=f"qa_import/{bad_host}/s1/e1",
        )
        assert _canonical_qa_identity(p) == (None, None)

    derived = QAPair(
        host="hermes",
        session_id="s1",
        question="q",
        answer="a",
        q_event_id="derived:hermes:s1:turn-1",
        turn_id=1,
        occurred_at=None,
        source_id="qa_import/hermes/s1/derived:hermes:s1:turn-1",
    )
    assert _canonical_qa_identity(derived) == (None, None)


# ── 3. Offline SQL contract tests for importer & live sync ─────────────────


@dataclass
class _FakeStats:
    qa_pairs_derived: int = 0
    deduped: int = 0
    skipped: int = 0
    nul_sanitized: int = 0
    errors: list[str] = field(default_factory=list)


class _RecordingCursor:
    def __init__(self, *, rowcount: int = 1):
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self.rowcount = rowcount

    def execute(self, sql: str, params: Any = ()):
        self.calls.append((str(sql), tuple(params or ())))


class _RecordingPool:
    def __init__(self, cur: _RecordingCursor):
        self._cur = cur
        self.commits = 0
        self.rollbacks = 0

    def lease(self, timeout: float = 5.0):
        pool = self

        class _Conn:
            def cursor(self):
                return pool._cur

            def commit(self):
                pool.commits += 1

            def rollback(self):
                pool.rollbacks += 1

        class _Lease:
            connection = _Conn()

            def close(self):
                pass

        return _Lease()


@pytest.mark.parametrize("bulk", [False, True])
def test_importer_emit_persists_canonical_columns_and_uses_on_conflict_do_nothing(bulk: bool):
    from v3core.importers.qa_pairing import QAPair, emit_qa_pairs, emit_qa_pairs_bulk

    pair = QAPair(
        host="hermes",
        session_id="sess-imp",
        question="what is our deploy day?",
        answer="Thursdays.",
        q_event_id="ev-42",
        turn_id=1,
        occurred_at="2026-06-01T10:00:00Z",
        source_id="qa_import/hermes/sess-imp/ev-42",
    )

    cur_ins = _RecordingCursor(rowcount=1)
    stats_ins = _FakeStats()
    fn = emit_qa_pairs_bulk if bulk else emit_qa_pairs
    fn(pool=_RecordingPool(cur_ins), pairs=[pair], stats=stats_ins)

    assert stats_ins.qa_pairs_derived == 1
    assert stats_ins.deduped == 0
    assert len(cur_ins.calls) == 1
    sql, params = cur_ins.calls[0]
    assert "source_host" in sql and "source_event_id" in sql
    assert "ON CONFLICT DO NOTHING" in sql
    assert "WHERE NOT EXISTS" not in sql
    assert params[0] == "qa_import/hermes/sess-imp/ev-42"
    assert params[1] == "hermes"
    assert params[2] == "ev-42"
    assert params[3] == "sess-imp"

    # Conflict (rowcount=0) increments stats.deduped
    cur_dup = _RecordingCursor(rowcount=0)
    stats_dup = _FakeStats()
    fn(pool=_RecordingPool(cur_dup), pairs=[pair], stats=stats_dup)
    assert stats_dup.qa_pairs_derived == 0
    assert stats_dup.deduped == 1


def test_live_flush_repairs_imported_canonical_row_without_duplicate(monkeypatch):
    """Import-then-live: _flush_pending_qa matches canonical row & repairs NULL embedding."""
    from v3core import V3Core

    executed: list[tuple[str, tuple[Any, ...]]] = []

    class _Cur:
        def __init__(self):
            self._one = None
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def execute(self, sql: str, params: Any = ()):
            executed.append((str(sql), tuple(params or ())))
            norm = " ".join(sql.split()).upper()
            if norm.startswith("SELECT ID, (EMBEDDING IS NOT NULL) FROM QA_PAIRS"):
                # Simulate existing qa_import/ row matched via (source_host, session_id, source_event_id)
                self._one = (77, False)
            elif norm.startswith("UPDATE QA_PAIRS SET EMBEDDING="):
                self.rowcount = 1
            else:
                self._one = None

        def fetchone(self):
            return self._one

    class _Conn:
        committed = False

        def cursor(self):
            return _Cur()

        def commit(self):
            self.committed = True

        def rollback(self):
            pass

    conn = _Conn()

    class _FakePg:
        pool = object()

        @contextlib.contextmanager
        def lease(self, timeout=None):
            yield conn

    core = object.__new__(V3Core)
    core._pg = _FakePg()
    core._config = {"embedding": {"provider": "test", "model": "m1"}}
    core._topic_v2_baseline_checked = True
    core._is_core_fenced = lambda: False
    core.schema_status = lambda: None
    core._schema_readiness = lambda _conn: None
    core._is_topic_v2_enabled = lambda _cfg: False
    core._is_topic_v2_backfill_enabled = lambda _cfg: False
    core._mark_qa_embedding_started = lambda *a, **kw: None
    core._mark_qa_embedding_success_pending_db = lambda *a, **kw: None
    core._mark_qa_embedding_failure = lambda *a, **kw: None
    acked: list[tuple[str, dict]] = []
    core._ack_qa_pending = lambda sid, pend: acked.append((sid, pend))

    import v3core
    import v3core.embedding as emb_mod
    monkeypatch.setattr(v3core, "safe_embed_cfg", lambda _cfg: {"model": "m1"})
    monkeypatch.setattr(
        emb_mod,
        "embed_batch",
        lambda texts, cfg, **kw: [[0.1, 0.2, 0.3] for _ in texts],
    )
    import v3core.pg_store as pg_store
    monkeypatch.setattr(pg_store, "_resolve_embed_cfg", lambda _cfg: ("fp-test", 3))
    import v3core.embed_chunks as ec
    monkeypatch.setattr(
        ec,
        "build_qa_embedding_representation",
        lambda q, a, cfg, short_text_for_emb="": SimpleNamespace(
            is_long=False, embed_text=short_text_for_emb, chunks=[]
        ),
    )

    pending = {
        "q": "what is our deploy day?",
        "a": "Thursdays.",
        "q_turn": 1,
        "q_msg_id": "ev-42",
        "host": "hermes",
        "q_ts": "2026-06-01T10:00:00+00:00",
    }
    core._flush_pending_qa("sess-imp", pending)

    assert conn.committed is True
    assert len(acked) == 1
    assert any(
        "source_host=%s AND session_id=%s AND source_event_id=%s" in sql
        and params == ("qa_sync/hermes/sess-imp/ev-42", "hermes", "sess-imp", "ev-42")
        for sql, params in executed
    )
    assert any(
        sql.startswith("UPDATE qa_pairs SET embedding=") and params[2] == 77
        for sql, params in executed
    )
    assert not any("INSERT INTO qa_pairs" in sql for sql, _ in executed)


def test_live_flush_insert_uses_on_conflict_do_nothing_and_null_canonical_for_legacy(monkeypatch):
    from v3core import V3Core

    executed: list[tuple[str, tuple[Any, ...]]] = []

    class _Cur:
        rowcount = 1

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def execute(self, sql: str, params: Any = ()):
            executed.append((str(sql), tuple(params or ())))

        def fetchone(self):
            return None

    class _Conn:
        def cursor(self):
            return _Cur()

        def commit(self):
            pass

        def rollback(self):
            pass

    class _FakePg:
        pool = object()

        @contextlib.contextmanager
        def lease(self, timeout=None):
            yield _Conn()

    core = object.__new__(V3Core)
    core._pg = _FakePg()
    core._config = {}
    core._topic_v2_baseline_checked = True
    core._is_core_fenced = lambda: False
    core.schema_status = lambda: None
    core._schema_readiness = lambda _conn: None
    core._is_topic_v2_enabled = lambda _cfg: False
    core._is_topic_v2_backfill_enabled = lambda _cfg: False
    core._ack_qa_pending = lambda *a, **kw: None

    # 1. Canonical host
    core._flush_pending_qa(
        "sess-c",
        {"q": "hi", "a": "hello", "q_turn": 1, "q_msg_id": "ev-1", "host": "hermes"},
    )
    ins_canon = [c for c in executed if "INSERT INTO qa_pairs" in c[0]]
    assert len(ins_canon) == 1
    assert "ON CONFLICT DO NOTHING" in ins_canon[0][0]
    assert "ON CONFLICT (source_id)" not in ins_canon[0][0]
    assert ins_canon[0][1][0] == "qa_sync/hermes/sess-c/ev-1"
    assert ins_canon[0][1][10] == "hermes"
    assert ins_canon[0][1][11] == "ev-1"

    # 2. Legacy host
    executed.clear()
    core._flush_pending_qa(
        "sess-l",
        {"q": "hi", "a": "hello", "q_turn": 2, "q_msg_id": "1234567890abcdef9999", "host": "legacy"},
    )
    ins_legacy = [c for c in executed if "INSERT INTO qa_pairs" in c[0]]
    assert len(ins_legacy) == 1
    assert ins_legacy[0][1][0] == "qa_sync/sess-l/2/1234567890abcdef"
    assert ins_legacy[0][1][10] is None
    assert ins_legacy[0][1][11] is None


def test_derived_invalidation_sql_matches_canonical_with_legacy_fallback():
    from v3core import derived_invalidation as di

    captured: list[tuple[str, tuple[Any, ...]]] = []

    class _Cur:
        def __init__(self, qa_rows):
            self._qa_rows = qa_rows
            self._one = None
            self._many = []

        def execute(self, sql: str, params: Any = ()):
            captured.append((str(sql), tuple(params or ())))
            if "FROM public.conversation_stream" in sql:
                self._one = ("user", "hermes", "s1", "e1")
            elif "FROM public.qa_pairs" in sql:
                self._many = list(self._qa_rows)

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._many

    # Single match -> RESOLVE_OK
    ids, code = di._resolve_stream_identity(_Cur([(101,)]), "55")
    assert (ids, code) == ([101], di.RESOLVE_OK)
    qa_sql, qa_params = captured[-1]
    assert "source_host = %s AND session_id = %s AND source_event_id = %s" in qa_sql
    assert "(source_host IS NULL OR source_event_id IS NULL) AND source_id = ANY(%s)" in qa_sql
    assert qa_params == (["qa_sync/hermes/s1/e1", "qa_import/hermes/s1/e1"], "hermes", "s1", "e1")

    # Duplicate pre-upgrade legacy rows -> SOURCE_AMBIGUOUS (fail-closed)
    ids2, code2 = di._resolve_stream_identity(_Cur([(101,), (102,)]), "55")
    assert (ids2, code2) == ([], di.SOURCE_AMBIGUOUS)


# ── 4. Real PostgreSQL 16 integration tests ────────────────────────────────


def _resolve_real_pg_connect():
    try:
        from psycopg2._psycopg import connect as _c_connect  # type: ignore

        return _c_connect
    except ImportError:
        pass
    try:
        from psycopg2._psycopg import _connect as _c_connect  # type: ignore

        return _c_connect
    except ImportError:
        pass
    import psycopg2

    return psycopg2.connect


_REAL_PG_CONNECT = _resolve_real_pg_connect()


def _real_pg_connect(dsn: str):
    return _REAL_PG_CONNECT(dsn)


@pytest.fixture()
def pg_canonical_env():
    dsn, _parsed = require_pg_test_dsn(
        "HIPPOCAMPUS_CI_PG_DSN",
        allow_module_level=False,
        skip_context="canonical qa_pairs PostgreSQL 16 integration test",
    )
    conn = _real_pg_connect(dsn)
    conn.autocommit = False
    tag = f"qacanon_{uuid.uuid4().hex[:10]}"

    class _SimplePool:
        def lease(self, timeout: float = 5.0):
            c = _real_pg_connect(dsn)
            c.autocommit = False

            class _Lease:
                connection = c

                def close(self):
                    try:
                        c.close()
                    except Exception:
                        pass

            return _Lease()

    try:
        yield dsn, conn, _SimplePool(), tag
    finally:
        try:
            conn.rollback()
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM public.explicit_memories WHERE memory_id LIKE %s",
                    (f"mem_{tag}%",),
                )
                cur.execute(
                    "DELETE FROM public.qa_pairs WHERE session_id LIKE %s",
                    (f"{tag}%",),
                )
                cur.execute(
                    "DELETE FROM public.conversation_stream WHERE session_id LIKE %s",
                    (f"{tag}%",),
                )
            conn.commit()
        finally:
            conn.close()


def _make_live_core(dsn: str, *, embed_vec: list[float] | None = None, monkeypatch=None):
    from v3core import V3Core

    class _LivePg:
        pool = object()

        @contextlib.contextmanager
        def lease(self, timeout=None):
            c = _real_pg_connect(dsn)
            c.autocommit = False
            try:
                yield c
            finally:
                c.close()

    core = object.__new__(V3Core)
    core._pg = _LivePg()
    core._config = {"embedding": {"provider": "test", "model": "m1"}} if embed_vec else {}
    core._topic_v2_baseline_checked = True
    core._is_core_fenced = lambda: False
    core.schema_status = lambda: None
    core._schema_readiness = lambda _conn: None
    core._is_topic_v2_enabled = lambda _cfg: False
    core._is_topic_v2_backfill_enabled = lambda _cfg: False
    core._mark_qa_embedding_started = lambda *a, **kw: None
    core._mark_qa_embedding_success_pending_db = lambda *a, **kw: None
    core._mark_qa_embedding_failure = lambda *a, **kw: None
    core._ack_qa_pending = lambda *a, **kw: None

    if embed_vec is not None and monkeypatch is not None:
        import v3core
        import v3core.embed_chunks as ec
        import v3core.embedding as emb_mod
        import v3core.pg_store as pg_store

        monkeypatch.setattr(v3core, "safe_embed_cfg", lambda _cfg: {"model": "m1"})
        monkeypatch.setattr(
            emb_mod, "embed_batch", lambda texts, cfg, **kw: [embed_vec for _ in texts]
        )
        monkeypatch.setattr(pg_store, "_resolve_embed_cfg", lambda _cfg: ("fp-pg-test", len(embed_vec)))
        monkeypatch.setattr(
            ec,
            "build_qa_embedding_representation",
            lambda q, a, cfg, short_text_for_emb="": SimpleNamespace(
                is_long=False, embed_text=short_text_for_emb, chunks=[]
            ),
        )
    return core


@pytest.mark.pg_integration
def test_pg16_live_then_import_leaves_one_row_and_increments_deduped(pg_canonical_env):
    from v3core.importers.qa_pairing import QAPair, emit_qa_pairs, emit_qa_pairs_bulk

    dsn, conn, pool, tag = pg_canonical_env
    sess = f"{tag}_l2i"
    host = "hermes"
    ev = "ev-100"

    core = _make_live_core(dsn)
    core._flush_pending_qa(
        sess,
        {
            "q": "live question",
            "a": "live answer",
            "q_turn": 1,
            "q_msg_id": ev,
            "host": host,
            "q_ts": datetime.now(timezone.utc).isoformat(),
        },
    )

    pair = QAPair(
        host=host,
        session_id=sess,
        question="live question",
        answer="live answer",
        q_event_id=ev,
        turn_id=1,
        occurred_at=datetime.now(timezone.utc).isoformat(),
        source_id=f"qa_import/{host}/{sess}/{ev}",
    )

    stats1 = _FakeStats()
    emit_qa_pairs(pool=pool, pairs=[pair], stats=stats1)
    assert stats1.qa_pairs_derived == 0
    assert stats1.deduped == 1
    assert not stats1.errors

    stats2 = _FakeStats()
    emit_qa_pairs_bulk(pool=pool, pairs=[pair], stats=stats2)
    assert stats2.qa_pairs_derived == 0
    assert stats2.deduped == 1
    assert not stats2.errors

    with conn.cursor() as cur:
        cur.execute(
            "SELECT source_id, source_host, source_event_id FROM public.qa_pairs WHERE session_id = %s",
            (sess,),
        )
        rows = cur.fetchall()
    assert len(rows) == 1
    assert rows[0] == (f"qa_sync/{host}/{sess}/{ev}", host, ev)


@pytest.mark.pg_integration
def test_pg16_import_then_live_repairs_embedding_without_duplicate(pg_canonical_env, monkeypatch):
    from v3core.importers.qa_pairing import QAPair, emit_qa_pairs

    dsn, conn, pool, tag = pg_canonical_env
    sess = f"{tag}_i2l"
    host = "hermes"
    ev = "ev-200"

    pair = QAPair(
        host=host,
        session_id=sess,
        question="imported question",
        answer="imported answer",
        q_event_id=ev,
        turn_id=1,
        occurred_at=datetime.now(timezone.utc).isoformat(),
        source_id=f"qa_import/{host}/{sess}/{ev}",
    )
    stats = _FakeStats()
    emit_qa_pairs(pool=pool, pairs=[pair], stats=stats)
    assert stats.qa_pairs_derived == 1

    with conn.cursor() as cur:
        cur.execute("SELECT embedding IS NULL FROM public.qa_pairs WHERE session_id = %s", (sess,))
        assert cur.fetchone() == (True,)

    vec = [0.01] * 1024
    core = _make_live_core(dsn, embed_vec=vec, monkeypatch=monkeypatch)
    core._flush_pending_qa(
        sess,
        {
            "q": "imported question",
            "a": "imported answer",
            "q_turn": 1,
            "q_msg_id": ev,
            "host": host,
            "q_ts": datetime.now(timezone.utc).isoformat(),
        },
    )

    with conn.cursor() as cur:
        cur.execute(
            "SELECT source_id, source_host, source_event_id, embedding IS NOT NULL, embed_model "
            "FROM public.qa_pairs WHERE session_id = %s",
            (sess,),
        )
        rows = cur.fetchall()
    assert len(rows) == 1
    assert rows[0] == (f"qa_import/{host}/{sess}/{ev}", host, ev, True, "fp-pg-test")


@pytest.mark.pg_integration
def test_pg16_concurrent_live_and_import_commit_cleanly_with_one_row(pg_canonical_env):
    from v3core.importers.qa_pairing import QAPair, emit_qa_pairs

    dsn, conn, pool, tag = pg_canonical_env
    sess = f"{tag}_race"
    host = "hermes"
    ev = "ev-300"

    core = _make_live_core(dsn)
    pair = QAPair(
        host=host,
        session_id=sess,
        question="concurrent question",
        answer="concurrent answer",
        q_event_id=ev,
        turn_id=1,
        occurred_at=datetime.now(timezone.utc).isoformat(),
        source_id=f"qa_import/{host}/{sess}/{ev}",
    )
    stats = _FakeStats()
    barrier = threading.Barrier(2)
    errors: list[BaseException] = []

    def run_live():
        try:
            barrier.wait(timeout=5.0)
            core._flush_pending_qa(
                sess,
                {
                    "q": "concurrent question",
                    "a": "concurrent answer",
                    "q_turn": 1,
                    "q_msg_id": ev,
                    "host": host,
                    "q_ts": datetime.now(timezone.utc).isoformat(),
                },
            )
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def run_import():
        try:
            barrier.wait(timeout=5.0)
            emit_qa_pairs(pool=pool, pairs=[pair], stats=stats)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=run_live)
    t2 = threading.Thread(target=run_import)
    t1.start()
    t2.start()
    t1.join(timeout=15.0)
    t2.join(timeout=15.0)

    assert not errors
    assert not stats.errors

    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, source_host, source_event_id FROM public.qa_pairs WHERE session_id = %s",
            (sess,),
        )
        rows = cur.fetchall()
    assert len(rows) == 1
    assert rows[0][1:] == (host, ev)


@pytest.mark.pg_integration
def test_pg16_invalidation_and_evidence_resolver_ok_and_legacy_ambiguous(pg_canonical_env):
    from v3core import derived_invalidation as di
    from v3core import evidence_resolver as er
    from v3core.importers.qa_pairing import QAPair, emit_qa_pairs

    dsn, conn, pool, tag = pg_canonical_env
    sess = f"{tag}_res"
    host = "hermes"
    ev_ok = "ev-400"
    ev_leg = "ev-401"

    # 1. Turn touched by both live sync and import -> 1 canonical QA row -> RESOLVE_OK
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO public.conversation_stream (session_id, role, content, host, event_id, session_source) "
            "VALUES (%s, 'user', 'q ok', %s, %s, 'tui') RETURNING id",
            (sess, host, ev_ok),
        )
        stream_ok_id = cur.fetchone()[0]
    conn.commit()

    core = _make_live_core(dsn)
    core._flush_pending_qa(
        sess,
        {
            "q": "q ok",
            "a": "a ok",
            "q_turn": 1,
            "q_msg_id": ev_ok,
            "host": host,
            "q_ts": datetime.now(timezone.utc).isoformat(),
        },
    )
    emit_qa_pairs(
        pool=pool,
        pairs=[
            QAPair(
                host=host,
                session_id=sess,
                question="q ok",
                answer="a ok",
                q_event_id=ev_ok,
                turn_id=1,
                occurred_at=datetime.now(timezone.utc).isoformat(),
                source_id=f"qa_import/{host}/{sess}/{ev_ok}",
            )
        ],
        stats=_FakeStats(),
    )

    # 2. Pre-upgrade legacy database state: two NULL-canonical rows -> SOURCE_AMBIGUOUS
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO public.conversation_stream (session_id, role, content, host, event_id, session_source) "
            "VALUES (%s, 'user', 'q leg', %s, %s, 'tui') RETURNING id",
            (sess, host, ev_leg),
        )
        stream_leg_id = cur.fetchone()[0]
        cur.execute(
            "INSERT INTO public.qa_pairs (source_id, session_id, question, answer, source_host, source_event_id) "
            "VALUES (%s, %s, 'q leg', 'a leg', NULL, NULL), (%s, %s, 'q leg', 'a leg', NULL, NULL)",
            (f"qa_sync/{host}/{sess}/{ev_leg}", sess, f"qa_import/{host}/{sess}/{ev_leg}", sess),
        )
        mem_ok = f"mem_{tag}_ok"
        mem_amb = f"mem_{tag}_amb"
        cur.execute(
            "INSERT INTO public.explicit_memories (memory_id, category, title, content, provenance, status) "
            "VALUES (%s, 'fact', 'ok', 'ok', %s::jsonb, 'active'), "
            "       (%s, 'fact', 'amb', 'amb', %s::jsonb, 'active')",
            (
                mem_ok,
                f'{{"scope": "global", "source_conversation_stream_id": "{stream_ok_id}"}}',
                mem_amb,
                f'{{"scope": "global", "source_conversation_stream_id": "{stream_leg_id}"}}',
            ),
        )
    conn.commit()

    qa_ids_ok, code_ok = di.resolve_source_qa_ids(
        core._pg, {"source_conversation_stream_id": str(stream_ok_id)}
    )
    assert code_ok == di.RESOLVE_OK
    assert len(qa_ids_ok) == 1

    qa_ids_amb, code_amb = di.resolve_source_qa_ids(
        core._pg, {"source_conversation_stream_id": str(stream_leg_id)}
    )
    assert code_amb == di.SOURCE_AMBIGUOUS
    assert qa_ids_amb == []

    with conn.cursor() as cur:
        res_ok, res_amb = er.resolve_batch(
            cur, [("explicit_memory", mem_ok), ("explicit_memory", mem_amb)]
        )
        assert res_ok.source_status == er.RESOLVE_OK
        assert len(res_ok.sources) == 1
        assert res_ok.sources[0].stream_id == stream_ok_id
        assert res_amb.source_status == er.SOURCE_AMBIGUOUS


def test_resolve_stream_identity_falls_back_on_42703_missing_canonical_columns():
    """Pre-upgrade DBs lacking source_host/source_event_id fall back cleanly to source_id = ANY(%s)."""
    from v3core import derived_invalidation as di

    calls: list[tuple[str, tuple]] = []
    rollbacks = 0

    class _Conn:
        autocommit = False

        def rollback(self):
            nonlocal rollbacks
            rollbacks += 1

    class _Cur:
        connection = _Conn()

        def __init__(self):
            self._one = None
            self._many = []

        def execute(self, sql: str, params=()):
            calls.append((sql, tuple(params)))
            if "FROM public.conversation_stream" in sql:
                self._one = ("user", "pi", "s1", "e1")
                self._many = []
                return
            if "source_host" in sql:
                err = RuntimeError('column "source_host" does not exist')
                err.pgcode = "42703"  # type: ignore[attr-defined]
                raise err
            if "WHERE source_id = ANY(%s)" in sql:
                self._many = [(42,)]
                return
            raise AssertionError(f"unexpected SQL: {sql}")

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    qa_ids, status = di._resolve_stream_identity(_Cur(), "7")
    assert status == di.RESOLVE_OK
    assert qa_ids == [42]
    assert rollbacks == 1
    assert any("WHERE source_id = ANY(%s)" in sql for sql, _ in calls)
