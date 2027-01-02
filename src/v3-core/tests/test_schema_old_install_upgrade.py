"""Existing-install upgrade: an old database, the formal entry, real PostgreSQL.

These are the regressions the 2026-10-19 incident demanded and that no offline
test can honestly provide:

  1. **only ``qa_pairs.merged_event_ids`` missing** — every other table and
     column present. The writer must be blocked, the doctor and the health check
     must say so, and the pending marker must survive;
  2. **stale ledger** — a ``v0.2`` row on a database that lacks everything added
     afterwards. A ledger row must never be read as "current schema";
  3. **the formal upgrade entry migrates an old database** — ``hippocampus
     upgrade --dry-run`` then ``--apply``, the same code path an operator runs,
     must converge the schema, keep existing rows byte-identical, and be a no-op
     on a second run.

Opt-in, and deliberately hard to point at anything real
-------------------------------------------------------
Set ``SCHEMA_CONTRACT_PG_DSN`` at a **disposable** database:

    SCHEMA_CONTRACT_PG_DSN=postgresql://user:pw@127.0.0.1:55434/hpmig

The fixture drops and recreates ``public``, so the safety gate refuses anything
that is not loopback, not a non-production port, or not named ``hpmig*``. These
tests never run in CI (no service) and never touch the Hermes host.
"""
from __future__ import annotations

import io
import json
import os
from contextlib import redirect_stdout
from urllib.parse import unquote, urlparse

import pytest

from _pg_dsn import (
    LOOPBACK_HOSTS as LOOPBACK,
    parse_pg_dsn as _parse_pg_dsn,
    validate_disposable_pg_dsn,
)

pytestmark = pytest.mark.pg_schema_upgrade

# Captured at import time: tests/conftest.py replaces psycopg2.connect with a
# guard for the whole session, so the real symbol must be kept before that.
try:
    import psycopg2 as _psycopg2
    _ORIGINAL_CONNECT = _psycopg2.connect
except Exception:  # noqa: BLE001 - psycopg2 is a hard dep, but never mask it
    _ORIGINAL_CONNECT = None
if getattr(_ORIGINAL_CONNECT, "__name__", "") == "_blocked":
    # Collected after another test module already triggered the guard.
    _ORIGINAL_CONNECT = None

DSN_ENV = "SCHEMA_CONTRACT_PG_DSN"
DSN = os.environ.get(DSN_ENV, "").strip()

PRODUCTION_PORT = 5433
DB_PREFIX = "hpmig"


def _parse(dsn: str) -> dict:
    parsed = _parse_pg_dsn(dsn)
    port_raw = parsed.get("port", "")
    return {
        "host": parsed.get("host", ""),
        "port": int(port_raw) if str(port_raw).isdigit() else 0,
        "database": parsed.get("dbname", parsed.get("database", "")),
        "user": parsed.get("user", ""),
        "password": parsed.get("password", ""),
    }


def _rejection(dsn: str) -> str:
    if not dsn:
        return "not set"
    ok, reason, _ = validate_disposable_pg_dsn(
        dsn,
        env_label=DSN_ENV,
        forbid_production_db=True,
        required_db_prefix=DB_PREFIX,
    )
    return "" if ok else reason


_REJECTION = _rejection(DSN)


def _real_connect(**kwargs):
    """The unpatched connect, bypassing the tests-wide psycopg2 guard."""
    if _ORIGINAL_CONNECT is not None:
        return _ORIGINAL_CONNECT(**kwargs)
    try:
        from psycopg2._psycopg import connect as _c_connect  # type: ignore
        return _c_connect(**kwargs)
    except ImportError:
        from psycopg2._psycopg import _connect as _c_connect  # type: ignore
        from psycopg2.extensions import make_dsn
        dsn_kwargs = dict(kwargs)
        if "database" in dsn_kwargs and "dbname" not in dsn_kwargs:
            dsn_kwargs["dbname"] = dsn_kwargs.pop("database")
        return _c_connect(make_dsn(**dsn_kwargs))


def _setup_disposable_install(monkeypatch, seed_fn):
    """Connect to the disposable hpmig* database, reset public, and seed it."""
    if not DSN:
        pytest.skip(f"{DSN_ENV} not set — real-PG upgrade cases are opt-in")
    if _REJECTION:
        pytest.skip(f"{DSN_ENV} rejected by the safety gate: {_REJECTION}")

    parsed = _parse(DSN)
    conn = _real_connect(
        host=parsed["host"], port=parsed["port"], dbname=parsed["database"],
        user=parsed["user"], password=parsed["password"], connect_timeout=5,
        # Fail fast rather than hang if some other connection still holds a
        # lock on the fixture schema.
        options="-c lock_timeout=8000 -c statement_timeout=60000",
    )
    with conn.cursor() as cur:
        cur.execute("SELECT current_database()")
        assert cur.fetchone()[0].startswith(DB_PREFIX), "refusing a non-fixture database"
    conn.commit()

    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute("DROP SCHEMA IF EXISTS public CASCADE")
        cur.execute("CREATE SCHEMA public")
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        seed_fn(cur)
    # Stays in autocommit: an idle read transaction here would hold ACCESS
    # SHARE on the fixture tables and deadlock the upgrade's ALTER TABLE.

    # The tests-wide guard blocks psycopg2.connect; every consumer
    # (schema_contract.probe via doctor / upgrade / health) goes through it.
    import psycopg2

    def _factory(*args, **kwargs):
        if args or not kwargs:
            return _real_connect(**parsed)
        kwargs.pop("database", None)
        return _real_connect(**{**kwargs, "dbname": parsed["database"]})

    monkeypatch.setattr(psycopg2, "connect", _factory)
    return {"parsed": parsed, "conn": conn, "dsn": DSN}


@pytest.fixture()
def old_install(monkeypatch):
    """A database shaped like the pre-upgrade v0.2 production install."""

    def _seed(cur):
        for statement in _OLD_INSTALL_SQL:
            cur.execute(statement)
        for artifact in ("explicit_memories.sql", "qa_embedding_chunks.sql"):
            from v3core.distribution_cli import _package_sql
            cur.execute(_package_sql(artifact))
        cur.execute(
            "INSERT INTO public.schema_versions (version, description, applied_at) "
            "VALUES ('v0.2', 'additive existing-install upgrade', "
            "'2026-09-18T15:38:36+00:00')"
        )
        # Rows that must survive the upgrade untouched.
        cur.execute(
            "INSERT INTO public.qa_pairs (session_id, question, answer) VALUES "
            "('sess-old', '项目代号是什么', '北极星'), "
            "('sess-old', '第二问', '第二答')"
        )
        cur.execute(
            "INSERT INTO public.conversation_stream (session_id, role, content, trigger) "
            "VALUES ('sess-old', 'user', '项目代号是什么', 'live_buffer')"
        )
        cur.execute(
            "INSERT INTO public.topics (topic_id, title, summary, body) "
            "VALUES ('t_old', '旧主题', '摘要', '正文')"
        )

    env = _setup_disposable_install(monkeypatch, _seed)
    try:
        yield env
    finally:
        try:
            env["conn"].close()
        except Exception:  # noqa: BLE001
            pass


@pytest.fixture()
def intermediate_v4_install(monkeypatch):
    """An intermediate v4.x database that already has post-v0.2 tables without later columns.

    Models an existing install that already created ``derived_memory_invalidations``
    (pre-v4.27.0, without ``rebuilt_from_memory_id``), ``session_checkpoints``
    (v4.6.0, without ``agent_id``/``project_id``/``scope``), ``topic_claims``
    (without ``effective_at``/``recorded_superseded_at``/``recorded_payload_at``),
    ``topic_v2_state`` (without ``reprocess_qa_ids``/``reprocess_qa_versions``/
    ``dead_letter_qa_ids``), and ``topics`` (without ``created_at``), with a
    v0.4 ledger.
    """

    def _seed(cur):
        for statement in _INTERMEDIATE_V4_SQL:
            cur.execute(statement)
        from v3core.distribution_cli import _package_sql
        for artifact in (
            "explicit_memories.sql",
            "memory_relations.sql",
            "qa_embedding_chunks.sql",
            "observation_embedding_chunks.sql",
            "embedding_failures.sql",
            "assistant_deliveries.sql",
        ):
            cur.execute(_package_sql(artifact))
        for ver, desc in (
            ("v0.2", "v0.2 base"),
            ("v0.3", "v0.3 memory_relations"),
            ("v0.4", "v0.4 cumulative contract"),
        ):
            cur.execute(
                "INSERT INTO public.schema_versions (version, description) "
                "VALUES (%s, %s)",
                (ver, desc),
            )
        # Seed rows across base and post-v0.2 tables to confirm zero data loss.
        cur.execute(
            "INSERT INTO public.qa_pairs (session_id, question, answer) "
            "VALUES ('sess-v4', '当前阶段是什么', 'v4中间版本')"
        )
        cur.execute(
            "INSERT INTO public.topics (topic_id, title, summary, body) "
            "VALUES ('t_v4', 'v4主题', '摘要', '正文')"
        )
        cur.execute(
            "INSERT INTO public.derived_memory_invalidations "
            "(invalidation_id, correction_id, derived_kind, derived_id, "
            "source_memory_id, state) VALUES "
            "('inv_v4_1', 'cor_v4_1', 'topic', 't_v4', 'mem_a', 'stale')"
        )
        cur.execute(
            "INSERT INTO public.session_checkpoints "
            "(checkpoint_id, session_id, goal, summary) VALUES "
            "('chk_v4_1', 'sess-v4', '保留上下文', 'v4检查点')"
        )
        cur.execute(
            "INSERT INTO public.topic_claims "
            "(claim_id, topic_id, claim_text) VALUES "
            "('clm_v4_1', 't_v4', '旧版声明')"
        )
        cur.execute(
            "INSERT INTO public.topic_v2_state (state_key, last_qa_id, topic_count) "
            "VALUES ('global', 42, 1)"
        )

    env = _setup_disposable_install(monkeypatch, _seed)
    try:
        yield env
    finally:
        try:
            env["conn"].close()
        except Exception:  # noqa: BLE001
            pass


_OLD_INSTALL_SQL = (
    """
    CREATE TABLE public.qa_pairs (
        id BIGSERIAL PRIMARY KEY,
        session_id TEXT,
        question TEXT NOT NULL,
        answer TEXT,
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        embedding VECTOR(1024)
    )
    """,
    """
    CREATE TABLE public.conversation_stream (
        id BIGSERIAL PRIMARY KEY,
        session_id TEXT,
        role TEXT,
        content TEXT,
        trigger TEXT,
        turn_id INTEGER,
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        source TEXT,
        embedding VECTOR(1024),
        tool_calls JSONB NOT NULL DEFAULT '[]'::jsonb,
        tool_results JSONB NOT NULL DEFAULT '[]'::jsonb
    )
    """,
    """
    CREATE TABLE public.topics (
        topic_id TEXT PRIMARY KEY,
        title TEXT NOT NULL DEFAULT '',
        summary TEXT NOT NULL DEFAULT '',
        body TEXT NOT NULL DEFAULT '',
        keywords TEXT[] NOT NULL DEFAULT '{}'::text[],
        embedding VECTOR(1024),
        status TEXT NOT NULL DEFAULT 'active',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE public.topic_entries (
        id BIGSERIAL PRIMARY KEY,
        topic_id TEXT NOT NULL,
        seq INTEGER NOT NULL DEFAULT 0,
        question TEXT NOT NULL DEFAULT '',
        answer TEXT NOT NULL DEFAULT '',
        source TEXT DEFAULT 'user',
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        embedding VECTOR(1024),
        message_id TEXT,
        confidence REAL DEFAULT 0.5
    )
    """,
    """
    CREATE TABLE public.observation_notes (
        id BIGSERIAL PRIMARY KEY,
        version TEXT NOT NULL,
        content TEXT NOT NULL,
        source_qa_range INT8RANGE,
        prev_id BIGINT,
        links JSONB NOT NULL DEFAULT '[]'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        embedding VECTOR(1024)
    )
    """,
    """
    CREATE TABLE public.yin_paragraphs (
        id SERIAL PRIMARY KEY,
        yin_version TEXT,
        section TEXT,
        content TEXT,
        embedding VECTOR(1024),
        created_at TIMESTAMP NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE public.schema_versions (
        version TEXT PRIMARY KEY,
        description TEXT NOT NULL DEFAULT '',
        applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        applied_by TEXT NOT NULL DEFAULT 'hippocampus upgrade'
    )
    """,
)


_INTERMEDIATE_V4_SQL = (
    """
    CREATE TABLE public.qa_pairs (
        id BIGSERIAL PRIMARY KEY,
        source_id TEXT,
        source_host TEXT,
        source_event_id TEXT,
        session_id TEXT,
        turn_id INTEGER,
        question TEXT NOT NULL,
        answer TEXT,
        chars INTEGER,
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        source TEXT NOT NULL DEFAULT 'live_sync',
        tool_calls JSONB NOT NULL DEFAULT '[]'::jsonb,
        tool_results JSONB NOT NULL DEFAULT '[]'::jsonb,
        merged_event_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
        embedding VECTOR(1024),
        embed_model TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE public.conversation_stream (
        id BIGSERIAL PRIMARY KEY,
        session_id TEXT,
        role TEXT,
        content TEXT,
        trigger TEXT,
        turn_id INTEGER,
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        source TEXT,
        embedding VECTOR(1024),
        tool_calls JSONB NOT NULL DEFAULT '[]'::jsonb,
        tool_results JSONB NOT NULL DEFAULT '[]'::jsonb,
        host TEXT,
        event_id TEXT,
        host_turn_id TEXT
    )
    """,
    """
    CREATE TABLE public.topics (
        topic_id TEXT PRIMARY KEY,
        title TEXT NOT NULL DEFAULT '',
        summary TEXT NOT NULL DEFAULT '',
        body TEXT NOT NULL DEFAULT '',
        keywords TEXT[] NOT NULL DEFAULT '{}'::text[],
        embedding VECTOR(1024),
        embed_model TEXT,
        status TEXT NOT NULL DEFAULT 'active',
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        note_ref TEXT,
        last_observer_ts TIMESTAMPTZ
    )
    """,
    """
    CREATE TABLE public.topic_entries (
        id BIGSERIAL PRIMARY KEY,
        topic_id TEXT NOT NULL,
        seq INTEGER NOT NULL DEFAULT 0,
        question TEXT NOT NULL DEFAULT '',
        answer TEXT NOT NULL DEFAULT '',
        source TEXT DEFAULT 'user',
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        embedding VECTOR(1024),
        embed_model TEXT,
        source_qa_id BIGINT,
        message_id TEXT,
        confidence REAL DEFAULT 0.5
    )
    """,
    """
    CREATE TABLE public.observation_notes (
        id BIGSERIAL PRIMARY KEY,
        version TEXT NOT NULL,
        content TEXT NOT NULL,
        source_qa_range INT8RANGE,
        prev_id BIGINT,
        links JSONB NOT NULL DEFAULT '[]'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        embedding VECTOR(1024),
        embed_model TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE public.yin_paragraphs (
        id SERIAL PRIMARY KEY,
        yin_version TEXT,
        section TEXT,
        content TEXT,
        embedding VECTOR(1024),
        embed_model TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMP NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE public.derived_memory_invalidations (
        invalidation_id TEXT PRIMARY KEY,
        correction_id TEXT NOT NULL,
        relation_id TEXT,
        canonical_qa_id BIGINT,
        input_source_kind TEXT CHECK (input_source_kind IN ('conversation_stream', 'qa_pairs')),
        input_source_id TEXT,
        derived_kind TEXT NOT NULL CHECK (derived_kind IN ('topic', 'observer_note', 'yin_paragraph')),
        derived_id TEXT NOT NULL,
        source_memory_id TEXT NOT NULL,
        replacement_memory_id TEXT,
        state TEXT NOT NULL CHECK (state IN ('stale', 'pending_rebuild', 'rebuilt', 'unresolved')),
        reason TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        resolved_at TIMESTAMPTZ,
        replacement_derived_id TEXT
    )
    """,
    """
    CREATE TABLE public.session_checkpoints (
        checkpoint_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        parent_session_id TEXT NOT NULL DEFAULT '',
        host TEXT NOT NULL DEFAULT 'legacy',
        trigger TEXT NOT NULL DEFAULT 'manual',
        goal TEXT NOT NULL DEFAULT '',
        summary TEXT NOT NULL DEFAULT '',
        decisions JSONB NOT NULL DEFAULT '[]'::jsonb,
        completed_steps JSONB NOT NULL DEFAULT '[]'::jsonb,
        open_questions JSONB NOT NULL DEFAULT '[]'::jsonb,
        next_steps JSONB NOT NULL DEFAULT '[]'::jsonb,
        active_entities JSONB NOT NULL DEFAULT '[]'::jsonb,
        evidence_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
        turn_count INTEGER NOT NULL DEFAULT 0,
        message_count INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE public.topic_claims (
        claim_id TEXT PRIMARY KEY,
        topic_id TEXT NOT NULL,
        claim_text TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'fact',
        status TEXT NOT NULL DEFAULT 'active',
        replaced_by_claim_id TEXT NOT NULL DEFAULT '',
        supersede_reason TEXT NOT NULL DEFAULT '',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        superseded_at TIMESTAMPTZ
    )
    """,
    """
    CREATE TABLE public.topic_claim_evidence (
        claim_id TEXT NOT NULL,
        topic_id TEXT NOT NULL,
        qa_id BIGINT NOT NULL,
        relation TEXT NOT NULL DEFAULT 'supports',
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (claim_id, qa_id, relation)
    )
    """,
    """
    CREATE TABLE public.topic_v2_state (
        state_key TEXT PRIMARY KEY,
        last_qa_id BIGINT NOT NULL DEFAULT 0,
        topic_count INTEGER NOT NULL DEFAULT 0,
        failed_qa_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE public.schema_versions (
        version TEXT PRIMARY KEY,
        description TEXT NOT NULL DEFAULT '',
        applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        applied_by TEXT NOT NULL DEFAULT 'hippocampus upgrade'
    )
    """,
)


def _assert_all_public_indexes_valid(conn) -> None:
    """Assert every index in pg_index for schema 'public' has indisvalid = true."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.relname, i.indisvalid
            FROM pg_index i
            JOIN pg_class c ON c.oid = i.indexrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public'
            ORDER BY c.relname
            """
        )
        rows = cur.fetchall()
    assert rows, "expected indexes in public schema after upgrade"
    invalid = [name for name, valid in rows if not valid]
    assert not invalid, f"invalid indexes found in pg_index after upgrade: {invalid}"


def _probe(conn):
    from v3core import schema_contract as sc
    return sc.probe(conn)


# ---------------------------------------------------------------------------
# 1 + 2: the shape of a stale install, and what every surface says about it
# ---------------------------------------------------------------------------
def test_old_install_is_not_ready_and_blocks_writes(old_install):
    status = _probe(old_install["conn"])

    assert not status.ready
    assert status.write_blocked, "a database that cannot take the QA INSERT must block writes"
    # The exact production gap.
    assert "merged_event_ids" in status.missing_columns["qa_pairs"]
    # The sidecars an old install never had.
    for table in ("memory_relations", "derived_memory_invalidations",
                  "assistant_deliveries", "observation_embedding_chunks",
                  "embedding_failures"):
        assert table in status.missing_tables
    # The ledger is there but does not describe this schema.
    assert status.ledger_table_present
    assert status.missing_ledger_versions == ("v0.3", "v0.4", "v0.5")


def test_only_merged_event_ids_missing_blocks_writes(old_install):
    """Variant: everything present except the one column the writer names."""
    from v3core import schema_contract as sc

    conn = old_install["conn"]
    # Bring the install to the full contract first, then remove exactly one
    # write-critical column — the narrowest possible production shape.
    assert _apply_via_cli(old_install) == 0
    with conn.cursor() as cur:
        cur.execute("ALTER TABLE public.qa_pairs DROP COLUMN merged_event_ids")

    status = _probe(conn)
    assert not status.ready
    assert status.write_blocked
    assert status.missing_columns == {"qa_pairs": ("merged_event_ids",)}
    assert not status.missing_tables
    assert sc.load_contract().version in status.ledger_versions


def test_doctor_and_health_report_the_gap(old_install):
    from v3core import doctor_full
    from v3core import schema_contract as sc
    from v3core.reliability import health

    parsed = old_install["parsed"]
    schema = doctor_full._check_schema_version(parsed, 5.0)
    assert schema["status"] == "fail"
    assert "merged_event_ids" in schema["detail"] or any(
        "merged_event_ids" in cols
        for cols in schema["evidence"].get("missing_columns", {}).values()
    )

    migration = doctor_full._check_migration_state(parsed, 5.0)
    assert migration["status"] == "fail"
    assert {"v0.3", "v0.4", "v0.5"} <= set(migration["evidence"]["missing"])

    missing = health._missing_columns(
        old_install["conn"], sc.load_contract().required_columns()
    )
    assert "merged_event_ids" in missing["qa_pairs"]


# ---------------------------------------------------------------------------
# 3: the formal upgrade entry actually migrates the old database
# ---------------------------------------------------------------------------
def _run_cli(argv):
    from v3core import distribution_cli as dc

    buf = io.StringIO()
    with redirect_stdout(buf):
        code = dc.main(argv)
    text = buf.getvalue()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = {"_stdout": text}
    return code, payload


def _apply_via_cli(old_install):
    """dry-run → apply through the real CLI parser and apply path."""
    dsn = old_install["dsn"]
    code, plan = _run_cli(["upgrade", "--target", dsn, "--dry-run"])
    assert code in (0, 1), plan
    sha = plan["plan_sha256"]

    code, applied = _run_cli(
        [
            "upgrade", "--target", dsn, "--apply",
            "--allow-production-write", "--confirm-plan-sha", sha,
        ]
    )
    assert code == 0, applied
    assert applied["result"]["applied"] is True, applied
    return 0


_REQUIRED_OK_DOCTOR_CHECKS: tuple[str, ...] = (
    "db_reachable",
    "pg_version",
    "pgvector_available",
    "schema_tables",
    "schema_columns_and_ledger",
)

# The 19 v0.2 base-table indexes intentionally omitted by _OLD_INSTALL_SQL.
_V0_2_OMITTED_BASE_INDEXES: frozenset[str] = frozenset({
    "conversation_stream_embedding_ivfflat",
    "conversation_stream_session_role_ts_idx",
    "conversation_stream_session_ts_idx",
    "observation_notes_created_at_idx",
    "observation_notes_embedding_ivfflat",
    "observation_notes_version_idx",
    "qa_pairs_embedding_ivfflat",
    "qa_pairs_session_ts_idx",
    "qa_pairs_timestamp_idx",
    "topic_entries_embedding_ivfflat",
    "topic_entries_source_qa_id_idx",
    "topic_entries_topic_idx",
    "topic_entries_topic_seq_idx",
    "topics_embedding_ivfflat",
    "topics_keywords_gin",
    "topics_status_active_idx",
    "topics_updated_at_idx",
    "yin_paragraphs_embedding_ivfflat",
    "yin_paragraphs_yin_version_idx",
})

# Explicit allowlist for environment-only optional adapters/config warnings,
# baseline scope_tables alignment warning, and pg_indexes_valid when only
# v0.2 base-table indexes omitted by _OLD_INSTALL_SQL are absent.
_ALLOWED_DOCTOR_WARNS: frozenset[str] = frozenset({
    "scope_tables",
    "pg_indexes_valid",
    "db_backlogs",
    "mcp_http_auth",
    "host_adapters",
    "hermes_adapter",
    "runtime_integrity",
    "providers_config",
})


def _assert_all_public_indexes_valid(conn) -> None:
    """Assert every index in public schema has pg_index.indisvalid = true and indisready = true."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.relname, i.indisvalid, i.indisready
            FROM pg_index i
            JOIN pg_class c ON c.oid = i.indexrelid
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public'
            ORDER BY c.relname
            """
        )
        rows = cur.fetchall()
    assert rows, "expected at least one public index after upgrade"
    invalid = [name for name, is_valid, _ in rows if not is_valid]
    not_ready = [name for name, _, is_ready in rows if not is_ready]
    assert not invalid, f"invalid public indexes after upgrade: {invalid}"
    assert not not_ready, f"not-ready public indexes after upgrade: {not_ready}"


def _assert_unified_doctor_healthy(dsn: str) -> dict:
    """Execute read-only run_unified_doctor against upgraded PG16 and assert zero fails/unexpected warns."""
    from v3core.doctor_registry import run_unified_doctor

    report = run_unified_doctor(dsn=dsn)
    assert report.get("command") == "doctor", report
    assert report.get("mode") == "unified", report

    checks = report.get("checks") or []
    by_id = {c["id"]: c for c in checks}

    for cid in _REQUIRED_OK_DOCTOR_CHECKS:
        assert cid in by_id, f"missing required unified doctor check: {cid}"
        assert by_id[cid]["status"] == "ok", (
            f"unified doctor check {cid} expected ok, got {by_id[cid]}"
        )

    assert "pg_indexes_valid" in by_id, "missing required unified doctor check: pg_indexes_valid"
    pg_idx = by_id["pg_indexes_valid"]
    assert pg_idx["status"] in ("ok", "warn"), pg_idx
    pg_ev = pg_idx.get("evidence") or {}
    assert pg_ev.get("invalid_indexes") == [], pg_idx
    assert pg_ev.get("not_ready_indexes") == [], pg_idx
    assert pg_ev.get("invalid_pgvector_indexes") == [], pg_idx
    if pg_idx["status"] == "warn":
        assert set(pg_ev.get("missing_canonical") or ()) <= _V0_2_OMITTED_BASE_INDEXES, pg_idx

    # #269 added null_embeddings counting to db_backlogs; _OLD_INSTALL_SQL seeds rows without embeddings.
    assert "db_backlogs" in by_id, "missing required unified doctor check: db_backlogs"
    bl = by_id["db_backlogs"]
    assert bl["status"] in ("ok", "warn"), bl
    bl_ev = bl.get("evidence") or {}
    assert (bl_ev.get("embedding_failures") or {}).get("unresolved_total") == 0, bl
    inv_ev = bl_ev.get("derived_memory_invalidations") or {}
    assert inv_ev.get("unresolved") == 0 and inv_ev.get("pending_rebuild") == 0 and inv_ev.get("stale") == 0, bl
    if bl["status"] == "warn":
        null_tables = set((bl_ev.get("null_embeddings") or {}).get("tables_with_nulls") or ())
        assert null_tables <= {"conversation_stream", "qa_pairs", "topics"}, bl

    fails = [c for c in checks if c.get("status") == "fail"]
    skips = [c for c in checks if c.get("status") == "skip"]
    unexpected_warns = [
        c for c in checks
        if c.get("status") == "warn" and c.get("id") not in _ALLOWED_DOCTOR_WARNS
    ]
    assert report.get("summary", {}).get("fail", -1) == 0 and not fails, (
        f"run_unified_doctor reported fail checks: {fails}"
    )
    assert not skips, f"run_unified_doctor reported unexpected skip checks: {skips}"
    assert not unexpected_warns, (
        f"run_unified_doctor reported unallowlisted warn checks: {unexpected_warns}"
    )
    return report


def test_formal_upgrade_migrates_the_old_install(old_install):
    from v3core import schema_contract as sc

    conn = old_install["conn"]
    with conn.cursor() as cur:
        cur.execute("SELECT question, answer FROM public.qa_pairs ORDER BY id")
        before = cur.fetchall()

    _apply_via_cli(old_install)

    status = _probe(conn)
    assert status.ready, status.summary()
    assert not status.write_blocked
    assert status.missing_ledger_versions == ()
    assert sc.CONTRACT_VERSION in status.ledger_versions
    assert "v0.2" in status.ledger_versions  # history is preserved, not replaced

    # No data rewrite: the rows are byte-identical, and the new columns carry
    # their documented defaults rather than being backfilled with guesses.
    with conn.cursor() as cur:
        cur.execute("SELECT question, answer FROM public.qa_pairs ORDER BY id")
        assert cur.fetchall() == before
        cur.execute(
            "SELECT merged_event_ids, chars FROM public.qa_pairs ORDER BY id"
        )
        for merged, chars in cur.fetchall():
            assert merged == []
            assert chars is None
        cur.execute("SELECT count(*) FROM public.topics")
        assert cur.fetchone()[0] == 1

    # Verify every public index is valid and unified doctor passes over read-only connection.
    _assert_all_public_indexes_valid(conn)
    _assert_unified_doctor_healthy(old_install["dsn"])


def test_formal_upgrade_migrates_intermediate_v4_install(intermediate_v4_install):
    """Intermediate v4.x DB with pre-existing post-v0.2 tables upgrades cleanly."""
    from v3core import schema_contract as sc

    conn = intermediate_v4_install["conn"]
    before_status = _probe(conn)
    assert not before_status.ready
    assert "rebuilt_from_memory_id" in before_status.missing_columns.get(
        "derived_memory_invalidations", ()
    )
    assert "project_id" in before_status.missing_columns.get("session_checkpoints", ())
    assert "created_at" in before_status.missing_columns.get("topics", ())
    assert before_status.missing_ledger_versions == ("v0.5",)

    _apply_via_cli(intermediate_v4_install)

    status = _probe(conn)
    assert status.ready, status.summary()
    assert not status.write_blocked
    assert status.missing_ledger_versions == ()
    assert sc.CONTRACT_VERSION in status.ledger_versions
    assert set(sc.LEDGER_REQUIRED_VERSIONS) <= set(status.ledger_versions)

    # Verify all pre-existing rows survived untouched and new columns are readable.
    with conn.cursor() as cur:
        cur.execute("SELECT question, answer, scope FROM public.qa_pairs")
        assert cur.fetchall() == [("当前阶段是什么", "v4中间版本", None)]
        cur.execute("SELECT topic_id, title, created_at IS NOT NULL FROM public.topics")
        assert cur.fetchall() == [("t_v4", "v4主题", True)]
        cur.execute(
            "SELECT invalidation_id, rebuilt_from_memory_id "
            "FROM public.derived_memory_invalidations"
        )
        assert cur.fetchall() == [("inv_v4_1", None)]
        cur.execute(
            "SELECT checkpoint_id, agent_id, project_id, scope "
            "FROM public.session_checkpoints"
        )
        assert cur.fetchall() == [("chk_v4_1", "", "", "session")]
        cur.execute(
            "SELECT claim_id, effective_at, recorded_superseded_at, recorded_payload_at "
            "FROM public.topic_claims"
        )
        assert cur.fetchall() == [("clm_v4_1", None, None, None)]
        cur.execute(
            "SELECT state_key, last_qa_id, reprocess_qa_ids, dead_letter_qa_ids "
            "FROM public.topic_v2_state"
        )
        assert cur.fetchall() == [("global", 42, [], [])]

    _assert_all_public_indexes_valid(conn)


def test_upgrade_is_idempotent(old_install):
    _apply_via_cli(old_install)

    conn = old_install["conn"]
    with conn.cursor() as cur:
        cur.execute("SELECT question, answer FROM public.qa_pairs ORDER BY id")
        once = cur.fetchall()
        cur.execute("SELECT version FROM public.schema_versions ORDER BY version")
        ledger_once = cur.fetchall()

    _apply_via_cli(old_install)

    with conn.cursor() as cur:
        cur.execute("SELECT question, answer FROM public.qa_pairs ORDER BY id")
        assert cur.fetchall() == once
        cur.execute("SELECT count(*) FROM public.qa_pairs")
        assert cur.fetchone()[0] == len(once), "second run must not duplicate rows"
        cur.execute("SELECT version FROM public.schema_versions ORDER BY version")
        assert cur.fetchall() == ledger_once

    assert _probe(conn).ready
    _assert_all_public_indexes_valid(conn)
    _assert_unified_doctor_healthy(old_install["dsn"])
