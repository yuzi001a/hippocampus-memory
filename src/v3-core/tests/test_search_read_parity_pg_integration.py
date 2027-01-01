# -*- coding: utf-8 -*-
"""Real PostgreSQL 16 + pgvector read-parity integration tests for
``prefetch``, ``handle_v3_search``, and ``handle_v3_get(target="search")``.

Verifies that all three read surfaces stay consistent across:
  - scoped (with ``session_id`` / ``project_id`` / ``agent_id``) and unscoped configs
  - explicit memory correction (supersede old -> create current + derived invalidation)
  - derived topic rebuild (``derived_rebuild.rebuild_topic``)
  - explicit memory & topic archival
  - unscoped ``v1_fallback`` when ``embed_cfg`` is absent or ``TopicRecall.match`` fails
  - unscoped ``v2_topic`` vector recall + topic claim correction + archive

All created rows (conversations, qa_pairs, explicit_memories, memory_relations,
derived_memory_invalidations, topics, topic_entries, topic_claims,
topic_claim_evidence) are tracked by actual created IDs and deleted in ``finally``
blocks so repeated runs on a reused disposable PG16 database pass cleanly.
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any, Callable

import pytest

from _pg_dsn import require_pg_test_dsn

pytestmark = pytest.mark.pg_integration

_TEST_DSN, _DSN_PARTS = require_pg_test_dsn(
    "HIPPOCAMPUS_TOPIC_V2_TEST_DSN",
    skip_context="opt-in isolated-PG search read parity tests",
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))


def _resolve_real_connect() -> Callable[..., Any]:
    """Bypass conftest's public ``psycopg2.connect`` guard for opt-in PG tests."""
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
    import psycopg2 as _psycopg2

    return _psycopg2.connect


_REAL_CONNECT = _resolve_real_connect()


@pytest.fixture(autouse=True)
def _restore_pg_connect(monkeypatch: pytest.MonkeyPatch):
    """Allow real psycopg2.connect to the validated disposable PG16 test DB only."""
    import psycopg2
    from psycopg2.extensions import make_dsn

    allowed_port = str(_DSN_PARTS.get("port", "")).strip()
    allowed_db = str(_DSN_PARTS.get("dbname", "")).strip()

    def _guarded_connect(dsn=None, connection_factory=None, cursor_factory=None, **kwargs):
        dsn_arg = str(dsn or "")
        port = str(kwargs.get("port", "") or "").strip()
        dbname = str(kwargs.get("dbname", "") or kwargs.get("database", "") or "").strip()
        if port == "5433" or "5433" in dsn_arg or dbname == "v3embeddings" or "v3embeddings" in dsn_arg:
            raise AssertionError("Refusing to connect to production port/database")
        if allowed_port and port and port != allowed_port:
            raise AssertionError(f"Unexpected PG port {port!r}; expected {allowed_port!r}")
        if allowed_db and dbname and dbname != allowed_db:
            raise AssertionError(f"Unexpected PG db {dbname!r}; expected {allowed_db!r}")
        built_dsn = make_dsn(dsn, **kwargs) if (kwargs or dsn is not None) else ""
        c_kw = {}
        if connection_factory is not None:
            c_kw["connection_factory"] = connection_factory
        if cursor_factory is not None:
            c_kw["cursor_factory"] = cursor_factory
        return _REAL_CONNECT(built_dsn, **c_kw)

    monkeypatch.setattr(psycopg2, "connect", _guarded_connect)
    yield

from v3core import V3Core  # noqa: E402
from v3core import derived_rebuild as dr  # noqa: E402
from v3core.active_memory_store import (  # noqa: E402
    ActiveMemoryWriter,
    REQUIRED_CORRECTION_AUTHORITY,
)
from v3core.config import from_legacy_dict  # noqa: E402
from v3core.memory_scope import ReadContext  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.revision_guard import invalidate_recall_caches  # noqa: E402
from v3core.tools.api_get import handle_v3_get  # noqa: E402
from v3core.tools.search import handle_v3_search  # noqa: E402
from v3core.tools.topic_correct import handle_v3_topic_correct  # noqa: E402


def _make_pool() -> PgPool:
    return PgPool(
        connect=lambda: _REAL_CONNECT(_TEST_DSN),
        max_connections=4,
        min_connections=1,
    )


def _pg_cfg_dict(tmp_path: Path, *, body: dict[str, Any] | None = None, embed: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "mode": "local",
        "basePath": str(tmp_path),
        "storage": {
            "pg": {
                "host": _DSN_PARTS.get("host", "127.0.0.1"),
                "port": int(_DSN_PARTS.get("port", "55432") or 55432),
                "database": _DSN_PARTS.get("dbname", "v3test_isolated"),
                "user": _DSN_PARTS.get("user", "v3test"),
                "password": _DSN_PARTS.get("password", ""),
            },
            "embed": embed,
        },
        "rerank": {"enabled": False},
    }
    if body is not None:
        cfg["body"] = body
    return cfg


def _cleanup_by_ids(
    conn: Any,
    *,
    topic_ids: set[str],
    claim_ids: set[str],
    memory_ids: set[str],
    qa_ids: set[int],
    conv_ids: set[int],
    correction_ids: set[str],
) -> None:
    """Delete every row created by a test using its actual created IDs."""
    conn.rollback()
    tids = sorted(topic_ids)
    cids = sorted(claim_ids)
    mids = sorted(memory_ids)
    qids = sorted(qa_ids)
    cvids = sorted(conv_ids)
    corids = sorted(correction_ids)

    with conn.cursor() as cur:
        if tids or mids or corids:
            cur.execute(
                "DELETE FROM public.derived_memory_invalidations "
                "WHERE derived_id = ANY(%s) "
                "   OR replacement_derived_id = ANY(%s) "
                "   OR source_memory_id = ANY(%s) "
                "   OR replacement_memory_id = ANY(%s) "
                "   OR correction_id = ANY(%s)",
                (tids, tids, mids, mids, corids),
            )
        if mids or corids:
            cur.execute(
                "DELETE FROM public.memory_relations "
                "WHERE from_memory_id = ANY(%s) "
                "   OR to_memory_id = ANY(%s) "
                "   OR correction_id = ANY(%s)",
                (mids, mids, corids),
            )
        if tids or cids:
            cur.execute("SELECT to_regclass('public.topic_claim_evidence')")
            if cur.fetchone()[0]:
                cur.execute(
                    "DELETE FROM public.topic_claim_evidence "
                    "WHERE claim_id = ANY(%s) "
                    "   OR claim_id IN ("
                    "       SELECT claim_id FROM public.topic_claims WHERE topic_id = ANY(%s)"
                    "   )",
                    (cids, tids),
                )
            cur.execute("SELECT to_regclass('public.topic_claims')")
            if cur.fetchone()[0]:
                cur.execute(
                    "DELETE FROM public.topic_claims "
                    "WHERE claim_id = ANY(%s) OR topic_id = ANY(%s)",
                    (cids, tids),
                )
        if tids or qids:
            cur.execute(
                "DELETE FROM public.topic_entries "
                "WHERE topic_id = ANY(%s) OR source_qa_id = ANY(%s)",
                (tids, qids),
            )
        if tids:
            cur.execute("DELETE FROM public.topics WHERE topic_id = ANY(%s)", (tids,))
        if mids:
            cur.execute("SELECT to_regclass('public.explicit_memory_embedding_chunks')")
            if cur.fetchone()[0]:
                cur.execute(
                    "DELETE FROM public.explicit_memory_embedding_chunks "
                    "WHERE memory_id = ANY(%s)",
                    (mids,),
                )
            cur.execute(
                "DELETE FROM public.explicit_memories WHERE memory_id = ANY(%s)",
                (mids,),
            )
        if qids:
            cur.execute("SELECT to_regclass('public.qa_embedding_chunks')")
            if cur.fetchone()[0]:
                cur.execute(
                    "DELETE FROM public.qa_embedding_chunks WHERE qa_id = ANY(%s)",
                    (qids,),
                )
            cur.execute("DELETE FROM public.qa_pairs WHERE id = ANY(%s)", (qids,))
        if cvids:
            cur.execute("DELETE FROM public.conversation_stream WHERE id = ANY(%s)", (cvids,))
    conn.commit()


def _seed_conversation_qa_and_topic(
    conn: Any,
    *,
    token: str,
    session_id: str,
    topic_id: str,
    title: str,
    fact_text: str,
    scope: str = "global",
    project_id: str = "",
    agent_id: str = "",
) -> tuple[int, int]:
    """Insert a conversation_stream message, a qa_pairs row, a topic, and topic_entries."""
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO public.conversation_stream "
            "(session_id, role, content, trigger, turn_id, source, scope, project_id, agent_id) "
            "VALUES (%s, 'user', %s, 'live_buffer', 1, 'parity_test', %s, %s, %s) "
            "RETURNING id",
            (session_id, f"Record {token}: {fact_text}", scope, project_id or None, agent_id or None),
        )
        conv_id = int(cur.fetchone()[0])

        cur.execute(
            "INSERT INTO public.qa_pairs "
            "(source_id, session_id, question, answer, scope, project_id, agent_id) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "RETURNING id",
            (
                f"qa_sync/parity/{token}/ev1",
                session_id,
                f"What is the config for {token}?",
                f"{token} uses {fact_text}",
                scope,
                project_id or None,
                agent_id or None,
            ),
        )
        qa_id = int(cur.fetchone()[0])

        cur.execute(
            "INSERT INTO public.topics (topic_id, title, summary, body, keywords, status) "
            "VALUES (%s, %s, %s, %s, %s, 'active') "
            "ON CONFLICT (topic_id) DO NOTHING",
            (
                topic_id,
                title,
                f"Summary for {token}: {fact_text}",
                f"Body for {token}: {fact_text}",
                [token],
            ),
        )
        cur.execute(
            "INSERT INTO public.topic_entries (topic_id, source_qa_id, question, answer) "
            "VALUES (%s, %s, %s, %s)",
            (topic_id, qa_id, f"What is the config for {token}?", f"{token} uses {fact_text}"),
        )
    conn.commit()
    return conv_id, qa_id


def _blob_from_items(items: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in items:
        for field in ("source_id", "title", "summary", "content_preview", "body_preview", "content"):
            val = item.get(field)
            if val:
                parts.append(str(val))
    return "\n".join(parts)


def _source_ids(items: list[dict[str, Any]]) -> set[str]:
    return {str(item.get("source_id") or "") for item in items if item.get("source_id")}


def _memory_and_topic_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return memory/topic hits, excluding immutable raw ``qa_*`` transcript rows."""
    return [
        item for item in items
        if not str(item.get("source_id") or "").startswith("qa_")
    ]


def test_pg16_scoped_search_parity_across_correction_rebuild_and_archive(tmp_path: Path):
    """Scoped PG16 parity: prefetch, handle_v3_search, and handle_v3_get(target='search')
    agree on current vs superseded/archived facts and honor forwarded session_id.
    """
    token = f"srpscoped_{uuid.uuid4().hex[:8]}"
    proj_id = f"proj_{token}"
    agent_id = f"agent_{token}"
    sess_a = f"sess_a_{token}"
    sess_other = f"sess_other_{token}"

    fact_v1 = f"legacy_broker_{token}_v1"
    fact_v2 = f"current_broker_{token}_v2"
    topic_v1 = f"t_{token}_v1"
    mem_v1_id = f"mem_{token}_v1"

    topic_ids: set[str] = {topic_v1}
    claim_ids: set[str] = set()
    memory_ids: set[str] = {mem_v1_id}
    qa_ids: set[int] = set()
    conv_ids: set[int] = set()
    correction_ids: set[str] = set()

    pool = _make_pool()
    conn = _REAL_CONNECT(_TEST_DSN)
    try:
        conv_id, qa_id = _seed_conversation_qa_and_topic(
            conn,
            token=token,
            session_id=sess_a,
            topic_id=topic_v1,
            title=f"Broker Config {token}",
            fact_text=fact_v1,
            scope="session",
            project_id=proj_id,
            agent_id=agent_id,
        )
        conv_ids.add(conv_id)
        qa_ids.add(qa_id)

        cfg = from_legacy_dict(
            _pg_cfg_dict(
                tmp_path,
                body={"project_id": proj_id, "agent_id": agent_id, "default_scope": "session"},
                embed=None,
            )
        )
        core = V3Core(effective_config=cfg, pg_pool=pool)
        writer = ActiveMemoryWriter(pool=pool, embed_cfg=None, config=cfg)

        created = writer.create(
            category="decision",
            title=f"Broker Decision {token}",
            content=f"{token} runtime uses {fact_v1}",
            memory_id=mem_v1_id,
            provenance={
                "scope": "session",
                "project_id": proj_id,
                "agent_id": agent_id,
                "session_id": sess_a,
                "source_qa_id": str(qa_id),
            },
        )
        assert created.success is True, created

        ctx_a = ReadContext(project_id=proj_id, agent_id=agent_id, session_id=sess_a)
        ctx_other = ReadContext(project_id=proj_id, agent_id=agent_id, session_id=sess_other)

        def _query_all(q: str, *, session_id: str, read_ctx: ReadContext):
            invalidate_recall_caches(pool)
            pref = core.prefetch(q, limit=10, read_context=read_ctx)
            direct = json.loads(
                handle_v3_search(
                    {"query": q, "limit": 10, "session_id": session_id},
                    effective_config=cfg,
                    pool=pool,
                    core=core,
                )
            )
            via_get = json.loads(
                handle_v3_get(
                    {
                        "target": "search",
                        "query": q,
                        "limit": 10,
                        "session_id": session_id,
                        "project_id": proj_id,
                        "agent_id": agent_id,
                    },
                    effective_config=cfg,
                    pool=pool,
                    core=core,
                )
            )
            assert direct["success"] is True and direct["source"] == "scoped_recall", direct
            assert via_get["success"] is True and via_get["source"] == "scoped_recall", via_get
            assert via_get["scope_bound"] is True
            return pref, direct["results"], via_get["results"]

        # ── Baseline: session-scoped fact visible to sess_a on all 3 surfaces, hidden from sess_other
        pref_0, direct_0, get_0 = _query_all(token, session_id=sess_a, read_ctx=ctx_a)
        for label, items in (("prefetch", pref_0), ("search", direct_0), ("v3_get", get_0)):
            assert mem_v1_id in _source_ids(items), f"{label} missing baseline {mem_v1_id}: {items}"
            assert fact_v1 in _blob_from_items(items), f"{label} missing baseline text: {items}"

        pref_other, direct_other, get_other = _query_all(token, session_id=sess_other, read_ctx=ctx_other)
        for label, items in (("prefetch_other", pref_other), ("search_other", direct_other), ("v3_get_other", get_other)):
            assert mem_v1_id not in _source_ids(items), f"{label} leaked session-scoped row: {items}"

        # ── Transition 1: Correction (v1 -> v2)
        corr = writer.correct(
            mem_v1_id,
            replacement_content=f"{token} runtime migrated to {fact_v2}",
            replacement_title=f"Broker Decision Updated {token}",
            authority=REQUIRED_CORRECTION_AUTHORITY,
            correction_reason="migrate broker",
            actor=ctx_a,
        )
        assert corr["success"] is True, corr
        mem_v2_id = corr["new_memory_id"]
        cor_id = corr["relation"]["correction_id"]
        memory_ids.add(mem_v2_id)
        correction_ids.add(cor_id)

        pref_1, direct_1, get_1 = _query_all(token, session_id=sess_a, read_ctx=ctx_a)
        assert direct_1 == get_1
        for label, items in (("prefetch", pref_1), ("search", direct_1), ("v3_get", get_1)):
            sids = _source_ids(items)
            blob = _blob_from_items(_memory_and_topic_items(items))
            assert mem_v2_id in sids, f"{label} missing corrected {mem_v2_id}: {items}"
            assert mem_v1_id not in sids, f"{label} returned superseded {mem_v1_id}: {items}"
            assert f"topic_{topic_v1}" not in sids, f"{label} returned invalidated {topic_v1}: {items}"
            assert fact_v2 in blob, f"{label} missing current fact_v2: {items}"
            assert fact_v1 not in blob, f"{label} leaked superseded fact_v1: {items}"

        # ── Transition 2: Topic rebuild (topic_v1 -> topic_v2)
        rebuild_out = dr.rebuild_topic(
            pool,
            correction_id=cor_id,
            provider=lambda ctx: {
                "title": f"Rebuilt Broker Config {token}",
                "summary": f"Rebuilt summary for {token}: {fact_v2}",
                "body": f"Rebuilt body for {token}: {fact_v2}",
                "keywords": [token, fact_v2],
            },
        )
        assert rebuild_out["success"] is True, rebuild_out
        topic_v2 = rebuild_out["replacement_derived_id"]
        assert topic_v2 and topic_v2 != topic_v1
        topic_ids.add(topic_v2)

        pref_2, direct_2, get_2 = _query_all(token, session_id=sess_a, read_ctx=ctx_a)
        assert direct_2 == get_2
        for label, items in (("prefetch", pref_2), ("search", direct_2), ("v3_get", get_2)):
            sids = _source_ids(items)
            blob = _blob_from_items(_memory_and_topic_items(items))
            assert mem_v2_id in sids, f"{label} missing current {mem_v2_id} after rebuild: {items}"
            assert mem_v1_id not in sids, f"{label} returned superseded {mem_v1_id} after rebuild: {items}"
            assert f"topic_{topic_v1}" not in sids, f"{label} returned invalidated {topic_v1} after rebuild: {items}"
            assert fact_v2 in blob, f"{label} missing current fact_v2 after rebuild: {items}"
            assert fact_v1 not in blob, f"{label} leaked superseded fact_v1 after rebuild: {items}"

        # ── Transition 3: Archive current memory and rebuilt topic
        arch = writer.archive(mem_v2_id, actor=ctx_a)
        assert arch.found is True and arch.status == "archived", arch
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE public.topics SET status = 'archived' WHERE topic_id = %s",
                (topic_v2,),
            )
        conn.commit()

        pref_3, direct_3, get_3 = _query_all(token, session_id=sess_a, read_ctx=ctx_a)
        assert direct_3 == get_3
        for label, items in (("prefetch", pref_3), ("search", direct_3), ("v3_get", get_3)):
            sids = _source_ids(items)
            blob = _blob_from_items(_memory_and_topic_items(items))
            assert mem_v2_id not in sids, f"{label} returned archived {mem_v2_id}: {items}"
            assert mem_v1_id not in sids, f"{label} returned superseded {mem_v1_id}: {items}"
            assert f"topic_{topic_v2}" not in sids, f"{label} returned archived {topic_v2}: {items}"
            assert fact_v2 not in blob, f"{label} leaked archived fact_v2: {items}"
    finally:
        try:
            pool.shutdown()
        finally:
            _cleanup_by_ids(
                conn,
                topic_ids=topic_ids,
                claim_ids=claim_ids,
                memory_ids=memory_ids,
                qa_ids=qa_ids,
                conv_ids=conv_ids,
                correction_ids=correction_ids,
            )
            conn.close()


@pytest.mark.parametrize("fallback_mode", ["no_embed_cfg", "topic_recall_error"])
def test_pg16_unscoped_search_parity_v1_fallback_across_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback_mode: str
):
    """Unscoped PG16 parity on v1_fallback (both missing embed_cfg and TopicRecall.match
    failure): prefetch, handle_v3_search, and handle_v3_get(target='search') all reflect
    the current non-archived fact after correction, topic rebuild, and archive.
    """
    token = f"srpunscoped_{uuid.uuid4().hex[:8]}"
    sess_id = f"sess_{token}"
    fact_v1 = f"old_storage_{token}_v1"
    fact_v2 = f"new_storage_{token}_v2"
    topic_v1 = f"t_{token}_v1"
    mem_v1_id = f"mem_{token}_v1"

    topic_ids: set[str] = {topic_v1}
    claim_ids: set[str] = set()
    memory_ids: set[str] = {mem_v1_id}
    qa_ids: set[int] = set()
    conv_ids: set[int] = set()
    correction_ids: set[str] = set()

    if fallback_mode == "topic_recall_error":
        import v3core.topic_recall as tr_mod

        class _FailingTopicRecall:
            def __init__(self, *args, **kwargs):
                pass

            def match(self, *args, **kwargs):
                raise RuntimeError("simulated topic recall failure")

        monkeypatch.setattr(tr_mod, "TopicRecall", _FailingTopicRecall)
        embed_cfg = {"endpoint": "http://127.0.0.1:9999/v1/embeddings", "model": "bge-m3"}
    else:
        embed_cfg = None

    pool = _make_pool()
    conn = _REAL_CONNECT(_TEST_DSN)
    try:
        conv_id, qa_id = _seed_conversation_qa_and_topic(
            conn,
            token=token,
            session_id=sess_id,
            topic_id=topic_v1,
            title=f"Storage Engine {token}",
            fact_text=fact_v1,
            scope="global",
        )
        conv_ids.add(conv_id)
        qa_ids.add(qa_id)

        cfg = from_legacy_dict(_pg_cfg_dict(tmp_path, body=None, embed=embed_cfg))
        core = V3Core(effective_config=cfg, pg_pool=pool)
        writer = ActiveMemoryWriter(pool=pool, embed_cfg=None, config=cfg)

        created = writer.create(
            category="facts",
            title=f"Storage Fact {token}",
            content=f"{token} persists data in {fact_v1}",
            memory_id=mem_v1_id,
            provenance={"scope": "global", "source_qa_id": str(qa_id)},
        )
        assert created.success is True, created

        def _query_all(q: str):
            invalidate_recall_caches(pool)
            pref = core.prefetch(q, limit=10)
            direct = json.loads(
                handle_v3_search(
                    {"query": q, "limit": 10},
                    effective_config=cfg,
                    pool=pool,
                    core=core,
                )
            )
            via_get = json.loads(
                handle_v3_get(
                    {"target": "search", "query": q, "limit": 10},
                    effective_config=cfg,
                    pool=pool,
                    core=core,
                )
            )
            assert direct["success"] is True and direct["source"] == "v1_fallback", direct
            assert via_get["success"] is True and via_get["source"] == "v1_fallback", via_get
            return pref, direct["results"], via_get["results"]

        # ── Baseline
        pref_0, direct_0, get_0 = _query_all(token)
        for label, items in (("prefetch", pref_0), ("search", direct_0), ("v3_get", get_0)):
            assert mem_v1_id in _source_ids(items), f"{label} missing baseline {mem_v1_id}: {items}"
            assert fact_v1 in _blob_from_items(items), f"{label} missing baseline fact_v1: {items}"

        # ── Transition 1: Correction
        corr = writer.correct(
            mem_v1_id,
            replacement_content=f"{token} persists data in {fact_v2}",
            replacement_title=f"Storage Fact Updated {token}",
            authority=REQUIRED_CORRECTION_AUTHORITY,
            correction_reason="switch storage engine",
        )
        assert corr["success"] is True, corr
        mem_v2_id = corr["new_memory_id"]
        cor_id = corr["relation"]["correction_id"]
        memory_ids.add(mem_v2_id)
        correction_ids.add(cor_id)

        pref_1, direct_1, get_1 = _query_all(token)
        assert direct_1 == get_1
        for label, items in (("prefetch", pref_1), ("search", direct_1), ("v3_get", get_1)):
            sids = _source_ids(items)
            blob = _blob_from_items(_memory_and_topic_items(items))
            assert mem_v2_id in sids, f"{label} missing corrected {mem_v2_id}: {items}"
            assert mem_v1_id not in sids, f"{label} returned superseded {mem_v1_id}: {items}"
            assert f"topic_{topic_v1}" not in sids, f"{label} returned invalidated {topic_v1}: {items}"
            assert fact_v2 in blob, f"{label} missing current fact_v2: {items}"
            assert fact_v1 not in blob, f"{label} leaked superseded fact_v1: {items}"

        # ── Transition 2: Topic rebuild
        rebuild_out = dr.rebuild_topic(
            pool,
            correction_id=cor_id,
            provider=lambda ctx: {
                "title": f"Rebuilt Storage Engine {token}",
                "summary": f"Rebuilt summary for {token}: {fact_v2}",
                "body": f"Rebuilt body for {token}: {fact_v2}",
                "keywords": [token, fact_v2],
            },
        )
        assert rebuild_out["success"] is True, rebuild_out
        topic_v2 = rebuild_out["replacement_derived_id"]
        assert topic_v2 and topic_v2 != topic_v1
        topic_ids.add(topic_v2)

        pref_2, direct_2, get_2 = _query_all(token)
        assert direct_2 == get_2
        for label, items in (("prefetch", pref_2), ("search", direct_2), ("v3_get", get_2)):
            sids = _source_ids(items)
            blob = _blob_from_items(_memory_and_topic_items(items))
            assert mem_v2_id in sids, f"{label} missing {mem_v2_id} after rebuild: {items}"
            assert mem_v1_id not in sids, f"{label} returned superseded {mem_v1_id} after rebuild: {items}"
            assert f"topic_{topic_v1}" not in sids, f"{label} returned invalidated {topic_v1}: {items}"
            assert fact_v2 in blob, f"{label} missing current fact_v2 after rebuild: {items}"
            assert fact_v1 not in blob, f"{label} leaked superseded fact_v1 after rebuild: {items}"

        # ── Transition 3: Archive
        arch = writer.archive(mem_v2_id)
        assert arch.found is True and arch.status == "archived", arch
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE public.topics SET status = 'archived' WHERE topic_id = %s",
                (topic_v2,),
            )
        conn.commit()

        pref_3, direct_3, get_3 = _query_all(token)
        assert direct_3 == get_3
        for label, items in (("prefetch", pref_3), ("search", direct_3), ("v3_get", get_3)):
            sids = _source_ids(items)
            blob = _blob_from_items(_memory_and_topic_items(items))
            assert mem_v2_id not in sids, f"{label} returned archived {mem_v2_id}: {items}"
            assert mem_v1_id not in sids, f"{label} returned superseded {mem_v1_id}: {items}"
            assert f"topic_{topic_v2}" not in sids, f"{label} returned archived {topic_v2}: {items}"
            assert fact_v2 not in blob, f"{label} leaked archived fact_v2: {items}"
    finally:
        try:
            pool.shutdown()
        finally:
            _cleanup_by_ids(
                conn,
                topic_ids=topic_ids,
                claim_ids=claim_ids,
                memory_ids=memory_ids,
                qa_ids=qa_ids,
                conv_ids=conv_ids,
                correction_ids=correction_ids,
            )
            conn.close()


def test_pg16_unscoped_v2_topic_search_parity_with_topic_claims_and_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Unscoped PG16 parity on the v2_topic vector path:
    topic creation, claim correction, and archival stay consistent across
    core.prefetch, handle_v3_search, and handle_v3_get(target='search').
    """
    import v3core.embedding as emb_mod
    import v3core.topic_recall as tr_mod

    token = f"srpv2_{uuid.uuid4().hex[:8]}"
    fact_v1 = f"old_region_{token}_us_east"
    fact_v2 = f"new_region_{token}_eu_west"

    # Deterministic 1024-dim unit vector orthogonal to other test fixtures.
    unit_vec = [0.0] * 1024
    unit_vec[17] = 1.0

    def _det_embed(text: str, *args, **kwargs) -> list[float]:
        return list(unit_vec)

    monkeypatch.setattr(tr_mod, "call_embedding", _det_embed)
    monkeypatch.setattr(emb_mod, "call_embedding", _det_embed)
    monkeypatch.setattr(emb_mod, "call_query_embedding", _det_embed)

    topic_ids: set[str] = set()
    claim_ids: set[str] = set()
    memory_ids: set[str] = set()
    qa_ids: set[int] = set()
    conv_ids: set[int] = set()
    correction_ids: set[str] = set()

    pool = _make_pool()
    conn = _REAL_CONNECT(_TEST_DSN)
    try:
        embed_cfg = {"endpoint": "http://127.0.0.1:9999/v1/embeddings", "model": "srp-det"}
        cfg = from_legacy_dict(_pg_cfg_dict(tmp_path, body=None, embed=embed_cfg))
        core = V3Core(effective_config=cfg, pg_pool=pool)

        # 1) Create topic with initial claim on real PG16
        cr = json.loads(
            handle_v3_topic_correct(
                {
                    "action": "create",
                    "title": f"Deployment Region {token}",
                    "summary": f"{token} uses {fact_v1}",
                    "body": f"{token} deployment region is {fact_v1}",
                },
                pool=pool,
                effective_config=cfg,
                embed_fn=_det_embed,
                embed_model="srp-det",
                runtime_context=True,
            )
        )
        assert cr["success"] is True, cr
        tid = cr["topic_id"]
        topic_ids.add(tid)

        # 2) Correct claim v1 -> v2 on real PG16
        cc = json.loads(
            handle_v3_topic_correct(
                {
                    "action": "correct_claim",
                    "topic_id": tid,
                    "old_claim_text": fact_v1,
                    "new_claim_text": f"{token} deployment region switched to {fact_v2}",
                    "reason": "regional migration",
                },
                pool=pool,
                effective_config=cfg,
                embed_fn=_det_embed,
                embed_model="srp-det",
                runtime_context=True,
            )
        )
        assert cc["success"] is True, cc
        if cc.get("superseded_claim_id"):
            claim_ids.add(cc["superseded_claim_id"])
        if cc.get("new_claim_id"):
            claim_ids.add(cc["new_claim_id"])

        def _clear_topic_npz():
            invalidate_recall_caches(pool)
            for name in (tr_mod.TOPIC_MATRIX_NAME, tr_mod.TOPIC_META_NAME):
                p = tr_mod._resolve_data_dir() / name
                if p.exists():
                    p.unlink()

        _clear_topic_npz()
        pref_1 = core.prefetch(token, limit=10)
        direct_1 = json.loads(
            handle_v3_search(
                {"query": token, "limit": 10},
                effective_config=cfg,
                pool=pool,
                core=core,
            )
        )
        get_1 = json.loads(
            handle_v3_get(
                {"target": "search", "query": token, "limit": 10},
                effective_config=cfg,
                pool=pool,
                core=core,
            )
        )
        assert direct_1["success"] is True and direct_1["source"] == "v2_topic", direct_1
        assert get_1["success"] is True and get_1["source"] == "v2_topic", get_1
        assert get_1["results"] == direct_1["results"]

        expected_sid = f"topic_{tid}"
        for label, items in (
            ("prefetch", pref_1),
            ("search", direct_1["results"]),
            ("v3_get", get_1["results"]),
        ):
            assert expected_sid in _source_ids(items), f"{label} missing {expected_sid}: {items}"
            assert fact_v2 in _blob_from_items(items), f"{label} missing corrected {fact_v2}: {items}"

        # 3) Archive the topic and confirm all 3 surfaces exclude it
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE public.topics SET status = 'archived' WHERE topic_id = %s",
                (tid,),
            )
        conn.commit()
        _clear_topic_npz()

        pref_2 = core.prefetch(token, limit=10)
        direct_2 = json.loads(
            handle_v3_search(
                {"query": token, "limit": 10},
                effective_config=cfg,
                pool=pool,
                core=core,
            )
        )
        get_2 = json.loads(
            handle_v3_get(
                {"target": "search", "query": token, "limit": 10},
                effective_config=cfg,
                pool=pool,
                core=core,
            )
        )
        assert direct_2["success"] is True
        assert get_2["success"] is True
        for label, items in (
            ("prefetch", pref_2),
            ("search", direct_2["results"]),
            ("v3_get", get_2["results"]),
        ):
            assert expected_sid not in _source_ids(items), f"{label} returned archived {expected_sid}: {items}"
            assert fact_v2 not in _blob_from_items(items), f"{label} leaked archived {fact_v2}: {items}"
    finally:
        try:
            pool.shutdown()
        finally:
            _cleanup_by_ids(
                conn,
                topic_ids=topic_ids,
                claim_ids=claim_ids,
                memory_ids=memory_ids,
                qa_ids=qa_ids,
                conv_ids=conv_ids,
                correction_ids=correction_ids,
            )
            conn.close()
