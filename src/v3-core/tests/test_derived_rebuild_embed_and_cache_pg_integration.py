# -*- coding: utf-8 -*-
"""Isolated PostgreSQL 16 + pgvector integration tests verifying:
  1. End-to-end memory correction -> v3_update(action='rebuild') embeds T2 inline,
     persists embedding + embed_model + topic_entries lineage row, and makes T2
     immediately visible in TopicRecall._load_from_source.
  2. Deduplicated retry when T2 already exists with embedding IS NULL while
     derived_memory_invalidations.replacement_derived_id IS NULL reconciles the
     sidecar row to state='rebuilt' and backfills embedding + embed_model.
  3. Embedding fault-injection during rebuild commits T2 and sidecar, records a
     durable marker in public.embedding_failures, and reports degraded status
     truthfully without rolling back the correction.
  4. handle_v3_propagate and handle_v3_rebuild invoke post-commit recall cache
     invalidation on committed non-dry-run receipts and skip dry_run / failures.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from _pg_dsn import require_pg_test_dsn

pytestmark = pytest.mark.pg_integration

_TEST_DSN, _DSN_PARTS = require_pg_test_dsn(
    "HIPPOCAMPUS_TOPIC_V2_TEST_DSN",
    skip_context="opt-in isolated-PG derived rebuild inline-embedding & cache-invalidation tests",
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import psycopg2  # noqa: E402
from v3core import derived_invalidation as di  # noqa: E402
from v3core import derived_rebuild as dr  # noqa: E402
from v3core import embed_failures as ef  # noqa: E402
from v3core import revision_guard  # noqa: E402
from v3core.active_memory_store import (  # noqa: E402
    ActiveMemoryWriter,
    REQUIRED_CORRECTION_AUTHORITY,
)
from v3core.embedding import (  # noqa: E402
    DURABLE_WRITE_EMBED_POLICY,
    EmbeddingCallError,
    EmbedErrorClass,
)
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.tools.api_update import handle_v3_update  # noqa: E402
from v3core.tools.derived_propagation_tool import handle_v3_propagate  # noqa: E402
from v3core.tools.derived_rebuild_tool import handle_v3_rebuild  # noqa: E402
from v3core.topic_recall import TopicRecall  # noqa: E402

_REAL_CONNECT = psycopg2.connect
_PREFIX = "m03emb_"


def _vec(x0: float, x1: float) -> list[float]:
    v = [0.0] * 1024
    v[0] = x0
    v[1] = x1
    return v


def _cleanup(conn) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM public.embedding_failures "
            "WHERE entity_table = 'topics' AND (entity_id LIKE %s OR phase = 'derived_rebuild')",
            (_PREFIX + "%",),
        )
        cur.execute(
            "DELETE FROM public.derived_memory_invalidations "
            "WHERE source_memory_id LIKE %s OR replacement_memory_id LIKE %s "
            "   OR derived_id LIKE %s OR correction_id LIKE %s",
            (_PREFIX + "%", _PREFIX + "%", _PREFIX + "%", _PREFIX + "%"),
        )
        cur.execute(
            "DELETE FROM public.topic_entries "
            "WHERE topic_id LIKE %s OR source LIKE 'rebuild://cor_%%'",
            (_PREFIX + "%",),
        )
        cur.execute(
            "DELETE FROM public.topics "
            "WHERE topic_id LIKE %s OR title LIKE %s OR note_ref LIKE 'rebuild://cor_%%'",
            (_PREFIX + "%", _PREFIX + "%"),
        )
        cur.execute(
            "DELETE FROM public.memory_relations "
            "WHERE from_memory_id IN ("
            "   SELECT memory_id FROM public.explicit_memories "
            "   WHERE memory_id LIKE %s OR title LIKE %s OR provenance->>'test_prefix' = %s"
            ") OR to_memory_id IN ("
            "   SELECT memory_id FROM public.explicit_memories "
            "   WHERE memory_id LIKE %s OR title LIKE %s OR provenance->>'test_prefix' = %s"
            ")",
            (_PREFIX + "%", _PREFIX + "%", _PREFIX, _PREFIX + "%", _PREFIX + "%", _PREFIX),
        )
        cur.execute(
            "DELETE FROM public.explicit_memories "
            "WHERE memory_id LIKE %s OR title LIKE %s OR provenance->>'test_prefix' = %s",
            (_PREFIX + "%", _PREFIX + "%", _PREFIX),
        )
        cur.execute("DELETE FROM public.qa_pairs WHERE session_id LIKE %s", (_PREFIX + "%",))
    conn.commit()


def _seed_qa_and_topic(conn, *, suffix: str, topic_id: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO public.qa_pairs (source_id, session_id, question, answer) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (
                f"qa_sync/testhost/{_PREFIX}{suffix}/ev1",
                f"{_PREFIX}{suffix}",
                f"Question {suffix}",
                f"Answer {suffix}",
            ),
        )
        qa_id = int(cur.fetchone()[0])
        cur.execute(
            "INSERT INTO public.topics (topic_id, title, summary, body, keywords, status) "
            "VALUES (%s, %s, %s, %s, ARRAY['m03emb'], 'active') "
            "ON CONFLICT (topic_id) DO NOTHING",
            (topic_id, f"{_PREFIX}title_{suffix}", "old summary", "old body"),
        )
        cur.execute(
            "INSERT INTO public.topic_entries (topic_id, source_qa_id, question, answer) "
            "VALUES (%s, %s, %s, %s)",
            (topic_id, qa_id, f"Question {suffix}", f"Answer {suffix}"),
        )
    conn.commit()
    return qa_id


def test_pg16_rebuild_embeds_inline_writes_topic_entries_and_loads_in_topic_recall(tmp_path):
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            t1 = _PREFIX + "topic_1"
            qa1 = _seed_qa_and_topic(conn, suffix="s1", topic_id=t1)
            mem_a = _PREFIX + "mem_a1"
            assert writer.create(
                category="facts",
                title=_PREFIX + "fact_a1",
                content="Old deploy day is Friday",
                memory_id=mem_a,
                provenance={"source_qa_id": str(qa1), "test_prefix": _PREFIX},
            ).success is True

            corr = writer.correct(
                mem_a,
                "New deploy day is Monday",
                authority=REQUIRED_CORRECTION_AUTHORITY,
                correction_reason="user correction",
            )
            assert corr["success"] is True, corr
            cor_id = corr["relation"]["correction_id"]

            notify_calls: list[str] = []
            core = SimpleNamespace(
                pg_pool=pool,
                config={},
                _pg=None,
                _notify_topic_recall_invalidation=lambda: notify_calls.append("notified"),
            )

            raw = handle_v3_update(
                {"action": "rebuild", "correction_id": cor_id},
                core=core,
                rebuild_provider=lambda ctx: {
                    "title": f"{_PREFIX}rebuilt_topic_1",
                    "summary": "Deploy day is now Monday",
                    "body": "Authoritative schedule: Monday deploy window.",
                    "keywords": ["deploy", "monday"],
                },
                embed_fn=lambda _txt: _vec(0.9, 0.43589),
                embed_model="pg16-test-embed-v1",
            )
            payload = json.loads(raw)
            assert payload["success"] is True, payload
            assert payload["status"] == dr.REBUILD_APPLIED
            assert payload["embedding_status"] == "ok"
            t2 = payload["replacement_derived_id"]
            assert t2 and t2 != t1
            assert len(notify_calls) == 1

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT embedding IS NOT NULL, embed_model, note_ref "
                    "FROM public.topics WHERE topic_id = %s",
                    (t2,),
                )
                has_emb, embed_model, note_ref = cur.fetchone()
                assert has_emb is True
                assert embed_model == "pg16-test-embed-v1"
                assert note_ref == f"rebuild://{cor_id}"

                cur.execute(
                    "SELECT seq, source, question, source_qa_id "
                    "FROM public.topic_entries WHERE topic_id = %s",
                    (t2,),
                )
                entries = cur.fetchall()
                assert len(entries) == 1
                assert entries[0][0] == 1
                assert entries[0][1] == f"rebuild://{cor_id}"
                assert entries[0][2] == f"{_PREFIX}rebuilt_topic_1"
                assert entries[0][3] is None

            # Verify TopicRecall._load_from_source immediately loads T2.
            tr = TopicRecall(embed_cfg=None, pool=pool)
            tr._load_from_source()
            loaded_ids = {t["id"] for t in tr._topics}
            assert t2 in loaded_ids
        finally:
            _cleanup(conn)
            pool.shutdown()


def test_pg16_deduplicated_retry_reconciles_sidecar_and_backfills_embedding():
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            t1 = _PREFIX + "topic_retry"
            qa1 = _seed_qa_and_topic(conn, suffix="retry", topic_id=t1)
            mem_a = _PREFIX + "mem_retry_a"
            assert writer.create(
                category="facts",
                title=_PREFIX + "retry_fact",
                content="Old fact",
                memory_id=mem_a,
                provenance={"source_qa_id": str(qa1), "test_prefix": _PREFIX},
            ).success is True

            corr = writer.correct(
                mem_a,
                "Updated fact",
                authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            assert corr["success"] is True, corr
            cor_id = corr["relation"]["correction_id"]
            mem_b = corr["new_memory_id"]
            t2 = dr.rebuilt_topic_id(t1, cor_id)

            # Simulate interrupted rebuild: T2 exists with NULL embedding while
            # derived_memory_invalidations.replacement_derived_id is still NULL.
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.topics (topic_id, title, summary, body, keywords, note_ref, status) "
                    "VALUES (%s, %s, %s, %s, ARRAY['retry'], %s, 'active')",
                    (t2, f"{_PREFIX}partial_t2", "Partial summary", "Partial body", f"rebuild://{cor_id}"),
                )
            conn.commit()

            receipt = dr.rebuild_topic(
                pool,
                correction_id=cor_id,
                provider=lambda _ctx: (_ for _ in ()).throw(AssertionError("provider must not run")),
                embed_fn=lambda _txt: _vec(0.8, 0.6),
                embed_model="pg16-backfill-v1",
            )
            assert receipt["success"] is True, receipt
            assert receipt["status"] == dr.REBUILD_DEDUPLICATED
            assert receipt["new_derived_id"] == t2
            assert receipt["embedding_status"] == "ok"

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT state, replacement_derived_id, rebuilt_from_memory_id "
                    "FROM public.derived_memory_invalidations "
                    "WHERE correction_id = %s AND derived_id = %s",
                    (cor_id, t1),
                )
                state, repl_derived, rebuilt_from = cur.fetchone()
                assert state == di.STATE_REBUILT
                assert repl_derived == t2
                assert rebuilt_from == mem_b

                cur.execute(
                    "SELECT embedding IS NOT NULL, embed_model FROM public.topics WHERE topic_id = %s",
                    (t2,),
                )
                has_emb, embed_model = cur.fetchone()
                assert has_emb is True
                assert embed_model == "pg16-backfill-v1"
        finally:
            _cleanup(conn)
            pool.shutdown()


def test_pg16_embedding_fault_injection_commits_topic_and_records_failure_marker(monkeypatch):
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            t1 = _PREFIX + "topic_fault"
            qa1 = _seed_qa_and_topic(conn, suffix="fault", topic_id=t1)
            mem_a = _PREFIX + "mem_fault_a"
            assert writer.create(
                category="facts",
                title=_PREFIX + "fault_fact",
                content="Original fault fact",
                memory_id=mem_a,
                provenance={"source_qa_id": str(qa1), "test_prefix": _PREFIX},
            ).success is True

            corr = writer.correct(
                mem_a,
                "Corrected fault fact",
                authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            assert corr["success"] is True, corr
            cor_id = corr["relation"]["correction_id"]
            mem_b = corr["new_memory_id"]

            def _failing_call_embedding(text, cfg, *, cache=False, policy=None, stats=None):
                raise EmbeddingCallError(
                    "simulated pg16 outage",
                    error_class=EmbedErrorClass.TIMEOUT,
                    attempts=2,
                    elapsed=0.15,
                    policy=policy or DURABLE_WRITE_EMBED_POLICY,
                    model="pg16-outage-model",
                    fingerprint="fp-pg16-outage",
                )

            monkeypatch.setattr(ef, "call_embedding", _failing_call_embedding)

            receipt = dr.rebuild_topic(
                pool,
                correction_id=cor_id,
                provider=lambda ctx: {
                    "title": f"{_PREFIX}fault_rebuilt",
                    "summary": "Fault summary",
                    "body": "Fault body",
                    "keywords": ["fault"],
                },
                embed_cfg={"model": "pg16-outage-model", "_fingerprint": "fp-pg16-outage"},
            )
            assert receipt["success"] is True, receipt
            assert receipt["status"] == dr.REBUILD_APPLIED
            assert receipt["embedding_status"] == "degraded"
            assert receipt["embedding_outcome"]["marker_recorded"] is True
            t2 = receipt["replacement_derived_id"]

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT embedding IS NULL FROM public.topics WHERE topic_id = %s",
                    (t2,),
                )
                assert cur.fetchone()[0] is True

                cur.execute(
                    "SELECT error_class, retryable, model_fingerprint "
                    "FROM public.embedding_failures "
                    "WHERE entity_table = 'topics' AND entity_id = %s AND phase = 'derived_rebuild'",
                    (t2,),
                )
                marker = cur.fetchone()
                assert marker is not None
                assert marker[0] == EmbedErrorClass.TIMEOUT.value
                assert marker[1] is True
                assert marker[2] == "fp-pg16-outage"

                # Correction remains intact and active.
                cur.execute(
                    "SELECT status FROM public.explicit_memories WHERE memory_id = %s",
                    (mem_b,),
                )
                assert cur.fetchone()[0] == "active"
        finally:
            _cleanup(conn)
            pool.shutdown()


def test_pg16_propagate_and_rebuild_tools_invalidate_recall_caches(monkeypatch):
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            t1 = _PREFIX + "topic_cache"
            qa1 = _seed_qa_and_topic(conn, suffix="cache", topic_id=t1)
            mem_a = _PREFIX + "mem_cache_a"
            assert writer.create(
                category="facts",
                title=_PREFIX + "cache_fact",
                content="Cache fact A",
                memory_id=mem_a,
                provenance={"source_qa_id": str(qa1), "test_prefix": _PREFIX},
            ).success is True
            corr = writer.correct(
                mem_a,
                "Cache fact B",
                authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            cor_id = corr["relation"]["correction_id"]

            notify_calls: list[str] = []
            cache_calls: list[object] = []
            core = SimpleNamespace(
                pg_pool=pool,
                config={},
                _pg=None,
                _notify_topic_recall_invalidation=lambda: notify_calls.append("notified"),
            )
            orig_invalidate = revision_guard.invalidate_recall_caches

            def _wrapped_invalidate(target):
                cache_calls.append(target)
                return orig_invalidate(target)

            monkeypatch.setattr(revision_guard, "invalidate_recall_caches", _wrapped_invalidate)

            # dry_run=True -> no cache invalidation
            p_dry = json.loads(handle_v3_propagate({"correction_id": cor_id, "dry_run": True}, core=core))
            assert p_dry["success"] is True
            assert notify_calls == []
            assert cache_calls == []

            # Real propagate replay -> invalidates both
            p_real = json.loads(handle_v3_propagate({"correction_id": cor_id}, core=core))
            assert p_real["success"] is True
            assert len(notify_calls) == 1
            assert cache_calls == [pool]

            # Real rebuild -> invalidates both
            r_real = json.loads(
                handle_v3_rebuild(
                    {"correction_id": cor_id},
                    core=core,
                    rebuild_provider=lambda ctx: {
                        "title": f"{_PREFIX}cache_rebuilt",
                        "summary": "Cache B summary",
                        "body": "Cache B body",
                        "keywords": ["cache"],
                    },
                    embed_fn=lambda _txt: _vec(1.0, 0.0),
                    embed_model="pg16-cache-v1",
                )
            )
            assert r_real["success"] is True
            assert len(notify_calls) == 2
            assert len(cache_calls) == 2
        finally:
            _cleanup(conn)
            pool.shutdown()
