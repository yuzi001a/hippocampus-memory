# -*- coding: utf-8 -*-
"""Isolated PostgreSQL 16 + pgvector integration tests for rebuild-lineage
correction/withdrawal propagation and explicit memory archive invalidation.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from _pg_dsn import require_pg_test_dsn

pytestmark = pytest.mark.pg_integration

_TEST_DSN, _DSN_PARTS = require_pg_test_dsn(
    "HIPPOCAMPUS_TOPIC_V2_TEST_DSN",
    skip_context="opt-in isolated-PG rebuild/archive invalidation tests",
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import psycopg2  # noqa: E402
from v3core import derived_dependency as dep  # noqa: E402
from v3core import derived_invalidation as di  # noqa: E402
from v3core import derived_rebuild as dr  # noqa: E402
from v3core.active_memory_store import (  # noqa: E402
    ActiveMemoryWriter,
    CORRECTION_MODE_WITHDRAW,
    REQUIRED_CORRECTION_AUTHORITY,
)
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.tools.api_delete import handle_v3_delete  # noqa: E402
from v3core.tools.api_update import handle_v3_update  # noqa: E402

_REAL_CONNECT = psycopg2.connect
_PREFIX = "m03la_"


def _cleanup(conn) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM public.derived_memory_invalidations "
            "WHERE source_memory_id LIKE %s OR replacement_memory_id LIKE %s "
            "   OR derived_id LIKE %s OR correction_id LIKE %s "
            "   OR source_memory_id IN ("
            "       SELECT to_memory_id FROM public.memory_relations "
            "       WHERE from_memory_id LIKE %s AND to_memory_id IS NOT NULL"
            "   )",
            (_PREFIX + "%", _PREFIX + "%", _PREFIX + "%", _PREFIX + "%", _PREFIX + "%"),
        )
        cur.execute(
            "DELETE FROM public.derived_memory_invalidations "
            "WHERE source_memory_id IN ("
            "   SELECT memory_id FROM public.explicit_memories "
            "   WHERE title LIKE %s OR provenance->>'test_prefix' = %s"
            ") OR replacement_memory_id IN ("
            "   SELECT memory_id FROM public.explicit_memories "
            "   WHERE title LIKE %s OR provenance->>'test_prefix' = %s"
            ")",
            (_PREFIX + "%", _PREFIX, _PREFIX + "%", _PREFIX),
        )
        cur.execute(
            "DELETE FROM public.topics "
            "WHERE topic_id LIKE %s OR title LIKE %s OR note_ref LIKE 'rebuild://cor_%%'",
            (_PREFIX + "%", _PREFIX + "%"),
        )
        cur.execute("DELETE FROM public.topic_entries WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.observation_notes WHERE version LIKE %s", (_PREFIX + "%",))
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
            "VALUES (%s, %s, %s, %s, ARRAY['k1'], 'active') "
            "ON CONFLICT (topic_id) DO NOTHING",
            (topic_id, f"{_PREFIX}title_{suffix}", "summary", "body"),
        )
        cur.execute(
            "INSERT INTO public.topic_entries (topic_id, source_qa_id, question, answer) "
            "VALUES (%s, %s, %s, %s)",
            (topic_id, qa_id, f"Question {suffix}", f"Answer {suffix}"),
        )
    conn.commit()
    return qa_id


def test_pg16_chained_correction_a_to_b_to_c_and_withdraw_invalidates_rebuilt_topic():
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)

            # ── Part 1: A -> B -> C where B has NO source_qa_id ──────────
            t1 = _PREFIX + "topic_chain_1"
            qa1 = _seed_qa_and_topic(conn, suffix="chain1", topic_id=t1)
            mem_a = _PREFIX + "mem_a"
            created = writer.create(
                category="facts",
                title=_PREFIX + "chain_fact",
                content="Original fact A",
                memory_id=mem_a,
                provenance={"source_qa_id": str(qa1), "test_prefix": _PREFIX},
            )
            assert created.success is True

            corr_ab = writer.correct(
                mem_a,
                "Updated fact B",
                authority=REQUIRED_CORRECTION_AUTHORITY,
                correction_reason="first correction",
            )
            assert corr_ab["success"] is True, corr_ab
            assert corr_ab["derived_propagation"] == di.DERIVED_PROPAGATION_APPLIED
            mem_b = corr_ab["new_memory_id"]
            cor_ab_id = corr_ab["relation"]["correction_id"]

            # Rebuild T1 -> T2 via real derived_rebuild (creates T2 with no topic_entries).
            rebuild_out = dr.rebuild_topic(
                pool,
                correction_id=cor_ab_id,
                provider=lambda ctx: {
                    "title": f"{_PREFIX}rebuilt_from_b",
                    "summary": "Rebuilt summary for B",
                    "body": "Rebuilt body for B",
                    "keywords": ["rebuilt"],
                },
            )
            assert rebuild_out["success"] is True, rebuild_out
            assert rebuild_out["counts"]["rebuilt"] == 1
            t2 = rebuild_out["replacement_derived_id"]
            assert t2 and t2 != t1

            # Verify T2 has a lineage topic_entries row with NULL source_qa_id
            # (no qa_pairs back-link) and B has no source_qa_id.
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM public.topic_entries "
                    "WHERE topic_id = %s AND source_qa_id IS NOT NULL",
                    (t2,),
                )
                assert cur.fetchone()[0] == 0
                cur.execute(
                    "SELECT provenance FROM public.explicit_memories WHERE memory_id = %s",
                    (mem_b,),
                )
                prov_b = cur.fetchone()[0]
                assert "source_qa_id" not in prov_b
                assert "source_conversation_stream_id" not in prov_b

            # Second correction B -> C must invalidate T2 through rebuild lineage.
            corr_bc = writer.correct(
                mem_b,
                "Final fact C",
                authority=REQUIRED_CORRECTION_AUTHORITY,
                correction_reason="second correction",
            )
            assert corr_bc["success"] is True, corr_bc
            assert corr_bc["derived_propagation"] == di.DERIVED_PROPAGATION_APPLIED, corr_bc
            mem_c = corr_bc["new_memory_id"]
            cor_bc_id = corr_bc["relation"]["correction_id"]

            assert t2 in di.invalidated_ids(pool, di.DERIVED_KIND_TOPIC)
            bc_rows = di.list_invalidations(pool, correction_id=cor_bc_id)
            assert len(bc_rows) == 1
            assert bc_rows[0]["derived_id"] == t2
            assert bc_rows[0]["state"] == di.STATE_PENDING_REBUILD
            assert bc_rows[0]["replacement"] == mem_c

            # Replay propagation must insert zero duplicate rows.
            replay = di.propagate_correction(pool, correction_id=cor_bc_id)
            assert replay["success"] is True
            assert replay["status"] == di.PROPAGATION_DEDUPLICATED
            assert replay["counts"]["invalidated"] == 0
            assert len(di.list_invalidations(pool, correction_id=cor_bc_id)) == 1

            # ── Part 2: A2 -> B2 -> withdraw B2 marks rebuilt topic stale ─
            t1_wd = _PREFIX + "topic_wd_1"
            qa2 = _seed_qa_and_topic(conn, suffix="wd1", topic_id=t1_wd)
            mem_a2 = _PREFIX + "mem_a2"
            assert writer.create(
                category="facts",
                title=_PREFIX + "wd_fact",
                content="Fact A2",
                memory_id=mem_a2,
                provenance={"source_qa_id": str(qa2), "test_prefix": _PREFIX},
            ).success is True

            corr_ab2 = writer.correct(
                mem_a2,
                "Fact B2",
                authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            assert corr_ab2["success"] is True
            mem_b2 = corr_ab2["new_memory_id"]
            cor_ab2_id = corr_ab2["relation"]["correction_id"]

            rebuild_wd = dr.rebuild_topic(
                pool,
                correction_id=cor_ab2_id,
                provider=lambda ctx: {
                    "title": f"{_PREFIX}rebuilt_from_b2",
                    "summary": "Rebuilt B2",
                    "body": "Rebuilt body B2",
                    "keywords": ["rebuilt"],
                },
            )
            assert rebuild_wd["counts"]["rebuilt"] == 1
            t2_wd = rebuild_wd["replacement_derived_id"]

            wd_b2 = writer.correct(
                mem_b2,
                mode=CORRECTION_MODE_WITHDRAW,
                authority=REQUIRED_CORRECTION_AUTHORITY,
                correction_reason="withdraw replacement",
            )
            assert wd_b2["success"] is True, wd_b2
            assert wd_b2["derived_propagation"] == di.DERIVED_PROPAGATION_APPLIED, wd_b2
            cor_wd_id = wd_b2["relation"]["correction_id"]

            assert t2_wd in di.invalidated_ids(pool, di.DERIVED_KIND_TOPIC)
            wd_rows = di.list_invalidations(pool, correction_id=cor_wd_id)
            assert len(wd_rows) == 1
            assert wd_rows[0]["derived_id"] == t2_wd
            assert wd_rows[0]["state"] == di.STATE_STALE
            assert wd_rows[0]["replacement"] is None
        finally:
            _cleanup(conn)
            pool.shutdown()


def test_pg16_archive_and_v3_delete_mark_topics_rebuilt_topics_and_notes_stale(
    tmp_path: Path,
):
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)

            # Seed QA, linked topic, observer note, and a rebuilt topic linked to mem_arch.
            t_direct = _PREFIX + "topic_arch_direct"
            qa_arch = _seed_qa_and_topic(conn, suffix="arch1", topic_id=t_direct)
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.observation_notes (version, content, source_qa_range) "
                    "VALUES (%s, %s, int8range(%s, %s)) RETURNING id",
                    (_PREFIX + "obs_v1", "Observer note for arch1", qa_arch, qa_arch + 1),
                )
                note_id = str(cur.fetchone()[0])
            conn.commit()

            mem_arch = _PREFIX + "mem_arch"
            assert writer.create(
                category="facts",
                title=_PREFIX + "arch_fact",
                content="Fact to archive",
                memory_id=mem_arch,
                provenance={"source_qa_id": str(qa_arch), "test_prefix": _PREFIX},
            ).success is True

            # Seed a prior rebuilt topic whose replacement_memory_id = mem_arch.
            t_rebuilt = _PREFIX + "topic_arch_rebuilt"
            prior_cor = _PREFIX + "cor_prior_arch"
            prior_inv = di.invalidation_id(prior_cor, di.DERIVED_KIND_TOPIC, _PREFIX + "topic_old")
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.topics (topic_id, title, summary, body, keywords, status) "
                    "VALUES (%s, %s, 'sum', 'body', ARRAY['k'], 'active')",
                    (t_rebuilt, _PREFIX + "rebuilt_arch_title"),
                )
                cur.execute(
                    "INSERT INTO public.derived_memory_invalidations "
                    "(invalidation_id, correction_id, derived_kind, derived_id, "
                    " source_memory_id, replacement_memory_id, state, replacement_derived_id) "
                    "VALUES (%s, %s, 'topic', %s, %s, %s, 'rebuilt', %s)",
                    (prior_inv, prior_cor, _PREFIX + "topic_old", _PREFIX + "root_mem", mem_arch, t_rebuilt),
                )
            conn.commit()

            with conn.cursor() as cur:
                wm_before_cnt, _wm_before_ts = dep.read_pg_invalidation_watermark(cur)

            arch_res = writer.archive(mem_arch)
            assert arch_res.found is True
            assert arch_res.archived is True
            assert arch_res.status == "archived"
            assert arch_res.derived_propagation == di.DERIVED_PROPAGATION_APPLIED
            assert arch_res.derived_receipt is not None

            arc_cid = di.archive_correction_id(mem_arch)
            arc_rows = di.list_invalidations(pool, correction_id=arc_cid)
            assert len(arc_rows) == 3
            assert {(r["derived_kind"], r["derived_id"]) for r in arc_rows} == {
                (di.DERIVED_KIND_TOPIC, t_direct),
                (di.DERIVED_KIND_TOPIC, t_rebuilt),
                (di.DERIVED_KIND_OBSERVER_NOTE, note_id),
            }
            for row in arc_rows:
                assert row["state"] == di.STATE_STALE
                assert row["replacement"] is None
                assert row["relation_id"] is None

            # Watermark in derived_dependency must advance automatically.
            with conn.cursor() as cur:
                wm_after_cnt, wm_after_ts = dep.read_pg_invalidation_watermark(cur)
            assert wm_after_cnt == wm_before_cnt + 3
            assert wm_after_ts != ""

            # Replay archive propagation produces zero duplicate rows.
            replay_arc = di.propagate_archive(pool, memory_id=mem_arch)
            assert replay_arc["success"] is True
            assert replay_arc["status"] == di.PROPAGATION_DEDUPLICATED
            assert replay_arc["counts"]["invalidated"] == 0
            assert len(di.list_invalidations(pool, correction_id=arc_cid)) == 3

            # ── v3_delete end-to-end ────────────────────────────────────
            t_del = _PREFIX + "topic_v3del"
            qa_del = _seed_qa_and_topic(conn, suffix="v3del", topic_id=t_del)
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.observation_notes (version, content, source_qa_range) "
                    "VALUES (%s, %s, int8range(%s, %s)) RETURNING id",
                    (_PREFIX + "obs_v3del", "Observer note for v3del", qa_del, qa_del + 1),
                )
                del_note_id = str(cur.fetchone()[0])
            conn.commit()

            mem_del = _PREFIX + "mem_v3del"
            assert writer.create(
                category="facts",
                title=_PREFIX + "v3del_fact",
                content="Fact deleted via v3_delete",
                memory_id=mem_del,
                provenance={"source_qa_id": str(qa_del), "test_prefix": _PREFIX},
            ).success is True

            del_out = json.loads(
                handle_v3_delete(
                    {"source_id": mem_del, "yes": True},
                    pool=pool,
                    effective_config={"basePath": str(tmp_path)},
                )
            )
            assert del_out["success"] is True, del_out
            assert del_out["mode"] == "archived"
            assert del_out["derived_propagation"] == di.DERIVED_PROPAGATION_APPLIED
            assert t_del in di.invalidated_ids(pool, di.DERIVED_KIND_TOPIC)
            assert del_note_id in di.invalidated_ids(pool, di.DERIVED_KIND_OBSERVER_NOTE)
        finally:
            _cleanup(conn)
            pool.shutdown()


def test_pg16_archive_sidecar_failure_preserves_archive_and_reports_pending(monkeypatch):
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            mem_fail = _PREFIX + "mem_sidecar_fail"
            assert writer.create(
                category="facts",
                title=_PREFIX + "sidecar_fail_fact",
                content="Fact whose archive sidecar fails",
                memory_id=mem_fail,
                provenance={"test_prefix": _PREFIX},
            ).success is True

            def _boom(pg, *, memory_id, provenance=None, dry_run=False):
                raise RuntimeError("simulated sidecar outage")

            monkeypatch.setattr(di, "propagate_archive", _boom)

            res = writer.archive(mem_fail)
            assert res.found is True
            assert res.archived is True
            assert res.status == "archived"
            assert res.error is None
            assert res.derived_propagation == di.DERIVED_PROPAGATION_PENDING
            assert res.derived_receipt is not None
            assert res.derived_receipt["status"] == di.PROPAGATION_FAILED
            assert res.derived_receipt["success"] is False

            # Confirm the archive stayed durably committed in PostgreSQL.
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status FROM public.explicit_memories WHERE memory_id = %s",
                    (mem_fail,),
                )
                assert cur.fetchone()[0] == "archived"
        finally:
            _cleanup(conn)
            pool.shutdown()


def test_pg16_rebuild_rejects_archived_or_withdrawn_replacement_without_provider():
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)

            # ── Case 1: replacement B archived before rebuild ───────────
            t1 = _PREFIX + "topic_arch_guard"
            qa1 = _seed_qa_and_topic(conn, suffix="arch_guard", topic_id=t1)
            mem_a = _PREFIX + "mem_ag_a"
            assert writer.create(
                category="facts",
                title=_PREFIX + "ag_fact",
                content="Original A",
                memory_id=mem_a,
                provenance={"source_qa_id": str(qa1), "test_prefix": _PREFIX},
            ).success is True

            corr_ab = writer.correct(
                mem_a, "Updated B", authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            assert corr_ab["success"] is True, corr_ab
            mem_b = corr_ab["new_memory_id"]
            cor_ab_id = corr_ab["relation"]["correction_id"]

            arch_b = writer.archive(mem_b)
            assert arch_b.archived is True

            provider_calls: list[dict] = []

            def _provider(ctx: dict) -> dict:
                provider_calls.append(ctx)
                return {
                    "title": f"{_PREFIX}should_not_exist",
                    "summary": "bad",
                    "body": "bad",
                    "keywords": ["bad"],
                }

            rb_arch = dr.rebuild_topic(pool, correction_id=cor_ab_id, provider=_provider)
            assert rb_arch["status"] == dr.REBUILD_NO_REPLACEMENT, rb_arch
            assert rb_arch["success"] is False
            assert rb_arch["new_derived_id"] is None
            assert provider_calls == []

            expected_t2 = dr.rebuilt_topic_id(t1, cor_ab_id)
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM public.topics WHERE topic_id = %s", (expected_t2,))
                assert cur.fetchone() is None

            # ── Case 2: replacement B2 withdrawn before rebuild ─────────
            t2_orig = _PREFIX + "topic_wd_guard"
            qa2 = _seed_qa_and_topic(conn, suffix="wd_guard", topic_id=t2_orig)
            mem_a2 = _PREFIX + "mem_wg_a"
            assert writer.create(
                category="facts",
                title=_PREFIX + "wg_fact",
                content="Original A2",
                memory_id=mem_a2,
                provenance={"source_qa_id": str(qa2), "test_prefix": _PREFIX},
            ).success is True

            corr_ab2 = writer.correct(
                mem_a2, "Updated B2", authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            assert corr_ab2["success"] is True
            mem_b2 = corr_ab2["new_memory_id"]
            cor_ab2_id = corr_ab2["relation"]["correction_id"]

            wd_b2 = writer.correct(
                mem_b2,
                mode=CORRECTION_MODE_WITHDRAW,
                authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            assert wd_b2["success"] is True

            rb_wd = dr.rebuild_topic(pool, correction_id=cor_ab2_id, provider=_provider)
            assert rb_wd["status"] == dr.REBUILD_NO_REPLACEMENT, rb_wd
            assert rb_wd["success"] is False
            assert provider_calls == []
        finally:
            _cleanup(conn)
            pool.shutdown()


def test_pg16_delayed_abc_rebuild_records_rebuilt_from_and_invalidates_on_archive_c():
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            t1 = _PREFIX + "topic_delayed_abc"
            qa1 = _seed_qa_and_topic(conn, suffix="delayed_abc", topic_id=t1)
            mem_a = _PREFIX + "mem_dabc_a"
            assert writer.create(
                category="facts",
                title=_PREFIX + "dabc_fact",
                content="Fact A",
                memory_id=mem_a,
                provenance={"source_qa_id": str(qa1), "test_prefix": _PREFIX},
            ).success is True

            corr_ab = writer.correct(
                mem_a, "Fact B", authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            assert corr_ab["success"] is True
            mem_b = corr_ab["new_memory_id"]
            cor_ab_id = corr_ab["relation"]["correction_id"]

            # B -> C commits BEFORE cor_ab is rebuilt.
            corr_bc = writer.correct(
                mem_b, "Fact C", authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            assert corr_bc["success"] is True
            mem_c = corr_bc["new_memory_id"]

            # Delayed rebuild of cor_ab builds T2 from canonical current C.
            rb = dr.rebuild_topic(
                pool,
                correction_id=cor_ab_id,
                provider=lambda ctx: {
                    "title": f"{_PREFIX}rebuilt_from_c",
                    "summary": "Rebuilt from C",
                    "body": "Rebuilt body from C",
                    "keywords": ["c"],
                },
            )
            assert rb["status"] == dr.REBUILD_APPLIED, rb
            assert rb["success"] is True
            t2 = rb["new_derived_id"]
            assert t2 and t2 != t1

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT replacement_memory_id, rebuilt_from_memory_id, replacement_derived_id "
                    "FROM public.derived_memory_invalidations "
                    "WHERE correction_id = %s AND derived_id = %s",
                    (cor_ab_id, t1),
                )
                row = cur.fetchone()
                assert row == (mem_b, mem_c, t2), row

            # Archiving C must discover and invalidate T2 via rebuilt_from_memory_id.
            arch_c = writer.archive(mem_c)
            assert arch_c.archived is True
            assert arch_c.derived_propagation == di.DERIVED_PROPAGATION_APPLIED
            assert t2 in di.invalidated_ids(pool, di.DERIVED_KIND_TOPIC)
        finally:
            _cleanup(conn)
            pool.shutdown()


def test_pg16_concurrent_bc_correction_or_archive_during_provider_aborts_rebuild():
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)

            # ── Case 1: concurrent B -> C committed during _invoke_provider ─
            t1 = _PREFIX + "topic_race_bc"
            qa1 = _seed_qa_and_topic(conn, suffix="race_bc", topic_id=t1)
            mem_a = _PREFIX + "mem_race_a"
            assert writer.create(
                category="facts",
                title=_PREFIX + "race_fact",
                content="Race A",
                memory_id=mem_a,
                provenance={"source_qa_id": str(qa1), "test_prefix": _PREFIX},
            ).success is True

            corr_ab = writer.correct(
                mem_a, "Race B", authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            assert corr_ab["success"] is True
            mem_b = corr_ab["new_memory_id"]
            cor_ab_id = corr_ab["relation"]["correction_id"]
            race_result: dict = {}

            def _racy_provider(ctx: dict) -> dict:
                assert ctx["replacement_memory"]["memory_id"] == mem_b
                race_result["bc"] = writer.correct(
                    mem_b, "Race C", authority=REQUIRED_CORRECTION_AUTHORITY,
                )
                return {
                    "title": f"{_PREFIX}stale_t2",
                    "summary": "Stale B",
                    "body": "Stale body from B",
                    "keywords": ["stale"],
                }

            rb = dr.rebuild_topic(pool, correction_id=cor_ab_id, provider=_racy_provider)
            assert race_result["bc"]["success"] is True
            assert rb["status"] == dr.REBUILD_FAILED, rb
            assert rb["success"] is False
            assert rb["new_derived_id"] is None

            stale_t2 = dr.rebuilt_topic_id(t1, cor_ab_id)
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM public.topics WHERE topic_id = %s", (stale_t2,))
                assert cur.fetchone() is None
                cur.execute(
                    "SELECT state, replacement_derived_id "
                    "FROM public.derived_memory_invalidations "
                    "WHERE correction_id = %s AND derived_id = %s",
                    (cor_ab_id, t1),
                )
                assert cur.fetchone() == (di.STATE_PENDING_REBUILD, None)

            # ── Case 2: concurrent archive of B2 during _invoke_provider ──
            t2 = _PREFIX + "topic_race_arch"
            qa2 = _seed_qa_and_topic(conn, suffix="race_arch", topic_id=t2)
            mem_a2 = _PREFIX + "mem_race2_a"
            assert writer.create(
                category="facts",
                title=_PREFIX + "race2_fact",
                content="Race2 A",
                memory_id=mem_a2,
                provenance={"source_qa_id": str(qa2), "test_prefix": _PREFIX},
            ).success is True

            corr_ab2 = writer.correct(
                mem_a2, "Race2 B", authority=REQUIRED_CORRECTION_AUTHORITY,
            )
            assert corr_ab2["success"] is True
            mem_b2 = corr_ab2["new_memory_id"]
            cor_ab2_id = corr_ab2["relation"]["correction_id"]

            def _racy_archive_provider(_ctx: dict) -> dict:
                arch = writer.archive(mem_b2)
                assert arch.archived is True
                return {
                    "title": f"{_PREFIX}stale_t2_arch",
                    "summary": "Stale B2",
                    "body": "Stale body from B2",
                    "keywords": ["stale"],
                }

            rb2 = dr.rebuild_topic(pool, correction_id=cor_ab2_id, provider=_racy_archive_provider)
            assert rb2["status"] == dr.REBUILD_FAILED, rb2
            assert rb2["success"] is False
            assert rb2["new_derived_id"] is None

            stale_t2_2 = dr.rebuilt_topic_id(t2, cor_ab2_id)
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM public.topics WHERE topic_id = %s", (stale_t2_2,))
                assert cur.fetchone() is None
        finally:
            _cleanup(conn)
            pool.shutdown()


def test_pg16_failed_archive_invalidation_replays_via_archive_delete_and_propagate(
    monkeypatch, tmp_path: Path
):
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            real_propagate_archive = di.propagate_archive

            # ── Flow 1: archive() fails sidecar -> archive() retry applies -> v3_delete deduplicates ──
            t_x1 = _PREFIX + "topic_replay_1"
            qa1 = _seed_qa_and_topic(conn, suffix="replay1", topic_id=t_x1)
            mem1 = _PREFIX + "mem_replay_1"
            assert writer.create(
                category="facts",
                title=_PREFIX + "replay_fact_1",
                content="Fact for archive replay 1",
                memory_id=mem1,
                provenance={"source_qa_id": str(qa1), "test_prefix": _PREFIX},
            ).success is True

            def _boom(pg, *, memory_id, provenance=None, dry_run=False):
                raise RuntimeError("simulated sidecar outage")

            monkeypatch.setattr(di, "propagate_archive", _boom)
            first = writer.archive(mem1)
            assert first.found is True
            assert first.archived is True
            assert first.derived_propagation == di.DERIVED_PROPAGATION_PENDING
            assert first.derived_receipt is not None
            assert first.derived_receipt["success"] is False
            assert t_x1 not in di.invalidated_ids(pool, di.DERIVED_KIND_TOPIC)

            monkeypatch.setattr(di, "propagate_archive", real_propagate_archive)

            retry_arch = writer.archive(mem1)
            assert retry_arch.found is True
            assert retry_arch.already_archived is True
            assert retry_arch.derived_propagation == di.DERIVED_PROPAGATION_APPLIED
            assert retry_arch.derived_receipt is not None
            assert retry_arch.derived_receipt["status"] == di.PROPAGATION_APPLIED
            assert t_x1 in di.invalidated_ids(pool, di.DERIVED_KIND_TOPIC)

            arc_cid_1 = di.archive_correction_id(mem1)
            assert len(di.list_invalidations(pool, correction_id=arc_cid_1)) == 1

            retry_del = json.loads(
                handle_v3_delete(
                    {"source_id": mem1, "yes": True},
                    pool=pool,
                    effective_config={"basePath": str(tmp_path)},
                )
            )
            assert retry_del["success"] is True, retry_del
            assert retry_del["mode"] == "already_archived"
            assert retry_del["derived_propagation"] == di.DERIVED_PROPAGATION_DEDUPLICATED
            assert retry_del["derived_receipt"]["status"] == di.PROPAGATION_DEDUPLICATED
            assert len(di.list_invalidations(pool, correction_id=arc_cid_1)) == 1

            # ── Flow 2: v3_delete fails sidecar -> v3_update(action='propagate') replays arc_ ID ──
            t_x2 = _PREFIX + "topic_replay_2"
            qa2 = _seed_qa_and_topic(conn, suffix="replay2", topic_id=t_x2)
            mem2 = _PREFIX + "mem_replay_2"
            assert writer.create(
                category="facts",
                title=_PREFIX + "replay_fact_2",
                content="Fact for archive replay 2",
                memory_id=mem2,
                provenance={"source_qa_id": str(qa2), "test_prefix": _PREFIX},
            ).success is True

            monkeypatch.setattr(di, "propagate_archive", _boom)
            del_fail = json.loads(
                handle_v3_delete(
                    {"source_id": mem2, "yes": True},
                    pool=pool,
                    effective_config={"basePath": str(tmp_path)},
                )
            )
            assert del_fail["success"] is True, del_fail
            assert del_fail["mode"] == "archived"
            assert del_fail["derived_propagation"] == di.DERIVED_PROPAGATION_PENDING
            assert t_x2 not in di.invalidated_ids(pool, di.DERIVED_KIND_TOPIC)

            monkeypatch.setattr(di, "propagate_archive", real_propagate_archive)
            arc_cid_2 = di.archive_correction_id(mem2)

            # Dry-run writes nothing.
            dry_prop = json.loads(
                handle_v3_update(
                    {
                        "action": "propagate",
                        "correction_id": arc_cid_2,
                        "propagate_dry_run": True,
                    },
                    pool=pool,
                    effective_config={"basePath": str(tmp_path)},
                )
            )
            assert dry_prop["success"] is True, dry_prop
            assert dry_prop["dry_run"] is True
            assert dry_prop["counts"]["would_invalidate"] == 1
            assert t_x2 not in di.invalidated_ids(pool, di.DERIVED_KIND_TOPIC)

            # Replay without memory_id resolves archived mem2 and invalidates t_x2.
            prop_apply = json.loads(
                handle_v3_update(
                    {"action": "propagate", "correction_id": arc_cid_2},
                    pool=pool,
                    effective_config={"basePath": str(tmp_path)},
                )
            )
            assert prop_apply["success"] is True, prop_apply
            assert prop_apply["status"] == di.PROPAGATION_APPLIED
            assert prop_apply["derived_propagation"] == di.DERIVED_PROPAGATION_APPLIED
            assert prop_apply["source_memory_id"] == mem2
            assert t_x2 in di.invalidated_ids(pool, di.DERIVED_KIND_TOPIC)
            assert len(di.list_invalidations(pool, correction_id=arc_cid_2)) == 1

            # Replay with explicit memory_id deduplicates with zero duplicate rows.
            prop_dedup = json.loads(
                handle_v3_update(
                    {
                        "action": "propagate",
                        "correction_id": arc_cid_2,
                        "memory_id": mem2,
                    },
                    pool=pool,
                    effective_config={"basePath": str(tmp_path)},
                )
            )
            assert prop_dedup["success"] is True, prop_dedup
            assert prop_dedup["status"] == di.PROPAGATION_DEDUPLICATED
            assert prop_dedup["derived_propagation"] == di.DERIVED_PROPAGATION_DEDUPLICATED
            assert prop_dedup["counts"]["invalidated"] == 0
            assert len(di.list_invalidations(pool, correction_id=arc_cid_2)) == 1

            # Unresolved or mismatched arc_ ID fails closed (never PROPAGATION_NO_LINEAGE).
            prop_unknown = json.loads(
                handle_v3_update(
                    {
                        "action": "propagate",
                        "correction_id": di.archive_correction_id(_PREFIX + "nonexistent"),
                    },
                    pool=pool,
                    effective_config={"basePath": str(tmp_path)},
                )
            )
            assert prop_unknown["success"] is False, prop_unknown
            assert prop_unknown["status"] == di.PROPAGATION_FAILED
            assert prop_unknown["derived_propagation"] == di.DERIVED_PROPAGATION_PENDING

            prop_mismatch = json.loads(
                handle_v3_update(
                    {
                        "action": "propagate",
                        "correction_id": arc_cid_2,
                        "memory_id": mem1,
                    },
                    pool=pool,
                    effective_config={"basePath": str(tmp_path)},
                )
            )
            assert prop_mismatch["success"] is False, prop_mismatch
            assert prop_mismatch["status"] == di.PROPAGATION_FAILED
            assert prop_mismatch["derived_propagation"] == di.DERIVED_PROPAGATION_PENDING
        finally:
            _cleanup(conn)
            pool.shutdown()
