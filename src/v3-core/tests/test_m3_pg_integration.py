# -*- coding: utf-8 -*-
"""Isolated PostgreSQL + pgvector acceptance tests for M3 revision & temporal semantics."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

_TEST_DSN = os.environ.get("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", "").strip()
if not _TEST_DSN:
    pytest.skip(
        "HIPPOCAMPUS_TOPIC_V2_TEST_DSN not set — opt-in isolated-PG M3 acceptance skipped",
        allow_module_level=True,
    )


def _parse_dsn(dsn: str) -> dict[str, str]:
    try:
        from psycopg2.extensions import parse_dsn as _pg_parse_dsn

        parsed = _pg_parse_dsn(dsn)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items() if v is not None}
    except Exception:
        pass
    out: dict[str, str] = {}
    for tok in dsn.split():
        if "=" in tok:
            k, _, v = tok.partition("=")
            out[k.strip()] = v.strip()
    return out


_DSN_PARTS = _parse_dsn(_TEST_DSN)
_DSN_PORT = _DSN_PARTS.get("port", "")
_DSN_HOST = _DSN_PARTS.get("host", "")
_DSN_DB = _DSN_PARTS.get("dbname", _DSN_PARTS.get("database", ""))
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "localhost.localdomain"}

if _DSN_PORT == "5433" or _DSN_DB == "v3embeddings":
    pytest.skip(
        "HIPPOCAMPUS_TOPIC_V2_TEST_DSN targets production (port 5433 / v3embeddings); refusing to run.",
        allow_module_level=True,
    )
if _DSN_HOST and _DSN_HOST.lower() not in _LOOPBACK_HOSTS:
    pytest.skip(
        f"HIPPOCAMPUS_TOPIC_V2_TEST_DSN host={_DSN_HOST!r} is not loopback; refusing to run.",
        allow_module_level=True,
    )

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import psycopg2  # noqa: E402
from v3core.memory_scope import ReadContext  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.revision_guard import (  # noqa: E402
    encode_misstatement_reason,
    filter_stale_checkpoint,
    track_post_commit_revision,
)
from v3core.topic_v2 import query_topic_claims_timeline  # noqa: E402

_REAL_CONNECT = psycopg2.connect
_PREFIX = "m3pg_"


def _cleanup(conn) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM public.derived_memory_invalidations WHERE correction_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.memory_relations WHERE from_memory_id LIKE %s OR to_memory_id LIKE %s", (_PREFIX + "%", _PREFIX + "%"))
        cur.execute("DELETE FROM public.explicit_memories WHERE memory_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claim_evidence WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claims WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.topics WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.observation_notes WHERE version LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.yin_paragraphs WHERE yin_version LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.qa_pairs WHERE session_id LIKE %s", (_PREFIX + "%",))
    conn.commit()


def test_m3_pg16_temporal_aba_misstatement_known_at_and_scope():
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            t_aba = _PREFIX + "aba"
            t_mis = _PREFIX + "mis"
            d1 = "2026-12-01T00:00:00+00:00"
            d3 = "2026-12-03T00:00:00+00:00"
            d5 = "2026-12-05T00:00:00+00:00"
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.topics (topic_id, title, summary, body, keywords, status) "
                    "VALUES (%s, 'ABA', 'A', 'A', ARRAY['aba'], 'active'), "
                    "       (%s, 'MIS', 'Green', 'Green', ARRAY['mis'], 'active') "
                    "ON CONFLICT (topic_id) DO NOTHING",
                    (t_aba, t_mis),
                )
                # A (d1..d3) -> B (d3..d5) -> A2 (d5..) + unversioned legacy_seed
                cur.execute(
                    "INSERT INTO public.topic_claims "
                    "(claim_id, topic_id, claim_text, kind, status, replaced_by_claim_id, supersede_reason, "
                    " created_at, updated_at, superseded_at, effective_at, recorded_superseded_at, recorded_payload_at) "
                    "VALUES "
                    "(%s, %s, '方案A', 'decision', 'superseded', %s, '切到B', %s, %s, %s, %s, %s, %s), "
                    "(%s, %s, '方案B', 'decision', 'superseded', %s, '切回A', %s, %s, %s, %s, %s, %s), "
                    "(%s, %s, '方案A', 'decision', 'active', '', '', %s, %s, NULL, %s, NULL, %s), "
                    "(%s, %s, '未版本化旧摘要', 'legacy_seed', 'active', '', '', %s, %s, NULL, NULL, NULL, %s)",
                    (
                        _PREFIX + "cA1", t_aba, _PREFIX + "cB", d1, d1, d3, d1, d3, d1,
                        _PREFIX + "cB", t_aba, _PREFIX + "cA2", d3, d3, d5, d3, d5, d3,
                        _PREFIX + "cA2", t_aba, d5, d5, d5, d5,
                        _PREFIX + "cSeed", t_aba, d1, d1, d1,
                    ),
                )
                # Misstatement: Red recorded d1, retracted d5 as misstatement in favor of Green (effective d1)
                cur.execute(
                    "INSERT INTO public.topic_claims "
                    "(claim_id, topic_id, claim_text, kind, status, replaced_by_claim_id, supersede_reason, "
                    " created_at, updated_at, superseded_at, effective_at, recorded_superseded_at, recorded_payload_at) "
                    "VALUES "
                    "(%s, %s, '红线(误述)', 'decision', 'superseded', %s, %s, %s, %s, %s, %s, %s, %s), "
                    "(%s, %s, '绿线(更正)', 'rule', 'active', '', '', %s, %s, NULL, %s, NULL, %s)",
                    (
                        _PREFIX + "cRed", t_mis, _PREFIX + "cGreen", encode_misstatement_reason("用户误述"),
                        d1, d1, d5, d1, d5, d1,
                        _PREFIX + "cGreen", t_mis, d5, d5, d1, d5,
                    ),
                )
            conn.commit()

            # 1. A -> B -> A across Day 2, Day 4, Day 6
            r_d2 = query_topic_claims_timeline(pool, t_aba, as_of="2026-12-02T12:00:00+00:00", basis="effective")
            assert [c["claim_id"] for c in r_d2["active_at_as_of"]] == [_PREFIX + "cA1"]
            assert any(c["claim_id"] == _PREFIX + "cSeed" for c in r_d2["indeterminate_claims"])

            r_d4 = query_topic_claims_timeline(pool, t_aba, as_of="2026-12-04T12:00:00+00:00", basis="effective")
            assert [c["claim_id"] for c in r_d4["active_at_as_of"]] == [_PREFIX + "cB"]

            r_d6 = query_topic_claims_timeline(pool, t_aba, as_of="2026-12-06T12:00:00+00:00", basis="effective")
            assert [c["claim_id"] for c in r_d6["active_at_as_of"]] == [_PREFIX + "cA2"]

            # 2. Misstatement: Day 3 today (effective) -> Green active, Red in misstated_claims (never active/superseded)
            r_mis_today = query_topic_claims_timeline(pool, t_mis, as_of="2026-12-03T12:00:00+00:00", basis="effective")
            assert [c["claim_id"] for c in r_mis_today["active_at_as_of"]] == [_PREFIX + "cGreen"]
            assert r_mis_today["superseded_before_as_of"] == []
            assert [c["claim_id"] for c in r_mis_today["misstated_claims"]] == [_PREFIX + "cRed"]

            # 3. Misstatement: Day 3 known_at Day 3 -> Red still visible as active, Green invisible!
            r_mis_k3 = query_topic_claims_timeline(
                pool, t_mis, as_of="2026-12-03T12:00:00+00:00", basis="effective", known_at="2026-12-03T12:00:00+00:00"
            )
            assert [c["claim_id"] for c in r_mis_k3["active_at_as_of"]] == [_PREFIX + "cRed"]
            assert r_mis_k3["misstated_claims"] == []

            # 4. Restricted ReadContext must fail closed on historical unscoped topics.
            r_denied = query_topic_claims_timeline(
                pool, t_mis, as_of="2026-12-03T12:00:00+00:00", basis="effective",
                read_context=ReadContext(project_id="proj-a"),
            )
            assert r_denied["success"] is False and r_denied["error_code"] == "SCOPE_UNAUTHORIZED"
        finally:
            pool.shutdown()
            _cleanup(conn)


def test_m3_pg16_post_commit_invalidation_cache_reset_and_mixed_fallback():
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    pool._prefetch_qa_snapshot_cache = {"version": (1, 1), "rows": [("cached",)]}
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            sess = _PREFIX + "s1"
            qa_id = 99101
            qa_other = 99102
            qa_valid = 99103
            topic_id = _PREFIX + "t1"
            mem_old = _PREFIX + "m_old"
            mem_new = _PREFIX + "m_new"
            cor_id = _PREFIX + "cor_1"
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.qa_pairs (id, source_id, session_id, question, answer, scope, project_id) "
                    "VALUES (%s, %s, %s, 'q_a', 'a_a', 'project', %s), "
                    "       (%s, %s, %s, 'q_b', 'a_b', 'project', %s), "
                    "       (%s, %s, %s, 'q_c', 'a_c', 'project', %s) ON CONFLICT (id) DO NOTHING",
                    (
                        qa_id, f"qa_sync/pi/{sess}/e1", sess, _PREFIX + "pa",
                        qa_other, f"qa_sync/pi/{sess}/e2", sess, _PREFIX + "pb",
                        qa_valid, f"qa_sync/pi/{sess}/e3", sess, _PREFIX + "pa",
                    ),
                )
                cur.execute(
                    "INSERT INTO public.explicit_memories (memory_id, title, content, category, status, provenance) "
                    "VALUES (%s, 'old', 'old body', 'decision', 'archived', %s::jsonb), "
                    "       (%s, 'new', 'new body', 'decision', 'active', %s::jsonb) ON CONFLICT (memory_id) DO NOTHING",
                    (
                        mem_old, f'{{"scope":"project","project_id":"{_PREFIX}pa","source_qa_id":"{qa_id}"}}',
                        mem_new, f'{{"scope":"project","project_id":"{_PREFIX}pa","source_qa_id":"{qa_id}"}}',
                    ),
                )
                cur.execute(
                    "INSERT INTO public.memory_relations "
                    "(relation_id, relation_type, from_memory_id, to_memory_id, correction_id, authority, provenance, request) "
                    "VALUES (%s, 'supersedes', %s, %s, %s, 'user_explicit', 'explicit_tool_request', '{}'::jsonb) ON CONFLICT DO NOTHING",
                    (_PREFIX + "rel1", mem_old, mem_new, cor_id),
                )
                cur.execute(
                    "INSERT INTO public.topics (topic_id, title, summary, body, keywords, status) "
                    "VALUES (%s, 'T1', 'S1', 'B1', ARRAY['t1'], 'active') ON CONFLICT (topic_id) DO NOTHING",
                    (topic_id,),
                )
                cur.execute(
                    "INSERT INTO public.topic_claims (claim_id, topic_id, claim_text, kind, status) "
                    "VALUES (%s, %s, 'old claim', 'decision', 'active') ON CONFLICT (claim_id) DO NOTHING",
                    (_PREFIX + "c1", topic_id),
                )
                cur.execute(
                    "INSERT INTO public.topic_claim_evidence (claim_id, topic_id, qa_id, relation) "
                    "VALUES (%s, %s, %s, 'supports') ON CONFLICT DO NOTHING",
                    (_PREFIX + "c1", topic_id, qa_id),
                )
                cur.execute(
                    "INSERT INTO public.observation_notes (version, content, source_qa_range) "
                    "VALUES (%s, 'mixed note', int8range(%s, %s, '[]'))",
                    (_PREFIX + "v1", qa_id, qa_valid),
                )
                cur.execute(
                    "INSERT INTO public.yin_paragraphs (yin_version, section, content) "
                    "VALUES (%s, 'main', %s)",
                    (_PREFIX + "y1", f"mixed yin [{qa_id}]"),
                )
            conn.commit()

            # First post-commit run -> propagates invalidations, clears caches, returns scoped raw fallback
            rep1 = track_post_commit_revision(
                pool,
                revision_id=cor_id,
                memory_id=mem_old,
                topic_id=topic_id,
                affected_qa_ids=[qa_id, qa_other, qa_valid],
                reader=ReadContext(project_id=_PREFIX + "pa"),
            )
            assert rep1["propagation"]["derived_propagation"] == "applied"
            assert rep1["propagation"]["status"] == "PROPAGATION_APPLIED"
            assert rep1["caches_cleared"]["qa_snapshot"] is True
            assert pool._prefetch_qa_snapshot_cache["rows"] is None
            assert topic_id in rep1["suppressed_ids"]["topic"]
            assert rep1["suppressed_ids"]["observer_note"]
            assert rep1["mixed_summary_avoided"]
            # Invalidated qa_id (99101) is not resurrected and cross-project qa_other (99102) is blocked;
            # only unaffected authorized raw qa_valid (99103) is returned.
            assert rep1["fallback_raw_qa_ids"] == [qa_valid]

            # Idempotent replay -> 0 new sidecar rows
            rep2 = track_post_commit_revision(
                pool,
                revision_id=cor_id,
                memory_id=mem_old,
                topic_id=topic_id,
                affected_qa_ids=[qa_id, qa_valid],
                reader=ReadContext(project_id=_PREFIX + "pa"),
            )
            assert rep2["propagation"]["derived_propagation"] == "deduplicated"
            assert rep2["propagation"]["status"] == "PROPAGATION_DEDUPLICATED"

            # Stale checkpoint referencing invalidated topic is detected
            stale_cp = {"checkpoint_id": "cp_m3", "summary": f"continue {topic_id}"}
            is_stale, refs = filter_stale_checkpoint(stale_cp, invalidated_topic_ids=rep2["suppressed_ids"]["topic"])
            assert is_stale is True and f"topic:{topic_id}" in refs
        finally:
            pool.shutdown()
            _cleanup(conn)
