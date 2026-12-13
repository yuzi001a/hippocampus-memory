# -*- coding: utf-8 -*-
"""Isolated PostgreSQL + pgvector acceptance tests for M2 effective evidence selection."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pytest

_TEST_DSN = os.environ.get("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", "").strip()
if not _TEST_DSN:
    pytest.skip(
        "HIPPOCAMPUS_TOPIC_V2_TEST_DSN not set — opt-in isolated-PG M2 acceptance skipped",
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
from v3core.evidence_selection import (  # noqa: E402
    PgBoundedComplementProvider,
    fetch_bounded_complements,
)
from v3core.memory_scope import ReadContext  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.pg_store import PgEmbedStore  # noqa: E402
from v3core.recall_pool import RecallHit  # noqa: E402

_REAL_CONNECT = psycopg2.connect
_PREFIX = "m2pg_"


def _cleanup(conn) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM public.memory_relations WHERE from_memory_id LIKE %s OR to_memory_id LIKE %s", (_PREFIX + "%", _PREFIX + "%"))
        cur.execute("DELETE FROM public.explicit_memories WHERE memory_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.derived_memory_invalidations WHERE canonical_qa_id IN (SELECT id FROM public.qa_pairs WHERE session_id LIKE %s)", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.qa_pairs WHERE session_id LIKE %s", (_PREFIX + "%",))
    conn.commit()


def test_m2_pg16_bounded_1hop_complement_respects_scope_and_invalidations(tmp_path):
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    store = PgEmbedStore({"basePath": str(tmp_path), "storage": {"pg": {}}}, pool=pool)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            sess = _PREFIX + "s1"
            with conn.cursor() as cur:
                # Adjacent same-session QAs: anchor (proj-a), valid sibling (proj-a), invalidated or cross-project
                cur.execute(
                    "INSERT INTO public.qa_pairs (id, source_id, session_id, question, answer, scope, project_id) "
                    "VALUES (99001, %s, %s, 'anchor q', 'anchor a', 'project', %s), "
                    "       (99002, %s, %s, 'cond q', 'cond a', 'project', %s), "
                    "       (99000, %s, %s, 'foreign q', 'foreign a', 'project', %s) "
                    "ON CONFLICT (id) DO NOTHING",
                    (
                        f"qa_sync/pi/{sess}/e1", sess, _PREFIX + "pa",
                        f"qa_sync/pi/{sess}/e2", sess, _PREFIX + "pa",
                        f"qa_sync/pi/{sess}/e0", sess, _PREFIX + "pb",
                    ),
                )
                # Explicit memory relation inside proj-a vs cross-project proj-b
                cur.execute(
                    "INSERT INTO public.explicit_memories (memory_id, title, content, category, status, provenance) "
                    "VALUES (%s, 'm1', 'base fact', 'decision', 'active', %s::jsonb), "
                    "       (%s, 'm2', 'active revision', 'decision', 'active', %s::jsonb), "
                    "       (%s, 'm3', 'cross proj', 'decision', 'active', %s::jsonb) "
                    "ON CONFLICT (memory_id) DO NOTHING",
                    (
                        _PREFIX + "m1", f'{{"scope":"project","project_id":"{_PREFIX}pa"}}',
                        _PREFIX + "m2", f'{{"scope":"project","project_id":"{_PREFIX}pa"}}',
                        _PREFIX + "m3", f'{{"scope":"project","project_id":"{_PREFIX}pb"}}',
                    ),
                )
                cur.execute(
                    "INSERT INTO public.memory_relations "
                    "(relation_id, relation_type, from_memory_id, to_memory_id, correction_id, authority, provenance, request) "
                    "VALUES (%s, 'supersedes', %s, %s, %s, 'user_explicit', 'explicit_tool_request', '{}'::jsonb), "
                    "       (%s, 'supersedes', %s, %s, %s, 'user_explicit', 'explicit_tool_request', '{}'::jsonb) ON CONFLICT DO NOTHING",
                    (
                        _PREFIX + "rel1", _PREFIX + "m1", _PREFIX + "m2", _PREFIX + "cor1",
                        _PREFIX + "rel2", _PREFIX + "m3", _PREFIX + "m1", _PREFIX + "cor2",
                    ),
                )
            conn.commit()

            reader_a = ReadContext(project_id=_PREFIX + "pa")
            provider = PgBoundedComplementProvider(store, reader_a)
            anchors = [
                RecallHit(source_id="qa_99001", title="a", content_preview="a", content="a", category="qa", tags=[], kind="qa"),
                RecallHit(source_id=_PREFIX + "m1", title="m1", content_preview="m1", content="m1", category="decision", tags=[], kind="active_memory"),
            ]
            comps, decisions = fetch_bounded_complements(
                anchors, reader=reader_a, provider=provider, max_hops=1, max_complements=4
            )
            comp_ids = {c.source_id for c in comps}
            assert "qa_99002" in comp_ids
            assert (_PREFIX + "m2") in comp_ids
            assert "qa_99000" not in comp_ids
            assert (_PREFIX + "m3") not in comp_ids
            assert any(d["source_id"] == (_PREFIX + "m3") and d["reason"] == "scope_denied" for d in decisions)
        finally:
            pool.shutdown()
            _cleanup(conn)
