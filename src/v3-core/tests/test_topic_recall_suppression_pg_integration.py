# -*- coding: utf-8 -*-
"""Isolated PostgreSQL 16 + pgvector integration tests verifying M03 topic
suppression and pre-truncation backfill parity across ``recall_pool``,
``v3_search``, ``v3_get(target='search')``, and unscoped
``v3_get(target='prefetch')`` on cold caches, warm NPZ caches, and late
invalidations against warm ``TopicRecallCache`` instances.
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
    skip_context="opt-in isolated-PG TopicRecall suppression parity tests",
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import psycopg2  # noqa: E402
from v3core import derived_invalidation as di  # noqa: E402
from v3core import recall_pool as rp  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.tools import handle_v3_prefetch  # noqa: E402
from v3core.tools.api_get import handle_v3_get  # noqa: E402
from v3core.tools.search import handle_v3_search  # noqa: E402
from v3core.topic_recall import TOPIC_MATRIX_NAME, TOPIC_META_NAME  # noqa: E402
from v3core.topic_recall_cache import TopicRecallCache  # noqa: E402

_REAL_CONNECT = psycopg2.connect
_PREFIX = "m03tr_"


def _vec(x0: float, x1: float) -> list[float]:
    v = [0.0] * 1024
    v[0] = x0
    v[1] = x1
    return v


def _vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


def _cleanup(conn) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM public.derived_memory_invalidations "
            "WHERE derived_id LIKE %s OR correction_id LIKE %s",
            (_PREFIX + "%", _PREFIX + "%"),
        )
        cur.execute("DELETE FROM public.topic_entries WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.topics WHERE topic_id LIKE %s", (_PREFIX + "%",))
    conn.commit()


def _seed_topics(conn) -> tuple[str, str, str]:
    t_inv_1 = _PREFIX + "t_inv_1"
    t_ok_1 = _PREFIX + "t_ok_1"
    t_ok_2 = _PREFIX + "t_ok_2"
    rows = [
        (t_inv_1, "Invalidated Topic 1", "stale summary 1", "stale body 1", _vec(1.0, 0.0)),
        (t_ok_1, "Valid Topic 1", "valid summary 1", "valid body 1", _vec(0.92, 0.39)),
        (t_ok_2, "Valid Topic 2", "valid summary 2", "valid body 2", _vec(0.80, 0.60)),
    ]
    with conn.cursor() as cur:
        for tid, title, summary, body, emb in rows:
            cur.execute(
                "INSERT INTO public.topics (topic_id, title, summary, body, keywords, embedding, status) "
                "VALUES (%s, %s, %s, %s, ARRAY['m03tr'], %s::vector, 'active') "
                "ON CONFLICT (topic_id) DO UPDATE SET "
                "title = EXCLUDED.title, summary = EXCLUDED.summary, body = EXCLUDED.body, "
                "embedding = EXCLUDED.embedding, status = 'active'",
                (tid, title, summary, body, _vec_literal(emb)),
            )
    conn.commit()
    return t_inv_1, t_ok_1, t_ok_2


def _invalidate_topic(conn, *, topic_id: str, suffix: str) -> None:
    corr_id = f"{_PREFIX}cor_{suffix}"
    inv_id = di.invalidation_id(corr_id, di.DERIVED_KIND_TOPIC, topic_id)
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO public.derived_memory_invalidations "
            "(invalidation_id, correction_id, derived_kind, derived_id, source_memory_id, state, reason) "
            "VALUES (%s, %s, %s, %s, %s, 'stale', 'pg16_parity_test') "
            "ON CONFLICT (correction_id, derived_kind, derived_id) DO NOTHING",
            (inv_id, corr_id, di.DERIVED_KIND_TOPIC, topic_id, f"{_PREFIX}mem_{suffix}"),
        )
    conn.commit()


def _surface_ids(
    *,
    query: str,
    q_vec: list[float],
    limit: int,
    core,
    pool: PgPool,
    cfg: dict,
) -> dict[str, list[str]]:
    # 1. recall_pool (topic lane only)
    rp_hits, _ = rp.recall_pool(
        query,
        q_emb=q_vec,
        pg=pool,
        include_keyword=False,
        include_card_vector=False,
        include_message_vector=False,
        include_effective=False,
        include_topic=True,
        include_yin=False,
        include_notes=False,
        core=core,
        config=cfg,
        limit=limit,
    )
    rp_ids = [h.source_id for h in rp_hits if h.source_id.startswith(f"topic_{_PREFIX}")]

    # 2. v3_search
    s_raw = handle_v3_search({"query": query, "limit": limit}, core=core, effective_config=cfg, pool=pool)
    s_payload = json.loads(s_raw)
    assert s_payload["success"] is True, s_payload
    s_ids = [r["source_id"] for r in s_payload["results"] if r["source_id"].startswith(f"topic_{_PREFIX}")]

    # 3. v3_get(target='search')
    gs_raw = handle_v3_get(
        {"target": "search", "query": query, "limit": limit},
        core=core,
        effective_config=cfg,
        pool=pool,
    )
    gs_payload = json.loads(gs_raw)
    assert gs_payload["success"] is True, gs_payload
    gs_ids = [r["source_id"] for r in gs_payload["results"] if r["source_id"].startswith(f"topic_{_PREFIX}")]

    # 4. v3_get(target='prefetch', format='json' / 'ids' / 'chain')
    pj_raw = handle_v3_get(
        {"target": "prefetch", "query": query, "limit": limit, "format": "json"},
        core=core,
        effective_config=cfg,
        pool=pool,
    )
    pj_payload = json.loads(pj_raw)
    assert pj_payload["success"] is True, pj_payload
    pj_ids = [c["source_id"] for c in pj_payload["cards"] if c["source_id"].startswith(f"topic_{_PREFIX}")]

    pi_raw = handle_v3_get(
        {"target": "prefetch", "query": query, "limit": limit, "format": "ids"},
        core=core,
        effective_config=cfg,
        pool=pool,
    )
    pi_payload = json.loads(pi_raw)
    assert pi_payload["success"] is True, pi_payload
    pi_ids = [sid for sid in pi_payload["ids"] if sid.startswith(f"topic_{_PREFIX}")]

    pc_raw = handle_v3_prefetch(
        {"query": query, "limit": limit, "format": "chain"},
        core=core,
        effective_config=cfg,
        pool=pool,
    )
    pc_payload = json.loads(pc_raw)
    assert pc_payload["success"] is True, pc_payload
    pc_ids = [f"topic_{c[1]['id']}" for c in pc_payload["cards"] if str(c[1]["id"]).startswith(_PREFIX)]

    return {
        "recall_pool": rp_ids,
        "v3_search": s_ids,
        "v3_get_search": gs_ids,
        "prefetch_json": pj_ids,
        "prefetch_ids": pi_ids,
        "prefetch_chain": pc_ids,
    }


def test_pg16_topic_suppression_and_backfill_parity_cold_warm_and_late_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    q_vec = _vec(1.0, 0.0)
    embed_cfg = {"endpoint": "http://127.0.0.1:1/v1/embeddings", "model": "test-embed", "api_key": "x"}
    cfg = {"embedding": embed_cfg}

    monkeypatch.setattr("v3core.topic_recall._resolve_data_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr("v3core.topic_recall.call_embedding", lambda *a, **k: list(q_vec))
    monkeypatch.setattr("v3core.embedding.call_embedding", lambda *a, **k: list(q_vec))
    monkeypatch.setattr("v3core.recall_pool._maybe_expand_query", lambda *a, **k: a[0] if a else "")
    monkeypatch.setattr("v3core.embedding.safe_embed_cfg", lambda _c: dict(embed_cfg))

    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    cache1 = None
    cache2 = None
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            t_inv_1, t_ok_1, t_ok_2 = _seed_topics(conn)
            _invalidate_topic(conn, topic_id=t_inv_1, suffix="cold1")

            # ── Phase 1: Cold cache (builds topic_matrix.npz) ────────────
            cache1 = TopicRecallCache(pool=pool, config=cfg)
            core1 = SimpleNamespace(topic_recall_cache=cache1, pg_pool=pool, config=cfg)

            cold_1 = _surface_ids(query="parity check", q_vec=q_vec, limit=1, core=core1, pool=pool, cfg=cfg)
            for name in ("recall_pool", "v3_search", "v3_get_search", "prefetch_json", "prefetch_ids"):
                assert cold_1[name] == [f"topic_{t_ok_1}"], (name, cold_1)
            assert f"topic_{t_inv_1}" not in cold_1["prefetch_chain"]
            assert cold_1["prefetch_chain"][:2] == [f"topic_{t_ok_1}", f"topic_{t_ok_2}"]

            cold_2 = _surface_ids(query="parity check", q_vec=q_vec, limit=2, core=core1, pool=pool, cfg=cfg)
            for name in ("recall_pool", "v3_search", "v3_get_search", "prefetch_json", "prefetch_ids"):
                assert cold_2[name] == [f"topic_{t_ok_1}", f"topic_{t_ok_2}"], (name, cold_2)

            npz_path = tmp_path / TOPIC_MATRIX_NAME
            meta_path = tmp_path / TOPIC_META_NAME
            assert npz_path.exists() and meta_path.exists()
            npz_mtime_before = npz_path.stat().st_mtime

            # ── Phase 2: Warm NPZ cache (fresh TopicRecallCache loads NPZ) ─
            cache2 = TopicRecallCache(pool=pool, config=cfg)
            core2 = SimpleNamespace(topic_recall_cache=cache2, pg_pool=pool, config=cfg)

            warm_1 = _surface_ids(query="parity check", q_vec=q_vec, limit=1, core=core2, pool=pool, cfg=cfg)
            for name in ("recall_pool", "v3_search", "v3_get_search", "prefetch_json", "prefetch_ids"):
                assert warm_1[name] == [f"topic_{t_ok_1}"], (name, warm_1)
            assert f"topic_{t_inv_1}" not in warm_1["prefetch_chain"]

            # ── Phase 3: Late invalidation on warm cache without NPZ rebuild ─
            _invalidate_topic(conn, topic_id=t_ok_1, suffix="late2")

            late_1 = _surface_ids(query="parity check", q_vec=q_vec, limit=1, core=core2, pool=pool, cfg=cfg)
            for name in ("recall_pool", "v3_search", "v3_get_search", "prefetch_json", "prefetch_ids"):
                assert late_1[name] == [f"topic_{t_ok_2}"], (name, late_1)
            assert f"topic_{t_inv_1}" not in late_1["prefetch_chain"]
            assert f"topic_{t_ok_1}" not in late_1["prefetch_chain"]
            assert late_1["prefetch_chain"] == [f"topic_{t_ok_2}"]

            # NPZ file was NOT rewritten for the late invalidation
            assert npz_path.stat().st_mtime == npz_mtime_before
        finally:
            if cache1 is not None:
                cache1.close(timeout=2.0)
            if cache2 is not None:
                cache2.close(timeout=2.0)
            _cleanup(conn)
            pool.shutdown(timeout=5.0)
