# -*- coding: utf-8 -*-
"""Isolated PostgreSQL + pgvector acceptance tests for M5 scale, ANN selectivity, backfill & progress."""
from __future__ import annotations

import json
import math
import os
import random
import sys
from pathlib import Path

import pytest

_TEST_DSN = os.environ.get("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", "").strip()
if not _TEST_DSN:
    pytest.skip(
        "HIPPOCAMPUS_TOPIC_V2_TEST_DSN not set — opt-in isolated-PG M5 acceptance skipped",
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

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
if str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))

import psycopg2  # noqa: E402
from v3core.active_memory_store import ActiveMemoryReader  # noqa: E402
from v3core.embed_failures import EmbedOutcome, EmbedOutcomeStatus  # noqa: E402
from v3core.memory_scope import ReadContext, qa_scope_sql_filter  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.pipeline_progress import collect_pipeline_progress  # noqa: E402
from v3core.tools import embedding_backfill as backfill  # noqa: E402

_REAL_CONNECT = psycopg2.connect
_PREFIX = "m5pg_"


def _vec_1024(rng: random.Random, *, bias_first: float) -> list[float]:
    vec = [rng.gauss(0.0, 0.05) for _ in range(1024)]
    vec[0] += bias_first
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _vec_lit(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def _cleanup(conn) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM public.explicit_memories WHERE memory_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.qa_pairs WHERE session_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.topics WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.embedding_failures WHERE entity_id LIKE %s", (_PREFIX + "%",))
    conn.commit()


def test_m5_pg16_query_plan_index_footprint_selective_recall_and_offline_keyword_fallback():
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            rng = random.Random(2026)
            proj_tgt = _PREFIX + "proj_target"
            proj_noise = _PREFIX + "proj_noise"
            q_vec = [1.0] + [0.0] * 1023

            with conn.cursor() as cur:
                # 10 selective target rows + 150 dense distractor rows
                for i in range(10):
                    v = _vec_lit(_vec_1024(rng, bias_first=1.5 - i * 0.05))
                    cur.execute(
                        "INSERT INTO public.explicit_memories "
                        "(memory_id, category, title, content, provenance, status, embedding, embed_model) "
                        "VALUES (%s, 'decision', %s, %s, %s::jsonb, 'active', %s::vector, 'm5_test_fp')",
                        (
                            f"{_PREFIX}mem_t_{i}",
                            f"M5目标 {i}",
                            f"目标项目关键证据 {i}",
                            json.dumps({"scope": "project", "project_id": proj_tgt}),
                            v,
                        ),
                    )
                for j in range(150):
                    v = _vec_lit(_vec_1024(rng, bias_first=3.5))
                    cur.execute(
                        "INSERT INTO public.explicit_memories "
                        "(memory_id, category, title, content, provenance, status, embedding, embed_model) "
                        "VALUES (%s, 'decision', %s, %s, %s::jsonb, 'active', %s::vector, 'm5_test_fp')",
                        (
                            f"{_PREFIX}mem_n_{j}",
                            f"M5干扰 {j}",
                            f"噪声项目正文 {j}",
                            json.dumps({"scope": "project", "project_id": proj_noise}),
                            v,
                        ),
                    )
                cur.execute(
                    "INSERT INTO public.qa_pairs (id, source_id, session_id, question, answer, scope, project_id) "
                    "VALUES (99501, %s, %s, 'PgPool 连接池超时怎么恢复', '先排空队列再重建', 'project', %s), "
                    "       (99502, %s, %s, 'PgPool 机密', '跨项目不应返回', 'project', %s) ON CONFLICT (id) DO NOTHING",
                    (f"qa_sync/pi/{_PREFIX}s/1", _PREFIX + "s", proj_tgt, f"qa_sync/pi/{_PREFIX}s/2", _PREFIX + "s", proj_noise),
                )
            conn.commit()

            # Measure table + index footprint & query plan
            with conn.cursor() as cur:
                cur.execute("SELECT pg_relation_size('public.qa_pairs'), pg_indexes_size('public.qa_pairs')")
                rel_bytes, idx_bytes = cur.fetchone()
                assert rel_bytes >= 0 and idx_bytes >= 0
                cur.execute(
                    "EXPLAIN (FORMAT JSON) SELECT id FROM public.qa_pairs WHERE scope = 'project' AND project_id = %s",
                    (proj_tgt,),
                )
                plan_json = cur.fetchone()[0]
                assert isinstance(plan_json, list) and "Plan" in plan_json[0]

            # Scoped search_vector recovers all 10 target rows; naive global top-20 loses them to noise
            reader = ActiveMemoryReader(pool=pool)
            scoped_hits = reader.search_vector(q_vec, limit=10, read_context=ReadContext(project_id=proj_tgt))
            assert len(scoped_hits) == 10
            assert all(h["memory_id"].startswith(f"{_PREFIX}mem_t_") for h in scoped_hits)

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT memory_id, provenance->>'project_id' FROM public.explicit_memories "
                    "WHERE memory_id LIKE %s AND status = 'active' "
                    "ORDER BY embedding <=> %s::vector LIMIT 20",
                    (_PREFIX + "%", _vec_lit(q_vec)),
                )
                naive_post = [r[0] for r in cur.fetchall() if r[1] == proj_tgt]
            assert len(naive_post) < 10

            # Embedding-offline fallback: keyword + scoped QA read returns only proj_tgt
            kw_hits = reader.search_keyword("关键证据", limit=20, read_context=ReadContext(project_id=proj_tgt))
            assert len(kw_hits) == 10
            scope_sql, scope_params = qa_scope_sql_filter(ReadContext(project_id=proj_tgt), alias="q")
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT q.id, q.project_id FROM public.qa_pairs q WHERE q.session_id = %s AND {scope_sql}",
                    (_PREFIX + "s", *scope_params),
                )
                qa_rows = cur.fetchall()
            assert qa_rows == [(99501, proj_tgt)]
        finally:
            pool.shutdown()
            _cleanup(conn)


def test_m5_pg16_backfill_throttle_pause_resume_and_progress_overlap(monkeypatch, tmp_path):
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            with conn.cursor() as cur:
                for i in range(6):
                    cur.execute(
                        "INSERT INTO public.topics (topic_id, title, summary, body, keywords, status, embedding) "
                        "VALUES (%s, %s, 'S', 'Body', ARRAY['m5'], 'active', NULL) ON CONFLICT (topic_id) DO NOTHING",
                        (f"{_PREFIX}t_{i}", f"M5 Topic {i}"),
                    )
            conn.commit()

            # Write local pending markers so pipeline_progress measures queue age separately
            live_dir = tmp_path / "j" / "pending_live_buffer"
            qa_dir = tmp_path / "j" / "pending_qa"
            live_dir.mkdir(parents=True)
            qa_dir.mkdir(parents=True)
            (live_dir / "m1.json").write_text("{}", encoding="utf-8")
            (qa_dir / "q1.json").write_text("{}", encoding="utf-8")

            det_vec = [0.0] * 1024
            det_vec[0] = 1.0
            monkeypatch.setattr(
                "v3core.embed_failures.embed_for_write",
                lambda *a, **k: EmbedOutcome(
                    status=EmbedOutcomeStatus.OK,
                    vector=det_vec,
                    model_fingerprint="m5_test_fp",
                ),
            )

            sleeps: list[float] = []
            fg_states = [True, False]
            pause_flag = [False]

            def _fg() -> bool:
                v = fg_states.pop(0) if fg_states else False
                if not v:
                    pause_flag[0] = True
                return v

            # Pass 1: batch_size=2, yields to foreground, pauses cleanly after 2 rows
            st1 = backfill.backfill_table(
                conn,
                "topics",
                embed_cfg={"_fingerprint": "m5_test_fp"},
                apply=True,
                limit=20,
                batch_size=2,
                yield_seconds=0.01,
                foreground_active=_fg,
                pause_check=lambda: pause_flag[0],
                sleep_fn=sleeps.append,
            )
            assert st1.repaired == 2
            assert st1.batches_completed == 1
            assert st1.foreground_yields >= 1
            assert st1.paused is True

            prog = collect_pipeline_progress(tmp_path, conn)
            assert prog["received"]["pending_live_markers"] == 1
            assert isinstance(prog["received"]["oldest_pending_live_age_s"], float)
            assert prog["processed"]["pending_qa_markers"] == 1
            assert prog["accounting"]["markers_and_rows_may_overlap"] is True

            # Pass 2: resume without pause -> repairs remaining 4 rows
            st2 = backfill.backfill_table(
                conn,
                "topics",
                embed_cfg={"_fingerprint": "m5_test_fp"},
                apply=True,
                limit=20,
                batch_size=2,
                yield_seconds=0.01,
                sleep_fn=sleeps.append,
            )
            assert st2.repaired == 4
            assert st2.paused is False

            # Pass 3: idempotent replay -> 0 remaining
            st3 = backfill.backfill_table(
                conn,
                "topics",
                embed_cfg={"_fingerprint": "m5_test_fp"},
                apply=True,
                limit=20,
                batch_size=2,
            )
            assert st3.selected == 0 and st3.repaired == 0
        finally:
            _cleanup(conn)
