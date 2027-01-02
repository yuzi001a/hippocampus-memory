# -*- coding: utf-8 -*-
"""Isolated real PostgreSQL + pgvector acceptance tests for Topic V2.

Opt-in gate:
    Runs ONLY when ``HIPPOCAMPUS_TOPIC_V2_TEST_DSN`` is set and points to a
    loopback, non-production (port != 5433, dbname != 'v3embeddings') database.
    When unset (e.g. default no-PG unit suite), skips cleanly at collection time.
    In GitHub Actions CI, the ``isolated-pg-topic-v2`` job provisions an
    ephemeral ``pgvector/pgvector:pg16`` container, runs ``bootstrap_alpha_db.py``
    twice for idempotency, and executes this full suite.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pytest

from _pg_dsn import require_pg_test_dsn

pytestmark = pytest.mark.pg_integration

_TEST_DSN, _DSN_PARTS = require_pg_test_dsn(
    "HIPPOCAMPUS_TOPIC_V2_TEST_DSN",
    skip_context="opt-in isolated-PG Topic V2 acceptance",
)
_DSN_PORT = _DSN_PARTS.get("port", "")
_DSN_HOST = _DSN_PARTS.get("host", "")
_DSN_DB = _DSN_PARTS.get("dbname", _DSN_PARTS.get("database", ""))

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))


def _resolve_real_connect() -> Callable[..., Any]:
    import psycopg2 as _psycopg2

    fn = getattr(_psycopg2, "connect", None)
    if callable(fn) and getattr(fn, "__module__", "").startswith("psycopg2"):
        return fn
    try:
        from psycopg2._psycopg import _connect as _raw_connect  # type: ignore

        def _compat_connect(dsn: str = "", **kwargs: Any):
            if dsn:
                return _raw_connect(dsn)
            parts = []
            for k, v in kwargs.items():
                if v is not None and v != "":
                    key = "dbname" if k == "database" else k
                    parts.append(f"{key}={v}")
            return _raw_connect(" ".join(parts))

        return _compat_connect
    except Exception:
        pass
    return _psycopg2.connect


_REAL_CONNECT = _resolve_real_connect()

import v3core  # noqa: E402
import v3core.config as v3_config  # noqa: E402
from v3core.config_model import PrefetchConfig, from_legacy_dict  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.pg_store import PgEmbedStore  # noqa: E402
from v3core.prefetch import prefetch, prefetch_to_context_block  # noqa: E402
from v3core.tools.topic_maintain_tool import handle_v3_topic_maintain  # noqa: E402
from v3core.topic_v2 import (  # noqa: E402
    consolidate_pg_incremental,
    parse_topic_v2_header,
    strip_topic_v2_header,
)

_QA_PREFIX = "tv2_pg_qa_"
_TOPIC_PREFIX = "tv2_"
_LEGACY_TOPIC_ID = "tv2_pg_legacy_topic"
_NOTE_PREFIX = "tv2_pg_note_"

_THEME_KEYWORDS: list[tuple[int, tuple[str, ...]]] = [
    (0, ("定时", "任务", "调度", "cron", "scheduler", "worker", "event-scheduler")),
    (1, ("日志", "采集", "fluentd", "vector", "logging", "loki")),
    (2, ("数据库", "连接池", "pgbouncer", "postgres", "pg", "sql")),
    (3, ("鉴权", "认证", "jwt", "oauth", "auth", "token")),
    (4, ("部署", "容器", "k8s", "helm", "deploy", "release")),
]


def _make_1024d_embed_fn() -> Callable[[str], list[float]]:
    """Deterministic 1024-dim unit vector generator for pgvector(1024) cosine search."""

    def _embed(text: str) -> list[float]:
        low = str(text or "").lower()
        vec = [0.0] * 1024
        matched_bucket = False
        for bucket, kws in _THEME_KEYWORDS:
            if any(k in low for k in kws):
                base = bucket * 32
                for j in range(16):
                    vec[base + j] += 2.0
                matched_bucket = True
        if not matched_bucket:
            vec[512] = 1.0
        # Fine-grained char trigram features in dimensions 600..1023
        padded = f"^{low}$"
        for i in range(max(len(padded) - 2, 1)):
            tri = padded[i : i + 3].encode("utf-8", errors="ignore")
            h = int.from_bytes(hashlib.blake2b(tri, digest_size=4).digest(), "little")
            idx = 600 + (h % 424)
            vec[idx] += 0.25
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]

    return _embed


_EMBED_FN = _make_1024d_embed_fn()


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(str(x) for x in vec) + "]"


@pytest.fixture(autouse=True)
def _restore_pg_connect():
    import psycopg2 as _psycopg2

    saved = getattr(_psycopg2, "connect", _REAL_CONNECT)
    try:
        _psycopg2.connect = _REAL_CONNECT  # type: ignore[assignment]
    except Exception:
        pass
    try:
        yield
    finally:
        try:
            _psycopg2.connect = saved  # type: ignore[assignment]
        except Exception:
            pass


def _pg_kwargs_from_dsn(parts: dict[str, str]) -> dict[str, Any]:
    return {
        "host": parts.get("host", "127.0.0.1"),
        "port": int(parts.get("port", 5432)),
        "database": parts.get("dbname", parts.get("database", "v3test_isolated")),
        "user": parts.get("user", "v3test"),
        "password": parts.get("password", ""),
    }


def _default_pg_dict_config(base_path: Path) -> dict[str, Any]:
    """Production-shaped config dict WITHOUT explicit prefetch.topic_v2_mode."""
    return {
        "basePath": str(base_path),
        "storage": {
            "pg": _pg_kwargs_from_dsn(_DSN_PARTS),
            "embed": {
                "endpoint": "http://127.0.0.1:0/v1/embeddings",
                "model": "bge-m3",
                "_fingerprint": "tv2-pg-test",
            },
            "rerank": {},
        },
        "prefetch": {
            "dual_path": True,
            "rrf_k": 60,
            "include_message_vector": False,
        },
        "recall": {
            "vector_top_mult": 4,
            "qa_per_term_min": 10,
            "qa_freq_limit": 40,
        },
        "half_life": 30,
    }


@pytest.fixture(scope="module")
def pg_pool() -> PgPool:
    pool = PgPool(lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=0)
    yield pool
    try:
        pool.shutdown()
    except Exception:
        pass


@pytest.fixture(scope="module")
def pg_store(pg_pool: PgPool) -> PgEmbedStore:
    cfg = from_legacy_dict({"storage": {"pg": _pg_kwargs_from_dsn(_DSN_PARTS)}})
    return PgEmbedStore(config=cfg, pool=pg_pool)


_PROTECTED_SCHEMAS = frozenset({"public", "information_schema", "pg_catalog", "pg_toast"})


@dataclass
class _PgCleanupRegistry:
    """Tracks non-prefixed PG16 IDs and temporary schemas created by a test."""

    topic_ids: set[str] = field(default_factory=set)
    memory_ids: set[str] = field(default_factory=set)
    correction_ids: set[str] = field(default_factory=set)
    delivery_hosts: set[str] = field(default_factory=set)
    delivery_source_ids: set[str] = field(default_factory=set)
    checkpoint_ids: set[str] = field(default_factory=set)
    checkpoint_session_ids: set[str] = field(default_factory=set)
    schemas: set[str] = field(default_factory=set)

    def track_topic(self, *topic_ids: str | None) -> None:
        for tid in topic_ids:
            if tid:
                self.topic_ids.add(str(tid))

    def track_memory(self, *memory_ids: str | None) -> None:
        for mid in memory_ids:
            if mid:
                self.memory_ids.add(str(mid))

    def track_correction(self, *correction_ids: str | None) -> None:
        for cid in correction_ids:
            if cid:
                self.correction_ids.add(str(cid))

    def track_delivery(
        self,
        *,
        host: str | None = None,
        source_id: str | None = None,
    ) -> None:
        if host:
            self.delivery_hosts.add(str(host))
        if source_id:
            self.delivery_source_ids.add(str(source_id))

    def track_checkpoint(
        self,
        *,
        checkpoint_id: str | None = None,
        session_id: str | None = None,
    ) -> None:
        if checkpoint_id:
            self.checkpoint_ids.add(str(checkpoint_id))
        if session_id:
            self.checkpoint_session_ids.add(str(session_id))

    def track_schema(self, *schemas: str | None) -> None:
        for schema in schemas:
            if not schema:
                continue
            name = str(schema).strip()
            if not name or name in _PROTECTED_SCHEMAS or name.startswith("pg_"):
                raise ValueError(f"Refusing to track protected schema for cleanup: {schema!r}")
            self.schemas.add(name)


def _table_exists(cur: Any, table_name: str) -> bool:
    cur.execute("SELECT to_regclass(%s)", (f"public.{table_name}",))
    row = cur.fetchone()
    return bool(row and row[0])


def _cleanup_pg_rows(pool: PgPool, registry: _PgCleanupRegistry | None = None) -> None:
    tracked_topics = sorted(registry.topic_ids) if registry else []
    tracked_memories = sorted(registry.memory_ids) if registry else []
    tracked_corrections = sorted(registry.correction_ids) if registry else []
    tracked_delivery_hosts = sorted(registry.delivery_hosts) if registry else []
    tracked_delivery_sources = sorted(registry.delivery_source_ids) if registry else []
    tracked_checkpoint_ids = sorted(registry.checkpoint_ids) if registry else []
    tracked_checkpoint_sessions = sorted(registry.checkpoint_session_ids) if registry else []
    tracked_schemas = sorted(registry.schemas) if registry else []

    with pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute(
            "DELETE FROM public.topic_claim_evidence WHERE topic_id LIKE %s OR topic_id = %s",
            (_TOPIC_PREFIX + "%", _LEGACY_TOPIC_ID),
        )
        cur.execute(
            "DELETE FROM public.topic_claims WHERE topic_id LIKE %s OR topic_id = %s",
            (_TOPIC_PREFIX + "%", _LEGACY_TOPIC_ID),
        )
        cur.execute("DELETE FROM public.topic_entries WHERE topic_id LIKE %s", (_TOPIC_PREFIX + "%",))
        cur.execute(
            "DELETE FROM public.topics WHERE topic_id LIKE %s OR topic_id = %s",
            (_TOPIC_PREFIX + "%", _LEGACY_TOPIC_ID),
        )
        cur.execute("DELETE FROM public.topic_v2_state")
        cur.execute("DELETE FROM public.observation_notes WHERE version LIKE %s", (_NOTE_PREFIX + "%",))
        cur.execute("DELETE FROM public.yin WHERE version LIKE %s", (_NOTE_PREFIX + "%",))
        cur.execute("DELETE FROM public.yin_paragraphs WHERE yin_version LIKE %s", (_NOTE_PREFIX + "%",))
        has_yin_revisions = _table_exists(cur, "yin_topic_revisions")
        if has_yin_revisions:
            cur.execute(
                "DELETE FROM public.yin_topic_revisions WHERE topic_id LIKE %s OR topic_id = %s",
                (_TOPIC_PREFIX + "%", _LEGACY_TOPIC_ID),
            )
        has_invalidations = _table_exists(cur, "derived_memory_invalidations")
        if has_invalidations:
            cur.execute(
                "DELETE FROM public.derived_memory_invalidations "
                "WHERE correction_id LIKE %s OR correction_id LIKE %s "
                "   OR derived_id LIKE %s OR derived_id = %s",
                (
                    f"topic_claim:{_TOPIC_PREFIX}%",
                    f"topic_claim:{_LEGACY_TOPIC_ID}:%",
                    _TOPIC_PREFIX + "%",
                    _LEGACY_TOPIC_ID,
                ),
            )

        if tracked_topics:
            # Respect FK/reference order: evidence -> claims -> entries -> topics -> revisions/invalidations
            cur.execute(
                "DELETE FROM public.topic_claim_evidence WHERE topic_id = ANY(%s)",
                (tracked_topics,),
            )
            cur.execute(
                "DELETE FROM public.topic_claims WHERE topic_id = ANY(%s)",
                (tracked_topics,),
            )
            cur.execute(
                "DELETE FROM public.topic_entries WHERE topic_id = ANY(%s)",
                (tracked_topics,),
            )
            cur.execute(
                "DELETE FROM public.topics WHERE topic_id = ANY(%s)",
                (tracked_topics,),
            )
            if has_yin_revisions:
                cur.execute(
                    "DELETE FROM public.yin_topic_revisions WHERE topic_id = ANY(%s)",
                    (tracked_topics,),
                )
            if has_invalidations:
                claim_patterns = [f"topic_claim:{tid}:%" for tid in tracked_topics]
                cur.execute(
                    "DELETE FROM public.derived_memory_invalidations "
                    "WHERE derived_id = ANY(%s) OR correction_id LIKE ANY(%s)",
                    (tracked_topics, claim_patterns),
                )

        if tracked_corrections or tracked_memories:
            if has_invalidations:
                if tracked_corrections:
                    cur.execute(
                        "DELETE FROM public.derived_memory_invalidations "
                        "WHERE correction_id = ANY(%s)",
                        (tracked_corrections,),
                    )
                if tracked_memories:
                    cur.execute(
                        "DELETE FROM public.derived_memory_invalidations "
                        "WHERE source_memory_id = ANY(%s) OR replacement_memory_id = ANY(%s)",
                        (tracked_memories, tracked_memories),
                    )
            if _table_exists(cur, "memory_relations"):
                if tracked_corrections:
                    cur.execute(
                        "DELETE FROM public.memory_relations WHERE correction_id = ANY(%s)",
                        (tracked_corrections,),
                    )
                if tracked_memories:
                    cur.execute(
                        "DELETE FROM public.memory_relations "
                        "WHERE from_memory_id = ANY(%s) OR to_memory_id = ANY(%s)",
                        (tracked_memories, tracked_memories),
                    )
            if tracked_memories:
                if _table_exists(cur, "explicit_memory_embedding_chunks"):
                    cur.execute(
                        "DELETE FROM public.explicit_memory_embedding_chunks "
                        "WHERE memory_id = ANY(%s)",
                        (tracked_memories,),
                    )
                if _table_exists(cur, "explicit_memories"):
                    cur.execute(
                        "DELETE FROM public.explicit_memories WHERE memory_id = ANY(%s)",
                        (tracked_memories,),
                    )

        if (tracked_delivery_hosts or tracked_delivery_sources) and _table_exists(
            cur, "assistant_deliveries"
        ):
            if tracked_delivery_hosts:
                cur.execute(
                    "DELETE FROM public.assistant_deliveries WHERE host = ANY(%s)",
                    (tracked_delivery_hosts,),
                )
            if tracked_delivery_sources:
                cur.execute(
                    "DELETE FROM public.assistant_deliveries WHERE source_id = ANY(%s)",
                    (tracked_delivery_sources,),
                )

        if (tracked_checkpoint_ids or tracked_checkpoint_sessions) and _table_exists(
            cur, "session_checkpoints"
        ):
            if tracked_checkpoint_ids:
                cur.execute(
                    "DELETE FROM public.session_checkpoints WHERE checkpoint_id = ANY(%s)",
                    (tracked_checkpoint_ids,),
                )
            if tracked_checkpoint_sessions:
                cur.execute(
                    "DELETE FROM public.session_checkpoints WHERE session_id = ANY(%s)",
                    (tracked_checkpoint_sessions,),
                )

        if tracked_schemas:
            from psycopg2 import sql as pg_sql

            for schema_name in tracked_schemas:
                if schema_name in _PROTECTED_SCHEMAS or schema_name.startswith("pg_"):
                    continue
                cur.execute(
                    pg_sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(
                        pg_sql.Identifier(schema_name)
                    )
                )

        lease.connection.commit()


@pytest.fixture
def pg_cleanup_registry() -> _PgCleanupRegistry:
    return _PgCleanupRegistry()


@pytest.fixture(autouse=True)
def _clean_each_test(
    pg_pool: PgPool,
    pg_cleanup_registry: _PgCleanupRegistry,
    tmp_path: Path,
    monkeypatch,
):
    monkeypatch.setattr(v3_config, "_resolve_data_dir", lambda cfg=None: tmp_path)
    _cleanup_pg_rows(pg_pool, registry=pg_cleanup_registry)
    try:
        yield
    finally:
        _cleanup_pg_rows(pg_pool, registry=pg_cleanup_registry)


def _insert_qa(
    pool: PgPool,
    *,
    source_id: str,
    session_id: str | None,
    turn_id: int,
    question: str,
    answer: str,
    ts: datetime,
) -> int:
    emb = _vec_literal(_EMBED_FN(f"{question}\n{answer}"))
    with pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            """
            INSERT INTO public.qa_pairs
                (source_id, session_id, turn_id, question, answer, timestamp, source, embedding, embed_model)
            VALUES (%s, %s, %s, %s, %s, %s::timestamptz, 'tv2_pg_test', %s::vector, 'bge-m3')
            RETURNING id
            """,
            (source_id, session_id, turn_id, question, answer, ts.isoformat(), emb),
        )
        qa_id = int(cur.fetchone()[0])
        lease.connection.commit()
    return qa_id


def test_pg_vector_fallback_leaves_autocommit_connection_ready_for_reuse(pg_pool: PgPool):
    from psycopg2.errors import DivisionByZero
    from psycopg2.extensions import TRANSACTION_STATUS_IDLE

    from v3core.vector_recall import query_with_exact_fallback

    with pg_pool.lease() as lease:
        conn = lease.connection
        assert conn.autocommit is True
        with conn.cursor() as cur:
            cur.execute("SHOW enable_indexscan")
            original_indexscan = cur.fetchone()

            assert query_with_exact_fallback(cur, "SELECT 1", None, table="qa_pairs") == ([(1,)], False)
            assert conn.get_transaction_status() == TRANSACTION_STATUS_IDLE

            assert query_with_exact_fallback(cur, "SELECT 1 WHERE FALSE", None, table="qa_pairs") == ([], True)
            assert conn.get_transaction_status() == TRANSACTION_STATUS_IDLE
            cur.execute("SHOW enable_indexscan")
            assert cur.fetchone() == original_indexscan

            with pytest.raises(DivisionByZero):
                query_with_exact_fallback(cur, "SELECT 1 / 0", None, table="qa_pairs")
            assert conn.get_transaction_status() == TRANSACTION_STATUS_IDLE
            cur.execute("SELECT 1")
            assert cur.fetchone() == (1,)


def test_pg_pipeline_progress_counts_parent_and_chunk_vectors_once(pg_pool: PgPool, tmp_path: Path):
    from v3core.pipeline_progress import collect_pipeline_progress

    with pg_pool.lease() as lease:
        conn = lease.connection
        before = collect_pipeline_progress(tmp_path, conn)
        now = datetime.now(timezone.utc)
        parent, chunk_only, missing, trajectory = [
            _insert_qa(
                pg_pool, source_id=f"{_QA_PREFIX}progress_{turn}", session_id=session_id,
                turn_id=turn, question="Question", answer="Answer", ts=now,
            )
            for turn, session_id in enumerate(["s", "s", "s", "s.trajectory"], start=1)
        ]
        (tmp_path / "observer_state.json").write_text(
            json.dumps({"last_qa_id": parent, "updated_at": now.isoformat()}), encoding="utf-8",
        )
        with conn.cursor() as cur:
            cur.execute("UPDATE public.qa_pairs SET embedding = NULL WHERE id IN (%s, %s)", (chunk_only, missing))
            cur.execute(
                "INSERT INTO public.qa_embedding_chunks "
                "(qa_id, chunk_index, source_field, source_start, source_end, source_sha256, "
                "token_count, representation_version, embedding, content) "
                "SELECT id, chunk_index, 'answer', 0, 6, 'test', 1, 'test', %s::vector, 'Answer' "
                "FROM public.qa_pairs CROSS JOIN generate_series(0, 1) AS chunk_index "
                "WHERE id IN (%s, %s)",
                (_vec_literal(_EMBED_FN("Answer")), parent, chunk_only),
            )
            cur.execute(
                "INSERT INTO public.topic_v2_state "
                "(state_key, last_qa_id, reprocess_qa_ids, dead_letter_qa_ids) "
                "VALUES ('default', %s, %s::jsonb, %s::jsonb)",
                (parent, json.dumps([chunk_only]), json.dumps([missing])),
            )
        after = collect_pipeline_progress(tmp_path, conn)

    qa_before = before["searchable"]["qa_pairs"]
    qa_after = after["searchable"]["qa_pairs"]
    assert qa_after["rows_considered"] - qa_before["rows_considered"] == 3
    assert qa_after["rows_with_embedding"] - qa_before["rows_with_embedding"] == 2
    assert qa_after["rows_missing_embedding"] - qa_before["rows_missing_embedding"] == 1
    assert after["processed"]["observer"]["qa_rows_after_cursor"] == 3
    topic = after["processed"]["topic_v2"]
    assert topic["last_qa_id"] == parent
    assert topic["qa_head_id"] == missing
    assert topic["backlog"] == 2
    assert topic["reprocess_count"] == topic["dead_letter_count"] == 1
    assert trajectory > topic["qa_head_id"]


def test_pg_embedding_backfill_pages_pause_and_resume(pg_pool: PgPool, monkeypatch):
    from requests import Timeout
    from v3core import embed_failures
    from v3core.tools import embedding_backfill as backfill

    ids = [f"mem_0000_tv2_budget_{i}" for i in range(4)]
    texts = [f"budget source {i}" for i in range(4)]
    cfg = {"model": "test", "_fingerprint": "tv2-budget", "dim": 1024}
    now = [0.0]
    seen = []
    monkeypatch.setattr(backfill, "monotonic", lambda: now[0])

    def embed(text, _cfg, **kwargs):
        seen.append(text)
        now[0] += 1
        if seen == [texts[0]]:
            raise Timeout("test provider unavailable")
        if text == texts[2]:
            # A live writer can change the source while vector generation is in flight.
            with pg_pool.lease() as live, live.connection.cursor() as cur:
                cur.execute("SET lock_timeout = '1s'")
                cur.execute("UPDATE public.explicit_memories SET content = %s WHERE memory_id = %s",
                            ("revised source", ids[2]))
        return _EMBED_FN(text)

    monkeypatch.setattr(embed_failures, "call_embedding", embed)
    with pg_pool.lease() as lease:
        conn = lease.connection
        try:
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO public.explicit_memories (memory_id, category, title, content) "
                    "VALUES (%s, 'fact', 'Budget test', %s)",
                    list(zip(ids, texts)),
                )
            preview = backfill.backfill_table(
                conn, "explicit_memories", embed_cfg=cfg, apply=False, limit=3, batch_size=1,
            )
            assert preview.selected == 3 and preview.attempted == 0 and seen == []

            first = backfill.backfill_table(
                conn, "explicit_memories", embed_cfg=cfg, apply=True, limit=4,
                batch_size=3, max_seconds=2,
            )
            assert first.stopped_for_time_budget and first.selected == 3 and first.attempted == 2
            assert first.repaired == first.failed_retryable == 1
            assert seen == texts[:2]
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT error_class, resolved_at FROM public.embedding_failures "
                    "WHERE entity_table = 'explicit_memories' AND entity_id = %s",
                    (ids[0],),
                )
                assert cur.fetchone() == ("EMBEDDING_TIMEOUT", None)

            second = backfill.backfill_table(
                conn, "explicit_memories", embed_cfg=cfg, apply=True, limit=4, batch_size=1,
            )
            assert second.repaired == 2 and second.skipped_concurrent == 1
            assert seen == texts[:2] + [texts[0], texts[2], texts[3]]
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT content, embedding IS NULL FROM public.explicit_memories WHERE memory_id = %s",
                    (ids[2],),
                )
                assert cur.fetchone() == ("revised source", True)
                cur.execute(
                    "SELECT resolved_at IS NOT NULL FROM public.embedding_failures "
                    "WHERE entity_table = 'explicit_memories' AND entity_id = %s",
                    (ids[0],),
                )
                assert cur.fetchone() == (True,)

            last = backfill.backfill_table(conn, "explicit_memories", embed_cfg=cfg, apply=True, limit=4)
            assert last.repaired == 1 and seen[-1] == "revised source"
        finally:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM public.explicit_memories WHERE memory_id = ANY(%s)", (ids,))
                cur.execute(
                    "DELETE FROM public.embedding_failures "
                    "WHERE entity_table = 'explicit_memories' AND entity_id = ANY(%s)",
                    (ids,),
                )


def test_pg_backfill_rolls_back_parent_vector_when_a_qa_chunk_fails(pg_pool: PgPool, monkeypatch):
    from dataclasses import replace
    from psycopg2.errors import CheckViolation
    from v3core import embed_chunks, embedding
    from v3core.tools.embedding_backfill import backfill_table

    cfg = {"model": "test", "_fingerprint": "tv2-budget", "dim": 1024}
    qa_id = _insert_qa(
        pg_pool, source_id=f"{_QA_PREFIX}budget_atomic", session_id="budget-test",
        turn_id=1, question="Question", answer="Answer", ts=datetime.now(timezone.utc),
    )
    digest = hashlib.sha256(b"Answer").hexdigest()
    head = embed_chunks.EmbedChunk(0, "answer", 0, 3, digest, 1, "Ans", "Ans")
    tail = embed_chunks.EmbedChunk(1, "answer", -1, 6, digest, 1, "wer", "wer")
    chunks = [head, tail]
    monkeypatch.setattr(
        embed_chunks, "build_qa_embedding_representation",
        lambda *args, **kwargs: embed_chunks.LongQARepresentation(True, [], chunks),
    )
    monkeypatch.setattr(
        embedding, "embed_batch",
        lambda texts, _cfg, **kwargs: [_EMBED_FN(text) for text in texts],
    )

    with pg_pool.lease() as lease:
        conn = lease.connection
        with conn.cursor() as cur:
            cur.execute("UPDATE public.qa_pairs SET embedding = NULL WHERE id = %s", (qa_id,))
        with pytest.raises(CheckViolation):
            backfill_table(conn, "qa_pairs", embed_cfg=cfg, apply=True, limit=1)
        with conn.cursor() as cur:
            cur.execute("SELECT embedding IS NULL FROM public.qa_pairs WHERE id = %s", (qa_id,))
            assert cur.fetchone() == (True,)
            cur.execute("SELECT COUNT(*) FROM public.qa_embedding_chunks WHERE qa_id = %s", (qa_id,))
            assert cur.fetchone() == (0,)

        chunks[1] = replace(tail, source_start=3)
        stats = backfill_table(conn, "qa_pairs", embed_cfg=cfg, apply=True, limit=1)
        assert stats.repaired == 1 and stats.sidecar_written == 2


def test_pg_explicit_chunks_keep_parent_identity_and_scope(pg_pool: PgPool, monkeypatch, caplog):
    from requests import ConnectionError
    from tokenizers import Tokenizer, models, pre_tokenizers
    from v3core import embed_chunks, embedding, recall_pool, rerank
    from v3core.active_memory_store import ActiveMemoryReader, ActiveMemoryWriter
    from v3core.memory_scope import ReadContext
    from v3core.recall_pool import _add_active_memory_to_hits
    from v3core.tools.embedding_backfill import backfill_table

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    monkeypatch.setattr(embed_chunks, "_load_or_get_tokenizer", lambda name: tokenizer)
    cfg = {
        "model": "mock", "_fingerprint": "explicit-pg-test",
        "dim": 1024, "max_input_tokens": 4, "chunk_safety_margin": 0,
    }
    long_id, other_id, neighbor_id = (f"tv2_chunks_{suffix}" for suffix in ("long", "other", "neighbor"))
    distractor_id = "tv2_chunks_distractor"
    ids = [long_id, other_id, neighbor_id, distractor_id]
    exact = "JET SDK 只接受完整文件名 manual"
    long_text = "opening " * 16 + "chapter " * 4 + "passage " * 4 + exact
    other_text = "outside " * 4 + "other " * 4
    neighbor_text = "quiet " * 12 + "neighbor " * 4

    def embed(text, _cfg, **kwargs):
        if "chapter" in text or "passage" in text:
            return [0.8, 0.6] + [0.0] * 1022
        if "JET" in text:
            return [0.3, math.sqrt(0.91)] + [0.0] * 1022
        if "outside" in text:
            return [1.0, 0.0] + [0.0] * 1022
        if "neighbor" in text:
            return [0.6, 0.8] + [0.0] * 1022
        if "distractor" in text:
            return [0.5, math.sqrt(0.75)] + [0.0] * 1022
        return [0.0, 1.0] + [0.0] * 1022

    def create(writer, memory_id, text, project):
        return writer.create(
            "fact", "Test memory", text, memory_id=memory_id,
            provenance={"scope": "project", "project_id": project},
        )

    writer = ActiveMemoryWriter(pool=pg_pool, embed_cfg=cfg, embedder=embed)
    canonical_only = ActiveMemoryWriter(pool=pg_pool, embed_cfg=None)
    monkeypatch.setattr(embedding, "call_embedding", embed)
    try:
        assert create(writer, long_id, long_text, "alpha").status == "DURABLE_COMMITTED"
        assert create(writer, neighbor_id, neighbor_text, "alpha").status == "DURABLE_COMMITTED"
        assert create(writer, distractor_id, "distractor", "alpha").status == "DURABLE_COMMITTED"
        assert create(canonical_only, other_id, other_text, "beta").durable

        with pg_pool.lease() as lease:
            conn = lease.connection
            preview = backfill_table(conn, "explicit_memories", embed_cfg=cfg, apply=False, limit=1)
            assert preview.attempted == 0 and preview.plans[0]["id"] == other_id
            assert preview.plans[0]["chunk_tokens"] == [4, 4]

            def fail_on_second_chunk(text, config, **kwargs):
                if text.strip().startswith("other"):
                    raise ConnectionError("provider interrupted after one chunk")
                return embed(text, config, **kwargs)

            monkeypatch.setattr(embedding, "call_embedding", fail_on_second_chunk)
            failed = backfill_table(conn, "explicit_memories", embed_cfg=cfg, apply=True, limit=1)
            assert failed.failed_retryable == 1 and failed.sidecar_written == failed.repaired == 0
            with conn.cursor() as cur:
                cur.execute("SELECT embedding IS NULL FROM public.explicit_memories WHERE memory_id = %s", (other_id,))
                assert cur.fetchone() == (True,)

            monkeypatch.setattr(embedding, "call_embedding", embed)
            stats = backfill_table(conn, "explicit_memories", embed_cfg=cfg, apply=True, limit=1)
            assert stats.repaired == 1 and stats.sidecar_written == 2
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*), MAX(token_count) FROM public.explicit_memory_embedding_chunks "
                    "WHERE memory_id = %s",
                    (long_id,),
                )
                assert cur.fetchone() == (7, 4)

        reader = ActiveMemoryReader(pool=pg_pool)
        query = [1.0, 0.0] + [0.0] * 1022
        context = ReadContext(project_id="alpha", include_scopes=("project",))
        assert reader.search_vector(query, limit=1)[0]["memory_id"] == other_id
        result = reader.search_vector(query, limit=2, read_context=context)
        assert [row["memory_id"] for row in result] == [long_id, neighbor_id]
        assert result[0]["content"] == long_text
        assert "chapter" in result[0]["matched_content"]
        assert result[0]["provenance"]["project_id"] == "alpha"
        hits, ids_seen = {}, set()
        _add_active_memory_to_hits(reader.search_keyword("opening", read_context=context),
                                   hits=hits, target_ids=ids_seen, with_cosine=False)
        _add_active_memory_to_hits(result, hits=hits, target_ids=ids_seen, with_cosine=True)
        assert "opening" not in hits[long_id].content and "chapter" in hits[long_id].content
        assert hits[long_id].matched_span == result[0]["matched_span"]

        # The last chunk has lower cosine than both the best sibling and a
        # competing parent. Only the returned evidence should change.
        with caplog.at_level("DEBUG", logger="v3core.active_memory_store"):
            literal = reader.search_vector(query, limit=2, read_context=context, query_text="JET SDK 只接受完整文件名")
        assert [(r["memory_id"], r["cosine"]) for r in literal] == [
            (r["memory_id"], r["cosine"]) for r in result
        ]
        assert literal[0]["matched_content"] == literal[0]["content_preview"] == exact
        assert literal[0]["matched_cosine"] == pytest.approx(0.3)
        assert literal[0]["cosine"] == pytest.approx(0.8)
        assert literal[0]["matched_span"] == {"start": long_text.index(exact), "end": len(long_text)}
        assert "vector_chunk=4 matched_chunk=6" in caplog.text and exact not in caplog.text

        # Exercise keyword/vector merging and the actual rerank input under
        # the same project filter. No embedding or network service is used.
        sent = []

        def mock_rerank(q, documents, cfg):
            sent.append(documents)
            return [0.95 if doc == exact else 0.2 for doc in documents]

        monkeypatch.setattr(recall_pool, "_active_memory_reader_for", lambda *args: reader)
        monkeypatch.setattr(rerank, "rerank", mock_rerank)
        selected, _ = recall_pool.recall_pool(
            "JET SDK 只接受完整文件名", q_emb=query, include_card_vector=True,
            read_context=context, limit=1, rerank_top_n=2,
            rerank_cfg={"endpoint": "https://rerank.invalid", "allowed_scopes": ["project"]},
        )
        assert len(sent) == 1 and len(sent[0]) == 2 and sent[0].count(exact) == 1
        assert all("outside" not in doc and "chapter" not in doc for doc in sent[0])
        assert [hit.source_id for hit in selected] == [long_id]
        assert selected[0].content == exact and selected[0].matched_span == literal[0]["matched_span"]

        assert writer.archive(long_id, actor_project_id="alpha").archived
        assert [row["memory_id"] for row in reader.search_vector(query, read_context=context, query_text=exact)] == [
            neighbor_id, distractor_id,
        ]
    finally:
        with pg_pool.lease() as lease, lease.connection.cursor() as cur:
            cur.execute("DELETE FROM public.explicit_memory_embedding_chunks WHERE memory_id = ANY(%s)", (ids,))
            cur.execute("DELETE FROM public.explicit_memories WHERE memory_id = ANY(%s)", (ids,))
            cur.execute(
                "DELETE FROM public.embedding_failures WHERE entity_table = 'explicit_memories' AND entity_id = %s",
                (other_id,),
            )


def test_pg_default_config_and_dry_run_makes_zero_writes(pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path):
    assert PrefetchConfig().topic_v2_mode is True
    assert from_legacy_dict({}).prefetch.topic_v2_mode is True

    t0 = datetime(2026, 11, 1, 10, 0, tzinfo=timezone.utc)
    _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}dry_1",
        session_id="sess_dry",
        turn_id=1,
        question="定时任务调度采用什么方案？",
        answer="当前采用 Cron-Worker-V1。",
        ts=t0,
    )

    state_dir = tmp_path / "state_dry"
    res = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=True,
        backfill_history=True,
    )
    assert res["dry_run"] is True
    assert res["processed_qas"] == 1
    assert res["upserted_topics"] == 0
    assert not (state_dir / "topic_v2_state.json").exists()

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT COUNT(*) FROM public.topics WHERE topic_id LIKE %s", (_TOPIC_PREFIX + "%",))
        assert int(cur.fetchone()[0]) == 0


def test_pg_incremental_consolidation_idempotency_and_source_preservation(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    t0 = datetime(2026, 11, 2, 10, 0, tzinfo=timezone.utc)
    qa1 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}idem_1",
        session_id="sess_idem",
        turn_id=1,
        question="数据库连接池选型是什么？",
        answer="使用 PgBouncer-Pool-V1 作为连接池。",
        ts=t0,
    )
    state_dir = tmp_path / "state_idem"

    res1 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        backfill_history=True,
    )
    assert res1["processed_qas"] == 1
    assert res1["created_topics"] == 1
    assert res1["upserted_topics"] == 1
    assert res1["new_last_qa_id"] == qa1

    # Immediate re-run must be a zero-op idempotent pass.
    res2 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
    )
    assert res2["processed_qas"] == 0
    assert res2["upserted_topics"] == 0

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT question, answer FROM public.qa_pairs WHERE id = %s", (qa1,))
        row_qa = cur.fetchone()
        assert row_qa == ("数据库连接池选型是什么？", "使用 PgBouncer-Pool-V1 作为连接池。")

        cur.execute(
            "SELECT topic_id, body, embedding::text FROM public.topics WHERE topic_id LIKE %s",
            (_TOPIC_PREFIX + "%",),
        )
        topic_rows = cur.fetchall()
        assert len(topic_rows) == 1
        meta = parse_topic_v2_header(topic_rows[0][1])
        assert meta is not None and meta["last_qa"] == qa1
        assert topic_rows[0][2] and topic_rows[0][2].startswith("[")


def test_pg_a_to_b_evolution_and_default_prefetch_freshness_guard(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    t0 = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=1)
    t2 = t0 + timedelta(days=10)

    qa1 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}ab_1",
        session_id="sess_ab_1",
        turn_id=1,
        question="定时任务模块现在用什么？",
        answer="先使用 Cron-Worker-V1 跑定时任务；因为简单所以暂用它。",
        ts=t0,
    )

    state_dir = tmp_path / "state_ab"
    first = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        backfill_history=True,
    )
    assert first["created_topics"] == 1

    # Seed an older observation note + a stale unheadered legacy topic card referencing A.
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            """
            INSERT INTO public.observation_notes (version, content, source_qa_range, embedding, embed_model, created_at)
            VALUES (%s, %s, int8range(%s, %s), %s::vector, 'bge-m3', %s::timestamptz)
            """,
            (
                f"{_NOTE_PREFIX}1",
                "历史观察：定时任务目前采用 Cron-Worker-V1 方案。",
                qa1,
                qa1 + 1,
                _vec_literal(_EMBED_FN("定时任务 Cron-Worker-V1")),
                t1.isoformat(),
            ),
        )
        cur.execute(
            """
            INSERT INTO public.topics (topic_id, title, summary, body, keywords, status, embedding)
            VALUES (%s, %s, %s, %s, %s, 'active', %s::vector)
            """,
            (
                _LEGACY_TOPIC_ID,
                "定时任务旧卡片",
                "旧方案是 Cron-Worker-V1",
                "定时任务目前使用 Cron-Worker-V1 执行轮询。",
                ["定时任务", "Cron-Worker-V1"],
                _vec_literal(_EMBED_FN("定时任务 Cron-Worker-V1")),
            ),
        )
        lease.connection.commit()

    # Session 2 evolves A -> B
    qa2 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}ab_2",
        session_id="sess_ab_2",
        turn_id=1,
        question="正式废弃 Cron-Worker-V1（以前轮询延迟太高），改为 Event-Scheduler-V2。",
        answer="已记录定时任务架构变更为 Event-Scheduler-V2，并保留放弃 Cron-Worker-V1 的原因。",
        ts=t2,
    )

    second = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
    )
    assert second["processed_qas"] == 1
    assert second["superseded_claims"] >= 1
    assert second["new_last_qa_id"] == qa2

    # Check raw qa_pairs untouched & dossiers updated
    dossiers_payload = json.loads((state_dir / "topic_v2_dossiers.json").read_text(encoding="utf-8"))
    dossiers_list = dossiers_payload.get("topics") if isinstance(dossiers_payload, dict) else dossiers_payload
    assert len(dossiers_list) == 1
    dossier = dossiers_list[0]
    assert len(dossier["superseded_claims"]) >= 1
    assert any("Event-Scheduler-V2" in c["text"] for c in dossier["current_claims"])

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT COUNT(*) FROM public.qa_pairs WHERE id IN (%s, %s)", (qa1, qa2))
        assert int(cur.fetchone()[0]) == 2

    # Real PG recall via default config (no explicit topic_v2_mode flag!)
    cfg = _default_pg_dict_config(tmp_path)
    cur_query = "现在定时任务是用什么方案？"
    hits_cur = prefetch(
        cur_query,
        limit=6,
        config=cfg,
        pg=pg_store,
        q_emb=_EMBED_FN(cur_query),
        max_chars=4000,
    )
    ranked_ids = [h["source_id"] for h in hits_cur]
    fresh_topic_sid = f"topic_{dossier['topic_id']}"
    legacy_topic_sid = f"topic_{_LEGACY_TOPIC_ID}"
    superseded_qa_sid = f"qa_{qa1}"
    current_qa_sid = f"qa_{qa2}"
    assert current_qa_sid in ranked_ids and fresh_topic_sid in ranked_ids
    for active_sid in (current_qa_sid, fresh_topic_sid):
        for stale_sid in (superseded_qa_sid, legacy_topic_sid, f"note:{_NOTE_PREFIX}1"):
            if stale_sid in ranked_ids:
                assert ranked_ids.index(active_sid) < ranked_ids.index(stale_sid), (
                    f"{active_sid} must outrank {stale_sid}: {ranked_ids}"
                )

    ctx_cur = prefetch_to_context_block(
        cur_query,
        limit=6,
        config=cfg,
        pg=pg_store,
        q_emb=_EMBED_FN(cur_query),
        max_chars=4000,
    )
    assert "<!-- topic_v2:" not in ctx_cur
    assert "Event-Scheduler-V2" in ctx_cur
    assert ctx_cur.index(current_qa_sid) < ctx_cur.index(fresh_topic_sid)
    if legacy_topic_sid in ctx_cur:
        assert ctx_cur.index(fresh_topic_sid) < ctx_cur.index(legacy_topic_sid)

    # Historical query must preserve superseded raw QA evidence.
    hist_query = "以前为什么放弃 Cron-Worker-V1？"
    ctx_hist = prefetch_to_context_block(
        hist_query,
        limit=6,
        config=cfg,
        pg=pg_store,
        q_emb=_EMBED_FN(hist_query),
        max_chars=4000,
    )
    assert "<!-- topic_v2:" not in ctx_hist
    assert "Cron-Worker-V1" in ctx_hist


def test_pg_v3core_live_flush_and_topic_maintain_tool(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path, monkeypatch
):
    t0 = datetime(2026, 11, 5, 10, 0, tzinfo=timezone.utc)
    qa1 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}flush_1",
        session_id="sess_flush",
        turn_id=1,
        question="正式废弃 Fluentd-Legacy，改为 Vector-Agent-V2。",
        answer="已记录日志采集方案变更为 Vector-Agent-V2。",
        ts=t0,
    )

    core = v3core.V3Core.__new__(v3core.V3Core)
    core._config = from_legacy_dict({"basePath": str(tmp_path), "prefetch": {"topic_v2_backfill_history": True}})
    core._pg = pg_store
    invalidations = []
    monkeypatch.setattr(core, "_notify_topic_recall_invalidation", lambda: invalidations.append(1))
    monkeypatch.setattr(v3core, "safe_embed_cfg", lambda cfg: {"endpoint": "http://fake", "_fingerprint": "fp"})
    monkeypatch.setattr(v3core, "call_embedding", lambda text, cfg, **kw: _EMBED_FN(text))

    core._on_live_flush([("sess_flush", "m1", "msg", "user")])
    assert core.wait_topic_v2_idle(timeout=5.0)
    core._stop_topic_v2_worker(timeout=1.0)
    assert len(invalidations) == 1

    # Add a second QA and trigger via v3_topic_maintain tool handler
    qa2 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}flush_2",
        session_id="sess_flush_2",
        turn_id=1,
        question="鉴权方案改为 OAuth2-PKCE-V2，废弃旧的 Static-Token。",
        answer="已记录鉴权方案为 OAuth2-PKCE-V2。",
        ts=t0 + timedelta(hours=2),
    )
    tool_dry = json.loads(
        handle_v3_topic_maintain(
            {"dry_run": True},
            pool=pg_store,
            core=core,
            effective_config={"basePath": str(tmp_path)},
            embed_fn=_EMBED_FN,
            llm_fn=None,
        )
    )
    assert tool_dry["engine"] == "topic_v2"
    assert tool_dry["dry_run"] is True
    assert tool_dry["processed_qas"] == 1

    tool_apply = json.loads(
        handle_v3_topic_maintain(
            {"dry_run": False},
            pool=pg_store,
            core=core,
            effective_config={"basePath": str(tmp_path)},
            embed_fn=_EMBED_FN,
            llm_fn=None,
        )
    )
    assert tool_apply["engine"] == "topic_v2"
    assert tool_apply["processed_qas"] == 1
    assert tool_apply["new_last_qa_id"] == qa2
    assert len(invalidations) == 2


def test_pg_60qa_multi_topic_stress_no_fragmentation(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    themes = [
        ("定时任务", "Cron-Worker-V1", "Event-Scheduler-V2"),
        ("日志采集", "Fluentd-Legacy", "Vector-Agent-V2"),
        ("数据库连接池", "Raw-Conn-V1", "PgBouncer-Pool-V2"),
        ("鉴权认证", "Static-Key-V1", "OAuth2-PKCE-V2"),
        ("容器部署", "Manual-SSH-V1", "Helm-GitOps-V2"),
    ]
    base_ts = datetime(2026, 9, 1, 8, 0, tzinfo=timezone.utc)
    max_qa = 0
    idx = 0
    for round_no in range(12):
        for theme_idx, (label, old_tech, new_tech) in enumerate(themes):
            idx += 1
            if round_no < 4:
                ans = f"当前 {label} 使用 {old_tech} 运行第 {round_no + 1} 阶段。"
            elif round_no == 4:
                ans = f"正式废弃 {old_tech}，{label} 改用 {new_tech}。"
            else:
                ans = f"{label} 继续稳定运行 {new_tech}，补充第 {round_no + 1} 次变更确认。"
            max_qa = _insert_qa(
                pg_pool,
                source_id=f"{_QA_PREFIX}stress_{idx}",
                session_id=f"sess_stress_{round_no}_{theme_idx}",
                turn_id=1,
                question=f"{label} 模块第 {round_no + 1} 轮采用什么方案？",
                answer=ans,
                ts=base_ts + timedelta(days=round_no, minutes=theme_idx),
            )

    assert idx == 60
    state_dir = tmp_path / "state_stress"
    for _ in range(3):
        consolidate_pg_incremental(
            pg_store,
            embed_fn=_EMBED_FN,
            llm_fn=None,
            state_dir=state_dir,
            dry_run=False,
            batch_limit=20,
            backfill_history=True,
        )

    state = json.loads((state_dir / "topic_v2_state.json").read_text(encoding="utf-8"))
    assert int(state["last_qa_id"]) == max_qa

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT COUNT(*) FROM public.qa_pairs WHERE source_id LIKE %s", (f"{_QA_PREFIX}stress_%",))
        assert int(cur.fetchone()[0]) == 60

        cur.execute(
            "SELECT topic_id, body FROM public.topics WHERE topic_id LIKE %s AND status='active'",
            (_TOPIC_PREFIX + "%",),
        )
        topic_rows = cur.fetchall()
        # 5 distinct themes across 60 turns must remain compact (no fragmentation explosion).
        assert 1 <= len(topic_rows) <= 10
        assert all(parse_topic_v2_header(row[1]) is not None for row in topic_rows)
        clean_joined = "\n".join(strip_topic_v2_header(row[1]) for row in topic_rows)
        for _, _, new_tech in themes:
            assert new_tech in clean_joined

    # Spot-check default recall on each theme returns latest technology without internal headers
    cfg = _default_pg_dict_config(tmp_path)
    for label, _, new_tech in themes:
        q = f"现在 {label} 用什么方案？"
        ctx = prefetch_to_context_block(
            q,
            limit=5,
            config=cfg,
            pg=pg_store,
            q_emb=_EMBED_FN(q),
            max_chars=4000,
        )
        assert "<!-- topic_v2:" not in ctx
        assert new_tech in ctx


def test_pg_p2_null_session_id_and_embed_model_updated_at(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    t0 = datetime(2026, 11, 25, 10, 0, tzinfo=timezone.utc)
    qa_null = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}null_sess_1",
        session_id=None,
        turn_id=1,
        question="数据库连接池采用什么？",
        answer="PostgreSQL 确定采用 PgBouncer 连接池方案。",
        ts=t0,
    )
    state_dir = tmp_path / "null_sess_state"
    res1 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        embed_model="fp-alpha-v1",
        backfill_history=True,
    )
    assert res1["processed_qas"] == 1
    assert res1["new_last_qa_id"] == qa_null
    assert res1["upserted_topics"] == 1

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT embed_model, updated_at FROM public.topics WHERE topic_id LIKE %s",
            (_TOPIC_PREFIX + "%",),
        )
        row1 = cur.fetchone()
    assert row1 is not None and row1[0] == "fp-alpha-v1" and row1[1] is not None

    res2 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        embed_model="fp-beta-v2",
    )
    assert res2["upserted_topics"] == 1
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT embed_model, updated_at FROM public.topics WHERE topic_id LIKE %s",
            (_TOPIC_PREFIX + "%",),
        )
        row2 = cur.fetchone()
    assert row2 is not None and row2[0] == "fp-beta-v2" and row2[1] >= row1[1]


def test_pg_p1_cross_topic_unrelated_yin_and_failed_qa_recovery(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    t_db = datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc)
    t_log = datetime(2026, 11, 26, 8, 0, tzinfo=timezone.utc)
    qa_db = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}cross_db",
        session_id="sess_cross_1",
        turn_id=1,
        question="数据库连接池采用什么方案？",
        answer="PostgreSQL 连接池统一采用 PgBouncer-Pool-V2。",
        ts=t_db,
    )
    qa_log = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}cross_log",
        session_id="sess_cross_2",
        turn_id=1,
        question="日志采集管线目前决定采用什么？",
        answer="正式废弃 Fluentd-Legacy，改为 Vector-Agent-V2。",
        ts=t_log,
    )

    state_dir = tmp_path / "cross_state"
    attempts = {"log": 0}

    def flaky_llm(messages):
        payload = json.loads(messages[-1]["content"])
        qid = payload["qa_id"]
        if qid == qa_db:
            return json.dumps(
                {
                    "action": "create",
                    "topic_title": "数据库连接池",
                    "update_type": "add",
                    "claim_text": "PostgreSQL 连接池采用 PgBouncer-Pool-V2",
                    "keywords": ["PgBouncer-Pool-V2", "postgres"],
                }
            )
        attempts["log"] += 1
        if attempts["log"] == 1:
            return "NOT VALID JSON"
        return json.dumps(
            {
                "action": "create",
                "topic_title": "日志采集管线",
                "update_type": "add",
                "claim_text": "日志采集采用 Vector-Agent-V2",
                "keywords": ["Vector-Agent-V2", "logging"],
            }
        )

    out1 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=flaky_llm,
        state_dir=state_dir,
        dry_run=False,
        backfill_history=True,
    )
    assert out1["new_last_qa_id"] == qa_db
    assert out1["failed_qa_ids"] == [qa_log]

    out2 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=flaky_llm,
        state_dir=state_dir,
        dry_run=False,
    )
    assert out2["new_last_qa_id"] == qa_log
    assert out2["failed_qa_ids"] == []

    # Seed unrelated long-term yin & a stale DB observation note
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "INSERT INTO public.yin (version, title, content, is_current) VALUES (%s, %s, %s, TRUE)",
            (f"{_NOTE_PREFIX}yin_style", "沟通风格", "回答保持简明扼要，避免空话与冗余表格。"),
        )
        cur.execute(
            """
            INSERT INTO public.observation_notes (version, content, embedding, embed_model, created_at)
            VALUES (%s, %s, %s::vector, 'bge-m3', %s::timestamptz)
            """,
            (
                f"{_NOTE_PREFIX}stale_db",
                "早期观察：PostgreSQL 暂未使用 PgBouncer-Pool-V2。",
                _vec_literal(_EMBED_FN("PostgreSQL PgBouncer-Pool-V2 数据库连接池")),
                (t_db - timedelta(days=5)).isoformat(),
            ),
        )
        lease.connection.commit()

    cfg = _default_pg_dict_config(tmp_path)
    q_db = "PostgreSQL PgBouncer 连接池方案是什么？"
    hits = prefetch(
        q_db,
        limit=8,
        config=cfg,
        pg=pg_store,
        q_emb=_EMBED_FN(q_db),
        max_chars=4000,
    )
    hit_map = {h["source_id"]: h for h in hits}
    db_topics = [
        sid
        for sid in hit_map
        if sid.startswith("topic_")
        and "PgBouncer" in (hit_map[sid].get("content") or hit_map[sid].get("content_preview") or "")
    ]
    assert db_topics, f"expected DB Topic V2 hit in {list(hit_map)}"
    # Topic A (last_qa == qa_db < qa_log) must NOT be demoted below stale DB note even if qa_log exists!
    stale_note_sid = f"note:{_NOTE_PREFIX}stale_db"
    if stale_note_sid in hit_map:
        assert list(hit_map).index(db_topics[0]) < list(hit_map).index(stale_note_sid)


def test_pg_r2_legacy_migration_reembeds_and_missing_action_retries(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    legacy_old_vec = _vec_literal([1.0] + [0.0] * 1023)
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            """
            INSERT INTO public.topics (topic_id, title, summary, body, keywords, status, embedding, embed_model)
            VALUES (%s, '缓存历史主题', '使用 Memcached-Legacy', '采用 Memcached-Legacy 作为缓存', ARRAY['Memcached-Legacy'], 'active', %s::vector, NULL)
            """,
            (_LEGACY_TOPIC_ID, legacy_old_vec),
        )
        lease.connection.commit()

    t0 = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
    qa1 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r2_missing_action",
        session_id="sess_r2_1",
        turn_id=1,
        question="正式废弃 Memcached-Legacy，改用 Dragonfly-Cluster-V2。",
        answer="已记录缓存方案变更为 Dragonfly-Cluster-V2。",
        ts=t0,
    )

    state_dir = tmp_path / "r2_state"
    attempts = {"n": 0}

    def missing_action_then_valid(messages):
        attempts["n"] += 1
        payload = json.loads(messages[-1]["content"])
        if attempts["n"] == 1:
            # Valid JSON without explicit action -> MUST fail cleanly and trigger retry on next run.
            return json.dumps({"topic_title": "缓存方案", "claim_text": "Dragonfly-Cluster-V2"})
        cand = payload["candidate_topics"][0]
        target_ids = [c["claim_id"] for c in (cand.get("active_claims") or [])[:1]]
        return json.dumps(
            {
                "action": "attach",
                "target_topic_id": cand["topic_id"],
                "topic_title": "缓存历史主题",
                "update_type": "evolve",
                "claim_text": "改用 Dragonfly-Cluster-V2",
                "replaces_claim_ids": target_ids,
                "replaces_text": "Memcached-Legacy",
                "keywords": ["Dragonfly-Cluster-V2"],
            }
        )

    out1 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=missing_action_then_valid,
        state_dir=state_dir,
        dry_run=False,
        embed_model="r2-fp-v2",
        backfill_history=True,
    )
    assert out1["failed_qa_ids"] == [qa1]
    assert out1["new_last_qa_id"] == 0
    # Legacy migrated topic must ALREADY have its vector recomputed before stamping r2-fp-v2!
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT embed_model, embedding::text FROM public.topics WHERE topic_id = %s",
            (_LEGACY_TOPIC_ID,),
        )
        mig_row = cur.fetchone()
    assert mig_row is not None and mig_row[0] == "r2-fp-v2"
    assert mig_row[1] != legacy_old_vec

    # Retry succeeds and consumes qa1 cleanly
    out2 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=missing_action_then_valid,
        state_dir=state_dir,
        dry_run=False,
        embed_model="r2-fp-v2",
    )
    assert out2["failed_qa_ids"] == []
    assert out2["new_last_qa_id"] == qa1
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT body, embed_model FROM public.topics WHERE topic_id = %s", (_LEGACY_TOPIC_ID,))
        final_row = cur.fetchone()
    assert final_row is not None and final_row[1] == "r2-fp-v2"
    assert "Dragonfly-Cluster-V2" in strip_topic_v2_header(final_row[0])


def _cursor_qa(pool: PgPool, turn: int, ts: datetime, answer: str) -> int:
    return _insert_qa(
        pool, source_id=f"{_QA_PREFIX}cursor_{turn}", session_id="sess_cursor",
        turn_id=turn, question=f"Question {turn}?", answer=answer, ts=ts,
    )


def _cursor_maintainer(pool: PgPool, state_dir: Path, *, retry_once=None, poison=None):
    calls = []

    def model(messages):
        qa = json.loads(messages[-1]["content"])
        qid = int(qa["qa_id"])
        calls.append(qid)
        if qid == retry_once and calls.count(qid) == 1:
            raise TimeoutError("temporarily unavailable")
        if qid == poison:
            return "invalid-json"
        return json.dumps({
            "action": "create", "update_type": "add",
            "topic_title": qa["question"], "claim_text": qa["answer"],
        })

    def maintain():
        return json.loads(handle_v3_topic_maintain(
            {"dry_run": False, "backfill_history": True},
            pool=pool, effective_config={"basePath": str(state_dir)}, runtime_context=True,
            embed_fn=_EMBED_FN, llm_fn=model,
        ))

    return maintain, calls


def _assert_saved_cursor(pool, state_dir, expected, dead_letters=()):
    with pool.lease() as lease, lease.connection.cursor() as cur:
        cur.execute("SELECT last_qa_id, dead_letter_qa_ids FROM public.topic_v2_state "
                    "WHERE state_key = 'default'")
        assert cur.fetchone() == (expected, list(dead_letters))
    mirror = json.loads((state_dir / "topic_v2_state.json").read_text(encoding="utf-8"))
    assert (mirror["last_qa_id"], mirror["dead_letter_qa_ids"]) == (expected, list(dead_letters))


def _cursor_claims(pool, ids):
    with pool.lease() as lease, lease.connection.cursor() as cur:
        cur.execute(
            "SELECT e.qa_id, c.claim_text FROM public.topic_claim_evidence e "
            "JOIN public.topic_claims c USING (claim_id, topic_id) "
            "WHERE e.qa_id = ANY(%s) AND e.relation = 'supports' AND c.status = 'active' "
            "ORDER BY e.qa_id", (ids,),
        )
        return cur.fetchall()


def test_pg_maintain_cursor_retries_in_id_order_across_runs(pg_pool: PgPool, tmp_path: Path):
    t = datetime.now(timezone.utc) - timedelta(days=10)
    first = _cursor_qa(pg_pool, 1, t, "First fact")
    retry = _cursor_qa(pg_pool, 2, t + timedelta(days=1), "Retried fact")
    backdated = _cursor_qa(pg_pool, 3, t - timedelta(days=1), "Backdated fact")
    ids = [first, retry, backdated]
    maintain, calls = _cursor_maintainer(pg_pool, tmp_path, retry_once=retry)

    failed = maintain()
    assert failed["failed_qa_ids"] == [retry]
    assert failed["new_last_qa_id"] == first
    assert calls == [first, retry]
    _assert_saved_cursor(pg_pool, tmp_path, first)
    assert _cursor_claims(pg_pool, ids) == [(first, "First fact")]

    recovered = maintain()
    assert recovered["previous_last_qa_id"] == first
    assert recovered["failed_qa_ids"] == []
    assert recovered["new_last_qa_id"] == backdated
    _assert_saved_cursor(pg_pool, tmp_path, backdated)
    assert _cursor_claims(pg_pool, ids) == [
        (first, "First fact"), (retry, "Retried fact"), (backdated, "Backdated fact"),
    ]
    idle = maintain()
    assert idle["processed_qas"] == idle["upserted_claims"] == 0
    assert calls == [first, retry, retry, backdated]


def test_pg_maintain_cursor_dead_letter_does_not_skip_pending_qa(pg_pool: PgPool, tmp_path: Path):
    t = datetime.now(timezone.utc) - timedelta(days=10)
    poison = _cursor_qa(pg_pool, 1, t, "Unparseable")
    good = _cursor_qa(pg_pool, 2, t + timedelta(hours=1), "Must survive quarantine")
    empty = _cursor_qa(pg_pool, 3, t - timedelta(days=1), "")
    ids = [poison, good, empty]
    maintain, calls = _cursor_maintainer(pg_pool, tmp_path, poison=poison)

    for _ in range(2):
        attempt = maintain()
        assert attempt["failed_qa_ids"] == [poison]
        assert attempt["new_last_qa_id"] == 0
    quarantine = maintain()
    assert quarantine["newly_dead_lettered_qa_ids"] == [poison]
    assert quarantine["new_last_qa_id"] == poison  # not the pre-scanned aged empty
    _assert_saved_cursor(pg_pool, tmp_path, poison, [poison])
    assert calls == [poison] * 3
    assert _cursor_claims(pg_pool, ids) == []

    drained = maintain()
    assert drained["failed_qa_ids"] == []
    assert drained["new_last_qa_id"] == empty
    _assert_saved_cursor(pg_pool, tmp_path, empty, [poison])
    assert _cursor_claims(pg_pool, ids) == [(good, "Must survive quarantine")]
    assert maintain()["processed_qas"] == 0
    assert calls == [poison] * 3 + [good]


def _receipt_qa(pool, turn, answer):
    return _insert_qa(
        pool, source_id=f"{_QA_PREFIX}receipt_{turn}", session_id="sess_travel", turn_id=turn,
        question="What is the travel receipt policy?", answer=answer,
        ts=datetime(2026, 11, 1, turn, tzinfo=timezone.utc),
    )


def _maintain_receipts(pool, state_dir):
    def model(messages):
        prompt = json.loads(messages[-1]["content"])
        candidates = prompt["candidate_topics"]
        return json.dumps({
            "action": "attach" if candidates else "create",
            "target_topic_id": candidates[0]["topic_id"] if candidates else "",
            "topic_title": "Travel receipts", "update_type": "add", "claim_text": prompt["answer"],
        })

    return json.loads(handle_v3_topic_maintain(
        {"dry_run": False, "backfill_history": True},
        pool=pool, effective_config={"basePath": str(state_dir)},
        embed_fn=_EMBED_FN, llm_fn=model, runtime_context=True,
    ))


def _receipt_claims(pool, topic_id):
    from v3core.claim_recall import fetch_claims_for_topics

    rows = fetch_claims_for_topics(pool, [topic_id], include_superseded=True)[topic_id]
    by_text = {r["claim_text"]: r for r in rows}
    assert len(by_text) == len(rows), "A fact was materialized more than once"
    return by_text


def _assert_receipt_card(pool, topic_id, active, last_qa, *, superseded_qas=None):
    with pool.lease() as lease, lease.connection.cursor() as cur:
        cur.execute("SELECT body FROM public.topics WHERE topic_id = %s", (topic_id,))
        body, = cur.fetchone()
    current = strip_topic_v2_header(body).splitlines()
    assert {s.split(" [证据:", 1)[0] for s in current} == {f"- 当前结论：{text}" for text in active}
    header = parse_topic_v2_header(body)
    assert header["last_qa"] == last_qa
    assert header["active_qas"] == sorted({qid for ids in active.values() for qid in ids})
    # In both histories the replacement inherits the old supporting evidence.
    assert header["superseded_qas"] == ([] if superseded_qas is None else list(superseded_qas))


def _assert_receipt_history(pool, topic_id, old, new, reason, active):
    claims = _receipt_claims(pool, topic_id)
    assert {text: c["evidence_qa_ids"] for text, c in claims.items() if c["status"] == "active"} == active
    assert {text for text, c in claims.items() if c["status"] == "superseded"} == {old}
    assert claims[old]["replaced_by_claim_id"] == claims[new]["claim_id"]
    assert claims[old]["supersede_reason"] == reason
    return claims[old]["claim_id"], claims[new]["claim_id"]


def test_pg_maintain_preserves_compacted_claims_after_append_and_restart(pg_pool, tmp_path):
    from v3core.topic_v2 import compact_bloated_topics, load_dossiers

    old = "File travel receipts with Finance"
    winner = "File travel receipts with Finance weekly"
    extra = "Keep a PDF copy for each trip"
    first = _receipt_qa(pg_pool, 1, old)
    second = _receipt_qa(pg_pool, 2, winner)
    assert _maintain_receipts(pg_pool, tmp_path)["processed_qas"] == 2
    dossier_path = tmp_path / "topic_v2_dossiers.json"
    topic, = load_dossiers(dossier_path)
    tid = topic.topic_id
    ids_by_text = {c.text: c.claim_id for c in topic.current_claims}
    original_ids = (ids_by_text[old], ids_by_text[winner])

    def assert_history(active):
        assert _assert_receipt_history(
            pg_pool, tid, old, winner, "compacted_duplicate", active,
        ) == original_ids

    compacted = compact_bloated_topics(pg_pool, topic_id=tid, bloat_threshold=2, dry_run=False)
    assert compacted["claims_superseded"] == 1
    active = {winner: [first, second]}
    assert_history(active)
    _assert_receipt_card(pg_pool, tid, active, second)

    third = _receipt_qa(pg_pool, 3, extra)
    assert _maintain_receipts(pg_pool, tmp_path)["new_last_qa_id"] == third
    active[extra] = [third]
    assert_history(active)
    _assert_receipt_card(pg_pool, tid, active, third)

    # Simulate a cold restart with only rebuildable Topic V2 mirrors missing.
    dossier_path.unlink()
    (tmp_path / "topic_v2_state.json").unlink()
    restart = _maintain_receipts(pg_pool, tmp_path)
    assert restart["previous_last_qa_id"] == third and restart["processed_qas"] == 0
    assert_history(active)
    _assert_receipt_card(pg_pool, tid, active, third)
    with pg_pool.lease() as lease, lease.connection.cursor() as cur:
        cur.execute("SELECT id, question, answer FROM public.qa_pairs WHERE id = ANY(%s) ORDER BY id",
                    ([first, second, third],))
        question = "What is the travel receipt policy?"
        assert cur.fetchall() == [(first, question, old), (second, question, winner), (third, question, extra)]


@pytest.mark.parametrize("hold_lock", [False, True], ids=["stale-mirror", "busy-then-retry"])
def test_pg_maintain_stale_profile_preserves_other_profiles_correction(pg_pool, tmp_path, monkeypatch, hold_lock):
    from v3core.memory_scope import pg_advisory_lock
    from v3core.tools.topic_correct import handle_v3_topic_correct
    from v3core.topic_v2 import load_dossiers

    # This module's autouse fixture normally routes ALL profiles to tmp_path.
    monkeypatch.setattr(v3_config, "_resolve_data_dir", lambda cfg: Path(cfg["basePath"]))
    author, admin = tmp_path / "author", tmp_path / "admin"
    old, corrected, extra = "Send receipts to Finance", "Submit receipts via the portal", "Retain the original"
    first = _receipt_qa(pg_pool, 1, old)
    assert _maintain_receipts(pg_pool, author)["new_last_qa_id"] == first
    author_cache = author / "topic_v2_dossiers.json"
    original_cache = author_cache.read_bytes()
    topic, = load_dossiers(author_cache)
    original, = topic.current_claims

    def correct():
        return json.loads(handle_v3_topic_correct(
            {"action": "correct_claim", "topic_id": topic.topic_id, "claim_id": original.claim_id,
             "new_claim_text": corrected, "reason": "Updated travel policy"},
            pool=pg_pool, effective_config={"basePath": str(admin)}, embed_fn=_EMBED_FN, runtime_context=True,
        ))

    if hold_lock:
        # Hold one real connection's writer lock while the admin uses another.
        with pg_advisory_lock(pg_pool, "v3core:topic_v2:consolidate") as acquired:
            assert acquired
            busy = correct()
            assert busy["success"] is False
            assert busy.get("retryable") or busy.get("skipped_reason") == "pg_advisory_lock_busy"
            assert set(_receipt_claims(pg_pool, topic.topic_id)) == {old}
            assert not (admin / "topic_v2_dossiers.json").exists()

    assert correct()["success"] is True
    assert author_cache.read_bytes() == original_cache  # genuine, valid, but stale
    _assert_receipt_history(pg_pool, topic.topic_id, old, corrected, "Updated travel policy", {corrected: []})
    _assert_receipt_card(pg_pool, topic.topic_id, {corrected: []}, first, superseded_qas=[first])
    second = _receipt_qa(pg_pool, 2, extra)
    assert _maintain_receipts(pg_pool, author)["new_last_qa_id"] == second
    active = {corrected: [], extra: [second]}
    _assert_receipt_history(pg_pool, topic.topic_id, old, corrected, "Updated travel policy", active)
    _assert_receipt_card(pg_pool, topic.topic_id, active, second, superseded_qas=[first])


def test_pg_maintain_only_migrates_matching_legacy_dossier(pg_pool, tmp_path):
    from v3core.topic_v2 import SupersededClaim, TopicClaim, TopicDossier, save_dossiers

    old, current = "Mail paper receipts", "Upload receipts"
    first = _receipt_qa(pg_pool, 1, old)
    second = _receipt_qa(pg_pool, 2, current)
    tid, unknown = "tv2_legacy_receipts", "tv2_legacy_unmatched"
    with pg_pool.lease() as lease, lease.connection.cursor() as cur:
        cur.execute("INSERT INTO public.topics (topic_id, title, body, status) VALUES (%s, %s, %s, 'active')",
                    (tid, "Receipts", current))
        lease.connection.commit()

    # A pre-relational install: real QA and PG card, but IDs and history only in JSON.
    mirror = tmp_path / "topic_v2_dossiers.json"
    save_dossiers(mirror, [
        TopicDossier(topic_id=tid, title="Receipts", last_evidence_qa_id=second,
                     current_claims=[TopicClaim(claim_id="legacy_new", text=current, evidence_qa_ids=[second])],
                     superseded_claims=[SupersededClaim(claim_id="legacy_old", text=old, evidence_qa_ids=[first],
                                                        replaced_by_claim_id="legacy_new", reason="policy changed")]),
        TopicDossier(topic_id=unknown, title="Local-only notes",
                     current_claims=[TopicClaim(claim_id="unmatched_note", text="Do not guess its owner")]),
    ])
    (tmp_path / "topic_v2_state.json").write_text(json.dumps({"last_qa_id": second}), encoding="utf-8")
    original_mirror = mirror.read_bytes()

    for expected_migrations in (1, 0):
        result = _maintain_receipts(pg_pool, tmp_path)
        assert result["processed_qas"] == 0
        assert result["migrated_claim_topics"] == expected_migrations
        assert result["upserted_claims"] == 2 * expected_migrations
        assert result["mirror_status"] == "unmatched_legacy_mirror_preserved"
        assert mirror.read_bytes() == original_mirror
        claims = _receipt_claims(pg_pool, tid)
        assert set(claims) == {old, current}
        assert (claims[current]["claim_id"], claims[current]["status"]) == ("legacy_new", "active")
        assert (claims[old]["claim_id"], claims[old]["status"]) == ("legacy_old", "superseded")
        assert (claims[old]["replaced_by_claim_id"], claims[old]["supersede_reason"]) == ("legacy_new", "policy changed")
        with pg_pool.lease() as lease, lease.connection.cursor() as cur:
            cur.execute("SELECT claim_id, qa_id, relation FROM public.topic_claim_evidence WHERE topic_id = %s", (tid,))
            assert set(cur.fetchall()) == {("legacy_new", second, "supports"), ("legacy_old", first, "supports"),
                                          ("legacy_old", second, "supersedes")}
            cur.execute("SELECT topic_id FROM public.topics WHERE topic_id = %s "
                        "UNION ALL SELECT topic_id FROM public.topic_claims WHERE topic_id = %s", (unknown, unknown))
            assert cur.fetchall() == []


def test_pg_r3_newer_note_and_yin_preserved_via_real_prefetch(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    from v3core.recall_pool import recall_pool as _rp_call

    t_old = datetime(2026, 11, 10, 8, 0, tzinfo=timezone.utc)
    t_topic = datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc)
    t_new = datetime(2026, 11, 27, 10, 0, tzinfo=timezone.utc)

    qid_old = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r3_log_0",
        session_id="sess_r3_log",
        turn_id=1,
        question="日志采集最初用什么方案？",
        answer="日志采集系统早期采用 Syslog-Legacy 方案。",
        ts=t_old,
    )
    qid_cur = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r3_log_1",
        session_id="sess_r3_log",
        turn_id=2,
        question="日志采集方案现在是什么？",
        answer="正式废弃 Syslog-Legacy，改为 Fluentd-Current 方案。",
        ts=t_topic,
    )
    consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=tmp_path / "r3_state",
        dry_run=False,
        embed_model="r3-fp",
        backfill_history=True,
    )

    emb_log = _vec_literal(_EMBED_FN("日志采集 Fluentd-Current 灰度验证"))
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            """
            INSERT INTO public.observation_notes (version, content, source_qa_range, embedding, embed_model, created_at)
            VALUES (%s, %s, int8range(%s, %s), %s::vector, 'bge-m3', %s::timestamptz)
            """,
            (
                f"{_NOTE_PREFIX}r3_new",
                "最新观察：日志采集 Fluentd-Current 已安排近期切换 Vector 节点。",
                qid_old,
                qid_cur + 1,
                emb_log,
                t_new.isoformat(),
            ),
        )
        cur.execute(
            """
            INSERT INTO public.observation_notes (version, content, source_qa_range, embedding, embed_model, created_at)
            VALUES (%s, %s, int8range(%s, %s), %s::vector, 'bge-m3', %s::timestamptz)
            """,
            (
                f"{_NOTE_PREFIX}r3_old",
                "早期观察：日志采集 Syslog-Legacy 初版调研中。",
                qid_old,
                qid_old + 1,
                emb_log,
                t_old.isoformat(),
            ),
        )
        cur.execute(
            """
            INSERT INTO public.yin_paragraphs (yin_version, section, content, embedding, embed_model, created_at)
            VALUES (%s, 'logging', %s, %s::vector, 'bge-m3', %s::timestamptz)
            """,
            (
                f"{_NOTE_PREFIX}y_new",
                "长期经验：日志采集 Fluentd-Current 需要结构化字段统一。",
                emb_log,
                t_new.isoformat(),
            ),
        )
        lease.connection.commit()

    cfg = _default_pg_dict_config(tmp_path)
    hits, _rp_meta = _rp_call(
        "日志采集 Fluentd-Current 最新情况？",
        pg=pg_store,
        q_emb=_EMBED_FN("日志采集 Fluentd-Current"),
        include_keyword=True,
        include_topic=True,
        include_yin=True,
        include_notes=True,
        limit=10,
        config=cfg,
    )
    by_sid = {h.source_id: h for h in hits}
    new_note_sid = f"note:{_NOTE_PREFIX}r3_new"
    old_note_sid = f"note:{_NOTE_PREFIX}r3_old"
    new_yin_sid = f"yin:{_NOTE_PREFIX}y_new#logging"

    assert new_note_sid in by_sid and by_sid[new_note_sid].created_at != ""
    assert new_yin_sid in by_sid and by_sid[new_yin_sid].created_at != ""
    assert old_note_sid in by_sid and by_sid[old_note_sid].created_at != ""

    ranked_sids = [h.source_id for h in hits]
    assert ranked_sids.index(new_note_sid) < ranked_sids.index(old_note_sid)
    assert ranked_sids.index(new_yin_sid) < ranked_sids.index(old_note_sid)
    assert by_sid[new_yin_sid].rrf_score > by_sid[old_note_sid].rrf_score
    assert by_sid[new_note_sid].rrf_score > by_sid[old_note_sid].rrf_score


def test_pg_pr70_three_layer_claims_persistence_stateless_reload_and_unbounded_recall(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    from v3core.recall_pool import recall_pool as _rp_call
    from v3core.topic_v2 import fetch_pg_superseded_qa_ids

    t0 = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=5)
    t2 = t0 + timedelta(days=10)

    qa1 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}pr70_1",
        session_id="sess_pr70",
        turn_id=1,
        question="队列系统最初选型是什么？",
        answer="队列系统最初采用 RabbitMQ-Classic 方案。",
        ts=t0,
    )
    qa2 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}pr70_2",
        session_id="sess_pr70",
        turn_id=2,
        question="正式废弃 RabbitMQ-Classic，改为 NATS-JetStream 方案。",
        answer="已记录队列系统变更为 NATS-JetStream 方案。",
        ts=t1,
    )

    state_dir = tmp_path / "pr70_state"
    res1 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        embed_model="pr70-fp",
        backfill_history=True,
    )
    assert res1["processed_qas"] == 2
    assert res1["upserted_claims"] >= 2

    # 1. Verify all three layers in PostgreSQL (topics, topic_claims, topic_claim_evidence) + raw qa_pairs intact
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT claim_id, topic_id, claim_text, status, replaced_by_claim_id "
            "FROM public.topic_claims WHERE topic_id LIKE %s ORDER BY status ASC",
            (_TOPIC_PREFIX + "%",),
        )
        claim_rows = cur.fetchall()
        cur.execute(
            "SELECT claim_id, qa_id, relation FROM public.topic_claim_evidence WHERE topic_id LIKE %s",
            (_TOPIC_PREFIX + "%",),
        )
        ev_rows = cur.fetchall()
        cur.execute("SELECT COUNT(*) FROM public.qa_pairs WHERE id IN (%s, %s)", (qa1, qa2))
        raw_count = int(cur.fetchone()[0])

    assert raw_count == 2
    active_rows = [r for r in claim_rows if r[3] == "active"]
    sup_rows = [r for r in claim_rows if r[3] == "superseded"]
    assert len(active_rows) == 1 and "NATS-JetStream" in active_rows[0][2]
    assert len(sup_rows) == 1 and "RabbitMQ-Classic" in sup_rows[0][2]
    assert sup_rows[0][4] == active_rows[0][0]
    assert any(r[1] == qa1 and r[2] == "supports" for r in ev_rows)
    assert any(r[1] == qa2 and r[2] == "supports" for r in ev_rows)
    assert any(r[0] == sup_rows[0][0] and r[1] == qa2 and r[2] == "supersedes" for r in ev_rows)

    # 2. Stateless reload: delete local topic_v2_dossiers.json and consolidate a 3rd QA -> PG restores full claims!
    (state_dir / "topic_v2_dossiers.json").unlink()
    qa3 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}pr70_3",
        session_id="sess_pr70",
        turn_id=3,
        question="正式废弃 NATS-JetStream，改为 Kafka-KRaft-V4 方案。",
        answer="已记录队列系统变更为 Kafka-KRaft-V4 方案。",
        ts=t2,
    )
    res2 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        embed_model="pr70-fp",
    )
    assert res2["processed_qas"] == 1
    assert res2["superseded_claims"] >= 1

    # Both qa1 and qa2 must now be superseded in PostgreSQL relational tables.
    pg_sup = fetch_pg_superseded_qa_ids(pg_store, [qa1, qa2, qa3])
    assert pg_sup == {qa1, qa2}

    # 3. Real recall_pool with include_topic=False (NO topic header at all!) STILL demotes qa1 & qa2 via PG!
    cfg = _default_pg_dict_config(tmp_path)
    hits, _meta = _rp_call(
        "队列系统现在用什么方案？",
        pg=pg_store,
        q_emb=_EMBED_FN("队列系统现在用什么方案"),
        include_keyword=True,
        include_topic=False,
        include_yin=False,
        include_notes=False,
        limit=10,
        config=cfg,
    )
    ranked = [h.source_id for h in hits]
    assert f"qa_{qa3}" in ranked
    for old_q in (qa1, qa2):
        if f"qa_{old_q}" in ranked:
            assert ranked.index(f"qa_{qa3}") < ranked.index(f"qa_{old_q}"), (
                f"PG relational hydration must demote qa_{old_q} even without topic header: {ranked}"
            )


def test_pg_pr71_stateless_recovery_deletes_both_json_files_and_skips_reprocessing(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    """B2 PG16 regression: deleting BOTH local JSON files restores global watermark from PG topic_v2_state."""
    t0 = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)

    qa1 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}b2_1",
        session_id="sess_b2",
        turn_id=1,
        question="历史旧问答 1",
        answer="历史结论：采用 Legacy-Cache-V1。",
        ts=t0,
    )
    qa2 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}b2_2",
        session_id="sess_b2",
        turn_id=2,
        question="收到",
        answer="好的",
        ts=t0 + timedelta(minutes=1),
    )

    # 1. First boot WITHOUT backfill_history must initialize watermark to MAX(qa_pairs.id) with 0 LLM calls.
    calls_first: list[int] = []

    def _counting_llm(messages):
        payload = json.loads(messages[-1]["content"])
        qid = int(payload["qa_id"])
        calls_first.append(qid)
        if qid == qa2 or payload["question"] == "收到":
            return json.dumps({"action": "skip", "update_type": "skip"}, ensure_ascii=False)
        return json.dumps(
            {
                "action": "create",
                "topic_title": "缓存架构",
                "update_type": "add",
                "claim_text": "缓存采用 Redis-V7",
                "keywords": ["Redis-V7"],
            },
            ensure_ascii=False,
        )

    state_dir = tmp_path / "b2_state"
    boot_res = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_counting_llm,
        state_dir=state_dir,
        dry_run=False,
        embed_model="b2-fp",
    )
    assert boot_res["claims_store"] == "pg"
    assert boot_res["initialized_baseline"] is True
    assert boot_res["new_last_qa_id"] == qa2
    assert calls_first == [], "Default first boot must NOT backfill pre-existing QAs"

    # 2. Insert QA3 (topic claim) + QA4 (explicitly skipped chitchat so watermark > max(claim evidence QA IDs)).
    qa3 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}b2_3",
        session_id="sess_b2",
        turn_id=3,
        question="缓存架构用什么？",
        answer="缓存采用 Redis-V7。",
        ts=t0 + timedelta(minutes=2),
    )
    qa4 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}b2_4",
        session_id="sess_b2",
        turn_id=4,
        question="收到",
        answer="谢谢",
        ts=t0 + timedelta(minutes=3),
    )
    res_inc = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_counting_llm,
        state_dir=state_dir,
        dry_run=False,
        embed_model="b2-fp",
    )
    assert res_inc["new_last_qa_id"] == qa4
    assert calls_first == [qa3, qa4]

    # 3. Delete BOTH local JSON files (topic_v2_dossiers.json AND topic_v2_state.json).
    (state_dir / "topic_v2_dossiers.json").unlink()
    (state_dir / "topic_v2_state.json").unlink()

    calls_after_wipe: list[int] = []

    def _after_wipe_llm(messages):
        payload = json.loads(messages[-1]["content"])
        calls_after_wipe.append(int(payload["qa_id"]))
        return json.dumps({"action": "skip", "update_type": "skip"}, ensure_ascii=False)

    res_reload = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_after_wipe_llm,
        state_dir=state_dir,
        dry_run=False,
        embed_model="b2-fp",
    )
    assert res_reload["previous_last_qa_id"] == qa4
    assert res_reload["new_last_qa_id"] == qa4
    assert res_reload["claims_store"] == "pg"
    assert calls_after_wipe == [], "Deleting BOTH JSON files must restore watermark from PG without re-calling LLM"
    # Also verify reconstructed claims/topics from PG retained Redis-V7 cleanly after JSON wipe.
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT claim_text FROM public.topic_claims WHERE status = 'active' AND claim_text LIKE %s",
            ("%Redis-V7%",),
        )
        assert cur.fetchone() is not None

    # 4. Insert QA5 -> only QA5 is processed.
    qa5 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}b2_5",
        session_id="sess_b2",
        turn_id=5,
        question="收到",
        answer="明白",
        ts=t0 + timedelta(minutes=4),
    )
    res_next = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_after_wipe_llm,
        state_dir=state_dir,
        dry_run=False,
        embed_model="b2-fp",
    )
    assert res_next["previous_last_qa_id"] == qa4
    assert res_next["new_last_qa_id"] == qa5
    assert calls_after_wipe == [qa5]


def test_pg_pr71_fresh_install_first_conversation_and_late_answer_never_lost(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    """P1 PG16 regression:
    1) Fresh install (0 rows): startup baseline=0 so turn #1 is NEVER swallowed.
    2) Existing install: startup baseline=MAX(completed) skips history while live turns after boot process.
    3) In-flight empty-answer QA + later completed QA: watermark halts before empty QA until late answer fills.
    """
    from v3core.topic_v2 import ensure_topic_v2_baseline_watermark

    t0 = datetime.now(timezone.utc) - timedelta(minutes=2)

    # Ensure clean qa_pairs table state for the fresh-install baseline check
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()

    # 1. Fresh install: startup pins baseline BEFORE turn #1 arrives
    state_fresh = tmp_path / "fresh_state"
    boot_fresh = ensure_topic_v2_baseline_watermark(pg_store, state_dir=state_fresh)
    assert boot_fresh["initialized"] is True

    qa1 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}first_conv_1",
        session_id="sess_first",
        turn_id=1,
        question="新库首次真实对话：队列选什么？",
        answer="新库首次真实对话决定采用 NATS-JetStream-V1。",
        ts=t0,
    )
    res_fresh = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_fresh,
        dry_run=False,
        embed_model="first-fp",
    )
    assert res_fresh["processed_qas"] == 1
    assert res_fresh["new_last_qa_id"] == qa1

    # 2. Existing install with pre-existing qa1: new state_dir2 pins baseline at qa1 BEFORE qa2 arrives
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()
    state_existing = tmp_path / "existing_state"
    boot_existing = ensure_topic_v2_baseline_watermark(pg_store, state_dir=state_existing)
    assert boot_existing["initialized"] is True
    assert boot_existing["last_qa_id"] == qa1

    qa2 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}existing_live_2",
        session_id="sess_live",
        turn_id=1,
        question="上线后首条对话：缓存用什么？",
        answer="上线后首条对话决定采用 Valkey-V8。",
        ts=t0 + timedelta(seconds=30),
    )
    res_live = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_existing,
        dry_run=False,
        embed_model="first-fp",
    )
    assert res_live["previous_last_qa_id"] == qa1
    assert res_live["processed_qas"] == 1
    assert res_live["new_last_qa_id"] == qa2

    # 3. In-flight empty-answer qa3 + later completed qa4 -> watermark holds at qa2 until qa3 gets late answer
    qa3 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}late_3",
        session_id="sess_late",
        turn_id=1,
        question="对象存储用什么方案？",
        answer="",
        ts=datetime.now(timezone.utc) - timedelta(seconds=5),
    )
    qa4 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}late_4",
        session_id="sess_late",
        turn_id=2,
        question="监控告警用什么？",
        answer="监控告警采用 Prometheus-Alertmanager。",
        ts=datetime.now(timezone.utc) - timedelta(seconds=2),
    )
    res_hold = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_existing,
        dry_run=False,
        embed_model="first-fp",
    )
    assert res_hold["pending_incomplete_qa_ids"] == [qa3]
    assert res_hold["new_last_qa_id"] == qa2

    # Simulate late assistant derivation completing qa3's answer
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "UPDATE public.qa_pairs SET answer = %s WHERE id = %s",
            ("对象存储最终采用 MinIO-Cluster-V2。", qa3),
        )
        lease.connection.commit()

    res_late_done = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_existing,
        dry_run=False,
        embed_model="first-fp",
    )
    assert res_late_done["pending_incomplete_qa_ids"] == []
    assert res_late_done["processed_qas"] == 2
    assert res_late_done["new_last_qa_id"] == qa4
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT claim_text FROM public.topic_claims WHERE status = 'active' AND claim_text LIKE %s",
            ("%MinIO-Cluster-V2%",),
        )
        assert cur.fetchone() is not None


def test_pg_pr71_r2_v3core_pg_recovery_and_late_merge_past_grace_window(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    """PG16 integration regression for PR #71 round-2 review fixes:
    1) V3Core._ensure_topic_v2_baseline() recovers cleanly after a transient PG outage
       so baseline is pinned before turn #1 and turn #1 is consolidated.
    2) Late assistant derivation arriving PAST the 900s grace window atomically queues
       reprocess_qa_ids via V3Core._late_merge_into_qa() and consolidates ONLY that QA
       without regressing last_qa_id or duplicating LLM calls on intermediate QAs.
    """
    from types import SimpleNamespace
    from v3core import V3Core

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()

    # 1. V3Core transient PG outage during init -> recovers before turn #1
    data_dir = tmp_path / "r2_core"
    data_dir.mkdir(parents=True, exist_ok=True)
    core = V3Core.__new__(V3Core)
    core._config = SimpleNamespace(
        base_path=str(data_dir),
        data_dir=str(data_dir),
        embed=None,
        embedding=None,
        prefetch=SimpleNamespace(
            topic_v2_enabled=True,
            topic_v2_backfill_history=False,
        ),
    )

    class _TogglePg:
        def __init__(self, inner):
            self._inner = inner
            self.online = False

        def is_connected(self):
            return self.online

        def lease(self, timeout: float = 10.0):
            if not self.online:
                raise RuntimeError("pg temporarily down")
            return self._inner.lease(timeout=timeout)

        def _connect(self):
            if not self.online:
                raise RuntimeError("pg temporarily down")
            return self._inner._connect()

    toggle_pg = _TogglePg(pg_store)
    core._pg = toggle_pg
    core._pg_pool = None
    core._live_buffer = None
    core._pg_was_connected = False
    core._topic_v2_baseline_checked = False
    core._topic_v2_worker = None
    core._topic_v2_stop_requested = True

    core._ensure_topic_v2_baseline()
    assert core._topic_v2_baseline_checked is False

    toggle_pg.online = True
    core._ensure_topic_v2_baseline()
    assert core._topic_v2_baseline_checked is True

    t0 = datetime.now(timezone.utc) - timedelta(minutes=1)
    qa_turn1 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r2_turn1",
        session_id="sess_r2",
        turn_id=1,
        question="PG 恢复后的首轮对话：搜索引擎选型？",
        answer="PG 恢复后决定采用 Meilisearch-V1。",
        ts=t0,
    )
    res_turn1 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=data_dir,
        dry_run=False,
        embed_model="r2-fp",
    )
    assert res_turn1["processed_qas"] == 1
    assert res_turn1["new_last_qa_id"] == qa_turn1

    # 2. Abandoned empty QA past 15-minute grace window + later completed QA
    qa_old_empty = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r2_old_empty",
        session_id="sess_r2",
        turn_id=2,
        question="分析引擎选型是什么？",
        answer="",
        ts=datetime.now(timezone.utc) - timedelta(hours=2),
    )
    qa_after = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r2_after",
        session_id="sess_r2",
        turn_id=3,
        question="日志采集用什么？",
        answer="日志采集采用 Vector-V0。",
        ts=datetime.now(timezone.utc) - timedelta(seconds=5),
    )
    res_skip = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=data_dir,
        dry_run=False,
        embed_model="r2-fp",
        pending_answer_grace_s=900.0,
    )
    assert res_skip["pending_incomplete_qa_ids"] == []
    assert res_skip["new_last_qa_id"] == qa_after
    assert res_skip["processed_qas"] == 1

    # Late assistant derivation arrives AFTER watermark passed qa_old_empty
    core._pg = pg_store
    merge_res = core._late_merge_into_qa(
        pg=pg_store,
        qa_row=(qa_old_empty, "", [], "分析引擎选型是什么？"),
        msg_id="late_r2_msg_1",
        content="分析引擎最终采用 ClickHouse-V24。",
        remember=lambda: None,
    )
    assert merge_res == "completed_late"

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT reprocess_qa_ids FROM public.topic_v2_state WHERE state_key = 'default'")
        queued = cur.fetchone()[0]
        assert qa_old_empty in list(queued)

    llm_calls: list[str] = []

    def _counting_llm(messages: list[dict[str, str]]) -> str:
        user_msg = messages[-1]["content"] if messages else ""
        llm_calls.append(user_msg)
        return json.dumps(
            {
                "action": "create",
                "topic_id": "",
                "title": "分析引擎选型",
                "summary": "分析引擎最终采用 ClickHouse-V24。",
                "keywords": ["ClickHouse-V24", "分析引擎"],
                "update_type": "add",
                "claim_text": "分析引擎最终采用 ClickHouse-V24。",
                "claim_kind": "decision",
                "replaces_claim_ids": [],
                "supersede_reason": "",
                "confidence": 0.92,
                "reason": "explicit decision",
            },
            ensure_ascii=False,
        )

    res_reprocess = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_counting_llm,
        state_dir=data_dir,
        dry_run=False,
        embed_model="r2-fp",
        pending_answer_grace_s=900.0,
    )
    assert len(llm_calls) == 1
    assert "ClickHouse-V24" in llm_calls[0]
    assert res_reprocess["processed_qas"] == 1
    assert res_reprocess["new_last_qa_id"] == qa_after
    assert res_reprocess["reprocessed_qa_ids"] == [qa_old_empty]
    assert res_reprocess["remaining_reprocess_qa_ids"] == []

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT reprocess_qa_ids FROM public.topic_v2_state WHERE state_key = 'default'")
        assert list(cur.fetchone()[0]) == []
        cur.execute(
            "SELECT claim_text FROM public.topic_claims WHERE status = 'active' AND claim_text LIKE %s",
            ("%ClickHouse-V24%",),
        )
        assert cur.fetchone() is not None


def test_pg_pr71_r3_races_baseline_before_flush_and_concurrent_late_merge(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """PG16 integration tests for PR #71 round-3 race & atomicity fixes:
    1) P1-1: Baseline fails during init, PG recovers right before _flush_pending_qa's PG
       write -> baseline pins BEFORE turn #1 is inserted; if baseline still fails,
       _flush_pending_qa defers QA insertion (fail-closed).
    2) P1-2a: Worker reads old empty QA & has NOT committed watermark yet when
       _late_merge_into_qa arrives -> unconditional enqueue + GREATEST(last_qa_id)
       preserves reprocess_qa_ids even though DB last_qa_id was still behind.
    3) P1-2b: 2nd late merge arrives DURING reprocessing of version 1 -> version guard
       prevents cycle 2 from consuming version 2, so cycle 3 processes the 2nd merge.
    4) P1-2c: Real PG16 autocommit=True PgPool rollback when topic_v2_state UPDATE fails.
    """
    from types import SimpleNamespace
    import v3core.topic_v2 as tv2_mod
    from v3core import V3Core

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()

    qa_hist = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r3_hist",
        session_id="sess_r3_hist",
        turn_id=1,
        question="历史对话：旧配置？",
        answer="历史对话采用 Legacy-V0。",
        ts=datetime.now(timezone.utc) - timedelta(hours=3),
    )

    data_dir = tmp_path / "r3_pg_core"
    data_dir.mkdir(parents=True, exist_ok=True)
    core = V3Core.__new__(V3Core)
    core._config = SimpleNamespace(
        base_path=str(data_dir),
        data_dir=str(data_dir),
        embed=None,
        embedding=None,
        prefetch=SimpleNamespace(
            topic_v2_mode=True,
            topic_v2_enabled=True,
            topic_v2_backfill_history=False,
        ),
    )
    core._fenced = False
    core._pg_pool = None
    core._live_buffer = None
    core._pg_was_connected = False
    core._topic_v2_baseline_checked = False
    core._topic_v2_worker = None
    core._topic_v2_stop_requested = True
    core._is_core_fenced = lambda: False
    core._schema_readiness = lambda conn: None
    core._qa_source_id = lambda s, t, m, host="": f"{_QA_PREFIX}r3_{s}_{t}_{m}"
    core._ack_qa_pending = lambda *a, **k: None
    core._mark_qa_embedding_failure = lambda *a, **k: None
    core._mark_qa_embedding_success_pending_db = lambda *a, **k: None
    core._on_live_flush = lambda *a, **k: None

    class _DownPg:
        def is_connected(self):
            return False

        def lease(self, timeout: float = 10.0):
            raise RuntimeError("pg down")

    core._pg = _DownPg()
    core._ensure_topic_v2_baseline()
    assert core._topic_v2_baseline_checked is False

    # PG recovers right before _flush_pending_qa writes turn #1
    core._pg = pg_store
    core._flush_pending_qa(
        "sess_r3_live",
        {"q": "新库核心账本用什么？", "a": "新库核心账本采用 TigerBeetle-V1。", "q_turn": "1", "q_msg_id": "m1"},
    )
    assert core._topic_v2_baseline_checked is True
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT last_qa_id FROM public.topic_v2_state WHERE state_key = 'default'")
        assert int(cur.fetchone()[0]) == qa_hist

    res_live1 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=data_dir,
        dry_run=False,
        embed_model="r3-fp",
    )
    assert res_live1["processed_qas"] == 1
    assert res_live1["new_last_qa_id"] > qa_hist

    # Fail-closed: if baseline still fails, _flush_pending_qa must NOT insert QA
    core._topic_v2_baseline_checked = False
    orig_ensure_baseline = tv2_mod.ensure_topic_v2_baseline_watermark
    monkeypatch.setattr(
        tv2_mod,
        "ensure_topic_v2_baseline_watermark",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("baseline forced failure")),
    )
    core._flush_pending_qa(
        "sess_r3_live",
        {"q": "不该写入的问题？", "a": "不该写入的答案。", "q_turn": "2", "q_msg_id": "m2"},
    )
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT COUNT(*) FROM public.qa_pairs WHERE source_id = %s",
            (f"{_QA_PREFIX}r3_sess_r3_live_2_m2",),
        )
        assert int(cur.fetchone()[0]) == 0
    monkeypatch.setattr(tv2_mod, "ensure_topic_v2_baseline_watermark", orig_ensure_baseline)
    core._topic_v2_baseline_checked = True

    # Race 2: Worker reads old empty QA and has NOT committed watermark yet when _late_merge_into_qa arrives
    qa_old_empty = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r3_old_empty",
        session_id="sess_r3_race",
        turn_id=1,
        question="分析库与计算引擎选型？",
        answer="",
        ts=datetime.now(timezone.utc) - timedelta(hours=2),
    )
    qa_after = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r3_after",
        session_id="sess_r3_race",
        turn_id=2,
        question="网关用什么？",
        answer="网关采用 Envoy-V2。",
        ts=datetime.now(timezone.utc) - timedelta(seconds=5),
    )

    fired_late_1 = {"done": False}

    def _cycle1_llm(messages: list[dict[str, str]]) -> str:
        if not fired_late_1["done"]:
            fired_late_1["done"] = True
            # DB last_qa_id is STILL < qa_old_empty right now!
            r_late1 = core._late_merge_into_qa(
                pg=pg_store,
                qa_row=(qa_old_empty, "", [], "分析库与计算引擎选型？"),
                msg_id="r3_late_1",
                content="分析库采用 DuckDB-V1。",
                remember=lambda: None,
            )
            assert r_late1 == "completed_late"
        return json.dumps(
            {
                "action": "create",
                "topic_id": "",
                "title": "网关选型",
                "summary": "网关采用 Envoy-V2。",
                "keywords": ["Envoy-V2"],
                "update_type": "add",
                "claim_text": "网关采用 Envoy-V2。",
                "claim_kind": "decision",
                "replaces_claim_ids": [],
                "supersede_reason": "",
                "confidence": 0.9,
                "reason": "decision",
            },
            ensure_ascii=False,
        )

    res_c1 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_cycle1_llm,
        state_dir=data_dir,
        dry_run=False,
        embed_model="r3-fp",
        pending_answer_grace_s=900.0,
    )
    assert res_c1["new_last_qa_id"] == qa_after
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT reprocess_qa_ids, reprocess_qa_versions FROM public.topic_v2_state WHERE state_key = 'default'"
        )
        q_ids, q_vers = cur.fetchone()
        assert qa_old_empty in list(q_ids)
        assert int(q_vers[str(qa_old_empty)]) == 1

    # Cycle 2: 2nd late merge arrives DURING reprocessing of version 1
    fired_late_2 = {"done": False}
    c2_prompts: list[str] = []

    def _cycle2_llm(messages: list[dict[str, str]]) -> str:
        c2_prompts.append(messages[-1]["content"])
        if not fired_late_2["done"]:
            fired_late_2["done"] = True
            r_late2 = core._late_merge_into_qa(
                pg=pg_store,
                qa_row=(qa_old_empty, "分析库采用 DuckDB-V1。", ["r3_late_1"], "分析库与计算引擎选型？"),
                msg_id="r3_late_2",
                content="计算引擎补充采用 Polars-V1。",
                remember=lambda: None,
            )
            assert r_late2 == "completed_late"
        return json.dumps(
            {
                "action": "create",
                "topic_id": "",
                "title": "分析库选型",
                "summary": "分析库采用 DuckDB-V1。",
                "keywords": ["DuckDB-V1"],
                "update_type": "add",
                "claim_text": "分析库采用 DuckDB-V1。",
                "claim_kind": "decision",
                "replaces_claim_ids": [],
                "supersede_reason": "",
                "confidence": 0.9,
                "reason": "decision",
            },
            ensure_ascii=False,
        )

    res_c2 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_cycle2_llm,
        state_dir=data_dir,
        dry_run=False,
        embed_model="r3-fp",
        pending_answer_grace_s=900.0,
    )
    assert len(c2_prompts) == 1
    assert "DuckDB-V1" in c2_prompts[0]
    assert res_c2["reprocessed_qa_ids"] == [qa_old_empty]
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT reprocess_qa_ids, reprocess_qa_versions FROM public.topic_v2_state WHERE state_key = 'default'"
        )
        q_ids2, q_vers2 = cur.fetchone()
        assert qa_old_empty in list(q_ids2), "Version 2 must NOT be consumed by Cycle 2!"
        assert int(q_vers2[str(qa_old_empty)]) == 2

    # Cycle 3: drains version 2 cleanly and adds Polars-V1 claim
    c3_prompts: list[str] = []

    def _cycle3_llm(messages: list[dict[str, str]]) -> str:
        c3_prompts.append(messages[-1]["content"])
        return json.dumps(
            {
                "action": "create",
                "topic_id": "",
                "title": "计算引擎选型",
                "summary": "计算引擎补充采用 Polars-V1。",
                "keywords": ["DuckDB-V1", "Polars-V1"],
                "update_type": "add",
                "claim_text": "计算引擎补充采用 Polars-V1。",
                "claim_kind": "decision",
                "replaces_claim_ids": [],
                "supersede_reason": "",
                "confidence": 0.9,
                "reason": "late second merge",
            },
            ensure_ascii=False,
        )

    res_c3 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_cycle3_llm,
        state_dir=data_dir,
        dry_run=False,
        embed_model="r3-fp",
        pending_answer_grace_s=900.0,
    )
    assert len(c3_prompts) == 1
    assert "Polars-V1" in c3_prompts[0]
    assert res_c3["reprocessed_qa_ids"] == [qa_old_empty]
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT reprocess_qa_ids, reprocess_qa_versions FROM public.topic_v2_state WHERE state_key = 'default'"
        )
        q_ids3, q_vers3 = cur.fetchone()
        assert list(q_ids3) == []
        assert dict(q_vers3 or {}) == {}
        cur.execute(
            "SELECT claim_text FROM public.topic_claims WHERE status = 'active' AND claim_text LIKE %s",
            ("%Polars-V1%",),
        )
        assert cur.fetchone() is not None

    # Atomicity on real PG16 autocommit=True connection: failure in topic_v2_state rolls back qa_pairs
    class _BoomCur:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def execute(self, sql, params=None):
            if "update public.topic_v2_state" in " ".join(str(sql).split()).lower():
                raise RuntimeError("boom on topic_v2_state")
            return self._inner.execute(sql, params)

        def fetchone(self):
            return self._inner.fetchone()

        @property
        def rowcount(self):
            return self._inner.rowcount

    class _BoomConn:
        def __init__(self, inner):
            self._inner = inner
            self.autocommit = getattr(inner, "autocommit", True)

        def cursor(self):
            return _BoomCur(self._inner.cursor())

        def commit(self):
            return self._inner.commit()

        def rollback(self):
            return self._inner.rollback()

    from contextlib import contextmanager

    class _BoomPg:
        @contextmanager
        def lease(self, timeout: float = 10.0):
            with pg_store.lease(timeout=timeout) as c:
                yield _BoomConn(getattr(c, "connection", c))

    remember_boom = {"n": 0}
    res_boom = core._late_merge_into_qa(
        pg=_BoomPg(),
        qa_row=(qa_after, "网关采用 Envoy-V2。", [], "网关用什么？"),
        msg_id="r3_boom_msg",
        content="SHOULD_ROLL_BACK",
        remember=lambda: remember_boom.__setitem__("n", remember_boom["n"] + 1),
    )
    assert res_boom is None
    assert remember_boom["n"] == 0
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT answer, merged_event_ids FROM public.qa_pairs WHERE id = %s", (qa_after,))
        ans_after, mev_after = cur.fetchone()
        assert "SHOULD_ROLL_BACK" not in str(ans_after)
        assert "r3_boom_msg" not in list(mev_after or [])


def test_pg_pr71_r4_local_state_migrated_to_pg_and_late_merge_persists(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    """PG16 integration test for PR #71 round-4 state migration & zero-row guard:
    1) Local valid topic_v2_state.json exists while PG topic_v2_state table is empty:
       _ensure_topic_v2_baseline() migrates local_last_qa into PG topic_v2_state.
    2) Subsequent _late_merge_into_qa() on an older empty QA persists into reprocess_qa_ids
       and consolidates into topic_claims.
    3) If PG topic_v2_state row is missing while _topic_v2_baseline_checked is stale True,
       0-row enqueue rolls back qa_pairs answer and returns None.
    """
    from types import SimpleNamespace
    from v3core import V3Core

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()

    qa_old_empty = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r4_old_empty",
        session_id="sess_r4",
        turn_id=1,
        question="分布式存储引擎选型？",
        answer="",
        ts=datetime.now(timezone.utc) - timedelta(hours=2),
    )
    qa_after = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r4_after",
        session_id="sess_r4",
        turn_id=2,
        question="网关用什么？",
        answer="网关采用 Kong-V3。",
        ts=datetime.now(timezone.utc) - timedelta(hours=1),
    )

    data_dir = tmp_path
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "topic_v2_state.json").write_text(
        json.dumps({"last_qa_id": qa_after, "baseline_initialized": True}),
        encoding="utf-8",
    )

    core = V3Core.__new__(V3Core)
    core._config = SimpleNamespace(
        base_path=str(data_dir),
        data_dir=str(data_dir),
        embed=None,
        embedding=None,
        prefetch=SimpleNamespace(
            topic_v2_mode=True,
            topic_v2_enabled=True,
            topic_v2_backfill_history=False,
        ),
    )
    core._fenced = False
    core._pg_pool = None
    core._live_buffer = None
    core._pg_was_connected = False
    core._topic_v2_baseline_checked = False
    core._topic_v2_worker = None
    core._topic_v2_stop_requested = True
    core._pg = pg_store

    ok = core._ensure_topic_v2_baseline()
    assert ok is True
    assert core._topic_v2_baseline_checked is True
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT last_qa_id FROM public.topic_v2_state WHERE state_key = 'default'")
        row = cur.fetchone()
        assert row is not None and int(row[0]) == qa_after

    remember_ok = {"n": 0}
    merge_res = core._late_merge_into_qa(
        pg=pg_store,
        qa_row=(qa_old_empty, "", [], "分布式存储引擎选型？"),
        msg_id="r4_late_1",
        content="迁移后迟到回答采用 ScyllaDB-V5。",
        remember=lambda: remember_ok.__setitem__("n", remember_ok["n"] + 1),
    )
    assert merge_res == "completed_late"
    assert remember_ok["n"] == 1

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT reprocess_qa_ids, reprocess_qa_versions FROM public.topic_v2_state WHERE state_key = 'default'"
        )
        q_ids, q_vers = cur.fetchone()
        assert qa_old_empty in list(q_ids)
        assert int(q_vers[str(qa_old_empty)]) == 1

    llm_calls: list[str] = []

    def _r4_llm(messages: list[dict[str, str]]) -> str:
        llm_calls.append(messages[-1]["content"])
        return json.dumps(
            {
                "action": "create",
                "topic_id": "",
                "title": "分布式存储引擎选型",
                "summary": "迁移后迟到回答采用 ScyllaDB-V5。",
                "keywords": ["ScyllaDB-V5"],
                "update_type": "add",
                "claim_text": "迁移后迟到回答采用 ScyllaDB-V5。",
                "claim_kind": "decision",
                "replaces_claim_ids": [],
                "supersede_reason": "",
                "confidence": 0.9,
                "reason": "migrated local state late merge",
            },
            ensure_ascii=False,
        )

    res_rep = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_r4_llm,
        state_dir=data_dir,
        dry_run=False,
        embed_model="r4-fp",
    )
    assert len(llm_calls) == 1
    assert "ScyllaDB-V5" in llm_calls[0]
    assert res_rep["new_last_qa_id"] == qa_after
    assert res_rep["reprocessed_qa_ids"] == [qa_old_empty]

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT claim_text FROM public.topic_claims WHERE status = 'active' AND claim_text LIKE %s",
            ("%ScyllaDB-V5%",),
        )
        assert cur.fetchone() is not None
        cur.execute("SELECT reprocess_qa_ids FROM public.topic_v2_state WHERE state_key = 'default'")
        assert list(cur.fetchone()[0]) == []

        # Zero-row safety on real PG when default row is deleted while baseline_checked is stale True
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()

    remember_zero = {"n": 0}
    res_zero = core._late_merge_into_qa(
        pg=pg_store,
        qa_row=(qa_after, "网关采用 Kong-V3。", [], "网关用什么？"),
        msg_id="r4_zero_row",
        content="SHOULD_ROLL_BACK_R4",
        remember=lambda: remember_zero.__setitem__("n", remember_zero["n"] + 1),
    )
    assert res_zero is None
    assert remember_zero["n"] == 0
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT answer, merged_event_ids FROM public.qa_pairs WHERE id = %s", (qa_after,))
        ans_z, mev_z = cur.fetchone()
        assert "SHOULD_ROLL_BACK_R4" not in str(ans_z)
        assert "r4_zero_row" not in list(mev_z or [])


def test_pg_pr71_r5_local_reprocess_queue_migrated_to_pg(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    """PG16 integration test for PR #71 round-5:
    Local topic_v2_state.json reprocess_qa_ids queue is migrated into empty PG
    public.topic_v2_state both via _ensure_topic_v2_baseline() and directly via
    consolidate_pg_incremental(), then consolidated into topic_claims and cleared.
    """
    from types import SimpleNamespace
    from v3core import V3Core

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()

    # Part A: migration via _ensure_topic_v2_baseline()
    qa_pending = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r5_pending_a",
        session_id="sess_r5_a",
        turn_id=1,
        question="流计算引擎选型？",
        answer="本地遗留队列采用 RisingWave-V2。",
        ts=datetime.now(timezone.utc) - timedelta(hours=2),
    )
    qa_after = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r5_after_a",
        session_id="sess_r5_a",
        turn_id=2,
        question="网关用什么？",
        answer="网关采用 APISIX-V3。",
        ts=datetime.now(timezone.utc) - timedelta(hours=1),
    )

    data_dir = tmp_path
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "topic_v2_state.json").write_text(
        json.dumps(
            {
                "last_qa_id": qa_after,
                "baseline_initialized": True,
                "reprocess_qa_ids": [qa_pending],
            }
        ),
        encoding="utf-8",
    )

    core = V3Core.__new__(V3Core)
    core._config = SimpleNamespace(
        base_path=str(data_dir),
        data_dir=str(data_dir),
        embed=None,
        embedding=None,
        prefetch=SimpleNamespace(
            topic_v2_mode=True,
            topic_v2_enabled=True,
            topic_v2_backfill_history=False,
        ),
    )
    core._fenced = False
    core._pg_pool = None
    core._live_buffer = None
    core._pg_was_connected = False
    core._topic_v2_baseline_checked = False
    core._topic_v2_worker = None
    core._topic_v2_stop_requested = True
    core._pg = pg_store

    assert core._ensure_topic_v2_baseline() is True
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT last_qa_id, reprocess_qa_ids, reprocess_qa_versions "
            "FROM public.topic_v2_state WHERE state_key = 'default'"
        )
        lqa, rids, rvers = cur.fetchone()
        assert int(lqa) == qa_after
        assert qa_pending in list(rids)
        assert dict(rvers or {}) == {}

    llm_calls_a: list[str] = []

    def _r5_llm_a(messages: list[dict[str, str]]) -> str:
        llm_calls_a.append(messages[-1]["content"])
        return json.dumps(
            {
                "action": "create",
                "topic_id": "",
                "title": "流计算引擎选型",
                "summary": "本地遗留队列采用 RisingWave-V2。",
                "keywords": ["RisingWave-V2"],
                "update_type": "add",
                "claim_text": "本地遗留队列采用 RisingWave-V2。",
                "claim_kind": "decision",
                "replaces_claim_ids": [],
                "supersede_reason": "",
                "confidence": 0.9,
                "reason": "migrated local reprocess queue",
            },
            ensure_ascii=False,
        )

    res_a = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_r5_llm_a,
        state_dir=data_dir,
        dry_run=False,
        embed_model="r5-fp",
    )
    assert len(llm_calls_a) == 1
    assert "RisingWave-V2" in llm_calls_a[0]
    assert res_a["reprocessed_qa_ids"] == [qa_pending]
    assert res_a["new_last_qa_id"] == qa_after

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT claim_text FROM public.topic_claims WHERE status = 'active' AND claim_text LIKE %s",
            ("%RisingWave-V2%",),
        )
        assert cur.fetchone() is not None
        cur.execute("SELECT reprocess_qa_ids FROM public.topic_v2_state WHERE state_key = 'default'")
        assert list(cur.fetchone()[0]) == []

    # Part B: direct consolidate_pg_incremental() without prior baseline call
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()

    qa_pending2 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r5_pending_b",
        session_id="sess_r5_b",
        turn_id=1,
        question="增量物化视图引擎选型？",
        answer="本地遗留队列二采用 Materialize-V1。",
        ts=datetime.now(timezone.utc) - timedelta(hours=2),
    )
    qa_after2 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}r5_after_b",
        session_id="sess_r5_b",
        turn_id=2,
        question="服务发现用什么？",
        answer="服务发现采用 Consul-V1。",
        ts=datetime.now(timezone.utc) - timedelta(hours=1),
    )

    data_dir2 = tmp_path / "r5_pg_b"
    data_dir2.mkdir(parents=True, exist_ok=True)
    (data_dir2 / "topic_v2_state.json").write_text(
        json.dumps(
            {
                "last_qa_id": qa_after2,
                "baseline_initialized": True,
                "reprocess_qa_ids": [qa_pending2],
            }
        ),
        encoding="utf-8",
    )

    llm_calls_b: list[str] = []

    def _r5_llm_b(messages: list[dict[str, str]]) -> str:
        llm_calls_b.append(messages[-1]["content"])
        return json.dumps(
            {
                "action": "create",
                "topic_id": "",
                "title": "增量物化视图引擎选型",
                "summary": "本地遗留队列二采用 Materialize-V1。",
                "keywords": ["Materialize-V1"],
                "update_type": "add",
                "claim_text": "本地遗留队列二采用 Materialize-V1。",
                "claim_kind": "decision",
                "replaces_claim_ids": [],
                "supersede_reason": "",
                "confidence": 0.9,
                "reason": "direct consolidate migrated queue",
            },
            ensure_ascii=False,
        )

    res_b = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_r5_llm_b,
        state_dir=data_dir2,
        dry_run=False,
        embed_model="r5-fp",
    )
    assert len(llm_calls_b) == 1
    assert "Materialize-V1" in llm_calls_b[0]
    assert res_b["reprocessed_qa_ids"] == [qa_pending2]
    assert res_b["new_last_qa_id"] == qa_after2

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT claim_text FROM public.topic_claims WHERE status = 'active' AND claim_text LIKE %s",
            ("%Materialize-V1%",),
        )
        assert cur.fetchone() is not None
        cur.execute(
            "SELECT last_qa_id, reprocess_qa_ids FROM public.topic_v2_state WHERE state_key = 'default'"
        )
        lqa2, rids2 = cur.fetchone()
        assert int(lqa2) == qa_after2
        assert list(rids2) == []


def test_pg_pr72_multihop_supersedes_kind_and_dead_letter_and_degraded_recall(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    """PG16 integration test for PR #72 backlog hardening:
    1) Same-batch multi-hop A -> B -> C preserves SupersededClaim.kind in PG topic_claims
       and records explicit 'supersedes' links for every hop in topic_claim_evidence.
    2) Deterministic poison QA is quarantined into PG topic_v2_state.dead_letter_qa_ids after
       max_qa_failures=3, unblocking subsequent valid QAs.
    3) Degraded recall hydration falls back to local topic_v2_dossiers.json when PG fails.
    """
    from v3core.topic_v2 import fetch_pg_superseded_qa_ids

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()

    data_dir = tmp_path / "pr72_pg"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "topic_v2_state.json").write_text(
        json.dumps({"last_qa_id": 0, "baseline_initialized": True}),
        encoding="utf-8",
    )

    t0 = datetime.now(timezone.utc) - timedelta(minutes=10)
    qa_a = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}pr72_a",
        session_id="sess_pr72",
        turn_id=1,
        question="缓存约束是什么？",
        answer="初期规则：只用 Memcached-V1。",
        ts=t0,
    )
    qa_b = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}pr72_b",
        session_id="sess_pr72",
        turn_id=2,
        question="改为使用 Redis-V6。",
        answer="已记录。",
        ts=t0 + timedelta(minutes=1),
    )
    qa_c = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}pr72_c",
        session_id="sess_pr72",
        turn_id=3,
        question="最终升级为 Valkey-V8。",
        answer="已记录。",
        ts=t0 + timedelta(minutes=2),
    )

    created_topic_id = {"tid": ""}

    def _multihop_llm(messages: list[dict[str, str]]) -> str:
        payload = json.loads(messages[-1]["content"])
        qid = int(payload["qa_id"])
        if qid == qa_a:
            return json.dumps(
                {
                    "action": "create",
                    "target_topic_id": "",
                    "topic_title": "缓存选型",
                    "update_type": "add",
                    "claim_text": "初期规则：只用 Memcached-V1。",
                    "keywords": ["Memcached-V1"],
                },
                ensure_ascii=False,
            )
        cands = payload.get("candidate_topics") or []
        tid = cands[0]["topic_id"]
        created_topic_id["tid"] = tid
        active_claims = cands[0].get("active_claims") or []
        target_cid = active_claims[0]["claim_id"] if active_claims else ""
        if qid == qa_b:
            return json.dumps(
                {
                    "action": "attach",
                    "target_topic_id": tid,
                    "topic_title": "缓存选型",
                    "update_type": "evolve",
                    "claim_text": "改为使用 Redis-V6。",
                    "replaces_claim_ids": [target_cid],
                    "replaces_text": "Memcached-V1",
                    "reason": "升级为 Redis-V6",
                    "keywords": ["Redis-V6"],
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {
                "action": "attach",
                "target_topic_id": tid,
                "topic_title": "缓存选型",
                "update_type": "evolve",
                "claim_text": "最终升级为 Valkey-V8。",
                "replaces_claim_ids": [target_cid],
                "replaces_text": "Redis-V6",
                "reason": "升级为 Valkey-V8",
                "keywords": ["Valkey-V8"],
            },
            ensure_ascii=False,
        )

    res1 = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_multihop_llm,
        state_dir=data_dir,
        dry_run=False,
        embed_model="pr72-fp",
        backfill_history=True,
    )
    assert res1["processed_qas"] == 3
    assert res1["superseded_claims"] == 2
    assert res1["new_last_qa_id"] == qa_c

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT claim_id, claim_text, kind, status FROM public.topic_claims WHERE topic_id = %s",
            (created_topic_id["tid"],),
        )
        rows = cur.fetchall()
        by_text = {r[1]: (r[0], r[2], r[3]) for r in rows}
        cid_a, kind_a, st_a = by_text["初期规则：只用 Memcached-V1"]
        cid_b, kind_b, st_b = by_text["改为使用 Redis-V6"]
        cid_c, kind_c, st_c = by_text["最终升级为 Valkey-V8"]
        assert st_a == "superseded" and kind_a == "fact"
        assert st_b == "superseded" and kind_b == "decision"
        assert st_c == "active" and kind_c == "decision"

        cur.execute(
            "SELECT claim_id, qa_id FROM public.topic_claim_evidence "
            "WHERE topic_id = %s AND relation = 'supersedes'",
            (created_topic_id["tid"],),
        )
        sup_links = {(r[0], int(r[1])) for r in cur.fetchall()}
        assert (cid_a, qa_b) in sup_links
        assert (cid_b, qa_c) in sup_links

    # 2. Degraded recall fallback when PG is unreachable
    class _BrokenPg:
        def lease(self, timeout: float = 10.0):
            raise RuntimeError("pg offline")

    assert fetch_pg_superseded_qa_ids(
        _BrokenPg(), [qa_a, qa_b, qa_c], state_dir=data_dir
    ) == {qa_a, qa_b}

    # 3. Deterministic poison QA quarantined into PG topic_v2_state.dead_letter_qa_ids
    qa_poison = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}pr72_poison",
        session_id="sess_pr72",
        turn_id=4,
        question="毒丸问题",
        answer="毒丸答案",
        ts=t0 + timedelta(minutes=3),
    )
    qa_good = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}pr72_good",
        session_id="sess_pr72",
        turn_id=5,
        question="后续正常问题？",
        answer="后续正常采用 ClickHouse-V24。",
        ts=t0 + timedelta(minutes=4),
    )

    def _poison_llm(messages: list[dict[str, str]]) -> str:
        payload = json.loads(messages[-1]["content"])
        if int(payload["qa_id"]) == qa_poison:
            return "invalid-json"
        return json.dumps(
            {
                "action": "create",
                "target_topic_id": "",
                "topic_title": "分析引擎",
                "update_type": "add",
                "claim_text": "后续正常采用 ClickHouse-V24。",
                "keywords": ["ClickHouse-V24"],
            },
            ensure_ascii=False,
        )

    for _ in range(2):
        r_fail = consolidate_pg_incremental(
            pg_store,
            embed_fn=_EMBED_FN,
            llm_fn=_poison_llm,
            state_dir=data_dir,
            max_qa_failures=3,
        )
        assert r_fail["failed_qa_ids"] == [qa_poison]
        assert r_fail["new_last_qa_id"] == qa_c

    r_dl = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_poison_llm,
        state_dir=data_dir,
        max_qa_failures=3,
    )
    assert r_dl["newly_dead_lettered_qa_ids"] == [qa_poison]
    assert r_dl["new_last_qa_id"] == qa_poison

    r_good = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_poison_llm,
        state_dir=data_dir,
        max_qa_failures=3,
    )
    assert r_good["new_last_qa_id"] == qa_good
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT dead_letter_qa_ids FROM public.topic_v2_state WHERE state_key = 'default'")
        assert qa_poison in list(cur.fetchone()[0])
        cur.execute(
            "SELECT claim_text FROM public.topic_claims WHERE status = 'active' AND claim_text LIKE %s",
            ("%ClickHouse-V24%",),
        )
        assert cur.fetchone() is not None


def test_pg_dead_letter_inspect_retry_and_health_recovery(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    """PG16 integration test for v4.3.8 operational recovery:
    dead-lettered QA -> inspect & health snapshot show degraded -> retry_dead_letter_qas
    moves it to PG reprocess_qa_ids + bumps version -> healthy LLM consolidates it ->
    health snapshot returns status='ok' with dead_letter_count=0 and backlog=0.
    """
    from v3core.topic_v2 import (
        get_topic_v2_health_snapshot,
        inspect_dossiers_summary,
        retry_dead_letter_qas,
    )

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()

    data_dir = tmp_path / "dl_ops_pg"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "topic_v2_state.json").write_text(
        json.dumps({"last_qa_id": 0, "baseline_initialized": True}),
        encoding="utf-8",
    )

    qa_poison = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}ops_dl",
        session_id="sess_ops_dl",
        turn_id=1,
        question="可观测性协议用什么？",
        answer="采用 OpenTelemetry-OTLP。",
        ts=datetime.now(timezone.utc) - timedelta(minutes=2),
    )

    def _poison_llm(_messages: list[dict[str, str]]) -> str:
        return "not-json"

    for _ in range(2):
        consolidate_pg_incremental(
            pg_store,
            embed_fn=_EMBED_FN,
            llm_fn=_poison_llm,
            state_dir=data_dir,
            max_qa_failures=3,
        )
    r_dl = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_poison_llm,
        state_dir=data_dir,
        max_qa_failures=3,
    )
    assert r_dl["newly_dead_lettered_qa_ids"] == [qa_poison]

    summary = inspect_dossiers_summary(data_dir, pg=pg_store)
    assert summary["claims_store"] == "pg"
    assert summary["dead_letter_qa_ids"] == [qa_poison]

    snap_before = get_topic_v2_health_snapshot({"basePath": str(data_dir)}, pg=pg_store, state_dir=data_dir)
    assert snap_before["status"] == "degraded"
    assert snap_before["dead_letter_count"] == 1

    retry_res = retry_dead_letter_qas(pg_store, data_dir, [qa_poison])
    assert retry_res["pg_updated"] is True
    assert retry_res["retried_qa_ids"] == [qa_poison]
    assert retry_res["remaining_dead_letter_qa_ids"] == []
    assert qa_poison in retry_res["reprocess_qa_ids"]

    def _healthy_llm(_messages: list[dict[str, str]]) -> str:
        return json.dumps(
            {
                "action": "create",
                "topic_id": "",
                "title": "可观测性协议",
                "summary": "采用 OpenTelemetry-OTLP。",
                "keywords": ["OpenTelemetry-OTLP"],
                "update_type": "add",
                "claim_text": "采用 OpenTelemetry-OTLP。",
                "claim_kind": "decision",
                "replaces_claim_ids": [],
                "supersede_reason": "",
                "confidence": 0.9,
                "reason": "recovered",
            },
            ensure_ascii=False,
        )

    r_rec = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_healthy_llm,
        state_dir=data_dir,
        embed_model="ops-fp",
    )
    assert r_rec["reprocessed_qa_ids"] == [qa_poison]
    assert r_rec["dead_letter_qa_ids"] == []

    snap_after = get_topic_v2_health_snapshot({"basePath": str(data_dir)}, pg=pg_store, state_dir=data_dir)
    assert snap_after["status"] == "ok"
    assert snap_after["dead_letter_count"] == 0
    assert snap_after["backlog"] == 0


def test_pg16_topic_v2_stale_backlog_fallback_poll_and_cli_health(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    """Out-of-band PG QA triggers stale_backlog -> degraded, fallback poll wakes worker, and CLI HealthService sees it."""
    import time as _time
    import v3core
    from v3core.config_model import from_legacy_dict
    from v3core.reliability.health import HealthService
    from v3core.reliability.models import STATUS_OK, STATUS_WARN
    from v3core.topic_v2 import get_topic_v2_health_snapshot, retry_dead_letter_qas

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.topic_v2_state")
        lease.connection.commit()

    data_dir = tmp_path / "soak_wake_pg16"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg = from_legacy_dict(
        {
            "basePath": str(data_dir),
            "prefetch": {"topic_v2_mode": True},
            "storage": {"embed": {"endpoint": "http://unused", "model": "test"}},
        }
    )

    # Initialize baseline watermark cleanly on PG.
    qa_base = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}soak_base",
        session_id="sess_soak",
        turn_id=1,
        question="基线问题？",
        answer="基线答案。",
        ts=datetime.now(timezone.utc) - timedelta(hours=1),
    )
    consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=data_dir,
        dry_run=False,
        embed_model="soak-fp",
    )

    # Insert an out-of-band QA row backdated 25 minutes ago without waking any worker.
    qa_oob = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}soak_oob",
        session_id="sess_soak",
        turn_id=2,
        question="缓存穿透怎么防护？",
        answer="采用布隆过滤器 + 空值短 TTL。",
        ts=datetime.now(timezone.utc) - timedelta(minutes=25),
    )
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "UPDATE public.qa_pairs SET created_at = NOW() - INTERVAL '25 minutes' WHERE id = %s",
            (qa_oob,),
        )
        lease.connection.commit()

    snap_stale = get_topic_v2_health_snapshot(cfg, pg=pg_store, state_dir=data_dir)
    assert snap_stale["status"] == "degraded"
    assert snap_stale["stale_backlog"] is True
    assert snap_stale["backlog"] >= 1
    assert "stale_backlog" in snap_stale["degraded_reasons"]

    _real_connect = _resolve_real_connect()

    def _pg_connect(**_kw):
        return _real_connect(_TEST_DSN)

    svc = HealthService(
        base_path=data_dir,
        pg={"host": "localhost", "port": 5432, "database": "test_ci"},
        pg_connect=_pg_connect,
        config_loader=lambda **kw: cfg.to_legacy_dict(),
        allow_production_read=True,
        runtime_integrity_enabled=False,
    )
    rep_before = svc.collect()
    dm05_before = next(c for c in rep_before.checks if c.check_id == "DM05_topic_v2")
    assert dm05_before.status == STATUS_WARN
    assert rep_before.topic_v2["stale_backlog"] is True

    # Start worker with fast fallback poll and NO wake_ev.set() / _on_live_flush.
    core = v3core.V3Core.__new__(v3core.V3Core)
    core._config = cfg
    core._pg_pool = pg_pool
    core._pg = pg_store
    core._core_fenced = False
    core._initialized = True
    core._topic_v2_poll_interval_s = 0.05
    core._topic_v2_retry_base_s = 0.01
    core._notify_topic_recall_invalidation = lambda: None

    def _oob_llm(_messages: list[dict[str, str]]) -> str:
        return json.dumps(
            {
                "action": "create",
                "topic_id": "",
                "title": "缓存防护",
                "summary": "采用布隆过滤器 + 空值短 TTL。",
                "keywords": ["布隆过滤器", "缓存穿透"],
                "update_type": "add",
                "claim_text": "采用布隆过滤器 + 空值短 TTL 防护缓存穿透。",
                "claim_kind": "decision",
                "replaces_claim_ids": [],
                "supersede_reason": "",
                "confidence": 0.9,
                "reason": "fallback poll drained oob qa",
            },
            ensure_ascii=False,
        )

    core.consolidate_topics_v2 = lambda **kw: consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=_oob_llm,
        state_dir=data_dir,
        dry_run=bool(kw.get("dry_run", False)),
        batch_limit=int(kw.get("batch_limit", 20)),
        embed_model="soak-fp",
    )
    core._ensure_topic_v2_worker()
    try:
        deadline = _time.monotonic() + 5.0
        while _time.monotonic() < deadline:
            snap_cur = get_topic_v2_health_snapshot(cfg, pg=pg_store, core=core, state_dir=data_dir)
            if snap_cur["last_qa_id"] >= qa_oob and snap_cur["backlog"] == 0:
                break
            _time.sleep(0.05)
        snap_after = get_topic_v2_health_snapshot(cfg, pg=pg_store, core=core, state_dir=data_dir)
        assert snap_after["last_qa_id"] >= qa_oob
        assert snap_after["backlog"] == 0
        assert snap_after["stale_backlog"] is False
        assert snap_after["status"] == "ok"

        rep_after = svc.collect()
        dm05_after = next(c for c in rep_after.checks if c.check_id == "DM05_topic_v2")
        assert dm05_after.status == STATUS_OK
        assert rep_after.topic_v2["status"] == "ok"
        assert rep_after.topic_v2["backlog"] == 0

        # External CLI dead-letter retry (core=None) is also picked up by the running worker's fallback poll.
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute(
                "UPDATE public.topic_v2_state SET dead_letter_qa_ids = %s::jsonb WHERE state_key = 'default'",
                (json.dumps([qa_oob]),),
            )
            lease.connection.commit()
        state_file = data_dir / "topic_v2_state.json"
        st_raw = json.loads(state_file.read_text(encoding="utf-8"))
        st_raw["dead_letter_qa_ids"] = [qa_oob]
        state_file.write_text(json.dumps(st_raw), encoding="utf-8")

        retry_ext = retry_dead_letter_qas(pg_store, data_dir, [qa_oob], core=None)
        assert retry_ext["retried_qa_ids"] == [qa_oob]
        assert retry_ext["worker_woken"] is False

        deadline_dl = _time.monotonic() + 5.0
        while _time.monotonic() < deadline_dl:
            snap_dl = get_topic_v2_health_snapshot(cfg, pg=pg_store, core=core, state_dir=data_dir)
            if not snap_dl["reprocess_qa_ids"] and not snap_dl["dead_letter_qa_ids"]:
                break
            _time.sleep(0.05)
        snap_dl_after = get_topic_v2_health_snapshot(cfg, pg=pg_store, core=core, state_dir=data_dir)
        assert snap_dl_after["reprocess_qa_ids"] == []
        assert snap_dl_after["dead_letter_qa_ids"] == []
    finally:
        core._stop_topic_v2_worker(timeout=1.0)


def test_pg16_phase2_m03_topic_v2_correct_and_delivery_vector(
    pg_pool: PgPool,
    pg_store: PgEmbedStore,
    pg_cleanup_registry: _PgCleanupRegistry,
    tmp_path: Path,
    monkeypatch,
):
    """PG16 integration test for Phase 2:
    1) M03 derived_invalidation discovers & suppresses Topic V2 topics via topic_claim_evidence;
    2) v3_topic_correct executes create/edit/correct_claim/merge/delete against real PG16;
    3) assistant_deliveries persists embeddings and vector_delivery_candidates recalls them.
    """
    from v3core import derived_invalidation as di, derived_suppression as ds
    from v3core.active_memory_store import ActiveMemoryWriter, REQUIRED_CORRECTION_AUTHORITY
    from v3core.assistant_delivery import DeliveryGroup, vector_delivery_candidates, write_delivery
    from v3core.embed_failures import EmbedOutcome, EmbedOutcomeStatus
    from v3core.tools.topic_correct import handle_v3_topic_correct
    from v3core.topic_v2 import ensure_topic_v2_baseline_watermark

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.topic_entries")
        cur.execute("DELETE FROM public.topic_v2_state")
        cur.execute("DELETE FROM public.derived_memory_invalidations")
        cur.execute("DELETE FROM public.memory_relations")
        cur.execute("DELETE FROM public.explicit_memories")
        cur.execute("DELETE FROM public.assistant_deliveries WHERE host = %s", ("p2_host",))
        lease.connection.commit()

    pg_cleanup_registry.track_delivery(host="p2_host")
    try:
        data_dir = tmp_path / "phase2_pg16"
        data_dir.mkdir(parents=True, exist_ok=True)
        ensure_topic_v2_baseline_watermark(pg_store, state_dir=data_dir)

        qa_src = _insert_qa(
            pg_pool,
            source_id=f"{_QA_PREFIX}p2_m03",
            session_id="sess_p2",
            turn_id=1,
            question="缓存后端用什么？",
            answer="主库旁路缓存采用 Memcached。",
            ts=datetime.now(timezone.utc) - timedelta(minutes=5),
        )

        def _p2_llm(_messages: list[dict[str, str]]) -> str:
            return json.dumps(
                {
                    "action": "create",
                    "topic_id": "",
                    "topic_title": "缓存后端选型",
                    "title": "缓存后端选型",
                    "summary": "旁路缓存采用 Memcached。",
                    "keywords": ["Memcached", "缓存"],
                    "update_type": "add",
                    "claim_text": "主库旁路缓存采用 Memcached。",
                    "claim_kind": "decision",
                    "replaces_claim_ids": [],
                    "supersede_reason": "",
                    "confidence": 0.95,
                    "reason": "phase2 seed",
                },
                ensure_ascii=False,
            )

        res_tv2 = consolidate_pg_incremental(
            pg_store, embed_fn=_EMBED_FN, llm_fn=_p2_llm, state_dir=data_dir, embed_model="p2-fp"
        )
        assert res_tv2["created_topics"] == 1

        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute("SELECT DISTINCT topic_id FROM public.topic_claim_evidence WHERE qa_id = %s", (qa_src,))
            tv2_tid = cur.fetchone()[0]
        pg_cleanup_registry.track_topic(tv2_tid)

        # 1) M03 correction referencing source_qa_id invalidates tv2_tid via topic_claim_evidence.
        writer = ActiveMemoryWriter(pool=pg_pool, embed_cfg=None)
        old_m = writer.create(
            category="tech",
            title="旧缓存",
            content="使用 Memcached",
            provenance={"source_qa_id": str(qa_src)},
        )
        pg_cleanup_registry.track_memory(old_m.memory_id)
        assert old_m.success is True
        corr = writer.correct(
            old_m.memory_id,
            "改用 Redis Cluster",
            correction_reason="需要持久化与分片",
            authority=REQUIRED_CORRECTION_AUTHORITY,
        )
        pg_cleanup_registry.track_memory(corr.get("new_memory_id"))
        pg_cleanup_registry.track_correction((corr.get("relation") or {}).get("correction_id"))
        assert corr["success"] is True
        assert corr["derived_propagation"] == di.DERIVED_PROPAGATION_APPLIED
        assert tv2_tid in corr["derived_receipt"]["derived"]["topic"]
        prop = di.propagate_correction(pg_pool, correction_id=corr["relation"]["correction_id"])
        assert prop["success"] is True
        assert prop["status"] == di.PROPAGATION_DEDUPLICATED
        assert tv2_tid in prop["derived"]["topic"]
        assert ds.read_suppression(pg_pool, "topic").suppresses(tv2_tid) is True

        # 2) v3_topic_correct on PG16: correct_claim, edit, create, merge, delete.
        cfg_dict = {"basePath": str(data_dir)}
        r_cc = json.loads(handle_v3_topic_correct(
            {
                "action": "correct_claim",
                "topic_id": tv2_tid,
                "old_claim_text": "Memcached",
                "new_claim_text": "主库旁路缓存已改用 Redis Cluster。",
                "reason": "M02 人工纠偏",
            },
            pool=pg_pool, effective_config=cfg_dict, embed_fn=_EMBED_FN, embed_model="p2-fp", runtime_context=True,
        ))
        assert r_cc["success"] is True and r_cc["engine"] == "pg_topic_v2"
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute("SELECT status FROM public.topic_claims WHERE claim_id = %s", (r_cc["superseded_claim_id"],))
            assert cur.fetchone()[0] == "superseded"
            cur.execute("SELECT status FROM public.topic_claims WHERE claim_id = %s", (r_cc["new_claim_id"],))
            assert cur.fetchone()[0] == "active"

        r_ed = json.loads(handle_v3_topic_correct(
            {"action": "edit", "topic_id": tv2_tid, "field": "summary", "new_content": "旁路缓存已切换 Redis Cluster"},
            pool=pg_pool, effective_config=cfg_dict, embed_fn=_EMBED_FN, embed_model="p2-fp", runtime_context=True,
        ))
        assert r_ed["success"] is True
        r_ae = json.loads(handle_v3_topic_correct(
            {
                "action": "add_entry",
                "topic_id": tv2_tid,
                "entry": {"question": "分片数量？", "answer": "3 主 3 从", "source": "sess_p2"},
            },
            pool=pg_pool, effective_config=cfg_dict, embed_fn=_EMBED_FN, embed_model="p2-fp", runtime_context=True,
        ))
        assert r_ae["success"] is True

        r_cr2 = json.loads(handle_v3_topic_correct(
            {"action": "create", "title": "旧方案归档", "summary": "旧缓存笔记", "body": "早期评估记录"},
            pool=pg_pool, effective_config=cfg_dict, embed_fn=_EMBED_FN, embed_model="p2-fp", runtime_context=True,
        ))
        pg_cleanup_registry.track_topic(r_cr2.get("topic_id"))
        assert r_cr2["success"] is True
        tid2 = r_cr2["topic_id"]
        r_mg = json.loads(handle_v3_topic_correct(
            {"action": "merge", "topic_id": tv2_tid, "source_topic_id": tid2},
            pool=pg_pool, effective_config=cfg_dict, embed_fn=_EMBED_FN, embed_model="p2-fp", runtime_context=True,
        ))
        assert r_mg["success"] is True
        r_dl = json.loads(handle_v3_topic_correct(
            {"action": "delete", "topic_id": tv2_tid},
            pool=pg_pool, effective_config=cfg_dict, runtime_context=True,
        ))
        assert r_dl["success"] is True

        # 3) assistant_deliveries vector write & vector_delivery_candidates recall on PG16.
        vec_1024 = _EMBED_FN("cron check")
        monkeypatch.setattr(
            "v3core.embed_failures.embed_for_write",
            lambda *a, **kw: EmbedOutcome(
                status=EmbedOutcomeStatus.OK, vector=vec_1024, error_class="", retryable=False, marker_recorded=False
            ),
        )
        dg = DeliveryGroup(
            trigger_event_id="ev_p2_1",
            trigger_kind="ASYNC_BOUNDARY",
            host="p2_host",
            session_id="sess_p2",
            event_ids=["msg_p2_1"],
            segments=[("msg_p2_1", "夜间巡检确认 Redis 集群健康")],
            content="夜间巡检确认 Redis 集群健康",
        )
        pg_cleanup_registry.track_delivery(host=dg.host, source_id=dg.source_id)
        assert write_delivery(
            pg_store, dg, strict=True, embed_cfg={"endpoint": "http://u", "model": "m", "_fingerprint": "p2-fp"}
        ) is True
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            emb_str = "[" + ",".join(str(x) for x in vec_1024) + "]"
            hits = vector_delivery_candidates(cur, emb_str, limit=5, min_cosine=0.5)
            assert any(h["source_id"] == dg.source_id for h in hits)
    finally:
        _cleanup_pg_rows(pg_pool, registry=pg_cleanup_registry)


def test_pg16_v441_delivery_backfill_and_health_visibility(
    pg_pool: PgPool,
    pg_store: PgEmbedStore,
    pg_cleanup_registry: _PgCleanupRegistry,
    tmp_path: Path,
    monkeypatch,
):
    """PG16 integration test for v4.4.1:
    1) HealthService (DM06_assistant_deliveries) & v3_health detect missing delivery embeddings;
    2) backfill_delivery_embeddings(apply=False) is read-only; apply=True backfills NULL vectors;
    3) Both health checks flip to ok and vector_delivery_candidates recalls the backfilled row.
    """
    from v3core.assistant_delivery import (
        DeliveryGroup,
        backfill_delivery_embeddings,
        vector_delivery_candidates,
        write_delivery,
    )
    from v3core.embed_failures import EmbedOutcome, EmbedOutcomeStatus
    from v3core.reliability.health import HealthService
    from v3core.reliability.models import STATUS_OK, STATUS_WARN
    from v3core.tools.health import handle_v3_health

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.assistant_deliveries")
        lease.connection.commit()

    pg_cleanup_registry.track_delivery(host="p441_host")
    try:
        dg = DeliveryGroup(
            trigger_event_id="ev_441_1",
            trigger_kind="ASYNC_BOUNDARY",
            host="p441_host",
            session_id="sess_441",
            event_ids=["msg_441_1"],
            segments=[("msg_441_1", "历史备份文件 gzip 完整性校验通过")],
            content="历史备份文件 gzip 完整性校验通过",
        )
        pg_cleanup_registry.track_delivery(host=dg.host, source_id=dg.source_id)
        # Persist WITHOUT embedding (simulating pre-4.4.0 historical NULL delivery row)
        assert write_delivery(pg_store, dg, strict=True, embed_cfg=None) is True

        from v3core.embedding import safe_embed_cfg
        cfg_dict = _default_pg_dict_config(tmp_path)
        ecfg = safe_embed_cfg(cfg_dict)
        fp_expected = ecfg["_fingerprint"]
        hs = HealthService(
            base_path=tmp_path,
            pg=cfg_dict["storage"]["pg"],
            pg_connect=_REAL_CONNECT,
            allow_production_read=True,
            config_loader=lambda **kw: cfg_dict,
            runtime_integrity_enabled=False,
        )
        rep1 = hs.collect()
        dm06_1 = next(c for c in rep1.checks if c.check_id == "DM06_assistant_deliveries")
        assert dm06_1.status == STATUS_WARN
        assert dm06_1.evidence["missing_embedding"] >= 1

        vh1 = json.loads(handle_v3_health({}, pool=pg_pool, pg=pg_store, effective_config=cfg_dict))
        assert vh1["checks"]["assistant_deliveries"]["status"] == "degraded"
        assert vh1["checks"]["assistant_deliveries"]["missing_embedding"] >= 1

        vec_1024 = _EMBED_FN("gzip 完整性校验")
        monkeypatch.setattr(
            "v3core.embed_failures.embed_for_write",
            lambda *a, **kw: EmbedOutcome(
                status=EmbedOutcomeStatus.OK,
                vector=vec_1024,
                error_class="",
                retryable=False,
                marker_recorded=False,
                model_fingerprint=fp_expected,
            ),
        )

        dry = backfill_delivery_embeddings(pg_store, ecfg, apply=False)
        assert dry["selected"] >= 1 and dry["repaired"] == 0

        applied = backfill_delivery_embeddings(pg_store, ecfg, apply=True)
        assert applied["repaired"] >= 1

        rep2 = hs.collect()
        dm06_2 = next(c for c in rep2.checks if c.check_id == "DM06_assistant_deliveries")
        assert dm06_2.status == STATUS_OK
        assert dm06_2.evidence["missing_embedding"] == 0

        vh2 = json.loads(handle_v3_health({}, pool=pg_pool, pg=pg_store, effective_config=cfg_dict))
        assert vh2["checks"]["assistant_deliveries"]["status"] == "ok"
        assert vh2["checks"]["assistant_deliveries"]["missing_embedding"] == 0

        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            hits = vector_delivery_candidates(cur, _vec_literal(vec_1024), limit=5, min_cosine=0.5)
            assert any(h["source_id"] == dg.source_id for h in hits)
    finally:
        _cleanup_pg_rows(pg_pool, registry=pg_cleanup_registry)


def test_pg16_phase3a_m04_interval_and_topic_claims_effective_at(
    pg_pool: PgPool,
    pg_cleanup_registry: _PgCleanupRegistry,
    tmp_path: Path,
):
    """PG16 integration test for Phase 3A (v4.5.0):
    1) M04-2 interval query (from_ts/to_ts) across explicit memory A->B->C with effective_at;
    2) Topic V2 public.topic_claims.effective_at persisted via v3_topic_correct and queried via
       v3_get(target='topic_timeline', as_of/from_ts/to_ts, basis='effective').
    """
    from v3core.active_memory_store import ActiveMemoryReader, ActiveMemoryWriter, REQUIRED_CORRECTION_AUTHORITY
    from v3core.tools.api_get import handle_v3_get
    from v3core.tools.topic_correct import handle_v3_topic_correct

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.derived_memory_invalidations")
        cur.execute("DELETE FROM public.memory_relations")
        cur.execute("DELETE FROM public.explicit_memories")
        lease.connection.commit()

    try:
        # 1) M04-2 interval query on real PG16
        writer = ActiveMemoryWriter(pool=pg_pool, embed_cfg=None)
        m_a = writer.create(category="arch", title="队列v1", content="采用 RabbitMQ")
        pg_cleanup_registry.track_memory(m_a.memory_id)
        assert m_a.success is True
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute(
                "UPDATE public.explicit_memories SET created_at = %s WHERE memory_id = %s",
                ("2026-05-01T00:00:00+00:00", m_a.memory_id),
            )
            lease.connection.commit()
        t_eff_ab = "2026-06-01T00:00:00+00:00"
        t_eff_bc = "2026-07-01T00:00:00+00:00"
        c_ab = writer.correct(
            m_a.memory_id,
            "改用 Kafka",
            effective_at=t_eff_ab,
            authority=REQUIRED_CORRECTION_AUTHORITY,
        )
        pg_cleanup_registry.track_memory(c_ab.get("new_memory_id"))
        pg_cleanup_registry.track_correction((c_ab.get("relation") or {}).get("correction_id"))
        assert c_ab["success"] is True
        c_bc = writer.correct(
            c_ab["new_memory_id"],
            "改用 NATS JetStream",
            effective_at=t_eff_bc,
            authority=REQUIRED_CORRECTION_AUTHORITY,
        )
        pg_cleanup_registry.track_memory(c_bc.get("new_memory_id"))
        pg_cleanup_registry.track_correction((c_bc.get("relation") or {}).get("correction_id"))
        assert c_bc["success"] is True

        cfg_dict = {"basePath": str(tmp_path)}
        iv_res = json.loads(handle_v3_get(
            {
                "target": "memory",
                "memory_id": m_a.memory_id,
                "from_ts": "2026-05-15T00:00:00+00:00",
                "to_ts": "2026-07-15T00:00:00+00:00",
                "basis": "effective",
            },
            pool=pg_pool, effective_config=cfg_dict, runtime_context=True,
        ))
        assert iv_res["success"] is True
        assert iv_res["final_memory_id"] == c_bc["new_memory_id"]
        assert len(iv_res["transitions"]) == 2
        assert [s["memory_id"] for s in iv_res["segments"]] == [
            m_a.memory_id, c_ab["new_memory_id"], c_bc["new_memory_id"]
        ]

        # 2) Topic V2 claim effective_at persistence + topic_timeline query on real PG16
        r_cr = json.loads(handle_v3_topic_correct(
            {
                "action": "create",
                "title": "相位3时序测试",
                "summary": "初始使用 SQLite",
                "body": "初始使用 SQLite 存储",
                "effective_at": "2026-05-01T00:00:00+00:00",
            },
            pool=pg_pool, effective_config=cfg_dict, embed_fn=_EMBED_FN, embed_model="p3-fp", runtime_context=True,
        ))
        pg_cleanup_registry.track_topic(r_cr.get("topic_id"))
        assert r_cr["success"] is True
        tid = r_cr["topic_id"]

        r_cc = json.loads(handle_v3_topic_correct(
            {
                "action": "correct_claim",
                "topic_id": tid,
                "old_claim_text": "SQLite",
                "new_claim_text": "生产切换 PostgreSQL 16",
                "reason": "并发扩展",
                "effective_at": "2026-06-15T00:00:00+00:00",
            },
            pool=pg_pool, effective_config=cfg_dict, embed_fn=_EMBED_FN, embed_model="p3-fp", runtime_context=True,
        ))
        assert r_cc["success"] is True

        tl_may = json.loads(handle_v3_get(
            {
                "target": "topic_timeline",
                "topic_id": tid,
                "as_of": "2026-05-20T00:00:00+00:00",
                "basis": "effective",
            },
            pool=pg_pool, effective_config=cfg_dict, runtime_context=True,
        ))
        assert tl_may["success"] is True
        assert [c["claim_id"] for c in tl_may["active_at_as_of"]] == [r_cc["superseded_claim_id"]]
        assert [c["claim_id"] for c in tl_may["future_claims"]] == [r_cc["new_claim_id"]]

        tl_iv = json.loads(handle_v3_get(
            {
                "target": "topic_timeline",
                "topic_id": tid,
                "from_ts": "2026-05-01T00:00:00+00:00",
                "to_ts": "2026-06-30T00:00:00+00:00",
                "basis": "effective",
            },
            pool=pg_pool, effective_config=cfg_dict, runtime_context=True,
        ))
        assert tl_iv["success"] is True
        assert len(tl_iv["claims_in_interval"]) == 2
        assert any(ev["event"] == "claim_superseded" for ev in tl_iv["events"])
    finally:
        _cleanup_pg_rows(pg_pool, registry=pg_cleanup_registry)


def test_pg16_phase3b_session_checkpoints_and_crl_hooks(
    pg_pool: PgPool,
    pg_cleanup_registry: _PgCleanupRegistry,
    tmp_path: Path,
):
    """PG16 integration test for Phase 3B (v4.6.0):
    1) public.session_checkpoints write/read + parent handoff + MemoryInjector injection;
    2) V3Core.observe_tool_result CRL recall against real PG16-backed V3Core.
    """
    from v3core import V3Core
    from v3core.config_model import V3Config
    from v3core.injector import MemoryInjector

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.session_checkpoints")
        lease.connection.commit()

    pg_cleanup_registry.track_checkpoint(session_id="pg_sess_1")
    pg_cleanup_registry.track_checkpoint(session_id="pg_sess_2")
    try:
        cfg = V3Config(mode="local", base_path=str(tmp_path), pg=None)
        core = V3Core(effective_config=cfg, pg_pool=pg_pool)
        core.prefetch = lambda q, limit=5, deadline=None: [
            {"source_id": "qa_pg_1", "title": "PG16 迁移", "content": "使用 session_checkpoints 表持久化任务断点", "kind": "qa", "score": 0.95}
        ]

        saved = core.save_session_checkpoint(
            "pg_sess_1",
            goal="在 PG16 上验证长任务断点",
            summary="已应用 session_checkpoints DDL",
            decisions=["使用 jsonb 字段存储列表"],
            next_steps=["验证 MemoryInjector 跨会话续接"],
            trigger="pre_compress",
        )
        pg_cleanup_registry.track_checkpoint(checkpoint_id=saved.get("checkpoint_id"), session_id="pg_sess_1")
        assert saved["success"] is True
        assert saved["pg_saved"] is True

        core.switch_session("pg_sess_2", parent_session_id="pg_sess_1")
        inj = MemoryInjector(core)
        inj._get_identity = lambda ctx=None: ""
        inj._get_situation = lambda ctx=None: ""
        inj._format_first_round_block = lambda sid, **kw: ("", [])
        inj._get_recall = lambda q, **kw: ""
        block = inj.build_context("继续任务", session_id="pg_sess_2")
        assert "[任务检查点恢复]" in block
        assert "在 PG16 上验证长任务断点" in block

        dec = core.observe_tool_result(
            "psql",
            "ERROR: session_checkpoints 迁移冲突，需要核对",
            session_id="pg_sess_2",
            turn_id="t1",
            is_error=True,
        )
        assert dec["triggered"] is True
        assert "[CRL 主动回忆 | HYPOTHESIS_CONFLICT]" in dec["block"]
    finally:
        _cleanup_pg_rows(pg_pool, registry=pg_cleanup_registry)


def test_pg16_phase4_shared_brain_and_configurable_dim(
    pg_pool: PgPool,
    pg_cleanup_registry: _PgCleanupRegistry,
    tmp_path: Path,
):
    """PG16 integration test for Phase 4 (v4.7.0):
    1) pg_advisory_lock acquisition & release;
    2) Scoped explicit_memories write, cross-agent SCOPE_OWNERSHIP_CONFLICT refusal,
       and ReadContext read filtering;
    3) session_checkpoints scope='project' cross-body handoff;
    4) Rendered VECTOR(768) + IVFFlat DDL execution in an isolated PG schema.
    """
    from v3core.active_memory_store import (
        ActiveMemoryReader,
        ActiveMemoryWriter,
        REQUIRED_CORRECTION_AUTHORITY,
    )
    from v3core.memory_scope import ERR_SCOPE_OWNERSHIP_CONFLICT, ReadContext, pg_advisory_lock
    from v3core.session_checkpoint import SessionCheckpoint, load_latest_checkpoint, save_checkpoint
    from v3core.vector_dim import render_ddl_for_vector_dim

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.session_checkpoints")
        cur.execute("DELETE FROM public.memory_relations")
        cur.execute("DELETE FROM public.explicit_memories")
        lease.connection.commit()

    pg_cleanup_registry.track_checkpoint(checkpoint_id="cp_pg4_proj", session_id="hermes-win-1")
    pg_cleanup_registry.track_schema("phase4_dim768")
    try:
        # 1) Advisory lock
        with pg_advisory_lock(pg_pool, "v3core:phase4:test") as acquired:
            assert acquired is True

        # 2) Scoped explicit_memories + ownership guard + read filtering
        writer = ActiveMemoryWriter(pool=pg_pool, embed_cfg=None)
        m_agent = writer.create(
            category="note",
            title="AgentA 私有路径",
            content="只在 agent-a 可见的本地工作路径",
            provenance={"scope": "agent", "agent_id": "agent-a"},
        )
        pg_cleanup_registry.track_memory(m_agent.memory_id)
        m_global = writer.create(
            category="arch",
            title="全局共享契约",
            content="所有 body 共享的全局架构规范",
            provenance={"scope": "global"},
        )
        pg_cleanup_registry.track_memory(m_global.memory_id)
        assert m_agent.success is True and m_global.success is True

        denied = writer.correct(
            m_agent.memory_id,
            "AgentB 试图覆盖",
            authority=REQUIRED_CORRECTION_AUTHORITY,
            actor_agent_id="agent-b",
        )
        assert denied["success"] is False
        assert denied["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

        reader = ActiveMemoryReader(pool=pg_pool)
        hits_a = reader.search_keyword("路径", read_context=ReadContext(agent_id="agent-a"))
        hits_b = reader.search_keyword("路径", read_context=ReadContext(agent_id="agent-b"))
        assert any(h["memory_id"] == m_agent.memory_id for h in hits_a)
        assert not any(h["memory_id"] == m_agent.memory_id for h in hits_b)
        accepted = writer.correct(
            m_agent.memory_id, "修订后的私有工作路径", authority=REQUIRED_CORRECTION_AUTHORITY,
            actor_agent_id="agent-a",
        )
        pg_cleanup_registry.track_memory(accepted.get("new_memory_id"))
        pg_cleanup_registry.track_correction((accepted.get("relation") or {}).get("correction_id"))
        assert accepted["success"], accepted
        assert reader.search_keyword("修订后的私有工作路径", read_context=ReadContext(agent_id="agent-a"))
        assert not reader.search_keyword("修订后的私有工作路径", read_context=ReadContext(agent_id="agent-b"))

        # 3) Project-scoped checkpoint cross-body handoff on real PG16
        cp = SessionCheckpoint(
            checkpoint_id="cp_pg4_proj",
            session_id="hermes-win-1",
            agent_id="hermes-win",
            project_id="proj-alpha",
            scope="project",
            goal="PG16 跨 body 接力",
            summary="已完成前半段",
        )
        save_res = save_checkpoint(cp, pg=pg_pool, state_dir=tmp_path)
        assert save_res["pg_saved"] is True
        loaded = load_latest_checkpoint("pi-mac-2", pg=pg_pool, project_id="proj-alpha")
        assert loaded is not None and loaded.checkpoint_id == "cp_pg4_proj"

        # 4) Non-1024 VECTOR(768) + IVFFlat DDL in isolated temporary schema
        base_ddl = (
            "CREATE TABLE IF NOT EXISTS phase4_dim768.explicit_memories ("
            "memory_id TEXT PRIMARY KEY, embedding public.VECTOR(1024)"
            ");"
            "CREATE INDEX IF NOT EXISTS em_768_ivf "
            "ON phase4_dim768.explicit_memories USING ivfflat (embedding public.vector_cosine_ops) WITH (lists = 10);"
        )
        ddl_768 = render_ddl_for_vector_dim(base_ddl, 768)
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute("CREATE SCHEMA IF NOT EXISTS phase4_dim768")
            cur.execute(ddl_768)
            cur.execute(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'phase4_dim768.explicit_memories'::regclass AND attname = 'embedding'"
            )
            assert cur.fetchone()[0] == "vector(768)"
            cur.execute("DROP SCHEMA phase4_dim768 CASCADE")
            lease.connection.commit()
    finally:
        _cleanup_pg_rows(pg_pool, registry=pg_cleanup_registry)


def test_pg_create_deduplicates_only_within_the_same_owner(pg_pool: PgPool):
    from v3core.active_memory_store import (
        ActiveMemoryReader, ActiveMemoryWriter, REQUIRED_CORRECTION_AUTHORITY, derive_memory_id,
    )
    from v3core.memory_scope import ERR_SCOPE_OWNERSHIP_CONFLICT, ReadContext

    writer = ActiveMemoryWriter(pool=pg_pool, embed_cfg=None)
    title = "tv2ScopedCreateIdentity"
    payload = ("note", title, "same text")
    project = {"scope": "project", "project_id": "alpha"}
    other = {**project, "project_id": "beta"}

    def visible(project_id):
        reader = ActiveMemoryReader(pool=pg_pool)
        ctx = ReadContext(project_id=project_id, include_scopes=("project",))
        return [r["memory_id"] for r in reader.search_keyword(title, read_context=ctx)]

    try:
        a = writer.create(*payload, provenance=project)
        b = writer.create(*payload, provenance=other)
        assert a.success and b.success and a.memory_id != b.memory_id
        retry = writer.create(*payload, provenance={
            "scope": " PROJECT ", "project_id": " alpha ", "host": "other", "session_id": "new",
        })
        assert retry.status == "DEDUPLICATED" and retry.memory_id == a.memory_id
        assert visible("alpha") == [a.memory_id]
        assert visible("beta") == [b.memory_id]
        for key in ("source_id", "memory_id"):
            conflict = writer.create(*payload, provenance=other, **{key: a.memory_id})
            assert not conflict.success and not conflict.durable and conflict.record is None
            assert conflict.error == ERR_SCOPE_OWNERSHIP_CONFLICT

        global_row = writer.create(*payload)
        assert global_row.success and global_row.memory_id == derive_memory_id(*payload, [])
        assert writer.create(*payload, provenance={"scope": "global"}).status == "DEDUPLICATED"
        ids = {a.memory_id, b.memory_id, global_row.memory_id}
        for scope in ("agent", "session"):
            for owner in ("alpha", "beta"):
                prov = {"scope": scope, f"{scope}_id": owner}
                row = writer.create(*payload, provenance=prov)
                assert row.success and row.memory_id not in ids
                ids.add(row.memory_id)
                assert writer.create(*payload, provenance=prov).status == "DEDUPLICATED"

        # Before scoped IDs an existing project could occupy the global hash.
        old = ("note", title, "legacy")
        legacy_id = derive_memory_id(*old, [])
        assert writer.create(*old, memory_id=legacy_id, provenance=project).success
        retry = writer.create(*old, provenance=project)
        assert retry.memory_id == legacy_id and retry.status == "DEDUPLICATED"
        new_global = writer.create(*old)
        assert new_global.success and new_global.memory_id != legacy_id
        assert writer.create(*old).status == "DEDUPLICATED"
        new_beta = writer.create(*old, provenance=other)
        assert new_beta.success and new_beta.memory_id not in (legacy_id, new_global.memory_id)

        correction = writer.correct(
            a.memory_id, "alpha update", authority=REQUIRED_CORRECTION_AUTHORITY,
            actor_project_id="alpha",
        )
        assert correction["success"], correction
        reader = ActiveMemoryReader(pool=pg_pool)
        assert reader.read_version(a.memory_id, mode="history")["requested"]["content"] == payload[2]
        assert reader.read_version(a.memory_id)["memory"]["content"] == "alpha update"
        assert reader.read_version(b.memory_id)["memory"]["content"] == payload[2]
        assert set(visible("alpha")) == {correction["new_memory_id"], legacy_id}
        assert set(visible("beta")) == {b.memory_id, new_beta.memory_id}
    finally:
        with pg_pool.lease() as lease:
            with lease.connection.cursor() as cur:
                cur.execute("""
                    DELETE FROM public.memory_relations WHERE from_memory_id IN
                    (SELECT memory_id FROM public.explicit_memories WHERE title = %s)
                """, (title,))
                cur.execute("DELETE FROM public.explicit_memories WHERE title = %s", (title,))
            lease.connection.commit()


def test_pg_scoped_prefetch_filters_before_ranking_and_outbound_http(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path, monkeypatch,
):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    from v3core.active_memory_store import ActiveMemoryReader
    from v3core.memory_scope import ReadContext
    from v3core.serve import build_handler

    query = "scoperecalltoken"
    passage = "正文" * 750 + "ANSWER_AFTER_1200"
    prefix = "tv2_recall_scope_"
    target_vector = [1.0] + [0.0] * 1023
    project_a_vector = _vec_literal([0.8, 0.6] + [0.0] * 1022)
    ts = datetime.now(timezone.utc)
    requests_seen = []

    class Reranker(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests_seen.append(request)
            response = {"results": [
                {"index": i, "relevance_score": 0.9}
                for i in range(len(request["documents"]))
            ]}
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    def post(port, path, body):
        req = Request(f"http://127.0.0.1:{port}/{path}", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=5) as reply:
            return json.load(reply)

    with pg_pool.lease() as lease:
        with lease.connection.cursor() as cur:
            for project, count, vector, created_at in (
                ("project_a", 6, project_a_vector, ts - timedelta(days=1)),
                ("project_b", 45, _vec_literal(target_vector), ts),
            ):
                cur.executemany(
                    """
                    INSERT INTO public.explicit_memories
                        (memory_id, category, title, content, provenance, embedding, embed_model, created_at)
                    VALUES (%s, 'note', %s, %s, %s::jsonb, %s::vector, 'test', %s)
                    """,
                    [(f"{prefix}{project}_{i}", f"{query} {project} {i}", f"source {project} {i} {passage}",
                      json.dumps({"scope": "project", "project_id": project}), vector, created_at)
                     for i in range(count)],
                )
            cur.execute(
                """
                INSERT INTO public.explicit_memories (memory_id, category, title, content, provenance)
                VALUES (%s, 'note', %s, 'ambiguous old correction', %s::jsonb)
                """,
                (f"{prefix}legacy", query, json.dumps({"corrected_from": f"{prefix}project_b_0"})),
            )
            cur.execute(
                "INSERT INTO public.topics (topic_id, title, body) VALUES (%s, %s, %s)",
                (f"{prefix}mixed_topic", query, f"{query} mixed project_a and project_b topic"),
            )
        lease.connection.commit()
    qa_ids = [
        _insert_qa(pg_pool, source_id=f"{_QA_PREFIX}scoped_{project}", session_id=project,
                   turn_id=1, question=query, answer=f"old QA attributed to {project}", ts=ts)
        for project in ("project_a", "project_b")
    ]
    with pg_pool.lease() as lease:
        with lease.connection.cursor() as cur:
            cur.execute(
                "INSERT INTO public.topic_claims (topic_id, claim_id, claim_text) VALUES (%s, %s, %s)",
                (f"{prefix}mixed_topic", f"{prefix}mixed_claim", "mixed project evidence"),
            )
            cur.executemany(
                "INSERT INTO public.topic_claim_evidence (topic_id, claim_id, qa_id) VALUES (%s, %s, %s)",
                [(f"{prefix}mixed_topic", f"{prefix}mixed_claim", qa_id) for qa_id in qa_ids],
            )
        lease.connection.commit()

    try:
        with ThreadingHTTPServer(("127.0.0.1", 0), Reranker) as reranker:
            rerank_thread = Thread(target=reranker.serve_forever, daemon=True)
            rerank_thread.start()
            try:
                cfg = _default_pg_dict_config(tmp_path)
                cfg["body"] = {"project_id": "project_a"}
                cfg["inject"] = {"max_chars": 2000}
                cfg["storage"]["rerank"] = {
                    "endpoint": f"http://127.0.0.1:{reranker.server_port}/rerank",
                    "allowed_scopes": ["project"],
                    "top_n": 3,
                }
                config = from_legacy_dict(cfg)
                core = v3core.V3Core.__new__(v3core.V3Core)
                core.config = config
                core._pg = pg_store
                core._pg_pool = pg_pool
                core._pg_was_connected = True
                monkeypatch.setattr(v3core, "call_query_embedding", lambda *a, **kw: target_vector)

                scope = ReadContext(project_id="project_a", include_scopes=("project",))
                reader = ActiveMemoryReader(pool=pg_pool)
                assert len(reader.search_keyword(query, limit=5, read_context=scope)) == 5
                vector_hits = reader.search_vector(target_vector, limit=5, read_context=scope)
                assert len(vector_hits) == 5
                assert all(row["memory_id"].startswith(f"{prefix}project_a_") for row in vector_hits)
                assert config.rerank.to_legacy_dict()["allowed_scopes"] == ["project"]

                with ThreadingHTTPServer(("127.0.0.1", 0), build_handler(core)) as bridge:
                    bridge_thread = Thread(target=bridge.serve_forever, daemon=True)
                    bridge_thread.start()
                    try:
                        args = {"query": query, "project_id": "project_a", "limit": 2,
                                "include_scopes": ["project"]}
                        result = post(bridge.server_port, "prefetch", args)
                        assert result["ok"] and "source project_a" in result["block"]
                        assert "project_b" not in result["block"]
                        assert result["block"].count(passage) == 1
                        assert len(result["block"]) <= 2000
                        assert len(requests_seen) == 1
                        assert all(doc.startswith("source project_a ") for doc in requests_seen[0]["documents"])

                        config.rerank.allowed_scopes = ("global",)
                        local = post(bridge.server_port, "prefetch", args)
                        assert "source project_a" in local["block"]
                        assert local["block"].count(passage) == 1
                        implicit = post(bridge.server_port, "prefetch", {"query": query})
                        assert implicit["block"].count(passage) == 1
                        for name in ("v3_get", "v3_prefetch"):
                            tool = post(bridge.server_port, "tool", {"name": name, "args": {
                                "target": "prefetch", "query": query, "format": "context",
                            }})
                            block = tool["result"]
                            if name == "v3_get":
                                block = json.loads(block)["context"]
                            assert block.count(passage) == 1 and len(block) <= 2000
                        assert len(requests_seen) == 1
                        with pytest.raises(HTTPError) as denied:
                            post(bridge.server_port, "prefetch", {**args, "project_id": "project_b"})
                        assert denied.value.code == 403

                        restored = post(bridge.server_port, "tool", {"name": "v3_get", "args": {
                            "target": "prefetch", "query": query, "format": "ids", "limit": 2,
                        }})
                        scoped_ids = json.loads(restored["result"])["ids"]
                        assert len(scoped_ids) == 2
                        assert all(mid.startswith(f"{prefix}project_a_") for mid in scoped_ids)
                    finally:
                        bridge.shutdown()
                        bridge_thread.join(timeout=5)

                chain = prefetch(query, 2, config, pg=pg_store, q_emb=target_vector,
                                 fmt="chain", read_context=scope)
                assert len(chain["cards"]) == 2
                assert all(card["source_id"].startswith(f"{prefix}project_a_") for card in chain["cards"])
                compact = core.build_memory_context(query, session_id="test_scoped_recall_session")
                assert "source project_a" in compact and "project_b" not in compact
                assert compact.count(passage) == 1 and len(compact) <= 2000
                assert "ambiguous old correction" not in compact and "old QA" not in compact
            finally:
                reranker.shutdown()
                rerank_thread.join(timeout=5)
    finally:
        with pg_pool.lease() as lease:
            with lease.connection.cursor() as cur:
                cur.execute("DELETE FROM public.explicit_memories WHERE left(memory_id, %s) = %s",
                            (len(prefix), prefix))
            lease.connection.commit()


def test_pg16_v480_v490_recall_hygiene_claims_and_uncovered_e2e(
    pg_pool: PgPool, tmp_path: Path
):
    """PG16 integration test for v4.8.0 + v4.9.0:
    1) DM01/DM04 stay ok via Topic V2 freshness when last_observer_ts is stale;
    2) explicit_memories backfill repairs NULL embeddings & clears MW05;
    3) inspect_topic_hygiene reports bloat & effective_at_coverage;
    4) claim-aware recall_pool surfaces active claims & 0 superseded + fast_lane telemetry;
    5) Multi-version explicit_memories M04-2 [from_ts, to_ts] interval read;
    6) M03 propagate_correction via topic_claim_evidence suppresses Topic V2 topic;
    7) v3_topic_correct(correct_claim, effective_at) + topic_timeline(effective);
    8) benchmark_v490.run_pg_ab_benchmark on disposable PG16.
    """
    import os
    import sys
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    eval_root = str(Path(__file__).resolve().parents[1])
    if eval_root not in sys.path:
        sys.path.insert(0, eval_root)
    from eval.locomo_recall_v2.benchmark_v490 import run_pg_ab_benchmark
    from v3core import recall_pool as rp
    from v3core.active_memory_store import (
        ActiveMemoryReader,
        ActiveMemoryWriter,
        REQUIRED_CORRECTION_AUTHORITY,
    )
    from v3core.derived_invalidation import invalidated_ids, propagate_correction
    from v3core.recall_telemetry import get_recall_telemetry
    from v3core.reliability.health import HealthService, STATUS_OK, STATUS_WARN
    from v3core.tools.embedding_backfill import backfill_table
    from v3core.tools.topic_correct import handle_v3_topic_correct
    from v3core.topic_v2 import inspect_topic_hygiene, query_topic_claims_timeline

    # Seed QA row + bloated topic with active & superseded claims + NULL explicit_memory
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("DELETE FROM public.topic_claim_evidence")
        cur.execute("DELETE FROM public.topic_claims")
        cur.execute("DELETE FROM public.topics")
        cur.execute("DELETE FROM public.derived_memory_invalidations")
        cur.execute("DELETE FROM public.memory_relations")
        cur.execute("DELETE FROM public.explicit_memories")
        cur.execute("DELETE FROM public.yin_paragraphs")
        cur.execute(
            "INSERT INTO public.qa_pairs (id, source_id, session_id, question, answer) "
            "VALUES (9001, 'qa_v490_9001', 's_v490', '旧方案是什么', '旧方案是直接重连') "
            "ON CONFLICT (id) DO NOTHING"
        )
        cur.execute(
            "INSERT INTO public.topics (topic_id, title, summary, body, status, last_observer_ts, updated_at) "
            "VALUES ('t_v490_bloat', 'PgPool 连接池', '连接池治理', '旧正文：直接重连', 'active', '2020-01-01T00:00:00+00:00', NOW()) "
            "ON CONFLICT (topic_id) DO UPDATE SET last_observer_ts='2020-01-01T00:00:00+00:00', updated_at=NOW(), status='active'"
        )
        cur.execute(
            "INSERT INTO public.topic_v2_state (state_key, last_qa_id, topic_count, updated_at) "
            "VALUES ('default', 9001, 1, NOW()) "
            "ON CONFLICT (state_key) DO UPDATE SET last_qa_id=9001, updated_at=NOW()"
        )
        cur.execute(
            "INSERT INTO public.topic_claims (claim_id, topic_id, claim_text, kind, status, effective_at) "
            "VALUES "
            "('cl_v490_old', 't_v490_bloat', '直接重连单连接', 'decision', 'superseded', '2026-10-01T00:00:00+00:00'), "
            "('cl_v490_new', 't_v490_bloat', '先排空队列再重建连接池', 'decision', 'active', '2026-12-01T00:00:00+00:00') "
            "ON CONFLICT (claim_id) DO UPDATE SET claim_text=EXCLUDED.claim_text, status=EXCLUDED.status, effective_at=EXCLUDED.effective_at"
        )
        cur.execute(
            "INSERT INTO public.topic_claim_evidence (claim_id, topic_id, qa_id, relation) "
            "VALUES ('cl_v490_new', 't_v490_bloat', 9001, 'supports') "
            "ON CONFLICT DO NOTHING"
        )
        cur.execute(
            "INSERT INTO public.explicit_memories (memory_id, category, title, content, tags, status, provenance) "
            "VALUES ('mem_null_v480', 'fact', '缺失向量探针', 'PgPool 必须先排空队列', ARRAY['pg'], 'active', '{\"source_qa_id\": 9001}'::jsonb) "
            "ON CONFLICT (memory_id) DO NOTHING"
        )
        lease.connection.commit()

    # 1) DM01/DM04 stay OK via Topic V2 freshness + MW05 detects NULL explicit_memory
    try:
        with pg_pool.lease() as lease:
            svc = HealthService(base_path=tmp_path)
            checks: list = []
            sections: dict = {}
            svc._collect_derived_memory(checks, sections, conn=lease.connection, allow_pg=True)
            svc._collect_memory_write(checks, sections, conn=lease.connection, allow_pg=True)
            by_id = {c.check_id: c for c in checks}
            assert by_id["DM01_topics"].status == STATUS_OK
            assert by_id["DM04_derived_last"].status == STATUS_OK
            assert by_id["MW05_explicit_memory_embedding"].status == STATUS_WARN

            # 2) explicit_memories backfill clears MW05
            from v3core import embed_failures as ef_mod
            from v3core.embed_failures import EmbedOutcome, EmbedOutcomeStatus

            orig_efw = ef_mod.embed_for_write
            ef_mod.embed_for_write = lambda text, cfg, **kw: EmbedOutcome(
                status=EmbedOutcomeStatus.OK,
                vector=[0.01] * 1024,
                model_fingerprint="fp_pg16",
            )
            try:
                st_bf = backfill_table(
                    lease.connection,
                    "explicit_memories",
                    embed_cfg={"endpoint": "http://mock", "model": "bge-m3", "_fingerprint": "fp_pg16", "dim": 1024},
                    apply=True,
                    limit=500,
                )
                assert st_bf.repaired >= 1
            finally:
                ef_mod.embed_for_write = orig_efw

            checks2: list = []
            svc._collect_memory_write(checks2, {}, conn=lease.connection, allow_pg=True)
            assert {c.check_id: c for c in checks2}["MW05_explicit_memory_embedding"].status == STATUS_OK

        # 3) inspect_topic_hygiene
        hyg = inspect_topic_hygiene(pg_pool, bloat_claim_threshold=1)
        assert hyg["available"] is True
        assert hyg["bloated_topic_count"] >= 1
        assert hyg["effective_at_count"] >= 2

        # 4) Claim-aware recall_pool + fast_lane telemetry
        class _FakeTopicRecall:
            def match(self, query, top_k=5, query_embedding=None, deadline=None):
                return [(0.92, {"id": "t_v490_bloat", "title": "PgPool 连接池", "summary": "治理", "body": "旧正文：直接重连"})]

        get_recall_telemetry().reset()
        hits, _ = rp.recall_pool(
            "PgPool 排空队列",
            pg=pg_pool,
            q_emb=[0.1] * 1024,
            include_keyword=False,
            include_card_vector=True,
            include_topic=True,
            limit=3,
            core=SimpleNamespace(_topic_recall=_FakeTopicRecall()),
            fast_lane=True,
            telemetry_source="crl",
        )
        t_hits = [h for h in hits if h.source_id == "topic_t_v490_bloat"]
        assert len(t_hits) == 1
        assert "先排空队列再重建连接池" in t_hits[0].content
        assert "直接重连单连接" not in t_hits[0].content
        assert get_recall_telemetry().snapshot()["fast_lane_count"] == 1

        # 5) Multi-version explicit_memories + M04-2 [from_ts, to_ts] interval read
        writer = ActiveMemoryWriter(pool=pg_pool, embed_cfg=None)
        m0 = writer.create(
            category="decision",
            title="连接池策略",
            content="初始策略 v1",
            provenance={"source_qa_id": "9001"},
        )
        assert m0.success is True
        c1 = writer.correct(
            m0.memory_id,
            "修订策略 v2：先排空队列",
            authority=REQUIRED_CORRECTION_AUTHORITY,
            mode="replace",
            effective_at="2026-12-02T00:00:00+00:00",
        )
        assert c1["success"] is True
        reader = ActiveMemoryReader(pool=pg_pool)
        iv = reader.read_version(
            m0.memory_id,
            from_ts="2026-01-01T00:00:00+00:00",
            to_ts=(datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat(),
            basis="recorded",
        )
        assert iv["success"] is True
        assert len(iv["segments"]) >= 2

        # 6) M03 propagate_correction via topic_claim_evidence suppresses Topic V2 topic
        prop = propagate_correction(pg_pool, correction_id=c1["relation"]["correction_id"])
        assert prop["success"] is True
        assert "t_v490_bloat" in invalidated_ids(pg_pool, "topic")

        # 7) v3_topic_correct(correct_claim, effective_at) + topic_timeline(effective)
        tc_res = json.loads(handle_v3_topic_correct(
            {
                "action": "correct_claim",
                "topic_id": "t_v490_bloat",
                "claim_id": "cl_v490_new",
                "new_claim_text": "先排空队列并校验健康再重建连接池",
                "reason": "补充健康校验",
                "effective_at": "2026-12-08T00:00:00+00:00",
            },
            pool=pg_pool,
            effective_config={"basePath": str(tmp_path)},
            embed_fn=_EMBED_FN,
            embed_model="p49-fp",
            runtime_context=True,
        ))
        assert tc_res["success"] is True
        tl = query_topic_claims_timeline(
            pg_pool,
            "t_v490_bloat",
            from_ts="2026-12-07T00:00:00+00:00",
            to_ts="2026-12-09T00:00:00+00:00",
            basis="effective",
            state_dir=tmp_path,
        )
        assert tl["success"] is True
        assert any("并校验健康" in str(c.get("text") or c.get("claim_text") or "") for c in tl["claims_in_interval"])

        # 8) Disposable PG16 A/B benchmark
        dsn = os.environ.get("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", "")
        if dsn:
            ab = run_pg_ab_benchmark(dsn)
            assert ab["optimized"]["stale_claim_leak_rate"] == 0.0
            assert ab["optimized"]["active_fact_recall"] >= ab["baseline"]["active_fact_recall"]

        # 9) Real PG16 cold-start warmup_recall_paths
        from v3core import V3Core
        from v3core._deadline import PrefetchDeadline
        from v3core.config_model import V3Config
        from v3core.recall_telemetry import get_recall_telemetry

        tracker = get_recall_telemetry()

        warm_pool = PgPool(
            lambda: _REAL_CONNECT(_TEST_DSN),
            max_connections=4,
            min_connections=0,
            connect_timeout=5.0,
        )
        try:
            assert warm_pool.stats()["idle"] == 0
            tracker.reset()
            warm_cfg = V3Config(mode="cloud", base_path=str(tmp_path), pg=None)
            warm_core = V3Core(effective_config=warm_cfg, pg_pool=warm_pool)
            warm_core._pg = PgEmbedStore(config=warm_cfg, pool=warm_pool)
            warm_report = warm_core.warmup_recall_paths(budget_s=15.0)
            assert warm_report["ok"] is True
            assert warm_report["pool_warmed"] >= 2
            assert warm_report["qa_snapshot_warmed"] is True
            assert warm_report["topic_snapshot_warmed"] is True
            assert warm_report["prefetch_warmed"] is True
            assert warm_pool.stats()["idle"] >= 2
            assert tracker.snapshot()["sample_count"] == 0
            with warm_pool.lease(deadline=PrefetchDeadline(budget_s=2.0)) as wl:
                assert wl.connection is not None

            # Incremental QA snapshot delta sync on real PG16
            from v3core.recall_pool import warm_qa_snapshot

            before_cnt = len(getattr(warm_pool, "_prefetch_qa_snapshot_cache")["rows"])
            with pg_pool.lease() as lease:
                cur = lease.connection.cursor()
                cur.execute(
                    "INSERT INTO public.qa_pairs (id, source_id, timestamp, question, answer, session_id) "
                    "VALUES (9002, 'src_v491_9002', NOW(), 'v491 增量快照', '仅追平新增行', 's_v491') "
                    "ON CONFLICT (id) DO NOTHING"
                )
                lease.connection.commit()
            assert warm_qa_snapshot(warm_core._pg, warm_cfg, deadline=PrefetchDeadline(budget_s=5.0)) is True
            after_cnt = len(getattr(warm_pool, "_prefetch_qa_snapshot_cache")["rows"])
            assert after_cnt == before_cnt + 1

            # Wait-for-idle on real PG16 when in_use=1, idle=0 and remaining <= connect_timeout
            import threading as _threading

            wait_pool = PgPool(
                lambda: _REAL_CONNECT(_TEST_DSN),
                max_connections=4,
                min_connections=0,
                connect_timeout=5.0,
            )
            try:
                held_lease = wait_pool.lease(timeout=2.0)
                try:
                    def _rel():
                        import time as _t
                        _t.sleep(0.05)
                        held_lease.close()

                    rel_t = _threading.Thread(target=_rel, daemon=True)
                    rel_t.start()
                    try:
                        with wait_pool.lease(timeout=2.0, deadline=PrefetchDeadline(budget_s=2.0)) as rl:
                            assert rl.connection is not None
                    finally:
                        rel_t.join(timeout=2.0)
                finally:
                    held_lease.close()
            finally:
                wait_pool.shutdown(timeout=5.0)

            # 10) Real PG16 _PrefetchPgView unwrapping + pushed-down QA/chunk vector CTE
            from v3core.tools.health import _PrefetchPgView

            with pg_pool.lease() as h_lease:
                h_view = _PrefetchPgView(h_lease.connection)
                h_reader = ActiveMemoryReader(pg=h_view)
                assert isinstance(h_reader.search_keyword("修订策略", limit=5), list)

            from v3core import recall_pool as rp_mod

            v410_vec = _EMBED_FN("v410 vector")
            rp_hits, rp_fail = rp_mod.recall_pool(
                "v410 vector",
                pg=pg_store,
                q_emb=v410_vec,
                include_keyword=False,
                include_card_vector=True,
                include_topic=False,
                include_yin=False,
                include_notes=False,
                rerank_top_n=None,
                limit=5,
                telemetry_source="",
            )
            assert rp_fail is False
            assert isinstance(rp_hits, list)
        finally:
            warm_pool.shutdown(timeout=5.0)
    finally:
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute("DELETE FROM public.topic_claim_evidence")
            cur.execute("DELETE FROM public.topic_claims")
            cur.execute("DELETE FROM public.topics")
            cur.execute("DELETE FROM public.topic_v2_state")
            cur.execute("DELETE FROM public.derived_memory_invalidations")
            cur.execute("DELETE FROM public.memory_relations")
            cur.execute("DELETE FROM public.explicit_memories")
            # An unconsumed correction outlives the card it invalidates. Only
            # remove this fixture's events, not other topics' pending work.
            cur.execute("SELECT to_regclass('public.yin_topic_revisions')")
            if cur.fetchone()[0]:
                cur.execute("DELETE FROM public.yin_topic_revisions WHERE topic_id = 't_v490_bloat'")
            cur.execute("DELETE FROM public.qa_pairs WHERE id IN (9001, 9002)")
            lease.connection.commit()


def test_pg_v411_temporal_intelligence_compaction_and_lifecycle(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path
):
    from types import SimpleNamespace

    from v3core.claim_recall import enrich_topic_hits_with_claims
    from v3core.session_checkpoint import (
        SessionCheckpoint,
        delete_checkpoint,
        list_checkpoints,
        prune_checkpoints,
        save_checkpoint,
    )
    from v3core.tools.health import _prefetch_self_check
    from v3core.topic_v2 import backfill_claims_effective_at, compact_bloated_topics

    try:
        # 1) Real PG16 effective_at automatic extraction + backfill
        t_eff = datetime(2026, 11, 10, 8, 0, tzinfo=timezone.utc)
        t_now = datetime(2026, 12, 5, 9, 0, tzinfo=timezone.utc)
        qa_dated = _insert_qa(
            pg_pool,
            source_id=f"{_QA_PREFIX}v411_1",
            session_id="sess_v411",
            turn_id=1,
            question="缓存集群用什么？",
            answer="自 2026-11-10 起我们采用 Redis-V411 作为主缓存。",
            ts=t_eff,
        )
        _insert_qa(
            pg_pool,
            source_id=f"{_QA_PREFIX}v411_2",
            session_id="sess_v411",
            turn_id=2,
            question="数据库版本是什么？",
            answer="PostgreSQL 16 存储所有向量。",
            ts=t_now,
        )
        consolidate_pg_incremental(
            pg_store,
            embed_fn=_EMBED_FN,
            llm_fn=None,
            state_dir=tmp_path / "v411_state",
            dry_run=False,
            embed_model="v411-fp",
            backfill_history=True,
            auto_effective_at=True,
        )

        # Verify dated claim got effective_at, undated claim stayed NULL, and health probe hits real topic
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute("SELECT claim_id, topic_id, effective_at FROM public.topic_claims ORDER BY claim_id")
            c_rows = cur.fetchall()
        assert len(c_rows) >= 2
        eff_rows = [r for r in c_rows if r[2] is not None]
        null_rows = [r for r in c_rows if r[2] is None]
        assert len(eff_rows) >= 1 and len(null_rows) >= 1
        target_tid = str(eff_rows[0][1])

        # Real PG16 health probe self-check samples from topics
        hc = _prefetch_self_check(pg_store, pg_pool, pg_connected=True)
        assert hc["working"] is True
        assert hc["probe_source"] == "topics"
        assert hc["lease_probe_ok"] is True

        # Insert an explicit-cue claim with NULL effective_at AND a future/expiry claim, verify dry-run vs apply backfill
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute(
                "INSERT INTO public.topic_claims (claim_id, topic_id, claim_text, kind, status, effective_at) VALUES "
                "('c_v411_bf', %s, '自 2026-12-01 起启用连接池复用', 'fact', 'active', NULL), "
                "('c_v411_future', %s, '截至 2027-01-06 有效的临时规则', 'fact', 'active', NULL)",
                (target_tid, target_tid),
            )
            lease.connection.commit()

        bf_dry = backfill_claims_effective_at(pg_store, dry_run=True, topic_id=target_tid)
        assert bf_dry["available"] is True and bf_dry["matched"] == 1 and bf_dry["updated"] == 0
        bf_apply = backfill_claims_effective_at(pg_store, dry_run=False, topic_id=target_tid)
        assert bf_apply["available"] is True and bf_apply["updated"] == 1

        # 2) Real PG16 temporal intent claim_recall (latest vs historical, even on dense topic)
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute(
                "INSERT INTO public.topic_claims "
                "(claim_id, topic_id, claim_text, kind, status, replaced_by_claim_id, supersede_reason, superseded_at) "
                "VALUES ('c_v411_sup', %s, '早期使用 Memcached-V411', 'decision', 'superseded', 'c_v411_bf', '内存碎片过高', NOW())",
                (target_tid,),
            )
            for idx in range(12):
                cur.execute(
                    "INSERT INTO public.topic_claims (claim_id, topic_id, claim_text, kind, status) "
                    "VALUES (%s, %s, %s, 'fact', 'active') ON CONFLICT DO NOTHING",
                    (f"c_v411_dense_{idx}", target_tid, f"高密度活跃结论 #{idx}：" + ("系统稳定运行参数记录 " * 6)),
                )
            lease.connection.commit()

        hit_latest = SimpleNamespace(kind="topic", source_id=f"topic_{target_tid}", title="缓存", content="orig", content_preview="orig")
        enrich_topic_hits_with_claims("最新的缓存方案是什么？", [hit_latest], pg_store)
        assert getattr(hit_latest, "temporal_intent", None) == "latest"
        assert "核心结论 (Active Claims):" in hit_latest.content
        assert "历史演变 (Superseded):" not in hit_latest.content

        hit_hist = SimpleNamespace(kind="topic", source_id=f"topic_{target_tid}", title="缓存", content="orig", content_preview="orig")
        enrich_topic_hits_with_claims("以前为什么放弃 Memcached-V411？", [hit_hist], pg_store)
        assert len(hit_hist.content) <= 1200
        assert "历史演变 (Superseded):" in hit_hist.content
        assert "内存碎片过高" in hit_hist.content

        # v4.11.2 TopicRecall.enrich_matches_with_claims parity + LLM grounding guard on real PG16
        from v3core.topic_recall import TopicRecall

        tr_enriched = TopicRecall(pool=pg_pool).enrich_matches_with_claims(
            "以前为什么放弃 Memcached-V411？",
            [(0.9, {"id": target_tid, "title": "缓存", "summary": "", "body": "raw"})],
        )
        assert tr_enriched[0][1]["temporal_intent"] == "historical"
        assert tr_enriched[0][1]["superseded_claims"]
        assert "历史演变 (Superseded):" in tr_enriched[0][1]["body"]

        qa_param = _insert_qa(
            pg_pool,
            source_id=f"{_QA_PREFIX}v411_param",
            session_id="sess_v411",
            turn_id=3,
            question="时间线核查结果如何？",
            answer="调用 as_of=2026-12-09T00:00:00+08:00 核查无误。",
            ts=t_now,
        )
        consolidate_pg_incremental(
            pg_store,
            embed_fn=_EMBED_FN,
            llm_fn=lambda _m: json.dumps(
                {
                    "action": "attach",
                    "target_topic_id": target_tid,
                    "topic_title": "缓存",
                    "update_type": "add",
                    "claim_text": "核查 as_of=2026-12-09T00:00:00+08:00 通过",
                    "effective_at": "2026-12-09T00:00:00+08:00",
                    "keywords": ["timeline"],
                }
            ),
            state_dir=tmp_path / "v411_state",
            dry_run=False,
            embed_model="v411-fp",
        )
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute(
                "SELECT c.effective_at FROM public.topic_claims c "
                "JOIN public.topic_claim_evidence e ON e.claim_id = c.claim_id "
                "WHERE e.qa_id = %s",
                (qa_param,),
            )
            param_rows = cur.fetchall()
        assert param_rows and all(r[0] is None for r in param_rows)

        # v4.11.3 PG-authoritative load: stale local JSON effective_at MUST NOT resurrect into PG
        dossiers_file = tmp_path / "v411_state" / "topic_v2_dossiers.json"
        raw_dossiers = json.loads(dossiers_file.read_text(encoding="utf-8"))
        d_list = raw_dossiers.get("topics") if isinstance(raw_dossiers, dict) else raw_dossiers
        for d_item in d_list:
            if d_item.get("topic_id") == target_tid and d_item.get("current_claims"):
                d_item["current_claims"][-1]["effective_at"] = "2027-01-06T00:00:00+00:00"
        dossiers_file.write_text(json.dumps(raw_dossiers, ensure_ascii=False), encoding="utf-8")

        _insert_qa(
            pg_pool,
            source_id=f"{_QA_PREFIX}v411_splitbrain",
            session_id="sess_v411",
            turn_id=4,
            question="缓存主题再确认一次？",
            answer="缓存主节点运行正常。",
            ts=t_now,
        )
        consolidate_pg_incremental(
            pg_store,
            embed_fn=_EMBED_FN,
            llm_fn=lambda _m: json.dumps(
                {
                    "action": "attach",
                    "target_topic_id": target_tid,
                    "topic_title": "缓存",
                    "update_type": "add",
                    "claim_text": "缓存主节点运行正常",
                    "keywords": ["缓存"],
                }
            ),
            state_dir=tmp_path / "v411_state",
            dry_run=False,
            embed_model="v411-fp",
        )
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute(
                "SELECT c.effective_at FROM public.topic_claims c "
                "JOIN public.topic_claim_evidence e ON e.claim_id = c.claim_id "
                "WHERE e.qa_id = %s",
                (qa_param,),
            )
            after_rows = cur.fetchall()
        assert after_rows and all(r[0] is None for r in after_rows)
        reloaded_dossiers = json.loads(dossiers_file.read_text(encoding="utf-8"))
        d_list2 = reloaded_dossiers.get("topics") if isinstance(reloaded_dossiers, dict) else reloaded_dossiers
        assert all(
            "2027-01-06" not in str(c.get("effective_at") or "")
            for d_item in d_list2
            for c in d_item.get("current_claims", [])
        )

        # 3) Real PG16 bloated-topic compaction (dry-run, apply, idempotency, numeric guard)
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute(
                "INSERT INTO public.topic_claims (claim_id, topic_id, claim_text, kind, status) VALUES "
                "('c_v411_d1', %s, '网关服务监听本地健康检查端口', 'fact', 'active'), "
                "('c_v411_d2', %s, '网关服务监听本地健康检查端口。', 'fact', 'active'), "
                "('c_v411_n1', %s, '服务端口为 8080', 'fact', 'active'), "
                "('c_v411_n2', %s, '服务端口为 9090', 'fact', 'active')",
                (target_tid, target_tid, target_tid, target_tid),
            )
            cur.execute(
                "INSERT INTO public.topic_claim_evidence (claim_id, topic_id, qa_id, relation) "
                "VALUES ('c_v411_d2', %s, %s, 'supports') ON CONFLICT DO NOTHING",
                (target_tid, qa_dated),
            )
            lease.connection.commit()

        comp_dry = compact_bloated_topics(pg_store, bloat_threshold=2, dry_run=True, topic_id=target_tid)
        assert comp_dry["available"] is True and comp_dry["claims_superseded"] == 1
        comp_apply = compact_bloated_topics(pg_store, bloat_threshold=2, dry_run=False, topic_id=target_tid)
        assert comp_apply["available"] is True and comp_apply["claims_superseded"] == 1
        comp_idem = compact_bloated_topics(pg_store, bloat_threshold=2, dry_run=False, topic_id=target_tid)
        assert comp_idem["claims_superseded"] == 0

        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute(
                "SELECT claim_id, status, replaced_by_claim_id, supersede_reason "
                "FROM public.topic_claims WHERE claim_id IN ('c_v411_d1', 'c_v411_d2', 'c_v411_n1', 'c_v411_n2') "
                "ORDER BY claim_id"
            )
            comp_rows = {r[0]: r[1:] for r in cur.fetchall()}
        assert comp_rows["c_v411_d2"][0] == "active"
        assert comp_rows["c_v411_d1"] == ("superseded", "c_v411_d2", "compacted_duplicate")
        assert comp_rows["c_v411_n1"][0] == "active"
        assert comp_rows["c_v411_n2"][0] == "active"

        # 4) Real PG16 session_checkpoints list / delete / prune
        cp_dir = tmp_path / "cp_state"
        for i, d_off in enumerate((12, 6, 1)):
            save_checkpoint(
                SessionCheckpoint(
                    checkpoint_id=f"cp_pg_{i}",
                    session_id="sess_pg_v411",
                    goal=f"g_{i}",
                    created_at=(datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc) - timedelta(days=d_off)).isoformat(),
                ),
                pg=pg_store,
                state_dir=cp_dir,
            )
        assert len(list_checkpoints("*", pg=pg_store, state_dir=cp_dir, limit=20)) >= 3
        pr_res = prune_checkpoints(
            session_id="sess_pg_v411",
            keep_last_n=2,
            dry_run=False,
            pg=pg_store,
            state_dir=cp_dir,
        )
        assert pr_res["pruned_count"] == 1 and pr_res["pruned_checkpoint_ids"] == ["cp_pg_0"]
        del_res = delete_checkpoint("cp_pg_1", session_id="sess_pg_v411", pg=pg_store, state_dir=cp_dir)
        assert del_res["deleted"] is True and del_res["pg_deleted"] == 1
        assert [c.checkpoint_id for c in list_checkpoints("sess_pg_v411", pg=pg_store, state_dir=cp_dir, limit=10)] == ["cp_pg_2"]

        # 5) v4.12.2 default-off: consolidation with auto_effective_at omitted MUST write 0 effective_at values
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute("SELECT COUNT(*) FROM public.topic_claims WHERE effective_at IS NOT NULL")
            eff_count_before = int(cur.fetchone()[0])

        qa_off = _insert_qa(
            pg_pool,
            source_id=f"{_QA_PREFIX}v411_v4122_off",
            session_id="sess_v411",
            turn_id=5,
            question="如果 2026-12-08 生效了怎么办？",
            answer="自 2026-11-12 起切换新节点配置，待验证。",
            ts=t_now,
        )
        consolidate_pg_incremental(
            pg_store,
            embed_fn=_EMBED_FN,
            llm_fn=lambda _m: json.dumps(
                {
                    "action": "attach",
                    "target_topic_id": target_tid,
                    "topic_title": "缓存",
                    "update_type": "add",
                    "claim_text": "新节点配置自 2026-11-12 起切换（v4122 默认关闭自动生效时间）",
                    "effective_at": "2026-11-12T00:00:00+00:00",
                    "keywords": ["缓存", "v4122"],
                }
            ),
            state_dir=tmp_path / "v411_state",
            dry_run=False,
            embed_model="v411-fp",
        )
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute(
                "SELECT c.effective_at FROM public.topic_claims c "
                "JOIN public.topic_claim_evidence e ON e.claim_id = c.claim_id "
                "WHERE e.qa_id = %s",
                (qa_off,),
            )
            off_rows = cur.fetchall()
            cur.execute("SELECT COUNT(*) FROM public.topic_claims WHERE effective_at IS NOT NULL")
            eff_count_after = int(cur.fetchone()[0])
        assert off_rows and all(r[0] is None for r in off_rows)
        assert eff_count_after == eff_count_before
    finally:
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute("DELETE FROM public.session_checkpoints WHERE session_id = 'sess_pg_v411'")
            cur.execute("DELETE FROM public.topic_claim_evidence")
            cur.execute("DELETE FROM public.topic_claims")
            cur.execute("DELETE FROM public.topics")
            cur.execute("DELETE FROM public.topic_v2_state")
            cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (f"{_QA_PREFIX}v411_%",))
            lease.connection.commit()





def test_pg_public_topic_timeline_backdated_correction_and_knowledge_cutoff(
    pg_pool, pg_cleanup_registry: _PgCleanupRegistry, tmp_path
):
    """Public write/read chain; the later correction is invisible, not just ranked lower."""
    from v3core.tools.api_get import handle_v3_get
    from v3core.tools.topic_correct import handle_v3_topic_correct

    cfg = _default_pg_dict_config(tmp_path)
    scope = dict(pool=pg_pool, effective_config=cfg, runtime_context=True)

    def write(**args):
        result = json.loads(handle_v3_topic_correct(args, **scope, embed_fn=_EMBED_FN, embed_model="test"))
        pg_cleanup_registry.track_topic(result.get("topic_id"))
        assert result["success"], result
        return result

    def read(**args):
        return json.loads(handle_v3_get(dict(target="topic_timeline", topic_id=tid, **args), **scope))

    def active(result):
        assert result["success"], result
        return [x["claim_id"] for x in result["active_at_as_of"]]

    try:
        tid = write(action="create", title="clock-receipt-regression", summary="Original",
                    effective_at="2000-01-01T00:00:00Z")["topic_id"]
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute("SELECT clock_timestamp()")
            before_correction = cur.fetchone()[0].isoformat()
            lease.connection.commit()
        changed = write(action="correct_claim", topic_id=tid, old_claim_text="Original",
                        new_claim_text="Revised", reason="late correction",
                        effective_at="2000-02-01T00:00:00.123456Z")
        old, new = changed["superseded_claim_id"], changed["new_claim_id"]
        jan, feb = "2000-01-15T00:00:00Z", "2000-02-15T00:00:00Z"
        assert active(read(as_of=jan, basis="effective")) == [old]
        assert active(read(as_of=feb, basis="effective")) == [new]
        then = read(as_of=feb, basis="effective", known_at=before_correction)
        assert active(then) == [old]
        assert all(s not in json.dumps(then) for s in ("Revised", "late correction", new, "evidence_qa_ids", "title"))
        assert then["claims"][0]["replaced_by_claim_id"] == ""
        now = read()
        entries = {c["claim_id"]: c for c in now["claims"]}
        switch = entries[old]["recorded_until"]
        assert entries[new]["recorded_from"] == switch
        assert switch and entries[old]["recorded_from"] < switch
        assert active(read(as_of=before_correction, basis="recorded")) == [old]
        assert active(read(as_of=switch, basis="recorded")) == [new]
        assert active(read(as_of=feb, basis="effective", known_at=switch)) == [new]
        assert active(read(as_of="2000-02-01T00:00:00.123455Z", basis="effective")) == [old]
        assert active(read(as_of="2000-02-01T00:00:00.123456Z", basis="effective")) == [new]
        assert {c["claim_id"] for c in read(from_ts=entries[old]["recorded_from"], to_ts=switch,
                                           basis="recorded")["claims_in_interval"]} == {old, new}
        # New connection/read without the local dossier. Returning to the same
        # value must allocate a third revision; do not resurrect/overwrite A.
        mirror = tmp_path / "topic_v2_dossiers.json"
        if mirror.exists():
            mirror.unlink()
        revert = write(action="correct_claim", topic_id=tid, claim_id=new, new_claim_text="Original",
                       effective_at="2099-01-01T00:00:00Z")
        third = revert["new_claim_id"]
        assert third not in (old, new)
        assert active(read(as_of=feb, basis="effective")) == [new]
        assert active(read(as_of="2099-01-01T00:00:00Z", basis="effective")) == [third]
        assert active(read(as_of=feb, basis="effective", known_at=before_correction)) == [old]
        assert next(c for c in read()["claims"] if c["claim_id"] == old)["recorded_until"] == switch
        # Missing declarations are not reconstructed from any database/source clock.
        write(action="correct_claim", topic_id=tid, claim_id=third, new_claim_text="Time unknown")
        after = read(as_of="2100-01-01T00:00:00Z", basis="effective")
        assert set(c["text"] for c in after["indeterminate_claims"]) == {"Original", "Time unknown"}
        # A legacy retirement has no observation receipt. A no-op replay must not
        # assign today's date to that historic retirement.
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute("UPDATE public.topic_claims SET recorded_superseded_at = NULL WHERE claim_id = %s", (old,))
            lease.connection.commit()
        write(action="correct_claim", topic_id=tid, old_claim_text="Time unknown", new_claim_text="Another")
        assert next(c for c in read()["claims"] if c["claim_id"] == old)["recorded_until"] is None
        assert old in {c["claim_id"] for c in read(as_of=before_correction)["indeterminate_claims"]}
        assert read(as_of=feb, basis="effective", known_at=before_correction)["error_code"] == "TOPIC_HISTORY_INDETERMINATE"
        assert read(as_of=feb, known_at=switch)["error_code"] == "INVALID_REQUEST"
        assert read(as_of=feb, basis="effective", known_at="2000-02-15")["error_code"] == "INVALID_REQUEST"
    finally:
        _cleanup_pg_rows(pg_pool, registry=pg_cleanup_registry)


def test_pg_topic_in_place_declaration_does_not_leak_into_old_cutoff(
    pg_pool, pg_cleanup_registry: _PgCleanupRegistry, tmp_path
):
    """Late recovery of an effective date is new knowledge, not an earlier recorded fact."""
    from v3core.tools.api_get import handle_v3_get
    from v3core.tools.topic_correct import handle_v3_topic_correct
    from v3core.topic_v2 import backfill_claims_effective_at

    scope = dict(pool=pg_pool, effective_config=_default_pg_dict_config(tmp_path), runtime_context=True)
    try:
        created = json.loads(handle_v3_topic_correct(
            {"action": "create", "title": "late-declaration-regression",
             "summary": "从 2000-02-01 起正式启用归档系统"},
            **scope, embed_fn=_EMBED_FN, embed_model="test",
        ))
        pg_cleanup_registry.track_topic(created.get("topic_id"))
        assert created["success"], created
        tid = created["topic_id"]

        def read(**kw):
            return json.loads(handle_v3_get(dict(target="topic_timeline", topic_id=tid, **kw), **scope))

        args = dict(as_of="2000-02-15T00:00:00Z", basis="effective")
        before = read()["claims"][0]["recorded_from"]
        assert read(**args, known_at=before)["indeterminate_claims"]
        result = backfill_claims_effective_at(pg_pool, topic_id=tid, dry_run=False)
        assert result["updated"] == 1, result
        assert read(**args)["active_at_as_of"]
        withheld = read(**args, known_at=before)
        assert withheld["error_code"] == "TOPIC_HISTORY_INDETERMINATE"
        assert "归档系统" not in str(withheld)
        assert "claims" not in withheld
    finally:
        _cleanup_pg_rows(pg_pool, registry=pg_cleanup_registry)


def test_pg_frozen_profile_readable_not_redistilled_or_privileged(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path, monkeypatch,
):
    """Import an exact 4.18 synthetic dossier; only QA sequence keys change."""
    from v3core.recall_pool import recall_pool
    from v3core.tools.api_get import handle_v3_get
    from v3core.topic_v2 import TopicDossier, _sync_dossiers_to_pg_claims

    snapshot = json.loads((Path(__file__).parents[1] / "eval/continuity/legacy-418.json").read_text("utf8"))
    rows = {}
    for event in snapshot["qas"]:
        i = event["id"]
        rows[i] = _insert_qa(pg_pool, source_id=f"{_QA_PREFIX}legacy_{i}", session_id=f"s{i}",
                             turn_id=i, question=event["question"], answer=event["answer"],
                             ts=datetime.fromisoformat(event["timestamp"]))
    docs = [TopicDossier.from_dict(d) for d in snapshot["dossiers"]]
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        for d in docs:
            d.last_evidence_qa_id = rows[d.last_evidence_qa_id]
            for c in [*d.current_claims, *d.superseded_claims]:
                c.evidence_qa_ids = [rows[k] for k in c.evidence_qa_ids]
            r = d.to_topic_row(_EMBED_FN)
            cur.execute("INSERT INTO topics(topic_id,title,summary,body,keywords,status,embedding) "
                        "VALUES (%s,%s,%s,%s,%s,%s,%s::vector)",
                        (d.topic_id, d.title, d.summary, r["body"], d.keywords, d.status,
                         _vec_literal(r["embedding"])))
        _sync_dossiers_to_pg_claims(cur, docs)
        # Both the incremental writer and the scheduled reconciliation used
        # to register all five frozen 4.18 fields as fresh E1 evidence.
        from v3core import yin_revisions as rev

        frozen_ids = [d.topic_id for d in docs]
        cur.execute("SELECT count(*) FROM yin_topic_revisions WHERE topic_id = ANY(%s)", (frozen_ids,))
        assert cur.fetchone() == (0,)
        assert not rev._snapshot(cur, frozen_ids)
        lease.connection.commit()

    cfg = _default_pg_dict_config(tmp_path)
    tid = docs[0].topic_id

    def timeline():
        response = json.loads(handle_v3_get(
            {"target": "topic_timeline", "topic_id": tid}, pool=pg_pool,
            effective_config=cfg, runtime_context=True))
        assert response["success"], response
        return response["claims"]

    # Unrelated fixtures can legitimately re-embed their own topics.
    # Verify the frozen rows themselves byte-for-byte, including clocks.
    def frozen_rows():
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            rows = []
            for table in ("topics", "topic_claims", "topic_claim_evidence"):
                cur.execute(f"SELECT to_jsonb(t)::text FROM public.{table} t "
                            "WHERE topic_id = ANY(%s) ORDER BY 1", ([d.topic_id for d in docs],))
                rows.append(cur.fetchall())
            return rows

    frozen = frozen_rows()
    before = timeline()
    assert {c["text"] for c in before} == {"用户常住地为苏州", "用户常住地为杭州", "用户常住地为宁波"}
    assert {q for c in before for q in c["evidence_qa_ids"]} == {rows[i] for i in range(1, 5)}
    result = consolidate_pg_incremental(
        pg_store, embed_fn=_EMBED_FN, llm_fn=lambda _: pytest.fail("old evidence was replayed"),
        state_dir=tmp_path / "cold", backfill_history=True, embed_model="new-model")
    assert result["new_last_qa_id"] == max(rows.values())
    assert frozen_rows() == frozen
    assert timeline() == before
    monkeypatch.setattr(v3core, "call_query_embedding", lambda q, *a, **kw: _EMBED_FN(q))
    core = v3core.V3Core(effective_config=from_legacy_dict(cfg), pg_pool=pg_pool)
    core._pg_was_connected = True
    seen = []
    monkeypatch.setattr(core.get_injector(), "build_context",
                        lambda *a, **kw: seen.append(kw.get("session_id")) or "normal")
    assert core.build_memory_context("我现在住在哪里？", session_id="fresh") == "normal"
    assert seen == ["fresh"]
    assert core.prefetch_to_context_block("我现在住在哪里？", max_chars=5) == ""
    scoped = {"body": {"project_id": "alpha"}}
    hits, _ = recall_pool("我现在住在哪里？", config=scoped, pg=pg_store)
    assert all(h.kind != "topic" for h in hits)
    assert not list(tmp_path.rglob("USER.md"))


def test_pg_cleanup_registry_removes_all_tracked_rows_and_schemas(
    pg_pool: PgPool,
    pg_store: PgEmbedStore,
    tmp_path: Path,
):
    """Regression check: tracked cleanup leaves zero rows across all ten tables and drops temp schemas."""
    from v3core.active_memory_store import ActiveMemoryWriter, REQUIRED_CORRECTION_AUTHORITY
    from v3core.assistant_delivery import DeliveryGroup, write_delivery
    from v3core.session_checkpoint import SessionCheckpoint, save_checkpoint
    from v3core.tools.topic_correct import handle_v3_topic_correct

    known_topic_ids = ["t_5780c8c7", "t_18586c39", "t_97866c00", "t_4c87e7d0"]
    known_hosts = ["p2_host", "p441_host"]
    known_checkpoint_ids = ["cp_pg4_proj"]
    known_checkpoint_sessions = ["pg_sess_1"]

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        for tbl in ("topics", "topic_entries", "topic_claims", "topic_claim_evidence"):
            cur.execute(
                f"SELECT COUNT(*) FROM public.{tbl} WHERE topic_id = ANY(%s)",
                (known_topic_ids,),
            )
            assert cur.fetchone()[0] == 0, f"leaked rows in public.{tbl}"
        if _table_exists(cur, "yin_topic_revisions"):
            cur.execute(
                "SELECT COUNT(*) FROM public.yin_topic_revisions WHERE topic_id = ANY(%s)",
                (known_topic_ids,),
            )
            assert cur.fetchone()[0] == 0, "leaked rows in public.yin_topic_revisions"
        if _table_exists(cur, "derived_memory_invalidations"):
            cur.execute(
                "SELECT COUNT(*) FROM public.derived_memory_invalidations WHERE derived_id = ANY(%s)",
                (known_topic_ids,),
            )
            assert cur.fetchone()[0] == 0, "leaked rows in public.derived_memory_invalidations"
        if _table_exists(cur, "assistant_deliveries"):
            cur.execute(
                "SELECT COUNT(*) FROM public.assistant_deliveries WHERE host = ANY(%s)",
                (known_hosts,),
            )
            assert cur.fetchone()[0] == 0, "leaked rows in public.assistant_deliveries"
        if _table_exists(cur, "session_checkpoints"):
            cur.execute(
                "SELECT COUNT(*) FROM public.session_checkpoints "
                "WHERE checkpoint_id = ANY(%s) OR session_id = ANY(%s)",
                (known_checkpoint_ids, known_checkpoint_sessions),
            )
            assert cur.fetchone()[0] == 0, "leaked rows in public.session_checkpoints"
        cur.execute(
            "SELECT COUNT(*) FROM information_schema.schemata WHERE schema_name = %s",
            ("phase4_dim768",),
        )
        assert cur.fetchone()[0] == 0, "leftover schema phase4_dim768"

    reg = _PgCleanupRegistry()
    temp_schema = "tv2_cleanup_reg_tmp"
    cfg_dict = _default_pg_dict_config(tmp_path)
    try:
        reg.track_schema(temp_schema)
        created = json.loads(
            handle_v3_topic_correct(
                {
                    "action": "create",
                    "title": "cleanup-registry-regression",
                    "summary": "Cleanup seed summary",
                    "body": "Cleanup seed body",
                },
                pool=pg_pool,
                effective_config=cfg_dict,
                embed_fn=_EMBED_FN,
                embed_model="cleanup-test",
                runtime_context=True,
            )
        )
        reg.track_topic(created.get("topic_id"))
        assert created["success"], created
        tid = created["topic_id"]

        added = json.loads(
            handle_v3_topic_correct(
                {
                    "action": "add_entry",
                    "topic_id": tid,
                    "entry": {"question": "Cleanup Q?", "answer": "Cleanup A.", "source": "cleanup_reg"},
                },
                pool=pg_pool,
                effective_config=cfg_dict,
                embed_fn=_EMBED_FN,
                embed_model="cleanup-test",
                runtime_context=True,
            )
        )
        assert added["success"], added

        corrected = json.loads(
            handle_v3_topic_correct(
                {
                    "action": "correct_claim",
                    "topic_id": tid,
                    "old_claim_text": "Cleanup seed",
                    "new_claim_text": "Cleanup revised",
                    "reason": "verify tracked cleanup",
                },
                pool=pg_pool,
                effective_config=cfg_dict,
                embed_fn=_EMBED_FN,
                embed_model="cleanup-test",
                runtime_context=True,
            )
        )
        assert corrected["success"], corrected

        qa_id = _insert_qa(
            pg_pool,
            source_id=f"{_QA_PREFIX}cleanup_reg_1",
            session_id="cleanup_reg_sess",
            turn_id=1,
            question="Cleanup QA?",
            answer="Cleanup QA answer.",
            ts=datetime.now(timezone.utc),
        )
        with pg_pool.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute(
                "INSERT INTO public.topic_claim_evidence (claim_id, topic_id, qa_id, relation) "
                "VALUES (%s, %s, %s, 'supports') ON CONFLICT DO NOTHING",
                (corrected["new_claim_id"], tid, qa_id),
            )
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {temp_schema}")
            lease.connection.commit()

        writer = ActiveMemoryWriter(pool=pg_pool, embed_cfg=None)
        m1 = writer.create(
            category="note",
            title="cleanup-reg-mem",
            content="initial",
            provenance={"source_qa_id": str(qa_id)},
        )
        reg.track_memory(m1.memory_id)
        assert m1.success is True
        corr = writer.correct(
            m1.memory_id,
            "updated",
            correction_reason="cleanup test",
            authority=REQUIRED_CORRECTION_AUTHORITY,
        )
        reg.track_memory(corr.get("new_memory_id"))
        reg.track_correction((corr.get("relation") or {}).get("correction_id"))
        assert corr["success"] is True

        dg = DeliveryGroup(
            trigger_event_id="ev_cleanup_reg",
            trigger_kind="ASYNC_BOUNDARY",
            host="cleanup_reg_host",
            session_id="cleanup_reg_sess",
            event_ids=["msg_cleanup_reg"],
            segments=[("msg_cleanup_reg", "cleanup delivery")],
            content="cleanup delivery",
        )
        reg.track_delivery(host=dg.host, source_id=dg.source_id)
        assert write_delivery(pg_store, dg, strict=True, embed_cfg=None) is True

        cp = SessionCheckpoint(
            checkpoint_id="cp_cleanup_reg",
            session_id="cleanup_reg_sess",
            goal="cleanup test",
            summary="cleanup test",
        )
        reg.track_checkpoint(checkpoint_id=cp.checkpoint_id, session_id=cp.session_id)
        assert save_checkpoint(cp, pg=pg_pool, state_dir=tmp_path)["pg_saved"] is True
    finally:
        _cleanup_pg_rows(pg_pool, registry=reg)

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        for tbl in ("topics", "topic_entries", "topic_claims", "topic_claim_evidence", "yin_topic_revisions"):
            if _table_exists(cur, tbl):
                cur.execute(f"SELECT COUNT(*) FROM public.{tbl} WHERE topic_id = %s", (tid,))
                assert cur.fetchone()[0] == 0, f"tracked cleanup leaked row in public.{tbl}"
        if _table_exists(cur, "derived_memory_invalidations"):
            cur.execute(
                "SELECT COUNT(*) FROM public.derived_memory_invalidations "
                "WHERE derived_id = %s OR correction_id = ANY(%s)",
                (tid, list(reg.correction_ids)),
            )
            assert cur.fetchone()[0] == 0, "tracked cleanup leaked row in public.derived_memory_invalidations"
        if _table_exists(cur, "memory_relations"):
            cur.execute(
                "SELECT COUNT(*) FROM public.memory_relations "
                "WHERE from_memory_id = ANY(%s) OR to_memory_id = ANY(%s)",
                (list(reg.memory_ids), list(reg.memory_ids)),
            )
            assert cur.fetchone()[0] == 0, "tracked cleanup leaked row in public.memory_relations"
        if _table_exists(cur, "explicit_memories"):
            cur.execute(
                "SELECT COUNT(*) FROM public.explicit_memories WHERE memory_id = ANY(%s)",
                (list(reg.memory_ids),),
            )
            assert cur.fetchone()[0] == 0, "tracked cleanup leaked row in public.explicit_memories"
        if _table_exists(cur, "assistant_deliveries"):
            cur.execute(
                "SELECT COUNT(*) FROM public.assistant_deliveries WHERE host = %s OR source_id = %s",
                (dg.host, dg.source_id),
            )
            assert cur.fetchone()[0] == 0, "tracked cleanup leaked row in public.assistant_deliveries"
        if _table_exists(cur, "session_checkpoints"):
            cur.execute(
                "SELECT COUNT(*) FROM public.session_checkpoints WHERE checkpoint_id = %s OR session_id = %s",
                (cp.checkpoint_id, cp.session_id),
            )
            assert cur.fetchone()[0] == 0, "tracked cleanup leaked row in public.session_checkpoints"
        cur.execute(
            "SELECT COUNT(*) FROM information_schema.schemata WHERE schema_name = %s",
            (temp_schema,),
        )
        assert cur.fetchone()[0] == 0, f"tracked cleanup failed to drop schema {temp_schema}"
