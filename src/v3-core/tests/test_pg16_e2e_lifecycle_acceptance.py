# -*- coding: utf-8 -*-
"""Unified PG16 six-stage memory lifecycle acceptance test suite.

Chains ONE continuous Hermes conversation on real PostgreSQL 16 + pgvector
through all six lifecycle stages with deterministic local embeddings:

  1. Live host write (``V3Core.sync_turn`` + ``LiveBuffer`` + ``_flush_pending_qa``)
  2. History re-import (``importers.install_pool`` + ``import_auto`` on the same
     Hermes session and native event IDs -> 0 duplicate raw rows, 1 unique QA row)
  3. Correction (``ActiveMemoryWriter.create`` -> ``ActiveMemoryWriter.correct``
     with ``REQUIRED_CORRECTION_AUTHORITY`` and ``DERIVED_PROPAGATION_APPLIED``)
  4. Archive (``ActiveMemoryWriter.archive`` on an obsolete explicit memory ->
     archived state + derived invalidation)
  5. Topic rebuild (``derived_rebuild.rebuild_topic`` with deterministic provider
     -> rebuilt topic replaces invalidated topic)
  6. Simulated process restart (tear down initial ``LiveBuffer`` and ``PgPool``,
     reconstruct fresh ``PgPool``, ``PgEmbedStore``, and ``V3Core`` on the same
     DSN -> ``RESOLVE_OK`` provenance + read parity across ``prefetch``,
     ``v3_search``, and ``v3_get(target='search')``).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from _pg_dsn import require_pg_test_dsn

pytestmark = pytest.mark.pg_integration

_TEST_DSN, _DSN_PARTS = require_pg_test_dsn(
    "HIPPOCAMPUS_E2E_LIFECYCLE_TEST_DSN",
    skip_context="opt-in PG16 six-stage memory lifecycle acceptance test",
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import psycopg2  # noqa: E402
from v3core import (  # noqa: E402
    V3Core,
    derived_invalidation as di,
    derived_rebuild as dr,
    embedding as emb_mod,
    evidence_resolver as er,
    importers,
    topic_recall as topic_recall_mod,
)
from v3core.active_memory_store import (  # noqa: E402
    ActiveMemoryWriter,
    REQUIRED_CORRECTION_AUTHORITY,
)
from v3core.embedding import build_embed_cfg, call_embedding  # noqa: E402
from v3core.importers.auto_import import import_auto  # noqa: E402
from v3core.importers.qa_pairing import QAPair, emit_qa_pairs  # noqa: E402
from v3core.ingest import LiveBuffer  # noqa: E402
from v3core.mcp_gateway import MCPCallerIdentity, MCPGateway  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.pg_store import PgEmbedStore  # noqa: E402
from v3core.serve import _dispatch_tool  # noqa: E402
from v3core.tools.api_get import handle_v3_get  # noqa: E402
from v3core.tools.embedding_backfill import backfill_table  # noqa: E402
from v3core.tools.search import handle_v3_search  # noqa: E402
from v3core.topic_v2 import consolidate_pg_incremental  # noqa: E402

_REAL_CONNECT = psycopg2.connect
_PREFIX = "e2e6s_"
_EMBED_DIM = 1024
_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


def _deterministic_embed(text: str, dim: int = _EMBED_DIM) -> list[float]:
    """Deterministic local token-hash unit vector (no network, no extra deps).

    Shared domain tokens hash to the same coordinates so related queries,
    topics, QA pairs, and explicit memories achieve high cosine similarity
    in pgvector and TopicRecall.
    """
    vec = [0.0] * dim
    tokens = _TOKEN_RE.findall((text or "").lower())
    if not tokens:
        vec[0] = 1.0
        return vec
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        for slot in range(4):
            idx = int.from_bytes(digest[slot * 2 : slot * 2 + 2], "big") % dim
            sign = 1.0 if (digest[8 + slot] & 1) == 0 else -1.0
            vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        vec[0] = 1.0
        return vec
    return [v / norm for v in vec]


def _install_deterministic_embeddings(monkeypatch, cache_dir: Path) -> None:
    """Patch v3core.embedding HTTP transport to use local deterministic vectors."""
    emb_mod._EMBED_CACHE.clear()

    class _FakeResp:
        status_code = 200
        text = ""

        def __init__(self, payload: dict[str, Any]):
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._payload

    def _fake_post(url: str, json: dict[str, Any] | None = None, **kwargs):
        body = json or {}
        inp = body.get("input", "")
        if isinstance(inp, list):
            data = [
                {"index": i, "embedding": _deterministic_embed(str(item))}
                for i, item in enumerate(inp)
            ]
        else:
            data = [{"index": 0, "embedding": _deterministic_embed(str(inp))}]
        return _FakeResp({"data": data})

    monkeypatch.setattr(emb_mod.requests, "post", _fake_post)
    monkeypatch.setattr(topic_recall_mod, "_resolve_data_dir", lambda config=None: cache_dir)


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


@dataclass
class _LifecycleTracker:
    session_ids: set[str] = field(default_factory=set)
    qa_ids: set[int] = field(default_factory=set)
    memory_ids: set[str] = field(default_factory=set)
    relation_ids: set[str] = field(default_factory=set)
    invalidation_ids: set[str] = field(default_factory=set)
    topic_ids: set[str] = field(default_factory=set)
    claim_ids: set[str] = field(default_factory=set)


def _cleanup_tracked(conn, tracker: _LifecycleTracker) -> None:
    """Delete every tracked ID and any prefix-scoped rows in FK-safe order."""
    conn.rollback()
    like_prefix = _PREFIX + "%"
    session_ids = sorted(tracker.session_ids)
    qa_ids = sorted(tracker.qa_ids)
    memory_ids = sorted(tracker.memory_ids)
    relation_ids = sorted(tracker.relation_ids)
    invalidation_ids = sorted(tracker.invalidation_ids)
    topic_ids = sorted(tracker.topic_ids)
    claim_ids = sorted(tracker.claim_ids)

    with conn.cursor() as cur:
        # Collect any additional QA IDs / memory IDs / topic IDs / invalidations tied to our prefix
        if session_ids:
            cur.execute(
                "SELECT id FROM public.qa_pairs WHERE session_id = ANY(%s)",
                (session_ids,),
            )
            qa_ids = sorted(set(qa_ids) | {int(r[0]) for r in cur.fetchall()})

        cur.execute(
            "SELECT memory_id FROM public.explicit_memories "
            "WHERE memory_id LIKE %s OR title LIKE %s OR provenance->>'test_prefix' = %s",
            (like_prefix, like_prefix, _PREFIX),
        )
        memory_ids = sorted(set(memory_ids) | {str(r[0]) for r in cur.fetchall()})

        # Discover any dynamically rebuilt topic IDs referenced by tracked invalidations
        if invalidation_ids or memory_ids or topic_ids:
            cur.execute(
                "SELECT invalidation_id, derived_id, replacement_derived_id "
                "FROM public.derived_memory_invalidations "
                "WHERE invalidation_id = ANY(%s) "
                "   OR source_memory_id = ANY(%s) "
                "   OR replacement_memory_id = ANY(%s) "
                "   OR derived_id = ANY(%s) "
                "   OR replacement_derived_id = ANY(%s)",
                (invalidation_ids, memory_ids, memory_ids, topic_ids, topic_ids),
            )
            for inv_id, der_id, rep_der_id in cur.fetchall():
                if inv_id:
                    invalidation_ids = sorted(set(invalidation_ids) | {str(inv_id)})
                if der_id:
                    topic_ids = sorted(set(topic_ids) | {str(der_id)})
                if rep_der_id:
                    topic_ids = sorted(set(topic_ids) | {str(rep_der_id)})

        # 1. topic_claim_evidence & topic_claims
        if claim_ids or topic_ids or qa_ids:
            cur.execute(
                "DELETE FROM public.topic_claim_evidence "
                "WHERE claim_id = ANY(%s) OR topic_id = ANY(%s) OR qa_id = ANY(%s)",
                (claim_ids, topic_ids, qa_ids),
            )
            cur.execute(
                "DELETE FROM public.topic_claims "
                "WHERE claim_id = ANY(%s) OR topic_id = ANY(%s)",
                (claim_ids, topic_ids),
            )
        cur.execute(
            "DELETE FROM public.topic_claim_evidence "
            "WHERE topic_id LIKE %s OR claim_id LIKE %s",
            (like_prefix, like_prefix),
        )
        cur.execute(
            "DELETE FROM public.topic_claims "
            "WHERE topic_id LIKE %s OR claim_id LIKE %s",
            (like_prefix, like_prefix),
        )

        # 2. derived_memory_invalidations
        if invalidation_ids or memory_ids or topic_ids or qa_ids:
            cur.execute(
                "DELETE FROM public.derived_memory_invalidations "
                "WHERE invalidation_id = ANY(%s) "
                "   OR source_memory_id = ANY(%s) "
                "   OR replacement_memory_id = ANY(%s) "
                "   OR derived_id = ANY(%s) "
                "   OR replacement_derived_id = ANY(%s) "
                "   OR canonical_qa_id = ANY(%s)",
                (invalidation_ids, memory_ids, memory_ids, topic_ids, topic_ids, qa_ids),
            )
        cur.execute(
            "DELETE FROM public.derived_memory_invalidations "
            "WHERE source_memory_id LIKE %s OR replacement_memory_id LIKE %s "
            "   OR derived_id LIKE %s OR replacement_derived_id LIKE %s",
            (like_prefix, like_prefix, like_prefix, like_prefix),
        )

        # 3. topic_entries & topics
        if topic_ids or qa_ids:
            cur.execute(
                "DELETE FROM public.topic_entries "
                "WHERE topic_id = ANY(%s) OR source_qa_id = ANY(%s)",
                (topic_ids, qa_ids),
            )
        cur.execute("DELETE FROM public.topic_entries WHERE topic_id LIKE %s", (like_prefix,))
        if topic_ids:
            cur.execute("DELETE FROM public.topics WHERE topic_id = ANY(%s)", (topic_ids,))
        cur.execute(
            "DELETE FROM public.topics WHERE topic_id LIKE %s OR title LIKE %s",
            (like_prefix, like_prefix),
        )

        # 4. memory_relations
        if relation_ids or memory_ids:
            cur.execute(
                "DELETE FROM public.memory_relations "
                "WHERE relation_id = ANY(%s) OR from_memory_id = ANY(%s) OR to_memory_id = ANY(%s)",
                (relation_ids, memory_ids, memory_ids),
            )
        cur.execute(
            "DELETE FROM public.memory_relations "
            "WHERE from_memory_id LIKE %s OR to_memory_id LIKE %s",
            (like_prefix, like_prefix),
        )

        # 5. explicit_memory_embedding_chunks & explicit_memories
        if memory_ids:
            cur.execute(
                "DELETE FROM public.explicit_memory_embedding_chunks WHERE memory_id = ANY(%s)",
                (memory_ids,),
            )
            cur.execute(
                "DELETE FROM public.explicit_memories WHERE memory_id = ANY(%s)",
                (memory_ids,),
            )
        cur.execute(
            "DELETE FROM public.explicit_memories "
            "WHERE memory_id LIKE %s OR title LIKE %s OR provenance->>'test_prefix' = %s",
            (like_prefix, like_prefix, _PREFIX),
        )

        # 6. qa_embedding_chunks & qa_pairs
        if qa_ids:
            cur.execute(
                "DELETE FROM public.qa_embedding_chunks WHERE qa_id = ANY(%s)",
                (qa_ids,),
            )
            cur.execute("DELETE FROM public.qa_pairs WHERE id = ANY(%s)", (qa_ids,))
        if session_ids:
            cur.execute("DELETE FROM public.qa_pairs WHERE session_id = ANY(%s)", (session_ids,))
        cur.execute("DELETE FROM public.qa_pairs WHERE session_id LIKE %s", (like_prefix,))

        # 7. conversation_stream
        if session_ids:
            cur.execute(
                "DELETE FROM public.conversation_stream WHERE session_id = ANY(%s)",
                (session_ids,),
            )
        cur.execute("DELETE FROM public.conversation_stream WHERE session_id LIKE %s", (like_prefix,))
        cur.execute("DELETE FROM public.topic_v2_state WHERE state_key = %s", ("default",))

    conn.commit()


def _assert_zero_leaked_rows(conn, tracker: _LifecycleTracker) -> None:
    """Verify 0 rows remain for any tracked ID or the test prefix."""
    like_prefix = _PREFIX + "%"
    session_ids = sorted(tracker.session_ids)
    qa_ids = sorted(tracker.qa_ids)
    memory_ids = sorted(tracker.memory_ids)
    relation_ids = sorted(tracker.relation_ids)
    invalidation_ids = sorted(tracker.invalidation_ids)
    topic_ids = sorted(tracker.topic_ids)
    claim_ids = sorted(tracker.claim_ids)

    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM public.conversation_stream "
            "WHERE session_id = ANY(%s) OR session_id LIKE %s",
            (session_ids, like_prefix),
        )
        assert cur.fetchone()[0] == 0

        cur.execute(
            "SELECT COUNT(*) FROM public.qa_pairs "
            "WHERE id = ANY(%s) OR session_id = ANY(%s) OR session_id LIKE %s",
            (qa_ids, session_ids, like_prefix),
        )
        assert cur.fetchone()[0] == 0

        cur.execute(
            "SELECT COUNT(*) FROM public.explicit_memories "
            "WHERE memory_id = ANY(%s) OR memory_id LIKE %s OR title LIKE %s",
            (memory_ids, like_prefix, like_prefix),
        )
        assert cur.fetchone()[0] == 0

        cur.execute(
            "SELECT COUNT(*) FROM public.memory_relations "
            "WHERE relation_id = ANY(%s) OR from_memory_id = ANY(%s) OR to_memory_id = ANY(%s)",
            (relation_ids, memory_ids, memory_ids),
        )
        assert cur.fetchone()[0] == 0

        cur.execute(
            "SELECT COUNT(*) FROM public.derived_memory_invalidations "
            "WHERE invalidation_id = ANY(%s) OR source_memory_id = ANY(%s) "
            "   OR derived_id = ANY(%s) OR replacement_derived_id = ANY(%s)",
            (invalidation_ids, memory_ids, topic_ids, topic_ids),
        )
        assert cur.fetchone()[0] == 0

        cur.execute(
            "SELECT COUNT(*) FROM public.topics "
            "WHERE topic_id = ANY(%s) OR topic_id LIKE %s OR title LIKE %s",
            (topic_ids, like_prefix, like_prefix),
        )
        assert cur.fetchone()[0] == 0

        cur.execute(
            "SELECT COUNT(*) FROM public.topic_claims "
            "WHERE claim_id = ANY(%s) OR topic_id = ANY(%s) OR claim_id LIKE %s",
            (claim_ids, topic_ids, like_prefix),
        )
        assert cur.fetchone()[0] == 0


def _strip_rebuild_lineage(text: str) -> str:
    """Remove trailing m03-rebuild-lineage HTML provenance comments from rebuilt topic bodies."""
    return re.sub(r"<!--\s*m03-rebuild-lineage:.*?(?:-->|$)", "", text, flags=re.DOTALL)


def _collect_text_blobs(items: Any) -> str:
    """Flatten read-surface response payloads into a single searchable text blob."""
    raw = json.dumps(items, ensure_ascii=False)
    return _strip_rebuild_lineage(raw)


def _collect_source_ids(items: Any) -> set[str]:
    """Extract all source_id / id fields from a list of hit dicts."""
    ids: set[str] = set()
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                for key in ("source_id", "id", "topic_id", "memory_id"):
                    val = item.get(key)
                    if val:
                        ids.add(str(val))
    return ids


def test_pg16_six_stage_memory_lifecycle_acceptance(tmp_path: Path, monkeypatch):
    """End-to-end PG16 acceptance test chaining all 6 memory lifecycle stages."""
    cache_dir = tmp_path / "topic_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    _install_deterministic_embeddings(monkeypatch, cache_dir)

    cfg = {
        "basePath": str(tmp_path / "core_base"),
        "storage": {
            "embed": {
                "endpoint": "http://127.0.0.1:0/v1/embeddings",
                "model": "deterministic-local-e2e-1024",
                "dim": _EMBED_DIM,
            }
        },
    }
    embed_cfg = build_embed_cfg(cfg)

    # Distinct, unambiguous domain markers so read-parity assertions are exact.
    domain_anchor = "aurora_pg16_ledger_backend"
    initial_fact = f"{domain_anchor} uses sqlite_legacy_v1_engine"
    corrected_fact = f"{domain_anchor} uses postgres16_pgvector_primary_engine"
    obsolete_fact = f"{domain_anchor} archived_temp_scratchpad_v0"
    query_text = f"{domain_anchor} storage engine configuration"

    sess = f"{_PREFIX}hermes_conv_1"
    u_event_id = f"{_PREFIX}ev_u1"
    a_event_id = f"{_PREFIX}ev_a1"
    t_obs_id = f"{_PREFIX}topic_obsolete"
    mem_a_id = f"{_PREFIX}mem_initial"
    mem_obs_id = f"{_PREFIX}mem_obsolete"

    tracker = _LifecycleTracker(
        session_ids={sess},
        topic_ids={t_obs_id},
        memory_ids={mem_a_id, mem_obs_id},
    )

    pool1: PgPool | None = None
    buf1: LiveBuffer | None = None
    core1: V3Core | None = None
    pool2: PgPool | None = None
    core2: V3Core | None = None
    prev_importer_pool = importers._current_pool()

    def _open_side_conn():
        c = _REAL_CONNECT(_TEST_DSN)
        c.autocommit = True
        return c

    with closing(_REAL_CONNECT(_TEST_DSN)) as conn:
        _cleanup_tracked(conn, tracker)
        try:
            # ── Initial process objects ────────────────────────────────────
            pool1 = PgPool(
                connect=lambda: _REAL_CONNECT(_TEST_DSN),
                min_connections=1,
                max_connections=4,
            )
            store1 = PgEmbedStore(cfg, pool=pool1)
            monkeypatch.setattr(store1, "open_side_connection", _open_side_conn)
            core1 = V3Core(effective_config=cfg, pg_pool=pool1)
            core1._pg = store1
            buf1 = LiveBuffer(pg=store1, config=cfg)
            monkeypatch.setattr(buf1, "_start_writer", lambda: None)
            core1._live_buffer = buf1

            # ── STAGE 1: Live host write (Hermes) ──────────────────────────
            ts_user = "2026-09-15T10:00:00Z"
            ts_asst = "2026-09-15T10:00:05Z"
            user_msg = f"Record architecture note: {initial_fact}."
            asst_msg = f"Noted: {initial_fact} is recorded for {domain_anchor}."

            receipt = core1.sync_turn(
                sess,
                [
                    {
                        "id": u_event_id,
                        "role": "user",
                        "content": user_msg,
                        "turn_id": "t1",
                        "timestamp": ts_user,
                        "session_source": "feishu",
                    },
                    {
                        "id": a_event_id,
                        "role": "assistant",
                        "content": asst_msg,
                        "turn_id": "t1",
                        "timestamp": ts_asst,
                        "session_source": "feishu",
                    },
                ],
                host="hermes",
            )
            assert receipt["ok"] is True, receipt
            assert receipt["accepted"] == [u_event_id, a_event_id]

            if core1._qa_flush_timer is not None:
                core1._qa_flush_timer.cancel()

            drained = []
            while not buf1._q.empty():
                drained.append(buf1._q.get_nowait())
            assert len(drained) == 2
            buf1._flush(items=drained)

            pending = core1._get_context_pending(core1.get_session_context(sess), "hermes")
            assert pending is not None
            core1._flush_pending_qa(sess, pending)

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT host, session_id, event_id, role, session_source "
                    "FROM public.conversation_stream WHERE session_id = %s ORDER BY id",
                    (sess,),
                )
                cs_rows = cur.fetchall()
                assert cs_rows == [
                    ("hermes", sess, u_event_id, "user", "feishu"),
                    ("hermes", sess, a_event_id, "assistant", "feishu"),
                ]

                cur.execute(
                    "SELECT id, source_id, merged_event_ids FROM public.qa_pairs "
                    "WHERE session_id = %s ORDER BY id",
                    (sess,),
                )
                qa_rows = cur.fetchall()
                assert len(qa_rows) == 1
                qa_id, qa_source_id, merged_ids = qa_rows[0]
                qa_id = int(qa_id)
                tracker.qa_ids.add(qa_id)
                assert qa_source_id == f"qa_sync/hermes/{sess}/{u_event_id}"
                assert merged_ids == [a_event_id]

            # ── STAGE 2: History re-import (same Hermes session & event IDs)
            export_dir = tmp_path / "hermes_export"
            export_dir.mkdir(parents=True, exist_ok=True)
            export_file = export_dir / "sessions.jsonl"
            export_records = [
                {
                    "id": u_event_id,
                    "session_id": sess,
                    "role": "user",
                    "content": user_msg,
                    "timestamp": ts_user,
                    "turn_id": "t1",
                },
                {
                    "id": a_event_id,
                    "session_id": sess,
                    "role": "assistant",
                    "content": asst_msg,
                    "timestamp": ts_asst,
                    "turn_id": "t1",
                },
            ]
            export_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in export_records) + "\n",
                encoding="utf-8",
            )

            importers.install_pool(pool1)
            import_report = import_auto(
                hosts=["hermes"],
                overrides={"hermes": export_dir},
                dry_run=False,
                profile_dir=tmp_path / "import_profile",
            )
            assert import_report["status"] == "ok", import_report
            assert import_report["totals"]["raw_imported"] == 0
            assert import_report["totals"]["qa_pairs_derived"] == 0

            # Also verify single-row emit_qa_pairs deduplicates against qa_sync/
            single_stats = importers.ImportStats(source_system="hermes")
            emit_qa_pairs(
                pool=pool1,
                pairs=[
                    QAPair(
                        host="hermes",
                        session_id=sess,
                        question=user_msg,
                        answer=asst_msg,
                        q_event_id=u_event_id,
                        turn_id=1,
                        occurred_at=ts_user,
                        source_id=f"qa_import/hermes/{sess}/{u_event_id}",
                    )
                ],
                stats=single_stats,
            )
            assert single_stats.qa_pairs_derived == 0
            assert single_stats.deduped == 1

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM public.conversation_stream WHERE session_id = %s",
                    (sess,),
                )
                assert cur.fetchone()[0] == 2

                cur.execute(
                    "SELECT id, source_id FROM public.qa_pairs WHERE session_id = %s",
                    (sess,),
                )
                qa_after_import = cur.fetchall()
                assert qa_after_import == [(qa_id, f"qa_sync/hermes/{sess}/{u_event_id}")]

            # ── STAGE 3: Correction (Topic V2 consolidation + explicit memory correct) ─
            # Stop core1's background topic worker so our deterministic Stage 3
            # consolidate_pg_incremental call does not contend on the advisory lock.
            if hasattr(core1, "_stop_topic_v2_worker"):
                core1._stop_topic_v2_worker(timeout=2.0)

            # Seed the Topic V2 watermark just before qa_id so consolidate_pg_incremental
            # processes our newly persisted QA row through the production Topic V2 writer.
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.topic_v2_state (state_key, last_qa_id, topic_count, updated_at) "
                    "VALUES ('default', %s, 0, NOW()) "
                    "ON CONFLICT (state_key) DO UPDATE SET last_qa_id = EXCLUDED.last_qa_id, updated_at = NOW()",
                    (qa_id - 1,),
                )
            conn.commit()

            topic_state_dir = tmp_path / "topic_v2_state"
            topic_state_dir.mkdir(parents=True, exist_ok=True)
            consolidation_res = consolidate_pg_incremental(
                store1,
                embed_fn=lambda text: call_embedding(text, embed_cfg, cache=False),
                llm_fn=None,
                state_dir=topic_state_dir,
                dry_run=False,
                embed_model=str(embed_cfg.get("model") or ""),
                backfill_history=False,
            )
            assert consolidation_res["processed_qas"] >= 1, consolidation_res
            assert consolidation_res["upserted_topics"] >= 1, consolidation_res

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT e.topic_id, e.claim_id "
                    "FROM public.topic_claim_evidence e "
                    "WHERE e.qa_id = %s "
                    "ORDER BY e.topic_id, e.claim_id LIMIT 1",
                    (qa_id,),
                )
                ev_row = cur.fetchone()
                assert ev_row is not None, "consolidate_pg_incremental must create topic_claim_evidence for qa_id"
                t1_id, claim_id = str(ev_row[0]), str(ev_row[1])
                tracker.topic_ids.add(t1_id)
                tracker.claim_ids.add(claim_id)

            writer = ActiveMemoryWriter(pool=pool1, embed_cfg=embed_cfg)
            created_a = writer.create(
                category="facts",
                title=f"{_PREFIX}{domain_anchor}_fact",
                content=initial_fact,
                memory_id=mem_a_id,
                provenance={"source_qa_id": str(qa_id), "test_prefix": _PREFIX},
            )
            assert created_a.success is True, created_a

            corr_res = writer.correct(
                mem_a_id,
                corrected_fact,
                authority=REQUIRED_CORRECTION_AUTHORITY,
                correction_reason="migrated backend from sqlite legacy to pg16 pgvector",
            )
            assert corr_res["success"] is True, corr_res
            assert corr_res["derived_propagation"] == di.DERIVED_PROPAGATION_APPLIED, corr_res
            mem_b_id = corr_res["new_memory_id"]
            rel_id = corr_res["relation"]["relation_id"]
            cor_id = corr_res["relation"]["correction_id"]
            tracker.memory_ids.add(mem_b_id)
            tracker.relation_ids.add(rel_id)

            cor_invs = di.list_invalidations(pool1, correction_id=cor_id)
            t1_inv_id = None
            for inv in cor_invs:
                tracker.invalidation_ids.add(inv["invalidation_id"])
                if inv.get("derived_kind") == di.DERIVED_KIND_TOPIC and inv.get("derived_id"):
                    tracker.topic_ids.add(str(inv["derived_id"]))
                    if str(inv["derived_id"]) == t1_id:
                        t1_inv_id = inv["invalidation_id"]
            assert t1_inv_id is not None, cor_invs
            assert t1_id in di.invalidated_ids(pool1, di.DERIVED_KIND_TOPIC)

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT status FROM public.explicit_memories WHERE memory_id = %s",
                    (mem_a_id,),
                )
                assert cur.fetchone()[0] == "archived"
                cur.execute(
                    "SELECT status, content FROM public.explicit_memories WHERE memory_id = %s",
                    (mem_b_id,),
                )
                row_b = cur.fetchone()
                assert row_b == ("active", corrected_fact)
                cur.execute(
                    "SELECT from_memory_id, to_memory_id, relation_type "
                    "FROM public.memory_relations WHERE relation_id = %s",
                    (rel_id,),
                )
                assert cur.fetchone() == (mem_a_id, mem_b_id, "supersedes")

            # ── STAGE 4: Archive (obsolete explicit memory + invalidation) ─
            t_obs_title = f"{_PREFIX}{domain_anchor}_obsolete_topic"
            t_obs_summary = f"Obsolete scratchpad summary: {obsolete_fact}"
            t_obs_body = f"Obsolete details: {obsolete_fact} for {query_text}"
            t_obs_vec = call_embedding(
                f"{t_obs_title} {t_obs_summary} {t_obs_body}", embed_cfg, cache=False
            )
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.topics "
                    "(topic_id, title, summary, body, keywords, status, embedding) "
                    "VALUES (%s, %s, %s, %s, ARRAY[%s, 'obsolete'], 'active', %s::vector)",
                    (
                        t_obs_id,
                        t_obs_title,
                        t_obs_summary,
                        t_obs_body,
                        domain_anchor,
                        _vec_literal(t_obs_vec),
                    ),
                )
                cur.execute(
                    "INSERT INTO public.topic_entries (topic_id, source_qa_id, question, answer) "
                    "VALUES (%s, %s, %s, %s)",
                    (t_obs_id, qa_id, user_msg, obsolete_fact),
                )
            conn.commit()

            created_obs = writer.create(
                category="facts",
                title=f"{_PREFIX}{domain_anchor}_obsolete_fact",
                content=obsolete_fact,
                memory_id=mem_obs_id,
                provenance={"source_qa_id": str(qa_id), "test_prefix": _PREFIX},
            )
            assert created_obs.success is True, created_obs

            arch_res = writer.archive(mem_obs_id)
            assert arch_res.found is True
            assert arch_res.archived is True
            assert arch_res.status == "archived"
            assert arch_res.derived_propagation == di.DERIVED_PROPAGATION_APPLIED

            arc_cid = di.archive_correction_id(mem_obs_id)
            arc_invs = di.list_invalidations(pool1, correction_id=arc_cid)
            for inv in arc_invs:
                tracker.invalidation_ids.add(inv["invalidation_id"])
                if inv.get("derived_kind") == di.DERIVED_KIND_TOPIC and inv.get("derived_id"):
                    tracker.topic_ids.add(str(inv["derived_id"]))
            assert t_obs_id in di.invalidated_ids(pool1, di.DERIVED_KIND_TOPIC)

            # ── STAGE 5: Topic rebuild (deterministic provider) ────────────
            t2_title = f"{_PREFIX}{domain_anchor}_rebuilt_topic"
            t2_summary = f"Current architecture summary: {corrected_fact}"
            t2_body = f"Authoritative rebuilt notes: {corrected_fact} for {query_text}"

            rebuild_out = dr.rebuild_topic(
                pool1,
                correction_id=cor_id,
                invalidation_id=t1_inv_id,
                provider=lambda ctx: {
                    "title": t2_title,
                    "summary": t2_summary,
                    "body": t2_body,
                    "keywords": [domain_anchor, "postgres16", "pgvector"],
                },
            )
            assert rebuild_out["success"] is True, rebuild_out
            assert rebuild_out["counts"]["rebuilt"] == 1
            t2_id = rebuild_out["replacement_derived_id"]
            assert t2_id and t2_id != t1_id
            tracker.topic_ids.add(t2_id)

            # Index the rebuilt topic via the canonical embedding backfill pipeline
            backfill_stats = backfill_table(
                conn,
                "topics",
                embed_cfg=embed_cfg,
                apply=True,
                limit=500,
            )
            assert backfill_stats.repaired >= 1, backfill_stats.as_dict()
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT embedding IS NOT NULL FROM public.topics WHERE topic_id = %s",
                    (t2_id,),
                )
                has_emb_row = cur.fetchone()
                assert has_emb_row is not None and has_emb_row[0] is True, (
                    f"backfill_table did not populate embedding for rebuilt topic {t2_id}"
                )
                cur.execute(
                    "SELECT state, replacement_derived_id FROM public.derived_memory_invalidations "
                    "WHERE correction_id = %s AND derived_id = %s",
                    (cor_id, t1_id),
                )
                inv_state, rep_id = cur.fetchone()
                assert inv_state == di.STATE_REBUILT
                assert rep_id == t2_id
            conn.commit()

            # ── STAGE 6: Simulated process restart ─────────────────────────
            if core1._qa_flush_timer is not None:
                core1._qa_flush_timer.cancel()
            buf1.shutdown(timeout=0.5)
            buf1 = None
            pool1.shutdown()
            pool1 = None
            core1 = None
            emb_mod._EMBED_CACHE.clear()

            # Construct fresh pool, embed store, and V3Core on the same DSN
            pool2 = PgPool(
                connect=lambda: _REAL_CONNECT(_TEST_DSN),
                min_connections=1,
                max_connections=4,
            )
            store2 = PgEmbedStore(cfg, pool=pool2)
            monkeypatch.setattr(store2, "open_side_connection", _open_side_conn)
            core2 = V3Core(effective_config=cfg, pg_pool=pool2)
            core2._pg = store2

            # ── Provenance resolution after restart (RESOLVE_OK) ───────────
            with conn.cursor() as cur:
                resolved = er.resolve_batch(cur, [f"qa_{qa_id}", ("claim", claim_id)])
                by_id = {(r.artifact_kind, r.artifact_id): r for r in resolved}
                qa_res = by_id[("qa", str(qa_id))]
                claim_res = by_id[("topic_claim", claim_id)]
                assert qa_res.source_status == er.RESOLVE_OK, qa_res
                assert set(qa_res.roles) == {"user", "assistant"}
                assert qa_res.sources[0].session_source == "feishu"
                assert claim_res.source_status == er.RESOLVE_OK, claim_res

            # ── Read parity across all 5 read surfaces ────────────────────
            # 1. core2.prefetch
            prefetch_hits = core2.prefetch(query_text, limit=5)
            # 2. handle_v3_search
            search_res = json.loads(
                handle_v3_search(
                    {"query": query_text, "limit": 5},
                    pool=pool2,
                    effective_config=cfg,
                    core=core2,
                )
            )
            # 3. handle_v3_get(target='search')
            get_search_res = json.loads(
                handle_v3_get(
                    {"target": "search", "query": query_text, "limit": 5},
                    pool=pool2,
                    effective_config=cfg,
                    core=core2,
                )
            )
            # 4. MCP memory_recall via MCPGateway
            mcp_identity = MCPCallerIdentity(
                harness="mcp-e2e",
                machine_id="pg16-ci",
                permission_tier="full",
                allow_unscoped=True,
            )
            mcp_gateway = MCPGateway(core2, mcp_identity)
            mcp_recall_res = json.loads(
                mcp_gateway.call_tool(
                    "memory_recall",
                    {"query": query_text, "limit": 5, "format": "envelope"},
                )
            )
            # 5. v3_prefetch via serve._dispatch_tool
            v3_prefetch_raw = _dispatch_tool(
                core2,
                "v3_prefetch",
                {"query": query_text, "limit": 5, "format": "json"},
            )
            v3_prefetch_hits = json.loads(v3_prefetch_raw)

            assert search_res["success"] is True, search_res
            assert get_search_res["success"] is True, get_search_res
            assert search_res["results"], search_res
            assert get_search_res["results"] == search_res["results"]
            assert mcp_recall_res["success"] is True, mcp_recall_res
            assert mcp_recall_res["read_only"] is True
            assert mcp_recall_res["do_not_re_store"] is True
            assert mcp_recall_res["hit_count"] >= 1, mcp_recall_res
            assert isinstance(v3_prefetch_hits, list) and v3_prefetch_hits, v3_prefetch_hits

            prefetch_blob = _collect_text_blobs(prefetch_hits)
            search_blob = _collect_text_blobs(search_res["results"])
            get_search_blob = _collect_text_blobs(get_search_res["results"])
            mcp_recall_blob = _collect_text_blobs(
                {
                    "items": mcp_recall_res["items"],
                    "envelope_text": mcp_recall_res["envelope_text"],
                }
            )
            v3_prefetch_blob = _collect_text_blobs(v3_prefetch_hits)

            for surface_name, raw_items, blob in (
                ("prefetch", prefetch_hits, prefetch_blob),
                ("v3_search", search_res["results"], search_blob),
                ("v3_get(target='search')", get_search_res["results"], get_search_blob),
                ("mcp:memory_recall", mcp_recall_res["items"], mcp_recall_blob),
                ("serve:v3_prefetch", v3_prefetch_hits, v3_prefetch_blob),
            ):
                returned_ids = _collect_source_ids(raw_items)
                assert t1_id not in returned_ids and f"topic_{t1_id}" not in returned_ids, (
                    f"{surface_name} returned invalidated topic {t1_id} in source_ids={returned_ids}"
                )
                assert t_obs_id not in returned_ids and f"topic_{t_obs_id}" not in returned_ids, (
                    f"{surface_name} returned archived topic {t_obs_id} in source_ids={returned_ids}"
                )
                assert corrected_fact in blob, (
                    f"{surface_name} missing corrected fact; got: {blob[:500]}"
                )
                assert initial_fact not in blob, (
                    f"{surface_name} leaked superseded fact; got: {blob[:500]}"
                )
                assert obsolete_fact not in blob, (
                    f"{surface_name} leaked archived fact; got: {blob[:500]}"
                )
                assert t1_id not in blob, f"{surface_name} leaked invalidated topic {t1_id}"
                assert t_obs_id not in blob, f"{surface_name} leaked archived topic {t_obs_id}"
        finally:
            importers.install_pool(prev_importer_pool)
            emb_mod._EMBED_CACHE.clear()
            if core1 is not None:
                if hasattr(core1, "_stop_topic_v2_worker"):
                    core1._stop_topic_v2_worker(timeout=1.0)
                if core1._qa_flush_timer is not None:
                    core1._qa_flush_timer.cancel()
            if buf1 is not None:
                buf1.shutdown(timeout=0.5)
            if pool1 is not None:
                pool1.shutdown()
            if core2 is not None:
                if hasattr(core2, "_stop_topic_v2_worker"):
                    core2._stop_topic_v2_worker(timeout=1.0)
                if core2._qa_flush_timer is not None:
                    core2._qa_flush_timer.cancel()
            if pool2 is not None:
                pool2.shutdown()
            _cleanup_tracked(conn, tracker)

        # Verify cleanup left 0 leaked rows
        _assert_zero_leaked_rows(conn, tracker)


# ---------------------------------------------------------------------------
# Additional PG16 acceptance gates:
#   - Upgrade-in-the-loop + pg_index.indisvalid + unified doctor
#   - Scoped multi-project & multi-agent isolation across all 5 read surfaces
#   - Confidence-gated abstention + temporal freshness ranking
# ---------------------------------------------------------------------------

_REQUIRED_OK_DOCTOR_CHECKS: tuple[str, ...] = (
    "db_reachable",
    "pg_version",
    "pgvector_available",
    "schema_tables",
    "schema_columns_and_ledger",
    "db_backlogs",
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
    "mcp_http_auth",
    "host_adapters",
    "hermes_adapter",
    "runtime_integrity",
    "providers_config",
})


def _make_pg_url(parts: dict[str, Any], dbname: str) -> str:
    """Build a postgresql:// URL for a disposable database on the test PG16 server."""
    from urllib.parse import quote

    user = quote(str(parts.get("user") or ""), safe="")
    password = quote(str(parts.get("password") or ""), safe="")
    host = str(parts.get("host") or "127.0.0.1")
    port = int(parts.get("port") or 5432)
    auth = f"{user}:{password}@" if password else (f"{user}@" if user else "")
    return f"postgresql://{auth}{host}:{port}/{dbname}"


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


def _assert_unified_doctor_healthy(dsn: str) -> dict[str, Any]:
    """Run read-only run_unified_doctor and assert zero fails and zero unallowlisted warns."""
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


def test_pg16_upgrade_in_the_loop_recall_and_unified_doctor(tmp_path: Path, monkeypatch):
    """Upgrade-in-the-loop PG16 acceptance stage.

    Starts from the historical pre-upgrade schema snapshot in a disposable DB,
    applies the formal CLI upgrade path (--dry-run -> --apply), verifies
    pg_index.indisvalid and read-only run_unified_doctor health, and confirms
    preserved pre-upgrade memories are recalled accurately after upgrade.
    """
    import io
    import uuid
    from contextlib import redirect_stdout
    from test_schema_old_install_upgrade import _OLD_INSTALL_SQL
    from v3core import distribution_cli as dc
    from v3core import schema_contract as sc

    cache_dir = tmp_path / "upgrade_topic_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    _install_deterministic_embeddings(monkeypatch, cache_dir)
    # Allow formal CLI upgrade and read-only unified doctor to connect to the disposable DB.
    monkeypatch.setattr(psycopg2, "connect", _REAL_CONNECT)

    temp_db = f"hpmig_e2e_{uuid.uuid4().hex[:8]}"
    upgrade_dsn = _make_pg_url(_DSN_PARTS, temp_db)

    admin_conn = _REAL_CONNECT(_TEST_DSN)
    admin_conn.autocommit = True
    upg_conn = None
    pool: PgPool | None = None
    core: V3Core | None = None

    anchor = "zephyr_pg16_upgrade_checkpoint"
    preserved_q = f"What replication protocol does {anchor} use?"
    preserved_a = f"{anchor} uses synchronous_quorum_wal_v4 replication."
    preserved_topic_title = f"{_PREFIX}{anchor}_topic"
    preserved_topic_summary = f"Historical architecture summary: {preserved_a}"
    preserved_topic_body = f"Pre-upgrade verified architecture note: {preserved_a}"

    cfg = {
        "basePath": str(tmp_path / "upgrade_core_base"),
        "storage": {
            "embed": {
                "endpoint": "http://127.0.0.1:0/v1/embeddings",
                "model": "deterministic-local-e2e-1024",
                "dim": _EMBED_DIM,
            }
        },
    }
    embed_cfg = build_embed_cfg(cfg)

    try:
        with admin_conn.cursor() as cur:
            cur.execute(f'CREATE DATABASE "{temp_db}"')

        upg_conn = _REAL_CONNECT(upgrade_dsn)
        upg_conn.autocommit = True
        with upg_conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            for stmt in _OLD_INSTALL_SQL:
                cur.execute(stmt)
            for artifact in ("explicit_memories.sql", "qa_embedding_chunks.sql"):
                cur.execute(dc._package_sql(artifact))
            cur.execute(
                "INSERT INTO public.schema_versions (version, description, applied_at) "
                "VALUES ('v0.2', 'historical pre-upgrade install', '2026-09-18T15:38:36+00:00')"
            )
            qa_vec = call_embedding(f"{preserved_q} {preserved_a}", embed_cfg, cache=False)
            topic_vec = call_embedding(
                f"{preserved_topic_title} {preserved_topic_summary} {preserved_topic_body}",
                embed_cfg,
                cache=False,
            )
            cur.execute(
                "INSERT INTO public.qa_pairs (session_id, question, answer, embedding) "
                "VALUES (%s, %s, %s, %s::vector)",
                (f"{_PREFIX}upg_sess", preserved_q, preserved_a, _vec_literal(qa_vec)),
            )
            cur.execute(
                "INSERT INTO public.topics (topic_id, title, summary, body, keywords, status, embedding) "
                "VALUES (%s, %s, %s, %s, ARRAY[%s], 'active', %s::vector)",
                (
                    f"{_PREFIX}t_pre_upg",
                    preserved_topic_title,
                    preserved_topic_summary,
                    preserved_topic_body,
                    anchor,
                    _vec_literal(topic_vec),
                ),
            )

        # Pre-upgrade database must not be ready.
        pre_status = sc.probe(upg_conn)
        assert not pre_status.ready
        assert pre_status.write_blocked

        # Run the formal upgrade CLI path: --dry-run -> --apply.
        def _run_cli(argv: list[str]) -> tuple[int, dict[str, Any]]:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = dc.main(argv)
            return rc, json.loads(buf.getvalue())

        rc_plan, plan = _run_cli(["upgrade", "--target", upgrade_dsn, "--dry-run"])
        assert rc_plan in (0, 1), plan
        sha = plan["plan_sha256"]

        rc_apply, applied = _run_cli(
            [
                "upgrade", "--target", upgrade_dsn, "--apply",
                "--allow-production-write", "--confirm-plan-sha", sha,
            ]
        )
        assert rc_apply == 0, applied
        assert applied["result"]["applied"] is True, applied

        # Post-upgrade schema contract, index validity, and unified doctor health.
        post_status = sc.probe(upg_conn)
        assert post_status.ready, post_status.summary()
        assert not post_status.write_blocked
        assert post_status.missing_ledger_versions == ()
        _assert_all_public_indexes_valid(upg_conn)
        _assert_unified_doctor_healthy(upgrade_dsn)

        # Recall preserved pre-upgrade data over a fresh PgPool + V3Core on the upgraded DB.
        def _open_upg_side_conn():
            c = _REAL_CONNECT(upgrade_dsn)
            c.autocommit = True
            return c

        pool = PgPool(
            connect=lambda: _REAL_CONNECT(upgrade_dsn),
            min_connections=1,
            max_connections=4,
        )
        store = PgEmbedStore(cfg, pool=pool)
        monkeypatch.setattr(store, "open_side_connection", _open_upg_side_conn)
        core = V3Core(effective_config=cfg, pg_pool=pool)
        core._pg = store

        query_text = f"{anchor} replication protocol"
        prefetch_hits = core.prefetch(query_text, limit=5)
        search_res = json.loads(
            handle_v3_search({"query": query_text, "limit": 5}, pool=pool, effective_config=cfg, core=core)
        )
        get_search_res = json.loads(
            handle_v3_get(
                {"target": "search", "query": query_text, "limit": 5},
                pool=pool,
                effective_config=cfg,
                core=core,
            )
        )
        v3_prefetch_hits = json.loads(
            _dispatch_tool(core, "v3_prefetch", {"query": query_text, "limit": 5, "format": "json"})
        )

        assert prefetch_hits, "prefetch must recall preserved pre-upgrade data"
        assert search_res["success"] is True and search_res["results"], search_res
        assert get_search_res["success"] is True and get_search_res["results"], get_search_res
        assert isinstance(v3_prefetch_hits, list) and v3_prefetch_hits, v3_prefetch_hits

        for surface_name, payload in (
            ("prefetch", prefetch_hits),
            ("v3_search", search_res["results"]),
            ("v3_get(target='search')", get_search_res["results"]),
            ("serve:v3_prefetch", v3_prefetch_hits),
        ):
            blob = _collect_text_blobs(payload)
            assert "synchronous_quorum_wal_v4" in blob, (
                f"{surface_name} missing preserved pre-upgrade fact after upgrade; got: {blob[:400]}"
            )
    finally:
        emb_mod._EMBED_CACHE.clear()
        if core is not None:
            if hasattr(core, "_stop_topic_v2_worker"):
                core._stop_topic_v2_worker(timeout=1.0)
            if core._qa_flush_timer is not None:
                core._qa_flush_timer.cancel()
        if pool is not None:
            pool.shutdown()
        if upg_conn is not None:
            try:
                upg_conn.close()
            except Exception:
                pass
        try:
            with admin_conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = %s AND pid <> pg_backend_pid()",
                    (temp_db,),
                )
                cur.execute(f'DROP DATABASE IF EXISTS "{temp_db}"')
        finally:
            admin_conn.close()


def test_pg16_scoped_multi_project_and_multi_agent_isolation(tmp_path: Path, monkeypatch):
    """Strict multi-project and multi-agent isolation across all 5 read surfaces on live PG16.

    Runs strictly scoped (allow_unscoped=False) and proves that project A and
    agent A memories never leak to project B or agent B across prefetch,
    v3_search, v3_get(target='search'), MCP memory_recall, and serve v3_prefetch,
    while preserving read_only=True, do_not_re_store=True, and anti-echo rejection.
    """
    from v3core.anti_echo import ERR_ECHO_RECAPTURE_REJECTED
    from v3core.memory_scope import ReadContext

    cache_dir = tmp_path / "scoped_topic_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    _install_deterministic_embeddings(monkeypatch, cache_dir)

    proj_a = f"{_PREFIX}proj_alpha"
    proj_b = f"{_PREFIX}proj_beta"
    agent_a = f"{_PREFIX}agent_one"
    agent_b = f"{_PREFIX}agent_two"

    shared_anchor = "obsidian_vault_mesh_routing"
    fact_proj_a = f"{shared_anchor} project_alpha_secret_token_x91"
    fact_agent_a = f"{shared_anchor} agent_one_private_token_a77"
    fact_proj_b = f"{shared_anchor} project_beta_secret_token_y42"
    fact_agent_b = f"{shared_anchor} agent_two_private_token_b88"
    fact_proj_a_agent_b = f"{shared_anchor} agent_two_in_alpha_token_c55"

    mem_proj_a = f"{_PREFIX}mem_proj_a"
    mem_agent_a = f"{_PREFIX}mem_agent_a"
    mem_proj_b = f"{_PREFIX}mem_proj_b"
    mem_agent_b = f"{_PREFIX}mem_agent_b"
    mem_proj_a_agent_b = f"{_PREFIX}mem_proj_a_agent_b"
    sess_a = f"{_PREFIX}sess_proj_a"
    sess_b = f"{_PREFIX}sess_proj_b"

    tracker = _LifecycleTracker(
        session_ids={sess_a, sess_b},
        memory_ids={mem_proj_a, mem_agent_a, mem_proj_b, mem_agent_b, mem_proj_a_agent_b},
    )

    def _make_scoped_cfg(project_id: str, agent_id: str) -> dict[str, Any]:
        return {
            "basePath": str(tmp_path / f"core_{project_id}_{agent_id}"),
            "body": {
                "project_id": project_id,
                "agent_id": agent_id,
                "default_scope": "project",
            },
            "prefetch": {
                "scoped_qa_recall": True,
            },
            "storage": {
                "embed": {
                    "endpoint": "http://127.0.0.1:0/v1/embeddings",
                    "model": "deterministic-local-e2e-1024",
                    "dim": _EMBED_DIM,
                }
            },
        }

    base_cfg = _make_scoped_cfg(proj_a, agent_a)
    embed_cfg = build_embed_cfg(base_cfg)

    def _open_side_conn():
        c = _REAL_CONNECT(_TEST_DSN)
        c.autocommit = True
        return c

    pool: PgPool | None = None
    cores: list[V3Core] = []

    with closing(_REAL_CONNECT(_TEST_DSN)) as conn:
        _cleanup_tracked(conn, tracker)
        try:
            pool = PgPool(
                connect=lambda: _REAL_CONNECT(_TEST_DSN),
                min_connections=1,
                max_connections=4,
            )
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=embed_cfg)

            for mid, title_suffix, content, prov in (
                (
                    mem_proj_a,
                    "proj_a_fact",
                    fact_proj_a,
                    {"scope": "project", "project_id": proj_a, "agent_id": agent_a, "test_prefix": _PREFIX},
                ),
                (
                    mem_agent_a,
                    "agent_a_fact",
                    fact_agent_a,
                    {"scope": "agent", "project_id": proj_a, "agent_id": agent_a, "test_prefix": _PREFIX},
                ),
                (
                    mem_proj_b,
                    "proj_b_fact",
                    fact_proj_b,
                    {"scope": "project", "project_id": proj_b, "agent_id": agent_b, "test_prefix": _PREFIX},
                ),
                (
                    mem_agent_b,
                    "agent_b_fact",
                    fact_agent_b,
                    {"scope": "agent", "project_id": proj_b, "agent_id": agent_b, "test_prefix": _PREFIX},
                ),
                (
                    mem_proj_a_agent_b,
                    "proj_a_agent_b_fact",
                    fact_proj_a_agent_b,
                    {"scope": "agent", "project_id": proj_a, "agent_id": agent_b, "test_prefix": _PREFIX},
                ),
            ):
                res = writer.create(
                    category="facts",
                    title=f"{_PREFIX}{shared_anchor}_{title_suffix}",
                    content=content,
                    memory_id=mid,
                    provenance=prov,
                )
                assert res.success is True, res

            # Also seed scoped qa_pairs rows for Project A and Project B to exercise scoped QA recall.
            qa_a_text = f"{shared_anchor} qa_alpha_only_secret_q11"
            qa_b_text = f"{shared_anchor} qa_beta_only_secret_q22"
            qa_a_vec = call_embedding(qa_a_text, embed_cfg, cache=False)
            qa_b_vec = call_embedding(qa_b_text, embed_cfg, cache=False)
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.qa_pairs "
                    "(source_id, session_id, question, answer, embedding, scope, project_id, agent_id) "
                    "VALUES (%s, %s, %s, %s, %s::vector, 'project', %s, %s) RETURNING id",
                    (
                        f"qa_sync/e2e/{sess_a}/ev1",
                        sess_a,
                        f"What is {shared_anchor}?",
                        qa_a_text,
                        _vec_literal(qa_a_vec),
                        proj_a,
                        agent_a,
                    ),
                )
                tracker.qa_ids.add(int(cur.fetchone()[0]))
                cur.execute(
                    "INSERT INTO public.qa_pairs "
                    "(source_id, session_id, question, answer, embedding, scope, project_id, agent_id) "
                    "VALUES (%s, %s, %s, %s, %s::vector, 'project', %s, %s) RETURNING id",
                    (
                        f"qa_sync/e2e/{sess_b}/ev1",
                        sess_b,
                        f"What is {shared_anchor}?",
                        qa_b_text,
                        _vec_literal(qa_b_vec),
                        proj_b,
                        agent_b,
                    ),
                )
                tracker.qa_ids.add(int(cur.fetchone()[0]))
            conn.commit()

            def _build_scoped_core(project_id: str, agent_id: str) -> tuple[dict[str, Any], V3Core]:
                scfg = _make_scoped_cfg(project_id, agent_id)
                store = PgEmbedStore(scfg, pool=pool)
                monkeypatch.setattr(store, "open_side_connection", _open_side_conn)
                c = V3Core(effective_config=scfg, pg_pool=pool)
                c._pg = store
                cores.append(c)
                return scfg, c

            query_text = shared_anchor
            scenarios = [
                (
                    "proj_a/agent_a",
                    proj_a,
                    agent_a,
                    [fact_proj_a, fact_agent_a],
                    [fact_proj_b, fact_agent_b, fact_proj_a_agent_b, qa_b_text],
                ),
                (
                    "proj_b/agent_b",
                    proj_b,
                    agent_b,
                    [fact_proj_b, fact_agent_b],
                    [fact_proj_a, fact_agent_a, qa_a_text],
                ),
                (
                    "proj_a/agent_b",
                    proj_a,
                    agent_b,
                    [fact_proj_a, fact_proj_a_agent_b],
                    [fact_agent_a, fact_proj_b, qa_b_text],
                ),
            ]

            for label, pid, aid, must_include, must_exclude in scenarios:
                scfg, score = _build_scoped_core(pid, aid)
                rctx = ReadContext(project_id=pid, agent_id=aid)

                # 1. core.prefetch
                prefetch_hits = score.prefetch(query_text, limit=10, read_context=rctx)
                # 2. handle_v3_search
                search_res = json.loads(
                    handle_v3_search(
                        {"query": query_text, "limit": 10, "project_id": pid, "agent_id": aid},
                        pool=pool,
                        effective_config=scfg,
                        core=score,
                    )
                )
                # 3. handle_v3_get(target='search')
                get_search_res = json.loads(
                    handle_v3_get(
                        {
                            "target": "search",
                            "query": query_text,
                            "limit": 10,
                            "project_id": pid,
                            "agent_id": aid,
                        },
                        pool=pool,
                        effective_config=scfg,
                        core=score,
                    )
                )
                # 4. MCP memory_recall via MCPGateway (strictly scoped: allow_unscoped=False)
                mcp_identity = MCPCallerIdentity(
                    harness="mcp-e2e-scoped",
                    machine_id="pg16-ci",
                    project_id=pid,
                    agent_id=aid,
                    permission_tier="scoped_write",
                    allow_unscoped=False,
                )
                assert mcp_identity.is_unscoped is False
                mcp_gateway = MCPGateway(score, mcp_identity)
                mcp_recall_res = json.loads(
                    mcp_gateway.call_tool(
                        "memory_recall",
                        {"query": query_text, "limit": 10, "format": "envelope"},
                    )
                )
                # 5. serve._dispatch_tool('v3_prefetch')
                v3_prefetch_hits = json.loads(
                    _dispatch_tool(score, "v3_prefetch", {"query": query_text, "limit": 10, "format": "json"})
                )

                assert search_res["success"] is True and search_res.get("scope_bound") is True, search_res
                assert get_search_res["success"] is True and get_search_res.get("scope_bound") is True, get_search_res
                assert mcp_recall_res["success"] is True, mcp_recall_res
                assert mcp_recall_res["read_only"] is True
                assert mcp_recall_res["do_not_re_store"] is True
                assert mcp_recall_res["hit_count"] >= 1, mcp_recall_res
                assert isinstance(v3_prefetch_hits, list) and v3_prefetch_hits, v3_prefetch_hits

                # Anti-echo guard: attempting to re-store the recalled envelope must be rejected.
                echo_res = json.loads(
                    mcp_gateway.call_tool(
                        "memory_remember",
                        {
                            "category": "facts",
                            "title": f"{_PREFIX}echo_attempt",
                            "content": mcp_recall_res["envelope_text"],
                            "scope": "project",
                        },
                    )
                )
                assert echo_res["success"] is False
                assert echo_res.get("error_code") == ERR_ECHO_RECAPTURE_REJECTED, echo_res

                surfaces = (
                    ("prefetch", prefetch_hits),
                    ("v3_search", search_res["results"]),
                    ("v3_get(target='search')", get_search_res["results"]),
                    (
                        "mcp:memory_recall",
                        {"items": mcp_recall_res["items"], "envelope_text": mcp_recall_res["envelope_text"]},
                    ),
                    ("serve:v3_prefetch", v3_prefetch_hits),
                )
                for sname, payload in surfaces:
                    blob = _collect_text_blobs(payload)
                    for expected_fact in must_include:
                        assert expected_fact in blob, (
                            f"[{label}] {sname} missing expected scoped fact {expected_fact!r}; got: {blob[:500]}"
                        )
                    for forbidden_fact in must_exclude:
                        assert forbidden_fact not in blob, (
                            f"[{label}] {sname} LEAKED cross-scope fact {forbidden_fact!r}; got: {blob[:500]}"
                        )
        finally:
            emb_mod._EMBED_CACHE.clear()
            for c in cores:
                if hasattr(c, "_stop_topic_v2_worker"):
                    c._stop_topic_v2_worker(timeout=1.0)
                if c._qa_flush_timer is not None:
                    c._qa_flush_timer.cancel()
            if pool is not None:
                pool.shutdown()
            _cleanup_tracked(conn, tracker)

        _assert_zero_leaked_rows(conn, tracker)


def test_pg16_confidence_gated_abstention_and_temporal_freshness(tmp_path: Path, monkeypatch):
    """Live PG16 assertions for confidence-gated abstention and temporal freshness ranking.

    1. Verifies resolve_abstention_config thresholds drop unrelated low-confidence
       candidates (abstaining with 0 hits) while admitting high-confidence matches.
    2. Verifies temporal freshness half-life decay ranks a recent active memory
       strictly ahead of an otherwise equivalent stale memory (180 days old).
    """
    from v3core.config_model import resolve_abstention_config
    from v3core.memory_scope import ReadContext

    cache_dir = tmp_path / "abs_fresh_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    _install_deterministic_embeddings(monkeypatch, cache_dir)

    scope_proj = f"{_PREFIX}abs_fresh_proj"
    scope_agent = f"{_PREFIX}abs_fresh_agent"

    cfg = {
        "basePath": str(tmp_path / "abs_fresh_core"),
        "half_life": 30,
        "body": {
            "project_id": scope_proj,
            "agent_id": scope_agent,
            "default_scope": "project",
        },
        "prefetch": {
            "scoped_qa_recall": True,
            "abstention_enabled": True,
            "min_rerank_score": 0.15,
            "min_rrf_score": 0.005,
            "min_vector_cosine": 0.30,
            "min_claim_lex_score": 0.05,
        },
        "storage": {
            "embed": {
                "endpoint": "http://127.0.0.1:0/v1/embeddings",
                "model": "deterministic-local-e2e-1024",
                "dim": _EMBED_DIM,
            }
        },
    }

    abs_cfg = resolve_abstention_config(cfg)
    assert abs_cfg == {
        "abstention_enabled": True,
        "min_rerank_score": pytest.approx(0.15),
        "min_rrf_score": pytest.approx(0.005),
        "min_vector_cosine": pytest.approx(0.30),
        "min_keyword_score": pytest.approx(0.60),
        "min_claim_lex_score": pytest.approx(0.05),
        "rerank_single_candidate": False,
    }

    embed_cfg = build_embed_cfg(cfg)

    freshness_anchor = "cobalt_scheduler_heartbeat_interval"
    stale_mem_id = f"{_PREFIX}mem_stale_10d"
    ancient_mem_id = f"{_PREFIX}mem_ancient_180d"
    fresh_mem_id = f"{_PREFIX}mem_fresh_1h"
    stale_content = f"{freshness_anchor} legacy_interval_300s"
    ancient_content = f"{freshness_anchor} ancient_interval_900s"
    fresh_content = f"{freshness_anchor} current_interval_15s"

    tracker = _LifecycleTracker(memory_ids={stale_mem_id, ancient_mem_id, fresh_mem_id})

    def _open_side_conn():
        c = _REAL_CONNECT(_TEST_DSN)
        c.autocommit = True
        return c

    pool: PgPool | None = None
    core: V3Core | None = None
    core_no_abs: V3Core | None = None

    with closing(_REAL_CONNECT(_TEST_DSN)) as conn:
        _cleanup_tracked(conn, tracker)
        try:
            pool = PgPool(
                connect=lambda: _REAL_CONNECT(_TEST_DSN),
                min_connections=1,
                max_connections=4,
            )
            store = PgEmbedStore(cfg, pool=pool)
            monkeypatch.setattr(store, "open_side_connection", _open_side_conn)
            core = V3Core(effective_config=cfg, pg_pool=pool)
            core._pg = store

            writer = ActiveMemoryWriter(pool=pool, embed_cfg=embed_cfg)
            prov = {
                "scope": "project",
                "project_id": scope_proj,
                "agent_id": scope_agent,
                "test_prefix": _PREFIX,
            }
            for mid, content in (
                (stale_mem_id, stale_content),
                (ancient_mem_id, ancient_content),
                (fresh_mem_id, fresh_content),
            ):
                res = writer.create(
                    category="facts",
                    title=f"{_PREFIX}{freshness_anchor}_record",
                    content=content,
                    memory_id=mid,
                    provenance=prov,
                )
                assert res.success is True, res

            # Set distinct ages: 180d (decays below min_rrf_score=0.005), 10d (stale but above threshold), 1h (fresh).
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE public.explicit_memories "
                    "SET created_at = NOW() - INTERVAL '180 days', "
                    "    updated_at = NOW() - INTERVAL '180 days' "
                    "WHERE memory_id = %s",
                    (ancient_mem_id,),
                )
                cur.execute(
                    "UPDATE public.explicit_memories "
                    "SET created_at = NOW() - INTERVAL '10 days', "
                    "    updated_at = NOW() - INTERVAL '10 days' "
                    "WHERE memory_id = %s",
                    (stale_mem_id,),
                )
                cur.execute(
                    "UPDATE public.explicit_memories "
                    "SET created_at = NOW() - INTERVAL '1 hour', "
                    "    updated_at = NOW() - INTERVAL '1 hour' "
                    "WHERE memory_id = %s",
                    (fresh_mem_id,),
                )
            conn.commit()

            rctx = ReadContext(project_id=scope_proj, agent_id=scope_agent)

            # 1. Temporal freshness: recent (1h) memory must rank strictly ahead of stale (10d) memory.
            fresh_hits = core.prefetch(freshness_anchor, limit=5, read_context=rctx)
            assert len(fresh_hits) >= 2, fresh_hits
            hit_by_mid = {}
            rank_by_mid = {}
            for idx, h in enumerate(fresh_hits):
                sid = str(h.get("source_id") or "")
                text = json.dumps(h, ensure_ascii=False)
                if fresh_mem_id in sid or fresh_content in text:
                    hit_by_mid[fresh_mem_id] = h
                    rank_by_mid[fresh_mem_id] = idx
                elif stale_mem_id in sid or stale_content in text:
                    hit_by_mid[stale_mem_id] = h
                    rank_by_mid[stale_mem_id] = idx
                elif ancient_mem_id in sid or ancient_content in text:
                    hit_by_mid[ancient_mem_id] = h
                    rank_by_mid[ancient_mem_id] = idx

            assert fresh_mem_id in rank_by_mid and stale_mem_id in rank_by_mid, fresh_hits
            assert rank_by_mid[fresh_mem_id] < rank_by_mid[stale_mem_id], (
                f"expected fresh memory ({fresh_mem_id}) to outrank stale memory ({stale_mem_id}); "
                f"hits={fresh_hits}"
            )
            fresh_score = float(hit_by_mid[fresh_mem_id].get("score", hit_by_mid[fresh_mem_id].get("rrf_score", 0.0)))
            stale_score = float(hit_by_mid[stale_mem_id].get("score", hit_by_mid[stale_mem_id].get("rrf_score", 0.0)))
            assert fresh_score > stale_score, (
                f"expected fresh score > stale score; fresh={hit_by_mid[fresh_mem_id]}, "
                f"stale={hit_by_mid[stale_mem_id]}"
            )

            # 2. Confidence-gated abstention (#274 decoupled pre-decay confidence from post-decay ranking):
            #    (a) The genuinely matching 180d ancient memory decays below min_rrf_score=0.005 post-decay,
            #        yet remains admitted behind fresh (1h) and stale (10d) memories because its pre-decay
            #        confidence passed.
            assert ancient_mem_id in rank_by_mid, (
                f"expected pre-decay confidence (#274) to keep matching ancient memory "
                f"({ancient_mem_id}); hits={fresh_hits}"
            )
            assert rank_by_mid[fresh_mem_id] < rank_by_mid[stale_mem_id] < rank_by_mid[ancient_mem_id], (
                f"expected strict recency ordering fresh < stale < ancient; hits={fresh_hits}"
            )
            ancient_score = float(hit_by_mid[ancient_mem_id].get("score", hit_by_mid[ancient_mem_id].get("rrf_score", 0.0)))
            assert fresh_score > stale_score > ancient_score and ancient_score < 0.005, (
                f"expected fresh > stale > ancient (<0.005); scores={(fresh_score, stale_score, ancient_score)}"
            )
            cfg_no_abs = {
                **cfg,
                "prefetch": {**cfg["prefetch"], "abstention_enabled": False},
            }
            assert resolve_abstention_config(cfg_no_abs)["abstention_enabled"] is False
            store_no_abs = PgEmbedStore(cfg_no_abs, pool=pool)
            monkeypatch.setattr(store_no_abs, "open_side_connection", _open_side_conn)
            core_no_abs = V3Core(effective_config=cfg_no_abs, pg_pool=pool)
            core_no_abs._pg = store_no_abs
            unfiltered_hits = core_no_abs.prefetch(freshness_anchor, limit=5, read_context=rctx)
            unfiltered_ids = _collect_source_ids(unfiltered_hits)
            assert ancient_mem_id in unfiltered_ids, (
                f"expected ancient memory ({ancient_mem_id}) when abstention_enabled=False; got {unfiltered_hits}"
            )

            #    (b) Completely unrelated query must abstain with 0 hits.
            unrelated_query = "xylophone_maritime_botanical_origami_constellation"
            abstain_hits = core.prefetch(unrelated_query, limit=5, read_context=rctx)
            assert abstain_hits == [], (
                f"expected confidence-gated abstention (0 hits) for unrelated query, got: {abstain_hits}"
            )
        finally:
            emb_mod._EMBED_CACHE.clear()
            for c in (core, core_no_abs):
                if c is not None:
                    if hasattr(c, "_stop_topic_v2_worker"):
                        c._stop_topic_v2_worker(timeout=1.0)
                    if c._qa_flush_timer is not None:
                        c._qa_flush_timer.cancel()
            if pool is not None:
                pool.shutdown()
            _cleanup_tracked(conn, tracker)

        _assert_zero_leaked_rows(conn, tracker)

