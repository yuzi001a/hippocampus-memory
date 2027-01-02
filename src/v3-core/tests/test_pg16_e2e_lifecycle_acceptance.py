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
