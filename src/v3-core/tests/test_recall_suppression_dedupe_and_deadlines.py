# -*- coding: utf-8 -*-
"""Regression tests for recall suppression deduplication, single TopicRecall.match,
and PrefetchDeadline propagation on claim and checkpoint reads.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

import numpy as np
import pytest

from v3core._deadline import DeadlinePoolView, PrefetchDeadline, PrefetchDeadlineExceeded
from v3core.claim_recall import fetch_claims_for_topics
from v3core.derived_invalidation import DERIVED_KIND_TOPIC
from v3core.derived_suppression import DerivedSuppression, log_degraded, read_suppression
from v3core.injector import MemoryInjector
from v3core.pg_pool import PgPool
from v3core.session_checkpoint import load_latest_checkpoint
from v3core.topic_recall import MATCH_THRESHOLD, TopicRecall
from v3core.types import RecallHit


# ─────────────────────────────────────────────────────────────────────────────
# Shared in-memory fakes (no real PostgreSQL)
# ─────────────────────────────────────────────────────────────────────────────
class _CountingCursor:
    def __init__(self, db: "_CountingPool") -> None:
        self.db = db
        self._rows: list[tuple] = []

    def execute(self, sql: Any, params: Any = None) -> None:
        sql_str = str(sql)
        self.db.queries.append((sql_str, params))
        if self.db.raise_on_execute is not None:
            raise self.db.raise_on_execute
        upper = " ".join(sql_str.split()).upper()
        if "SELECT TO_REGCLASS" in upper:
            if "TOPIC_CLAIMS" in upper:
                self._rows = [("public.topic_claims", None)]
            elif "SESSION_CHECKPOINTS" in upper:
                self._rows = [("public.session_checkpoints",)]
            elif "DERIVED_MEMORY_INVALIDATIONS" in upper:
                self._rows = [("public.derived_memory_invalidations",)]
            else:
                self._rows = [(None,)]
        elif "FROM PUBLIC.DERIVED_MEMORY_INVALIDATIONS" in upper and "SELECT DERIVED_ID" in upper:
            kind = params[0] if params else None
            self._rows = [
                (r["derived_id"],)
                for r in self.db.invalidations
                if r["derived_kind"] == kind
            ]
        elif "FROM PUBLIC.DERIVED_MEMORY_INVALIDATIONS" in upper and "CANONICAL_QA_ID" in upper:
            wanted = set(params[0]) if params and params[0] else set()
            self._rows = [(qid,) for qid in self.db.invalidated_qa_ids if qid in wanted]
        elif "FROM PUBLIC.TOPIC_CLAIMS" in upper:
            self._rows = list(self.db.claim_rows)
        elif "FROM INFORMATION_SCHEMA.COLUMNS" in upper:
            self._rows = [(3,)]
        elif "FROM PUBLIC.SESSION_CHECKPOINTS" in upper:
            self._rows = list(self.db.checkpoint_rows)
        else:
            self._rows = []

    def fetchone(self) -> Optional[tuple]:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple]:
        return list(self._rows)

    def __enter__(self) -> "_CountingCursor":
        return self

    def __exit__(self, *_a: Any) -> bool:
        return False


class _CountingConn:
    def __init__(self, db: "_CountingPool") -> None:
        self.db = db

    def cursor(self) -> _CountingCursor:
        return _CountingCursor(self.db)

    def get_transaction_status(self) -> int:
        return 0

    def close(self) -> None:
        return None


class _CountingLease:
    def __init__(self, db: "_CountingPool") -> None:
        self.connection = _CountingConn(db)
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "_CountingLease":
        return self

    def __exit__(self, *_a: Any) -> bool:
        self.close()
        return False


class _CountingPool:
    """Pool-shaped fake that records lease count, deadlines, and SQL queries."""

    def __init__(
        self,
        invalidations: Any = (),
        *,
        invalidated_qa_ids: Any = (),
        claim_rows: Any = (),
        checkpoint_rows: Any = (),
        raise_on_lease: Optional[Exception] = None,
        raise_on_execute: Optional[Exception] = None,
    ) -> None:
        self.invalidations = [dict(r) for r in invalidations]
        self.invalidated_qa_ids = list(invalidated_qa_ids)
        self.claim_rows = list(claim_rows)
        self.checkpoint_rows = list(checkpoint_rows)
        self.raise_on_lease = raise_on_lease
        self.raise_on_execute = raise_on_execute
        self.lease_count = 0
        self.lease_deadlines: list[Any] = []
        self.queries: list[tuple[str, Any]] = []

    def lease(self, timeout: Optional[float] = 5.0, *, deadline: Any = None) -> _CountingLease:
        self.lease_count += 1
        self.lease_deadlines.append(deadline)
        if self.raise_on_lease is not None:
            raise self.raise_on_lease
        if deadline is not None:
            deadline.check(context="fake pool lease")
        return _CountingLease(self)


class _CountingStore:
    """Store-shaped facade exposing ``.pool`` and ``.lease()`` like ``PgEmbedStore``."""

    def __init__(self, pool: _CountingPool) -> None:
        self._pool = pool

    @property
    def pool(self) -> Any:
        return self._pool

    def lease(self, timeout: Optional[float] = 5.0, *, deadline: Any = None) -> _CountingLease:
        if deadline is not None:
            return self._pool.lease(timeout=timeout, deadline=deadline)
        return self._pool.lease(timeout=timeout)

    def is_connected(self) -> bool:
        return True


# ─────────────────────────────────────────────────────────────────────────────
# 1. read_suppression: single lease + single query + degraded + PDE
# ─────────────────────────────────────────────────────────────────────────────
def test_read_suppression_empty_uses_single_lease_and_single_query():
    pool = _CountingPool(invalidations=[])
    store = _CountingStore(pool)

    sup = read_suppression(store, DERIVED_KIND_TOPIC)

    assert sup == DerivedSuppression(DERIVED_KIND_TOPIC, frozenset(), False, "")
    assert pool.lease_count == 1
    assert len(pool.queries) == 1
    assert "SELECT derived_id FROM public.derived_memory_invalidations" in pool.queries[0][0]


def test_read_suppression_non_empty_uses_single_lease_and_single_query():
    pool = _CountingPool(
        invalidations=[{"derived_kind": DERIVED_KIND_TOPIC, "derived_id": "t_1"}]
    )
    store = _CountingStore(pool)

    sup = read_suppression(store, DERIVED_KIND_TOPIC)

    assert sup.ids == frozenset({"t_1"})
    assert sup.degraded is False
    assert pool.lease_count == 1
    assert len(pool.queries) == 1


def test_read_suppression_failing_store_returns_degraded_and_logs(caplog):
    pool = _CountingPool(raise_on_execute=RuntimeError("boom"))
    store = _CountingStore(pool)

    with caplog.at_level(logging.WARNING, logger="v3core.derived_suppression"):
        sup = read_suppression(store, DERIVED_KIND_TOPIC)
        logged = log_degraded(sup, "unit_test")

    assert sup.degraded is True
    assert sup.ids == frozenset()
    assert "boom" in sup.reason
    assert logged is True
    assert any("suppression_degraded=True" in rec.message for rec in caplog.records)
    assert pool.lease_count == 1


def test_read_suppression_propagates_prefetch_deadline_exceeded():
    pool = _CountingPool(raise_on_lease=PrefetchDeadlineExceeded("expired"))
    store = _CountingStore(pool)

    with pytest.raises(PrefetchDeadlineExceeded):
        read_suppression(store, DERIVED_KIND_TOPIC)


# ─────────────────────────────────────────────────────────────────────────────
# 2. recall_pool: single TopicRecall.match + single topic suppression read
# ─────────────────────────────────────────────────────────────────────────────
def _build_in_memory_topic_recall(topics_with_cos: list[tuple[str, float]]) -> TopicRecall:
    """Create a real TopicRecall whose loaded matrix yields exact cosines against [1, 0]."""
    tr = TopicRecall.__new__(TopicRecall)
    tr._loaded = True
    tr._embed_cfg = None
    tr._pool = None
    tr._topics = []
    for tid, cos_val in topics_with_cos:
        sin_val = float(np.sqrt(max(0.0, 1.0 - cos_val * cos_val)))
        emb = np.array([cos_val, sin_val], dtype=np.float32)
        tr._topics.append({
            "id": tid,
            "title": f"Title {tid}",
            "body": f"Body for {tid}",
            "summary": f"Summary {tid}",
            "emb": emb,
        })
    tr._emb_matrix = np.stack([t["emb"] for t in tr._topics]).astype(np.float32)
    tr._emb_norms = np.linalg.norm(tr._emb_matrix, axis=1)
    return tr


def test_recall_pool_deduplicates_topic_match_and_suppression(monkeypatch):
    import v3core.recall_pool as rp

    monkeypatch.setattr(rp, "_maybe_expand_query", lambda *a, **k: a[0] if a else "")

    pool = _CountingPool(
        invalidations=[{"derived_kind": DERIVED_KIND_TOPIC, "derived_id": "t_inv"}]
    )
    store = _CountingStore(pool)
    topics = [
        ("t_inv", 0.96),
        ("t_high_1", 0.90),
        ("t_high_2", 0.72),
        ("t_high_3", 0.55),
        ("t_mid_only", 0.45),  # >= 0.4 (card vector) but < 0.5 (MATCH_THRESHOLD)
        ("t_low", 0.30),       # < 0.4 (excluded from both)
    ]
    tr = _build_in_memory_topic_recall(topics)
    tr._pool = store

    match_calls: list[dict[str, Any]] = []
    orig_match = tr.match

    def _spy_match(
        query: str,
        threshold: float = MATCH_THRESHOLD,
        top_k: int = 3,
        query_embedding: Optional[list] = None,
        *,
        deadline=None,
        suppress_invalidated: bool = True,
        exclude_ids=None,
    ):
        match_calls.append({
            "threshold": threshold,
            "top_k": top_k,
            "suppress_invalidated": suppress_invalidated,
            "exclude_ids": set(exclude_ids or ()),
        })
        return orig_match(
            query,
            threshold=threshold,
            top_k=top_k,
            query_embedding=query_embedding,
            deadline=deadline,
            suppress_invalidated=suppress_invalidated,
            exclude_ids=exclude_ids,
        )

    tr.match = _spy_match  # type: ignore[assignment]

    class _Core:
        def __init__(self, matcher) -> None:
            self._topic_recall = matcher
            self._pg_pool = None
            self.config = {"recall": {"vector_top_mult": 3}}

        @property
        def pg_pool(self):
            return self._pg_pool

    core = _Core(tr)
    q_emb = [1.0, 0.0]

    hits, pg_fail = rp.recall_pool(
        "test topic query",
        pg=store,
        q_emb=q_emb,
        include_keyword=False,
        include_card_vector=True,
        include_message_vector=False,
        include_effective=False,
        include_topic=True,
        include_yin=False,
        include_notes=False,
        rerank_top_n=None,
        limit=2,
        config={"recall": {"vector_top_mult": 3}},
        core=core,
    )

    assert pg_fail is False
    # TopicRecall.match ran exactly once with threshold=min(0.4, MATCH_THRESHOLD) and max top_k
    assert len(match_calls) == 1
    assert match_calls[0]["threshold"] == min(0.4, MATCH_THRESHOLD)
    assert match_calls[0]["top_k"] == 6  # max(limit*3=6, limit*2=4)
    assert match_calls[0]["suppress_invalidated"] is False
    assert match_calls[0]["exclude_ids"] == {"t_inv"}

    # Topic suppression was read exactly once (1 suppression query, 0 redundant probes)
    sup_queries = [
        q for q, _ in pool.queries
        if "derived_memory_invalidations" in q.lower()
        and "topic_claims" not in q.lower()
    ]
    assert len(sup_queries) == 1
    assert "SELECT derived_id FROM public.derived_memory_invalidations" in sup_queries[0]

    # Verify ranking and suppression semantics
    hit_ids = [h.source_id for h in hits]
    assert "topic_t_inv" not in hit_ids
    assert "topic_t_low" not in hit_ids
    assert hit_ids == ["topic_t_high_1", "topic_t_high_2"]

    # Also verify with limit=10 that t_mid_only appears (from vec_ids) with lower RRF than topic-lane hits
    pool2 = _CountingPool(
        invalidations=[{"derived_kind": DERIVED_KIND_TOPIC, "derived_id": "t_inv"}]
    )
    store2 = _CountingStore(pool2)
    tr2 = _build_in_memory_topic_recall(topics)
    tr2._pool = store2
    hits_all, _ = rp.recall_pool(
        "test topic query",
        pg=store2,
        q_emb=q_emb,
        include_keyword=False,
        include_card_vector=True,
        include_message_vector=False,
        include_effective=False,
        include_topic=True,
        include_yin=False,
        include_notes=False,
        rerank_top_n=None,
        limit=10,
        config={"recall": {"vector_top_mult": 3}},
        core=_Core(tr2),
    )
    all_ids = [h.source_id for h in hits_all]
    assert all_ids == [
        "topic_t_high_1",
        "topic_t_high_2",
        "topic_t_high_3",
        "topic_t_mid_only",
    ]
    # t_mid_only only gets VEC_RRF_WEIGHT (not TOPIC_RRF_WEIGHT), so its RRF score is strictly lower
    assert hits_all[2].rrf_score > hits_all[3].rrf_score


def test_recall_pool_qa_invalidation_skips_to_regclass_and_passes_deadline(monkeypatch):
    import v3core.recall_pool as rp
    from v3core.memory_scope import ReadContext

    monkeypatch.setattr(rp, "_maybe_expand_query", lambda *a, **k: a[0] if a else "")
    monkeypatch.setattr(rp, "resolve_scoped_qa_recall", lambda *a, **k: True)
    monkeypatch.setattr(
        rp,
        "_search_scoped_qa_vector",
        lambda *a, **k: [
            RecallHit("qa_101", "q1", "old answer", kind="qa", cosine=0.9),
            RecallHit("qa_102", "q2", "good answer", kind="qa", cosine=0.8),
        ],
    )

    pool = _CountingPool(invalidations=[], invalidated_qa_ids=[101])
    store = _CountingStore(pool)
    dl = PrefetchDeadline(budget_s=5.0)

    final, _ = rp.recall_pool(
        "qa test query",
        pg=store,
        q_emb=[1.0, 0.0],
        include_keyword=False,
        include_card_vector=True,
        include_message_vector=False,
        include_effective=False,
        include_topic=False,
        include_yin=False,
        include_notes=False,
        rerank_top_n=None,
        limit=10,
        deadline=dl,
        read_context=ReadContext(project_id="proj-qa"),
    )

    final_ids = [h.source_id for h in final]
    assert "qa_101" not in final_ids
    assert "qa_102" in final_ids

    # No to_regclass query for derived_memory_invalidations because topic suppression read succeeded
    reg_queries = [
        q for q, _ in pool.queries
        if "to_regclass" in q.lower() and "derived_memory_invalidations" in q.lower()
    ]
    assert reg_queries == []

    # QA invalidation query ran and every lease received the active deadline
    qa_inv_queries = [
        q for q, _ in pool.queries
        if "canonical_qa_id" in q.lower()
    ]
    assert len(qa_inv_queries) == 1
    assert pool.lease_count >= 2
    assert all(d is dl for d in pool.lease_deadlines)


# ─────────────────────────────────────────────────────────────────────────────
# 3. claim_recall: deadline binding + PDE propagation + fake fallback
# ─────────────────────────────────────────────────────────────────────────────
def test_claim_recall_binds_deadline_and_propagates_pde():
    pool = _CountingPool(claim_rows=[])
    store = _CountingStore(pool)
    dl = PrefetchDeadline(budget_s=5.0)

    res = fetch_claims_for_topics(store, ["t1"], deadline=dl)
    assert res == {}
    assert pool.lease_count == 1
    assert pool.lease_deadlines == [dl]

    # Expired deadline fails fast before acquiring a lease
    expired = PrefetchDeadline(deadline=time.monotonic() - 1.0)
    with pytest.raises(PrefetchDeadlineExceeded):
        fetch_claims_for_topics(store, ["t1"], deadline=expired)
    assert pool.lease_count == 1

    # PDE raised by pool lease propagates instead of being swallowed
    pde_pool = _CountingPool(raise_on_lease=PrefetchDeadlineExceeded("pool wait timeout"))
    with pytest.raises(PrefetchDeadlineExceeded):
        fetch_claims_for_topics(_CountingStore(pde_pool), ["t1"], deadline=dl)


def test_claim_recall_fallback_for_fake_without_deadline_arg():
    class _LegacyFakePool:
        def __init__(self) -> None:
            self.leases = 0
            self.inner = _CountingPool(claim_rows=[])

        def lease(self):  # intentionally no timeout/deadline kwargs
            self.leases += 1
            return _CountingLease(self.inner)

    fake = _LegacyFakePool()
    dl = PrefetchDeadline(budget_s=5.0)
    res = fetch_claims_for_topics(fake, ["t1"], deadline=dl)
    assert res == {}
    assert fake.leases == 1


# ─────────────────────────────────────────────────────────────────────────────
# 4. injector._get_session_checkpoint & session_checkpoint: deadline propagation
# ─────────────────────────────────────────────────────────────────────────────
def test_injector_session_checkpoint_propagates_deadline_and_binds_pg_store():
    pool = _CountingPool(invalidations=[])
    store = _CountingStore(pool)
    seen_deadlines: list[Any] = []

    class _FakeCore:
        def __init__(self) -> None:
            self.pg = store
            self.config = {"prefetch": {"include_session_checkpoint": True}}

        def get_latest_session_checkpoint(
            self, session_id: str, *, parent_session_id: str = "", include_parent: bool = True, deadline: Any = None
        ):
            seen_deadlines.append(deadline)
            return {
                "checkpoint_id": "cp-1",
                "session_id": session_id,
                "goal": "Finish refactor",
                "summary": "Halfway done",
            }

    inj = MemoryInjector(_FakeCore())

    # 1. Expired deadline fails fast before calling getter or PG
    expired = PrefetchDeadline(deadline=time.monotonic() - 1.0)
    with pytest.raises(PrefetchDeadlineExceeded):
        inj._get_session_checkpoint("sess-1", deadline=expired)
    assert seen_deadlines == []
    assert pool.lease_count == 0

    # 2. Live deadline is forwarded to getter AND bound on pg_store for read_suppression
    live = PrefetchDeadline(budget_s=5.0)
    cp_id, block = inj._get_session_checkpoint("sess-1", deadline=live)
    assert cp_id == "cp-1"
    assert "Finish refactor" in block
    assert seen_deadlines == [live]
    assert pool.lease_count == 1
    assert pool.lease_deadlines == [live]

    # 3. PDE raised inside read_suppression is re-raised instead of caught
    pde_pool = _CountingPool(raise_on_lease=PrefetchDeadlineExceeded("suppression timeout"))
    core2 = _FakeCore()
    core2.pg = _CountingStore(pde_pool)
    inj2 = MemoryInjector(core2)
    with pytest.raises(PrefetchDeadlineExceeded):
        inj2._get_session_checkpoint("sess-1", deadline=live)


def test_session_checkpoint_load_latest_propagates_deadline():
    pool = _CountingPool(raise_on_lease=PrefetchDeadlineExceeded("cp lease timeout"))
    store = _CountingStore(pool)
    live = PrefetchDeadline(budget_s=5.0)

    with pytest.raises(PrefetchDeadlineExceeded):
        load_latest_checkpoint("sess-1", pg=store, deadline=live)

    expired = PrefetchDeadline(deadline=time.monotonic() - 1.0)
    with pytest.raises(PrefetchDeadlineExceeded):
        load_latest_checkpoint("sess-1", pg=store, deadline=expired)
