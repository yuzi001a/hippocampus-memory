# -*- coding: utf-8 -*-
"""Deterministic unit tests for:
1. Query-blended Step-3 trace retrieval + deterministic tie-breaking in chain_recall.
2. Multi-anchor premise extraction (_CHAIN_ANCHOR_TOP_N = 2, config/kwarg override)
   and query-aware premise + vector card ranking.
3. Deterministic 2-hop co-occurrence + recency + topic_id ranking in graph_recall.
"""
from __future__ import annotations

import contextlib
from datetime import datetime, timedelta, timezone
import json
import math
import time
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from v3core import chain_recall as cr_mod
from v3core import graph_recall as gr_mod
from v3core import recall_pool as rp_mod
from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
from v3core.derived_invalidation import DERIVED_KIND_TOPIC


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else list(vec)


def _cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na <= 0 or nb <= 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def _parse_pg_vector(vec_str: str) -> list[float]:
    return [float(x) for x in vec_str.strip("[]").split(",") if x.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Pure helper tests: _blend_trace_embedding & _resolve_anchor_top_n
# ─────────────────────────────────────────────────────────────────────────────
def test_blend_trace_embedding_default_weights_and_l2_normalization():
    q = [1.0, 0.0, 0.0]
    c = [0.0, 1.0, 0.0]
    blended = cr_mod._blend_trace_embedding(q, c)
    assert blended is not None
    assert len(blended) == 3
    norm = math.sqrt(sum(x * x for x in blended))
    assert math.isclose(norm, 1.0, rel_tol=1e-9)
    # Expected direction is proportional to (0.7, 0.3, 0.0)
    expected_norm = math.sqrt(0.7**2 + 0.3**2)
    assert math.isclose(blended[0], 0.7 / expected_norm, rel_tol=1e-9)
    assert math.isclose(blended[1], 0.3 / expected_norm, rel_tol=1e-9)
    assert math.isclose(blended[2], 0.0, abs_tol=1e-9)


def test_blend_trace_embedding_fallbacks_to_q_emb():
    q = [0.6, 0.8, 0.0]
    assert cr_mod._blend_trace_embedding(q, None) == q
    assert cr_mod._blend_trace_embedding(q, []) == q
    # Dimension mismatch falls back to q_emb
    assert cr_mod._blend_trace_embedding(q, [1.0, 0.0]) == q
    # Zero-norm card embedding falls back to q_emb
    assert cr_mod._blend_trace_embedding(q, [0.0, 0.0, 0.0]) == q


def test_resolve_anchor_top_n_default_config_and_kwarg():
    assert cr_mod._CHAIN_ANCHOR_TOP_N == 2
    assert cr_mod._resolve_anchor_top_n(None) == 2
    assert cr_mod._resolve_anchor_top_n({"prefetch": {"chain_anchor_top_n": 3}}) == 3
    assert cr_mod._resolve_anchor_top_n({"prefetch": {"anchor_top_n": 4}}) == 4
    cfg_obj = SimpleNamespace(prefetch=SimpleNamespace(chain_anchor_top_n=3))
    assert cr_mod._resolve_anchor_top_n(cfg_obj) == 3
    # Explicit kwarg takes precedence over config
    assert cr_mod._resolve_anchor_top_n({"prefetch": {"chain_anchor_top_n": 3}}, anchor_top_n=1) == 1
    # Clamped to >= 1
    assert cr_mod._resolve_anchor_top_n(None, anchor_top_n=0) == 1


# ─────────────────────────────────────────────────────────────────────────────
# Shared vector-aware fake PG harness for chain_recall
# ─────────────────────────────────────────────────────────────────────────────
class _VectorChainFakePg:
    """In-memory fake PG that evaluates actual cosine similarity on vectors."""

    def __init__(
        self,
        *,
        topics: list[dict],
        entries: list[dict] = (),
        invalidations: list[dict] = (),
        legacy_candidate_ids: set[str] | list[str] = (),
        has_claims_tables: bool = False,
    ) -> None:
        self.topics = list(topics)
        self.topics_by_id = {t["topic_id"]: t for t in topics}
        self.entries = list(entries)
        self.invalidations = [dict(r) for r in invalidations]
        self.legacy_candidate_ids = {str(x) for x in legacy_candidate_ids}
        self.has_claims_tables = has_claims_tables
        self.entry_search_vectors: list[list[float]] = []
        self.queries: list[tuple[str, Any]] = []

    def _connect(self):
        return _VectorChainFakeConn(self)

    @contextlib.contextmanager
    def lease(self, timeout: float | None = None):
        yield _VectorChainFakeConn(self)


class _VectorChainFakeConn:
    def __init__(self, db: _VectorChainFakePg) -> None:
        self.db = db

    def cursor(self):
        return _VectorChainFakeCursor(self.db)

    def get_transaction_status(self) -> int:
        return 0

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        return None


class _VectorChainFakeCursor:
    def __init__(self, db: _VectorChainFakePg) -> None:
        self.db = db
        self._rows: list[tuple] = []

    def __enter__(self):
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def execute(self, sql: Any, params: Any = None) -> None:
        q = " ".join(str(sql).split()).lower()
        self.db.queries.append((q, params))

        if "derived_memory_invalidations" in q:
            if "canonical_qa_id" in q:
                qa_ids = sorted(
                    {
                        int(r["canonical_qa_id"])
                        for r in self.db.invalidations
                        if r.get("canonical_qa_id") is not None
                    }
                )
                self._rows = [(qid,) for qid in qa_ids]
                return
            kind = params[0] if params else None
            self._rows = [
                (r["derived_id"],)
                for r in self.db.invalidations
                if r.get("derived_kind") == kind
            ]
            return

        if "to_regclass('public.topic_claims')" in q:
            self._rows = (
                [("public.topic_claims", "public.topic_claim_evidence")]
                if self.db.has_claims_tables
                else [(None, None)]
            )
            return

        if "from public.topics t join public.topic_claims c" in q:
            tids = set(self.db.legacy_candidate_ids)
            if params and len(params) >= 2 and isinstance(params[1], list):
                tids = tids & {str(x) for x in params[1]}
            self._rows = [(tid,) for tid in sorted(tids)]
            return

        if "select embedding::text from topics" in q:
            tid = params[0] if params else None
            row = self.db.topics_by_id.get(tid)
            emb = row.get("embedding") if row else None
            self._rows = [(json.dumps(emb),)] if emb is not None else []
            return

        if "from topics where topic_id = any" in q:
            wanted = list(params[0] or []) if params else []
            lim = int(params[-1]) if params else 10
            out = []
            for tid in wanted:
                row = self.db.topics_by_id.get(tid)
                if row and row.get("status", "active") == "active":
                    out.append((tid, row["title"], row.get("summary", "") + row.get("body", "")))
            self._rows = out[:lim]
            return

        if "from topics where status='active'" in q:
            search_vec = _parse_pg_vector(params[1])
            excl: set[str] = set()
            if "not (topic_id = any" in q and len(params) >= 3:
                excl = {str(x) for x in (params[2] or [])}
            lim = int(params[-1])
            scored = []
            for t in self.db.topics:
                if t.get("status", "active") != "active" or str(t["topic_id"]) in excl:
                    continue
                if t.get("embedding") is None:
                    continue
                cos = t["cosine"] if "cosine" in t else _cosine(search_vec, t["embedding"])
                scored.append(
                    (
                        t["topic_id"],
                        t["title"],
                        (t.get("summary", "") + t.get("body", ""))[:500],
                        cos,
                        t.get("body", ""),
                    )
                )
            scored.sort(key=lambda r: (-r[3], str(r[0])))
            self._rows = scored[:lim]
            return

        if "from topic_entries" in q:
            search_vec = _parse_pg_vector(params[1])
            self.db.entry_search_vectors.append(search_vec)
            excl_qas: set[int] = set()
            if "source_qa_id = any" in q and len(params) >= 3:
                excl_qas = {int(x) for x in (params[2] or [])}
            lim = int(params[-1])
            scored = []
            for e in self.db.entries:
                if e.get("source_qa_id") is not None and int(e["source_qa_id"]) in excl_qas:
                    continue
                cos = e["cosine"] if "cosine" in e else _cosine(search_vec, e["embedding"])
                scored.append(
                    (
                        e["topic_id"],
                        e["question"][:200],
                        (e["question"] + " " + e["answer"])[:500],
                        cos,
                        e.get("source_qa_id"),
                    )
                )
            # Return all matching rows when fixed cosines are used so Python-side
            # tie-breaking in _chain_search_by_embedding and Step 3 is exercised;
            # otherwise simulate SQL ORDER BY embedding <=> vec, topic_id, source_qa_id NULLS LAST.
            if all("cosine" not in e for e in self.db.entries):
                scored.sort(key=lambda r: (-r[3], str(r[0]), (1, 0) if r[4] is None else (0, int(r[4]))))
                self._rows = scored[:lim]
            else:
                self._rows = scored
            return

        self._rows = []

    def fetchall(self) -> list[tuple]:
        return list(self._rows)

    def fetchone(self) -> Optional[tuple]:
        return self._rows[0] if self._rows else None


# ─────────────────────────────────────────────────────────────────────────────
# 2. exp5_chain_trace_scoring 9-turn diagnostic scenario + trace tie-breaking
# ─────────────────────────────────────────────────────────────────────────────
def test_exp5_chain_trace_scoring_blended_vector_ranks_target_turn_first(monkeypatch):
    """Reproduce the 9-turn exp5_chain_trace_scoring scenario:
    - Anchor topic card has cosine 0.60 to q_emb.
    - 8 generic turns align closely with card_emb (cosine 0.85..0.95 to card_emb, low to q_emb).
    - 1 target turn aligns strongly with q_emb (cosine ~0.95) but weakly with card_emb (cosine ~0.40).
    - Pure card_emb ranks target turn #9 of 9 (Hit@2 = False).
    - Blended 0.7 * q_emb + 0.3 * card_emb ranks target turn #1 of 9 (Hit@2 = True).
    """
    # Construct unit vectors in 3D:
    # card_emb = [1, 0, 0]
    # q_emb = [0.6, 0.8, 0.0]  -> cosine(q_emb, card_emb) == 0.60
    card_emb = [1.0, 0.0, 0.0]
    q_emb = [0.6, 0.8, 0.0]
    assert math.isclose(_cosine(q_emb, card_emb), 0.60, rel_tol=1e-9)

    # 8 generic turns clustered near card_emb and orthogonal/negative to q's specific axis
    generic_entries = []
    for i in range(1, 9):
        emb = _l2_normalize([0.92 + 0.005 * i, -0.10 - 0.01 * i, 0.20])
        generic_entries.append(
            {
                "topic_id": "t_broad",
                "question": f"Generic turn {i}",
                "answer": f"Generic answer {i}",
                "embedding": emb,
                "source_qa_id": 100 + i,
            }
        )

    # Target turn closely aligned with q_emb, lower cosine to card_emb than all 8 generic turns
    target_emb = _l2_normalize([0.45, 0.89, 0.05])
    target_entry = {
        "topic_id": "t_broad",
        "question": "Specific follow-up turn?",
        "answer": "Exact target answer",
        "embedding": target_emb,
        "source_qa_id": 999,
    }
    all_entries = generic_entries + [target_entry]

    # Sanity check: card_emb alone ranks target turn #9 of 9 (Hit@2 = False)
    card_only_ranked = sorted(
        all_entries,
        key=lambda e: -_cosine(card_emb, e["embedding"]),
    )
    card_only_rank = [e["source_qa_id"] for e in card_only_ranked].index(999) + 1
    assert card_only_rank == 9

    pg = _VectorChainFakePg(
        topics=[
            {
                "topic_id": "t_broad",
                "title": "Broad Multi-Turn Topic",
                "summary": "Broad summary",
                "body": "Broad body",
                "embedding": card_emb,
            }
        ],
        entries=all_entries,
    )
    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda _pg, deadline=None: True)

    out = cr_mod.chain_recall(
        "specific follow-up question",
        pg=pg,
        q_emb=q_emb,
        cards_top_n=1,
        traces_per_card=2,
    )
    assert out["type"] == "chain"
    traces = out["traces"]["t_broad"]
    assert len(traces) == 2
    # Target turn must be ranked #1 (Hit@2 = True)
    assert traces[0]["source_qa_id"] == 999

    # Verify blended vector (not raw card_emb) was passed to topic_entries search
    assert len(pg.entry_search_vectors) == 1
    expected_blend = cr_mod._blend_trace_embedding(q_emb, card_emb)
    for actual_v, exp_v in zip(pg.entry_search_vectors[0], expected_blend):
        assert math.isclose(actual_v, exp_v, rel_tol=1e-6)


def test_step3_trace_deterministic_tie_breaking_and_missing_card_emb_fallback(monkeypatch):
    """Tied trace cosines must break deterministically on (source_id, source_qa_id),
    and missing card_emb must fall back to q_emb instead of skipping traces.
    """
    q_emb = [1.0, 0.0, 0.0]
    pg = _VectorChainFakePg(
        topics=[
            {
                "topic_id": "t_no_emb",
                "title": "Topic Without Stored Embedding",
                "summary": "",
                "body": "body",
                "embedding": [1.0, 0.0, 0.0],
            }
        ],
        entries=[
            {"topic_id": "t_b", "question": "qb", "answer": "ab", "cosine": 0.80, "source_qa_id": 5},
            {"topic_id": "t_a", "question": "qa_none", "answer": "aa", "cosine": 0.80, "source_qa_id": None},
            {"topic_id": "t_a", "question": "qa_20", "answer": "aa", "cosine": 0.80, "source_qa_id": 20},
            {"topic_id": "t_a", "question": "qa_10", "answer": "aa", "cosine": 0.80, "source_qa_id": 10},
        ],
    )
    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda _pg, deadline=None: True)
    # Simulate missing card_emb during Step 3
    monkeypatch.setattr(cr_mod, "_get_topic_embedding", lambda *a, **kw: None)

    out = cr_mod.chain_recall("query", pg=pg, q_emb=q_emb, cards_top_n=1, traces_per_card=2)
    assert out["type"] == "chain"
    traces = out["traces"]["t_no_emb"]
    # Should still retrieve traces using q_emb fallback, sorted by (-cosine, source_id, source_qa_id)
    assert [(t["source_id"], t["source_qa_id"]) for t in traces] == [("t_a", 10), ("t_a", 20)]
    assert pg.entry_search_vectors[0] == q_emb


# ─────────────────────────────────────────────────────────────────────────────
# 3. Multi-anchor premise extraction & query-aware card ranking
# ─────────────────────────────────────────────────────────────────────────────
def test_multi_anchor_premise_extraction_and_query_aware_ranking(monkeypatch):
    """Two anchors above threshold contribute deduplicated premises, suppressed premises
    are filtered, low-relevance premises do not crowd out high-relevance vector hits,
    and ties break deterministically by source_id ascending.
    """
    q_emb = [1.0, 0.0, 0.0]
    pg = _VectorChainFakePg(
        topics=[
            {
                "topic_id": "t_anc_1",
                "title": "Anchor 1",
                "summary": "",
                "body": "Anchor 1 body\n<!-- premise: t_prem_rel, t_prem_sup -->",
                "embedding": _l2_normalize([0.92, 0.39, 0.0]),
                "cosine": 0.92,
            },
            {
                "topic_id": "t_anc_2",
                "title": "Anchor 2",
                "summary": "",
                "body": "Anchor 2 body\n<!-- premise: t_prem_rel, t_prem_a2, t_prem_low -->",
                "embedding": _l2_normalize([0.86, 0.51, 0.0]),
                "cosine": 0.86,
            },
            {
                "topic_id": "t_anc_3_below",
                "title": "Anchor 3 Below Threshold",
                "summary": "",
                "body": "<!-- premise: t_prem_ignored -->",
                "embedding": _l2_normalize([0.40, 0.9165, 0.0]),
                "cosine": 0.40,
            },
            {
                "topic_id": "t_prem_sup",
                "title": "Suppressed Premise",
                "summary": "",
                "body": "suppressed",
                "embedding": [1.0, 0.0, 0.0],
                "cosine": 0.99,
            },
            {
                "topic_id": "t_prem_rel",
                "title": "Relevant Premise from Anchor 1",
                "summary": "",
                "body": "relevant premise 1",
                "embedding": _l2_normalize([0.65, 0.76, 0.0]),
                "cosine": 0.65,
            },
            {
                "topic_id": "t_prem_a2",
                "title": "Relevant Premise from Anchor 2",
                "summary": "",
                "body": "relevant premise 2",
                "embedding": _l2_normalize([0.60, 0.80, 0.0]),
                "cosine": 0.60,
            },
            {
                "topic_id": "t_prem_low",
                "title": "Low Relevance Premise",
                "summary": "",
                "body": "unrelated premise",
                "embedding": _l2_normalize([0.10, 0.995, 0.0]),
                "cosine": 0.10,
            },
            {
                "topic_id": "t_vec_strong",
                "title": "Strong Vector Hit",
                "summary": "",
                "body": "strong vector hit",
                "embedding": _l2_normalize([0.82, 0.57, 0.0]),
                "cosine": 0.82,
            },
        ],
        invalidations=[
            {"derived_kind": DERIVED_KIND_TOPIC, "derived_id": "t_prem_sup", "state": "stale"}
        ],
    )
    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda _pg, deadline=None: True)

    out = cr_mod.chain_recall(
        "cross-session query",
        pg=pg,
        q_emb=q_emb,
        cards_top_n=4,
    )
    assert out["type"] == "chain"
    # Top-1 hit preserved in anchor field
    assert out["anchor"]["source_id"] == "t_anc_1"

    card_ids = [c["source_id"] for c in out["cards"]]
    # Expected scores:
    # t_prem_rel: 0.65 + 0.35 = 1.00 (premise from anchor 1)
    # t_prem_a2:  0.60 + 0.35 = 0.95 (premise from anchor 2)
    # t_anc_1:    0.92 (vector)
    # t_anc_2:    0.86 (vector)
    # t_vec_strong: 0.82 (vector)
    # t_prem_low: 0.10 + 0.35 = 0.45 (crowded out by higher-relevance vector hits!)
    assert card_ids == ["t_prem_rel", "t_prem_a2", "t_anc_1", "t_anc_2"]
    assert "t_prem_sup" not in card_ids
    assert "t_prem_low" not in card_ids
    assert "t_prem_ignored" not in card_ids
    assert out["cards"][0]["matched_by"] == "premise"
    assert out["cards"][1]["matched_by"] == "premise"


def test_anchor_top_n_override_and_below_threshold_anchor_excluded(monkeypatch):
    """Anchor #2 below anchor_threshold must not contribute premises; anchor_top_n=1
    restricts premise extraction to anchor #1 even when anchor #2 is above threshold.
    """
    q_emb = [1.0, 0.0, 0.0]
    pg = _VectorChainFakePg(
        topics=[
            {
                "topic_id": "t_a1",
                "title": "A1",
                "summary": "",
                "body": "<!-- premise: t_p1 -->",
                "embedding": [1.0, 0.0, 0.0],
                "cosine": 0.90,
            },
            {
                "topic_id": "t_a2",
                "title": "A2",
                "summary": "",
                "body": "<!-- premise: t_p2 -->",
                "embedding": _l2_normalize([0.75, 0.66, 0.0]),
                "cosine": 0.75,
            },
            {
                "topic_id": "t_p1",
                "title": "P1",
                "summary": "",
                "body": "p1",
                "embedding": _l2_normalize([0.65, 0.76, 0.0]),
                "cosine": 0.65,
            },
            {
                "topic_id": "t_p2",
                "title": "P2",
                "summary": "",
                "body": "p2",
                "embedding": _l2_normalize([0.65, 0.76, 0.0]),
                "cosine": 0.65,
            },
        ],
    )
    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda _pg, deadline=None: True)

    # anchor_top_n=1 via kwarg -> only t_p1 gets premise bonus
    out_one = cr_mod.chain_recall("q", pg=pg, q_emb=q_emb, cards_top_n=4, anchor_top_n=1)
    by_id_one = {c["source_id"]: c for c in out_one["cards"]}
    assert by_id_one["t_p1"]["matched_by"] == "premise"
    assert by_id_one["t_p2"]["matched_by"] == "vector"

    # anchor_threshold=0.80 -> t_a2 (0.75) is below threshold so t_p2 is not extracted as premise
    out_thresh = cr_mod.chain_recall("q", pg=pg, q_emb=q_emb, anchor_threshold=0.80, cards_top_n=4)
    by_id_thresh = {c["source_id"]: c for c in out_thresh["cards"]}
    assert by_id_thresh["t_p1"]["matched_by"] == "premise"
    assert by_id_thresh["t_p2"]["matched_by"] == "vector"


def test_extra_anchor_lookup_checks_deadline(monkeypatch):
    """Deadline must be checked before extra anchor premise extraction."""
    q_emb = [1.0, 0.0, 0.0]
    pg = _VectorChainFakePg(
        topics=[
            {"topic_id": "t_a1", "title": "A1", "summary": "", "body": "<!-- premise: t_p1 -->", "embedding": q_emb, "cosine": 0.90},
            {"topic_id": "t_a2", "title": "A2", "summary": "", "body": "<!-- premise: t_p2 -->", "embedding": q_emb, "cosine": 0.85},
        ],
    )
    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda _pg, deadline=None: True)

    class _ExpiringDeadline(PrefetchDeadline):
        def __init__(self) -> None:
            super().__init__(deadline=time.monotonic() + 30.0)
            self.contexts: list[str] = []

        def check(self, context: str = "") -> None:
            self.contexts.append(context)
            if context == "chain_recall.extra_anchor_premises":
                raise PrefetchDeadlineExceeded("expired before extra anchor")

    dl = _ExpiringDeadline()

    with pytest.raises(PrefetchDeadlineExceeded, match="extra anchor"):
        cr_mod.chain_recall("q", pg=pg, q_emb=q_emb, deadline=dl)
    assert "chain_recall.extra_anchor_premises" in dl.contexts


# ─────────────────────────────────────────────────────────────────────────────
# 4. graph_recall.fetch_related_topics: deterministic co-occurrence + recency
# ─────────────────────────────────────────────────────────────────────────────
class _RankedGraphFakePg:
    """Fake PG that simulates GROUP BY co-occurrence, arbitrary row order, and topics.updated_at."""

    def __init__(
        self,
        *,
        nodes: list[dict],
        edges: list[dict],
        active_topics: dict[str, tuple[str, Any]],
        invalidations: list[dict] = (),
        has_claims_tables: bool = False,
        legacy_candidate_ids: set[str] | list[str] = (),
        reverse_hydrate_rows: bool = False,
    ) -> None:
        self.nodes = list(nodes)
        self.edges = list(edges)
        self.active_topics = dict(active_topics)
        self.invalidations = [dict(r) for r in invalidations]
        self.has_claims_tables = has_claims_tables
        self.legacy_candidate_ids = {str(x) for x in legacy_candidate_ids}
        self.reverse_hydrate_rows = reverse_hydrate_rows
        self.queries: list[str] = []

    def _connect(self):
        db = self

        class _Cur:
            def __init__(self) -> None:
                self._rows: list[tuple] = []

            def execute(self, sql: Any, params: Any = None) -> None:
                q = " ".join(str(sql).split()).lower()
                db.queries.append(q)

                if "derived_memory_invalidations" in q:
                    kind = params[0] if params else None
                    self._rows = [
                        (r["derived_id"],)
                        for r in db.invalidations
                        if r.get("derived_kind") == kind
                    ]
                    return

                if "to_regclass('public.topic_claims')" in q:
                    self._rows = (
                        [("public.topic_claims", "public.topic_claim_evidence")]
                        if db.has_claims_tables
                        else [(None, None)]
                    )
                    return

                if "from public.topics t join public.topic_claims c" in q:
                    tids = set(db.legacy_candidate_ids)
                    if params and len(params) >= 2 and isinstance(params[1], list):
                        tids = tids & {str(x) for x in params[1]}
                    self._rows = [(tid,) for tid in sorted(tids)]
                    return

                if "select node_id from v3_graph_nodes" in q:
                    wanted = set(params[0] or [])
                    self._rows = [
                        (n["node_id"],)
                        for n in db.nodes
                        if n["source_table"] == "topics" and n["source_id"] in wanted
                    ]
                    return

                if "from v3_graph_edges e1" in q:
                    assert "group by n2.source_id, n2.title" in q
                    assert "order by count(distinct e1.from_node) desc, n2.source_id asc" in q
                    in_nodes = set(params[0] or [])
                    excl_tids = set(params[1] or [])
                    lim = int(params[2])
                    e1_type = "OBSERVED_IN" if "e1.edge_type = 'observed_in'" in q else "MENTIONS_TOPIC"
                    node_by_id = {n["node_id"]: n for n in db.nodes}
                    co_nodes: dict[tuple[str, str], set[Any]] = {}
                    for e1 in db.edges:
                        if e1["edge_type"] != e1_type or e1["to_node"] not in in_nodes:
                            continue
                        for e2 in db.edges:
                            if e2["edge_type"] != "MENTIONS_TOPIC" or e2["from_node"] != e1["from_node"]:
                                continue
                            n2 = node_by_id.get(e2["to_node"])
                            if not n2 or n2["source_table"] != "topics":
                                continue
                            if n2["source_id"] in excl_tids:
                                continue
                            co_nodes.setdefault((n2["source_id"], n2["title"]), set()).add(e1["from_node"])
                    grouped = [
                        (sid, title, len(from_nodes))
                        for (sid, title), from_nodes in co_nodes.items()
                    ]
                    grouped.sort(key=lambda r: (-r[2], str(r[0])))
                    self._rows = grouped[:lim]
                    return

                if "from topics" in q and "updated_at" in q:
                    rel_ids = set(params[0] or [])
                    rows = [
                        (tid, title, updated_at)
                        for tid, (title, updated_at) in db.active_topics.items()
                        if tid in rel_ids
                    ]
                    if db.reverse_hydrate_rows:
                        rows.reverse()
                    self._rows = rows
                    return

                self._rows = []

            def fetchall(self) -> list[tuple]:
                return list(self._rows)

            def fetchone(self) -> Optional[tuple]:
                return self._rows[0] if self._rows else None

        class _Conn:
            def cursor(self) -> _Cur:
                return _Cur()

            def get_transaction_status(self) -> int:
                return 0

            def rollback(self) -> None:
                return None

        return _Conn()


@pytest.mark.parametrize("e1_edge_type", ["MENTIONS_TOPIC", "OBSERVED_IN"])
def test_graph_recall_deterministic_cooccurrence_recency_and_tiebreaker(e1_edge_type):
    t_old = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
    t_mid = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
    t_new = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)

    nodes = [
        {"node_id": 1, "source_table": "topics", "source_id": "t_in", "title": "Input"},
        {"node_id": 101, "source_table": "notes", "source_id": "n1", "title": "n1"},
        {"node_id": 102, "source_table": "notes", "source_id": "n2", "title": "n2"},
        {"node_id": 103, "source_table": "notes", "source_id": "n3", "title": "n3"},
        {"node_id": 2, "source_table": "topics", "source_id": "t_high_co", "title": "High Co"},
        {"node_id": 3, "source_table": "topics", "source_id": "t_tie_newer", "title": "Tie Newer"},
        {"node_id": 4, "source_table": "topics", "source_id": "t_tie_older", "title": "Tie Older"},
        {"node_id": 5, "source_table": "topics", "source_id": "t_same_ts_b", "title": "Same TS B"},
        {"node_id": 6, "source_table": "topics", "source_id": "t_same_ts_a", "title": "Same TS A"},
        {"node_id": 7, "source_table": "topics", "source_id": "t_suppressed", "title": "Suppressed"},
    ]
    # t_high_co co-occurs on 3 distinct from_nodes (101, 102, 103)
    # t_tie_newer and t_tie_older co-occur on 2 distinct from_nodes (101, 102)
    # t_same_ts_a and t_same_ts_b co-occur on 1 distinct from_node (101) with identical updated_at
    # t_suppressed co-occurs on 3 distinct from_nodes but is M03-suppressed
    edges = [
        {"from_node": 101, "to_node": 1, "edge_type": e1_edge_type},
        {"from_node": 102, "to_node": 1, "edge_type": e1_edge_type},
        {"from_node": 103, "to_node": 1, "edge_type": e1_edge_type},
        # t_high_co (count=3, old updated_at -> still #1 because co-occurrence wins)
        {"from_node": 101, "to_node": 2, "edge_type": "MENTIONS_TOPIC"},
        {"from_node": 102, "to_node": 2, "edge_type": "MENTIONS_TOPIC"},
        {"from_node": 103, "to_node": 2, "edge_type": "MENTIONS_TOPIC"},
        # t_tie_newer (count=2, t_new)
        {"from_node": 101, "to_node": 3, "edge_type": "MENTIONS_TOPIC"},
        {"from_node": 102, "to_node": 3, "edge_type": "MENTIONS_TOPIC"},
        # t_tie_older (count=2, t_old)
        {"from_node": 101, "to_node": 4, "edge_type": "MENTIONS_TOPIC"},
        {"from_node": 102, "to_node": 4, "edge_type": "MENTIONS_TOPIC"},
        # t_same_ts_b & t_same_ts_a (count=1, t_mid -> topic_id ASC breaks tie)
        {"from_node": 101, "to_node": 5, "edge_type": "MENTIONS_TOPIC"},
        {"from_node": 101, "to_node": 6, "edge_type": "MENTIONS_TOPIC"},
        # t_suppressed (count=3, suppressed -> must be filtered out)
        {"from_node": 101, "to_node": 7, "edge_type": "MENTIONS_TOPIC"},
        {"from_node": 102, "to_node": 7, "edge_type": "MENTIONS_TOPIC"},
        {"from_node": 103, "to_node": 7, "edge_type": "MENTIONS_TOPIC"},
    ]
    active_topics = {
        "t_in": ("Input", t_new),
        "t_high_co": ("High Co Active", t_old),
        "t_tie_newer": ("Tie Newer Active", t_new),
        "t_tie_older": ("Tie Older Active", t_old),
        "t_same_ts_b": ("Same TS B Active", t_mid),
        "t_same_ts_a": ("Same TS A Active", t_mid),
        "t_suppressed": ("Suppressed Active", t_new + timedelta(days=1)),
    }
    invs = [{"derived_kind": DERIVED_KIND_TOPIC, "derived_id": "t_suppressed", "state": "rebuilt"}]

    pg_fwd = _RankedGraphFakePg(
        nodes=nodes,
        edges=edges,
        active_topics=active_topics,
        invalidations=invs,
        reverse_hydrate_rows=False,
    )
    pg_rev = _RankedGraphFakePg(
        nodes=list(reversed(nodes)),
        edges=list(reversed(edges)),
        active_topics=active_topics,
        invalidations=invs,
        reverse_hydrate_rows=True,
    )

    res_1 = gr_mod.fetch_related_topics(pg_fwd, ["t_in"], limit=5)
    res_2 = gr_mod.fetch_related_topics(pg_rev, ["t_in"], limit=5)

    expected = [
        {"topic_id": "t_high_co", "title": "High Co Active"},
        {"topic_id": "t_tie_newer", "title": "Tie Newer Active"},
        {"topic_id": "t_tie_older", "title": "Tie Older Active"},
        {"topic_id": "t_same_ts_a", "title": "Same TS A Active"},
        {"topic_id": "t_same_ts_b", "title": "Same TS B Active"},
    ]
    assert res_1 == expected
    assert res_2 == expected
    # Returned shape must remain strictly {"topic_id", "title"}
    assert all(set(item.keys()) == {"topic_id", "title"} for item in res_1)
