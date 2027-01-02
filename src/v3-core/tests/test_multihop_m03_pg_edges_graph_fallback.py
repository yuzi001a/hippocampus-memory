# -*- coding: utf-8 -*-
"""Deterministic unit tests for multi-hop M03 suppression, full-body premise parsing,
PostgreSQL edge loading in TopicRecall, and corrected OBSERVED_IN graph fallback.
"""
from __future__ import annotations

import contextlib
import json
import logging
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

from v3core import chain_recall as cr_mod
from v3core import graph_recall as gr_mod
from v3core import recall_pool as rp_mod
from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
from v3core.derived_invalidation import DERIVED_KIND_TOPIC
from v3core.topic_recall import (
    CANDIDATE_PROJECTION_VERSION,
    TOPIC_META_NAME,
    TopicRecall,
)


# ─────────────────────────────────────────────────────────────────────────────
# Shared in-memory fake PG harness for chain_recall & _chain_premise_lookup
# ─────────────────────────────────────────────────────────────────────────────
class _ChainFakeCursor:
    def __init__(self, db: "_ChainFakePg") -> None:
        self.db = db
        self._rows: list[tuple] = []

    def __enter__(self) -> "_ChainFakeCursor":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def execute(self, sql: Any, params: Any = None) -> None:
        q = " ".join(str(sql).split()).lower()
        self.db.queries.append((q, params))

        if "derived_memory_invalidations" in q:
            if "canonical_qa_id" in q:
                if self.db.fail_qa_sidecar:
                    raise RuntimeError("injected qa sidecar failure")
                qa_ids = sorted(
                    {
                        int(r["canonical_qa_id"])
                        for r in self.db.invalidations
                        if r.get("canonical_qa_id") is not None
                    }
                )
                self._rows = [(qid,) for qid in qa_ids]
                return
            if self.db.fail_topic_sidecar:
                raise RuntimeError("injected topic sidecar failure")
            kind = params[0] if params else None
            self._rows = [
                (r["derived_id"],)
                for r in self.db.invalidations
                if r.get("derived_kind") == kind
            ]
            return

        if "to_regclass('public.topic_claims')" in q:
            if self.db.has_claims_tables:
                self._rows = [("public.topic_claims", "public.topic_claim_evidence")]
            else:
                self._rows = [(None, None)]
            return

        if "from public.topics t join public.topic_claims c" in q:
            tids = set(self.db.legacy_candidate_ids)
            if params and len(params) >= 2 and isinstance(params[1], list):
                tids = tids & {str(x) for x in params[1]}
            self._rows = [(tid,) for tid in sorted(tids)]
            return

        if "select embedding::text from topics" in q:
            tid = params[0] if params else None
            emb = self.db.topic_embeddings.get(tid)
            self._rows = [(json.dumps(emb),)] if emb is not None else []
            return

        if "from topics where topic_id = any" in q:
            wanted = list(params[0] or []) if params else []
            lim = int(params[-1]) if params else 10
            out = []
            for tid in wanted:
                row = self.db.topics_by_id.get(tid)
                if row and row.get("status", "active") == "active":
                    out.append((tid, row["title"], row["summary"] + row["body"]))
            self._rows = out[:lim]
            return

        if "from topics where status='active'" in q:
            excl: set[str] = set()
            if "not (topic_id = any" in q and params and len(params) >= 3:
                excl = {str(x) for x in (params[2] or [])}
            lim = int(params[-1]) if params else 10
            rows = []
            for t in self.db.ranked_topics:
                if t.get("status", "active") != "active":
                    continue
                if str(t["topic_id"]) in excl:
                    continue
                rows.append(
                    (
                        t["topic_id"],
                        t["title"],
                        (t["summary"] + t["body"])[:500],
                        t["cosine"],
                        t["body"],
                    )
                )
            self._rows = rows[:lim]
            return

        if "from topic_entries" in q:
            excl_qas: set[int] = set()
            if "source_qa_id = any" in q and params and len(params) >= 3:
                excl_qas = {int(x) for x in (params[2] or [])}
            lim = int(params[-1]) if params else 10
            rows = []
            for e in self.db.entries:
                if e.get("source_qa_id") is not None and int(e["source_qa_id"]) in excl_qas:
                    continue
                rows.append(
                    (
                        e["topic_id"],
                        e["question"][:200],
                        (e["question"] + " " + e["answer"])[:500],
                        e["cosine"],
                        e.get("source_qa_id"),
                    )
                )
            self._rows = rows[:lim]
            return

        self._rows = []

    def fetchall(self) -> list[tuple]:
        return list(self._rows)

    def fetchone(self) -> Optional[tuple]:
        return self._rows[0] if self._rows else None


class _ChainFakeConn:
    def __init__(self, db: "_ChainFakePg") -> None:
        self.db = db

    def cursor(self) -> _ChainFakeCursor:
        return _ChainFakeCursor(self.db)

    def get_transaction_status(self) -> int:
        return 0

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        return None


class _ChainFakePg:
    def __init__(
        self,
        *,
        ranked_topics: list[dict],
        entries: list[dict] = (),
        invalidations: list[dict] = (),
        has_claims_tables: bool = False,
        legacy_candidate_ids: set[str] | list[str] = (),
        fail_topic_sidecar: bool = False,
        fail_qa_sidecar: bool = False,
    ) -> None:
        self.ranked_topics = list(ranked_topics)
        self.topics_by_id = {t["topic_id"]: t for t in ranked_topics}
        self.topic_embeddings = {
            t["topic_id"]: t.get("embedding", [1.0, 0.0, 0.0, 0.0])
            for t in ranked_topics
        }
        self.entries = list(entries)
        self.invalidations = [dict(r) for r in invalidations]
        self.has_claims_tables = has_claims_tables
        self.legacy_candidate_ids = {str(x) for x in legacy_candidate_ids}
        self.fail_topic_sidecar = fail_topic_sidecar
        self.fail_qa_sidecar = fail_qa_sidecar
        self.queries: list[tuple[str, Any]] = []

    def _connect(self) -> _ChainFakeConn:
        return _ChainFakeConn(self)

    @contextlib.contextmanager
    def lease(self, timeout: float | None = None):
        yield _ChainFakeConn(self)


# ─────────────────────────────────────────────────────────────────────────────
# 1. chain_recall: premises past 300 chars + M03 suppression + legacy + QA inv
# ─────────────────────────────────────────────────────────────────────────────
def test_chain_recall_extracts_premises_past_300_chars_and_filters_suppressed(monkeypatch):
    long_prefix = "A" * 360
    anchor_body = f"{long_prefix}\n<!-- premise: t_prem_sup, t_prem_leg, t_prem_ok -->"

    pg = _ChainFakePg(
        ranked_topics=[
            {
                "topic_id": "t_anchor",
                "title": "Long Anchor",
                "summary": "",
                "body": anchor_body,
                "cosine": 0.94,
            },
            {
                "topic_id": "t_prem_sup",
                "title": "Suppressed Premise",
                "summary": "",
                "body": "stale premise",
                "cosine": 0.80,
            },
            {
                "topic_id": "t_prem_leg",
                "title": "Legacy Candidate Premise",
                "summary": "",
                "body": "unrepaired candidate premise",
                "cosine": 0.79,
            },
            {
                "topic_id": "t_prem_ok",
                "title": "Active Premise",
                "summary": "",
                "body": "valid premise body",
                "cosine": 0.60,
            },
            {
                "topic_id": "t_vec_ok",
                "title": "Vector Fill",
                "summary": "",
                "body": "vector card body",
                "cosine": 0.85,
            },
        ],
        invalidations=[
            {
                "derived_kind": DERIVED_KIND_TOPIC,
                "derived_id": "t_prem_sup",
                "state": "rebuilt",  # permanent suppression regardless of state
            }
        ],
        has_claims_tables=True,
        legacy_candidate_ids={"t_prem_leg"},
    )

    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda _pg, deadline=None: True)
    out = cr_mod.chain_recall(
        "long anchor query",
        pg=pg,
        q_emb=[1.0, 0.0, 0.0, 0.0],
        cards_top_n=3,
    )

    assert out["type"] == "chain"
    assert out["anchor"]["source_id"] == "t_anchor"
    # Active premise card resolved past char 300 must be placed at front of cards
    card_ids = [c["source_id"] for c in out["cards"]]
    assert card_ids[0] == "t_prem_ok"
    assert out["cards"][0]["matched_by"] == "premise"
    assert "t_prem_sup" not in card_ids
    assert "t_prem_leg" not in card_ids
    assert set(card_ids) == {"t_prem_ok", "t_anchor", "t_vec_ok"}


def test_chain_recall_backfills_anchor_cards_and_traces_with_m03_suppression(monkeypatch):
    header = (
        '<!-- topic_v2:{"v":2,"last_qa":30,"last_at":"2026-11-28T01:00:00Z",'
        '"active_qas":[30],"superseded_qas":[10]} -->'
    )
    pg = _ChainFakePg(
        ranked_topics=[
            {
                "topic_id": "t_inv_top",
                "title": "Invalidated Top",
                "summary": "",
                "body": "stale top topic",
                "cosine": 0.99,
            },
            {
                "topic_id": "t_leg_second",
                "title": "Legacy Candidate",
                "summary": "",
                "body": "candidate topic",
                "cosine": 0.95,
            },
            {
                "topic_id": "t_active_1",
                "title": "Active 1",
                "summary": "",
                "body": f"{header}\nActive conclusion 1",
                "cosine": 0.90,
            },
            {
                "topic_id": "t_active_2",
                "title": "Active 2",
                "summary": "",
                "body": "Active conclusion 2",
                "cosine": 0.82,
            },
        ],
        entries=[
            {"topic_id": "t_active_1", "question": "q10", "answer": "superseded tv2", "cosine": 0.98, "source_qa_id": 10},
            {"topic_id": "t_active_1", "question": "q20", "answer": "m03 invalidated", "cosine": 0.97, "source_qa_id": 20},
            {"topic_id": "t_active_1", "question": "q30", "answer": "active qa 30", "cosine": 0.91, "source_qa_id": 30},
            {"topic_id": "t_active_1", "question": "q40", "answer": "active qa 40", "cosine": 0.88, "source_qa_id": 40},
        ],
        invalidations=[
            {
                "derived_kind": DERIVED_KIND_TOPIC,
                "derived_id": "t_inv_top",
                "canonical_qa_id": 20,
                "state": "stale",
            }
        ],
        has_claims_tables=True,
        legacy_candidate_ids={"t_leg_second"},
    )
    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda _pg, deadline=None: True)

    # 1. Normal query (tv2_enabled=True): excludes both tv2 superseded (10) and M03 (20), backfills 30 & 40
    res_cur = cr_mod.chain_recall(
        "现在采用什么方案？",
        pg=pg,
        q_emb=[1.0, 0.0, 0.0, 0.0],
        cards_top_n=2,
        traces_per_card=2,
        config={"prefetch": {"topic_v2_mode": True}},
    )
    assert res_cur["type"] == "chain"
    assert res_cur["anchor"]["source_id"] == "t_active_1"
    assert [c["source_id"] for c in res_cur["cards"]] == ["t_active_1", "t_active_2"]
    assert [t["source_qa_id"] for t in res_cur["traces"]["t_active_1"]] == [30, 40]

    # 2. Historical query (is_hist_query=True): preserves tv2 superseded (10) but STILL excludes M03 (20)
    res_hist = cr_mod.chain_recall(
        "以前为什么放弃旧方案？",
        pg=pg,
        q_emb=[1.0, 0.0, 0.0, 0.0],
        cards_top_n=2,
        traces_per_card=2,
        config={"prefetch": {"topic_v2_mode": True}},
    )
    hist_qa_ids = [t["source_qa_id"] for t in res_hist["traces"]["t_active_1"]]
    assert 10 in hist_qa_ids
    assert 20 not in hist_qa_ids

    # 3. tv2_enabled=False: STILL excludes M03 (20)
    res_no_tv2 = cr_mod.chain_recall(
        "现在采用什么方案？",
        pg=pg,
        q_emb=[1.0, 0.0, 0.0, 0.0],
        cards_top_n=2,
        traces_per_card=2,
        config={"prefetch": {"topic_v2_mode": False}},
    )
    no_tv2_qa_ids = [t["source_qa_id"] for t in res_no_tv2["traces"]["t_active_1"]]
    assert 20 not in no_tv2_qa_ids


def test_chain_recall_fails_open_visibly_on_sidecar_error(monkeypatch, caplog):
    pg = _ChainFakePg(
        ranked_topics=[
            {"topic_id": "t1", "title": "Topic 1", "summary": "", "body": "body 1", "cosine": 0.92},
        ],
        entries=[
            {"topic_id": "t1", "question": "q1", "answer": "a1", "cosine": 0.90, "source_qa_id": 1},
        ],
        fail_topic_sidecar=True,
        fail_qa_sidecar=True,
    )
    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda _pg, deadline=None: True)

    with caplog.at_level(logging.WARNING, logger="v3core.recall_pool"):
        res = cr_mod.chain_recall("query", pg=pg, q_emb=[1.0, 0.0, 0.0, 0.0])

    assert res["type"] == "chain"
    assert res["anchor"]["source_id"] == "t1"
    assert res.get("suppression_degraded") is True
    assert any("suppression_degraded=True" in rec.getMessage() for rec in caplog.records)


def test_chain_recall_and_premise_lookup_propagate_deadline(monkeypatch):
    pg = _ChainFakePg(
        ranked_topics=[
            {"topic_id": "t1", "title": "T1", "summary": "", "body": "b1", "cosine": 0.9},
        ],
    )
    expired = PrefetchDeadline(deadline=time.monotonic() - 1.0)
    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda _pg, deadline=None: True)

    with pytest.raises(PrefetchDeadlineExceeded):
        cr_mod.chain_recall("query", pg=pg, q_emb=[1.0, 0.0, 0.0, 0.0], deadline=expired)

    with pytest.raises(PrefetchDeadlineExceeded):
        rp_mod._chain_premise_lookup(pg, ["t1"], 3, deadline=expired)


# ─────────────────────────────────────────────────────────────────────────────
# 2. TopicRecall: PG edge loading, cache persistence, and M03 neighbor filtering
# ─────────────────────────────────────────────────────────────────────────────
class _PgEdgeFakePool:
    def __init__(
        self,
        *,
        topics: list[dict],
        pg_topic_edges: Optional[list[tuple]] = None,
        graph_edges: Optional[list[tuple]] = None,
        invalidations: list[dict] = (),
        fail_sidecar: bool = False,
    ) -> None:
        self.topics = list(topics)
        self.pg_topic_edges = pg_topic_edges
        self.graph_edges = graph_edges
        self.invalidations = [dict(r) for r in invalidations]
        self.fail_sidecar = fail_sidecar

    def lease(self, timeout: float | None = None):
        pool = self

        class _Cur:
            def __init__(self) -> None:
                self._rows: list[tuple] = []

            def __enter__(self) -> "_Cur":
                return self

            def __exit__(self, *args: Any) -> bool:
                return False

            def execute(self, sql: Any, params: Any = None) -> None:
                q = " ".join(str(sql).split()).lower()
                if "derived_memory_invalidations" in q:
                    if pool.fail_sidecar:
                        raise RuntimeError("injected sidecar error")
                    kind = params[0] if params else None
                    self._rows = [
                        (r["derived_id"],)
                        for r in pool.invalidations
                        if r.get("derived_kind") == kind
                    ]
                elif "to_regclass('public.topic_claims')" in q:
                    self._rows = [(None, None)]
                elif "to_regclass('public.topic_edges')" in q:
                    self._rows = [("public.topic_edges",)] if pool.pg_topic_edges is not None else [(None,)]
                elif "from public.topic_edges" in q:
                    self._rows = list(pool.pg_topic_edges or [])
                elif "to_regclass('public.v3_graph_edges')" in q:
                    if pool.graph_edges is not None:
                        self._rows = [("public.v3_graph_edges", "public.v3_graph_nodes")]
                    else:
                        self._rows = [(None, None)]
                elif "from public.v3_graph_edges" in q:
                    self._rows = list(pool.graph_edges or [])
                elif "select topic_id, updated_at from topics" in q:
                    self._rows = [(t["topic_id"], t["updated_at"]) for t in pool.topics]
                elif "from topics where status='active'" in q:
                    self._rows = [
                        (
                            t["topic_id"],
                            t["title"],
                            t["summary"],
                            t["body"],
                            t["embedding"],
                            t["updated_at"],
                        )
                        for t in pool.topics
                    ]
                else:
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

        class _Lease:
            def __init__(self) -> None:
                self.connection = _Conn()

            def close(self) -> None:
                return None

            def __enter__(self) -> _Conn:
                return self.connection

            def __exit__(self, *args: Any) -> bool:
                self.close()
                return False

        return _Lease()


def _sample_pg_topics() -> list[dict]:
    ts = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
    return [
        {
            "topic_id": "t1",
            "title": "Anchor Topic",
            "summary": "s1",
            "body": "b1",
            "embedding": [1.0, 0.0, 0.0],
            "updated_at": ts,
        },
        {
            "topic_id": "t2",
            "title": "Suppressed Neighbor",
            "summary": "s2",
            "body": "b2",
            "embedding": [0.0, 1.0, 0.0],
            "updated_at": ts,
        },
        {
            "topic_id": "t3",
            "title": "Active Neighbor",
            "summary": "s3",
            "body": "b3",
            "embedding": [0.0, 0.0, 1.0],
            "updated_at": ts,
        },
    ]


def test_topic_recall_pg_loads_topic_edges_persists_cache_and_filters_m03(tmp_path: Path):
    pool = _PgEdgeFakePool(
        topics=_sample_pg_topics(),
        pg_topic_edges=[("t1", "t2", 0.95), ("t1", "t3", 0.80)],
        invalidations=[{"derived_kind": DERIVED_KIND_TOPIC, "derived_id": "t2", "state": "stale"}],
    )
    tr = TopicRecall(embed_cfg=None, pool=pool)
    tr._cache_dir = tmp_path
    tr._ensure_loaded()

    assert len(tr._edges) == 2
    # get_related_topics must exclude M03-suppressed t2 and return t3
    rel = tr.get_related_topics("t1")
    assert [t["id"] for _, t in rel] == ["t3"]

    # format_context must not leak suppressed neighbor title
    ctx = tr.format_context([(0.95, tr._topics[0])])
    assert "Active Neighbor" in ctx
    assert "Suppressed Neighbor" not in ctx

    # topic_meta.json persists edges while keeping CANDIDATE_PROJECTION_VERSION == 2
    meta = json.loads((tmp_path / TOPIC_META_NAME).read_text(encoding="utf-8"))
    assert meta["candidate_projection_version"] == CANDIDATE_PROJECTION_VERSION == 2
    assert len(meta["edges"]) == 2

    # Fresh TopicRecall restores edges from cache and still enforces M03 filtering
    tr2 = TopicRecall(embed_cfg=None, pool=pool)
    tr2._cache_dir = tmp_path
    assert tr2._try_load_npz_cache() is True
    assert len(tr2._edges) == 2
    rel2 = tr2.get_related_topics("t1")
    assert [t["id"] for _, t in rel2] == ["t3"]


def test_topic_recall_pg_loads_v3_graph_edges_fallback(tmp_path: Path):
    pool = _PgEdgeFakePool(
        topics=_sample_pg_topics(),
        pg_topic_edges=None,
        graph_edges=[("t1", "t3", 2.0)],
    )
    tr = TopicRecall(embed_cfg=None, pool=pool)
    tr._cache_dir = tmp_path
    tr._ensure_loaded()

    assert tr._edges == [("t1", "t3", 2.0)]
    rel = tr.get_related_topics("t1")
    assert [t["id"] for _, t in rel] == ["t3"]


def test_topic_recall_pg_loads_local_sqlite_edges_when_pg_edge_tables_absent(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "v3_topic_full.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE topic_edges (source_id TEXT, target_id TEXT, weight REAL)")
    conn.execute("INSERT INTO topic_edges VALUES ('t1', 't3', 0.77)")
    conn.commit()
    conn.close()

    monkeypatch.setattr("v3core.topic_recall.DB_PATH", lambda: str(db_file))
    pool = _PgEdgeFakePool(
        topics=_sample_pg_topics(),
        pg_topic_edges=None,
        graph_edges=None,
    )
    tr = TopicRecall(embed_cfg=None, pool=pool)
    tr._cache_dir = tmp_path / "cache"
    tr._ensure_loaded()

    assert tr._edges == [("t1", "t3", 0.77)]
    rel = tr.get_related_topics("t1")
    assert [t["id"] for _, t in rel] == ["t3"]


# ─────────────────────────────────────────────────────────────────────────────
# 3. graph_recall.fetch_related_topics: OBSERVED_IN join + active/M03/legacy
# ─────────────────────────────────────────────────────────────────────────────
class _GraphFakePg:
    """In-memory graph engine that actually evaluates the SQL join direction."""

    def __init__(
        self,
        *,
        nodes: list[dict],
        edges: list[dict],
        active_topics: dict[str, str],
        invalidations: list[dict] = (),
        has_claims_tables: bool = False,
        legacy_candidate_ids: set[str] | list[str] = (),
        fail_sidecar: bool = False,
    ) -> None:
        self.nodes = list(nodes)
        self.edges = list(edges)
        self.active_topics = dict(active_topics)
        self.invalidations = [dict(r) for r in invalidations]
        self.has_claims_tables = has_claims_tables
        self.legacy_candidate_ids = {str(x) for x in legacy_candidate_ids}
        self.fail_sidecar = fail_sidecar
        self.queries: list[str] = []

    def _connect(self):
        db = self

        class _Cur:
            def __init__(self) -> None:
                self._rows: list[tuple] = []
                self.closed = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()
                return False

            def close(self) -> None:
                self.closed = True

            def execute(self, sql: Any, params: Any = None) -> None:
                q = " ".join(str(sql).split()).lower()
                db.queries.append(q)

                if "derived_memory_invalidations" in q:
                    if db.fail_sidecar:
                        raise RuntimeError("injected graph sidecar failure")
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
                    in_nodes = set(params[0] or [])
                    excl_tids = set(params[1] or [])
                    lim = int(params[2])
                    e1_type = "OBSERVED_IN" if "e1.edge_type = 'observed_in'" in q else "MENTIONS_TOPIC"
                    # Verify exact join direction requested by SQL!
                    uses_correct_join = (
                        "e2.from_node = e1.from_node" in q
                        and "n2.node_id = e2.to_node" in q
                    )
                    node_by_id = {n["node_id"]: n for n in db.nodes}
                    co_nodes: dict[tuple[str, str], set[Any]] = {}
                    for e1 in db.edges:
                        if e1["edge_type"] != e1_type or e1["to_node"] not in in_nodes:
                            continue
                        for e2 in db.edges:
                            if e2["edge_type"] != "MENTIONS_TOPIC":
                                continue
                            if uses_correct_join:
                                if e2["from_node"] != e1["from_node"]:
                                    continue
                                n2 = node_by_id.get(e2["to_node"])
                            else:
                                if e2["to_node"] != e1["from_node"]:
                                    continue
                                n2 = node_by_id.get(e2["from_node"])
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

                if "from topics" in q and "topic_id = any" in q:
                    rel_ids = set(params[0] or [])
                    include_updated = "updated_at" in q
                    self._rows = [
                        (tid, title, None) if include_updated else (tid, title)
                        for tid, title in db.active_topics.items()
                        if tid in rel_ids
                    ]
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


def test_graph_recall_observed_in_fallback_and_filters_inactive_m03_legacy():
    # No two-hop MENTIONS_TOPIC pairs for t_in; only OBSERVED_IN (obs_1 -> t_in)
    # and MENTIONS_TOPIC (obs_1 -> t_ok, t_inactive, t_sup, t_leg)
    pg = _GraphFakePg(
        nodes=[
            {"node_id": 1, "source_table": "topics", "source_id": "t_in", "title": "t_in"},
            {"node_id": 10, "source_table": "observations", "source_id": "obs_1", "title": "obs_1"},
            {"node_id": 2, "source_table": "topics", "source_id": "t_ok", "title": "t_ok"},
            {"node_id": 3, "source_table": "topics", "source_id": "t_inactive", "title": "Stale Node Title"},
            {"node_id": 4, "source_table": "topics", "source_id": "t_sup", "title": "t_sup"},
            {"node_id": 5, "source_table": "topics", "source_id": "t_leg", "title": "t_leg"},
        ],
        edges=[
            {"from_node": 10, "to_node": 1, "edge_type": "OBSERVED_IN"},
            {"from_node": 10, "to_node": 2, "edge_type": "MENTIONS_TOPIC"},
            {"from_node": 10, "to_node": 3, "edge_type": "MENTIONS_TOPIC"},
            {"from_node": 10, "to_node": 4, "edge_type": "MENTIONS_TOPIC"},
            {"from_node": 10, "to_node": 5, "edge_type": "MENTIONS_TOPIC"},
        ],
        active_topics={
            "t_in": "Input Topic",
            "t_ok": "Hydrated Active Title",
            # t_inactive intentionally absent (archived/inactive)
            "t_sup": "Suppressed Active Title",
            "t_leg": "Legacy Candidate Title",
        },
        invalidations=[
            {"derived_kind": DERIVED_KIND_TOPIC, "derived_id": "t_sup", "state": "rebuilt"}
        ],
        has_claims_tables=True,
        legacy_candidate_ids={"t_leg"},
    )

    related = gr_mod.fetch_related_topics(pg, ["t_in"], limit=5)
    assert related == [{"topic_id": "t_ok", "title": "Hydrated Active Title"}]


def test_graph_recall_fails_open_visibly_and_propagates_deadline(caplog):
    pg = _GraphFakePg(
        nodes=[
            {"node_id": 1, "source_table": "topics", "source_id": "t_in", "title": "t_in"},
            {"node_id": 10, "source_table": "observations", "source_id": "obs_1", "title": "obs_1"},
            {"node_id": 2, "source_table": "topics", "source_id": "t_ok", "title": "t_ok"},
        ],
        edges=[
            {"from_node": 10, "to_node": 1, "edge_type": "OBSERVED_IN"},
            {"from_node": 10, "to_node": 2, "edge_type": "MENTIONS_TOPIC"},
        ],
        active_topics={"t_in": "In", "t_ok": "Active OK"},
        fail_sidecar=True,
    )

    with caplog.at_level(logging.WARNING, logger="v3core.graph_index"):
        related = gr_mod.fetch_related_topics(pg, ["t_in"], limit=5)

    assert related == [{"topic_id": "t_ok", "title": "Active OK"}]
    assert any("suppression_degraded=True" in rec.getMessage() for rec in caplog.records)

    expired = PrefetchDeadline(deadline=time.monotonic() - 1.0)
    with pytest.raises(PrefetchDeadlineExceeded):
        gr_mod.fetch_related_topics(pg, ["t_in"], limit=5, deadline=expired)


def test_fetch_related_topics_single_connection_pool_no_deadlock_and_closes_cursor():
    import contextlib
    from v3core import graph_recall as gr_mod

    state = {"leased": 0, "max_concurrent": 0, "cursors": []}

    class _TrackedCur:
        def __init__(self) -> None:
            self.closed = False
            self._rows: list[tuple] = []
            state["cursors"].append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()
            return False

        def close(self) -> None:
            self.closed = True

        def execute(self, sql: Any, params: Any = None) -> None:
            q = " ".join(str(sql).split()).lower()
            if "derived_memory_invalidations" in q:
                self._rows = []
            elif "select node_id from v3_graph_nodes" in q:
                self._rows = []
            else:
                self._rows = []

        def fetchall(self):
            return list(self._rows)

        def fetchone(self):
            return None

    class _SingleLeaseConn:
        def cursor(self):
            return _TrackedCur()

        def rollback(self):
            pass

    class _SingleConnPool:
        @contextlib.contextmanager
        def lease(self, timeout=None):
            assert state["leased"] == 0, "nested pool lease detected (would deadlock max_connections=1)"
            state["leased"] += 1
            state["max_concurrent"] = max(state["max_concurrent"], state["leased"])
            try:
                yield _SingleLeaseConn()
            finally:
                state["leased"] -= 1

    out = gr_mod.fetch_related_topics(_SingleConnPool(), ["t_in"], limit=5)
    assert out == []
    assert state["max_concurrent"] == 1
    assert state["leased"] == 0
    assert state["cursors"] and all(c.closed for c in state["cursors"])
