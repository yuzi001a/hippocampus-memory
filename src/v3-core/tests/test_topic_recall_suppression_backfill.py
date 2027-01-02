# -*- coding: utf-8 -*-
"""Unit tests for centralized M03 topic suppression, pre-truncation backfill,
TopicRecallCache reuse in search/prefetch tools, and session_id forwarding in
v3_get(target='search').
"""
from __future__ import annotations

import json
import logging
import time
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest

from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
from v3core.derived_invalidation import DERIVED_KIND_TOPIC
from v3core.topic_recall import TopicRecall
from v3core.topic_recall_cache import TopicRecallCache


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic in-memory PG fake (same lease contract as test_m03_recall_suppression)
# ─────────────────────────────────────────────────────────────────────────────
class _FakeCursor:
    def __init__(self, db: "_FakePg") -> None:
        self.db = db
        self._many: list = []

    def execute(self, sql: Any, params: Any = None) -> None:
        self.db.queries.append((str(sql), params))
        if self.db.fail_reads:
            raise RuntimeError("injected sidecar read failure")
        upper = " ".join(str(sql).split()).upper()
        if "DERIVED_MEMORY_INVALIDATIONS" in upper and "SELECT DERIVED_ID" in upper:
            kind = params[0] if params else None
            rows = [r for r in self.db.invalidations if r["derived_kind"] == kind]
            self._many = [(r["derived_id"],) for r in rows]
        elif "DERIVED_MEMORY_INVALIDATIONS" in upper:
            self._many = [(1,)]
        else:
            self._many = []

    def fetchone(self) -> Optional[tuple]:
        return self._many[0] if self._many else None

    def fetchall(self) -> list:
        return list(self._many)

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *_a: Any) -> bool:
        return False


class _FakeConn:
    def __init__(self, db: "_FakePg") -> None:
        self.db = db

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self.db)

    def get_transaction_status(self) -> int:
        return 0

    def close(self) -> None:
        return None


class _FakeLease:
    def __init__(self, db: "_FakePg") -> None:
        self.connection = _FakeConn(db)
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> _FakeConn:
        return self.connection

    def __exit__(self, *_a: Any) -> bool:
        self.close()
        return False


class _FakePg:
    def __init__(self, invalidations: Any = (), *, fail_reads: bool = False) -> None:
        self.invalidations = [dict(r) for r in invalidations]
        self.fail_reads = fail_reads
        self.queries: list = []

    def lease(self, timeout: Optional[float] = None) -> _FakeLease:
        return _FakeLease(self)


def _inv(topic_id: str, state: str = "stale") -> dict:
    return {"derived_kind": DERIVED_KIND_TOPIC, "derived_id": topic_id, "state": state}


def _make_recall(pool: Any = None, *, vectorized: bool = True, embed_cfg: Any = None) -> TopicRecall:
    """Build a pre-loaded TopicRecall with 3 ranked topics for query vector [1, 0, 0, 0]."""
    tr = TopicRecall(embed_cfg=embed_cfg, pool=pool)
    tr._topics = [
        {
            "id": "t_inv_1",
            "title": "Invalidated Top 1",
            "summary": "stale fact",
            "body": "Old stale fact",
            "emb": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        },
        {
            "id": "t_ok_1",
            "title": "Valid Rank 2",
            "summary": "current fact 1",
            "body": "Current fact 1",
            "emb": np.array([0.92, 0.39, 0.0, 0.0], dtype=np.float32),
        },
        {
            "id": "t_ok_2",
            "title": "Valid Rank 3",
            "summary": "current fact 2",
            "body": "Current fact 2",
            "emb": np.array([0.80, 0.60, 0.0, 0.0], dtype=np.float32),
        },
    ]
    if vectorized:
        tr._build_matrix()
    else:
        tr._emb_matrix = None
        tr._emb_norms = None
    return tr


_Q_EMB = [1.0, 0.0, 0.0, 0.0]


# ─────────────────────────────────────────────────────────────────────────────
# 1. TopicRecall.match(): suppression + pre-truncation backfill (vectorized & fallback)
# ─────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("vectorized", [True, False], ids=["vectorized", "fallback"])
def test_topic_recall_match_suppresses_and_backfills_limit_1_and_2(vectorized: bool):
    pg = _FakePg([_inv("t_inv_1")])
    tr = _make_recall(pool=pg, vectorized=vectorized)

    m1 = tr.match("q", top_k=1, query_embedding=_Q_EMB)
    assert [t["id"] for _, t in m1] == ["t_ok_1"]

    m2 = tr.match("q", top_k=2, query_embedding=_Q_EMB)
    assert [t["id"] for _, t in m2] == ["t_ok_1", "t_ok_2"]

    # suppress_invalidated=False opts out of M03 sidecar suppression
    raw = tr.match("q", top_k=1, query_embedding=_Q_EMB, suppress_invalidated=False)
    assert [t["id"] for _, t in raw] == ["t_inv_1"]


@pytest.mark.parametrize("vectorized", [True, False], ids=["vectorized", "fallback"])
def test_topic_recall_match_merges_exclude_ids_and_backfills(vectorized: bool):
    pg = _FakePg([_inv("t_inv_1")])
    tr = _make_recall(pool=pg, vectorized=vectorized)

    m1 = tr.match("q", top_k=1, query_embedding=_Q_EMB, exclude_ids=["t_ok_1"])
    assert [t["id"] for _, t in m1] == ["t_ok_2"]

    # exclude_ids still applies even when suppress_invalidated=False
    m_only_excl = tr.match(
        "q",
        top_k=1,
        query_embedding=_Q_EMB,
        suppress_invalidated=False,
        exclude_ids=["t_inv_1"],
    )
    assert [t["id"] for _, t in m_only_excl] == ["t_ok_1"]


def test_topic_recall_match_late_invalidation_on_warm_instance():
    pg = _FakePg([])
    tr = _make_recall(pool=pg, vectorized=True)

    before = tr.match("q", top_k=1, query_embedding=_Q_EMB)
    assert [t["id"] for _, t in before] == ["t_inv_1"]

    # Late invalidation arrives without rebuilding _topics / _emb_matrix
    pg.invalidations.append(_inv("t_inv_1", state="rebuilt"))

    after = tr.match("q", top_k=1, query_embedding=_Q_EMB)
    assert [t["id"] for _, t in after] == ["t_ok_1"]


def test_topic_recall_match_fails_open_with_suppression_degraded_log(caplog):
    pg = _FakePg([], fail_reads=True)
    tr = _make_recall(pool=pg, vectorized=True)

    with caplog.at_level(logging.WARNING, logger="v3core.topic_recall"):
        matches = tr.match("q", top_k=2, query_embedding=_Q_EMB)

    assert [t["id"] for _, t in matches] == ["t_inv_1", "t_ok_1"]
    assert any("suppression_degraded=True" in rec.getMessage() for rec in caplog.records)


def test_topic_recall_match_offline_pg_none_is_empty_and_non_degraded(monkeypatch, caplog):
    monkeypatch.setattr("v3core.topic_recall._get_pg_conn", lambda: None)
    tr = _make_recall(pool=None, vectorized=True)

    with caplog.at_level(logging.WARNING, logger="v3core.topic_recall"):
        matches = tr.match("q", top_k=2, query_embedding=_Q_EMB)

    assert [t["id"] for _, t in matches] == ["t_inv_1", "t_ok_1"]
    assert not any("suppression_degraded=True" in rec.getMessage() for rec in caplog.records)


def test_topic_recall_match_propagates_prefetch_deadline_exceeded():
    class _DeadlinePool:
        def lease(self, timeout=None, deadline=None):
            raise PrefetchDeadlineExceeded("budget exhausted during suppression read")

    tr = _make_recall(pool=_DeadlinePool(), vectorized=True)

    # 1. Expired deadline checked before suppression read
    expired = PrefetchDeadline(deadline=time.monotonic() - 1.0)
    with pytest.raises(PrefetchDeadlineExceeded):
        tr.match("q", top_k=1, query_embedding=_Q_EMB, deadline=expired)

    # 2. Deadline raised inside pool.lease during read_suppression propagates
    with pytest.raises(PrefetchDeadlineExceeded):
        tr.match("q", top_k=1, query_embedding=_Q_EMB)


def test_topic_recall_chain_and_hierarchical_recall_inherit_suppression(monkeypatch):
    pg = _FakePg([_inv("t_inv_1")])
    tr = _make_recall(pool=pg, vectorized=True, embed_cfg={"endpoint": "http://e"})
    monkeypatch.setattr("v3core.topic_recall.call_embedding", lambda *a, **k: list(_Q_EMB))

    hier = tr.hierarchical_recall("q")
    assert "Invalidated Top 1" not in hier
    assert "Valid Rank 2" in hier

    chain = tr.chain_recall("q")
    card_ids = [t["id"] for _, t in chain["cards"]]
    assert "t_inv_1" not in card_ids
    assert card_ids == ["t_ok_1", "t_ok_2"]


# ─────────────────────────────────────────────────────────────────────────────
# 2. handle_v3_get(target='search') forwards session_id to handle_v3_search
# ─────────────────────────────────────────────────────────────────────────────
def test_handle_v3_get_search_forwards_session_id_into_scoped_recall(monkeypatch):
    from v3core.tools.api_get import handle_v3_get

    captured: dict[str, Any] = {}

    class _FakeCore:
        def search_cards(self, query, category=None, limit=10, read_context=None):
            captured["query"] = query
            captured["category"] = category
            captured["limit"] = limit
            captured["read_context"] = read_context
            return [{"source_id": "scoped_1", "title": "Scoped Fact"}]

    def _fake_enforce(cfg, *, session_id="", **kw):
        captured["session_id_arg"] = session_id
        rc = SimpleNamespace(session_id=session_id) if session_id else None
        return SimpleNamespace(read_context=rc)

    monkeypatch.setattr("v3core.memory_scope.enforce_read_scope", _fake_enforce)

    raw = handle_v3_get(
        {"target": "search", "query": "status", "limit": 3, "session_id": "sess_42"},
        core=_FakeCore(),
        effective_config={},
    )
    payload = json.loads(raw)
    assert payload["success"] is True
    assert payload["source"] == "scoped_recall"
    assert payload["scope_bound"] is True
    assert captured["session_id_arg"] == "sess_42"
    assert captured["read_context"].session_id == "sess_42"
    assert captured["limit"] == 3


# ─────────────────────────────────────────────────────────────────────────────
# 3. handle_v3_search & unscoped handle_v3_prefetch reuse core.topic_recall_cache
# ─────────────────────────────────────────────────────────────────────────────
def _make_cached_core(pg: _FakePg) -> tuple[SimpleNamespace, TopicRecallCache, TopicRecall]:
    tr = _make_recall(pool=pg, vectorized=True, embed_cfg={"endpoint": "http://e"})
    cache = TopicRecallCache(pool=pg, config=None)
    with cache._lock:
        cache._topic_recall = tr
        cache._topic_recall_count = len(tr._topics)
    core = SimpleNamespace(topic_recall_cache=cache, pg_pool=pg, config={})
    return core, cache, tr


def test_handle_v3_search_reuses_topic_recall_cache_and_suppresses(monkeypatch):
    from v3core.tools.search import handle_v3_search

    pg = _FakePg([_inv("t_inv_1")])
    core, cache, cached_tr = _make_cached_core(pg)
    try:
        monkeypatch.setattr("v3core.embedding.safe_embed_cfg", lambda cfg: {"endpoint": "http://e"})
        monkeypatch.setattr("v3core.topic_recall.call_embedding", lambda *a, **k: list(_Q_EMB))

        def _forbid_new(*a, **k):
            raise AssertionError("TopicRecall should not be constructed when core.topic_recall_cache is warm")

        monkeypatch.setattr("v3core.topic_recall.TopicRecall", _forbid_new)

        raw = handle_v3_search(
            {"query": "current fact", "limit": 1},
            core=core,
            effective_config={},
            pool=pg,
        )
        payload = json.loads(raw)
        assert payload["success"] is True
        assert payload["source"] == "v2_topic"
        assert [r["source_id"] for r in payload["results"]] == ["topic_t_ok_1"]

        # Late invalidation on the same warm cached TopicRecall takes effect immediately
        pg.invalidations.append(_inv("t_ok_1"))
        raw2 = handle_v3_search(
            {"query": "current fact", "limit": 1},
            core=core,
            effective_config={},
            pool=pg,
        )
        payload2 = json.loads(raw2)
        assert [r["source_id"] for r in payload2["results"]] == ["topic_t_ok_2"]
        assert cache.get_topic_recall() is cached_tr
    finally:
        cache.close(timeout=2.0)


@pytest.mark.parametrize("fmt", ["json", "context", "ids", "chain"])
def test_handle_v3_prefetch_unscoped_reuses_cache_and_suppresses_all_formats(monkeypatch, fmt: str):
    from v3core.tools import handle_v3_prefetch

    pg = _FakePg([_inv("t_inv_1")])
    core, cache, _cached_tr = _make_cached_core(pg)
    try:
        monkeypatch.setattr("v3core.embedding.safe_embed_cfg", lambda cfg: {"endpoint": "http://e"})
        monkeypatch.setattr("v3core.topic_recall.call_embedding", lambda *a, **k: list(_Q_EMB))

        def _forbid_new(*a, **k):
            raise AssertionError("TopicRecall should not be constructed when core.topic_recall_cache is warm")

        monkeypatch.setattr("v3core.topic_recall.TopicRecall", _forbid_new)

        raw = handle_v3_prefetch(
            {"query": "current fact", "limit": 1, "format": fmt},
            core=core,
            effective_config={},
            pool=pg,
        )
        payload = json.loads(raw)
        assert payload["success"] is True
        assert payload["format"] == fmt
        if fmt == "json":
            assert [c["source_id"] for c in payload["cards"]] == ["topic_t_ok_1"]
        elif fmt == "ids":
            assert payload["ids"] == ["topic_t_ok_1"]
        elif fmt == "context":
            assert "Invalidated Top 1" not in payload["context"]
            assert "Valid Rank 2" in payload["context"]
        elif fmt == "chain":
            card_ids = [c[1]["id"] for c in payload["cards"]]
            assert "t_inv_1" not in card_ids
            assert card_ids[0] == "t_ok_1"
    finally:
        cache.close(timeout=2.0)
