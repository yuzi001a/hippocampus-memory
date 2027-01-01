# -*- coding: utf-8 -*-
"""Unit tests for v3core._current_fact_filter and unified current-fact filtering across recall/search."""
from __future__ import annotations

import contextlib
import json
import logging
from types import SimpleNamespace

import pytest

import v3core
from v3core import V3Core
from v3core import _current_fact_filter as cff
from v3core import derived_suppression as ds
from v3core import recall_pool as rp
from v3core.config_model import from_legacy_dict
from v3core.tools.api_get import handle_v3_get
from v3core.tools.search import handle_v3_search
from v3core.types import RecallHit


# ---------------------------------------------------------------------------
# Helpers / fakes
# ---------------------------------------------------------------------------


class _FakeCur:
    def __init__(
        self,
        *,
        table_exists: bool = True,
        invalidated_topics: set[str] | None = None,
        invalidated_obs: set[str] | None = None,
        invalidated_qas: set[int] | None = None,
        topic_entry_rows: list | None = None,
        fail_sidecar: bool = False,
        fail_qa_sidecar: bool = False,
        real_dsn: str | None = None,
    ):
        self.table_exists = table_exists
        self.invalidated_topics = set(invalidated_topics or ())
        self.invalidated_obs = set(invalidated_obs or ())
        self.invalidated_qas = set(invalidated_qas or ())
        self.topic_entry_rows = list(topic_entry_rows or ())
        self.fail_sidecar = fail_sidecar
        self.fail_qa_sidecar = fail_qa_sidecar
        self.executed: list[tuple[str, object]] = []
        self._last_rows: list = []
        self._last_one = None
        if real_dsn is not None:
            self.connection = SimpleNamespace(dsn=real_dsn)
            self.mogrify = lambda q, p=None: b""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))
        sql_l = sql.lower()
        if "to_regclass" in sql_l:
            self._last_one = ("public.derived_memory_invalidations",) if self.table_exists else (None,)
            self._last_rows = [self._last_one]
            return
        if "from public.derived_memory_invalidations" in sql_l and "derived_id" in sql_l:
            if self.fail_sidecar:
                raise RuntimeError("sidecar unreadable")
            kind = params[0] if params else ""
            ids = self.invalidated_obs if kind == ds.DERIVED_KIND_OBSERVER_NOTE else self.invalidated_topics
            self._last_rows = [(x,) for x in sorted(ids)]
            return
        if "from public.derived_memory_invalidations" in sql_l and "canonical_qa_id" in sql_l:
            if self.fail_qa_sidecar or self.fail_sidecar:
                raise RuntimeError("qa sidecar unreadable")
            req = set(params[0]) if params and params[0] else set()
            self._last_rows = [(q,) for q in sorted(self.invalidated_qas & req)]
            return
        if "from topic_entries" in sql_l:
            self._last_rows = list(self.topic_entry_rows)
            return
        self._last_rows = []
        self._last_one = None

    def fetchone(self):
        return self._last_one

    def fetchall(self):
        return list(self._last_rows)


class _FakePg:
    def __init__(self, cur: _FakeCur):
        self._cur = cur

    def cursor(self):
        return self._cur

    def rollback(self):
        pass

    def is_connected(self):
        return True


# ---------------------------------------------------------------------------
# 1. _current_fact_filter.py unit tests
# ---------------------------------------------------------------------------


def test_filter_observation_note_rows_drops_invalidated_and_respects_monkeypatch(monkeypatch):
    parent_rows = [(10, "v10", "old"), (11, "v11", "cur")]
    child_rows = [(10, "v10", "old_child"), (12, "v12", "cur_child")]

    cur = _FakeCur(table_exists=True, invalidated_obs={"10"})
    kept_p, kept_c, drops, degraded = cff.filter_observation_note_rows(cur, parent_rows, child_rows)
    assert [r[0] for r in kept_p] == [11]
    assert [r[0] for r in kept_c] == [12]
    assert drops == ["note:v10", "note:v10"]
    assert degraded is False

    # Monkeypatching v3core.derived_suppression.table_installed must intercept calls.
    monkeypatch.setattr("v3core.derived_suppression.table_installed", lambda c: False)
    kept_p2, kept_c2, drops2, degraded2 = cff.filter_observation_note_rows(cur, parent_rows, child_rows)
    assert kept_p2 == parent_rows
    assert kept_c2 == child_rows
    assert drops2 == []
    assert degraded2 is False


def test_filter_observation_note_rows_fails_open_with_degraded_marker(caplog):
    parent_rows = [(10, "v10", "old")]
    child_rows = []
    cur = _FakeCur(table_exists=True, fail_sidecar=True)

    with caplog.at_level(logging.WARNING):
        kept_p, kept_c, drops, degraded = cff.filter_observation_note_rows(
            cur, parent_rows, child_rows, where="test obs lane"
        )
    assert kept_p == parent_rows
    assert kept_c == []
    assert drops == []
    assert degraded is True
    assert "suppression_degraded=True" in caplog.text


def test_suppress_topic_hits_and_filter_topic_matches_fail_open_and_filter(monkeypatch, caplog):
    hits = {
        "topic_t_old": RecallHit("topic_t_old", "Old", "stale", kind="topic"),
        "topic_t_new": RecallHit("topic_t_new", "New", "fresh", kind="topic"),
        "card_1": RecallHit("card_1", "Card", "body", kind="card"),
    }
    monkeypatch.setattr(
        ds,
        "read_suppression",
        lambda pg, kind: ds.DerivedSuppression(kind, frozenset({"t_old"}), False, ""),
    )
    removed, degraded = cff.suppress_topic_hits(hits, pg=object())
    assert removed == ["topic_t_old"]
    assert degraded is False
    assert set(hits) == {"topic_t_new", "card_1"}

    matches = [
        (0.95, {"id": "t_old", "title": "Old", "summary": "S", "body": "B"}),
        (0.85, {"id": "t_new", "title": "New", "summary": "S", "body": "B"}),
    ]
    kept, removed_m, degraded_m = cff.filter_topic_matches(matches, pg=object())
    assert [t["id"] for _, t in kept] == ["t_new"]
    assert removed_m == ["topic_t_old"]
    assert degraded_m is False

    # Degraded read must fail open and emit suppression_degraded=True.
    monkeypatch.setattr(
        ds,
        "read_suppression",
        lambda pg, kind: ds.DerivedSuppression(kind, frozenset(), True, "db timeout"),
    )
    with caplog.at_level(logging.WARNING):
        kept_d, removed_d, degraded_d = cff.filter_topic_matches(matches, pg=object())
    assert len(kept_d) == 2
    assert removed_d == []
    assert degraded_d is True
    assert "suppression_degraded=True" in caplog.text


def test_scoped_qa_invalidation_clause_reexported_and_cached():
    assert rp._scoped_qa_invalidation_clause is cff._scoped_qa_invalidation_clause
    assert rp.clear_scoped_qa_invalidation_cache is cff.clear_scoped_qa_invalidation_cache

    rp.clear_scoped_qa_invalidation_cache()
    real_cur = _FakeCur(table_exists=True, real_dsn="host=127.0.0.1 dbname=test_cff")
    c1 = rp._scoped_qa_invalidation_clause(real_cur, alias="q")
    c2 = rp._scoped_qa_invalidation_clause(real_cur, alias="q")
    assert "derived_memory_invalidations" in c1
    assert c1 == c2
    assert len(real_cur.executed) == 1  # cached for real cursor with DSN

    rp.clear_scoped_qa_invalidation_cache()
    c3 = rp._scoped_qa_invalidation_clause(real_cur, alias="q")
    assert c3 == c1
    assert len(real_cur.executed) == 2


def test_apply_topic_v2_supersession_guard_delegates(monkeypatch):
    import v3core.topic_v2 as tv2

    seen = {}

    def _fake_fetch(pg, qids, *, state_dir=None):
        seen["qids"] = list(qids)
        return {42}

    def _fake_guard(scored, *, query, trace=None, probe_fn=None, extra_superseded_qa_ids=None):
        seen["extra"] = set(extra_superseded_qa_ids or ())
        seen["query"] = query
        return {"demoted_sids": ["qa_42"]}

    monkeypatch.setattr(tv2, "fetch_pg_superseded_qa_ids", _fake_fetch)
    monkeypatch.setattr(tv2, "apply_topic_v2_ranking_guard", _fake_guard)

    scored = [
        RecallHit("qa_42", "Old QA", "stale", kind="qa"),
        RecallHit("qa_99", "New QA", "fresh", kind="qa"),
    ]
    info = cff.apply_topic_v2_supersession_guard(scored, query="test query", pg=object(), config={})
    assert info == {"demoted_sids": ["qa_42"]}
    assert seen["qids"] == [42, 99]
    assert seen["extra"] == {42}
    assert seen["query"] == "test query"


# ---------------------------------------------------------------------------
# 2. _fetch_facts(include_superseded=...)
# ---------------------------------------------------------------------------


def test_fetch_facts_honors_include_superseded_flag(caplog):
    rows = [
        ("t_bad", 1, "old topic q", "old topic a", "2026-01-01T00:00:00Z", 101),
        ("t_ok", 2, "stale qa q", "stale qa a", "2026-01-02T00:00:00Z", 202),
        ("t_ok", 3, "fresh q", "fresh a", "2026-01-03T00:00:00Z", 303),
    ]
    cur = _FakeCur(
        table_exists=True,
        invalidated_topics={"t_bad"},
        invalidated_qas={202},
        topic_entry_rows=rows,
    )
    pg = _FakePg(cur)

    # include_superseded=False excludes both invalidated topic and invalidated source_qa_id.
    current_only = rp._fetch_facts(["t_bad", "t_ok"], pg, include_superseded=False)
    assert "t_bad" not in current_only
    assert [f["id"] for f in current_only["t_ok"]] == [3]

    # include_superseded=True returns all entries.
    all_facts = rp._fetch_facts(["t_bad", "t_ok"], pg, include_superseded=True)
    assert [f["id"] for f in all_facts["t_bad"]] == [1]
    assert [f["id"] for f in all_facts["t_ok"]] == [2, 3]

    # Sidecar read failure fails open with suppression_degraded=True.
    cur_bad = _FakeCur(table_exists=True, topic_entry_rows=rows, fail_sidecar=True)
    with caplog.at_level(logging.WARNING):
        degraded_facts = rp._fetch_facts(["t_bad", "t_ok"], _FakePg(cur_bad), include_superseded=False)
    assert [f["id"] for f in degraded_facts["t_bad"]] == [1]
    assert [f["id"] for f in degraded_facts["t_ok"]] == [2, 3]
    assert "suppression_degraded=True" in caplog.text


# ---------------------------------------------------------------------------
# 3. handle_v3_get(target='search') session_id & scope forwarding
# ---------------------------------------------------------------------------


def test_v3_get_search_forwards_session_id_and_activates_scoped_recall(monkeypatch):
    import v3core.topic_recall as tr_mod

    monkeypatch.setattr(
        tr_mod,
        "TopicRecall",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("unscoped TopicRecall must not run")),
    )

    seen_calls = []

    class _ScopedCore:
        def search_cards(self, query, category=None, limit=10, *, read_context=None):
            seen_calls.append((query, category, limit, read_context))
            return [
                {
                    "source_id": "topic_t1",
                    "title": "Current Fact",
                    "kind": "topic",
                    "active_claims": [{"claim_id": "c1", "claim_text": "Current", "effective_at": None, "evidence_qa_ids": [1]}],
                }
            ]

    cfg = from_legacy_dict({"body": {"project_id": "proj-x", "agent_id": "ag-x"}})
    raw = handle_v3_get(
        {
            "target": "search",
            "query": "latest setting",
            "limit": 5,
            "session_id": "sess-99",
        },
        effective_config=cfg,
        core=_ScopedCore(),
    )
    res = json.loads(raw)
    assert res["success"] is True
    assert res["source"] == "scoped_recall"
    assert res["scope_bound"] is True
    assert len(seen_calls) == 1
    assert seen_calls[0][3].session_id == "sess-99"
    assert seen_calls[0][3].project_id == "proj-x"
    assert res["results"][0]["active_claims"][0]["claim_id"] == "c1"


# ---------------------------------------------------------------------------
# 4. Unscoped handle_v3_search topic suppression + fallback
# ---------------------------------------------------------------------------


def test_unscoped_v3_search_suppresses_invalidated_topics_and_falls_back(monkeypatch):
    import v3core.topic_recall as tr_mod

    cfg = from_legacy_dict({
        "storage": {"embed": {"endpoint": "http://127.0.0.1:9999/v1/embeddings", "model": "bge-m3"}}
    })

    # Case 1: one invalidated topic, one valid topic -> only valid topic returned.
    monkeypatch.setattr(
        tr_mod,
        "TopicRecall",
        lambda *a, **k: SimpleNamespace(
            match=lambda q, top_k=10: [
                (0.95, {"id": "t_stale", "title": "Stale", "summary": "old", "body": "old body"}),
                (0.88, {"id": "t_fresh", "title": "Fresh", "summary": "new", "body": "new body"}),
            ]
        ),
    )
    monkeypatch.setattr(
        ds,
        "read_suppression",
        lambda pg, kind: ds.DerivedSuppression(kind, frozenset({"t_stale"}), False, ""),
    )

    res1 = json.loads(handle_v3_search({"query": "fact"}, effective_config=cfg, pool=object()))
    assert res1["success"] is True
    assert res1["source"] == "v2_topic"
    assert [r["source_id"] for r in res1["results"]] == ["topic_t_fresh"]

    # Case 2: all matched topics are suppressed -> falls back to V3Core.search_cards.
    monkeypatch.setattr(
        ds,
        "read_suppression",
        lambda pg, kind: ds.DerivedSuppression(kind, frozenset({"t_stale", "t_fresh"}), False, ""),
    )
    fallback_calls = []

    class _FallbackCore:
        def search_cards(self, query, category=None, limit=10):
            fallback_calls.append((query, category, limit))
            return [{"source_id": "mem_current", "title": "Current Memory", "kind": "active_memory"}]

    res2 = json.loads(
        handle_v3_search({"query": "fact", "limit": 3}, effective_config=cfg, pool=object(), core=_FallbackCore())
    )
    assert res2["success"] is True
    assert res2["source"] == "v1_fallback"
    assert fallback_calls == [("fact", None, 3)]
    assert [r["source_id"] for r in res2["results"]] == ["mem_current"]


# ---------------------------------------------------------------------------
# 5. V3Core.search_cards passes core=self and preserves claim metadata
# ---------------------------------------------------------------------------


def test_search_cards_passes_core_and_preserves_claim_metadata(monkeypatch):
    cfg = {
        "storage": {
            "embed": {
                "endpoint": "http://127.0.0.1:9/v1/embeddings",
                "model": "BAAI/bge-m3",
                "apiKey": "test-placeholder",
            }
        }
    }
    core = V3Core.__new__(V3Core)
    core.config = cfg
    core._pg = SimpleNamespace(is_connected=lambda: False)
    core._store = SimpleNamespace(get_index=lambda: {"files": {}}, sqlite=None)
    core._pg_was_connected = False

    captured = {}

    def _fake_recall_pool(query, **kwargs):
        captured.update(kwargs)
        hit = RecallHit(
            source_id="topic_t1",
            title="Topic One",
            content_preview="Preview body",
            category="topic",
            tags=["tag1"],
            cosine=0.91,
            rrf_score=0.42,
            kind="topic",
            created_at="",
        )
        hit.active_claims = [
            {
                "claim_id": "cl_active",
                "claim_text": "Uses PostgreSQL 16",
                "effective_at": "2026-04-01T00:00:00Z",
                "evidence_qa_ids": [11, 12],
            }
        ]
        hit.superseded_claims = [
            {
                "claim_id": "cl_old",
                "claim_text": "Used SQLite",
                "supersede_reason": "migrated",
                "superseded_at": "2026-04-01T00:00:00Z",
            }
        ]
        return [hit], False

    monkeypatch.setattr(v3core, "call_query_embedding", lambda *a, **k: [0.1] * 8, raising=True)
    monkeypatch.setattr(rp, "recall_pool", _fake_recall_pool, raising=True)

    results = core.search_cards("database choice")
    assert captured.get("core") is core
    assert len(results) == 1
    item = results[0]
    # Backward-compatible keys
    for key in ("source_id", "title", "category", "content_preview", "tags", "cosine", "rrf_score"):
        assert key in item
    # Preserved claim metadata + kind
    assert item["kind"] == "topic"
    assert item["active_claims"] == [
        {
            "claim_id": "cl_active",
            "claim_text": "Uses PostgreSQL 16",
            "effective_at": "2026-04-01T00:00:00Z",
            "evidence_qa_ids": [11, 12],
        }
    ]
    assert item["superseded_claims"] == [
        {
            "claim_id": "cl_old",
            "claim_text": "Used SQLite",
            "supersede_reason": "migrated",
            "superseded_at": "2026-04-01T00:00:00Z",
        }
    ]
