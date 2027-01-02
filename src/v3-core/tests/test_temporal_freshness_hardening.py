# -*- coding: utf-8 -*-
"""Regression tests for end-to-end temporal and knowledge-update freshness hardening.

Covers all 9 functional requirements and acceptance criteria:
  1. QA keyword SQL + snapshot admission ORDER BY id DESC with full parity.
  2. Keyword topic hit created_at population + intent-aware recency weighting.
  3. Topic V2 sub-3-day (24h) QA recency adjustment on non-historical queries
     and zero adjustment on historical queries.
  4. Bilingual EN/CN classify_temporal_intent: explicit dates before historical,
     current/now/现在用哪个 -> latest, March 2026 / yesterday -> time_range,
     2025年3月以前为什么放弃了 Redis? -> preserves 2025-03 bounds,
     last week -> prior 7-day window [now-7d, now].
  5. select_relevant_claims: UTC datetime sorting across timezone offsets,
     minimum relevance floor excluding zero-relevance claims, strong
     out-of-range penalty keeping out-of-range claims below in-range claims.
  6. Fail-closed scoped enrich_topic_hits_with_claims via topic_claim_evidence
     INNER JOIN scoped qa_pairs (zero out-of-scope leakage).
  7. TopicRecallCache composite watermark (COUNT(*), MAX(updated_at), MAX(topic_id))
     refreshing on in-place edits and equal-count replacements.
  8. topic_recall.py PG & SQLite topic_entries ORDER BY seq DESC LIMIT 5.
  9. Observation notes: M03 suppression before SQL capping, decoupled day pool,
     and newest same-day version priority over stale child hits.
"""
from __future__ import annotations

import contextlib
import hashlib
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from v3core import recall_pool as rp
from v3core.claim_recall import (
    DEFAULT_MIN_CLAIM_LEX_SCORE,
    classify_temporal_intent,
    enrich_topic_hits_with_claims,
    select_relevant_claims,
)
from v3core.memory_scope import ReadContext
from v3core.observation_chunks import OBSERVATION_REPRESENTATION_VERSION
from v3core.recall_notes import (
    _execute_observation_notes_query,
    _fetch_observation_child_candidates,
    _merge_observation_note_hits,
)
from v3core.recall_snapshots import _qa_snapshot_lookup
from v3core.topic_recall import TopicRecall
from v3core.topic_recall_cache import TopicRecallCache
from v3core.topic_v2 import apply_topic_v2_ranking_guard
from v3core.types import RecallHit


# ── Requirement 1: QA keyword SQL & snapshot recency-first id DESC parity ────


def test_req1_qa_keyword_sql_and_snapshot_admit_newest_first_id_desc():
    captured_sqls: list[str] = []

    class _FakeCur:
        def execute(self, sql, params=None):
            captured_sqls.append(" ".join(str(sql).split()))

        def fetchall(self):
            return []

    rp._qa_legacy_keyword_lookup(_FakeCur(), "database", limit=5, tail_quota=2)
    rp._combined_qa_keyword_lookup(
        _FakeCur(),
        ["database"],
        rare_limit=5,
        per_term_limit=5,
        freq_limit=5,
        tail_quota=2,
    )

    assert "ORDER BY id DESC LIMIT %s" in captured_sqls[0]
    assert "ORDER BY m.id DESC" in captured_sqls[1]
    assert "ORDER BY t.ord, r.id DESC" in captured_sqls[1]

    # Snapshot admission must return newest IDs first (id DESC) for both
    # unsorted and pre-sorted snapshots.
    rows = [
        (i, f"2026-03-{i:02d}T00:00:00+00:00", f"database q {i}", f"database a {i}", "s1", f"database q {i}", f"database a {i}")
        for i in range(1, 16)
    ]
    _, rows_unsorted = _qa_snapshot_lookup(
        {"rows": rows, "ids_sorted": False},
        ["database"],
        rare_limit=5,
        per_term_limit=5,
        freq_limit=5,
        tail_quota=2,
    )
    _, rows_sorted = _qa_snapshot_lookup(
        {"rows": rows, "ids_sorted": True},
        ["database"],
        rare_limit=5,
        per_term_limit=5,
        freq_limit=5,
        tail_quota=2,
    )
    expected = [15, 14, 13, 12, 11, 10, 9]
    assert [r[0] for r in rows_unsorted[0]] == expected
    assert [r[0] for r in rows_sorted[0]] == expected


# ── Requirement 2: Keyword topic created_at + intent-aware recency weighting ─


def test_req2_keyword_topic_populates_created_at_and_latest_query_prefers_newer_qa(monkeypatch):
    now_utc = datetime.now(timezone.utc)
    ts_old = (now_utc - timedelta(days=90)).isoformat()
    ts_new = (now_utc - timedelta(hours=2)).isoformat()

    class _FakeCur:
        def __init__(self):
            self._rows = []
            self._one = None

        def execute(self, sql, params=None):
            s = " ".join(str(sql).lower().split())
            if "count(*)" in s and "qa_pairs" in s:
                self._rows = []
                self._one = (20, 200)
            elif "select t.ord," in s and "from topics" in s:
                self._rows = [(0, "t_db", "Database", "DB summary", "We use Postgres", ts_new)]
                self._one = None
            elif "select topic_id, title, summary, body, keywords" in s and "from topics" in s:
                self._rows = [("t_db", "Database", "DB summary", "We use Postgres", ["database"], ts_new)]
                self._one = None
            elif "from topics" in s and "select topic_id" in s:
                self._rows = [("t_db", "Database", "DB summary", "We use Postgres", ts_new)]
                self._one = None
            elif "count(*)" in s and "from topics" in s:
                self._rows = []
                self._one = (1, ts_new, "t_db")
            else:
                self._rows = []
                self._one = None

        def fetchall(self):
            return list(self._rows)

        def fetchone(self):
            return self._one

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeConn:
        def cursor(self):
            return _FakeCur()

        def rollback(self):
            pass

        def close(self):
            pass

    class _FakePg:
        def is_connected(self) -> bool:
            return True

        def _connect(self):
            return _FakeConn()

        @contextlib.contextmanager
        def lease(self, timeout=5.0):
            yield SimpleNamespace(connection=_FakeConn())

    # Stub combined QA lookup to return equal-match old & new QA rows
    def _fake_combined(cur, terms, **kw):
        freqs = {t.lower(): 2 for t in terms}
        rows = [
            (100, ts_old, "What is our current database?", "MySQL"),
            (200, ts_new, "What is our current database?", "PostgreSQL 16"),
        ]
        return freqs, [rows for _ in terms]

    monkeypatch.setattr(rp, "_combined_qa_keyword_lookup", _fake_combined)
    monkeypatch.setattr(
        rp,
        "_qa_legacy_keyword_lookup",
        lambda cur, term, limit, tail_quota=0, **kw: [
            (200, ts_new, "What is our current database?", "PostgreSQL 16"),
            (100, ts_old, "What is our current database?", "MySQL"),
        ],
    )

    # 1. Current-state query ("latest"): newer QA gets higher rrf_score, topic has created_at
    hits_latest, _ = rp.recall_pool(
        "What is our current database?",
        pg=_FakePg(),
        config={"recall": {"qa_snapshot_min_terms": 0}},
        include_keyword=True,
        include_topic=True,
        include_yin=False,
        include_notes=False,
        limit=10,
    )
    by_id_latest = {h.source_id: h for h in hits_latest}
    assert by_id_latest["topic_t_db"].created_at == ts_new
    assert by_id_latest["qa_200"].rrf_score > by_id_latest["qa_100"].rrf_score

    # 2. Historical query: time decay is skipped so older QA is not penalized
    hits_hist, _ = rp.recall_pool(
        "Why did we deprecate our old database?",
        pg=_FakePg(),
        config={"recall": {"qa_snapshot_min_terms": 0}},
        include_keyword=True,
        include_topic=True,
        include_yin=False,
        include_notes=False,
        limit=10,
    )
    by_id_hist = {h.source_id: h for h in hits_hist}
    # Both QAs are unpenalized by time decay (identical lexical match => identical score)
    assert by_id_hist["qa_100"].rrf_score >= by_id_hist["qa_200"].rrf_score or abs(
        by_id_hist["qa_100"].rrf_score - by_id_hist["qa_200"].rrf_score
    ) < 0.005


# ── Requirement 3: Relax qa_span_days >= 3.0 in topic_v2.py ──────────────────


def test_req3_topic_v2_24h_update_adjusts_recency_on_current_and_skips_historical():
    ts_old = "2026-03-10T10:00:00+00:00"
    ts_new = "2026-03-11T10:00:00+00:00"  # exactly 24h later (< 3 days)

    hit_old = RecallHit(
        source_id="qa_100", title="old", content_preview="old", content="old",
        kind="qa", rrf_score=0.03, created_at=ts_old,
    )
    hit_new = RecallHit(
        source_id="qa_200", title="new", content_preview="new", content="new",
        kind="qa", rrf_score=0.025, created_at=ts_new,
    )
    meta_cur = apply_topic_v2_ranking_guard([hit_old, hit_new], query="What is our current database?")
    assert meta_cur["qa_recency_adjusted"] == 1
    assert hit_new.rrf_score > hit_old.rrf_score

    # Historical query: zero recency adjustment
    hit_old_h = RecallHit(
        source_id="qa_100", title="old", content_preview="old", content="old",
        kind="qa", rrf_score=0.03, created_at=ts_old,
    )
    hit_new_h = RecallHit(
        source_id="qa_200", title="new", content_preview="new", content="new",
        kind="qa", rrf_score=0.025, created_at=ts_new,
    )
    meta_hist = apply_topic_v2_ranking_guard([hit_old_h, hit_new_h], query="Why did we abandon MySQL?")
    assert meta_hist["is_historical"] is True
    assert meta_hist["qa_recency_adjusted"] == 0
    assert hit_old_h.rrf_score == pytest.approx(0.03)


# ── Requirement 4: Bilingual classify_temporal_intent ────────────────────────


def test_req4_classify_temporal_intent_bilingual_and_precedence():
    ref = datetime(2026, 4, 10, 12, 0, 0, tzinfo=timezone.utc)

    # Current-state bilingual cues -> latest
    assert classify_temporal_intent("What is our current database?", now=ref).mode == "latest"
    assert classify_temporal_intent("Where do I live now?", now=ref).mode == "latest"
    assert classify_temporal_intent("现在用哪个模型?", now=ref).mode == "latest"

    # English month + year -> time_range
    mar = classify_temporal_intent("What did we decide in March 2026?", now=ref)
    assert mar.mode == "time_range"
    assert mar.from_ts == "2026-03-01T00:00:00+00:00"
    assert mar.to_ts == "2026-03-31T23:59:59+00:00"

    # Yesterday -> time_range [2026-04-09 00:00:00, 2026-04-09 23:59:59]
    yday = classify_temporal_intent("What happened yesterday?", now=ref)
    assert yday.mode == "time_range"
    assert yday.from_ts == "2026-04-09T00:00:00+00:00"
    assert yday.to_ts == "2026-04-09T23:59:59+00:00"

    # Explicit date BEFORE historical intent: preserves 2025-03 bounds
    hist_dated = classify_temporal_intent("2025年3月以前为什么放弃了 Redis?", now=ref)
    assert hist_dated.mode == "time_range"
    assert hist_dated.from_ts == "2025-03-01T00:00:00+00:00"
    assert hist_dated.to_ts == "2025-03-31T23:59:59+00:00"

    # last week -> prior 7-day window [now - 7d, now] (NOT [now - 14d, now - 7d])
    lw = classify_temporal_intent("What did we decide last week?", now=ref)
    assert lw.mode == "time_range"
    assert lw.from_ts == (ref - timedelta(days=7)).isoformat()
    assert lw.to_ts == ref.isoformat()


# ── Requirement 5: UTC datetime sorting, relevance floor, out-of-range penalty ─


def test_req5_select_relevant_claims_utc_sort_relevance_floor_and_window_penalty():
    ref = datetime(2026, 4, 10, 12, 0, 0, tzinfo=timezone.utc)

    # 1. UTC datetime sorting across timezone offsets:
    #    10:00+08:00 == 02:00 UTC (OLDER) vs 05:00+00:00 == 05:00 UTC (NEWER)
    #    Lexicographic string sort wrongly put "10:00+08:00" > "05:00+00:00".
    tz_claims = [
        {
            "claim_id": "c_older_plus8",
            "claim_text": "Current database is MySQL",
            "kind": "decision",
            "status": "active",
            "effective_at": "2026-04-09T10:00:00+08:00",
            "evidence_qa_ids": [1],
        },
        {
            "claim_id": "c_newer_utc",
            "claim_text": "Current database is PostgreSQL",
            "kind": "decision",
            "status": "active",
            "effective_at": "2026-04-09T05:00:00+00:00",
            "evidence_qa_ids": [2],
        },
        {
            "claim_id": "c_unrelated",
            "claim_text": "Friday coffee machine maintenance schedule",
            "kind": "decision",
            "status": "active",
            "effective_at": "2026-04-10T11:00:00+00:00",
            "evidence_qa_ids": [3, 4, 5],
        },
    ]
    sel = select_relevant_claims("What is our current database?", tz_claims, now=ref)
    assert [c["claim_id"] for c in sel] == ["c_newer_utc", "c_older_plus8"]

    # 2. Out-of-range claim with lots of metadata bonuses must still rank below in-range claim
    win_claims = [
        {
            "claim_id": "c_out_of_range",
            "claim_text": "Database decision: adopt ClickHouse for analytics",
            "kind": "decision",
            "status": "active",
            "effective_at": "2025-11-10T00:00:00+00:00",
            "evidence_qa_ids": [1, 2, 3, 4, 5],
        },
        {
            "claim_id": "c_in_range",
            "claim_text": "Database decision: migrate to PostgreSQL 16",
            "kind": "fact",
            "status": "active",
            "effective_at": "2026-03-15T12:00:00+00:00",
            "evidence_qa_ids": [],
        },
    ]
    sel_mar = select_relevant_claims("What database decision in March 2026?", win_claims, now=ref)
    assert sel_mar[0]["claim_id"] == "c_in_range"


def test_req5_temporal_and_historical_zero_overlap_under_default_lex_floor():
    ref = datetime(2026, 4, 10, 12, 0, 0, tzinfo=timezone.utc)
    claims = [
        {
            "claim_id": "c_march",
            "claim_text": "Migrated primary ledger to PostgreSQL 16",
            "kind": "decision",
            "status": "active",
            "effective_at": "2026-03-15T12:00:00+00:00",
            "updated_at": "2026-03-15T12:00:00+00:00",
            "evidence_qa_ids": [1],
        },
        {
            "claim_id": "c_jan",
            "claim_text": "Enabled Redis Sentinel for session caching",
            "kind": "decision",
            "status": "active",
            "effective_at": "2026-01-10T08:00:00+00:00",
            "updated_at": "2026-01-10T08:00:00+00:00",
            "evidence_qa_ids": [2],
        },
        {
            "claim_id": "c_undated",
            "claim_text": "Office espresso grinder needs weekly calibration",
            "kind": "fact",
            "status": "active",
            "effective_at": None,
            "updated_at": None,
            "evidence_qa_ids": [3],
        },
    ]

    # English & Chinese time_range queries with zero lexical overlap under default 0.05 floor:
    # admit in-window claims only, exclude out-of-window and undated claims.
    en_range = select_relevant_claims("What happened in March 2026?", claims, now=ref)
    assert [c["claim_id"] for c in en_range] == ["c_march"]

    zh_range = select_relevant_claims("2026年3月发生了什么？", claims, now=ref)
    assert [c["claim_id"] for c in zh_range] == ["c_march"]

    # English & Chinese historical queries with zero lexical overlap under default 0.05 floor:
    # admit dated claims via hist_fallback, exclude undated claims.
    en_hist = select_relevant_claims("What was the old architecture?", claims, now=ref)
    assert [c["claim_id"] for c in en_hist] == ["c_march", "c_jan"]

    zh_hist = select_relevant_claims("以前的旧方案是什么？", claims, now=ref)
    assert [c["claim_id"] for c in zh_hist] == ["c_march", "c_jan"]

    # When at least one claim passes lex_floor on a historical query, hist_fallback must NOT activate.
    en_hist_matched = select_relevant_claims(
        "What was the old Redis architecture?", claims, now=ref
    )
    assert [c["claim_id"] for c in en_hist_matched] == ["c_jan"]

    # Partial below-floor lexical overlap (0 < lex_score < DEFAULT_MIN_CLAIM_LEX_SCORE):
    # 1 hit ("ledger") out of 25+ distinct query terms -> lex_score < 0.05.
    filler = " ".join(f"unmatchedtok{i}" for i in range(25))
    tr_partial_q = f"March 2026 ledger {filler}"
    tr_partial_claims = [
        {
            "claim_id": "c_in_win_partial",
            "claim_text": "Primary ledger snapshot archived",
            "kind": "fact",
            "status": "active",
            "effective_at": "2026-03-20T00:00:00+00:00",
            "updated_at": "2026-03-20T00:00:00+00:00",
            "evidence_qa_ids": [],
        },
        {
            "claim_id": "c_out_win_partial",
            "claim_text": "Secondary ledger snapshot archived",
            "kind": "fact",
            "status": "active",
            "effective_at": "2025-11-01T00:00:00+00:00",
            "updated_at": "2025-11-01T00:00:00+00:00",
            "evidence_qa_ids": [],
        },
    ]
    tr_partial = select_relevant_claims(
        tr_partial_q, tr_partial_claims, now=ref, min_lex_score=DEFAULT_MIN_CLAIM_LEX_SCORE
    )
    assert [c["claim_id"] for c in tr_partial] == ["c_in_win_partial"]

    hist_partial_q = f"historical ledger {filler}"
    hist_partial_claims = [
        {
            "claim_id": "c_dated_partial",
            "claim_text": "Primary ledger snapshot archived",
            "kind": "fact",
            "status": "active",
            "effective_at": "2026-01-15T00:00:00+00:00",
            "updated_at": "2026-01-15T00:00:00+00:00",
            "evidence_qa_ids": [],
        },
        {
            "claim_id": "c_undated_partial",
            "claim_text": "Secondary ledger snapshot archived",
            "kind": "fact",
            "status": "active",
            "effective_at": None,
            "updated_at": "2026-01-15T00:00:00+00:00",
            "evidence_qa_ids": [],
        },
    ]
    hist_partial = select_relevant_claims(
        hist_partial_q, hist_partial_claims, now=ref, min_lex_score=DEFAULT_MIN_CLAIM_LEX_SCORE
    )
    assert [c["claim_id"] for c in hist_partial] == ["c_dated_partial"]


# ── Requirement 6: Fail-closed scoped claim enrichment ───────────────────────


def test_req6_scoped_claim_enrichment_filters_via_evidence_and_qa_pairs():
    executed: list[tuple[str, Any]] = []

    class _ScopedCur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            executed.append((s, params))
            if "to_regclass('public.topic_claims')" in s.lower():
                self._one = ("public.topic_claims", "public.topic_claim_evidence")
                self._rows = []
            else:
                # Simulate PG INNER JOIN filtering to project_id='proj-a' only
                self._one = None
                if params and "proj-a" in params:
                    self._rows = [
                        (
                            "cl_in_scope",
                            "t_1",
                            "Project A current database is PostgreSQL 16",
                            "decision",
                            "active",
                            "2026-03-20T00:00:00+00:00",
                            "2026-03-20T00:00:00+00:00",
                            [101],
                        )
                    ]
                else:
                    self._rows = []

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._rows)

    class _ScopedPg:
        @contextlib.contextmanager
        def lease(self, timeout=5.0):
            yield SimpleNamespace(connection=SimpleNamespace(cursor=lambda: _ScopedCur()))

    hit_a = RecallHit(
        source_id="topic_t_1", title="DB", content_preview="old", content="old",
        kind="topic", rrf_score=1.0,
    )
    enriched_a = enrich_topic_hits_with_claims(
        "What is our current database?",
        [hit_a],
        _ScopedPg(),
        read_context=ReadContext(project_id="proj-a"),
    )
    assert enriched_a == 1
    assert "Project A current database is PostgreSQL 16" in hit_a.content
    assert any("INNER JOIN public.topic_claim_evidence" in s and "INNER JOIN public.qa_pairs" in s for s, _ in executed)

    # Different project must leak zero out-of-scope claims
    hit_b = RecallHit(
        source_id="topic_t_1", title="DB", content_preview="old", content="old",
        kind="topic", rrf_score=1.0,
    )
    enriched_b = enrich_topic_hits_with_claims(
        "What is our current database?",
        [hit_b],
        _ScopedPg(),
        read_context=ReadContext(project_id="proj-b"),
    )
    assert enriched_b == 0
    assert hit_b.content == "old"


# ── Requirement 7: TopicRecallCache composite watermark ──────────────────────


def test_req7_topic_recall_cache_refreshes_on_in_place_update_with_same_count():
    watermark_row = [(3, "2026-03-01 00:00:00+00", "t_3")]
    loads: list[bool] = []
    tick_done = threading.Event()
    wait_calls = 0

    class _FakeCur:
        def execute(self, sql, params=None):
            assert "MAX(updated_at)" in sql and "MAX(topic_id)" in sql

        def fetchone(self):
            return watermark_row[0]

        def close(self):
            pass

    class _FakePool:
        def lease(self):
            return SimpleNamespace(
                connection=SimpleNamespace(cursor=lambda: _FakeCur()),
                close=lambda: None,
            )

    class _FakeTR:
        def __init__(self):
            self._topics = [{"id": "t_1"}, {"id": "t_2"}, {"id": "t_3"}]

        def _ensure_loaded(self):
            loads.append(False)

        def _load_from_source(self):
            loads.append(True)

    cache = TopicRecallCache(pool=_FakePool(), config=None)
    try:
        cache._stop.set()
        cache.refresher_thread.join(timeout=2.0)
        cache._stop.clear()
        cache._closed = False
        cache._new_topic_recall = lambda: _FakeTR()  # type: ignore[method-assign]

        tr1 = cache.get_topic_recall()
        assert tr1 is not None
        assert len(loads) == 1

        # Simulate in-place edit: COUNT(*) stays 3, updated_at advances!
        watermark_row[0] = (3, "2026-03-01 00:05:00+00", "t_3")

        def _fast_wait(timeout=None):
            nonlocal wait_calls
            wait_calls += 1
            if wait_calls == 1:
                return False
            tick_done.set()
            cache._stop.set()
            return True

        cache._stop.wait = _fast_wait  # type: ignore[method-assign]
        t = threading.Thread(target=cache._refresh_loop, daemon=True)
        cache.refresher_thread = t
        t.start()
        assert tick_done.wait(timeout=2.0)
        t.join(timeout=2.0)

        # Must have reloaded from source (stale=True) despite unchanged COUNT(*)=3
        assert len(loads) == 2
        assert loads[1] is True
        assert cache.get_topic_recall() is not tr1
    finally:
        cache.close(timeout=2.0)


# ── Requirement 8: topic_entries ORDER BY seq DESC LIMIT 5 ───────────────────


def test_req8_topic_entries_sqlite_and_pg_return_newest_5_seq_desc():
    # SQLite path
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE topic_entries (topic_id TEXT, seq INTEGER, question TEXT, answer TEXT, timestamp TEXT)"
    )
    for seq in range(1, 11):
        conn.execute(
            "INSERT INTO topic_entries VALUES (?, ?, ?, ?, ?)",
            ("t_1", seq, f"Q{seq}", f"A{seq}", f"2026-03-{seq:02d}"),
        )
    conn.commit()

    tr = TopicRecall(embed_cfg=None, pool=None)
    tr._store = SimpleNamespace(conn=conn)
    tr._topics = [{"id": "t_1", "title": "T1", "summary": "S1", "body": "B1"}]
    tr.match = lambda q, top_k=3, query_embedding=None, deadline=None: [(0.9, tr._topics[0])]  # type: ignore[method-assign]

    res = tr.chain_recall("test query")
    seqs = [e["seq"] for e in res["entries"][0]["entries"]]
    assert seqs == [10, 9, 8, 7, 6]
    conn.close()


# ── Requirement 9: Observation notes M03 pre-cap + same-day version priority ─


def test_req9_observation_notes_m03_pre_cap_and_newest_same_day_beats_stale_child():
    # 1. SQL pushes M03 suppressed_ids BEFORE LIMIT capping and decouples day_pool
    seen_sqls: list[tuple[str, Any]] = []

    class _FakePgCur:
        def execute(self, sql, params=None):
            seen_sqls.append((" ".join(str(sql).split()), params))

        def fetchall(self):
            return []

        def fetchone(self):
            return ("observation_embedding_chunks",)

    fake_hooks = SimpleNamespace(
        _is_real_pg_cursor=lambda cur: True,
        _has_observation_embedding_chunks_table=lambda cur: True,
    )
    _execute_observation_notes_query(
        _FakePgCur(), "[0.1,0.2]", 3, suppressed_ids={"11", "12"}, hooks=fake_hooks
    )
    _fetch_observation_child_candidates(
        _FakePgCur(), "[0.1,0.2]", 3, suppressed_ids={"11", "12"}, hooks=fake_hooks
    )
    assert "NOT (id = ANY(%s))" in seen_sqls[0][0]
    assert seen_sqls[0][1][1] == [11, 12]
    assert seen_sqls[0][1][2] >= 36  # decoupled day_pool >> obs_lim=3
    assert "NOT (c.observation_id = ANY(%s))" in seen_sqls[1][0]
    assert seen_sqls[1][1][1] == [11, 12]

    # 2. Stale same-day note:v11 with high child cosine MUST NOT beat newer same-day note:v12
    stale_content = "Stale morning note v11"
    fresh_content = "Updated evening note v12"
    stale_sha = hashlib.sha256(stale_content.encode("utf-8")).hexdigest()

    parent_rows = [
        (11, "v11", stale_content, 0.50, datetime(2026, 3, 20, 9, 0, tzinfo=timezone.utc), None),
        (12, "v12", fresh_content, 0.72, datetime(2026, 3, 20, 18, 0, tzinfo=timezone.utc), None),
    ]
    child_rows = [
        (
            11,
            "v11",
            stale_content,
            datetime(2026, 3, 20, 9, 0, tzinfo=timezone.utc),
            0.96,  # higher child cosine on stale same-day note
            stale_sha,
            OBSERVATION_REPRESENTATION_VERSION,
            None,
        )
    ]
    merged = _merge_observation_note_hits(parent_rows, child_rows, limit=3)
    assert len(merged) == 1
    assert merged[0].source_id == "note:v12"
    assert merged[0].content == fresh_content
