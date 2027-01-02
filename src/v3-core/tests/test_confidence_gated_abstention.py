# -*- coding: utf-8 -*-
"""Comprehensive offline tests for unified confidence-gated abstention."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

_CORE_ROOT = str(Path(__file__).resolve().parents[1])
if _CORE_ROOT not in sys.path:
    sys.path.insert(0, _CORE_ROOT)

from v3core import V3Core
from v3core.claim_recall import (
    DEFAULT_MIN_CLAIM_LEX_SCORE,
    TemporalIntent,
    select_relevant_claims,
)
from v3core.config_model import (
    PrefetchConfig,
    from_legacy_dict,
    resolve_abstention_config,
    validate_config,
)
from v3core.evidence_selection import (
    ComplementCandidate,
    EvidenceCandidate,
    select_effective_evidence,
)
from v3core.injector import MemoryInjector
from v3core.memory_scope import MemoryScope, ReadContext
from v3core.prefetch import _DEFAULT_RECALL_PREAMBLE, prefetch_to_context_block
from v3core.recall_pool import (
    RecallRunState,
    _apply_suppression_rrf_and_freshness,
    _rerank,
    _rerank_select_and_enrich,
)
from v3core.recall_v2 import (
    DropReasonCode,
    QueryContext,
    RecallTrace,
    build_default_query_plan,
)
from v3core.recall_v2.engine import LegacySink
from v3core.types import RecallHit


def _make_trace(query: str = "test query", limit: int = 5):
    ctx = QueryContext(
        query_id="q-abs-1",
        query_text=query,
        deadline_monotonic=time.monotonic() + 10.0,
        budget_ms=10_000,
        limit=limit,
        max_chars=4000,
    )
    trace = RecallTrace(query_context=ctx, query_plan=build_default_query_plan(ctx))
    return trace, LegacySink(trace)


def test_prefetch_config_abstention_defaults_resolution_and_validation():
    cfg = from_legacy_dict({})
    assert isinstance(cfg.prefetch, PrefetchConfig)
    assert cfg.prefetch.abstention_enabled is True
    assert cfg.prefetch.min_rerank_score == pytest.approx(0.15)
    assert cfg.prefetch.min_rrf_score == pytest.approx(0.005)
    assert cfg.prefetch.min_vector_cosine == pytest.approx(0.30)
    assert cfg.prefetch.min_keyword_score == pytest.approx(0.60)
    assert cfg.prefetch.min_claim_lex_score == pytest.approx(0.05)
    assert cfg.prefetch.rerank_single_candidate is False

    resolved_dc = resolve_abstention_config(cfg)
    assert resolved_dc["abstention_enabled"] is True
    assert resolved_dc["min_rerank_score"] == pytest.approx(0.15)
    assert resolved_dc["min_keyword_score"] == pytest.approx(0.60)
    assert resolved_dc["rerank_single_candidate"] is False

    raw = {
        "prefetch": {
            "abstention_enabled": False,
            "min_rerank_score": 0.25,
            "min_rrf_score": 0.01,
            "min_vector_cosine": 0.40,
            "min_keyword_score": 0.65,
            "min_claim_lex_score": 0.10,
            "rerank_single_candidate": True,
        }
    }
    resolved_dict = resolve_abstention_config(raw)
    assert resolved_dict == {
        "abstention_enabled": False,
        "min_rerank_score": 0.25,
        "min_rrf_score": 0.01,
        "min_vector_cosine": 0.40,
        "min_keyword_score": 0.65,
        "min_claim_lex_score": 0.10,
        "rerank_single_candidate": True,
    }

    # Bool values for float thresholds must fall back to defaults.
    cfg_bool = from_legacy_dict({
        "prefetch": {
            "min_rerank_score": True,
            "min_rrf_score": False,
            "min_keyword_score": True,
        }
    })
    assert cfg_bool.prefetch.min_rerank_score == pytest.approx(0.15)
    assert cfg_bool.prefetch.min_rrf_score == pytest.approx(0.005)
    assert cfg_bool.prefetch.min_keyword_score == pytest.approx(0.60)

    # Negative values emit validation warnings and resolve safely to defaults.
    cfg_neg = from_legacy_dict({"prefetch": {"min_rerank_score": -0.5, "min_keyword_score": -0.2}})
    warnings = validate_config(cfg_neg)
    assert any("prefetch.min_rerank_score" in w for w in warnings)
    assert any("prefetch.min_keyword_score" in w for w in warnings)
    assert resolve_abstention_config(cfg_neg)["min_rerank_score"] == pytest.approx(0.15)
    assert resolve_abstention_config(cfg_neg)["min_keyword_score"] == pytest.approx(0.60)


def test_select_effective_evidence_drops_weak_rerank_candidate_when_enabled():
    weak = EvidenceCandidate(
        source_id="qa_weak",
        kind="qa",
        content="unrelated memory content",
        score=0.001,
        rerank_score=0.001,
        validity_status="active",
    )
    strong = EvidenceCandidate(
        source_id="qa_strong",
        kind="qa",
        content="relevant memory content",
        score=0.80,
        rerank_score=0.82,
        validity_status="active",
    )

    # Weak-only -> returns zero selected items and records below_threshold drop reason.
    out_weak = select_effective_evidence([weak], limit=5, abstention_enabled=True, min_rerank_score=0.15)
    assert out_weak.selected == []
    assert out_weak.below_threshold_count == 1
    assert [(c.source_id, r) for c, r in out_weak.dropped] == [("qa_weak", "below_threshold")]

    # Mixed -> keeps strong, drops weak.
    out_mixed = select_effective_evidence([strong, weak], limit=5, abstention_enabled=True, min_rerank_score=0.15)
    assert [c.source_id for c in out_mixed.selected] == ["qa_strong"]
    assert out_mixed.below_threshold_count == 1
    assert ("qa_weak", "below_threshold") in [(c.source_id, r) for c, r in out_mixed.dropped]

    # Disabled -> keeps weak candidate.
    out_disabled = select_effective_evidence([weak], limit=5, abstention_enabled=False, min_rerank_score=0.15)
    assert [c.source_id for c in out_disabled.selected] == ["qa_weak"]
    assert out_disabled.below_threshold_count == 0


def test_select_relevant_claims_rejects_zero_overlap_bonus_only_claims():
    claims = [
        {
            "claim_id": "c_1",
            "topic_id": "t_1",
            "claim_text": "PostgreSQL connection pool drains queued leases before reset",
            "kind": "decision",
            "status": "active",
            "effective_at": "2026-12-01T00:00:00+00:00",
            "updated_at": "2026-12-01T00:00:00+00:00",
            "evidence_qa_ids": [1, 2, 3, 4],
        },
        {
            "claim_id": "c_2",
            "topic_id": "t_1",
            "claim_text": "Redis cluster uses AOF persistence every second",
            "kind": "rule",
            "status": "active",
            "effective_at": "2026-12-02T00:00:00+00:00",
            "updated_at": "2026-12-02T00:00:00+00:00",
            "evidence_qa_ids": [5, 6],
        },
    ]

    # Completely unrelated query with zero lexical overlap returns empty list.
    unrelated = select_relevant_claims("What is the weather in Reykjavik tomorrow?", claims)
    assert unrelated == []

    # Empty query returns empty list when min_lex_score > 0.
    assert select_relevant_claims("", claims, min_lex_score=DEFAULT_MIN_CLAIM_LEX_SCORE) == []

    # Relevant query selects matching claim and rejects non-overlapping claim.
    matched = select_relevant_claims("How does PostgreSQL connection pool handle leases?", claims)
    assert [c["claim_id"] for c in matched] == ["c_1"]

    # Latest intent with zero lexical overlap still returns empty list under default floor.
    assert select_relevant_claims("What is our current espresso roast?", claims) == []

    # Partial below-floor overlap (0 < lex_score < 0.05) on normal/latest queries is rejected.
    filler = " ".join(f"unmatchedtok{i}" for i in range(25))
    assert (
        select_relevant_claims(
            f"leases {filler}", claims, min_lex_score=DEFAULT_MIN_CLAIM_LEX_SCORE
        )
        == []
    )
    assert (
        select_relevant_claims(
            f"current leases {filler}", claims, min_lex_score=DEFAULT_MIN_CLAIM_LEX_SCORE
        )
        == []
    )

    # Empty and whitespace-only queries stay rejected even if temporal_intent is passed.
    assert (
        select_relevant_claims(
            "   ",
            claims,
            temporal_intent=TemporalIntent(
                mode="time_range",
                from_ts="2026-12-01T00:00:00+00:00",
                to_ts="2026-12-31T23:59:59+00:00",
            ),
            min_lex_score=DEFAULT_MIN_CLAIM_LEX_SCORE,
        )
        == []
    )
    assert (
        select_relevant_claims(
            "",
            claims,
            temporal_intent=TemporalIntent(mode="historical"),
            min_lex_score=DEFAULT_MIN_CLAIM_LEX_SCORE,
        )
        == []
    )


def _make_state(
    *,
    query: str,
    ranked: list[RecallHit],
    rerank_top_n: int = 0,
    rerank_cfg=None,
    limit: int = 5,
    pg=None,
    config=None,
    read_context=None,
    injection_passages=None,
    deadline=None,
    trace=None,
    meta=None,
):
    return SimpleNamespace(
        query=query,
        pg=pg,
        config=config,
        read_context=read_context,
        deadline=deadline,
        rerank_top_n=rerank_top_n,
        rerank_cfg=rerank_cfg,
        limit=limit,
        injection_passages=injection_passages,
        trace=trace,
        meta=meta if meta is not None else {},
        timings={},
        hits={h.source_id: h for h in ranked},
        scored=list(ranked),
        demoted_sids=set(),
        tv2_guard_info=None,
        t_fus0=time.perf_counter(),
        top_explicit_passage_id="",
        pg_fail=False,
    )


def test_rerank_captures_pre_rerank_cosine_and_enforces_post_rerank_floor(monkeypatch):
    hits = [
        RecallHit(source_id="qa_1", title="T1", content_preview="SECRET_PII_1", content="SECRET_PII_1", cosine=0.72, rrf_score=0.03, kind="qa"),
        RecallHit(source_id="qa_2", title="T2", content_preview="SECRET_PII_2", content="SECRET_PII_2", cosine=0.68, rrf_score=0.02, kind="qa"),
    ]
    monkeypatch.setattr("v3core.rerank.rerank", lambda q, docs, cfg, **kw: [0.001 for _ in docs])

    reranked = _rerank("unrelated query", list(hits), top_n=10, rerank_cfg={"endpoint": "http://mock"})
    assert all(h.pre_rerank_cosine in (0.72, 0.68) for h in reranked)
    assert all(h.rerank_score == pytest.approx(0.001) for h in reranked)

    # Now run _rerank_select_and_enrich with trace (len(ranked) > rerank_top_n triggers _rerank)
    # and verify full abstention + PII-free trace.
    trace, sink = _make_trace("unrelated query", limit=5)
    meta = {}
    state = _make_state(
        query="unrelated query",
        ranked=[
            RecallHit(source_id="qa_1", title="T1", content_preview="SECRET_PII_1", content="SECRET_PII_1", cosine=0.72, rrf_score=0.03, kind="qa"),
            RecallHit(source_id="qa_2", title="T2", content_preview="SECRET_PII_2", content="SECRET_PII_2", cosine=0.68, rrf_score=0.02, kind="qa"),
            RecallHit(source_id="qa_3", title="T3", content_preview="SECRET_PII_3", content="SECRET_PII_3", cosine=0.10, rrf_score=0.001, kind="qa"),
        ],
        rerank_top_n=2,
        rerank_cfg={"endpoint": "http://mock"},
        limit=5,
        config={"prefetch": {"abstention_enabled": True, "min_rerank_score": 0.15}},
        trace=sink,
        meta=meta,
    )
    final, _ = _rerank_select_and_enrich(state)
    assert final == []
    assert meta["abstention"] == {
        "enabled": True,
        "dropped_count": 3,
        "surviving_count": 0,
        "abstained": True,
        "rerank_ran": True,
    }
    drop_pairs = [(de.candidate_id, de.code, de.stage) for de in trace.drop_events]
    assert ("qa_1", DropReasonCode.BELOW_THRESHOLD, "selection") in drop_pairs
    assert ("qa_2", DropReasonCode.BELOW_THRESHOLD, "selection") in drop_pairs
    assert ("qa_3", DropReasonCode.BELOW_THRESHOLD, "selection") in drop_pairs
    assert trace.abstention_metadata["abstained"] is True
    assert trace.abstention_metadata["dropped_count"] == 3
    encoded = json.dumps(trace.to_dict(), ensure_ascii=False)
    assert "SECRET_PII_1" not in encoded
    assert "SECRET_PII_2" not in encoded
    assert "SECRET_PII_3" not in encoded


def test_rerank_skipped_uses_pre_rerank_rrf_and_vector_cosine_dual_floor():
    trace, sink = _make_trace("test query", limit=5)
    meta = {}
    hits = [
        # Fails both rrf (0.001 < 0.005) and vector cosine (0.10 < 0.30) -> DROP
        RecallHit(source_id="weak_both", title="W", content_preview="weak", content="weak", cosine=0.10, rrf_score=0.001, kind="card"),
        # Passes vector cosine (0.55 >= 0.30) despite low decayed rrf -> KEEP
        RecallHit(source_id="strong_vec", title="V", content_preview="vec", content="vec", cosine=0.55, rrf_score=0.001, kind="card"),
        # Passes rrf (0.008 >= 0.005) despite zero vector cosine (keyword-only) -> KEEP
        RecallHit(source_id="strong_kw", title="K", content_preview="kw", content="kw", cosine=0.0, rrf_score=0.008, kind="active_memory"),
    ]
    state = _make_state(
        query="test query",
        ranked=hits,
        rerank_top_n=0,
        rerank_cfg=None,
        limit=5,
        config={"prefetch": {"abstention_enabled": True, "min_rrf_score": 0.005, "min_vector_cosine": 0.30}},
        trace=sink,
        meta=meta,
    )
    final, _ = _rerank_select_and_enrich(state)
    assert [h.source_id for h in final] == ["strong_vec", "strong_kw"]
    assert meta["abstention"]["rerank_ran"] is False
    assert meta["abstention"]["dropped_count"] == 1
    assert meta["abstention"]["abstained"] is False
    assert any(
        de.candidate_id == "weak_both"
        and de.code == DropReasonCode.BELOW_THRESHOLD
        and de.stage == "selection"
        for de in trace.drop_events
    )


def test_m2_bounded_complement_gated_on_survivors_and_capped_at_limit(monkeypatch):
    fetched_calls = []

    def _fake_fetch_complements(anchors, **kwargs):
        fetched_calls.append([a.source_id for a in anchors])
        return (
            [
                ComplementCandidate(
                    source_id="comp_rel",
                    kind="qa",
                    title="Alpha complement",
                    content="Alpha deployment freeze rules for weekend",
                    edge_kind="authorized_adjacent",
                    anchor_source_id=anchors[0].source_id,
                    memory_scope=MemoryScope(scope="project", project_id="p1"),
                    validity_status="active",
                ),
                ComplementCandidate(
                    source_id="comp_noise",
                    kind="qa",
                    title="Unrelated",
                    content="Banana smoothie recipe",
                    edge_kind="authorized_adjacent",
                    anchor_source_id=anchors[0].source_id,
                    memory_scope=MemoryScope(scope="project", project_id="p1"),
                    validity_status="active",
                ),
            ],
            [],
        )

    monkeypatch.setattr("v3core.recall_pool.fetch_bounded_complements", _fake_fetch_complements)

    # Case 1: All primary candidates abstain -> complements NOT fetched, returns [].
    final_empty, _ = _rerank_select_and_enrich(
        _make_state(
            query="Alpha deployment freeze",
            ranked=[
                RecallHit(source_id="weak_1", title="W", content_preview="x", content="x", cosine=0.05, rrf_score=0.001, kind="qa"),
            ],
            limit=2,
            pg=object(),
            config={"prefetch": {"abstention_enabled": True, "m2_bounded_complement": True}},
            read_context=ReadContext(project_id="p1"),
        )
    )
    assert final_empty == []
    assert fetched_calls == []

    # Case 2: 1 surviving hit with limit=2 -> relevant complement added, noisy complement dropped, capped at limit=2.
    trace, sink = _make_trace("Alpha deployment freeze", limit=2)
    final_capped, _ = _rerank_select_and_enrich(
        _make_state(
            query="Alpha deployment freeze",
            ranked=[
                RecallHit(source_id="hit_1", title="Alpha", content_preview="Alpha freeze", content="Alpha freeze", cosine=0.70, rrf_score=0.03, kind="qa"),
            ],
            limit=2,
            pg=object(),
            config={"prefetch": {"abstention_enabled": True, "m2_bounded_complement": True}},
            read_context=ReadContext(project_id="p1"),
            trace=sink,
        )
    )
    assert len(final_capped) <= 2
    assert [h.source_id for h in final_capped] == ["hit_1", "comp_rel"]
    assert any(
        de.candidate_id == "comp_noise"
        and de.code == DropReasonCode.BELOW_THRESHOLD
        and de.stage == "selection"
        for de in trace.drop_events
    )

    # Case 3: Primary hits already fill limit=2 -> total returned strictly <= limit=2.
    final_full, _ = _rerank_select_and_enrich(
        _make_state(
            query="Alpha deployment freeze",
            ranked=[
                RecallHit(source_id="hit_1", title="Alpha1", content_preview="Alpha 1", content="Alpha 1", cosine=0.75, rrf_score=0.03, kind="qa"),
                RecallHit(source_id="hit_2", title="Alpha2", content_preview="Alpha 2", content="Alpha 2", cosine=0.70, rrf_score=0.02, kind="qa"),
            ],
            limit=2,
            pg=object(),
            config={"prefetch": {"abstention_enabled": True, "m2_bounded_complement": True}},
            read_context=ReadContext(project_id="p1"),
        )
    )
    assert len(final_full) == 2
    assert [h.source_id for h in final_full] == ["hit_1", "hit_2"]


def test_downstream_layers_omit_recall_block_on_abstention_while_preserving_identity_and_situation(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("v3core.observer.recall_for_new_session", lambda **kw: None)
    monkeypatch.setattr("v3core.call_query_embedding", lambda *a, **kw: [0.1, 0.2])
    monkeypatch.setattr("v3core.recall_pool.recall_pool", lambda *a, **kw: ([], False))
    monkeypatch.setattr("v3core.prefetch.prefetch", lambda *a, **kw: [])

    # 1. prefetch_to_context_block emits empty string (no preamble) when results=[].
    block_pf = prefetch_to_context_block("unrelated query", limit=5, config={}, pg=None, is_new_session=False)
    assert block_pf == ""
    assert _DEFAULT_RECALL_PREAMBLE not in block_pf

    # 2. V3Core + MemoryInjector.build_context emit no recall preamble/units while preserving identity & situation.
    cfg = {
        "basePath": str(tmp_path),
        "storage": {"embed": {"endpoint": "http://127.0.0.1:0", "model": "bge-m3"}},
        "inject": {"max_chars": 4000},
        "prefetch": {"abstention_enabled": True, "include_session_checkpoint": False},
    }
    core = V3Core(effective_config=from_legacy_dict(cfg))
    core._compress_yin_to_identity = lambda: "[身份锚点] CoreIdentity"
    core._read_situation_overview = lambda: "[态势概览] ActiveSituation"

    assert core.prefetch_to_context_block("unrelated query") == ""

    injector = MemoryInjector(core)
    ctx_block = injector.build_context("unrelated query", session_id="s-abs-1")
    assert "[身份锚点] CoreIdentity" in ctx_block
    assert "[态势概览] ActiveSituation" in ctx_block
    assert "以下为与当前话题相关的过往对话" not in ctx_block
    assert _DEFAULT_RECALL_PREAMBLE not in ctx_block


@pytest.mark.parametrize("m2_source_dedupe", [False, True])
def test_rerank_drops_unreranked_tail_and_abstains_when_all_reranked_fail(
    monkeypatch, m2_source_dedupe
):
    monkeypatch.setattr("v3core.rerank.rerank", lambda q, docs, cfg, **kw: [0.02, 0.04])

    trace, sink = _make_trace("unanswerable query", limit=5)
    meta = {}
    ranked = [
        RecallHit(
            source_id="mem_top1",
            title="Top 1",
            content_preview="top 1",
            content="top 1",
            cosine=0.75,
            rrf_score=0.040,
            kind="qa",
        ),
        RecallHit(
            source_id="mem_top2",
            title="Top 2",
            content_preview="top 2",
            content="top 2",
            cosine=0.72,
            rrf_score=0.035,
            kind="qa",
        ),
        RecallHit(
            source_id="mem_tail3",
            title="Tail 3",
            content_preview="tail 3",
            content="tail 3",
            cosine=0.68,
            rrf_score=0.030,
            kind="qa",
        ),
        RecallHit(
            source_id="mem_tail4",
            title="Tail 4",
            content_preview="tail 4",
            content="tail 4",
            cosine=0.65,
            rrf_score=0.025,
            kind="qa",
        ),
    ]
    state = _make_state(
        query="unanswerable query",
        ranked=ranked,
        rerank_top_n=2,
        rerank_cfg={"endpoint": "http://mock"},
        limit=5,
        config={
            "prefetch": {
                "abstention_enabled": True,
                "min_rerank_score": 0.15,
                "min_rrf_score": 0.005,
                "min_vector_cosine": 0.30,
                "m2_source_dedupe": m2_source_dedupe,
            }
        },
        trace=sink,
        meta=meta,
    )
    final, _ = _rerank_select_and_enrich(state)
    assert final == []
    assert meta["abstention"] == {
        "enabled": True,
        "dropped_count": 4,
        "surviving_count": 0,
        "abstained": True,
        "rerank_ran": True,
    }
    drop_pairs = {(de.candidate_id, de.code, de.stage) for de in trace.drop_events}
    for sid in ("mem_top1", "mem_top2", "mem_tail3", "mem_tail4"):
        assert (sid, DropReasonCode.BELOW_THRESHOLD, "selection") in drop_pairs


@pytest.mark.parametrize("m2_source_dedupe", [False, True])
def test_rerank_keeps_qualifying_hits_without_backfilling_unreranked_tail(
    monkeypatch, m2_source_dedupe
):
    monkeypatch.setattr("v3core.rerank.rerank", lambda q, docs, cfg, **kw: [0.82, 0.03])

    trace, sink = _make_trace("partially answerable query", limit=5)
    meta = {}
    ranked = [
        RecallHit(
            source_id="mem_pass1",
            title="Pass 1",
            content_preview="pass 1",
            content="pass 1",
            cosine=0.75,
            rrf_score=0.040,
            kind="qa",
        ),
        RecallHit(
            source_id="mem_fail2",
            title="Fail 2",
            content_preview="fail 2",
            content="fail 2",
            cosine=0.72,
            rrf_score=0.035,
            kind="qa",
        ),
        RecallHit(
            source_id="mem_tail3",
            title="Tail 3",
            content_preview="tail 3",
            content="tail 3",
            cosine=0.68,
            rrf_score=0.030,
            kind="qa",
        ),
        RecallHit(
            source_id="mem_tail4",
            title="Tail 4",
            content_preview="tail 4",
            content="tail 4",
            cosine=0.65,
            rrf_score=0.025,
            kind="qa",
        ),
    ]
    state = _make_state(
        query="partially answerable query",
        ranked=ranked,
        rerank_top_n=2,
        rerank_cfg={"endpoint": "http://mock"},
        limit=5,
        config={
            "prefetch": {
                "abstention_enabled": True,
                "min_rerank_score": 0.15,
                "min_rrf_score": 0.005,
                "min_vector_cosine": 0.30,
                "m2_source_dedupe": m2_source_dedupe,
            }
        },
        trace=sink,
        meta=meta,
    )
    final, _ = _rerank_select_and_enrich(state)
    assert [h.source_id for h in final] == ["mem_pass1"]
    assert meta["abstention"] == {
        "enabled": True,
        "dropped_count": 3,
        "surviving_count": 1,
        "abstained": False,
        "rerank_ran": True,
    }
    drop_pairs = {(de.candidate_id, de.code, de.stage) for de in trace.drop_events}
    for sid in ("mem_fail2", "mem_tail3", "mem_tail4"):
        assert (sid, DropReasonCode.BELOW_THRESHOLD, "selection") in drop_pairs


def test_select_effective_evidence_drops_unreranked_tail_only_when_rerank_ran():
    weak_reranked = EvidenceCandidate(
        source_id="qa_weak",
        kind="qa",
        content="weak reranked",
        score=0.04,
        rerank_score=0.04,
        validity_status="active",
    )
    strong_reranked = EvidenceCandidate(
        source_id="qa_strong",
        kind="qa",
        content="strong reranked",
        score=0.80,
        rerank_score=0.80,
        validity_status="active",
    )
    tail_unreranked = EvidenceCandidate(
        source_id="qa_tail",
        kind="qa",
        content="unreranked tail",
        score=0.03,
        rerank_score=None,
        validity_status="active",
    )

    # Auto-detected rerank_ran=True (weak reranked + unreranked tail) -> both dropped.
    out_all_drop = select_effective_evidence(
        [weak_reranked, tail_unreranked],
        limit=5,
        abstention_enabled=True,
        min_rerank_score=0.15,
    )
    assert out_all_drop.selected == []
    assert out_all_drop.below_threshold_count == 2
    assert [(c.source_id, r) for c, r in out_all_drop.dropped] == [
        ("qa_weak", "below_threshold"),
        ("qa_tail", "below_threshold"),
    ]

    # Auto-detected rerank_ran=True (strong reranked + unreranked tail) -> keeps strong, drops tail.
    out_partial = select_effective_evidence(
        [strong_reranked, tail_unreranked],
        limit=5,
        abstention_enabled=True,
        min_rerank_score=0.15,
    )
    assert [c.source_id for c in out_partial.selected] == ["qa_strong"]
    assert out_partial.below_threshold_count == 1
    assert ("qa_tail", "below_threshold") in [(c.source_id, r) for c, r in out_partial.dropped]

    # Explicit rerank_ran=True with only unreranked candidates -> drops all fail-closed.
    out_explicit_true = select_effective_evidence(
        [tail_unreranked],
        limit=5,
        abstention_enabled=True,
        min_rerank_score=0.15,
        rerank_ran=True,
    )
    assert out_explicit_true.selected == []
    assert out_explicit_true.below_threshold_count == 1

    # Reranking did not run (auto-detected False or explicit False) -> preserves unreranked candidate.
    out_no_rerank = select_effective_evidence(
        [tail_unreranked],
        limit=5,
        abstention_enabled=True,
        min_rerank_score=0.15,
    )
    assert [c.source_id for c in out_no_rerank.selected] == ["qa_tail"]
    assert out_no_rerank.below_threshold_count == 0

    out_explicit_false = select_effective_evidence(
        [tail_unreranked],
        limit=5,
        abstention_enabled=True,
        min_rerank_score=0.15,
        rerank_ran=False,
    )
    assert [c.source_id for c in out_explicit_false.selected] == ["qa_tail"]
    assert out_explicit_false.below_threshold_count == 0

    # Abstention disabled -> preserves unreranked tail even when rerank_ran=True.
    out_disabled = select_effective_evidence(
        [weak_reranked, tail_unreranked],
        limit=5,
        abstention_enabled=False,
        min_rerank_score=0.15,
        rerank_ran=True,
    )
    assert [c.source_id for c in out_disabled.selected] == ["qa_weak", "qa_tail"]
    assert out_disabled.below_threshold_count == 0


def _make_fusion_state(
    *,
    query: str,
    hits: list[RecallHit],
    kw_ids: set[str] | None = None,
    vec_ids: set[str] | None = None,
    topic_ids: set[str] | None = None,
    config: dict | None = None,
    rerank_top_n: int = 0,
    rerank_cfg: dict | None = None,
    limit: int = 5,
    half_life: int = 30,
    trace=None,
    meta: dict | None = None,
):
    return SimpleNamespace(
        query=query,
        pg=None,
        config=config if config is not None else {"prefetch": {"abstention_enabled": True}},
        read_context=None,
        deadline=None,
        rerank_top_n=rerank_top_n,
        rerank_cfg=rerank_cfg,
        limit=limit,
        injection_passages=None,
        trace=trace,
        meta=meta if meta is not None else {},
        timings={},
        half_life=half_life,
        K=60,
        hits={h.source_id: h for h in hits},
        kw_ids=set(kw_ids or ()),
        vec_ids=set(vec_ids or ()),
        msg_ids=set(),
        eff_ids=set(),
        topic_ids=set(topic_ids or ()),
        yin_ids=set(),
        notes_ids=set(),
        total_qa=0,
        rare_bonus={},
        qa_boost_sig={},
        delivery_boost_sig={},
        scored=[],
        demoted_sids=set(),
        tv2_guard_info=None,
        t_fus0=time.perf_counter(),
        top_explicit_passage_id="",
        pg_fail=False,
        get_topic_suppression=lambda: None,
    )


def test_recall_hit_pre_decay_fields_non_comparing_and_to_dict_unchanged():
    base = RecallHit(source_id="s1", title="T", content_preview="P", cosine=0.5, rrf_score=0.01)
    annotated = RecallHit(
        source_id="s1",
        title="T",
        content_preview="P",
        cosine=0.5,
        rrf_score=0.01,
        pre_rerank_cosine=0.5,
        pre_fusion_lex_score=0.80,
        pre_decay_rrf_score=0.016393,
        admitted_lanes=frozenset({"keyword", "vector"}),
    )
    assert base == annotated
    # #250 serializes pre_rerank_cosine when non-None; pre-decay fields stay excluded.
    expected_dict = dict(base.to_dict())
    expected_dict["pre_rerank_cosine"] = 0.5
    assert annotated.to_dict() == expected_dict
    assert "pre_fusion_lex_score" not in annotated.to_dict()
    assert "pre_decay_rrf_score" not in annotated.to_dict()
    assert "admitted_lanes" not in annotated.to_dict()


def test_non_rerank_blocks_recent_low_cosine_and_weak_keyword_distractors():
    now = datetime.now(timezone.utc)
    recent_ts = (now - timedelta(hours=2)).isoformat()
    distractors = [
        (RecallHit(source_id="d_vec_15", title="D1", content_preview="x", content="x", cosine=0.15, rrf_score=0.0, kind="card", created_at=recent_ts), set(), {"d_vec_15"}, set()),
        (RecallHit(source_id="d_vec_22", title="D2", content_preview="x", content="x", cosine=0.22, rrf_score=0.0, kind="card", created_at=recent_ts), set(), {"d_vec_22"}, set()),
        (RecallHit(source_id="d_vec_28", title="D3", content_preview="x", content="x", cosine=0.28, rrf_score=0.0, kind="card", created_at=recent_ts), set(), {"d_vec_28"}, set()),
        (RecallHit(source_id="d_top_18", title="D4", content_preview="x", content="x", cosine=0.18, rrf_score=0.0, kind="topic", created_at=recent_ts), set(), set(), {"d_top_18"}),
        (RecallHit(source_id="d_top_27", title="D5", content_preview="x", content="x", cosine=0.27, rrf_score=0.0, kind="topic", created_at=recent_ts), set(), set(), {"d_top_27"}),
        (RecallHit(source_id="d_kw_noise", title="D6", content_preview="x", content="x", cosine=0.0, rrf_score=0.50, kind="topic", created_at=recent_ts), {"d_kw_noise"}, set(), set()),
    ]
    for hit, kw_ids, vec_ids, topic_ids in distractors:
        meta = {}
        state = _make_fusion_state(
            query="unrelated query",
            hits=[hit],
            kw_ids=kw_ids,
            vec_ids=vec_ids,
            topic_ids=topic_ids,
            meta=meta,
        )
        assert _apply_suppression_rrf_and_freshness(state) is True
        final, _ = _rerank_select_and_enrich(state)
        assert final == [], f"Distractor {hit.source_id} should have abstained"
        assert meta["abstention"]["abstained"] is True
        assert meta["abstention"]["dropped_count"] == 1


def test_non_rerank_preserves_aged_keyword_and_90d_time_range_topics_and_post_decay_order():
    now = datetime.now(timezone.utc)
    # 1. Aged 16d, 30d, 60d, 120d valid keyword hits all survive abstention
    #    while post-decay rrf_score ordering (newest first) is preserved.
    aged_hits = [
        RecallHit(
            source_id=f"kw_{d}d",
            title=f"Aged {d}d",
            content_preview="deployment freeze",
            content="deployment freeze",
            cosine=0.0,
            rrf_score=0.65,
            kind="topic",
            created_at=(now - timedelta(days=d)).isoformat(),
        )
        for d in (120, 60, 30, 16)
    ]
    meta = {}
    state = _make_fusion_state(
        query="deployment freeze",
        hits=aged_hits,
        kw_ids={h.source_id for h in aged_hits},
        meta=meta,
    )
    assert _apply_suppression_rrf_and_freshness(state) is True
    # Verify pre-decay confidence captured while post-decay rrf_score decayed below 0.005.
    for h in state.scored:
        assert h.pre_fusion_lex_score == pytest.approx(0.65)
        assert h.pre_decay_rrf_score >= 0.005
        assert h.rrf_score < 0.005
        assert h.admitted_lanes == frozenset({"keyword"})

    final, _ = _rerank_select_and_enrich(state)
    assert [h.source_id for h in final] == ["kw_16d", "kw_30d", "kw_60d", "kw_120d"]
    assert meta["abstention"]["abstained"] is False
    assert meta["abstention"]["dropped_count"] == 0

    # 2. 90-day time_range topic (both vector-admitted and keyword-admitted) survives.
    ts90 = (now - timedelta(days=90)).isoformat()
    tr_vec = RecallHit(
        source_id="topic_tr_vec",
        title="Last quarter rollout",
        content_preview="rollout notes",
        content="rollout notes",
        cosine=0.45,
        rrf_score=0.0,
        kind="topic",
        created_at=ts90,
    )
    tr_kw = RecallHit(
        source_id="topic_tr_kw",
        title="Last quarter incident",
        content_preview="incident notes",
        content="incident notes",
        cosine=0.0,
        rrf_score=0.65,
        kind="topic",
        created_at=ts90,
    )
    state_tr = _make_fusion_state(
        query="what happened last quarter",
        hits=[tr_vec, tr_kw],
        kw_ids={"topic_tr_kw"},
        topic_ids={"topic_tr_vec"},
        meta={},
    )
    assert _apply_suppression_rrf_and_freshness(state_tr) is True
    assert tr_vec.rrf_score == pytest.approx(0.001639, abs=1e-5)
    assert tr_vec.pre_decay_rrf_score == pytest.approx(2.0 / 61, abs=1e-5)
    final_tr, _ = _rerank_select_and_enrich(state_tr)
    assert [h.source_id for h in final_tr] == ["topic_tr_vec", "topic_tr_kw"]


def test_single_candidate_rerank_optional_gate(monkeypatch):
    rerank_calls = []

    def _fake_rerank(query, docs, cfg, **kw):
        rerank_calls.append(len(docs))
        return [0.05 if "weak" in d else 0.85 for d in docs]

    monkeypatch.setattr("v3core.rerank.rerank", _fake_rerank)

    # 1. Enabled: single weak distractor gets reranked and abstained.
    meta_on_weak = {}
    hit_weak = RecallHit(
        source_id="s_weak",
        title="Weak",
        content_preview="weak unrelated",
        content="weak unrelated",
        cosine=0.45,
        rrf_score=0.016,
        pre_decay_rrf_score=0.016,
        admitted_lanes=frozenset({"vector"}),
        kind="card",
    )
    final_on_weak, _ = _rerank_select_and_enrich(
        _make_state(
            query="target topic",
            ranked=[hit_weak],
            rerank_top_n=10,
            rerank_cfg={"endpoint": "http://mock"},
            config={"prefetch": {"abstention_enabled": True, "rerank_single_candidate": True}},
            meta=meta_on_weak,
        )
    )
    assert rerank_calls == [1]
    assert final_on_weak == []
    assert meta_on_weak["abstention"]["rerank_ran"] is True
    assert meta_on_weak["abstention"]["abstained"] is True

    # 2. Enabled: single strong candidate gets reranked and survives.
    meta_on_strong = {}
    hit_strong = RecallHit(
        source_id="s_strong",
        title="Strong",
        content_preview="strong match",
        content="strong match",
        cosine=0.45,
        rrf_score=0.016,
        pre_decay_rrf_score=0.016,
        admitted_lanes=frozenset({"vector"}),
        kind="card",
    )
    final_on_strong, _ = _rerank_select_and_enrich(
        _make_state(
            query="target topic",
            ranked=[hit_strong],
            rerank_top_n=10,
            rerank_cfg={"endpoint": "http://mock"},
            config={"prefetch": {"abstention_enabled": True, "rerank_single_candidate": True}},
            meta=meta_on_strong,
        )
    )
    assert rerank_calls == [1, 1]
    assert [h.source_id for h in final_on_strong] == ["s_strong"]
    assert meta_on_strong["abstention"]["rerank_ran"] is True
    assert meta_on_strong["abstention"]["abstained"] is False

    # 3. Disabled (default): rerank is skipped and lane-specific non-rerank gate applies.
    meta_off = {}
    hit_low_cos = RecallHit(
        source_id="s_low_cos",
        title="LowCos",
        content_preview="weak",
        content="weak",
        cosine=0.22,
        rrf_score=0.016,
        pre_decay_rrf_score=0.016,
        admitted_lanes=frozenset({"vector"}),
        kind="card",
    )
    final_off, _ = _rerank_select_and_enrich(
        _make_state(
            query="target topic",
            ranked=[hit_low_cos],
            rerank_top_n=10,
            rerank_cfg={"endpoint": "http://mock"},
            config={"prefetch": {"abstention_enabled": True, "rerank_single_candidate": False}},
            meta=meta_off,
        )
    )
    assert rerank_calls == [1, 1]  # not called again
    assert meta_off["rerank_skipped"] is True
    assert meta_off["abstention"]["rerank_ran"] is False
    assert meta_off["abstention"]["abstained"] is True
    assert final_off == []

