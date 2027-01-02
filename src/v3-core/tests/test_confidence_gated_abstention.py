# -*- coding: utf-8 -*-
"""Comprehensive offline tests for unified confidence-gated abstention."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_CORE_ROOT = str(Path(__file__).resolve().parents[1])
if _CORE_ROOT not in sys.path:
    sys.path.insert(0, _CORE_ROOT)

from v3core import V3Core
from v3core.claim_recall import DEFAULT_MIN_CLAIM_LEX_SCORE, select_relevant_claims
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
from v3core.recall_pool import RecallRunState, _rerank, _rerank_select_and_enrich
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
    assert cfg.prefetch.min_claim_lex_score == pytest.approx(0.05)

    resolved_dc = resolve_abstention_config(cfg)
    assert resolved_dc["abstention_enabled"] is True
    assert resolved_dc["min_rerank_score"] == pytest.approx(0.15)

    raw = {
        "prefetch": {
            "abstention_enabled": False,
            "min_rerank_score": 0.25,
            "min_rrf_score": 0.01,
            "min_vector_cosine": 0.40,
            "min_claim_lex_score": 0.10,
        }
    }
    resolved_dict = resolve_abstention_config(raw)
    assert resolved_dict == {
        "abstention_enabled": False,
        "min_rerank_score": 0.25,
        "min_rrf_score": 0.01,
        "min_vector_cosine": 0.40,
        "min_claim_lex_score": 0.10,
    }

    # Bool values for float thresholds must fall back to defaults.
    cfg_bool = from_legacy_dict({"prefetch": {"min_rerank_score": True, "min_rrf_score": False}})
    assert cfg_bool.prefetch.min_rerank_score == pytest.approx(0.15)
    assert cfg_bool.prefetch.min_rrf_score == pytest.approx(0.005)

    # Negative values emit validation warnings and resolve safely to defaults.
    cfg_neg = from_legacy_dict({"prefetch": {"min_rerank_score": -0.5}})
    warnings = validate_config(cfg_neg)
    assert any("prefetch.min_rerank_score" in w for w in warnings)
    assert resolve_abstention_config(cfg_neg)["min_rerank_score"] == pytest.approx(0.15)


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
def test_post_rerank_abstention_drops_unreranked_tail_with_realistic_rrf(
    monkeypatch, m2_source_dedupe
):
    """Un-reranked tail hits (rerank_score=None) with realistic RRF >= 0.005 must drop when rerank ran."""
    monkeypatch.setattr("v3core.rerank.rerank", lambda q, docs, cfg, **kw: [0.02 for _ in docs])

    ranked = [
        RecallHit(source_id="qa_1", title="T1", content_preview="C1", content="C1", cosine=0.70, rrf_score=0.016393, kind="qa"),
        RecallHit(source_id="qa_2", title="T2", content_preview="C2", content="C2", cosine=0.68, rrf_score=0.016129, kind="qa"),
        RecallHit(source_id="qa_3", title="T3", content_preview="C3", content="C3", cosine=0.65, rrf_score=0.015873, kind="qa"),
        # Un-reranked tail hits beyond rerank_top_n=3 with realistic RRF >= 0.005
        RecallHit(source_id="qa_4", title="T4", content_preview="C4", content="C4", cosine=0.62, rrf_score=0.015625, kind="qa"),
        RecallHit(source_id="qa_5", title="T5", content_preview="C5", content="C5", cosine=0.60, rrf_score=0.015385, kind="qa"),
    ]
    trace, sink = _make_trace("unrelated query", limit=5)
    meta = {}
    state = _make_state(
        query="unrelated query",
        ranked=ranked,
        rerank_top_n=3,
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
        "dropped_count": 5,
        "surviving_count": 0,
        "abstained": True,
        "rerank_ran": True,
    }
    drop_pairs = [(de.candidate_id, de.code, de.stage) for de in trace.drop_events]
    for sid in ("qa_1", "qa_2", "qa_3", "qa_4", "qa_5"):
        assert (sid, DropReasonCode.BELOW_THRESHOLD, "selection") in drop_pairs
    assert trace.abstention_metadata["abstained"] is True
    assert trace.abstention_metadata["dropped_count"] == 5


def test_post_rerank_tail_cannot_evict_reranked_hit_in_same_source_dedupe(monkeypatch):
    """When m2_source_dedupe is enabled, an un-reranked tail hit must not evict a reranked hit from the same source family."""
    # Reranker scores top-2: note:42 gets 0.85 (passes >= 0.15), qa_other gets 0.02 (drops).
    # Un-reranked tail hit qa_42 shares source_family="qa:42" with note:42 and is authoritative (kind="qa"),
    # so without pre-dedupe tail rejection it would evict note:42 as same_source_duplicate.
    monkeypatch.setattr("v3core.rerank.rerank", lambda q, docs, cfg, **kw: [0.85, 0.02])

    ranked = [
        RecallHit(
            source_id="note:42",
            title="Obs 42",
            content_preview="Relevant observation",
            content="Relevant observation",
            cosine=0.72,
            rrf_score=0.016393,
            kind="note",
            source_qa_range="[42,43)",
        ),
        RecallHit(
            source_id="qa_99",
            title="Other QA",
            content_preview="Unrelated QA",
            content="Unrelated QA",
            cosine=0.68,
            rrf_score=0.016129,
            kind="qa",
        ),
        RecallHit(
            source_id="qa_42",
            title="QA 42",
            content_preview="Same family authoritative tail QA",
            content="Same family authoritative tail QA",
            cosine=0.65,
            rrf_score=0.015873,
            kind="qa",
        ),
    ]
    trace, sink = _make_trace("relevant query", limit=5)
    meta = {}
    state = _make_state(
        query="relevant query",
        ranked=ranked,
        rerank_top_n=2,
        rerank_cfg={"endpoint": "http://mock"},
        limit=5,
        config={
            "prefetch": {
                "abstention_enabled": True,
                "min_rerank_score": 0.15,
                "m2_source_dedupe": True,
            }
        },
        trace=sink,
        meta=meta,
    )
    final, _ = _rerank_select_and_enrich(state)
    assert [h.source_id for h in final] == ["note:42"]
    assert meta["abstention"] == {
        "enabled": True,
        "dropped_count": 2,
        "surviving_count": 1,
        "abstained": False,
        "rerank_ran": True,
    }
    drop_pairs = [(de.candidate_id, de.code, de.stage) for de in trace.drop_events]
    assert ("qa_99", DropReasonCode.BELOW_THRESHOLD, "selection") in drop_pairs
    assert ("qa_42", DropReasonCode.BELOW_THRESHOLD, "selection") in drop_pairs
    assert not any(de.code == DropReasonCode.DUPLICATE for de in trace.drop_events)


def test_select_effective_evidence_require_rerank_score_and_abstention_disabled():
    reranked_note = EvidenceCandidate(
        source_id="note:42",
        kind="note",
        content="reranked note",
        score=0.80,
        rerank_score=0.80,
        source_family="qa:42",
        source_status="ok",
        part_key="",
        validity_status="active",
        is_authoritative=False,
    )
    tail_qa = EvidenceCandidate(
        source_id="qa_42",
        kind="qa",
        content="unreranked tail qa",
        score=0.0156,
        rerank_score=None,
        source_family="qa:42",
        source_status="ok",
        part_key="",
        validity_status="active",
        is_authoritative=True,
    )
    stale_tail = EvidenceCandidate(
        source_id="qa_stale",
        kind="qa",
        content="superseded tail",
        score=0.015,
        rerank_score=None,
        source_family="qa:99",
        source_status="ok",
        part_key="",
        validity_status="superseded",
        is_authoritative=True,
    )

    # require_rerank_score=True drops tail_qa before dedupe; stale_tail still drops as superseded first.
    out_req = select_effective_evidence(
        [reranked_note, tail_qa, stale_tail],
        limit=5,
        dedupe_sources=True,
        suppress_stale=True,
        abstention_enabled=True,
        min_rerank_score=0.15,
        require_rerank_score=True,
    )
    assert [c.source_id for c in out_req.selected] == ["note:42"]
    assert out_req.below_threshold_count == 1
    assert [(c.source_id, r) for c, r in out_req.dropped] == [
        ("qa_42", "below_threshold"),
        ("qa_stale", "superseded"),
    ]

    # abstention_enabled=False leaves unscored tail candidates untouched even if require_rerank_score=True.
    out_off = select_effective_evidence(
        [tail_qa],
        limit=5,
        dedupe_sources=True,
        suppress_stale=True,
        abstention_enabled=False,
        min_rerank_score=0.15,
        require_rerank_score=True,
    )
    assert [c.source_id for c in out_off.selected] == ["qa_42"]
    assert out_off.below_threshold_count == 0


def test_post_rerank_tail_preserved_when_abstention_disabled(monkeypatch):
    """When abstention_enabled is False, un-reranked tail candidates remain untouched."""
    monkeypatch.setattr("v3core.rerank.rerank", lambda q, docs, cfg, **kw: [0.02, 0.01])

    ranked = [
        RecallHit(source_id="qa_1", title="T1", content_preview="C1", content="C1", cosine=0.70, rrf_score=0.016, kind="qa"),
        RecallHit(source_id="qa_2", title="T2", content_preview="C2", content="C2", cosine=0.68, rrf_score=0.015, kind="qa"),
        RecallHit(source_id="qa_3", title="T3", content_preview="C3", content="C3", cosine=0.65, rrf_score=0.014, kind="qa"),
    ]
    meta = {}
    state = _make_state(
        query="unrelated query",
        ranked=ranked,
        rerank_top_n=2,
        rerank_cfg={"endpoint": "http://mock"},
        limit=5,
        config={"prefetch": {"abstention_enabled": False, "m2_source_dedupe": True}},
        meta=meta,
    )
    final, _ = _rerank_select_and_enrich(state)
    assert [h.source_id for h in final] == ["qa_1", "qa_2", "qa_3"]
    assert meta["abstention"]["abstained"] is False
    assert meta["abstention"]["dropped_count"] == 0


def test_m2_last_slot_rerank_keeps_scored_passage_and_drops_displaced_hit(monkeypatch):
    """When m2_last_slot_rerank swaps an explicit passage into the shortlist and abstention is active,
    the swapped-in passage receives a rerank_score and survives while the displaced un-reranked hit drops."""
    monkeypatch.setattr("v3core.rerank.rerank", lambda q, docs, cfg, **kw: [0.60, 0.90])

    top_hit = RecallHit(source_id="qa_1", title="T1", content_preview="C1", content="C1", cosine=0.80, rrf_score=0.020, kind="qa")
    displaced_hit = RecallHit(source_id="qa_2", title="T2", content_preview="C2", content="C2", cosine=0.75, rrf_score=0.018, kind="qa")
    passage_hit = RecallHit(
        source_id="mem_passage",
        title="Explicit passage",
        content_preview="Matched passage",
        content="Matched passage",
        cosine=0.70,
        rrf_score=0.015,
        kind="active_memory",
        memory_scope=MemoryScope(scope="global"),
    )
    trace, sink = _make_trace("relevant query", limit=5)
    meta = {}
    state = _make_state(
        query="relevant query",
        ranked=[top_hit, displaced_hit, passage_hit],
        rerank_top_n=2,
        rerank_cfg={"endpoint": "http://mock"},
        limit=5,
        config={"prefetch": {"abstention_enabled": True, "min_rerank_score": 0.15, "m2_last_slot_rerank": True}},
        trace=sink,
        meta=meta,
    )
    state.top_explicit_passage_id = "mem_passage"

    final, _ = _rerank_select_and_enrich(state)
    assert [h.source_id for h in final] == ["mem_passage", "qa_1"]
    assert all(h.rerank_score is not None for h in final)
    assert meta["abstention"] == {
        "enabled": True,
        "dropped_count": 1,
        "surviving_count": 2,
        "abstained": False,
        "rerank_ran": True,
    }
    assert any(
        de.candidate_id == "qa_2"
        and de.code == DropReasonCode.BELOW_THRESHOLD
        and de.stage == "selection"
        for de in trace.drop_events
    )


