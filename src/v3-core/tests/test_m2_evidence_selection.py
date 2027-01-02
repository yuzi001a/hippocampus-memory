# -*- coding: utf-8 -*-
"""Offline tests for M2 Effective Evidence Selection."""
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

from eval.m2_evidence_eval import format_markdown_report, run_m2_evaluation
from v3core import V3Core
from v3core.config_model import from_legacy_dict, resolve_m2_option
from v3core.evidence_selection import (
    ComplementCandidate,
    EvidenceCandidate,
    build_rerank_window,
    fetch_bounded_complements,
    run_shadow_comparison,
    select_effective_evidence,
)
from v3core.injector import MemoryInjector
from v3core.memory_scope import MemoryScope, ReadContext
from v3core.recall_pool import RecallHit, recall_pool
from v3core.recall_v2 import QueryContext, RecallTrace, build_default_query_plan
from v3core.recall_v2.engine import LegacySink


def test_m2_config_defaults_and_opt_in_resolution():
    cfg = from_legacy_dict({})
    assert resolve_m2_option(cfg, "m2_shadow_mode", False) is False
    assert resolve_m2_option(cfg, "m2_rerank_window", False) is False
    assert resolve_m2_option(cfg, "m2_source_dedupe", False) is False
    assert resolve_m2_option(cfg, "m2_bounded_complement", False) is False
    assert resolve_m2_option(cfg, "m2_last_slot_rerank", True) is True
    assert resolve_m2_option(cfg, "m2_extra_injection_passage", True) is True
    assert resolve_m2_option(cfg, "m2_qa_tail_reclaim", True) is True

    raw = {"prefetch": {"m2_shadow_mode": True, "m2_last_slot_rerank": False}}
    assert resolve_m2_option(raw, "m2_shadow_mode", False) is True
    assert resolve_m2_option(raw, "m2_last_slot_rerank", True) is False


def test_build_rerank_window_rescues_tail_without_mutating_source():
    short = "Aster 只读限制说明。"
    w_short = build_rerank_window(short, "Aster 只读")
    assert w_short.text == short
    assert w_short.clipped is False
    assert w_short.strategy == "full"

    filler = ("常规环境检查与依赖版本登记已完成，无异常记录。" * 110)  # >2500 chars
    long_doc = f"Aster 维护手册开头。\n{filler}\n最终约束：Aster 周末只读，紧急修复也须双签。"
    w_long = build_rerank_window(long_doc, "Aster 周末只读 双签", max_chars=2000)
    assert w_long.clipped is True
    assert w_long.strategy == "query_aligned_window"
    assert len(w_long.text) <= 2000
    assert "Aster 维护手册开头" in w_long.text
    assert "周末只读" in w_long.text
    assert "双签" in w_long.text
    assert w_long.end <= len(long_doc)
    assert w_long.start > 240


@pytest.mark.parametrize(
    "case_name,query,filler_unit,target_passage,expected_snippet",
    [
        (
            "camelCase_split",
            "getUserProfile timeout",
            "Routine deployment notes and service health status recorded without incident. ",
            "The user profile handler enforces a strict 5s timeout on cache misses.",
            "user profile handler enforces a strict 5s timeout",
        ),
        (
            "snake_case_split",
            "build_rerank_window",
            "Routine deployment notes and service health status recorded without incident. ",
            "Use the rerank window helper to keep bounded context slices deterministic.",
            "rerank window helper to keep bounded context slices",
        ),
        (
            "file_path_basename",
            "src/v3core/evidence_selection.py",
            "Routine deployment notes and service health status recorded without incident. ",
            "Edit evidence_selection.py to align query term extraction with the shared tokenizer.",
            "Edit evidence_selection.py to align query term extraction",
        ),
        (
            "cli_flag_split",
            "--allow-production-write",
            "Routine deployment notes and service health status recorded without incident. ",
            "Production write confirmation requires both the production write flag and plan SHA.",
            "requires both the production write flag and plan SHA",
        ),
        (
            "cjk_stopword_anchor",
            "请问一下关于这个周末只读约束是怎么规定的呢",
            "请问一下关于这个常规环境检查已经完成了，我们正在整理这些记录，没有任何异常。",
            "最终约束：周末只读期间禁止直接写入生产库，所有变更必须走双签审批流程。",
            "周末只读期间禁止直接写入生产库",
        ),
    ],
)
def test_build_rerank_window_bilingual_and_code_identifiers(
    case_name, query, filler_unit, target_passage, expected_snippet
):
    filler = filler_unit * 80  # well over max_chars=1200
    long_doc = f"Header anchor ({case_name}).\n{filler}\n{target_passage}"
    assert len(long_doc) > 2000

    w = build_rerank_window(long_doc, query, max_chars=1200)
    assert w.clipped is True
    assert w.strategy == "query_aligned_window"
    assert len(w.text) <= 1200
    assert expected_snippet in w.text
    assert w.start > 240
    assert w.end <= len(long_doc)


@pytest.mark.parametrize(
    "stopword_query",
    [
        "what is the and for about this",
        "请问 一下 关于 这个 是 什么 呢",
        "什么怎么是否可以",
    ],
)
def test_build_rerank_window_all_stopword_query_uses_head_fallback(stopword_query):
    filler = (
        "what is the and for about this 请问一下关于这个是什么呢，常规检查已完成。"
        * 60
    )
    long_doc = f"Document head section.\n{filler}\nTail section with extra details."
    assert len(long_doc) > 2000

    w = build_rerank_window(long_doc, stopword_query, max_chars=1000)
    assert w.clipped is True
    assert w.strategy == "head_fallback"
    assert len(w.text) <= 1000
    assert w.start == 0
    assert w.end == 1000
    assert w.text == long_doc[:1000]


def test_select_effective_evidence_dedupe_parts_and_unknown_sources():
    cands = [
        EvidenceCandidate(
            source_id="echo_1", kind="qa", content="echo 1", score=0.95,
            source_family="stream:pi:s1:e1", source_status="ok", part_key="",
            validity_status="active",
        ),
        EvidenceCandidate(
            source_id="echo_2", kind="qa", content="echo 2", score=0.90,
            source_family="stream:pi:s1:e1", source_status="ok", part_key="",
            validity_status="active",
        ),
        EvidenceCandidate(
            source_id="comp_1", kind="qa", content="part 1", score=0.85,
            source_family="doc:kestrel", source_status="ok", part_key="part:1",
            validity_status="active",
        ),
        EvidenceCandidate(
            source_id="comp_2", kind="qa", content="part 2", score=0.80,
            source_family="doc:kestrel", source_status="ok", part_key="part:2",
            validity_status="active",
        ),
        EvidenceCandidate(
            source_id="unk_1", kind="qa", content="unk 1", score=0.75,
            source_family="", source_status="source_not_mapped", part_key="",
            validity_status="active",
        ),
        EvidenceCandidate(
            source_id="unk_2", kind="qa", content="unk 2", score=0.70,
            source_family="", source_status="source_not_mapped", part_key="",
            validity_status="active",
        ),
        EvidenceCandidate(
            source_id="stale_1", kind="qa", content="stale", score=0.99,
            source_family="stream:pi:s2:e9", source_status="ok", part_key="",
            validity_status="withdrawn",
        ),
    ]
    out = select_effective_evidence(cands, limit=5, dedupe_sources=True, suppress_stale=True)
    kept_ids = [c.source_id for c in out.selected]
    assert kept_ids == ["echo_1", "comp_1", "comp_2", "unk_1", "unk_2"]
    assert out.deduped_count == 1
    assert out.complementary_kept_count == 1
    assert out.same_source_ratio == 0.0
    assert out.valid_state_ratio == 1.0
    assert ("stale_1", "invalidated_or_withdrawn") in [(c.source_id, r) for c, r in out.dropped]
    assert ("echo_2", "same_source_duplicate") in [(c.source_id, r) for c, r in out.dropped]


def test_fetch_bounded_complements_enforces_1hop_edges_and_m1_scope():
    class _Provider:
        def fetch_for_anchors(self, anchors):
            return [
                ComplementCandidate(
                    source_id="qa_ok", kind="qa", title="t", content="valid 1hop",
                    edge_kind="authorized_adjacent", anchor_source_id="qa_1",
                    memory_scope=MemoryScope(scope="project", project_id="proj-a"),
                    validity_status="active",
                ),
                ComplementCandidate(
                    source_id="qa_cross", kind="qa", title="t", content="cross project",
                    edge_kind="authorized_adjacent", anchor_source_id="qa_1",
                    memory_scope=MemoryScope(scope="project", project_id="proj-b"),
                    validity_status="active",
                ),
                ComplementCandidate(
                    source_id="topic_diff", kind="topic", title="t", content="sim diffusion",
                    edge_kind="topic_similarity", anchor_source_id="qa_1",
                    memory_scope=MemoryScope(scope="project", project_id="proj-a"),
                    validity_status="active",
                ),
                ComplementCandidate(
                    source_id="mem_inactive", kind="active_memory", title="t", content="old",
                    edge_kind="revision_relation", anchor_source_id="qa_1",
                    memory_scope=MemoryScope(scope="project", project_id="proj-a"),
                    validity_status="superseded",
                ),
            ]

    anchors = [SimpleNamespace(source_id="qa_1")]
    reader = ReadContext(project_id="proj-a")
    accepted, decisions = fetch_bounded_complements(
        anchors, reader=reader, provider=_Provider(), max_hops=1, max_complements=4
    )
    assert [c.source_id for c in accepted] == ["qa_ok"]
    reasons = {d["source_id"]: d["reason"] for d in decisions}
    assert reasons["qa_cross"] == "scope_denied"
    assert reasons["topic_diff"] == "disallowed_edge_kind"
    assert reasons["mem_inactive"] == "not_active"

    # Unscoped reader also blocks restricted project complements.
    unscoped_acc, _ = fetch_bounded_complements(
        anchors, reader=None, provider=_Provider(), max_hops=1, max_complements=4
    )
    assert unscoped_acc == []

    # 0-hop returns nothing.
    zero_acc, _ = fetch_bounded_complements(
        anchors, reader=reader, provider=_Provider(), max_hops=0, max_complements=4
    )
    assert zero_acc == []


def test_recall_to_injector_trace_offsets_and_shadow_zero_impact(tmp_path, monkeypatch):
    monkeypatch.setattr("v3core.observer.recall_for_new_session", lambda **kw: None)
    monkeypatch.setattr("v3core.call_query_embedding", lambda *a, **kw: [0.1, 0.2])
    cfg = {
        "basePath": str(tmp_path),
        "storage": {"embed": {"endpoint": "http://127.0.0.1:0", "model": "bge-m3"}},
        "inject": {"max_chars": 4000},
        "prefetch": {"m2_shadow_mode": True, "include_topic": False, "include_yin": False, "include_notes": False},
    }
    core = V3Core(effective_config=from_legacy_dict(cfg))
    core._compress_yin_to_identity = lambda: "[身份锚点] 核心测试体"
    core._read_situation_overview = lambda: ""

    fake_hits = [
        RecallHit(
            source_id="qa_10", title="Q10", content_preview="p10",
            content="Q10 完整证据内容：必须保留双签。",
            category="qa", tags=[], rrf_score=0.9, kind="qa",
        ),
        RecallHit(
            source_id="qa_11", title="Q11", content_preview="p11",
            content="Q11 补充证据：只读窗口说明。",
            category="qa", tags=[], rrf_score=0.8, kind="qa",
        ),
    ]

    def _fake_recall_pool(query, **kwargs):
        tr = kwargs.get("trace")
        if tr is not None:
            tr.lane_start("qa")
            tr.lane_candidates("qa", ["qa_10", "qa_11"], source_type="qa")
            tr.candidate_status("qa_10", source_family="qa:10", source_status="ok", validity_status="active", scope_status="verified")
            tr.candidate_status("qa_11", source_family="qa:11", source_status="ok", validity_status="active", scope_status="verified")
            tr.rerank_window("qa_10", doc_len=24, full_len=24, clipped=False, window_span=(0, 24), strategy="full")
            tr.shadow_diff("m2_shadow", run_shadow_comparison(fake_hits, query=query, limit=8))
            tr.select("qa_10")
            tr.select("qa_11")
            tr.final_position("qa_10", 1)
            tr.final_position("qa_11", 2)
        return list(fake_hits), False

    monkeypatch.setattr("v3core.recall_pool.recall_pool", _fake_recall_pool)

    ctx = QueryContext(
        query_id="q-m2-1", query_text="双签",
        deadline_monotonic=time.monotonic() + 10.0, budget_ms=10_000, limit=8, max_chars=4000,
    )
    trace = RecallTrace(query_context=ctx, query_plan=build_default_query_plan(ctx))
    sink = LegacySink(trace)

    injector = MemoryInjector(core)
    final_block = injector.build_context("双签", session_id="s-m2", trace=sink)
    trace.finish()

    # Exact offset verification inside final host request string.
    snap10 = trace.candidate_snapshots["qa_10"]
    assert snap10.source_status == "ok"
    assert snap10.validity_status == "active"
    assert snap10.rerank_window_strategy == "full"
    assert snap10.injection_position == 1
    assert snap10.injection_char_offset is not None and snap10.injection_char_len is not None
    extracted = final_block[snap10.injection_char_offset : snap10.injection_char_offset + snap10.injection_char_len]
    assert "必须保留双签" in extracted

    # Shadow comparison populated without leaking plaintext in default serialization.
    d = trace.to_dict()
    assert "m2_shadow" in d["shadow_diffs"]
    assert len(d["injection_layout"]) >= 3
    encoded = json.dumps(d, ensure_ascii=False)
    assert "必须保留双签" not in encoded
    assert "核心测试体" not in encoded

    # Shadow OFF produces identical final text.
    cfg_off = dict(cfg, prefetch={"m2_shadow_mode": False, "include_topic": False, "include_yin": False, "include_notes": False})
    core_off = V3Core(effective_config=from_legacy_dict(cfg_off))
    core_off._compress_yin_to_identity = lambda: "[身份锚点] 核心测试体"
    core_off._read_situation_overview = lambda: ""
    block_off = MemoryInjector(core_off).build_context("双签", session_id="s-m2-off")
    assert block_off == final_block


def test_m2_evidence_eval_produces_complete_ablation_matrix():
    report = run_m2_evaluation()
    assert report["case_count"] >= 29
    strats = report["strategies"]
    assert set(strats) >= {
        "baseline", "rerank_window", "source_dedupe",
        "bounded_1hop", "combined_m2", "naive_family_dedupe",
    }
    # Combined M2 preserves complementary parts (unlike naive_family_dedupe), rescues tail,
    # deduplicates echoes, completes 1-hop conditions, and leaks zero forbidden strings.
    assert strats["combined_m2"]["by_case"]["m2_long_tail_window"] == 1
    assert strats["combined_m2"]["by_case"]["m2_echo_vs_independent"] == 1
    assert strats["combined_m2"]["by_case"]["m2_complementary_parts"] == 1
    assert strats["naive_family_dedupe"]["by_case"]["m2_complementary_parts"] == 0
    assert strats["combined_m2"]["by_case"]["m2_missing_condition_1hop"] == 1
    assert strats["combined_m2"]["by_case"]["m2_unknown_source_preserved"] == 1
    assert strats["combined_m2"]["forbidden_leak_rate"] == 0.0
    assert strats["combined_m2"]["evidence_delivered_rate"] >= strats["baseline"]["evidence_delivered_rate"]

    abl = report["special_case_ablations"]
    assert abl["last_slot_rerank"]["on_admitted"] is True
    assert abl["extra_injection_passage"]["on_admitted"] is True
    md = format_markdown_report(report)
    assert "combined_m2" in md


def test_select_effective_evidence_preserves_post_rerank_and_tail_order():
    # Post-rerank order places qa_new before qa_old even though qa_old has higher RRF score.
    # Un-reranked tail hit qa_tail has higher RRF score than reranked scores, yet must stay last.
    cands = [
        EvidenceCandidate(
            source_id="qa_new", kind="qa", content="new", score=0.02, rerank_score=0.92,
            source_family="qa:new", source_status="ok", part_key="", validity_status="active",
        ),
        EvidenceCandidate(
            source_id="qa_old", kind="qa", content="old", score=0.80, rerank_score=0.40,
            source_family="qa:old", source_status="ok", part_key="", validity_status="active",
        ),
        EvidenceCandidate(
            source_id="qa_tail", kind="qa", content="tail", score=1.50, rerank_score=None,
            source_family="qa:tail", source_status="ok", part_key="", validity_status="active",
        ),
    ]
    out = select_effective_evidence(
        cands, limit=3, dedupe_sources=True, suppress_stale=True, abstention_enabled=False
    )
    assert [c.source_id for c in out.selected] == ["qa_new", "qa_old", "qa_tail"]

    # With abstention enabled (default) and reranking having run, the un-reranked tail hit
    # is dropped fail-closed as below_threshold while reranked order is preserved.
    out_abs = select_effective_evidence(cands, limit=3, dedupe_sources=True, suppress_stale=True)
    assert [c.source_id for c in out_abs.selected] == ["qa_new", "qa_old"]
    assert ("qa_tail", "below_threshold") in [(c.source_id, r) for c, r in out_abs.dropped]


def test_select_effective_evidence_preserves_topic_v2_demotion_order():
    from v3core.topic_v2 import enforce_topic_v2_post_rerank_order

    # Suppose reranker gave stale qa_stale a higher score (0.99) than active qa_active (0.60),
    # and Topic V2 post-rerank guard demoted qa_stale after qa_active.
    reranked = [
        RecallHit(source_id="qa_stale", title="s", content_preview="s", kind="qa", rrf_score=0.9, rerank_score=0.99),
        RecallHit(source_id="qa_active", title="a", content_preview="a", kind="qa", rrf_score=0.2, rerank_score=0.60),
    ]
    guarded = enforce_topic_v2_post_rerank_order(
        reranked, demoted_sids={"qa_stale"}, is_historical=False
    )
    assert [h.source_id for h in guarded] == ["qa_active", "qa_stale"]

    # Even with suppress_stale=False (e.g. historical retention), select_effective_evidence
    # must preserve the guarded order instead of re-sorting qa_stale above qa_active.
    cands = [
        EvidenceCandidate(
            source_id=h.source_id, kind=h.kind, content=h.content_preview,
            score=float(h.rerank_score), rerank_score=h.rerank_score,
            source_family=f"qa:{h.source_id}", source_status="ok", part_key="",
            validity_status="superseded" if h.source_id == "qa_stale" else "active",
        )
        for h in guarded
    ]
    out = select_effective_evidence(cands, limit=2, dedupe_sources=True, suppress_stale=False)
    assert [c.source_id for c in out.selected] == ["qa_active", "qa_stale"]


def test_hit_provenance_tuple_cross_lane_canonical_keys_and_part_keys():
    from v3core.evidence_selection import hit_part_key, hit_provenance_tuple

    # Cross-lane QA + message + single-QA observation note share canonical qa:42.
    qa_hit = RecallHit(source_id="qa_42", title="q", content_preview="a", kind="qa")
    msg_hit = RecallHit(source_id="qa_42", title="m", content_preview="a", kind="message")
    note_single = RecallHit(
        source_id="note:v1", title="n", content_preview="a", kind="note", source_qa_range="[42,43)"
    )
    note_multi = RecallHit(
        source_id="note:v2", title="n2", content_preview="a", kind="note", source_qa_range="[40,60)"
    )
    assert hit_provenance_tuple(qa_hit)[:2] == ("qa:42", "ok")
    assert hit_provenance_tuple(msg_hit)[:2] == ("qa:42", "ok")
    assert hit_provenance_tuple(note_single)[:2] == ("qa:42", "ok")
    assert hit_provenance_tuple(note_multi)[:2] == ("", "unknown")

    # Cross-lane topic + card share canonical topic:decisions/d1.md.
    topic_hit = RecallHit(source_id="topic_decisions/d1.md", title="t", content_preview="a", kind="topic")
    card_hit = RecallHit(source_id="decisions/d1.md", title="c", content_preview="a", kind="card")
    assert hit_provenance_tuple(topic_hit)[:2] == ("topic:decisions/d1.md", "ok")
    assert hit_provenance_tuple(card_hit)[:2] == ("topic:decisions/d1.md", "ok")

    # Complementary passages from same active_memory get same source_family and distinct part_keys.
    mem_p1 = RecallHit(
        source_id="mem_doc1", title="d", content_preview="p1", kind="active_memory",
        matched_span={"start": 0, "end": 80},
    )
    mem_p2 = RecallHit(
        source_id="mem_doc1#p2", title="d", content_preview="p2", kind="active_memory",
        matched_span={"start": 200, "end": 280},
    )
    assert hit_provenance_tuple(mem_p1)[:2] == ("mem:mem_doc1", "ok")
    assert hit_provenance_tuple(mem_p2)[:2] == ("mem:mem_doc1", "ok")
    assert hit_part_key(mem_p1) == "span:0:80"
    assert hit_part_key(mem_p2) == "span:200:280"

    # Missing provenance returns unknown.
    unmapped = RecallHit(source_id="msg_unmapped", title="u", content_preview="x", kind="message")
    assert hit_provenance_tuple(unmapped)[:2] == ("", "unknown")
    assert hit_part_key(unmapped) == ""


def test_m2_source_dedupe_preserves_rerank_and_tv2_order_and_suppresses_stale(monkeypatch):
    from v3core import recall_pool as rp
    from v3core import rerank as rerank_module

    class _DropTrace:
        def __init__(self) -> None:
            self.drops: list[tuple[str, str, dict]] = []

        def drop(self, source_id: str, reason: str, **kwargs) -> None:
            self.drops.append((source_id, reason, kwargs))

        def warn(self, *args, **kwargs) -> None:
            pass

        def event(self, *args, **kwargs) -> None:
            pass

        def select(self, *args, **kwargs) -> None:
            pass

        def final_position(self, *args, **kwargs) -> None:
            pass

        def rerank_evidence(self, *args, **kwargs) -> None:
            pass

        def rerank_window(self, *args, **kwargs) -> None:
            pass

    def _make_hits():
        h_old_rrf_high = RecallHit(
            source_id="qa_100", title="old", content_preview="old", content="old",
            kind="qa", rrf_score=0.90,
        )
        h_new_rrf_low = RecallHit(
            source_id="qa_200", title="new", content_preview="new", content="new",
            kind="qa", rrf_score=0.10,
        )
        # Cross-lane duplicate of qa_200 from observation_note single-QA provenance.
        h_dup_note = RecallHit(
            source_id="note:v_dup", title="dup", content_preview="dup", content="dup",
            kind="note", rrf_score=0.50, source_qa_range="[200,201)",
        )
        # Complementary active_memory passages from same parent mem_kestrel.
        h_mem_p1 = RecallHit(
            source_id="mem_kestrel#1", title="k1", content_preview="k1", content="k1",
            kind="active_memory", rrf_score=0.30, matched_span={"start": 0, "end": 50},
            memory_scope=MemoryScope(scope="global"),
        )
        h_mem_p2 = RecallHit(
            source_id="mem_kestrel#2", title="k2", content_preview="k2", content="k2",
            kind="active_memory", rrf_score=0.25, matched_span={"start": 100, "end": 160},
            memory_scope=MemoryScope(scope="global"),
        )
        # Superseded hit (in demoted_sids) + invalidated hit.
        h_superseded = RecallHit(
            source_id="qa_300", title="stale", content_preview="stale", content="stale",
            kind="qa", rrf_score=0.85,
        )
        h_invalidated = RecallHit(
            source_id="qa_400", title="inv", content_preview="inv", content="inv",
            kind="qa", rrf_score=0.80,
        )
        h_invalidated.validity_status = "invalidated"
        return [
            h_old_rrf_high, h_new_rrf_low, h_dup_note,
            h_mem_p1, h_mem_p2, h_superseded, h_invalidated,
        ]

    # Reranker strongly prefers qa_200 over qa_100, and gives qa_300 high score (to test TV2 demotion).
    score_by_content = {
        "old": 0.40,
        "new": 0.95,
        "dup": 0.92,
        "k1": 0.70,
        "k2": 0.65,
        "stale": 0.99,
        "inv": 0.98,
    }
    monkeypatch.setattr(
        rerank_module,
        "rerank",
        lambda q, docs, cfg, **kw: [score_by_content[d] for d in docs],
    )

    # Case A: Non-historical query -> rerank order preserved, cross-lane duplicate dropped,
    # complementary passages kept, superseded & invalidated suppressed with trace drop probes.
    scored_a = _make_hits()
    trace_a = _DropTrace()
    state_a = SimpleNamespace(
        query="current status",
        pg=None,
        config={"prefetch": {"m2_source_dedupe": True}},
        read_context=None,
        deadline=None,
        rerank_top_n=30,
        rerank_cfg={"endpoint": "https://rerank.invalid"},
        limit=10,
        injection_passages=None,
        trace=trace_a,
        meta={},
        timings={},
        hits={h.source_id: h for h in scored_a},
        scored=list(scored_a),
        demoted_sids={"qa_300"},
        tv2_guard_info={"demoted_sids": {"qa_300"}, "is_historical": False},
        t_fus0=0.0,
        top_explicit_passage_id=None,
        pg_fail=False,
    )
    final_a, _ = rp._rerank_select_and_enrich(state_a)
    assert [h.source_id for h in final_a] == [
        "qa_200", "mem_kestrel#1", "mem_kestrel#2", "qa_100"
    ]
    drop_summary = [(sid, reason, kw.get("detail", ""), kw.get("stage", "")) for sid, reason, kw in trace_a.drops]
    assert ("note:v_dup", "DUPLICATE", "", "m2_source_dedupe") in drop_summary
    assert ("qa_300", "INVALID", "superseded", "m2_source_dedupe") in drop_summary
    assert ("qa_400", "INVALID", "invalidated_or_withdrawn", "m2_source_dedupe") in drop_summary

    # Case B: Historical query -> suppress_stale=False keeps superseded qa_300 visible.
    scored_b = _make_hits()
    trace_b = _DropTrace()
    state_b = SimpleNamespace(
        query="historical timeline",
        pg=None,
        config={"prefetch": {"m2_source_dedupe": True}},
        read_context=None,
        deadline=None,
        rerank_top_n=30,
        rerank_cfg={"endpoint": "https://rerank.invalid"},
        limit=10,
        injection_passages=None,
        trace=trace_b,
        meta={},
        timings={},
        hits={h.source_id: h for h in scored_b},
        scored=list(scored_b),
        demoted_sids={"qa_300"},
        tv2_guard_info={"demoted_sids": {"qa_300"}, "is_historical": True},
        t_fus0=0.0,
        top_explicit_passage_id=None,
        pg_fail=False,
    )
    final_b, _ = rp._rerank_select_and_enrich(state_b)
    assert "qa_300" in [h.source_id for h in final_b]
    assert "note:v_dup" not in [h.source_id for h in final_b]
    assert final_b.index(next(h for h in final_b if h.source_id == "qa_200")) < final_b.index(
        next(h for h in final_b if h.source_id == "qa_100")
    )

    # Shadow comparison respects is_historical and rerank_score without reordering.
    shadow_non_hist = run_shadow_comparison(
        final_b, query="current", limit=10, demoted_sids={"qa_300"}, is_historical=False
    )
    shadow_hist = run_shadow_comparison(
        final_b, query="history", limit=10, demoted_sids={"qa_300"}, is_historical=True
    )
    assert "qa_300" in shadow_non_hist["dropped_ids"]
    assert "qa_300" not in shadow_hist["dropped_ids"]


def test_unscoped_visible_fails_closed_for_restricted_and_unknown_scopes():
    from v3core.evidence_selection import _unscoped_visible

    # Only None and explicit global scope are visible to unscoped readers.
    assert _unscoped_visible(None) is True
    assert _unscoped_visible(MemoryScope(scope="global")) is True
    assert _unscoped_visible(MemoryScope(scope="GLOBAL")) is True
    assert _unscoped_visible(MemoryScope(scope=" global ")) is True

    # Restricted scopes with empty owner IDs MUST fail closed.
    assert _unscoped_visible(MemoryScope(scope="project")) is False
    assert _unscoped_visible(MemoryScope(scope="agent")) is False
    assert _unscoped_visible(MemoryScope(scope="session")) is False

    # Restricted scopes with owner IDs also fail closed.
    assert _unscoped_visible(MemoryScope(scope="project", project_id="proj-a")) is False
    assert _unscoped_visible(MemoryScope(scope="agent", agent_id="ag-1")) is False
    assert _unscoped_visible(MemoryScope(scope="session", session_id="s-1")) is False

    # Unknown and empty scopes fail closed.
    assert _unscoped_visible(MemoryScope(scope="unknown")) is False
    assert _unscoped_visible(MemoryScope(scope="")) is False


def test_decode_provenance_scope_handles_json_strings_and_malformed_fail_closed(caplog):
    import logging
    from v3core.evidence_selection import _decode_provenance_scope

    assert _decode_provenance_scope(None) is None
    assert _decode_provenance_scope("") is None
    assert _decode_provenance_scope("   ") is None
    assert _decode_provenance_scope({}) is None
    assert _decode_provenance_scope("{}") is None
    assert _decode_provenance_scope({"source": "manual"}) is None

    proj_from_dict = _decode_provenance_scope({"scope": "project", "project_id": "proj-a"})
    assert proj_from_dict == MemoryScope(scope="project", project_id="proj-a")

    proj_from_str = _decode_provenance_scope('{"scope": "project", "project_id": "proj-a"}')
    assert proj_from_str == MemoryScope(scope="project", project_id="proj-a")

    agent_from_str = _decode_provenance_scope('{"scope": "agent", "agent_id": "ag-1"}')
    assert agent_from_str == MemoryScope(scope="agent", agent_id="ag-1")

    sess_from_str = _decode_provenance_scope('{"scope": "session", "session_id": "s-1"}')
    assert sess_from_str == MemoryScope(scope="session", session_id="s-1")

    global_from_str = _decode_provenance_scope('{"scope": "global"}')
    assert global_from_str == MemoryScope(scope="global")

    # Malformed JSON or non-mapping values fail closed without logging raw payloads.
    caplog.set_level(logging.DEBUG, logger="v3core.evidence_selection")
    secret_malformed = '{invalid_json "secret": "TOP_SECRET_PAYLOAD_999"}'
    assert _decode_provenance_scope(secret_malformed) == MemoryScope(scope="unknown")
    assert _decode_provenance_scope('["project", "SECRET_LIST_888"]') == MemoryScope(scope="unknown")
    assert _decode_provenance_scope("123") == MemoryScope(scope="unknown")
    assert _decode_provenance_scope('"project"') == MemoryScope(scope="unknown")
    assert _decode_provenance_scope("null") == MemoryScope(scope="unknown")
    assert _decode_provenance_scope(["project"]) == MemoryScope(scope="unknown")
    assert _decode_provenance_scope(42) == MemoryScope(scope="unknown")

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "TOP_SECRET_PAYLOAD_999" not in combined_logs
    assert "SECRET_LIST_888" not in combined_logs


def test_pg_bounded_complement_provider_blocks_string_and_malformed_provenance_leaks(caplog):
    import contextlib
    import logging
    from v3core.evidence_selection import PgBoundedComplementProvider

    rows = [
        (
            "mem_global", "mem_proj_str", "supersedes", "mem_proj_str",
            "Proj secret", "PRIVATE_PROJ_TEXT", "active",
            '{"scope": "project", "project_id": "proj-a"}',
        ),
        (
            "mem_global", "mem_agent_str", "withdraws", "mem_agent_str",
            "Agent secret", "PRIVATE_AGENT_TEXT", "active",
            '{"scope": "agent", "agent_id": "ag-1"}',
        ),
        (
            "mem_global", "mem_sess_str", "supersedes", "mem_sess_str",
            "Session secret", "PRIVATE_SESS_TEXT", "active",
            '{"scope": "session", "session_id": "s-1"}',
        ),
        (
            "mem_global", "mem_proj_empty", "withdraws", "mem_proj_empty",
            "Empty owner proj", "PRIVATE_EMPTY_OWNER", "active",
            '{"scope": "project"}',
        ),
        (
            "mem_global", "mem_bad_json", "supersedes", "mem_bad_json",
            "Bad json", "PRIVATE_BAD_JSON", "active",
            '{bad_json "token": "RAW_PROV_SECRET"}',
        ),
        (
            "mem_global", "mem_non_map", "withdraws", "mem_non_map",
            "Non map", "PRIVATE_NON_MAP", "active",
            '["project", "proj-a"]',
        ),
        (
            "mem_global", "mem_global_str", "supersedes", "mem_global_str",
            "Global ok", "PUBLIC_GLOBAL_TEXT", "active",
            '{"scope": "global"}',
        ),
    ]

    class _FakeCur:
        def __init__(self) -> None:
            self._last_sql = ""

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            self._last_sql = sql

        def fetchone(self):
            return ("public.memory_relations", "public.explicit_memories")

        def fetchall(self):
            return list(rows)

    class _FakePg:
        @contextlib.contextmanager
        def lease(self, timeout=2.0):
            yield type("_Conn", (), {"cursor": lambda _self: _FakeCur(), "autocommit": True})()

    anchors = [SimpleNamespace(source_id="mem_global", kind="active_memory")]

    # 1. Unscoped reader: only mem_global_str is visible; all restricted/malformed rows fail closed.
    caplog.set_level(logging.DEBUG, logger="v3core.evidence_selection")
    unscoped_acc, unscoped_dec = fetch_bounded_complements(
        anchors,
        reader=None,
        provider=PgBoundedComplementProvider(_FakePg(), reader=None),
        max_hops=1,
        max_complements=10,
    )
    assert [c.source_id for c in unscoped_acc] == ["mem_global_str"]
    unscoped_reasons = {d["source_id"]: (d["status"], d["reason"]) for d in unscoped_dec}
    for blocked_id in (
        "mem_proj_str",
        "mem_agent_str",
        "mem_sess_str",
        "mem_proj_empty",
        "mem_bad_json",
        "mem_non_map",
    ):
        assert unscoped_reasons[blocked_id] == ("rejected", "scope_denied")

    # Decisions and logs must never expose private memory text or raw provenance payloads.
    serialized_decisions = json.dumps(unscoped_dec, ensure_ascii=False)
    for secret in (
        "PRIVATE_PROJ_TEXT",
        "PRIVATE_AGENT_TEXT",
        "PRIVATE_SESS_TEXT",
        "PRIVATE_EMPTY_OWNER",
        "PRIVATE_BAD_JSON",
        "PRIVATE_NON_MAP",
        "RAW_PROV_SECRET",
    ):
        assert secret not in serialized_decisions
    assert "RAW_PROV_SECRET" not in "\n".join(rec.getMessage() for rec in caplog.records)

    # 2. Matching scoped project reader sees own project string-provenance row + global,
    #    while empty-owner, other-scope, and malformed rows still fail closed.
    reader_a = ReadContext(project_id="proj-a")
    scoped_a_acc, scoped_a_dec = fetch_bounded_complements(
        anchors,
        reader=reader_a,
        provider=PgBoundedComplementProvider(_FakePg(), reader=reader_a),
        max_hops=1,
        max_complements=10,
    )
    assert [c.source_id for c in scoped_a_acc] == ["mem_proj_str", "mem_global_str"]
    scoped_a_reasons = {d["source_id"]: (d["status"], d["reason"]) for d in scoped_a_dec}
    for blocked_id in ("mem_agent_str", "mem_sess_str", "mem_proj_empty", "mem_bad_json", "mem_non_map"):
        assert scoped_a_reasons[blocked_id] == ("rejected", "scope_denied")

    # 3. Cross-project reader is denied mem_proj_str as well as malformed rows.
    reader_b = ReadContext(project_id="proj-b")
    scoped_b_acc, scoped_b_dec = fetch_bounded_complements(
        anchors,
        reader=reader_b,
        provider=PgBoundedComplementProvider(_FakePg(), reader=reader_b),
        max_hops=1,
        max_complements=10,
    )
    assert [c.source_id for c in scoped_b_acc] == ["mem_global_str"]
    scoped_b_reasons = {d["source_id"]: (d["status"], d["reason"]) for d in scoped_b_dec}
    assert scoped_b_reasons["mem_proj_str"] == ("rejected", "scope_denied")
    assert scoped_b_reasons["mem_bad_json"] == ("rejected", "scope_denied")
    assert scoped_b_reasons["mem_non_map"] == ("rejected", "scope_denied")


def test_pg_bounded_complement_provider_propagates_deadline_exceeded_and_releases_lease():
    from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
    from v3core.evidence_selection import PgBoundedComplementProvider

    events: list[str] = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            events.append("execute")
            raise PrefetchDeadlineExceeded("cursor timed out")

    class _FakeConn:
        autocommit = False

        def cursor(self):
            return _FakeCursor()

        def rollback(self):
            events.append("rollback")

    class _FakeLease:
        def __init__(self):
            self.connection = _FakeConn()

        def __enter__(self):
            events.append("lease_enter")
            return self

        def __exit__(self, *args):
            events.append("lease_exit")
            return False

    class _FakePool:
        def lease(self, timeout=None, *, deadline=None):
            events.append(f"pool_lease:{timeout}:{deadline is not None}")
            return _FakeLease()

    class _FakeStore:
        def __init__(self):
            self._pool = _FakePool()

        @property
        def pool(self):
            return self._pool

    store = _FakeStore()
    dl = PrefetchDeadline(budget_s=5.0)
    provider = PgBoundedComplementProvider(store, deadline=dl)
    anchors = [SimpleNamespace(source_id="qa_42", kind="qa")]

    with pytest.raises(PrefetchDeadlineExceeded, match="cursor timed out"):
        provider.fetch_for_anchors(anchors)

    assert events == [
        "pool_lease:2.0:True",
        "lease_enter",
        "execute",
        "rollback",
        "lease_exit",
    ]


def test_pg_bounded_complement_provider_aborts_immediately_on_expired_deadline():
    from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
    from v3core.evidence_selection import PgBoundedComplementProvider

    touched = {"pool": False, "store_lease": False, "connect": False}

    class _NeverTouchPool:
        def lease(self, *args, **kwargs):
            touched["pool"] = True
            raise AssertionError("pool.lease must not be called on expired deadline")

    class _NeverTouchStore:
        pool = _NeverTouchPool()

        def lease(self, *args, **kwargs):
            touched["store_lease"] = True
            raise AssertionError("store.lease must not be called on expired deadline")

        def _connect(self):
            touched["connect"] = True
            raise AssertionError("_connect must not be called on expired deadline")

    anchors = [SimpleNamespace(source_id="mem_1", kind="active_memory")]

    expired_dl = PrefetchDeadline(deadline=time.monotonic() - 1.0)
    provider = PgBoundedComplementProvider(_NeverTouchStore(), deadline=expired_dl)
    with pytest.raises(PrefetchDeadlineExceeded):
        provider.fetch_for_anchors(anchors)

    # Raw monotonic float deadline is also coerced and enforced.
    provider_float = PgBoundedComplementProvider(
        _NeverTouchStore(), deadline=time.monotonic() - 1.0
    )
    with pytest.raises(PrefetchDeadlineExceeded):
        provider_float.fetch_for_anchors(anchors)

    assert touched == {"pool": False, "store_lease": False, "connect": False}


def test_pg_bounded_complement_provider_routes_through_pool_lease_without_mutating_store():
    from v3core._deadline import DeadlinePoolView, PrefetchDeadline
    from v3core.evidence_selection import PgBoundedComplementProvider

    seen_calls: list[tuple[float | None, object]] = []
    released = {"count": 0}

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            return None

        def fetchone(self):
            return (None, None)

    class _FakeConn:
        autocommit = True

        def cursor(self):
            return _FakeCursor()

    class _FakeLease:
        def __init__(self):
            self.connection = _FakeConn()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            released["count"] += 1
            return False

    class _FakePool:
        def lease(self, timeout=None, *, deadline=None):
            seen_calls.append((timeout, deadline))
            return _FakeLease()

    class _FakeStore:
        def __init__(self):
            self._pool = _FakePool()

        @property
        def pool(self):
            return self._pool

        def lease(self, *args, **kwargs):
            raise AssertionError("pg.lease should not be called when pg.pool.lease exists")

    store = _FakeStore()
    orig_pool = store._pool
    dl = PrefetchDeadline(budget_s=5.0)
    provider = PgBoundedComplementProvider(store, deadline=dl)

    out = provider.fetch_for_anchors([SimpleNamespace(source_id="qa_7", kind="qa")])
    assert out == []
    assert seen_calls == [(2.0, dl)]
    assert released["count"] == 1
    assert store._pool is orig_pool
    assert not isinstance(store.pool, DeadlinePoolView)


def test_pg_bounded_complement_provider_translates_statement_timeout_and_releases_lease():
    from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
    from v3core.evidence_selection import PgBoundedComplementProvider

    class _FakeQueryCanceled(Exception):
        pgcode = "57014"

    events: list[str] = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            raise _FakeQueryCanceled("canceling statement due to statement timeout")

    class _FakeConn:
        autocommit = False

        def cursor(self):
            return _FakeCursor()

        def rollback(self):
            events.append("rollback")

    class _FakeLease:
        def __init__(self):
            self.connection = _FakeConn()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append("lease_exit")
            return False

    class _FakePool:
        def lease(self, timeout=None, *, deadline=None):
            return _FakeLease()

    store = SimpleNamespace(pool=_FakePool())
    anchors = [SimpleNamespace(source_id="mem_9", kind="active_memory")]

    dl = PrefetchDeadline(budget_s=5.0)
    with pytest.raises(PrefetchDeadlineExceeded) as exc_info:
        PgBoundedComplementProvider(store, deadline=dl).fetch_for_anchors(anchors)
    assert isinstance(exc_info.value.__cause__, _FakeQueryCanceled)
    assert events == ["rollback", "lease_exit"]

    # Without a deadline, SQL errors keep fail-open [] behavior.
    events.clear()
    assert PgBoundedComplementProvider(store).fetch_for_anchors(anchors) == []
    assert events == ["rollback", "lease_exit"]


def test_pg_bounded_complement_provider_fail_open_on_non_deadline_error_and_legacy_lease():
    from v3core._deadline import PrefetchDeadline
    from v3core.evidence_selection import PgBoundedComplementProvider

    events: list[str] = []

    class _FakeCursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql, params=None):
            raise RuntimeError("transient sql error")

    class _FakeConn:
        autocommit = False

        def cursor(self):
            return _FakeCursor()

        def rollback(self):
            events.append("rollback")

    class _LegacyLease:
        def __init__(self):
            self.connection = _FakeConn()

        def close(self):
            events.append("lease_close")

    class _LegacyStore:
        # Legacy fake whose lease() accepts neither deadline nor timeout.
        def lease(self):
            events.append("legacy_lease")
            return _LegacyLease()

    dl = PrefetchDeadline(budget_s=5.0)
    provider = PgBoundedComplementProvider(_LegacyStore(), deadline=dl)
    out = provider.fetch_for_anchors([SimpleNamespace(source_id="qa_12", kind="qa")])
    assert out == []
    assert events == ["legacy_lease", "rollback", "lease_close"]


def test_recall_pool_m2_bounded_complement_forwards_deadline_and_propagates_exceeded():
    from v3core import recall_pool as rp
    from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded

    pool_touched = {"called": False}

    class _FakePool:
        def lease(self, timeout=None, *, deadline=None):
            pool_touched["called"] = True
            raise AssertionError("should abort before leasing on expired deadline")

    hit = RecallHit(
        source_id="qa_100",
        title="anchor",
        content_preview="anchor",
        content="anchor content",
        kind="qa",
        rrf_score=0.9,
    )
    expired = PrefetchDeadline(deadline=time.monotonic() - 1.0)
    state = SimpleNamespace(
        query="anchor",
        pg=SimpleNamespace(pool=_FakePool()),
        config={"prefetch": {"m2_bounded_complement": True}},
        read_context=None,
        deadline=expired,
        rerank_top_n=10,
        rerank_cfg={},
        limit=5,
        injection_passages=None,
        trace=None,
        meta={},
        timings={},
        hits={hit.source_id: hit},
        scored=[hit],
        demoted_sids=set(),
        tv2_guard_info={},
        t_fus0=0.0,
        top_explicit_passage_id=None,
        pg_fail=False,
    )

    with pytest.raises(PrefetchDeadlineExceeded):
        rp._rerank_select_and_enrich(state)
    assert pool_touched["called"] is False
