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
