# -*- coding: utf-8 -*-
"""Offline tests for unified metrics, stratified splits, G5b MRR & bilingual_v1,
LoCoMo V2 ranking_limit=10, and topic_ablation_bench split reporting.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from eval.unified_metrics import (
    UnifiedMetricBlock,
    build_ablation_summary,
    ndcg_at_k,
    p95_latency_ms,
    recall_at_k,
    render_ablation_markdown,
    select_split,
)
from eval.g5b_real_memory_evaluator.metrics import (
    QueryResult,
    ScenarioResult,
    compute_metrics as g5b_compute_metrics,
)
from eval.g5b_real_memory_evaluator.runner import run_scenarios
from eval.g5b_real_memory_evaluator.scenario_schema import Query
from eval.g5b_real_memory_evaluator.run import _scenarios_from_argv, main as g5b_main
from eval.locomo_recall_v2.metrics import compute_metrics as locomo_compute_metrics
from eval.locomo_recall_v2.runner import CaseRecord
from eval.topic_ablation_bench import run_ablation


class TestUnifiedMetricsAndSplits:
    def test_recall_and_ndcg_at_k(self) -> None:
        assert recall_at_k(["a", "b", "c"], ["a", "c"], 5) == pytest.approx(1.0)
        assert recall_at_k(["x", "a", "y"], ["a", "b"], 5) == pytest.approx(0.5)
        assert recall_at_k(["x", "y"], ["a"], 5) == pytest.approx(0.0)
        assert recall_at_k(["x", "a", "b"], ["a", "b"], 1) == pytest.approx(0.0)

        assert ndcg_at_k(["a", "b"], ["a", "b"], 10) == pytest.approx(1.0)
        assert ndcg_at_k(["x", "a"], ["a"], 10) == pytest.approx(1.0 / math.log2(3.0))
        assert ndcg_at_k(["x", "y"], ["a"], 10) == pytest.approx(0.0)

    def test_p95_latency_ms(self) -> None:
        assert p95_latency_ms([]) == 0.0
        assert p95_latency_ms([5.0]) == pytest.approx(5.0)
        vals = [float(i) for i in range(1, 101)]
        assert p95_latency_ms(vals) == pytest.approx(95.05)

    def test_stratified_split_is_deterministic_disjoint_and_balanced(self) -> None:
        items = [
            {"id": f"cat{c}-item{i:02d}", "cat": f"cat{c}"}
            for c in range(3)
            for i in range(10)
        ]
        dev1 = select_split(items, split="dev", id_fn=lambda x: x["id"], stratum_fn=lambda x: x["cat"])
        dev2 = select_split(items, split="dev", id_fn=lambda x: x["id"], stratum_fn=lambda x: x["cat"])
        held = select_split(items, split="heldout", id_fn=lambda x: x["id"], stratum_fn=lambda x: x["cat"])
        all_items = select_split(items, split="all", id_fn=lambda x: x["id"], stratum_fn=lambda x: x["cat"])

        assert dev1 == dev2
        assert len(all_items) == 30
        dev_ids = {x["id"] for x in dev1}
        held_ids = {x["id"] for x in held}
        assert dev_ids.isdisjoint(held_ids)
        assert dev_ids | held_ids == {x["id"] for x in items}
        for c in range(3):
            assert sum(1 for x in dev1 if x["cat"] == f"cat{c}") == 7
            assert sum(1 for x in held if x["cat"] == f"cat{c}") == 3

        with pytest.raises(ValueError):
            select_split(items, split="invalid", id_fn=lambda x: x["id"], stratum_fn=lambda x: x["cat"])

    def test_ablation_summary_schema_and_markdown(self) -> None:
        dev_base = UnifiedMetricBlock(
            item_count=14, recall_at_5=0.70, recall_at_10=0.80, mrr=0.65, ndcg_at_10=0.72,
            stale_fact_leakage_rate=0.10, abstention_precision=0.80, p95_latency_ms=20.0,
        )
        dev_cand = UnifiedMetricBlock(
            item_count=14, recall_at_5=0.80, recall_at_10=0.90, mrr=0.75, ndcg_at_10=0.82,
            stale_fact_leakage_rate=0.05, abstention_precision=0.90, p95_latency_ms=18.0,
        )
        held_base = UnifiedMetricBlock(
            item_count=6, recall_at_5=0.60, recall_at_10=0.75, mrr=0.60, ndcg_at_10=0.68,
            stale_fact_leakage_rate=0.12, abstention_precision=0.75, p95_latency_ms=22.0,
        )
        held_cand = UnifiedMetricBlock(
            item_count=6, recall_at_5=0.72, recall_at_10=0.85, mrr=0.70, ndcg_at_10=0.78,
            stale_fact_leakage_rate=0.04, abstention_precision=0.85, p95_latency_ms=19.0,
        )
        summary = build_ablation_summary(
            suite="test_bench",
            baseline_label="base",
            candidate_label="cand",
            dev_baseline=dev_base,
            dev_candidate=dev_cand,
            heldout_baseline=held_base,
            heldout_candidate=held_cand,
        )
        d = summary.to_dict()
        assert "dev" in d and "heldout" in d
        assert d["dev"]["deltas"]["recall_at_5"] == pytest.approx(0.10)
        assert d["heldout"]["deltas"]["stale_fact_leakage_rate"] == pytest.approx(-0.08)
        md = render_ablation_markdown(summary)
        assert "test_bench" in md
        assert "dev" in md.lower()
        assert "heldout" in md.lower()


class TestG5bMRRFixAndBilingualCorpus:
    def test_g5b_mrr_denominator_penalizes_missed_queries(self) -> None:
        # 2 queries with must_recall: one hits at rank 1 (RR=1.0), one misses completely (RR=0.0).
        # True MRR must be 0.5, NOT 1.0 (which the old rr_count denominator produced).
        q1 = Query(query_id="Q1", text="alpha", must_recall=["F1"])
        q2 = Query(query_id="Q1", text="beta", must_recall=["F2"])
        qr1 = QueryResult(
            query_id="Q1",
            text="alpha",
            expected_lane="hybrid",
            actual_lane="hybrid",
            returned_memory_ids=["F1", "F9"],
            must_recall_hit_ranks=[1],
            elapsed_ms=2.0,
            failure_label="PASS",
        )
        qr2 = QueryResult(
            query_id="Q1",
            text="beta",
            expected_lane="hybrid",
            actual_lane="hybrid",
            returned_memory_ids=["F9"],
            must_recall_hit_ranks=[],
            elapsed_ms=3.0,
            failure_label="NOT_RETRIEVED",
        )
        results = [
            ScenarioResult(
                scenario_id="S-1",
                category="FACT_RECALL",
                passed=True,
                pipeline_status="PASS",
                failure_label="PASS",
                unsupported=False,
                per_query=[qr1],
                elapsed_ms=2.0,
            ),
            ScenarioResult(
                scenario_id="S-2",
                category="FACT_RECALL",
                passed=False,
                pipeline_status="FAIL",
                failure_label="NOT_RETRIEVED",
                unsupported=False,
                per_query=[qr2],
                elapsed_ms=3.0,
            ),
        ]
        report = g5b_compute_metrics(
            results,
            query_records_by_scenario={"S-1": [(q1, qr1)], "S-2": [(q2, qr2)]},
        )
        assert report.mrr == pytest.approx(0.5)
        assert report.recall_at_5 == pytest.approx(0.5)
        assert report.recall_at_10 == pytest.approx(0.5)
        assert report.ndcg_at_10 == pytest.approx(0.5)

    def test_bilingual_v1_corpus_runs_end_to_end_with_splits(self, tmp_path: Path) -> None:
        scenarios, label = _scenarios_from_argv(["--corpus", "bilingual_v1"])
        assert label == "scenarios_bilingual_v1"
        assert len(scenarios) == 20
        assert any(s.sessions or s.topics for s in scenarios)
        assert any(any(q.expect_empty_recall for q in s.queries) for s in scenarios)
        assert any(any(q.must_not_recall for q in s.queries) for s in scenarios)

        results, query_records = run_scenarios(scenarios, lane="a")
        report = g5b_compute_metrics(results, query_records_by_scenario=query_records)
        assert len(results) == 20
        assert report.recall_at_5 > 0.7
        assert report.recall_at_10 > 0.7
        assert report.ndcg_at_10 > 0.7
        assert report.mrr > 0.6

        out_dev = tmp_path / "bilingual_dev"
        out_held = tmp_path / "bilingual_held"
        rc_dev = g5b_main(["--corpus", "bilingual_v1", "--split", "dev", "--out-dir", str(out_dev)])
        rc_held = g5b_main(["--corpus", "bilingual_v1", "--split", "heldout", "--out-dir", str(out_held)])
        assert rc_dev == 0
        assert rc_held == 0
        sum_dev = json.loads((out_dev / "summary.json").read_text(encoding="utf-8"))
        sum_held = json.loads((out_held / "summary.json").read_text(encoding="utf-8"))
        assert sum_dev["metrics"]["scenario_count"] + sum_held["metrics"]["scenario_count"] == 20
        assert sum_dev["split"] == "dev"
        assert sum_held["split"] == "heldout"
        assert "ndcg_at_10" in sum_dev["metrics"]
        assert "stale_fact_leakage_rate" in sum_dev["metrics"]
        assert "abstention_precision" in sum_dev["metrics"]

    def test_v1_default_corpus_unchanged(self) -> None:
        s_default, lbl_default = _scenarios_from_argv([])
        assert lbl_default == "scenarios_v1"
        assert len(s_default) == 40
        s_v2, _ = _scenarios_from_argv(["--corpus", "v2"])
        assert len(s_v2) == 86
        s_gold, _ = _scenarios_from_argv(["--corpus", "gold"])
        assert len(s_gold) == 25


class TestLoCoMoV2RankingLimit10:
    def _make_record(
        self,
        case_id: str,
        category: str,
        ranked: tuple[str, ...],
        gold: tuple[str, ...],
        elapsed_ms: float = 5.0,
    ) -> CaseRecord:
        return CaseRecord(
            case_id=case_id,
            sample_id="s1",
            query_idx=0,
            category=category,
            question="q",
            answer="a",
            gold_evidence_dia_ids=gold,
            gold_source_ids=gold,
            unmapped_dia_ids=(),
            unresolved_evidence=(),
            context_block_length=10,
            trace_id="t1",
            ranked_source_ids=ranked,
            selected_source_ids=ranked[:5],
            candidate_source_ids=ranked,
            injected_source_ids=ranked[:5],
            lane_summaries=(),
            injection_summary=None,
            drop_summary={},
            elapsed_ms=elapsed_ms,
        )

    def test_ranking_limit_5_keeps_recall_at_10_and_ndcg_at_10_na(self) -> None:
        rec = self._make_record("s1|0", "1", ("a", "b", "c", "d", "e", "g"), ("g",))
        snap = locomo_compute_metrics([rec], hit_at_k_limit=5, ranking_limit=5)
        assert snap.recall_at_5_status == "ok"
        assert snap.recall_at_5 == pytest.approx(0.0)
        assert snap.recall_at_10_status == "n_a"
        assert math.isnan(snap.recall_at_10)
        assert snap.ndcg_at_10_status == "n_a"
        assert math.isnan(snap.ndcg_at_10)
        d = snap.to_dict()
        assert d["recall_at_10"] is None
        assert d["ndcg_at_10"] is None
        json.dumps(d, allow_nan=False)

    def test_ranking_limit_10_computes_recall_at_10_ndcg_at_10_and_abstention(self) -> None:
        rec_hit_at_7 = self._make_record(
            "s1|0", "1", ("d1", "d2", "d3", "d4", "d5", "d6", "g1"), ("g1",), elapsed_ms=10.0
        )
        rec_abs_clean = self._make_record("s1|1", "5", (), (), elapsed_ms=20.0)
        rec_abs_fp = self._make_record("s1|2", "5", ("d1",), (), elapsed_ms=30.0)
        snap = locomo_compute_metrics(
            [rec_hit_at_7, rec_abs_clean, rec_abs_fp],
            hit_at_k_limit=10,
            ranking_limit=10,
        )
        assert snap.recall_at_5_status == "ok"
        assert snap.recall_at_10_status == "ok"
        assert snap.ndcg_at_10_status == "ok"
        assert snap.recall_at_10 == pytest.approx(1.0)
        assert snap.ndcg_at_10 == pytest.approx(1.0 / math.log2(8.0))
        assert snap.abstention_precision == pytest.approx(0.5)
        assert snap.p95_latency_ms >= 20.0
        d = snap.to_dict()
        assert d["recall_at_10"] == pytest.approx(1.0)
        assert d["ndcg_at_10"] == pytest.approx(1.0 / math.log2(8.0))
        json.dumps(d, allow_nan=False)


class TestTopicAblationBenchSplits:
    def test_topic_ablation_bench_dev_and_heldout_splits(self) -> None:
        res_all = run_ablation(split="all")
        res_dev = run_ablation(split="dev")
        res_held = run_ablation(split="heldout")
        assert res_dev["split"] == "dev"
        assert res_held["split"] == "heldout"
        assert res_dev["scenario_count"] + res_held["scenario_count"] == res_all["scenario_count"]
        assert res_dev["scenario_count"] > 0
        assert res_held["scenario_count"] > 0
        first_profile = next(iter(res_dev["profiles"].values()))
        assert "p95_latency_ms" in first_profile
