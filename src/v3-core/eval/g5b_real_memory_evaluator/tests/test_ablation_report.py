# -*- coding: utf-8 -*-
"""Unit tests for eval.ablation_report CLI and G5b pinned baseline schema parity."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from eval.ablation_report import main as ablation_main
from eval.g5b_real_memory_evaluator.compare import main as g5b_compare_main
from eval.g5b_real_memory_evaluator.run import main as g5b_run_main
from eval.unified_metrics import ABLATION_SCHEMA_VERSION, UNIFIED_METRIC_KEYS

_G5B_BASELINES_DIR = Path(__file__).resolve().parents[1] / "baselines"

_REQUIRED_UNIFIED_KEYS = (
    "recall_at_5",
    "recall_at_10",
    "mrr",
    "ndcg_at_10",
    "stale_fact_leakage_rate",
    "abstention_precision",
    "p95_latency_ms",
)


class TestG5bBaselineSchemaParity:
    def test_lane_a_v2_baseline_has_unified_metrics_and_current_mrr(self) -> None:
        base_dir = _G5B_BASELINES_DIR / "lane_a_v2"
        summary = json.loads((base_dir / "summary.json").read_text(encoding="utf-8"))
        results = json.loads((base_dir / "results.json").read_text(encoding="utf-8"))

        assert summary["lane"] == "a"
        assert summary["split"] == "all"
        metrics = summary["metrics"]
        assert metrics["scenario_count"] == 86
        assert len(results["scenarios"]) == 86
        assert metrics["pass_count"] == 51
        assert metrics["mrr"] == pytest.approx(0.573170731707317, abs=1e-4)
        for key in _REQUIRED_UNIFIED_KEYS:
            assert key in metrics, f"lane_a_v2 baseline missing unified metric {key!r}"

    def test_lane_a_bilingual_v1_baseline_schema_and_regression_gate(
        self, tmp_path: Path
    ) -> None:
        base_dir = _G5B_BASELINES_DIR / "lane_a_bilingual_v1"
        base_summary_p = base_dir / "summary.json"
        base_results_p = base_dir / "results.json"
        assert base_summary_p.is_file()
        assert base_results_p.is_file()

        summary = json.loads(base_summary_p.read_text(encoding="utf-8"))
        results = json.loads(base_results_p.read_text(encoding="utf-8"))
        assert summary["source"] == "scenarios_bilingual_v1"
        assert summary["lane"] == "a"
        assert summary["split"] == "all"
        metrics = summary["metrics"]
        assert metrics["scenario_count"] == 20
        assert len(results["scenarios"]) == 20
        assert metrics["pass_count"] == 18
        assert metrics["scenario_pass_rate"] == pytest.approx(0.9)
        for key in _REQUIRED_UNIFIED_KEYS:
            assert key in metrics, f"lane_a_bilingual_v1 baseline missing unified metric {key!r}"

        # Unchanged live run exits 0 with verdict=unchanged
        cand_dir = tmp_path / "bilingual_cand"
        assert g5b_run_main([
            "--corpus", "bilingual_v1",
            "--lane", "a",
            "--out-dir", str(cand_dir),
        ]) == 0
        delta_p = tmp_path / "bilingual_delta.json"
        rc = g5b_compare_main([
            "--base-results", str(base_results_p),
            "--base-summary", str(base_summary_p),
            "--cand-results", str(cand_dir / "results.json"),
            "--cand-summary", str(cand_dir / "summary.json"),
            "--out-json", str(delta_p),
            "--fail-on-regression",
        ])
        assert rc == 0
        delta = json.loads(delta_p.read_text(encoding="utf-8"))
        assert delta["verdict"] == "unchanged"
        assert delta["pass_rate_delta"] == 0.0
        assert delta["mrr_delta"] == 0.0

        # Mutate one passing scenario to FAIL -> compare --fail-on-regression exits 3
        mut_res = copy.deepcopy(json.loads((cand_dir / "results.json").read_text(encoding="utf-8")))
        mut_sum = copy.deepcopy(json.loads((cand_dir / "summary.json").read_text(encoding="utf-8")))
        for scen in mut_res["scenarios"]:
            if scen["passed"]:
                scen["passed"] = False
                scen["pipeline_status"] = "FAIL"
                scen["failure_label"] = "NOT_RETRIEVED"
                break
        mut_sum["metrics"]["pass_count"] -= 1
        mut_sum["metrics"]["fail_count"] += 1
        mut_sum["metrics"]["scenario_pass_rate"] = mut_sum["metrics"]["pass_count"] / 20.0
        mut_dir = tmp_path / "bilingual_reg"
        mut_dir.mkdir()
        (mut_dir / "results.json").write_text(json.dumps(mut_res), encoding="utf-8")
        (mut_dir / "summary.json").write_text(json.dumps(mut_sum), encoding="utf-8")
        rc_reg = g5b_compare_main([
            "--base-results", str(base_results_p),
            "--base-summary", str(base_summary_p),
            "--cand-results", str(mut_dir / "results.json"),
            "--cand-summary", str(mut_dir / "summary.json"),
            "--fail-on-regression",
        ])
        assert rc_reg == 3


class TestAblationReportCLI:
    def test_live_g5b_bilingual_v1_outputs_json_and_markdown(self, tmp_path: Path) -> None:
        out_json = tmp_path / "g5b_ablation.json"
        out_md = tmp_path / "g5b_ablation.md"
        rc = ablation_main([
            "--suite", "g5b",
            "--corpus", "bilingual_v1",
            "--baseline-label", "main",
            "--candidate-label", "pr",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ])
        assert rc == 0

        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["schema_version"] == ABLATION_SCHEMA_VERSION
        assert payload["suite"] == "g5b:bilingual_v1"
        assert payload["baseline_label"] == "main"
        assert payload["candidate_label"] == "pr"
        assert payload["dev"]["baseline"]["item_count"] == 10
        assert payload["heldout"]["baseline"]["item_count"] == 10
        for key in UNIFIED_METRIC_KEYS + ("pass_rate",):
            assert payload["dev"]["deltas"][key] == 0.0
            assert payload["heldout"]["deltas"][key] == 0.0

        md = out_md.read_text(encoding="utf-8")
        assert "g5b:bilingual_v1" in md
        assert "Dev Base" in md
        assert "Heldout Delta" in md
        assert "`mrr`" in md

    def test_live_longmemeval_synthetic_outputs_json_and_markdown(self, tmp_path: Path) -> None:
        out_json = tmp_path / "lme_ablation.json"
        out_md = tmp_path / "lme_ablation.md"
        rc = ablation_main([
            "--suite", "longmemeval",
            "--fixture", "synthetic",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ])
        assert rc == 0

        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["schema_version"] == ABLATION_SCHEMA_VERSION
        assert payload["suite"] == "longmemeval:synthetic"
        assert payload["dev"]["baseline"]["item_count"] == 10
        assert payload["heldout"]["baseline"]["item_count"] == 5
        assert payload["dev"]["deltas"]["pass_rate"] == 0.0
        assert payload["heldout"]["deltas"]["pass_rate"] == 0.0

        md = out_md.read_text(encoding="utf-8")
        assert "longmemeval:synthetic" in md
        assert "`recall_at_10`" in md

    def test_precomputed_summaries_compute_signed_deltas(self, tmp_path: Path) -> None:
        def _write_summary(name: str, split: str, mrr: float, pass_rate: float) -> str:
            p = tmp_path / f"{name}.json"
            p.write_text(
                json.dumps({
                    "version": "g5b-v1",
                    "split": split,
                    "metrics": {
                        "scenario_count": 10,
                        "scenario_pass_rate": pass_rate,
                        "recall_at_5": 0.8,
                        "recall_at_10": 0.85,
                        "mrr": mrr,
                        "ndcg_at_10": 0.82,
                        "stale_fact_leakage_rate": 0.0,
                        "abstention_precision": 1.0,
                        "p95_latency_ms": 5.0,
                    },
                }),
                encoding="utf-8",
            )
            return str(p)

        b_dev = _write_summary("b_dev", "dev", mrr=0.70, pass_rate=0.80)
        b_held = _write_summary("b_held", "heldout", mrr=0.65, pass_rate=0.70)
        c_dev = _write_summary("c_dev", "dev", mrr=0.85, pass_rate=0.90)
        c_held = _write_summary("c_held", "heldout", mrr=0.60, pass_rate=0.60)

        out_json = tmp_path / "precomp.json"
        out_md = tmp_path / "precomp.md"
        rc = ablation_main([
            "--suite", "g5b",
            "--corpus", "v2",
            "--base-dev-summary", b_dev,
            "--base-heldout-summary", b_held,
            "--cand-dev-summary", c_dev,
            "--cand-heldout-summary", c_held,
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ])
        assert rc == 0
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["dev"]["deltas"]["mrr"] == pytest.approx(0.15)
        assert payload["dev"]["deltas"]["pass_rate"] == pytest.approx(0.10)
        assert payload["heldout"]["deltas"]["mrr"] == pytest.approx(-0.05)
        assert payload["heldout"]["deltas"]["pass_rate"] == pytest.approx(-0.10)

        md = out_md.read_text(encoding="utf-8")
        assert "+0.1500" in md
        assert "-0.0500" in md

    def test_split_mismatch_and_partial_summary_fail_closed(self, tmp_path: Path) -> None:
        dev_summary = tmp_path / "dev.json"
        dev_summary.write_text(
            json.dumps({"split": "dev", "metrics": {"scenario_count": 5}}),
            encoding="utf-8",
        )
        # Partial pair -> exit 2
        rc_partial = ablation_main([
            "--suite", "g5b",
            "--base-dev-summary", str(dev_summary),
        ])
        assert rc_partial == 2

        # Passing a dev summary as heldout -> exit 2
        rc_mismatch = ablation_main([
            "--suite", "g5b",
            "--base-dev-summary", str(dev_summary),
            "--base-heldout-summary", str(dev_summary),
            "--cand-dev-summary", str(dev_summary),
            "--cand-heldout-summary", str(dev_summary),
        ])
        assert rc_mismatch == 2

    def test_external_longmemeval_sha256_verification(self, tmp_path: Path) -> None:
        payload = [
            {
                "question_id": "ext-1",
                "question_type": "single-session-user",
                "question": "What database does auth use?",
                "answer": "PostgreSQL 16",
                "answer_session_ids": ["s1"],
                "haystack_session_ids": ["s1", "s2"],
                "haystack_dates": ["2026-01-01", "2026-01-02"],
                "haystack_sessions": [
                    [{"role": "user", "content": "Auth uses PostgreSQL 16.", "has_answer": True}],
                    [{"role": "user", "content": "Unrelated coffee chat."}],
                ],
            },
            {
                "question_id": "ext-2",
                "question_type": "single-session-user",
                "question": "What cache does billing use?",
                "answer": "Redis 7",
                "answer_session_ids": ["s3"],
                "haystack_session_ids": ["s3", "s4"],
                "haystack_dates": ["2026-01-03", "2026-01-04"],
                "haystack_sessions": [
                    [{"role": "user", "content": "Billing uses Redis 7.", "has_answer": True}],
                    [{"role": "user", "content": "Unrelated weather chat."}],
                ],
            },
        ]
        ds_file = tmp_path / "ext_lme.json"
        raw = json.dumps(payload)
        ds_file.write_text(raw, encoding="utf-8")
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()

        # Wrong SHA fails closed
        rc_bad = ablation_main([
            "--suite", "longmemeval",
            "--dataset", str(ds_file),
            "--expected-sha256", "0" * 64,
        ])
        assert rc_bad == 1

        # Correct SHA succeeds and splits into dev + heldout
        out_json = tmp_path / "ext_abl.json"
        rc_ok = ablation_main([
            "--suite", "longmemeval",
            "--dataset", str(ds_file),
            "--expected-sha256", sha,
            "--out-json", str(out_json),
        ])
        assert rc_ok == 0
        out = json.loads(out_json.read_text(encoding="utf-8"))
        assert out["schema_version"] == ABLATION_SCHEMA_VERSION
        assert out["dev"]["baseline"]["item_count"] + out["heldout"]["baseline"]["item_count"] == 2
