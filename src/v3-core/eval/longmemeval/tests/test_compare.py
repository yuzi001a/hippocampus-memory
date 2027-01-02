# -*- coding: utf-8 -*-
"""Unit tests for the offline LongMemEval regression comparator and pinned synthetic baseline."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from eval.longmemeval import (
    ABILITIES,
    SYNTHETIC_CI_FIXTURE_SHA256,
)
from eval.longmemeval.cli import main as lme_main
from eval.longmemeval.compare import (
    COMPARE_SCHEMA_VERSION,
    IncompatibleLongMemEvalRuns,
    compare_longmemeval_dicts,
    compare_longmemeval_runs,
    main as compare_main,
    report_to_dict,
    report_to_json,
)

_BASELINE_DIR = Path(__file__).resolve().parents[1] / "baselines" / "synthetic"


def _sample_run(
    *,
    source_sha256: str = "a" * 64,
    split: str = "all",
    q2_label: str = "PASS",
    q2_status: str = "ok",
    pass_rate: float = 1.0,
    pass_count: int = 2,
    recall_at_5: float = 1.0,
    recall_at_10: float = 1.0,
    mrr: float = 1.0,
    ndcg_at_10: float = 1.0,
    stale_rate: float = 0.0,
    abs_prec: float = 1.0,
    p95_ms: float = 10.0,
) -> tuple[dict, dict]:
    results = {
        "version": "longmemeval-v1",
        "split": split,
        "source_sha256": source_sha256,
        "cases": [
            {
                "question_id": "q1",
                "question_type": "single-session-user",
                "ability": "single_session_extraction",
                "gold_session_ids": ["s1"],
                "stale_session_ids": [],
                "is_abstention": False,
                "ranked_session_ids": ["s1"],
                "selected_session_ids": ["s1"],
                "context_block_length": 100,
                "trace_id": "t1",
                "elapsed_ms": 5.0,
                "status": "ok",
                "failure_label": "PASS",
                "error": "",
            },
            {
                "question_id": "q2",
                "question_type": "knowledge-update",
                "ability": "knowledge_updates",
                "gold_session_ids": ["s2_new"],
                "stale_session_ids": ["s2_old"],
                "is_abstention": False,
                "ranked_session_ids": ["s2_new"] if q2_label == "PASS" else ["s2_old"],
                "selected_session_ids": ["s2_new"] if q2_label == "PASS" else ["s2_old"],
                "context_block_length": 100,
                "trace_id": "t2",
                "elapsed_ms": p95_ms,
                "status": q2_status,
                "failure_label": q2_label,
                "error": "" if q2_status == "ok" else "RuntimeError",
            },
        ],
    }
    summary = {
        "version": "longmemeval-v1",
        "timestamp_utc": "2027-01-02T00:00:00Z",
        "source_kind": "synthetic_ci_fixture",
        "source_sha256": source_sha256,
        "split": split,
        "limit": 10,
        "metrics": {
            "split": split,
            "question_count": 2,
            "pass_count": pass_count,
            "pass_rate": pass_rate,
            "recall_at_5": recall_at_5,
            "recall_at_10": recall_at_10,
            "hit_at_5": recall_at_5,
            "hit_at_10": recall_at_10,
            "mrr": mrr,
            "ndcg_at_10": ndcg_at_10,
            "stale_fact_leakage_rate": stale_rate,
            "abstention_precision": abs_prec,
            "median_latency_ms": 5.0,
            "p95_latency_ms": p95_ms,
            "per_label_count": {"PASS": pass_count},
            "per_ability": {
                "single_session_extraction": {
                    "count": 1,
                    "pass_count": 1,
                    "pass_rate": 1.0,
                    "recall_at_5": 1.0,
                    "recall_at_10": 1.0,
                    "mrr": 1.0,
                    "ndcg_at_10": 1.0,
                },
                "knowledge_updates": {
                    "count": 1,
                    "pass_count": 1 if q2_label == "PASS" else 0,
                    "pass_rate": 1.0 if q2_label == "PASS" else 0.0,
                    "recall_at_5": recall_at_5,
                    "recall_at_10": recall_at_10,
                    "mrr": mrr,
                    "ndcg_at_10": ndcg_at_10,
                },
            },
        },
    }
    return results, summary


def _write_run(directory: Path, results: dict, summary: dict) -> tuple[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    res_p = directory / "results.json"
    sum_p = directory / "summary.json"
    res_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return str(res_p), str(sum_p)


class TestLongMemEvalCompareValidation:
    def test_missing_file_raises_incompatible(self, tmp_path: Path) -> None:
        with pytest.raises(IncompatibleLongMemEvalRuns, match="not found"):
            compare_longmemeval_runs(
                str(tmp_path / "missing_results.json"),
                str(tmp_path / "missing_summary.json"),
                str(tmp_path / "missing_results.json"),
                str(tmp_path / "missing_summary.json"),
            )

    def test_source_sha256_mismatch_raises_incompatible(self) -> None:
        b_res, b_sum = _sample_run(source_sha256="a" * 64)
        c_res, c_sum = _sample_run(source_sha256="b" * 64)
        with pytest.raises(IncompatibleLongMemEvalRuns, match="source_sha256 mismatch"):
            compare_longmemeval_dicts(b_res, b_sum, c_res, c_sum)

    def test_internal_sha256_mismatch_raises_incompatible(self) -> None:
        b_res, b_sum = _sample_run(source_sha256="a" * 64)
        c_res, c_sum = _sample_run(source_sha256="a" * 64)
        c_res["source_sha256"] = "c" * 64
        with pytest.raises(IncompatibleLongMemEvalRuns, match="mismatched source_sha256"):
            compare_longmemeval_dicts(b_res, b_sum, c_res, c_sum)

    def test_question_id_mismatch_raises_incompatible(self) -> None:
        b_res, b_sum = _sample_run()
        c_res, c_sum = _sample_run()
        c_res["cases"][1]["question_id"] = "q_different"
        with pytest.raises(IncompatibleLongMemEvalRuns, match="question_id set mismatch"):
            compare_longmemeval_dicts(b_res, b_sum, c_res, c_sum)

    def test_split_mismatch_raises_incompatible(self) -> None:
        b_res, b_sum = _sample_run(split="dev")
        c_res, c_sum = _sample_run(split="heldout")
        with pytest.raises(IncompatibleLongMemEvalRuns, match="split mismatch"):
            compare_longmemeval_dicts(b_res, b_sum, c_res, c_sum)

    def test_missing_metric_key_raises_incompatible(self) -> None:
        b_res, b_sum = _sample_run()
        c_res, c_sum = _sample_run()
        del c_sum["metrics"]["ndcg_at_10"]
        with pytest.raises(IncompatibleLongMemEvalRuns, match="missing required keys"):
            compare_longmemeval_dicts(b_res, b_sum, c_res, c_sum)

    def test_case_count_mismatch_raises_incompatible(self) -> None:
        b_res, b_sum = _sample_run()
        c_res, c_sum = _sample_run()
        c_res["cases"] = c_res["cases"][:1]
        with pytest.raises(IncompatibleLongMemEvalRuns, match="question_count"):
            compare_longmemeval_dicts(b_res, b_sum, c_res, c_sum)


class TestLongMemEvalCompareDeltasAndVerdicts:
    def test_unchanged_ignores_latency_jitter(self) -> None:
        b_res, b_sum = _sample_run(p95_ms=10.0)
        c_res, c_sum = _sample_run(p95_ms=42.5)
        report = compare_longmemeval_dicts(b_res, b_sum, c_res, c_sum)
        assert report.schema_version == COMPARE_SCHEMA_VERSION
        assert report.verdict == "unchanged"
        assert report.pass_rate_delta == 0.0
        assert report.mrr_delta == 0.0
        assert report.regressed_questions == []
        assert report.improved_questions == []
        assert report.p95_latency_ms_delta == pytest.approx(32.5)

    def test_question_regression_detected(self) -> None:
        b_res, b_sum = _sample_run()
        c_res, c_sum = _sample_run(
            q2_label="STALE_FACT_LEAKED",
            pass_rate=0.5,
            pass_count=1,
            stale_rate=1.0,
        )
        report = compare_longmemeval_dicts(b_res, b_sum, c_res, c_sum)
        assert report.verdict == "regressed"
        assert report.pass_rate_delta == pytest.approx(-0.5)
        assert report.stale_fact_leakage_rate_delta == pytest.approx(1.0)
        assert report.regressed_questions == ["q2"]
        assert len(report.label_changes) == 1
        assert report.label_changes[0].direction == "regressed"

        # JSON round-trip must be finite and valid.
        parsed = json.loads(report_to_json(report))
        assert parsed == report_to_dict(report)

    def test_question_improvement_detected(self) -> None:
        b_res, b_sum = _sample_run(
            q2_label="NOT_RETRIEVED",
            pass_rate=0.5,
            pass_count=1,
            recall_at_5=0.5,
        )
        c_res, c_sum = _sample_run()
        report = compare_longmemeval_dicts(b_res, b_sum, c_res, c_sum)
        assert report.verdict == "improved"
        assert report.improved_questions == ["q2"]
        assert report.pass_rate_delta == pytest.approx(0.5)


class TestLongMemEvalCompareCLIAndBaselineParity:
    def test_cli_unchanged_regressed_and_sha_mismatch(self, tmp_path: Path) -> None:
        b_res, b_sum = _sample_run()
        b_res_p, b_sum_p = _write_run(tmp_path / "base", b_res, b_sum)
        c_ok_res_p, c_ok_sum_p = _write_run(tmp_path / "cand_ok", b_res, b_sum)

        out_ok = tmp_path / "delta_ok.json"
        rc_ok = compare_main([
            "--base-results", b_res_p,
            "--base-summary", b_sum_p,
            "--cand-results", c_ok_res_p,
            "--cand-summary", c_ok_sum_p,
            "--out-json", str(out_ok),
            "--fail-on-regression",
        ])
        assert rc_ok == 0
        assert json.loads(out_ok.read_text(encoding="utf-8"))["verdict"] == "unchanged"

        # Regression -> exit 3 and writes JSON delta file
        c_reg_res, c_reg_sum = _sample_run(
            q2_label="NOT_RETRIEVED",
            pass_rate=0.5,
            pass_count=1,
        )
        c_reg_res_p, c_reg_sum_p = _write_run(tmp_path / "cand_reg", c_reg_res, c_reg_sum)
        out_reg = tmp_path / "delta_reg.json"
        rc_reg = compare_main([
            "--base-results", b_res_p,
            "--base-summary", b_sum_p,
            "--cand-results", c_reg_res_p,
            "--cand-summary", c_reg_sum_p,
            "--out-json", str(out_reg),
            "--fail-on-regression",
        ])
        assert rc_reg == 3
        reg_payload = json.loads(out_reg.read_text(encoding="utf-8"))
        assert reg_payload["verdict"] == "regressed"
        assert reg_payload["regressed_questions"] == ["q2"]

        # SHA-256 mismatch -> exit 2
        c_sha_res, c_sha_sum = _sample_run(source_sha256="f" * 64)
        c_sha_res_p, c_sha_sum_p = _write_run(tmp_path / "cand_sha", c_sha_res, c_sha_sum)
        rc_sha = compare_main([
            "--base-results", b_res_p,
            "--base-summary", b_sum_p,
            "--cand-results", c_sha_res_p,
            "--cand-summary", c_sha_sum_p,
            "--fail-on-regression",
        ])
        assert rc_sha == 2

    def test_pinned_synthetic_baseline_schema_and_live_parity(self, tmp_path: Path) -> None:
        base_results_p = _BASELINE_DIR / "results.json"
        base_summary_p = _BASELINE_DIR / "summary.json"
        assert base_results_p.is_file(), f"Missing baseline results: {base_results_p}"
        assert base_summary_p.is_file(), f"Missing baseline summary: {base_summary_p}"

        summary = json.loads(base_summary_p.read_text(encoding="utf-8"))
        assert summary["source_sha256"] == SYNTHETIC_CI_FIXTURE_SHA256
        assert summary["split"] == "all"
        metrics = summary["metrics"]
        assert metrics["question_count"] == 15
        assert metrics["pass_count"] == 15
        assert metrics["pass_rate"] == pytest.approx(1.0)
        assert set(metrics["per_ability"].keys()) == set(ABILITIES)

        cand_dir = tmp_path / "cand"
        assert lme_main(["--fixture", "synthetic", "--out-dir", str(cand_dir)]) == 0

        delta_path = tmp_path / "delta.json"
        rc = compare_main([
            "--base-results", str(base_results_p),
            "--base-summary", str(base_summary_p),
            "--cand-results", str(cand_dir / "results.json"),
            "--cand-summary", str(cand_dir / "summary.json"),
            "--out-json", str(delta_path),
            "--fail-on-regression",
        ])
        assert rc == 0
        delta = json.loads(delta_path.read_text(encoding="utf-8"))
        assert delta["verdict"] == "unchanged"
        assert delta["pass_rate_delta"] == 0.0
        assert delta["mrr_delta"] == 0.0

        # Mutate one candidate case to verify regression fails with exit code 3
        mut_res = copy.deepcopy(json.loads((cand_dir / "results.json").read_text(encoding="utf-8")))
        mut_sum = copy.deepcopy(json.loads((cand_dir / "summary.json").read_text(encoding="utf-8")))
        mut_res["cases"][0]["failure_label"] = "NOT_RETRIEVED"
        mut_sum["metrics"]["pass_count"] = 14
        mut_sum["metrics"]["pass_rate"] = round(14 / 15, 6)
        mut_res_p, mut_sum_p = _write_run(tmp_path / "mut", mut_res, mut_sum)
        rc_mut = compare_main([
            "--base-results", str(base_results_p),
            "--base-summary", str(base_summary_p),
            "--cand-results", mut_res_p,
            "--cand-summary", mut_sum_p,
            "--fail-on-regression",
        ])
        assert rc_mut == 3
