# -*- coding: utf-8 -*-
"""Offline tests for the five-ability LongMemEval recall harness."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from eval.longmemeval import (
    ABILITIES,
    SYNTHETIC_CI_FIXTURE_PATH,
    SYNTHETIC_CI_FIXTURE_SHA256,
    LongMemEvalCaseRecord,
    LongMemEvalManifest,
    LongMemEvalSourceError,
    build_manifest,
    classify_case_failure,
    compute_metrics,
    load_longmemeval,
    run_questions,
    verify_source,
)
from eval.longmemeval.cli import main as lme_main
from eval.unified_metrics import (
    UnifiedMetricBlock,
    build_ablation_summary,
    render_ablation_markdown,
)


class TestManifestAndDataset:
    def test_synthetic_fixture_sha256_matches_pinned_constant(self) -> None:
        digest = verify_source(SYNTHETIC_CI_FIXTURE_PATH, SYNTHETIC_CI_FIXTURE_SHA256)
        assert digest == SYNTHETIC_CI_FIXTURE_SHA256
        assert len(digest) == 64

    def test_synthetic_fixture_covers_all_five_abilities(self) -> None:
        dataset = load_longmemeval(
            SYNTHETIC_CI_FIXTURE_PATH,
            expected_sha256=SYNTHETIC_CI_FIXTURE_SHA256,
        )
        assert len(dataset.questions) == 15
        abilities = {q.ability for q in dataset.questions}
        assert abilities == set(ABILITIES)
        for ability in ABILITIES:
            count = sum(1 for q in dataset.questions if q.ability == ability)
            assert count == 3, f"expected 3 questions for {ability}, got {count}"

    def test_sha256_mismatch_fails_closed(self, tmp_path: Path) -> None:
        bad_file = tmp_path / "lme.json"
        bad_file.write_text("[]", encoding="utf-8")
        with pytest.raises(LongMemEvalSourceError, match="SHA-256 mismatch"):
            verify_source(str(bad_file), "0" * 64)

    def test_missing_file_fails_closed(self, tmp_path: Path) -> None:
        with pytest.raises(LongMemEvalSourceError, match="not found|does not exist"):
            verify_source(str(tmp_path / "nonexistent.json"), "0" * 64)

    def test_invalid_digest_format_fails_closed(self) -> None:
        with pytest.raises(LongMemEvalSourceError, match="64-char"):
            verify_source(SYNTHETIC_CI_FIXTURE_PATH, "not-a-sha256")

    def test_external_loader_normalizes_upstream_longmemeval_shape(self, tmp_path: Path) -> None:
        payload = [
            {
                "question_id": "upstream-1",
                "question_type": "single-session-user",
                "question": "What database does the auth service use?",
                "answer": "PostgreSQL 16",
                "answer_session_ids": ["s-1"],
                "haystack_session_ids": ["s-1", "s-2"],
                "haystack_dates": ["2026-01-01", "2026-01-02"],
                "haystack_sessions": [
                    [
                        {"role": "user", "content": "Our auth service runs on PostgreSQL 16.", "has_answer": True},
                        {"role": "assistant", "content": "Noted."},
                    ],
                    [
                        {"role": "user", "content": "Unrelated lunch chat."},
                    ],
                ],
            },
            {
                "question_id": "upstream-2",
                "question_type": "knowledge-update",
                "question": "What is the current deploy region?",
                "answer": "eu-west-1",
                "answer_session_ids": ["s-new"],
                "stale_session_ids": ["s-old"],
                "haystack_session_ids": ["s-old", "s-new"],
                "haystack_dates": ["2026-01-01", "2026-02-01"],
                "haystack_sessions": [
                    [{"role": "user", "content": "Deploy region is us-east-1."}],
                    [{"role": "user", "content": "Update: deploy region moved to eu-west-1.", "has_answer": True}],
                ],
            },
            {
                "question_id": "upstream-3_abs",
                "question_type": "single-session-user",
                "question": "What is my dog's veterinarian phone number?",
                "answer": "I don't know",
                "answer_session_ids": [],
                "haystack_session_ids": ["s-x"],
                "haystack_dates": ["2026-01-05"],
                "haystack_sessions": [
                    [{"role": "user", "content": "We upgraded nginx to 1.27."}],
                ],
            },
        ]
        f = tmp_path / "upstream_lme.json"
        raw = json.dumps(payload, ensure_ascii=False)
        f.write_text(raw, encoding="utf-8")
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()

        ds = load_longmemeval(str(f), expected_sha256=sha)
        assert len(ds.questions) == 3
        assert ds.questions[0].ability == "single_session_extraction"
        assert ds.questions[0].answer_session_ids == ("s-1",)
        assert ds.questions[1].ability == "knowledge_updates"
        assert ds.questions[1].stale_session_ids == ("s-old",)
        assert ds.questions[2].ability == "abstention"
        assert ds.questions[2].is_abstention is True

    def test_empty_dataset_fails_closed(self, tmp_path: Path) -> None:
        f = tmp_path / "empty.json"
        f.write_text("[]", encoding="utf-8")
        sha = hashlib.sha256(b"[]").hexdigest()
        with pytest.raises(LongMemEvalSourceError, match="empty|zero|non-empty"):
            load_longmemeval(str(f), expected_sha256=sha)

    def test_manifest_roundtrip_and_sanitization(self) -> None:
        ds = load_longmemeval(
            SYNTHETIC_CI_FIXTURE_PATH,
            expected_sha256=SYNTHETIC_CI_FIXTURE_SHA256,
        )
        m = build_manifest(ds, source_kind="synthetic_ci")
        assert isinstance(m, LongMemEvalManifest)
        d = m.to_dict()
        assert d["source"]["sha256"] == SYNTHETIC_CI_FIXTURE_SHA256
        assert d["counts"]["question_count"] == 15
        assert set(d["ability_counts"].keys()) == set(ABILITIES)
        assert "password" not in json.dumps(d).lower()


class TestAdapterMetricsAndFailureTaxonomy:
    def test_run_synthetic_fixture_end_to_end(self) -> None:
        ds = load_longmemeval(
            SYNTHETIC_CI_FIXTURE_PATH,
            expected_sha256=SYNTHETIC_CI_FIXTURE_SHA256,
        )
        records = run_questions(ds.questions, limit=10)
        assert len(records) == 15
        report = compute_metrics(records, split="all")
        assert report.question_count == 15
        assert set(report.per_ability.keys()) == set(ABILITIES)
        assert 0.8 <= report.recall_at_5 <= 1.0
        assert 0.8 <= report.recall_at_10 <= 1.0
        assert 0.8 <= report.mrr <= 1.0
        assert 0.8 <= report.ndcg_at_10 <= 1.0
        assert report.stale_fact_leakage_rate == 0.0
        assert report.p95_latency_ms >= report.median_latency_ms >= 0.0

        # JSON serialization must be finite (no NaN)
        payload = json.dumps(report.to_dict(), allow_nan=False)
        parsed = json.loads(payload)
        assert parsed["recall_at_10"] == pytest.approx(report.recall_at_10)

    def test_failure_taxonomy_classifications(self) -> None:
        assert classify_case_failure(
            ability="knowledge_updates",
            is_abstention=False,
            gold_session_ids=("s-new",),
            stale_session_ids=("s-old",),
            ranked_session_ids=("s-old", "s-new"),
        ) == "STALE_FACT_LEAKED"

        assert classify_case_failure(
            ability="abstention",
            is_abstention=True,
            gold_session_ids=(),
            stale_session_ids=(),
            ranked_session_ids=("s-noise",),
        ) == "FALSE_RECALL_ABSTENTION"

        assert classify_case_failure(
            ability="single_session_extraction",
            is_abstention=False,
            gold_session_ids=("s-gold",),
            stale_session_ids=(),
            ranked_session_ids=("s-1", "s-2", "s-3", "s-4", "s-5", "s-gold"),
        ) == "RANKED_TOO_LOW"

        assert classify_case_failure(
            ability="temporal_reasoning",
            is_abstention=False,
            gold_session_ids=("s-gold",),
            stale_session_ids=(),
            ranked_session_ids=("s-1",),
        ) == "NOT_RETRIEVED"

        assert classify_case_failure(
            ability="multi_session_reasoning",
            is_abstention=False,
            gold_session_ids=("s-a", "s-b"),
            stale_session_ids=(),
            ranked_session_ids=("s-a", "s-noise"),
        ) == "PARTIAL_MULTI_SESSION"


class TestSplitsAndCLI:
    def test_cli_synthetic_dev_and_heldout_are_disjoint_and_stratified(self, tmp_path: Path) -> None:
        out_dev = tmp_path / "dev"
        out_held = tmp_path / "heldout"
        rc_dev = lme_main(["--fixture", "synthetic", "--split", "dev", "--out-dir", str(out_dev)])
        rc_held = lme_main(["--fixture", "synthetic", "--split", "heldout", "--out-dir", str(out_held)])
        assert rc_dev == 0
        assert rc_held == 0

        dev_summary = json.loads((out_dev / "summary.json").read_text(encoding="utf-8"))
        held_summary = json.loads((out_held / "summary.json").read_text(encoding="utf-8"))
        dev_metrics = dev_summary["metrics"]
        held_metrics = held_summary["metrics"]
        assert dev_metrics["question_count"] + held_metrics["question_count"] == 15
        assert set(dev_metrics["per_ability"].keys()) == set(ABILITIES)
        assert set(held_metrics["per_ability"].keys()) == set(ABILITIES)

        dev_results = json.loads((out_dev / "results.json").read_text(encoding="utf-8"))
        held_results = json.loads((out_held / "results.json").read_text(encoding="utf-8"))
        dev_ids = {c["question_id"] for c in dev_results["cases"]}
        held_ids = {c["question_id"] for c in held_results["cases"]}
        assert dev_ids.isdisjoint(held_ids)
        assert len(dev_ids | held_ids) == 15

        def _to_block(m: dict) -> UnifiedMetricBlock:
            return UnifiedMetricBlock(
                item_count=int(m["question_count"]),
                recall_at_5=m["recall_at_5"],
                recall_at_10=m["recall_at_10"],
                mrr=m["mrr"],
                ndcg_at_10=m["ndcg_at_10"],
                stale_fact_leakage_rate=m["stale_fact_leakage_rate"],
                abstention_precision=m["abstention_precision"],
                p95_latency_ms=m["p95_latency_ms"],
                pass_rate=m["pass_rate"],
            )

        summary = build_ablation_summary(
            suite="longmemeval",
            baseline_label="baseline",
            candidate_label="candidate",
            dev_baseline=_to_block(dev_metrics),
            dev_candidate=_to_block(dev_metrics),
            heldout_baseline=_to_block(held_metrics),
            heldout_candidate=_to_block(held_metrics),
        )
        assert summary.dev.deltas["recall_at_10"] == 0.0
        assert summary.heldout.deltas["ndcg_at_10"] == 0.0
        md = render_ablation_markdown(summary)
        assert "longmemeval" in md
        assert "dev" in md.lower()
        assert "heldout" in md.lower()

    def test_cli_external_missing_sha_returns_input_error(self, tmp_path: Path) -> None:
        rc = lme_main(["--dataset", SYNTHETIC_CI_FIXTURE_PATH, "--out-dir", str(tmp_path)])
        assert rc == 1
