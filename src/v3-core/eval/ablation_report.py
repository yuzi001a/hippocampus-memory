"""Offline dev-vs-heldout ablation report CLI for G5b and LongMemEval.

Loads pre-computed ``dev`` and ``heldout`` summary JSON files or runs the
selected suite offline on both splits, invokes ``build_ablation_summary`` and
``render_ablation_markdown`` from ``eval.unified_metrics``, and writes
``hippocampus-ablation-summary-v1`` JSON and Markdown outputs.

Standard library only — zero external dependencies, zero network calls.

Usage::

    # Live offline ablation table for G5b bilingual_v1:
    python -m eval.ablation_report \\
        --suite g5b --corpus bilingual_v1 \\
        --out-json /tmp/g5b-ablation.json \\
        --out-md /tmp/g5b-ablation.md

    # Live offline ablation table for LongMemEval synthetic fixture:
    python -m eval.ablation_report \\
        --suite longmemeval --fixture synthetic \\
        --out-json /tmp/lme-ablation.json \\
        --out-md /tmp/lme-ablation.md

    # Compare pinned dev/heldout baseline summaries against a live candidate run:
    python -m eval.ablation_report \\
        --suite g5b --corpus bilingual_v1 \\
        --base-dev-summary /tmp/base-dev/summary.json \\
        --base-heldout-summary /tmp/base-heldout/summary.json \\
        --baseline-label main --candidate-label pr \\
        --out-json /tmp/ablation.json --out-md /tmp/ablation.md

    # Compare four pre-computed summary JSON files (no re-execution):
    python -m eval.ablation_report \\
        --suite longmemeval \\
        --base-dev-summary /tmp/base-dev/summary.json \\
        --base-heldout-summary /tmp/base-held/summary.json \\
        --cand-dev-summary /tmp/cand-dev/summary.json \\
        --cand-heldout-summary /tmp/cand-held/summary.json \\
        --out-json /tmp/ablation.json --out-md /tmp/ablation.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Mapping, Sequence

# Ensure src/v3-core/src and src/v3-core are importable from any working dir.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.normpath(os.path.join(_HERE, ".."))
_SRC_ROOT = os.path.join(_PKG_ROOT, "src")
for _p in (_SRC_ROOT, _PKG_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval.unified_metrics import (  # noqa: E402
    AblationSummary,
    UnifiedMetricBlock,
    build_ablation_summary,
    render_ablation_markdown,
    select_split,
)

G5B_CORPORA: tuple[str, ...] = ("v2", "bilingual_v1", "gold")


class AblationInputError(ValueError):
    """Raised when CLI inputs or summary files are missing or structurally invalid."""


def _resolve_summary_path(path: str) -> str:
    """Accept either a direct JSON file path or a directory containing summary.json."""
    if os.path.isdir(path):
        candidate = os.path.join(path, "summary.json")
        if os.path.isfile(candidate):
            return candidate
        raise AblationInputError(
            f"directory does not contain 'summary.json': {os.path.basename(path)!r}"
        )
    if not os.path.isfile(path):
        raise AblationInputError(
            f"summary file not found: {os.path.basename(path)!r}"
        )
    return path


def load_summary_metrics(
    path: str,
    *,
    expected_split: str | None = None,
) -> UnifiedMetricBlock:
    """Load a G5b or LongMemEval summary.json file and convert to ``UnifiedMetricBlock``."""
    resolved = _resolve_summary_path(path)
    try:
        with open(resolved, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except json.JSONDecodeError as exc:
        raise AblationInputError(
            f"invalid JSON in {os.path.basename(resolved)!r}: "
            f"line {exc.lineno} col {exc.colno}"
        ) from None

    if not isinstance(payload, dict):
        raise AblationInputError(
            f"{os.path.basename(resolved)!r} must be a JSON object"
        )

    metrics = payload.get("metrics")
    if not isinstance(metrics, Mapping):
        raise AblationInputError(
            f"{os.path.basename(resolved)!r} missing 'metrics' object"
        )

    if expected_split:
        top_split = str(payload.get("split") or "").strip().lower()
        met_split = str(metrics.get("split") or "").strip().lower()
        observed = top_split or met_split
        if observed and observed != expected_split:
            raise AblationInputError(
                f"{os.path.basename(resolved)!r} has split={observed!r}, "
                f"expected {expected_split!r}"
            )

    return UnifiedMetricBlock.from_mapping(metrics)


def _run_g5b_split(corpus: str, split: str, *, limit: int) -> UnifiedMetricBlock:
    """Run G5b Lane A offline for one corpus and split ('dev' or 'heldout')."""
    from eval.g5b_real_memory_evaluator.gold_scenarios import GOLD_IDS
    from eval.g5b_real_memory_evaluator.metrics import compute_metrics as g5b_compute_metrics
    from eval.g5b_real_memory_evaluator.runner import run_scenarios
    from eval.g5b_real_memory_evaluator.scenario_schema import scenario_from_dict
    from eval.g5b_real_memory_evaluator.scenarios import (
        scenarios_bilingual_v1,
        scenarios_v2,
    )

    if corpus == "v2":
        raw = scenarios_v2.all_scenarios()
    elif corpus == "bilingual_v1":
        raw = scenarios_bilingual_v1.all_scenarios()
    elif corpus == "gold":
        by_id = {s["scenario_id"]: s for s in scenarios_v2.all_scenarios()}
        raw = [by_id[sid] for sid in GOLD_IDS]
    else:
        raise AblationInputError(
            f"unsupported G5b corpus {corpus!r}; expected one of {G5B_CORPORA}"
        )

    scenarios = [scenario_from_dict(d) for d in raw]
    selected = select_split(
        scenarios,
        split,
        id_fn=lambda s: s.scenario_id,
        stratum_fn=lambda s: s.category,
    )
    results, query_records = run_scenarios(selected, lane="a", limit=max(1, int(limit)))
    metrics = g5b_compute_metrics(results, query_records)
    return UnifiedMetricBlock(
        item_count=int(metrics.scenario_count),
        recall_at_5=metrics.recall_at_5,
        recall_at_10=metrics.recall_at_10,
        mrr=metrics.mrr,
        ndcg_at_10=metrics.ndcg_at_10,
        stale_fact_leakage_rate=metrics.stale_fact_leakage_rate,
        abstention_precision=metrics.abstention_precision,
        p95_latency_ms=metrics.p95_latency_ms,
        pass_rate=metrics.scenario_pass_rate,
    )


def _run_longmemeval_split(
    *,
    fixture: str,
    dataset_path: str,
    expected_sha256: str,
    manifest_path: str,
    split: str,
    limit: int,
) -> UnifiedMetricBlock:
    """Run LongMemEval offline for one split ('dev' or 'heldout')."""
    from eval.longmemeval.cli import run_benchmark
    from eval.longmemeval.manifest import (
        SYNTHETIC_CI_FIXTURE_PATH,
        SYNTHETIC_CI_FIXTURE_SHA256,
        load_manifest_sha256,
    )

    if fixture == "synthetic":
        ds_path = SYNTHETIC_CI_FIXTURE_PATH
        sha = SYNTHETIC_CI_FIXTURE_SHA256
        source_kind = "synthetic_ci_fixture"
    elif dataset_path:
        ds_path = dataset_path
        sha = str(expected_sha256 or "").strip()
        if not sha and manifest_path:
            sha = load_manifest_sha256(manifest_path)
        source_kind = "external"
    else:
        raise AblationInputError(
            "LongMemEval live run requires --fixture synthetic or --dataset <path> "
            "with --expected-sha256 / --manifest"
        )

    summary = run_benchmark(
        dataset_path=ds_path,
        expected_sha256=sha,
        split=split,
        limit=max(1, int(limit)),
        out_dir="",
        source_kind=source_kind,
    )
    return UnifiedMetricBlock.from_mapping(summary["metrics"])


def make_argument_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="eval.ablation_report",
        description=(
            "Generate a reproducible dev-vs-heldout ablation report "
            "(hippocampus-ablation-summary-v1 JSON + Markdown) for G5b or LongMemEval."
        ),
    )
    p.add_argument(
        "--suite",
        required=True,
        choices=("g5b", "longmemeval"),
        help="Benchmark suite to report on ('g5b' or 'longmemeval').",
    )
    # G5b options
    p.add_argument(
        "--corpus",
        choices=G5B_CORPORA,
        default="bilingual_v1",
        help="G5b corpus when running live (default: bilingual_v1).",
    )
    p.add_argument(
        "--lane",
        choices=("a",),
        default="a",
        help="G5b execution lane (only deterministic offline lane 'a' is supported).",
    )
    # LongMemEval options
    p.add_argument(
        "--fixture",
        choices=("synthetic",),
        default="",
        help="Bundled LongMemEval fixture ('synthetic') when running live.",
    )
    p.add_argument(
        "--dataset",
        default="",
        help="Path to an external local LongMemEval JSON file (never committed to git).",
    )
    p.add_argument(
        "--expected-sha256",
        default="",
        help="Pinned 64-char hex SHA-256 digest for --dataset.",
    )
    p.add_argument(
        "--manifest",
        default="",
        help="Optional LongMemEval manifest JSON containing pinned sha256.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Per-query retrieval limit (default: 5 for g5b, 10 for longmemeval).",
    )
    # Optional pre-computed summary paths
    p.add_argument(
        "--base-dev-summary",
        default="",
        help="Optional path to baseline dev summary.json (or directory containing it).",
    )
    p.add_argument(
        "--base-heldout-summary",
        default="",
        help="Optional path to baseline heldout summary.json (or directory containing it).",
    )
    p.add_argument(
        "--cand-dev-summary",
        default="",
        help="Optional path to candidate dev summary.json (or directory containing it).",
    )
    p.add_argument(
        "--cand-heldout-summary",
        default="",
        help="Optional path to candidate heldout summary.json (or directory containing it).",
    )
    # Labels & outputs
    p.add_argument(
        "--baseline-label",
        default="baseline",
        help="Display label for the baseline side (default: 'baseline').",
    )
    p.add_argument(
        "--candidate-label",
        default="candidate",
        help="Display label for the candidate side (default: 'candidate').",
    )
    p.add_argument(
        "--out-json",
        default="",
        help="Optional path to write hippocampus-ablation-summary-v1 JSON.",
    )
    p.add_argument(
        "--out-md",
        default="",
        help="Optional path to write Markdown ablation table.",
    )
    return p


def generate_ablation_report(args: argparse.Namespace) -> tuple[AblationSummary, str]:
    """Load or execute dev/heldout runs and build ``(AblationSummary, markdown)``."""
    base_dev_path = str(args.base_dev_summary or "").strip()
    base_held_path = str(args.base_heldout_summary or "").strip()
    cand_dev_path = str(args.cand_dev_summary or "").strip()
    cand_held_path = str(args.cand_heldout_summary or "").strip()

    if bool(base_dev_path) != bool(base_held_path):
        raise AblationInputError(
            "both --base-dev-summary and --base-heldout-summary must be provided together"
        )
    if bool(cand_dev_path) != bool(cand_held_path):
        raise AblationInputError(
            "both --cand-dev-summary and --cand-heldout-summary must be provided together"
        )
    if args.fixture and args.dataset:
        raise AblationInputError("--fixture and --dataset are mutually exclusive")

    if args.suite == "g5b":
        suite_name = f"g5b:{args.corpus}"
        limit = int(args.limit) if args.limit is not None else 5

        def _run_pair() -> tuple[UnifiedMetricBlock, UnifiedMetricBlock]:
            return (
                _run_g5b_split(args.corpus, "dev", limit=limit),
                _run_g5b_split(args.corpus, "heldout", limit=limit),
            )
    else:
        source_tag = args.fixture if args.fixture else ("external" if args.dataset else "precomputed")
        suite_name = f"longmemeval:{source_tag}"
        limit = int(args.limit) if args.limit is not None else 10

        def _run_pair() -> tuple[UnifiedMetricBlock, UnifiedMetricBlock]:
            return (
                _run_longmemeval_split(
                    fixture=args.fixture,
                    dataset_path=args.dataset,
                    expected_sha256=args.expected_sha256,
                    manifest_path=args.manifest,
                    split="dev",
                    limit=limit,
                ),
                _run_longmemeval_split(
                    fixture=args.fixture,
                    dataset_path=args.dataset,
                    expected_sha256=args.expected_sha256,
                    manifest_path=args.manifest,
                    split="heldout",
                    limit=limit,
                ),
            )

    if base_dev_path and cand_dev_path:
        dev_base = load_summary_metrics(base_dev_path, expected_split="dev")
        held_base = load_summary_metrics(base_held_path, expected_split="heldout")
        dev_cand = load_summary_metrics(cand_dev_path, expected_split="dev")
        held_cand = load_summary_metrics(cand_held_path, expected_split="heldout")
    elif base_dev_path:
        dev_base = load_summary_metrics(base_dev_path, expected_split="dev")
        held_base = load_summary_metrics(base_held_path, expected_split="heldout")
        dev_cand, held_cand = _run_pair()
    elif cand_dev_path:
        dev_base, held_base = _run_pair()
        dev_cand = load_summary_metrics(cand_dev_path, expected_split="dev")
        held_cand = load_summary_metrics(cand_held_path, expected_split="heldout")
    else:
        # Neither side pre-computed: run once and emit a self-baseline report.
        dev_base, held_base = _run_pair()
        dev_cand, held_cand = dev_base, held_base

    summary = build_ablation_summary(
        suite=suite_name,
        dev_baseline=dev_base,
        dev_candidate=dev_cand,
        heldout_baseline=held_base,
        heldout_candidate=held_cand,
        baseline_label=args.baseline_label,
        candidate_label=args.candidate_label,
    )
    markdown = render_ablation_markdown(summary)
    return summary, markdown


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_argument_parser()
    args = parser.parse_args(argv)

    try:
        summary, markdown = generate_ablation_report(args)
    except AblationInputError as exc:
        print(f"[ablation-report] invalid input: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[ablation-report] error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            f.write(summary.to_json(indent=2) + "\n")

    if args.out_md:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_md)) or ".", exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(markdown)
    else:
        print(markdown)

    print(
        f"[ablation-report] suite={summary.suite} "
        f"dev_items={summary.dev.candidate.item_count} "
        f"heldout_items={summary.heldout.candidate.item_count} "
        f"dev_pass_delta={summary.dev.deltas.get('pass_rate')} "
        f"heldout_pass_delta={summary.heldout.deltas.get('pass_rate')}",
        file=sys.stderr,
    )
    return 0


__all__ = [
    "AblationInputError",
    "G5B_CORPORA",
    "generate_ablation_report",
    "load_summary_metrics",
    "main",
    "make_argument_parser",
]


if __name__ == "__main__":
    sys.exit(main())
