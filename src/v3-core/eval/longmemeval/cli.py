"""CLI entry point for the offline LongMemEval recall harness.

Usage::

  # Run against the bundled tiny synthetic CI fixture (all 5 abilities):
  python -m eval.longmemeval --fixture synthetic --split dev --out-dir /tmp/lme-dev

  # Run against an external local LongMemEval file with pinned SHA-256:
  python -m eval.longmemeval --dataset /path/to/longmemeval.json \\
      --expected-sha256 <64-hex> --split heldout --out-dir /tmp/lme-heldout
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Sequence

# Ensure src/v3-core/src and src/v3-core are importable from any working dir.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))
_SRC_ROOT = os.path.join(_PKG_ROOT, "src")
for _p in (_SRC_ROOT, _PKG_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval.unified_metrics import ALLOWED_SPLITS, select_split  # noqa: E402

from .adapter import run_questions  # noqa: E402
from .dataset import LongMemEvalSourceError, load_longmemeval  # noqa: E402
from .manifest import (  # noqa: E402
    SYNTHETIC_CI_FIXTURE_PATH,
    SYNTHETIC_CI_FIXTURE_SHA256,
    build_manifest,
    load_manifest_sha256,
)
from .metrics import ALL_FAILURE_LABELS, compute_metrics  # noqa: E402


def make_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval.longmemeval",
        description="Offline LongMemEval five-ability recall benchmark harness.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--fixture",
        choices=("synthetic",),
        help="Run against the bundled tiny synthetic CI fixture covering all 5 abilities.",
    )
    source.add_argument(
        "--dataset",
        help="Path to an external local LongMemEval JSON file (never committed to git).",
    )
    parser.add_argument(
        "--expected-sha256",
        default="",
        help="Pinned 64-char hex SHA-256 digest for --dataset (required unless --manifest is set).",
    )
    parser.add_argument(
        "--manifest",
        default="",
        help="Optional JSON manifest file containing pinned 'sha256' or 'source.sha256'.",
    )
    parser.add_argument(
        "--split",
        choices=ALLOWED_SPLITS,
        default="all",
        help="Deterministic stratified split: all (default), dev (~70%%), or heldout (~30%%).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Per-question retrieval limit (default: 10).",
    )
    parser.add_argument(
        "--out-dir",
        default="",
        help="Optional directory to write manifest.json, results.json, and summary.json.",
    )
    return parser


def run_benchmark(
    *,
    dataset_path: str,
    expected_sha256: str,
    split: str = "all",
    limit: int = 10,
    out_dir: str = "",
    source_kind: str = "external",
) -> dict[str, Any]:
    """Load, verify, split, execute, and score a LongMemEval benchmark run."""
    dataset = load_longmemeval(
        dataset_path,
        expected_sha256=expected_sha256,
        require_sha256=True,
    )
    manifest = build_manifest(dataset, source_kind=source_kind)
    selected_questions = select_split(
        dataset.questions,
        split,
        id_fn=lambda q: q.question_id,
        stratum_fn=lambda q: q.ability,
    )
    records = run_questions(selected_questions, limit=max(1, int(limit)))
    report = compute_metrics(records, split=split)

    summary: dict[str, Any] = {
        "version": "longmemeval-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_kind": source_kind,
        "source_sha256": dataset.source_sha256,
        "split": split,
        "limit": int(limit),
        "metrics": report.to_dict(),
        "labels_taxonomy": list(ALL_FAILURE_LABELS),
    }

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
            f.write(manifest.to_json(indent=2))
        with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": "longmemeval-v1",
                    "split": split,
                    "source_sha256": dataset.source_sha256,
                    "cases": [r.to_dict() for r in records],
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_argument_parser()
    args = parser.parse_args(argv)

    try:
        if args.fixture == "synthetic":
            dataset_path = SYNTHETIC_CI_FIXTURE_PATH
            expected_sha = SYNTHETIC_CI_FIXTURE_SHA256
            source_kind = "synthetic_ci_fixture"
        else:
            dataset_path = args.dataset
            expected_sha = str(args.expected_sha256 or "").strip()
            if not expected_sha and args.manifest:
                expected_sha = load_manifest_sha256(args.manifest)
            source_kind = "external"

        summary = run_benchmark(
            dataset_path=dataset_path,
            expected_sha256=expected_sha,
            split=args.split,
            limit=args.limit,
            out_dir=args.out_dir,
            source_kind=source_kind,
        )
    except LongMemEvalSourceError as exc:
        print(f"[longmemeval] source verification failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[longmemeval] runtime error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    m = summary["metrics"]
    print(
        f"[longmemeval] split={args.split} questions={m['question_count']} "
        f"pass={m['pass_count']}/{m['question_count']} "
        f"R@5={m['recall_at_5']:.3f} R@10={m['recall_at_10']:.3f} "
        f"MRR={m['mrr']:.3f} NDCG@10={m['ndcg_at_10']:.3f} "
        f"stale={m['stale_fact_leakage_rate']:.3f} abs={m['abstention_precision']:.3f} "
        f"p95={m['p95_latency_ms']:.2f}ms"
    )
    return 0


__all__ = ["make_argument_parser", "main", "run_benchmark"]
