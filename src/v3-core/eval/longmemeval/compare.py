"""Offline differential comparator for LongMemEval benchmark runs.

Compares a BASE run (pinned baseline) against a CANDIDATE run and emits
explicit improvement/regression deltas in JSON format.

Standard library only — zero external dependencies, zero network calls,
never opens PostgreSQL, never touches production config.

CLI usage::

    python -m eval.longmemeval.compare \\
        --base-results eval/longmemeval/baselines/synthetic/results.json \\
        --base-summary eval/longmemeval/baselines/synthetic/summary.json \\
        --cand-results /tmp/lme-cand/results.json \\
        --cand-summary /tmp/lme-cand/summary.json \\
        --base-label pinned-synthetic \\
        --cand-label pr-synthetic \\
        --out-json /tmp/lme-delta.json \\
        --fail-on-regression

Exit codes:
    * 0 — comparison succeeded (and no regression when ``--fail-on-regression``).
    * 2 — incompatible inputs (missing files, invalid JSON, schema mismatch,
          ``source_sha256`` mismatch, split mismatch, or question ID mismatch).
    * 3 — ``--fail-on-regression`` set and verdict in ``{"regressed", "mixed"}``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

# Ensure src/v3-core/src and src/v3-core are importable from any working dir.
_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.normpath(os.path.join(_HERE, "..", ".."))
_SRC_ROOT = os.path.join(_PKG_ROOT, "src")
for _p in (_SRC_ROOT, _PKG_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class IncompatibleLongMemEvalRuns(ValueError):
    """Raised when BASE and CANDIDATE LongMemEval runs cannot be compared.

    Error messages intentionally list only structural / schema mismatches
    (filenames, keys, SHA-256 digests, split names, question IDs) and never
    echo raw memory payloads or credentials.
    """


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class LongMemEvalMetricSnapshot:
    """One side's headline LongMemEval metrics (BASE or CANDIDATE)."""

    label: str
    split: str
    source_sha256: str
    question_count: int
    pass_count: int
    pass_rate: float
    recall_at_5: float
    recall_at_10: float
    hit_at_5: float
    hit_at_10: float
    mrr: float
    ndcg_at_10: float
    stale_fact_leakage_rate: float
    abstention_precision: float
    median_latency_ms: float
    p95_latency_ms: float
    per_label_count: dict[str, int] = field(default_factory=dict)
    per_ability: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class PerAbilityDelta:
    """Per-ability pass-rate and retrieval deltas (CANDIDATE minus BASE)."""

    ability: str
    base_count: int
    cand_count: int
    base_pass_rate: float
    cand_pass_rate: float
    pass_rate_delta: float
    recall_at_5_delta: float | None = None
    recall_at_10_delta: float | None = None
    mrr_delta: float | None = None
    ndcg_at_10_delta: float | None = None


@dataclass
class QuestionLabelChange:
    """A question whose pass/fail classification changed between BASE and CANDIDATE."""

    question_id: str
    ability: str
    base_label: str
    base_status: str
    cand_label: str
    cand_status: str
    direction: str  # "improved" | "regressed" | "unchanged"


@dataclass
class LongMemEvalDeltaReport:
    """Full offline differential report for two LongMemEval runs."""

    schema_version: str
    source_sha256: str
    split: str
    base: LongMemEvalMetricSnapshot
    cand: LongMemEvalMetricSnapshot

    # Headline deltas (cand - base). Floats rounded to 6 dp.
    pass_rate_delta: float
    pass_count_delta: int
    recall_at_5_delta: float
    recall_at_10_delta: float
    hit_at_5_delta: float
    hit_at_10_delta: float
    mrr_delta: float
    ndcg_at_10_delta: float
    stale_fact_leakage_rate_delta: float
    abstention_precision_delta: float
    median_latency_ms_delta: float
    p95_latency_ms_delta: float

    # Question-level flips.
    regressed_questions: list[str]
    improved_questions: list[str]
    label_changes: list[QuestionLabelChange]

    # Per-ability deltas (sorted by |pass_rate_delta| desc, ability asc).
    per_ability: list[PerAbilityDelta]

    # Diagnostic.
    verdict: str  # "improved" | "regressed" | "mixed" | "unchanged"
    base_label: str
    cand_label: str


COMPARE_SCHEMA_VERSION = "longmemeval-delta-v1"

_REQUIRED_INT_KEYS: frozenset[str] = frozenset({
    "question_count",
    "pass_count",
})

_REQUIRED_FLOAT_KEYS: frozenset[str] = frozenset({
    "pass_rate",
    "recall_at_5",
    "recall_at_10",
    "hit_at_5",
    "hit_at_10",
    "mrr",
    "ndcg_at_10",
    "stale_fact_leakage_rate",
    "abstention_precision",
    "median_latency_ms",
    "p95_latency_ms",
})

_REQUIRED_DICT_KEYS: frozenset[str] = frozenset({
    "per_label_count",
    "per_ability",
})

_REQUIRED_METRIC_KEYS: frozenset[str] = (
    _REQUIRED_INT_KEYS | _REQUIRED_FLOAT_KEYS | _REQUIRED_DICT_KEYS
)


# ---------------------------------------------------------------------------
# Loading + fail-closed validation
# ---------------------------------------------------------------------------


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _opt_delta(cand: Any, base: Any) -> float | None:
    if cand is None or base is None:
        return None
    if not (_is_finite_number(cand) and _is_finite_number(base)):
        return None
    return round(float(cand) - float(base), 6)


def load_longmemeval_run(results_path: str, summary_path: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a ``(results.json, summary.json)`` pair from disk."""

    def _read(path: str) -> dict[str, Any]:
        if not os.path.isfile(path):
            raise IncompatibleLongMemEvalRuns(
                f"required file not found: {os.path.basename(path)!r}"
            )
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except json.JSONDecodeError as exc:
            raise IncompatibleLongMemEvalRuns(
                f"invalid JSON in {os.path.basename(path)!r}: "
                f"line {exc.lineno} col {exc.colno}"
            ) from None
        if not isinstance(obj, dict):
            raise IncompatibleLongMemEvalRuns(
                f"{os.path.basename(path)!r} must be a JSON object"
            )
        return obj

    return _read(results_path), _read(summary_path)


def _validate_metrics_block(summary: Mapping[str, Any], side: str) -> Mapping[str, Any]:
    metrics = summary.get("metrics")
    if not isinstance(metrics, dict):
        raise IncompatibleLongMemEvalRuns(
            f"{side} summary.json missing 'metrics' object"
        )

    missing = sorted(k for k in _REQUIRED_METRIC_KEYS if k not in metrics)
    if missing:
        raise IncompatibleLongMemEvalRuns(
            f"{side} summary.json 'metrics' missing required keys: {missing!r}"
        )

    bad_types: list[str] = []
    for k in sorted(_REQUIRED_INT_KEYS):
        if not _is_int(metrics[k]):
            bad_types.append(f"{k} (expected int)")
    for k in sorted(_REQUIRED_FLOAT_KEYS):
        if not _is_finite_number(metrics[k]):
            bad_types.append(f"{k} (expected finite number)")
    for k in sorted(_REQUIRED_DICT_KEYS):
        if not isinstance(metrics[k], dict):
            bad_types.append(f"{k} (expected dict)")

    if bad_types:
        raise IncompatibleLongMemEvalRuns(
            f"{side} summary.json 'metrics' has invalid field types: {bad_types!r}"
        )

    return metrics


def _extract_sha256(results: Mapping[str, Any], summary: Mapping[str, Any], side: str) -> str:
    res_sha = str(results.get("source_sha256") or "").strip().lower()
    sum_sha = str(summary.get("source_sha256") or "").strip().lower()
    if not res_sha or not sum_sha:
        raise IncompatibleLongMemEvalRuns(
            f"{side} run missing required 'source_sha256' in results.json or summary.json"
        )
    if res_sha != sum_sha:
        raise IncompatibleLongMemEvalRuns(
            f"{side} run has mismatched source_sha256 between results.json "
            f"({res_sha[:12]}...) and summary.json ({sum_sha[:12]}...)"
        )
    return sum_sha


def _extract_split(results: Mapping[str, Any], summary: Mapping[str, Any], side: str) -> str:
    res_split = str(results.get("split") or "").strip().lower()
    sum_split = str(summary.get("split") or "").strip().lower()
    metrics = summary.get("metrics") or {}
    met_split = str(metrics.get("split") or "").strip().lower() if isinstance(metrics, Mapping) else ""

    present = {s for s in (res_split, sum_split, met_split) if s}
    if len(present) > 1:
        raise IncompatibleLongMemEvalRuns(
            f"{side} run has inconsistent 'split' values across results/summary: {sorted(present)!r}"
        )
    return next(iter(present), "all")


def _extract_cases(
    results: Mapping[str, Any],
    expected_count: int,
    side: str,
) -> dict[str, dict[str, Any]]:
    cases = results.get("cases")
    if not isinstance(cases, list):
        raise IncompatibleLongMemEvalRuns(
            f"{side} results.json missing 'cases' list"
        )
    if len(cases) != expected_count:
        raise IncompatibleLongMemEvalRuns(
            f"{side} results.json has {len(cases)} cases but summary.json "
            f"reports question_count={expected_count}"
        )

    by_id: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(cases):
        if not isinstance(item, dict):
            raise IncompatibleLongMemEvalRuns(
                f"{side} results.json cases[{idx}] must be a JSON object"
            )
        qid = str(item.get("question_id") or "").strip()
        if not qid:
            raise IncompatibleLongMemEvalRuns(
                f"{side} results.json cases[{idx}] missing non-empty 'question_id'"
            )
        if qid in by_id:
            raise IncompatibleLongMemEvalRuns(
                f"{side} results.json contains duplicate question_id {qid!r}"
            )
        by_id[qid] = item
    return by_id


def _build_snapshot(
    label: str,
    split: str,
    source_sha256: str,
    metrics: Mapping[str, Any],
) -> LongMemEvalMetricSnapshot:
    return LongMemEvalMetricSnapshot(
        label=label,
        split=split,
        source_sha256=source_sha256,
        question_count=int(metrics["question_count"]),
        pass_count=int(metrics["pass_count"]),
        pass_rate=round(float(metrics["pass_rate"]), 6),
        recall_at_5=round(float(metrics["recall_at_5"]), 6),
        recall_at_10=round(float(metrics["recall_at_10"]), 6),
        hit_at_5=round(float(metrics["hit_at_5"]), 6),
        hit_at_10=round(float(metrics["hit_at_10"]), 6),
        mrr=round(float(metrics["mrr"]), 6),
        ndcg_at_10=round(float(metrics["ndcg_at_10"]), 6),
        stale_fact_leakage_rate=round(float(metrics["stale_fact_leakage_rate"]), 6),
        abstention_precision=round(float(metrics["abstention_precision"]), 6),
        median_latency_ms=round(float(metrics["median_latency_ms"]), 4),
        p95_latency_ms=round(float(metrics["p95_latency_ms"]), 4),
        per_label_count={str(k): int(v) for k, v in metrics["per_label_count"].items()},
        per_ability={str(k): dict(v) for k, v in metrics["per_ability"].items() if isinstance(v, Mapping)},
    )


# ---------------------------------------------------------------------------
# Diff & verdict logic
# ---------------------------------------------------------------------------


def _case_rank(status: str, failure_label: str) -> int:
    """Order case outcomes: PASS (2) > non-PASS ok (1) > pipeline error (0)."""
    norm_status = str(status or "ok").strip().lower()
    norm_label = str(failure_label or "").strip().upper()
    if norm_status != "ok" or norm_label == "PIPELINE_ERROR":
        return 0
    if norm_label == "PASS":
        return 2
    return 1


def _classify_question_direction(
    base_status: str,
    base_label: str,
    cand_status: str,
    cand_label: str,
) -> str:
    base_r = _case_rank(base_status, base_label)
    cand_r = _case_rank(cand_status, cand_label)
    if cand_r > base_r:
        return "improved"
    if cand_r < base_r:
        return "regressed"
    return "unchanged"


def _diff_questions(
    base_cases: Mapping[str, Mapping[str, Any]],
    cand_cases: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], list[str], list[QuestionLabelChange]]:
    regressed: list[str] = []
    improved: list[str] = []
    changes: list[QuestionLabelChange] = []

    for qid in sorted(base_cases.keys()):
        b = base_cases[qid]
        c = cand_cases[qid]
        b_label = str(b.get("failure_label") or "")
        c_label = str(c.get("failure_label") or "")
        b_status = str(b.get("status") or "ok")
        c_status = str(c.get("status") or "ok")
        ability = str(b.get("ability") or "")

        direction = _classify_question_direction(b_status, b_label, c_status, c_label)
        if b_label != c_label or b_status != c_status:
            changes.append(
                QuestionLabelChange(
                    question_id=qid,
                    ability=ability,
                    base_label=b_label,
                    base_status=b_status,
                    cand_label=c_label,
                    cand_status=c_status,
                    direction=direction,
                )
            )
        if direction == "regressed":
            regressed.append(qid)
        elif direction == "improved":
            improved.append(qid)

    return regressed, improved, changes


def _diff_per_ability(
    base_snap: LongMemEvalMetricSnapshot,
    cand_snap: LongMemEvalMetricSnapshot,
) -> list[PerAbilityDelta]:
    abilities = sorted(set(base_snap.per_ability) | set(cand_snap.per_ability))
    out: list[PerAbilityDelta] = []
    for ab in abilities:
        b = base_snap.per_ability.get(ab, {})
        c = cand_snap.per_ability.get(ab, {})
        b_pr = round(float(b.get("pass_rate", 0.0) or 0.0), 6)
        c_pr = round(float(c.get("pass_rate", 0.0) or 0.0), 6)
        out.append(
            PerAbilityDelta(
                ability=ab,
                base_count=int(b.get("count", 0) or 0),
                cand_count=int(c.get("count", 0) or 0),
                base_pass_rate=b_pr,
                cand_pass_rate=c_pr,
                pass_rate_delta=round(c_pr - b_pr, 6),
                recall_at_5_delta=_opt_delta(c.get("recall_at_5"), b.get("recall_at_5")),
                recall_at_10_delta=_opt_delta(c.get("recall_at_10"), b.get("recall_at_10")),
                mrr_delta=_opt_delta(c.get("mrr"), b.get("mrr")),
                ndcg_at_10_delta=_opt_delta(c.get("ndcg_at_10"), b.get("ndcg_at_10")),
            )
        )
    out.sort(key=lambda d: (-abs(d.pass_rate_delta), d.ability))
    return out


_EPS = 1e-9


def _compute_verdict(
    *,
    regressed_questions: Sequence[str],
    improved_questions: Sequence[str],
    pass_rate_delta: float,
    recall_at_5_delta: float,
    recall_at_10_delta: float,
    hit_at_5_delta: float,
    hit_at_10_delta: float,
    mrr_delta: float,
    ndcg_at_10_delta: float,
    stale_fact_leakage_rate_delta: float,
    abstention_precision_delta: float,
) -> str:
    """Classify overall comparison verdict (ignoring latency jitter)."""
    higher_is_better = (
        pass_rate_delta,
        recall_at_5_delta,
        recall_at_10_delta,
        hit_at_5_delta,
        hit_at_10_delta,
        mrr_delta,
        ndcg_at_10_delta,
        abstention_precision_delta,
    )
    has_regression = (
        bool(regressed_questions)
        or any(d < -_EPS for d in higher_is_better)
        or stale_fact_leakage_rate_delta > _EPS
    )
    has_improvement = (
        bool(improved_questions)
        or any(d > _EPS for d in higher_is_better)
        or stale_fact_leakage_rate_delta < -_EPS
    )

    if has_regression and has_improvement:
        return "mixed"
    if has_regression:
        return "regressed"
    if has_improvement:
        return "improved"
    return "unchanged"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compare_longmemeval_dicts(
    base_results: Mapping[str, Any],
    base_summary: Mapping[str, Any],
    cand_results: Mapping[str, Any],
    cand_summary: Mapping[str, Any],
    *,
    base_label: str = "base",
    cand_label: str = "cand",
) -> LongMemEvalDeltaReport:
    """Diff two in-memory LongMemEval run dicts and return a ``LongMemEvalDeltaReport``."""
    base_metrics = _validate_metrics_block(base_summary, "BASE")
    cand_metrics = _validate_metrics_block(cand_summary, "CANDIDATE")

    base_sha = _extract_sha256(base_results, base_summary, "BASE")
    cand_sha = _extract_sha256(cand_results, cand_summary, "CANDIDATE")
    if base_sha != cand_sha:
        raise IncompatibleLongMemEvalRuns(
            f"source_sha256 mismatch: BASE={base_sha} vs CANDIDATE={cand_sha}"
        )

    base_split = _extract_split(base_results, base_summary, "BASE")
    cand_split = _extract_split(cand_results, cand_summary, "CANDIDATE")
    if base_split != cand_split:
        raise IncompatibleLongMemEvalRuns(
            f"split mismatch: BASE={base_split!r} vs CANDIDATE={cand_split!r}"
        )

    base_cases = _extract_cases(base_results, int(base_metrics["question_count"]), "BASE")
    cand_cases = _extract_cases(cand_results, int(cand_metrics["question_count"]), "CANDIDATE")

    base_ids = set(base_cases.keys())
    cand_ids = set(cand_cases.keys())
    if base_ids != cand_ids:
        missing_in_cand = sorted(base_ids - cand_ids)
        extra_in_cand = sorted(cand_ids - base_ids)
        raise IncompatibleLongMemEvalRuns(
            f"question_id set mismatch: missing_in_cand={missing_in_cand[:10]!r}, "
            f"extra_in_cand={extra_in_cand[:10]!r}"
        )

    for qid in sorted(base_ids):
        b_ab = str(base_cases[qid].get("ability") or "")
        c_ab = str(cand_cases[qid].get("ability") or "")
        if b_ab != c_ab:
            raise IncompatibleLongMemEvalRuns(
                f"question_id {qid!r} ability mismatch: BASE={b_ab!r} vs CANDIDATE={c_ab!r}"
            )

    base_snap = _build_snapshot(base_label, base_split, base_sha, base_metrics)
    cand_snap = _build_snapshot(cand_label, cand_split, cand_sha, cand_metrics)

    regressed, improved, label_changes = _diff_questions(base_cases, cand_cases)
    per_ability = _diff_per_ability(base_snap, cand_snap)

    pass_rate_delta = round(cand_snap.pass_rate - base_snap.pass_rate, 6)
    recall_at_5_delta = round(cand_snap.recall_at_5 - base_snap.recall_at_5, 6)
    recall_at_10_delta = round(cand_snap.recall_at_10 - base_snap.recall_at_10, 6)
    hit_at_5_delta = round(cand_snap.hit_at_5 - base_snap.hit_at_5, 6)
    hit_at_10_delta = round(cand_snap.hit_at_10 - base_snap.hit_at_10, 6)
    mrr_delta = round(cand_snap.mrr - base_snap.mrr, 6)
    ndcg_at_10_delta = round(cand_snap.ndcg_at_10 - base_snap.ndcg_at_10, 6)
    stale_delta = round(
        cand_snap.stale_fact_leakage_rate - base_snap.stale_fact_leakage_rate, 6
    )
    abs_delta = round(
        cand_snap.abstention_precision - base_snap.abstention_precision, 6
    )

    verdict = _compute_verdict(
        regressed_questions=regressed,
        improved_questions=improved,
        pass_rate_delta=pass_rate_delta,
        recall_at_5_delta=recall_at_5_delta,
        recall_at_10_delta=recall_at_10_delta,
        hit_at_5_delta=hit_at_5_delta,
        hit_at_10_delta=hit_at_10_delta,
        mrr_delta=mrr_delta,
        ndcg_at_10_delta=ndcg_at_10_delta,
        stale_fact_leakage_rate_delta=stale_delta,
        abstention_precision_delta=abs_delta,
    )

    return LongMemEvalDeltaReport(
        schema_version=COMPARE_SCHEMA_VERSION,
        source_sha256=base_sha,
        split=base_split,
        base=base_snap,
        cand=cand_snap,
        pass_rate_delta=pass_rate_delta,
        pass_count_delta=cand_snap.pass_count - base_snap.pass_count,
        recall_at_5_delta=recall_at_5_delta,
        recall_at_10_delta=recall_at_10_delta,
        hit_at_5_delta=hit_at_5_delta,
        hit_at_10_delta=hit_at_10_delta,
        mrr_delta=mrr_delta,
        ndcg_at_10_delta=ndcg_at_10_delta,
        stale_fact_leakage_rate_delta=stale_delta,
        abstention_precision_delta=abs_delta,
        median_latency_ms_delta=round(
            cand_snap.median_latency_ms - base_snap.median_latency_ms, 4
        ),
        p95_latency_ms_delta=round(
            cand_snap.p95_latency_ms - base_snap.p95_latency_ms, 4
        ),
        regressed_questions=regressed,
        improved_questions=improved,
        label_changes=label_changes,
        per_ability=per_ability,
        verdict=verdict,
        base_label=base_label,
        cand_label=cand_label,
    )


def compare_longmemeval_runs(
    base_results_path: str,
    base_summary_path: str,
    cand_results_path: str,
    cand_summary_path: str,
    *,
    base_label: str = "base",
    cand_label: str = "cand",
) -> LongMemEvalDeltaReport:
    """Diff two on-disk LongMemEval runs by file path."""
    base_results, base_summary = load_longmemeval_run(base_results_path, base_summary_path)
    cand_results, cand_summary = load_longmemeval_run(cand_results_path, cand_summary_path)
    return compare_longmemeval_dicts(
        base_results,
        base_summary,
        cand_results,
        cand_summary,
        base_label=base_label,
        cand_label=cand_label,
    )


def report_to_dict(report: LongMemEvalDeltaReport) -> dict[str, Any]:
    """Return a JSON-serializable dict representation of a ``LongMemEvalDeltaReport``."""
    return json.loads(json.dumps(asdict(report), ensure_ascii=False, allow_nan=False))


def report_to_json(report: LongMemEvalDeltaReport) -> str:
    """Return a formatted JSON string for a ``LongMemEvalDeltaReport``."""
    return json.dumps(report_to_dict(report), ensure_ascii=False, indent=2, allow_nan=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def make_argument_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="eval.longmemeval.compare",
        description=(
            "Compare two offline LongMemEval runs (results.json + summary.json) "
            "and emit an improvement/regression delta report."
        ),
    )
    p.add_argument("--base-results", required=True, help="Path to BASE results.json")
    p.add_argument("--base-summary", required=True, help="Path to BASE summary.json")
    p.add_argument("--cand-results", required=True, help="Path to CANDIDATE results.json")
    p.add_argument("--cand-summary", required=True, help="Path to CANDIDATE summary.json")
    p.add_argument("--base-label", default="base", help="Display label for BASE run.")
    p.add_argument("--cand-label", default="cand", help="Display label for CANDIDATE run.")
    p.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write the JSON delta report (stdout if omitted).",
    )
    p.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit 3 when verdict in {'regressed', 'mixed'}.",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = make_argument_parser().parse_args(argv)
    try:
        report = compare_longmemeval_runs(
            args.base_results,
            args.base_summary,
            args.cand_results,
            args.cand_summary,
            base_label=args.base_label,
            cand_label=args.cand_label,
        )
    except IncompatibleLongMemEvalRuns as exc:
        print(f"[longmemeval-diff] incompatible inputs: {exc}", file=sys.stderr)
        return 2

    payload = report_to_json(report)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            f.write(payload)
    else:
        print(payload)

    print(
        f"[longmemeval-diff] verdict={report.verdict} "
        f"pass_rate_delta={report.pass_rate_delta:+.3f} "
        f"R@5_delta={report.recall_at_5_delta:+.3f} "
        f"R@10_delta={report.recall_at_10_delta:+.3f} "
        f"mrr_delta={report.mrr_delta:+.3f} "
        f"ndcg@10_delta={report.ndcg_at_10_delta:+.3f} "
        f"regressed={len(report.regressed_questions)} "
        f"improved={len(report.improved_questions)}",
        file=sys.stderr,
    )

    if args.fail_on_regression and report.verdict in ("regressed", "mixed"):
        return 3
    return 0


__all__ = [
    "COMPARE_SCHEMA_VERSION",
    "IncompatibleLongMemEvalRuns",
    "LongMemEvalDeltaReport",
    "LongMemEvalMetricSnapshot",
    "PerAbilityDelta",
    "QuestionLabelChange",
    "compare_longmemeval_dicts",
    "compare_longmemeval_runs",
    "load_longmemeval_run",
    "main",
    "make_argument_parser",
    "report_to_dict",
    "report_to_json",
]


if __name__ == "__main__":
    sys.exit(main())
