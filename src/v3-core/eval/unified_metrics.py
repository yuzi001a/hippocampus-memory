"""Unified offline retrieval metrics, deterministic stratified splits, and ablation summaries.

Shared across all offline evaluation harnesses in ``src/v3-core/eval``:
  * G5b Real Memory Evaluator (``eval.g5b_real_memory_evaluator``)
  * LoCoMo Recall V2 (``eval.locomo_recall_v2``)
  * LongMemEval (``eval.longmemeval``)
  * Topic Ablation Benchmark (``eval.topic_ablation_bench``)

Standard library only — zero external dependencies, zero network calls.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import statistics
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

T = TypeVar("T")

ALLOWED_SPLITS: tuple[str, ...] = ("all", "dev", "heldout")
DEFAULT_DEV_RATIO: float = 0.7
DEFAULT_SPLIT_SALT: str = "hippocampus-eval-split-v1"
ABLATION_SCHEMA_VERSION: str = "hippocampus-ablation-summary-v1"

UNIFIED_METRIC_KEYS: tuple[str, ...] = (
    "recall_at_5",
    "recall_at_10",
    "mrr",
    "ndcg_at_10",
    "stale_fact_leakage_rate",
    "abstention_precision",
    "p95_latency_ms",
)


# ---------------------------------------------------------------------------
# Basic ranking & latency primitives
# ---------------------------------------------------------------------------


def safe_div(num: float, den: float) -> float:
    """Return ``num / den`` or ``0.0`` when denominator is zero."""
    return float(num) / float(den) if den else 0.0


def recall_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Compute Recall@K: fraction of unique relevant IDs appearing in top-K."""
    if k <= 0:
        return 0.0
    rel = {str(x) for x in relevant_ids if x}
    if not rel:
        return 0.0
    top_k = {str(x) for x in ranked_ids[:k] if x}
    return float(len(rel & top_k)) / float(len(rel))


def ndcg_at_k(
    ranked_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Compute binary-relevance NDCG@K over unique ranked IDs."""
    if k <= 0:
        return 0.0
    rel = {str(x) for x in relevant_ids if x}
    if not rel:
        return 0.0

    # Deduplicate ranked_ids preserving first-seen rank so duplicate entries
    # cannot artificially inflate DCG.
    seen: set[str] = set()
    dcg = 0.0
    rank = 0
    for item in ranked_ids:
        sid = str(item)
        if not sid or sid in seen:
            continue
        seen.add(sid)
        rank += 1
        if rank > k:
            break
        if sid in rel:
            dcg += 1.0 / math.log2(rank + 1.0)

    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(i + 1.0) for i in range(1, ideal_hits + 1))
    if idcg <= 0.0:
        return 0.0
    return float(dcg / idcg)


def median_latency_ms(latencies: Sequence[float]) -> float:
    """Return median latency in milliseconds (0.0 when empty)."""
    vals = [float(x) for x in latencies if x is not None and not math.isnan(float(x))]
    if not vals:
        return 0.0
    return float(statistics.median(vals))


def p95_latency_ms(latencies: Sequence[float]) -> float:
    """Return inclusive P95 latency in milliseconds (0.0 when empty)."""
    vals = [float(x) for x in latencies if x is not None and not math.isnan(float(x))]
    if not vals:
        return 0.0
    if len(vals) == 1:
        return float(vals[0])
    return float(statistics.quantiles(vals, n=20, method="inclusive")[-1])


# ---------------------------------------------------------------------------
# Deterministic hash-based stratified split selector
# ---------------------------------------------------------------------------


def _hash_key(salt: str, stratum: str, item_id: str) -> str:
    payload = f"{salt}|{stratum}|{item_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def assign_stratified_splits(
    items: Sequence[T],
    *,
    id_fn: Callable[[T], str],
    stratum_fn: Callable[[T], str],
    dev_ratio: float = DEFAULT_DEV_RATIO,
    salt: str = DEFAULT_SPLIT_SALT,
) -> dict[str, str]:
    """Deterministically assign each item ID to ``'dev'`` or ``'heldout'``.

    Items are grouped by ``stratum_fn(item)`` (e.g. category or ability).
    Within each stratum, items are sorted by SHA-256 of ``salt|stratum|id``.
    For strata with ``n >= 2``, at least 1 item is placed in ``dev`` and
    at least 1 item in ``heldout`` using ``round(n * dev_ratio)`` clamped to
    ``[1, n - 1]``. For single-item strata, the hash bucket assigns ``dev``
    with probability ``dev_ratio`` and ``heldout`` otherwise.
    """
    if not (0.0 < float(dev_ratio) < 1.0):
        raise ValueError(f"dev_ratio must be strictly between 0 and 1; got {dev_ratio!r}")

    by_stratum: dict[str, list[tuple[str, str]]] = {}
    for item in items:
        item_id = str(id_fn(item))
        stratum = str(stratum_fn(item) or "__default__")
        digest = _hash_key(salt, stratum, item_id)
        by_stratum.setdefault(stratum, []).append((digest, item_id))

    assignments: dict[str, str] = {}
    for stratum in sorted(by_stratum.keys()):
        entries = sorted(by_stratum[stratum], key=lambda pair: (pair[0], pair[1]))
        n = len(entries)
        if n == 1:
            digest, item_id = entries[0]
            bucket = int(digest[:8], 16) / float(0x100000000)
            assignments[item_id] = "dev" if bucket < dev_ratio else "heldout"
            continue

        n_dev = int(round(n * dev_ratio))
        n_dev = max(1, min(n - 1, n_dev))
        for idx, (_digest, item_id) in enumerate(entries):
            assignments[item_id] = "dev" if idx < n_dev else "heldout"

    return assignments


def select_split(
    items: Sequence[T],
    split: str,
    *,
    id_fn: Callable[[T], str],
    stratum_fn: Callable[[T], str],
    dev_ratio: float = DEFAULT_DEV_RATIO,
    salt: str = DEFAULT_SPLIT_SALT,
) -> list[T]:
    """Return the subset of ``items`` belonging to ``split`` (preserving order)."""
    norm_split = str(split or "all").strip().lower()
    if norm_split not in ALLOWED_SPLITS:
        raise ValueError(
            f"Unknown split {split!r}; expected one of {ALLOWED_SPLITS}"
        )
    if norm_split == "all":
        return list(items)
    assignments = assign_stratified_splits(
        items,
        id_fn=id_fn,
        stratum_fn=stratum_fn,
        dev_ratio=dev_ratio,
        salt=salt,
    )
    return [item for item in items if assignments.get(str(id_fn(item))) == norm_split]


# ---------------------------------------------------------------------------
# Shared baseline-vs-candidate ablation summary schema
# ---------------------------------------------------------------------------


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    f = float(value)
    if math.isnan(f):
        return None
    return round(f, 6)


def _opt_delta(cand: float | None, base: float | None) -> float | None:
    if cand is None or base is None:
        return None
    return round(float(cand) - float(base), 6)


@dataclasses.dataclass(frozen=True)
class UnifiedMetricBlock:
    """Normalized headline metrics for one harness run on one split."""

    item_count: int
    recall_at_5: float | None = None
    recall_at_10: float | None = None
    mrr: float | None = None
    ndcg_at_10: float | None = None
    stale_fact_leakage_rate: float | None = None
    abstention_precision: float | None = None
    p95_latency_ms: float | None = None
    pass_rate: float | None = None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], *, item_count: int | None = None) -> "UnifiedMetricBlock":
        count = item_count
        if count is None:
            for k in ("item_count", "scenario_count", "question_count", "questions_total"):
                if k in data and data[k] is not None:
                    count = int(data[k])
                    break
        if count is None:
            count = 0
        pass_rate = data.get("pass_rate")
        if pass_rate is None and "scenario_pass_rate" in data:
            pass_rate = data.get("scenario_pass_rate")
        return cls(
            item_count=int(count),
            recall_at_5=_opt_float(data.get("recall_at_5")),
            recall_at_10=_opt_float(data.get("recall_at_10")),
            mrr=_opt_float(data.get("mrr")),
            ndcg_at_10=_opt_float(data.get("ndcg_at_10")),
            stale_fact_leakage_rate=_opt_float(data.get("stale_fact_leakage_rate")),
            abstention_precision=_opt_float(data.get("abstention_precision")),
            p95_latency_ms=_opt_float(data.get("p95_latency_ms")),
            pass_rate=_opt_float(pass_rate),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_count": int(self.item_count),
            "recall_at_5": self.recall_at_5,
            "recall_at_10": self.recall_at_10,
            "mrr": self.mrr,
            "ndcg_at_10": self.ndcg_at_10,
            "stale_fact_leakage_rate": self.stale_fact_leakage_rate,
            "abstention_precision": self.abstention_precision,
            "p95_latency_ms": self.p95_latency_ms,
            "pass_rate": self.pass_rate,
        }


@dataclasses.dataclass(frozen=True)
class SplitAblationDelta:
    """Baseline vs candidate comparison for one split (dev or heldout)."""

    split: str
    baseline: UnifiedMetricBlock
    candidate: UnifiedMetricBlock
    deltas: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "deltas": dict(self.deltas),
        }


@dataclasses.dataclass(frozen=True)
class AblationSummary:
    """Shared baseline-vs-candidate ablation summary reporting dev and heldout side by side."""

    schema_version: str
    suite: str
    baseline_label: str
    candidate_label: str
    dev: SplitAblationDelta
    heldout: SplitAblationDelta

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "suite": self.suite,
            "baseline_label": self.baseline_label,
            "candidate_label": self.candidate_label,
            "dev": self.dev.to_dict(),
            "heldout": self.heldout.to_dict(),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)


def _compute_split_delta(
    split: str,
    baseline: UnifiedMetricBlock,
    candidate: UnifiedMetricBlock,
) -> SplitAblationDelta:
    deltas: dict[str, float | None] = {
        "recall_at_5": _opt_delta(candidate.recall_at_5, baseline.recall_at_5),
        "recall_at_10": _opt_delta(candidate.recall_at_10, baseline.recall_at_10),
        "mrr": _opt_delta(candidate.mrr, baseline.mrr),
        "ndcg_at_10": _opt_delta(candidate.ndcg_at_10, baseline.ndcg_at_10),
        "stale_fact_leakage_rate": _opt_delta(
            candidate.stale_fact_leakage_rate, baseline.stale_fact_leakage_rate
        ),
        "abstention_precision": _opt_delta(
            candidate.abstention_precision, baseline.abstention_precision
        ),
        "p95_latency_ms": _opt_delta(candidate.p95_latency_ms, baseline.p95_latency_ms),
        "pass_rate": _opt_delta(candidate.pass_rate, baseline.pass_rate),
    }
    return SplitAblationDelta(
        split=split,
        baseline=baseline,
        candidate=candidate,
        deltas=deltas,
    )


def build_ablation_summary(
    *,
    suite: str,
    dev_baseline: UnifiedMetricBlock | Mapping[str, Any],
    dev_candidate: UnifiedMetricBlock | Mapping[str, Any],
    heldout_baseline: UnifiedMetricBlock | Mapping[str, Any],
    heldout_candidate: UnifiedMetricBlock | Mapping[str, Any],
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
) -> AblationSummary:
    """Build a standardized dev + heldout baseline-vs-candidate ablation summary."""
    db = (
        dev_baseline
        if isinstance(dev_baseline, UnifiedMetricBlock)
        else UnifiedMetricBlock.from_mapping(dev_baseline)
    )
    dc = (
        dev_candidate
        if isinstance(dev_candidate, UnifiedMetricBlock)
        else UnifiedMetricBlock.from_mapping(dev_candidate)
    )
    hb = (
        heldout_baseline
        if isinstance(heldout_baseline, UnifiedMetricBlock)
        else UnifiedMetricBlock.from_mapping(heldout_baseline)
    )
    hc = (
        heldout_candidate
        if isinstance(heldout_candidate, UnifiedMetricBlock)
        else UnifiedMetricBlock.from_mapping(heldout_candidate)
    )
    return AblationSummary(
        schema_version=ABLATION_SCHEMA_VERSION,
        suite=str(suite),
        baseline_label=str(baseline_label),
        candidate_label=str(candidate_label),
        dev=_compute_split_delta("dev", db, dc),
        heldout=_compute_split_delta("heldout", hb, hc),
    )


def render_ablation_markdown(summary: AblationSummary) -> str:
    """Render a compact Markdown side-by-side table for PR descriptions."""
    def _fmt(val: float | None, *, signed: bool = False) -> str:
        if val is None:
            return "n/a"
        return f"{val:+.4f}" if signed else f"{val:.4f}"

    lines = [
        f"### Ablation Summary (`{summary.suite}`: `{summary.baseline_label}` vs `{summary.candidate_label}`)",
        "",
        "| Metric | Dev Base | Dev Cand | Dev Delta | Heldout Base | Heldout Cand | Heldout Delta |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in UNIFIED_METRIC_KEYS + ("pass_rate",):
        db_v = getattr(summary.dev.baseline, key)
        dc_v = getattr(summary.dev.candidate, key)
        dd_v = summary.dev.deltas.get(key)
        hb_v = getattr(summary.heldout.baseline, key)
        hc_v = getattr(summary.heldout.candidate, key)
        hd_v = summary.heldout.deltas.get(key)
        lines.append(
            f"| `{key}` | {_fmt(db_v)} | {_fmt(dc_v)} | {_fmt(dd_v, signed=True)} "
            f"| {_fmt(hb_v)} | {_fmt(hc_v)} | {_fmt(hd_v, signed=True)} |"
        )
    lines.append("")
    return "\n".join(lines)


__all__ = [
    "ABLATION_SCHEMA_VERSION",
    "ALLOWED_SPLITS",
    "DEFAULT_DEV_RATIO",
    "DEFAULT_SPLIT_SALT",
    "UNIFIED_METRIC_KEYS",
    "AblationSummary",
    "SplitAblationDelta",
    "UnifiedMetricBlock",
    "assign_stratified_splits",
    "build_ablation_summary",
    "median_latency_ms",
    "ndcg_at_k",
    "p95_latency_ms",
    "recall_at_k",
    "render_ablation_markdown",
    "safe_div",
    "select_split",
]
