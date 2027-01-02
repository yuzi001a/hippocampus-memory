"""Metrics for the G5b evaluator.

The evaluator emits a flat list of ``ScenarioResult`` records. The
metrics module reduces that list into:

  * **scenario_pass_rate**           — pass / (pass + fail); UNSUPPORTED
                                       excluded from denominator.
  * **must_recall_hit_rate**         — over all queries with
                                       ``must_recall``: fraction that
                                       retrieved every expected memory
                                       inside ``must_recall_rank_max``.
  * **must_not_recall_violation_rate** — over all queries with
                                       ``must_not_recall``: fraction
                                       that returned a forbidden
                                       memory inside ``limit``.
  * **hit_at_1 / hit_at_3 / hit_at_5** — fraction of queries where at
                                        least one must_recall memory
                                        appears at rank ≤ 1 / 3 / 5.
  * **mrr**                          — mean reciprocal rank of the
                                       first must_recall hit, over
                                       queries that have must_recall.
  * **false_positives / misses**     — total counts across queries.
  * **archive_violations**           — count of queries that returned
                                       a memory with status='archived'
                                       when expected_status='active'.
  * **conflict_violations**          — count of scenarios where the
                                       conflict-resolution expectation
                                       was not met.
  * **pipeline_errors**              — count of scenarios where the
                                       writer/reader raised.
  * **unsupported_count**            — count of scenarios tagged
                                       ``unsupported=True``.
  * **median_latency_ms /
     p95_latency_ms**                — over all per-query latencies.

All metrics are integer / float; nothing here requires a remote
service.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Any, Iterable

from eval.unified_metrics import (
    ndcg_at_k,
    recall_at_k,
)


@dataclass
class ScenarioResult:
    scenario_id: str
    category: str
    passed: bool
    pipeline_status: str  # PASS / FAIL / UNSUPPORTED / ERROR
    failure_label: str  # one of failure_taxonomy.* or PASS
    unsupported: bool
    per_query: list["QueryResult"] = field(default_factory=list)
    elapsed_ms: float = 0.0
    notes: str = ""


@dataclass
class QueryResult:
    query_id: str
    text: str
    expected_lane: str
    actual_lane: str
    returned_memory_ids: list[str] = field(default_factory=list)
    must_recall_hit_ranks: list[int] = field(default_factory=list)
    must_not_recall_violations: list[str] = field(default_factory=list)
    archived_returned: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    failure_label: str = "PASS"
    raw_error: str = ""


@dataclass
class MetricsReport:
    scenario_count: int
    unsupported_count: int
    pass_count: int
    fail_count: int
    error_count: int
    scenario_pass_rate: float
    must_recall_hit_rate: float
    must_not_recall_violation_rate: float
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    mrr: float
    false_positives: int
    misses: int
    archive_violations: int
    conflict_violations: int
    pipeline_errors: int
    median_latency_ms: float
    p95_latency_ms: float
    per_label_count: dict[str, int]
    per_category_pass_rate: dict[str, float]
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    ndcg_at_10: float = 0.0
    stale_fact_leakage_rate: float = 0.0
    abstention_precision: float = 0.0


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


_STALE_CHECK_CATEGORIES = frozenset({"ARCHIVE", "TEMPORAL_UPDATE", "CONFLICT_UPDATE"})


def compute_metrics(
    results: Iterable[ScenarioResult],
    query_records_by_scenario: dict[str, list[tuple[Any, QueryResult]]] | None = None,
) -> MetricsReport:
    """Compute the metrics report.

    ``query_records_by_scenario`` maps ``scenario_id`` to a list of
    ``(original_query, QueryResult)`` tuples. The original Query
    object carries ``must_recall`` / ``must_not_recall`` which the
    runner can resolve from the scenario schema. When this dict is
    not provided, we fall back to the QueryResult-only view (which
    only knows about the actual returned ranks, not the spec).
    """
    rs = list(results)
    scenario_count = len(rs)
    unsupported_count = sum(1 for r in rs if r.unsupported)
    pass_count = sum(1 for r in rs if r.pipeline_status == "PASS")
    fail_count = sum(1 for r in rs if r.pipeline_status == "FAIL")
    error_count = sum(1 for r in rs if r.pipeline_status == "ERROR")

    billable = scenario_count - unsupported_count
    pass_rate = _safe_div(pass_count, billable)

    # Build a quick lookup of (scenario_id, query_id) → original Query
    # when the caller supplied the raw scenario query objects.
    query_spec_lookup: dict[tuple[str, str], Any] = {}
    if query_records_by_scenario:
        for sid, recs in query_records_by_scenario.items():
            for q, _qr in recs:
                query_spec_lookup[(sid, q.query_id)] = q

    # Pair each QueryResult with its parent ScenarioResult so per-query
    # lookup is unambiguous even when query_ids repeat across scenarios.
    all_q: list[tuple[ScenarioResult, QueryResult]] = []
    for r in rs:
        for q in r.per_query:
            all_q.append((r, q))

    must_recall_total = 0
    must_recall_hit = 0
    must_not_total = 0
    must_not_violations = 0
    hit_at_1 = 0
    hit_at_3 = 0
    hit_at_5 = 0
    recall_at_5_sum = 0.0
    recall_at_10_sum = 0.0
    ndcg_at_10_sum = 0.0
    rr_sum = 0.0
    false_positives = 0
    misses = 0
    archive_violations = 0
    stale_checked_total = 0
    stale_leaked_total = 0
    abstention_total = 0
    abstention_correct = 0
    pipeline_errors = 0
    latencies: list[float] = []

    for sr, q in all_q:
        latencies.append(q.elapsed_ms)
        spec = query_spec_lookup.get((sr.scenario_id, q.query_id))
        if spec is None and query_records_by_scenario:
            for sid, recs in query_records_by_scenario.items():
                for qq, _ in recs:
                    if qq.query_id == q.query_id:
                        spec = qq
                        break
                if spec is not None:
                    break
        must_recall = list(getattr(spec, "must_recall", None) or [])
        must_not_recall = list(getattr(spec, "must_not_recall", None) or [])
        expect_empty_recall = bool(getattr(spec, "expect_empty_recall", False))

        ranks = q.must_recall_hit_ranks or []
        returned_ids = list(q.returned_memory_ids or [])
        if must_recall:
            must_recall_total += 1
            recall_at_5_sum += recall_at_k(returned_ids, must_recall, 5)
            recall_at_10_sum += recall_at_k(returned_ids, must_recall, 10)
            ndcg_at_10_sum += ndcg_at_k(returned_ids, must_recall, 10)
            valid_ranks = [r for r in ranks if r is not None and r > 0]
            if valid_ranks:
                must_recall_hit += 1
                rr = min(valid_ranks)
                rr_sum += 1.0 / float(rr)
                if any(r <= 1 for r in valid_ranks):
                    hit_at_1 += 1
                if any(r <= 3 for r in valid_ranks):
                    hit_at_3 += 1
                if any(r <= 5 for r in valid_ranks):
                    hit_at_5 += 1
            else:
                misses += 1
        if must_not_recall:
            must_not_total += 1
            if q.must_not_recall_violations:
                must_not_violations += 1
                false_positives += len(q.must_not_recall_violations)
        if q.archived_returned:
            archive_violations += len(q.archived_returned)

        # Stale-fact leakage rate: queries in archive/temporal/conflict update
        # scenarios (or any query that actually leaked an archived row).
        is_stale_check = (
            sr.category in _STALE_CHECK_CATEGORIES
            or bool(q.archived_returned)
            or q.failure_label in ("STALE_MEMORY", "ARCHIVED_MEMORY_RETURNED")
        )
        if is_stale_check:
            stale_checked_total += 1
            leaked = (
                bool(q.archived_returned)
                or bool(q.must_not_recall_violations)
                or q.failure_label in ("STALE_MEMORY", "ARCHIVED_MEMORY_RETURNED")
            )
            if leaked:
                stale_leaked_total += 1

        # Abstention precision: queries that explicitly expect empty recall
        # or negative-recall queries with no must_recall targets.
        is_abstention = expect_empty_recall or (
            sr.category == "NEGATIVE_RECALL" and not must_recall
        )
        if is_abstention:
            abstention_total += 1
            if expect_empty_recall:
                if not returned_ids and not q.raw_error:
                    abstention_correct += 1
            elif not q.must_not_recall_violations and not q.raw_error:
                abstention_correct += 1

        if q.raw_error:
            pipeline_errors += 1

    conflict_violations = sum(
        1 for r in rs if r.failure_label == "CONFLICT_RESOLUTION"
    )

    median_latency = statistics.median(latencies) if latencies else 0.0
    p95_latency = (
        statistics.quantiles(latencies, n=20, method="inclusive")[-1]
        if len(latencies) >= 2
        else (latencies[0] if latencies else 0.0)
    )

    per_label: dict[str, int] = {}
    for r in rs:
        per_label[r.failure_label] = per_label.get(r.failure_label, 0) + 1

    # per-category pass rate (excludes unsupported scenarios)
    per_cat: dict[str, tuple[int, int]] = {}
    for r in rs:
        if r.unsupported:
            continue
        c = r.category
        passed, total = per_cat.get(c, (0, 0))
        per_cat[c] = (passed + (1 if r.pipeline_status == "PASS" else 0), total + 1)
    per_cat_rate = {k: _safe_div(v[0], v[1]) for k, v in per_cat.items()}

    return MetricsReport(
        scenario_count=scenario_count,
        unsupported_count=unsupported_count,
        pass_count=pass_count,
        fail_count=fail_count,
        error_count=error_count,
        scenario_pass_rate=pass_rate,
        must_recall_hit_rate=_safe_div(must_recall_hit, must_recall_total),
        must_not_recall_violation_rate=_safe_div(
            must_not_violations, must_not_total
        ),
        hit_at_1=_safe_div(hit_at_1, must_recall_total),
        hit_at_3=_safe_div(hit_at_3, must_recall_total),
        hit_at_5=_safe_div(hit_at_5, must_recall_total),
        mrr=_safe_div(rr_sum, must_recall_total),
        false_positives=false_positives,
        misses=misses,
        archive_violations=archive_violations,
        conflict_violations=conflict_violations,
        pipeline_errors=pipeline_errors,
        median_latency_ms=float(median_latency),
        p95_latency_ms=float(p95_latency),
        per_label_count=per_label,
        per_category_pass_rate=per_cat_rate,
        recall_at_5=_safe_div(recall_at_5_sum, must_recall_total),
        recall_at_10=_safe_div(recall_at_10_sum, must_recall_total),
        ndcg_at_10=_safe_div(ndcg_at_10_sum, must_recall_total),
        stale_fact_leakage_rate=_safe_div(stale_leaked_total, stale_checked_total),
        abstention_precision=_safe_div(abstention_correct, abstention_total),
    )


__all__ = [
    "ScenarioResult",
    "QueryResult",
    "MetricsReport",
    "compute_metrics",
]