"""Metrics and failure taxonomy for the LongMemEval offline recall harness.

Emits unified offline retrieval metrics across all five LongMemEval abilities:
  * ``recall_at_5`` / ``recall_at_10``
  * ``hit_at_5`` / ``hit_at_10``
  * ``mrr``
  * ``ndcg_at_10``
  * ``stale_fact_leakage_rate`` (for ``knowledge_updates``)
  * ``abstention_precision`` (for ``abstention``)
  * ``median_latency_ms`` / ``p95_latency_ms``
  * ``failure_taxonomy`` (``per_label_count``)
  * ``per_ability`` breakdown

Standard library only — zero external dependencies.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Final, Sequence

from eval.unified_metrics import (
    median_latency_ms,
    ndcg_at_k,
    p95_latency_ms,
    recall_at_k,
    safe_div,
)

from .dataset import ABILITIES


# ---------------------------------------------------------------------------
# Failure taxonomy
# ---------------------------------------------------------------------------

PASS: Final[str] = "PASS"
NOT_RETRIEVED: Final[str] = "NOT_RETRIEVED"
RANKED_TOO_LOW: Final[str] = "RANKED_TOO_LOW"
STALE_FACT_LEAKED: Final[str] = "STALE_FACT_LEAKED"
FALSE_RECALL_ABSTENTION: Final[str] = "FALSE_RECALL_ABSTENTION"
PARTIAL_MULTI_SESSION: Final[str] = "PARTIAL_MULTI_SESSION"
PIPELINE_ERROR: Final[str] = "PIPELINE_ERROR"

ALL_FAILURE_LABELS: Final[tuple[str, ...]] = (
    PASS,
    NOT_RETRIEVED,
    RANKED_TOO_LOW,
    STALE_FACT_LEAKED,
    FALSE_RECALL_ABSTENTION,
    PARTIAL_MULTI_SESSION,
    PIPELINE_ERROR,
)


def classify_case_failure(
    *,
    ability: str,
    gold_session_ids: Sequence[str],
    stale_session_ids: Sequence[str],
    ranked_session_ids: Sequence[str],
    is_abstention: bool,
    status: str = "ok",
    top_k: int = 5,
) -> str:
    """Classify a single LongMemEval case into a failure taxonomy label."""
    if status != "ok":
        return PIPELINE_ERROR

    ranked = list(ranked_session_ids)
    top = ranked[: max(1, int(top_k))]

    if is_abstention or ability == "abstention":
        return PASS if len(top) == 0 else FALSE_RECALL_ABSTENTION

    gold = set(gold_session_ids)
    stale = set(stale_session_ids)

    if not gold:
        return PASS

    # Check stale-fact leakage on knowledge updates: stale session appears
    # above the first gold session (or gold is missing while stale is returned).
    if stale:
        gold_ranks = [i + 1 for i, sid in enumerate(ranked) if sid in gold]
        stale_ranks = [i + 1 for i, sid in enumerate(top) if sid in stale]
        if stale_ranks:
            first_gold = min(gold_ranks) if gold_ranks else 10**9
            if min(stale_ranks) < first_gold:
                return STALE_FACT_LEAKED

    found_any = [i + 1 for i, sid in enumerate(ranked) if sid in gold]
    if not found_any:
        return NOT_RETRIEVED

    found_in_top = {sid for sid in top if sid in gold}
    if not found_in_top:
        return RANKED_TOO_LOW

    if ability in ("multi_session_reasoning", "temporal_reasoning") and len(gold) > 1:
        if len(found_in_top) < len(gold):
            return PARTIAL_MULTI_SESSION

    return PASS


@dataclasses.dataclass(frozen=True)
class LongMemEvalMetricsReport:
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
    per_label_count: dict[str, int]
    per_ability: dict[str, dict[str, Any]]
    split: str = "all"

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "question_count": int(self.question_count),
            "pass_count": int(self.pass_count),
            "pass_rate": round(float(self.pass_rate), 6),
            "recall_at_5": round(float(self.recall_at_5), 6),
            "recall_at_10": round(float(self.recall_at_10), 6),
            "hit_at_5": round(float(self.hit_at_5), 6),
            "hit_at_10": round(float(self.hit_at_10), 6),
            "mrr": round(float(self.mrr), 6),
            "ndcg_at_10": round(float(self.ndcg_at_10), 6),
            "stale_fact_leakage_rate": round(float(self.stale_fact_leakage_rate), 6),
            "abstention_precision": round(float(self.abstention_precision), 6),
            "median_latency_ms": round(float(self.median_latency_ms), 4),
            "p95_latency_ms": round(float(self.p95_latency_ms), 4),
            "per_label_count": dict(self.per_label_count),
            "per_ability": dict(self.per_ability),
        }


def compute_metrics(
    cases: Sequence[Any],
    *,
    split: str = "all",
    top_k: int = 5,
) -> LongMemEvalMetricsReport:
    """Compute unified LongMemEval metrics over a sequence of ``LongMemEvalCaseRecord``."""
    items = list(cases)
    total = len(items)
    pass_count = 0

    retrieval_count = 0
    r5_sum = 0.0
    r10_sum = 0.0
    h5_count = 0
    h10_count = 0
    mrr_sum = 0.0
    ndcg10_sum = 0.0

    stale_total = 0
    stale_leaked = 0
    abs_total = 0
    abs_correct = 0

    latencies: list[float] = []
    per_label: dict[str, int] = {}
    by_ability: dict[str, list[Any]] = {ab: [] for ab in ABILITIES}

    for c in items:
        ability = str(getattr(c, "ability", ""))
        by_ability.setdefault(ability, []).append(c)
        latencies.append(float(getattr(c, "elapsed_ms", 0.0) or 0.0))

        ranked = list(getattr(c, "ranked_session_ids", ()) or ())
        gold = list(getattr(c, "gold_session_ids", ()) or ())
        stale = list(getattr(c, "stale_session_ids", ()) or ())
        is_abs = bool(getattr(c, "is_abstention", False)) or ability == "abstention"
        status = str(getattr(c, "status", "ok") or "ok")

        label = getattr(c, "failure_label", "") or classify_case_failure(
            ability=ability,
            gold_session_ids=gold,
            stale_session_ids=stale,
            ranked_session_ids=ranked,
            is_abstention=is_abs,
            status=status,
            top_k=top_k,
        )
        per_label[label] = per_label.get(label, 0) + 1
        if label == PASS:
            pass_count += 1

        if is_abs:
            abs_total += 1
            if len(ranked[: max(1, int(top_k))]) == 0 and status == "ok":
                abs_correct += 1
        elif gold:
            retrieval_count += 1
            r5_sum += recall_at_k(ranked, gold, 5)
            r10_sum += recall_at_k(ranked, gold, 10)
            ndcg10_sum += ndcg_at_k(ranked, gold, 10)
            gold_set = set(gold)
            if any(sid in gold_set for sid in ranked[:5]):
                h5_count += 1
            if any(sid in gold_set for sid in ranked[:10]):
                h10_count += 1
            first_rank = next(
                (i + 1 for i, sid in enumerate(ranked[:10]) if sid in gold_set),
                None,
            )
            if first_rank is not None:
                mrr_sum += 1.0 / float(first_rank)

        if stale or ability == "knowledge_updates":
            stale_total += 1
            stale_set = set(stale)
            gold_set = set(gold)
            top_ranked = ranked[: max(1, int(top_k))]
            stale_ranks = [i + 1 for i, sid in enumerate(top_ranked) if sid in stale_set]
            gold_ranks = [i + 1 for i, sid in enumerate(ranked) if sid in gold_set]
            if stale_ranks:
                first_gold = min(gold_ranks) if gold_ranks else 10**9
                if min(stale_ranks) < first_gold:
                    stale_leaked += 1

    per_ability_out: dict[str, dict[str, Any]] = {}
    for ab in ABILITIES:
        subset = by_ability.get(ab, [])
        n_ab = len(subset)
        ab_pass = 0
        ab_r5 = 0.0
        ab_r10 = 0.0
        ab_ndcg10 = 0.0
        ab_mrr = 0.0
        ab_ret = 0
        for c in subset:
            ranked = list(getattr(c, "ranked_session_ids", ()) or ())
            gold = list(getattr(c, "gold_session_ids", ()) or ())
            stale = list(getattr(c, "stale_session_ids", ()) or ())
            is_abs = bool(getattr(c, "is_abstention", False)) or ab == "abstention"
            status = str(getattr(c, "status", "ok") or "ok")
            lbl = getattr(c, "failure_label", "") or classify_case_failure(
                ability=ab,
                gold_session_ids=gold,
                stale_session_ids=stale,
                ranked_session_ids=ranked,
                is_abstention=is_abs,
                status=status,
                top_k=top_k,
            )
            if lbl == PASS:
                ab_pass += 1
            if not is_abs and gold:
                ab_ret += 1
                ab_r5 += recall_at_k(ranked, gold, 5)
                ab_r10 += recall_at_k(ranked, gold, 10)
                ab_ndcg10 += ndcg_at_k(ranked, gold, 10)
                gold_set = set(gold)
                fr = next((i + 1 for i, sid in enumerate(ranked[:10]) if sid in gold_set), None)
                if fr is not None:
                    ab_mrr += 1.0 / float(fr)
        per_ability_out[ab] = {
            "count": n_ab,
            "pass_count": ab_pass,
            "pass_rate": round(safe_div(ab_pass, n_ab), 6),
            "recall_at_5": round(safe_div(ab_r5, ab_ret), 6) if ab_ret else None,
            "recall_at_10": round(safe_div(ab_r10, ab_ret), 6) if ab_ret else None,
            "mrr": round(safe_div(ab_mrr, ab_ret), 6) if ab_ret else None,
            "ndcg_at_10": round(safe_div(ab_ndcg10, ab_ret), 6) if ab_ret else None,
        }

    return LongMemEvalMetricsReport(
        question_count=total,
        pass_count=pass_count,
        pass_rate=safe_div(pass_count, total),
        recall_at_5=safe_div(r5_sum, retrieval_count),
        recall_at_10=safe_div(r10_sum, retrieval_count),
        hit_at_5=safe_div(h5_count, retrieval_count),
        hit_at_10=safe_div(h10_count, retrieval_count),
        mrr=safe_div(mrr_sum, retrieval_count),
        ndcg_at_10=safe_div(ndcg10_sum, retrieval_count),
        stale_fact_leakage_rate=safe_div(stale_leaked, stale_total),
        abstention_precision=safe_div(abs_correct, abs_total),
        median_latency_ms=median_latency_ms(latencies),
        p95_latency_ms=p95_latency_ms(latencies),
        per_label_count=per_label,
        per_ability=per_ability_out,
        split=split,
    )


__all__ = [
    "ALL_FAILURE_LABELS",
    "FALSE_RECALL_ABSTENTION",
    "NOT_RETRIEVED",
    "PARTIAL_MULTI_SESSION",
    "PASS",
    "PIPELINE_ERROR",
    "RANKED_TOO_LOW",
    "STALE_FACT_LEAKED",
    "LongMemEvalMetricsReport",
    "classify_case_failure",
    "compute_metrics",
]
