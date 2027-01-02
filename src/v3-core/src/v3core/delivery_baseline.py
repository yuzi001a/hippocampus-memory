"""PII-free observable delivery baseline for memory context injection.

Records sanitized per-turn delivery receipts in a bounded thread-safe ring
buffer so ``v3_get(target="delivery_baseline")`` and ``v3_health`` can inspect
what layers, source IDs, drop reasons, derived-context suspensions, and budget
utilization actually reached the host — without storing query text, memory
content, or secrets.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _utc_iso(ts: float | None = None) -> str:
    if ts is None:
        dt = datetime.now(timezone.utc)
    else:
        dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _sanitize_derived_status(raw: Any) -> dict[str, dict[str, Any]]:
    """Keep only booleans and short reason codes from derived_context_status."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for artifact, info in raw.items():
        if not isinstance(info, dict):
            continue
        reasons = info.get("reasons") or info.get("reason") or ()
        if isinstance(reasons, str):
            reason_list = [reasons[:80]] if reasons else []
        elif isinstance(reasons, (list, tuple, set)):
            reason_list = [str(r)[:80] for r in reasons if r]
        else:
            reason_list = []
        out[str(artifact)[:64]] = {
            "stale": bool(info.get("stale", False)),
            "suspended": bool(info.get("suspended", False) or info.get("stale", False)),
            "rebuild_requested": bool(info.get("rebuild_requested", False)),
            "reasons": reason_list[:8],
        }
    return out


def _sanitize_m2_shadow(raw: Any) -> dict[str, Any] | None:
    """Keep only PII-free aggregate counts and bounded source IDs from m2_shadow."""
    if not isinstance(raw, dict):
        return None
    def _id_list(val: Any) -> list[str]:
        if not isinstance(val, (list, tuple)):
            return []
        return [str(x)[:128] for x in val[:16] if x]

    return {
        "baseline_count": int(raw.get("baseline_count", 0) or 0),
        "shadow_count": int(raw.get("shadow_count", 0) or 0),
        "changed": bool(raw.get("changed", False)),
        "same_source_ratio": round(float(raw.get("same_source_ratio", 0.0) or 0.0), 4),
        "valid_state_ratio": round(float(raw.get("valid_state_ratio", 1.0) or 1.0), 4),
        "stale_suppressed_count": int(raw.get("stale_suppressed_count", 0) or 0),
        "deduped_count": int(raw.get("deduped_count", 0) or 0),
        "long_docs_in_rerank": int(raw.get("long_docs_in_rerank", 0) or 0),
        "window_rescued_count": int(raw.get("window_rescued_count", 0) or 0),
        "added_ids": _id_list(raw.get("added_ids")),
        "dropped_ids": _id_list(raw.get("dropped_ids")),
        "window_rescued_ids": _id_list(raw.get("window_rescued_ids")),
    }


def _sanitize_abstention(raw: Any) -> dict[str, Any] | None:
    """Keep only PII-free booleans and non-negative counts from abstention_metadata."""
    if not isinstance(raw, dict) or not raw:
        return None
    return {
        "enabled": bool(raw.get("enabled", False)),
        "dropped_count": max(0, int(raw.get("dropped_count", 0) or 0)),
        "surviving_count": max(0, int(raw.get("surviving_count", 0) or 0)),
        "abstained": bool(raw.get("abstained", False)),
        "rerank_ran": bool(raw.get("rerank_ran", False)),
    }


@dataclass
class DeliveryReceipt:
    """Sanitized delivery receipt for a single host context assembly call."""

    recorded_at: str = field(default_factory=lambda: _utc_iso())
    session_id: str = ""
    entry_point: str = "build_memory_context"
    host: str = ""
    strategy: str = ""
    scope_mode: str = "unscoped"
    char_budget: int = 0
    delivered_chars: int = 0
    delivered_unit_count: int = 0
    admitted_source_ids: list[str] = field(default_factory=list)
    admitted_layers: dict[str, int] = field(default_factory=dict)
    candidate_count: int = 0
    dropped_total: int = 0
    dropped_by_reason: dict[str, int] = field(default_factory=dict)
    derived_context_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    timed_out: bool = False
    timeout_context: str = ""
    degraded: bool = False
    degraded_reasons: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    m2_shadow: dict[str, Any] | None = None
    abstention: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        budget = max(0, int(self.char_budget))
        chars = max(0, int(self.delivered_chars))
        util = round(min(1.0, chars / budget), 4) if budget > 0 else 0.0
        out = {
            "recorded_at": self.recorded_at,
            "session_id": self.session_id,
            "entry_point": self.entry_point,
            "host": self.host,
            "strategy": self.strategy,
            "scope_mode": self.scope_mode,
            "char_budget": budget,
            "delivered_chars": chars,
            "budget_utilization": util,
            "delivered_unit_count": int(self.delivered_unit_count),
            "admitted_source_ids": list(self.admitted_source_ids),
            "admitted_layers": dict(self.admitted_layers),
            "candidate_count": int(self.candidate_count),
            "dropped_total": int(self.dropped_total),
            "dropped_by_reason": dict(self.dropped_by_reason),
            "derived_context_status": dict(self.derived_context_status),
            "timed_out": bool(self.timed_out),
            "timeout_context": self.timeout_context,
            "degraded": bool(self.degraded),
            "degraded_reasons": list(self.degraded_reasons),
            "elapsed_ms": round(max(0.0, float(self.elapsed_ms)), 2),
        }
        if self.m2_shadow is not None:
            out["m2_shadow"] = dict(self.m2_shadow)
        if self.abstention is not None:
            out["abstention"] = dict(self.abstention)
        return out


def build_receipt_from_trace(
    trace: Any,
    *,
    session_id: str = "",
    entry_point: str = "build_memory_context",
    host: str = "",
    strategy: str = "",
    scope_mode: str = "unscoped",
    char_budget: int = 0,
    delivered_chars: int = 0,
    derived_context_status: Any = None,
    suppression_degraded: bool = False,
    timed_out: bool = False,
    timeout_context: str = "",
    elapsed_ms: float = 0.0,
) -> DeliveryReceipt:
    """Build a sanitized ``DeliveryReceipt`` from a ``RecallTrace``."""
    admitted_ids: list[str] = []
    seen_ids: set[str] = set()
    admitted_layers: dict[str, int] = {}
    dropped_by_reason: dict[str, int] = {}
    candidate_count = 0
    dropped_total = 0

    if trace is not None:
        snaps = getattr(trace, "candidate_snapshots", None)
        if isinstance(snaps, dict):
            candidate_count = len(snaps)
        layout = getattr(trace, "injection_layout", None)
        if isinstance(layout, list):
            for entry in layout:
                if not isinstance(entry, dict):
                    continue
                uid = str(entry.get("unit_id") or "").strip()
                ukind = str(entry.get("unit_kind") or "").strip() or "unknown"
                admitted_layers[ukind] = admitted_layers.get(ukind, 0) + 1
                if uid and uid not in seen_ids and len(admitted_ids) < 32:
                    seen_ids.add(uid)
                    admitted_ids.append(uid[:128])
        drops = getattr(trace, "drop_events", None)
        if isinstance(drops, list):
            dropped_total = len(drops)
            for de in drops:
                code = getattr(de, "code", None)
                code_str = getattr(code, "value", None) or str(code or "UNKNOWN")
                dropped_by_reason[code_str] = dropped_by_reason.get(code_str, 0) + 1
        shadow_diffs = getattr(trace, "shadow_diffs", None)
        m2_shadow = (
            _sanitize_m2_shadow(shadow_diffs.get("m2_shadow"))
            if isinstance(shadow_diffs, dict)
            else None
        )
        abstention = _sanitize_abstention(getattr(trace, "abstention_metadata", None))
    else:
        m2_shadow = None
        abstention = None

    sanitized_derived = _sanitize_derived_status(derived_context_status)
    degraded_reasons: list[str] = []
    if timed_out:
        degraded_reasons.append("prefetch_deadline_exceeded")
    if suppression_degraded:
        degraded_reasons.append("suppression_sidecar_degraded")
    for art, info in sanitized_derived.items():
        if info.get("suspended"):
            degraded_reasons.append(f"derived_suspended:{art}")

    return DeliveryReceipt(
        recorded_at=_utc_iso(time.time()),
        session_id=str(session_id or "")[:128],
        entry_point=str(entry_point or "build_memory_context")[:64],
        host=str(host or "")[:64],
        strategy=str(strategy or "")[:64],
        scope_mode=str(scope_mode or "unscoped")[:32],
        char_budget=max(0, int(char_budget or 0)),
        delivered_chars=max(0, int(delivered_chars or 0)),
        delivered_unit_count=sum(admitted_layers.values()),
        admitted_source_ids=admitted_ids,
        admitted_layers=admitted_layers,
        candidate_count=candidate_count,
        dropped_total=dropped_total,
        dropped_by_reason=dropped_by_reason,
        derived_context_status=sanitized_derived,
        timed_out=bool(timed_out),
        timeout_context=str(timeout_context or "")[:120],
        degraded=bool(degraded_reasons),
        degraded_reasons=degraded_reasons,
        elapsed_ms=max(0.0, float(elapsed_ms or 0.0)),
        m2_shadow=m2_shadow,
        abstention=abstention,
    )


class DeliveryBaselineTracker:
    """Thread-safe bounded ring buffer of ``DeliveryReceipt`` records."""

    def __init__(self, capacity: int = 100) -> None:
        self._capacity = max(1, int(capacity))
        self._lock = threading.Lock()
        self._records: deque[DeliveryReceipt] = deque(maxlen=self._capacity)

    def record(self, receipt: DeliveryReceipt) -> DeliveryReceipt:
        with self._lock:
            self._records.append(receipt)
        return receipt

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    def _filtered(self, session_id: str = "*") -> list[DeliveryReceipt]:
        sid = str(session_id or "*").strip() or "*"
        with self._lock:
            items = list(self._records)
        if sid == "*":
            return items
        return [r for r in items if r.session_id == sid]

    def recent(self, session_id: str = "*", limit: int = 10) -> list[dict[str, Any]]:
        lim = max(1, min(50, int(limit or 10)))
        items = self._filtered(session_id)[-lim:]
        return [r.to_dict() for r in reversed(items)]

    def summary(self, session_id: str = "*", window: int = 50) -> dict[str, Any]:
        w = max(1, int(window or 50))
        items = self._filtered(session_id)[-w:]
        count = len(items)
        if count == 0:
            return {
                "sample_count": 0,
                "empty_delivery_count": 0,
                "timeout_count": 0,
                "degraded_count": 0,
                "derived_suspensions_count": 0,
                "abstained_count": 0,
                "abstention_dropped_total": 0,
                "avg_delivered_chars": 0.0,
                "max_delivered_chars": 0,
                "avg_budget_utilization": 0.0,
                "admitted_layers": {},
                "dropped_by_reason": {},
                "m2_shadow": {
                    "sample_count": 0,
                    "changed_count": 0,
                    "deduped_total": 0,
                    "stale_suppressed_total": 0,
                    "window_rescued_total": 0,
                    "long_docs_in_rerank_total": 0,
                    "avg_same_source_ratio": 0.0,
                    "avg_valid_state_ratio": 0.0,
                },
                "latest": None,
            }

        admitted_layers: dict[str, int] = {}
        dropped_by_reason: dict[str, int] = {}
        util_sum = 0.0
        util_n = 0
        derived_susp = 0
        abstained_count = 0
        abstention_dropped_total = 0
        m2_n = 0
        m2_changed = 0
        m2_deduped = 0
        m2_stale = 0
        m2_rescued = 0
        m2_long_docs = 0
        m2_same_sum = 0.0
        m2_valid_sum = 0.0
        for r in items:
            for k, v in r.admitted_layers.items():
                admitted_layers[k] = admitted_layers.get(k, 0) + int(v)
            for k, v in r.dropped_by_reason.items():
                dropped_by_reason[k] = dropped_by_reason.get(k, 0) + int(v)
            if r.char_budget > 0:
                util_sum += min(1.0, r.delivered_chars / r.char_budget)
                util_n += 1
            if any(v.get("suspended") for v in r.derived_context_status.values()):
                derived_susp += 1
            if isinstance(r.abstention, dict):
                if r.abstention.get("abstained"):
                    abstained_count += 1
                abstention_dropped_total += max(0, int(r.abstention.get("dropped_count", 0) or 0))
            if isinstance(r.m2_shadow, dict):
                m2_n += 1
                if r.m2_shadow.get("changed"):
                    m2_changed += 1
                m2_deduped += int(r.m2_shadow.get("deduped_count", 0) or 0)
                m2_stale += int(r.m2_shadow.get("stale_suppressed_count", 0) or 0)
                m2_rescued += int(r.m2_shadow.get("window_rescued_count", 0) or 0)
                m2_long_docs += int(r.m2_shadow.get("long_docs_in_rerank", 0) or 0)
                m2_same_sum += float(r.m2_shadow.get("same_source_ratio", 0.0) or 0.0)
                m2_valid_sum += float(r.m2_shadow.get("valid_state_ratio", 1.0) or 1.0)

        chars_list = [r.delivered_chars for r in items]
        return {
            "sample_count": count,
            "empty_delivery_count": sum(1 for r in items if r.delivered_chars == 0),
            "timeout_count": sum(1 for r in items if r.timed_out),
            "degraded_count": sum(1 for r in items if r.degraded),
            "derived_suspensions_count": derived_susp,
            "abstained_count": abstained_count,
            "abstention_dropped_total": abstention_dropped_total,
            "avg_delivered_chars": round(sum(chars_list) / count, 2),
            "max_delivered_chars": max(chars_list),
            "avg_budget_utilization": round(util_sum / util_n, 4) if util_n else 0.0,
            "admitted_layers": admitted_layers,
            "dropped_by_reason": dropped_by_reason,
            "m2_shadow": {
                "sample_count": m2_n,
                "changed_count": m2_changed,
                "deduped_total": m2_deduped,
                "stale_suppressed_total": m2_stale,
                "window_rescued_total": m2_rescued,
                "long_docs_in_rerank_total": m2_long_docs,
                "avg_same_source_ratio": round(m2_same_sum / m2_n, 4) if m2_n else 0.0,
                "avg_valid_state_ratio": round(m2_valid_sum / m2_n, 4) if m2_n else 0.0,
            },
            "latest": items[-1].to_dict(),
        }


_DEFAULT_DELIVERY_TRACKER = DeliveryBaselineTracker(capacity=100)


def get_delivery_baseline_tracker() -> DeliveryBaselineTracker:
    """Return the process-wide delivery baseline tracker singleton."""
    return _DEFAULT_DELIVERY_TRACKER


def create_delivery_trace(
    *,
    max_chars: int = 10000,
    budget_ms: int = 6500,
    limit: int = 8,
) -> tuple[Any, Any]:
    """Build a valid, PII-free ``(RecallTrace, LegacyTraceSink)`` pair."""
    from .recall_v2.contracts import (
        ALL_LANES,
        LanePlan,
        QueryContext,
        QueryPlan,
        canonical_algorithm_snapshot,
    )
    from .recall_v2.engine import LegacySink
    from .recall_v2.trace import RecallTrace

    lim = max(1, int(limit or 8))
    bms = max(1, int(budget_ms or 6500))
    mch = max(0, int(max_chars or 10000))
    dl_mono = time.monotonic() + bms / 1000.0
    qid = f"dlv-{uuid.uuid4().hex[:12]}"
    qc = QueryContext(
        query_id=qid,
        query_text="",
        deadline_monotonic=dl_mono,
        budget_ms=bms,
        limit=lim,
        max_chars=mch,
    )
    lanes = tuple(
        LanePlan(
            name=name,
            enabled=True,
            budget_ms=bms,
            deadline_monotonic=dl_mono,
            candidate_limit=lim,
        )
        for name in ALL_LANES
    )
    qp = QueryPlan(
        query_id=qid,
        lanes=lanes,
        deadline_monotonic=dl_mono,
        budget_ms=bms,
        rerank_enabled=False,
        rerank_limit=0,
        final_limit=lim,
        max_chars=mch,
        algorithm=canonical_algorithm_snapshot(),
    )
    trace = RecallTrace(query_context=qc, query_plan=qp)
    return trace, LegacySink(trace)


__all__ = [
    "DeliveryReceipt",
    "DeliveryBaselineTracker",
    "build_receipt_from_trace",
    "create_delivery_trace",
    "get_delivery_baseline_tracker",
]
