"""Per-stage recall latency telemetry (in-memory ring buffer, PII-free).

Records timing breakdowns across ``V3Core.prefetch`` and ``recall_pool``
so operators and ``v3_health`` can inspect real P50/P95/max stage latencies
without logging query text.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

STAGE_KEYS: tuple[str, ...] = (
    "total_ms",
    "embed_ms",
    "keyword_ms",
    "vector_ms",
    "topic_ms",
    "yin_notes_ms",
    "fusion_ms",
    "rerank_ms",
)


@dataclass
class RecallTimingRecord:
    """One recall execution timing sample (query text is never stored)."""

    total_ms: float = 0.0
    embed_ms: float = 0.0
    keyword_ms: float = 0.0
    vector_ms: float = 0.0
    topic_ms: float = 0.0
    yin_notes_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    fast_lane: bool = False
    hit_count: int = 0
    timed_out: bool = False
    rerank_skipped: bool = False
    abstained: bool = False
    abstention_dropped_count: int = 0
    source: str = "recall_pool"
    recorded_at: float = field(default_factory=time.time)

    def to_compact_dict(self) -> dict[str, Any]:
        return {
            "total_ms": round(float(self.total_ms), 2),
            "embed_ms": round(float(self.embed_ms), 2),
            "keyword_ms": round(float(self.keyword_ms), 2),
            "vector_ms": round(float(self.vector_ms), 2),
            "topic_ms": round(float(self.topic_ms), 2),
            "yin_notes_ms": round(float(self.yin_notes_ms), 2),
            "fusion_ms": round(float(self.fusion_ms), 2),
            "rerank_ms": round(float(self.rerank_ms), 2),
            "fast_lane": bool(self.fast_lane),
            "hit_count": int(self.hit_count),
            "timed_out": bool(self.timed_out),
            "rerank_skipped": bool(self.rerank_skipped),
            "abstained": bool(self.abstained),
            "abstention_dropped_count": max(0, int(self.abstention_dropped_count or 0)),
            "source": str(self.source or "recall_pool"),
            "recorded_at": round(float(self.recorded_at), 3),
        }


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = rank - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


class RecallLatencyTracker:
    """Thread-safe bounded ring buffer of ``RecallTimingRecord`` samples."""

    def __init__(self, capacity: int = 200) -> None:
        self._capacity = max(1, int(capacity))
        self._lock = threading.Lock()
        self._records: deque[RecallTimingRecord] = deque(maxlen=self._capacity)

    def record(self, rec: RecallTimingRecord | None = None, **kwargs: Any) -> RecallTimingRecord:
        item = rec if rec is not None else RecallTimingRecord(**kwargs)
        with self._lock:
            self._records.append(item)
        return item

    def reset(self) -> None:
        with self._lock:
            self._records.clear()

    def snapshot(self, window: int = 200) -> dict[str, Any]:
        w = max(1, int(window))
        with self._lock:
            items = list(self._records)[-w:]

        count = len(items)
        if count == 0:
            return {
                "sample_count": 0,
                "fast_lane_count": 0,
                "timeout_count": 0,
                "rerank_skipped_count": 0,
                "abstention_count": 0,
                "abstention_dropped_total": 0,
                "abstention_rate": 0.0,
                "stages": {},
                "recent": [],
            }

        stages: dict[str, dict[str, float]] = {}
        for key in STAGE_KEYS:
            vals = sorted(max(0.0, float(getattr(it, key, 0.0))) for it in items)
            stages[key] = {
                "p50_ms": round(_percentile(vals, 50.0), 2),
                "p95_ms": round(_percentile(vals, 95.0), 2),
                "avg_ms": round(sum(vals) / count, 2),
                "max_ms": round(vals[-1], 2),
            }

        abstention_count = sum(1 for it in items if it.abstained)
        abstention_dropped_total = sum(
            max(0, int(getattr(it, "abstention_dropped_count", 0) or 0))
            for it in items
        )
        return {
            "sample_count": count,
            "fast_lane_count": sum(1 for it in items if it.fast_lane),
            "timeout_count": sum(1 for it in items if it.timed_out),
            "rerank_skipped_count": sum(1 for it in items if it.rerank_skipped),
            "abstention_count": abstention_count,
            "abstention_dropped_total": abstention_dropped_total,
            "abstention_rate": round(abstention_count / count, 4),
            "stages": stages,
            "recent": [it.to_compact_dict() for it in items[-5:]],
        }


_DEFAULT_TRACKER = RecallLatencyTracker(capacity=200)


def get_recall_telemetry() -> RecallLatencyTracker:
    """Return the process-wide recall latency tracker singleton."""
    return _DEFAULT_TRACKER


__all__ = [
    "STAGE_KEYS",
    "RecallTimingRecord",
    "RecallLatencyTracker",
    "get_recall_telemetry",
]
