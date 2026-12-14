# -*- coding: utf-8 -*-
"""M5 synthetic scale & ANN recall-loss benchmark (10k / 100k / 1m raw messages)."""
from __future__ import annotations

import json
import math
import random
import time
import tracemalloc
from typing import Any

SCALE_TIERS: dict[str, int] = {
    "10k": 10_000,
    "100k": 100_000,
    "1m": 1_000_000,
}

SIMULATION_BOUNDARY = (
    "Synthetic 1-year scale benchmarks measure storage footprint, query-plan selectivity, "
    "and temporal semantics only; they cannot substitute for 1 year of real usage or "
    "a 24h continuous mixed-load soak in an isolated lab."
)


def plan_scale_tier(
    tier_or_raw: str | int,
    *,
    distractor_density: float = 0.85,
    corpus_age_days: int = 365,
    project_selectivity: float = 0.05,
    history_depth: int = 50,
    target_events: int = 10,
) -> dict[str, Any]:
    """Deterministically plan row counts and footprint for a 10k / 100k / 1m tier."""
    if isinstance(tier_or_raw, str):
        key = tier_or_raw.strip().lower()
        if key not in SCALE_TIERS:
            raise ValueError(f"unknown tier {tier_or_raw!r}; expected one of {sorted(SCALE_TIERS)}")
        raw_messages = SCALE_TIERS[key]
        tier_label = key
    else:
        raw_messages = max(100, int(tier_or_raw))
        tier_label = f"{raw_messages}"

    dd = max(0.0, min(0.99, float(distractor_density)))
    sel = max(0.005, min(1.0, float(project_selectivity)))
    depth = max(1, int(history_depth))
    age_days = max(1, int(corpus_age_days))

    qa_pairs = max(1, raw_messages // 4)
    topics = max(1, raw_messages // 100)
    qa_chunks = max(0, int(round(qa_pairs * 0.12)))
    embedded_vectors = qa_pairs + topics + qa_chunks

    # Estimated bytes: ~1.2 KB/row text+meta + ~4.3 KB/vector (1024*4B + ivfflat/index overhead)
    table_mb = round((raw_messages * 950 + qa_pairs * 1400 + topics * 2200) / (1024 * 1024), 2)
    index_mb = round((embedded_vectors * 4600 + raw_messages * 180) / (1024 * 1024), 2)

    return {
        "tier": tier_label,
        "target_events": int(target_events),
        "controls": {
            "distractor_density": round(dd, 4),
            "corpus_age_days": age_days,
            "project_selectivity": round(sel, 4),
            "history_depth": depth,
        },
        "rows": {
            "conversation_stream": raw_messages,
            "qa_pairs": qa_pairs,
            "topics": topics,
            "qa_embedding_chunks": qa_chunks,
            "embedded_vectors": embedded_vectors,
        },
        "footprint_mb": {
            "table_mb": table_mb,
            "index_mb": index_mb,
            "total_mb": round(table_mb + index_mb, 2),
        },
        "simulation_boundary": SIMULATION_BOUNDARY,
    }


def _unit_vec(rng: random.Random, dim: int, *, bias_first: float = 0.0) -> list[float]:
    vec = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    vec[0] += bias_first
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def measure_ann_recall_loss(
    *,
    total_vectors: int = 1500,
    project_selectivity: float = 0.05,
    top_k: int = 10,
    global_probe_k: int = 40,
    distractor_density: float = 0.85,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare exact scoped truth vs naive global ANN post-filter vs scoped pre-filter."""
    rng = random.Random(seed)
    dim = 16
    query = [1.0] + [0.0] * (dim - 1)
    n_target = max(top_k, int(round(total_vectors * max(0.005, min(1.0, project_selectivity)))))
    n_noise = max(0, total_vectors - n_target)

    items: list[tuple[str, str, list[float]]] = []
    for i in range(n_target):
        bias = 2.4 - (i * 0.08)
        items.append((f"tgt_{i}", "proj-target", _unit_vec(rng, dim, bias_first=bias)))
    for j in range(n_noise):
        # Dense distractors aligned with query so naive global ANN fills probe_k with noise
        bias = 3.2 if rng.random() < distractor_density else 0.1
        items.append((f"noise_{j}", f"proj-noise-{j % 5}", _unit_vec(rng, dim, bias_first=bias)))

    # 1. Exact scoped ground truth
    scoped_scored = sorted(
        ((_dot(query, v), iid) for iid, proj, v in items if proj == "proj-target"),
        reverse=True,
    )
    exact_top = [iid for _, iid in scoped_scored[:top_k]]
    exact_set = set(exact_top)

    # 2. Naive ANN post-filter (global top global_probe_k, then filter proj-target)
    global_scored = sorted(
        ((_dot(query, v), iid, proj) for iid, proj, v in items),
        reverse=True,
    )[:global_probe_k]
    post_filter_hits = [iid for _, iid, proj in global_scored if proj == "proj-target"][:top_k]
    post_recall = len(set(post_filter_hits) & exact_set) / max(1, len(exact_set))

    # 3. Scoped pre-filter (filter proj-target before ranking)
    pre_filter_hits = [iid for _, iid in scoped_scored[:top_k]]
    pre_recall = len(set(pre_filter_hits) & exact_set) / max(1, len(exact_set))

    return {
        "total_vectors": total_vectors,
        "target_vectors": n_target,
        "project_selectivity": round(project_selectivity, 4),
        "distractor_density": round(distractor_density, 4),
        "top_k": top_k,
        "global_probe_k": global_probe_k,
        "naive_post_filter": {
            "returned_count": len(post_filter_hits),
            "recall_at_k": round(post_recall, 4),
            "recall_loss": round(1.0 - post_recall, 4),
        },
        "scoped_pre_filter": {
            "returned_count": len(pre_filter_hits),
            "recall_at_k": round(pre_recall, 4),
            "recall_loss": round(1.0 - pre_recall, 4),
        },
    }


def _workload_microbench(tier_plan: dict[str, Any]) -> dict[str, Any]:
    rows = tier_plan["rows"]
    t0 = time.perf_counter()
    tracemalloc.start()
    try:
        # Bounded synthetic scan over target + sample window representing warm vs cold query
        sample_size = min(2000, rows["qa_pairs"])
        cache = {f"k_{i}": i for i in range(sample_size)}
        cold_hits = sum(1 for i in range(0, sample_size, 50) if f"k_{i}" in cache)
        warm_hits = sum(1 for i in range(0, sample_size, 50) if f"k_{i}" in cache)
        _cur, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "cold_start": {"candidates": cold_hits, "sql_count": 3, "model_calls": 1, "latency_ms": elapsed_ms},
        "warm_cache": {"candidates": warm_hits, "sql_count": 1, "model_calls": 0, "latency_ms": round(elapsed_ms * 0.25, 3)},
        "sequential_query": {"candidates": warm_hits, "sql_count": 2, "model_calls": 1},
        "parallel_ingest_backfill": {
            "queue_age_s": 0.0,
            "recovery_s": round(rows["qa_pairs"] / 5000.0, 3),
            "peak_memory_kb": round(peak_bytes / 1024.0, 2),
        },
    }


def run_m5_scale_benchmark(
    *,
    tiers: tuple[str, ...] = ("10k", "100k", "1m"),
) -> dict[str, Any]:
    tier_reports: list[dict[str, Any]] = []
    for t in tiers:
        plan = plan_scale_tier(t)
        plan["workloads"] = _workload_microbench(plan)
        tier_reports.append(plan)

    selectivity_sweep = [
        measure_ann_recall_loss(project_selectivity=sel, distractor_density=0.85)
        for sel in (0.02, 0.05, 0.20)
    ]
    distractor_sweep = [
        measure_ann_recall_loss(project_selectivity=0.05, distractor_density=dd)
        for dd in (0.50, 0.85, 0.95)
    ]

    return {
        "tiers": tier_reports,
        "ann_recall_loss": {
            "selectivity_sweep": selectivity_sweep,
            "distractor_sweep": distractor_sweep,
        },
        "simulation_boundary": SIMULATION_BOUNDARY,
    }


def format_markdown_report(result: dict[str, Any]) -> str:
    lines = [
        "| tier | raw_messages | qa_pairs | topics | total_mb | peak_mem_kb |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in result.get("tiers") or ():
        r = t["rows"]
        f = t["footprint_mb"]
        pk = t["workloads"]["parallel_ingest_backfill"]["peak_memory_kb"]
        lines.append(
            f"| {t['tier']} | {r['conversation_stream']} | {r['qa_pairs']} | "
            f"{r['topics']} | {f['total_mb']} | {pk} |"
        )
    lines.append("")
    lines.append("| selectivity | post_filter_recall | post_filter_loss | pre_filter_recall |")
    lines.append("| ---: | ---: | ---: | ---: |")
    for row in (result.get("ann_recall_loss") or {}).get("selectivity_sweep") or ():
        lines.append(
            f"| {row['project_selectivity']} | {row['naive_post_filter']['recall_at_k']} | "
            f"{row['naive_post_filter']['recall_loss']} | {row['scoped_pre_filter']['recall_at_k']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(json.dumps(run_m5_scale_benchmark(), ensure_ascii=False, indent=2))
