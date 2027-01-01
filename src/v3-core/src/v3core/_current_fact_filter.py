# -*- coding: utf-8 -*-
"""v3core._current_fact_filter — shared internal current-fact filtering helpers.

Centralizes M03 derived suppression orchestration, scoped QA invalidation clause
construction + TTL caching, Topic V2 supersession ranking guard orchestration,
and ``_fetch_facts`` sidecar filtering across recall and search entry points.

Contract:
  * Always look up ``table_installed``, ``read_suppression_cursor``,
    ``read_suppression``, ``log_degraded``, and ``suppress_topic_hits`` via the
    ``derived_suppression`` module object so test monkeypatches on
    ``v3core.derived_suppression.*`` continue to intercept calls.
  * Preserve fail-open semantics on sidecar read failures and emit the
    ``suppression_degraded=True`` WARNING marker via
    ``derived_suppression.log_degraded``.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Optional

from . import config as _config
from . import derived_suppression
from .derived_invalidation import _INVALIDATION_TABLE

logger = logging.getLogger("v3core._current_fact_filter")

_SCOPED_INV_CACHE_TTL_S = 30.0
_SCOPED_INV_CACHE: dict[str, tuple[float, bool]] = {}
_SCOPED_INV_CACHE_LOCK = threading.Lock()


def _is_real_pg_cursor(cursor: Any) -> bool:
    """Detect a DB-API PostgreSQL cursor without trusting a fake cursor."""
    return callable(getattr(cursor, "mogrify", None))


def clear_scoped_qa_invalidation_cache() -> None:
    """Clear the process-local ``_scoped_qa_invalidation_clause`` TTL cache."""
    with _SCOPED_INV_CACHE_LOCK:
        _SCOPED_INV_CACHE.clear()


def _scoped_qa_invalidation_clause(cur: Any, alias: str = "q") -> str:
    """Return a SQL ``AND NOT EXISTS`` predicate excluding invalidated QA rows."""
    real_cur = _is_real_pg_cursor(cur)
    dsn_key = str(getattr(getattr(cur, "connection", None), "dsn", "") or "") if real_cur else ""
    has_inv: bool | None = None
    if real_cur and dsn_key:
        now = time.monotonic()
        with _SCOPED_INV_CACHE_LOCK:
            cached = _SCOPED_INV_CACHE.get(dsn_key)
            if cached is not None and (now - cached[0]) < _SCOPED_INV_CACHE_TTL_S:
                has_inv = cached[1]
    if has_inv is None:
        try:
            cur.execute("SELECT to_regclass('public.derived_memory_invalidations')")
            row = cur.fetchone()
            has_inv = bool(row and row[0])
            if real_cur and dsn_key:
                with _SCOPED_INV_CACHE_LOCK:
                    _SCOPED_INV_CACHE[dsn_key] = (time.monotonic(), has_inv)
        except Exception:
            has_inv = False
    if has_inv:
        return (
            f" AND NOT EXISTS ("
            f"SELECT 1 FROM public.derived_memory_invalidations d "
            f"WHERE d.canonical_qa_id = {alias}.id)"
        )
    return ""


def filter_observation_note_rows(
    cur: Any,
    parent_rows: list,
    child_rows: list,
    *,
    where: str = "recall_pool observation_notes lane",
    log: Optional[logging.Logger] = None,
) -> tuple[list, list, list[str], bool]:
    """Apply M03 observation-note suppression to parent and child candidate rows.

    Returns ``(kept_parents, kept_children, dropped_sids, degraded)``.
    """
    drops: list[str] = []
    degraded = False
    if not derived_suppression.table_installed(cur):
        return parent_rows, child_rows, drops, degraded

    obs_sup = derived_suppression.read_suppression_cursor(
        cur, derived_suppression.DERIVED_KIND_OBSERVER_NOTE
    )
    degraded = bool(derived_suppression.log_degraded(obs_sup, where, log or logger))
    if not obs_sup.ids:
        return parent_rows, child_rows, drops, degraded

    kept_parents = []
    for pr in parent_rows:
        if pr and pr[0] is not None and str(pr[0]) in obs_sup.ids:
            drops.append(f"note:{pr[1]}")
            continue
        kept_parents.append(pr)

    kept_children = []
    for cr in child_rows:
        if cr and cr[0] is not None and str(cr[0]) in obs_sup.ids:
            drops.append(f"note:{cr[1]}")
            continue
        kept_children.append(cr)

    return kept_parents, kept_children, drops, degraded


def suppress_topic_hits(
    hits: dict,
    pg: Any,
    *,
    where: str = "recall_pool topic lane",
    log: Optional[logging.Logger] = None,
) -> tuple[list[str], bool]:
    """Orchestrate M03 topic suppression over a ``recall_pool`` ``hits`` dict.

    Mutates ``hits`` in place and returns ``(removed_source_ids, degraded)``.
    """
    sup = derived_suppression.read_suppression(pg, derived_suppression.DERIVED_KIND_TOPIC)
    degraded = bool(derived_suppression.log_degraded(sup, where, log or logger))
    removed = derived_suppression.suppress_topic_hits(hits, sup)
    return removed, degraded


def filter_topic_matches(
    topic_matches: list,
    pg: Any,
    *,
    where: str = "v3_search topic lane",
    log: Optional[logging.Logger] = None,
) -> tuple[list, list[str], bool]:
    """Filter ``TopicRecall.match`` ``(sim, topic)`` pairs via M03 topic suppression.

    Fails open on sidecar read errors and emits ``suppression_degraded=True``.
    Returns ``(kept_matches, removed_source_ids, degraded)``.
    """
    if not topic_matches:
        return [], [], False

    sup = derived_suppression.read_suppression(pg, derived_suppression.DERIVED_KIND_TOPIC)
    degraded = bool(derived_suppression.log_degraded(sup, where, log or logger))
    if not sup.ids:
        return list(topic_matches), [], degraded

    kept: list = []
    removed: list[str] = []
    for item in topic_matches:
        topic = item[1] if isinstance(item, (tuple, list)) and len(item) >= 2 else None
        tid = topic.get("id") if isinstance(topic, dict) else None
        if tid is not None and sup.suppresses(tid):
            removed.append(f"{derived_suppression.TOPIC_SOURCE_PREFIX}{tid}")
            continue
        kept.append(item)
    return kept, removed, degraded


def apply_topic_v2_supersession_guard(
    scored: list,
    *,
    query: str,
    pg: Any,
    config: Any = None,
    trace: Any = None,
    probe_fn: Any = None,
    log: Optional[logging.Logger] = None,
    safe_err: Any = None,
) -> Any:
    """Orchestrate Topic V2 freshness / supersession ranking guard on ``scored`` hits."""
    try:
        from .topic_v2 import (
            apply_topic_v2_ranking_guard,
            fetch_pg_superseded_qa_ids,
        )

        pg_sup_qas: set[int] = set()
        recalled_qids = [
            int(h.source_id[3:])
            for h in scored
            if getattr(h, "kind", "") == "qa"
            and isinstance(getattr(h, "source_id", ""), str)
            and h.source_id.startswith("qa_")
            and h.source_id[3:].isdigit()
        ]
        if recalled_qids:
            tv2_state_dir = None
            try:
                tv2_state_dir = _config._resolve_data_dir(config)
            except Exception:
                tv2_state_dir = None
            pg_sup_qas = fetch_pg_superseded_qa_ids(
                pg, recalled_qids, state_dir=tv2_state_dir
            )

        return apply_topic_v2_ranking_guard(
            scored,
            query=query,
            trace=trace,
            probe_fn=probe_fn,
            extra_superseded_qa_ids=pg_sup_qas,
        )
    except Exception as exc:
        err_str = safe_err(exc)[:120] if callable(safe_err) else str(exc)[:120]
        (log or logger).debug("topic_v2 ranking guard failed (skipped): %s", err_str)
        return None


def filter_topic_entry_rows(
    cur: Any,
    rows: list,
    *,
    include_superseded: bool = False,
    where: str = "recall_pool _fetch_facts",
    log: Optional[logging.Logger] = None,
) -> list:
    """Filter ``topic_entries`` rows against ``public.derived_memory_invalidations``.

    When ``include_superseded=True``, all rows are returned unchanged.
    When ``include_superseded=False`` and the invalidation sidecar table is
    installed, drops rows whose ``topic_id`` is suppressed as a derived topic
    or whose ``source_qa_id`` (optional 6th tuple element) has been invalidated.
    Fails open with ``suppression_degraded=True`` on sidecar read failures.
    """
    if include_superseded or not rows:
        return list(rows or [])
    if not derived_suppression.table_installed(cur):
        return list(rows)

    sup = derived_suppression.read_suppression_cursor(
        cur, derived_suppression.DERIVED_KIND_TOPIC
    )
    if derived_suppression.log_degraded(sup, where, log or logger):
        return list(rows)

    kept = []
    qa_ids: list[int] = []
    for row in rows:
        if not row:
            continue
        topic_id = row[0]
        raw_tid = derived_suppression.topic_id_from_source_id(topic_id)
        if sup.suppresses(topic_id) or (raw_tid is not None and sup.suppresses(raw_tid)):
            continue
        kept.append(row)
        if len(row) > 5 and row[5] is not None:
            try:
                qa_ids.append(int(row[5]))
            except (TypeError, ValueError):
                pass

    if not qa_ids or not kept:
        return kept

    unique_qa_ids = sorted(set(qa_ids))
    try:
        cur.execute(
            f"SELECT DISTINCT canonical_qa_id FROM {_INVALIDATION_TABLE} "
            f"WHERE canonical_qa_id = ANY(%s)",
            (unique_qa_ids,),
        )
        inv_qa_rows = cur.fetchall() or []
        inv_qa_ids = {int(r[0]) for r in inv_qa_rows if r and r[0] is not None}
    except Exception as exc:
        degraded_sup = derived_suppression.DerivedSuppression(
            derived_suppression.DERIVED_KIND_TOPIC,
            frozenset(),
            True,
            f"{type(exc).__name__}: {exc}"[:200],
        )
        derived_suppression.log_degraded(degraded_sup, where, log or logger)
        return kept

    if not inv_qa_ids:
        return kept

    filtered = []
    for row in kept:
        if len(row) > 5 and row[5] is not None:
            try:
                if int(row[5]) in inv_qa_ids:
                    continue
            except (TypeError, ValueError):
                pass
        filtered.append(row)
    return filtered


__all__ = [
    "clear_scoped_qa_invalidation_cache",
    "_scoped_qa_invalidation_clause",
    "filter_observation_note_rows",
    "suppress_topic_hits",
    "filter_topic_matches",
    "apply_topic_v2_supersession_guard",
    "filter_topic_entry_rows",
]
