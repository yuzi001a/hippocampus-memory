"""QA and topic snapshot fetch, build, cache, lock, warmup, and lookup helpers.

Extracted from ``v3core.recall_pool`` (Stage 2). All patchable hook lookups
(``_qa_snapshot_load``, ``_topic_snapshot_load``, ``_prep_qa_snapshot_rows``,
``_wait_for_snapshot_in_flight``, ``_QA_SNAPSHOT_MAX_SCOPES``,
``_lease_pg_connection``, ``has_table_scope_columns``, ``_import_ahocorasick``,
``_safe_err``) are routed through an optional ``hooks`` parameter defaulting
lazily to ``v3core.recall_pool`` so existing test monkeypatches keep working
without circular imports.
"""
from __future__ import annotations

from collections import OrderedDict
import logging
import threading
from typing import Any, Optional

from ._deadline import (
    DeadlinePoolView,
    PrefetchDeadline,
    PrefetchDeadlineExceeded,
    coerce_deadline,
)
from .memory_scope import (
    QaScopeFilterResolution,
    ReadContext,
    has_table_scope_columns,
    qa_scope_sql_filter,
    read_context_cache_key,
    resolve_qa_scope_sql_filter,
)
from .pg_pool import PgPool

logger = logging.getLogger("v3core.recall_pool")
_DEFAULT_HAS_TABLE_SCOPE_COLUMNS = has_table_scope_columns


def _resolve_hooks(hooks: Any = None) -> Any:
    """Resolve the recall_pool facade lazily to avoid import cycles."""
    if hooks is not None:
        return hooks
    from . import recall_pool as _rp

    return _rp


# === 2026-09-02 P1.3.1: long-term QA snapshot helper ==============
# Designed for the measured long-query shape (47-term full-provider cold path).
# The snapshot is a *performance hint*, not a correctness boundary: it never
# expands recall beyond what the SQL path would return, and it is invalidated
# by any change in (COUNT(*), MAX(id)) on qa_pairs.

def _resolve_qa_snapshot_min_terms(config) -> int:
    """Return the configured qa_snapshot_min_terms threshold; 0 = disabled.

    Tolerant to V3Config / dict / None / missing field. Non-positive values
    disable the snapshot path so callers fall back to the combined/parallel
    SQL path unchanged (preserves A2 worker slot / topic / rerank wiring).
    Default 5 — 5-term boundary / term_frequency tail: 实证默认从 7 下调至 5,
    以在 5435 snapshot 上更早触发 snapshot 路径. integrated 200-case eval
    唯一 5-term locomo:0011 冷跑仍有 ~6502ms 拖尾; 进程内 threshold=5 前 12
    eval=24 calls、max 4072ms、0 deadline、counts unchanged. 显式 1–4 仍走
    snapshot (语义等同于「低于默认」), 0 = 禁用, 显式 32/47 等仅作对照.
    """
    default = 5
    if config is None:
        return default
    try:
        if isinstance(config, dict):
            pf = config.get("prefetch") or {}
            raw_value = pf.get("qa_snapshot_min_terms", default)
        else:
            pf = getattr(config, "prefetch", None)
            raw_value = getattr(pf, "qa_snapshot_min_terms", default) if pf is not None else default
    except (TypeError, AttributeError):
        return default
    # Absent / None / empty-string -> safe default (preserves prior contract).
    if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
        return default
    # Explicit numeric/string "0" disables the snapshot.
    try:
        if isinstance(raw_value, bool):
            # bool is a subclass of int — treat True/False as malformed, not as 0/1.
            return default
        if isinstance(raw_value, str):
            value = int(raw_value.strip())
        else:
            value = int(raw_value)
    except (TypeError, ValueError):
        return default
    # Negative handling: existing safe default/warning contract (silent fallback).
    if value < 0:
        return default
    return value


# Recency-first QA-keyword candidate head cap C + bounded *tail quota* T.
# Per-term head cap C admits the newest C eligible rows by id DESC;
# T extends it with at most T further eligible rows (ranks C+1..C+T, id DESC),
# mirroring ORDER BY id DESC in SQL with deterministic tie-breaking.
#
# Explicit 0 disables the tail; a negative or malformed value falls back to the
# default (never coerced through truthiness).
_QA_TAIL_QUOTA_DEFAULT = 3


def _clamp_qa_tail_quota(value) -> int:
    """Coerce a *direct* ``tail_quota`` argument to a non-negative int.

    Unlike :func:`_resolve_qa_tail_quota` (which applies the configured
    default for a negative/malformed value), a direct per-call argument
    clamps to 0 — a negative quota means "no tail", preserving the legacy
    head-only result exactly.
    """
    if value is None or isinstance(value, bool):
        return 0
    try:
        coerced = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return coerced if coerced > 0 else 0


def _resolve_qa_tail_quota(config) -> int:
    """Return the configured ``prefetch.qa_tail_quota`` (default 3; 0 disables).

    Tolerant to V3Config / PrefetchConfig / raw dict / None / missing field.
    An explicit ``0`` is preserved (it disables the tail); a negative or
    malformed value falls back to the default 3 rather than being coerced
    through truthiness.
    """
    default = _QA_TAIL_QUOTA_DEFAULT
    if config is None:
        return default
    try:
        if isinstance(config, dict):
            pf = config.get("prefetch") or {}
            raw_value = pf.get("qa_tail_quota", default) if isinstance(pf, dict) else default
        else:
            pf = getattr(config, "prefetch", None)
            raw_value = (
                getattr(config, "qa_tail_quota", default)
                if hasattr(config, "qa_tail_quota")
                else (getattr(pf, "qa_tail_quota", default) if pf is not None else default)
            )
    except (TypeError, AttributeError):
        return default
    if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
        return default
    try:
        if isinstance(raw_value, bool):
            # bool is a subclass of int — malformed, not 0/1.
            return default
        if isinstance(raw_value, str):
            value = int(raw_value.strip())
        else:
            value = int(raw_value)
    except (TypeError, ValueError, OverflowError):
        return default
    if value < 0:
        return default
    return value


def _resolve_qa_scope_for_snapshot(
    cursor,
    read_context: ReadContext | None = None,
    *,
    hooks: Any = None,
) -> QaScopeFilterResolution:
    """Resolve fail-closed ``qa_pairs`` scope filtering while respecting hook monkeypatches."""
    h = _resolve_hooks(hooks)
    hook_checker = getattr(h, "has_table_scope_columns", None)
    if hook_checker is not None and hook_checker is not _DEFAULT_HAS_TABLE_SCOPE_COLUMNS:
        return resolve_qa_scope_sql_filter(
            cursor,
            read_context,
            has_scope_columns=bool(hook_checker(cursor, "qa_pairs")),
        )
    return resolve_qa_scope_sql_filter(cursor, read_context)


def _qa_scope_where_clause(
    cursor,
    read_context: ReadContext | None = None,
    *,
    hooks: Any = None,
) -> tuple[str, tuple[Any, ...]]:
    """Return ``(where_clause, params)`` with fail-closed filtering for scoped readers."""
    resolved = _resolve_qa_scope_for_snapshot(cursor, read_context, hooks=hooks)
    if resolved.fail_closed:
        return " WHERE FALSE", ()
    if resolved.sql:
        return f" WHERE {resolved.sql}", resolved.params
    return "", ()


def _prep_qa_snapshot_rows(
    raw_rows: list,
    *,
    bound: Optional[PrefetchDeadline] = None,
    check_every: int = 128,
    context: str = "qa_snapshot_load prep",
) -> tuple[list, list, dict]:
    """Precompute lowercase fields and scan rows for QA snapshot entries."""
    prepped = []
    scan_rows = []
    by_id = {}
    for _i, row in enumerate(raw_rows):
        if bound is not None and check_every and (_i % check_every == 0):
            bound.check(context=context)
        rid = row[0]
        q = row[2] if row[2] is not None else ""
        a_raw = row[3]  # preserve None vs "" distinction for answer IS NOT NULL
        a_text = a_raw if a_raw is not None else ""
        s = row[4] if row[4] is not None else ""
        q_low = q.lower()
        a_low = a_text.lower()
        entry = (rid, row[1], q, a_raw, s, q_low, a_low)
        prepped.append(entry)
        is_elig = a_raw is not None and s is not None and (".trajectory" not in s)
        qa_low = f"{q_low}\x00{a_low}" if q_low and a_low else (q_low or a_low)
        scan_rows.append((rid, is_elig, qa_low))
        by_id[rid] = entry
    return prepped, scan_rows, by_id


class _SnapshotInFlight:
    """Single-flight refresh handle for a QA or topic snapshot cache slot."""

    __slots__ = ("event", "version", "fetch_seq", "fetch_epoch", "scope_key")

    def __init__(
        self,
        *,
        version: Any,
        fetch_seq: int,
        fetch_epoch: int,
        scope_key: Any = None,
    ) -> None:
        self.event = threading.Event()
        self.version = version
        self.fetch_seq = fetch_seq
        self.fetch_epoch = fetch_epoch
        self.scope_key = scope_key


def _ensure_snapshot_slot_state(cache: dict) -> None:
    """Ensure single-flight and monotonic-commit keys exist on a cache slot."""
    if "in_flight" not in cache:
        cache["in_flight"] = None
    if "write_seq" not in cache:
        cache["write_seq"] = 0
    if "next_seq" not in cache:
        cache["next_seq"] = 0
    if "invalidation_epoch" not in cache:
        cache["invalidation_epoch"] = 0


def _acquire_snapshot_lock(
    lock: threading.RLock,
    bound: PrefetchDeadline | None,
    *,
    context: str,
) -> None:
    """Acquire a snapshot slot lock while respecting an optional PrefetchDeadline."""
    if bound is None:
        lock.acquire()
        return
    bound.check(context=context)
    remaining = bound.remaining()
    if remaining <= 0.0:
        bound.check(context=context)
    if not lock.acquire(timeout=remaining):
        bound.check(context=context)
        raise PrefetchDeadlineExceeded(
            f"prefetch internal deadline exceeded waiting for {context} "
            f"(remaining={bound.remaining():.3f}s, budget={bound.budget_s!r}, "
            f"context={context})",
            deadline=bound,
            context=context,
        )


def _wait_for_snapshot_in_flight(
    in_flight: _SnapshotInFlight | None,
    *,
    bound: PrefetchDeadline | None,
    context: str,
) -> None:
    """Wait for a leader snapshot refresh without holding DB leases or slot locks."""
    if in_flight is None:
        return
    if bound is None:
        in_flight.event.wait()
        return
    bound.check(context=context)
    remaining = bound.remaining()
    if remaining <= 0.0:
        bound.check(context=context)
    if not in_flight.event.wait(timeout=remaining):
        bound.check(context=context)
        raise PrefetchDeadlineExceeded(
            f"prefetch internal deadline exceeded waiting for {context} "
            f"(remaining={bound.remaining():.3f}s, budget={bound.budget_s!r}, "
            f"context={context})",
            deadline=bound,
            context=context,
        )


def _release_snapshot_handle(
    cache: dict | None,
    handle: _SnapshotInFlight | None,
) -> None:
    """Idempotently clear a leader handle from ``cache`` and wake all waiters."""
    if cache is None or handle is None:
        return
    lock = cache.get("lock")
    if lock is not None:
        with lock:
            if cache.get("in_flight") is handle:
                cache["in_flight"] = None
    else:
        if cache.get("in_flight") is handle:
            cache["in_flight"] = None
    handle.event.set()


def _release_snapshot_in_flight(fetch_result: Any) -> None:
    """Release a claimed leader handle from a fetch_raw result (no-op for followers/hits)."""
    if not isinstance(fetch_result, tuple) or len(fetch_result) < 4:
        return
    mode, cache, _payload, handle = (
        fetch_result[0],
        fetch_result[1],
        fetch_result[2],
        fetch_result[3],
    )
    if mode in ("full", "delta", "error") and handle is not None:
        _release_snapshot_handle(cache, handle)


def _unpack_snapshot_fetch_result(fetch_result: tuple) -> tuple[str, dict, Any, _SnapshotInFlight | None]:
    """Unpack 4-tuple ``(mode, cache, payload, handle)`` or legacy 3-tuple."""
    if len(fetch_result) >= 4:
        return fetch_result[0], fetch_result[1], fetch_result[2], fetch_result[3]
    mode, cache, payload = fetch_result[0], fetch_result[1], fetch_result[2]
    handle = payload if mode == "wait" and isinstance(payload, _SnapshotInFlight) else None
    return mode, cache, payload, handle


def _qa_snapshot_fetch_raw(
    pool,
    cursor,
    version,
    *,
    deadline=None,
    read_context: ReadContext | None = None,
    hooks: Any = None,
):
    """Fetch only missing/stale QA snapshot rows while holding a DB cursor.

    Returns ``("hit", cache, None, None)`` without issuing SQL when the versioned
    snapshot is already warm, or ``("wait", cache, None, in_flight)`` without
    issuing SQL when another leader is already refreshing this scope slot so
    Lease 1 releases its ``PgPool`` connection immediately. Otherwise claims
    leadership, fetches delta or full raw rows, and returns them for
    connection-free Python preparation.
    """
    h = _resolve_hooks(hooks)
    scope_key = read_context_cache_key(read_context)
    cache = _qa_snapshot_cache_for_pool(
        pool, version, preserve_on_mismatch=True, scope_key=scope_key, hooks=h
    )
    if cache is None:
        return None
    bound = coerce_deadline(deadline)
    lock = cache.get("lock")
    if lock is None:
        lock = threading.RLock()
        cache["lock"] = lock

    _acquire_snapshot_lock(lock, bound, context="qa_snapshot_load lock")
    try:
        _ensure_snapshot_slot_state(cache)
        cached_ver = cache.get("version")
        cached_scope = cache.get("scope_key")
        cached_rows = cache.get("rows")
        cached_scan_rows = cache.get("scan_rows")
        cached_by_id = cache.get("by_id")
        if cached_ver == version and cached_scope == scope_key and cached_rows is not None:
            return ("hit", cache, None, None)
        in_flight = cache.get("in_flight")
        if in_flight is not None:
            return ("wait", cache, None, in_flight)
        fetch_seq = int(cache.get("next_seq", 0)) + 1
        cache["next_seq"] = fetch_seq
        fetch_epoch = int(cache.get("invalidation_epoch", 0))
        handle = _SnapshotInFlight(
            version=version,
            fetch_seq=fetch_seq,
            fetch_epoch=fetch_epoch,
            scope_key=scope_key,
        )
        cache["in_flight"] = handle
    finally:
        lock.release()

    try:
        resolved = _resolve_qa_scope_for_snapshot(cursor, read_context, hooks=h)
        if resolved.fail_closed:
            _release_snapshot_handle(cache, handle)
            return None
        scope_sql, scope_params = resolved.sql, resolved.params
        scope_and = f" AND {scope_sql}" if scope_sql else ""
        scope_where = f" WHERE {scope_sql}" if scope_sql else ""

        if (
            cached_scope == scope_key
            and isinstance(cached_rows, list)
            and isinstance(cached_ver, tuple)
            and len(cached_ver) == 2
            and isinstance(version, tuple)
            and len(version) == 2
        ):
            old_count, old_max_id = cached_ver
            new_count, new_max_id = version
            if new_count > old_count and new_max_id > old_max_id:
                try:
                    if bound is not None:
                        bound.check(context="qa_snapshot_load delta SELECT")
                    cursor.execute(
                        "SELECT id, timestamp, question, answer, session_id "
                        f"FROM qa_pairs WHERE id > %s{scope_and} ORDER BY id",
                        (old_max_id, *scope_params),
                    )
                    delta_raw = list(cursor.fetchall())
                except PrefetchDeadlineExceeded:
                    raise
                except Exception as delta_exc:
                    logger.debug(
                        "qa_snapshot: incremental load failed (%s); falling back to full reload",
                        _safe_err(delta_exc)[:120],
                    )
                    delta_raw = None
                    try:
                        conn = getattr(cursor, "connection", None)
                        if conn is not None:
                            conn.rollback()
                    except Exception:
                        pass
                if delta_raw is not None and len(delta_raw) == (new_count - old_count):
                    return (
                        "delta",
                        cache,
                        (cached_rows, cached_scan_rows, cached_by_id, delta_raw),
                        handle,
                    )

        try:
            if bound is not None:
                bound.check(context="qa_snapshot_load SELECT")
            cursor.execute(
                f"SELECT id, timestamp, question, answer, session_id FROM qa_pairs{scope_where}",
                scope_params,
            )
            raw_rows = list(cursor.fetchall())
        except PrefetchDeadlineExceeded:
            raise
        except Exception as e:
            logger.debug("qa_snapshot: load failed (%s); falling back", _safe_err(e)[:120])
            try:
                conn = getattr(cursor, "connection", None)
                if conn is not None:
                    conn.rollback()
            except Exception:
                pass
            return ("error", cache, None, handle)
        return ("full", cache, raw_rows, handle)
    except BaseException:
        _release_snapshot_handle(cache, handle)
        raise


def _qa_snapshot_build_from_raw(
    version,
    fetch_result,
    *,
    deadline=None,
    read_context: ReadContext | None = None,
    hooks: Any = None,
) -> dict | None:
    """Populate the QA snapshot cache from prefetched raw rows without holding a DB lease."""
    if fetch_result is None:
        return None
    mode, cache, payload, handle = _unpack_snapshot_fetch_result(fetch_result)
    if mode == "hit":
        return cache

    scope_key = read_context_cache_key(read_context)
    bound = coerce_deadline(deadline)
    lock = cache.get("lock")
    if lock is None:
        lock = threading.RLock()
        cache["lock"] = lock

    if mode == "wait":
        h = _resolve_hooks(hooks)
        h._wait_for_snapshot_in_flight(handle, bound=bound, context="qa_snapshot_load wait")
        _acquire_snapshot_lock(lock, bound, context="qa_snapshot_load lock")
        try:
            if (
                cache.get("version") == version
                and cache.get("scope_key") == scope_key
                and cache.get("rows") is not None
            ):
                return cache
            return None
        finally:
            lock.release()

    try:
        if mode == "error":
            _acquire_snapshot_lock(lock, bound, context="qa_snapshot_load lock")
            try:
                _ensure_snapshot_slot_state(cache)
                if handle is None or (
                    handle.fetch_epoch == int(cache.get("invalidation_epoch", 0))
                    and handle.fetch_seq >= int(cache.get("write_seq", 0))
                ):
                    cache["version"] = version
                    cache["rows"] = None
                if handle is not None and cache.get("in_flight") is handle:
                    cache["in_flight"] = None
                return None
            finally:
                lock.release()

        _check_every = _QA_SNAPSHOT_PREP_CHECK_EVERY
        is_delta = mode == "delta"
        if is_delta:
            base_rows, base_scan, base_by_id, delta_raw = payload
            h = _resolve_hooks(hooks)
            delta_prepped, delta_scan, delta_by_id = h._prep_qa_snapshot_rows(
                delta_raw,
                bound=bound,
                check_every=_check_every,
                context="qa_snapshot_load delta prep",
            )
            new_rows = list(base_rows) + delta_prepped
            if isinstance(base_scan, list) and len(base_scan) == len(base_rows):
                new_scan_rows = list(base_scan) + delta_scan
            else:
                new_scan_rows = [
                    (
                        r[0],
                        (r[3] is not None and r[4] is not None and (".trajectory" not in r[4])),
                        (f"{r[5]}\x00{r[6]}" if r[5] and r[6] else (r[5] or r[6])),
                    )
                    for r in new_rows
                ]
            if isinstance(base_by_id, dict) and len(base_by_id) == len(base_rows):
                new_by_id = dict(base_by_id)
                new_by_id.update(delta_by_id)
            else:
                new_by_id = {r[0]: r for r in new_rows}
        else:
            h = _resolve_hooks(hooks)
            new_rows, new_scan_rows, new_by_id = h._prep_qa_snapshot_rows(
                payload,
                bound=bound,
                check_every=_check_every,
                context="qa_snapshot_load prep",
            )
            if len(new_rows) > 1 and any(
                new_rows[i][0] > new_rows[i + 1][0] for i in range(len(new_rows) - 1)
            ):
                order = sorted(range(len(new_rows)), key=lambda i: new_rows[i][0])
                new_rows = [new_rows[i] for i in order]
                new_scan_rows = [new_scan_rows[i] for i in order]

        _acquire_snapshot_lock(lock, bound, context="qa_snapshot_load lock")
        try:
            _ensure_snapshot_slot_state(cache)
            current_epoch = int(cache.get("invalidation_epoch", 0))
            current_write_seq = int(cache.get("write_seq", 0))
            if handle is not None:
                if handle.fetch_epoch < current_epoch:
                    if cache.get("in_flight") is handle:
                        cache["in_flight"] = None
                    return None
                if handle.fetch_seq < current_write_seq:
                    if cache.get("in_flight") is handle:
                        cache["in_flight"] = None
                    if (
                        cache.get("rows") is not None
                        and cache.get("scope_key") == scope_key
                    ):
                        return cache
                    return None
            if (
                cache.get("version") == version
                and cache.get("scope_key") == scope_key
                and cache.get("rows") is not None
            ):
                if handle is not None and cache.get("in_flight") is handle:
                    cache["in_flight"] = None
                return cache
            cache["rows"] = new_rows
            cache["scan_rows"] = new_scan_rows
            cache["by_id"] = new_by_id
            if is_delta:
                if not isinstance(cache.get("term_cache"), dict):
                    cache["term_cache"] = {}
            else:
                cache["term_cache"] = {}
            if cache.get("term_cache_lock") is None:
                cache["term_cache_lock"] = threading.Lock()
            cache["ids_sorted"] = True
            cache["scope_key"] = scope_key
            cache["version"] = version
            if handle is not None:
                cache["write_seq"] = handle.fetch_seq
                if cache.get("in_flight") is handle:
                    cache["in_flight"] = None
            return cache
        finally:
            lock.release()
    finally:
        _release_snapshot_handle(cache, handle)


def _qa_snapshot_load(
    pg,
    pool,
    cursor,
    version,
    config,
    *,
    deadline=None,
    read_context: ReadContext | None = None,
    hooks: Any = None,
) -> dict | None:
    """Build a pool-owner-scoped, versioned QA snapshot.

    Returns a cache dict with rows pre-lowercased once per row. Returns
    None on any failure (DB error, empty pool, custom store without
    writable attrs) so the caller can transparently fall back to the
    combined/parallel SQL path. Version mismatch invalidates the cache
    and triggers a fresh load with single-flight and monotonic commits.

    ``deadline`` (2026-09-04 P1.3.1 deadline-closure): optional
    ``PrefetchDeadline`` (or absolute monotonic float) that bounds the
    lock wait and per-row prep loop.  The function checks the bound before
    waiting on the scope lock and every ``_QA_SNAPSHOT_PREP_CHECK_EVERY``
    rows, raising ``PrefetchDeadlineExceeded`` if the budget is exhausted,
    so a long wait or prep does not silently overrun the 6.5/8s SLO.
    ``PrefetchDeadlineExceeded`` is propagated unchanged — never swallowed
    into ``None``.
    """
    h = _resolve_hooks(hooks)
    raw_fetch = _qa_snapshot_fetch_raw(
        pool,
        cursor,
        version,
        deadline=deadline,
        read_context=read_context,
        hooks=h,
    )
    try:
        return _qa_snapshot_build_from_raw(
            version,
            raw_fetch,
            deadline=deadline,
            read_context=read_context,
            hooks=h,
        )
    finally:
        _release_snapshot_in_flight(raw_fetch)


_DEFAULT_QA_SNAPSHOT_LOAD = _qa_snapshot_load


def warm_qa_snapshot(
    pg,
    config,
    *,
    deadline=None,
    read_context: ReadContext | None = None,
    hooks: Any = None,
) -> bool:
    """Pre-load the versioned QA snapshot cache for long-query keyword recall.

    When ``read_context`` is supplied, computes the scoped version tuple and
    populates only the matching scope slot in the per-scope LRU map without
    evicting warm entries for unrelated scopes.

    Fail-open on missing pool/DB errors; propagates ``PrefetchDeadlineExceeded``.
    """
    if pg is None or _resolve_qa_snapshot_min_terms(config) <= 0:
        return False
    pool = getattr(pg, "pool", None)
    while isinstance(pool, DeadlinePoolView):
        pool = getattr(pool, "_pool", None)
    if not isinstance(pool, PgPool):
        return False
    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="warm_qa_snapshot")
    raw_fetch = None
    try:
        version = None
        h = _resolve_hooks(hooks)
        qa_load_fn = h._qa_snapshot_load
        use_split = qa_load_fn is _DEFAULT_QA_SNAPSHOT_LOAD
        with h._lease_pg_connection(pg, deadline=bound) as conn:
            if not conn:
                return False
            with conn.cursor() as cur:
                resolved = _resolve_qa_scope_for_snapshot(cur, read_context, hooks=h)
                if resolved.fail_closed:
                    return False
                scope_where = f" WHERE {resolved.sql}" if resolved.sql else ""
                scope_params = resolved.params
                ver_sql = f"SELECT count(*), COALESCE(max(id), 0) FROM qa_pairs{scope_where}"
                if scope_params:
                    cur.execute(ver_sql, scope_params)
                else:
                    cur.execute(ver_sql)
                row = cur.fetchone() or (0, 0)
                total = int(row[0] or 0)
                max_id = int(row[1] or 0) if len(row) > 1 else 0
                version = (total, max_id)
                if use_split:
                    raw_fetch = _qa_snapshot_fetch_raw(
                        pool,
                        cur,
                        version,
                        deadline=bound,
                        read_context=read_context,
                        hooks=h,
                    )
                else:
                    snap = qa_load_fn(
                        pg,
                        pool,
                        cur,
                        version,
                        config,
                        deadline=bound,
                        read_context=read_context,
                    )
                    return bool(snap is not None and snap.get("rows") is not None)
        snap = _qa_snapshot_build_from_raw(
            version,
            raw_fetch,
            deadline=bound,
            read_context=read_context,
            hooks=h,
        )
        return bool(snap is not None and snap.get("rows") is not None)
    except PrefetchDeadlineExceeded:
        raise
    except Exception as exc:
        logger.debug("warm_qa_snapshot skipped (%s)", _resolve_hooks(hooks)._safe_err(exc)[:120])
        return False
    finally:
        _release_snapshot_in_flight(raw_fetch)


def warm_topic_snapshot(pg, config, *, deadline=None, hooks: Any = None) -> bool:
    """Pre-load the versioned active-topics snapshot cache for keyword recall."""
    if pg is None or _resolve_qa_snapshot_min_terms(config) <= 0:
        return False
    pool = getattr(pg, "pool", None)
    while isinstance(pool, DeadlinePoolView):
        pool = getattr(pool, "_pool", None)
    if not isinstance(pool, PgPool):
        return False
    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="warm_topic_snapshot")
    raw_fetch = None
    try:
        version = None
        h = _resolve_hooks(hooks)
        topic_load_fn = h._topic_snapshot_load
        use_split = topic_load_fn is _DEFAULT_TOPIC_SNAPSHOT_LOAD
        with h._lease_pg_connection(pg, deadline=bound) as conn:
            if not conn:
                return False
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*), "
                    "       COALESCE(MAX(topic_id), ''), "
                    "       COALESCE(MAX(updated_at), 'epoch') "
                    "FROM topics WHERE status='active'"
                )
                row = cur.fetchone() or (0, "", "epoch")
                version = (
                    int(row[0] or 0),
                    str(row[1] or ""),
                    str(row[2] or "epoch"),
                )
                if use_split:
                    raw_fetch = _topic_snapshot_fetch_raw(
                        pool, cur, version, deadline=bound, hooks=h
                    )
                else:
                    snap = topic_load_fn(pg, pool, cur, version, config)
                    return bool(snap is not None and snap.get("rows") is not None)
        snap = _topic_snapshot_build_from_raw(version, raw_fetch, deadline=bound, hooks=h)
        return bool(snap is not None and snap.get("rows") is not None)
    except PrefetchDeadlineExceeded:
        raise
    except Exception as exc:
        logger.debug("warm_topic_snapshot skipped (%s)", _resolve_hooks(hooks)._safe_err(exc)[:120])
        return False
    finally:
        _release_snapshot_in_flight(raw_fetch)


# 2026-09-04 P1.3.1 deadline-closure: low-frequency deadline probe inside
# the per-row prep loop.  128 is a balance between overhead and SLO
# granularity; the loop itself is O(N) string ops so checking every
# 128 rows is far cheaper than a single Python-level syscall.
_QA_SNAPSHOT_PREP_CHECK_EVERY = 128
# Same probe granularity for the per-row scan inside _qa_snapshot_lookup.
_QA_SNAPSHOT_SCAN_CHECK_EVERY = 64

# 2026-09-04 P1.3.1 — algorithm-dispatch threshold for the QA snapshot
# scan inside ``_qa_snapshot_lookup``.
#
# Below this term count the Aho-Corasick path is skipped and the
# preserved nested-substring path runs instead; above (or equal to) this
# count the Aho path is the runtime path of record.
#
# Evidence (100-query canonical comparison, P1.3.1 deadline-closure):
#   * 5–21-term "snapshot" queries were ~179ms/case slower with Aho —
#     the per-call Automaton construction + make_automaton cost
#     dominates at small term sets, and the nested scan is already
#     cache-friendly for those shapes.
#   * Real production shapes with 154 / 275 / 517 terms (event-shape
#     expansions) benefit measurably from the single-pass Aho scan.
# 32 is a conservative dispatch boundary placed between the two observed
# regimes; it does not claim an exact benchmarked crossover point and it
# never touches the qa_snapshot_min_terms=5 eligibility floor, the term set,
# candidate limits, lanes, or semantics.
#
# This is an algorithm dispatch threshold ONLY.  It does NOT change
# ``qa_snapshot_min_terms`` (still 5 = below which the snapshot is
# disabled entirely) or any other public surface.  The nested path
# remains a correctness-preserving fallback for short queries and for
# environments where pyahocorasick cannot be imported.
_QA_SNAPSHOT_AUTOMATON_MIN_TERMS = 32


_QA_SNAPSHOT_MAX_SCOPES = 16
_QA_SNAPSHOT_MAP_INIT_LOCK = threading.Lock()


def _qa_snapshot_cache_for_pool(
    pool,
    version,
    *,
    preserve_on_mismatch: bool = False,
    scope_key: Any = None,
    max_scopes: int | None = None,
    hooks: Any = None,
):
    """Return a pool-owner-scoped, per-scope LRU versioned snapshot cache slot.

    Stores a bounded ``OrderedDict`` keyed by normalized ``scope_key`` on the
    underlying pool object (transparently unwrapping ``DeadlinePoolView``) so
    concurrent/alternating scopes keep isolated warm snapshots without evicting
    each other. Each scope entry owns its own lock, version tuple, rows, and
    term cache. Least-recently-used scope entries are evicted once capacity
    (``max_scopes``, default ``_QA_SNAPSHOT_MAX_SCOPES``) is exceeded.

    Returns None if the pool is missing, unwrappable, or lacks writable
    instance attributes (legacy / fake stores).
    """
    if pool is None or version is None:
        return None
    owner = pool
    while isinstance(owner, DeadlinePoolView):
        owner = getattr(owner, "_pool", None)
    if owner is None:
        return None
    norm_scope_key = read_context_cache_key(None) if scope_key is None else scope_key
    h = _resolve_hooks(hooks)
    default_max = getattr(h, "_QA_SNAPSHOT_MAX_SCOPES", _QA_SNAPSHOT_MAX_SCOPES)
    cap = max(1, int(max_scopes if max_scopes is not None else default_max))
    try:
        lru = getattr(owner, "_prefetch_qa_snapshot_lru", None)
        lru_lock = getattr(owner, "_prefetch_qa_snapshot_lru_lock", None)
        if not isinstance(lru, OrderedDict) or lru_lock is None:
            with _QA_SNAPSHOT_MAP_INIT_LOCK:
                lru = getattr(owner, "_prefetch_qa_snapshot_lru", None)
                lru_lock = getattr(owner, "_prefetch_qa_snapshot_lru_lock", None)
                if not isinstance(lru, OrderedDict):
                    lru = OrderedDict()
                    setattr(owner, "_prefetch_qa_snapshot_lru", lru)
                if lru_lock is None:
                    lru_lock = threading.Lock()
                    setattr(owner, "_prefetch_qa_snapshot_lru_lock", lru_lock)

        with lru_lock:
            cache = lru.get(norm_scope_key)
            if isinstance(cache, dict):
                lru.move_to_end(norm_scope_key)
            else:
                cache = {
                    "version": None,
                    "scope_key": norm_scope_key,
                    "rows": None,
                    "lock": threading.RLock(),
                    "term_cache": {},
                    "term_cache_lock": threading.Lock(),
                    "write_seq": 0,
                    "next_seq": 0,
                    "invalidation_epoch": 0,
                    "in_flight": None,
                }
                lru[norm_scope_key] = cache
                while len(lru) > cap:
                    lru.popitem(last=False)
            if cache.get("lock") is None:
                cache["lock"] = threading.RLock()
            if cache.get("term_cache_lock") is None:
                cache["term_cache_lock"] = threading.Lock()
            # Keep the most recently accessed slot visible at the legacy
            # attribute for compatibility with callers/tests inspecting it.
            setattr(owner, "_prefetch_qa_snapshot_cache", cache)

        if not preserve_on_mismatch:
            slot_lock = cache["lock"]
            with slot_lock:
                _ensure_snapshot_slot_state(cache)
                if cache.get("version") != version or cache.get("scope_key") != norm_scope_key:
                    # Invalidate. Do not pre-write rows; the load function fills atomically.
                    cache["version"] = version
                    cache["scope_key"] = norm_scope_key
                    cache["rows"] = None
                    cache["term_cache"] = {}
        return cache
    except Exception:
        return None


def _qa_snapshot_is_warm(pool, *, scope_key: Any = None) -> bool:
    """Return True when the pool owns a populated QA snapshot slot for ``scope_key``."""
    if pool is None:
        return False
    owner = pool
    while isinstance(owner, DeadlinePoolView):
        owner = getattr(owner, "_pool", None)
    if owner is None:
        return False
    norm_scope_key = read_context_cache_key(None) if scope_key is None else scope_key
    try:
        lru = getattr(owner, "_prefetch_qa_snapshot_lru", None)
        if isinstance(lru, OrderedDict):
            lru_lock = getattr(owner, "_prefetch_qa_snapshot_lru_lock", None)
            if lru_lock is not None:
                with lru_lock:
                    slot = lru.get(norm_scope_key)
            else:
                slot = lru.get(norm_scope_key)
            return bool(isinstance(slot, dict) and isinstance(slot.get("rows"), list))
        cache = getattr(owner, "_prefetch_qa_snapshot_cache", None)
        return bool(isinstance(cache, dict) and isinstance(cache.get("rows"), list))
    except Exception:
        return False


def _qa_snapshot_lookup_nested(
    snapshot,
    terms,
    *,
    rare_limit: int,
    per_term_limit: int,
    freq_limit: int,
    bound=None,
) -> tuple[dict, list, dict]:
    """Preserved nested-substring scan.

    Returns ``(frequencies, eligible_per_term, per_row_hits)``:

      * ``frequencies`` — {lower_term: count} for every lower term.
      * ``eligible_per_term`` — list[list[rid]] parallel to ``terms``.
      * ``per_row_hits`` — {rid: [term_idx, ...]} for every row that
        substring-hit any term (eligibility-agnostic).  Order is
        ``terms`` order.  This is the metadata the recall_pool scoring
        block reuses to skip the second per-candidate scan.

    ``bound`` (P1.3.1 deadline-closure) is an optional
    ``PrefetchDeadline``; when supplied, the function checks it every
    ``_QA_SNAPSHOT_SCAN_CHECK_EVERY`` rows and raises
    ``PrefetchDeadlineExceeded`` if the budget is exhausted.
    """
    rows = snapshot.get("rows") or []
    term_lower = [str(term).lower() for term in terms]
    frequencies = {tl: 0 for tl in term_lower}
    eligible_per_term = [[] for _ in terms]
    per_row_hits: dict = {}
    for _i, (rid, _ts, _q, _a, sess, q_low, a_low) in enumerate(rows):
        if bound is not None and _QA_SNAPSHOT_SCAN_CHECK_EVERY and (
            _i % _QA_SNAPSHOT_SCAN_CHECK_EVERY == 0
        ):
            bound.check(context="qa_snapshot_lookup scan")
        row_hits: list[int] = []
        for idx, needle in enumerate(term_lower):
            if not needle:
                continue
            if (needle in q_low) or (needle in a_low):
                frequencies[needle] += 1
                row_hits.append(idx)
                # 2026-09-02 P1.3.1 fix: SQL ``answer IS NOT NULL`` semantics —
                # eligibility requires the original answer value to be non-NULL,
                # not merely truthy (an empty-string answer is still eligible).
                if (
                    _a is not None
                    and sess is not None
                    and (".trajectory" not in sess)
                ):
                    eligible_per_term[idx].append(rid)
        if row_hits:
            per_row_hits[rid] = row_hits
    return frequencies, eligible_per_term, per_row_hits


def _qa_snapshot_lookup_automaton(
    snapshot,
    terms,
    *,
    rare_limit: int,
    per_term_limit: int,
    freq_limit: int,
    tail_quota: int = 0,
    bound=None,
    matched_terms_out=None,
) -> tuple[dict, list, dict] | None:
    """Aho-Corasick based scan; returns ``None`` on any Automaton
    failure so the caller can fall back to the nested scan.

    The Automaton stores one entry per *unique lower term* because
    pyahocorasick overwrites duplicate keys.  Each entry keeps a
    representative term index plus an expansion map to every duplicate
    index, so a match preserves the original per-index semantics without
    changing the searchable key.

    The per-row scan iterates the snapshot rows once and scans q_low and
    a_low separately (or joined with ``\\x00`` when precomputed and no term
    contains ``\\x00``), avoiding false matches across the question/answer
    boundary.  It records both frequency and per-row term indices.

    ``bound`` (P1.3.1 deadline-closure) is checked every
    ``_QA_SNAPSHOT_SCAN_CHECK_EVERY`` rows; on exhaustion the function
    raises ``PrefetchDeadlineExceeded`` (it does NOT silently return).
    """
    Automaton = _resolve_hooks(None)._import_ahocorasick()
    if Automaton is None:
        return None
    rows = snapshot.get("rows") or []
    term_lower = [str(term).lower() for term in terms]
    auto = Automaton()
    try:
        unique_to_indices: dict[str, list[int]] = {}
        for idx, tl in enumerate(term_lower):
            if not tl:
                continue
            unique_to_indices.setdefault(tl, []).append(idx)
        for tl, indices in unique_to_indices.items():
            auto.add_word(tl, indices[0])
        try:
            auto.make_automaton()
        except Exception:
            return None
        has_dups = len(unique_to_indices) < len(term_lower)
        expand: dict[int, list[int]] = (
            {indices[0]: list(indices) for indices in unique_to_indices.values()}
            if has_dups
            else {}
        )
        n_terms = len(term_lower)
        freq_by_idx = [0] * n_terms
        eligible_per_term = [[] for _ in range(n_terms)]
        per_row_hits: dict = {}
        max_admit = (
            max(int(rare_limit), int(per_term_limit), int(freq_limit), 1)
            + _clamp_qa_tail_quota(tail_quota)
        )
        ids_sorted = bool(snapshot.get("ids_sorted"))
        scan_rows = snapshot.get("scan_rows")
        can_single_scan = bool(
            scan_rows is not None
            and len(scan_rows) == len(rows)
            and not any("\x00" in tl for tl in unique_to_indices)
        )
        want_hits = matched_terms_out is not None
        auto_iter = auto.iter

        if can_single_scan:
            n_scan_rows = len(scan_rows)
            scan_iter = reversed(scan_rows) if ids_sorted else scan_rows
            for _i, (rid, is_elig, qa_low) in enumerate(scan_iter):
                if bound is not None and _QA_SNAPSHOT_SCAN_CHECK_EVERY and (
                    _i % _QA_SNAPSHOT_SCAN_CHECK_EVERY == 0
                ):
                    bound.check(context="qa_snapshot_lookup automaton scan")
                try:
                    seen = {idx for _end, idx in auto_iter(qa_low)}
                except Exception:
                    _r = rows[n_scan_rows - 1 - _i] if ids_sorted else rows[_i]
                    _q_low, _a_low = _r[5], _r[6]
                    seen = {
                        _idx for _idx, _tl in enumerate(term_lower)
                        if _tl and (_tl in _q_low or _tl in _a_low)
                    }
                if not seen:
                    continue
                if has_dups:
                    hit_indices: set[int] = set()
                    for _idx in seen:
                        hit_indices.update(expand.get(_idx, (_idx,)))
                else:
                    hit_indices = seen
                for idx in hit_indices:
                    freq_by_idx[idx] += 1
                row_admitted = False
                if is_elig:
                    for idx in hit_indices:
                        bucket = eligible_per_term[idx]
                        if not ids_sorted or len(bucket) < max_admit:
                            bucket.append(rid)
                            row_admitted = True
                if want_hits and (row_admitted or not ids_sorted):
                    per_row_hits[rid] = sorted(hit_indices)
        else:
            row_iter = reversed(rows) if ids_sorted else rows
            for _i, (rid, _ts, _q, _a, sess, q_low, a_low) in enumerate(row_iter):
                if bound is not None and _QA_SNAPSHOT_SCAN_CHECK_EVERY and (
                    _i % _QA_SNAPSHOT_SCAN_CHECK_EVERY == 0
                ):
                    bound.check(context="qa_snapshot_lookup automaton scan")
                try:
                    seen = {idx for _end, idx in auto_iter(q_low)}
                    if a_low:
                        seen.update(idx for _end, idx in auto_iter(a_low))
                except Exception:
                    seen = {
                        _idx for _idx, _tl in enumerate(term_lower)
                        if _tl and (_tl in q_low or _tl in a_low)
                    }
                if not seen:
                    continue
                if has_dups:
                    hit_indices = set()
                    for _idx in seen:
                        hit_indices.update(expand.get(_idx, (_idx,)))
                else:
                    hit_indices = seen
                for idx in hit_indices:
                    freq_by_idx[idx] += 1
                row_admitted = False
                if (
                    _a is not None
                    and sess is not None
                    and (".trajectory" not in sess)
                ):
                    for idx in hit_indices:
                        bucket = eligible_per_term[idx]
                        if not ids_sorted or len(bucket) < max_admit:
                            bucket.append(rid)
                            row_admitted = True
                if want_hits and (row_admitted or not ids_sorted):
                    per_row_hits[rid] = sorted(hit_indices)

        frequencies = {tl: 0 for tl in term_lower}
        for idx, tl in enumerate(term_lower):
            frequencies[tl] += freq_by_idx[idx]
        if matched_terms_out is not None:
            matched_terms_out.clear()
            matched_terms_out.update(per_row_hits)
        return frequencies, eligible_per_term, per_row_hits
    except PrefetchDeadlineExceeded:
        raise
    except Exception:
        return None


def _qa_snapshot_lookup_fast_nested(
    scan_rows,
    unique_terms: list[str],
    *,
    max_admit: int,
    bound=None,
) -> tuple[list[int], list[list[int]]]:
    """Single-scan nested substring lookup over precomputed ``scan_rows``."""
    n_terms = len(unique_terms)
    freq_by_idx = [0] * n_terms
    elig_by_idx: list[list[int]] = [[] for _ in range(n_terms)]
    indexed = list(enumerate(unique_terms))
    for _i, (rid, is_elig, qa_low) in enumerate(reversed(scan_rows)):
        if bound is not None and _QA_SNAPSHOT_SCAN_CHECK_EVERY and (
            _i % _QA_SNAPSHOT_SCAN_CHECK_EVERY == 0
        ):
            bound.check(context="qa_snapshot_lookup scan")
        for idx, needle in indexed:
            if needle in qa_low:
                freq_by_idx[idx] += 1
                if is_elig:
                    bucket = elig_by_idx[idx]
                    if len(bucket) < max_admit:
                        bucket.append(rid)
    return freq_by_idx, elig_by_idx


def _qa_snapshot_lookup(
    snapshot,
    terms,
    *,
    rare_limit: int,
    per_term_limit: int,
    freq_limit: int,
    tail_quota: int = 0,
    matched_terms_out=None,
    deadline=None,
) -> tuple[dict, list]:
    """Match ``terms`` against the QA snapshot with the same semantics as the SQL helper.

    Frequency counts every row matching question OR answer (substring,
    case-insensitive). Selected rows for ranking require answer IS NOT NULL
    and session_id NOT LIKE '%.trajectory%', ordered by id ASC, and capped
    by the existing rare / common dynamic limits.

    2026-10-08 P0-B3 additive tail quota (``tail_quota``, default 0):

      * The existing per-term head cap C is unchanged (first C eligible rows
        by ``id`` ASC).
      * ``tail_quota`` T extends the admitted set with at most T further
        eligible rows immediately after the head (ranks C+1..C+T, still
        ``id`` ASC). It is NOT the final T rows of the full set and NOT
        two-ended sampling.
      * The result is ``head + tail`` — a strict superset of the pre-P0-B3
        rows; no head row is ever evicted or reordered, and ``T=0``
        reproduces the old result exactly. A negative direct value clamps
        to 0. Frequency counts are unchanged (they count every matching row
        regardless of the admission quota).

    2026-09-04 P1.3.1 deadline-closure — two new optional kwargs:

      * ``matched_terms_out``: mutable dict that, when supplied, is
        populated in place with ``{rid: [term_idx, ...]}`` for every
        row that substring-hit any term (eligibility-agnostic), in
        ``terms`` order.  The recall_pool code reuses this to skip the
        second per-candidate ``term in q+a`` scan in the QA scoring
        block.  Default ``None`` keeps the legacy signature.

      * ``deadline``: optional ``PrefetchDeadline`` (or absolute
        monotonic float).  Probed at low frequency inside the scan;
        exhaustion raises ``PrefetchDeadlineExceeded`` unchanged.

    2026-09-04 — runtime path is now Aho-Corasick (pyahocorasick is a
    declared runtime dependency).  The nested substring scan is kept
    as a fail-safe fallback for environments where the C extension
    cannot be imported; the fallback does NOT meet the long-query SLO
    so it is only used in tests/legacy hosts.
    """
    if not terms:
        if matched_terms_out is not None:
            matched_terms_out.clear()
        return {}, []
    rows = snapshot.get("rows") or []
    if not rows:
        if matched_terms_out is not None:
            matched_terms_out.clear()
        return (
            {str(term).lower(): 0 for term in terms},
            [[] for _ in terms],
        )
    term_lower = [str(term).lower() for term in terms]
    bound = coerce_deadline(deadline)
    # Pre-check the budget so callers that pass a clearly-expired
    # deadline get the signal immediately rather than after a long scan.
    if bound is not None:
        bound.check(context="qa_snapshot_lookup entry")

    # Try the Aho-Corasick path first.  Any ImportError / Automaton
    # construction failure falls back to the nested scan.  We never
    # swallow PrefetchDeadlineExceeded — that signal is the whole point
    # of the deadline.
    #
    # 2026-09-04 P1.3.1 — adaptive dispatch by term count (see
    # ``_QA_SNAPSHOT_AUTOMATON_MIN_TERMS``).  Short queries (below the
    # threshold) take the nested path directly; long queries
    # (>= threshold) go through Aho.  When the Aho call returns None
    # for any other reason (import failure, build failure, per-row
    # exception) the nested fallback still runs.
    scan_rows = snapshot.get("scan_rows")
    can_single_scan = bool(
        scan_rows is not None
        and len(scan_rows) == len(rows)
        and bool(snapshot.get("ids_sorted"))
        and not any("\x00" in tl for tl in term_lower)
    )
    if can_single_scan:
        max_admit = (
            max(int(rare_limit), int(per_term_limit), int(freq_limit), 1)
            + _clamp_qa_tail_quota(tail_quota)
        )
        unique_to_indices: dict[str, list[int]] = {}
        for idx, tl in enumerate(term_lower):
            if not tl:
                continue
            unique_to_indices.setdefault(tl, []).append(idx)

        term_cache = snapshot.get("term_cache") if snapshot.get("version") is not None else None
        term_cache_lock = snapshot.get("term_cache_lock")
        resolved: dict[str, tuple[int, list[int]]] = {}
        n_scan = len(scan_rows)

        if isinstance(term_cache, dict) and unique_to_indices:
            if term_cache_lock is not None:
                with term_cache_lock:
                    cached_snapshot = {
                        tl: term_cache.get(tl)
                        for tl in unique_to_indices
                        if tl in term_cache
                    }
            else:
                cached_snapshot = {
                    tl: term_cache.get(tl)
                    for tl in unique_to_indices
                    if tl in term_cache
                }
            updated_entries: dict[str, tuple[int, int, list[int], int]] = {}
            for tl, entry in cached_snapshot.items():
                if not isinstance(entry, tuple) or len(entry) != 4:
                    continue
                scanned_len, prev_freq, prev_elig, cap_limit = entry
                if 0 <= scanned_len <= n_scan and cap_limit >= max_admit:
                    if scanned_len == n_scan:
                        resolved[tl] = (prev_freq, list(prev_elig[:max_admit]))
                    else:
                        new_freq = int(prev_freq)
                        delta_elig_desc: list[int] = []
                        delta_rows = scan_rows[scanned_len:]
                        for _di, (rid, is_elig, qa_low) in enumerate(reversed(delta_rows)):
                            if bound is not None and _QA_SNAPSHOT_SCAN_CHECK_EVERY and (
                                _di % _QA_SNAPSHOT_SCAN_CHECK_EVERY == 0
                            ):
                                bound.check(context="qa_snapshot_lookup scan")
                            if tl in qa_low:
                                new_freq += 1
                                if is_elig and len(delta_elig_desc) < cap_limit:
                                    delta_elig_desc.append(rid)
                        new_elig = (delta_elig_desc + list(prev_elig))[:cap_limit]
                        updated_entries[tl] = (n_scan, new_freq, new_elig, cap_limit)
                        resolved[tl] = (new_freq, list(new_elig[:max_admit]))
            if updated_entries:
                if term_cache_lock is not None:
                    with term_cache_lock:
                        if snapshot.get("scan_rows") is scan_rows:
                            term_cache.update(updated_entries)
                else:
                    term_cache.update(updated_entries)

        uncached_terms = [tl for tl in unique_to_indices if tl not in resolved]
        if uncached_terms:
            new_entries: dict[str, tuple[int, int, list[int], int]] = {}
            auto_uncached = None
            if len(uncached_terms) >= _QA_SNAPSHOT_AUTOMATON_MIN_TERMS:
                auto_uncached = _qa_snapshot_lookup_automaton(
                    snapshot,
                    uncached_terms,
                    rare_limit=rare_limit,
                    per_term_limit=per_term_limit,
                    freq_limit=freq_limit,
                    tail_quota=tail_quota,
                    bound=bound,
                    matched_terms_out=None,
                )
            if auto_uncached is not None:
                u_freqs, u_eligs, _ = auto_uncached
                for idx, tl in enumerate(uncached_terms):
                    el = list(u_eligs[idx])
                    fr = int(u_freqs.get(tl, 0))
                    resolved[tl] = (fr, el)
                    new_entries[tl] = (n_scan, fr, el, max_admit)
            else:
                u_freq_list, u_elig_list = _qa_snapshot_lookup_fast_nested(
                    scan_rows,
                    uncached_terms,
                    max_admit=max_admit,
                    bound=bound,
                )
                for idx, tl in enumerate(uncached_terms):
                    el = u_elig_list[idx]
                    fr = u_freq_list[idx]
                    resolved[tl] = (fr, el)
                    new_entries[tl] = (n_scan, fr, list(el), max_admit)
            if isinstance(term_cache, dict) and new_entries:
                def _store_entries() -> None:
                    if len(term_cache) + len(new_entries) > 512:
                        overflow = (len(term_cache) + len(new_entries)) - 512
                        for _old_k in list(term_cache.keys())[:overflow]:
                            term_cache.pop(_old_k, None)
                    term_cache.update(new_entries)

                if term_cache_lock is not None:
                    with term_cache_lock:
                        if snapshot.get("scan_rows") is scan_rows:
                            _store_entries()
                else:
                    _store_entries()

        frequencies = {tl: 0 for tl in term_lower}
        eligible_per_term: list[list[int]] = [[] for _ in term_lower]
        for tl, indices in unique_to_indices.items():
            fr, el = resolved.get(tl, (0, []))
            frequencies[tl] = fr * len(indices)
            for idx in indices:
                eligible_per_term[idx] = el
    else:
        auto_result: tuple | None = None
        if len(term_lower) >= _QA_SNAPSHOT_AUTOMATON_MIN_TERMS:
            auto_result = _qa_snapshot_lookup_automaton(
                snapshot, terms,
                rare_limit=rare_limit,
                per_term_limit=per_term_limit,
                freq_limit=freq_limit,
                tail_quota=tail_quota,
                bound=bound,
                matched_terms_out=matched_terms_out,
            )
        if auto_result is not None:
            frequencies, eligible_per_term, _ = auto_result
        else:
            frequencies, eligible_per_term, per_row_hits = _qa_snapshot_lookup_nested(
                snapshot, terms,
                rare_limit=rare_limit,
                per_term_limit=per_term_limit,
                freq_limit=freq_limit,
                bound=bound,
            )
            if matched_terms_out is not None:
                matched_terms_out.clear()
                matched_terms_out.update(per_row_hits)

    cached_by_id = snapshot.get("by_id")
    by_id = (
        cached_by_id
        if isinstance(cached_by_id, dict) and len(cached_by_id) == len(rows)
        else {row[0]: row for row in rows}
    )
    ids_sorted_flag = bool(snapshot.get("ids_sorted"))
    already_desc = bool(can_single_scan or (not can_single_scan and auto_result is not None and ids_sorted_flag))
    tail = _clamp_qa_tail_quota(tail_quota)
    rows_by_term = []
    admitted_rids: set[int] = set()
    for idx, ids in enumerate(eligible_per_term):
        # Recency-first id DESC, mirroring ORDER BY m.id DESC in SQL
        if already_desc:
            ids_desc = ids
        elif ids_sorted_flag:
            ids_desc = list(reversed(ids))
        else:
            ids_desc = sorted(ids, reverse=True)
        freq = frequencies[term_lower[idx]]
        if freq <= 3:
            cap = max(int(rare_limit), 1)
        else:
            if freq:
                cap = max(int(per_term_limit), min(freq, int(freq_limit)))
            else:
                cap = max(int(per_term_limit), 1)
        # Head cap C + bounded tail T, contiguous id DESC.
        admitted = cap + tail
        chosen_ids = ids_desc[:admitted]
        if matched_terms_out is not None and can_single_scan:
            admitted_rids.update(chosen_ids)
        rows_by_term.append(
            [
                (
                    by_id[rid][0],
                    by_id[rid][1],
                    by_id[rid][2],
                    by_id[rid][3],
                )
                for rid in chosen_ids
            ]
        )
    if matched_terms_out is not None and can_single_scan:
        matched_terms_out.clear()
        if admitted_rids:
            active_all = [(idx, tl) for idx, tl in enumerate(term_lower) if tl]
            for rid in admitted_rids:
                ent = by_id.get(rid)
                if ent is None:
                    continue
                qa_low = f"{ent[5]}\x00{ent[6]}" if ent[5] and ent[6] else (ent[5] or ent[6])
                row_hits = [idx for idx, tl in active_all if tl in qa_low]
                if row_hits:
                    matched_terms_out[rid] = row_hits
    return frequencies, rows_by_term


# === 2026-09-02 P1.3.1: long-term topic-keyword snapshot helper ===
# TopicRecall vector cache cannot serve the keyword path because it lacks
# the ``keywords`` text column and the active-status filter.  This helper
# builds a pool-owner-scoped snapshot of active ``topics`` rows sufficient
# to reproduce the existing ``OR-ILIKE + keywords`` semantics in Python.
# It mirrors the QA snapshot contract: a *performance hint*, not a
# correctness boundary, versioned by ``(COUNT(*), MAX(id), MAX(updated_at))``
# on active topics, guarded by a per-pool lock, and falling back to None on
# any failure so the existing combined/parallel SQL path runs unchanged.

_TOPIC_SNAPSHOT_INIT_LOCK = threading.Lock()


def _topic_snapshot_cache_for_pool(pool, version, *, preserve_on_mismatch: bool = False):
    """Return a pool-owner-scoped, versioned topic-snapshot cache slot.

    Mirrors :func:`_qa_snapshot_cache_for_pool`: stores on the underlying
    pool object (transparently unwrapping ``DeadlinePoolView``) so the
    cache is shared across long-query recall calls but isolated between
    different pool owners.  Returns None if the pool is missing,
    unwrappable, or lacks writable instance attributes (legacy / fake
    stores).
    """
    if pool is None or version is None:
        return None
    owner = pool
    while isinstance(owner, DeadlinePoolView):
        owner = getattr(owner, "_pool", None)
    if owner is None:
        return None
    try:
        cache = getattr(owner, "_prefetch_topic_snapshot_cache", None)
        if not isinstance(cache, dict) or cache.get("lock") is None:
            with _TOPIC_SNAPSHOT_INIT_LOCK:
                cache = getattr(owner, "_prefetch_topic_snapshot_cache", None)
                if not isinstance(cache, dict):
                    cache = {
                        "version": None,
                        "rows": None,
                        "lock": threading.RLock(),
                        "write_seq": 0,
                        "next_seq": 0,
                        "invalidation_epoch": 0,
                        "in_flight": None,
                    }
                    setattr(owner, "_prefetch_topic_snapshot_cache", cache)
                if cache.get("lock") is None:
                    cache["lock"] = threading.RLock()
        if not preserve_on_mismatch:
            slot_lock = cache["lock"]
            with slot_lock:
                _ensure_snapshot_slot_state(cache)
                if cache.get("version") != version:
                    # Invalidate. Do not pre-write rows; the load function fills atomically.
                    cache["version"] = version
                    cache["rows"] = None
        return cache
    except Exception:
        return None


def _topic_snapshot_fetch_raw(pool, cursor, version, *, deadline=None, hooks: Any = None):
    """Fetch only missing/stale active-topic rows while holding a DB cursor.

    Returns ``("hit", cache, None, None)`` without issuing SQL when the versioned
    snapshot is already warm, or ``("wait", cache, None, in_flight)`` without
    issuing SQL when another leader is already refreshing the slot so Lease 1
    releases its ``PgPool`` connection immediately. Otherwise claims leadership,
    fetches raw active topic rows, and returns them for connection-free Python
    lowercasing.
    """
    cache = _topic_snapshot_cache_for_pool(pool, version, preserve_on_mismatch=True)
    if cache is None:
        return None
    bound = coerce_deadline(deadline)
    lock = cache.get("lock")
    if lock is None:
        lock = threading.RLock()
        cache["lock"] = lock

    _acquire_snapshot_lock(lock, bound, context="topic_snapshot_load lock")
    try:
        _ensure_snapshot_slot_state(cache)
        if cache.get("version") == version and cache.get("rows") is not None:
            return ("hit", cache, None, None)
        in_flight = cache.get("in_flight")
        if in_flight is not None:
            return ("wait", cache, None, in_flight)
        fetch_seq = int(cache.get("next_seq", 0)) + 1
        cache["next_seq"] = fetch_seq
        fetch_epoch = int(cache.get("invalidation_epoch", 0))
        handle = _SnapshotInFlight(
            version=version,
            fetch_seq=fetch_seq,
            fetch_epoch=fetch_epoch,
        )
        cache["in_flight"] = handle
    finally:
        lock.release()

    try:
        try:
            if bound is not None:
                bound.check(context="topic_snapshot_load SELECT")
            cur = cursor
            _topic_snap_sqls = (
                "SELECT topic_id, title, summary, body, keywords, COALESCE(updated_at, created_at) "
                "FROM topics WHERE status='active'",
                "SELECT topic_id, title, summary, body, keywords, updated_at "
                "FROM topics WHERE status='active'",
                "SELECT topic_id, title, summary, body, keywords, NULL "
                "FROM topics WHERE status='active'",
            )
            for _sql_idx, _snap_sql in enumerate(_topic_snap_sqls):
                try:
                    cur.execute(_snap_sql)
                    break
                except Exception as _col_err:
                    _is_undef_col = (
                        getattr(_col_err, "pgcode", None) == "42703"
                        or "undefinedcolumn" in str(_col_err).lower()
                        or ("column" in str(_col_err).lower() and "does not exist" in str(_col_err).lower())
                    )
                    if not _is_undef_col or _sql_idx == len(_topic_snap_sqls) - 1:
                        raise
                    _conn = getattr(cur, "connection", None)
                    if _conn is not None and not getattr(_conn, "autocommit", False):
                        try:
                            _conn.rollback()
                        except Exception:
                            pass
            raw_rows = list(cur.fetchall())
            from .topic_v2 import _has_pg_claims_tables, legacy_candidate_topic_ids

            if raw_rows and _has_pg_claims_tables(cur):
                pending_candidate_repair = legacy_candidate_topic_ids(cur)
                raw_rows = [r for r in raw_rows if str(r[0]) not in pending_candidate_repair]
        except PrefetchDeadlineExceeded:
            raise
        except Exception as e:
            logger.debug(
                "topic_snapshot: load failed (%s); falling back",
                _safe_err(e)[:120],
            )
            try:
                conn = getattr(cursor, "connection", None)
                if conn is not None:
                    conn.rollback()
            except Exception:
                pass
            return ("error", cache, None, handle)
        return ("full", cache, raw_rows, handle)
    except BaseException:
        _release_snapshot_handle(cache, handle)
        raise


def _topic_snapshot_build_from_raw(version, fetch_result, *, deadline=None, hooks: Any = None):
    """Populate the topic snapshot cache from prefetched raw rows without holding a DB lease."""
    if fetch_result is None:
        return None
    mode, cache, payload, handle = _unpack_snapshot_fetch_result(fetch_result)
    if mode == "hit":
        return cache
    bound = coerce_deadline(deadline)
    lock = cache.get("lock")
    if lock is None:
        lock = threading.RLock()
        cache["lock"] = lock

    if mode == "wait":
        h = _resolve_hooks(hooks)
        h._wait_for_snapshot_in_flight(handle, bound=bound, context="topic_snapshot_load wait")
        _acquire_snapshot_lock(lock, bound, context="topic_snapshot_load lock")
        try:
            if cache.get("version") == version and cache.get("rows") is not None:
                return cache
            return None
        finally:
            lock.release()

    try:
        if mode == "error":
            _acquire_snapshot_lock(lock, bound, context="topic_snapshot_load lock")
            try:
                _ensure_snapshot_slot_state(cache)
                if handle is None or (
                    handle.fetch_epoch == int(cache.get("invalidation_epoch", 0))
                    and handle.fetch_seq >= int(cache.get("write_seq", 0))
                ):
                    cache["version"] = version
                    cache["rows"] = None
                if handle is not None and cache.get("in_flight") is handle:
                    cache["in_flight"] = None
                return None
            finally:
                lock.release()

        prepped = []
        for _i, row in enumerate(payload):
            if bound is not None and (_i % _QA_SNAPSHOT_PREP_CHECK_EVERY == 0):
                bound.check(context="topic_snapshot_load prep")
            tid = row[0]
            title = row[1] if row[1] is not None else ""
            summary = row[2] if row[2] is not None else ""
            body = row[3] if row[3] is not None else ""
            raw_kw = row[4]
            if raw_kw is None:
                kw_list: list[str] = []
            elif isinstance(raw_kw, (list, tuple)):
                kw_list = [str(k) for k in raw_kw if k is not None]
            else:
                kw_list = [str(raw_kw)]
            raw_ts = row[5] if len(row) > 5 else None
            ts_str = (
                raw_ts.isoformat()
                if hasattr(raw_ts, "isoformat")
                else (str(raw_ts) if raw_ts else "")
            )
            prepped.append((
                tid,
                title,
                summary,
                body,
                title.lower(),
                summary.lower(),
                body.lower(),
                [k.lower() for k in kw_list],
                ts_str,
            ))

        _acquire_snapshot_lock(lock, bound, context="topic_snapshot_load lock")
        try:
            _ensure_snapshot_slot_state(cache)
            current_epoch = int(cache.get("invalidation_epoch", 0))
            current_write_seq = int(cache.get("write_seq", 0))
            if handle is not None:
                if handle.fetch_epoch < current_epoch:
                    if cache.get("in_flight") is handle:
                        cache["in_flight"] = None
                    return None
                if handle.fetch_seq < current_write_seq:
                    if cache.get("in_flight") is handle:
                        cache["in_flight"] = None
                    if cache.get("rows") is not None:
                        return cache
                    return None
            if cache.get("version") == version and cache.get("rows") is not None:
                if handle is not None and cache.get("in_flight") is handle:
                    cache["in_flight"] = None
                return cache
            cache["rows"] = prepped
            cache["version"] = version
            if handle is not None:
                cache["write_seq"] = handle.fetch_seq
                if cache.get("in_flight") is handle:
                    cache["in_flight"] = None
            return cache
        finally:
            lock.release()
    finally:
        _release_snapshot_handle(cache, handle)


def _topic_snapshot_load(pg, pool, cursor, version, config=None, *, deadline=None, hooks: Any = None):
    """Build a pool-owner-scoped, versioned active-topics snapshot.

    The snapshot reads ``topic_id, title, summary, body, keywords`` for
    every row with ``status='active'`` via the existing real-cursor lease
    so ``statement_timeout`` / connection ownership semantics are
    preserved exactly.  Lowercase forms of ``title``, ``summary`` and
    ``body`` are precomputed once per row; lowercase keyword strings are
    precomputed once per keyword.  No partial cache visibility: the
    caller observes either a fully-populated cache or ``None`` (which
    triggers the existing SQL fallback).
    """
    h = _resolve_hooks(hooks)
    raw_fetch = _topic_snapshot_fetch_raw(pool, cursor, version, deadline=deadline, hooks=h)
    try:
        return _topic_snapshot_build_from_raw(version, raw_fetch, deadline=deadline, hooks=h)
    finally:
        _release_snapshot_in_flight(raw_fetch)


_DEFAULT_TOPIC_SNAPSHOT_LOAD = _topic_snapshot_load


def _topic_snapshot_lookup(snapshot, terms, *, limit):
    """Match ``terms`` against the topic snapshot with the SQL-path semantics.

    Each term is matched case-insensitively as a substring in
    ``title``, ``summary``, ``body`` or any ``keywords`` entry.  Two
    outputs:

    * ``main`` — first ``limit`` rows that match ANY term, in stable
      source (snapshot) order — replicates the existing
      ``OR (title ILIKE %s OR body ILIKE %s OR summary ILIKE %s OR
      EXISTS(unnest(keywords) kw WHERE kw ILIKE %s)) LIMIT %s`` shape.
    * ``rare`` — per-term list of the first ``limit`` rows for terms
      with ``len(term) > 3``, de-duplicated in original term order —
      replicates the existing rare-batch helper.

    Returns ``(main, rare)`` where ``main`` is a flat list of tuples
    ``(topic_id, title, summary, body)`` and ``rare`` is a list of
    such tuples per qualifying term (in original ``terms`` order).
    """
    cap = max(int(limit), 1)
    if not terms:
        return [], []
    rows = snapshot.get("rows") if snapshot is not None else None
    if not rows:
        return [], [[] for _ in terms]
    term_lower = [str(t).lower() for t in terms]
    # rare_term_set is the set of indices where len(original term) > 3.
    # The original Python ``len(t) > 3`` uses the raw term length, not the
    # lowered form, mirroring the existing rare-batch helper exactly.
    rare_indices = [i for i, t in enumerate(terms) if len(t) > 3]

    def _row_matches(row, needle: str) -> bool:
        # row tuple layout: (tid, title, summary, body,
        #                   title_low, summary_low, body_low, kw_low_list)
        return (
            needle in row[4]
            or needle in row[5]
            or needle in row[6]
            or any(needle in k for k in row[7])
        )

    main_rows: list[tuple] = []
    main_seen: set = set()
    for row in rows:
        for needle in term_lower:
            if not needle:
                continue
            if _row_matches(row, needle):
                tid = row[0]
                if tid in main_seen:
                    break
                main_seen.add(tid)
                if len(row) > 8 and row[8]:
                    main_rows.append((tid, row[1], row[2], row[3], row[8]))
                else:
                    main_rows.append((tid, row[1], row[2], row[3]))
                break  # one term is enough for the OR — match next row
        if len(main_rows) >= cap:
            break

    rare_rows: list[list[tuple]] = [[] for _ in terms]
    for idx in rare_indices:
        needle = term_lower[idx]
        if not needle:
            continue
        seen_for_term: set = set()
        for row in rows:
            if not _row_matches(row, needle):
                continue
            tid = row[0]
            if tid in seen_for_term:
                continue
            seen_for_term.add(tid)
            if len(row) > 8 and row[8]:
                rare_rows[idx].append((tid, row[1], row[2], row[3], row[8]))
            else:
                rare_rows[idx].append((tid, row[1], row[2], row[3]))
            if len(rare_rows[idx]) >= cap:
                break
    return main_rows, rare_rows
