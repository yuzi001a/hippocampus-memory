"""QA keyword, parallel cache, and scoped QA lookup helpers.

Extracted from ``v3core.recall_pool`` (Stage 3 / PR 1). Patchable hooks
(``_lease_pg_connection``, ``_pg_is_connected``, ``_is_real_pg_cursor``,
``has_table_scope_columns``, ``_combined_qa_keyword_lookup``,
``_combined_qa_keyword_lookup_parallel``, ``_qa_keyword_cache_for_pool``,
``_qa_keyword_cache_lookup``, ``ThreadPoolExecutor``, ``_resolve_qa_tail_quota``,
``_clamp_qa_tail_quota``, ``_scoped_qa_invalidation_clause``) are resolved lazily
through ``v3core.recall_pool`` (via ``hooks``) so existing test monkeypatches
continue to intercept runtime calls.
"""
from __future__ import annotations

import contextvars
import logging
import threading
import time
from typing import Any

from ._deadline import DeadlinePoolView, PrefetchDeadlineExceeded
from .memory_scope import (
    MemoryScope,
    ReadContext,
    qa_scope_sql_filter,
    read_context_cache_key,
)
from .types import RecallHit

logger = logging.getLogger("v3core.recall_pool")


def _resolve_hooks(hooks: Any = None) -> Any:
    """Resolve the recall_pool facade lazily to avoid import cycles."""
    if hooks is not None:
        return hooks
    from . import recall_pool as _rp

    return _rp


def _qa_legacy_keyword_lookup(
    cursor,
    term,
    limit,
    *,
    tail_quota=0,
    scope_clause: str = "",
    scope_params: tuple[Any, ...] = (),
    hooks: Any = None,
) -> list:
    """Legacy single-term QA fallback: head cap ``limit`` + tail ``tail_quota``.

    Extracted verbatim from the old per-term fallback SQL so it can be
    exercised in isolation. It preserves the current match/eligibility rules
    exactly — ``question ILIKE %term% OR answer ILIKE %term%``,
    ``answer IS NOT NULL`` and ``session_id NOT LIKE '%.trajectory%'`` —
    ordered ``id`` ASC, and returns the contiguous slice ``[0 : C + T]``
    where ``C = limit`` is the existing head cap and ``T = tail_quota`` the
    additive P0-B3 tail (a direct negative/malformed quota clamps to 0, so
    ``tail_quota=0`` reproduces the pre-P0-B3 head-only read).
    """
    h = _resolve_hooks(hooks)
    head = max(int(limit or 0), 0)
    tail = h._clamp_qa_tail_quota(tail_quota)
    scope_and = f"AND {scope_clause} " if scope_clause else ""
    cursor.execute(
        "SELECT id, timestamp, question, answer FROM qa_pairs "
        "WHERE (question ILIKE %s OR answer ILIKE %s) "
        "AND answer IS NOT NULL "
        "AND session_id NOT LIKE '%%.trajectory%%' "
        f"{scope_and}"
        "ORDER BY id DESC LIMIT %s",
        [f'%{term}%', f'%{term}%', *scope_params, head + tail],
    )
    return list(cursor.fetchall())


def _combined_qa_keyword_lookup(
    cursor,
    terms: list[str],
    *,
    rare_limit: int,
    per_term_limit: int,
    freq_limit: int,
    tail_quota: int = 0,
    scope_clause: str = "",
    scope_params: tuple[Any, ...] = (),
    hooks: Any = None,
) -> tuple[dict[str, int], list[list[tuple]]]:
    """Return exact term frequencies and per-term QA rows in one SQL round-trip.

    The query deliberately keeps two different semantics separate:

    * ``stats`` counts every ``qa_pairs`` row matching ``question OR answer``;
      this is the old rare/dynamic-limit input and does not apply the candidate
      filters.
    * ``ranked`` applies the old ``answer IS NOT NULL`` and trajectory filters,
      then keeps ``id ASC`` rows for the dynamic per-term limit.

    2026-10-08 P0-B3: the per-term dynamic head cap C is unchanged; the
    additive ``tail_quota`` T admits the next up-to-T eligible ranks after
    that head (``rn <= C + T``), still ``id`` ASC and duplicate-free. ``T=0``
    reproduces the pre-P0-B3 SQL exactly; a direct negative value clamps to 0.

    ``term_list`` is built only from tokenizer output.  Its values are still
    bound parameters; the generated SQL contains no user text or bind values.
    A LEFT JOIN emits one row even when a term has no eligible candidate, so a
    zero-frequency/zero-candidate term cannot disappear from the map.
    """
    if not terms:
        return {}, []

    h = _resolve_hooks(hooks)
    values_sql = ",".join("(%s, %s)" for _ in terms)
    scope_and = f" AND {scope_clause}" if scope_clause else ""
    sql = f"""
        WITH term_list(ord, term) AS (VALUES {values_sql}),
        matches AS MATERIALIZED (
            SELECT t.ord, q.id, q.timestamp, q.session_id,
                   (q.answer IS NOT NULL) AS answer_present
            FROM term_list AS t
            CROSS JOIN LATERAL (
                SELECT id, timestamp, answer, session_id
                FROM qa_pairs
                WHERE (question ILIKE ('%%' || t.term || '%%')
                   OR answer ILIKE ('%%' || t.term || '%%')){scope_and}
            ) AS q
        ),
        stats AS (
            SELECT ord, COUNT(*) AS freq
            FROM matches
            GROUP BY ord
        ),
        ranked AS (
            SELECT m.ord, m.id, m.timestamp,
                   s.freq,
                   row_number() OVER (PARTITION BY m.ord ORDER BY m.id DESC) AS rn
            FROM matches AS m
            JOIN stats AS s ON s.ord = m.ord
            WHERE m.answer_present
              AND m.session_id NOT LIKE '%%.trajectory%%'
        ),
        limited AS (
            SELECT ord, id, timestamp
            FROM ranked
            WHERE rn <= CASE
                    WHEN freq <= 3 THEN %s
                    ELSE GREATEST(%s, LEAST(freq, %s))
                 END + %s
        )
        SELECT t.ord, COALESCE(s.freq, 0) AS freq,
               r.id, r.timestamp, q.question, q.answer
        FROM term_list AS t
        LEFT JOIN stats AS s ON s.ord = t.ord
        LEFT JOIN limited AS r ON r.ord = t.ord
        LEFT JOIN qa_pairs AS q ON q.id = r.id
        ORDER BY t.ord, r.id DESC
    """
    params: list[Any] = []
    for index, term in enumerate(terms):
        params.extend((index, term))
    if scope_clause and scope_params:
        params.extend(scope_params)
    params.extend((
        int(rare_limit),
        int(per_term_limit),
        int(freq_limit),
        h._clamp_qa_tail_quota(tail_quota),
    ))
    cursor.execute(sql, params)

    frequencies = {str(term).lower(): 0 for term in terms}
    rows_by_term: list[list[tuple]] = [[] for _ in terms]
    for row in cursor.fetchall():
        index = int(row[0])
        if index < 0 or index >= len(terms):
            raise RuntimeError("combined QA lookup returned an invalid term ordinal")
        frequencies[str(terms[index]).lower()] = int(row[1] or 0)
        if row[2] is not None:
            rows_by_term[index].append((row[2], row[3], row[4], row[5]))
    return frequencies, rows_by_term


def _execute_topic_ts_query(cursor, sql_with_coalesce: str, params=None) -> None:
    """Execute a topics SELECT containing COALESCE(updated_at, created_at), falling back if columns are absent."""
    candidates = (
        sql_with_coalesce,
        sql_with_coalesce.replace("COALESCE(updated_at, created_at)", "updated_at"),
        sql_with_coalesce.replace("COALESCE(updated_at, created_at)", "NULL"),
    )
    for idx, sql in enumerate(candidates):
        try:
            if params is None:
                cursor.execute(sql)
            else:
                cursor.execute(sql, params)
            return
        except Exception as err:
            is_undef_col = (
                getattr(err, "pgcode", None) == "42703"
                or "undefinedcolumn" in str(err).lower()
                or ("column" in str(err).lower() and "does not exist" in str(err).lower())
            )
            if not is_undef_col or idx == len(candidates) - 1:
                raise
            conn = getattr(cursor, "connection", None)
            if conn is not None and not getattr(conn, "autocommit", False):
                try:
                    conn.rollback()
                except Exception:
                    pass


def _combined_topic_rare_keyword_lookup(
    cursor,
    terms: list[str],
    limit: int,
    *,
    hooks: Any = None,
) -> list[tuple]:
    """Return the old per-term topic rare rows in one ordered SQL call."""
    if not terms:
        return []
    h = _resolve_hooks(hooks)
    values_sql = ",".join("(%s, %s)" for _ in terms)
    sql = f"""
        WITH term_list(ord, term) AS (VALUES {values_sql})
        SELECT t.ord, r.topic_id, r.title, r.summary, r.body, r.ts
        FROM term_list AS t
        CROSS JOIN LATERAL (
            SELECT topic_id, title, summary, body, COALESCE(updated_at, created_at) AS ts
            FROM topics
            WHERE status='active'
              AND (
                  title ILIKE ('%%' || t.term || '%%')
                  OR body ILIKE ('%%' || t.term || '%%')
                  OR summary ILIKE ('%%' || t.term || '%%')
                  OR EXISTS (
                      SELECT 1 FROM unnest(keywords) kw
                      WHERE kw ILIKE ('%%' || t.term || '%%')
                  )
              )
            LIMIT %s
        ) AS r
        ORDER BY t.ord
    """
    params: list[Any] = []
    for index, term in enumerate(terms):
        params.extend((index, term))
    params.append(max(int(limit), 1))
    h._execute_topic_ts_query(cursor, sql, params)
    return [tuple(row[1:]) for row in cursor.fetchall()]


def _combined_qa_keyword_lookup_parallel(
    pg,
    terms: list[str],
    *,
    workers: int = 2,
    rare_limit: int,
    per_term_limit: int,
    freq_limit: int,
    tail_quota: int = 0,
    hooks: Any = None,
) -> tuple[dict[str, int], list[list[tuple]]]:
    """Run independent term chunks on independent pool leases.

    This is deliberately reserved for the measured long-query shape.  Each
    chunk is independent, and the caller must prove that the pool has one
    spare connection beyond the worker set; callers invoke it before their
    main keyword lease is acquired.

    2026-10-08 P0-B3: ``tail_quota`` is forwarded unchanged into each chunk's
    ``_combined_qa_keyword_lookup`` so every term admits its head + tail.
    """
    h = _resolve_hooks(hooks)
    worker_count = max(2, min(int(workers), len(terms)))
    chunk_count = worker_count + 1 if worker_count >= 3 and len(terms) >= 4 else worker_count
    chunks = tuple(
        terms[index * len(terms) // chunk_count : (index + 1) * len(terms) // chunk_count]
        for index in range(chunk_count)
    )

    def run_chunk(chunk: list[str]):
        with h._lease_pg_connection(pg) as conn:
            if conn is None:
                raise RuntimeError("parallel QA lookup could not acquire a connection")
            with conn.cursor() as cur:
                return h._combined_qa_keyword_lookup(
                    cur,
                    chunk,
                    rare_limit=rare_limit,
                    per_term_limit=per_term_limit,
                    freq_limit=freq_limit,
                    tail_quota=tail_quota,
                )

    with h.ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="v3-qa") as executor:
        futures = [
            executor.submit(contextvars.copy_context().run, run_chunk, chunk)
            for chunk in chunks
        ]
        parts = [future.result() for future in futures]

    frequencies: dict[str, int] = {}
    rows_by_term: list[list[tuple]] = []
    for chunk_result in parts:
        chunk_frequencies, chunk_rows = chunk_result
        frequencies.update(chunk_frequencies)
        rows_by_term.extend(chunk_rows)
    return frequencies, rows_by_term


def _qa_parallel_allowed(pool: Any, terms: list[str]) -> bool:
    """Allow three QA workers only when one pool slot remains for a writer."""
    if pool is None or len(terms) < 8:
        return False
    owner = pool
    while isinstance(owner, DeadlinePoolView):
        owner = getattr(owner, "_pool", None)
    return int(getattr(owner, "_max_connections", 0) or 0) >= 4


def _qa_prefill_parallel_cache(
    pg,
    pool: Any,
    terms: list[str],
    *,
    rerank_top_n: int,
    limit: int,
    config: Any,
    current_outer: bool = False,
    read_context: Any = None,
    hooks: Any = None,
) -> bool:
    """Prefill long-query QA terms before the main keyword lease is held.

    P1.3 + A2 admission (contract on return value):
        * True  — prefill completed OR cache hit / legacy no-op path did
                  not consume any unreserved workers.  Caller may safely
                  ask the main keyword lookup to run with ``parallel=…``
                  only if its other gates still permit it.
        * False — version / pool reservation / prefill failure path.
                  Caller MUST force the main lookup to ``parallel=False``
                  so the unguarded parallel worker race cannot start
                  without an explicit reservation.
        * PrefetchDeadlineExceeded still raises (never swallowed).

    P1.3 + A2 follow-up — ``current_outer`` (keyword-only, default False):
        When True, the caller (V3Core recall seam) has already admitted
        an outer-reader token; passing it through prevents the worker
        reservation from double-counting that outer slot.  Legacy/fake
        pools without ``current_outer`` continue to work via signature
    inspection in the dispatch site.
    """
    h = _resolve_hooks(hooks)
    if not h._qa_parallel_allowed(pool, terms):
        return False
    per_term_limit = max(rerank_top_n or 0, limit * 2) // max(len(terms), 1)
    per_term_min = int((config.get("recall") or {}).get("qa_per_term_min", 10))
    per_term_limit = max(per_term_limit, per_term_min)
    rare_limit = max(rerank_top_n or 0, limit * 3)
    freq_limit = max(rerank_top_n or 0, limit * 8)
    if isinstance(config, dict):
        freq_limit = int((config.get("recall") or {}).get("qa_freq_limit", freq_limit) or freq_limit)
    # 2026-10-08 P0-B3: resolve the additive tail quota once and fold it into
    # the cache identity so a T change invalidates cached head-only rows.
    tail_quota = h._resolve_qa_tail_quota(config)

    version = None
    try:
        with h._lease_pg_connection(pg) as conn:
            if conn is None:
                return False
            with conn.cursor() as cur:
                if h.has_table_scope_columns(cur, "qa_pairs"):
                    return False
                cur.execute("SELECT count(*), COALESCE(max(id), 0) FROM qa_pairs")
                row = cur.fetchone() or ()
                if len(row) > 1:
                    version = (int(row[0] or 0), int(row[1] or 0))
    except PrefetchDeadlineExceeded:
        raise
    except Exception:
        return False
    if version is None:
        return False

    cache = h._qa_keyword_cache_for_pool(
        pool,
        version,
        (
            int(rare_limit),
            int(per_term_limit),
            int(freq_limit),
            int(tail_quota),
            read_context_cache_key(read_context),
        ),
    )
    # ── A2 admission gate ──────────────────────────────────────────
    # Only reserve worker slots when there is real work to do (i.e. cache
    # miss or no cache).  A fully-cached query MUST NOT trigger a worker
    # reservation; doing so would falsely reject otherwise valid queries.
    # We probe the cache under its own lock to detect missing terms; if
    # nothing is missing we skip reservation entirely.
    will_start_workers = True
    if cache is not None:
        cache_lock = cache.get("lock")
        if cache_lock is None:
            cache_lock = threading.RLock()
            cache["lock"] = cache_lock
        with cache_lock:
            cached_terms = cache.get("terms") or {}
            seen_keys: set[str] = set()
            missing = False
            for term in terms:
                key = str(term).lower()
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                if key not in cached_terms:
                    missing = True
                    break
            will_start_workers = missing

    if will_start_workers:
        # Resolve the real PgPool (DeadlinePoolView.__getattr__ forwards to
        # underlying pool).  We must reserve against the SAME pool that
        # physical leases are drawn from so the writer reserve invariant
        # holds across outer reader + internal worker + Observer.
        owner = pool
        while isinstance(owner, DeadlinePoolView):
            owner = getattr(owner, "_pool", None)
        reservation = None
        if owner is not None and hasattr(owner, "try_reserve_workers"):
            # Real owner callsite: the V3Core recall seam has already
            # admitted an outer-reader token before invoking this helper,
            # so the worker reservation must NOT double-count that outer
            # token.  ``current_outer=True`` tells PgPool to treat
            # ``_outer_readers - 1`` as the "other outer readers" count.
            # Use signature inspection so legacy/fake owners without this
            # kwarg (incl. unit tests using mocks / stub pools) keep
            # working — we only forward when supported.
            import inspect as _inspect
            try:
                _sig = _inspect.signature(owner.try_reserve_workers)
                _supports_current_outer = (
                    "current_outer" in _sig.parameters
                    or any(
                        p.kind is _inspect.Parameter.VAR_KEYWORD
                        for p in _sig.parameters.values()
                    )
                )
            except (TypeError, ValueError):
                _supports_current_outer = False
            if _supports_current_outer:
                reservation = owner.try_reserve_workers(
                    desired=3, minimum=2, current_outer=current_outer
                )
            else:
                reservation = owner.try_reserve_workers(desired=3, minimum=2)
            if reservation.granted < 2:
                # Hard reject: cannot run the parallel helper without the
                # minimum worker set, and the A2 contract forbids falling
                # back to an unguarded reader race.  Tell the caller to
                # force the main lookup onto its serial path so it never
                # starts an unreserved parallel race.
                return False
        try:
            workers = reservation.granted if reservation is not None else 3
            if cache is not None:
                h._qa_keyword_cache_lookup(
                    None,
                    terms,
                    cache,
                    pg=pg,
                    parallel=True,
                    parallel_workers=workers,
                    rare_limit=rare_limit,
                    per_term_limit=per_term_limit,
                    freq_limit=freq_limit,
                    tail_quota=tail_quota,
                )
            else:
                h._combined_qa_keyword_lookup_parallel(
                    pg,
                    terms,
                    workers=workers,
                    rare_limit=rare_limit,
                    per_term_limit=per_term_limit,
                    freq_limit=freq_limit,
                    tail_quota=tail_quota,
                )
        except PrefetchDeadlineExceeded:
            raise
        except Exception:
            return False
        finally:
            if reservation is not None:
                reservation.token.close()
        return True
    else:
        # Pure cache hit — still invoke the cache lookup to register the
        # terms, but in serial mode (no parallel workers).
        try:
            h._qa_keyword_cache_lookup(
                None,
                terms,
                cache,
                pg=pg,
                parallel=False,
                parallel_workers=3,
                rare_limit=rare_limit,
                per_term_limit=per_term_limit,
                freq_limit=freq_limit,
                tail_quota=tail_quota,
            )
        except PrefetchDeadlineExceeded:
            raise
        except Exception:
            return False
        return True


_QA_KEYWORD_CACHE_INIT_LOCK = threading.Lock()


def _qa_keyword_cache_for_pool(
    pool: Any,
    version: tuple[int, int] | None,
    params: tuple[Any, ...],
) -> dict[str, Any] | None:
    """Return a pool-scoped read cache when a stable QA version is available.

    The current write path appends QA rows and only repairs embeddings in
    place.  ``(COUNT(*), MAX(id))`` therefore changes for every supported
    content insert/delete while embedding-only repairs keep the text stable.
    A cache is refused when the version cannot be read, so legacy/fake stores
    retain their exact old behavior rather than guessing freshness.
    """
    if pool is None or version is None:
        return None
    owner = pool
    while isinstance(owner, DeadlinePoolView):
        owner = getattr(owner, "_pool", None)
    if owner is None:
        return None
    try:
        with _QA_KEYWORD_CACHE_INIT_LOCK:
            cache = getattr(owner, "_prefetch_qa_keyword_cache", None)
            if not isinstance(cache, dict):
                cache = {"version": None, "params": None, "terms": {}, "lock": threading.RLock()}
                setattr(owner, "_prefetch_qa_keyword_cache", cache)
            lock = cache.get("lock")
            if lock is None:
                lock = threading.RLock()
                cache["lock"] = lock
        with lock:
            if cache.get("version") != version or cache.get("params") != params:
                cache["version"] = version
                cache["params"] = params
                cache["terms"] = {}
            elif not isinstance(cache.get("terms"), dict):
                cache["terms"] = {}
        return cache
    except Exception:
        # A custom pool without writable instance attributes is not cacheable;
        # this is a performance hint, never a reason to change recall output.
        return None


def _qa_keyword_cache_lookup(
    cursor,
    terms: list[str],
    cache: dict[str, Any],
    *,
    pg=None,
    parallel: bool = False,
    parallel_workers: int = 2,
    rare_limit: int,
    per_term_limit: int,
    freq_limit: int,
    tail_quota: int = 0,
    hooks: Any = None,
) -> tuple[dict[str, int], list[list[tuple]]]:
    """Read/fill a pool-scoped QA cache without exposing partial entries.

    2026-10-08 P0-B3: ``tail_quota`` is forwarded to both the serial and the
    parallel SQL lookup so every cache fill admits head + tail. The cache
    identity tuple carries T as its fourth element (see
    ``_qa_keyword_cache_for_pool``), so a T change invalidates cached
    head-only rows rather than serving a stale admission set.
    """
    h = _resolve_hooks(hooks)
    lock = cache.get("lock")
    if lock is None:
        with _QA_KEYWORD_CACHE_INIT_LOCK:
            lock = cache.get("lock")
            if lock is None:
                lock = threading.RLock()
                cache["lock"] = lock
    with lock:
        cached_terms = cache.get("terms")
        if not isinstance(cached_terms, dict):
            cached_terms = {}
            cache["terms"] = cached_terms

        missing_terms: list[str] = []
        missing_keys: set[str] = set()
        for term in terms:
            key = str(term).lower()
            if key not in cached_terms and key not in missing_keys:
                missing_keys.add(key)
                missing_terms.append(term)

        if missing_terms:
            if parallel and pg is not None:
                missing_freq, missing_rows = h._combined_qa_keyword_lookup_parallel(
                    pg,
                    missing_terms,
                    workers=parallel_workers,
                    rare_limit=rare_limit,
                    per_term_limit=per_term_limit,
                    freq_limit=freq_limit,
                    tail_quota=tail_quota,
                )
            else:
                missing_freq, missing_rows = h._combined_qa_keyword_lookup(
                    cursor,
                    missing_terms,
                    rare_limit=rare_limit,
                    per_term_limit=per_term_limit,
                    freq_limit=freq_limit,
                    tail_quota=tail_quota,
                )
            new_entries = {}
            for index, term in enumerate(missing_terms):
                key = str(term).lower()
                new_entries[key] = (
                    int(missing_freq.get(key, 0)),
                    missing_rows[index],
                )
            cached_terms.update(new_entries)

        frequencies = {
            str(term).lower(): int(cached_terms[str(term).lower()][0])
            for term in terms
        }
        rows = [cached_terms[str(term).lower()][1] for term in terms]
        return frequencies, rows


_SCOPED_INV_CACHE_TTL_S = 30.0
_SCOPED_INV_CACHE: dict[str, tuple[float, bool]] = {}
_SCOPED_INV_CACHE_LOCK = threading.Lock()


def clear_scoped_qa_invalidation_cache() -> None:
    """Clear the process-local ``_scoped_qa_invalidation_clause`` TTL cache."""
    with _SCOPED_INV_CACHE_LOCK:
        _SCOPED_INV_CACHE.clear()


def _scoped_qa_invalidation_clause(cur: Any, alias: str = "q", *, hooks: Any = None) -> str:
    h = _resolve_hooks(hooks)
    real_cur = h._is_real_pg_cursor(cur)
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


def _search_scoped_qa_keyword(
    pg: Any,
    terms: list[str],
    read_context: ReadContext,
    limit: int,
    *,
    hooks: Any = None,
) -> list[tuple[RecallHit, float]]:
    if pg is None or not terms:
        return []
    h = _resolve_hooks(hooks)
    out: list[tuple[RecallHit, float]] = []
    with h._lease_pg_connection(pg) as conn:
        if not conn:
            return out
        with conn.cursor() as cur:
            if not h.has_table_scope_columns(cur, "qa_pairs"):
                return out
            scope_sql, scope_params = qa_scope_sql_filter(read_context, alias="q")
            inv_sql = h._scoped_qa_invalidation_clause(cur, alias="q")
            patterns = [f"%{t}%" for t in terms[:12]]
            cur.execute(
                f"""
                SELECT q.id, q.timestamp, q.question, q.answer, q.session_id,
                       q.scope, q.project_id, q.agent_id
                  FROM public.qa_pairs q
                 WHERE q.answer IS NOT NULL
                   AND COALESCE(q.session_id, '') NOT LIKE '%%.trajectory%%'
                   AND (q.source_id LIKE 'qa_sync/%%' OR q.source_id LIKE 'qa_import/%%')
                   AND {scope_sql}
                   {inv_sql}
                   AND (q.question ILIKE ANY(%s) OR q.answer ILIKE ANY(%s))
                 ORDER BY q.id DESC
                 LIMIT %s
                """,
                (*scope_params, patterns, patterns, max(int(limit), 1)),
            )
            for qid, qts, qq, qa_ans, qsess, qscope, qpid, qaid in cur.fetchall():
                q_str = str(qq or "")
                a_str = str(qa_ans or "")
                low = (q_str + "\n" + a_str).lower()
                matched = sum(1 for t in terms if t.lower() in low)
                score = min(0.5 + 0.15 * matched, 2.0)
                qfull = f"[{str(qts or '')}] Q: {q_str}\nA: {a_str}"
                ms = MemoryScope(
                    scope=str(qscope or "global").strip().lower(),
                    project_id=str(qpid or "").strip(),
                    agent_id=str(qaid or "").strip(),
                    session_id=str(qsess or "").strip(),
                )
                out.append((
                    RecallHit(
                        source_id=f"qa_{qid}",
                        title=q_str[:50],
                        content_preview=qfull[:500],
                        content=qfull,
                        category="qa",
                        tags=[],
                        rrf_score=score,
                        kind="qa",
                        created_at=str(qts or ""),
                        memory_scope=ms,
                    ),
                    score,
                ))
    return out


def _search_scoped_qa_vector(
    pg: Any,
    q_emb: list[float],
    read_context: ReadContext,
    limit: int,
    *,
    hooks: Any = None,
) -> list[RecallHit]:
    if pg is None or not q_emb:
        return []
    h = _resolve_hooks(hooks)
    emb_str = "[" + ",".join(str(x) for x in q_emb) + "]"
    out: list[RecallHit] = []
    with h._lease_pg_connection(pg) as conn:
        if not conn:
            return out
        with conn.cursor() as cur:
            if not h.has_table_scope_columns(cur, "qa_pairs"):
                return out
            scope_sql, scope_params = qa_scope_sql_filter(read_context, alias="q")
            inv_sql = h._scoped_qa_invalidation_clause(cur, alias="q")
            if h._is_real_pg_cursor(cur):
                cur.execute(
                    f"""
                    WITH scoped_candidates AS MATERIALIZED (
                        SELECT q.id, q.timestamp, q.question, q.answer, q.session_id,
                               q.scope, q.project_id, q.agent_id, q.embedding
                          FROM public.qa_pairs q
                         WHERE q.embedding IS NOT NULL
                           AND NULLIF(BTRIM(q.answer), '') IS NOT NULL
                           AND COALESCE(q.session_id, '') NOT LIKE '%%.trajectory%%'
                           AND (q.source_id LIKE 'qa_sync/%%' OR q.source_id LIKE 'qa_import/%%')
                           AND {scope_sql}
                           {inv_sql}
                    )
                    SELECT id, timestamp, question, answer, session_id,
                           scope, project_id, agent_id,
                           1 - (embedding <=> %s::vector) AS cosine
                      FROM scoped_candidates
                     ORDER BY embedding <=> %s::vector
                     LIMIT %s
                    """,
                    (*scope_params, emb_str, emb_str, max(int(limit), 1)),
                )
            else:
                cur.execute(
                    f"""
                    SELECT q.id, q.timestamp, q.question, q.answer, q.session_id,
                           q.scope, q.project_id, q.agent_id,
                           1 - (q.embedding <=> %s::vector) AS cosine
                      FROM public.qa_pairs q
                     WHERE q.embedding IS NOT NULL
                       AND NULLIF(BTRIM(q.answer), '') IS NOT NULL
                       AND COALESCE(q.session_id, '') NOT LIKE '%%.trajectory%%'
                       AND (q.source_id LIKE 'qa_sync/%%' OR q.source_id LIKE 'qa_import/%%')
                       AND {scope_sql}
                       {inv_sql}
                     ORDER BY q.embedding <=> %s::vector
                     LIMIT %s
                    """,
                    (emb_str, *scope_params, emb_str, max(int(limit), 1)),
                )
            for qid, qts, qq, qa_ans, qsess, qscope, qpid, qaid, cos in cur.fetchall():
                sim = float(cos or 0.0)
                if sim < 0.35:
                    continue
                q_str = str(qq or "")
                a_str = str(qa_ans or "")
                if not a_str.strip():
                    continue
                qfull = f"[{str(qts or '')}] Q: {q_str}\nA: {a_str}"
                ms = MemoryScope(
                    scope=str(qscope or "global").strip().lower(),
                    project_id=str(qpid or "").strip(),
                    agent_id=str(qaid or "").strip(),
                    session_id=str(qsess or "").strip(),
                )
                out.append(
                    RecallHit(
                        source_id=f"qa_{qid}",
                        title=q_str[:50],
                        content_preview=qfull[:500],
                        content=qfull,
                        category="qa",
                        tags=[],
                        cosine=sim,
                        rrf_score=0.0,
                        kind="qa",
                        created_at=str(qts or ""),
                        memory_scope=ms,
                    )
                )
    return out
