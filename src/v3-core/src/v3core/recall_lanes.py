"""Phase 1 and Phase 2 recall lane collection helpers.

Extracted from ``v3core.recall_pool`` (Stage 3 / PR 3). Patchable hooks are
resolved lazily through ``v3core.recall_pool`` (via ``hooks``) so existing test
monkeypatches continue to intercept runtime calls. ``recall_v2`` is never
imported here so dependency direction remains strictly one-way.
"""
from __future__ import annotations

from concurrent.futures import TimeoutError as FuturesTimeoutError
import contextvars
import inspect
import logging
import math
import threading
import time
from typing import TYPE_CHECKING, Any

from . import config as _config
from ._deadline import DeadlinePoolView, PrefetchDeadlineExceeded, coerce_deadline
from .memory_scope import qa_scope_sql_filter, read_context_cache_key
from .tokenizer import is_salient_keyword_token
from .types import RecallHit

if TYPE_CHECKING:
    from .recall_pool import RecallRunState

logger = logging.getLogger("v3core.recall_pool")


def _resolve_hooks(hooks: Any = None) -> Any:
    """Resolve the recall_pool facade lazily to avoid import cycles."""
    if hooks is not None:
        return hooks
    from . import recall_pool as _rp

    return _rp


def _collect_keyword_and_qa_lanes(state: RecallRunState, *, hooks: Any = None) -> None:
    """Phase 1: PG/SQLite keyword lookup, active-memory keyword hits, QA snapshot/cache lookup, and probes."""
    _hooks = _resolve_hooks(hooks)
    query = state.query
    query_terms = state.query_terms
    pg = state.pg
    _pg_pool = state.pg_pool
    _use_combined_qa = state.use_combined_qa
    config = state.config
    read_context = state.read_context
    explicit_reader = state.explicit_reader
    scoped = state.scoped
    deadline = state.deadline
    include_keyword = state.include_keyword
    include_topic = state.include_topic
    rerank_top_n = state.rerank_top_n
    limit = state.limit
    outer_admitted = state.outer_admitted
    trace = state.trace
    hits = state.hits
    kw_ids = state.kw_ids
    _total_qa = state.total_qa
    _rare_bonus = state.rare_bonus
    _qa_boost_sig = state.qa_boost_sig
    _delivery_boost_sig = state.delivery_boost_sig
    _delivery_hits_raw = state.delivery_hits_raw

    # Keyword path — PG topics 表（优先）或 SQLite topic_blocks 兜底
    # Keyword + QA lanes (single combined block — both seams share the
    # `kw_ids` set + the kind discriminant on each hit).
    _hooks._probe(trace, 'lane_start', 'keyword')
    _hooks._probe(trace, 'lane_start', 'qa')
    # Explicit lane (active-memory): the legacy code reuses kw_ids/vec_ids
    # so these rows still flow through the existing RRF machinery; the probe
    # only records that the explicit reader actually returned rows.
    _hooks._probe(trace, 'lane_start', 'explicit')
    # G6B Slice D (D2): always initialize the explicit-lane id-capture lists
    # so the lane_finish probe below can read them regardless of which path
    # ran (include_keyword and/or include_card_vector).
    _am_kw_ids_for_probe: list[str] = []
    _am_vec_ids_for_probe: list[str] = []
    _am_kw_rank_for_trace: dict[str, int] | None = {} if trace is not None else None
    _am_vec_rank_for_trace: dict[str, int] | None = {} if trace is not None else None
    _am_vec_score_for_trace: dict[str, float] | None = {} if trace is not None else None
    _top_explicit_passage_id: str | None = None
    _am_kw_reader_seen = False  # reader resolver ran for kw seam
    _am_vec_reader_seen = False  # reader resolver ran for vec seam
    _am_kw_reader_present = False  # kw reader resolved to non-None
    _am_vec_reader_present = False  # vec reader resolved to non-None
    # G6B Slice H: QA-vector-only ids for the qa-lane provenance probe.
    # Initialised BEFORE the QA vector block runs so the lane_candidates
    # / lane_finish probes below can read it even if the vector path is
    # skipped (include_card_vector=False), errors out, or pg is None.
    # The QA-vector hit still flows through vec_ids.add(_qsid) unchanged
    # so the frozen qa_vec_rank ranking path picks it up.
    _qa_vec_ids_for_probe: list[str] = []
    _t_kw0 = time.perf_counter()
    if include_keyword:
        if deadline is not None:
            deadline.check(context="keyword path")
        try:
            # 2026-09-09 P2a: active-memory keyword retrieval at the candidate-
            # collection seam. Reuses the same `pg` + bound deadline, adds hits
            # to the existing kw_ids set so the existing KW_RRF_WEIGHT=0.5 path
            # picks them up unchanged. No new RRF lane, no new connection.
            try:
                if deadline is not None:
                    deadline.check(context="active memory keyword path")
                _am_reader = _hooks._active_memory_reader_for(pg, deadline)
                _am_kw_reader_seen = True
                _am_kw_reader_present = _am_reader is not None
                if _am_reader is not None:
                    try:
                        _am_kw_rows = _am_reader.search_keyword(
                            query, limit=max(rerank_top_n or 0, limit * 3), read_context=explicit_reader
                        )
                    except PrefetchDeadlineExceeded:
                        # A8 (G6B Slice B): record the lane timeout
                        # BEFORE the raise.
                        try:
                            _hooks._probe(trace, 'lane_finish', 'explicit', timed_out=True, reason='deadline')
                        except Exception:
                            pass
                        raise
                    except Exception as _am_kw_exc:
                        # A7 (G6B Slice B): record the degradation in the
                        # trace BEFORE the existing logger call.
                        try:
                            _hooks._probe(trace, 'error', 'lane=explicit: ' + str(_am_kw_exc)[:200])
                        except Exception:
                            pass
                        logger.debug(
                            "active-memory keyword search failed: %s",
                            _hooks._safe_err(_am_kw_exc)[:200],
                        )
                        _am_kw_rows = []
                    # Snapshot the explicit ids BEFORE adding to hits so the
                    # probe can record the *real* active-memory provenance
                    # even after _add_active_memory_to_hits mutates the dict.
                    for _row_rank, _row in enumerate((_am_kw_rows or []), start=1):
                        try:
                            _mid = _row.get("memory_id") or _row.get("source_id")
                        except Exception:
                            _mid = None
                        if isinstance(_mid, str) and _mid:
                            _am_kw_ids_for_probe.append(_mid)
                            if _am_kw_rank_for_trace is not None:
                                _am_kw_rank_for_trace.setdefault(_mid, _row_rank)
                    _hooks._add_active_memory_to_hits(
                        _am_kw_rows, hits=hits, target_ids=kw_ids, with_cosine=False
                    )
            except PrefetchDeadlineExceeded:
                # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
                try:
                    _hooks._probe(trace, 'lane_finish', 'explicit', timed_out=True, reason='deadline')
                except Exception:
                    pass
                raise
            except Exception as _am_kw_outer:
                # A7 (G6B Slice B): record the degradation in the trace
                # BEFORE the existing logger call.
                try:
                    _hooks._probe(trace, 'error', 'lane=explicit: ' + str(_am_kw_outer)[:200])
                except Exception:
                    pass
                logger.debug(
                    "active-memory keyword seam failed: %s",
                    _hooks._safe_err(_am_kw_outer)[:200],
                )
                _am_kw_ids_for_probe = []
            _kw_topics = []
            _qa_hits_raw = []  # 2026-08-09: QA 原文命中 (PG 分支填充, 兜底空)
            _qa_boost_sig: dict[str, tuple] = {}  # 2026-08-12 A-1: (min_freq, 低频词数) 保送信号
            _delivery_boost_sig: dict[str, tuple] = {}  # 2026-10-17 B6: 同一精确命中信号, 用于 assistant delivery
            _term_freq = {}  # 2026-08-09: query 词频 (稀有词加权)
            _rare_bonus = {}  # 2026-08-09: 稀有词命中 QA 的排序提升分 (source_id -> bonus, 0.08 封顶)
            _terms = [t for t in query_terms if len(t) > 1] if query_terms else []
            if not _terms and query.strip():
                _terms = [query.strip().lower()]

            if scoped and _hooks.resolve_scoped_qa_recall(config) and _terms and _hooks._pg_is_connected(pg, deadline):
                try:
                    _sq_kw = _hooks._search_scoped_qa_keyword(
                        pg, _terms, explicit_reader, max(rerank_top_n or 0, limit * 3)
                    )
                    for _hit, _sc in _sq_kw:
                        kw_ids.add(_hit.source_id)
                        if _hit.source_id in hits:
                            hits[_hit.source_id].rrf_score = max(hits[_hit.source_id].rrf_score, _sc)
                        else:
                            hits[_hit.source_id] = _hit
                except PrefetchDeadlineExceeded:
                    raise
                except Exception as _sq_kw_err:
                    logger.debug("scoped QA keyword search failed: %s", _hooks._safe_err(_sq_kw_err)[:160])

            _pg_connected = not scoped and bool(_terms and _hooks._pg_is_connected(pg, deadline))
            # 2026-09-02 P1.3.1: snapshot serves the long-query path itself,
            # so do not reserve three QA workers for _qa_prefill_parallel_cache
            # when snapshot eligibility is met (preserves the A2 writer slot).
            _qa_snapshot_min_terms = _hooks._resolve_qa_snapshot_min_terms(config)
            _qa_snap_warm = _hooks._qa_snapshot_is_warm(
                _pg_pool, scope_key=read_context_cache_key(read_context)
            )
            _snapshot_eligible = (
                _pg_connected
                and _use_combined_qa
                and _qa_snapshot_min_terms > 0
                and (len(_terms) >= _qa_snapshot_min_terms or _qa_snap_warm)
            )
            # P1.3 + A2: track whether the prefill succeeded so the main
            # keyword cache lookup NEVER spins up an unreserved parallel
            # race when the prefill was rejected (granted<2) or failed.
            # Snapshot-served long queries must not reserve workers — the
            # _snapshot_eligible short-circuit above skips this whole branch.
            if _pg_connected and not _snapshot_eligible and _hooks._qa_parallel_allowed(_pg_pool, _terms):
                _hooks._qa_prefill_parallel_cache(
                    pg,
                    _pg_pool,
                    _terms,
                    rerank_top_n=rerank_top_n,
                    limit=limit,
                    config=config,
                    current_outer=outer_admitted,
                    read_context=read_context,
                )

            if _pg_connected:
                # PG ILIKE 搜索 — split-lease execution:
                # 1) Short-lived lease fetches version metadata, any missing
                #    snapshot raw rows, and assistant delivery candidates.
                # 2) Lease is released BEFORE CPU-bound snapshot lowercasing,
                #    substring matching, candidate dedup, and scoring.
                # 3) If snapshot lookup fails or is ineligible, a short-lived
                #    lease runs only the SQL fallback queries and releases
                #    immediately after fetching rows.
                try:
                    _term_freq = {_t.lower(): 0 for _t in _terms}
                    _term_freq_ok = True
                    _qa_matched_terms_by_id: dict = {}
                    _total_qa = 0
                    _total_qa_version = None
                    _total_qa_ok = False
                    _qa_per_term_limit = max(rerank_top_n or 0, limit * 2) // max(len(_terms), 1)
                    _qa_per_term_min = int((config.get("recall") or {}).get("qa_per_term_min", 10))
                    _qa_per_term_limit = max(_qa_per_term_limit, _qa_per_term_min)
                    _qa_rare_limit = max(rerank_top_n or 0, limit * 3)
                    _qa_freq_limit = max(rerank_top_n or 0, limit * 8)
                    if isinstance(config, dict):
                        _qa_freq_limit = int((config.get("recall") or {}).get("qa_freq_limit", _qa_freq_limit) or _qa_freq_limit)
                    _qa_tail_quota = _hooks._resolve_qa_tail_quota(config)
                    _combined_qa_rows = None
                    _qa_cache_params = (
                        int(_qa_rare_limit),
                        int(_qa_per_term_limit),
                        int(_qa_freq_limit),
                        int(_qa_tail_quota),
                        read_context_cache_key(read_context),
                    )
                    _unscoped_qa_clause = ""
                    _unscoped_qa_params: tuple[Any, ...] = ()
                    _qa_cache = None
                    _topic_snapshot_cache = None
                    _topic_snapshot_main: list = []
                    _topic_snapshot_rare: list[list] = [[] for _ in _terms]
                    _topic_version = None
                    _qa_snapshot_raw = None
                    _topic_snapshot_raw = None
                    _got_pg_conn = False
                    _cursor_is_real_pg = False
                    _qa_rows_per_term: list[list] = []
                    _qa_is_rare_per_term: list[bool] = []
                    _qa_terms_in_order: list[str] = []
                    _qa_term_limits: list[int] = []
                    _legacy_qa_fetched = False

                    def _run_keyword_sql_fallback(_fb_conn, _fb_cur, *, need_qa: bool, need_topic: bool) -> None:
                        nonlocal _term_freq, _term_freq_ok, _combined_qa_rows, _legacy_qa_fetched
                        if need_qa:
                            if _use_combined_qa and _total_qa_ok and _combined_qa_rows is None and not _unscoped_qa_clause:
                                try:
                                    if _qa_cache is not None:
                                        _term_freq, _combined_qa_rows = _hooks._qa_keyword_cache_lookup(
                                            _fb_cur,
                                            _terms,
                                            _qa_cache,
                                            pg=pg,
                                            parallel=False,
                                            rare_limit=_qa_rare_limit,
                                            per_term_limit=_qa_per_term_limit,
                                            freq_limit=_qa_freq_limit,
                                            tail_quota=_qa_tail_quota,
                                        )
                                except PrefetchDeadlineExceeded:
                                    raise
                                except Exception:
                                    try:
                                        _fb_conn.rollback()
                                    except Exception:
                                        pass
                            if _use_combined_qa and _total_qa_ok and _combined_qa_rows is None:
                                try:
                                    _term_freq, _combined_qa_rows = _hooks._combined_qa_keyword_lookup(
                                        _fb_cur,
                                        _terms,
                                        rare_limit=_qa_rare_limit,
                                        per_term_limit=_qa_per_term_limit,
                                        freq_limit=_qa_freq_limit,
                                        tail_quota=_qa_tail_quota,
                                        scope_clause=_unscoped_qa_clause,
                                        scope_params=_unscoped_qa_params,
                                    )
                                except PrefetchDeadlineExceeded:
                                    raise
                                except Exception:
                                    try:
                                        _fb_conn.rollback()
                                    except Exception:
                                        pass
                            if _combined_qa_rows is None and _total_qa_ok:
                                try:
                                    _patterns = [f'%{_t}%' for _t in _terms]
                                    _fb_cur.execute(
                                        "SELECT p, COUNT(*) FROM qa_pairs, unnest(%s::text[]) AS p "
                                        "WHERE question ILIKE p OR answer ILIKE p GROUP BY p",
                                        (_patterns,),
                                    )
                                    for _pat, _cnt in _fb_cur.fetchall():
                                        _term_freq[_pat.strip("%")] = int(_cnt or 0)
                                except PrefetchDeadlineExceeded:
                                    raise
                                except Exception:
                                    _term_freq_ok = False
                                    logger.debug("词频统计失败, 稀有加权禁用: %s", _hooks._safe_err(Exception)[:80])
                        if need_topic:
                            _wheres = []
                            _params = []
                            for _t in _terms:
                                _wheres.append("(title ILIKE %s OR body ILIKE %s OR summary ILIKE %s OR EXISTS (SELECT 1 FROM unnest(keywords) kw WHERE kw ILIKE %s))")
                                _params.extend([f'%{_t}%', f'%{_t}%', f'%{_t}%', f'%{_t}%'])
                            _params.append(max(rerank_top_n or 0, limit * 3))
                            _hooks._execute_topic_ts_query(
                                _fb_cur,
                                f"SELECT topic_id, title, summary, body, COALESCE(updated_at, created_at) FROM topics "
                                f"WHERE status='active' AND ({' OR '.join(_wheres)}) LIMIT %s",
                                _params,
                            )
                            for _r in _fb_cur.fetchall():
                                _kw_topics.append(_r)

                            try:
                                _topic_rare_terms = [
                                    t for t in _terms if is_salient_keyword_token(t, min_ascii_len=4)
                                ]
                                _topic_rare_batch = None
                                if _use_combined_qa and _hooks._is_real_pg_cursor(_fb_cur):
                                    try:
                                        _topic_rare_batch = _hooks._combined_topic_rare_keyword_lookup(
                                            _fb_cur,
                                            _topic_rare_terms,
                                            max(rerank_top_n or 0, limit * 3),
                                        )
                                    except PrefetchDeadlineExceeded:
                                        raise
                                    except Exception:
                                        try:
                                            _fb_conn.rollback()
                                        except Exception:
                                            pass
                                if _topic_rare_batch is not None:
                                    _existing_t = {r[0] for r in _kw_topics}
                                    for _et in _topic_rare_batch:
                                        if _et[0] not in _existing_t:
                                            _existing_t.add(_et[0])
                                            _kw_topics.append(_et)
                                for _rt in ([] if _topic_rare_batch is not None else _topic_rare_terms):
                                    _hooks._execute_topic_ts_query(
                                        _fb_cur,
                                        "SELECT topic_id, title, summary, body, COALESCE(updated_at, created_at) FROM topics "
                                        "WHERE status='active' AND (title ILIKE %s OR body ILIKE %s OR summary ILIKE %s OR EXISTS (SELECT 1 FROM unnest(keywords) kw WHERE kw ILIKE %s)) LIMIT %s",
                                        [f'%{_rt}%', f'%{_rt}%', f'%{_rt}%', f'%{_rt}%', max(rerank_top_n or 0, limit * 3)],
                                    )
                                    _extra_t = _fb_cur.fetchall()
                                    _existing_t = {r[0] for r in _kw_topics}
                                    for _et in _extra_t:
                                        if _et[0] not in _existing_t:
                                            _kw_topics.append(_et)
                            except PrefetchDeadlineExceeded:
                                raise
                            except Exception:
                                pass
                        if need_qa and _combined_qa_rows is None:
                            for _t in _terms:
                                if deadline is not None and _total_qa_ok:
                                    deadline.check(context="qa candidate collection")
                                _tl = _t.lower()
                                _is_rare = _term_freq_ok and _term_freq.get(_tl, 99) <= 3
                                if _is_rare:
                                    _lim = _qa_rare_limit
                                else:
                                    _freq = _term_freq.get(_tl, 0) if _term_freq_ok else 0
                                    _lim = max(_qa_per_term_limit, min(_freq, _qa_freq_limit) if _freq else _qa_per_term_limit)
                                _qa_terms_in_order.append(_t)
                                _qa_term_limits.append(_lim)
                                try:
                                    _legacy_rows = _hooks._qa_legacy_keyword_lookup(
                                        _fb_cur, _t,
                                        limit=_lim,
                                        tail_quota=_qa_tail_quota,
                                        scope_clause=_unscoped_qa_clause,
                                        scope_params=_unscoped_qa_params,
                                    )
                                except PrefetchDeadlineExceeded:
                                    raise
                                except Exception:
                                    _legacy_rows = []
                                _qa_rows_per_term.append(_legacy_rows)
                                _qa_is_rare_per_term.append(_is_rare)
                            _legacy_qa_fetched = True

                    # Lease 1: fetch version metadata, missing snapshot rows,
                    # and assistant delivery candidates (plus SQL fallback
                    # directly when snapshot is ineligible).
                    try:
                        with _hooks._lease_pg_connection(pg) as _pg_conn:
                            if _pg_conn:
                                _got_pg_conn = True
                                with _pg_conn.cursor() as _pg_cur:
                                    _cursor_is_real_pg = _hooks._is_real_pg_cursor(_pg_cur)
                                    try:
                                        _qa_ver_where, _qa_ver_params = _hooks._qa_scope_where_clause(_pg_cur, read_context)
                                        _qa_ver_sql = f"SELECT count(*), COALESCE(max(id), 0) FROM qa_pairs{_qa_ver_where}"
                                        if _qa_ver_params:
                                            _pg_cur.execute(_qa_ver_sql, _qa_ver_params)
                                        else:
                                            _pg_cur.execute(_qa_ver_sql)
                                        _total_row = _pg_cur.fetchone() or (0,)
                                        _total_qa = int(_total_row[0] or 0)
                                        if len(_total_row) > 1:
                                            _total_qa_version = (_total_qa, int(_total_row[1] or 0))
                                        _total_qa_ok = True
                                    except PrefetchDeadlineExceeded:
                                        raise
                                    except Exception:
                                        _term_freq_ok = False
                                        logger.debug("词频统计失败, 稀有加权禁用: %s", _hooks._safe_err(Exception)[:80])
                                    if _hooks.has_table_scope_columns(_pg_cur, "qa_pairs"):
                                        _unscoped_qa_clause, _unscoped_qa_params = qa_scope_sql_filter(None)
                                    _qa_cache = (
                                        _hooks._qa_keyword_cache_for_pool(
                                            _pg_pool,
                                            _total_qa_version,
                                            _qa_cache_params,
                                        )
                                        if _use_combined_qa and _total_qa_ok
                                        else None
                                    )
                                    if (
                                        _snapshot_eligible
                                        and _total_qa_ok
                                        and _hooks._qa_snapshot_load is _hooks._DEFAULT_QA_SNAPSHOT_LOAD
                                    ):
                                        try:
                                            _qa_snapshot_raw = _hooks._qa_snapshot_fetch_raw(
                                                _pg_pool,
                                                _pg_cur,
                                                _total_qa_version,
                                                deadline=deadline,
                                                read_context=read_context,
                                            )
                                        except PrefetchDeadlineExceeded:
                                            raise
                                        except Exception:
                                            _qa_snapshot_raw = None
                                            try:
                                                _pg_conn.rollback()
                                            except Exception:
                                                pass
                                    if (
                                        include_topic
                                        and _snapshot_eligible
                                        and _use_combined_qa
                                        and _cursor_is_real_pg
                                    ):
                                        try:
                                            _pg_cur.execute(
                                                "SELECT COUNT(*), "
                                                "       COALESCE(MAX(topic_id), ''), "
                                                "       COALESCE(MAX(updated_at), 'epoch') "
                                                "FROM topics WHERE status='active'"
                                            )
                                            _tv_row = _pg_cur.fetchone() or (0, "", "epoch")
                                            _topic_version = (
                                                int(_tv_row[0] or 0),
                                                str(_tv_row[1] or ""),
                                                str(_tv_row[2] or "epoch"),
                                            )
                                        except PrefetchDeadlineExceeded:
                                            raise
                                        except Exception:
                                            _topic_version = None
                                            try:
                                                _pg_conn.rollback()
                                            except Exception:
                                                pass
                                        if (
                                            _topic_version is not None
                                            and _hooks._topic_snapshot_load is _hooks._DEFAULT_TOPIC_SNAPSHOT_LOAD
                                        ):
                                            try:
                                                _topic_snapshot_raw = _hooks._topic_snapshot_fetch_raw(
                                                    _pg_pool,
                                                    _pg_cur,
                                                    _topic_version,
                                                    deadline=deadline,
                                                )
                                            except PrefetchDeadlineExceeded:
                                                raise
                                            except Exception:
                                                _topic_snapshot_raw = None
                                                try:
                                                    _pg_conn.rollback()
                                                except Exception:
                                                    pass
                                    # P0-C2: assistant deliveries join the existing
                                    # lexical QA retrieval path, but only their real
                                    # assistant content is searched (never a fake Q).
                                    try:
                                        from .assistant_delivery import keyword_delivery_candidates
                                        _delivery_hits_raw = keyword_delivery_candidates(
                                            _pg_cur, _terms,
                                            limit=max(rerank_top_n or 0, limit * 8),
                                        )
                                    except PrefetchDeadlineExceeded:
                                        raise
                                    except Exception as _delivery_lookup_error:
                                        try:
                                            _pg_conn.rollback()
                                        except Exception:
                                            pass
                                        logger.debug(
                                            "assistant-delivery keyword lookup failed: %s",
                                            _hooks._safe_err(_delivery_lookup_error)[:100],
                                        )
                                    # When snapshot is ineligible, run the SQL fallback
                                    # queries inside this same short-lived lease and
                                    # release immediately before Python dedup/scoring.
                                    if not _snapshot_eligible:
                                        _run_keyword_sql_fallback(
                                            _pg_conn,
                                            _pg_cur,
                                            need_qa=True,
                                            need_topic=include_topic,
                                        )

                        # Lease 1 is now released — perform snapshot lowercasing and
                        # Python substring matching without holding a DB connection.
                        if _got_pg_conn:
                            if _snapshot_eligible and _total_qa_ok:
                                try:
                                    if _hooks._qa_snapshot_load is _hooks._DEFAULT_QA_SNAPSHOT_LOAD:
                                        _snapshot = _hooks._qa_snapshot_build_from_raw(
                                            _total_qa_version,
                                            _qa_snapshot_raw,
                                            deadline=deadline,
                                            read_context=read_context,
                                        )
                                    else:
                                        _snapshot = _hooks._qa_snapshot_load(
                                            pg, _pg_pool, None,
                                            _total_qa_version, config,
                                            deadline=deadline,
                                            read_context=read_context,
                                        )
                                    if _snapshot is not None:
                                        _term_freq, _combined_qa_rows = _hooks._qa_snapshot_lookup(
                                            _snapshot, _terms,
                                            rare_limit=_qa_rare_limit,
                                            per_term_limit=_qa_per_term_limit,
                                            freq_limit=_qa_freq_limit,
                                            tail_quota=_qa_tail_quota,
                                            matched_terms_out=_qa_matched_terms_by_id,
                                            deadline=deadline,
                                        )
                                        _term_freq_ok = True
                                except PrefetchDeadlineExceeded:
                                    raise
                                except Exception:
                                    pass

                            if (
                                include_topic
                                and _snapshot_eligible
                                and _use_combined_qa
                                and _topic_version is not None
                            ):
                                try:
                                    if _hooks._topic_snapshot_load is _hooks._DEFAULT_TOPIC_SNAPSHOT_LOAD:
                                        _topic_snapshot_cache = _hooks._topic_snapshot_build_from_raw(
                                            _topic_version,
                                            _topic_snapshot_raw,
                                            deadline=deadline,
                                        )
                                    else:
                                        _topic_snapshot_cache = _hooks._topic_snapshot_load(
                                            pg, _pg_pool, None,
                                            _topic_version, config,
                                        )
                                except PrefetchDeadlineExceeded:
                                    raise
                                except Exception:
                                    _topic_snapshot_cache = None
                                if _topic_snapshot_cache is not None:
                                    try:
                                        (
                                            _topic_snapshot_main,
                                            _topic_snapshot_rare,
                                        ) = _hooks._topic_snapshot_lookup(
                                            _topic_snapshot_cache,
                                            _terms,
                                            limit=max(rerank_top_n or 0, limit * 3),
                                        )
                                    except Exception:
                                        _topic_snapshot_cache = None
                    finally:
                        _hooks._release_snapshot_in_flight(_qa_snapshot_raw)
                        _hooks._release_snapshot_in_flight(_topic_snapshot_raw)

                    if _got_pg_conn:

                        # Lease 2 (short-lived): only if snapshot was eligible
                        # but QA or topic snapshot lookup failed/returned None.
                        if _snapshot_eligible:
                            _need_qa_sql = _combined_qa_rows is None
                            _need_topic_sql = include_topic and _topic_snapshot_cache is None
                            if _need_qa_sql or _need_topic_sql:
                                with _hooks._lease_pg_connection(pg) as _fb_conn:
                                    if _fb_conn:
                                        with _fb_conn.cursor() as _fb_cur:
                                            _run_keyword_sql_fallback(
                                                _fb_conn,
                                                _fb_cur,
                                                need_qa=_need_qa_sql,
                                                need_topic=_need_topic_sql,
                                            )

                        # Connection-free merge, Phase 1/2 QA dedup, and rare bonus.
                        if include_topic and _topic_snapshot_cache is not None:
                            for _r in _topic_snapshot_main:
                                _kw_topics.append(_r)
                            for _et_list in _topic_snapshot_rare:
                                _existing_t = {r[0] for r in _kw_topics}
                                for _et in _et_list:
                                    if _et[0] not in _existing_t:
                                        _existing_t.add(_et[0])
                                        _kw_topics.append(_et)

                        _qa_hits_raw = []
                        _seen_qa = set()
                        if not _legacy_qa_fetched and _combined_qa_rows is not None:
                            for _t in _terms:
                                if deadline is not None and _total_qa_ok:
                                    deadline.check(context="qa candidate collection")
                                _tl = _t.lower()
                                _is_rare = _term_freq_ok and _term_freq.get(_tl, 99) <= 3
                                if _is_rare:
                                    _lim = _qa_rare_limit
                                else:
                                    _freq = _term_freq.get(_tl, 0) if _term_freq_ok else 0
                                    _lim = max(_qa_per_term_limit, min(_freq, _qa_freq_limit) if _freq else _qa_per_term_limit)
                                _qa_terms_in_order.append(_t)
                                _qa_term_limits.append(_lim)
                                _row_idx = len(_qa_rows_per_term)
                                _qa_rows_per_term.append(
                                    _combined_qa_rows[_row_idx]
                                    if _row_idx < len(_combined_qa_rows)
                                    else []
                                )
                                _qa_is_rare_per_term.append(_is_rare)

                        _phase1_seen = 0
                        for _t, _rows, _lim in zip(_qa_terms_in_order, _qa_rows_per_term, _qa_term_limits):
                            for _r in _rows[:_lim + _qa_tail_quota]:
                                if deadline is not None and (_phase1_seen & 0x3F) == 0:
                                    deadline.check(context="qa phase1 dedup")
                                _phase1_seen += 1
                                if _r[0] not in _seen_qa:
                                    _seen_qa.add(_r[0])
                                    _qa_hits_raw.append(_r)

                        if _term_freq_ok:
                            _rare_terms_ordered = [
                                _t for _t, _is_rare in zip(_qa_terms_in_order, _qa_is_rare_per_term)
                                if _is_rare
                            ]
                            _phase2_seen = 0
                            for _t in _rare_terms_ordered:
                                _idx = _qa_terms_in_order.index(_t)
                                _rows = _qa_rows_per_term[_idx]
                                for _r in _rows:
                                    _rare_bonus[f"qa_{_r[0]}"] = 0.08
                                for _r in _rows[_qa_per_term_limit:]:
                                    if deadline is not None and (_phase2_seen & 0x3F) == 0:
                                        deadline.check(context="qa phase2 dedup")
                                    _phase2_seen += 1
                                    if _r[0] not in _seen_qa:
                                        _seen_qa.add(_r[0])
                                        _qa_hits_raw.append(_r)
                except PrefetchDeadlineExceeded:
                    # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
                    try:
                        _hooks._probe(trace, 'lane_finish', 'keyword', timed_out=True, reason='deadline')
                    except Exception:
                        pass
                    raise
                except Exception as _e:
                    # A7 (G6B Slice B): record the degradation in the
                    # trace BEFORE the existing logger call.
                    try:
                        _hooks._probe(trace, 'error', 'lane=keyword: ' + str(_e)[:200])
                    except Exception:
                        pass
                    logger.debug("PG keyword search failed: %s", str(_e)[:100])
            elif _terms and include_topic:
                # SQLite 兜底
                import os as _os
                _kw_db = str(_config._resolve_data_dir(config) / 'v3_topic_full.db')
                if _os.path.exists(_kw_db):
                    import sqlite3 as _sqlite3
                    _c = _sqlite3.connect(_kw_db)
                    _c.execute("PRAGMA case_sensitive_like=0")
                    _wheres = ' OR '.join(
                        "(title LIKE ? OR body LIKE ? OR summary LIKE ?)"
                        for _ in _terms
                    )
                    _params = []
                    for _t in _terms:
                        _params.extend([f'%{_t}%', f'%{_t}%', f'%{_t}%'])
                    _params.append(max(rerank_top_n or 0, limit * 3))
                    _rows = _c.execute(
                        f"SELECT id, title, summary, body FROM topic_blocks WHERE {_wheres} LIMIT ?",
                        _params
                    ).fetchall()
                    for _r in _rows:
                        _kw_topics.append((_r[0], _r[1], _r[2], _r[3]))
                    _c.close()

            for _r in _kw_topics:
                _sid = f"topic_{_r[0]}"
                kw_ids.add(_sid)
                # 2026-08-09: body 优先, summary 兜底 — summary 常丢细节 (Sweden 案例:
                # summary 没提瑞典, body 有"她来自瑞典" — 注入 summary 导致模型答'记忆中没有')
                _full = (_r[3] or '') or (_r[2] or '')
                # 2026-08-09: 主题卡关键词评分 — 匹配词数 + 稀有词加成 (与 QA 逻辑对称)
                # 原来写死 0.5 — 泛词(research)命中一堆卡同分, 精确实体(adoption)卡无法凸显
                _t_score = 0.5
                try:
                    _t_lower = ((_r[1] or '') + ' ' + (_r[2] or '') + ' ' + (_r[3] or '')).lower()
                    _t_match = [
                        t for t in _terms
                        if is_salient_keyword_token(t) and t.lower() in _t_lower
                    ]
                    _t_score = 0.5 + 0.15 * len(_t_match)
                except PrefetchDeadlineExceeded:
                    # A8 (G6B Slice B): record the lane timeout BEFORE
                    # the raise.  Inside the topic-keyword scoring block.
                    try:
                        _hooks._probe(trace, 'lane_finish', 'keyword', timed_out=True, reason='deadline')
                    except Exception:
                        pass
                    raise
                except Exception:
                    pass
                _raw_topic_ts = _r[4] if len(_r) > 4 else None
                _topic_created_at = (
                    _raw_topic_ts.isoformat()
                    if hasattr(_raw_topic_ts, "isoformat")
                    else (str(_raw_topic_ts) if _raw_topic_ts else "")
                )
                hits[_sid] = RecallHit(
                    source_id=_sid,
                    title=_r[1] or '',
                    content_preview=_full[:500],
                    content=_full,  # 2026-08-08: 全文通道
                    category='topic',
                    tags=[],
                    rrf_score=min(_t_score, 1.5),  # 2026-08-09: 上限 1.5 — 多词命中允许更高
                    kind='topic',
                    created_at=_topic_created_at,
                )

            # 2026-08-09: QA 原文命中加入结果 (用户: 原文精确匹配就该兜住)
            # 2026-08-09: 评分按匹配词数 — 高频泛词(Melanie)命中多但每个词信息量低,
            # 稀有词(charity)命中少但信息量高; 按 query 词在原文的出现数加权,
            # 避免"Melanie"命中 100 条把"charity race"原文挤出 top20
            try:
                _qa_terms = [t for t in _terms if is_salient_keyword_token(t)]  # CJK-aware salience (keeps 2-char CJK, drops 1-2 char ASCII & stopwords)
                # 2026-09-04 P1.3.1 deadline-closure: when the snapshot path
                # populated ``_qa_matched_terms_by_id`` we reuse it to skip
                # the second per-candidate ``term in q+a`` substring scan.
                # The prebuilt dict is keyed by row id and stores term
                # indices in ``_terms`` order; we map those indices back to
                # the original-case terms to keep rare / min-frequency /
                # boost semantics identical.  When the dict is empty (SQL
                # / non-snapshot / no-Automaton-fallback paths) the original
                # substring check is preserved as a fail-safe.
                _have_snapshot_meta = bool(_qa_matched_terms_by_id)
                _score_seen = 0
                for _r in _qa_hits_raw:
                    # 2026-09-04 P1.3.1 deadline-closure: probe the bound every
                    # 64 candidates inside the QA scoring loop so a long hit
                    # list cannot overrun the SLO.  PrefetchDeadlineExceeded
                    # propagates through the surrounding try/except.
                    if deadline is not None and (_score_seen & 0x3F) == 0:
                        deadline.check(context="qa scoring")
                    _score_seen += 1
                    _sid = f"qa_{_r[0]}"
                    kw_ids.add(_sid)
                    _q = (_r[2] or '')
                    _a = (_r[3] or '')
                    _ts = str(_r[1] or '')
                    _full = f"[{_ts}] Q: {_q}\nA: {_a}"
                    # 匹配质量: 该 QA 命中了几个 query 词 (区分稀有词: 词在全部 QA 出现越少权重越高)
                    if _have_snapshot_meta and _r[0] in _qa_matched_terms_by_id:
                        # Fast path: re-use the snapshot's per-row term index list.
                        # Filter to _qa_terms (len>2) so rare/min-frequency/boost
                        # semantics stay identical to the substring check.
                        _match_terms = [
                            _terms[i] for i in _qa_matched_terms_by_id[_r[0]]
                            if i < len(_terms) and is_salient_keyword_token(_terms[i])
                        ]
                    else:
                        _qa_lower = (_q + ' ' + _a).lower()
                        _match_terms = [t for t in _qa_terms if t.lower() in _qa_lower]
                    _qa_score = 0.6 + 0.2 * len(_match_terms)
                    # 稀有词加成: charity(1 条) > melanie(100 条) — 用词频倒数加权
                    # 2026-08-09 修正: 分级加权 — 全库仅 1 条命中 = 用户精确指认, 必须第一
                    # (museum 案例: 全库 1 条含 museum, 但只 +0.3 排第 29 — 精确命中没赢)
                    # 2026-08-09 v2: rrf_score 直接设超高值 (2.0) — 精确命中=用户指认, 不跟 RRF 排名缠斗
                    # (RRF 各路径最高 ~0.05, 2.0 保证精确命中排第一)
                    try:
                        # 2026-08-12 A-1 修正: 稀有度取匹配词中【最低词频】(最稀有的词), 不是 _match_terms[0]
                        # — 泛词在前 (the/when 匹配 museum 证据的 the+museum) 时原逻辑加成被泛词词频吞掉,
                        # 真稀有词 (museum) 拿不到分 → 精确证据不保送
                        if _term_freq_ok and _match_terms:
                            _freqs = [_term_freq.get(t.lower(), 99) for t in _match_terms]
                            _freq = min(_freqs)
                        else:
                            _freq = 10
                        if _freq <= 1:
                            _qa_score += 2.0  # 全库唯一命中 = 超强信号, 直接第一
                        elif _freq <= 3:
                            _qa_score += 0.8  # 极稀有
                        elif _freq <= 10:
                            _qa_score += 0.4  # 稀有
                    except PrefetchDeadlineExceeded:
                        raise
                    except Exception:
                        pass
                    # 2026-08-12 A-1: 记录保送信号 (min_freq, 低频词数) — 条件见保送块。
                    # 泛词共现 (when+melanie+the) 无低频词 → 不保送; children 单词(freq25) 1低频 → 不保送;
                    # charity(16)+race(14) 2低频共现 / museum(≤3) 极稀有 → 保送
                    if _term_freq_ok and _match_terms:
                        _freqs_l = [_term_freq.get(t.lower(), 99) for t in _match_terms]
                        _qa_boost_sig[_sid] = (min(_freqs_l), sum(1 for f in _freqs_l if f <= max(3, int(_total_qa * 0.01))))
                    else:
                        _qa_boost_sig[_sid] = (99, 0)
                    hits[_sid] = RecallHit(
                        source_id=_sid,
                        title=_q[:50] or '',
                        content_preview=_full[:500],
                        content=_full,  # 全文 (含时间戳)
                        category='qa',
                        tags=[],
                        rrf_score=min(_qa_score, 2.0),  # 2026-08-09: 上限 1.0→2.0 — 精确稀有命中允许超高 (museum 唯一命中必须第一)
                        kind='qa',
                        created_at=_ts,
                    )
                # Deliveries are real assistant output, not QA.  They share
                # the existing lexical QA lane/fusion path while retaining a
                # distinct kind and source_id for provenance.
                for _delivery_row in _delivery_hits_raw:
                    _delivery_sid = str(_delivery_row.get("source_id") or "")
                    _delivery_content = str(_delivery_row.get("content") or "")
                    _matched_count = int(_delivery_row.get("matched_terms") or 0)
                    if not _delivery_sid or not _delivery_content or _matched_count <= 0:
                        continue
                    _delivery_kind = str(_delivery_row.get("trigger_kind") or "")
                    _delivery_ts = _delivery_row.get("created_at")
                    if hasattr(_delivery_ts, "isoformat"):
                        _delivery_ts = _delivery_ts.isoformat()
                    kw_ids.add(_delivery_sid)
                    hits[_delivery_sid] = RecallHit(
                        source_id=_delivery_sid,
                        title=(f"assistant delivery ({_delivery_kind})"
                               if _delivery_kind else "assistant delivery"),
                        content_preview=_delivery_content[:500],
                        content=_delivery_content,
                        category="assistant_delivery",
                        tags=[],
                        rrf_score=min(0.6 + 0.2 * _matched_count, 2.0),
                        kind="assistant_delivery",
                        created_at=str(_delivery_ts or ""),
                    )
                    # B6 (2026-10-17): a delivery is real assistant content matched
                    # lexically, so an exact-content hit earns the same admission
                    # signal the QA path already computes — rare term (min_freq<=3)
                    # or >=2 low-frequency terms co-occurring.  Deliveries enter
                    # fusion through ONE lexical path at the generic keyword weight
                    # (0.5), so their ceiling (0.5/(K+1)) sits below any candidate
                    # holding a full-weight vote; this signal is what lets a
                    # distinctive match be admitted at all.  Computed only when the
                    # term-frequency probe succeeded — the same fail-closed rule the
                    # QA signal uses, so a failed probe can never fake rarity.
                    try:
                        _delivery_matched = [
                            str(_t) for _t in (_delivery_row.get("matched_term_list") or [])
                        ]
                        if _term_freq_ok and _delivery_matched:
                            _delivery_freqs = [
                                _term_freq.get(_t.lower(), 99) for _t in _delivery_matched
                            ]
                            _delivery_boost_sig[_delivery_sid] = (
                                min(_delivery_freqs),
                                sum(
                                    1 for _f in _delivery_freqs
                                    if _f <= max(3, int(_total_qa * 0.01))
                                ),
                            )
                    except Exception:
                        pass
            except PrefetchDeadlineExceeded:
                # A8 (G6B Slice B): record the lane timeout BEFORE the
                # raise.  Inside the QA scoring block.
                try:
                    _hooks._probe(trace, 'lane_finish', 'qa', timed_out=True, reason='deadline')
                except Exception:
                    pass
                raise
            except Exception:
                pass
        except PrefetchDeadlineExceeded:
            # A8 (G6B Slice B): record the lane timeout BEFORE the
            # raise.  Top-level keyword block handler.
            try:
                _hooks._probe(trace, 'lane_finish', 'keyword', timed_out=True, reason='deadline')
            except Exception:
                pass
            raise
        except Exception as e:
            # A7 (G6B Slice B): record the degradation in the trace
            # BEFORE the existing logger call.  This is the keyword
            # lane's top-level except — covers the PG / SQLite /
            # scoring seams of the entire keyword block.
            try:
                _hooks._probe(trace, 'error', 'lane=keyword: ' + str(e)[:200])
            except Exception:
                pass
            logger.debug("topic keyword search failed: %s", _hooks._safe_err(e)[:100])

    # ── Keyword / QA lane summary (split kw_ids by hit kind) ──
    # Yields the lists of ids that flowed through the keyword path.
    try:
        _kw_kw_ids: list[str] = []
        _qa_kw_ids: list[str] = []
        for _sid in kw_ids:
            try:
                _h = hits.get(_sid)
                if _h is None:
                    continue
                _k = str(getattr(_h, "kind", "") or "")
            except Exception:
                _k = ""
            if _k in ("qa", "assistant_delivery"):
                _qa_kw_ids.append(_sid)
            else:
                _kw_kw_ids.append(_sid)
    except Exception:
        _kw_kw_ids, _qa_kw_ids = [], []
    _hooks._probe(trace, 'lane_candidates', 'keyword', _kw_kw_ids)
    _hooks._probe(trace, 'lane_candidates', 'qa', _qa_kw_ids)
    if include_keyword:
        _hooks._probe(trace, 'lane_finish', 'keyword', candidate_count=len(_kw_kw_ids))
        _hooks._probe(trace, 'lane_finish', 'qa', candidate_count=len(_qa_kw_ids))
    else:
        _hooks._probe(trace, 'lane_finish', 'keyword', skipped=True, reason='include_keyword=False')
        _hooks._probe(trace, 'lane_finish', 'qa', skipped=True, reason='include_keyword=False')

    state.t_kw0 = _t_kw0
    state.total_qa = _total_qa
    state.rare_bonus = _rare_bonus
    state.qa_boost_sig = _qa_boost_sig
    state.delivery_boost_sig = _delivery_boost_sig
    state.am_kw_ids_for_probe = _am_kw_ids_for_probe
    state.am_vec_ids_for_probe = _am_vec_ids_for_probe
    state.qa_vec_ids_for_probe = _qa_vec_ids_for_probe
    state.am_kw_rank_for_trace = _am_kw_rank_for_trace
    state.am_vec_rank_for_trace = _am_vec_rank_for_trace
    state.am_vec_score_for_trace = _am_vec_score_for_trace
    state.am_kw_reader_seen = _am_kw_reader_seen
    state.am_kw_reader_present = _am_kw_reader_present
    state.am_vec_reader_seen = _am_vec_reader_seen
    state.am_vec_reader_present = _am_vec_reader_present
    state.qa_kw_ids = _qa_kw_ids
    state.top_explicit_passage_id = _top_explicit_passage_id


def _collect_vector_topic_yin_and_notes_lanes(state: RecallRunState, *, hooks: Any = None) -> None:
    """Phase 2: TopicRecall vector search, active-memory vector hits, message noise filter, topic/yin/notes lanes."""
    _hooks = _resolve_hooks(hooks)
    query = state.query
    original_query = state.original_query
    pg = state.pg
    _pg_pool = state.pg_pool
    q_emb = state.q_emb
    q_emb_future = state.q_emb_future
    config = state.config
    core = state.core
    read_context = state.read_context
    explicit_reader = state.explicit_reader
    scoped = state.scoped
    deadline = state.deadline
    include_card_vector = state.include_card_vector
    include_message_vector = state.include_message_vector
    include_effective = state.include_effective
    include_topic = state.include_topic
    include_yin = state.include_yin
    include_notes = state.include_notes
    rerank_top_n = state.rerank_top_n
    limit = state.limit
    pg_was_connected = state.pg_was_connected
    outer_admitted = state.outer_admitted
    trace = state.trace
    _timings = state.timings
    hits = state.hits
    vec_ids = state.vec_ids
    msg_ids = state.msg_ids
    eff_ids = state.eff_ids
    topic_ids = state.topic_ids
    yin_ids = state.yin_ids
    notes_ids = state.notes_ids
    _get_topic_suppression = state.get_topic_suppression
    _shared_topic_matches = state.shared_topic_matches
    _t_kw0 = state.t_kw0
    _am_kw_ids_for_probe = state.am_kw_ids_for_probe
    _am_vec_ids_for_probe = state.am_vec_ids_for_probe
    _qa_vec_ids_for_probe = state.qa_vec_ids_for_probe
    _am_kw_rank_for_trace = state.am_kw_rank_for_trace
    _am_vec_rank_for_trace = state.am_vec_rank_for_trace
    _am_vec_score_for_trace = state.am_vec_score_for_trace
    _am_kw_reader_seen = state.am_kw_reader_seen
    _am_kw_reader_present = state.am_kw_reader_present
    _am_vec_reader_seen = state.am_vec_reader_seen
    _am_vec_reader_present = state.am_vec_reader_present
    _qa_kw_ids = state.qa_kw_ids
    _top_explicit_passage_id = state.top_explicit_passage_id

    # Vector topic path — TopicRecall 向量搜索（替代旧 card_vector）
    if _timings is not None:
        _timings["keyword_ms"] = round((time.perf_counter() - _t_kw0) * 1000.0, 2)
    if q_emb is None and q_emb_future is not None:
        q_emb, _resolved_embed_ms = q_emb_future.resolve(deadline=deadline)
        if _timings is not None:
            _timings["embed_ms"] = round(float(_resolved_embed_ms), 2)
    _t_vec0 = time.perf_counter()
    _hooks._probe(trace, 'lane_start', 'vector')
    _bg_vec_executor = None
    _bg_vec_future = None
    _bg_vec_reservation = None
    _bg_vec_result = None
    _bg_vec_cancel = threading.Event()
    _bg_vec_release_cb = None
    _bg_vec_release_bound = False
    try:
        if (
            not scoped
            and q_emb
            and pg is not None
            and _pg_pool is not None
            and (include_message_vector or include_effective or include_yin or include_notes)
        ):
            _bg_owner = _pg_pool
            while isinstance(_bg_owner, DeadlinePoolView):
                _bg_owner = getattr(_bg_owner, "_pool", None)
            if _bg_owner is not None and hasattr(_bg_owner, "try_reserve_workers"):
                try:
                    _bg_sig = inspect.signature(_bg_owner.try_reserve_workers)
                    _bg_has_co = (
                        "current_outer" in _bg_sig.parameters
                        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in _bg_sig.parameters.values())
                    )
                except (TypeError, ValueError):
                    _bg_has_co = False
                _bg_vec_reservation = (
                    _bg_owner.try_reserve_workers(desired=2, minimum=2, current_outer=outer_admitted)
                    if _bg_has_co
                    else _bg_owner.try_reserve_workers(desired=2, minimum=2)
                )
                if _bg_vec_reservation.granted >= 2:
                    _bg_res_token = _bg_vec_reservation.token
                    _bg_release_lock = threading.Lock()
                    _bg_released = False

                    def _release_bg_vec_reservation(_fut: Any = None) -> None:
                        nonlocal _bg_released
                        with _bg_release_lock:
                            if _bg_released:
                                return
                            _bg_released = True
                        _bg_res_token.close()

                    _bg_vec_release_cb = _release_bg_vec_reservation

                    def _run_bg_vector_and_yin_notes(cancel_event: threading.Event) -> dict[str, Any]:
                        out: dict[str, Any] = {
                            "msg_hits": [],
                            "eff_hits": [],
                            "yin_hits": [],
                            "obs_hits": [],
                            "obs_drops": [],
                            "obs_sup_degraded": False,
                            "yin_notes_ms": 0.0,
                            "errors": [],
                            "msg_warn": "",
                        }
                        _vec_lim = max(rerank_top_n or 0, limit * 3)
                        if include_message_vector:
                            if cancel_event.is_set():
                                return out
                            if deadline is not None:
                                deadline.check(context="message vector path")
                            try:
                                out["msg_hits"] = list(pg.search(q_emb, kind="message", limit=_vec_lim) or [])
                            except PrefetchDeadlineExceeded:
                                raise
                            except Exception as _me:
                                out["errors"].append(("vector", _me))
                                out["msg_warn"] = _hooks._safe_err(_me)[:200]
                        if include_effective:
                            if cancel_event.is_set():
                                return out
                            if deadline is not None:
                                deadline.check(context="effective path")
                            try:
                                out["eff_hits"] = list(pg.search_effective(q_emb, limit=_vec_lim) or [])
                            except (ValueError, PrefetchDeadlineExceeded):
                                raise
                            except Exception as _ee:
                                out["errors"].append(("vector", _ee))
                        if include_yin or include_notes:
                            if cancel_event.is_set():
                                return out
                            _t_bg_yn0 = time.perf_counter()
                            try:
                                if deadline is not None:
                                    deadline.check(context="yin and notes path")
                                with _hooks._lease_pg_connection(pg) as _yn_conn:
                                    if _yn_conn:
                                        if include_yin:
                                            if cancel_event.is_set():
                                                return out
                                            if deadline is not None:
                                                deadline.check(context="yin path")
                                            try:
                                                from .yin_pool import search_yin
                                                out["yin_hits"] = list(
                                                    search_yin(q_emb, keyword=query[:60], pg=_yn_conn, limit=max(limit, 3)) or []
                                                )
                                            except (ValueError, PrefetchDeadlineExceeded):
                                                raise
                                            except Exception as _ye:
                                                try:
                                                    _yn_conn.rollback()
                                                except Exception:
                                                    pass
                                                out["errors"].append(("vector", _ye))
                                        if include_notes:
                                            if cancel_event.is_set():
                                                return out
                                            if deadline is not None:
                                                deadline.check(context="observation notes path")
                                            try:
                                                _emb_s = "[" + ",".join(str(x) for x in q_emb) + "]"
                                                _obs_lim = max(limit, 3)
                                                with _yn_conn.cursor() as _ncur:
                                                    from .derived_suppression import (
                                                        DERIVED_KIND_OBSERVER_NOTE as _M03_KIND_OBS_NOTE,
                                                        read_suppression_cursor as _m03_read_sup_cur,
                                                        table_installed as _m03_inv_table_installed,
                                                    )
                                                    _obs_sup_ids = frozenset()
                                                    if _m03_inv_table_installed(_ncur):
                                                        _obs_sup = _m03_read_sup_cur(_ncur, _M03_KIND_OBS_NOTE)
                                                        if _hooks._m03_log_degraded(_obs_sup, "recall_pool observation_notes lane", logger):
                                                            out["obs_sup_degraded"] = True
                                                        _obs_sup_ids = _obs_sup.ids
                                                    if _obs_sup_ids:
                                                        _obs_parent_rows = _hooks._execute_observation_notes_query(
                                                            _ncur, _emb_s, _obs_lim,
                                                            suppressed_ids=_obs_sup_ids,
                                                        )
                                                        _obs_child_rows = _hooks._fetch_observation_child_candidates(
                                                            _ncur, _emb_s, limit,
                                                            suppressed_ids=_obs_sup_ids,
                                                        )
                                                    else:
                                                        _obs_parent_rows = _hooks._execute_observation_notes_query(
                                                            _ncur, _emb_s, _obs_lim
                                                        )
                                                        _obs_child_rows = _hooks._fetch_observation_child_candidates(
                                                            _ncur, _emb_s, limit
                                                        )
                                                    if _obs_sup_ids:
                                                        _kept_p = []
                                                        for _pr in _obs_parent_rows:
                                                            if _pr and _pr[0] is not None and str(_pr[0]) in _obs_sup_ids:
                                                                out["obs_drops"].append(f"note:{_pr[1]}")
                                                                continue
                                                            _kept_p.append(_pr)
                                                        _obs_parent_rows = _kept_p
                                                        _kept_c = []
                                                        for _cr in _obs_child_rows:
                                                            if _cr and _cr[0] is not None and str(_cr[0]) in _obs_sup_ids:
                                                                out["obs_drops"].append(f"note:{_cr[1]}")
                                                                continue
                                                            _kept_c.append(_cr)
                                                        _obs_child_rows = _kept_c
                                                out["obs_hits"] = _hooks._merge_observation_note_hits(
                                                    _obs_parent_rows, _obs_child_rows, limit=limit
                                                )
                                            except PrefetchDeadlineExceeded:
                                                raise
                                            except Exception as _ne:
                                                out["errors"].append(("vector", _ne))
                            finally:
                                out["yin_notes_ms"] = round((time.perf_counter() - _t_bg_yn0) * 1000.0, 2)
                        return out

                    _bg_vec_executor = _hooks.ThreadPoolExecutor(max_workers=1, thread_name_prefix="v3-vec")
                    _bg_vec_future = _bg_vec_executor.submit(
                        contextvars.copy_context().run, _run_bg_vector_and_yin_notes, _bg_vec_cancel
                    )
                    if hasattr(_bg_vec_future, "add_done_callback"):
                        _bg_vec_future.add_done_callback(_release_bg_vec_reservation)
                        _bg_vec_release_bound = True
                else:
                    _bg_vec_reservation.token.close()
                    _bg_vec_reservation = None

        if include_card_vector:
            if deadline is not None:
                deadline.check(context="topic vector path")
            try:
                # 2026-09-09 P2a: active-memory vector retrieval at the candidate-
                # collection seam. Reuses the same `pg` + bound deadline + the
                # caller's already-computed q_emb (no embedding provider call).
                # Adds hits to the existing vec_ids set so the existing
                # VEC_RRF_WEIGHT=1.0 path picks them up unchanged.
                try:
                    if deadline is not None:
                        deadline.check(context="active memory vector path")
                    _am_vec_reader_seen = True
                    _am_vec_reader_present = bool(q_emb)
                    if q_emb:
                        _am_reader_v = _hooks._active_memory_reader_for(pg, deadline)
                        if _am_reader_v is not None:
                            _am_vec_reader_present = True
                            try:
                                _am_vec_rows = _am_reader_v.search_vector(
                                    q_emb, limit=max(rerank_top_n or 0, limit * 3),
                                    read_context=explicit_reader, query_text=original_query,
                                )
                            except PrefetchDeadlineExceeded:
                                # A8 (G6B Slice B): record the lane timeout
                                # BEFORE the raise.
                                try:
                                    _hooks._probe(trace, 'lane_finish', 'explicit', timed_out=True, reason='deadline')
                                except Exception:
                                    pass
                                raise
                            except Exception as _am_vec_exc:
                                # A7 (G6B Slice B): record the degradation
                                # in the trace BEFORE the existing logger.
                                try:
                                    _hooks._probe(trace, 'error', 'lane=explicit: ' + str(_am_vec_exc)[:200])
                                except Exception:
                                    pass
                                logger.debug(
                                    "active-memory vector search failed: %s",
                                    _hooks._safe_err(_am_vec_exc)[:200],
                                )
                                _am_vec_rows = []
                            for _row_rank, _row in enumerate((_am_vec_rows or []), start=1):
                                try:
                                    _mid = _row.get("memory_id") or _row.get("source_id")
                                except Exception:
                                    _mid = None
                                if isinstance(_mid, str) and _mid:
                                    _am_vec_ids_for_probe.append(_mid)
                                    if _row_rank == 1 and _row.get("matched_content"):
                                        _top_explicit_passage_id = _mid
                                    if _am_vec_rank_for_trace is not None:
                                        _am_vec_rank_for_trace.setdefault(_mid, _row_rank)
                                        try:
                                            _raw_score = float(_row.get("cosine"))
                                            if math.isfinite(_raw_score):
                                                _am_vec_score_for_trace.setdefault(_mid, _raw_score)
                                        except (AttributeError, TypeError, ValueError):
                                            pass
                            _hooks._add_active_memory_to_hits(
                                _am_vec_rows,
                                hits=hits,
                                target_ids=vec_ids,
                                with_cosine=True,
                            )
                except PrefetchDeadlineExceeded:
                    # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
                    try:
                        _hooks._probe(trace, 'lane_finish', 'explicit', timed_out=True, reason='deadline')
                    except Exception:
                        pass
                    raise
                except Exception as _am_vec_outer:
                    # A7 (G6B Slice B): record the degradation in the trace
                    # BEFORE the existing logger call.
                    try:
                        _hooks._probe(trace, 'error', 'lane=explicit: ' + str(_am_vec_outer)[:200])
                    except Exception:
                        pass
                    logger.debug(
                        "active-memory vector seam failed: %s",
                        _hooks._safe_err(_am_vec_outer)[:200],
                    )
                    _am_vec_ids_for_probe = []
                    _top_explicit_passage_id = None
                # G6B Slice D (D2): the explicit lane now always finishes below,
                # outside the ``if include_card_vector:`` branch.
                _vec_mult = int((config.get("recall") or {}).get("vector_top_mult", 4)) if isinstance(config, dict) else 4
                if include_topic:
                    from .topic_recall import MATCH_THRESHOLD as _TOPIC_MATCH_THRESHOLD

                    _emb_cfg = _hooks._extract_embed(config) if config is not None else None
                    # Runtime cache when a real runtime-backed Core is passed; legacy
                    # core._topic_recall and core=None temporary fallback unchanged.
                    if deadline is None:
                        _tr = _hooks._resolve_topic_recall(core, _emb_cfg, pg)
                    else:
                        _tr = _hooks._resolve_topic_recall(core, _emb_cfg, pg, deadline=deadline)
                    _card_top_k = max(rerank_top_n or 0, limit * _vec_mult)
                    _topic_top_k = max(rerank_top_n or 0, limit * 2)
                    _topic_sup = _get_topic_suppression()
                    # 2026-08-17: 把上游已算好的 q_emb 透传给 TopicRecall.match,
                    # 避免长 query (>1000 字符) 因 cache key 与上游 call_embedding 不同
                    # 而再次调 provider embedding (实测多耗 0.5-1.9s). q_emb 缺失时
                    # match 仍走旧路径 (内部 call_embedding(query[:1000], ...)).
                    _shared_topic_matches = _hooks._call_topic_match(
                        _tr,
                        query,
                        threshold=min(0.4, _TOPIC_MATCH_THRESHOLD),
                        top_k=max(_card_top_k, _topic_top_k),
                        query_embedding=q_emb,
                        deadline=deadline,
                        suppress_invalidated=False,
                        exclude_ids=_topic_sup.ids if _topic_sup is not None else (),
                    )
                    _tm = [
                        (_s, _t) for _s, _t in _shared_topic_matches if float(_s) >= 0.4
                    ][:_card_top_k]
                    for _sim, _t in _tm:
                        _tid = _t.get('id')
                        if _tid is None:
                            continue
                        _sid = f"topic_{_tid}"
                        vec_ids.add(_sid)
                        if _sid in hits:
                            if _sim > hits[_sid].cosine:
                                hits[_sid].cosine = float(_sim)
                        else:
                            _full = (_t.get('body', '') or _t.get('summary', ''))  # 2026-08-09: body 优先 — summary 丢细节 (Sweden 案例)
                            hits[_sid] = RecallHit(
                                source_id=_sid,
                                title=_t.get('title', ''),
                                content_preview=_full[:500],
                                content=_full,  # 2026-08-08: 全文通道
                                category='topic',
                                tags=[],
                                cosine=float(_sim),
                                rrf_score=0.0,
                                kind='topic',
                                created_at='',
                            )

                # 2026-08-09: QA 原文向量检索 (措辞不同时兜底: speech vs event)
                # 关键词匹配对措辞敏感 (school event ≠ speech), 向量语义匹配兜住
                # qa_pairs 有 embedding 时, 用 query 向量查 hnsw
                if scoped and _hooks.resolve_scoped_qa_recall(config) and q_emb and pg is not None and _hooks._pg_is_connected(pg, deadline):
                    try:
                        for _hit in _hooks._search_scoped_qa_vector(
                            pg, q_emb, explicit_reader, max(rerank_top_n or 0, limit * _vec_mult)
                        ):
                            vec_ids.add(_hit.source_id)
                            _qa_vec_ids_for_probe.append(_hit.source_id)
                            if _hit.source_id in hits:
                                if _hit.cosine > hits[_hit.source_id].cosine:
                                    hits[_hit.source_id].cosine = _hit.cosine
                            else:
                                hits[_hit.source_id] = _hit
                    except PrefetchDeadlineExceeded:
                        raise
                    except Exception as _sq_vec_err:
                        logger.debug("scoped QA vector search failed: %s", _hooks._safe_err(_sq_vec_err)[:160])

                if not scoped and q_emb and pg is not None and _hooks._pg_is_connected(pg, deadline):
                    try:
                        with _hooks._lease_pg_connection(pg) as _qa_conn:
                            if _qa_conn:
                                try:
                                    _emb_str = "[" + ",".join(str(x) for x in q_emb) + "]"
                                    with _qa_conn.cursor() as _qa_cur:
                                        _has_qa_chunks = _hooks._has_qa_embedding_chunks_table(_qa_cur)
                                        _qa_limit = max(rerank_top_n or 0, limit * _vec_mult)
                                        _per_leg_limit = max(_qa_limit * 3, 90)
                                        _qa_scope_sql = ""
                                        _qa_scope_params: tuple[Any, ...] = ()
                                        if _hooks.has_table_scope_columns(_qa_cur, "qa_pairs"):
                                            _qa_scope_sql, _qa_scope_params = qa_scope_sql_filter(None)
                                        _qa_scope_and = f" AND {_qa_scope_sql}" if _qa_scope_sql else ""
                                        _qa_scope_q_sql, _ = (
                                            qa_scope_sql_filter(None, alias="q") if _qa_scope_sql else ("", ())
                                        )
                                        _qa_scope_q_and = f" AND {_qa_scope_q_sql}" if _qa_scope_q_sql else ""
                                        if _has_qa_chunks:
                                            _qa_sql = (
                                                "WITH qa_base AS ("
                                                " SELECT id, timestamp, question, answer, "
                                                " 1 - (embedding <=> %s::vector) AS cosine "
                                                " FROM qa_pairs WHERE embedding IS NOT NULL "
                                                " AND NULLIF(BTRIM(answer), '') IS NOT NULL "
                                                " AND session_id NOT LIKE '%%.trajectory%%'"
                                                f"{_qa_scope_and}"
                                                " ORDER BY embedding <=> %s::vector LIMIT %s"
                                                "), chunk_top AS ("
                                                " SELECT qa_id, 1 - (embedding <=> %s::vector) AS cosine "
                                                " FROM qa_embedding_chunks WHERE embedding IS NOT NULL "
                                                " ORDER BY embedding <=> %s::vector LIMIT %s"
                                                "), qa_chunk AS ("
                                                " SELECT q.id, q.timestamp, q.question, q.answer, c.cosine "
                                                " FROM chunk_top c "
                                                " JOIN qa_pairs q ON q.id = c.qa_id "
                                                " WHERE NULLIF(BTRIM(q.answer), '') IS NOT NULL "
                                                " AND q.session_id NOT LIKE '%%.trajectory%%'"
                                                f"{_qa_scope_q_and}"
                                                "), qa_hits AS ("
                                                " SELECT id, timestamp, question, answer, cosine FROM qa_base "
                                                " UNION ALL "
                                                " SELECT id, timestamp, question, answer, cosine FROM qa_chunk"
                                                ") SELECT id, timestamp, question, answer, MAX(cosine) AS cosine "
                                                "FROM qa_hits GROUP BY id, timestamp, question, answer "
                                                "ORDER BY MAX(cosine) DESC LIMIT %s"
                                            )
                                            _qa_params = (
                                                _emb_str, *_qa_scope_params, _emb_str, _per_leg_limit,
                                                _emb_str, _emb_str, _per_leg_limit,
                                                *_qa_scope_params,
                                                _qa_limit,
                                            )
                                        else:
                                            _qa_sql = (
                                                "SELECT id, timestamp, question, answer, "
                                                " 1 - (embedding <=> %s::vector) AS cosine "
                                                "FROM qa_pairs WHERE embedding IS NOT NULL "
                                                "AND NULLIF(BTRIM(answer), '') IS NOT NULL "
                                                "AND session_id NOT LIKE '%%.trajectory%%'"
                                                f"{_qa_scope_and}"
                                                " ORDER BY embedding <=> %s::vector LIMIT %s"
                                            )
                                            _qa_params = (_emb_str, *_qa_scope_params, _emb_str, _qa_limit)
                                        _qa_cur.execute(_qa_sql, _qa_params)
                                        for _qid, _qts, _qq, _qa, _cos in _qa_cur.fetchall():
                                            _sim = float(_cos or 0)
                                            if _sim < 0.35:  # 低阈值 — 语义兜底, 宁可多召回
                                                continue
                                            if not str(_qa or "").strip():
                                                continue
                                            _qsid = f"qa_{_qid}"
                                            vec_ids.add(_qsid)
                                            # G6B Slice H: also record this id in
                                            # the qa-lane probe list so the trace
                                            # captures QA-vector-only hits.  The
                                            # existing vec_ids.add(...) call above
                                            # is unchanged - this id still flows
                                            # through qa_vec_rank as before.
                                            _qa_vec_ids_for_probe.append(_qsid)
                                            _qfull = f"[{str(_qts or '')}] Q: {_qq}\nA: {_qa}"
                                            if _qsid in hits:
                                                if _sim > hits[_qsid].cosine:
                                                    hits[_qsid].cosine = _sim
                                            else:
                                                hits[_qsid] = RecallHit(
                                                    source_id=_qsid,
                                                    title=(_qq or '')[:50],
                                                    content_preview=_qfull[:500],
                                                    content=_qfull,
                                                    category='qa',
                                                    tags=[],
                                                    cosine=_sim,
                                                    rrf_score=0.0,
                                                    kind='qa',
                                                    created_at=str(_qts or ''),
                                                )
                                        try:
                                            from .assistant_delivery import vector_delivery_candidates

                                            _dvec_rows = vector_delivery_candidates(
                                                _qa_cur, _emb_str,
                                                limit=min(_qa_limit, 20),
                                                min_cosine=0.35,
                                            )
                                            for _drow in _dvec_rows:
                                                _dsid = str(_drow.get("source_id") or "")
                                                _dcontent = str(_drow.get("content") or "")
                                                _dsim = float(_drow.get("cosine") or 0.0)
                                                if not _dsid or not _dcontent or _dsim < 0.35:
                                                    continue
                                                _dkind = str(_drow.get("trigger_kind") or "")
                                                _dts = _drow.get("created_at")
                                                if hasattr(_dts, "isoformat"):
                                                    _dts = _dts.isoformat()
                                                vec_ids.add(_dsid)
                                                if _dsid in hits:
                                                    if _dsim > hits[_dsid].cosine:
                                                        hits[_dsid].cosine = _dsim
                                                else:
                                                    hits[_dsid] = RecallHit(
                                                        source_id=_dsid,
                                                        title=(f"assistant delivery ({_dkind})"
                                                               if _dkind else "assistant delivery"),
                                                        content_preview=_dcontent[:500],
                                                        content=_dcontent,
                                                        category="assistant_delivery",
                                                        tags=[],
                                                        cosine=_dsim,
                                                        rrf_score=0.0,
                                                        kind="assistant_delivery",
                                                        created_at=str(_dts or ""),
                                                    )
                                        except PrefetchDeadlineExceeded:
                                            raise
                                        except Exception as _dvec_err:
                                            try:
                                                _qa_conn.rollback()
                                            except Exception:
                                                pass
                                            logger.debug(
                                                "assistant-delivery vector lookup failed: %s",
                                                _hooks._safe_err(_dvec_err)[:100],
                                            )
                                except PrefetchDeadlineExceeded:
                                    # A8 (G6B Slice B): record the lane
                                    # timeout BEFORE the raise.  Inside the
                                    # QA vector cursor block.
                                    try:
                                        _hooks._probe(trace, 'lane_finish', 'qa', timed_out=True, reason='deadline')
                                    except Exception:
                                        pass
                                    raise
                                except Exception:
                                    pass
                    except PrefetchDeadlineExceeded:
                        # A8 (G6B Slice B): record the lane timeout BEFORE
                        # the raise.  QA collection outer handler.
                        try:
                            _hooks._probe(trace, 'lane_finish', 'qa', timed_out=True, reason='deadline')
                        except Exception:
                            pass
                        raise
                    except Exception as _qe:
                        # A7 (G6B Slice B): record the degradation in the
                        # trace BEFORE the existing logger call.  This is
                        # the QA-collection block embedded in the vector
                        # topic path.
                        try:
                            _hooks._probe(trace, 'error', 'lane=qa: ' + str(_qe)[:200])
                        except Exception:
                            pass
                        logger.debug("QA vector recall failed: %s", str(_qe)[:100])
            except ValueError:
                raise
            except PrefetchDeadlineExceeded:
                # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
                # Vector topic path top-level handler.
                try:
                    _hooks._probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
                except Exception:
                    pass
                raise
            except Exception as e:
                # A7 (G6B Slice B): record the degradation in the trace
                # BEFORE the existing logger call.  This is the vector
                # topic path's top-level except.
                try:
                    _hooks._probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
                except Exception:
                    pass
                logger.debug("vector topic recall failed: %s", _hooks._safe_err(e)[:200])

        # G6B Slice D (D2): always finish the explicit lane, regardless of
        # ``include_card_vector``.  The lane_finish ALWAYS lands: with the real
        # active-memory candidate count when at least one seam ran, or with
        # skipped=True + a precise reason otherwise.
        try:
            _explicit_ids = list(
                dict.fromkeys(_am_kw_ids_for_probe + _am_vec_ids_for_probe)
            )
        except Exception:
            _explicit_ids = []
        _hooks._probe(trace, 'lane_candidates', 'explicit', _explicit_ids)
        if trace is not None:
            for _sid in _explicit_ids:
                _kw_rank = (_am_kw_rank_for_trace or {}).get(_sid)
                _vec_rank = (_am_vec_rank_for_trace or {}).get(_sid)
                if _kw_rank is not None:
                    _hooks._probe(
                        trace,
                        'lane_evidence',
                        _sid,
                        'explicit',
                        present=True,
                        raw_rank=_kw_rank,
                        raw_score=None,
                        rrf_contribution=0.0,
                        path='explicit_keyword',
                    )
                if _vec_rank is not None:
                    _hooks._probe(
                        trace,
                        'lane_evidence',
                        _sid,
                        'explicit',
                        present=True,
                        raw_rank=_vec_rank,
                        raw_score=(_am_vec_score_for_trace or {}).get(_sid),
                        rrf_contribution=0.0,
                        path='explicit_vector',
                    )
                if _kw_rank is None and _vec_rank is None:
                    _hooks._probe(
                        trace,
                        'lane_evidence',
                        _sid,
                        'explicit',
                        present=True,
                        rrf_contribution=0.0,
                        path='explicit_untyped',
                    )
        if not (_am_kw_reader_seen or _am_vec_reader_seen):
            # Neither kw nor vec seam ran at all (e.g. include_keyword=False AND
            # include_card_vector=False).
            _hooks._probe(trace, 'lane_finish', 'explicit',
                   skipped=True, reason='active_memory_paths_disabled')
        elif (not _am_kw_reader_present) and (not _am_vec_reader_present):
            # At least one seam's reader resolver ran but resolved to None.
            _hooks._probe(trace, 'lane_finish', 'explicit',
                   skipped=True, reason='no_active_memory_reader')
        else:
            _hooks._probe(trace, 'lane_finish', 'explicit',
                   candidate_count=len(_explicit_ids))

        # Vector message path (j/) + noise filter
        if _bg_vec_future is not None:
            try:
                if deadline is not None:
                    _bg_vec_result = _bg_vec_future.result(timeout=max(0.0, deadline.remaining()))
                else:
                    _bg_vec_result = _bg_vec_future.result()
            except FuturesTimeoutError:
                _bg_vec_cancel.set()
                try:
                    _hooks._probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
                except Exception:
                    pass
                _bg_rem = deadline.remaining() if deadline is not None else 0.0
                raise PrefetchDeadlineExceeded(
                    f"prefetch internal deadline exceeded "
                    f"(remaining={_bg_rem:.3f}s, budget={getattr(deadline, 'budget_s', None)!r}, "
                    f"context=background vector path)",
                    deadline=deadline,
                    context="background vector path",
                ) from None
            except PrefetchDeadlineExceeded:
                _bg_vec_cancel.set()
                try:
                    _hooks._probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
                except Exception:
                    pass
                raise
            if _bg_vec_result is not None:
                for _err_lane, _err_exc in _bg_vec_result.get("errors") or ():
                    try:
                        _hooks._probe(trace, 'error', f'lane={_err_lane}: ' + str(_err_exc)[:200])
                    except Exception:
                        pass
                if _bg_vec_result.get("msg_warn"):
                    logger.warning("message vector recall failed: %s", _bg_vec_result["msg_warn"])
                if include_message_vector:
                    for vh in _bg_vec_result.get("msg_hits") or ():
                        sid = vh.get("source_id", "")
                        cos = vh.get("cosine", 0)
                        if cos < 0.3:
                            continue
                        preview = vh.get("content_preview", "") or vh.get("title", "")
                        msg_ids.add(sid)
                        if sid in hits:
                            hits[sid].cosine = cos
                        else:
                            hits[sid] = RecallHit(
                                source_id=sid,
                                title=vh.get("title", ""),
                                content_preview=preview,
                                content=vh.get("content", "") or preview,
                                cosine=cos,
                                rrf_score=0.0,
                                kind="message",
                                created_at=vh.get("created_at", ""),
                            )
                if include_effective:
                    for eh in _bg_vec_result.get("eff_hits") or ():
                        sid = eh.get("source_id", "")
                        cos = eh.get("cosine", 0)
                        if cos < 0.3:
                            continue
                        eff_ids.add(sid)
                        if sid in hits:
                            hits[sid].cosine = max(hits[sid].cosine, cos)
                        else:
                            _eff_full = eh.get("content", "") or ""
                            hits[sid] = RecallHit(
                                source_id=sid,
                                title=eh.get("title", ""),
                                content_preview=_eff_full[:500],
                                content=_eff_full,
                                cosine=cos,
                                rrf_score=0.0,
                                kind="effective",
                                created_at=eh.get("created_at", ""),
                            )
        else:
            if include_message_vector and pg and q_emb:
                if deadline is not None:
                    deadline.check(context="message vector path")
                try:
                    msg_hits = pg.search(q_emb, kind="message", limit=max(rerank_top_n or 0, limit * 3))
                    for vh in msg_hits:
                        sid = vh.get("source_id", "")
                        cos = vh.get("cosine", 0)
                        if cos < 0.3:  # P1: cosine 下限 — 同 card 路径, 低于 0.3 的 message 向量不进入 RRF
                            continue
                        preview = vh.get("content_preview", "") or vh.get("title", "")
                        msg_ids.add(sid)
                        if sid in hits:
                            hits[sid].cosine = cos
                        else:
                            hits[sid] = RecallHit(
                                source_id=sid,
                                title=vh.get("title", ""),
                                content_preview=preview,
                                content=vh.get("content", "") or preview,  # 2026-08-08: 全文通道
                                cosine=cos,
                                rrf_score=0.0,
                                kind="message",
                                created_at=vh.get("created_at", ""),
                            )
                except PrefetchDeadlineExceeded:
                    # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
                    # Vector message path handler.
                    try:
                        _hooks._probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
                    except Exception:
                        pass
                    raise
                except Exception as e:
                    # A7 (G6B Slice B): record the degradation in the trace
                    # BEFORE the existing logger call.  This is the vector
                    # message path's except — part of the vector lane family.
                    try:
                        _hooks._probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
                    except Exception:
                        pass
                    logger.warning("message vector recall failed: %s", _hooks._safe_err(e)[:200])

            # Effective pool path
            if include_effective and pg and q_emb:
                if deadline is not None:
                    deadline.check(context="effective path")
                try:
                    eff_hits = pg.search_effective(q_emb, limit=max(rerank_top_n or 0, limit * 3))
                    for eh in eff_hits:
                        sid = eh.get("source_id", "")
                        cos = eh.get("cosine", 0)
                        if cos < 0.3:  # P1: cosine 下限 — 有效池项目也需过 cosine 闸门
                            continue
                        eff_ids.add(sid)
                        if sid in hits:
                            hits[sid].cosine = max(hits[sid].cosine, cos)
                        else:
                            _eff_full = eh.get("content", "") or ""
                            hits[sid] = RecallHit(
                                source_id=sid,
                                title=eh.get("title", ""),
                                content_preview=_eff_full[:500],
                                content=_eff_full,  # 2026-08-08: 全文通道
                                cosine=cos,
                                rrf_score=0.0,
                                kind="effective",
                                created_at=eh.get("created_at", ""),
                            )
                except ValueError:
                    raise
                except PrefetchDeadlineExceeded:
                    # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
                    # Effective pool path handler.
                    try:
                        _hooks._probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
                    except Exception:
                        pass
                    raise
                except Exception as e:
                    # A7 (G6B Slice B): record the degradation in the trace
                    # BEFORE the existing logger call.  This is the effective
                    # pool path's except — part of the vector lane family.
                    try:
                        _hooks._probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
                    except Exception:
                        pass
                    logger.debug("effective recall failed: %s", _hooks._safe_err(e)[:100])
    finally:
        _bg_still_running = _bg_vec_future is not None and not _bg_vec_future.done()
        try:
            if _bg_vec_executor is not None:
                if _bg_still_running:
                    _bg_vec_cancel.set()
                    try:
                        _bg_vec_executor.shutdown(wait=False, cancel_futures=True)
                    except TypeError:
                        _bg_vec_executor.shutdown(wait=False)
                else:
                    _bg_vec_executor.shutdown(wait=True)
        finally:
            if _bg_vec_reservation is not None and (not _bg_vec_release_bound or not _bg_still_running):
                if _bg_vec_release_cb is not None:
                    _bg_vec_release_cb()
                else:
                    _bg_vec_reservation.token.close()

    # Topic recall path (5th RRF path) — 层次化主题召回, 权重最高
    if _timings is not None:
        _timings["vector_ms"] = round((time.perf_counter() - _t_vec0) * 1000.0, 2)
    _t_topic0 = time.perf_counter()
    _hooks._probe(trace, 'lane_start', 'topic')
    if include_topic:
        if deadline is not None:
            deadline.check(context="topic path")
        try:
            from .topic_recall import MATCH_THRESHOLD as _TOPIC_MATCH_THRESHOLD

            _topic_top_k = max(rerank_top_n or 0, limit * 2)
            if _shared_topic_matches is not None:
                topic_matches = [
                    (_s, _t)
                    for _s, _t in _shared_topic_matches
                    if float(_s) >= _TOPIC_MATCH_THRESHOLD
                ][:_topic_top_k]
            else:
                embed_cfg = _hooks._extract_embed(config) if config is not None else None
                # Runtime cache when a real runtime-backed Core is passed; legacy
                # core._topic_recall and core=None temporary fallback unchanged.
                if deadline is None:
                    topic_recaller = _hooks._resolve_topic_recall(core, embed_cfg, pg)
                else:
                    topic_recaller = _hooks._resolve_topic_recall(core, embed_cfg, pg, deadline=deadline)
                _topic_sup = _get_topic_suppression()
                # 2026-08-17: 把上游已算好的 q_emb 透传给 TopicRecall.match,
                # 避免长 query (>1000 字符) 因 cache key 与上游 call_embedding 不同
                # 而再次调 provider embedding (实测多耗 0.5-1.9s). q_emb 缺失时
                # match 仍走旧路径 (内部 call_embedding(query[:1000], ...)).
                topic_matches = _hooks._call_topic_match(
                    topic_recaller,
                    query,
                    threshold=_TOPIC_MATCH_THRESHOLD,
                    top_k=_topic_top_k,
                    query_embedding=q_emb,
                    deadline=deadline,
                    suppress_invalidated=False,
                    exclude_ids=_topic_sup.ids if _topic_sup is not None else (),
                )
            for sim, t in topic_matches:
                tid = t.get("id")
                if tid is None:
                    continue
                sid = f"topic_{tid}"
                topic_ids.add(sid)
                if sid in hits:
                    # higher cosine wins (topic cosine > existing cosine)
                    if sim > hits[sid].cosine:
                        hits[sid].cosine = float(sim)
                else:
                    _full = (t.get("body", "") or t.get("summary", ""))  # 2026-08-09: body 优先 — summary 丢细节 (Sweden 案例)
                    hits[sid] = RecallHit(
                        source_id=sid,
                        title=t.get("title", ""),
                        content_preview=_full[:500],
                        content=_full,  # 2026-08-08: 全文通道
                        category="topic",
                        tags=[],
                        cosine=float(sim),
                        rrf_score=0.0,
                        kind="topic",
                        created_at="",
                    )
        except ValueError:
            raise
        except PrefetchDeadlineExceeded:
            # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
            # Topic lane top-level handler.
            try:
                _hooks._probe(trace, 'lane_finish', 'topic', timed_out=True, reason='deadline')
            except Exception:
                pass
            raise
        except Exception as e:
            # A7 (G6B Slice B): record the degradation in the trace
            # BEFORE the existing logger call.  This is the topic
            # lane's top-level except.
            try:
                _hooks._probe(trace, 'error', 'lane=topic: ' + str(e)[:200])
            except Exception:
                pass
            logger.debug("topic recall failed: %s", _hooks._safe_err(e)[:200])

    # ── Topic lane summary (sorted, mirrors topic_ids set semantics) ──
    try:
        _topic_sorted = sorted(topic_ids)
    except Exception:
        _topic_sorted = list(topic_ids)
    _hooks._probe(trace, 'lane_candidates', 'topic', _topic_sorted)
    if include_topic:
        _hooks._probe(trace, 'lane_finish', 'topic', candidate_count=len(_topic_sorted))
    else:
        _hooks._probe(trace, 'lane_finish', 'topic', skipped=True, reason='include_topic=False')

    # ── 2026-08-06 Step 3c: 印段落召回 (yin_paragraphs — E1 印切段入库) ──
    if _timings is not None:
        _timings["topic_ms"] = round((time.perf_counter() - _t_topic0) * 1000.0, 2)
    _t_yn0 = time.perf_counter()
    if _bg_vec_result is not None:
        if include_yin:
            for yh in _bg_vec_result.get("yin_hits") or ():
                sid = f"yin:{yh['yin_version']}#{yh['section']}"
                yin_ids.add(sid)
                if sid not in hits:
                    hits[sid] = RecallHit(
                        source_id=sid,
                        title=f"印·{yh['section']}",
                        content_preview=(yh.get("content") or "")[:500],
                        content=yh.get("content") or "",
                        category="yin",
                        tags=[],
                        cosine=float(yh.get("score") or 0.0),
                        rrf_score=0.0,
                        kind="yin",
                        created_at=str(yh.get("created_at") or ""),
                    )
        if include_notes:
            if _bg_vec_result.get("obs_sup_degraded"):
                _hooks._probe(trace, 'warn', 'M03 suppression_degraded=True (recall_pool observation_notes lane)')
            for _drop_sid in _bg_vec_result.get("obs_drops") or ():
                _hooks._probe(trace, 'drop', _drop_sid, 'M03_INVALIDATED', stage='suppression')
            for _obs_hit in _bg_vec_result.get("obs_hits") or ():
                _sid = _obs_hit.source_id
                notes_ids.add(_sid)
                if _sid not in hits:
                    hits[_sid] = _obs_hit
    elif (include_yin or include_notes) and pg is not None and q_emb:
        if deadline is not None:
            deadline.check(context="yin and notes path")
        try:
            with _hooks._lease_pg_connection(pg) as _yn_conn:
                if _yn_conn:
                    if include_yin:
                        try:
                            from .yin_pool import search_yin
                            yin_hits = search_yin(q_emb, keyword=query[:60], pg=_yn_conn, limit=max(limit, 3))
                            for yh in yin_hits:
                                sid = f"yin:{yh['yin_version']}#{yh['section']}"
                                yin_ids.add(sid)
                                if sid not in hits:
                                    hits[sid] = RecallHit(
                                        source_id=sid,
                                        title=f"印·{yh['section']}",
                                        content_preview=(yh.get("content") or "")[:500],
                                        content=yh.get("content") or "",
                                        category="yin",
                                        tags=[],
                                        cosine=float(yh.get("score") or 0.0),
                                        rrf_score=0.0,
                                        kind="yin",
                                        created_at=str(yh.get("created_at") or ""),
                                    )
                        except (ValueError, PrefetchDeadlineExceeded):
                            raise
                        except Exception as e:
                            try:
                                _yn_conn.rollback()
                            except Exception:
                                pass
                            try:
                                _hooks._probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
                            except Exception:
                                pass
                            logger.debug("yin recall failed: %s", _hooks._safe_err(e)[:200])
                    if include_notes:
                        if deadline is not None:
                            deadline.check(context="observation notes path")
                        try:
                            emb_str = "[" + ",".join(str(x) for x in q_emb) + "]"
                            _obs_lim = max(limit, 3)
                            with _yn_conn.cursor() as cur:
                                from .derived_suppression import (
                                    DERIVED_KIND_OBSERVER_NOTE as _M03_KIND_OBS_NOTE,
                                    read_suppression_cursor as _m03_read_sup_cur,
                                    table_installed as _m03_inv_table_installed,
                                )
                                _obs_sup_ids = frozenset()
                                if _m03_inv_table_installed(cur):
                                    _obs_sup = _m03_read_sup_cur(cur, _M03_KIND_OBS_NOTE)
                                    if _hooks._m03_log_degraded(_obs_sup, "recall_pool observation_notes lane", logger):
                                        _hooks._probe(trace, 'warn', 'M03 suppression_degraded=True (recall_pool observation_notes lane)')
                                    _obs_sup_ids = _obs_sup.ids
                                if _obs_sup_ids:
                                    _obs_parent_rows = _hooks._execute_observation_notes_query(
                                        cur, emb_str, _obs_lim,
                                        suppressed_ids=_obs_sup_ids,
                                    )
                                    _obs_child_rows = _hooks._fetch_observation_child_candidates(
                                        cur, emb_str, limit,
                                        suppressed_ids=_obs_sup_ids,
                                    )
                                else:
                                    _obs_parent_rows = _hooks._execute_observation_notes_query(
                                        cur, emb_str, _obs_lim
                                    )
                                    _obs_child_rows = _hooks._fetch_observation_child_candidates(
                                        cur, emb_str, limit
                                    )
                                if _obs_sup_ids:
                                    _kept_parents = []
                                    for _pr in _obs_parent_rows:
                                        if _pr and _pr[0] is not None and str(_pr[0]) in _obs_sup_ids:
                                            _hooks._probe(trace, 'drop', f"note:{_pr[1]}", 'M03_INVALIDATED', stage='suppression')
                                            continue
                                        _kept_parents.append(_pr)
                                    _obs_parent_rows = _kept_parents
                                    _kept_children = []
                                    for _cr in _obs_child_rows:
                                        if _cr and _cr[0] is not None and str(_cr[0]) in _obs_sup_ids:
                                            _hooks._probe(trace, 'drop', f"note:{_cr[1]}", 'M03_INVALIDATED', stage='suppression')
                                            continue
                                        _kept_children.append(_cr)
                                    _obs_child_rows = _kept_children
                            for _obs_hit in _hooks._merge_observation_note_hits(
                                    _obs_parent_rows, _obs_child_rows, limit=limit):
                                _sid = _obs_hit.source_id
                                notes_ids.add(_sid)
                                if _sid not in hits:
                                    hits[_sid] = _obs_hit
                        except PrefetchDeadlineExceeded:
                            raise
                        except Exception as e:
                            try:
                                _hooks._probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
                            except Exception:
                                pass
                            logger.debug("observation_notes recall failed: %s", _hooks._safe_err(e)[:200])
        except PrefetchDeadlineExceeded:
            try:
                _hooks._probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
            except Exception:
                pass
            raise
    if _bg_vec_result is None and not q_emb and include_yin and pg is not None:
        if deadline is not None:
            deadline.check(context="yin path")
        try:
            from .yin_pool import search_yin
            embed_cfg = _hooks._extract_embed(config) if config is not None else None
            yin_qemb = None
            if q_emb:
                yin_qemb = q_emb
            elif embed_cfg is not None:
                from .embedding import call_embedding
                # 2026-09-04 P1.3.1 deadline-closure: the foreground
                # yin fallback was a known blocking call (fixed
                # timeout=2.5 + retries=0).  When a prefetch deadline is
                # set we honour it: check the budget *before* the call,
                # clamp the per-call timeout to the remaining budget
                # (capped at the legacy 2.5s ceiling, floored at 1ms),
                # force retries=0, and re-check after the call.  When no
                # deadline is supplied the legacy fixed-timeout contract
                # is preserved byte-for-byte.  PrefetchDeadlineExceeded is
                # propagated by the outer ``try/except`` block; we never
                # add a broad catch that could mask the signal.
                _yin_bound = coerce_deadline(deadline)
                if _yin_bound is not None:
                    _yin_bound.check(context="yin fallback embedding")
                if _yin_bound is None:
                    yin_qemb = call_embedding(query[:1000], embed_cfg, timeout=2.5, retries=0)
                else:
                    _yin_timeout = max(0.001, min(2.5, _yin_bound.remaining()))
                    yin_qemb = call_embedding(query[:1000], embed_cfg,
                                              timeout=_yin_timeout, retries=0)
                    _yin_bound.check(context="yin fallback embedding post-call")
            with _hooks._lease_pg_connection(pg) as conn:
                if conn:
                    yin_hits = search_yin(yin_qemb, keyword=query[:60], pg=conn, limit=max(limit, 3))
                    for yh in yin_hits:
                        sid = f"yin:{yh['yin_version']}#{yh['section']}"
                        yin_ids.add(sid)
                        if sid not in hits:
                            hits[sid] = RecallHit(
                                source_id=sid,
                                title=f"印·{yh['section']}",
                                content_preview=(yh.get("content") or "")[:500],
                                content=yh.get("content") or "",  # 2026-08-08: 全文通道
                                category="yin",
                                tags=[],
                                cosine=float(yh.get("score") or 0.0),
                                rrf_score=0.0,
                                kind="yin",
                                created_at=str(yh.get("created_at") or ""),
                            )
        except ValueError:
            raise
        except PrefetchDeadlineExceeded:
            # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
            # Yin recall handler — part of the vector lane family.
            try:
                _hooks._probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
            except Exception:
                pass
            raise
        except Exception as e:
            # A7 (G6B Slice B): record the degradation in the trace
            # BEFORE the existing logger call.  This is the yin
            # recall block's except — part of the vector lane family.
            try:
                _hooks._probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
            except Exception:
                pass
            logger.debug("yin recall failed: %s", _hooks._safe_err(e)[:200])

    # ── Vector lane summary (union of vec_ids + msg_ids + eff_ids + yin_ids + notes_ids) ──
    # Yin and notes are vector-family retrieval but land in the 'vector' lane
    # by documented mapping (recall_v2 has a fixed 5-lane API; we map real
    # retrieval onto those five lanes rather than fabricating new ones).
    try:
        _vec_union_ids: list[str] = []
        for _sid in (vec_ids | msg_ids | eff_ids | yin_ids | notes_ids):
            try:
                _h = hits.get(_sid)
                if _h is None:
                    continue
                _k = str(getattr(_h, "kind", "") or "")
            except Exception:
                _k = ""
                # G6B Slice H: deliberately skip qa-kind ids here - QA-vector
                # hits are ranked through qa_vec_rank (not vec_rank; see the
                # vec_rank / qa_vec_rank computation further below), so
                # attributing them to the vector lane would double-credit
                # the trace without changing the retrieval math.  The qa
                # lane captures these ids via the additional probe after
                # the vector lane summary (see _qa_ids_for_probe below).
            if _k == "qa":
                continue
            _vec_union_ids.append(_sid)
    except Exception:
        _vec_union_ids = []
    _hooks._probe(trace, 'lane_candidates', 'vector', _vec_union_ids)
    if (
        include_card_vector
        or include_message_vector
        or include_effective
        or include_yin
        or include_notes
    ):
        _hooks._probe(trace, 'lane_finish', 'vector', candidate_count=len(_vec_union_ids))
    else:
        _hooks._probe(
            trace,
            'lane_finish',
            'vector',
            skipped=True,
            reason='all_vector_paths_disabled',
        )

    # ── G6B Slice H: qa lane provenance for QA-vector retrieval ──
    # The earlier keyword/QA summary block emitted lane_candidates('qa', _qa_kw_ids)
    # and lane_finish('qa', candidate_count=len(_qa_kw_ids)).  Those reflect the
    # keyword-path QA hits only - QA-vector hits land in vec_ids (and are
    # ranked through qa_vec_rank, NOT vec_rank; see the qa_vec_rank block
    # further below), so the trace had no qa-lane attribution for them.
    #
    # We fix that here, after the vector-family region has run.  Combine
    # kw-found and vec-found QA ids into one de-duplicated collection,
    # use it for BOTH the new lane_candidates probe (source_type='qa'
    # so the sink records (qa, qa, id) provenance for vec-found ids) AND
    # the final lane_finish candidate_count (overriding the earlier
    # kw-only count so the lane summary reflects QA-vector hits too).
    #
    # The earlier kw-only lane_candidates probe is intentionally kept -
    # the sink de-duplicates per (lane, source_type, source_id), so an id
    # found by both paths keeps its (qa, '', id) from the kw probe AND
    # gains exactly one (qa, qa, id) from this new probe.  Keyword-found
    # QA ids do NOT gain a vector or keyword attribution from this change
    # - only an additional source_type='qa' tag within the qa lane.
    try:
        _qa_ids_for_probe: list[str] = list(
            dict.fromkeys(
                list(_qa_kw_ids or []) + list(_qa_vec_ids_for_probe or [])
            )
        )
    except Exception:
        # Defensive: never let a probe-prep failure escape into retrieval.
        _qa_ids_for_probe = []
    _hooks._probe(trace, 'lane_candidates', 'qa', _qa_ids_for_probe, source_type='qa')
    # Overwrite the earlier kw-only qa lane_finish candidate_count so the
    # lane summary's final value reflects QA-vector hits as well.  The
    # sink's finish_lane stores the last value seen per lane, so the
    # final qa-lane candidate_count = len(combined_dedup).
    _hooks._probe(
        trace,
        'lane_finish',
        'qa',
        candidate_count=len(_qa_ids_for_probe),
    )

    # PG fail detection
    if _timings is not None:
        if _bg_vec_result is not None:
            _timings["yin_notes_ms"] = float(_bg_vec_result.get("yin_notes_ms") or 0.0)
        else:
            _timings["yin_notes_ms"] = round((time.perf_counter() - _t_yn0) * 1000.0, 2)
    if deadline is not None:
        deadline.check(context="before RRF")
    _t_fus0 = time.perf_counter()
    pg_fail = False
    if pg_was_connected and not _hooks._pg_is_connected(pg, deadline):
        pg_fail = True
        _hooks._probe(trace, 'warn', 'pg_fail=True')

    state.q_emb = q_emb
    state.shared_topic_matches = _shared_topic_matches
    state.top_explicit_passage_id = _top_explicit_passage_id
    state.t_fus0 = _t_fus0
    state.pg_fail = pg_fail
