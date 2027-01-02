"""recall_pool v2 - keyword + vector RRF + rerank + noise filter + facts fetch"""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass, field
import contextlib
import contextvars
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import copy
import inspect
import json
import logging
import math
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any, Optional
from .types import RecallHit
from .memory_scope import (
    MemoryScope,
    ReadContext,
    has_table_scope_columns,
    limits_recall,
    normalize_rerank_scopes,
    qa_scope_sql_filter,
    read_context_cache_key,
    recall_read_context,
)
from .config_model import resolve_abstention_config, resolve_m2_option, resolve_scoped_qa_recall
from .evidence_selection import (
    EvidenceCandidate,
    PgBoundedComplementProvider,
    build_rerank_window,
    fetch_bounded_complements,
    hit_part_key,
    hit_provenance_tuple,
    run_shadow_comparison,
    select_effective_evidence,
)
from ._deadline import (
    PrefetchDeadline,
    PrefetchDeadlineExceeded,
    DeadlinePoolView,
    bind_store_deadline,
    coerce_deadline,
)
from ._expand_query import _maybe_expand_query
from .tokenizer import MAX_QUERY_TOKENS, build_query_tokens, is_salient_keyword_token
from . import config as _config
from .pg_pool import PgPool
from .derived_suppression import (
    DERIVED_KIND_TOPIC as _M03_KIND_TOPIC,
    log_degraded as _m03_log_degraded,
    read_suppression as _m03_read_suppression,
    suppress_topic_hits as _m03_suppress_topic_hits,
)


try:
    from . import _safe_err
except (ImportError, AttributeError):
    try:
        from .. import _safe_err
    except (ImportError, AttributeError):
        def _safe_err(e, max_len=80):
            try:
                from . import _safe_err as _impl
            except ImportError:
                from .. import _safe_err as _impl
            globals()["_safe_err"] = _impl
            return _impl(e, max_len)


# 2026-09-04 P1.3.1 deadline-closure: Aho-Corasick multi-pattern string
# scan for the QA snapshot path.  pyahocorasick is declared as a runtime
# dependency (pyproject.toml) so the C extension is always available in
# production.  For legacy/test environments that lack the extension, the
# snapshot lookup keeps the nested-substring scan as a fail-safe
# fallback — note the fallback does NOT meet the long-query SLO
# (6.5/8s); the snapshot is only entered for the long-query path that
# must complete inside the budget.
_AHOCORASICK_AUTOMATON = None
_AHOCORASICK_IMPORT_ERROR = None


def _import_ahocorasick():
    """Lazy import of the Aho-Corasick Automaton class.

    Returns the ``Automaton`` class on success, or ``None`` on
    ``ImportError`` (so the caller can switch to the nested-substring
    fallback).  Other exceptions propagate so we never silently mask a
    real bug behind a "fallback".
    """
    global _AHOCORASICK_AUTOMATON, _AHOCORASICK_IMPORT_ERROR
    if _AHOCORASICK_AUTOMATON is not None:
        return _AHOCORASICK_AUTOMATON
    if _AHOCORASICK_IMPORT_ERROR is not None:
        return None
    try:
        # The PyPI distribution is ``pyahocorasick`` but the import name
        # is ``ahocorasick`` (the C extension module).
        import ahocorasick as _mod  # type: ignore
    except ImportError as e:
        _AHOCORASICK_IMPORT_ERROR = e
        return None
    cls = getattr(_mod, "Automaton", None)
    if cls is None:
        _AHOCORASICK_IMPORT_ERROR = ImportError("ahocorasick.Automaton missing")
        return None
    _AHOCORASICK_AUTOMATON = cls
    return cls

logger = logging.getLogger("v3core.recall_pool")


def _probe(trace, method, *args, **kwargs):
    """Additive, guarded probe that emits one legacy ``getattr`` hook call.

    When ``trace`` is ``None`` (the default), this is a no-op and the
    recall function's behaviour is byte-identical to before.  When
    ``trace`` is supplied, ``trace`` is duck-typed — recall_v2 is never
    imported here, so the dependency direction stays one-way.  Any
    exception is swallowed so a faulty sink can never break retrieval.
    """
    if trace is None:
        return
    try:
        fn = getattr(trace, method, None)
        if fn is not None:
            fn(*args, **kwargs)
    except Exception:
        return


def _pg_is_connected(pg, deadline=None) -> bool:
    """Health check that does not hide an active prefetch deadline.

    ``PgEmbedStore.is_connected`` is intentionally best-effort and catches
    all exceptions.  In a deadline-bound call that would turn a deadline
    signal into ``False`` before the actual recall SQL gets a chance to
    propagate it.  The guarded lease is the authoritative check in that
    mode; the legacy probe remains unchanged when no deadline is supplied.
    """
    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="PG health gate")
        return pg is not None
    return bool(pg is not None and pg.is_connected())


def _is_real_pg_cursor(cursor: Any) -> bool:
    """Detect a DB-API PostgreSQL cursor without trusting a fake cursor."""
    return callable(getattr(cursor, "mogrify", None))

# RRF k 常数 (Reciprocal Rank Fusion, 行业标准 = 60)
K = 60
_EXPLICIT_PASSAGE_RERANK_MIN_COSINE = 0.50
_INJECTION_PASSAGE_LOOKAHEAD = 4
_INJECTION_PASSAGE_MIN_RERANK_SCORE = 0.50


@contextlib.contextmanager
def _lease_pg_connection(pg, timeout: float | None = 5, deadline: Optional[PrefetchDeadline] = None):
    """Borrow a PostgreSQL connection lease or legacy direct connection.

    - If pg is a pool-backed store-like object (pool is not None and lease() is callable),
      borrows via with pg.lease(timeout=timeout) as conn and releases on exit.
      When ``deadline`` is set, the underlying pool applies a
      ``statement_timeout`` derived from the deadline, and any
      ``QueryCanceled`` / statement timeout raised by SQL inside the
      block is translated into the canonical
      ``PrefetchDeadlineExceeded`` so callers can uniformly short-circuit.
    - If pg is a legacy store/direct connection (no pool), preserves existing
      _connect() / raw connection behavior without requiring lease().
    - If pg is an already pinned connection/handle, yields it without closing.
    - If pg is None, yields None.

    P1.2-A1: ``deadline`` is optional. ``deadline=None`` keeps the
    pre-A1 behavior exactly: no statement_timeout, no error
    translation, no extra checks.
    """
    # Defensive: a set deadline should never let us issue a SQL when
    # the budget is already exhausted. Caller layers above also check,
    # but this is the last guard before any SQL runs.
    deadline = coerce_deadline(deadline)
    if deadline is not None:
        deadline.check(context="recall lease")
        # Do not mutate the shared PgEmbedStore.  Its shallow deadline view
        # makes every existing store method acquire from a deadline-bound
        # pool while preserving the no-deadline path byte-for-byte.
        pg = bind_store_deadline(pg, deadline)

    if pg is None:
        yield None
        return

    pool = getattr(pg, "pool", None)
    lease_fn = getattr(pg, "lease", None)
    if (isinstance(pool, PgPool) or isinstance(pool, DeadlinePoolView)) and callable(lease_fn):
        # Pool path — the bound store view routes through PgLease.connection,
        # whose cursor facade refreshes statement_timeout before every SQL.
        with pg.lease(timeout=timeout) as conn:
            yield getattr(conn, "connection", conn)
        return

    if hasattr(pg, "_connect") and callable(getattr(pg, "_connect", None)):
        conn = None
        try:
            conn = pg._connect()
        except PrefetchDeadlineExceeded:
            raise
        except Exception:
            conn = None
        yield conn
        return

    if hasattr(pg, "cursor"):
        yield pg
        return

    yield None


def _extract_embed(cfg):
    """Build the validated embedding config, preserving disabled semantics.

    This compatibility wrapper is retained only for recall_pool's lazy import;
    it must never return a hand-built/raw dict.
    """
    from .embedding import safe_embed_cfg
    return safe_embed_cfg(cfg)



# Time decay half-life in days — 默认 30, 可被 recall_pool(config=...) 中的
# config.half_life 覆盖 (P3). 这个模块常量保留为兼容入口.
TIME_DECAY_HALF_LIFE = 30  # content older than 30 days gets ~63% weight

# CJK U+3400-U+4DBF, U+4E00-U+9FFF, U+A000-U+A97F
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\ua000-\ua97f]+")
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\ua000-\ua97f]")

# Noise filter (j/ message specific)
def _cjk_bigrams(text):
    if not text:
        return []
    out = []
    seen = set()
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            if run not in seen:
                seen.add(run)
                out.append(run)
            continue
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg in seen:
                continue
            seen.add(bg)
            out.append(bg)
    return out

def _keyword_score(card_id, meta, query_terms):
    """Keyword scoring using tokenizer (jieba or tri-gram fallback)"""
    from .tokenizer import score_keyword_on_text
    title = meta.get("title") or ""
    tags = meta.get("tags") or []
    content_preview = meta.get("content_preview") or ""
    score = score_keyword_on_text(title, tags, content_preview, query_terms)
    # bonus for source_id match
    if query_terms:
        for qt in query_terms:
            if qt in card_id.lower():
                score += 0.2
                break
    return min(score, 1.0)

def _cjk_bigram_score(meta, bigrams):
    if not bigrams:
        return 0.0
    title = meta.get("title") or ""
    raw_tags = meta.get("tags") or []
    tags_lower = []
    for t in raw_tags:
        if isinstance(t, str):
            tags_lower.append(t.lower())
    if not title and not tags_lower:
        return 0.0
    matched = 0
    for bg in bigrams:
        hit = False
        if bg and bg in title:
            hit = True
        else:
            for tl in tags_lower:
                if bg in tl:
                    hit = True
                    break
        if hit:
            matched += 1
    if matched == 0:
        return 0.0
    return min(0.15 * matched, 0.9)

# Re-exported from v3core.recall_postprocess (Stage 3 / PR 2 extraction).
from .recall_postprocess import (  # noqa: E402,F401
    _apply_suppression_rrf_and_freshness,
    _extra_injection_passage,
    _fetch_facts,
    _rerank,
    _rerank_allowed,
    _rerank_select_and_enrich,
)

def _add_active_memory_to_hits(rows, *, hits: dict, target_ids: set, with_cosine: bool):
    """Convert ActiveMemoryReader rows into RecallHit(kind='active_memory') and
    append them to the existing ``hits`` dict + ``target_ids`` set.

    Reuses the existing RecallHit shape and respects the existing RRF
    machinery: kw_ids → kw_rank (KW_RRF_WEIGHT=0.5); vec_ids → vec_rank
    (VEC_RRF_WEIGHT=1.0).  No new lane, no new constant.

    ``rows`` may be empty.  Any row missing a usable ``source_id`` is
    silently dropped (preserves the existing recall semantics — IDs come
    from the canonical memory_id, which is always set on reader output).
    """
    if not rows:
        return
    for row in rows:
        try:
            mid = row.get("memory_id") or row.get("source_id")
        except (AttributeError, TypeError):
            mid = None
        if not isinstance(mid, str) or not mid:
            continue
        sid = mid  # canonical source_id == memory_id for explicit_memories
        matched_content = row.get("matched_content") if with_cosine else None
        matched_span = row.get("matched_span") if matched_content else None
        if sid in hits:
            # Already collected by another path — keep the higher cosine if any,
            # otherwise leave the existing hit untouched (preserves precedence).
            try:
                rc = float(row.get("cosine") or 0.0)
            except (TypeError, ValueError):
                rc = 0.0
            if rc > hits[sid].cosine:
                hits[sid].cosine = rc
            if matched_content and hits[sid].kind == "active_memory":
                hits[sid].content = matched_content
                hits[sid].content_preview = row["content_preview"]
                hits[sid].matched_span = matched_span
            target_ids.add(sid)
            continue
        try:
            title = row.get("title") or ""
        except (AttributeError, TypeError):
            title = ""
        try:
            content = matched_content or row.get("content") or ""
        except (AttributeError, TypeError):
            content = ""
        try:
            preview = row.get("content_preview") or (content[:500] if content else "")
        except (AttributeError, TypeError):
            preview = content[:500] if isinstance(content, str) else ""
        try:
            created_at = row.get("created_at") or ""
        except (AttributeError, TypeError):
            created_at = ""
        try:
            tags = list(row.get("tags") or [])
        except (AttributeError, TypeError):
            tags = []
        try:
            category = row.get("category") or "active_memory"
        except (AttributeError, TypeError):
            category = "active_memory"
        try:
            cosine = float(row.get("cosine") or 0.0)
        except (TypeError, ValueError):
            cosine = 0.0
        provenance = row.get("provenance") or {}
        scope = MemoryScope.from_mapping(row)
        if (isinstance(provenance, dict) and "corrected_from" in provenance
                and not str(provenance.get("scope") or "").strip()):
            scope = None
        hits[sid] = RecallHit(
            source_id=sid,
            title=title,
            content_preview=preview,
            content=content,
            category=category,
            tags=tags,
            cosine=cosine if with_cosine else 0.0,
            rrf_score=0.0,
            kind="active_memory",
            created_at=created_at,
            memory_scope=scope,
            matched_span=matched_span,
        )
        target_ids.add(sid)


def _record_kw_id(kw_ids: set, sid: Any) -> None:
    """Register a candidate source_id in the keyword RRF set."""
    kw_ids.add(sid)


def _record_vec_id(vec_ids: set, sid: Any) -> None:
    """Register a candidate source_id in the vector RRF set."""
    vec_ids.add(sid)


def _active_memory_reader_for(pg, deadline) -> Any:
    """Build an ActiveMemoryReader bound to the caller's existing pg + deadline.

    No independent pool/connection: the reader reuses the injected ``pg`` (and
    the same deadline the caller already bound).  Any ImportError or surface
    failure to construct the reader surfaces as ``None`` so callers degrade
    silently — preserving existing recall behavior when the active-memory
    module is absent or the table is unavailable.
    """
    if pg is None:
        return None
    try:
        from .active_memory_store import ActiveMemoryReader, _lease_slots
    except Exception as exc:  # pragma: no cover - module presence test
        logger.debug("active_memory_store unavailable: %s", _safe_err(exc)[:200])
        return None
    try:
        pool, pg_slot = _lease_slots(pg)
        if pool is None:
            inner_pool = getattr(pg, "pool", None)
            if inner_pool is not None:
                inner_pool_slot, _ = _lease_slots(inner_pool)
                if inner_pool_slot is not None:
                    pool = inner_pool_slot
        return ActiveMemoryReader(pool=pool, pg=pg_slot, deadline=deadline)
    except Exception as exc:
        logger.debug("ActiveMemoryReader init failed: %s", _safe_err(exc)[:200])
        return None




def _bind_topic_recall_deadline(topic_recall, deadline):
    """Bind a temporary pool view without mutating the Runtime cache."""
    bound = coerce_deadline(deadline)
    if bound is None or topic_recall is None:
        return topic_recall
    pool = getattr(topic_recall, "_pool", None)
    if pool is None:
        return topic_recall
    if isinstance(pool, DeadlinePoolView) and pool.deadline is bound:
        return topic_recall
    if isinstance(pool, DeadlinePoolView):
        pool = pool._pool
    view = copy.copy(topic_recall)
    view._pool = DeadlinePoolView(pool, bound)
    return view


def _stable_identity_key(hit) -> tuple[str, str]:
    """Canonical ``(kind, source_id)`` identity of one recall candidate.

    P0-B4 deterministic-ordering: this is ONLY ever used as the *last* element
    of a sort key, so it can decide an order exclusively when the primary score
    of two candidates is exactly equal.  Every comparison that separates
    candidates by an actually-different primary score is untouched.

    ``source_id`` is the ``hits`` dict key, so the pair is a total order — the
    resolved order never depends on set/dict iteration order, ``PYTHONHASHSEED``,
    ``id()``, or a timestamp.  ``kind`` leads because it is the wire-level
    candidate class; ordering by it first groups equal-score candidates of the
    same class together and is itself value-derived (never numeric-id based).
    """
    try:
        sid = str(getattr(hit, "source_id", "") or "")
    except Exception:
        sid = ""
    try:
        kind = str(getattr(hit, "kind", "") or "")
    except Exception:
        kind = ""
    return (kind, sid)


def _stable_sid_key(hits: dict, sid) -> tuple[str, str]:
    """``_stable_identity_key`` for id-keyed rank maps (``hits[sid]``)."""
    try:
        hit = hits.get(sid)
    except Exception:
        hit = None
    if hit is None:
        return ("", str(sid))
    return _stable_identity_key(hit)


def _resolve_topic_recall(core, embed_cfg, pg, deadline=None):
    """Reuse Runtime cache, then legacy core._topic_recall, else a temporary instance.

    Fake/legacy cores without a real TopicRecallCache keep the F4 `_topic_recall`
    path. core=None still constructs a local TopicRecall.
    """
    if core is not None:
        cache = getattr(core, "topic_recall_cache", None)
        try:
            from .topic_recall_cache import TopicRecallCache as _CacheCls
        except Exception:
            _CacheCls = tuple()
        if isinstance(cache, _CacheCls):
            getter = getattr(cache, "get_topic_recall", None)
            if callable(getter):
                tr = getter()
                if tr is not None:
                    return _bind_topic_recall_deadline(tr, deadline)
        tr = getattr(core, "_topic_recall", None)
        if tr is not None:
            tr = _bind_topic_recall_deadline(tr, deadline)
            if not getattr(tr, "_topics", None):
                ensure = getattr(tr, "_ensure_loaded", None)
                if callable(ensure):
                    ensure()
            return tr
    from .topic_recall import TopicRecall
    pool = getattr(pg, "pool", None) if pg is not None else None
    return TopicRecall(embed_cfg, pool=pool) if pool is not None else TopicRecall(embed_cfg)

# Re-exported from v3core.recall_snapshots (Stage 2 extraction).
from .recall_snapshots import (  # noqa: E402,F401
    _DEFAULT_QA_SNAPSHOT_LOAD,
    _DEFAULT_TOPIC_SNAPSHOT_LOAD,
    _QA_SNAPSHOT_AUTOMATON_MIN_TERMS,
    _QA_SNAPSHOT_MAP_INIT_LOCK,
    _QA_SNAPSHOT_MAX_SCOPES,
    _QA_SNAPSHOT_PREP_CHECK_EVERY,
    _QA_SNAPSHOT_SCAN_CHECK_EVERY,
    _QA_TAIL_QUOTA_DEFAULT,
    _SnapshotInFlight,
    _TOPIC_SNAPSHOT_INIT_LOCK,
    _acquire_snapshot_lock,
    _clamp_qa_tail_quota,
    _ensure_snapshot_slot_state,
    _prep_qa_snapshot_rows,
    _qa_scope_where_clause,
    _qa_snapshot_build_from_raw,
    _qa_snapshot_cache_for_pool,
    _qa_snapshot_fetch_raw,
    _qa_snapshot_is_warm,
    _qa_snapshot_load,
    _qa_snapshot_lookup,
    _qa_snapshot_lookup_automaton,
    _qa_snapshot_lookup_fast_nested,
    _qa_snapshot_lookup_nested,
    _release_snapshot_handle,
    _release_snapshot_in_flight,
    _resolve_qa_snapshot_min_terms,
    _resolve_qa_tail_quota,
    _topic_snapshot_build_from_raw,
    _topic_snapshot_cache_for_pool,
    _topic_snapshot_fetch_raw,
    _topic_snapshot_load,
    _topic_snapshot_lookup,
    _unpack_snapshot_fetch_result,
    _wait_for_snapshot_in_flight,
    warm_qa_snapshot,
    warm_topic_snapshot,
)


# Re-exported from v3core.recall_qa_lookup (Stage 3 / PR 1 extraction).
from .recall_qa_lookup import (  # noqa: E402,F401
    _QA_KEYWORD_CACHE_INIT_LOCK,
    _SCOPED_INV_CACHE,
    _SCOPED_INV_CACHE_LOCK,
    _SCOPED_INV_CACHE_TTL_S,
    _combined_qa_keyword_lookup,
    _combined_qa_keyword_lookup_parallel,
    _combined_topic_rare_keyword_lookup,
    _execute_topic_ts_query,
    _qa_keyword_cache_for_pool,
    _qa_keyword_cache_lookup,
    _qa_legacy_keyword_lookup,
    _qa_parallel_allowed,
    _qa_prefill_parallel_cache,
    _scoped_qa_invalidation_clause,
    _search_scoped_qa_keyword,
    _search_scoped_qa_vector,
    clear_scoped_qa_invalidation_cache,
)

# ── Long-observation derived index v1: parent/child union recall ──
# docs/LONG-OBSERVATION-INDEX.md §8. Parent candidates come from
# observation_notes.embedding; child candidates from the additive
# observation_embedding_chunks sidecar joined to the parent. A child hit maps
# to the FULL parent content; candidates group by (observation_id,
# observation_version) with score=max(parent/child cosine). The sidecar table
# is optional: absent → parent-only legacy path (migration-first safe).
# Re-exported from v3core.recall_notes (Stage 1b leaf extraction).
from .recall_notes import (  # noqa: E402,F401
    _OBS_EMBED_CHUNKS_CACHE,
    _OBS_EMBED_CHUNKS_CACHE_LOCK,
    _OBS_EMBED_CHUNKS_CACHE_TTL_S,
    _OBSERVATION_CHILD_LIMIT_FACTOR,
    _OBSERVATION_NOTE_COSINE_FLOOR,
    _execute_observation_notes_query,
    _fetch_observation_child_candidates,
    _has_observation_embedding_chunks_table,
    _merge_observation_note_hits,
)


class AsyncQueryEmbed:
    """Run query embedding concurrently with the keyword lane."""

    def __init__(self, fn) -> None:
        self._done = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None
        self.embed_ms: float = 0.0

        def _run() -> None:
            t0 = time.perf_counter()
            try:
                self.value = fn()
            except BaseException as exc:  # noqa: BLE001
                self.error = exc
            finally:
                self.embed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                self._done.set()

        t = threading.Thread(target=_run, daemon=True, name="v3core-query-embed")
        t.start()

    def resolve(self, *, deadline: Optional[PrefetchDeadline] = None) -> tuple[Any, float]:
        bound = coerce_deadline(deadline)
        while not self._done.is_set():
            if bound is not None:
                bound.check(context="query embedding wait")
                wait_s = min(0.05, max(0.001, bound.remaining()))
                self._done.wait(timeout=wait_s)
            else:
                self._done.wait()
        if isinstance(self.error, (ValueError, PrefetchDeadlineExceeded)):
            raise self.error
        if self.error is not None:
            logger.debug("async query embedding failed, falling back to keyword: %s", _safe_err(self.error)[:120])
            return None, self.embed_ms
        return self.value, self.embed_ms


_QA_EMBED_CHUNKS_CACHE_TTL_S = 30.0
_QA_EMBED_CHUNKS_CACHE: dict[str, tuple[float, bool]] = {}
_QA_EMBED_CHUNKS_CACHE_LOCK = threading.Lock()


def _has_qa_embedding_chunks_table(cur: Any) -> bool:
    dsn_key = str(getattr(getattr(cur, "connection", None), "dsn", "") or "")
    if dsn_key:
        now = time.monotonic()
        with _QA_EMBED_CHUNKS_CACHE_LOCK:
            cached = _QA_EMBED_CHUNKS_CACHE.get(dsn_key)
            if cached is not None and (now - cached[0]) < _QA_EMBED_CHUNKS_CACHE_TTL_S:
                return cached[1]
    cur.execute("SELECT to_regclass('public.qa_embedding_chunks')")
    present = bool((cur.fetchone() or [None])[0])
    if dsn_key:
        with _QA_EMBED_CHUNKS_CACHE_LOCK:
            _QA_EMBED_CHUNKS_CACHE[dsn_key] = (time.monotonic(), present)
    return present


def _call_topic_match(
    topic_recaller: Any,
    query: str,
    *,
    threshold: float,
    top_k: int,
    query_embedding: Any,
    deadline: Optional[PrefetchDeadline],
    suppress_invalidated: bool,
    exclude_ids: Any,
) -> list:
    """Invoke ``topic_recaller.match`` while preserving compatibility with test fakes."""
    match_fn = topic_recaller.match
    all_kwargs: dict[str, Any] = {
        "threshold": threshold,
        "top_k": top_k,
        "query_embedding": query_embedding,
        "deadline": deadline,
        "suppress_invalidated": suppress_invalidated,
        "exclude_ids": exclude_ids,
    }
    try:
        sig = inspect.signature(match_fn)
        params = sig.parameters
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if has_var_kw:
            call_kwargs = all_kwargs
        else:
            call_kwargs = {k: v for k, v in all_kwargs.items() if k in params}
    except (TypeError, ValueError):
        call_kwargs = all_kwargs
    return match_fn(query, **call_kwargs)


def recall_pool(
    query,
    card_index=None,
    pg=None,
    q_emb=None,
    include_keyword=True,
    # 2026-08-06: 观察者 v2 后旧表(v3_cards 7395 张历史卡 / v3_messages / v3_effective 155 条死数据)
    # 不再参与召回 — topics(689) 是唯一检索索引。旧表开关默认关, 防污染/稀释。
    include_card_vector=False,
    include_message_vector=False,
    include_effective=False,
    include_topic=True,
    include_yin=True,
    include_notes=True,
    rerank_top_n=10,
    rerank_cfg=None,
    limit=10,
    pg_was_connected=False,
    config=None,
    sqlite_store=None,
    core=None,
    *,
    deadline: Optional[PrefetchDeadline] = None,
    outer_admitted: bool = False,
    trace=None,
    fast_lane: bool = False,
    stage_timings: Optional[dict[str, float]] = None,
    telemetry_source: str = "recall_pool",
    read_context: ReadContext | None = None,
    injection_passages: list[RecallHit] | None = None,
    q_emb_future: Optional[AsyncQueryEmbed] = None,
    embed_ms: Optional[float] = None,
):
    """Multi-path recall + RRF + optional rerank + facts enrichment.

    The unscoped context formatter can supply an empty injection_passages
    list to receive at most one additional matched passage. This leaves lane
    sizes, the returned top-k, its enrichment and selection trace unchanged.
    """
    _t0 = time.perf_counter()
    _timings: dict[str, float] = stage_timings if stage_timings is not None else {}
    if embed_ms is not None:
        _timings["embed_ms"] = round(float(embed_ms), 2)
    _meta: dict[str, Any] = {
        "hit_count": 0,
        "rerank_skipped": False,
        "timed_out": False,
    }
    eff_yin = False if fast_lane else include_yin
    eff_notes = False if fast_lane else include_notes
    eff_rerank_top_n = None if fast_lane else rerank_top_n
    try:
        final, pg_fail = _recall_pool_impl(
            query,
            card_index=card_index,
            pg=pg,
            q_emb=q_emb,
            include_keyword=include_keyword,
            include_card_vector=include_card_vector,
            include_message_vector=include_message_vector,
            include_effective=include_effective,
            include_topic=include_topic,
            include_yin=eff_yin,
            include_notes=eff_notes,
            rerank_top_n=eff_rerank_top_n,
            rerank_cfg=rerank_cfg,
            limit=limit,
            pg_was_connected=pg_was_connected,
            config=config,
            sqlite_store=sqlite_store,
            core=core,
            deadline=deadline,
            outer_admitted=outer_admitted,
            trace=trace,
            _timings=_timings,
            _meta=_meta,
            read_context=read_context if read_context is not None else recall_read_context(config),
            injection_passages=injection_passages,
            q_emb_future=q_emb_future,
        )
        _meta["hit_count"] = len(final)
        return final, pg_fail
    except PrefetchDeadlineExceeded:
        _meta["timed_out"] = True
        raise
    finally:
        _timings["total_ms"] = round((time.perf_counter() - _t0) * 1000.0, 2)
        if telemetry_source:
            try:
                from .recall_telemetry import RecallTimingRecord, get_recall_telemetry

                get_recall_telemetry().record(
                    RecallTimingRecord(
                        total_ms=float(_timings.get("total_ms", 0.0)),
                        embed_ms=float(_timings.get("embed_ms", 0.0)),
                        keyword_ms=float(_timings.get("keyword_ms", 0.0)),
                        vector_ms=float(_timings.get("vector_ms", 0.0)),
                        topic_ms=float(_timings.get("topic_ms", 0.0)),
                        yin_notes_ms=float(_timings.get("yin_notes_ms", 0.0)),
                        fusion_ms=float(_timings.get("fusion_ms", 0.0)),
                        rerank_ms=float(_timings.get("rerank_ms", 0.0)),
                        fast_lane=bool(fast_lane),
                        hit_count=int(_meta.get("hit_count", 0)),
                        timed_out=bool(_meta.get("timed_out", False)),
                        rerank_skipped=bool(_meta.get("rerank_skipped", False)),
                        source=str(telemetry_source),
                    )
                )
            except Exception:
                pass


@dataclass
class RecallRunState:
    """Typed accumulator passed across the four phases of ``_recall_pool_impl``."""

    # Query & scope inputs
    query: str
    original_query: str
    query_terms: list[str]
    card_index: Any
    pg: Any
    q_emb: Any
    q_emb_future: Any
    config: Any
    core: Any
    read_context: ReadContext | None
    explicit_reader: ReadContext
    scoped: bool
    deadline: Optional[PrefetchDeadline]
    pg_pool: Any
    use_combined_qa: bool
    half_life: int

    # Lane enablement & budget parameters
    include_keyword: bool
    include_card_vector: bool
    include_message_vector: bool
    include_effective: bool
    include_topic: bool
    include_yin: bool
    include_notes: bool
    rerank_top_n: int
    rerank_cfg: Any
    limit: int
    pg_was_connected: bool
    outer_admitted: bool
    injection_passages: Optional[dict]
    trace: Any
    meta: Optional[dict]
    timings: Optional[dict]

    # Candidate accumulators
    hits: dict[str, RecallHit] = field(default_factory=dict)
    kw_ids: set[str] = field(default_factory=set)
    vec_ids: set[str] = field(default_factory=set)
    msg_ids: set[str] = field(default_factory=set)
    eff_ids: set[str] = field(default_factory=set)
    topic_ids: set[str] = field(default_factory=set)
    yin_ids: set[str] = field(default_factory=set)
    notes_ids: set[str] = field(default_factory=set)

    # Cross-phase telemetry, signals, and caches
    m03_topic_sup: Any = None
    m03_topic_sup_loaded: bool = False
    shared_topic_matches: Optional[list] = None
    total_qa: int = 0
    rare_bonus: dict = field(default_factory=dict)
    qa_boost_sig: dict = field(default_factory=dict)
    delivery_boost_sig: dict = field(default_factory=dict)
    delivery_hits_raw: list[dict] = field(default_factory=list)

    # Phase 1 -> Phase 2 probe & timing handoff
    t_kw0: float = 0.0
    am_kw_ids_for_probe: list[str] = field(default_factory=list)
    am_vec_ids_for_probe: list[str] = field(default_factory=list)
    qa_vec_ids_for_probe: list[str] = field(default_factory=list)
    am_kw_rank_for_trace: dict[str, int] = field(default_factory=dict)
    am_vec_rank_for_trace: dict[str, int] = field(default_factory=dict)
    am_vec_score_for_trace: dict[str, float] = field(default_factory=dict)
    am_kw_reader_seen: bool = False
    am_kw_reader_present: bool = False
    am_vec_reader_seen: bool = False
    am_vec_reader_present: bool = False
    qa_kw_ids: list[str] = field(default_factory=list)
    top_explicit_passage_id: Optional[str] = None

    # Phase 2 -> Phase 3/4 handoff
    t_fus0: float = 0.0
    pg_fail: bool = False

    # Phase 3 -> Phase 4 handoff
    scored: list[RecallHit] = field(default_factory=list)
    demoted_sids: set[str] = field(default_factory=set)
    tv2_guard_info: Optional[dict] = None

    def get_topic_suppression(self):
        if not self.m03_topic_sup_loaded:
            self.m03_topic_sup = _m03_read_suppression(self.pg, _M03_KIND_TOPIC)
            self.m03_topic_sup_loaded = True
        return self.m03_topic_sup


# Re-exported from v3core.recall_lanes (Stage 3 / PR 3 extraction).
from .recall_lanes import (  # noqa: E402,F401
    _collect_keyword_and_qa_lanes,
    _collect_vector_topic_yin_and_notes_lanes,
)



def _recall_pool_impl(
    query,
    card_index=None,
    pg=None,
    q_emb=None,
    include_keyword=True,
    include_card_vector=False,
    include_message_vector=False,
    include_effective=False,
    include_topic=True,
    include_yin=True,
    include_notes=True,
    rerank_top_n=10,
    rerank_cfg=None,
    limit=10,
    pg_was_connected=False,
    config=None,
    sqlite_store=None,
    core=None,
    *,
    deadline: Optional[PrefetchDeadline] = None,
    outer_admitted: bool = False,
    trace=None,
    _timings: Optional[dict[str, float]] = None,
    _meta: Optional[dict[str, Any]] = None,
    read_context: ReadContext | None = None,
    injection_passages: list[RecallHit] | None = None,
    q_emb_future: Optional[AsyncQueryEmbed] = None,
):
    """Multi-path recall + RRF + optional rerank + facts enrichment.

    Args:
        ...
        config: 可选 V3Config / dict, 用于读取 ``half_life``.
        sqlite_store: 可选 SqliteCardStore 实例, PG 离线时作为 keyword 搜索兜底.
        core: 可选 V3Core 实例 — 提供时复用其守护线程预热的 ``_topic_recall``
              缓存 (60s 一次原子替换), 避免每次召回都重新加载全部 topics.
              为 None 时行为与之前完全一致 (回退到本函数内临时构造 TopicRecall).
        deadline (P1.2-A1): 可选 — 整个 recall_pool 的内部 deadline.
              设置后, glossary / keyword / QA vector / yin / notes 路径在每次
              SQL 前调用 deadline.check()，lease 也会获得一个
              statement_timeout, PG 端 QueryCanceled 会被翻译成
              PrefetchDeadlineExceeded。
              deadline=None 旧行为完全不变 (新参数全部 optional, 不影响老调用).
        outer_admitted (P1.3 + A2 follow-up, keyword-only, default False):
              可选 — 调用方 (V3Core.prefetch / V3Core.prefetch_to_context_block)
              是否已经在自身 try/finally 中成功取得 outer-reader token.
              True 时, _qa_prefill_parallel_cache 的 worker 预留会以
              ``current_outer=True`` 计算, 不会把本次 outer 重复扣掉.
              False (默认) 时维持旧 direct / legacy 语义 — 不凭空多算一个
              outer reader. 不传时, 旧调用方 (含测试 fake) 行为零变化.
        trace (G6B Slice B, keyword-only, default None):
              可选 — 一个鸭子类型 ``LegacySink`` 兼容对象.  为 ``None`` 时
              recall_pool 行为与之前字节级一致 (no-op probes, 零额外开销).
              非 ``None`` 时 recall_pool 在以下阶段通过 ``_probe`` 发出
              ``getattr`` 探针:

              * 5 个 lane 的 ``lane_start`` / ``lane_finish`` (或
                ``lane_finish(timed_out=True, reason='deadline')`` 当
                ``PrefetchDeadlineExceeded`` 在该 lane 内重抛) —
                ``keyword`` / ``qa`` / ``explicit`` / ``vector`` /
                ``topic``;
              * ``lane_candidates(lane, source_ids)`` 在每个 lane 收集结束
                时给出该 lane 的 source_id 列表;
              * fusion (RRF) 阶段: 每条 ``scored`` hit 发出一次
                ``score(source_id, 'fusion', rrf_score, operation='rrf')``;
              * temporal 阶段: 当某 hit 真实应用了 half-life 衰减时, 发出
                ``score(source_id, 'temporal', rrf_score,
                operation='half_life_decay', decay=, age_days=)``;
              * rare-bonus 阶段: 当某 hit 加上 0.08 封顶的稀有词加分时,
                发出 ``event(source_id, 'SCORED', 'rare_bonus')``;
              * exact-QA-boost 阶段: 当某 hit 加上 0.5 保送分时, 发出
                ``event(source_id, 'SCORED', 'exact_qa_boost')``;
              * rerank 阶段: 实际跑 ``_rerank`` 时, 对 ``ranked`` 中每条 hit
                发出 ``event(source_id, 'RERANKED')``; 不跑 rerank 时发出
                ``warn('rerank skipped: <reason>')``, reason 严格从
                ``rerank_cfg`` / ``rerank_top_n`` / 长度比较三个真实条件
                之一派生 ('no_rerank_cfg' / 'rerank_top_n_disabled' /
                'len_le_1');
              * selection 阶段: ``final`` 里的 hit 发出
                ``select(source_id)``; ``ranked[limit:]`` 里的 hit 发出
                ``drop(source_id, 'OUTSIDE_LIMIT', stage='selection')``;
              * P0-B4-A 诊断探针 (只读, 不改变任何算法/权重/配置; 无 trace 时
                整块跳过): 每条 hit 发出 ``candidate_kind(source_id, kind)``;
                每个 lane 检索路径发出 ``lane_evidence(source_id, lane,
                present, raw_rank, raw_score, rrf_contribution)``; RRF 排序前后
                发出 ``fusion_position(source_id, pre_fusion_position,
                post_fusion_position)``; 实际跑 rerank 时对 rerank 输入里的每条
                hit 发出 ``rerank_evidence(source_id, input_position,
                provider_index, score)``; 进入最终结果列表的 hit 发出
                ``final_position(source_id, position)``;
              * lane degradation: 每个 lane 的 ``except Exception as e``
                日志分支前, 发出 ``error('lane=NAME: ' + str(e)[:200])``;
              * lane timed-out: 每个 lane 的 ``except PrefetchDeadlineExceeded``
                重抛之前, 发出
                ``lane_finish(NAME, timed_out=True, reason='deadline')``;
              * pg_fail 警告: 当 recall 后 PG 失效时, 发出
                ``warn('pg_fail=True')``.

              recall_v2 模块**永不**在此模块导入 — 依赖方向保持单向
              (recall_v2 -> recall_pool).

    Returns:
        (hits, pg_fail) where pg_fail=True means PG was configured but disconnected.
    """
    # P3: 从 config 中读 half_life (覆盖模块常量)
    half_life = _resolve_half_life(config, default=TIME_DECAY_HALF_LIFE)
    if not query or not query.strip():
        return [], False

    # 短查询扩展（glossary / M3）
    deadline = coerce_deadline(deadline)
    if deadline is not None:
        deadline.check(context="recall_pool")
        # Bind a shallow view, never mutate the Runtime-owned store.  All
        # existing PgEmbedStore read methods then borrow guarded leases.
        pg = bind_store_deadline(pg, deadline)
    _pg_pool = getattr(pg, "pool", None) if pg is not None else None
    if not isinstance(_pg_pool, (PgPool, DeadlinePoolView)):
        _pg_pool = None
    _use_combined_qa = _pg_pool is not None
    original_query = query
    scoped = limits_recall(read_context)
    explicit_reader = read_context if read_context is not None else ReadContext()
    if scoped:
        # Other lanes, including cached and legacy variants, do not carry
        # authoritative project ownership. Admit only explicit memories.
        include_topic = include_yin = include_notes = False
        include_message_vector = include_effective = False
        expanded = query
        _probe(trace, 'warn', 'scoped recall: candidates without scope provenance excluded')
    elif deadline is None:
        expanded = (
            _maybe_expand_query(query, pool=_pg_pool)
            if _pg_pool is not None
            else _maybe_expand_query(query)
        )
    else:
        expanded = (
            _maybe_expand_query(query, pool=_pg_pool, deadline=deadline)
            if _pg_pool is not None
            else _maybe_expand_query(query, deadline=deadline)
        )
    if expanded and expanded != query:
        from .reliability.redaction import query_fingerprint

        logger.info(
            "recall_pool: query expanded: %s -> %s",
            query_fingerprint(query),
            query_fingerprint(expanded),
        )

    query_terms = build_query_tokens(query)
    if not query_terms:
        query_terms = [t.lower() for t in query.strip().split() if len(t) > 1]
    if not query_terms and query.strip():
        query_terms = [query.strip().lower()]

    if expanded and expanded != query:
        _seen_qt = {t.lower() for t in query_terms}
        for _et in build_query_tokens(expanded):
            if len(query_terms) >= MAX_QUERY_TOKENS:
                break
            _et_low = _et.lower()
            if _et_low not in _seen_qt:
                _seen_qt.add(_et_low)
                query_terms.append(_et)

    state = RecallRunState(
        query=query,
        original_query=original_query,
        query_terms=query_terms,
        card_index=card_index,
        pg=pg,
        q_emb=q_emb,
        q_emb_future=q_emb_future,
        config=config,
        core=core,
        read_context=read_context,
        explicit_reader=explicit_reader,
        scoped=scoped,
        deadline=deadline,
        pg_pool=_pg_pool,
        use_combined_qa=_use_combined_qa,
        half_life=half_life,
        include_keyword=include_keyword,
        include_card_vector=include_card_vector,
        include_message_vector=include_message_vector,
        include_effective=include_effective,
        include_topic=include_topic,
        include_yin=include_yin,
        include_notes=include_notes,
        rerank_top_n=rerank_top_n,
        rerank_cfg=rerank_cfg,
        limit=limit,
        pg_was_connected=pg_was_connected,
        outer_admitted=outer_admitted,
        injection_passages=injection_passages,
        trace=trace,
        meta=_meta,
        timings=_timings,
    )

    _collect_keyword_and_qa_lanes(state)
    _collect_vector_topic_yin_and_notes_lanes(state)
    if not _apply_suppression_rrf_and_freshness(state):
        return [], False
    return _rerank_select_and_enrich(state)

# Re-exported from v3core.chain_recall (Stage 1a leaf extraction).
from .chain_recall import (  # noqa: E402,F401
    FALLBACK_FILE_LIMIT,
    _CHAIN_ANCHOR_THRESHOLD,
    _CHAIN_ANCHOR_TOP_N,
    _CHAIN_CARDS_TOP_N,
    _CHAIN_TRACES_PER_CARD,
    _PREMISE_RE,
    _chain_fallback_b,
    _chain_premise_lookup,
    _parse_premise_ids,
    _chain_fallback_file,
    _chain_search_by_embedding,
    _get_topic_embedding,
    _resolve_claim_aware_topic_recall,
    _resolve_half_life,
    _resolve_topic_v2_mode,
    _trim,
    chain_recall,
)
