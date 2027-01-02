"""recall_pool v2 - keyword + vector RRF + rerank + noise filter + facts fetch"""
from __future__ import annotations
from collections import OrderedDict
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
from .config_model import resolve_m2_option, resolve_scoped_qa_recall
from .evidence_selection import (
    EvidenceCandidate,
    PgBoundedComplementProvider,
    build_rerank_window,
    fetch_bounded_complements,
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

# Premise 注释解析 — E1 印层写入的 HTML 注释形如
#   <!-- premise: decisions/b_d1.md, lessons/b_l1.md -->
# 链式召回时先用 premise IDs 做精确匹配 (>=1.0 置信度), 再用向量相似度填补空位.
# Matches <!-- premise: id1.md, id2.md, ... --> or <!-- contradiction: text -->
_PREMISE_RE = re.compile(r"<!-- (?:premise|contradiction):\s*([^>]+)\s*-->")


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


def _parse_premise_ids(content: str) -> list[str]:
    """Extract premise card IDs from HTML comments in yin / yin_segment text.

    Returns a list of source_id strings (e.g. ``["decisions/b_d1.md", ...]``).
    Empty list if no premise comment found. Only the FIRST premise comment is
    consumed — we assume one section maps to one premise batch (per e1.py layout).
    """
    if not content:
        return []
    m = _PREMISE_RE.search(content)
    if not m:
        return []
    raw = m.group(1).strip()
    return [s.strip() for s in raw.split(",") if s.strip()]


def _chain_premise_lookup(pg, premise_ids: list[str], limit: int, *, deadline=None) -> list[dict]:
    """Exact-match lookup: pull topics rows by topic_id (ANY semantics).

    2026-08-06: 从 v3_cards 改查 topics (premise ID = 观察者 topic_id)
    Returns list of dicts compatible with ``_chain_search_by_embedding`` output
    (source_id / title / content_preview / cosine=1.0 / kind="topic" /
    matched_by="premise"). On any PG/lookup failure returns [].
    """
    if not pg or not premise_ids:
        return []
    if hasattr(pg, "is_connected") and not _pg_is_connected(pg, deadline):
        return []
    try:
        with _lease_pg_connection(pg, deadline=deadline) as conn:
            if not conn:
                return []
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT topic_id, COALESCE(title, ''), "
                    " COALESCE(summary, '') || COALESCE(body, '')"
                    " FROM topics WHERE topic_id = ANY(%s) AND status='active'"
                    " LIMIT %s",
                    (list(premise_ids), max(int(limit), 1)),
                )
                rows = cur.fetchall()
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        logger.debug("_chain_premise_lookup failed: %s", _safe_err(e)[:200])
        return []
    out: list[dict] = []
    for row in rows:
        out.append({
            "source_id": row[0],
            "title": row[1] or "",
            "content_preview": _trim(row[2] or "", 300),
            "content": row[2] or "",  # 2026-08-08: 全文通道, 不再截 500
            "cosine": 1.0,  # exact match = maximum confidence
            "kind": "topic",
            "matched_by": "premise",
        })
    return out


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

def _rerank_allowed(candidates: list[RecallHit], cfg: dict, reader: ReadContext | None) -> bool:
    """Authorize both the query and the selected documents at the HTTP boundary."""
    if reader is None and "allowed_scopes" not in cfg:
        # Existing single-profile endpoints were configured for unscoped recall.
        # Explicit private or ambiguous corrections still need an allowlist.
        return all(
            hit.memory_scope.scope == "global" if hit.memory_scope is not None
            else hit.kind != "active_memory"
            for hit in candidates
        )

    allowed = normalize_rerank_scopes(cfg.get("allowed_scopes", ("global",)))
    query_scopes = set()
    if reader is not None:
        for scope, identity in (("project", reader.project_id), ("agent", reader.agent_id),
                                ("session", reader.session_id)):
            if identity:
                query_scopes.add(scope)
    return (query_scopes or {"global"}).issubset(allowed) and all(
        hit.memory_scope is not None and hit.memory_scope.scope in allowed for hit in candidates
    )


def _extra_injection_passage(
    ranked: list[RecallHit], limit: int, passage: RecallHit,
) -> RecallHit | None:
    """Offer one vector-qualified passage from the post-guard order to the formatter."""
    score = passage.rerank_score
    if score is None or passage.matched_span is None:
        return None  # No provider result (including RRF fallback) or no complete chunk.
    position = next((i for i, hit in enumerate(ranked, 1) if hit is passage), None)
    if position is None or position <= limit:
        return None
    if position > limit + _INJECTION_PASSAGE_LOOKAHEAD:
        decision = "outside_window"
    elif not _INJECTION_PASSAGE_MIN_RERANK_SCORE <= score <= 1.0:
        decision = "score_out_of_range"
    elif any(h.kind == "active_memory" and h.matched_span is not None for h in ranked[:limit]):
        decision = "passage_in_top_k"
    else:
        decision = "consider_for_budget"
    logger.debug(
        "explicit memory injection source_id=%s rank=%d rerank_score=%.4f decision=%s",
        passage.source_id, position, score, decision,
    )
    return passage if decision == "consider_for_budget" else None


def _rerank(
    query,
    hits,
    top_n=20,
    rerank_cfg=None,
    *,
    deadline=None,
    on_input=None,
    on_result=None,
    on_window=None,
    window_builder=None,
    candidates: list[RecallHit] | None = None,
):
    """Re-rank a bounded candidate list via cross-encoder.

    ``hits`` remains the original RRF order for fallback on skips or errors.
    Optional callbacks expose the prepared input candidates and validated
    provider ``(index, score)`` results for diagnostics; observer failures are
    swallowed and the normal ranking/fallback contract is unchanged.
    """
    if not hits or not rerank_cfg or not rerank_cfg.get("endpoint"):
        return hits
    deadline = coerce_deadline(deadline)
    if deadline is not None:
        deadline.check(context="rerank")
    # 2026-09-02 P1.3.1 resilience: 受控 RRF 回退 (controlled budget skip).
    # 仅当 deadline 已 set, 剩余预算 > 0, 但小于 rerank_cfg['min_remaining_s'] 时,
    # 跳过本次 remote rerank 并直接返回入参 hits — 不改分数 / 顺序, 不抛 PDE, 不发起 HTTP.
    # deadline=None / 已耗尽 / 剩余充足 的路径语义不变 (前者照常调 remote,
    # 后者由上面的 deadline.check 抛 PDE). 缺省 1.5s 与外部 8.0s join timeout
    # 之间的间隙一致. 这是 rerank skip, 不是 PASS.
    if deadline is not None:
        try:
            _min_remaining = float(rerank_cfg.get("min_remaining_s", 1.5))
        except (TypeError, ValueError):
            _min_remaining = 1.5
        if _min_remaining <= 0:
            _min_remaining = 1.5
        _remaining = deadline.remaining()
        if 0 < _remaining < _min_remaining:
            logger.info(
                "rerank skip (budget): remaining=%.3fs < min_remaining_s=%.3fs, returning RRF order",
                _remaining, _min_remaining,
            )
            return hits
    cfg = dict(rerank_cfg or {})
    if deadline is not None:
        try:
            configured_timeout = float(cfg.get("timeout", 30))
        except (TypeError, ValueError):
            configured_timeout = 30.0
        cfg["timeout"] = max(0.001, min(configured_timeout, deadline.remaining()))
    shortlist = candidates if candidates is not None else (hits[:top_n] if top_n else hits)
    if not shortlist:
        return hits
    try:
        from .rerank import rerank as _rerank_api
        # 2026-08-08: rerank 输入用全文 (content 优先), 不再截 200 字 —
        # rerank 只看 200 字会导致长文档相关性误判 (主体被忽略)
        raw_docs = [(h.content or h.content_preview or h.title) for h in shortlist]
        documents = []
        for position, (cand, full_doc) in enumerate(zip(shortlist, raw_docs), start=1):
            full_str = str(full_doc or "")
            if callable(window_builder):
                win = window_builder(full_str, query, max_chars=2000)
                doc_text = win.text[:2000]
                full_len = win.full_len
                clipped = win.clipped
                span = (win.start, win.end)
                strategy = win.strategy
            else:
                doc_text = full_str[:2000]
                full_len = len(full_str)
                clipped = full_len > 2000
                span = (0, len(doc_text))
                strategy = "head_2000" if clipped else "full"
            documents.append(doc_text)
            if callable(on_window):
                try:
                    on_window(position, cand, full_len, len(doc_text), clipped, span, strategy)
                except Exception:
                    pass
        if callable(on_input):
            for position, candidate in enumerate(shortlist, start=1):
                try:
                    on_input(position, candidate)
                except Exception:
                    pass
        if callable(on_result):
            try:
                _api_parameters = inspect.signature(_rerank_api).parameters
                _accepts_result_observer = (
                    "on_result" in _api_parameters
                    and _api_parameters["on_result"].kind is not inspect.Parameter.POSITIONAL_ONLY
                ) or any(
                    parameter.kind is inspect.Parameter.VAR_KEYWORD
                    for parameter in _api_parameters.values()
                )
            except (TypeError, ValueError):
                _accepts_result_observer = False
            if _accepts_result_observer:
                scores = _rerank_api(query, documents, cfg, on_result=on_result)
            else:
                scores = _rerank_api(query, documents, cfg)
        else:
            scores = _rerank_api(query, documents, cfg)
        if deadline is not None:
            deadline.check(context="rerank result")
        if scores is None:
            return hits
        if len(scores) != len(shortlist):
            logger.warning("rerank returned %d scores for %d candidates, fallback to RRF", len(scores), len(shortlist))
            return hits
        for h, s in zip(shortlist, scores):
            try:
                h.cosine = h.rerank_score = float(s)
            except (TypeError, ValueError):
                pass
        # P0-B4 deterministic-ordering: the provider can return exactly equal
        # scores, and the sort key was score-only, so the tie order used to
        # inherit the caller's collection order for ties.  The canonical
        # (kind, source_id) identity decides only exact ties; the primary
        # cosine ordering is unchanged.
        reranked = sorted(shortlist, key=lambda h: (-h.cosine, _stable_identity_key(h)))
        if candidates is not None:
            admitted_ids = {h.source_id for h in shortlist}
            reranked.extend(h for h in hits if h.source_id not in admitted_ids)
        elif top_n and len(hits) > top_n:
            reranked.extend(hits[top_n:])
        return reranked
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        if deadline is not None and deadline.is_exceeded():
            raise PrefetchDeadlineExceeded(
                "prefetch internal deadline exceeded during rerank",
                deadline=deadline,
                context="rerank",
            ) from e
        logger.warning("rerank failed, fallback to RRF order: %s", _safe_err(e)[:200])
        return hits

def _fetch_facts(source_ids, pg, include_superseded=False):
    """Batch-fetch topic entries for card hits from topic_entries."""
    if not source_ids or pg is None:
        return {}
    result = {}
    try:
        with _lease_pg_connection(pg) as conn:
            if not conn:
                return {}
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT topic_id, id, question, answer, timestamp "
                    "FROM topic_entries WHERE topic_id = ANY(%s) "
                    "ORDER BY topic_id, timestamp DESC NULLS LAST",
                    (source_ids,),
                )
                for row in cur.fetchall():
                    sid = row[0]
                    question = row[2] or ""
                    answer = row[3] or ""
                    fact_text = f"Q: {question}\nA: {answer}" if answer else question
                    result.setdefault(sid, []).append({
                        "id": row[1],
                        "fact_text": fact_text,
                        "confidence": 1.0,
                        "created_at": row[4].isoformat() if hasattr(row[4], "isoformat") else row[4],
                    })
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        logger.warning("_fetch_facts: query failed: %s", _safe_err(e)[:200])
        return {}
    return result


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


# 2026-10-08 P0-B3: additive QA-keyword candidate *tail quota* T.
# Existing per-term head cap C is unchanged (first C eligible rows by id ASC);
# T extends it with at most T further eligible rows (ranks C+1..C+T, id ASC).
# The result is a strict superset of the pre-P0-B3 admission set — no head row
# is ever evicted or reordered, and T=0 is byte-identical to the old output.
#
# Default 3 is derived ONLY from the deterministic synthetic B3 sweep; the
# production corpus-wide frequency/rank distribution is NOT calibrated, so the
# value is configurable/provisional. Explicit 0 disables it; a negative or
# malformed value falls back to the default (never coerced through truthiness).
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


def _qa_scope_where_clause(
    cursor,
    read_context: ReadContext | None = None,
) -> tuple[str, tuple[Any, ...]]:
    """Return ``(where_clause, params)`` applying ``qa_scope_sql_filter`` when scope columns exist."""
    if has_table_scope_columns(cursor, "qa_pairs"):
        scope_sql, scope_params = qa_scope_sql_filter(read_context)
        if scope_sql:
            return f" WHERE {scope_sql}", tuple(scope_params)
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
):
    """Fetch only missing/stale QA snapshot rows while holding a DB cursor.

    Returns ``("hit", cache, None, None)`` without issuing SQL when the versioned
    snapshot is already warm, or ``("wait", cache, None, in_flight)`` without
    issuing SQL when another leader is already refreshing this scope slot so
    Lease 1 releases its ``PgPool`` connection immediately. Otherwise claims
    leadership, fetches delta or full raw rows, and returns them for
    connection-free Python preparation.
    """
    scope_key = read_context_cache_key(read_context)
    cache = _qa_snapshot_cache_for_pool(
        pool, version, preserve_on_mismatch=True, scope_key=scope_key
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
        has_scope = has_table_scope_columns(cursor, "qa_pairs")
        scope_sql, scope_params = (
            qa_scope_sql_filter(read_context) if has_scope else ("", ())
        )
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
        _wait_for_snapshot_in_flight(handle, bound=bound, context="qa_snapshot_load wait")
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
            delta_prepped, delta_scan, delta_by_id = _prep_qa_snapshot_rows(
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
            new_rows, new_scan_rows, new_by_id = _prep_qa_snapshot_rows(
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
    raw_fetch = _qa_snapshot_fetch_raw(
        pool,
        cursor,
        version,
        deadline=deadline,
        read_context=read_context,
    )
    try:
        return _qa_snapshot_build_from_raw(
            version,
            raw_fetch,
            deadline=deadline,
            read_context=read_context,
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
        use_split = _qa_snapshot_load is _DEFAULT_QA_SNAPSHOT_LOAD
        with _lease_pg_connection(pg, deadline=bound) as conn:
            if not conn:
                return False
            with conn.cursor() as cur:
                scope_where, scope_params = _qa_scope_where_clause(cur, read_context)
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
                    )
                else:
                    snap = _qa_snapshot_load(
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
        )
        return bool(snap is not None and snap.get("rows") is not None)
    except PrefetchDeadlineExceeded:
        raise
    except Exception as exc:
        logger.debug("warm_qa_snapshot skipped (%s)", _safe_err(exc)[:120])
        return False
    finally:
        _release_snapshot_in_flight(raw_fetch)


def warm_topic_snapshot(pg, config, *, deadline=None) -> bool:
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
        use_split = _topic_snapshot_load is _DEFAULT_TOPIC_SNAPSHOT_LOAD
        with _lease_pg_connection(pg, deadline=bound) as conn:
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
                        pool, cur, version, deadline=bound
                    )
                else:
                    snap = _topic_snapshot_load(pg, pool, cur, version, config)
                    return bool(snap is not None and snap.get("rows") is not None)
        snap = _topic_snapshot_build_from_raw(version, raw_fetch, deadline=bound)
        return bool(snap is not None and snap.get("rows") is not None)
    except PrefetchDeadlineExceeded:
        raise
    except Exception as exc:
        logger.debug("warm_topic_snapshot skipped (%s)", _safe_err(exc)[:120])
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
    cap = max(1, int(max_scopes if max_scopes is not None else _QA_SNAPSHOT_MAX_SCOPES))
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
    Automaton = _import_ahocorasick()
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
            for _i, (rid, is_elig, qa_low) in enumerate(scan_rows):
                if bound is not None and _QA_SNAPSHOT_SCAN_CHECK_EVERY and (
                    _i % _QA_SNAPSHOT_SCAN_CHECK_EVERY == 0
                ):
                    bound.check(context="qa_snapshot_lookup automaton scan")
                try:
                    seen = {idx for _end, idx in auto_iter(qa_low)}
                except Exception:
                    _r = rows[_i]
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
            for _i, (rid, _ts, _q, _a, sess, q_low, a_low) in enumerate(rows):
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
    for _i, (rid, is_elig, qa_low) in enumerate(scan_rows):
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
                        new_elig = list(prev_elig)
                        delta_rows = scan_rows[scanned_len:]
                        for _di, (rid, is_elig, qa_low) in enumerate(delta_rows):
                            if bound is not None and _QA_SNAPSHOT_SCAN_CHECK_EVERY and (
                                _di % _QA_SNAPSHOT_SCAN_CHECK_EVERY == 0
                            ):
                                bound.check(context="qa_snapshot_lookup scan")
                            if tl in qa_low:
                                new_freq += 1
                                if is_elig and len(new_elig) < cap_limit:
                                    new_elig.append(rid)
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
    tail = _clamp_qa_tail_quota(tail_quota)
    rows_by_term = []
    admitted_rids: set[int] = set()
    for idx, ids in enumerate(eligible_per_term):
        ids_sorted = ids if ids_sorted_flag else sorted(ids)  # id ASC, mirror ORDER BY id ASC in SQL
        freq = frequencies[term_lower[idx]]
        if freq <= 3:
            cap = max(int(rare_limit), 1)
        else:
            if freq:
                cap = max(int(per_term_limit), min(freq, int(freq_limit)))
            else:
                cap = max(int(per_term_limit), 1)
        # 2026-10-08 P0-B3: head cap C + bounded tail T, contiguous id ASC.
        # T=0 -> ids_sorted[:cap] (byte-identical to the pre-P0-B3 slice).
        admitted = cap + tail
        chosen_ids = ids_sorted[:admitted]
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


def _topic_snapshot_fetch_raw(pool, cursor, version, *, deadline=None):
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
            cur.execute(
                "SELECT topic_id, title, summary, body, keywords FROM topics "
                "WHERE status='active'"
            )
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


def _topic_snapshot_build_from_raw(version, fetch_result, *, deadline=None):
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
        _wait_for_snapshot_in_flight(handle, bound=bound, context="topic_snapshot_load wait")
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
            prepped.append((
                tid,
                title,
                summary,
                body,
                title.lower(),
                summary.lower(),
                body.lower(),
                [k.lower() for k in kw_list],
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


def _topic_snapshot_load(pg, pool, cursor, version, config=None, *, deadline=None):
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
    raw_fetch = _topic_snapshot_fetch_raw(pool, cursor, version, deadline=deadline)
    try:
        return _topic_snapshot_build_from_raw(version, raw_fetch, deadline=deadline)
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
            rare_rows[idx].append((tid, row[1], row[2], row[3]))
            if len(rare_rows[idx]) >= cap:
                break
    return main_rows, rare_rows


def _qa_legacy_keyword_lookup(
    cursor,
    term,
    limit,
    *,
    tail_quota=0,
    scope_clause: str = "",
    scope_params: tuple[Any, ...] = (),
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
    head = max(int(limit or 0), 0)
    tail = _clamp_qa_tail_quota(tail_quota)
    scope_and = f"AND {scope_clause} " if scope_clause else ""
    cursor.execute(
        "SELECT id, timestamp, question, answer FROM qa_pairs "
        "WHERE (question ILIKE %s OR answer ILIKE %s) "
        "AND answer IS NOT NULL "
        "AND session_id NOT LIKE '%%.trajectory%%' "
        f"{scope_and}"
        "ORDER BY id ASC LIMIT %s",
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
                   row_number() OVER (PARTITION BY m.ord ORDER BY m.id ASC) AS rn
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
        ORDER BY t.ord, r.id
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
        _clamp_qa_tail_quota(tail_quota),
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


def _combined_topic_rare_keyword_lookup(cursor, terms: list[str], limit: int) -> list[tuple]:
    """Return the old per-term topic rare rows in one ordered SQL call."""
    if not terms:
        return []
    values_sql = ",".join("(%s, %s)" for _ in terms)
    sql = f"""
        WITH term_list(ord, term) AS (VALUES {values_sql})
        SELECT t.ord, r.topic_id, r.title, r.summary, r.body
        FROM term_list AS t
        CROSS JOIN LATERAL (
            SELECT topic_id, title, summary, body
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
    cursor.execute(sql, params)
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
) -> tuple[dict[str, int], list[list[tuple]]]:
    """Run independent term chunks on independent pool leases.

    This is deliberately reserved for the measured long-query shape.  Each
    chunk is independent, and the caller must prove that the pool has one
    spare connection beyond the worker set; callers invoke it before their
    main keyword lease is acquired.

    2026-10-08 P0-B3: ``tail_quota`` is forwarded unchanged into each chunk's
    ``_combined_qa_keyword_lookup`` so every term admits its head + tail.
    """
    worker_count = max(2, min(int(workers), len(terms)))
    chunk_count = worker_count + 1 if worker_count >= 3 and len(terms) >= 4 else worker_count
    chunks = tuple(
        terms[index * len(terms) // chunk_count : (index + 1) * len(terms) // chunk_count]
        for index in range(chunk_count)
    )

    def run_chunk(chunk: list[str]):
        with _lease_pg_connection(pg) as conn:
            if conn is None:
                raise RuntimeError("parallel QA lookup could not acquire a connection")
            with conn.cursor() as cur:
                return _combined_qa_keyword_lookup(
                    cur,
                    chunk,
                    rare_limit=rare_limit,
                    per_term_limit=per_term_limit,
                    freq_limit=freq_limit,
                    tail_quota=tail_quota,
                )

    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="v3-qa") as executor:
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
    if not _qa_parallel_allowed(pool, terms):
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
    tail_quota = _resolve_qa_tail_quota(config)

    version = None
    try:
        with _lease_pg_connection(pg) as conn:
            if conn is None:
                return False
            with conn.cursor() as cur:
                if has_table_scope_columns(cur, "qa_pairs"):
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

    cache = _qa_keyword_cache_for_pool(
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
                _qa_keyword_cache_lookup(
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
                _combined_qa_keyword_lookup_parallel(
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
            _qa_keyword_cache_lookup(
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
) -> tuple[dict[str, int], list[list[tuple]]]:
    """Read/fill a pool-scoped QA cache without exposing partial entries.

    2026-10-08 P0-B3: ``tail_quota`` is forwarded to both the serial and the
    parallel SQL lookup so every cache fill admits head + tail. The cache
    identity tuple carries T as its fourth element (see
    ``_qa_keyword_cache_for_pool``), so a T change invalidates cached
    head-only rows rather than serving a stale admission set.
    """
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
                missing_freq, missing_rows = _combined_qa_keyword_lookup_parallel(
                    pg,
                    missing_terms,
                    workers=parallel_workers,
                    rare_limit=rare_limit,
                    per_term_limit=per_term_limit,
                    freq_limit=freq_limit,
                    tail_quota=tail_quota,
                )
            else:
                missing_freq, missing_rows = _combined_qa_keyword_lookup(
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


# ── Long-observation derived index v1: parent/child union recall ──
# docs/LONG-OBSERVATION-INDEX.md §8. Parent candidates come from
# observation_notes.embedding; child candidates from the additive
# observation_embedding_chunks sidecar joined to the parent. A child hit maps
# to the FULL parent content; candidates group by (observation_id,
# observation_version) with score=max(parent/child cosine). The sidecar table
# is optional: absent → parent-only legacy path (migration-first safe).
_OBSERVATION_CHILD_LIMIT_FACTOR = 4
_OBSERVATION_NOTE_COSINE_FLOOR = 0.30


_OBS_EMBED_CHUNKS_CACHE_TTL_S = 30.0
_OBS_EMBED_CHUNKS_CACHE: dict[str, tuple[float, bool]] = {}
_OBS_EMBED_CHUNKS_CACHE_LOCK = threading.Lock()


def _has_observation_embedding_chunks_table(cur: Any) -> bool:
    dsn_key = str(getattr(getattr(cur, "connection", None), "dsn", "") or "")
    real_pg = _is_real_pg_cursor(cur) and bool(dsn_key)
    if real_pg:
        now = time.monotonic()
        with _OBS_EMBED_CHUNKS_CACHE_LOCK:
            cached = _OBS_EMBED_CHUNKS_CACHE.get(dsn_key)
            if cached is not None and (now - cached[0]) < _OBS_EMBED_CHUNKS_CACHE_TTL_S:
                return cached[1]
    cur.execute("SELECT to_regclass('observation_embedding_chunks')")
    present = bool((cur.fetchone() or [None])[0])
    if real_pg:
        with _OBS_EMBED_CHUNKS_CACHE_LOCK:
            _OBS_EMBED_CHUNKS_CACHE[dsn_key] = (time.monotonic(), present)
    return present


def _execute_observation_notes_query(cur: Any, emb_str: str, obs_lim: int) -> list:
    """Query newest-per-day observation_notes, using recent_days CTE on real PG."""
    if _is_real_pg_cursor(cur):
        cur.execute(
            "WITH recent_days AS ("
            " SELECT DISTINCT created_at::date AS d"
            " FROM observation_notes"
            " WHERE embedding IS NOT NULL"
            " ORDER BY d DESC LIMIT %s"
            ") "
            "SELECT DISTINCT ON (n.created_at::date) n.id, n.version, n.content, "
            " 1 - (n.embedding <=> %s::vector) AS cosine, n.created_at, n.source_qa_range "
            "FROM observation_notes n "
            "JOIN recent_days r ON n.created_at::date = r.d "
            "WHERE n.embedding IS NOT NULL "
            "ORDER BY n.created_at::date DESC, n.embedding <=> %s::vector LIMIT %s",
            (obs_lim, emb_str, emb_str, obs_lim),
        )
    else:
        cur.execute(
            "SELECT DISTINCT ON (created_at::date) id, version, content, "
            " 1 - (embedding <=> %s::vector) AS cosine, created_at, source_qa_range "
            " FROM observation_notes WHERE embedding IS NOT NULL "
            " ORDER BY created_at::date DESC, embedding <=> %s::vector LIMIT %s",
            (emb_str, emb_str, obs_lim),
        )
    return list(cur.fetchall() or [])


def _fetch_observation_child_candidates(cur, emb_str: str, limit: int) -> list:
    """Fetch sidecar child candidates; [] when the table is absent.

    Never raises: pre-migration runtimes fall back to the parent-only path.
    All SQL is parameterized (SQL-safe); source_sha256 is validated in Python
    by the merge step, never interpolated.
    """
    try:
        if not _has_observation_embedding_chunks_table(cur):
            return []
        _child_limit = max(int(limit or 0), 3) * _OBSERVATION_CHILD_LIMIT_FACTOR
        cur.execute(
            "SELECT c.observation_id, n.version, n.content, n.created_at, "
            " 1 - (c.embedding <=> %s::vector) AS cosine, "
            " c.source_sha256, c.representation_version, n.source_qa_range "
            "FROM observation_embedding_chunks c "
            "JOIN observation_notes n ON n.id = c.observation_id "
            "WHERE c.embedding IS NOT NULL AND n.embedding IS NOT NULL "
            "  AND c.observation_version = n.version "
            "ORDER BY c.embedding <=> %s::vector LIMIT %s",
            (emb_str, emb_str, _child_limit),
        )
        return list(cur.fetchall() or [])
    except Exception:
        return []


def _merge_observation_note_hits(parent_rows, child_rows, *, limit: int) -> list:
    """Group parent/child observation candidates into one hit per parent.

    Returns RecallHit list (full parent content, cosine=max lane score),
    newest-per-day, ordered by cosine desc, capped at max(limit, 3) with the
    standing 0.30 note floor applied. Child rows are eligible only when their
    source_sha256 equals the sha256 of the CURRENT parent content, their
    representation version is current, and the score is usable. Planner module
    absent → parent-only legacy merge.
    """
    import hashlib as _hashlib
    try:
        from .observation_chunks import (
            OBSERVATION_REPRESENTATION_VERSION as _OBS_VERSION,
            merge_observation_recall_hits as _merge_hits,
        )
    except Exception:
        _OBS_VERSION = None  # type: ignore[assignment]
        _merge_hits = None  # type: ignore[assignment]

    _cap = max(int(limit or 0), 3)
    _cands: list[dict] = []
    _created: dict[tuple, object] = {}
    _qa_ranges: dict[tuple, object] = {}
    for _row in parent_rows or []:
        _nid, _ver, _content, _cos = _row[0], _row[1], _row[2], _row[3]
        _ts = _row[4] if len(_row) > 4 else None
        _qrange = _row[5] if len(_row) > 5 else None
        try:
            _sim = float(_cos) if _cos is not None else float("-inf")
        except (TypeError, ValueError):
            _sim = float("-inf")
        _cands.append({
            "observation_id": _nid, "observation_version": _ver,
            "cosine": _sim, "content": _content or "", "kind": "parent",
        })
        _created.setdefault((_nid, _ver), _ts)
        if _qrange is not None:
            _qa_ranges.setdefault((_nid, _ver), _qrange)
    for _row in child_rows or []:
        try:
            _cid, _cver, _ccontent = _row[0], _row[1], _row[2]
            _cts, _ccos, _csha, _crep = _row[3], _row[4], _row[5], _row[6]
            _cqrange = _row[7] if len(_row) > 7 else None
        except (IndexError, TypeError, ValueError):
            continue
        if not (_ccontent or ""):
            continue
        if _OBS_VERSION is not None and _crep != _OBS_VERSION:
            continue
        try:
            _actual = _hashlib.sha256(
                (_ccontent or "").encode("utf-8")).hexdigest()
        except Exception:
            continue
        if not _csha or _csha != _actual:
            continue
        try:
            _csim = float(_ccos) if _ccos is not None else float("-inf")
        except (TypeError, ValueError):
            continue
        if _csim == float("-inf"):
            continue
        _cands.append({
            "observation_id": _cid, "observation_version": _cver,
            "cosine": _csim, "content": _ccontent or "", "kind": "child",
        })
        _created.setdefault((_cid, _cver), _cts)
        if _cqrange is not None:
            _qa_ranges.setdefault((_cid, _cver), _cqrange)

    if _merge_hits is not None:
        _merged = _merge_hits(_cands)
    else:  # parent-only legacy merge (group + max, no child lane)
        _groups: dict[tuple, dict] = {}
        for _c in _cands:
            if _c.get("kind") != "parent":
                continue
            _k = (_c.get("observation_id"), _c.get("observation_version"))
            _g = _groups.get(_k)
            if _g is None or _c["cosine"] > _g["cosine"]:
                _groups[_k] = {
                    "observation_id": _k[0], "observation_version": _k[1],
                    "cosine": _c["cosine"], "content": _c.get("content") or "",
                }
        _merged = sorted(
            _groups.values(),
            key=lambda _e: (-_e["cosine"], str(_e["observation_id"]),
                            str(_e["observation_version"])),
        )

    # newest-per-day (existing DISTINCT ON date semantics), then cap+floor.
    def _day(_ts) -> object:
        try:
            if _ts is None:
                return None
            if hasattr(_ts, "date") and not isinstance(_ts, str):
                return _ts.date().isoformat()
            return str(_ts)[:10]
        except Exception:
            return None

    _best: dict[object, dict] = {}
    _nos: list[dict] = []
    for _e in _merged:
        _k = (_e.get("observation_id"), _e.get("observation_version"))
        _ts = _created.get(_k)
        _d = _day(_ts)
        if _d is None:
            _nos.append(_e)
            continue
        _prev = _best.get(_d)
        if _prev is None:
            _best[_d] = _e
            continue
        _prev_kinds = set(_prev.get("source_kinds") or [])
        _new_kinds = set(_e.get("source_kinds") or [])
        if "child" in (_prev_kinds | _new_kinds):
            # A distinctive child hit must not be discarded merely because
            # a newer same-day observation has a weaker score. Preserve the
            # existing short-parent path below; long-child retrieval uses max
            # score, with timestamp only as a tie breaker.
            try:
                _prev_score = float(_prev.get("cosine", 0))
                _new_score = float(_e.get("cosine", 0))
                if _new_score > _prev_score:
                    _best[_d] = _e
                elif _new_score == _prev_score:
                    _pts = _created.get(
                        (_prev.get("observation_id"), _prev.get("observation_version")))
                    if _ts is not None and (_pts is None or _ts >= _pts):
                        _best[_d] = _e
            except (TypeError, ValueError):
                pass
            continue
        _pts = _created.get(
            (_prev.get("observation_id"), _prev.get("observation_version")))
        try:
            if _ts is not None and (_pts is None or _ts >= _pts):
                _best[_d] = _e
        except Exception:
            if _e.get("cosine", 0) > _prev.get("cosine", 0):
                _best[_d] = _e
    _daily = sorted(
        list(_best.values()),
        key=lambda _e: (-_e.get("cosine", 0), str(_e.get("observation_id")),
                        str(_e.get("observation_version"))),
    )
    _out: list = []
    # P0-B4 deterministic-ordering: this slice is a top-k cut (``_cap``), so a
    # tie on cosine used to be decided by collection order.  The secondary key
    # is the SAME canonical identity ``_daily`` above already uses for this
    # candidate family, and only decides exact ties.
    for _e in list(_daily) + sorted(
            _nos,
            key=lambda _x: (-_x.get("cosine", 0),
                            str(_x.get("observation_id")),
                            str(_x.get("observation_version"))),
    )[:max(_cap - len(_daily), 0)]:
        if len(_out) >= _cap:
            break
        try:
            _sim = float(_e.get("cosine") or 0)
        except (TypeError, ValueError):
            continue
        if _sim < _OBSERVATION_NOTE_COSINE_FLOOR:
            continue
        _ver = _e.get("observation_version")
        _full = _e.get("content") or ""
        _ts_val = _created.get((_e.get("observation_id"), _ver))
        _qrange_val = _qa_ranges.get((_e.get("observation_id"), _ver))
        _created_str = (
            _ts_val.isoformat()
            if hasattr(_ts_val, "isoformat")
            else (str(_ts_val) if _ts_val else "")
        )
        _out.append(RecallHit(
            source_id=f"note:{_ver}",
            title=f"记忆印·{_ver}",
            content_preview=(_full or "")[:500],
            content=_full,  # 2026-08-08: 全文通道 — 子行命中也回全量 parent
            category="note",
            tags=[],
            cosine=_sim,
            rrf_score=0.0,
            kind="note",
            created_at=_created_str,
            source_qa_range=_qrange_val,
        ))
    return _out


_SCOPED_INV_CACHE_TTL_S = 30.0
_SCOPED_INV_CACHE: dict[str, tuple[float, bool]] = {}
_SCOPED_INV_CACHE_LOCK = threading.Lock()


def clear_scoped_qa_invalidation_cache() -> None:
    """Clear the process-local ``_scoped_qa_invalidation_clause`` TTL cache."""
    with _SCOPED_INV_CACHE_LOCK:
        _SCOPED_INV_CACHE.clear()


def _scoped_qa_invalidation_clause(cur: Any, alias: str = "q") -> str:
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


def _search_scoped_qa_keyword(
    pg: Any,
    terms: list[str],
    read_context: ReadContext,
    limit: int,
) -> list[tuple[RecallHit, float]]:
    if pg is None or not terms:
        return []
    out: list[tuple[RecallHit, float]] = []
    with _lease_pg_connection(pg) as conn:
        if not conn:
            return out
        with conn.cursor() as cur:
            if not has_table_scope_columns(cur, "qa_pairs"):
                return out
            scope_sql, scope_params = qa_scope_sql_filter(read_context, alias="q")
            inv_sql = _scoped_qa_invalidation_clause(cur, alias="q")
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
) -> list[RecallHit]:
    if pg is None or not q_emb:
        return []
    emb_str = "[" + ",".join(str(x) for x in q_emb) + "]"
    out: list[RecallHit] = []
    with _lease_pg_connection(pg) as conn:
        if not conn:
            return out
        with conn.cursor() as cur:
            if not has_table_scope_columns(cur, "qa_pairs"):
                return out
            scope_sql, scope_params = qa_scope_sql_filter(read_context, alias="q")
            inv_sql = _scoped_qa_invalidation_clause(cur, alias="q")
            if _is_real_pg_cursor(cur):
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
                'len_le_rerank_top_n');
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
    if expanded != query:
        from .reliability.redaction import query_fingerprint

        logger.info(
            "recall_pool: query expanded: %s -> %s",
            query_fingerprint(query),
            query_fingerprint(expanded),
        )
        query = expanded

    from .tokenizer import build_query_tokens
    query_terms = build_query_tokens(query)
    if not query_terms:
        query_terms = [t.lower() for t in query.strip().split() if len(t) > 1]
    if not query_terms and query.strip():
        query_terms = [query.strip().lower()]

    cjk_bigrams = _cjk_bigrams(query)

    hits = {}
    kw_ids = set()
    vec_ids = set()
    msg_ids = set()
    eff_ids = set()
    topic_ids = set()
    yin_ids = set()
    notes_ids = set()
    _m03_topic_sup = None
    _m03_topic_sup_loaded = False

    def _get_topic_suppression():
        nonlocal _m03_topic_sup, _m03_topic_sup_loaded
        if not _m03_topic_sup_loaded:
            _m03_topic_sup = _m03_read_suppression(pg, _M03_KIND_TOPIC)
            _m03_topic_sup_loaded = True
        return _m03_topic_sup

    _shared_topic_matches: Optional[list] = None
    _total_qa = 0  # 2026-08-12 A-1: keyword 分支填充, 保送阈值归一化用 (未执行时保送走绝对下限 3)
    # 2026-08-17: include_keyword=False 时下面 keyword 分支不会执行, 但 line 664 `if _rare_bonus:`
    # 和 line 678 `if _qa_boost_sig:` 仍引用这两个名字 — 在函数级先初始化为 {} 避免 UnboundLocalError,
    # 不改任何排序语义 (空字典触发 false 分支, 等价于 keyword 路径未命中)。
    _rare_bonus = {}
    _qa_boost_sig = {}
    _delivery_boost_sig: dict[str, tuple] = {}
    _delivery_hits_raw: list[dict] = []

    # Keyword path — PG topics 表（优先）或 SQLite topic_blocks 兜底
    # Keyword + QA lanes (single combined block — both seams share the
    # `kw_ids` set + the kind discriminant on each hit).
    _probe(trace, 'lane_start', 'keyword')
    _probe(trace, 'lane_start', 'qa')
    # Explicit lane (active-memory): the legacy code reuses kw_ids/vec_ids
    # so these rows still flow through the existing RRF machinery; the probe
    # only records that the explicit reader actually returned rows.
    _probe(trace, 'lane_start', 'explicit')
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
                _am_reader = _active_memory_reader_for(pg, deadline)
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
                            _probe(trace, 'lane_finish', 'explicit', timed_out=True, reason='deadline')
                        except Exception:
                            pass
                        raise
                    except Exception as _am_kw_exc:
                        # A7 (G6B Slice B): record the degradation in the
                        # trace BEFORE the existing logger call.
                        try:
                            _probe(trace, 'error', 'lane=explicit: ' + str(_am_kw_exc)[:200])
                        except Exception:
                            pass
                        logger.debug(
                            "active-memory keyword search failed: %s",
                            _safe_err(_am_kw_exc)[:200],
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
                    _add_active_memory_to_hits(
                        _am_kw_rows, hits=hits, target_ids=kw_ids, with_cosine=False
                    )
            except PrefetchDeadlineExceeded:
                # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
                try:
                    _probe(trace, 'lane_finish', 'explicit', timed_out=True, reason='deadline')
                except Exception:
                    pass
                raise
            except Exception as _am_kw_outer:
                # A7 (G6B Slice B): record the degradation in the trace
                # BEFORE the existing logger call.
                try:
                    _probe(trace, 'error', 'lane=explicit: ' + str(_am_kw_outer)[:200])
                except Exception:
                    pass
                logger.debug(
                    "active-memory keyword seam failed: %s",
                    _safe_err(_am_kw_outer)[:200],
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

            if scoped and resolve_scoped_qa_recall(config) and _terms and _pg_is_connected(pg, deadline):
                try:
                    _sq_kw = _search_scoped_qa_keyword(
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
                    logger.debug("scoped QA keyword search failed: %s", _safe_err(_sq_kw_err)[:160])

            _pg_connected = not scoped and bool(_terms and _pg_is_connected(pg, deadline))
            # 2026-09-02 P1.3.1: snapshot serves the long-query path itself,
            # so do not reserve three QA workers for _qa_prefill_parallel_cache
            # when snapshot eligibility is met (preserves the A2 writer slot).
            _qa_snapshot_min_terms = _resolve_qa_snapshot_min_terms(config)
            _qa_snap_warm = _qa_snapshot_is_warm(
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
            if _pg_connected and not _snapshot_eligible and _qa_parallel_allowed(_pg_pool, _terms):
                _qa_prefill_parallel_cache(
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
                    _qa_tail_quota = _resolve_qa_tail_quota(config)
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
                                        _term_freq, _combined_qa_rows = _qa_keyword_cache_lookup(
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
                                    _term_freq, _combined_qa_rows = _combined_qa_keyword_lookup(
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
                                    logger.debug("词频统计失败, 稀有加权禁用: %s", _safe_err(Exception)[:80])
                        if need_topic:
                            _wheres = []
                            _params = []
                            for _t in _terms:
                                _wheres.append("(title ILIKE %s OR body ILIKE %s OR summary ILIKE %s OR EXISTS (SELECT 1 FROM unnest(keywords) kw WHERE kw ILIKE %s))")
                                _params.extend([f'%{_t}%', f'%{_t}%', f'%{_t}%', f'%{_t}%'])
                            _params.append(max(rerank_top_n or 0, limit * 3))
                            _fb_cur.execute(
                                f"SELECT topic_id, title, summary, body FROM topics "
                                f"WHERE status='active' AND ({' OR '.join(_wheres)}) LIMIT %s",
                                _params
                            )
                            for _r in _fb_cur.fetchall():
                                _kw_topics.append(_r)

                            try:
                                _topic_rare_terms = [t for t in _terms if len(t) > 3]
                                _topic_rare_batch = None
                                if _use_combined_qa and _is_real_pg_cursor(_fb_cur):
                                    try:
                                        _topic_rare_batch = _combined_topic_rare_keyword_lookup(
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
                                    _fb_cur.execute(
                                        "SELECT topic_id, title, summary, body FROM topics "
                                        "WHERE status='active' AND (title ILIKE %s OR body ILIKE %s OR summary ILIKE %s OR EXISTS (SELECT 1 FROM unnest(keywords) kw WHERE kw ILIKE %s)) LIMIT %s",
                                        [f'%{_rt}%', f'%{_rt}%', f'%{_rt}%', f'%{_rt}%', max(rerank_top_n or 0, limit * 3)]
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
                                    _legacy_rows = _qa_legacy_keyword_lookup(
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
                        with _lease_pg_connection(pg) as _pg_conn:
                            if _pg_conn:
                                _got_pg_conn = True
                                with _pg_conn.cursor() as _pg_cur:
                                    _cursor_is_real_pg = _is_real_pg_cursor(_pg_cur)
                                    try:
                                        _qa_ver_where, _qa_ver_params = _qa_scope_where_clause(_pg_cur, read_context)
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
                                        logger.debug("词频统计失败, 稀有加权禁用: %s", _safe_err(Exception)[:80])
                                    if has_table_scope_columns(_pg_cur, "qa_pairs"):
                                        _unscoped_qa_clause, _unscoped_qa_params = qa_scope_sql_filter(None)
                                    _qa_cache = (
                                        _qa_keyword_cache_for_pool(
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
                                        and _qa_snapshot_load is _DEFAULT_QA_SNAPSHOT_LOAD
                                    ):
                                        try:
                                            _qa_snapshot_raw = _qa_snapshot_fetch_raw(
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
                                            and _topic_snapshot_load is _DEFAULT_TOPIC_SNAPSHOT_LOAD
                                        ):
                                            try:
                                                _topic_snapshot_raw = _topic_snapshot_fetch_raw(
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
                                            _safe_err(_delivery_lookup_error)[:100],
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
                                    if _qa_snapshot_load is _DEFAULT_QA_SNAPSHOT_LOAD:
                                        _snapshot = _qa_snapshot_build_from_raw(
                                            _total_qa_version,
                                            _qa_snapshot_raw,
                                            deadline=deadline,
                                            read_context=read_context,
                                        )
                                    else:
                                        _snapshot = _qa_snapshot_load(
                                            pg, _pg_pool, None,
                                            _total_qa_version, config,
                                            deadline=deadline,
                                            read_context=read_context,
                                        )
                                    if _snapshot is not None:
                                        _term_freq, _combined_qa_rows = _qa_snapshot_lookup(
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
                                    if _topic_snapshot_load is _DEFAULT_TOPIC_SNAPSHOT_LOAD:
                                        _topic_snapshot_cache = _topic_snapshot_build_from_raw(
                                            _topic_version,
                                            _topic_snapshot_raw,
                                            deadline=deadline,
                                        )
                                    else:
                                        _topic_snapshot_cache = _topic_snapshot_load(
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
                                        ) = _topic_snapshot_lookup(
                                            _topic_snapshot_cache,
                                            _terms,
                                            limit=max(rerank_top_n or 0, limit * 3),
                                        )
                                    except Exception:
                                        _topic_snapshot_cache = None
                    finally:
                        _release_snapshot_in_flight(_qa_snapshot_raw)
                        _release_snapshot_in_flight(_topic_snapshot_raw)

                    if _got_pg_conn:

                        # Lease 2 (short-lived): only if snapshot was eligible
                        # but QA or topic snapshot lookup failed/returned None.
                        if _snapshot_eligible:
                            _need_qa_sql = _combined_qa_rows is None
                            _need_topic_sql = include_topic and _topic_snapshot_cache is None
                            if _need_qa_sql or _need_topic_sql:
                                with _lease_pg_connection(pg) as _fb_conn:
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
                                _qa_rows_per_term.append(_combined_qa_rows[len(_qa_rows_per_term)])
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
                        _probe(trace, 'lane_finish', 'keyword', timed_out=True, reason='deadline')
                    except Exception:
                        pass
                    raise
                except Exception as _e:
                    # A7 (G6B Slice B): record the degradation in the
                    # trace BEFORE the existing logger call.
                    try:
                        _probe(trace, 'error', 'lane=keyword: ' + str(_e)[:200])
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
                    _t_match = [t for t in _terms if len(t) > 2 and t.lower() in _t_lower]
                    _t_score = 0.5 + 0.15 * len(_t_match)
                except PrefetchDeadlineExceeded:
                    # A8 (G6B Slice B): record the lane timeout BEFORE
                    # the raise.  Inside the topic-keyword scoring block.
                    try:
                        _probe(trace, 'lane_finish', 'keyword', timed_out=True, reason='deadline')
                    except Exception:
                        pass
                    raise
                except Exception:
                    pass
                hits[_sid] = RecallHit(
                    source_id=_sid,
                    title=_r[1] or '',
                    content_preview=_full[:500],
                    content=_full,  # 2026-08-08: 全文通道
                    category='topic',
                    tags=[],
                    rrf_score=min(_t_score, 1.5),  # 2026-08-09: 上限 1.5 — 多词命中允许更高
                    kind='topic',
                    created_at='',
                )

            # 2026-08-09: QA 原文命中加入结果 (用户: 原文精确匹配就该兜住)
            # 2026-08-09: 评分按匹配词数 — 高频泛词(Melanie)命中多但每个词信息量低,
            # 稀有词(charity)命中少但信息量高; 按 query 词在原文的出现数加权,
            # 避免"Melanie"命中 100 条把"charity race"原文挤出 top20
            try:
                _qa_terms = [t for t in _terms if len(t) > 2]  # 去掉 1-2 字符泛词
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
                            if i < len(_terms) and len(_terms[i]) > 2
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
                    _probe(trace, 'lane_finish', 'qa', timed_out=True, reason='deadline')
                except Exception:
                    pass
                raise
            except Exception:
                pass
        except PrefetchDeadlineExceeded:
            # A8 (G6B Slice B): record the lane timeout BEFORE the
            # raise.  Top-level keyword block handler.
            try:
                _probe(trace, 'lane_finish', 'keyword', timed_out=True, reason='deadline')
            except Exception:
                pass
            raise
        except Exception as e:
            # A7 (G6B Slice B): record the degradation in the trace
            # BEFORE the existing logger call.  This is the keyword
            # lane's top-level except — covers the PG / SQLite /
            # scoring seams of the entire keyword block.
            try:
                _probe(trace, 'error', 'lane=keyword: ' + str(e)[:200])
            except Exception:
                pass
            logger.debug("topic keyword search failed: %s", _safe_err(e)[:100])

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
    _probe(trace, 'lane_candidates', 'keyword', _kw_kw_ids)
    _probe(trace, 'lane_candidates', 'qa', _qa_kw_ids)
    if include_keyword:
        _probe(trace, 'lane_finish', 'keyword', candidate_count=len(_kw_kw_ids))
        _probe(trace, 'lane_finish', 'qa', candidate_count=len(_qa_kw_ids))
    else:
        _probe(trace, 'lane_finish', 'keyword', skipped=True, reason='include_keyword=False')
        _probe(trace, 'lane_finish', 'qa', skipped=True, reason='include_keyword=False')

    # Vector topic path — TopicRecall 向量搜索（替代旧 card_vector）
    if _timings is not None:
        _timings["keyword_ms"] = round((time.perf_counter() - _t_kw0) * 1000.0, 2)
    if q_emb is None and q_emb_future is not None:
        q_emb, _resolved_embed_ms = q_emb_future.resolve(deadline=deadline)
        if _timings is not None:
            _timings["embed_ms"] = round(float(_resolved_embed_ms), 2)
    _t_vec0 = time.perf_counter()
    _probe(trace, 'lane_start', 'vector')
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
                                out["msg_warn"] = _safe_err(_me)[:200]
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
                                with _lease_pg_connection(pg) as _yn_conn:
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
                                                    _obs_parent_rows = _execute_observation_notes_query(
                                                        _ncur, _emb_s, _obs_lim
                                                    )
                                                    _obs_child_rows = _fetch_observation_child_candidates(_ncur, _emb_s, limit)
                                                    from .derived_suppression import (
                                                        DERIVED_KIND_OBSERVER_NOTE as _M03_KIND_OBS_NOTE,
                                                        read_suppression_cursor as _m03_read_sup_cur,
                                                        table_installed as _m03_inv_table_installed,
                                                    )
                                                    if _m03_inv_table_installed(_ncur):
                                                        _obs_sup = _m03_read_sup_cur(_ncur, _M03_KIND_OBS_NOTE)
                                                        if _m03_log_degraded(_obs_sup, "recall_pool observation_notes lane", logger):
                                                            out["obs_sup_degraded"] = True
                                                        if _obs_sup.ids:
                                                            _kept_p = []
                                                            for _pr in _obs_parent_rows:
                                                                if _pr and _pr[0] is not None and str(_pr[0]) in _obs_sup.ids:
                                                                    out["obs_drops"].append(f"note:{_pr[1]}")
                                                                    continue
                                                                _kept_p.append(_pr)
                                                            _obs_parent_rows = _kept_p
                                                            _kept_c = []
                                                            for _cr in _obs_child_rows:
                                                                if _cr and _cr[0] is not None and str(_cr[0]) in _obs_sup.ids:
                                                                    out["obs_drops"].append(f"note:{_cr[1]}")
                                                                    continue
                                                                _kept_c.append(_cr)
                                                            _obs_child_rows = _kept_c
                                                out["obs_hits"] = _merge_observation_note_hits(
                                                    _obs_parent_rows, _obs_child_rows, limit=limit
                                                )
                                            except PrefetchDeadlineExceeded:
                                                raise
                                            except Exception as _ne:
                                                out["errors"].append(("vector", _ne))
                            finally:
                                out["yin_notes_ms"] = round((time.perf_counter() - _t_bg_yn0) * 1000.0, 2)
                        return out

                    _bg_vec_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="v3-vec")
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
                        _am_reader_v = _active_memory_reader_for(pg, deadline)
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
                                    _probe(trace, 'lane_finish', 'explicit', timed_out=True, reason='deadline')
                                except Exception:
                                    pass
                                raise
                            except Exception as _am_vec_exc:
                                # A7 (G6B Slice B): record the degradation
                                # in the trace BEFORE the existing logger.
                                try:
                                    _probe(trace, 'error', 'lane=explicit: ' + str(_am_vec_exc)[:200])
                                except Exception:
                                    pass
                                logger.debug(
                                    "active-memory vector search failed: %s",
                                    _safe_err(_am_vec_exc)[:200],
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
                            _add_active_memory_to_hits(
                                _am_vec_rows,
                                hits=hits,
                                target_ids=vec_ids,
                                with_cosine=True,
                            )
                except PrefetchDeadlineExceeded:
                    # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
                    try:
                        _probe(trace, 'lane_finish', 'explicit', timed_out=True, reason='deadline')
                    except Exception:
                        pass
                    raise
                except Exception as _am_vec_outer:
                    # A7 (G6B Slice B): record the degradation in the trace
                    # BEFORE the existing logger call.
                    try:
                        _probe(trace, 'error', 'lane=explicit: ' + str(_am_vec_outer)[:200])
                    except Exception:
                        pass
                    logger.debug(
                        "active-memory vector seam failed: %s",
                        _safe_err(_am_vec_outer)[:200],
                    )
                    _am_vec_ids_for_probe = []
                    _top_explicit_passage_id = None
                # G6B Slice D (D2): the explicit lane now always finishes below,
                # outside the ``if include_card_vector:`` branch.
                _vec_mult = int((config.get("recall") or {}).get("vector_top_mult", 4)) if isinstance(config, dict) else 4
                if include_topic:
                    from .topic_recall import MATCH_THRESHOLD as _TOPIC_MATCH_THRESHOLD

                    _emb_cfg = _extract_embed(config) if config is not None else None
                    # Runtime cache when a real runtime-backed Core is passed; legacy
                    # core._topic_recall and core=None temporary fallback unchanged.
                    if deadline is None:
                        _tr = _resolve_topic_recall(core, _emb_cfg, pg)
                    else:
                        _tr = _resolve_topic_recall(core, _emb_cfg, pg, deadline=deadline)
                    _card_top_k = max(rerank_top_n or 0, limit * _vec_mult)
                    _topic_top_k = max(rerank_top_n or 0, limit * 2)
                    _topic_sup = _get_topic_suppression()
                    # 2026-08-17: 把上游已算好的 q_emb 透传给 TopicRecall.match,
                    # 避免长 query (>1000 字符) 因 cache key 与上游 call_embedding 不同
                    # 而再次调 provider embedding (实测多耗 0.5-1.9s). q_emb 缺失时
                    # match 仍走旧路径 (内部 call_embedding(query[:1000], ...)).
                    _shared_topic_matches = _call_topic_match(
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
                if scoped and resolve_scoped_qa_recall(config) and q_emb and pg is not None and _pg_is_connected(pg, deadline):
                    try:
                        for _hit in _search_scoped_qa_vector(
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
                        logger.debug("scoped QA vector search failed: %s", _safe_err(_sq_vec_err)[:160])

                if not scoped and q_emb and pg is not None and _pg_is_connected(pg, deadline):
                    try:
                        with _lease_pg_connection(pg) as _qa_conn:
                            if _qa_conn:
                                try:
                                    _emb_str = "[" + ",".join(str(x) for x in q_emb) + "]"
                                    with _qa_conn.cursor() as _qa_cur:
                                        _has_qa_chunks = _has_qa_embedding_chunks_table(_qa_cur)
                                        _qa_limit = max(rerank_top_n or 0, limit * _vec_mult)
                                        _per_leg_limit = max(_qa_limit * 3, 90)
                                        _qa_scope_sql = ""
                                        _qa_scope_params: tuple[Any, ...] = ()
                                        if has_table_scope_columns(_qa_cur, "qa_pairs"):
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
                                                _safe_err(_dvec_err)[:100],
                                            )
                                except PrefetchDeadlineExceeded:
                                    # A8 (G6B Slice B): record the lane
                                    # timeout BEFORE the raise.  Inside the
                                    # QA vector cursor block.
                                    try:
                                        _probe(trace, 'lane_finish', 'qa', timed_out=True, reason='deadline')
                                    except Exception:
                                        pass
                                    raise
                                except Exception:
                                    pass
                    except PrefetchDeadlineExceeded:
                        # A8 (G6B Slice B): record the lane timeout BEFORE
                        # the raise.  QA collection outer handler.
                        try:
                            _probe(trace, 'lane_finish', 'qa', timed_out=True, reason='deadline')
                        except Exception:
                            pass
                        raise
                    except Exception as _qe:
                        # A7 (G6B Slice B): record the degradation in the
                        # trace BEFORE the existing logger call.  This is
                        # the QA-collection block embedded in the vector
                        # topic path.
                        try:
                            _probe(trace, 'error', 'lane=qa: ' + str(_qe)[:200])
                        except Exception:
                            pass
                        logger.debug("QA vector recall failed: %s", str(_qe)[:100])
            except ValueError:
                raise
            except PrefetchDeadlineExceeded:
                # A8 (G6B Slice B): record the lane timeout BEFORE the raise.
                # Vector topic path top-level handler.
                try:
                    _probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
                except Exception:
                    pass
                raise
            except Exception as e:
                # A7 (G6B Slice B): record the degradation in the trace
                # BEFORE the existing logger call.  This is the vector
                # topic path's top-level except.
                try:
                    _probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
                except Exception:
                    pass
                logger.debug("vector topic recall failed: %s", _safe_err(e)[:200])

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
        _probe(trace, 'lane_candidates', 'explicit', _explicit_ids)
        if trace is not None:
            for _sid in _explicit_ids:
                _kw_rank = (_am_kw_rank_for_trace or {}).get(_sid)
                _vec_rank = (_am_vec_rank_for_trace or {}).get(_sid)
                if _kw_rank is not None:
                    _probe(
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
                    _probe(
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
                    _probe(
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
            _probe(trace, 'lane_finish', 'explicit',
                   skipped=True, reason='active_memory_paths_disabled')
        elif (not _am_kw_reader_present) and (not _am_vec_reader_present):
            # At least one seam's reader resolver ran but resolved to None.
            _probe(trace, 'lane_finish', 'explicit',
                   skipped=True, reason='no_active_memory_reader')
        else:
            _probe(trace, 'lane_finish', 'explicit',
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
                    _probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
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
                    _probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
                except Exception:
                    pass
                raise
            if _bg_vec_result is not None:
                for _err_lane, _err_exc in _bg_vec_result.get("errors") or ():
                    try:
                        _probe(trace, 'error', f'lane={_err_lane}: ' + str(_err_exc)[:200])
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
                        _probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
                    except Exception:
                        pass
                    raise
                except Exception as e:
                    # A7 (G6B Slice B): record the degradation in the trace
                    # BEFORE the existing logger call.  This is the vector
                    # message path's except — part of the vector lane family.
                    try:
                        _probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
                    except Exception:
                        pass
                    logger.warning("message vector recall failed: %s", _safe_err(e)[:200])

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
                        _probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
                    except Exception:
                        pass
                    raise
                except Exception as e:
                    # A7 (G6B Slice B): record the degradation in the trace
                    # BEFORE the existing logger call.  This is the effective
                    # pool path's except — part of the vector lane family.
                    try:
                        _probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
                    except Exception:
                        pass
                    logger.debug("effective recall failed: %s", _safe_err(e)[:100])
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
    _probe(trace, 'lane_start', 'topic')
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
                embed_cfg = _extract_embed(config) if config is not None else None
                # Runtime cache when a real runtime-backed Core is passed; legacy
                # core._topic_recall and core=None temporary fallback unchanged.
                if deadline is None:
                    topic_recaller = _resolve_topic_recall(core, embed_cfg, pg)
                else:
                    topic_recaller = _resolve_topic_recall(core, embed_cfg, pg, deadline=deadline)
                _topic_sup = _get_topic_suppression()
                # 2026-08-17: 把上游已算好的 q_emb 透传给 TopicRecall.match,
                # 避免长 query (>1000 字符) 因 cache key 与上游 call_embedding 不同
                # 而再次调 provider embedding (实测多耗 0.5-1.9s). q_emb 缺失时
                # match 仍走旧路径 (内部 call_embedding(query[:1000], ...)).
                topic_matches = _call_topic_match(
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
                _probe(trace, 'lane_finish', 'topic', timed_out=True, reason='deadline')
            except Exception:
                pass
            raise
        except Exception as e:
            # A7 (G6B Slice B): record the degradation in the trace
            # BEFORE the existing logger call.  This is the topic
            # lane's top-level except.
            try:
                _probe(trace, 'error', 'lane=topic: ' + str(e)[:200])
            except Exception:
                pass
            logger.debug("topic recall failed: %s", _safe_err(e)[:200])

    # ── Topic lane summary (sorted, mirrors topic_ids set semantics) ──
    try:
        _topic_sorted = sorted(topic_ids)
    except Exception:
        _topic_sorted = list(topic_ids)
    _probe(trace, 'lane_candidates', 'topic', _topic_sorted)
    if include_topic:
        _probe(trace, 'lane_finish', 'topic', candidate_count=len(_topic_sorted))
    else:
        _probe(trace, 'lane_finish', 'topic', skipped=True, reason='include_topic=False')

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
                _probe(trace, 'warn', 'M03 suppression_degraded=True (recall_pool observation_notes lane)')
            for _drop_sid in _bg_vec_result.get("obs_drops") or ():
                _probe(trace, 'drop', _drop_sid, 'M03_INVALIDATED', stage='suppression')
            for _obs_hit in _bg_vec_result.get("obs_hits") or ():
                _sid = _obs_hit.source_id
                notes_ids.add(_sid)
                if _sid not in hits:
                    hits[_sid] = _obs_hit
    elif (include_yin or include_notes) and pg is not None and q_emb:
        if deadline is not None:
            deadline.check(context="yin and notes path")
        try:
            with _lease_pg_connection(pg) as _yn_conn:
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
                                _probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
                            except Exception:
                                pass
                            logger.debug("yin recall failed: %s", _safe_err(e)[:200])
                    if include_notes:
                        if deadline is not None:
                            deadline.check(context="observation notes path")
                        try:
                            emb_str = "[" + ",".join(str(x) for x in q_emb) + "]"
                            _obs_lim = max(limit, 3)
                            with _yn_conn.cursor() as cur:
                                _obs_parent_rows = _execute_observation_notes_query(
                                    cur, emb_str, _obs_lim
                                )
                                _obs_child_rows = _fetch_observation_child_candidates(
                                    cur, emb_str, limit)
                                from .derived_suppression import (
                                    DERIVED_KIND_OBSERVER_NOTE as _M03_KIND_OBS_NOTE,
                                    read_suppression_cursor as _m03_read_sup_cur,
                                    table_installed as _m03_inv_table_installed,
                                )
                                if _m03_inv_table_installed(cur):
                                    _obs_sup = _m03_read_sup_cur(cur, _M03_KIND_OBS_NOTE)
                                    if _m03_log_degraded(_obs_sup, "recall_pool observation_notes lane", logger):
                                        _probe(trace, 'warn', 'M03 suppression_degraded=True (recall_pool observation_notes lane)')
                                    if _obs_sup.ids:
                                        _kept_parents = []
                                        for _pr in _obs_parent_rows:
                                            if _pr and _pr[0] is not None and str(_pr[0]) in _obs_sup.ids:
                                                _probe(trace, 'drop', f"note:{_pr[1]}", 'M03_INVALIDATED', stage='suppression')
                                                continue
                                            _kept_parents.append(_pr)
                                        _obs_parent_rows = _kept_parents
                                        _kept_children = []
                                        for _cr in _obs_child_rows:
                                            if _cr and _cr[0] is not None and str(_cr[0]) in _obs_sup.ids:
                                                _probe(trace, 'drop', f"note:{_cr[1]}", 'M03_INVALIDATED', stage='suppression')
                                                continue
                                            _kept_children.append(_cr)
                                        _obs_child_rows = _kept_children
                            for _obs_hit in _merge_observation_note_hits(
                                    _obs_parent_rows, _obs_child_rows, limit=limit):
                                _sid = _obs_hit.source_id
                                notes_ids.add(_sid)
                                if _sid not in hits:
                                    hits[_sid] = _obs_hit
                        except PrefetchDeadlineExceeded:
                            raise
                        except Exception as e:
                            try:
                                _probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
                            except Exception:
                                pass
                            logger.debug("observation_notes recall failed: %s", _safe_err(e)[:200])
        except PrefetchDeadlineExceeded:
            try:
                _probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
            except Exception:
                pass
            raise
    if _bg_vec_result is None and not q_emb and include_yin and pg is not None:
        if deadline is not None:
            deadline.check(context="yin path")
        try:
            from .yin_pool import search_yin
            embed_cfg = _extract_embed(config) if config is not None else None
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
            with _lease_pg_connection(pg) as conn:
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
                _probe(trace, 'lane_finish', 'vector', timed_out=True, reason='deadline')
            except Exception:
                pass
            raise
        except Exception as e:
            # A7 (G6B Slice B): record the degradation in the trace
            # BEFORE the existing logger call.  This is the yin
            # recall block's except — part of the vector lane family.
            try:
                _probe(trace, 'error', 'lane=vector: ' + str(e)[:200])
            except Exception:
                pass
            logger.debug("yin recall failed: %s", _safe_err(e)[:200])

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
    _probe(trace, 'lane_candidates', 'vector', _vec_union_ids)
    if (
        include_card_vector
        or include_message_vector
        or include_effective
        or include_yin
        or include_notes
    ):
        _probe(trace, 'lane_finish', 'vector', candidate_count=len(_vec_union_ids))
    else:
        _probe(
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
    _probe(trace, 'lane_candidates', 'qa', _qa_ids_for_probe, source_type='qa')
    # Overwrite the earlier kw-only qa lane_finish candidate_count so the
    # lane summary's final value reflects QA-vector hits as well.  The
    # sink's finish_lane stores the last value seen per lane, so the
    # final qa-lane candidate_count = len(combined_dedup).
    _probe(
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
    if pg_was_connected and not _pg_is_connected(pg, deadline):
        pg_fail = True
        _probe(trace, 'warn', 'pg_fail=True')

    # RRF — keyword 权重衰减至 0.5, 其他路径 1.0, topic 权重最高 2.0
    # P2: keyword 路径权重降半, 防 ILIKE 海啸淹没向量+有效池的语义信号
    # 2026-08-09: QA 原文精确命中 (kind='qa') 是强信号 — keyword 权重 1.0 (不被降半),
    # 用户明确要找的原文 (charity race) 必须排前面, 不能淹没在语义路径里
    paths_count = sum(bool(x) for x in (kw_ids, vec_ids, msg_ids, eff_ids, topic_ids, yin_ids, notes_ids))
    if paths_count == 0:
        return [], False

    KW_RRF_WEIGHT = 0.5
    VEC_RRF_WEIGHT = 1.0
    TOPIC_RRF_WEIGHT = 2.0
    QA_RRF_WEIGHT = 1.0  # 原文精确命中权重 (高于降半的 keyword, 低于 topic)

    # P0-B4 deterministic-ordering: every rank map below sorts a SET with a
    # stable sort and a score-only key, so exactly-equal scores used to inherit
    # the set's PYTHONHASHSEED-dependent iteration order — an arbitrary rank
    # that changes the RRF contribution ``w / (K + rank)``.  Each key therefore
    # ends in the canonical ``(kind, source_id)`` identity, which decides the
    # order only when the primary score is exactly equal.  All score
    # comparisons, weights and the rank arithmetic are unchanged.
    kw_rank = {sid: i + 1 for i, sid in enumerate(sorted(kw_ids, key=lambda s: (-hits[s].rrf_score, _stable_sid_key(hits, s))))} if kw_ids else {}
    qa_kw_rank = {sid: i + 1 for i, sid in enumerate(sorted([s for s in kw_ids if hits[s].kind == 'qa'],
                                                           key=lambda s: (-hits[s].rrf_score, _stable_sid_key(hits, s))))} if kw_ids else {}
    vec_rank = {sid: i + 1 for i, sid in enumerate(sorted([s for s in vec_ids if hits[s].kind != 'qa'],
                                                           key=lambda s: (-hits[s].cosine, _stable_sid_key(hits, s))))} if vec_ids else {}
    # 2026-08-12 A-2: vec_rank 排除 QA — QA 向量命中只走 qa_vec_rank 一条路径, 消除双计分
    # (之前 QA 同时参与 vec_rank(1.0) + qa_vec_rank(1.0) = 无关语义 QA 双倍虚高 0.022-0.025,
    # 把精确命中压出 top30; 归因 A 类 55.5% 的次要根因)
    # 2026-08-09: QA 向量命中单独路径 — QA 原文向量命中 (cos>=0.35) 是精确事实信号,
    # 之前 QA 只在 qa_kw_rank(1.0)+vec_rank(1.0) 混合, topic 有 topic_rank(2.0) 单独路径
    # → topic 天生多一条 2.0 路径, QA 原文永远被压出 limit (LGBTQ 查询 qa_231 cos=0.696 排 14 名)
    qa_vec_rank = {sid: i + 1 for i, sid in enumerate(sorted([s for s in vec_ids if hits[s].kind == 'qa'],
                                                            key=lambda s: (-hits[s].cosine, _stable_sid_key(hits, s))))} if vec_ids else {}
    msg_rank = {sid: i + 1 for i, sid in enumerate(sorted(msg_ids, key=lambda s: (-hits[s].cosine, _stable_sid_key(hits, s))))} if msg_ids else {}
    eff_rank = {sid: i + 1 for i, sid in enumerate(sorted(eff_ids, key=lambda s: (-hits[s].cosine, _stable_sid_key(hits, s))))} if eff_ids else {}
    topic_rank = {sid: i + 1 for i, sid in enumerate(sorted(topic_ids, key=lambda s: (-hits[s].cosine, _stable_sid_key(hits, s))))}
    yin_rank = {sid: i + 1 for i, sid in enumerate(sorted(yin_ids, key=lambda s: (-hits[s].cosine, _stable_sid_key(hits, s))))}
    notes_rank = {sid: i + 1 for i, sid in enumerate(sorted(notes_ids, key=lambda s: (-hits[s].cosine, _stable_sid_key(hits, s))))}

    paths = []
    if kw_rank:
        paths.append((kw_rank, KW_RRF_WEIGHT))
    if qa_kw_rank:
        paths.append((qa_kw_rank, QA_RRF_WEIGHT))
    if qa_vec_rank:
        paths.append((qa_vec_rank, QA_RRF_WEIGHT))
    if vec_rank:
        paths.append((vec_rank, VEC_RRF_WEIGHT))
    if msg_rank:
        paths.append((msg_rank, VEC_RRF_WEIGHT))
    if eff_rank:
        paths.append((eff_rank, VEC_RRF_WEIGHT))
    if topic_rank:
        paths.append((topic_rank, TOPIC_RRF_WEIGHT))
    if yin_rank:
        paths.append((yin_rank, VEC_RRF_WEIGHT))
    if notes_rank:
        paths.append((notes_rank, VEC_RRF_WEIGHT))

    # ── M03 (derived correction propagation): suppress invalidated topics ──
    # The single convergence point, BEFORE RRF / rerank. Only the injection
    # layer is touched: non-invalidated candidates and every rank map / score
    # computation below are unchanged, and Recall V2 is not rewritten. A sidecar
    # read failure fails OPEN (keeps injecting) but is made visible.
    _m03_sup = _get_topic_suppression()
    if _m03_log_degraded(_m03_sup, "recall_pool topic lane", logger):
        _probe(trace, 'warn', 'M03 suppression_degraded=True (recall_pool topic lane)')
    for _m03_sid in _m03_suppress_topic_hits(hits, _m03_sup):
        _probe(trace, 'drop', _m03_sid, 'M03_INVALIDATED', stage='suppression')

    if pg is not None:
        _qa_hit_ids: dict[int, str] = {}
        for _sid in list(hits.keys()):
            if isinstance(_sid, str) and _sid.startswith("qa_"):
                _num = _sid[3:]
                if _num.isdigit():
                    _qa_hit_ids[int(_num)] = _sid
        if _qa_hit_ids:
            try:
                with _lease_pg_connection(pg, deadline=deadline) as _qa_inv_conn:
                    if _qa_inv_conn is not None:
                        with _qa_inv_conn.cursor() as _qa_inv_cur:
                            _inv_table_ok = bool(_m03_sup is not None and not _m03_sup.degraded)
                            if not _inv_table_ok:
                                _qa_inv_cur.execute(
                                    "SELECT to_regclass('public.derived_memory_invalidations')"
                                )
                                _inv_reg = _qa_inv_cur.fetchone()
                                _inv_table_ok = bool(_inv_reg and _inv_reg[0])
                            if _inv_table_ok:
                                _qa_inv_cur.execute(
                                    "SELECT DISTINCT canonical_qa_id "
                                    "FROM public.derived_memory_invalidations "
                                    "WHERE canonical_qa_id = ANY(%s)",
                                    (list(_qa_hit_ids.keys()),),
                                )
                                for (_inv_qa_id,) in _qa_inv_cur.fetchall():
                                    _drop_sid = _qa_hit_ids.get(int(_inv_qa_id))
                                    if _drop_sid and _drop_sid in hits:
                                        hits.pop(_drop_sid, None)
                                        _qa_boost_sig.pop(_drop_sid, None)
                                        _delivery_boost_sig.pop(_drop_sid, None)
                                        _probe(trace, 'drop', _drop_sid, 'M03_INVALIDATED', stage='suppression')
            except PrefetchDeadlineExceeded:
                raise
            except Exception:
                pass  # fail-open consistent with M03 suppression contract

    # P0-B4-A: expose each physical RRF path and its exact additive term.
    # This distinguishes candidate admission from fusion without collapsing
    # multiple votes that share a canonical lane (e.g. topic/QA subpaths).
    # The block is guarded by ``trace is not None``; it never mutates recall
    # state, weights, candidates, or scores.
    if trace is not None:
        try:
            # (canonical lane, physical RRF path, rank map, weight, raw-score family)
            _lane_paths = (
                ('keyword', 'keyword', kw_rank, KW_RRF_WEIGHT, 'kw'),
                ('qa', 'qa_keyword', qa_kw_rank, QA_RRF_WEIGHT, 'kw'),
                ('qa', 'qa_vector', qa_vec_rank, QA_RRF_WEIGHT, 'vec'),
                ('vector', 'vector', vec_rank, VEC_RRF_WEIGHT, 'vec'),
                ('vector', 'message_vector', msg_rank, VEC_RRF_WEIGHT, 'vec'),
                ('vector', 'effective_vector', eff_rank, VEC_RRF_WEIGHT, 'vec'),
                ('topic', 'topic_vector', topic_rank, TOPIC_RRF_WEIGHT, 'vec'),
                ('vector', 'yin_vector', yin_rank, VEC_RRF_WEIGHT, 'vec'),
                ('vector', 'notes_vector', notes_rank, VEC_RRF_WEIGHT, 'vec'),
            )
            for _sid, _hit in hits.items():
                _probe(trace, 'candidate_kind', _sid, _hit.kind)
            for _lane_name, _path_name, _rank_map, _w, _src in _lane_paths:
                for _sid, _rank in _rank_map.items():
                    _hit = hits.get(_sid)
                    if _hit is None:
                        continue
                    try:
                        _rank_i = int(_rank)
                    except (TypeError, ValueError):
                        continue
                    # Keyword-family lanes report the pre-fusion RRF score;
                    # vector-family lanes report the cosine.  Read BEFORE the
                    # fusion loop overwrites ``hit.rrf_score``.
                    _raw = _hit.rrf_score if _src == 'kw' else _hit.cosine
                    _probe(
                        trace,
                        'lane_evidence',
                        _sid,
                        _lane_name,
                        present=True,
                        raw_rank=_rank_i,
                        raw_score=_raw,
                        rrf_contribution=float(_w) / (K + _rank_i),
                        path=_path_name,
                    )
        except Exception:
            pass

    scored = []
    for sid, hit in hits.items():
        rrf = 0.0
        for rank_map, w in paths:
            if sid in rank_map:
                rrf += w / (K + rank_map[sid])
        hit.rrf_score = round(rrf, 6)
        # Apply exponential time decay — half_life from config (P3) or default
        # 2026-08-09: 原文精确命中 (kind='qa') 跳过衰减 —
        # 关键词精确匹配 = 用户明确要找的信号, 时间衰减是语义召回(近的优先)的工具,
        # 不该惩罚"用户明确要的原文" (否则 3 年前的关键信息永远召不回)
        if hit.created_at and hit.kind != 'qa':
            try:
                cat_str = hit.created_at.replace("Z", "+00:00")
                card_time = datetime.fromisoformat(cat_str)
                if card_time.tzinfo is None:
                    card_time = card_time.replace(tzinfo=timezone.utc)
                else:
                    card_time = card_time.astimezone(timezone.utc)
                age_days = max(0, (datetime.now(timezone.utc) - card_time).days)
                decay = math.exp(-age_days / half_life)
                hit.rrf_score = round(hit.rrf_score * max(decay, 0.05), 6)
                # A2 (G6B Slice B): record the temporal half-life decay
                # in the trace when a real decay was applied.  Only emits
                # when the ``try`` succeeded (no ValueError / TypeError).
                try:
                    _probe(
                        trace,
                        'score',
                        hit.source_id,
                        'temporal',
                        hit.rrf_score,
                        operation='half_life_decay',
                        decay=round(decay, 6),
                        age_days=age_days,
                    )
                except Exception:
                    pass
            except (ValueError, TypeError):
                pass
        scored.append(hit)

    # A1 (G6B Slice B): emit a fusion (rrf) score record for every scored
    # hit BEFORE the rare-bonus block.  Guarded so a faulty sink can never
    # break retrieval — the existing `_probe` helper already swallows
    # exceptions.
    try:
        for _hit in scored:
            _probe(trace, 'score', _hit.source_id, 'fusion', _hit.rrf_score, operation='rrf')
    except Exception:
        pass

    # 2026-08-09: 稀有词精确命中后置加分 — _qa_score +2.0 只在关键词路径内排序生效,
    # RRF 排名倒数加权后贡献仅 ~0.016, 精确命中仍会被其他路径压出 top (museum 案例实测 17 名)
    # 后置加分确保"全库唯一命中"直接进结果; 幅度 0.08 (远超正常 0.01-0.05 分差, 但非霸榜级)
    # 2026-08-09 (C-3 修正): 原 0.15/0.08 与 _qa_score +2.0 叠加到 2.15 永久霸榜 — 统一为 0.08 封顶
    if _rare_bonus:
        for hit in scored:
            if hit.kind == 'qa' and hit.source_id in _rare_bonus:
                hit.rrf_score = round(hit.rrf_score + min(_rare_bonus[hit.source_id], 0.08), 6)
                # A3 (G6B Slice B): record that the rare-bonus adjustment
                # was applied to this hit's rrf_score.  Guarded so a faulty
                # sink cannot change the score path.
                try:
                    _probe(trace, 'event', hit.source_id, 'SCORED', 'rare_bonus')
                except Exception:
                    pass

    # 2026-08-12 A-1: 精确命中保送 — 极稀有(min_freq≤3) 或 ≥2 低频词共现 (词频≤库量×1%) = 强精确信号
    # 根因: RRF 倒数加权稀释精确命中 (charity race 证据 rrf=0.0169 排 30 名, limit=30 出局;
    # 无关语义 QA 双计分 0.022-0.025 反而靠前)。保送加分 0.5 (远超 0.01-0.03 普通分差),
    # 上限 2 条防霸榜+防挤占 (v2 实测: 主题词案例 children 3 条保送占 top5, 语义命中只剩 2 位);
    # 不替代 rerank, 只保证进 rerank 输入。
    # v2 收紧 (全量评测 36.4% vs 37.9% 回归, cat1 -15pt/cat3 -12pt):
    # v1 条件"min_freq≤1%"太宽 — when 类查询中等频率动词 (give/go) 单词命中也保送,
    # 3-5 条保送占满注入 top5, 语义命中全被挤 (prefetch limit=5)。v2 需极稀有或多低频共现。
    try:
        if _qa_boost_sig:
            _boost_thr = max(3, int(_total_qa * 0.01))
            _boost_sids = [
                sid for sid, (mf, lc) in _qa_boost_sig.items()
                if sid in hits and (mf <= 3 or lc >= 2)
            ]
            # P0-B4 deterministic-ordering: ``_qa_boost_sig`` is a dict keyed by
            # source_id, so ``_boost_sids[:2]`` used to inherit PYTHONHASHSEED
            # iteration order whenever two candidates tied on rrf_score and the
            # top-2 boost selection flipped between processes.  The canonical
            # (kind, source_id) identity decides only exact ties; the primary
            # rrf_score ordering — and the 0.5 boost / 2-candidate cap — is
            # unchanged.
            _boost_sids.sort(key=lambda s: (-hits[s].rrf_score, _stable_sid_key(hits, s)))
            for _sid in _boost_sids[:2]:
                for _hit in scored:
                    if _hit.kind == 'qa' and _hit.source_id == _sid:
                        _hit.rrf_score = round(_hit.rrf_score + 0.5, 6)
                        # A4 (G6B Slice B): record that the exact-QA
                        # boost (+0.5) was applied to this hit.
                        try:
                            _probe(trace, 'event', _hit.source_id, 'SCORED', 'exact_qa_boost')
                        except Exception:
                            pass
                        break
    except Exception as _qa_boost_err:
        logger.debug("exact QA boost failed: %s", _safe_err(_qa_boost_err)[:160])

    # B6 (2026-10-17): the same admission guarantee, extended to assistant
    # deliveries under the same evidence rule (rare term, or >=2 low-frequency
    # terms).  Measured failure this fixes: a natural-language query whose
    # delivery was the only row holding the answer reached fused position 12
    # (score 0.007812) against a cut of 0.021952, because eight QA rows that
    # matched only generic terms ('the'/'what'/'was') each collected two votes
    # while the delivery collected one half-weight vote.  Capped at ONE
    # delivery so the two QA guarantees above are never crowded out.
    try:
        if _delivery_boost_sig:
            _delivery_boost_sids = [
                _sid for _sid, (_mf, _lc) in _delivery_boost_sig.items()
                if _sid in hits and (_mf <= 3 or _lc >= 2)
            ]
            _delivery_boost_sids.sort(
                key=lambda _s: (-hits[_s].rrf_score, _stable_sid_key(hits, _s))
            )
            for _sid in _delivery_boost_sids[:1]:
                for _hit in scored:
                    if _hit.kind == 'assistant_delivery' and _hit.source_id == _sid:
                        _hit.rrf_score = round(_hit.rrf_score + 0.5, 6)
                        try:
                            _probe(
                                trace, 'event', _hit.source_id, 'SCORED',
                                'exact_delivery_boost',
                            )
                        except Exception:
                            pass
                        break
    except Exception as _delivery_boost_err:
        logger.debug("exact delivery boost failed: %s", _safe_err(_delivery_boost_err)[:160])

    # P0-B4-A: capture the pre-fusion union/admission order before the final
    # fused-score sort. This is not a cross-lane rank; the per-lane ranks above
    # are authoritative. Read-only; skipped entirely when no trace is attached.
    _pre_fusion_positions = None
    if trace is not None:
        _pre_fusion_positions = {}
        try:
            for _i, _h in enumerate(scored):
                _pre_fusion_positions[_h.source_id] = _i + 1
        except Exception:
            _pre_fusion_positions = {}

    # Topic V2 freshness / supersession guard (enabled by default; set false to disable).
    _tv2_guard_info = None
    if _resolve_topic_v2_mode(config):
        try:
            from .topic_v2 import (
                apply_topic_v2_ranking_guard,
                fetch_pg_superseded_qa_ids,
            )

            _pg_sup_qas: set[int] = set()
            _recalled_qids = [
                int(h.source_id[3:])
                for h in scored
                if getattr(h, "kind", "") == "qa"
                and isinstance(getattr(h, "source_id", ""), str)
                and h.source_id.startswith("qa_")
                and h.source_id[3:].isdigit()
            ]
            if _recalled_qids:
                _tv2_state_dir = None
                try:
                    _tv2_state_dir = _config._resolve_data_dir(config)
                except Exception:
                    _tv2_state_dir = None
                _pg_sup_qas = fetch_pg_superseded_qa_ids(
                    pg, _recalled_qids, state_dir=_tv2_state_dir
                )

            _tv2_guard_info = apply_topic_v2_ranking_guard(
                scored,
                query=query,
                trace=trace,
                probe_fn=_probe,
                extra_superseded_qa_ids=_pg_sup_qas,
            )
        except Exception as _tv2_exc:
            logger.debug("topic_v2 ranking guard failed (skipped): %s", _safe_err(_tv2_exc)[:120])

    # P0-B4 deterministic-ordering: ``scored`` is built by iterating the ``hits``
    # dict (insertion-ordered, but populated from several hash-ordered lanes),
    # and the sort key was score-only — so exactly-equal fused scores used to
    # resolve by whatever order the candidates happened to be collected in.
    # The canonical (kind, source_id) identity decides only exact ties; the
    # primary rrf_score ordering (and therefore rerank top-k and the final
    # limit cut) is unchanged.
    scored.sort(key=lambda x: (-x.rrf_score, _stable_identity_key(x)))

    _demoted_sids = (
        set(_tv2_guard_info.get("demoted_sids") or ())
        if isinstance(_tv2_guard_info, dict)
        else set()
    )
    if trace is not None:
        try:
            for _i, _h in enumerate(scored):
                _probe(
                    trace,
                    'fusion_position',
                    _h.source_id,
                    pre_fusion_position=_pre_fusion_positions.get(_h.source_id),
                    post_fusion_position=_i + 1,
                    fusion_score=_h.rrf_score,
                )
                _fam, _src_st, _val_st, _sc_st = hit_provenance_tuple(
                    _h, demoted_sids=_demoted_sids
                )
                _probe(
                    trace,
                    'candidate_status',
                    _h.source_id,
                    source_family=_fam,
                    source_status=_src_st,
                    validity_status=_val_st,
                    scope_status=_sc_st,
                )
        except Exception:
            pass

    # Optional rerank
    if _timings is not None:
        _timings["fusion_ms"] = round((time.perf_counter() - _t_fus0) * 1000.0, 2)
    _t_rr0 = time.perf_counter()
    ranked = scored
    wants_rerank = bool(rerank_top_n and len(ranked) > rerank_top_n and rerank_cfg)
    rerank_candidates = ranked[:rerank_top_n] if wants_rerank else []
    rerank_allowed = wants_rerank and _rerank_allowed(rerank_candidates, rerank_cfg, read_context)
    if rerank_allowed:
        _rerank_kwargs = {}
        passage = hits.get(_top_explicit_passage_id)
        # Capture the vector gate before _rerank reuses cosine for provider scores.
        strong_passage = (
            passage is not None
            and passage.kind == "active_memory"
            and _EXPLICIT_PASSAGE_RERANK_MIN_COSINE <= passage.cosine <= 1.0
        )
        if (
            resolve_m2_option(config, "m2_last_slot_rerank", True)
            and rerank_top_n > 1
            and strong_passage
            and all(h is not passage for h in rerank_candidates)
        ):
            # Give the best explicit passage one chance to compete for its
            # final position. Keep the fused ranking available for fallback.
            proposed = rerank_candidates[:-1] + [passage]
            if _rerank_allowed(proposed, rerank_cfg, read_context):
                rerank_candidates = proposed
                _rerank_kwargs["candidates"] = rerank_candidates
        if trace is not None:
            def _trace_rerank_input(position, candidate):
                _probe(
                    trace,
                    "rerank_evidence",
                    candidate.source_id,
                    input_position=position,
                )

            def _trace_rerank_result(provider_index, score):
                if type(provider_index) is not int or not 0 <= provider_index < len(rerank_candidates):
                    return
                _candidate = rerank_candidates[provider_index]
                _probe(
                    trace,
                    "rerank_evidence",
                    _candidate.source_id,
                    input_position=provider_index + 1,
                    provider_index=provider_index,
                    score=score,
                )

            def _trace_rerank_window(position, candidate, full_len, doc_len, clipped, span, strategy):
                _probe(
                    trace,
                    "rerank_window",
                    candidate.source_id,
                    doc_len=doc_len,
                    full_len=full_len,
                    clipped=clipped,
                    window_span=span,
                    strategy=strategy,
                )

            try:
                _rerank_parameters = inspect.signature(_rerank).parameters
                _supports_trace_callbacks = (
                    ("on_input" in _rerank_parameters and "on_result" in _rerank_parameters)
                    or any(
                        parameter.kind is inspect.Parameter.VAR_KEYWORD
                        for parameter in _rerank_parameters.values()
                    )
                )
            except (TypeError, ValueError):
                _supports_trace_callbacks = False
            if _supports_trace_callbacks:
                _rerank_kwargs.update(
                    on_input=_trace_rerank_input,
                    on_result=_trace_rerank_result,
                    on_window=_trace_rerank_window,
                )
        if resolve_m2_option(config, "m2_rerank_window", False):
            _rerank_kwargs["window_builder"] = build_rerank_window
        if deadline is not None:
            _rerank_kwargs["deadline"] = deadline
        ranked = _rerank(
            query,
            ranked,
            top_n=rerank_top_n,
            rerank_cfg=rerank_cfg,
            **_rerank_kwargs,
        )
        if _tv2_guard_info and _tv2_guard_info.get("demoted_sids") and not _tv2_guard_info.get("is_historical"):
            try:
                from .topic_v2 import enforce_topic_v2_post_rerank_order

                ranked = enforce_topic_v2_post_rerank_order(
                    ranked,
                    demoted_sids=_tv2_guard_info["demoted_sids"],
                    is_historical=False,
                )
            except Exception as _tv2_post_exc:
                logger.debug("topic_v2 post-rerank guard failed (skipped): %s", _safe_err(_tv2_post_exc)[:120])

        if (
            resolve_m2_option(config, "m2_extra_injection_passage", True)
            and injection_passages is not None
            and read_context is None
            and strong_passage
        ):
            extra = _extra_injection_passage(ranked, limit, passage)
            if extra is not None:
                injection_passages.append(extra)

        # A5 (G6B Slice B): when ``_rerank`` actually runs, emit a
        # RERANKED event for every hit in the reranked list.  Guarded
        # so a faulty sink cannot change the reranked order path.
        try:
            for _h in ranked:
                _probe(trace, 'event', _h.source_id, 'RERANKED')
        except Exception:
            pass

    else:
        if _meta is not None:
            _meta["rerank_skipped"] = True
        # A5 (G6B Slice B): rerank was skipped.  Emit a warn probe with
        # the SINGLE real reason — derived only from the real condition.
        # Order of the original conjunct matters: try the most specific
        # first so the recorded reason matches the boolean the caller saw.
        try:
            if not rerank_cfg:
                _skip_reason = 'no_rerank_cfg'
            elif not rerank_top_n:
                _skip_reason = 'rerank_top_n_disabled'
            elif wants_rerank:
                _skip_reason = 'scope_policy'
                logger.debug("rerank skipped by scope policy")
            else:
                # len(ranked) <= rerank_top_n
                _skip_reason = 'len_le_rerank_top_n'
            _probe(trace, 'warn', 'rerank skipped: ' + _skip_reason)
        except Exception:
            pass

    if trace is not None and resolve_m2_option(config, "m2_shadow_mode", False):
        try:
            _shadow_summary = run_shadow_comparison(
                ranked,
                query=query,
                limit=limit,
                rerank_top_n=rerank_top_n or 30,
                rerank_window=True,
                dedupe_sources=True,
                demoted_sids=_demoted_sids,
            )
            _probe(trace, "shadow_diff", "m2_shadow", _shadow_summary)
        except Exception:
            pass

    if resolve_m2_option(config, "m2_source_dedupe", False) and ranked:
        try:
            _ev_cands = []
            for _h in ranked:
                _fam, _src_st, _val_st, _sc_st = hit_provenance_tuple(
                    _h, demoted_sids=_demoted_sids
                )
                _rr = getattr(_h, "rerank_score", None)
                _ev_cands.append(
                    EvidenceCandidate(
                        source_id=_h.source_id,
                        kind=_h.kind,
                        content=str(_h.content or _h.content_preview or ""),
                        score=float(_h.rrf_score or 0.0),
                        rerank_score=float(_rr) if _rr is not None else None,
                        source_family=_fam,
                        source_status=_src_st,
                        part_key=_h.source_id,
                        validity_status=_val_st,
                        scope_status=_sc_st,
                        is_authoritative=(_h.kind in ("qa", "active_memory")),
                        payload=_h,
                    )
                )
            _sel_out = select_effective_evidence(
                _ev_cands, limit=len(_ev_cands), dedupe_sources=True, suppress_stale=False
            )
            for _dropped_cand, _drop_reason in _sel_out.dropped:
                if _drop_reason == "same_source_duplicate":
                    _probe(trace, "drop", _dropped_cand.source_id, "DUPLICATE", stage="m2_source_dedupe")
            ranked = [c.payload for c in _sel_out.selected if c.payload is not None]
        except Exception:
            pass

    final = ranked[:limit]
    if resolve_m2_option(config, "m2_bounded_complement", False) and pg is not None and final:
        try:
            _comp_cands, _ = fetch_bounded_complements(
                final,
                reader=read_context,
                provider=PgBoundedComplementProvider(pg, read_context),
                max_hops=1,
                max_complements=2,
            )
            for _cc in _comp_cands:
                _comp_hit = RecallHit(
                    source_id=_cc.source_id,
                    title=_cc.title,
                    content_preview=_cc.content[:300],
                    content=_cc.content,
                    category=_cc.kind,
                    tags=[_cc.edge_kind],
                    rrf_score=0.0,
                    kind=_cc.kind,
                    memory_scope=_cc.memory_scope,
                )
                final.append(_comp_hit)
                _probe(
                    trace,
                    "candidate_status",
                    _comp_hit.source_id,
                    source_family=_cc.source_family,
                    source_status="ok",
                    validity_status=_cc.validity_status,
                    scope_status="verified" if _cc.memory_scope is not None else "unscoped",
                )
        except Exception:
            pass
    if _timings is not None:
        _timings["rerank_ms"] = (
            round((time.perf_counter() - _t_rr0) * 1000.0, 2)
            if not (_meta and _meta.get("rerank_skipped"))
            else 0.0
        )
    # A6 (G6B Slice B): selection stage — record each hit inside the
    # final limit as ``select``, and each hit outside the limit as
    # ``drop / OUTSIDE_LIMIT / selection``.  Guarded so a faulty sink
    # cannot change the returned hits list.
    try:
        for _h in final:
            _probe(trace, 'select', _h.source_id)
    except Exception:
        pass
    # P0-B4-A: record the final 1-based position of every hit that made the
    # returned list.  A hit in ``ranked[limit:]`` has no final position and
    # is dropped OUTSIDE_LIMIT below — that is the final-limit-miss signal.
    # Read-only; skipped when no trace is attached.
    if trace is not None:
        try:
            for _i, _h in enumerate(final):
                _probe(trace, 'final_position', _h.source_id, _i + 1)
        except Exception:
            pass
    try:
        for _h in ranked[limit:]:
            _probe(trace, 'drop', _h.source_id, 'OUTSIDE_LIMIT', stage='selection')
    except Exception:
        pass

    # TKG: batch-fetch associated facts (card only)
    if pg:
        card_ids = [h.source_id for h in final if h.kind == "card"]
        if card_ids:
            try:
                facts_map = _fetch_facts(card_ids, pg)
                for h in final:
                    h.facts = facts_map.get(h.source_id, [])
            except PrefetchDeadlineExceeded:
                raise
            except Exception as e:
                logger.warning("_fetch_facts failed (skipped): %s", _safe_err(e)[:200])

    # Claim-aware Topic V2 enrichment (post-selection, preserves RRF/rerank order)
    if pg is not None and _resolve_claim_aware_topic_recall(config):
        _t_ce0 = time.perf_counter()
        try:
            from .claim_recall import enrich_topic_hits_with_claims

            enrich_topic_hits_with_claims(
                query, final, pg, deadline=deadline, read_context=read_context
            )
        except PrefetchDeadlineExceeded:
            raise
        except Exception as _ce_exc:
            logger.debug("claim_recall enrichment skipped: %s", _safe_err(_ce_exc)[:120])
        finally:
            if _timings is not None:
                _timings["claim_enrich_ms"] = round((time.perf_counter() - _t_ce0) * 1000.0, 2)

    return final, pg_fail

# -------------------------------------------------------------------------
# chain_recall -- A-path three-layer diffusion recall (v3 memory v4 plan)
#
# Design intent:
#   Path A -- effective-pool-segment (anchor) -> bei (diffusion) -> trace
#   (raw dialogue). Three-layer chained recall. Outperforms flat RRF ranking
#   by one extra semantic depth. Verified in 6/30 experiment: recall@5
#   improved over flat RRF.
#     1. query -> v3_effective ANN -> top-1 anchor
#     2. If anchor cosine >= 0.5: use query embedding to search v3_cards top-5
#        (experiment: query embedding beats anchor embedding on cards by ~8%).
#     3. For each card, use its own embedding to search v3_messages top-2.
#     4. If anchor cosine < 0.5: fallback to Path B (multi-path recall + RRF).
#     5. If PG unavailable: fallback to file keyword search.
#
# Output shape: {query, type: chain|fallback, anchor, cards, traces}
#   - type=chain    -> Path A succeeded
#   - type=fallback -> Path B (fallback), cards is B-path result
#   - type=fallback + warning=pg_unavailable -> file keyword fallback
# -------------------------------------------------------------------------

# Anchor cosine threshold -- below this, anchor is untrusted; go to Path B
_CHAIN_ANCHOR_THRESHOLD = 0.5
# Anchor count -- chain mode takes only top-1
_CHAIN_ANCHOR_TOP_N = 1
# Card count -- how many cards per anchor
_CHAIN_CARDS_TOP_N = 5
# Trace count -- how many raw dialogues per card
_CHAIN_TRACES_PER_CARD = 2


def _resolve_topic_v2_mode(config) -> bool:
    """Resolve ``prefetch.topic_v2_mode`` flag (defaults to True)."""
    if config is None:
        return True
    if isinstance(config, dict):
        return bool((config.get("prefetch") or {}).get("topic_v2_mode", True))
    pf = getattr(config, "prefetch", None)
    if pf is not None:
        return bool(getattr(pf, "topic_v2_mode", True))
    return True


def _resolve_claim_aware_topic_recall(config) -> bool:
    """Resolve ``prefetch.claim_aware_topic_recall`` flag (defaults to True)."""
    if config is None:
        return True
    if isinstance(config, dict):
        return bool((config.get("prefetch") or {}).get("claim_aware_topic_recall", True))
    pf = getattr(config, "prefetch", None)
    if pf is not None:
        return bool(getattr(pf, "claim_aware_topic_recall", True))
    return True


def _resolve_half_life(config, default: int = 30) -> int:
    """从 V3Config / dict 中解析半衰期; 缺省回落到模块默认.

    接受:
      - V3Config: ``cfg.half_life``
      - dict 半衰期: ``half_life`` (P3 命名) 或 ``time_decay.half_life_days``
      - ``None``: 用 ``default``
    """
    if config is None:
        return int(default)
    # V3Config dataclass
    if hasattr(config, "half_life") and not isinstance(config, dict):
        try:
            v = int(config.half_life)
            return v if v > 0 else int(default)
        except (TypeError, ValueError):
            return int(default)
    if isinstance(config, dict):
        v = config.get("half_life")
        if v is None:
            td = config.get("time_decay") or {}
            v = td.get("half_life_days")
        try:
            iv = int(v) if v is not None else 0
            return iv if iv > 0 else int(default)
        except (TypeError, ValueError):
            return int(default)
    return int(default)


def _trim(s, n=200):
    """Trim preview string, strip newlines"""
    if not s:
        return ""
    s = s.replace(chr(13) + chr(10), chr(10)).replace(chr(10), " ")
    return s[:n].strip()


def _chain_search_by_embedding(pg, emb, table, kind, limit, exclude_qa_ids=None):
    """Search the current chain tables and return compact vector hits.

    ``topics`` supplies the anchor/card layer and ``topic_entries`` supplies
    the QA trace layer. Retired PG tables are intentionally not dispatched.
    """
    if not pg or not emb:
        return []
    excluded_list = [int(x) for x in (exclude_qa_ids or [])]
    excluded_set = set(excluded_list)
    if table == "topics":
        # topics 是观察者链的唯一锚点/主题卡索引
        sql = (
            "SELECT topic_id, COALESCE(title, %s), "
            " LEFT(COALESCE(summary, '') || COALESCE(body, ''), 500),"
            " 1 - (embedding <=> %s::vector) AS cosine,"
            " COALESCE(body, '')"
            " FROM topics WHERE status='active' AND embedding IS NOT NULL"
            " ORDER BY embedding <=> %s::vector LIMIT %s"
        )
        sql_params = (chr(34), None, None, limit)
    elif table == "topic_entries":
        # 2026-08-06: chain traces 用 topic_entries (QA 原文 + embedding)
        if excluded_list:
            sql = (
                "SELECT topic_id, LEFT(COALESCE(question, %s), 200),"
                " LEFT(COALESCE(question, '') || ' ' || COALESCE(answer, ''), 500),"
                " 1 - (embedding <=> %s::vector) AS cosine,"
                " source_qa_id"
                " FROM topic_entries WHERE embedding IS NOT NULL"
                " AND (source_qa_id IS NULL OR NOT (source_qa_id = ANY(%s)))"
                " ORDER BY embedding <=> %s::vector LIMIT %s"
            )
            sql_params = (chr(34), None, excluded_list, None, limit + len(excluded_list))
        else:
            sql = (
                "SELECT topic_id, LEFT(COALESCE(question, %s), 200),"
                " LEFT(COALESCE(question, '') || ' ' || COALESCE(answer, ''), 500),"
                " 1 - (embedding <=> %s::vector) AS cosine,"
                " source_qa_id"
                " FROM topic_entries WHERE embedding IS NOT NULL"
                " ORDER BY embedding <=> %s::vector LIMIT %s"
            )
            sql_params = (chr(34), None, None, limit)
    else:
        return []
    emb_str = "[" + ",".join(str(x) for x in emb) + "]"
    resolved_params = tuple(emb_str if p is None else p for p in sql_params)
    try:
        with _lease_pg_connection(pg) as conn:
            if not conn:
                return []
            with conn.cursor() as cur:
                cur.execute(sql, resolved_params)
                rows = cur.fetchall()
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        logger.warning("chain_recall: %s search failed: %s", table, _safe_err(e)[:200])
        return []
    out = []
    for row in rows:
        if kind == "entry" and len(row) > 4 and row[4] is not None and excluded_set:
            try:
                if int(row[4]) in excluded_set:
                    continue
            except (TypeError, ValueError):
                pass
        # topics / topic_entries use the same compact result shape.
        item = {
            "source_id": row[0],
            "title": row[1],
            "content_preview": _trim(row[2], 300),
            "cosine": float(row[3]) if row[3] is not None else 0.0,
            "kind": kind,
        }
        if len(row) > 4:
            if kind == "topic":
                item["raw_body"] = row[4] or ""
            elif kind == "entry":
                item["source_qa_id"] = row[4]
        out.append(item)
        if len(out) >= limit:
            break
    return out


def _get_topic_embedding(pg, topic_id):
    """Fetch a topics row embedding -- used by the chain traces stage (2026-08-06)."""
    if pg is None:
        return None
    try:
        with _lease_pg_connection(pg) as conn:
            if not conn:
                return None
            with conn.cursor() as cur:
                cur.execute("SELECT embedding::text FROM topics WHERE topic_id = %s", (topic_id,))
                row = cur.fetchone()
                if not row or not row[0]:
                    return None
                emb_str = row[0].strip("[]")
                return [float(x) for x in emb_str.split(",") if x.strip()]
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        logger.debug("_get_topic_embedding(%s) failed: %s", topic_id, _safe_err(e)[:100])
        return None


def chain_recall(query, pg=None, q_emb=None,
                 anchor_threshold=_CHAIN_ANCHOR_THRESHOLD,
                 cards_top_n=_CHAIN_CARDS_TOP_N,
                 traces_per_card=_CHAIN_TRACES_PER_CARD,
                 config=None, core=None, *, deadline=None):
    """Path A three-layer diffusion recall -- segment -> bei -> trace.

    Args:
        query: user query text
        pg: PgEmbedStore instance (None triggers file fallback)
        q_emb: query embedding (None triggers file fallback)
        anchor_threshold: anchor cosine threshold; below this fallback to B
        cards_top_n: cards per anchor
        traces_per_card: raw dialogues per card
        config: 可选 V3Config / dict
        core: 可选 V3Core 实例 — 透传给 _chain_fallback_b → recall_pool,
              用于复用 core._topic_recall 守护线程预热的共享缓存,
              避免每次召回都重新加载全部 topics.

    Returns:
        dict {query, type, anchor, cards, traces, [warning], [error]}
    """
    if not query or not query.strip():
        return {"query": query or "", "type": "fallback", "error": "empty query", "cards": []}

    deadline = coerce_deadline(deadline)
    if deadline is not None:
        deadline.check(context="chain_recall")
        pg = bind_store_deadline(pg, deadline)

    # Path 1: PG + embedding available -> try Path A
    if pg and _pg_is_connected(pg, deadline) and q_emb:
        try:
            # Step 1: topics 锚点 top-1 (2026-08-06: 观察者 v2 后 topics 是唯一索引, 旧 v3_effective 退役)
            eff_hits = _chain_search_by_embedding(
                pg, q_emb, "topics", "topic", _CHAIN_ANCHOR_TOP_N
            )
            if not eff_hits:
                return _chain_fallback_b(query, pg, q_emb, reason="no anchor in v3_effective", config=config, core=core, deadline=deadline)
            anchor = eff_hits[0]
            if anchor.get("cosine", 0.0) < anchor_threshold:
                return _chain_fallback_b(
                    query, pg, q_emb,
                    reason="anchor cosine {:.3f} < {:.2f}".format(
                        anchor.get("cosine", 0.0), anchor_threshold
                    ),
                    config=config,
                    core=core,
                    deadline=deadline,
                )

            # Step 1.5: 从 anchor 解析 premise 标注的卡片 ID (e1.py 注入的 HTML 注释)
            # premise 精确匹配 = 锚定"印里明引用的卡一定召回", cosine=1.0
            anchor_content = anchor.get("content_preview", "") or ""
            premise_ids = _parse_premise_ids(anchor_content)
            premise_cards = _chain_premise_lookup(pg, premise_ids, cards_top_n, deadline=deadline) if premise_ids else []

            # Step 2: query embedding -> topics top-N (premise + vector 双路径)
            # 双路径: premise 命中的卡必在前; 向量召回填补剩余槽位.
            # 如果 premise 命中 2 张, 这 2 张排在最前, 最多 3 张由向量搜索补齐.
            # 若 premise 未命中, 行为与原来完全一致 (纯向量搜索).
            card_hits = _chain_search_by_embedding(
                pg, q_emb, "topics", "topic", cards_top_n
            )
            if premise_cards:
                existing_ids = {c["source_id"] for c in premise_cards}
                for vc in card_hits:
                    if vc["source_id"] not in existing_ids:
                        premise_cards.append(vc)
                card_hits = premise_cards[:cards_top_n]
            if not card_hits:
                return _chain_fallback_b(query, pg, q_emb, reason="no cards for anchor", config=config, core=core, deadline=deadline)

            # Step 3: per-card embedding -> topic_entries top-K (QA 原文)
            tv2_enabled = _resolve_topic_v2_mode(config)
            tv2_superseded_qa_ids: set[int] = set()
            is_hist_query = False
            if tv2_enabled:
                from .topic_v2 import (
                    is_historical_trace_query,
                    parse_topic_v2_header,
                    strip_topic_v2_header,
                )

                is_hist_query = is_historical_trace_query(query)
                anchor_meta = parse_topic_v2_header(anchor.get("raw_body") or anchor.get("content_preview") or "")
                anchor["content_preview"] = strip_topic_v2_header(anchor.get("content_preview") or "")
                if anchor_meta:
                    for _sq in anchor_meta.get("superseded_qas") or []:
                        try:
                            tv2_superseded_qa_ids.add(int(_sq))
                        except (TypeError, ValueError):
                            pass

                fresh_cards = []
                legacy_cards = []
                for card in card_hits:
                    c_meta = parse_topic_v2_header(card.get("raw_body") or card.get("content_preview") or "")
                    card["content_preview"] = strip_topic_v2_header(card.get("content_preview") or "")
                    if c_meta and int(c_meta.get("v") or 0) == 2:
                        fresh_cards.append(card)
                        for _sq in c_meta.get("superseded_qas") or []:
                            try:
                                tv2_superseded_qa_ids.add(int(_sq))
                            except (TypeError, ValueError):
                                pass
                    else:
                        legacy_cards.append(card)
                if not is_hist_query and fresh_cards and legacy_cards:
                    card_hits = fresh_cards + legacy_cards

            traces = {}
            exclude_qas = sorted(tv2_superseded_qa_ids) if (tv2_enabled and not is_hist_query and tv2_superseded_qa_ids) else None
            for card in card_hits:
                card_emb = _get_topic_embedding(pg, card["source_id"])
                if not card_emb:
                    continue
                msg_hits = _chain_search_by_embedding(
                    pg, card_emb, "topic_entries", "entry", traces_per_card, exclude_qa_ids=exclude_qas
                )
                if msg_hits:
                    traces[card["source_id"]] = msg_hits

            return {
                "query": query,
                "type": "chain",
                "anchor": {
                    "source_id": anchor["source_id"],
                    "title": anchor.get("title", ""),
                    "cosine": round(anchor.get("cosine", 0.0), 4),
                    "content_preview": anchor.get("content_preview", ""),
                },
                "cards": [
                    {
                        "source_id": c["source_id"],
                        "title": c.get("title", ""),
                        "cosine": round(c.get("cosine", 0.0), 4),
                        "content_preview": c.get("content_preview", ""),
                        "matched_by": c.get("matched_by", "vector"),
                    }
                    for c in card_hits
                ],
                "traces": traces,
            }
        except PrefetchDeadlineExceeded:
            raise
        except Exception as e:
            logger.warning("chain_recall: A path failed, fallback to B: %s", _safe_err(e)[:200])
            return _chain_fallback_b(query, pg, q_emb, reason="A path error: " + _safe_err(e)[:100], config=config, core=core, deadline=deadline)

    # Path 2: PG unavailable / no embedding -> file keyword fallback
    return _chain_fallback_file(query, pg, deadline=deadline)


def _chain_fallback_b(query, pg, q_emb, reason, config=None, core=None, *, deadline=None):
    """Path B fallback -- multi-path recall + RRF, wrapped as fallback shape

    core: 可选 V3Core 实例 — 透传给 recall_pool, 复用 _topic_recall 守护缓存.
    """
    try:
        hits, pg_fail = recall_pool(
            query=query,
            card_index=None,
            pg=pg,
            q_emb=q_emb,
            limit=10,
            pg_was_connected=_pg_is_connected(pg, deadline),
            config=config,
            core=core,
            deadline=deadline,
        )
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        return {
            "query": query,
            "type": "fallback",
            "warning": "b_path_failed",
            "error": _safe_err(e)[:200],
            "cards": [],
        }
    return {
        "query": query,
        "type": "fallback",
        "reason": reason,
        "pg_fail": pg_fail,
        "cards": [h.to_dict() for h in hits],
    }


# 文件扫描上限：兜底函数，PG 不可用时扫 file index。文件数可能几千，全扫耗时 5-6s。
# 优化：按 source_id 排序取前 FALLBACK_FILE_LIMIT 个（2000），覆盖绝大多数场景。
FALLBACK_FILE_LIMIT = 2000


def _chain_fallback_file(query, pg, *, deadline=None):
    """File keyword fallback -- when PG fully unavailable, scan file index by keyword.

    这是 prefetch 链路的最后兜底（PG 完全失败 → 降级到文件索引扫描）。
    实现：按 source_id 字典序取前 FALLBACK_FILE_LIMIT=2000 个文件，避免几千文件全扫拖死 prefetch。
    """
    try:
        from .card_store import DeepStore
        from .config import resolve_config
        from .tokenizer import build_query_tokens

        cfg = resolve_config()
        store = DeepStore(cfg)
        index = store.get_index()
        files = index.get("files", {}) if isinstance(index, dict) else {}

        query_terms = build_query_tokens(query)
        if not query_terms:
            query_terms = [t.lower() for t in query.strip().split() if len(t) > 1]
        bigrams = _cjk_bigrams(query)

        # 取前 FALLBACK_FILE_LIMIT 个文件（按 source_id 排序，稳定可复现）
        if len(files) > FALLBACK_FILE_LIMIT:
            items = sorted(files.items(), key=lambda kv: kv[0])[:FALLBACK_FILE_LIMIT]
            file_iter = dict(items).items()
        else:
            file_iter = files.items()

        scored = []
        for rel, meta in file_iter:
            if deadline is not None:
                deadline.check(context="chain file fallback")
            score = _keyword_score(rel, meta, query_terms)
            if bigrams:
                score += _cjk_bigram_score(meta, bigrams)
            if score > 0:
                scored.append({
                    "source_id": rel,
                    "title": meta.get("title", ""),
                    "category": meta.get("category", ""),
                    "content_preview": (meta.get("content_preview", "") or "")[:300],
                    "rrf_score": round(score, 4),
                    "kind": "card",
                })
        # P0-B4 deterministic-ordering: this feeds the top-10 cut below, so an exact
        # tie on the rounded score used to be decided by file iteration order.
        # The canonical (kind, source_id) identity decides only exact ties; the
        # primary score ordering is unchanged.
        scored.sort(key=lambda x: (-x["rrf_score"], x["kind"], x["source_id"]))
        scored = scored[:10]
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        return {
            "query": query,
            "type": "fallback",
            "warning": "file_keyword_failed",
            "error": _safe_err(e)[:200],
            "cards": [],
        }
    return {
        "query": query,
        "type": "fallback",
        "reason": "pg_unavailable",
        "warning": "pg_unavailable",
        "cards": scored,
    }

