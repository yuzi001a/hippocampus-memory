"""Phase 3/4 recall post-processing, reranking, and facts enrichment helpers.

Extracted from ``v3core.recall_pool`` (Stage 3 / PR 2). Patchable hooks
(``_m03_suppress_topic_hits``, ``_m03_log_degraded``, ``_rerank``,
``_rerank_allowed``, ``_extra_injection_passage``, ``_fetch_facts``,
``fetch_bounded_complements``, ``_lease_pg_connection``, ``_probe``,
``_stable_sid_key``, ``_stable_identity_key``, ``_safe_err``,
``_resolve_topic_v2_mode``, ``_resolve_claim_aware_topic_recall``, ``K``)
are resolved lazily through ``v3core.recall_pool`` (via ``hooks``) so existing
test monkeypatches continue to intercept runtime calls.
"""
from __future__ import annotations

from datetime import datetime, timezone
import inspect
import logging
import math
import re
import time
from typing import TYPE_CHECKING, Any

from . import config as _config
from ._deadline import PrefetchDeadlineExceeded, coerce_deadline
from .config_model import resolve_abstention_config, resolve_m2_option
from .evidence_selection import (
    EvidenceCandidate,
    PgBoundedComplementProvider,
    build_rerank_window,
    hit_part_key,
    hit_provenance_tuple,
    run_shadow_comparison,
    select_effective_evidence,
)
from .memory_scope import ReadContext, normalize_rerank_scopes
from .tokenizer import build_query_tokens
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
    _hooks = _resolve_hooks()
    score = passage.rerank_score
    if score is None or passage.matched_span is None:
        return None  # No provider result (including RRF fallback) or no complete chunk.
    position = next((i for i, hit in enumerate(ranked, 1) if hit is passage), None)
    if position is None or position <= limit:
        return None
    if position > limit + _hooks._INJECTION_PASSAGE_LOOKAHEAD:
        decision = "outside_window"
    elif not _hooks._INJECTION_PASSAGE_MIN_RERANK_SCORE <= score <= 1.0:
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
    _hooks = _resolve_hooks()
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
                if getattr(h, "pre_rerank_cosine", None) is None:
                    h.pre_rerank_cosine = float(h.cosine or 0.0)
                h.cosine = h.rerank_score = float(s)
            except (TypeError, ValueError):
                pass
        # P0-B4 deterministic-ordering: the provider can return exactly equal
        # scores, and the sort key was score-only, so the tie order used to
        # inherit the caller's collection order for ties.  The canonical
        # (kind, source_id) identity decides only exact ties; the primary
        # cosine ordering is unchanged.
        reranked = sorted(shortlist, key=lambda h: (-h.cosine, _hooks._stable_identity_key(h)))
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
        logger.warning("rerank failed, fallback to RRF order: %s", _hooks._safe_err(e)[:200])
        return hits

def _fetch_facts(source_ids, pg, include_superseded=False):
    """Batch-fetch topic entries for card hits from topic_entries."""
    _hooks = _resolve_hooks()
    if not source_ids or pg is None:
        return {}
    result = {}
    try:
        with _hooks._lease_pg_connection(pg) as conn:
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
        logger.warning("_fetch_facts: query failed: %s", _hooks._safe_err(e)[:200])
        return {}
    return result


def _apply_suppression_rrf_and_freshness(state: RecallRunState, *, hooks: Any = None) -> bool:
    """Phase 3: M03 suppress_topic_hits, deterministic RRF fusion, rare-term protection, and Topic V2 freshness guard."""
    _hooks = _resolve_hooks(hooks)
    query = state.query
    pg = state.pg
    config = state.config
    deadline = state.deadline
    half_life = state.half_life
    trace = state.trace
    hits = state.hits
    kw_ids = state.kw_ids
    vec_ids = state.vec_ids
    msg_ids = state.msg_ids
    eff_ids = state.eff_ids
    topic_ids = state.topic_ids
    yin_ids = state.yin_ids
    notes_ids = state.notes_ids
    _get_topic_suppression = state.get_topic_suppression
    _total_qa = state.total_qa
    _rare_bonus = state.rare_bonus
    _qa_boost_sig = state.qa_boost_sig
    _delivery_boost_sig = state.delivery_boost_sig

    # RRF — keyword 权重衰减至 0.5, 其他路径 1.0, topic 权重最高 2.0
    # P2: keyword 路径权重降半, 防 ILIKE 海啸淹没向量+有效池的语义信号
    # 2026-08-09: QA 原文精确命中 (kind='qa') 是强信号 — keyword 权重 1.0 (不被降半),
    # 用户明确要找的原文 (charity race) 必须排前面, 不能淹没在语义路径里
    paths_count = sum(bool(x) for x in (kw_ids, vec_ids, msg_ids, eff_ids, topic_ids, yin_ids, notes_ids))
    if paths_count == 0:
        return False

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
    kw_rank = {sid: i + 1 for i, sid in enumerate(sorted([s for s in kw_ids if hits[s].kind != 'qa'],
                                                         key=lambda s: (-hits[s].rrf_score, _hooks._stable_sid_key(hits, s))))} if kw_ids else {}
    qa_kw_rank = {sid: i + 1 for i, sid in enumerate(sorted([s for s in kw_ids if hits[s].kind == 'qa'],
                                                           key=lambda s: (-hits[s].rrf_score, _hooks._stable_sid_key(hits, s))))} if kw_ids else {}
    vec_rank = {sid: i + 1 for i, sid in enumerate(sorted([s for s in vec_ids if hits[s].kind != 'qa' and s not in topic_ids],
                                                           key=lambda s: (-hits[s].cosine, _hooks._stable_sid_key(hits, s))))} if vec_ids else {}
    # 2026-08-12 A-2: vec_rank 排除 QA — QA 向量命中只走 qa_vec_rank 一条路径, 消除双计分
    # (之前 QA 同时参与 vec_rank(1.0) + qa_vec_rank(1.0) = 无关语义 QA 双倍虚高 0.022-0.025,
    # 把精确命中压出 top30; 归因 A 类 55.5% 的次要根因)
    # 2026-08-09: QA 向量命中单独路径 — QA 原文向量命中 (cos>=0.35) 是精确事实信号,
    # 之前 QA 只在 qa_kw_rank(1.0)+vec_rank(1.0) 混合, topic 有 topic_rank(2.0) 单独路径
    # → topic 天生多一条 2.0 路径, QA 原文永远被压出 limit (LGBTQ 查询 qa_231 cos=0.696 排 14 名)
    qa_vec_rank = {sid: i + 1 for i, sid in enumerate(sorted([s for s in vec_ids if hits[s].kind == 'qa'],
                                                            key=lambda s: (-hits[s].cosine, _hooks._stable_sid_key(hits, s))))} if vec_ids else {}
    msg_rank = {sid: i + 1 for i, sid in enumerate(sorted(msg_ids, key=lambda s: (-hits[s].cosine, _hooks._stable_sid_key(hits, s))))} if msg_ids else {}
    eff_rank = {sid: i + 1 for i, sid in enumerate(sorted(eff_ids, key=lambda s: (-hits[s].cosine, _hooks._stable_sid_key(hits, s))))} if eff_ids else {}
    topic_rank = {sid: i + 1 for i, sid in enumerate(sorted(topic_ids, key=lambda s: (-hits[s].cosine, _hooks._stable_sid_key(hits, s))))}
    yin_rank = {sid: i + 1 for i, sid in enumerate(sorted(yin_ids, key=lambda s: (-hits[s].cosine, _hooks._stable_sid_key(hits, s))))}
    notes_rank = {sid: i + 1 for i, sid in enumerate(sorted(notes_ids, key=lambda s: (-hits[s].cosine, _hooks._stable_sid_key(hits, s))))}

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
    if _hooks._m03_log_degraded(_m03_sup, "recall_pool topic lane", logger):
        _hooks._probe(trace, 'warn', 'M03 suppression_degraded=True (recall_pool topic lane)')
    for _m03_sid in _hooks._m03_suppress_topic_hits(hits, _m03_sup):
        _hooks._probe(trace, 'drop', _m03_sid, 'M03_INVALIDATED', stage='suppression')

    if pg is not None:
        _qa_hit_ids: dict[int, str] = {}
        for _sid in list(hits.keys()):
            if isinstance(_sid, str) and _sid.startswith("qa_"):
                _num = _sid[3:]
                if _num.isdigit():
                    _qa_hit_ids[int(_num)] = _sid
        if _qa_hit_ids:
            try:
                with _hooks._lease_pg_connection(pg, deadline=deadline) as _qa_inv_conn:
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
                                        _hooks._probe(trace, 'drop', _drop_sid, 'M03_INVALIDATED', stage='suppression')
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
                _hooks._probe(trace, 'candidate_kind', _sid, _hit.kind)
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
                    _hooks._probe(
                        trace,
                        'lane_evidence',
                        _sid,
                        _lane_name,
                        present=True,
                        raw_rank=_rank_i,
                        raw_score=_raw,
                        rrf_contribution=float(_w) / (_hooks.K + _rank_i),
                        path=_path_name,
                    )
        except Exception:
            pass

    _temporal_mode = "normal"
    try:
        from .claim_recall import classify_temporal_intent as _classify_temporal_intent
        _temporal_mode = _classify_temporal_intent(query).mode
    except Exception:
        _temporal_mode = "normal"

    _now_utc = datetime.now(timezone.utc)
    scored = []
    for sid, hit in hits.items():
        rrf = 0.0
        for rank_map, w in paths:
            if sid in rank_map:
                rrf += w / (_hooks.K + rank_map[sid])
        hit.rrf_score = round(rrf, 6)
        # Intent-aware recency weighting:
        # - historical queries skip time decay so older exact-match context stays intact;
        # - latest (current-state) queries apply bounded recency weighting to QA hits
        #   ([0.70, 1.0]) and half-life decay to non-QA hits;
        # - normal / time_range queries preserve exact-match QA hits while decaying non-QA hits.
        if hit.created_at and _temporal_mode != "historical":
            if hit.kind != 'qa' or _temporal_mode == "latest":
                try:
                    cat_str = hit.created_at.replace("Z", "+00:00")
                    card_time = datetime.fromisoformat(cat_str)
                    if card_time.tzinfo is None:
                        card_time = card_time.replace(tzinfo=timezone.utc)
                    else:
                        card_time = card_time.astimezone(timezone.utc)
                    if hit.kind == 'qa':
                        age_days_f = max(0.0, (_now_utc - card_time).total_seconds() / 86400.0)
                        decay = 0.70 + 0.30 * math.exp(-age_days_f / max(float(half_life), 14.0))
                        hit.rrf_score = round(hit.rrf_score * max(decay, 0.70), 6)
                        age_days = int(age_days_f)
                    else:
                        age_days = max(0, (_now_utc - card_time).days)
                        decay = math.exp(-age_days / half_life)
                        hit.rrf_score = round(hit.rrf_score * max(decay, 0.05), 6)
                    # A2 (G6B Slice B): record the temporal half-life decay
                    # in the trace when a real decay was applied.  Only emits
                    # when the ``try`` succeeded (no ValueError / TypeError).
                    try:
                        _hooks._probe(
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
            _hooks._probe(trace, 'score', _hit.source_id, 'fusion', _hit.rrf_score, operation='rrf')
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
                    _hooks._probe(trace, 'event', hit.source_id, 'SCORED', 'rare_bonus')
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
            _boost_sids.sort(key=lambda s: (-hits[s].rrf_score, _hooks._stable_sid_key(hits, s)))
            for _sid in _boost_sids[:2]:
                for _hit in scored:
                    if _hit.kind == 'qa' and _hit.source_id == _sid:
                        _hit.rrf_score = round(_hit.rrf_score + 0.5, 6)
                        # A4 (G6B Slice B): record that the exact-QA
                        # boost (+0.5) was applied to this hit.
                        try:
                            _hooks._probe(trace, 'event', _hit.source_id, 'SCORED', 'exact_qa_boost')
                        except Exception:
                            pass
                        break
    except Exception as _qa_boost_err:
        logger.debug("exact QA boost failed: %s", _hooks._safe_err(_qa_boost_err)[:160])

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
                key=lambda _s: (-hits[_s].rrf_score, _hooks._stable_sid_key(hits, _s))
            )
            for _sid in _delivery_boost_sids[:1]:
                for _hit in scored:
                    if _hit.kind == 'assistant_delivery' and _hit.source_id == _sid:
                        _hit.rrf_score = round(_hit.rrf_score + 0.5, 6)
                        try:
                            _hooks._probe(
                                trace, 'event', _hit.source_id, 'SCORED',
                                'exact_delivery_boost',
                            )
                        except Exception:
                            pass
                        break
    except Exception as _delivery_boost_err:
        logger.debug("exact delivery boost failed: %s", _hooks._safe_err(_delivery_boost_err)[:160])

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
    if _hooks._resolve_topic_v2_mode(config):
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
                probe_fn=_hooks._probe,
                extra_superseded_qa_ids=_pg_sup_qas,
            )
        except Exception as _tv2_exc:
            logger.debug("topic_v2 ranking guard failed (skipped): %s", _hooks._safe_err(_tv2_exc)[:120])

    # P0-B4 deterministic-ordering: ``scored`` is built by iterating the ``hits``
    # dict (insertion-ordered, but populated from several hash-ordered lanes),
    # and the sort key was score-only — so exactly-equal fused scores used to
    # resolve by whatever order the candidates happened to be collected in.
    # The canonical (kind, source_id) identity decides only exact ties; the
    # primary rrf_score ordering (and therefore rerank top-k and the final
    # limit cut) is unchanged.
    scored.sort(key=lambda x: (-x.rrf_score, _hooks._stable_identity_key(x)))

    _demoted_sids = (
        set(_tv2_guard_info.get("demoted_sids") or ())
        if isinstance(_tv2_guard_info, dict)
        else set()
    )
    if trace is not None:
        try:
            for _i, _h in enumerate(scored):
                _hooks._probe(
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
                _hooks._probe(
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

    state.scored = scored
    state.demoted_sids = _demoted_sids
    state.tv2_guard_info = _tv2_guard_info
    return True


def _rerank_select_and_enrich(state: RecallRunState, *, hooks: Any = None) -> tuple[list[RecallHit], bool]:
    """Phase 4: Optional _rerank with fallback/probes, final limit selection, and claim-aware Topic V2 enrichment."""
    _hooks = _resolve_hooks(hooks)
    query = state.query
    pg = state.pg
    config = state.config
    read_context = state.read_context
    deadline = state.deadline
    rerank_top_n = state.rerank_top_n
    rerank_cfg = state.rerank_cfg
    limit = state.limit
    injection_passages = state.injection_passages
    trace = state.trace
    _meta = state.meta
    _timings = state.timings
    hits = state.hits
    scored = state.scored
    _demoted_sids = state.demoted_sids
    _tv2_guard_info = state.tv2_guard_info
    _t_fus0 = state.t_fus0
    _top_explicit_passage_id = state.top_explicit_passage_id
    pg_fail = state.pg_fail

    # Optional rerank
    if _timings is not None:
        _timings["fusion_ms"] = round((time.perf_counter() - _t_fus0) * 1000.0, 2)
    _t_rr0 = time.perf_counter()
    ranked = scored
    wants_rerank = bool(rerank_top_n and len(ranked) > 1 and rerank_cfg)
    rerank_candidates = ranked[:rerank_top_n] if wants_rerank else []
    rerank_allowed = wants_rerank and _hooks._rerank_allowed(rerank_candidates, rerank_cfg, read_context)
    if rerank_allowed:
        _rerank_kwargs = {}
        passage = hits.get(_top_explicit_passage_id)
        # Capture the vector gate before _rerank reuses cosine for provider scores.
        strong_passage = (
            passage is not None
            and passage.kind == "active_memory"
            and _hooks._EXPLICIT_PASSAGE_RERANK_MIN_COSINE <= passage.cosine <= 1.0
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
            if _hooks._rerank_allowed(proposed, rerank_cfg, read_context):
                rerank_candidates = proposed
                _rerank_kwargs["candidates"] = rerank_candidates
        if trace is not None:
            def _trace_rerank_input(position, candidate):
                _hooks._probe(
                    trace,
                    "rerank_evidence",
                    candidate.source_id,
                    input_position=position,
                )

            def _trace_rerank_result(provider_index, score):
                if type(provider_index) is not int or not 0 <= provider_index < len(rerank_candidates):
                    return
                _candidate = rerank_candidates[provider_index]
                _hooks._probe(
                    trace,
                    "rerank_evidence",
                    _candidate.source_id,
                    input_position=provider_index + 1,
                    provider_index=provider_index,
                    score=score,
                )

            def _trace_rerank_window(position, candidate, full_len, doc_len, clipped, span, strategy):
                _hooks._probe(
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
                _rerank_parameters = inspect.signature(_hooks._rerank).parameters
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
        ranked = _hooks._rerank(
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
                logger.debug("topic_v2 post-rerank guard failed (skipped): %s", _hooks._safe_err(_tv2_post_exc)[:120])

        if (
            resolve_m2_option(config, "m2_extra_injection_passage", True)
            and injection_passages is not None
            and read_context is None
            and strong_passage
        ):
            extra = _hooks._extra_injection_passage(ranked, limit, passage)
            if extra is not None:
                injection_passages.append(extra)

        # A5 (G6B Slice B): when ``_rerank`` actually runs, emit a
        # RERANKED event for every hit in the reranked list.  Guarded
        # so a faulty sink cannot change the reranked order path.
        try:
            for _h in ranked:
                _hooks._probe(trace, 'event', _h.source_id, 'RERANKED')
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
                # len(ranked) <= 1
                _skip_reason = 'len_le_1'
            _hooks._probe(trace, 'warn', 'rerank skipped: ' + _skip_reason)
        except Exception:
            pass

    _is_historical = (
        bool(_tv2_guard_info.get("is_historical"))
        if isinstance(_tv2_guard_info, dict)
        else False
    )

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
                is_historical=_is_historical,
            )
            _hooks._probe(trace, "shadow_diff", "m2_shadow", _shadow_summary)
        except Exception:
            pass

    # Capture pre-rerank vector cosine for every candidate before _rerank can overwrite h.cosine.
    for _h in ranked:
        if getattr(_h, "pre_rerank_cosine", None) is None:
            try:
                _h.pre_rerank_cosine = float(_h.cosine or 0.0)
            except (TypeError, ValueError):
                _h.pre_rerank_cosine = 0.0

    _abs_cfg = resolve_abstention_config(config)
    _abs_enabled = bool(_abs_cfg["abstention_enabled"])
    _min_rerank = float(_abs_cfg["min_rerank_score"])
    _min_rrf = float(_abs_cfg["min_rrf_score"])
    _min_vec_cos = float(_abs_cfg["min_vector_cosine"])
    _min_claim_lex = float(_abs_cfg["min_claim_lex_score"]) if _abs_enabled else 0.0

    _rerank_ran = any(getattr(_h, "rerank_score", None) is not None for _h in ranked)
    _abs_dropped_count = 0

    if resolve_m2_option(config, "m2_source_dedupe", False) and ranked:
        try:
            _ev_cands = []
            for _h in ranked:
                _fam, _src_st, _val_st, _sc_st = hit_provenance_tuple(
                    _h, demoted_sids=_demoted_sids
                )
                _rr = getattr(_h, "rerank_score", None)
                _eff_score = float(_rr) if _rr is not None else float(_h.rrf_score or 0.0)
                _ev_cands.append(
                    EvidenceCandidate(
                        source_id=_h.source_id,
                        kind=_h.kind,
                        content=str(_h.content or _h.content_preview or ""),
                        score=_eff_score,
                        rerank_score=float(_rr) if _rr is not None else None,
                        source_family=_fam,
                        source_status=_src_st,
                        part_key=hit_part_key(_h),
                        validity_status=_val_st,
                        scope_status=_sc_st,
                        is_authoritative=(_h.kind in ("qa", "active_memory")),
                        payload=_h,
                    )
                )
            _sel_out = select_effective_evidence(
                _ev_cands,
                limit=len(_ev_cands),
                dedupe_sources=True,
                suppress_stale=not _is_historical,
                abstention_enabled=_abs_enabled,
                min_rerank_score=_min_rerank,
            )
            for _dropped_cand, _drop_reason in _sel_out.dropped:
                if _drop_reason == "same_source_duplicate":
                    _hooks._probe(trace, "drop", _dropped_cand.source_id, "DUPLICATE", stage="m2_source_dedupe")
                elif _drop_reason in ("superseded", "invalidated_or_withdrawn"):
                    _hooks._probe(
                        trace,
                        "drop",
                        _dropped_cand.source_id,
                        "INVALID",
                        detail=_drop_reason,
                        stage="m2_source_dedupe",
                    )
                elif _drop_reason == "below_threshold":
                    _abs_dropped_count += 1
                    _hooks._probe(trace, "drop", _dropped_cand.source_id, "BELOW_THRESHOLD", stage="selection")
            ranked = [c.payload for c in _sel_out.selected if c.payload is not None]
        except Exception:
            pass

    if _abs_enabled and ranked:
        _surviving: list[RecallHit] = []
        for _h in ranked:
            _rr = getattr(_h, "rerank_score", None)
            _rrf = float(getattr(_h, "rrf_score", 0.0) or 0.0)
            _pre_cos_raw = getattr(_h, "pre_rerank_cosine", None)
            _pre_cos = float(_pre_cos_raw if _pre_cos_raw is not None else (getattr(_h, "cosine", 0.0) or 0.0))
            _drop_below = False
            if _rerank_ran and _rr is not None:
                if float(_rr) < _min_rerank:
                    _drop_below = True
            else:
                if _rrf < _min_rrf and _pre_cos < _min_vec_cos:
                    _drop_below = True
            if _drop_below:
                _abs_dropped_count += 1
                _hooks._probe(trace, "drop", _h.source_id, "BELOW_THRESHOLD", stage="selection")
                continue
            _surviving.append(_h)
        ranked = _surviving

    _abstained = bool(_abs_enabled and _abs_dropped_count > 0 and not ranked)
    if _meta is not None:
        _meta["abstention"] = {
            "enabled": _abs_enabled,
            "dropped_count": _abs_dropped_count,
            "surviving_count": len(ranked),
            "abstained": _abstained,
            "rerank_ran": _rerank_ran,
        }
    _hooks._probe(
        trace,
        "abstention",
        enabled=_abs_enabled,
        dropped_count=_abs_dropped_count,
        surviving_count=len(ranked),
        abstained=_abstained,
        rerank_ran=_rerank_ran,
    )

    cap = max(int(limit or 0), 0)
    final = ranked[:cap]
    if not final and injection_passages is not None:
        injection_passages.clear()

    if (
        resolve_m2_option(config, "m2_bounded_complement", False)
        and pg is not None
        and final
        and len(final) < cap
    ):
        try:
            _comp_cands, _ = _hooks.fetch_bounded_complements(
                final,
                reader=read_context,
                provider=PgBoundedComplementProvider(pg, read_context),
                max_hops=1,
                max_complements=min(2, cap - len(final)),
            )
            _comp_hits: list[RecallHit] = []
            _comp_meta_by_sid: dict[str, Any] = {}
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
                _comp_hits.append(_comp_hit)
                _comp_meta_by_sid[_cc.source_id] = _cc

            if _comp_hits:
                if (
                    _rerank_ran
                    and rerank_cfg
                    and _hooks._rerank_allowed(_comp_hits, rerank_cfg, read_context)
                ):
                    try:
                        _comp_hits = _hooks._rerank(
                            query,
                            _comp_hits,
                            top_n=len(_comp_hits),
                            rerank_cfg=rerank_cfg,
                            deadline=deadline,
                        )
                    except PrefetchDeadlineExceeded:
                        raise
                    except Exception:
                        pass

                from .tokenizer import build_query_tokens

                _raw_q_tokens = [t.lower() for t in build_query_tokens(str(query or "")) if t]
                _q_tokens = [t for t in _raw_q_tokens if any(ch.isalnum() for ch in t)]
                _ascii_token_res = {
                    t: re.compile(rf"(?<![a-z0-9_]){re.escape(t)}(?![a-z0-9_])")
                    for t in _q_tokens
                    if t.isascii() and t.isalnum()
                }
                _q_bigrams = {
                    s[i : i + 2]
                    for s in re.findall(r"[\u4e00-\u9fff]{2,}", str(query or ""))
                    for i in range(len(s) - 1)
                }
                _accepted_comps: list[RecallHit] = []
                for _ch in _comp_hits:
                    _ch_rr = getattr(_ch, "rerank_score", None)
                    if _ch_rr is not None:
                        _ch_ok = (not _abs_enabled) or (float(_ch_rr) >= _min_rerank)
                    else:
                        _ch_text = f"{_ch.title or ''} {_ch.content or ''}".lower()
                        _thits = 0
                        for _tok in _q_tokens:
                            _rx = _ascii_token_res.get(_tok)
                            if _rx is not None:
                                if _rx.search(_ch_text):
                                    _thits += 1
                            elif _tok in _ch_text:
                                _thits += 1
                        _lex = (
                            _thits / max(1, len(_q_tokens))
                            if _q_tokens
                            else 0.0
                        )
                        if _q_bigrams:
                            _c_bi = {
                                s[i : i + 2]
                                for s in re.findall(r"[\u4e00-\u9fff]{2,}", _ch_text)
                                for i in range(len(s) - 1)
                            }
                            if _c_bi:
                                _lex = max(_lex, len(_q_bigrams & _c_bi) / max(1, len(_q_bigrams)))
                        _ch.rrf_score = round(float(_lex), 6)
                        _ch_ok = (not _abs_enabled) or (
                            _lex > 0.0 and _lex >= _min_claim_lex
                        )
                    if not _ch_ok:
                        _hooks._probe(trace, "drop", _ch.source_id, "BELOW_THRESHOLD", stage="selection")
                        continue
                    _accepted_comps.append(_ch)

                _remaining_slots = max(0, cap - len(final))
                for _comp_hit in _accepted_comps[:_remaining_slots]:
                    final.append(_comp_hit)
                    _cc = _comp_meta_by_sid.get(_comp_hit.source_id)
                    if _cc is not None:
                        _hooks._probe(
                            trace,
                            "candidate_status",
                            _comp_hit.source_id,
                            source_family=_cc.source_family,
                            source_status="ok",
                            validity_status=_cc.validity_status,
                            scope_status="verified" if _cc.memory_scope is not None else "unscoped",
                        )
        except PrefetchDeadlineExceeded:
            raise
        except Exception:
            pass
    final = final[:cap]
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
            _hooks._probe(trace, 'select', _h.source_id)
    except Exception:
        pass
    # P0-B4-A: record the final 1-based position of every hit that made the
    # returned list.  A hit in ``ranked[limit:]`` has no final position and
    # is dropped OUTSIDE_LIMIT below — that is the final-limit-miss signal.
    # Read-only; skipped when no trace is attached.
    if trace is not None:
        try:
            for _i, _h in enumerate(final):
                _hooks._probe(trace, 'final_position', _h.source_id, _i + 1)
        except Exception:
            pass
    try:
        for _h in ranked[limit:]:
            _hooks._probe(trace, 'drop', _h.source_id, 'OUTSIDE_LIMIT', stage='selection')
    except Exception:
        pass

    # TKG: batch-fetch associated facts (card only)
    if pg:
        card_ids = [h.source_id for h in final if h.kind == "card"]
        if card_ids:
            try:
                facts_map = _hooks._fetch_facts(card_ids, pg)
                for h in final:
                    h.facts = facts_map.get(h.source_id, [])
            except PrefetchDeadlineExceeded:
                raise
            except Exception as e:
                logger.warning("_fetch_facts failed (skipped): %s", _hooks._safe_err(e)[:200])

    # Claim-aware Topic V2 enrichment (post-selection, preserves RRF/rerank order)
    if pg is not None and _hooks._resolve_claim_aware_topic_recall(config):
        _t_ce0 = time.perf_counter()
        try:
            from .claim_recall import enrich_topic_hits_with_claims

            enrich_topic_hits_with_claims(
                query,
                final,
                pg,
                deadline=deadline,
                read_context=read_context,
                min_lex_score=_min_claim_lex,
            )
        except PrefetchDeadlineExceeded:
            raise
        except Exception as _ce_exc:
            logger.debug("claim_recall enrichment skipped: %s", _hooks._safe_err(_ce_exc)[:120])
        finally:
            if _timings is not None:
                _timings["claim_enrich_ms"] = round((time.perf_counter() - _t_ce0) * 1000.0, 2)

    return final, pg_fail
