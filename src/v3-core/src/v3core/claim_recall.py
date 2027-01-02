"""Claim-aware structured topic recall (v4.9.0).

When a topic hit is selected by ``recall_pool`` or ``TopicRecall``, this
module fetches its ``status = 'active'`` claims from ``public.topic_claims``
(plus supporting ``qa_id`` lineage from ``public.topic_claim_evidence``),
ranks the claims most relevant to the query, and formats a crisp,
high-density structured block instead of a blind body truncation.

All PG reads are fail-open (missing tables / connection errors return
untouched topic hits) while strictly propagating ``PrefetchDeadlineExceeded``.
"""
from __future__ import annotations

import contextlib
import logging
import re
from datetime import datetime
from typing import Any, Sequence

from ._deadline import (
    DeadlinePoolView,
    PrefetchDeadlineExceeded,
    bind_store_deadline,
    coerce_deadline,
)
from .memory_scope import (
    ReadContext,
    _is_real_pg_cursor,
    has_table_scope_columns,
    limits_recall,
    qa_scope_sql_filter,
)
from .revision_guard import is_misstatement_reason
from .temporal_intent import (
    TemporalIntent,
    _TEMPORAL_QUERY_RE,
    _claim_sort_dt,
    _parse_iso_dt,
    classify_temporal_intent,
)
from .tokenizer import build_query_tokens, cjk_bigrams, filter_stopwords, has_cjk

logger = logging.getLogger("v3core.claim_recall")

_KIND_PRIORITY: dict[str, float] = {
    "decision": 0.12,
    "rule": 0.12,
    "preference": 0.10,
    "fact": 0.06,
    "status": 0.05,
}


@contextlib.contextmanager
def _pg_conn(pg: Any, *, deadline: Any = None):
    if pg is None:
        yield None
        return
    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="claim_recall.pg_conn")
        pg = bind_store_deadline(pg, bound)
    pool = getattr(pg, "pool", None)
    target = pool if (pool is not None and hasattr(pool, "lease")) else pg
    if hasattr(target, "lease") and callable(getattr(target, "lease")):
        raw_target = target
        if bound is not None and not isinstance(target, DeadlinePoolView):
            target = DeadlinePoolView(target, bound)
        try:
            lease_obj = target.lease()
        except TypeError:
            if target is not raw_target:
                if bound is not None:
                    bound.check(context="claim_recall.pg_conn")
                lease_obj = raw_target.lease()
            else:
                raise
        if hasattr(lease_obj, "__enter__") and hasattr(lease_obj, "__exit__"):
            with lease_obj as entered:
                yield getattr(entered, "connection", entered)
            return
        try:
            yield getattr(lease_obj, "connection", lease_obj)
        finally:
            close_fn = getattr(lease_obj, "close", None)
            if callable(close_fn):
                close_fn()
        return
    if hasattr(target, "cursor") and callable(getattr(target, "cursor")):
        yield target
        return
    yield None


def _cjk_bigrams(text: str) -> set[str]:
    return set(cjk_bigrams(text, include_single_char=False))


def _compile_claim_term_matchers(q_terms: Sequence[str]) -> list[tuple[str, re.Pattern[str] | None]]:
    """Compile CJK substring / ASCII word-boundary matchers for claim lexical scoring."""
    matchers: list[tuple[str, re.Pattern[str] | None]] = []
    for raw in q_terms:
        t = (raw or "").strip().lower()
        if not t:
            continue
        if has_cjk(t):
            matchers.append((t, None))
        else:
            pat = re.compile(r"(?<![a-z0-9_])" + re.escape(t) + r"(?![a-z0-9_])")
            matchers.append((t, pat))
    return matchers


def _count_claim_term_hits(
    matchers: Sequence[tuple[str, re.Pattern[str] | None]],
    low_text: str,
) -> int:
    hits = 0
    for term, pat in matchers:
        if pat is None:
            if term in low_text:
                hits += 1
        elif pat.search(low_text) is not None:
            hits += 1
    return hits


def fetch_claims_for_topics(
    pg: Any,
    topic_ids: Sequence[str],
    *,
    include_superseded: bool = False,
    max_claims_per_topic: int = 25,
    max_superseded_per_topic: int = 8,
    deadline: Any = None,
    read_context: ReadContext | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch active (and optionally superseded) claims + QA evidence for topics.

    When ``limits_recall(read_context)`` is active, enforces fail-closed scope
    isolation by INNER JOINing ``public.topic_claim_evidence`` to scoped
    ``public.qa_pairs`` rows; claims without verified in-scope supporting QA
    evidence are excluded.
    """
    tids = [str(t).strip() for t in (topic_ids or ()) if str(t).strip()]
    if not tids or pg is None:
        return {}

    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="claim_recall.fetch_claims")

    scoped = limits_recall(read_context)
    scope_sql = ""
    scope_params: tuple[Any, ...] = ()
    if scoped:
        scope_sql, scope_params = qa_scope_sql_filter(read_context, alias="q")
        if scope_sql == "FALSE":
            return {}

    per_topic_cap = max(1, int(max_claims_per_topic))
    sup_cap = max(1, int(max_superseded_per_topic))
    allowed_statuses = ("active", "superseded") if include_superseded else ("active",)
    try:
        with _pg_conn(pg, deadline=bound) as conn:
            if conn is None:
                return {}
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT to_regclass('public.topic_claims'), "
                    "to_regclass('public.topic_claim_evidence')"
                )
                reg = cur.fetchone()
                if not reg or reg[0] is None:
                    return {}
                has_evidence = reg[1] is not None

                if scoped:
                    # Fail-closed: scoped claim recall requires topic_claim_evidence
                    # and qa_pairs scope columns on real PostgreSQL.
                    if not has_evidence:
                        return {}
                    if _is_real_pg_cursor(cur) and not has_table_scope_columns(cur, "qa_pairs"):
                        return {}
                    if include_superseded:
                        cur.execute(
                            "SELECT c.claim_id, c.topic_id, c.claim_text, "
                            "COALESCE(c.kind, 'fact'), COALESCE(c.status, 'active'), "
                            "c.effective_at, c.updated_at, "
                            "COALESCE(c.replaced_by_claim_id, ''), "
                            "COALESCE(c.supersede_reason, ''), "
                            "c.superseded_at, "
                            "COALESCE(array_agg(DISTINCT e.qa_id) "
                            "  FILTER (WHERE e.qa_id IS NOT NULL), ARRAY[]::bigint[]) "
                            "FROM public.topic_claims c "
                            "INNER JOIN public.topic_claim_evidence e "
                            "  ON e.claim_id = c.claim_id AND e.relation = 'supports' "
                            "INNER JOIN public.qa_pairs q "
                            f"  ON q.id = e.qa_id AND ({scope_sql}) "
                            "WHERE c.topic_id = ANY(%s) AND c.status = ANY(%s) AND c.kind <> 'candidate' "
                            "GROUP BY c.claim_id, c.topic_id, c.claim_text, c.kind, "
                            "  c.status, c.effective_at, c.updated_at, "
                            "  c.replaced_by_claim_id, c.supersede_reason, c.superseded_at "
                            "ORDER BY c.topic_id ASC, c.effective_at DESC NULLS LAST, "
                            "  c.updated_at DESC NULLS LAST, c.claim_id ASC",
                            (*scope_params, tids, list(allowed_statuses)),
                        )
                    else:
                        cur.execute(
                            "SELECT c.claim_id, c.topic_id, c.claim_text, "
                            "COALESCE(c.kind, 'fact'), COALESCE(c.status, 'active'), "
                            "c.effective_at, c.updated_at, "
                            "COALESCE(array_agg(DISTINCT e.qa_id) "
                            "  FILTER (WHERE e.qa_id IS NOT NULL), ARRAY[]::bigint[]) "
                            "FROM public.topic_claims c "
                            "INNER JOIN public.topic_claim_evidence e "
                            "  ON e.claim_id = c.claim_id AND e.relation = 'supports' "
                            "INNER JOIN public.qa_pairs q "
                            f"  ON q.id = e.qa_id AND ({scope_sql}) "
                            "WHERE c.topic_id = ANY(%s) AND c.status = 'active' AND c.kind <> 'candidate' "
                            "GROUP BY c.claim_id, c.topic_id, c.claim_text, c.kind, "
                            "  c.status, c.effective_at, c.updated_at "
                            "ORDER BY c.topic_id ASC, c.effective_at DESC NULLS LAST, "
                            "  c.updated_at DESC NULLS LAST, c.claim_id ASC",
                            (*scope_params, tids),
                        )
                elif include_superseded:
                    if has_evidence:
                        cur.execute(
                            "SELECT c.claim_id, c.topic_id, c.claim_text, "
                            "COALESCE(c.kind, 'fact'), COALESCE(c.status, 'active'), "
                            "c.effective_at, c.updated_at, "
                            "COALESCE(c.replaced_by_claim_id, ''), "
                            "COALESCE(c.supersede_reason, ''), "
                            "c.superseded_at, "
                            "COALESCE(array_agg(DISTINCT e.qa_id) "
                            "  FILTER (WHERE e.qa_id IS NOT NULL), ARRAY[]::bigint[]) "
                            "FROM public.topic_claims c "
                            "LEFT JOIN public.topic_claim_evidence e "
                            "  ON e.claim_id = c.claim_id AND e.relation = 'supports' "
                            "WHERE c.topic_id = ANY(%s) AND c.status = ANY(%s) AND c.kind <> 'candidate' "
                            "GROUP BY c.claim_id, c.topic_id, c.claim_text, c.kind, "
                            "  c.status, c.effective_at, c.updated_at, "
                            "  c.replaced_by_claim_id, c.supersede_reason, c.superseded_at "
                            "ORDER BY c.topic_id ASC, c.effective_at DESC NULLS LAST, "
                            "  c.updated_at DESC NULLS LAST, c.claim_id ASC",
                            (tids, list(allowed_statuses)),
                        )
                    else:
                        cur.execute(
                            "SELECT c.claim_id, c.topic_id, c.claim_text, "
                            "COALESCE(c.kind, 'fact'), COALESCE(c.status, 'active'), "
                            "c.effective_at, c.updated_at, "
                            "COALESCE(c.replaced_by_claim_id, ''), "
                            "COALESCE(c.supersede_reason, ''), "
                            "c.superseded_at, "
                            "ARRAY[]::bigint[] "
                            "FROM public.topic_claims c "
                            "WHERE c.topic_id = ANY(%s) AND c.status = ANY(%s) AND c.kind <> 'candidate' "
                            "ORDER BY c.topic_id ASC, c.effective_at DESC NULLS LAST, "
                            "  c.updated_at DESC NULLS LAST, c.claim_id ASC",
                            (tids, list(allowed_statuses)),
                        )
                else:
                    if has_evidence:
                        cur.execute(
                            "SELECT c.claim_id, c.topic_id, c.claim_text, "
                            "COALESCE(c.kind, 'fact'), COALESCE(c.status, 'active'), "
                            "c.effective_at, c.updated_at, "
                            "COALESCE(array_agg(DISTINCT e.qa_id) "
                            "  FILTER (WHERE e.qa_id IS NOT NULL), ARRAY[]::bigint[]) "
                            "FROM public.topic_claims c "
                            "LEFT JOIN public.topic_claim_evidence e "
                            "  ON e.claim_id = c.claim_id AND e.relation = 'supports' "
                            "WHERE c.topic_id = ANY(%s) AND c.status = 'active' AND c.kind <> 'candidate' "
                            "GROUP BY c.claim_id, c.topic_id, c.claim_text, c.kind, "
                            "  c.status, c.effective_at, c.updated_at "
                            "ORDER BY c.topic_id ASC, c.effective_at DESC NULLS LAST, "
                            "  c.updated_at DESC NULLS LAST, c.claim_id ASC",
                            (tids,),
                        )
                    else:
                        cur.execute(
                            "SELECT c.claim_id, c.topic_id, c.claim_text, "
                            "COALESCE(c.kind, 'fact'), COALESCE(c.status, 'active'), "
                            "c.effective_at, c.updated_at, ARRAY[]::bigint[] "
                            "FROM public.topic_claims c "
                            "WHERE c.topic_id = ANY(%s) AND c.status = 'active' AND c.kind <> 'candidate' "
                            "ORDER BY c.topic_id ASC, c.effective_at DESC NULLS LAST, "
                            "  c.updated_at DESC NULLS LAST, c.claim_id ASC",
                            (tids,),
                        )
                rows = cur.fetchall() or []
    except PrefetchDeadlineExceeded:
        raise
    except Exception as exc:
        logger.debug("claim_recall fetch failed (fail-open): %s", str(exc)[:120])
        return {}

    grouped: dict[str, list[dict[str, Any]]] = {}
    counts: dict[str, list[int]] = {}
    for row in rows:
        if len(row) >= 11:
            cid, tid, text, kind, status, eff_at, upd_at, rep_by, sup_reason, sup_at, qa_ids = row[:11]
        else:
            cid, tid, text, kind, status, eff_at, upd_at, qa_ids = row[:8]
            rep_by, sup_reason, sup_at = "", "", None
        st = str(status or "").lower()
        if st not in allowed_statuses or str(kind or "").casefold() == "candidate":
            continue
        tkey = str(tid or "")
        c_pair = counts.setdefault(tkey, [0, 0])
        if st == "active":
            if c_pair[0] >= per_topic_cap:
                continue
            c_pair[0] += 1
        else:
            if c_pair[1] >= sup_cap:
                continue
            c_pair[1] += 1
        ev_list: list[int] = []
        for q in (qa_ids or ()):
            try:
                ev_list.append(int(q))
            except (TypeError, ValueError):
                continue
        if scoped and not ev_list:
            continue
        eff_str = eff_at.isoformat() if hasattr(eff_at, "isoformat") else (str(eff_at) if eff_at else None)
        upd_str = upd_at.isoformat() if hasattr(upd_at, "isoformat") else (str(upd_at) if upd_at else "")
        sup_str = sup_at.isoformat() if hasattr(sup_at, "isoformat") else (str(sup_at) if sup_at else None)
        bucket = grouped.setdefault(tkey, [])
        bucket.append(
            {
                "claim_id": str(cid),
                "topic_id": tkey,
                "claim_text": str(text or ""),
                "kind": str(kind or "fact"),
                "status": st,
                "effective_at": eff_str,
                "updated_at": upd_str,
                "replaced_by_claim_id": str(rep_by or ""),
                "supersede_reason": str(sup_reason or ""),
                "superseded_at": sup_str,
                "evidence_qa_ids": sorted(set(ev_list)),
            }
        )
    return grouped


def fetch_active_claims_for_topics(
    pg: Any,
    topic_ids: Sequence[str],
    *,
    max_claims_per_topic: int = 25,
    deadline: Any = None,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch active claims and supporting QA IDs for a batch of topic IDs."""
    return fetch_claims_for_topics(
        pg,
        topic_ids,
        include_superseded=False,
        max_claims_per_topic=max_claims_per_topic,
        deadline=deadline,
    )


DEFAULT_MIN_CLAIM_LEX_SCORE = 0.05


def select_relevant_claims(
    query: str,
    claims: Sequence[dict[str, Any]],
    *,
    max_claims: int = 5,
    max_chars: int = 900,
    temporal_intent: TemporalIntent | None = None,
    now: datetime | None = None,
    min_lex_score: float = DEFAULT_MIN_CLAIM_LEX_SCORE,
) -> list[dict[str, Any]]:
    """Rank and select top active claims relevant to ``query`` within char budget."""
    active = [c for c in (claims or ()) if str(c.get("status") or "active").lower() == "active"
              and str(c.get("kind") or "").lower() != "candidate"]
    if not active:
        return []

    q_str = str(query or "").strip()
    raw_terms = filter_stopwords([t.lower() for t in build_query_tokens(q_str) if t])
    if not raw_terms and q_str:
        raw_terms = filter_stopwords([t.lower() for t in q_str.split() if len(t) >= 2])
    q_terms = [t for t in raw_terms if any(ch.isalnum() for ch in t)]
    q_matchers = _compile_claim_term_matchers(q_terms)
    q_bigrams = _cjk_bigrams(q_str)
    lex_floor = max(0.0, float(min_lex_score))
    if lex_floor > 0.0 and not q_terms and not q_bigrams:
        return []
    is_temporal = bool(_TEMPORAL_QUERY_RE.search(q_str))
    intent = temporal_intent or classify_temporal_intent(q_str, now=now)
    if intent.mode in ("time_range", "historical"):
        active = [c for c in active if str(c.get("kind") or "").lower() != "legacy_seed"]
        if not active:
            return []

    win_from = _parse_iso_dt(intent.from_ts) if intent.mode == "time_range" else None
    win_to = _parse_iso_dt(intent.to_ts) if intent.mode == "time_range" else None

    recency_rank_by_cid: dict[str, float] = {}
    if intent.mode == "latest" and len(active) > 1:
        ordered = sorted(
            active,
            key=lambda c: (
                _claim_sort_dt(c, "effective_at", "updated_at"),
                str(c.get("claim_id") or ""),
            ),
            reverse=True,
        )
        # Re-break exact timestamp ties by claim_id ascending for determinism.
        ordered.sort(key=lambda c: str(c.get("claim_id") or ""))
        ordered.sort(key=lambda c: _claim_sort_dt(c, "effective_at", "updated_at"), reverse=True)
        denom = max(1, len(ordered) - 1)
        for idx, c in enumerate(ordered):
            cid_k = str(c.get("claim_id") or id(c))
            recency_rank_by_cid[cid_k] = round(0.24 * (1.0 - idx / denom), 4)

    has_query_tokens = bool(q_terms or q_bigrams)
    scored: list[tuple[int, float, datetime, str, dict[str, Any]]] = []
    hist_fallback: list[tuple[int, float, datetime, str, dict[str, Any]]] = []
    for c in active:
        text = str(c.get("claim_text") or "").strip()
        if not text:
            continue
        low = text.lower()
        term_hits = _count_claim_term_hits(q_matchers, low)
        lex_score = (term_hits / max(1, len(q_matchers))) if q_matchers else 0.0
        if q_bigrams:
            c_bi = _cjk_bigrams(text)
            if c_bi:
                bi_hits = len(q_bigrams & c_bi)
                lex_score = max(lex_score, bi_hits / max(1, len(q_bigrams)))

        if lex_floor > 0.0 and (lex_score <= 0.0 or lex_score < lex_floor):
            continue

        ev_count = len(c.get("evidence_qa_ids") or ())
        ev_bonus = min(0.25, 0.08 * ev_count)
        eff_at = c.get("effective_at")
        eff_bonus = (0.18 if is_temporal else 0.05) if eff_at else 0.0
        kind_bonus = _KIND_PRIORITY.get(str(c.get("kind") or "fact").lower(), 0.0)

        intent_bonus = 0.0
        in_window = 0
        if intent.mode == "latest":
            cid_k = str(c.get("claim_id") or id(c))
            intent_bonus = recency_rank_by_cid.get(cid_k, 0.12 if (eff_at or c.get("updated_at")) else 0.0)
        elif intent.mode == "time_range" and win_from is not None and win_to is not None:
            eff_dt = _parse_iso_dt(eff_at)
            if eff_dt is not None:
                if win_from <= eff_dt <= win_to:
                    in_window = 1
                    intent_bonus = 0.50
                else:
                    in_window = 0
                    eff_bonus = 0.0
                    intent_bonus = -0.80
            else:
                upd_dt = _parse_iso_dt(c.get("updated_at"))
                if upd_dt is not None and win_from <= upd_dt <= win_to:
                    in_window = 1
                    intent_bonus = 0.20
                elif upd_dt is not None:
                    in_window = 0
                    intent_bonus = -0.60

        total_score = lex_score + ev_bonus + eff_bonus + kind_bonus + intent_bonus
        recency_dt = _claim_sort_dt(c, "effective_at", "updated_at")
        entry = (in_window, total_score, recency_dt, str(c.get("claim_id") or ""), dict(c))

        # Minimum relevance floor: prevent metadata bonuses from promoting
        # unrelated (zero-lexical-overlap) claims unless temporally in-window.
        if has_query_tokens and lex_score <= 0.0:
            if intent.mode == "time_range" and in_window:
                scored.append(entry)
            elif intent.mode == "historical" and eff_at:
                hist_fallback.append(entry)
            continue

        scored.append(entry)

    if not scored and hist_fallback:
        scored = hist_fallback

    scored.sort(key=lambda item: item[3])
    scored.sort(key=lambda item: item[2], reverse=True)
    scored.sort(key=lambda item: round(item[1], 6), reverse=True)
    if intent.mode == "time_range":
        scored.sort(key=lambda item: item[0], reverse=True)

    selected: list[dict[str, Any]] = []
    used_chars = 0
    cap_claims = max(1, int(max_claims))
    cap_chars = max(80, int(max_chars))
    for _in_win, score, _rec, _cid, claim in scored:
        if len(selected) >= cap_claims:
            break
        line_len = len(claim["claim_text"]) + 28
        if selected and (used_chars + line_len) > cap_chars:
            continue
        claim_copy = dict(claim)
        claim_copy["relevance_score"] = round(float(score), 4)
        selected.append(claim_copy)
        used_chars += line_len
    return selected


def select_historical_superseded_claims(
    query: str,
    claims: Sequence[dict[str, Any]],
    *,
    max_claims: int = 3,
    max_chars: int = 450,
) -> list[dict[str, Any]]:
    """Select superseded claims + reasons for explicit ``historical`` queries."""
    superseded = [c for c in (claims or ()) if str(c.get("status") or "").lower() == "superseded"]
    if not superseded:
        return []

    q_str = str(query or "").strip()
    q_terms = filter_stopwords([t.lower() for t in build_query_tokens(q_str) if t])
    if not q_terms and q_str:
        q_terms = filter_stopwords([t.lower() for t in q_str.split() if len(t) >= 2])
    q_matchers = _compile_claim_term_matchers(q_terms)
    q_bigrams = _cjk_bigrams(q_str)

    scored: list[tuple[float, datetime, str, dict[str, Any]]] = []
    for c in superseded:
        text = str(c.get("claim_text") or "").strip()
        reason = str(c.get("supersede_reason") or "").strip()
        if not (text or reason):
            continue
        combined = f"{text} {reason}".lower()
        term_hits = _count_claim_term_hits(q_matchers, combined)
        lex_score = (term_hits / max(1, len(q_matchers))) if q_matchers else 0.0
        if q_bigrams:
            c_bi = _cjk_bigrams(combined)
            if c_bi:
                lex_score = max(lex_score, len(q_bigrams & c_bi) / max(1, len(q_bigrams)))
        reason_bonus = 0.15 if reason else 0.0
        recency_key = _claim_sort_dt(c, "superseded_at", "updated_at")
        scored.append((lex_score + reason_bonus, recency_key, str(c.get("claim_id") or ""), dict(c)))

    scored.sort(key=lambda item: item[2])
    scored.sort(key=lambda item: item[1], reverse=True)
    scored.sort(key=lambda item: round(item[0], 6), reverse=True)

    selected: list[dict[str, Any]] = []
    used_chars = 0
    cap_claims = max(1, int(max_claims))
    cap_chars = max(80, int(max_chars))
    for _score, _rec, _cid, claim in scored:
        if len(selected) >= cap_claims:
            break
        line_len = len(str(claim.get("claim_text") or "")) + len(str(claim.get("supersede_reason") or "")) + 36
        if selected and (used_chars + line_len) > cap_chars:
            continue
        selected.append(claim)
        used_chars += line_len
    return selected


def format_claim_enriched_topic_content(
    title: str,
    summary: str,
    selected_claims: Sequence[dict[str, Any]],
    *,
    fallback_body: str = "",
    max_chars: int = 1200,
    superseded_claims: Sequence[dict[str, Any]] = (),
) -> str:
    """Format a compact structured topic block from selected active (and optional historical) claims."""
    if not selected_claims and not superseded_claims:
        return fallback_body

    cap_chars = max(120, int(max_chars))
    clean_summary = str(summary or "").strip()[:220]

    active_lines: list[str] = []
    for c in selected_claims or ():
        text = str(c.get("claim_text") or "").strip().replace("\n", " ")
        if not text:
            continue
        meta_parts: list[str] = []
        eff_at = c.get("effective_at")
        if eff_at:
            meta_parts.append(f"effective: {str(eff_at)[:10]}")
        qas = c.get("evidence_qa_ids") or ()
        if qas:
            qa_str = ",".join(f"#{int(q)}" for q in qas[:3])
            meta_parts.append(f"qa: {qa_str}")
        suffix = f" ({'; '.join(meta_parts)})" if meta_parts else ""
        active_lines.append(f"- {text}{suffix}")

    sup_lines: list[str] = []
    for s in superseded_claims or ():
        text = str(s.get("claim_text") or "").strip().replace("\n", " ")
        if not text:
            continue
        meta_parts = []
        reason = str(s.get("supersede_reason") or "").strip().replace("\n", " ")
        if reason:
            meta_parts.append(f"reason: {reason[:120]}")
        sup_at = s.get("superseded_at")
        if sup_at:
            meta_parts.append(f"superseded: {str(sup_at)[:10]}")
        suffix = f" ({'; '.join(meta_parts)})" if meta_parts else ""
        tag = "已更正误述" if is_misstatement_reason(reason) else "已替代"
        sup_lines.append(f"- [{tag}] {text}{suffix}")

    if not sup_lines:
        lines: list[str] = []
        if clean_summary:
            lines.append(clean_summary)
        if active_lines:
            lines.append("核心结论 (Active Claims):")
            lines.extend(active_lines)
        block = "\n".join(lines).strip()
        if len(block) > cap_chars:
            block = block[: cap_chars - 1].rstrip() + "…"
        return block or fallback_body

    # Historical mode: reserve dedicated budget for Superseded claims FIRST so dense
    # topics (e.g. 16 active / 8 superseded) never truncate away the historical section.
    sup_budget = min(cap_chars, max(420, int(cap_chars * 0.42)))
    sup_out: list[str] = ["历史演变 (Superseded):"]
    sup_len = len(sup_out[0])
    for line in sup_lines:
        add_len = len(line) + 1
        if len(sup_out) == 1:
            if sup_len + add_len <= sup_budget:
                sup_out.append(line)
                sup_len += add_len
            else:
                avail = max(24, sup_budget - sup_len - 2)
                sup_out.append(line[:avail].rstrip() + "…")
                sup_len = len("\n".join(sup_out))
                break
        elif sup_len + add_len <= sup_budget:
            sup_out.append(line)
            sup_len += add_len
    sup_block = "\n".join(sup_out)

    active_budget = max(0, cap_chars - len(sup_block) - 1)
    prefix_out: list[str] = []
    prefix_len = 0
    if clean_summary and active_budget >= len(clean_summary) + 140:
        prefix_out.append(clean_summary)
        prefix_len += len(clean_summary)
    if active_lines and active_budget > prefix_len + 32:
        hdr = "核心结论 (Active Claims):"
        hdr_add = len(hdr) + (1 if prefix_out else 0)
        if prefix_len + hdr_add < active_budget:
            prefix_out.append(hdr)
            prefix_len += hdr_add
            added_active = 0
            for line in active_lines:
                add_len = len(line) + 1
                if prefix_len + add_len <= active_budget:
                    prefix_out.append(line)
                    prefix_len += add_len
                    added_active += 1
            if added_active == 0 and active_budget - prefix_len > 24:
                avail = active_budget - prefix_len - 2
                prefix_out.append(active_lines[0][:avail].rstrip() + "…")

    parts = [p for p in ("\n".join(prefix_out).strip(), sup_block) if p]
    block = "\n".join(parts).strip()
    if len(block) > cap_chars:
        block = block[: cap_chars - 1].rstrip() + "…"
    return block or fallback_body


def enrich_topic_hits_with_claims(
    query: str,
    hits: Sequence[Any],
    pg: Any,
    *,
    max_claims_per_topic: int = 5,
    deadline: Any = None,
    now: datetime | None = None,
    read_context: ReadContext | None = None,
    min_lex_score: float = DEFAULT_MIN_CLAIM_LEX_SCORE,
) -> int:
    """Enrich selected ``kind='topic'`` hits with relevant active (or historical) claims."""
    if pg is None or not hits:
        return 0
    topic_hits = [h for h in hits if getattr(h, "kind", "") == "topic"]
    if not topic_hits:
        return 0

    tids: list[str] = []
    for h in topic_hits:
        sid = str(getattr(h, "source_id", "") or "")
        tid = sid[6:] if sid.startswith("topic_") else sid
        if tid:
            tids.append(tid)
    if not tids:
        return 0

    intent = classify_temporal_intent(query, now=now)
    claims_by_topic = fetch_claims_for_topics(
        pg,
        tids,
        include_superseded=(intent.mode == "historical"),
        max_claims_per_topic=max(25, max_claims_per_topic * 4),
        deadline=deadline,
        read_context=read_context,
    )
    if not claims_by_topic:
        return 0

    enriched = 0
    for h in topic_hits:
        sid = str(getattr(h, "source_id", "") or "")
        tid = sid[6:] if sid.startswith("topic_") else sid
        raw_claims = claims_by_topic.get(tid) or []
        if not raw_claims:
            continue
        if intent.mode == "historical":
            selected = select_relevant_claims(
                query,
                raw_claims,
                max_claims=min(max_claims_per_topic, 3),
                max_chars=560,
                temporal_intent=intent,
                now=now,
                min_lex_score=min_lex_score,
            )
            superseded = select_historical_superseded_claims(
                query, raw_claims, max_claims=3, max_chars=480
            )
        else:
            selected = select_relevant_claims(
                query,
                raw_claims,
                max_claims=max_claims_per_topic,
                temporal_intent=intent,
                now=now,
                min_lex_score=min_lex_score,
            )
            superseded = []
        if not selected and not superseded:
            continue
        orig_body = str(getattr(h, "content", "") or getattr(h, "content_preview", "") or "")
        formatted = format_claim_enriched_topic_content(
            str(getattr(h, "title", "") or ""),
            "",
            selected,
            fallback_body=orig_body,
            superseded_claims=superseded,
        )
        if formatted and formatted != orig_body:
            h.content = formatted
            h.content_preview = formatted[:500]
            try:
                setattr(h, "active_claims", selected)
                setattr(h, "temporal_intent", intent.mode)
                if superseded:
                    setattr(h, "superseded_claims", superseded)
            except Exception:
                pass
            enriched += 1
    return enriched


__all__ = [
    "TemporalIntent",
    "classify_temporal_intent",
    "fetch_claims_for_topics",
    "fetch_active_claims_for_topics",
    "select_relevant_claims",
    "select_historical_superseded_claims",
    "format_claim_enriched_topic_content",
    "enrich_topic_hits_with_claims",
]
