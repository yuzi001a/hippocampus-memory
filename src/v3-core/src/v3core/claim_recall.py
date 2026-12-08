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
from typing import Any, Sequence

from ._deadline import PrefetchDeadlineExceeded, coerce_deadline
from .tokenizer import build_query_tokens

logger = logging.getLogger("v3core.claim_recall")

_TEMPORAL_QUERY_RE = re.compile(
    r"(什么时候|何时|哪天|几月|去年|今年|之前|当时|历史|现在|目前|最新|when|date|time|before|after|since|current|latest)",
    re.I,
)

_KIND_PRIORITY: dict[str, float] = {
    "decision": 0.12,
    "rule": 0.12,
    "preference": 0.10,
    "fact": 0.06,
    "status": 0.05,
}


@contextlib.contextmanager
def _pg_conn(pg: Any):
    if pg is None:
        yield None
        return
    pool = getattr(pg, "pool", None)
    target = pool if (pool is not None and hasattr(pool, "lease")) else pg
    if hasattr(target, "lease") and callable(getattr(target, "lease")):
        lease_obj = target.lease()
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
    runs = re.findall(r"[\u4e00-\u9fff]+", text or "")
    out: set[str] = set()
    for run in runs:
        for i in range(len(run) - 1):
            out.add(run[i : i + 2])
    return out


def fetch_active_claims_for_topics(
    pg: Any,
    topic_ids: Sequence[str],
    *,
    max_claims_per_topic: int = 25,
    deadline: Any = None,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch active claims and supporting QA IDs for a batch of topic IDs."""
    tids = [str(t).strip() for t in (topic_ids or ()) if str(t).strip()]
    if not tids or pg is None:
        return {}

    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="claim_recall.fetch_active_claims")

    per_topic_cap = max(1, int(max_claims_per_topic))
    try:
        with _pg_conn(pg) as conn:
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
                        "WHERE c.topic_id = ANY(%s) AND c.status = 'active' "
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
                        "WHERE c.topic_id = ANY(%s) AND c.status = 'active' "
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
    for row in rows:
        cid, tid, text, kind, status, eff_at, upd_at, qa_ids = row
        if str(status or "").lower() != "active":
            continue
        tkey = str(tid or "")
        bucket = grouped.setdefault(tkey, [])
        if len(bucket) >= per_topic_cap:
            continue
        eff_str = eff_at.isoformat() if hasattr(eff_at, "isoformat") else (str(eff_at) if eff_at else None)
        upd_str = upd_at.isoformat() if hasattr(upd_at, "isoformat") else (str(upd_at) if upd_at else "")
        ev_list: list[int] = []
        for q in (qa_ids or ()):
            try:
                ev_list.append(int(q))
            except (TypeError, ValueError):
                continue
        bucket.append(
            {
                "claim_id": str(cid),
                "topic_id": tkey,
                "claim_text": str(text or ""),
                "kind": str(kind or "fact"),
                "status": "active",
                "effective_at": eff_str,
                "updated_at": upd_str,
                "evidence_qa_ids": sorted(set(ev_list)),
            }
        )
    return grouped


def select_relevant_claims(
    query: str,
    claims: Sequence[dict[str, Any]],
    *,
    max_claims: int = 5,
    max_chars: int = 900,
) -> list[dict[str, Any]]:
    """Rank and select top active claims relevant to ``query`` within char budget."""
    active = [c for c in (claims or ()) if str(c.get("status") or "active").lower() == "active"]
    if not active:
        return []

    q_str = str(query or "").strip()
    q_terms = [t.lower() for t in build_query_tokens(q_str) if t]
    if not q_terms and q_str:
        q_terms = [t.lower() for t in q_str.split() if len(t) >= 2]
    q_bigrams = _cjk_bigrams(q_str)
    is_temporal = bool(_TEMPORAL_QUERY_RE.search(q_str))

    scored: list[tuple[float, str, str, dict[str, Any]]] = []
    for c in active:
        text = str(c.get("claim_text") or "").strip()
        if not text:
            continue
        low = text.lower()
        term_hits = sum(1 for t in q_terms if t in low)
        lex_score = (term_hits / max(1, len(q_terms))) if q_terms else 0.0
        if q_bigrams:
            c_bi = _cjk_bigrams(text)
            if c_bi:
                bi_hits = len(q_bigrams & c_bi)
                lex_score = max(lex_score, bi_hits / max(1, len(q_bigrams)))

        ev_count = len(c.get("evidence_qa_ids") or ())
        ev_bonus = min(0.25, 0.08 * ev_count)
        eff_at = c.get("effective_at")
        eff_bonus = (0.18 if is_temporal else 0.05) if eff_at else 0.0
        kind_bonus = _KIND_PRIORITY.get(str(c.get("kind") or "fact").lower(), 0.0)

        total_score = lex_score + ev_bonus + eff_bonus + kind_bonus
        recency_key = str(eff_at or c.get("updated_at") or "")
        scored.append((total_score, recency_key, str(c.get("claim_id") or ""), dict(c)))

    scored.sort(key=lambda item: (-item[0], item[1] == "", item[1]), reverse=False)
    # Re-sort with recency descending and claim_id ascending for exact determinism
    scored.sort(key=lambda item: (-round(item[0], 6), item[2]))
    # Keep higher recency ahead when scores tie
    scored.sort(key=lambda item: (-round(item[0], 6), "" if not item[1] else "0", item[2]))

    selected: list[dict[str, Any]] = []
    used_chars = 0
    cap_claims = max(1, int(max_claims))
    cap_chars = max(80, int(max_chars))
    for score, _rec, _cid, claim in scored:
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


def format_claim_enriched_topic_content(
    title: str,
    summary: str,
    selected_claims: Sequence[dict[str, Any]],
    *,
    fallback_body: str = "",
    max_chars: int = 1200,
) -> str:
    """Format a compact structured topic block from selected active claims."""
    if not selected_claims:
        return fallback_body

    lines: list[str] = []
    clean_summary = str(summary or "").strip()
    if clean_summary:
        lines.append(clean_summary[:220])
    lines.append("核心结论 (Active Claims):")
    for c in selected_claims:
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
        lines.append(f"- {text}{suffix}")

    block = "\n".join(lines).strip()
    if len(block) > max_chars:
        block = block[: max_chars - 1].rstrip() + "…"
    return block or fallback_body


def enrich_topic_hits_with_claims(
    query: str,
    hits: Sequence[Any],
    pg: Any,
    *,
    max_claims_per_topic: int = 5,
    deadline: Any = None,
) -> int:
    """Enrich selected ``kind='topic'`` hits with relevant active claims."""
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

    claims_by_topic = fetch_active_claims_for_topics(
        pg, tids, max_claims_per_topic=max(25, max_claims_per_topic * 4), deadline=deadline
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
        selected = select_relevant_claims(
            query, raw_claims, max_claims=max_claims_per_topic
        )
        if not selected:
            continue
        orig_body = str(getattr(h, "content", "") or getattr(h, "content_preview", "") or "")
        formatted = format_claim_enriched_topic_content(
            str(getattr(h, "title", "") or ""),
            "",
            selected,
            fallback_body=orig_body,
        )
        if formatted and formatted != orig_body:
            h.content = formatted
            h.content_preview = formatted[:500]
            try:
                setattr(h, "active_claims", selected)
            except Exception:
                pass
            enriched += 1
    return enriched


__all__ = [
    "fetch_active_claims_for_topics",
    "select_relevant_claims",
    "format_claim_enriched_topic_content",
    "enrich_topic_hits_with_claims",
]
