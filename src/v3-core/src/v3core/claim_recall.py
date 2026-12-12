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

import calendar
import contextlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

from ._deadline import PrefetchDeadlineExceeded, coerce_deadline
from .tokenizer import build_query_tokens

logger = logging.getLogger("v3core.claim_recall")

_TEMPORAL_QUERY_RE = re.compile(
    r"(什么时候|何时|哪天|几月|去年|今年|之前|当时|历史|现在|目前|最新|when|date|time|before|after|since|current|latest)",
    re.I,
)

_HISTORICAL_INTENT_RE = re.compile(
    r"(?:(?:以前|之前|当初|曾经|早期|早先).{0,16}(?:为什么|为何|用过什么|用什么|的旧方案|被证伪|被放弃|被废弃|废弃|淘汰|下线)|"
    r"为什么.{0,12}(?:放弃|废弃|弃用|替换|下线|改掉|不再用|被?证伪|淘汰)|"
    r"以前(?:的方案|是用)|曾经(?:用过|使用)|历史(?:版本|演变|原因|方案)|"
    r"旧方案|废弃原因|演变过程|"
    r"\b(?:why\s+(?:did\s+we\s+|was\s+)?(?:drop|abandon|deprecate|replace|stop\s+using|migrate\s+away)|"
    r"previously\s+used|used\s+to\s+use|historical|supersede(?:d)?|"
    r"old\s+(?:approach|architecture|stack|solution)|evolution\s+of|deprecated\s+reason)\b)",
    re.I,
)

_LATEST_INTENT_RE = re.compile(
    r"(?:(?:现在|目前|当前).{0,12}(?:用什么|是什么|采用|方案|状态|怎么|版本|使用)|"
    r"最新(?:的)?.{0,10}(?:决定|方案|状态|版本|进展|配置|策略|架构|规则|是什么|用什么)|如今|"
    r"\b(?:currently\s+(?:use|using)|what\s+do\s+we\s+use\s+now|"
    r"latest\s+(?:decision|version|status|approach|strategy|config)|right\s+now|as\s+of\s+now)\b)",
    re.I,
)

_EXPLICIT_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_EXPLICIT_YM_RE = re.compile(r"(?:(\d{4})年(\d{1,2})月|\b(\d{4})-(\d{1,2})\b)")
_ZH_MONTH_ONLY_RE = re.compile(r"(?<!\d)(\d{1,2})月份?")
_RECENT_DAYS_RE = re.compile(r"(?:最近|过去)\s*(\d{1,3})\s*天|\blast\s+(\d{1,3})\s+days\b", re.I)

_KIND_PRIORITY: dict[str, float] = {
    "decision": 0.12,
    "rule": 0.12,
    "preference": 0.10,
    "fact": 0.06,
    "status": 0.05,
}


@dataclass(frozen=True)
class TemporalIntent:
    mode: str = "normal"  # normal | latest | time_range | historical
    from_ts: str | None = None
    to_ts: str | None = None
    matched_cues: tuple[str, ...] = ()


def _month_bounds(year: int, month: int) -> tuple[str, str] | None:
    if not (2000 <= year <= 2100 and 1 <= month <= 12):
        return None
    last_day = calendar.monthrange(year, month)[1]
    start = datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(year, month, last_day, 23, 59, 59, tzinfo=timezone.utc)
    return start.isoformat(), end.isoformat()


def _parse_iso_dt(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    s = str(raw or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def classify_temporal_intent(query: str, *, now: datetime | None = None) -> TemporalIntent:
    """Zero-LLM lightweight temporal intent classifier for claim recall routing."""
    q = str(query or "").strip()
    if not q:
        return TemporalIntent()

    ref_now = now if now is not None else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    m_hist = _HISTORICAL_INTENT_RE.search(q)
    if m_hist:
        return TemporalIntent(mode="historical", matched_cues=(m_hist.group(0),))

    # Explicit date(s) YYYY-MM-DD
    dates: list[datetime] = []
    for y_s, mo_s, d_s in _EXPLICIT_DATE_RE.findall(q):
        try:
            y, mo, d = int(y_s), int(mo_s), int(d_s)
            if 2000 <= y <= 2100:
                dates.append(datetime(y, mo, d, tzinfo=timezone.utc))
        except ValueError:
            continue
    if dates:
        d_min = min(dates)
        d_max = max(dates).replace(hour=23, minute=59, second=59)
        return TemporalIntent(
            mode="time_range",
            from_ts=d_min.isoformat(),
            to_ts=d_max.isoformat(),
            matched_cues=("explicit_date",),
        )

    # Explicit YYYY-MM or YYYY年MM月
    m_ym = _EXPLICIT_YM_RE.search(q)
    if m_ym:
        y = int(m_ym.group(1) or m_ym.group(3))
        mo = int(m_ym.group(2) or m_ym.group(4))
        bounds = _month_bounds(y, mo)
        if bounds:
            return TemporalIntent(
                mode="time_range",
                from_ts=bounds[0],
                to_ts=bounds[1],
                matched_cues=(m_ym.group(0),),
            )

    # Relative cues
    m_days = _RECENT_DAYS_RE.search(q)
    if m_days:
        n_days = max(1, min(3650, int(m_days.group(1) or m_days.group(2))))
        return TemporalIntent(
            mode="time_range",
            from_ts=(ref_now - timedelta(days=n_days)).isoformat(),
            to_ts=ref_now.isoformat(),
            matched_cues=(m_days.group(0),),
        )

    if re.search(r"(?:上个月|\blast\s+month\b)", q, re.I):
        prev_mo = ref_now.month - 1 or 12
        prev_yr = ref_now.year if ref_now.month > 1 else ref_now.year - 1
        bounds = _month_bounds(prev_yr, prev_mo)
        if bounds:
            return TemporalIntent(mode="time_range", from_ts=bounds[0], to_ts=bounds[1], matched_cues=("last_month",))

    if re.search(r"(?:这个月|本月|\bthis\s+month\b)", q, re.I):
        bounds = _month_bounds(ref_now.year, ref_now.month)
        if bounds:
            return TemporalIntent(mode="time_range", from_ts=bounds[0], to_ts=bounds[1], matched_cues=("this_month",))

    if re.search(r"(?:上周|\blast\s+week\b)", q, re.I):
        return TemporalIntent(
            mode="time_range",
            from_ts=(ref_now - timedelta(days=14)).isoformat(),
            to_ts=(ref_now - timedelta(days=7)).isoformat(),
            matched_cues=("last_week",),
        )

    if re.search(r"(?:去年|\blast\s+year\b)", q, re.I):
        yr = ref_now.year - 1
        return TemporalIntent(
            mode="time_range",
            from_ts=datetime(yr, 1, 1, 0, 0, 0, tzinfo=timezone.utc).isoformat(),
            to_ts=datetime(yr, 12, 31, 23, 59, 59, tzinfo=timezone.utc).isoformat(),
            matched_cues=("last_year",),
        )

    m_zh_mo = _ZH_MONTH_ONLY_RE.search(q)
    if m_zh_mo:
        mo = int(m_zh_mo.group(1))
        if 1 <= mo <= 12:
            yr = ref_now.year if mo <= ref_now.month else ref_now.year - 1
            bounds = _month_bounds(yr, mo)
            if bounds:
                return TemporalIntent(mode="time_range", from_ts=bounds[0], to_ts=bounds[1], matched_cues=(m_zh_mo.group(0),))

    m_lat = _LATEST_INTENT_RE.search(q)
    if m_lat:
        return TemporalIntent(mode="latest", matched_cues=(m_lat.group(0),))

    return TemporalIntent()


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


def read_user_fact(pg: Any, key: str, historical: bool, *, deadline=None):
    """Resolve an exact self-query from committed claims and their user-side evidence.

    Read the active topic, suppression and source in one snapshot. An unrelated
    assistant reply to the same QA must not be rendered as part of the answer.
    """
    from ._deadline import bind_store_deadline
    from .types import RecallHit
    from .user_facts import CORRECTED, TITLES, TOPIC_PREFIX, parse_statement

    tid = TOPIC_PREFIX + key
    try:
        with _pg_conn(bind_store_deadline(pg, deadline)) as conn:
            if conn is None:
                return None
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT c.claim_id, c.claim_text, c.status, c.supersede_reason,
                           src.qa_id, q.question, c.replaced_by_claim_id, c.kind
                      FROM public.topic_claims c
                      JOIN public.topics t ON t.topic_id = c.topic_id AND t.status = 'active'
                      LEFT JOIN LATERAL (
                          SELECT e.qa_id FROM public.topic_claim_evidence e
                           WHERE e.claim_id = c.claim_id AND e.topic_id = c.topic_id
                             AND e.relation = 'supports'
                           ORDER BY e.qa_id DESC LIMIT 1
                      ) src ON true
                      LEFT JOIN public.qa_pairs q ON q.id = src.qa_id
                     WHERE c.topic_id = %s
                       AND (c.status = 'active' OR (%s AND c.status = 'superseded'))
                       AND NOT EXISTS (
                           SELECT 1 FROM public.derived_memory_invalidations i
                            WHERE i.derived_kind = 'topic' AND i.derived_id = c.topic_id
                       )
                     ORDER BY (c.status = 'active') DESC, src.qa_id DESC
                     LIMIT 5
                """, (tid, historical))
                rows = cur.fetchall()
    except PrefetchDeadlineExceeded:
        raise
    except Exception as exc:
        logger.debug("user fact lookup unavailable: %s", type(exc).__name__)
        return None

    if sum(row[2] == "active" for row in rows) != 1:
        return None
    current, history, lines = [], [], []
    successor = ""
    for cid, text, status, reason, qid, question, replaced_by, kind in rows:
        source = parse_statement(question or "")
        if kind != "user_fact" or not source or source.key != key or text != source.text:
            break
        item = {"claim_id": cid, "claim_text": text, "kind": kind, "status": status,
                "evidence_qa_ids": [int(qid)]}
        if status == "active":
            current.append(item)
            label = "当前，用户自述"
        else:
            if replaced_by != successor:
                break
            item["supersede_reason"] = reason
            history.append(item)
            label = "已纠正的误述，不能当作历史事实" if reason == CORRECTED else "曾经有效，已变更"
        lines.append(f"[{label}] {text} [证据: qa_{qid}]")
        successor = cid
    if not current:
        return None
    if historical and not history:
        lines.append("尚无可核实的更早记录。")
    body = "\n".join(lines)
    hit = RecallHit(source_id="topic_" + tid, title=TITLES[key], kind="topic",
                    content=body, content_preview=body[:200], category="topic", rrf_score=1.0)
    hit.active_claims = current
    hit.superseded_claims = history
    hit.temporal_intent = "historical" if historical else "latest"
    return hit


def fetch_claims_for_topics(
    pg: Any,
    topic_ids: Sequence[str],
    *,
    include_superseded: bool = False,
    max_claims_per_topic: int = 25,
    max_superseded_per_topic: int = 8,
    deadline: Any = None,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch active (and optionally superseded) claims + QA evidence for topics."""
    tids = [str(t).strip() for t in (topic_ids or ()) if str(t).strip()]
    if not tids or pg is None:
        return {}

    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="claim_recall.fetch_claims")

    per_topic_cap = max(1, int(max_claims_per_topic))
    sup_cap = max(1, int(max_superseded_per_topic))
    allowed_statuses = ("active", "superseded") if include_superseded else ("active",)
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

                if include_superseded:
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
                            "WHERE c.topic_id = ANY(%s) AND c.status = ANY(%s) "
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
                            "WHERE c.topic_id = ANY(%s) AND c.status = ANY(%s) "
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
    counts: dict[str, list[int]] = {}
    for row in rows:
        if len(row) >= 11:
            cid, tid, text, kind, status, eff_at, upd_at, rep_by, sup_reason, sup_at, qa_ids = row[:11]
        else:
            cid, tid, text, kind, status, eff_at, upd_at, qa_ids = row[:8]
            rep_by, sup_reason, sup_at = "", "", None
        st = str(status or "").lower()
        if st not in allowed_statuses:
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
        bucket = grouped.setdefault(tkey, [])
        eff_str = eff_at.isoformat() if hasattr(eff_at, "isoformat") else (str(eff_at) if eff_at else None)
        upd_str = upd_at.isoformat() if hasattr(upd_at, "isoformat") else (str(upd_at) if upd_at else "")
        sup_str = sup_at.isoformat() if hasattr(sup_at, "isoformat") else (str(sup_at) if sup_at else None)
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


def select_relevant_claims(
    query: str,
    claims: Sequence[dict[str, Any]],
    *,
    max_claims: int = 5,
    max_chars: int = 900,
    temporal_intent: TemporalIntent | None = None,
    now: datetime | None = None,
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
    intent = temporal_intent or classify_temporal_intent(q_str, now=now)

    win_from = _parse_iso_dt(intent.from_ts) if intent.mode == "time_range" else None
    win_to = _parse_iso_dt(intent.to_ts) if intent.mode == "time_range" else None

    recency_rank_by_cid: dict[str, float] = {}
    if intent.mode == "latest" and len(active) > 1:
        ordered = sorted(
            active,
            key=lambda c: str(c.get("effective_at") or c.get("updated_at") or ""),
            reverse=True,
        )
        denom = max(1, len(ordered) - 1)
        for idx, c in enumerate(ordered):
            cid_k = str(c.get("claim_id") or id(c))
            recency_rank_by_cid[cid_k] = round(0.24 * (1.0 - idx / denom), 4)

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

        intent_bonus = 0.0
        if intent.mode == "latest":
            cid_k = str(c.get("claim_id") or id(c))
            intent_bonus = recency_rank_by_cid.get(cid_k, 0.12 if (eff_at or c.get("updated_at")) else 0.0)
        elif intent.mode == "time_range" and win_from is not None and win_to is not None:
            eff_dt = _parse_iso_dt(eff_at)
            if eff_dt is not None:
                if win_from <= eff_dt <= win_to:
                    intent_bonus = 0.35
                else:
                    intent_bonus = -0.20
            else:
                upd_dt = _parse_iso_dt(c.get("updated_at"))
                if upd_dt is not None and win_from <= upd_dt <= win_to:
                    intent_bonus = 0.10

        total_score = lex_score + ev_bonus + eff_bonus + kind_bonus + intent_bonus
        recency_key = str(eff_at or c.get("updated_at") or "")
        scored.append((total_score, recency_key, str(c.get("claim_id") or ""), dict(c)))

    scored.sort(key=lambda item: item[2])
    scored.sort(key=lambda item: item[1], reverse=True)
    scored.sort(key=lambda item: round(item[0], 6), reverse=True)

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
    q_terms = [t.lower() for t in build_query_tokens(q_str) if t]
    if not q_terms and q_str:
        q_terms = [t.lower() for t in q_str.split() if len(t) >= 2]
    q_bigrams = _cjk_bigrams(q_str)

    scored: list[tuple[float, str, str, dict[str, Any]]] = []
    for c in superseded:
        text = str(c.get("claim_text") or "").strip()
        reason = str(c.get("supersede_reason") or "").strip()
        if not (text or reason):
            continue
        combined = f"{text} {reason}".lower()
        lex_score = (sum(1 for t in q_terms if t in combined) / max(1, len(q_terms))) if q_terms else 0.0
        if q_bigrams:
            c_bi = _cjk_bigrams(combined)
            if c_bi:
                lex_score = max(lex_score, len(q_bigrams & c_bi) / max(1, len(q_bigrams)))
        reason_bonus = 0.15 if reason else 0.0
        recency_key = str(c.get("superseded_at") or c.get("updated_at") or "")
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
        sup_lines.append(f"- [已替代] {text}{suffix}")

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
