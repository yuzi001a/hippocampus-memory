"""M2 Effective Evidence Selection — query-aligned rerank windows, provenance-verified
source deduplication, bounded 1-hop complement, and zero-side-effect shadow comparison.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, Sequence

from ._deadline import (
    DeadlinePoolView,
    PrefetchDeadline,
    PrefetchDeadlineExceeded,
    bind_store_deadline,
    coerce_deadline,
    is_statement_timeout_error,
)
from .memory_scope import (
    MemoryScope,
    ReadContext,
    has_table_scope_columns,
    is_visible,
    limits_recall,
    qa_scope_sql_filter,
    resolve_qa_scope_sql_filter,
)

logger = logging.getLogger("v3core.evidence_selection")

ALLOWED_COMPLEMENT_EDGES: frozenset[str] = frozenset(
    {"revision_relation", "authorized_adjacent"}
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*|[\u3400-\u9fff]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "when",
        "where", "which", "who", "why", "how", "are", "was", "were", "can",
        "could", "should", "would", "not", "yes", "all", "any", "into",
        "about", "什么", "怎么", "是否", "可以", "能否", "为什么", "哪些", "哪个",
    }
)
_SENTENCE_BREAKS = ("\n", "。", "！", "？", ".", "!", "?", ";", "；")


@dataclass(frozen=True)
class RerankWindow:
    """Bounded slice of a single parent unit passed to the reranker."""

    text: str
    start: int
    end: int
    full_len: int
    clipped: bool
    strategy: str


def _extract_query_terms(query: str) -> list[str]:
    """Extract normalized alphanumeric identifiers and CJK terms from query."""
    seen: set[str] = set()
    terms: list[str] = []
    for raw in _TOKEN_RE.findall(str(query or "")):
        low = raw.casefold()
        if len(low) < 2 or low in _STOPWORDS:
            continue
        if low not in seen:
            seen.add(low)
            terms.append(low)
        # Also add 2-char CJK bigrams for long Chinese phrases so partial
        # matches inside long documents still anchor the window.
        if len(low) >= 4 and not low.isascii():
            for i in range(len(low) - 1):
                bg = low[i : i + 2]
                if bg not in _STOPWORDS and bg not in seen:
                    seen.add(bg)
                    terms.append(bg)
    return terms


def _expand_to_boundary(text: str, pos: int, *, forward: bool, search_limit: int = 80) -> int:
    """Nudge a slice boundary toward nearby sentence/newline punctuation."""
    n = len(text)
    if pos <= 0:
        return 0
    if pos >= n:
        return n
    if not forward:
        lo = max(0, pos - search_limit)
        for idx in range(pos, lo, -1):
            if text[idx - 1] in _SENTENCE_BREAKS:
                return idx
        return pos
    hi = min(n, pos + search_limit)
    for idx in range(pos, hi):
        if text[idx] in _SENTENCE_BREAKS:
            return idx + 1
    return pos


def build_rerank_window(
    content: str,
    query: str,
    *,
    max_chars: int = 2000,
    head_chars: int = 240,
) -> RerankWindow:
    """Build a bounded, query-aligned window strictly within ``content``.

    When ``content`` fits within ``max_chars``, returns the full text unchanged.
    When ``content`` exceeds ``max_chars`` and the densest query-term match cluster
    lies past ``max_chars``, returns ``head_prefix + "\\n...\\n" + window_slice``
    strictly within ``max_chars`` so the reranker sees both the unit header/anchor
    and the matching passage without truncating or mutating the full unit.
    """
    text = str(content or "")
    full_len = len(text)
    cap = max(int(max_chars or 2000), 64)
    if full_len <= cap:
        return RerankWindow(
            text=text,
            start=0,
            end=full_len,
            full_len=full_len,
            clipped=False,
            strategy="full",
        )

    terms = _extract_query_terms(query)
    if not terms:
        return RerankWindow(
            text=text[:cap],
            start=0,
            end=cap,
            full_len=full_len,
            clipped=True,
            strategy="head_fallback",
        )

    lowered = text.casefold()
    hits: list[tuple[int, int, str]] = []
    for term in terms:
        pos = lowered.find(term)
        while pos != -1:
            hits.append((pos, pos + len(term), term))
            pos = lowered.find(term, pos + max(1, len(term)))

    if not hits:
        return RerankWindow(
            text=text[:cap],
            start=0,
            end=cap,
            full_len=full_len,
            clipped=True,
            strategy="head_fallback",
        )

    hits.sort(key=lambda item: item[0])
    marker = "\n...\n"
    head_len = min(max(int(head_chars), 0), max(0, cap // 4))
    body_budget = cap - (head_len + len(marker) if head_len > 0 else 0)
    if body_budget < 64:
        head_len = 0
        body_budget = cap

    # If the best match cluster already lies inside the leading slice, keep head.
    head_distinct = {t for s, e, t in hits if e <= cap}
    best_center = hits[0][0]
    best_cluster_end = hits[0][1]
    best_score = (-1, 0)
    for idx, (s, e, _) in enumerate(hits):
        win_hi = s + body_budget
        cluster_terms: set[str] = set()
        cluster_count = 0
        cluster_end = e
        for s2, e2, t2 in hits[idx:]:
            if e2 > win_hi:
                break
            cluster_terms.add(t2)
            cluster_count += 1
            if e2 > cluster_end:
                cluster_end = e2
        sc = (len(cluster_terms), cluster_count)
        if sc > best_score:
            best_score = sc
            best_center = s
            best_cluster_end = cluster_end

    if best_score[0] <= len(head_distinct) and all(e <= cap for s, e, _ in hits if s == best_center):
        return RerankWindow(
            text=text[:cap],
            start=0,
            end=cap,
            full_len=full_len,
            clipped=True,
            strategy="head_covers_match",
        )

    raw_start = max(0, best_center - body_budget // 3)
    if raw_start + body_budget < best_cluster_end:
        raw_start = max(0, best_cluster_end - body_budget)
    if raw_start + body_budget > full_len:
        raw_start = max(0, full_len - body_budget)
    win_start = _expand_to_boundary(text, raw_start, forward=False)
    if best_center - win_start >= body_budget or win_start + body_budget < best_cluster_end:
        win_start = raw_start
    win_end = min(full_len, win_start + body_budget)
    expanded_end = _expand_to_boundary(text, win_end, forward=True)
    if expanded_end - win_start <= body_budget:
        win_end = expanded_end

    if head_len > 0 and win_start > head_len + len(marker):
        slice_text = text[win_start:win_end]
        out_text = text[:head_len] + marker + slice_text
        if len(out_text) > cap:
            trim = len(out_text) - cap
            win_end = max(win_start, win_end - trim)
            out_text = text[:head_len] + marker + text[win_start:win_end]
        return RerankWindow(
            text=out_text,
            start=win_start,
            end=win_end,
            full_len=full_len,
            clipped=True,
            strategy="query_aligned_window",
        )

    return RerankWindow(
        text=text[win_start:win_end][:cap],
        start=win_start,
        end=min(full_len, win_start + len(text[win_start:win_end][:cap])),
        full_len=full_len,
        clipped=True,
        strategy="query_aligned_window",
    )


@dataclass
class EvidenceCandidate:
    """Normalized candidate record for M2 evidence selection & shadow analysis."""

    source_id: str
    kind: str
    content: str
    score: float
    rerank_score: float | None = None
    source_family: str = ""
    source_status: str = "unknown"
    part_key: str = ""
    validity_status: str = "active"
    scope_status: str = "unknown"
    is_authoritative: bool = False
    payload: Any = None


@dataclass
class SelectionOutcome:
    """Structured result of :func:`select_effective_evidence`."""

    selected: list[EvidenceCandidate]
    dropped: list[tuple[EvidenceCandidate, str]]
    same_source_ratio: float
    valid_state_ratio: float
    stale_count: int
    missing_rerank_ids: list[str]
    deduped_count: int
    complementary_kept_count: int
    below_threshold_count: int = 0


def _validity_rank(status: str) -> int:
    s = str(status or "").strip().lower()
    if s == "active":
        return 3
    if s == "superseded":
        return 1
    if s in ("invalidated", "withdrawn"):
        return 0
    return 2


def select_effective_evidence(
    candidates: Sequence[EvidenceCandidate],
    *,
    limit: int,
    dedupe_sources: bool = True,
    suppress_stale: bool = True,
    abstention_enabled: bool = True,
    min_rerank_score: float = 0.15,
    min_score: float | None = None,
) -> SelectionOutcome:
    """Select effective evidence while deduplicating only provenance-verified duplicates.

    - ``invalidated`` and ``withdrawn`` items are always suppressed.
    - ``superseded`` items are suppressed when an active item is available.
    - When ``abstention_enabled`` is True, candidates with
      ``rerank_score < min_rerank_score`` (or ``score < min_score`` when
      ``rerank_score`` is ``None`` and ``min_score`` is provided) are dropped
      with reason ``"below_threshold"``.
    - Source dedupe activates ONLY when ``source_status == "ok"`` and ``source_family``
      is non-empty. Candidates with distinct ``part_key`` values (complementary
      segments of the same source) are preserved.
    - Missing ``rerank_score`` values are recorded in ``missing_rerank_ids`` and
      never fabricated.
    """
    dropped: list[tuple[EvidenceCandidate, str]] = []
    surviving: list[EvidenceCandidate] = []
    below_threshold_count = 0

    has_active = any(str(c.validity_status or "").lower() == "active" for c in candidates)
    active_families = {
        c.source_family
        for c in candidates
        if c.source_status == "ok" and c.source_family and str(c.validity_status or "").lower() == "active"
    }

    for cand in candidates:
        val = str(cand.validity_status or "active").strip().lower()
        if suppress_stale and val in ("invalidated", "withdrawn"):
            dropped.append((cand, "invalidated_or_withdrawn"))
            continue
        if suppress_stale and val == "superseded" and (
            has_active or (cand.source_family and cand.source_family in active_families)
        ):
            dropped.append((cand, "superseded"))
            continue
        if abstention_enabled:
            if cand.rerank_score is not None and float(cand.rerank_score) < float(min_rerank_score):
                dropped.append((cand, "below_threshold"))
                below_threshold_count += 1
                continue
            if cand.rerank_score is None and min_score is not None and float(cand.score) < float(min_score):
                dropped.append((cand, "below_threshold"))
                below_threshold_count += 1
                continue
        surviving.append(cand)

    deduped_count = 0
    complementary_kept_count = 0
    if dedupe_sources and surviving:
        order_index = {id(c): idx for idx, c in enumerate(surviving)}
        grouped: dict[tuple[str, str], list[EvidenceCandidate]] = {}
        passthrough: list[EvidenceCandidate] = []
        for cand in surviving:
            if cand.source_status == "ok" and cand.source_family:
                key = (cand.source_family, str(cand.part_key or ""))
                grouped.setdefault(key, []).append(cand)
            else:
                passthrough.append(cand)

        family_parts: dict[str, set[str]] = {}
        winners: list[EvidenceCandidate] = list(passthrough)
        for (family, part), group in grouped.items():
            family_parts.setdefault(family, set()).add(part)
            group_sorted = sorted(
                group,
                key=lambda c: (
                    _validity_rank(c.validity_status),
                    1 if c.is_authoritative else 0,
                    float(c.rerank_score) if c.rerank_score is not None else float(c.score),
                    -order_index.get(id(c), 0),
                ),
                reverse=True,
            )
            winners.append(group_sorted[0])
            for dup in group_sorted[1:]:
                dropped.append((dup, "same_source_duplicate"))
                deduped_count += 1

        complementary_kept_count = sum(
            max(0, len(parts) - 1) for parts in family_parts.values() if len(parts) > 1
        )
        # Preserve incoming (post-rerank / Topic V2) relative ordering across winners.
        winners.sort(key=lambda c: order_index.get(id(c), 0))
        surviving = winners

    cap = max(int(limit or 0), 0)
    selected = surviving[:cap]
    for extra in surviving[cap:]:
        dropped.append((extra, "outside_limit"))

    any_reranked = any(c.rerank_score is not None for c in candidates)
    missing_rerank_ids = (
        [c.source_id for c in selected if c.rerank_score is None]
        if any_reranked
        else []
    )

    verified_families = [
        (c.source_family, c.part_key)
        for c in selected
        if c.source_status == "ok" and c.source_family
    ]
    if selected:
        unique_keys = len(set(verified_families)) + sum(
            1 for c in selected if not (c.source_status == "ok" and c.source_family)
        )
        same_source_ratio = round(max(0, len(selected) - unique_keys) / len(selected), 4)
        stale_count = sum(
            1
            for c in selected
            if str(c.validity_status or "active").lower() in ("superseded", "invalidated", "withdrawn")
        )
        valid_state_ratio = round((len(selected) - stale_count) / len(selected), 4)
    else:
        same_source_ratio = 0.0
        stale_count = 0
        valid_state_ratio = 1.0

    return SelectionOutcome(
        selected=selected,
        dropped=dropped,
        same_source_ratio=same_source_ratio,
        valid_state_ratio=valid_state_ratio,
        stale_count=stale_count,
        missing_rerank_ids=missing_rerank_ids,
        deduped_count=deduped_count,
        complementary_kept_count=complementary_kept_count,
        below_threshold_count=below_threshold_count,
    )


@dataclass(frozen=True)
class ComplementCandidate:
    """One 1-hop complement candidate anchored to an already selected hit."""

    source_id: str
    kind: str
    title: str
    content: str
    edge_kind: str
    anchor_source_id: str
    memory_scope: MemoryScope | None
    validity_status: str = "active"
    part_key: str = ""
    source_family: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class BoundedComplementProvider(Protocol):
    """Protocol for read-only 1-hop complement lookup providers."""

    def fetch_for_anchors(self, anchors: Sequence[Any]) -> list[ComplementCandidate]:
        ...


def _unscoped_visible(scope: MemoryScope | None) -> bool:
    """Legacy/unscoped readers see only unscoped/global rows, never restricted rows."""
    if scope is None:
        return True
    s = str(scope.scope or "").strip().lower()
    return s == "global"


def _decode_provenance_scope(provenance: Any) -> MemoryScope | None:
    """Decode ``e.provenance`` (Mapping or JSON string) into a ``MemoryScope``.

    Fails closed by returning ``MemoryScope(scope="unknown")`` for non-empty
    unparseable JSON strings or non-mapping provenance payloads, without
    logging raw provenance payloads or memory content.
    """
    if provenance is None:
        return None
    if isinstance(provenance, Mapping):
        prov_dict: Mapping[str, Any] = provenance
    elif isinstance(provenance, (str, bytes, bytearray)):
        if isinstance(provenance, (bytes, bytearray)):
            try:
                raw_text = provenance.decode("utf-8")
            except UnicodeDecodeError:
                logger.debug("Ignoring malformed binary provenance in relation complement")
                return MemoryScope(scope="unknown")
        else:
            raw_text = provenance
        if not raw_text.strip():
            return None
        try:
            decoded = json.loads(raw_text)
        except ValueError:
            logger.debug("Ignoring unparseable JSON provenance in relation complement")
            return MemoryScope(scope="unknown")
        if not isinstance(decoded, Mapping):
            logger.debug("Ignoring non-mapping JSON provenance in relation complement")
            return MemoryScope(scope="unknown")
        prov_dict = decoded
    else:
        logger.debug("Ignoring non-mapping provenance in relation complement")
        return MemoryScope(scope="unknown")

    raw_s = str(prov_dict.get("scope") or "").strip().lower()
    return MemoryScope.from_mapping(prov_dict) if raw_s else None


def fetch_bounded_complements(
    selected: Sequence[Any],
    *,
    reader: ReadContext | None,
    provider: BoundedComplementProvider | None,
    max_hops: int = 1,
    max_complements: int = 2,
) -> tuple[list[ComplementCandidate], list[dict[str, str]]]:
    """Fetch up to ``max_complements`` authorized 1-hop complements for ``selected``.

    Strictly enforces:
    - ``max_hops <= 1`` (never performs transitive graph diffusion);
    - ``edge_kind in ALLOWED_COMPLEMENT_EDGES`` (no similarity-only diffusion);
    - ``validity_status == "active"``;
    - M1 ``ReadContext`` visibility (fail-closed on missing or cross-scope rows).
    """
    if provider is None or max_hops <= 0 or max_complements <= 0 or not selected:
        return [], []

    seen_ids = {str(getattr(item, "source_id", "") or "") for item in selected}
    decisions: list[dict[str, str]] = []
    accepted: list[ComplementCandidate] = []

    raw_candidates = provider.fetch_for_anchors(selected)
    for cand in raw_candidates:
        if len(accepted) >= max_complements:
            break
        sid = str(cand.source_id or "").strip()
        if not sid or sid in seen_ids:
            continue
        if cand.edge_kind not in ALLOWED_COMPLEMENT_EDGES:
            decisions.append(
                {
                    "source_id": sid,
                    "edge_kind": str(cand.edge_kind or ""),
                    "status": "rejected",
                    "reason": "disallowed_edge_kind",
                }
            )
            continue
        if str(cand.validity_status or "").strip().lower() != "active":
            decisions.append(
                {
                    "source_id": sid,
                    "edge_kind": cand.edge_kind,
                    "status": "rejected",
                    "reason": "not_active",
                }
            )
            continue
        if limits_recall(reader):
            allowed = cand.memory_scope is not None and is_visible(cand.memory_scope, reader)
        elif reader is not None:
            allowed = True
        else:
            allowed = _unscoped_visible(cand.memory_scope)
        if not allowed:
            decisions.append(
                {
                    "source_id": sid,
                    "edge_kind": cand.edge_kind,
                    "status": "rejected",
                    "reason": "scope_denied",
                }
            )
            continue

        seen_ids.add(sid)
        accepted.append(cand)
        decisions.append(
            {
                "source_id": sid,
                "edge_kind": cand.edge_kind,
                "status": "accepted",
                "reason": "authorized_1hop",
            }
        )

    return accepted, decisions


class PgBoundedComplementProvider:
    """Read-only PostgreSQL 1-hop complement provider for M2.

    Queries:
    - ``public.memory_relations`` (``supersedes`` / ``withdraws`` / ``corrects``)
      for selected ``active_memory`` anchors;
    - immediate adjacent ``public.qa_pairs`` rows in the same ``session_id`` for
      selected ``qa`` anchors (filtered by ``qa_scope_sql_filter`` and
      ``derived_memory_invalidations``).
    """

    def __init__(
        self,
        pg: Any,
        reader: ReadContext | None = None,
        deadline: Any = None,
    ) -> None:
        self._pg = pg
        self._reader = reader
        self._deadline: PrefetchDeadline | None = coerce_deadline(deadline)

    def _check_deadline(self, context: str) -> None:
        if self._deadline is not None:
            self._deadline.check(context=context)

    def _lease_conn(self):
        if self._pg is None:
            return None, None
        bound = self._deadline
        pg = self._pg
        if bound is not None:
            bound.check(context="PgBoundedComplementProvider.lease")
            pg = bind_store_deadline(pg, bound)
        pool = getattr(pg, "pool", None)
        target = pool if (pool is not None and callable(getattr(pool, "lease", None))) else pg
        lease_fn = getattr(target, "lease", None)
        if callable(lease_fn):
            raw_target = target._pool if isinstance(target, DeadlinePoolView) else target
            if bound is not None and not isinstance(target, DeadlinePoolView):
                target = DeadlinePoolView(target, bound)
            try:
                cm = target.lease(timeout=2.0)
            except TypeError:
                if bound is not None:
                    bound.check(context="PgBoundedComplementProvider.lease")
                if target is not raw_target:
                    try:
                        cm = raw_target.lease(timeout=2.0)
                    except TypeError:
                        cm = raw_target.lease()
                else:
                    cm = raw_target.lease()
            if hasattr(cm, "__enter__"):
                obj = cm.__enter__()
                return cm, getattr(obj, "connection", obj)
            return cm, getattr(cm, "connection", cm)
        connect_fn = getattr(pg, "_connect", None)
        if callable(connect_fn):
            return None, connect_fn()
        return None, None

    def fetch_for_anchors(self, anchors: Sequence[Any]) -> list[ComplementCandidate]:
        self._check_deadline("PgBoundedComplementProvider.fetch_for_anchors")
        mem_ids = [
            str(getattr(a, "source_id", "") or "")
            for a in anchors
            if getattr(a, "kind", "") == "active_memory" and str(getattr(a, "source_id", "") or "")
        ]
        qa_ids = []
        for a in anchors:
            sid = str(getattr(a, "source_id", "") or "")
            if getattr(a, "kind", "") == "qa" and sid.startswith("qa_") and sid[3:].isdigit():
                qa_ids.append(int(sid[3:]))

        if not mem_ids and not qa_ids:
            return []

        self._check_deadline("PgBoundedComplementProvider.lease")
        cm, conn = self._lease_conn()

        out: list[ComplementCandidate] = []
        try:
            if conn is None:
                return []
            with conn.cursor() as cur:
                if mem_ids:
                    self._check_deadline("PgBoundedComplementProvider.memory_relations")
                    out.extend(self._fetch_memory_relations(cur, mem_ids))
                if qa_ids:
                    self._check_deadline("PgBoundedComplementProvider.adjacent_qas")
                    out.extend(self._fetch_adjacent_qas(cur, qa_ids))
        except PrefetchDeadlineExceeded:
            try:
                if conn is not None and getattr(conn, "autocommit", None) is not True:
                    conn.rollback()
            except Exception:
                pass
            raise
        except Exception as exc:
            try:
                if conn is not None and getattr(conn, "autocommit", None) is not True:
                    conn.rollback()
            except Exception:
                pass
            if self._deadline is not None and (
                is_statement_timeout_error(exc) or self._deadline.is_exceeded()
            ):
                raise PrefetchDeadlineExceeded(
                    f"prefetch internal deadline exceeded in PgBoundedComplementProvider: {exc}",
                    deadline=self._deadline,
                    context="PgBoundedComplementProvider.fetch_for_anchors",
                ) from exc
            logger.debug("PgBoundedComplementProvider skipped: %s", exc)
            return []
        finally:
            if cm is not None:
                exit_fn = getattr(cm, "__exit__", None)
                if callable(exit_fn):
                    exit_fn(None, None, None)
                elif hasattr(cm, "close"):
                    cm.close()
        return out

    def _fetch_memory_relations(self, cur: Any, mem_ids: list[str]) -> list[ComplementCandidate]:
        self._check_deadline("PgBoundedComplementProvider.memory_relations.regclass")
        cur.execute("SELECT to_regclass('public.memory_relations'), to_regclass('public.explicit_memories')")
        row = cur.fetchone()
        if not row or not row[0] or not row[1]:
            return []
        self._check_deadline("PgBoundedComplementProvider.memory_relations.select")
        cur.execute(
            """
            SELECT r.from_memory_id, r.to_memory_id, r.relation_type,
                   e.memory_id, e.title, e.content, e.status, e.provenance
              FROM public.memory_relations r
              JOIN public.explicit_memories e
                ON (e.memory_id = r.to_memory_id OR e.memory_id = r.from_memory_id)
             WHERE (r.from_memory_id = ANY(%s) OR r.to_memory_id = ANY(%s))
               AND r.relation_type IN ('supersedes', 'withdraws')
               AND e.status = 'active'
            """,
            (mem_ids, mem_ids),
        )
        anchor_set = set(mem_ids)
        results: list[ComplementCandidate] = []
        for src_id, tgt_id, rel_type, mid, title, content, status, prov in cur.fetchall():
            if mid in anchor_set:
                continue
            anchor = src_id if src_id in anchor_set else tgt_id
            scope = _decode_provenance_scope(prov)
            results.append(
                ComplementCandidate(
                    source_id=str(mid),
                    kind="active_memory",
                    title=str(title or ""),
                    content=str(content or ""),
                    edge_kind="revision_relation",
                    anchor_source_id=str(anchor),
                    memory_scope=scope,
                    validity_status=str(status or "active"),
                    source_family=f"mem:{mid}",
                    metadata={"relation_type": str(rel_type or "")},
                )
            )
        return results

    def _fetch_adjacent_qas(self, cur: Any, qa_ids: list[int]) -> list[ComplementCandidate]:
        self._check_deadline("PgBoundedComplementProvider.adjacent_qas.regclass")
        cur.execute("SELECT to_regclass('public.qa_pairs'), to_regclass('public.derived_memory_invalidations')")
        tbl_row = cur.fetchone()
        if not tbl_row or not tbl_row[0]:
            return []
        has_inv = bool(tbl_row[1])
        resolved = resolve_qa_scope_sql_filter(cur, self._reader, alias="q")
        if resolved.fail_closed:
            return []
        has_scope = resolved.has_scope_columns
        scope_sql, scope_params = (
            (resolved.sql, resolved.params) if resolved.sql else ("TRUE", ())
        )
        inv_sql = (
            "AND NOT EXISTS (SELECT 1 FROM public.derived_memory_invalidations d WHERE d.canonical_qa_id = q.id)"
            if has_inv
            else ""
        )
        scope_cols = (
            "q.scope, q.project_id, q.agent_id"
            if has_scope
            else "NULL::text, NULL::text, NULL::text"
        )
        self._check_deadline("PgBoundedComplementProvider.adjacent_qas.select")
        cur.execute(
            f"""
            WITH anchors AS (
                SELECT id AS anchor_id, session_id
                  FROM public.qa_pairs
                 WHERE id = ANY(%s)
                   AND COALESCE(btrim(session_id), '') <> ''
            )
            SELECT DISTINCT ON (q.id)
                   a.anchor_id, q.id, q.timestamp, q.question, q.answer, q.session_id,
                   {scope_cols}
              FROM anchors a
              JOIN public.qa_pairs q ON q.session_id = a.session_id
             WHERE q.id IN (a.anchor_id - 1, a.anchor_id + 1)
               AND q.answer IS NOT NULL
               AND COALESCE(q.session_id, '') NOT LIKE '%%.trajectory%%'
               AND {scope_sql}
               {inv_sql}
             ORDER BY q.id ASC
            """,
            (qa_ids, *scope_params),
        )
        results: list[ComplementCandidate] = []
        for aid, qid, qts, qq, qa_ans, qsess, qscope, qpid, qaid in cur.fetchall():
            if has_scope:
                sc_name = str(qscope or "").strip().lower()
                if not sc_name:
                    ms: MemoryScope | None = None
                else:
                    ms = MemoryScope(
                        scope=sc_name,
                        project_id=str(qpid or "").strip(),
                        agent_id=str(qaid or "").strip(),
                        session_id=str(qsess or "").strip(),
                    )
            else:
                ms = None
            q_str = str(qq or "")
            a_str = str(qa_ans or "")
            results.append(
                ComplementCandidate(
                    source_id=f"qa_{qid}",
                    kind="qa",
                    title=q_str[:50],
                    content=f"[{str(qts or '')}] Q: {q_str}\nA: {a_str}",
                    edge_kind="authorized_adjacent",
                    anchor_source_id=f"qa_{aid}",
                    memory_scope=ms,
                    validity_status="active",
                    part_key=f"qa:{qid}",
                    source_family=f"session:{qsess}",
                    metadata={"session_id": str(qsess or "")},
                )
            )
        return results


_SINGLE_QA_RANGE_RE = re.compile(r"^[\[(]\s*(\d+)\s*,\s*(\d+)\s*[\])]$")


def _single_qa_from_range(qa_range: Any) -> str | None:
    """Extract a canonical QA id when ``qa_range`` represents exactly one QA."""
    if qa_range is None:
        return None
    if isinstance(qa_range, str):
        raw = qa_range.strip()
        m = _SINGLE_QA_RANGE_RE.match(raw)
        if not m:
            return None
        lo = int(m.group(1)) + (0 if raw[0] == "[" else 1)
        hi = int(m.group(2)) - (0 if raw[-1] == "]" else 1)
        return str(lo) if lo == hi else None
    lower = getattr(qa_range, "lower", None)
    upper = getattr(qa_range, "upper", None)
    if isinstance(lower, int) and isinstance(upper, int):
        lo = lower + (0 if getattr(qa_range, "lower_inc", True) else 1)
        hi = upper - (0 if getattr(qa_range, "upper_inc", False) else 1)
        return str(lo) if lo == hi else None
    return None


def _canonical_source_family_from_id(raw_id: str, kind: str = "") -> str:
    """Normalize a cross-lane source identifier to a canonical ``source_family`` key."""
    base = str(raw_id or "").split("#", 1)[0].strip()
    if not base:
        return ""
    if base.startswith("qa_") and len(base) > 3:
        return f"qa:{base[3:]}"
    if base.startswith("qa:") and len(base) > 3:
        return f"qa:{base[3:]}"
    if base.startswith("mem_") and len(base) > 4:
        return f"mem:{base}"
    if base.startswith("mem:") and len(base) > 4:
        return base
    if base.startswith("topic_") and len(base) > 6:
        return f"topic:{base[6:]}"
    if base.startswith("topic:") and len(base) > 6:
        return f"topic:{base[6:]}"
    if base.startswith(("stream:", "doc:", "session:")):
        return base
    if kind == "card":
        return f"topic:{base}"
    return ""


def hit_part_key(hit: Any) -> str:
    """Derive a complementary segment key from ``matched_span`` (or explicit ``part_key``), else ``""``."""
    explicit_part = getattr(hit, "part_key", None)
    if isinstance(explicit_part, str) and explicit_part.strip():
        return explicit_part.strip()
    span = getattr(hit, "matched_span", None)
    if isinstance(span, Mapping):
        start = span.get("start")
        end = span.get("end")
        if start is not None or end is not None:
            return f"span:{start}:{end}"
    return ""


def hit_provenance_tuple(hit: Any, *, demoted_sids: set[str] | None = None) -> tuple[str, str, str, str]:
    """Derive ``(source_family, source_status, validity_status, scope_status)`` without I/O."""
    sid = str(getattr(hit, "source_id", "") or "")
    kind = str(getattr(hit, "kind", "") or "")
    ms = getattr(hit, "memory_scope", None)
    if ms is not None and getattr(ms, "scope", None):
        scope_status = "verified"
    elif kind == "active_memory":
        scope_status = "missing"
    else:
        scope_status = "unscoped"

    explicit_validity = str(getattr(hit, "validity_status", "") or "").strip().lower()
    if explicit_validity in ("invalidated", "withdrawn", "superseded"):
        validity_status = explicit_validity
    elif demoted_sids and sid in demoted_sids:
        validity_status = "superseded"
    elif getattr(hit, "superseded_claims", None) and not getattr(hit, "active_claims", None):
        validity_status = "superseded"
    else:
        validity_status = "active"

    # 1. Explicit provenance fields on hit (highest priority).
    explicit_family = str(getattr(hit, "source_family", "") or "").strip()
    explicit_status = str(getattr(hit, "source_status", "") or "").strip()
    if explicit_family:
        norm_status = "ok" if (not explicit_status or explicit_status.lower() == "ok") else explicit_status
        return explicit_family, norm_status, validity_status, scope_status
    if explicit_status:
        return "", explicit_status, validity_status, scope_status

    # 2. Structured provenance mapping on hit (e.g., canonical stream/doc/QA provenance).
    prov = getattr(hit, "provenance", None)
    if isinstance(prov, Mapping):
        prov_family = str(prov.get("source_family") or "").strip()
        if prov_family:
            return prov_family, "ok", validity_status, scope_status
        p_host = str(prov.get("host") or "").strip()
        p_sess = str(prov.get("session_id") or "").strip()
        p_evt = str(prov.get("event_id") or "").strip()
        if p_host and p_host.lower() != "legacy" and p_sess and p_evt:
            return f"stream:{p_host}:{p_sess}:{p_evt}", "ok", validity_status, scope_status
        p_qa = prov.get("source_qa_id")
        if p_qa is not None and str(p_qa).strip():
            return f"qa:{str(p_qa).strip()}", "ok", validity_status, scope_status
        p_doc = str(prov.get("source_doc_id") or prov.get("parent_source_id") or "").strip()
        if p_doc:
            canon = _canonical_source_family_from_id(p_doc) or f"doc:{p_doc}"
            return canon, "ok", validity_status, scope_status

    # 3. Direct provenance attributes on hit (QA id or single-QA provenance range).
    direct_qa_id = getattr(hit, "source_qa_id", None)
    if direct_qa_id is not None and str(direct_qa_id).strip():
        return f"qa:{str(direct_qa_id).strip()}", "ok", validity_status, scope_status
    single_qa = _single_qa_from_range(getattr(hit, "source_qa_range", None))
    if single_qa is not None:
        return f"qa:{single_qa}", "ok", validity_status, scope_status

    # 4. Canonical cross-lane source_id normalization; unknown when provenance is absent.
    source_family = _canonical_source_family_from_id(sid, kind=kind)
    if source_family:
        source_status = "ok"
    else:
        source_family = ""
        source_status = "unknown"

    return source_family, source_status, validity_status, scope_status


def run_shadow_comparison(
    ranked_hits: Sequence[Any],
    *,
    query: str,
    limit: int,
    rerank_top_n: int = 30,
    rerank_window: bool = True,
    dedupe_sources: bool = True,
    demoted_sids: set[str] | None = None,
    is_historical: bool = False,
) -> dict[str, Any]:
    """Run a pure in-memory M2 shadow comparison over already-ranked hits.

    Zero extra DB queries, zero extra HTTP rerank calls, and zero score fabrication.
    """
    cap = max(int(limit or 0), 0)
    top_n = max(int(rerank_top_n or 0), 0)

    cands: list[EvidenceCandidate] = []
    window_rescued_ids: list[str] = []
    long_docs_count = 0

    for idx, h in enumerate(ranked_hits):
        sid = str(getattr(h, "source_id", "") or "")
        text = str(getattr(h, "content", "") or getattr(h, "content_preview", "") or "")
        fam, src_st, val_st, sc_st = hit_provenance_tuple(h, demoted_sids=demoted_sids)
        rr = getattr(h, "rerank_score", None)
        eff_score = float(rr) if rr is not None else float(getattr(h, "rrf_score", 0.0) or 0.0)
        if rerank_window and idx < top_n and len(text) > 2000:
            long_docs_count += 1
            win = build_rerank_window(text, query, max_chars=2000)
            if win.strategy == "query_aligned_window":
                window_rescued_ids.append(sid)
        cands.append(
            EvidenceCandidate(
                source_id=sid,
                kind=str(getattr(h, "kind", "") or ""),
                content=text,
                score=eff_score,
                rerank_score=float(rr) if rr is not None else None,
                source_family=fam,
                source_status=src_st,
                part_key=hit_part_key(h),
                validity_status=val_st,
                scope_status=sc_st,
                is_authoritative=(getattr(h, "kind", "") in ("qa", "active_memory")),
                payload=h,
            )
        )

    baseline_ids = [c.source_id for c in cands[:cap]]
    outcome = select_effective_evidence(
        cands, limit=cap, dedupe_sources=dedupe_sources, suppress_stale=not is_historical
    )
    shadow_ids = [c.source_id for c in outcome.selected]
    return {
        "baseline_count": len(baseline_ids),
        "shadow_count": len(shadow_ids),
        "changed": baseline_ids != shadow_ids,
        "added_ids": [sid for sid in shadow_ids if sid not in set(baseline_ids)],
        "dropped_ids": [c.source_id for c, _ in outcome.dropped[:16]],
        "same_source_ratio": outcome.same_source_ratio,
        "valid_state_ratio": outcome.valid_state_ratio,
        "stale_suppressed_count": outcome.stale_count,
        "deduped_count": outcome.deduped_count,
        "long_docs_in_rerank": long_docs_count,
        "window_rescued_count": len(window_rescued_ids),
        "window_rescued_ids": window_rescued_ids[:16],
        "missing_rerank_ids": outcome.missing_rerank_ids[:16],
    }
