"""chain_recall -- A-path three-layer diffusion recall (v3 memory v4 plan).

Design intent:
  Path A -- effective-pool-segment (anchor) -> bei (diffusion) -> trace
  (raw dialogue). Three-layer chained recall. Outperforms flat RRF ranking
  by one extra semantic depth. Verified in 6/30 experiment: recall@5
  improved over flat RRF.

    1. Anchor: query embedding -> topics top-1 (cosine >= threshold).
    2. Diffusion: anchor -> premise cards + topics top-N.
    3. Traces: per-card embedding -> topic_entries top-K.
    4. If anchor cosine < 0.5: fallback to Path B (multi-path recall + RRF).
    5. If PG unavailable: fallback to file keyword search.

Output shape: {query, type: chain|fallback, anchor, cards, traces}
  - type=chain    -> Path A succeeded
  - type=fallback -> Path B (fallback), cards is B-path result
  - type=fallback + warning=pg_unavailable -> file keyword fallback

Extracted from ``v3core.recall_pool`` (Stage 1a). Patchable helpers are
resolved lazily through the ``v3core.recall_pool`` facade (via ``hooks``)
to avoid circular imports and preserve existing test monkeypatches.
"""
from __future__ import annotations

import contextlib
import logging
import math
from typing import Any

from ._deadline import (
    PrefetchDeadlineExceeded,
    bind_store_deadline,
    coerce_deadline,
)
from .memory_scope import ReadContext, recall_read_context
from .reliability.redaction import format_safe_exception

logger = logging.getLogger("v3core.recall_pool")


def _resolve_hooks(hooks: Any = None) -> Any:
    """Resolve the recall_pool facade lazily to avoid import cycles."""
    if hooks is not None:
        return hooks
    from . import recall_pool as _rp

    return _rp


# Anchor cosine threshold -- below this, anchor is untrusted; go to Path B
_CHAIN_ANCHOR_THRESHOLD = 0.5
# Anchor count -- default top-2 qualifying anchors for multi-session premise extraction
_CHAIN_ANCHOR_TOP_N = 2
# Card count -- how many cards per anchor
_CHAIN_CARDS_TOP_N = 5
# Trace count -- how many raw dialogues per card
_CHAIN_TRACES_PER_CARD = 2
# Default query weight when blending q_emb and card_emb for Step-3 trace retrieval
_CHAIN_TRACE_QUERY_WEIGHT = 0.7
# Bounded premise bonus added to query cosine when ranking merged premise + vector cards
_CHAIN_PREMISE_BONUS = 0.35


def _cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    """Compute pure-Python cosine similarity between two numeric sequences."""
    if not vec_a or not vec_b:
        return 0.0
    try:
        a = [float(x) for x in vec_a]
        b = [float(x) for x in vec_b]
    except (TypeError, ValueError):
        return 0.0
    if len(a) != len(b):
        return 0.0
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def _blend_trace_embedding(
    q_emb: Any,
    card_emb: Any,
    query_weight: float = _CHAIN_TRACE_QUERY_WEIGHT,
) -> list[float] | None:
    """Return an L2-normalized weighted blend of ``q_emb`` and ``card_emb``.

    Defaults to 0.7 * q_emb + 0.3 * card_emb. Falls back to ``q_emb`` when
    ``card_emb`` is missing, zero-norm, or has a mismatched dimension.
    """
    if not q_emb:
        if not card_emb:
            return None
        try:
            c_only = [float(x) for x in card_emb]
        except (TypeError, ValueError):
            return None
        c_norm = math.sqrt(sum(x * x for x in c_only))
        return [x / c_norm for x in c_only] if c_norm > 0.0 else c_only

    try:
        q_vec = [float(x) for x in q_emb]
    except (TypeError, ValueError):
        return None
    if not card_emb:
        return list(q_vec)
    try:
        c_vec = [float(x) for x in card_emb]
    except (TypeError, ValueError):
        return list(q_vec)
    if len(c_vec) != len(q_vec):
        return list(q_vec)

    q_norm = math.sqrt(sum(x * x for x in q_vec))
    c_norm = math.sqrt(sum(x * x for x in c_vec))
    if q_norm <= 0.0 or c_norm <= 0.0:
        return list(q_vec)

    w_q = min(max(float(query_weight), 0.0), 1.0)
    w_c = 1.0 - w_q
    blended = [
        w_q * (qv / q_norm) + w_c * (cv / c_norm)
        for qv, cv in zip(q_vec, c_vec)
    ]
    b_norm = math.sqrt(sum(x * x for x in blended))
    if b_norm <= 0.0:
        return list(q_vec)
    return [x / b_norm for x in blended]


def _resolve_anchor_top_n(config: Any, anchor_top_n: int | None = None) -> int:
    """Resolve Step-1 anchor count from explicit param, prefetch config, or module default."""
    if anchor_top_n is not None:
        try:
            return max(1, int(anchor_top_n))
        except (TypeError, ValueError):
            pass
    if config is not None:
        raw = None
        if isinstance(config, dict):
            pf = config.get("prefetch") or {}
            if isinstance(pf, dict):
                raw = pf.get("chain_anchor_top_n")
                if raw is None:
                    raw = pf.get("anchor_top_n")
        else:
            pf = getattr(config, "prefetch", None)
            if pf is not None:
                raw = getattr(pf, "chain_anchor_top_n", None)
                if raw is None:
                    raw = getattr(pf, "anchor_top_n", None)
        if raw is not None:
            try:
                return max(1, int(raw))
            except (TypeError, ValueError):
                pass
    return max(1, int(_CHAIN_ANCHOR_TOP_N))


def _trace_sort_key(item: dict) -> tuple:
    """Deterministic sort key for Step-3 traces: (-cosine, source_id, source_qa_id)."""
    qa_id = item.get("source_qa_id")
    if qa_id is None:
        qa_key: tuple[int, int, str] = (2, 0, "")
    else:
        try:
            qa_key = (0, int(qa_id), "")
        except (TypeError, ValueError):
            qa_key = (1, 0, str(qa_id))
    return (
        -float(item.get("cosine", 0.0)),
        str(item.get("source_id", "")),
        qa_key,
    )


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


class _ConnLeaseAdapter:
    """Thin lease adapter for raw/direct DBAPI connections passed to derived_suppression."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    @contextlib.contextmanager
    def lease(self, timeout: float | None = None):
        yield self._conn


def _read_chain_topic_suppression(pg: Any, *, deadline=None, where: str = "chain_recall"):
    """Read M03 topic suppressions via derived_suppression.read_suppression.

    Preserves PrefetchDeadlineExceeded propagation and emits visible
    ``suppression_degraded=True`` warnings on sidecar read failures.
    """
    from .derived_invalidation import DERIVED_KIND_TOPIC
    from .derived_suppression import DerivedSuppression, log_degraded, read_suppression

    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context=f"{where} topic suppression")
        pg = bind_store_deadline(pg, bound)

    if pg is None:
        return read_suppression(None, DERIVED_KIND_TOPIC)

    if callable(getattr(pg, "lease", None)) or callable(getattr(pg, "open_side_connection", None)):
        sup = read_suppression(pg, DERIVED_KIND_TOPIC)
    elif callable(getattr(pg, "_connect", None)) or hasattr(pg, "cursor"):
        try:
            conn = pg._connect() if callable(getattr(pg, "_connect", None)) else pg
        except PrefetchDeadlineExceeded:
            raise
        except Exception as exc:
            sup = DerivedSuppression(
                DERIVED_KIND_TOPIC, frozenset(), True, format_safe_exception(exc, max_len=200)
            )
        else:
            if conn is None:
                sup = DerivedSuppression(DERIVED_KIND_TOPIC, frozenset(), True, "no connection")
            else:
                sup = read_suppression(_ConnLeaseAdapter(conn), DERIVED_KIND_TOPIC)
    else:
        sup = read_suppression(pg, DERIVED_KIND_TOPIC)

    log_degraded(sup, where, logger)
    return sup


def _read_chain_invalidated_qa_ids(pg: Any, *, hooks: Any, deadline=None) -> tuple[frozenset[int], bool]:
    """Read permanently suppressed canonical_qa_id values from public.derived_memory_invalidations.

    Returns ``(qa_ids, degraded)``. Fails open visibly via
    ``derived_suppression.log_degraded`` on read errors and always propagates
    ``PrefetchDeadlineExceeded``.
    """
    from .derived_invalidation import _INVALIDATION_TABLE
    from .derived_suppression import DerivedSuppression, log_degraded

    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="chain_recall.traces qa suppression")
        pg = bind_store_deadline(pg, bound)

    if pg is None:
        return frozenset(), False

    try:
        with hooks._lease_pg_connection(pg, deadline=bound) as conn:
            if not conn:
                sup = DerivedSuppression("qa_pair", frozenset(), True, "no connection")
                log_degraded(sup, "chain_recall.traces", logger)
                return frozenset(), True
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT DISTINCT canonical_qa_id FROM {_INVALIDATION_TABLE} "
                        f"WHERE canonical_qa_id IS NOT NULL"
                    )
                    rows = cur.fetchall()
            except PrefetchDeadlineExceeded:
                raise
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                sup = DerivedSuppression(
                    "qa_pair", frozenset(), True, format_safe_exception(exc, max_len=200)
                )
                log_degraded(sup, "chain_recall.traces", logger)
                return frozenset(), True
    except PrefetchDeadlineExceeded:
        raise
    except Exception as exc:
        sup = DerivedSuppression(
            "qa_pair", frozenset(), True, format_safe_exception(exc, max_len=200)
        )
        log_degraded(sup, "chain_recall.traces", logger)
        return frozenset(), True

    qa_ids: set[int] = set()
    for row in rows or ():
        if row and row[0] is not None:
            try:
                qa_ids.add(int(row[0]))
            except (TypeError, ValueError):
                continue
    return frozenset(qa_ids), False


def _chain_search_by_embedding(
    pg,
    emb,
    table,
    kind,
    limit,
    exclude_qa_ids=None,
    *,
    hooks=None,
    suppressed_topic_ids=None,
    legacy_candidate_ids=None,
    deadline=None,
):
    """Search the current chain tables and return compact vector hits.

    ``topics`` supplies the anchor/card layer and ``topic_entries`` supplies
    the QA trace layer. Retired PG tables are intentionally not dispatched.
    """
    if not pg or not emb:
        return []
    h = _resolve_hooks(hooks)
    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context=f"chain_recall._chain_search_by_embedding:{table}")
        pg = bind_store_deadline(pg, bound)

    excluded_list = [int(x) for x in (exclude_qa_ids or [])]
    excluded_set = set(excluded_list)
    excluded_topic_set: set[str] = set()

    if table == "topics":
        if suppressed_topic_ids is None:
            sup = _read_chain_topic_suppression(
                pg, deadline=bound, where="chain_recall._chain_search_by_embedding"
            )
            excluded_topic_set.update(str(x) for x in sup.ids if x is not None)
        else:
            excluded_topic_set.update(str(x) for x in suppressed_topic_ids if x is not None)
        if legacy_candidate_ids is not None:
            excluded_topic_set.update(str(x) for x in legacy_candidate_ids if x is not None)
    elif table != "topic_entries":
        return []

    emb_str = "[" + ",".join(str(x) for x in emb) + "]"
    try:
        with h._lease_pg_connection(pg, deadline=bound) as conn:
            if not conn:
                return []
            if table == "topics" and legacy_candidate_ids is None:
                from .topic_v2 import _has_pg_claims_tables, legacy_candidate_topic_ids

                try:
                    with conn.cursor() as probe_cur:
                        if _has_pg_claims_tables(probe_cur):
                            excluded_topic_set.update(
                                str(x) for x in legacy_candidate_topic_ids(probe_cur) if x is not None
                            )
                except PrefetchDeadlineExceeded:
                    raise
                except Exception as exc:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    logger.debug(
                        "chain_recall: legacy_candidate_topic_ids probe failed: %s",
                        h._safe_err(exc)[:120],
                    )

            if table == "topics":
                excluded_topic_list = sorted(excluded_topic_set)
                if excluded_topic_list:
                    sql = (
                        "SELECT topic_id, COALESCE(title, %s), "
                        " LEFT(COALESCE(summary, '') || COALESCE(body, ''), 500),"
                        " 1 - (embedding <=> %s::vector) AS cosine,"
                        " COALESCE(body, '')"
                        " FROM topics WHERE status='active' AND embedding IS NOT NULL"
                        " AND NOT (topic_id = ANY(%s))"
                        " ORDER BY embedding <=> %s::vector ASC, topic_id ASC LIMIT %s"
                    )
                    sql_params = (
                        chr(34),
                        None,
                        excluded_topic_list,
                        None,
                        limit + len(excluded_topic_list),
                    )
                else:
                    sql = (
                        "SELECT topic_id, COALESCE(title, %s), "
                        " LEFT(COALESCE(summary, '') || COALESCE(body, ''), 500),"
                        " 1 - (embedding <=> %s::vector) AS cosine,"
                        " COALESCE(body, '')"
                        " FROM topics WHERE status='active' AND embedding IS NOT NULL"
                        " ORDER BY embedding <=> %s::vector ASC, topic_id ASC LIMIT %s"
                    )
                    sql_params = (chr(34), None, None, limit)
            else:
                # 2026-08-06: chain traces 用 topic_entries (QA 原文 + embedding)
                if excluded_list:
                    sql = (
                        "SELECT topic_id, LEFT(COALESCE(question, %s), 200),"
                        " LEFT(COALESCE(question, '') || ' ' || COALESCE(answer, ''), 500),"
                        " 1 - (embedding <=> %s::vector) AS cosine,"
                        " source_qa_id"
                        " FROM topic_entries WHERE embedding IS NOT NULL"
                        " AND (source_qa_id IS NULL OR NOT (source_qa_id = ANY(%s)))"
                        " ORDER BY embedding <=> %s::vector ASC, topic_id ASC, source_qa_id ASC NULLS LAST LIMIT %s"
                    )
                    sql_params = (chr(34), None, excluded_list, None, limit + len(excluded_list))
                else:
                    sql = (
                        "SELECT topic_id, LEFT(COALESCE(question, %s), 200),"
                        " LEFT(COALESCE(question, '') || ' ' || COALESCE(answer, ''), 500),"
                        " 1 - (embedding <=> %s::vector) AS cosine,"
                        " source_qa_id"
                        " FROM topic_entries WHERE embedding IS NOT NULL"
                        " ORDER BY embedding <=> %s::vector ASC, topic_id ASC, source_qa_id ASC NULLS LAST LIMIT %s"
                    )
                    sql_params = (chr(34), None, None, limit)

            resolved_params = tuple(emb_str if p is None else p for p in sql_params)
            with conn.cursor() as cur:
                cur.execute(sql, resolved_params)
                rows = cur.fetchall()
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        logger.warning("chain_recall: %s search failed: %s", table, h._safe_err(e)[:200])
        return []
    out = []
    for row in rows:
        if kind == "topic" and excluded_topic_set and row and row[0] is not None:
            if str(row[0]) in excluded_topic_set:
                continue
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
    if kind == "entry":
        out.sort(key=_trace_sort_key)
    elif kind == "topic":
        out.sort(key=lambda x: (-float(x.get("cosine", 0.0)), str(x.get("source_id", ""))))
    return out[:limit]


def _get_topic_embedding(pg, topic_id, *, hooks=None, deadline=None):
    """Fetch a topics row embedding -- used by the chain traces stage (2026-08-06)."""
    if pg is None:
        return None
    h = _resolve_hooks(hooks)
    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context=f"chain_recall._get_topic_embedding:{topic_id}")
        pg = bind_store_deadline(pg, bound)
    try:
        with h._lease_pg_connection(pg, deadline=bound) as conn:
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
        logger.debug("_get_topic_embedding(%s) failed: %s", topic_id, h._safe_err(e)[:100])
        return None


def chain_recall(query, pg=None, q_emb=None,
                 anchor_threshold=_CHAIN_ANCHOR_THRESHOLD,
                 cards_top_n=_CHAIN_CARDS_TOP_N,
                 traces_per_card=_CHAIN_TRACES_PER_CARD,
                 config=None, core=None, *, deadline=None, hooks=None,
                 read_context: ReadContext | None = None,
                 anchor_top_n=None):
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
        read_context: 可选显式 ReadContext — 非 None 时直接路由到 Path B
              `_chain_fallback_b`, 避免执行无作用域的 Path A topics 查询.

    Returns:
        dict {query, type, anchor, cards, traces, [warning], [error]}
    """
    if not query or not query.strip():
        return {"query": query or "", "type": "fallback", "error": "empty query", "cards": []}

    h = _resolve_hooks(hooks)
    deadline = coerce_deadline(deadline)
    if deadline is not None:
        deadline.check(context="chain_recall")
        pg = bind_store_deadline(pg, deadline)

    effective_read_context = (
        read_context
        if read_context is not None
        else recall_read_context(config if config is not None else getattr(core, "config", None))
    )
    if effective_read_context is not None:
        return _chain_fallback_b(
            query,
            pg,
            q_emb,
            reason="scoped_read_context",
            config=config,
            core=core,
            deadline=deadline,
            hooks=h,
            read_context=effective_read_context,
        )

    # Path 1: PG + embedding available -> try Path A
    if pg and h._pg_is_connected(pg, deadline) and q_emb:
        try:
            topic_sup = _read_chain_topic_suppression(
                pg, deadline=deadline, where="chain_recall"
            )
            suppressed_topic_ids = set(topic_sup.ids)
            suppression_degraded = bool(topic_sup.degraded)

            # Step 1: topics 锚点 top-K (2026-08-06: 观察者 v2 后 topics 是唯一索引, 旧 v3_effective 退役)
            resolved_anchor_top_n = _resolve_anchor_top_n(config, anchor_top_n=anchor_top_n)
            eff_hits = _chain_search_by_embedding(
                pg,
                q_emb,
                "topics",
                "topic",
                resolved_anchor_top_n,
                hooks=h,
                suppressed_topic_ids=suppressed_topic_ids,
                deadline=deadline,
            )
            if not eff_hits:
                return _chain_fallback_b(query, pg, q_emb, reason="no anchor in v3_effective", config=config, core=core, deadline=deadline, hooks=h)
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
                    hooks=h,
                )

            qualifying_anchors = [
                hit for hit in eff_hits if hit.get("cosine", 0.0) >= anchor_threshold
            ]

            # Step 1.5: 从所有满足阈值的锚点解析 premise 标注的卡片 ID (e1.py 注入的 HTML 注释)
            premise_ids: list[str] = []
            seen_premise_ids: set[str] = set()
            for idx, anc in enumerate(qualifying_anchors):
                if idx > 0 and deadline is not None:
                    deadline.check(context="chain_recall.extra_anchor_premises")
                anc_content = anc.get("raw_body") or anc.get("content_preview") or ""
                for pid in h._parse_premise_ids(anc_content):
                    pid_str = str(pid)
                    if pid_str in suppressed_topic_ids or pid_str in seen_premise_ids:
                        continue
                    seen_premise_ids.add(pid_str)
                    premise_ids.append(pid)

            premise_lookup_limit = max(cards_top_n, len(premise_ids))
            premise_cards = (
                h._chain_premise_lookup(pg, premise_ids, premise_lookup_limit, deadline=deadline)
                if premise_ids
                else []
            )
            if suppressed_topic_ids and premise_cards:
                premise_cards = [
                    c for c in premise_cards if str(c.get("source_id", "")) not in suppressed_topic_ids
                ]

            # Step 2: query embedding -> topics top-N (premise + vector 查询相关性合并排序)
            card_hits = _chain_search_by_embedding(
                pg,
                q_emb,
                "topics",
                "topic",
                cards_top_n,
                hooks=h,
                suppressed_topic_ids=suppressed_topic_ids,
                deadline=deadline,
            )
            cached_topic_embs: dict[Any, list[float] | None] = {}
            if premise_cards:
                merged_by_id: dict[Any, dict] = {}
                for vc in card_hits:
                    sid = vc["source_id"]
                    merged_by_id[sid] = dict(vc)
                for pc in premise_cards:
                    sid = pc["source_id"]
                    if sid in merged_by_id:
                        merged_by_id[sid]["matched_by"] = "premise"
                    else:
                        if deadline is not None:
                            deadline.check(context="chain_recall.premise_embedding")
                        p_emb = _get_topic_embedding(pg, sid, hooks=h, deadline=deadline)
                        cached_topic_embs[sid] = p_emb
                        q_cos = _cosine_similarity(q_emb, p_emb) if p_emb else 0.0
                        entry = dict(pc)
                        entry["cosine"] = q_cos
                        entry["matched_by"] = "premise"
                        if "raw_body" not in entry and "content" in entry:
                            entry["raw_body"] = entry["content"]
                        merged_by_id[sid] = entry

                def _card_rank_score(c: dict) -> float:
                    base_cos = float(c.get("cosine", 0.0))
                    bonus = _CHAIN_PREMISE_BONUS if c.get("matched_by") == "premise" else 0.0
                    return base_cos + bonus

                card_hits = sorted(
                    merged_by_id.values(),
                    key=lambda c: (-_card_rank_score(c), str(c.get("source_id", ""))),
                )[:cards_top_n]
            else:
                card_hits = sorted(
                    card_hits,
                    key=lambda c: (-float(c.get("cosine", 0.0)), str(c.get("source_id", ""))),
                )[:cards_top_n]
            if not card_hits:
                return _chain_fallback_b(query, pg, q_emb, reason="no cards for anchor", config=config, core=core, deadline=deadline, hooks=h)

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

            m03_inv_qa_ids, qa_sup_degraded = _read_chain_invalidated_qa_ids(
                pg, hooks=h, deadline=deadline
            )
            if qa_sup_degraded:
                suppression_degraded = True

            merged_exclude_qas: set[int] = set(m03_inv_qa_ids)
            if tv2_enabled and not is_hist_query and tv2_superseded_qa_ids:
                merged_exclude_qas.update(tv2_superseded_qa_ids)

            traces = {}
            exclude_qas = sorted(merged_exclude_qas) if merged_exclude_qas else None
            for card in card_hits:
                sid = card["source_id"]
                if sid in cached_topic_embs:
                    card_emb = cached_topic_embs[sid]
                else:
                    card_emb = _get_topic_embedding(pg, sid, hooks=h, deadline=deadline)
                trace_emb = _blend_trace_embedding(q_emb, card_emb)
                if not trace_emb:
                    continue
                msg_hits = _chain_search_by_embedding(
                    pg,
                    trace_emb,
                    "topic_entries",
                    "entry",
                    traces_per_card,
                    exclude_qa_ids=exclude_qas,
                    hooks=h,
                    deadline=deadline,
                )
                if msg_hits:
                    msg_hits.sort(key=_trace_sort_key)
                    traces[sid] = msg_hits[:traces_per_card]

            result = {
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
            if suppression_degraded:
                result["suppression_degraded"] = True
            return result
        except PrefetchDeadlineExceeded:
            raise
        except Exception as e:
            logger.warning("chain_recall: A path failed, fallback to B: %s", h._safe_err(e)[:200])
            return _chain_fallback_b(query, pg, q_emb, reason="A path error: " + h._safe_err(e)[:100], config=config, core=core, deadline=deadline, hooks=h)

    # Path 2: PG unavailable / no embedding -> file keyword fallback
    return _chain_fallback_file(query, pg, deadline=deadline, hooks=h)


def _chain_fallback_b(
    query,
    pg,
    q_emb,
    reason,
    config=None,
    core=None,
    *,
    deadline=None,
    hooks=None,
    read_context: ReadContext | None = None,
):
    """Path B fallback -- multi-path recall + RRF, wrapped as fallback shape

    core: 可选 V3Core 实例 — 透传给 recall_pool, 复用 _topic_recall 守护缓存.
    """
    h = _resolve_hooks(hooks)
    try:
        rp_kwargs = dict(
            query=query,
            card_index=None,
            pg=pg,
            q_emb=q_emb,
            limit=10,
            pg_was_connected=h._pg_is_connected(pg, deadline),
            config=config,
            core=core,
            deadline=deadline,
        )
        if read_context is not None:
            rp_kwargs["read_context"] = read_context
        hits, pg_fail = h.recall_pool(**rp_kwargs)
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        return {
            "query": query,
            "type": "fallback",
            "warning": "b_path_failed",
            "error": h._safe_err(e)[:200],
            "cards": [],
        }
    return {
        "query": query,
        "type": "fallback",
        "reason": reason,
        "pg_fail": pg_fail,
        "cards": [hit.to_dict() for hit in hits],
    }


# 文件扫描上限：兜底函数，PG 不可用时扫 file index。文件数可能几千，全扫耗时 5-6s。
# 优化：按 source_id 排序取前 FALLBACK_FILE_LIMIT 个（2000），覆盖绝大多数场景。
FALLBACK_FILE_LIMIT = 2000


def _chain_fallback_file(query, pg, *, deadline=None, hooks=None):
    """File keyword fallback -- when PG fully unavailable, scan file index by keyword.

    这是 prefetch 链路的最后兜底（PG 完全失败 → 降级到文件索引扫描）。
    实现：按 source_id 字典序取前 FALLBACK_FILE_LIMIT=2000 个文件，避免几千文件全扫拖死 prefetch。
    """
    h = _resolve_hooks(hooks)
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
        bigrams = h._cjk_bigrams(query)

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
            score = h._keyword_score(rel, meta, query_terms)
            if bigrams:
                score += h._cjk_bigram_score(meta, bigrams)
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
            "error": h._safe_err(e)[:200],
            "cards": [],
        }
    return {
        "query": query,
        "type": "fallback",
        "reason": "pg_unavailable",
        "warning": "pg_unavailable",
        "cards": scored,
    }
