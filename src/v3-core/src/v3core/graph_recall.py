"""图谱索引接入 — 召回加分项 (五合一架构第 3 步)

沿边找关联节点: 输入 topic_id 集合, 返回 1 跳关联 topic 的标题/摘要。
recall_pool 命中主卡后, 用关联提示补全上下文 (不改变主排序)。
"""
from __future__ import annotations
import contextlib
import logging
from typing import Any

from ._deadline import PrefetchDeadlineExceeded, bind_store_deadline, coerce_deadline
from .reliability.redaction import format_safe_exception

logger = logging.getLogger("v3core.graph_index")

# 边类型白名单 — 实际图谱边的类型 (2026-08-08 实测):
#   HAS_ENTRY: topic -> entry (主题含条目, 链式溯源主边)
#   MENTIONS_TOPIC: entry -> topic (条目提到主题, 反向关联)
#   OBSERVED_IN: 观察记录关联
# 关联召回用 MENTIONS_TOPIC (entry->topic 的交叉关联) + OBSERVED_IN
_REL_EDGE_TYPES = {"MENTIONS_TOPIC", "OBSERVED_IN"}


class _ConnLeaseAdapter:
    """Thin lease adapter for raw/direct DBAPI connections."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    @contextlib.contextmanager
    def lease(self, timeout: float | None = None):
        yield self._conn


@contextlib.contextmanager
def _graph_conn_ctx(pg: Any, deadline=None):
    """Acquire a DBAPI connection from a pool, store, or raw connection."""
    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="graph_recall.fetch_related_topics")
        pg = bind_store_deadline(pg, bound)
    if pg is None:
        yield None
        return
    lease_fn = getattr(pg, "lease", None)
    if callable(lease_fn):
        with lease_fn() as leased:
            yield getattr(leased, "connection", leased)
        return
    if hasattr(pg, "_connect") and callable(getattr(pg, "_connect", None)):
        yield pg._connect()
        return
    if hasattr(pg, "cursor"):
        yield pg
        return
    yield None


def _hydrate_and_filter(
    cur: Any,
    candidates: list[dict],
    *,
    suppressed_ids: set[str],
    limit: int,
) -> list[dict]:
    """Hydrate titles from active topics and drop inactive, M03-suppressed, or legacy candidates."""
    if not candidates:
        return []
    deduped: list[dict] = []
    seen: set[str] = set()
    for cand in candidates:
        tid = cand.get("topic_id")
        if tid is None:
            continue
        tid_str = str(tid)
        if tid_str in seen or tid_str in suppressed_ids:
            continue
        seen.add(tid_str)
        deduped.append({"topic_id": tid, "title": cand.get("title") or ""})
    if not deduped:
        return []

    rel_ids = [o["topic_id"] for o in deduped]
    legacy_ids: set[str] = set()
    from .topic_v2 import _has_pg_claims_tables, legacy_candidate_topic_ids

    if _has_pg_claims_tables(cur):
        legacy_ids = legacy_candidate_topic_ids(cur, topic_ids=rel_ids)

    cur.execute(
        "SELECT topic_id, title FROM topics "
        "WHERE topic_id = ANY(%s) AND status='active'",
        (rel_ids,),
    )
    active_title_map = {str(r[0]): (r[1] or "") for r in (cur.fetchall() or ()) if r and r[0] is not None}

    out: list[dict] = []
    for o in deduped:
        tid_str = str(o["topic_id"])
        if tid_str in suppressed_ids or tid_str in legacy_ids:
            continue
        if tid_str not in active_title_map:
            continue
        out.append({"topic_id": o["topic_id"], "title": active_title_map[tid_str]})
        if len(out) >= limit:
            break
    return out


def fetch_related_topics(pg, topic_ids: list[str], limit: int = 5, *, deadline=None) -> list[dict]:
    """输入 topic_id 列表, 返回共现关联 topic 的 {topic_id, title}。

    2026-08-08: 五合一架构第 3 步 — 图谱做索引 (关联路径), 状态卡提供内容。
    2026-08-11: 改为两跳共现 — MENTIONS_TOPIC 边是 note→topic 单向,
       topic 之间无直接边; 正确路径: topic →(反向 MENTIONS_TOPIC)→ note
       →(正向 MENTIONS_TOPIC)→ 其他 topic (同一版印里被一起提炼 = 共现关联)。
    只走 REL 边; 找不到关联时返回 [] (尽力而为, 不阻塞主召回)。
    """
    if not pg or not topic_ids:
        return []
    max_limit = max(int(limit), 1)
    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="graph_recall.fetch_related_topics")
        pg = bind_store_deadline(pg, bound)

    from .derived_invalidation import DERIVED_KIND_TOPIC
    from .derived_suppression import log_degraded, read_suppression

    try:
        with _graph_conn_ctx(pg, deadline=bound) as conn:
            if not conn:
                return []
            if callable(getattr(pg, "lease", None)) or callable(getattr(pg, "open_side_connection", None)):
                sup = read_suppression(pg, DERIVED_KIND_TOPIC)
            else:
                sup = read_suppression(_ConnLeaseAdapter(conn), DERIVED_KIND_TOPIC)
            log_degraded(sup, "graph_recall.fetch_related_topics", logger)
            suppressed_ids = {str(x) for x in sup.ids if x is not None}

            fetch_limit = max(max_limit * 3, max_limit + len(suppressed_ids) + 5)
            cur = conn.cursor()
            # 1. 找输入 topic 的节点 ID
            cur.execute(
                "SELECT node_id FROM v3_graph_nodes "
                "WHERE source_table='topics' AND source_id = ANY(%s) LIMIT %s",
                (list(topic_ids), max(len(topic_ids) * 2, 10)),
            )
            node_ids = [r[0] for r in (cur.fetchall() or ())]
            if not node_ids:
                return []
            # 2. 两跳共现: topic → note (反向 MENTIONS_TOPIC) → 其他 topic (正向)
            #    同一印里被一起提炼的主题 = 共现关联 (观察者候选召回的代码真值)
            cur.execute(
                "SELECT DISTINCT n2.source_id, n2.title "
                "FROM v3_graph_edges e1 "
                "JOIN v3_graph_edges e2 ON e2.from_node = e1.from_node "
                "JOIN v3_graph_nodes n2 ON n2.node_id = e2.to_node "
                "WHERE e1.edge_type = 'MENTIONS_TOPIC' "
                "  AND e2.edge_type = 'MENTIONS_TOPIC' "
                "  AND e1.to_node = ANY(%s) "
                "  AND n2.source_table = 'topics' "
                "  AND n2.source_id <> ALL(%s) "
                "LIMIT %s",
                (node_ids, list(topic_ids), fetch_limit),
            )
            rows = cur.fetchall() or ()
            candidates = [{"topic_id": source_id, "title": title or ""} for source_id, title in rows]
            out = _hydrate_and_filter(
                cur, candidates, suppressed_ids=suppressed_ids, limit=max_limit
            )
            # 3. 若共现为空, 兜底 OBSERVED_IN 一跳: topic 所在印覆盖的 QA 关联其他 topic
            #    (同一观察窗口内出现的主题, 间接共现; MENTIONS_TOPIC 方向为 entry -> topic)
            if not out:
                cur.execute(
                    "SELECT DISTINCT n2.source_id, n2.title "
                    "FROM v3_graph_edges e1 "
                    "JOIN v3_graph_edges e2 ON e2.from_node = e1.from_node "
                    "JOIN v3_graph_nodes n2 ON n2.node_id = e2.to_node "
                    "WHERE e1.edge_type = 'OBSERVED_IN' "
                    "  AND e2.edge_type = 'MENTIONS_TOPIC' "
                    "  AND e1.to_node = ANY(%s) "
                    "  AND n2.source_table = 'topics' "
                    "  AND n2.source_id <> ALL(%s) "
                    "LIMIT %s",
                    (node_ids, list(topic_ids), fetch_limit),
                )
                rows = cur.fetchall() or ()
                candidates = [{"topic_id": source_id, "title": title or ""} for source_id, title in rows]
                out = _hydrate_and_filter(
                    cur, candidates, suppressed_ids=suppressed_ids, limit=max_limit
                )
            return out
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        logger.debug("fetch_related_topics failed: %s", format_safe_exception(e, max_len=120))
        return []


def format_related_hint(related: list[dict]) -> str:
    """格式化为注入提示 (短, 不占预算)"""
    if not related:
        return ""
    lines = ["", "【关联主题】(图谱索引, 可能相关)"] 
    for r in related[:5]:
        lines.append(f"- {r.get('title', '')}")
    return "\n".join(lines)
