"""topic_recall.py — 层次化主题召回

替换当前 lessons/decisions 卡级别搜索
查询流程：
  query → embedding → 匹配主题(cosine ≥0.6)
  ├─ 命中 → 沿 edges 找子簇 → 返回主题块+子簇列表
  └─ 未命中 → fallback 到现有卡级别搜索

冷启动优化（v3-fix-cold-start 2026-07-31）:
  - topic_matrix.npz + topic_meta.json 落盘缓存 → 第二次加载 < 200ms
  - _ensure_loaded 加 threading.Lock → 三个并发调用方只触发一次全量加载
  - 校验逻辑: topic_meta.json 中 source_count 与 PG COUNT(*) 一致才用缓存

用法:
  from .topic_recall import hierarchical_recall
  result = hierarchical_recall(query, top_k=3)
"""
import contextlib
import hashlib
import json
import logging
import os
import threading
from datetime import timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

from .embedding import call_embedding
from .topic_store import TopicStore
from .config import resolve_config, _resolve_data_dir
from .pg_pool import DEFAULT_LEASE_TIMEOUT
from ._deadline import (
    DeadlinePoolView,
    PrefetchDeadlineExceeded,
    coerce_deadline,
    is_statement_timeout_error,
)
from .reliability.redaction import format_safe_exception
from .memory_scope import (
    _is_real_pg_cursor,
    has_table_scope_columns,
    qa_scope_sql_filter,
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

logger = logging.getLogger("v3core.topic_recall")

# ── 默认参数（实验验证） ──
MATCH_THRESHOLD = 0.5
MAX_TOPICS = 3
MAX_SUBTOPICS = 3
MAX_CONTEXT_CHARS = 3000

# 模块级加载锁 — 跨实例互斥。
# 并发来源是不同 TopicRecall 实例 (prefetch 主线程 / SWR 刷新线程 / recall_pool 各自构造),
# 实例级锁管不住跨实例并发; 共享锁让同一时刻只有一个实例做 PG 全量加载,
# 后到的实例等锁后走 npz 缓存快路径 (毫秒级)。
_LOAD_LOCK = threading.Lock()

DB_PATH = lambda: str(_resolve_data_dir() / 'v3_topic_full.db')  # 生产 db; 历史 8286.db 实验名已废弃

# 落盘缓存文件名（按 profile 区分） — npz 存矩阵, json 存元信息
TOPIC_MATRIX_NAME = "topic_matrix.npz"
TOPIC_META_NAME = "topic_meta.json"
CANDIDATE_PROJECTION_VERSION = 2

# Bounds for the public.v3_graph_edges fallback in _load_edges_for_pg so
# foreground recall loads can never run an unbounded self-join across all
# graph edges when public.topic_edges is absent or empty.
GRAPH_FALLBACK_MAX_INPUT_EDGES = 2000
GRAPH_FALLBACK_MAX_FROM_NODES = 500
GRAPH_FALLBACK_MAX_GROUP_FANOUT = 32
GRAPH_FALLBACK_MAX_OUTPUT_EDGES = 1000


def _get_pg_conn():
    """从配置获取 PG 连接，失败返回 None"""
    try:
        cfg = resolve_config()
        if cfg and cfg.pg:
            import psycopg2
            return psycopg2.connect(
                host=cfg.pg.host,
                port=cfg.pg.port,
                dbname=cfg.pg.database,
                user=cfg.pg.user,
                password=cfg.pg.password,
            )
    except Exception as e:
        logger.debug("PG connect failed: %s", _safe_err(e)[:100])
    return None


class _ConnLeaseAdapter:
    """Thin lease adapter for a raw DBAPI connection yielded by ``TopicRecall.lease()``."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    @contextlib.contextmanager
    def lease(self, timeout: float | None = None):
        yield self._conn


def resolve_topic_recall(
    core: Any,
    embed_cfg: Optional[dict],
    *,
    pool: Any = None,
    deadline: Any = None,
) -> Any:
    """Reuse Runtime ``core.topic_recall_cache``, then legacy ``core._topic_recall``,
    else construct a local ``TopicRecall(embed_cfg, pool=pool)``.

    Mirrors ``recall_pool._resolve_topic_recall`` so unscoped search and prefetch
    tools share the warm Runtime cache instead of rebuilding per call.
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
                if deadline is None:
                    tr = getter()
                else:
                    try:
                        tr = getter(deadline=deadline)
                    except TypeError:
                        tr = getter()
                if tr is not None:
                    return tr
        tr = getattr(core, "_topic_recall", None)
        if tr is not None:
            if not getattr(tr, "_topics", None):
                ensure = getattr(tr, "_ensure_loaded", None)
                if callable(ensure):
                    if deadline is None:
                        ensure()
                    else:
                        try:
                            ensure(deadline=deadline)
                        except TypeError:
                            ensure()
            return tr
        if pool is None:
            pool = getattr(core, "pg_pool", None) or getattr(core, "_pg_pool", None)
    return TopicRecall(embed_cfg, pool=pool)


class TopicRecall:
    """层次化主题召回 — 支持 PG topics 表（优先） + SQLite 兜底"""

    def __init__(self, embed_cfg: dict = None, pool: Any = None):
        # None is an explicit disabled state; never turn it into a hand-built {}.
        self._embed_cfg = embed_cfg
        self._pool = pool
        self._store: Optional[TopicStore] = None
        self._pg_conn = None
        self._topics = []   # 缓存: [{id, title, summary, emb, body}]
        self._edges = []    # 缓存: [(source_id, target_id, weight)]
        # 优化: 矩阵化匹配 — match() 一次性算所有 cosine，避免 535 次 Python 循环 + 重算 norm
        self._emb_matrix: Optional[np.ndarray] = None   # shape (N, 1024)
        self._emb_norms: Optional[np.ndarray] = None    # shape (N,)
        # 冷启动并发保护: 三个调用方(prefetch 主线程 / SWR 刷新线程 / recall_pool)
        # 全部可能同时进入 _ensure_loaded; 锁保证只触发一次全量加载
        self._load_lock = threading.Lock()
        # 缓存落盘目录（走 config.base_path） — 用于 npz/json 快速恢复
        self._cache_dir = _resolve_data_dir()
        self._pg_watermark: Optional[dict[str, Any]] = None

    @property
    def pool(self) -> Any:
        """返回注入的连接池（如有）。"""
        return getattr(self, "_pool", None)

    def _resolve_bound_deadline(self, deadline: Any = None):
        bound = coerce_deadline(deadline)
        if bound is not None:
            return bound
        pool = getattr(self, "_pool", None)
        if isinstance(pool, DeadlinePoolView):
            return pool.deadline
        return None

    @contextlib.contextmanager
    def lease(self, timeout: float | None = DEFAULT_LEASE_TIMEOUT, *, deadline: Any = None):
        """获取一个 PostgreSQL 连接 lease 的上下文管理器。

        - 若注入了连接池 (_pool): 向池申请 lease, yield lease.connection, 并在 finally 中调用 lease.close()。
        - 若未注入连接池: 调用模块级 _get_pg_conn() 获取临时直连, yield 并在 finally 中关闭非 None 连接。
        """
        bound = self._resolve_bound_deadline(deadline)
        if bound is not None:
            bound.check(context="topic_recall.lease")
        pool = getattr(self, "_pool", None)
        if pool is not None:
            if bound is None:
                lease = pool.lease(timeout=timeout)
            else:
                try:
                    lease = pool.lease(timeout=timeout, deadline=bound)
                except TypeError:
                    try:
                        lease = pool.lease(timeout=timeout)
                    except TypeError:
                        lease = pool.lease()
            try:
                yield lease.connection
            finally:
                lease.close()
        else:
            conn = _get_pg_conn()
            try:
                yield conn
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

    def _ensure_loaded(self, *, deadline: Any = None):
        # 锁外快路径 — 已加载直接返回 (冷启动之后的常态)
        if self._topics:
            return

        bound = self._resolve_bound_deadline(deadline)
        if bound is not None:
            bound.check(context="topic_recall._ensure_loaded")

        # 锁内慢路径 — 跨实例互斥, 三个并发调用方只有一个会真正加载
        if bound is None:
            _LOAD_LOCK.acquire()
        else:
            remaining = bound.remaining()
            if remaining <= 0.0:
                bound.check(context="topic_recall._ensure_loaded lock")
            if not _LOAD_LOCK.acquire(timeout=remaining):
                bound.check(context="topic_recall._ensure_loaded lock")
                raise PrefetchDeadlineExceeded(
                    f"prefetch internal deadline exceeded waiting for topic_recall _LOAD_LOCK "
                    f"(remaining={bound.remaining():.3f}s, budget={bound.budget_s!r})",
                    deadline=bound,
                    context="topic_recall._ensure_loaded lock",
                )
        try:
            # 持锁线程可能已完成加载 — 二次检查
            if self._topics:
                return
            if bound is not None:
                bound.check(context="topic_recall._ensure_loaded after lock")

            # 优先尝试 npz 缓存快速恢复 (ms 级)
            if self._try_load_npz_cache(deadline=bound):
                return

            # 缓存失效 / 不存在 — 走原 PG / SQLite 全量加载路径
            self._load_from_source(deadline=bound)

            # 全量加载成功后落盘 npz 缓存 (供下次冷启动快速恢复)
            if self._topics and (bound is None or not bound.is_exceeded()):
                self._save_npz_cache(deadline=bound)
        finally:
            _LOAD_LOCK.release()

    def _try_load_npz_cache(self, *, deadline: Any = None) -> bool:
        """尝试从 npz 缓存恢复 — 失败返回 False 让上层走全量加载

        校验逻辑:
          1. topic_matrix.npz + topic_meta.json 两个文件都存在
          2. 两者 mtime 一致 (避免半写状态)
          3. topic_meta.json 中的 source_count 与 PG COUNT(*) 一致
          4. npz 中矩阵行数与 meta 中 len(ids) 一致

        返回 True 表示已成功从缓存恢复, self._topics / _emb_matrix 已填充.
        """
        npz_path = self._cache_dir / TOPIC_MATRIX_NAME
        meta_path = self._cache_dir / TOPIC_META_NAME
        if not (npz_path.exists() and meta_path.exists()):
            return False
        try:
            # mtime 一致性检查 — 避免半写文件
            if abs(npz_path.stat().st_mtime - meta_path.stat().st_mtime) > 1.0:
                logger.debug("topic_recall: cache mtime mismatch, fallback")
                return False

            # 读 meta json
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("candidate_projection_version") != CANDIDATE_PROJECTION_VERSION:
                return False  # pre-fix caches can still contain a provisional claim or count-only watermark
            cached_count = int(meta.get("source_count", -1))
            ids = meta.get("ids", [])
            titles = meta.get("titles", [])
            summaries = meta.get("summaries", [])
            bodies = meta.get("bodies", [])
            if cached_count < 0 or len(ids) != cached_count:
                return False

            # 与 PG 复合新鲜度水印校验 — 行数、MAX(updated_at) 或有序 (topic_id, updated_at) 指纹变化均失效
            pg_wm = self._pg_active_watermark(deadline=deadline)
            if pg_wm is not None:
                cached_wm = meta.get("source_watermark")
                if (
                    not isinstance(cached_wm, dict)
                    or cached_wm.get("count") != pg_wm["count"]
                    or cached_wm.get("max_updated_at") != pg_wm["max_updated_at"]
                    or cached_wm.get("fingerprint") != pg_wm["fingerprint"]
                ):
                    logger.info(
                        "topic_recall: cache stale (pg=%s, cached=%s), fallback",
                        pg_wm, cached_wm,
                    )
                    return False
                self._pg_watermark = pg_wm

            # 读 npz 矩阵
            with np.load(npz_path) as data:
                emb_matrix = data["emb_matrix"]
                emb_norms = data["emb_norms"]
            if emb_matrix.shape[0] != cached_count:
                return False

            # 恢复 self._topics (顺序与矩阵行严格对应)
            self._topics = []
            for i, tid in enumerate(ids):
                emb_row = emb_matrix[i]
                self._topics.append({
                    "id": tid,
                    "title": titles[i] if i < len(titles) else "",
                    "summary": summaries[i] if i < len(summaries) else "",
                    "emb": emb_row,
                    "body": bodies[i] if i < len(bodies) else "",
                })
            self._emb_matrix = emb_matrix
            self._emb_norms = emb_norms
            raw_edges = meta.get("edges")
            restored_edges = []
            if isinstance(raw_edges, list):
                for item in raw_edges:
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        try:
                            w = float(item[2]) if len(item) > 2 and item[2] is not None else 0.5
                        except (TypeError, ValueError):
                            w = 0.5
                        restored_edges.append((item[0], item[1], w))
            self._edges = restored_edges
            logger.info(
                "topic_recall: loaded %d topics (%d edges) from npz cache (fast path)",
                len(self._topics),
                len(self._edges),
            )
            return True
        except PrefetchDeadlineExceeded:
            raise
        except Exception as e:
            logger.warning("topic_recall: npz cache load failed, fallback: %s", _safe_err(e)[:100])
            return False

    def _save_npz_cache(self, *, deadline: Any = None) -> None:
        """落盘 npz 缓存 (供下次冷启动快速恢复)

        文件结构:
          topic_matrix.npz: emb_matrix (N, D) float32 + emb_norms (N,) float32
          topic_meta.json:  source_count / ids / titles / summaries / bodies

        写文件策略: 先写 .tmp 再 os.replace 原子替换, 避免半写文件被误读.
        """
        if not self._topics:
            return
        bound = self._resolve_bound_deadline(deadline)
        if bound is not None and bound.is_exceeded():
            return
        if self._emb_matrix is None or self._emb_norms is None:
            self._build_matrix()
            if self._emb_matrix is None:
                return
        try:
            import time as _time
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            npz_path = self._cache_dir / TOPIC_MATRIX_NAME
            meta_path = self._cache_dir / TOPIC_META_NAME

            # 收集元信息 — id 可能是 int 或 str (如 "cl_00000000_744df649"),
            # JSON 只能存一种类型, 这里统一转 str 存, 读回时再恢复
            ids = [str(t["id"]) for t in self._topics]
            titles = [t.get("title", "") for t in self._topics]
            summaries = [t.get("summary", "") for t in self._topics]
            bodies = [t.get("body", "") for t in self._topics]
            watermark = self._pg_watermark
            if watermark is None:
                watermark = self._pg_active_watermark(deadline=bound)
                self._pg_watermark = watermark
            meta = {
                "candidate_projection_version": CANDIDATE_PROJECTION_VERSION,
                "source_count": len(self._topics),
                "source_watermark": watermark,
                "ids": ids,
                "titles": titles,
                "summaries": summaries,
                "bodies": bodies,
                "edges": [[str(s), str(t), float(w)] for s, t, w in self._edges],
                "dim": int(self._emb_matrix.shape[1]) if self._emb_matrix.ndim == 2 else 0,
                "saved_at": _time.time(),
            }

            # 先写 .tmp (npz 后缀), 然后原子 rename
            # 注意: np.savez 要求文件名以 .npz 结尾 (否则静默失败不写文件),
            #       所以临时名是 *.tmp.npz (保留 .npz 后缀), 不是 *.npz.tmp
            tmp_npz = str(npz_path)[:-4] + ".tmp.npz"
            tmp_meta = str(meta_path) + ".tmp"
            np.savez(
                tmp_npz,
                emb_matrix=self._emb_matrix,
                emb_norms=self._emb_norms,
            )
            with open(tmp_meta, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False)
            os.replace(tmp_npz, str(npz_path))
            os.replace(tmp_meta, str(meta_path))
            logger.info(
                "topic_recall: saved npz cache (%d topics, %s)",
                len(self._topics), npz_path,
            )
        except Exception as e:
            logger.warning("topic_recall: npz cache save failed: %s", _safe_err(e)[:100])

    @staticmethod
    def _normalize_updated_at(val: Any) -> str:
        if val is None:
            return ""
        astimezone = getattr(val, "astimezone", None)
        tzinfo = getattr(val, "tzinfo", None)
        if callable(astimezone) and tzinfo is not None:
            return str(astimezone(timezone.utc).isoformat())
        iso = getattr(val, "isoformat", None)
        if callable(iso):
            return str(iso())
        return str(val)

    @classmethod
    def _build_watermark(cls, rows: Iterable[tuple[Any, Any]]) -> dict[str, Any]:
        normalized = sorted(
            (str(tid), cls._normalize_updated_at(updated_at))
            for tid, updated_at in rows
        )
        non_empty_ts = [ts for _, ts in normalized if ts]
        max_ts = max(non_empty_ts) if non_empty_ts else ""
        payload = "\n".join(f"{tid}\t{ts}" for tid, ts in normalized)
        fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return {
            "count": len(normalized),
            "max_updated_at": max_ts,
            "fingerprint": fingerprint,
        }

    def _pg_active_watermark(self, *, deadline: Any = None) -> Optional[dict[str, Any]]:
        """查询 PG topics 表的复合新鲜度水印 (COUNT, MAX(updated_at), ordered fingerprint).

        失败返回 None — 调用方应将 None 视为"无法校验"并继续使用缓存.
        """
        bound = self._resolve_bound_deadline(deadline)
        if bound is not None:
            bound.check(context="topic_recall._pg_active_watermark")
        try:
            with self.lease(deadline=bound) as pg:
                if not pg:
                    return None
                if bound is not None:
                    bound.check(context="topic_recall._pg_active_watermark query")
                with pg.cursor() as cur:
                    cur.execute(
                        "SELECT topic_id, updated_at FROM topics "
                        "WHERE status='active' AND embedding IS NOT NULL "
                        "ORDER BY topic_id ASC"
                    )
                    rows = cur.fetchall()
                    return self._build_watermark(rows or ())
        except PrefetchDeadlineExceeded:
            raise
        except Exception as exc:
            if bound is not None and is_statement_timeout_error(exc):
                raise PrefetchDeadlineExceeded(
                    f"prefetch internal deadline exceeded during topic watermark query: {exc}",
                    deadline=bound,
                    context="topic_recall._pg_active_watermark query",
                ) from exc
            return None

    def _pg_count_active(self):
        """查询 PG topics 表的有效 (status=active, embedding IS NOT NULL) 行数.

        失败返回 None — 调用方应将 None 视为"无法校验"并继续使用缓存.
        """
        wm = self._pg_active_watermark()
        return int(wm["count"]) if wm is not None else None

    def _load_edges_for_pg(self, cur: Any, pg: Any, *, deadline: Any = None) -> list:
        """Read-only probe for topic edges in PostgreSQL mode (no DDL/migrations).

        Checks existing sources in order:
          1. ``public.topic_edges`` (via ``to_regclass``)
          2. ``public.v3_graph_edges`` + ``public.v3_graph_nodes`` (via ``to_regclass``),
             bounded to loaded active topics, capped input rows, capped per-group
             fanout, and capped output rows.
          3. Local SQLite ``topic_edges`` at ``DB_PATH()`` when present
        """
        bound = self._resolve_bound_deadline(deadline)
        edges: list = []
        # 1. Existing PG public.topic_edges
        if bound is not None:
            bound.check(context="topic_recall._load_edges_for_pg topic_edges")
        try:
            cur.execute("SELECT to_regclass('public.topic_edges')")
            reg = cur.fetchone()
            if reg and reg[0]:
                cur.execute("SELECT source_id, target_id, weight FROM public.topic_edges")
                for r in cur.fetchall() or ():
                    if r and len(r) >= 2 and r[0] is not None and r[1] is not None:
                        w = float(r[2]) if len(r) > 2 and r[2] is not None else 0.5
                        edges.append((r[0], r[1], w))
                if edges:
                    return edges
        except PrefetchDeadlineExceeded:
            raise
        except Exception as exc:
            try:
                pg.rollback()
            except Exception:
                pass
            if bound is not None and is_statement_timeout_error(exc):
                raise PrefetchDeadlineExceeded(
                    f"prefetch internal deadline exceeded during topic_edges probe: {exc}",
                    deadline=bound,
                    context="topic_recall._load_edges_for_pg topic_edges",
                ) from exc
            logger.debug("topic_recall: public.topic_edges probe skipped: %s", _safe_err(exc)[:100])

        # 2. Existing PG public.v3_graph_edges + public.v3_graph_nodes (bounded)
        if bound is not None:
            bound.check(context="topic_recall._load_edges_for_pg v3_graph_edges")
        active_topic_ids = [
            str(t["id"])
            for t in (self._topics or ())
            if isinstance(t, dict) and t.get("id") is not None
        ]
        if active_topic_ids:
            try:
                cur.execute(
                    "SELECT to_regclass('public.v3_graph_edges'), to_regclass('public.v3_graph_nodes')"
                )
                reg = cur.fetchone()
                if reg and len(reg) >= 2 and reg[0] and reg[1]:
                    cur.execute(
                        "WITH active_nodes AS ("
                        "  SELECT node_id, source_id "
                        "  FROM public.v3_graph_nodes "
                        "  WHERE source_table = 'topics' "
                        "    AND source_id = ANY(%s)"
                        "), "
                        "bounded_edges AS ("
                        "  SELECT e.from_node, n.source_id "
                        "  FROM public.v3_graph_edges e "
                        "  JOIN active_nodes n ON n.node_id = e.to_node "
                        "  WHERE e.edge_type = 'MENTIONS_TOPIC' "
                        "  LIMIT %s"
                        "), "
                        "bounded_groups AS ("
                        "  SELECT from_node "
                        "  FROM bounded_edges "
                        "  GROUP BY from_node "
                        "  HAVING COUNT(*) BETWEEN 2 AND %s "
                        "  LIMIT %s"
                        ") "
                        "SELECT e1.source_id, e2.source_id, COUNT(*)::float AS weight "
                        "FROM bounded_edges e1 "
                        "JOIN bounded_groups g ON g.from_node = e1.from_node "
                        "JOIN bounded_edges e2 "
                        "  ON e2.from_node = e1.from_node "
                        " AND e1.source_id < e2.source_id "
                        "GROUP BY e1.source_id, e2.source_id "
                        "ORDER BY weight DESC, e1.source_id ASC, e2.source_id ASC "
                        "LIMIT %s",
                        (
                            active_topic_ids,
                            GRAPH_FALLBACK_MAX_INPUT_EDGES,
                            GRAPH_FALLBACK_MAX_GROUP_FANOUT,
                            GRAPH_FALLBACK_MAX_FROM_NODES,
                            GRAPH_FALLBACK_MAX_OUTPUT_EDGES,
                        ),
                    )
                    for r in cur.fetchall() or ():
                        if r and len(r) >= 2 and r[0] is not None and r[1] is not None:
                            w = float(r[2]) if len(r) > 2 and r[2] is not None else 0.5
                            edges.append((r[0], r[1], w))
                    if edges:
                        return edges
            except PrefetchDeadlineExceeded:
                raise
            except Exception as exc:
                try:
                    pg.rollback()
                except Exception:
                    pass
                if bound is not None and is_statement_timeout_error(exc):
                    raise PrefetchDeadlineExceeded(
                        f"prefetch internal deadline exceeded during v3_graph_edges probe: {exc}",
                        deadline=bound,
                        context="topic_recall._load_edges_for_pg v3_graph_edges",
                    ) from exc
                logger.debug("topic_recall: v3_graph_edges probe skipped: %s", _safe_err(exc)[:100])

        # 3. Local SQLite topic_edges fallback (read-only)
        if bound is not None:
            bound.check(context="topic_recall._load_edges_for_pg sqlite")
        db = DB_PATH()
        if os.path.exists(db):
            import sqlite3

            conn = None
            try:
                conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
                rows = conn.execute(
                    "SELECT source_id, target_id, weight FROM topic_edges"
                ).fetchall()
                for r in rows or ():
                    if r and len(r) >= 2 and r[0] is not None and r[1] is not None:
                        w = float(r[2]) if len(r) > 2 and r[2] is not None else 0.5
                        edges.append((r[0], r[1], w))
            except Exception as exc:
                logger.debug("topic_recall: sqlite topic_edges probe skipped: %s", _safe_err(exc)[:100])
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass
        return edges

    def _load_from_source(self, *, deadline: Any = None):
        """全量加载 topics — 包含原 _ensure_loaded 的 PG + SQLite 主体逻辑.

        加载流程 (按优先级):
          1. PG topics 表 (主路径)
          2. SQLite topic_blocks / topic_edges (兜底)
          3. 矩阵索引构建 (_build_matrix)

        失败仅记录日志, 不抛异常 — _ensure_loaded 仍会继续到 save cache 步骤.
        """
        bound = self._resolve_bound_deadline(deadline)
        if bound is not None:
            bound.check(context="topic_recall._load_from_source")
        self._pg_watermark = None
        self._edges = []

        # 优先从 PG topics 表加载
        try:
            with self.lease(deadline=bound) as pg:
                if pg:
                    if bound is not None:
                        bound.check(context="topic_recall._load_from_source query")
                    with pg.cursor() as cur:
                        cur.execute(
                            "SELECT topic_id, title, COALESCE(summary, ''), "
                            "COALESCE(body, ''), embedding, updated_at "
                            "FROM topics WHERE status='active' AND embedding IS NOT NULL "
                            "ORDER BY topic_id ASC"
                        )
                        rows = cur.fetchall()
                        if rows is not None:
                            self._pg_watermark = self._build_watermark(
                                (r[0], r[5] if len(r) > 5 else None) for r in rows
                            )
                        from .topic_v2 import _has_pg_claims_tables, legacy_candidate_topic_ids

                        pending_candidate_repair = (
                            legacy_candidate_topic_ids(cur)
                            if rows and _has_pg_claims_tables(cur) else set()
                        )
                        if rows:
                            for row in rows:
                                tid, title, summary, body, emb_vec = row[:5]
                                if str(tid) in pending_candidate_repair:
                                    continue
                                if emb_vec is not None:
                                    # pgvector returns list-like; try numeric array
                                    try:
                                        emb_arr = np.array(emb_vec, dtype=np.float32)
                                    except (ValueError, TypeError):
                                        # if stored as JSON string, parse
                                        import json as _j
                                        if isinstance(emb_vec, str) and emb_vec.startswith('['):
                                            emb_arr = np.array(_j.loads(emb_vec), dtype=np.float32)
                                        else:
                                            continue
                                    self._topics.append({
                                        'id': tid,
                                        'title': title or '',
                                        'summary': summary or '',
                                        'emb': emb_arr,
                                        'body': (body or '')[:500],
                                    })
                            if self._topics:
                                self._edges = self._load_edges_for_pg(cur, pg, deadline=bound)
                                logger.info(
                                    "topic_recall: loaded %d topics, %d edges from PG",
                                    len(self._topics),
                                    len(self._edges),
                                )
                                # 优化: 构建矩阵索引（match() 矩阵化用）
                                self._build_matrix()
                                return
        except PrefetchDeadlineExceeded:
            raise
        except Exception as e:
            if bound is not None and is_statement_timeout_error(e):
                raise PrefetchDeadlineExceeded(
                    f"prefetch internal deadline exceeded during PG topic load: {e}",
                    deadline=bound,
                    context="topic_recall._load_from_source query",
                ) from e
            logger.warning("topic_recall PG load failed, fallback: %s", _safe_err(e)[:100])

        # 兜底：从 SQLite 加载
        db = DB_PATH()
        if os.path.exists(db):
            self._store = TopicStore(db)
        if not self._store:
            logger.warning("topic_recall: no data source (PG failed, SQLite not found)")
            return

        # 加载主题
        for t in self._store.get_all_topics():
            row = self._store.conn.execute(
                'SELECT embedding, body FROM topic_blocks WHERE id=?', (t['id'],)
            ).fetchone()
            if row and row[0]:
                emb = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                self._topics.append({
                    'id': t['id'],
                    'title': t['title'],
                    'summary': t.get('summary', ''),
                    'emb': np.array(emb),
                    'body': (row[1] or '')[:500],
                })

        # 加载边
        edges = self._store.conn.execute(
            'SELECT source_id, target_id, weight FROM topic_edges'
        ).fetchall()
        self._edges = [(e[0], e[1], e[2] or 0.5) for e in edges]

        # 优化: 构建矩阵索引（match() 矩阵化用）
        self._build_matrix()

        logger.info("topic_recall loaded: %d topics, %d edges",
                    len(self._topics), len(self._edges))

    def _build_matrix(self):

        """优化: 构建矩阵索引

        将所有 topic 的 embedding 堆聚为 (N, 1024) numpy 矩阵，并预计算 L2 范数 (N,) 。
        match() 只要一次矩阵乘法就可以计算所有 cosine，避免 535 次 Python 循环＋重复计算 norm，快十倍。
        """
        if not self._topics:
            self._emb_matrix = None
            self._emb_norms = None
            return
        try:
            self._emb_matrix = np.stack([t['emb'] for t in self._topics]).astype(np.float32)
            self._emb_norms = np.linalg.norm(self._emb_matrix, axis=1)
        except Exception as e:
            logger.warning("topic_recall: _build_matrix failed: %s", _safe_err(e)[:100])
            self._emb_matrix = None
            self._emb_norms = None

    def _read_suppressed_topic_ids(self, *, deadline=None) -> set[str]:
        """Read active M03 topic suppressions from ``public.derived_memory_invalidations``.

        Uses ``self._pool`` when injected, otherwise ``self.lease()``.
        ``pg is None`` (SQLite offline fallback) is treated as empty and
        non-degraded. Sidecar read failures fail open with a visible
        ``suppression_degraded=True`` WARNING via ``derived_suppression.log_degraded``.
        ``PrefetchDeadlineExceeded`` is always propagated.
        """
        bound = coerce_deadline(deadline)
        if bound is not None:
            bound.check(context="topic_recall.match suppression")
        from .derived_invalidation import DERIVED_KIND_TOPIC
        from .derived_suppression import log_degraded, read_suppression

        pool = getattr(self, "_pool", None)
        if pool is not None:
            sup = read_suppression(pool, DERIVED_KIND_TOPIC)
        else:
            with self.lease() as pg:
                if pg is None:
                    sup = read_suppression(None, DERIVED_KIND_TOPIC)
                else:
                    sup = read_suppression(_ConnLeaseAdapter(pg), DERIVED_KIND_TOPIC)
        log_degraded(sup, "topic_recall.match", logger)
        return set(sup.ids)

    def match(self, query: str, threshold: float = MATCH_THRESHOLD,
              top_k: int = MAX_TOPICS,
              query_embedding: Optional[list] = None,
              *,
              deadline=None,
              suppress_invalidated: bool = True,
              exclude_ids: Optional[Iterable[str]] = None) -> list:
        """匹配查询 → 返回 (sim, topic) 列表

        优化: 矩阵化匹配 — 一次矩阵乘法算所有 cosine，快十倍于 535 次 Python 循环＋np.linalg.norm。

        query_embedding: 上游已经算好的 query 向量 (如 V3Core.prefetch_to_context_block
        通过 call_embedding(query, ..., cache=True) 算出的结果)。传入时直接复用，
        避免长 query (>1000) 因 cache key 与上游不同而再次调 call_embedding
        (实测多耗 0.5-1.9s 的 provider 延迟)。

        deadline (2026-09-04 P1.3.1 deadline-closure): optional
        ``PrefetchDeadline`` (or absolute monotonic float) that bounds the
        foreground ``call_embedding`` fallback path only.  Behaviour:

          * ``deadline=None`` (legacy path): call_embedding(query[:1000],
            ..., timeout=2.5, retries=1) — preserved byte-for-byte.
          * ``deadline`` set: check the bound *before* the call, clamp the
            per-call timeout to ``max(0.001, min(2.5, remaining))``, force
            ``retries=0`` (a hard prefetch budget must not retry inside an
            exhausted window), and re-check after the call.  An already-
            expired deadline raises ``PrefetchDeadlineExceeded`` *before*
            the network call so the foreground prefetch cannot block on a
            doomed provider round-trip.

        PrefetchDeadlineExceeded is propagated; never swallowed.
        """
        if query_embedding is None and self._embed_cfg is None:
            return []
        self._ensure_loaded(deadline=deadline)
        if not self._topics:
            return []

        if query_embedding is not None:
            # 上游已算好 — 跳过 call_embedding, 直接用
            emb = list(query_embedding)
        else:
            bound = coerce_deadline(deadline)
            if bound is not None:
                # Fail fast: an exhausted budget must not trigger a doomed call.
                bound.check(context="topic_recall.match embedding")
            try:
                if bound is None:
                    # 2026-08-02: 实测单次 embedding 0.5-1.9s (avg 0.76s) — timeout 2.5s + 1 次重试
                    # 最坏 5s (重试成功率高, 救回瞬时抖动); 再失败返回空 (不落旧路)
                    emb = call_embedding(query[:1000], self._embed_cfg,
                                          timeout=2.5, retries=1)
                else:
                    # Deadline-bound: clamp the per-call timeout to the
                    # remaining budget (capped at the legacy 2.5s ceiling,
                    # floored at 1ms) and force retries=0 so a hard
                    # prefetch budget is honoured exactly.
                    timeout = max(0.001, min(2.5, bound.remaining()))
                    emb = call_embedding(query[:1000], self._embed_cfg,
                                          timeout=timeout, retries=0)
                    # Post-call re-check: a successful network round-trip
                    # inside an already-tight budget must still surface the
                    # exhaustion signal to the caller.
                    bound.check(context="topic_recall.match embedding post-call")
            except PrefetchDeadlineExceeded:
                raise
            except ValueError:
                raise
            except Exception as _e:
                # 2026-08-01: network/provider failure → return empty without old file scan.
                logger.warning("topic_recall: query embedding 失败 (%s), 返回空", format_safe_exception(_e, max_len=120))
                return []
        if top_k <= 0:
            return []
        emb_arr = np.asarray(emb, dtype=np.float32)
        emb_norm = float(np.linalg.norm(emb_arr))

        excluded: set[str] = set()
        if exclude_ids is not None:
            for item in exclude_ids:
                if item is not None:
                    excluded.add(str(item))
        if suppress_invalidated:
            excluded.update(self._read_suppressed_topic_ids(deadline=deadline))

        # 矩阵化计算 cosine
        if self._emb_matrix is not None and self._emb_norms is not None and len(self._emb_matrix) == len(self._topics):
            sims = self._emb_matrix @ emb_arr / (emb_norm * self._emb_norms + 1e-10)
            # numpy 返回 float32, argsort 全量排序并在排除 suppressed 之后再截断 top_k，保证有效低排名回填
            order = np.argsort(-sims)
            results = []
            for i in order:
                sim = float(sims[i])
                if sim < threshold:
                    # 已排序，后面必 < threshold，提前 break
                    break
                topic = self._topics[int(i)]
                tid = topic.get("id")
                if excluded and tid is not None and str(tid) in excluded:
                    continue
                results.append((sim, topic))
                if len(results) >= top_k:
                    break
            return results

        # 兑浑路径（矩阵未构建 / dim 不匹配）：原 Python 循环
        results = []
        for t in self._topics:
            tid = t.get("id")
            if excluded and tid is not None and str(tid) in excluded:
                continue
            sim = float(np.dot(emb_arr, t['emb']) / (
                emb_norm * np.linalg.norm(t['emb']) + 1e-10))
            if sim >= threshold:
                results.append((sim, t))
        results.sort(key=lambda x: x[0], reverse=True)
        return results[:top_k]

    def enrich_matches_with_claims(
        self,
        query: str,
        matches: list,
        *,
        max_claims_per_topic: int = 5,
        deadline=None,
        now=None,
        min_lex_score: float | None = None,
        read_context: Any = None,
    ) -> list:
        """Enrich matched ``(sim, topic_dict)`` pairs with temporal-intent-aware claims."""
        if not matches:
            return matches
        pool = getattr(self, "_pool", None)
        if pool is None:
            return matches
        try:
            from .claim_recall import (
                DEFAULT_MIN_CLAIM_LEX_SCORE,
                classify_temporal_intent,
                fetch_claims_for_topics,
                format_claim_enriched_topic_content,
                select_historical_superseded_claims,
                select_relevant_claims,
            )

            eff_min_lex = (
                DEFAULT_MIN_CLAIM_LEX_SCORE
                if min_lex_score is None
                else float(min_lex_score)
            )
            intent = classify_temporal_intent(query, now=now)
            tids = [str(t.get("id") or "") for _, t in matches if t.get("id") is not None]
            claims_map = fetch_claims_for_topics(
                pool,
                tids,
                include_superseded=(intent.mode == "historical"),
                max_claims_per_topic=max(25, max_claims_per_topic * 4),
                deadline=deadline,
                read_context=read_context,
            )
            if not claims_map:
                return [
                    (sim, {**dict(topic), "temporal_intent": intent.mode})
                    for sim, topic in matches
                ]
            out = []
            for sim, topic in matches:
                tcopy = dict(topic)
                tcopy["temporal_intent"] = intent.mode
                tid = str(tcopy.get("id") or "")
                raw_claims = claims_map.get(tid) or []
                if intent.mode == "historical":
                    selected = (
                        select_relevant_claims(
                            query,
                            raw_claims,
                            max_claims=min(max_claims_per_topic, 3),
                            max_chars=560,
                            temporal_intent=intent,
                            now=now,
                            min_lex_score=eff_min_lex,
                        )
                        if raw_claims
                        else []
                    )
                    superseded = (
                        select_historical_superseded_claims(
                            query, raw_claims, max_claims=3, max_chars=480
                        )
                        if raw_claims
                        else []
                    )
                else:
                    selected = (
                        select_relevant_claims(
                            query,
                            raw_claims,
                            max_claims=max_claims_per_topic,
                            temporal_intent=intent,
                            now=now,
                            min_lex_score=eff_min_lex,
                        )
                        if raw_claims
                        else []
                    )
                    superseded = []
                if selected or superseded:
                    orig_body = str(tcopy.get("body") or tcopy.get("summary") or "")
                    tcopy["body"] = format_claim_enriched_topic_content(
                        str(tcopy.get("title") or ""),
                        str(tcopy.get("summary") or ""),
                        selected,
                        fallback_body=orig_body,
                        superseded_claims=superseded,
                    )
                    if selected:
                        tcopy["active_claims"] = selected
                    if superseded:
                        tcopy["superseded_claims"] = superseded
                out.append((sim, tcopy))
            return out
        except PrefetchDeadlineExceeded:
            raise
        except Exception as exc:
            logger.debug("topic_recall claim enrichment skipped: %s", _safe_err(exc)[:100])
            return matches

    def get_related_topics(
        self,
        topic_id: Any,
        max_count: int = MAX_SUBTOPICS,
        *,
        suppress_invalidated: bool = True,
        suppressed_ids: Optional[Iterable[str]] = None,
        deadline=None,
    ) -> list:
        """沿边找关联主题（过滤 M03 已失效主题）"""
        if not self._edges or max_count <= 0:
            return []
        tid_str = str(topic_id)
        candidates = []
        for src, tgt, w in self._edges:
            if src == topic_id or str(src) == tid_str:
                t = self._find_topic(tgt)
                if t:
                    candidates.append((float(w), t))
            elif tgt == topic_id or str(tgt) == tid_str:
                t = self._find_topic(src)
                if t:
                    candidates.append((float(w), t))
        if not candidates:
            return []

        excluded: set[str] = set()
        if suppressed_ids is not None:
            for item in suppressed_ids:
                if item is not None:
                    excluded.add(str(item))
        elif suppress_invalidated:
            excluded.update(self._read_suppressed_topic_ids(deadline=deadline))

        related = []
        seen_ids: set[str] = set()
        for w, t in sorted(candidates, key=lambda x: (-x[0], str(x[1].get("id", "")))):
            nid = t.get("id")
            nid_str = str(nid) if nid is not None else ""
            if excluded and nid_str in excluded:
                continue
            if nid_str in seen_ids:
                continue
            seen_ids.add(nid_str)
            related.append((w, t))
            if len(related) >= max_count:
                break
        return related

    def _find_topic(self, tid: Any) -> dict:
        tid_str = str(tid)
        for t in self._topics:
            if t['id'] == tid or str(t['id']) == tid_str:
                return t
        return None

    def format_context(self, matches: list) -> str:
        """格式化召回的 topic → 可注入 context 的文本块"""
        if not matches:
            return ''

        suppressed_ids: Optional[set[str]] = None
        if self._edges:
            suppressed_ids = self._read_suppressed_topic_ids()

        parts = []
        total_chars = 0

        for sim, topic in matches:
            if total_chars > MAX_CONTEXT_CHARS:
                break
            block = self._format_single_topic(topic, sim, suppressed_ids=suppressed_ids)
            parts.append(block)
            total_chars += len(block)

        if parts:
            # 用 == 包裹成上下文块
            return '\n\n'.join(parts)
        return ''

    def _format_single_topic(
        self,
        topic: dict,
        sim: float,
        *,
        suppressed_ids: Optional[Iterable[str]] = None,
    ) -> str:
        title = topic['title']
        summary = topic['summary']
        body = topic['body']

        # 找关联子簇
        related = self.get_related_topics(topic['id'], suppressed_ids=suppressed_ids)
        related_text = ''
        if related:
            related_text = '\n  关联主题: ' + ', '.join(
                [r[1]['title'] for r in related[:3]]
            )

        lines = [
            f"━━━ {title} ━━━",
            f"摘要: {summary}",
            f"置信度: {sim:.2f}",
        ]
        if body:
            lines.append(f"内容: {body}")
        if related_text:
            lines.append(related_text)

        return '\n'.join(lines)

    def hierarchical_recall(self, query: str) -> str:
        """层次化召回主入口 — 纯 topic 卡匹配

        1. 查询主题匹配
        2. 沿边找关联子簇
        3. 格式化为 context 块
        """
        matches = self.match(query)
        if not matches:
            return ''

        return self.format_context(matches)

    @staticmethod
    def _read_invalidated_qa_ids(pg: Any) -> tuple[frozenset[int], Optional[str]]:
        """Read permanently suppressed canonical_qa_id values from the M03 sidecar.

        Returns ``(ids, error)``: ``error`` is ``None`` on a clean read and a
        non-empty string on failure so callers fail open visibly.
        """
        from .derived_invalidation import _INVALIDATION_TABLE

        try:
            with pg.cursor() as cur:
                cur.execute(
                    f"SELECT DISTINCT canonical_qa_id FROM {_INVALIDATION_TABLE} "
                    f"WHERE canonical_qa_id IS NOT NULL"
                )
                rows = cur.fetchall()
        except PrefetchDeadlineExceeded:
            raise
        except Exception as exc:
            try:
                pg.rollback()
            except Exception:
                pass
            return frozenset(), f"{type(exc).__name__}: {exc}"[:200]
        qa_ids: set[int] = set()
        for row in rows or ():
            if row and row[0] is not None:
                try:
                    qa_ids.add(int(row[0]))
                except (TypeError, ValueError):
                    continue
        return frozenset(qa_ids), None

    def chain_recall(self, query: str) -> dict:
        """链式召回 — topic 不足时走印 → topic 条目

        1. topic 卡匹配（同 match()）
        2. 如果匹配不足（最高 cos < 0.65）：读最新印做上下文（PG yin 优先，文件兜底）
        3. 对命中的 topic 取 entries
        """
        base = _resolve_data_dir()
        result = {
            'cards': [],
            'yin_context': '',
            'entries': [],
            'raw_messages': [],
            'source': 'topic',
        }

        # Step 1: topic 卡匹配
        matches = self.match(query)
        if matches:
            result['cards'] = [(float(sim), {
                'id': t['id'], 'title': t['title'],
                'summary': t['summary'], 'body': t['body'],
            }) for sim, t in matches]

        # Step 2: 如果匹配弱，读最新印做上下文（PG 优先）
        best_sim = matches[0][0] if matches else 0.0
        if not matches or best_sim < 0.65:
            yin_text = ''
            read_current = False
            try:
                with self.lease() as pg:
                    if pg:
                        with pg.cursor() as cur:
                            cur.execute(
                                "SELECT content, created_at, version FROM yin WHERE is_current=true ORDER BY id DESC LIMIT 1"
                            )
                            r = cur.fetchone()
                            if r:
                                from .yin_revisions import filter_recalled
                                read_current = True
                                checked = filter_recalled(
                                    pg,
                                    [{"content": r[0], "created_at": r[1] if len(r) > 1 else None}],
                                )
                                yin_text = checked[0]["content"] if checked else ""
            except PrefetchDeadlineExceeded:
                raise
            except Exception:
                pass

            if not yin_text and not read_current:
                # 文件兜底
                y_dir = base / 'y'
                y_files = sorted(y_dir.glob('y_*.md'))
                if y_files:
                    try:
                        raw_yin = y_files[-1].read_text(encoding='utf-8')
                        # Without PG we cannot establish that a referenced claim still holds.
                        yin_text = '\n'.join(line for line in raw_yin.splitlines() if "【依据" not in line)
                    except Exception:
                        pass

            if yin_text:
                import re
                yin_text = re.sub(r'<think>.*?</think>', '', yin_text, flags=re.DOTALL).strip()
                result['yin_context'] = yin_text[:1500]
                result['source'] = 'yin_topic' if yin_text else 'topic'

        # Step 3: 对命中的 topic 取 entries（PG 优先，SQLite 兜底）
        # 2026-08-22 G1C: 相关性优先 — 有 query 向量时按 entry embedding cosine 排序;
        # 带 source_qa_id 的条目回读 qa_pairs 原文 (full=True), 按 qa id 去重;
        # source_qa_id 列不存在/值为空 → 回退旧语义 (seq LIMIT 5 截断文本)。
        if matches:
            # 复用 match 已算好的 query 向量, 避免二次 embedding 调用
            q_emb = None
            try:
                if self._embed_cfg is not None:
                    q_emb = call_embedding(query[:1000], self._embed_cfg,
                                           timeout=2.5, retries=1)
            except Exception as _e:
                logger.debug("chain_recall: query embedding 失败, 降级 seq 排序: %s",
                             format_safe_exception(_e, max_len=120))
                q_emb = None
            topic_ids = [t['id'] for _, t in matches[:2]]
            inv_qa_ids: Optional[frozenset[int]] = None
            inv_qa_list: list[int] = []
            inv_qa_checked = False
            qa_scope_sql, qa_scope_params = qa_scope_sql_filter(None, alias="qp")
            qa_scope_checked = False
            qa_scope_unavailable = False
            for tid in topic_ids:
                entries_data = []
                # PG 相关性路径: source_qa_id JOIN qa_pairs 原文 + cosine 排序
                try:
                    with self.lease() as _pg:
                        if _pg:
                            if not qa_scope_checked:
                                qa_scope_checked = True
                                with _pg.cursor() as _sc_cur:
                                    if _is_real_pg_cursor(_sc_cur) and not has_table_scope_columns(_sc_cur, "qa_pairs"):
                                        qa_scope_unavailable = True
                                        logger.warning(
                                            "chain_recall: qa_pairs scope columns missing on PostgreSQL; failing closed"
                                        )
                            if qa_scope_unavailable:
                                break
                            if not inv_qa_checked:
                                inv_qa_checked = True
                                inv_qa_ids, inv_err = self._read_invalidated_qa_ids(_pg)
                                if inv_err is not None:
                                    from .derived_suppression import DerivedSuppression, log_degraded
                                    log_degraded(
                                        DerivedSuppression("qa_pair", frozenset(), True, inv_err),
                                        "topic_recall.chain_recall",
                                        logger,
                                    )
                                    result["suppression_degraded"] = True
                                inv_qa_list = sorted(inv_qa_ids)
                            inv_qa_set = inv_qa_ids or frozenset()
                            has_source_qa_col = True
                            if q_emb is not None:
                                emb_str = "[" + ",".join(str(float(x)) for x in q_emb) + "]"
                                try:
                                    with _pg.cursor() as _cur:
                                        if inv_qa_list:
                                            _cur.execute(
                                                "SELECT te.seq, te.question, te.answer, "
                                                "te.source_qa_id, qp.question, qp.answer, "
                                                "1 - (te.embedding <=> %s::vector) AS cosine "
                                                "FROM topic_entries te "
                                                f"LEFT JOIN qa_pairs qp ON qp.id = te.source_qa_id AND {qa_scope_sql} "
                                                "WHERE te.topic_id=%s AND te.embedding IS NOT NULL "
                                                "AND (te.source_qa_id IS NULL OR qp.id IS NOT NULL) "
                                                "AND (te.source_qa_id IS NULL OR NOT (te.source_qa_id = ANY(%s))) "
                                                "ORDER BY cosine DESC LIMIT 5",
                                                (emb_str, *qa_scope_params, tid, inv_qa_list),
                                            )
                                        else:
                                            _cur.execute(
                                                "SELECT te.seq, te.question, te.answer, "
                                                "te.source_qa_id, qp.question, qp.answer, "
                                                "1 - (te.embedding <=> %s::vector) AS cosine "
                                                "FROM topic_entries te "
                                                f"LEFT JOIN qa_pairs qp ON qp.id = te.source_qa_id AND {qa_scope_sql} "
                                                "WHERE te.topic_id=%s AND te.embedding IS NOT NULL "
                                                "AND (te.source_qa_id IS NULL OR qp.id IS NOT NULL) "
                                                "ORDER BY cosine DESC LIMIT 5",
                                                (emb_str, *qa_scope_params, tid),
                                            )
                                        for r in _cur.fetchall():
                                            seq_v, q_trunc, a_trunc, sqaid, q_full, a_full, _cos = r
                                            if sqaid is not None and int(sqaid) in inv_qa_set:
                                                continue
                                            if sqaid is not None:
                                                if q_full is None:
                                                    continue
                                                entries_data.append({
                                                    'seq': seq_v,
                                                    'q': q_full or '',
                                                    'a': a_full or '',
                                                    'source_qa_id': int(sqaid),
                                                    'full': True,
                                                })
                                            else:
                                                entries_data.append({
                                                    'seq': seq_v,
                                                    'q': (q_trunc or '')[:200],
                                                    'a': (a_trunc or '')[:200],
                                                })
                                except PrefetchDeadlineExceeded:
                                    raise
                                except Exception as e_col:
                                    err_low = str(e_col).lower()
                                    if (
                                        any(col in err_low for col in ('scope', 'project_id', 'agent_id'))
                                        and 'does not exist' in err_low
                                    ):
                                        _pg.rollback()
                                        qa_scope_unavailable = True
                                        entries_data = []
                                        logger.warning(
                                            "chain_recall: qa_pairs scope column missing; failing closed"
                                        )
                                    elif 'source_qa_id' in err_low or 'does not exist' in err_low:
                                        _pg.rollback()
                                        has_source_qa_col = False
                                        entries_data = []  # 列缺失 → 走旧 SQL
                                    else:
                                        raise
                            if not entries_data and not qa_scope_unavailable:
                                # 最新 5 条兜底 (无向量 / 无 source_qa_id 列): seq DESC LIMIT 5
                                seq_rows = None
                                if has_source_qa_col:
                                    try:
                                        with _pg.cursor() as _cur:
                                            if inv_qa_list:
                                                _cur.execute(
                                                    "SELECT te.seq, te.question, te.answer, te.timestamp, te.source_qa_id "
                                                    "FROM topic_entries te WHERE te.topic_id=%s "
                                                    "AND (te.source_qa_id IS NULL OR EXISTS ("
                                                    f"SELECT 1 FROM qa_pairs qp WHERE qp.id = te.source_qa_id AND {qa_scope_sql})) "
                                                    "AND (te.source_qa_id IS NULL OR NOT (te.source_qa_id = ANY(%s))) "
                                                    "ORDER BY te.seq DESC LIMIT 5",
                                                    (tid, *qa_scope_params, inv_qa_list),
                                                )
                                            else:
                                                _cur.execute(
                                                    "SELECT te.seq, te.question, te.answer, te.timestamp, te.source_qa_id "
                                                    "FROM topic_entries te WHERE te.topic_id=%s "
                                                    "AND (te.source_qa_id IS NULL OR EXISTS ("
                                                    f"SELECT 1 FROM qa_pairs qp WHERE qp.id = te.source_qa_id AND {qa_scope_sql})) "
                                                    "ORDER BY te.seq DESC LIMIT 5",
                                                    (tid, *qa_scope_params),
                                                )
                                            seq_rows = _cur.fetchall()
                                    except PrefetchDeadlineExceeded:
                                        raise
                                    except Exception as e_col:
                                        err_low = str(e_col).lower()
                                        if (
                                            any(col in err_low for col in ('scope', 'project_id', 'agent_id'))
                                            and 'does not exist' in err_low
                                        ):
                                            _pg.rollback()
                                            qa_scope_unavailable = True
                                            seq_rows = None
                                            logger.warning(
                                                "chain_recall: qa_pairs scope column missing; failing closed"
                                            )
                                        elif 'source_qa_id' in err_low or 'does not exist' in err_low:
                                            _pg.rollback()
                                            seq_rows = None
                                        else:
                                            raise
                                if qa_scope_unavailable:
                                    break
                                if seq_rows is not None:
                                    for r in seq_rows:
                                        sqaid = r[4] if len(r) > 4 else None
                                        if sqaid is not None and int(sqaid) in inv_qa_set:
                                            continue
                                        entries_data.append({
                                            'seq': r[0], 'q': (r[1] or '')[:200],
                                            'a': (r[2] or '')[:200]
                                        })
                                else:
                                    with _pg.cursor() as _cur:
                                        _cur.execute(
                                            "SELECT seq, question, answer, timestamp "
                                            "FROM topic_entries WHERE topic_id=%s ORDER BY seq DESC LIMIT 5",
                                            (tid,)
                                        )
                                        for r in _cur.fetchall():
                                            entries_data.append({
                                                'seq': r[0], 'q': (r[1] or '')[:200],
                                                'a': (r[2] or '')[:200]
                                            })
                except PrefetchDeadlineExceeded:
                    raise
                except Exception as e:
                    logger.debug("chain_recall PG entries 失败: %s", _safe_err(e)[:100])
                # SQLite 兜底（仅当 PG 没数据且 self._store 可用）
                if not entries_data and not qa_scope_unavailable and self._store:
                    try:
                        rows = self._store.conn.execute(
                            'SELECT seq, question, answer, timestamp '
                            'FROM topic_entries WHERE topic_id=? ORDER BY seq DESC LIMIT 5',
                            (tid,)
                        ).fetchall()
                        entries_data = [{'seq': r[0], 'q': (r[1] or '')[:200], 'a': (r[2] or '')[:200]} for r in rows]
                    except Exception as e:
                        logger.debug("chain_recall SQLite entries 失败: %s", _safe_err(e)[:100])
                # 2026-08-22 G1C: 按 source_qa_id 去重 (同一 QA 只出现一次);
                # 无 source_qa_id 的条目按 (seq,q) 键去重。
                _seen = set()
                _deduped = []
                for e in entries_data:
                    k = e.get('source_qa_id') or (e.get('seq'), e.get('q', ''))
                    if k in _seen:
                        continue
                    _seen.add(k)
                    _deduped.append(e)
                entries_data = _deduped
                if entries_data:
                    result['entries'].append({
                        'topic_id': tid,
                        'entries': entries_data,
                    })

        return result


def hierarchical_recall(query: str, embed_cfg: dict = None) -> str:
    """便捷函数 — 直接调层次化主题召回"""
    recall = TopicRecall(embed_cfg)
    return recall.hierarchical_recall(query)
