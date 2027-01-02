"""topic_recall.py — 层次化主题召回 facade

NPZ/PG hydration is implemented in ``_topic_recall_loader.py`` and multi-hop
``chain_recall`` traversal in ``_topic_chain_recall.py``; this module remains
the stable facade for matching, formatting, and monkeypatch seams.
"""
import contextlib
import logging
import threading
from typing import Any, Iterable, Optional

import numpy as np

from . import _topic_chain_recall as _chain
from . import _topic_recall_loader as _loader
from .embedding import call_embedding
from .topic_store import TopicStore
from .config import resolve_config, _resolve_data_dir
from .pg_pool import DEFAULT_LEASE_TIMEOUT
from ._deadline import PrefetchDeadlineExceeded, coerce_deadline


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


def resolve_topic_recall(core: Any, embed_cfg: Optional[dict], *, pool: Any = None) -> Any:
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
                tr = getter()
                if tr is not None:
                    return tr
        tr = getattr(core, "_topic_recall", None)
        if tr is not None:
            if not getattr(tr, "_topics", None):
                ensure = getattr(tr, "_ensure_loaded", None)
                if callable(ensure):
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

    @contextlib.contextmanager
    def lease(self, timeout: float | None = DEFAULT_LEASE_TIMEOUT):
        """获取一个 PostgreSQL 连接 lease 的上下文管理器。

        - 若注入了连接池 (_pool): 向池申请 lease, yield lease.connection, 并在 finally 中调用 lease.close()。
        - 若未注入连接池: 调用模块级 _get_pg_conn() 获取临时直连, yield 并在 finally 中关闭非 None 连接。
        """
        pool = getattr(self, "_pool", None)
        if pool is not None:
            lease = pool.lease(timeout=timeout)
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

    def _ensure_loaded(self):
        return _loader.ensure_loaded(self)

    def _try_load_npz_cache(self) -> bool:
        return _loader.try_load_npz_cache(self)

    def _save_npz_cache(self) -> None:
        return _loader.save_npz_cache(self)

    @staticmethod
    def _normalize_updated_at(val: Any) -> str:
        return _loader.normalize_updated_at(val)

    @classmethod
    def _build_watermark(cls, rows: Iterable[tuple[Any, Any]]) -> dict[str, Any]:
        return _loader.build_watermark(rows, normalize_fn=cls._normalize_updated_at)

    def _pg_active_watermark(self) -> Optional[dict[str, Any]]:
        return _loader.pg_active_watermark(self)

    def _pg_count_active(self):
        return _loader.pg_count_active(self)

    def _load_edges_for_pg(self, cur: Any, pg: Any) -> list:
        return _loader.load_edges_for_pg(self, cur, pg)

    def _load_from_source(self):
        return _loader.load_from_source(self)

    def _build_matrix(self):
        return _loader.build_matrix(self)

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
        self._ensure_loaded()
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
                logger.warning("topic_recall: query embedding 失败 (%s), 返回空", str(_e)[:60])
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
        return _chain.read_invalidated_qa_ids(pg)

    def chain_recall(self, query: str) -> dict:
        return _chain.chain_recall(self, query)


def hierarchical_recall(query: str, embed_cfg: dict = None) -> str:
    """便捷函数 — 直接调层次化主题召回"""
    recall = TopicRecall(embed_cfg)
    return recall.hierarchical_recall(query)
