"""NPZ cache and PostgreSQL/SQLite hydration helpers for ``TopicRecall``.

All facade-level seams (``_LOAD_LOCK``, ``DB_PATH``, ``TOPIC_MATRIX_NAME``,
``TOPIC_META_NAME``, ``CANDIDATE_PROJECTION_VERSION``, ``TopicStore``,
``logger``, and ``_safe_err``) are resolved dynamically through
``v3core.topic_recall`` so existing monkeypatches and log captures stay intact.
"""
from __future__ import annotations

import hashlib
import json
import os
import time as _time
from datetime import timezone
from typing import Any, Callable, Iterable, Optional

import numpy as np

from ._deadline import PrefetchDeadlineExceeded


def ensure_loaded(recall: Any) -> None:
    """Hydrate topics/edges/matrix into ``recall`` under cross-instance ``_LOAD_LOCK``."""
    # 锁外快路径 — 已加载直接返回 (冷启动之后的常态)
    if recall._topics:
        return

    from . import topic_recall as _facade

    # 锁内慢路径 — 跨实例互斥, 三个并发调用方只有一个会真正加载
    with _facade._LOAD_LOCK:
        # 持锁线程可能已完成加载 — 二次检查
        if recall._topics:
            return

        # 优先尝试 npz 缓存快速恢复 (ms 级)
        if recall._try_load_npz_cache():
            return

        # 缓存失效 / 不存在 — 走原 PG / SQLite 全量加载路径
        recall._load_from_source()

        # 全量加载成功后落盘 npz 缓存 (供下次冷启动快速恢复)
        if recall._topics:
            recall._save_npz_cache()


def try_load_npz_cache(recall: Any) -> bool:
    """尝试从 npz 缓存恢复 — 失败返回 False 让上层走全量加载

    校验逻辑:
      1. topic_matrix.npz + topic_meta.json 两个文件都存在
      2. 两者 mtime 一致 (避免半写状态)
      3. topic_meta.json 中的 source_count 与 PG COUNT(*) 一致
      4. npz 中矩阵行数与 meta 中 len(ids) 一致

    返回 True 表示已成功从缓存恢复, recall._topics / _emb_matrix 已填充.
    """
    from . import topic_recall as _facade

    logger = _facade.logger
    _safe_err = _facade._safe_err

    npz_path = recall._cache_dir / _facade.TOPIC_MATRIX_NAME
    meta_path = recall._cache_dir / _facade.TOPIC_META_NAME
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
        if meta.get("candidate_projection_version") != _facade.CANDIDATE_PROJECTION_VERSION:
            return False  # pre-fix caches can still contain a provisional claim or count-only watermark
        cached_count = int(meta.get("source_count", -1))
        ids = meta.get("ids", [])
        titles = meta.get("titles", [])
        summaries = meta.get("summaries", [])
        bodies = meta.get("bodies", [])
        if cached_count < 0 or len(ids) != cached_count:
            return False

        # 与 PG 复合新鲜度水印校验 — 行数、MAX(updated_at) 或有序 (topic_id, updated_at) 指纹变化均失效
        pg_wm = recall._pg_active_watermark()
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
                    pg_wm,
                    cached_wm,
                )
                return False
            recall._pg_watermark = pg_wm

        # 读 npz 矩阵
        with np.load(npz_path) as data:
            emb_matrix = data["emb_matrix"]
            emb_norms = data["emb_norms"]
        if emb_matrix.shape[0] != cached_count:
            return False

        # 恢复 recall._topics (顺序与矩阵行严格对应)
        recall._topics = []
        for i, tid in enumerate(ids):
            emb_row = emb_matrix[i]
            recall._topics.append({
                "id": tid,
                "title": titles[i] if i < len(titles) else "",
                "summary": summaries[i] if i < len(summaries) else "",
                "emb": emb_row,
                "body": bodies[i] if i < len(bodies) else "",
            })
        recall._emb_matrix = emb_matrix
        recall._emb_norms = emb_norms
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
        recall._edges = restored_edges
        logger.info(
            "topic_recall: loaded %d topics (%d edges) from npz cache (fast path)",
            len(recall._topics),
            len(recall._edges),
        )
        return True
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        logger.warning("topic_recall: npz cache load failed, fallback: %s", _safe_err(e)[:100])
        return False


def save_npz_cache(recall: Any) -> None:
    """落盘 npz 缓存 (供下次冷启动快速恢复)

    文件结构:
      topic_matrix.npz: emb_matrix (N, D) float32 + emb_norms (N,) float32
      topic_meta.json:  source_count / ids / titles / summaries / bodies

    写文件策略: 先写 .tmp 再 os.replace 原子替换, 避免半写文件被误读.
    """
    if not recall._topics:
        return
    if recall._emb_matrix is None or recall._emb_norms is None:
        recall._build_matrix()
        if recall._emb_matrix is None:
            return

    from . import topic_recall as _facade

    logger = _facade.logger
    _safe_err = _facade._safe_err

    try:
        recall._cache_dir.mkdir(parents=True, exist_ok=True)
        npz_path = recall._cache_dir / _facade.TOPIC_MATRIX_NAME
        meta_path = recall._cache_dir / _facade.TOPIC_META_NAME

        # 收集元信息 — id 可能是 int 或 str (如 "cl_00000000_744df649"),
        # JSON 只能存一种类型, 这里统一转 str 存, 读回时再恢复
        ids = [str(t["id"]) for t in recall._topics]
        titles = [t.get("title", "") for t in recall._topics]
        summaries = [t.get("summary", "") for t in recall._topics]
        bodies = [t.get("body", "") for t in recall._topics]
        watermark = recall._pg_watermark
        if watermark is None:
            watermark = recall._pg_active_watermark()
            recall._pg_watermark = watermark
        meta = {
            "candidate_projection_version": _facade.CANDIDATE_PROJECTION_VERSION,
            "source_count": len(recall._topics),
            "source_watermark": watermark,
            "ids": ids,
            "titles": titles,
            "summaries": summaries,
            "bodies": bodies,
            "edges": [[str(s), str(t), float(w)] for s, t, w in recall._edges],
            "dim": int(recall._emb_matrix.shape[1]) if recall._emb_matrix.ndim == 2 else 0,
            "saved_at": _time.time(),
        }

        # 先写 .tmp (npz 后缀), 然后原子 rename
        # 注意: np.savez 要求文件名以 .npz 结尾 (否则静默失败不写文件),
        #       所以临时名是 *.tmp.npz (保留 .npz 后缀), 不是 *.npz.tmp
        tmp_npz = str(npz_path)[:-4] + ".tmp.npz"
        tmp_meta = str(meta_path) + ".tmp"
        np.savez(
            tmp_npz,
            emb_matrix=recall._emb_matrix,
            emb_norms=recall._emb_norms,
        )
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False)
        os.replace(tmp_npz, str(npz_path))
        os.replace(tmp_meta, str(meta_path))
        logger.info(
            "topic_recall: saved npz cache (%d topics, %s)",
            len(recall._topics),
            npz_path,
        )
    except Exception as e:
        logger.warning("topic_recall: npz cache save failed: %s", _safe_err(e)[:100])


def normalize_updated_at(val: Any) -> str:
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


def build_watermark(
    rows: Iterable[tuple[Any, Any]],
    *,
    normalize_fn: Callable[[Any], str] = normalize_updated_at,
) -> dict[str, Any]:
    normalized = sorted(
        (str(tid), normalize_fn(updated_at))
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


def pg_active_watermark(recall: Any) -> Optional[dict[str, Any]]:
    """查询 PG topics 表的复合新鲜度水印 (COUNT, MAX(updated_at), ordered fingerprint).

    失败返回 None — 调用方应将 None 视为"无法校验"并继续使用缓存.
    """
    try:
        with recall.lease() as pg:
            if not pg:
                return None
            with pg.cursor() as cur:
                cur.execute(
                    "SELECT topic_id, updated_at FROM topics "
                    "WHERE status='active' AND embedding IS NOT NULL "
                    "ORDER BY topic_id ASC"
                )
                rows = cur.fetchall()
                return recall._build_watermark(rows or ())
    except PrefetchDeadlineExceeded:
        raise
    except Exception:
        return None


def pg_count_active(recall: Any) -> Optional[int]:
    """查询 PG topics 表的有效 (status=active, embedding IS NOT NULL) 行数.

    失败返回 None — 调用方应将 None 视为"无法校验"并继续使用缓存.
    """
    wm = recall._pg_active_watermark()
    return int(wm["count"]) if wm is not None else None


def load_edges_for_pg(recall: Any, cur: Any, pg: Any) -> list:
    """Read-only probe for topic edges in PostgreSQL mode (no DDL/migrations).

    Checks existing sources in order:
      1. ``public.topic_edges`` (via ``to_regclass``)
      2. ``public.v3_graph_edges`` + ``public.v3_graph_nodes`` (via ``to_regclass``)
      3. Local SQLite ``topic_edges`` at ``DB_PATH()`` when present
    """
    del recall  # unused; kept for uniform loader signature
    from . import topic_recall as _facade

    logger = _facade.logger
    _safe_err = _facade._safe_err

    edges: list = []
    # 1. Existing PG public.topic_edges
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
        logger.debug("topic_recall: public.topic_edges probe skipped: %s", _safe_err(exc)[:100])

    # 2. Existing PG public.v3_graph_edges + public.v3_graph_nodes
    try:
        cur.execute(
            "SELECT to_regclass('public.v3_graph_edges'), to_regclass('public.v3_graph_nodes')"
        )
        reg = cur.fetchone()
        if reg and len(reg) >= 2 and reg[0] and reg[1]:
            cur.execute(
                "SELECT n1.source_id, n2.source_id, COUNT(*)::float AS weight "
                "FROM public.v3_graph_edges e1 "
                "JOIN public.v3_graph_edges e2 ON e2.from_node = e1.from_node "
                "JOIN public.v3_graph_nodes n1 ON n1.node_id = e1.to_node "
                "JOIN public.v3_graph_nodes n2 ON n2.node_id = e2.to_node "
                "WHERE e1.edge_type = 'MENTIONS_TOPIC' "
                "  AND e2.edge_type = 'MENTIONS_TOPIC' "
                "  AND n1.source_table = 'topics' "
                "  AND n2.source_table = 'topics' "
                "  AND n1.source_id < n2.source_id "
                "GROUP BY n1.source_id, n2.source_id"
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
        logger.debug("topic_recall: v3_graph_edges probe skipped: %s", _safe_err(exc)[:100])

    # 3. Local SQLite topic_edges fallback (read-only)
    db = _facade.DB_PATH()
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


def load_from_source(recall: Any) -> None:
    """全量加载 topics — 包含原 _ensure_loaded 的 PG + SQLite 主体逻辑.

    加载流程 (按优先级):
      1. PG topics 表 (主路径)
      2. SQLite topic_blocks / topic_edges (兜底)
      3. 矩阵索引构建 (_build_matrix)

    失败仅记录日志, 不抛异常 — _ensure_loaded 仍会继续到 save cache 步骤.
    """
    from . import topic_recall as _facade

    logger = _facade.logger
    _safe_err = _facade._safe_err

    recall._pg_watermark = None
    recall._edges = []

    # 优先从 PG topics 表加载
    try:
        with recall.lease() as pg:
            if pg:
                with pg.cursor() as cur:
                    cur.execute(
                        "SELECT topic_id, title, COALESCE(summary, ''), "
                        "COALESCE(body, ''), embedding, updated_at "
                        "FROM topics WHERE status='active' AND embedding IS NOT NULL "
                        "ORDER BY topic_id ASC"
                    )
                    rows = cur.fetchall()
                    if rows is not None:
                        recall._pg_watermark = recall._build_watermark(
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
                                    if isinstance(emb_vec, str) and emb_vec.startswith("["):
                                        emb_arr = np.array(json.loads(emb_vec), dtype=np.float32)
                                    else:
                                        continue
                                recall._topics.append({
                                    "id": tid,
                                    "title": title or "",
                                    "summary": summary or "",
                                    "emb": emb_arr,
                                    "body": (body or "")[:500],
                                })
                        if recall._topics:
                            recall._edges = recall._load_edges_for_pg(cur, pg)
                            logger.info(
                                "topic_recall: loaded %d topics, %d edges from PG",
                                len(recall._topics),
                                len(recall._edges),
                            )
                            # 优化: 构建矩阵索引（match() 矩阵化用）
                            recall._build_matrix()
                            return
    except PrefetchDeadlineExceeded:
        raise
    except Exception as e:
        logger.warning("topic_recall PG load failed, fallback: %s", _safe_err(e)[:100])

    # 兜底：从 SQLite 加载
    db = _facade.DB_PATH()
    if os.path.exists(db):
        recall._store = _facade.TopicStore(db)
    if not recall._store:
        logger.warning("topic_recall: no data source (PG failed, SQLite not found)")
        return

    # 加载主题
    for t in recall._store.get_all_topics():
        row = recall._store.conn.execute(
            "SELECT embedding, body FROM topic_blocks WHERE id=?", (t["id"],)
        ).fetchone()
        if row and row[0]:
            emb = json.loads(row[0]) if isinstance(row[0], str) else row[0]
            recall._topics.append({
                "id": t["id"],
                "title": t["title"],
                "summary": t.get("summary", ""),
                "emb": np.array(emb),
                "body": (row[1] or "")[:500],
            })

    # 加载边
    edges = recall._store.conn.execute(
        "SELECT source_id, target_id, weight FROM topic_edges"
    ).fetchall()
    recall._edges = [(e[0], e[1], e[2] or 0.5) for e in edges]

    # 优化: 构建矩阵索引（match() 矩阵化用）
    recall._build_matrix()

    logger.info(
        "topic_recall loaded: %d topics, %d edges",
        len(recall._topics),
        len(recall._edges),
    )


def build_matrix(recall: Any) -> None:
    """优化: 构建矩阵索引

    将所有 topic 的 embedding 堆聚为 (N, 1024) numpy 矩阵，并预计算 L2 范数 (N,) 。
    match() 只要一次矩阵乘法就可以计算所有 cosine，避免 535 次 Python 循环＋重复计算 norm，快十倍。
    """
    if not recall._topics:
        recall._emb_matrix = None
        recall._emb_norms = None
        return

    from . import topic_recall as _facade

    logger = _facade.logger
    _safe_err = _facade._safe_err

    try:
        recall._emb_matrix = np.stack([t["emb"] for t in recall._topics]).astype(np.float32)
        recall._emb_norms = np.linalg.norm(recall._emb_matrix, axis=1)
    except Exception as e:
        logger.warning("topic_recall: _build_matrix failed: %s", _safe_err(e)[:100])
        recall._emb_matrix = None
        recall._emb_norms = None
