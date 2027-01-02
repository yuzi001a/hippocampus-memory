"""Multi-hop ``chain_recall`` traversal and M03 QA invalidation helpers for ``TopicRecall``.

Facade-level seams (``_resolve_data_dir``, ``call_embedding``, ``logger``, and
``_safe_err``) are resolved through ``v3core.topic_recall`` so monkeypatches on
the facade continue to take effect. The ``call_embedding`` site declares
explicit ``timeout`` and ``retries`` budgets to satisfy
``test_embedding_policy_guard.py``.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from ._deadline import PrefetchDeadlineExceeded


def read_invalidated_qa_ids(pg: Any) -> tuple[frozenset[int], Optional[str]]:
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


def chain_recall(recall: Any, query: str) -> dict:
    """链式召回 — topic 不足时走印 → topic 条目

    1. topic 卡匹配（同 match()）
    2. 如果匹配不足（最高 cos < 0.65）：读最新印做上下文（PG yin 优先，文件兜底）
    3. 对命中的 topic 取 entries
    """
    from . import topic_recall as _facade

    logger = _facade.logger
    _safe_err = _facade._safe_err

    base = _facade._resolve_data_dir()
    result = {
        "cards": [],
        "yin_context": "",
        "entries": [],
        "raw_messages": [],
        "source": "topic",
    }

    # Step 1: topic 卡匹配
    matches = recall.match(query)
    if matches:
        result["cards"] = [
            (
                float(sim),
                {
                    "id": t["id"],
                    "title": t["title"],
                    "summary": t["summary"],
                    "body": t["body"],
                },
            )
            for sim, t in matches
        ]

    # Step 2: 如果匹配弱，读最新印做上下文（PG 优先）
    best_sim = matches[0][0] if matches else 0.0
    if not matches or best_sim < 0.65:
        yin_text = ""
        read_current = False
        try:
            with recall.lease() as pg:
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
            y_dir = base / "y"
            y_files = sorted(y_dir.glob("y_*.md"))
            if y_files:
                try:
                    raw_yin = y_files[-1].read_text(encoding="utf-8")
                    # Without PG we cannot establish that a referenced claim still holds.
                    yin_text = "\n".join(line for line in raw_yin.splitlines() if "【依据" not in line)
                except Exception:
                    pass

        if yin_text:
            yin_text = re.sub(r"<think>.*?</think>", "", yin_text, flags=re.DOTALL).strip()
            result["yin_context"] = yin_text[:1500]
            result["source"] = "yin_topic" if yin_text else "topic"

    # Step 3: 对命中的 topic 取 entries（PG 优先，SQLite 兜底）
    # 2026-08-22 G1C: 相关性优先 — 有 query 向量时按 entry embedding cosine 排序;
    # 带 source_qa_id 的条目回读 qa_pairs 原文 (full=True), 按 qa id 去重;
    # source_qa_id 列不存在/值为空 → 回退旧语义 (seq LIMIT 5 截断文本)。
    if matches:
        # 复用 match 已算好的 query 向量, 避免二次 embedding 调用
        q_emb = None
        try:
            if recall._embed_cfg is not None:
                q_emb = _facade.call_embedding(
                    query[:1000],
                    recall._embed_cfg,
                    timeout=2.5,
                    retries=1,
                )
        except Exception as _e:
            logger.debug(
                "chain_recall: query embedding 失败, 降级 seq 排序: %s",
                str(_e)[:60],
            )
            q_emb = None
        topic_ids = [t["id"] for _, t in matches[:2]]
        inv_qa_ids: Optional[frozenset[int]] = None
        inv_qa_list: list[int] = []
        inv_qa_checked = False
        for tid in topic_ids:
            entries_data = []
            # PG 相关性路径: source_qa_id JOIN qa_pairs 原文 + cosine 排序
            try:
                with recall.lease() as _pg:
                    if _pg:
                        if not inv_qa_checked:
                            inv_qa_checked = True
                            inv_qa_ids, inv_err = recall._read_invalidated_qa_ids(_pg)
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
                                            "LEFT JOIN qa_pairs qp ON qp.id = te.source_qa_id "
                                            "WHERE te.topic_id=%s AND te.embedding IS NOT NULL "
                                            "AND (te.source_qa_id IS NULL OR NOT (te.source_qa_id = ANY(%s))) "
                                            "ORDER BY cosine DESC LIMIT 5",
                                            (emb_str, tid, inv_qa_list),
                                        )
                                    else:
                                        _cur.execute(
                                            "SELECT te.seq, te.question, te.answer, "
                                            "te.source_qa_id, qp.question, qp.answer, "
                                            "1 - (te.embedding <=> %s::vector) AS cosine "
                                            "FROM topic_entries te "
                                            "LEFT JOIN qa_pairs qp ON qp.id = te.source_qa_id "
                                            "WHERE te.topic_id=%s AND te.embedding IS NOT NULL "
                                            "ORDER BY cosine DESC LIMIT 5",
                                            (emb_str, tid),
                                        )
                                    for r in _cur.fetchall():
                                        seq_v, q_trunc, a_trunc, sqaid, q_full, a_full, _cos = r
                                        if sqaid is not None and int(sqaid) in inv_qa_set:
                                            continue
                                        if sqaid and q_full is not None:
                                            entries_data.append({
                                                "seq": seq_v,
                                                "q": q_full or "",
                                                "a": a_full or "",
                                                "source_qa_id": int(sqaid),
                                                "full": True,
                                            })
                                        else:
                                            entries_data.append({
                                                "seq": seq_v,
                                                "q": (q_trunc or "")[:200],
                                                "a": (a_trunc or "")[:200],
                                            })
                            except PrefetchDeadlineExceeded:
                                raise
                            except Exception as e_col:
                                if (
                                    "source_qa_id" not in str(e_col).lower()
                                    and "does not exist" not in str(e_col).lower()
                                ):
                                    raise
                                _pg.rollback()
                                has_source_qa_col = False
                                entries_data = []  # 列缺失 → 走旧 SQL
                        if not entries_data:
                            # 最新 5 条兜底 (无向量 / 无 source_qa_id 列): seq DESC LIMIT 5
                            seq_rows = None
                            if has_source_qa_col:
                                try:
                                    with _pg.cursor() as _cur:
                                        if inv_qa_list:
                                            _cur.execute(
                                                "SELECT seq, question, answer, timestamp, source_qa_id "
                                                "FROM topic_entries WHERE topic_id=%s "
                                                "AND (source_qa_id IS NULL OR NOT (source_qa_id = ANY(%s))) "
                                                "ORDER BY seq DESC LIMIT 5",
                                                (tid, inv_qa_list),
                                            )
                                        else:
                                            _cur.execute(
                                                "SELECT seq, question, answer, timestamp, source_qa_id "
                                                "FROM topic_entries WHERE topic_id=%s "
                                                "ORDER BY seq DESC LIMIT 5",
                                                (tid,),
                                            )
                                        seq_rows = _cur.fetchall()
                                except PrefetchDeadlineExceeded:
                                    raise
                                except Exception as e_col:
                                    if (
                                        "source_qa_id" not in str(e_col).lower()
                                        and "does not exist" not in str(e_col).lower()
                                    ):
                                        raise
                                    _pg.rollback()
                                    seq_rows = None
                            if seq_rows is not None:
                                for r in seq_rows:
                                    sqaid = r[4] if len(r) > 4 else None
                                    if sqaid is not None and int(sqaid) in inv_qa_set:
                                        continue
                                    entries_data.append({
                                        "seq": r[0],
                                        "q": (r[1] or "")[:200],
                                        "a": (r[2] or "")[:200],
                                    })
                            else:
                                with _pg.cursor() as _cur:
                                    _cur.execute(
                                        "SELECT seq, question, answer, timestamp "
                                        "FROM topic_entries WHERE topic_id=%s ORDER BY seq DESC LIMIT 5",
                                        (tid,),
                                    )
                                    for r in _cur.fetchall():
                                        entries_data.append({
                                            "seq": r[0],
                                            "q": (r[1] or "")[:200],
                                            "a": (r[2] or "")[:200],
                                        })
            except PrefetchDeadlineExceeded:
                raise
            except Exception as e:
                logger.debug("chain_recall PG entries 失败: %s", _safe_err(e)[:100])
            # SQLite 兜底（仅当 PG 没数据且 recall._store 可用）
            if not entries_data and recall._store:
                try:
                    rows = recall._store.conn.execute(
                        "SELECT seq, question, answer, timestamp "
                        "FROM topic_entries WHERE topic_id=? ORDER BY seq DESC LIMIT 5",
                        (tid,),
                    ).fetchall()
                    entries_data = [
                        {"seq": r[0], "q": (r[1] or "")[:200], "a": (r[2] or "")[:200]}
                        for r in rows
                    ]
                except Exception as e:
                    logger.debug("chain_recall SQLite entries 失败: %s", _safe_err(e)[:100])
            # 2026-08-22 G1C: 按 source_qa_id 去重 (同一 QA 只出现一次);
            # 无 source_qa_id 的条目按 (seq,q) 键去重。
            _seen = set()
            _deduped = []
            for e in entries_data:
                k = e.get("source_qa_id") or (e.get("seq"), e.get("q", ""))
                if k in _seen:
                    continue
                _seen.add(k)
                _deduped.append(e)
            entries_data = _deduped
            if entries_data:
                result["entries"].append({
                    "topic_id": tid,
                    "entries": entries_data,
                })

    return result
