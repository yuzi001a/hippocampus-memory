"""v3_topic_correct — 主题卡手动校正工具

动作：
- edit:     编辑标题/摘要/正文（已有 v2_topic_edit 功能）
- merge:    将源主题合并到目标主题
- add_entry: 从对话消息添加条目到主题
- delete:   删除主题及关联条目

所有操作自动同步到 v3_cards.db
"""
from __future__ import annotations
import json
import logging
import os
from datetime import datetime
from pathlib import Path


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

logger = logging.getLogger("v3core.tools.topic_correct")

V3_TOPIC_CORRECT_SCHEMA = {
    "name": "v3_topic_correct",
    "description": "手动校正主题卡 — 编辑/合并/添加条目/删除/创建。对话中发现主题提炼不准确、需要合并相似主题、或者想把当前对话内容归入某个主题时使用。",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["edit", "merge", "add_entry", "delete", "create", "correct_claim"],
                "description": "操作类型: edit=编辑字段, correct_claim=更正/替代 Topic V2 claim, merge=合并主题, add_entry=添加条目, delete=删除主题, create=新建主题",
            },
            "topic_id": {
                "type": "string",
                "description": "目标主题 ID（如 't_2287cc5e'）。edit/correct_claim/add_entry/delete 必填，merge 时为目标主题；create 时不需要",
            },
            "field": {
                "type": "string",
                "enum": ["title", "summary", "body"],
                "description": "(edit 必填) 要编辑的字段",
            },
            "new_content": {
                "type": "string",
                "description": "(edit 必填) 新的字段内容",
            },
            "claim_id": {
                "type": "string",
                "description": "(correct_claim 可选) 要替代的精确 claim_id",
            },
            "old_claim_text": {
                "type": "string",
                "description": "(correct_claim 可选) 要替代的旧 claim 文本或唯一子串（未传 claim_id 时使用）",
            },
            "new_claim_text": {
                "type": "string",
                "description": "(correct_claim 可选) 替代后的新 claim 文本（留空表示仅撤回旧 claim）",
            },
            "reason": {
                "type": "string",
                "description": "(correct_claim 可选) 替代或撤回原因",
            },
            "claim_kind": {
                "type": "string",
                "description": "(correct_claim 可选) 新 claim 类型（如 fact/decision/preference）",
            },
            "effective_at": {
                "type": "string",
                "description": "(create / correct_claim 可选) 带时区的 ISO-8601 声明生效时间（如 2026-10-03T12:00:00+08:00）",
            },
            "source_qa_id": {
                "type": "integer",
                "description": "(correct_claim 可选) 触发此次更正的原始 QA ID；传入后新 claim 仅绑定该明确来源，不继承旧 claim 的 QA ID",
            },
            "evidence_qa_ids": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "(correct_claim 可选) 触发此次更正的明确 QA ID 列表；传入后新 claim 仅绑定这些明确来源",
            },
            "source_topic_id": {
                "type": "string",
                "description": "(merge 必填) 要合并到目标主题的源主题 ID，合并后源主题被删除",
            },
            "title": {
                "type": "string",
                "description": "(create 必填) 主题标题",
            },
            "summary": {
                "type": "string",
                "description": "(create 必填) 主题摘要",
            },
            "body": {
                "type": "string",
                "description": "(create 可选) 主题正文",
            },
            "keywords": {
                "type": "array",
                "items": {"type": "string"},
                "description": "(create 可选) 主题关键词",
            },
            "entry": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "用户提问内容"},
                    "answer": {"type": "string", "description": "助手回复内容"},
                    "source": {"type": "string", "description": "来源标识，如 session_id", "default": ""},
                    "timestamp": {"type": "string", "description": "时间戳 ISO 格式", "default": ""},
                },
                "description": "(add_entry 必填) 要添加的对话条目",
            },
        },
        "required": ["action"],
    },
}


def _get_store():
    from ..config import _resolve_data_dir
    from ..topic_store import TopicStore
    db_path = str(_resolve_data_dir() / 'v3_topic_full.db')
    return TopicStore(db_path)


def _sync_to_cards(topic_id: str) -> None:
    """同步 topic_block 到 v3_cards.db"""
    try:
        import sqlite3 as _s3
        from ..config import _resolve_data_dir
        
        store = _get_store()
        row = store.conn.execute(
            "SELECT id, title, body, summary FROM topic_blocks WHERE id=?", (topic_id,)
        ).fetchone()
        if not row or not row[2] or len(row[2].strip()) < 50:
            store.close()
            return
        
        body = row[2]
        cards_db = str(_resolve_data_dir() / 'v3_cards.db')
        conn = _s3.connect(cards_db)
        sid = f'topic_{topic_id}'
        now = datetime.now().isoformat()
        
        existing = conn.execute("SELECT source_id FROM cards WHERE source_id=?", (sid,)).fetchone()
        if existing:
            conn.execute("UPDATE cards SET content=?, updated_at=? WHERE source_id=?", (body, now, sid))
        else:
            conn.execute("""INSERT INTO cards (source_id,category,title,content,source,created_at,updated_at)
                VALUES (?, 'topic', ?, ?, 'topic_pipeline', ?, ?)""", (sid, row[1], body, now, now))
        conn.commit()
        conn.close()
        store.close()
    except Exception:
        pass


def _edit(args: dict) -> dict:
    """编辑主题字段 — 复用 v2_topic_edit 逻辑"""
    from .topic_edit import handle_v2_topic_edit
    result = handle_v2_topic_edit({
        "topic_id": args.get("topic_id", ""),
        "field": args.get("field", ""),
        "new_content": args.get("new_content", ""),
    })
    return json.loads(result)


def _merge(args: dict) -> dict:
    """合并主题：source → target，删除 source"""
    target = args.get("topic_id", "").replace("topic_", "").strip()
    source = args.get("source_topic_id", "").replace("topic_", "").strip()
    
    if not source:
        return {"success": False, "error": "缺少 source_topic_id（源主题ID）"}
    if source == target:
        return {"success": False, "error": "源和目标不能是同一主题"}
    
    store = _get_store()
    
    # 验证两个主题都存在
    t_row = store.conn.execute("SELECT id, title, body FROM topic_blocks WHERE id=?", (target,)).fetchone()
    s_row = store.conn.execute("SELECT id, title, body FROM topic_blocks WHERE id=?", (source,)).fetchone()
    if not t_row:
        store.close()
        return {"success": False, "error": f"目标主题 {target} 不存在"}
    if not s_row:
        store.close()
        return {"success": False, "error": f"源主题 {source} 不存在"}
    
    now = datetime.now().isoformat()
    
    # 1. 把 source 的所有 entries 改挂到 target
    store.conn.execute("UPDATE topic_entries SET topic_id=? WHERE topic_id=?", (target, source))
    entry_count = store.conn.execute(
        "SELECT COUNT(*) FROM topic_entries WHERE topic_id=?", (target,)
    ).fetchone()[0]
    
    # 2. 合并 body
    s_body = (s_row[2] or "").strip()
    t_body = (t_row[2] or "").strip()
    if s_body and t_body:
        merged_body = t_body + "\n\n---\n\n合并来源 [" + s_row[1] + "]:\n" + s_body[:1000]
    elif s_body:
        merged_body = s_body
    else:
        merged_body = t_body
    
    store.conn.execute(
        "UPDATE topic_blocks SET body=?, updated_at=? WHERE id=?",
        (merged_body, now, target)
    )
    
    # 3. 删除 source
    store.conn.execute("DELETE FROM topic_blocks WHERE id=?", (source,))
    store.conn.commit()
    
    # 4. 同步到 v3_cards.db
    _sync_to_cards(target)
    # 删除旧的 source card
    try:
        import sqlite3 as _s3
        from ..config import _resolve_data_dir
        cards_db = str(_resolve_data_dir() / 'v3_cards.db')
        conn = _s3.connect(cards_db)
        conn.execute("DELETE FROM cards WHERE source_id=?", (f"topic_{source}",))
        conn.commit()
        conn.close()
    except Exception:
        pass
    
    store.close()
    
    return {
        "success": True,
        "message": f"已合并 '{s_row[1]}' → '{t_row[1]}'",
        "target_id": target,
        "target_title": t_row[1],
        "total_entries": entry_count,
    }


def _add_entry(args: dict) -> dict:
    """向主题添加一条对话条目"""
    topic_id = args.get("topic_id", "").replace("topic_", "").strip()
    entry = args.get("entry", {})
    
    if not entry or not entry.get("question", "").strip():
        return {"success": False, "error": "entry 缺少 question"}
    
    store = _get_store()
    
    # 验证主题存在
    row = store.conn.execute("SELECT id, title FROM topic_blocks WHERE id=?", (topic_id,)).fetchone()
    if not row:
        store.close()
        return {"success": False, "error": f"主题 {topic_id} 不存在"}
    
    # 获取当前最大 seq
    max_seq = store.conn.execute(
        "SELECT COALESCE(MAX(seq), 0) FROM topic_entries WHERE topic_id=?", (topic_id,)
    ).fetchone()[0]
    
    import hashlib
    entry_id = hashlib.md5(
        (topic_id + entry.get("question", "") + entry.get("answer", "")).encode()
    ).hexdigest()[:16]
    
    ts = entry.get("timestamp", "") or datetime.now().isoformat()
    source = entry.get("source", "") or "manual_correction"
    
    store.conn.execute(
        """INSERT INTO topic_entries (id, topic_id, seq, timestamp, source, question, answer, is_qa)
           VALUES (?, ?, ?, ?, ?, ?, ?, 1)""",
        (entry_id, topic_id, max_seq + 1, ts, source,
         entry.get("question", ""), entry.get("answer", ""))
    )
    store.conn.commit()
    store.close()
    
    return {
        "success": True,
        "message": f"已添加条目到 '{row[1]}'",
        "entry_id": entry_id,
        "topic_id": topic_id,
        "seq": max_seq + 1,
    }


def _delete(args: dict) -> dict:
    """删除主题及关联条目"""
    topic_id = args.get("topic_id", "").replace("topic_", "").strip()
    if not topic_id:
        return {"success": False, "error": "缺少 topic_id"}
    
    store = _get_store()
    row = store.conn.execute("SELECT id, title FROM topic_blocks WHERE id=?", (topic_id,)).fetchone()
    if not row:
        store.close()
        return {"success": False, "error": f"主题 {topic_id} 不存在"}
    
    # 计数
    entry_count = store.conn.execute(
        "SELECT COUNT(*) FROM topic_entries WHERE topic_id=?", (topic_id,)
    ).fetchone()[0]
    
    # 删除
    store.conn.execute("DELETE FROM topic_entries WHERE topic_id=?", (topic_id,))
    store.conn.execute("DELETE FROM topic_blocks WHERE id=?", (topic_id,))
    store.conn.commit()
    store.close()
    
    # 清理 v3_cards.db
    try:
        import sqlite3 as _s3
        from ..config import _resolve_data_dir
        cards_db = str(_resolve_data_dir() / 'v3_cards.db')
        conn = _s3.connect(cards_db)
        conn.execute("DELETE FROM cards WHERE source_id=?", (f"topic_{topic_id}",))
        conn.commit()
        conn.close()
    except Exception:
        pass
    
    return {
        "success": True,
        "message": f"已删除主题 '{row[1]}'（含 {entry_count} 条条目）",
        "topic_id": topic_id,
    }


def _create(args: dict) -> dict:
    """新建主题 — 转发到 v2_topic_create"""
    from .topic_create import handle_v2_topic_create
    title = (args or {}).get("title", "").strip()
    summary = (args or {}).get("summary", "").strip()
    body = (args or {}).get("body", "")
    keywords = (args or {}).get("keywords") or []

    if not title or not summary:
        return {"success": False, "error": "缺少必填参数 title / summary"}

    raw = handle_v2_topic_create({
        "title": title,
        "summary": summary,
        "body": body,
        "keywords": keywords,
    })
    try:
        result = json.loads(raw)
    except Exception:
        return {"success": False, "error": f"v2_topic_create 返回非 JSON: {raw[:200]}"}
    return result


def _cfg_has_pg(cfg) -> bool:
    if cfg is None:
        return False
    if isinstance(cfg, dict):
        pg = cfg.get("pg")
        if not isinstance(pg, dict):
            storage = cfg.get("storage")
            pg = storage.get("pg") if isinstance(storage, dict) else None
        return bool(isinstance(pg, dict) and pg.get("host") and pg.get("database"))
    pg_obj = getattr(cfg, "pg", None)
    return bool(pg_obj is not None and getattr(pg_obj, "host", None) and getattr(pg_obj, "database", None))


def _notify_recall_invalidation(core) -> None:
    if core is None:
        return
    notify = getattr(core, "_notify_topic_recall_invalidation", None)
    if callable(notify):
        try:
            notify()
        except Exception as exc:
            logger.warning("topic_correct on_topics_commit 失败 (非阻塞): %s", _safe_err(exc)[:120])


def _summarize_dossier(dossier) -> str:
    active_texts = [c.text for c in dossier.authoritative_claims() if c.text]
    if active_texts:
        return "；".join(active_texts[-2:])[:240]
    return str(dossier.authoritative_summary() or dossier.title or "")


def _embed_topic_text(text: str, topic_id: str, embed_cfg, *, embed_fn=None, embed_model: str = ""):
    txt = str(text or "").strip()[:1000]
    if not txt:
        return None, ""
    if embed_fn is not None:
        vec = embed_fn(txt)
        if vec and isinstance(vec[0], (list, tuple)):
            vec = vec[0]
        if vec:
            return [float(x) for x in vec], str(embed_model or "")
        return None, str(embed_model or "")
    if embed_cfg is not None:
        from ..embed_failures import embed_for_write
        from ..embedding import DURABLE_WRITE_EMBED_POLICY

        out = embed_for_write(
            txt,
            embed_cfg,
            entity_table="topics",
            entity_id=topic_id,
            phase="topic_correct",
            policy=DURABLE_WRITE_EMBED_POLICY,
        )
        if not out.ok:
            logger.warning(
                "topic_correct embedding %s for %s: class=%s",
                out.status.value,
                topic_id,
                out.error_class,
            )
        return out.vector, str(embed_cfg.get("_fingerprint") or "")
    return None, ""


def _upsert_pg_topic(
    cur,
    *,
    topic_id: str,
    title: str,
    summary: str,
    body: str,
    keywords: list[str],
    emb,
    fp: str,
    status: str = "active",
    create_only: bool = False,
) -> bool:
    emb_str = "[" + ",".join(str(float(x)) for x in emb) + "]" if emb else None
    kw_list = [str(k) for k in (keywords or []) if str(k).strip()]
    # A manual create uses a short, deterministic ID. A collision is never an edit.
    conflict = "ON CONFLICT (topic_id) DO NOTHING" if create_only else (
        "ON CONFLICT (topic_id) DO UPDATE SET "
        "title = EXCLUDED.title, "
        "summary = EXCLUDED.summary, "
        "body = EXCLUDED.body, "
        "keywords = EXCLUDED.keywords, "
        "status = EXCLUDED.status, "
        "embed_model = COALESCE(NULLIF(EXCLUDED.embed_model, ''), public.topics.embed_model), "
        "embedding = COALESCE(EXCLUDED.embedding, public.topics.embedding), "
        "updated_at = NOW()"
    )
    cur.execute(
        "INSERT INTO public.topics "
        "(topic_id, title, summary, body, keywords, status, embed_model, embedding, updated_at) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, NOW()) " + conflict,
        (topic_id, title, summary, body, kw_list, status, str(fp or ""), emb_str),
    )
    return not create_only or cur.rowcount == 1


def _pg_table_exists(cur, qualified_name: str) -> bool:
    cur.execute("SELECT to_regclass(%s)", (qualified_name,))
    row = cur.fetchone()
    if not row:
        raise RuntimeError(f"could not inspect {qualified_name}")
    return bool(row[0])


def _read_admin_topics(cur, topic_ids, path, *, migrate_legacy=True):
    """Hydrate requested rows, never relational claims from a filesystem mirror.

    JSON is writable only on installations without claim tables. With those tables
    present a legacy dossier is a migration input only for an existing PG topic
    positively found to have zero claim rows. SQL errors are not empty results.
    """
    from ..topic_v2 import (
        TopicConsolidatorV2, _has_pg_claims_tables, _load_dossiers_from_pg_claims, load_dossiers,
    )

    relational = _has_pg_claims_tables(cur, strict=True)
    rows = {}
    for tid in topic_ids:
        cur.execute(
            "SELECT topic_id, title, summary, body, keywords, status FROM public.topics WHERE topic_id = %s",
            (tid,),
        )
        row = cur.fetchone()
        if row is not None:
            rows[tid] = row
    if not relational:
        legacy = load_dossiers(path)
        return rows, {d.topic_id: d for d in legacy}, legacy
    values = [dict(zip(("topic_id", "title", "summary", "body", "keywords", "status"), row))
              for row in rows.values()]
    hydrated, pending = _load_dossiers_from_pg_claims(cur, values)
    by_id = {d.topic_id: d for d in hydrated}
    if pending and migrate_legacy:
        local = {d.topic_id: d for d in load_dossiers(path)}
        unseeded = []
        for row in pending:
            tid = row["topic_id"]
            d = local.get(tid)
            if d is not None and (d.current_claims or d.superseded_claims):
                # Claim/evidence history exists only here; ordinary fields belong to PG.
                d.title = str(row["title"] or tid)
                d.summary = str(row["summary"] or "")
                d.keywords = list(row["keywords"] or [])
                d.status = str(row["status"] or "active")
                by_id[tid] = d
            else:
                unseeded.append(row)
        for d in TopicConsolidatorV2(embed_fn=lambda _: []).seed_from_legacy_topics(unseeded):
            by_id[d.topic_id] = d
    return rows, by_id, None


def _sync_admin_dossier(cur, dossier, *, creating=False):
    """A normal claim upsert may not implicitly take an ID owned by another topic.

    A merge explicitly reparents its source rows first. In particular, recreating
    its old source must not take those deterministic claim IDs back. This preflight
    and the upserts run in the same transaction under the database writer guard.
    """
    from ..topic_v2 import _stable_claim_id, _sync_dossiers_to_pg_claims

    ids = [
        _stable_claim_id(dossier.topic_id, c.claim_id, c.text, status, c.evidence_qa_ids)
        for status, claims in (("active", dossier.current_claims), ("superseded", dossier.superseded_claims))
        for c in claims
    ]
    if creating:
        cur.execute("SELECT 1 FROM public.topic_claims WHERE claim_id = ANY(%s) OR topic_id = %s LIMIT 1",
                    (ids, dossier.topic_id))
    else:
        cur.execute("SELECT 1 FROM public.topic_claims WHERE claim_id = ANY(%s) AND topic_id <> %s LIMIT 1",
                    (ids, dossier.topic_id))
    if cur.fetchone() is not None:
        raise RuntimeError("Topic V2 claim ID is already in use; refusing to overwrite existing history")
    _sync_dossiers_to_pg_claims(cur, [dossier])


def _pg_tx_exec(pg, fn):
    from ..topic_v2 import _pg_conn_ctx

    with _pg_conn_ctx(pg) as conn:
        if conn is None:
            raise RuntimeError("PostgreSQL connection unavailable")
        manual_tx = getattr(conn, "autocommit", None) is True
        with conn.cursor() as cur:
            if manual_tx:
                cur.execute("BEGIN")
            try:
                res = fn(cur)
                if manual_tx:
                    cur.execute("COMMIT")
            except Exception:
                if manual_tx:
                    try:
                        cur.execute("ROLLBACK")
                    except Exception:
                        pass
                raise
        if not manual_tx and callable(getattr(conn, "commit", None)):
            conn.commit()
        return res


def _pg_edit(args: dict, *, pg, state_dir, embed_cfg, embed_fn=None, embed_model: str = "") -> dict:
    from ..topic_v2 import (
        _topic_write_guard,
        encode_topic_v2_header,
        parse_topic_v2_header,
        save_dossiers,
        strip_topic_v2_header,
    )

    topic_id = (args.get("topic_id") or "").replace("topic_", "").strip()
    field = str(args.get("field") or "").strip()
    new_content = str(args.get("new_content") or "")
    if not topic_id or field not in ("title", "summary", "body") or not new_content.strip():
        return {"success": False, "error": "缺少或无效参数 topic_id / field / new_content"}

    with _topic_write_guard(pg, state_dir):
        dossiers_path = state_dir / "topic_v2_dossiers.json"
        rows, by_id, legacy = _pg_tx_exec(
            pg, lambda cur: _read_admin_topics(cur, [topic_id], dossiers_path, migrate_legacy=False)
        )
        row = rows.get(topic_id)
        if not row:
            return {"success": False, "error": f"主题 {topic_id} 不存在"}

        _, row_title, row_summary, row_body, row_keywords, row_status = row
        title = str(row_title or "")
        summary = str(row_summary or "")
        body = str(row_body or "")
        keywords = list(row_keywords or [])
        status = str(row_status or "active")

        if field == "title":
            title = new_content.strip()[:200]
        elif field == "summary":
            summary = new_content.strip()[:1000]
        else:
            # The operator edits prose, not the evidence lineage in a v2 header.
            # Prefer the relational projection; on a legacy row retain its PG header.
            dossier = by_id.get(topic_id) if legacy is None else None
            existing_hdr = parse_topic_v2_header(body)
            clean_new = strip_topic_v2_header(new_content.lstrip())[:8000]
            if dossier is not None:
                body = f"{encode_topic_v2_header(dossier)}\n{clean_new}"
            elif existing_hdr is not None:
                hdr = f"<!-- topic_v2:{json.dumps(existing_hdr, separators=(',', ':'), ensure_ascii=False)} -->"
                body = f"{hdr}\n{clean_new}"
            else:
                body = clean_new

        emb_text = f"{title} {summary} {strip_topic_v2_header(body)[:200]}"
        emb, fp = _embed_topic_text(emb_text, topic_id, embed_cfg, embed_fn=embed_fn, embed_model=embed_model)

        def _apply(cur):
            _upsert_pg_topic(
                cur,
                topic_id=topic_id,
                title=title,
                summary=summary,
                body=body,
                keywords=keywords,
                emb=emb,
                fp=fp,
                status=status,
            )

        _pg_tx_exec(pg, _apply)

        dossier = by_id.get(topic_id)
        if legacy is not None and dossier is not None:
            dossier.title = title
            dossier.summary = summary
            if emb is not None:
                dossier.embedding = emb
                dossier.embed_model = fp
            save_dossiers(dossiers_path, legacy)

        return {
            "success": True,
            "engine": "pg_topic_v2",
            "topic_id": topic_id,
            "field": field,
            "message": f"已更新主题 '{title}' 的 {field}",
        }


def _parse_optional_effective_at(args: dict) -> tuple[str, str | None]:
    raw = (args or {}).get("effective_at")
    if raw is None or raw == "":
        return "", None
    from ..active_memory_store import _parse_as_of

    dt, err = _parse_as_of(raw)
    if err is not None:
        return "", err
    return dt.isoformat(), None


def _pg_correct_claim(args: dict, *, pg, state_dir, embed_cfg, embed_fn=None, embed_model: str = "") -> dict:
    from datetime import timezone
    from ..topic_v2 import (
        SupersededClaim,
        TopicClaim,
        _topic_write_guard,
        _stable_claim_id,
        save_dossiers,
    )

    topic_id = (args.get("topic_id") or "").replace("topic_", "").strip()
    claim_id = str(args.get("claim_id") or "").strip()
    old_claim_text = str(args.get("old_claim_text") or "").strip()
    new_claim_text = str(args.get("new_claim_text") or "").strip()
    reason = str(args.get("reason") or "").strip() or "manual_correction"
    claim_kind = str(args.get("claim_kind") or "").strip()

    if not topic_id:
        return {"success": False, "error": "缺少 topic_id"}
    if not claim_id and not old_claim_text:
        return {"success": False, "error": "correct_claim 需要提供 claim_id 或 old_claim_text"}
    eff_iso, eff_err = _parse_optional_effective_at(args)
    if eff_err is not None:
        return {"success": False, "error": eff_err}

    with _topic_write_guard(pg, state_dir):
        dossiers_path = state_dir / "topic_v2_dossiers.json"
        rows, by_id, legacy = _pg_tx_exec(pg, lambda cur: _read_admin_topics(cur, [topic_id], dossiers_path))
        trow = rows.get(topic_id)
        if trow is None:
            return {"success": False, "error": f"主题 {topic_id} 不存在"}
        dossier = by_id.get(topic_id)
        if dossier is None:
            return {"success": False, "error": f"主题 {topic_id} 尚未结构化为 Topic V2 dossier"}

        target_claim = None
        if claim_id:
            for c in dossier.current_claims:
                if c.claim_id == claim_id:
                    target_claim = c
                    break
            if target_claim is None:
                return {"success": False, "error": f"主题 {topic_id} 中未找到活跃 claim_id={claim_id}"}
        else:
            exact = [c for c in dossier.current_claims if c.text.strip() == old_claim_text]
            if len(exact) == 1:
                target_claim = exact[0]
            else:
                needle = old_claim_text.casefold()
                partial = [c for c in dossier.current_claims if needle in c.text.casefold()]
                if len(partial) == 1:
                    target_claim = partial[0]
                elif len(partial) > 1:
                    return {
                        "success": False,
                        "error": f"old_claim_text 匹配到 {len(partial)} 条 claim，请传入精确 claim_id",
                    }
                else:
                    return {"success": False, "error": f"主题 {topic_id} 中未找到匹配 '{old_claim_text[:40]}' 的活跃 claim"}

        explicit_qa_ids: list[int] = []
        raw_ev_list = args.get("evidence_qa_ids")
        if isinstance(raw_ev_list, (list, tuple)):
            for raw_qid in raw_ev_list:
                if isinstance(raw_qid, bool):
                    continue
                try:
                    qid_int = int(raw_qid)
                except (TypeError, ValueError):
                    continue
                if qid_int > 0 and qid_int not in explicit_qa_ids:
                    explicit_qa_ids.append(qid_int)
        raw_src_qa = args.get("source_qa_id")
        if raw_src_qa is not None and not isinstance(raw_src_qa, bool):
            try:
                src_qid_int = int(raw_src_qa)
                if src_qid_int > 0 and src_qid_int not in explicit_qa_ids:
                    explicit_qa_ids.append(src_qid_int)
            except (TypeError, ValueError):
                pass

        old_evidence = set(target_claim.evidence_qa_ids)
        if any(qid in old_evidence for qid in explicit_qa_ids):
            return {
                "success": False,
                "error": "更正来源须为新的用户 QA：旧主张的证据只保留为历史，不可重用为新主张的支持。",
            }
        # A manual correction is still an authorized current claim without a
        # source link. Preserve old links on the superseded row only, so recall
        # can demote the old QA unless it genuinely supports another active claim.
        new_claim_qas = explicit_qa_ids if new_claim_text else []
        evidence_provenance = "explicit_source_qa" if new_claim_qas else "manual_unlinked"

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        dossier.current_claims = [c for c in dossier.current_claims if c is not target_claim]

        new_claim = None
        if new_claim_text:
            new_cid = _stable_claim_id(
                topic_id,
                "",
                new_claim_text,
                "active",
                new_claim_qas,
            )
            # A -> B -> A is a third revision, not permission to overwrite
            # the first A. Keep existing IDs unchanged in the ordinary case.
            used_ids = {c.claim_id for c in (*dossier.current_claims, *dossier.superseded_claims, target_claim)}
            if new_cid in used_ids:
                from uuid import uuid4
                new_cid = f"c_{topic_id}_{uuid4().hex}"
            new_claim = TopicClaim(
                claim_id=new_cid,
                text=new_claim_text,
                kind=claim_kind or target_claim.kind or "fact",
                evidence_qa_ids=new_claim_qas,
                updated_at=now_iso,
                effective_at=eff_iso,
            )
            dossier.current_claims.append(new_claim)

        sup_cid = _stable_claim_id(
            topic_id,
            target_claim.claim_id,
            target_claim.text,
            "superseded",
            target_claim.evidence_qa_ids,
        )
        sup_claim = SupersededClaim(
            text=target_claim.text,
            replaced_by_claim_id=new_claim.claim_id if new_claim is not None else "",
            reason=reason,
            superseded_at=now_iso,
            evidence_qa_ids=list(target_claim.evidence_qa_ids),
            claim_id=sup_cid,
            kind=target_claim.kind or "fact",
            effective_at=target_claim.effective_at,
        )
        dossier.superseded_claims.append(sup_claim)
        dossier.summary = _summarize_dossier(dossier)
        body = dossier.render_current_body(include_header=True)

        emb, fp = _embed_topic_text(
            dossier.embedding_text(),
            topic_id,
            embed_cfg,
            embed_fn=embed_fn,
            embed_model=embed_model,
        )
        if emb is not None:
            dossier.embedding = emb
            dossier.embed_model = fp

        def _commit_claim_fix(cur):
            _upsert_pg_topic(
                cur,
                topic_id=topic_id,
                title=dossier.title or str(trow[1] or ""),
                summary=dossier.summary,
                body=body,
                keywords=list(dossier.keywords or trow[4] or []),
                emb=emb,
                fp=fp,
                status=dossier.status or "active",
            )
            if legacy is None:
                _sync_admin_dossier(cur, dossier)

        _pg_tx_exec(pg, _commit_claim_fix)
        if legacy is not None:
            save_dossiers(dossiers_path, legacy)
        rebuild_requested = False
        if state_dir is not None:
            try:
                from ..derived_dependency import request_derived_rebuild

                request_derived_rebuild(
                    Path(state_dir),
                    reason="topic_correct_claim",
                    topic_id=topic_id,
                )
                rebuild_requested = True
            except Exception as exc:
                logger.warning("topic_correct: derived rebuild request unavailable: %s", type(exc).__name__)

        return {
            "success": True,
            "engine": "pg_topic_v2",
            "topic_id": topic_id,
            "superseded_claim_id": sup_cid,
            "new_claim_id": new_claim.claim_id if new_claim is not None else "",
            "evidence_provenance": evidence_provenance,
            "inherited_evidence_qa_ids": [],
            "derived_rebuild_requested": rebuild_requested,
            "message": f"已更正主题 '{dossier.title}' 的 claim",
        }


ERR_SOURCE_TOPIC_INVALIDATED = "SOURCE_TOPIC_INVALIDATED"
ERR_INVALIDATION_CHECK_FAILED = "INVALIDATION_CHECK_FAILED"


class _SourceTopicInvalidated(RuntimeError):
    """Raised inside a merge transaction when the source topic is invalidated."""


def _source_topic_is_invalidated(cur, source_topic_id: str) -> bool:
    """Return True if ``source_topic_id`` has any ``derived_kind = 'topic'``
    row in ``public.derived_memory_invalidations``.

    Returns False only when the table is positively absent (legacy schema) or
    positively queried with zero matching rows. Any SQL or inspection error
    propagates so the caller fails closed.
    """
    if not _pg_table_exists(cur, "public.derived_memory_invalidations"):
        return False
    cur.execute(
        "SELECT 1 FROM public.derived_memory_invalidations "
        "WHERE derived_kind = 'topic' AND derived_id = %s LIMIT 1",
        (source_topic_id,),
    )
    return cur.fetchone() is not None


def _pg_merge(args: dict, *, pg, state_dir, embed_cfg, embed_fn=None, embed_model: str = "") -> dict:
    from ..topic_v2 import (
        _topic_write_guard,
        save_dossiers,
        strip_topic_v2_header,
    )

    target = (args.get("topic_id") or "").replace("topic_", "").strip()
    source = (args.get("source_topic_id") or "").replace("topic_", "").strip()
    if not source:
        return {"success": False, "error": "缺少 source_topic_id（源主题ID）"}
    if source == target:
        return {"success": False, "error": "源和目标不能是同一主题"}

    with _topic_write_guard(pg, state_dir):
        dossiers_path = state_dir / "topic_v2_dossiers.json"
        rows, by_id, legacy = _pg_tx_exec(pg, lambda cur: _read_admin_topics(cur, [target, source], dossiers_path))
        t_row, s_row = rows.get(target), rows.get(source)
        if not t_row:
            return {"success": False, "error": f"目标主题 {target} 不存在"}
        if not s_row:
            return {"success": False, "error": f"源主题 {source} 不存在"}

        try:
            source_invalidated = _pg_tx_exec(
                pg, lambda cur: _source_topic_is_invalidated(cur, source)
            )
        except Exception as exc:
            return {
                "success": False,
                "error_code": ERR_INVALIDATION_CHECK_FAILED,
                "source_topic_id": source,
                "target_topic_id": target,
                "error": f"无法校验源主题 {source} 的失效状态，已拒绝合并: {_safe_err(exc)}",
            }
        if source_invalidated:
            return {
                "success": False,
                "error_code": ERR_SOURCE_TOPIC_INVALIDATED,
                "source_topic_id": source,
                "target_topic_id": target,
                "error": (
                    f"源主题 {source} 已被标记为失效（derived_memory_invalidations），"
                    "拒绝合并到活跃主题；请先重建或删除该失效源主题"
                ),
            }

        t_dossier, s_dossier = by_id.get(target), by_id.get(source)
        t_title = str(t_row[1] or "")
        t_summary = str(t_row[2] or "")
        t_body_clean = strip_topic_v2_header(str(t_row[3] or "")).strip()
        s_body_clean = strip_topic_v2_header(str(s_row[3] or "")).strip()
        merged_keywords = list(dict.fromkeys([*(t_row[4] or []), *(s_row[4] or [])]))

        if t_dossier is not None and s_dossier is not None:
            existing_texts = {c.text.strip() for c in t_dossier.current_claims}
            for c in s_dossier.current_claims:
                if c.text.strip() not in existing_texts:
                    t_dossier.current_claims.append(c)
                    existing_texts.add(c.text.strip())
            sup_texts = {s.text.strip() for s in t_dossier.superseded_claims}
            for s in s_dossier.superseded_claims:
                if s.text.strip() not in sup_texts:
                    t_dossier.superseded_claims.append(s)
                    sup_texts.add(s.text.strip())
            t_dossier.keywords = list(dict.fromkeys([*t_dossier.keywords, *s_dossier.keywords]))
            t_dossier.last_evidence_qa_id = max(t_dossier.last_evidence_qa_id, s_dossier.last_evidence_qa_id)
            if s_dossier.last_evidence_at and s_dossier.last_evidence_at > t_dossier.last_evidence_at:
                t_dossier.last_evidence_at = s_dossier.last_evidence_at
            t_dossier.summary = _summarize_dossier(t_dossier)
            merged_body = t_dossier.render_current_body(include_header=True)
            t_summary = t_dossier.summary
            merged_keywords = list(t_dossier.keywords)
            emb_text = t_dossier.embedding_text()
        else:
            if s_body_clean and t_body_clean:
                merged_body = f"{t_body_clean}\n\n---\n\n合并来源 [{s_row[1]}]:\n{s_body_clean[:1000]}"
            else:
                merged_body = t_body_clean or s_body_clean
            emb_text = f"{t_title} {t_summary} {merged_body[:200]}"

        emb, fp = _embed_topic_text(emb_text, target, embed_cfg, embed_fn=embed_fn, embed_model=embed_model)
        if t_dossier is not None and emb is not None:
            t_dossier.embedding = emb
            t_dossier.embed_model = fp

        def _commit_merge(cur):
            if _source_topic_is_invalidated(cur, source):
                raise _SourceTopicInvalidated(source)
            if _pg_table_exists(cur, "public.topic_entries"):
                cur.execute("UPDATE public.topic_entries SET topic_id = %s WHERE topic_id = %s", (target, source))
                cur.execute("SELECT COUNT(*) FROM public.topic_entries WHERE topic_id = %s", (target,))
                entry_cnt = int((cur.fetchone() or (0,))[0] or 0)
            else:
                entry_cnt = 0
            if legacy is None:
                from ..topic_v2 import _topic_claims_has_recording_clocks
                stamp = ", recorded_payload_at = NOW()" if _topic_claims_has_recording_clocks(cur) else ""
                cur.execute(f"UPDATE public.topic_claims SET topic_id = %s{stamp} WHERE topic_id = %s", (target, source))
                cur.execute(
                    "DELETE FROM public.topic_claim_evidence e "
                    "WHERE e.topic_id = %s AND EXISTS ("
                    "  SELECT 1 FROM public.topic_claim_evidence t "
                    "  WHERE t.claim_id = e.claim_id AND t.qa_id = e.qa_id AND t.relation = e.relation AND t.topic_id = %s"
                    ")",
                    (source, target),
                )
                cur.execute("UPDATE public.topic_claim_evidence SET topic_id = %s WHERE topic_id = %s", (target, source))
                if t_dossier is not None:
                    _sync_admin_dossier(cur, t_dossier)
            _upsert_pg_topic(
                cur,
                topic_id=target,
                title=t_title,
                summary=t_summary,
                body=merged_body,
                keywords=merged_keywords,
                emb=emb,
                fp=fp,
                status=t_dossier.status if t_dossier is not None else str(t_row[5] or "active"),
            )
            cur.execute("DELETE FROM public.topics WHERE topic_id = %s", (source,))
            from ..yin_revisions import record_changes
            record_changes(cur, [source, target])
            return entry_cnt

        try:
            total_entries = _pg_tx_exec(pg, _commit_merge)
        except _SourceTopicInvalidated:
            return {
                "success": False,
                "error_code": ERR_SOURCE_TOPIC_INVALIDATED,
                "source_topic_id": source,
                "target_topic_id": target,
                "error": (
                    f"源主题 {source} 已被标记为失效（derived_memory_invalidations），"
                    "拒绝合并到活跃主题；请先重建或删除该失效源主题"
                ),
            }
        if legacy is not None:
            save_dossiers(dossiers_path, [d for d in legacy if d.topic_id != source])

        return {
            "success": True,
            "engine": "pg_topic_v2",
            "message": f"已合并 '{s_row[1]}' → '{t_title}'",
            "target_id": target,
            "target_title": t_title,
            "total_entries": total_entries,
        }


def _pg_create(args: dict, *, pg, state_dir, embed_cfg, embed_fn=None, embed_model: str = "") -> dict:
    import hashlib
    from datetime import timezone
    from ..topic_v2 import (
        TopicClaim,
        TopicDossier,
        _topic_write_guard,
        _stable_claim_id,
        save_dossiers,
    )

    title = str(args.get("title") or "").strip()[:50]
    summary = str(args.get("summary") or "").strip()[:500]
    body_in = str(args.get("body") or "").strip()[:3000]
    keywords = [str(k).strip() for k in (args.get("keywords") or []) if str(k).strip()]
    if not title or not summary:
        return {"success": False, "error": "缺少必填参数 title / summary"}
    eff_iso, eff_err = _parse_optional_effective_at(args)
    if eff_err is not None:
        return {"success": False, "error": eff_err}

    topic_id = "t_" + hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    claim_txt = body_in or summary
    cid = _stable_claim_id(topic_id, "", claim_txt, "active", ())

    with _topic_write_guard(pg, state_dir):
        dossiers_path = state_dir / "topic_v2_dossiers.json"
        dossier = TopicDossier(
            topic_id=topic_id,
            title=title,
            summary=summary,
            current_claims=[TopicClaim(claim_id=cid, text=claim_txt, kind="fact", evidence_qa_ids=[], updated_at=now_iso, effective_at=eff_iso)],
            keywords=keywords,
            last_evidence_at=now_iso,
            status="active",
        )
        rendered_body = dossier.render_current_body(include_header=True)
        emb, fp = _embed_topic_text(dossier.embedding_text(), topic_id, embed_cfg, embed_fn=embed_fn, embed_model=embed_model)
        if emb is not None:
            dossier.embedding = emb
            dossier.embed_model = fp

        def _commit_create(cur):
            from ..topic_v2 import _has_pg_claims_tables, load_dossiers
            legacy = None if _has_pg_claims_tables(cur, strict=True) else load_dossiers(dossiers_path)
            if legacy is not None and any(d.topic_id == topic_id for d in legacy):
                return False, None
            inserted = _upsert_pg_topic(
                cur,
                topic_id=topic_id,
                title=title,
                summary=summary,
                body=rendered_body,
                keywords=keywords,
                emb=emb,
                fp=fp,
                status="active",
                create_only=True,
            )
            if not inserted:
                return False, None
            if legacy is None:
                _sync_admin_dossier(cur, dossier, creating=True)
            return True, legacy

        created, legacy = _pg_tx_exec(pg, _commit_create)
        if not created:
            return {"success": False, "error": f"主题 {topic_id} 已存在"}
        if legacy is not None:
            save_dossiers(dossiers_path, [*legacy, dossier])

        return {
            "success": True,
            "engine": "pg_topic_v2",
            "topic_id": topic_id,
            "title": title,
            "message": f"已创建主题 '{title}' ({topic_id})",
        }


def _pg_add_entry(args: dict, *, pg, state_dir, embed_cfg, embed_fn=None, embed_model: str = "") -> dict:
    import hashlib
    from datetime import timezone
    from ..topic_v2 import (
        TopicClaim,
        _topic_write_guard,
        _stable_claim_id,
        save_dossiers,
    )

    topic_id = (args.get("topic_id") or "").replace("topic_", "").strip()
    entry = args.get("entry") or {}
    q = str(entry.get("question") or "").strip()
    a = str(entry.get("answer") or "").strip()
    if not topic_id or not q:
        return {"success": False, "error": "缺少 topic_id 或 entry.question"}
    ts = str(entry.get("timestamp") or "") or datetime.now(timezone.utc).isoformat()
    source = str(entry.get("source") or "") or "manual_correction"
    entry_id = hashlib.md5(f"{topic_id}{q}{a}".encode("utf-8")).hexdigest()[:16]

    with _topic_write_guard(pg, state_dir):
        dossiers_path = state_dir / "topic_v2_dossiers.json"

        def _commit_entry(cur):
            rows, by_id, legacy = _read_admin_topics(cur, [topic_id], dossiers_path)
            trow = rows.get(topic_id)
            if not trow:
                return None
            dossier = by_id.get(topic_id)
            next_seq = 1
            if _pg_table_exists(cur, "public.topic_entries"):
                cur.execute("SELECT COALESCE(MAX(seq), 0) FROM public.topic_entries WHERE topic_id = %s", (topic_id,))
                next_seq = int((cur.fetchone() or (0,))[0] or 0) + 1
                cur.execute(
                    "INSERT INTO public.topic_entries (topic_id, seq, timestamp, source, question, answer) "
                    "VALUES (%s, %s, %s, %s, %s, %s)",
                    (topic_id, next_seq, ts, source, q, a),
                )
            if dossier is not None:
                claim_txt = f"{q} -> {a}" if a else q
                cid = _stable_claim_id(topic_id, "", claim_txt, "active", ())
                if not any(c.claim_id == cid for c in dossier.current_claims):
                    dossier.current_claims.append(
                        TopicClaim(claim_id=cid, text=claim_txt, kind="fact", evidence_qa_ids=[], updated_at=ts)
                    )
                dossier.summary = _summarize_dossier(dossier)
                emb, fp = _embed_topic_text(dossier.embedding_text(), topic_id, embed_cfg, embed_fn=embed_fn, embed_model=embed_model)
                if emb is not None:
                    dossier.embedding = emb
                    dossier.embed_model = fp
                _upsert_pg_topic(
                    cur,
                    topic_id=topic_id,
                    title=dossier.title or str(trow[1] or ""),
                    summary=dossier.summary,
                    body=dossier.render_current_body(include_header=True),
                    keywords=list(dossier.keywords or trow[4] or []),
                    emb=emb,
                    fp=fp,
                    status=str(trow[5] or "active"),
                )
                if legacy is None:
                    _sync_admin_dossier(cur, dossier)
            return (str(trow[1] or ""), next_seq, legacy if dossier is not None else None)

        res = _pg_tx_exec(pg, _commit_entry)
        if res is None:
            return {"success": False, "error": f"主题 {topic_id} 不存在"}
        if res[2] is not None:
            save_dossiers(dossiers_path, res[2])
        return {
            "success": True,
            "engine": "pg_topic_v2",
            "message": f"已添加条目到 '{res[0]}'",
            "entry_id": entry_id,
            "topic_id": topic_id,
            "seq": res[1],
        }


def _pg_delete(args: dict, *, pg, state_dir) -> dict:
    from ..topic_v2 import (
        _topic_write_guard,
        save_dossiers,
    )

    topic_id = (args.get("topic_id") or "").replace("topic_", "").strip()
    if not topic_id:
        return {"success": False, "error": "缺少 topic_id"}

    with _topic_write_guard(pg, state_dir):
        dossiers_path = state_dir / "topic_v2_dossiers.json"

        def _commit_delete(cur):
            from ..topic_v2 import _has_pg_claims_tables, load_dossiers
            legacy = None if _has_pg_claims_tables(cur, strict=True) else load_dossiers(dossiers_path)
            cur.execute("SELECT title FROM public.topics WHERE topic_id = %s", (topic_id,))
            trow = cur.fetchone()
            if not trow:
                return None
            title = str(trow[0] or "")
            entry_count = 0
            linked_qas: set[int] = set()
            if _pg_table_exists(cur, "public.topic_entries"):
                cur.execute(
                    "SELECT DISTINCT source_qa_id FROM public.topic_entries "
                    "WHERE topic_id = %s AND source_qa_id IS NOT NULL",
                    (topic_id,),
                )
                for row in cur.fetchall() or ():
                    if row and row[0] is not None:
                        linked_qas.add(int(row[0]))
                cur.execute("SELECT COUNT(*) FROM public.topic_entries WHERE topic_id = %s", (topic_id,))
                entry_count = int((cur.fetchone() or (0,))[0] or 0)
                cur.execute("DELETE FROM public.topic_entries WHERE topic_id = %s", (topic_id,))
            if legacy is None:
                cur.execute(
                    "SELECT DISTINCT qa_id FROM public.topic_claim_evidence WHERE topic_id = %s",
                    (topic_id,),
                )
                for row in cur.fetchall() or ():
                    if row and row[0] is not None:
                        linked_qas.add(int(row[0]))
                cur.execute("DELETE FROM public.topic_claim_evidence WHERE topic_id = %s", (topic_id,))
                cur.execute("DELETE FROM public.topic_claims WHERE topic_id = %s", (topic_id,))
            cur.execute("DELETE FROM public.topics WHERE topic_id = %s", (topic_id,))
            from ..derived_invalidation import propagate_topic_claim_invalidations
            from ..yin_revisions import record_changes
            record_changes(cur, [topic_id])
            if linked_qas:
                propagate_topic_claim_invalidations(
                    cur,
                    topic_id=topic_id,
                    superseded_claim_id=f"deleted_topic:{topic_id}",
                    evidence_qa_ids=sorted(linked_qas),
                    replacement_claim_id="",
                    reason="topic_deleted",
                )
            return title, entry_count, legacy

        deleted = _pg_tx_exec(pg, _commit_delete)
        if deleted is None:
            return {"success": False, "error": f"主题 {topic_id} 不存在"}
        legacy = deleted[2]
        if legacy is not None and any(d.topic_id == topic_id for d in legacy):
            save_dossiers(dossiers_path, [d for d in legacy if d.topic_id != topic_id])
        if state_dir is not None:
            try:
                from ..derived_dependency import request_derived_rebuild

                request_derived_rebuild(
                    Path(state_dir),
                    reason="topic_deleted",
                    topic_id=topic_id,
                )
            except Exception:
                pass
        return {
            "success": True,
            "engine": "pg_topic_v2",
            "message": f"已删除主题 '{deleted[0]}'（含 {deleted[1]} 条条目）",
            "topic_id": topic_id,
        }


def handle_v3_topic_correct(args: dict, **kw) -> str:
    """入口：根据 action 分发（PG 可用时直写 PG + Topic V2，否则回落本地 SQLite）"""
    action = (args or {}).get("action", "")
    topic_id = (args or {}).get("topic_id", "").replace("topic_", "").strip()

    if not action:
        return json.dumps({"success": False, "error": "缺少 action"}, ensure_ascii=False)
    if not topic_id and action != "create":
        return json.dumps({"success": False, "error": "缺少 topic_id"}, ensure_ascii=False)

    pool = kw.get("pool") if kw.get("pool") is not None else kw.get("pg_pool")
    if kw.get("runtime_context") and pool is None:
        return json.dumps({
            "success": False,
            "error": "Runtime-backed topic correction requires its PgPool owner",
        }, ensure_ascii=False)

    core = kw.get("core")
    cfg = kw.get("effective_config")
    if cfg is None and core is not None:
        cfg = getattr(core, "_config", None) or getattr(core, "config", None)
    if cfg is None:
        from ._scope import current_scope

        cfg = current_scope()

    pg = pool
    if pg is None and core is not None:
        pg = getattr(core, "_pg_pool", None) or getattr(core, "_pg", None)
    if pg is None and _cfg_has_pg(cfg):
        from ..pg_store import PgEmbedStore

        pg = PgEmbedStore(cfg)

    if pg is not None:
        from ..config import _resolve_data_dir
        from ..embedding import safe_embed_cfg
        from ..topic_v2 import _TopicWriteBusy

        state_dir = _resolve_data_dir(cfg)
        embed_cfg = safe_embed_cfg(cfg) if cfg is not None else None
        embed_fn = kw.get("embed_fn")
        embed_model = str(kw.get("embed_model") or "")
        pg_handlers = {
            "edit": lambda a: _pg_edit(a, pg=pg, state_dir=state_dir, embed_cfg=embed_cfg, embed_fn=embed_fn, embed_model=embed_model),
            "correct_claim": lambda a: _pg_correct_claim(a, pg=pg, state_dir=state_dir, embed_cfg=embed_cfg, embed_fn=embed_fn, embed_model=embed_model),
            "merge": lambda a: _pg_merge(a, pg=pg, state_dir=state_dir, embed_cfg=embed_cfg, embed_fn=embed_fn, embed_model=embed_model),
            "create": lambda a: _pg_create(a, pg=pg, state_dir=state_dir, embed_cfg=embed_cfg, embed_fn=embed_fn, embed_model=embed_model),
            "add_entry": lambda a: _pg_add_entry(a, pg=pg, state_dir=state_dir, embed_cfg=embed_cfg, embed_fn=embed_fn, embed_model=embed_model),
            "delete": lambda a: _pg_delete(a, pg=pg, state_dir=state_dir),
        }
        handler = pg_handlers.get(action)
        if not handler:
            return json.dumps({"success": False, "error": f"不支持的操作: {action}"}, ensure_ascii=False)
        try:
            result = handler(args)
            if result.get("success"):
                _notify_recall_invalidation(core)
                try:
                    from ..revision_guard import invalidate_recall_caches

                    invalidate_recall_caches(pg)
                except Exception as exc:
                    logger.warning(
                        "topic_correct invalidate_recall_caches 失败 (非阻塞): %s",
                        _safe_err(exc)[:120],
                    )
                if action in ("correct_claim", "delete", "merge") and core is not None:
                    req_rebuild = getattr(core, "_request_derived_rebuild_async", None)
                    if callable(req_rebuild):
                        try:
                            req_rebuild(
                                reason=f"topic_{action}", topic_id=topic_id,
                                coalesce=action != "merge", wake_pending=True,
                            )
                        except Exception:
                            pass
            return json.dumps(result, ensure_ascii=False)
        except _TopicWriteBusy as e:
            return json.dumps({
                "success": False, "retryable": True, "skipped_reason": "pg_advisory_lock_busy", "error": _safe_err(e),
            }, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"success": False, "error": f"{action} 失败: {_safe_err(e)}"}, ensure_ascii=False)

    if action == "correct_claim":
        return json.dumps({
            "success": False,
            "error": "correct_claim 需要 PostgreSQL / Topic V2 存储支持",
        }, ensure_ascii=False)

    handlers = {
        "edit": _edit,
        "merge": _merge,
        "add_entry": _add_entry,
        "delete": _delete,
        "create": _create,
    }

    handler = handlers.get(action)
    if not handler:
        return json.dumps({"success": False, "error": f"不支持的操作: {action}"}, ensure_ascii=False)

    try:
        if cfg is not None:
            from ._scope import scoped

            with scoped(cfg):
                result = handler(args)
        else:
            result = handler(args)
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"success": False, "error": f"{action} 失败: {_safe_err(e)}"}, ensure_ascii=False)
