"""Session Checkpoints — durable task-continuity state across pre_compress and session switches.

Dual-store persistence:
  1. Atomic local JSON under ``<state_dir>/session_checkpoints/<safe_sid>.json``
     (retains up to 20 most-recent checkpoints per session).
  2. Optional PostgreSQL ``public.session_checkpoints`` table when available
     (checked via ``SELECT to_regclass('public.session_checkpoints')``; degrades
     cleanly to local JSON when absent or unavailable).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import re
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger("v3core.session_checkpoint")

_CHECKPOINT_DIR_NAME = "session_checkpoints"
_MAX_LOCAL_CHECKPOINTS = 20
_LOCAL_LOCK = threading.RLock()

_DECISION_CUE_RE = re.compile(
    r"(?:决定|拍板|定下来|采用|切换到|改为|统一|方案|decided|agreed|switched to|will use)",
    re.I,
)
_DONE_CUE_RE = re.compile(
    r"(?:已完成|已修复|已合并|已验证|通过|done|completed|fixed|merged|passed)",
    re.I,
)
_OPEN_CUE_RE = re.compile(
    r"(?:待确认|未解决|阻塞|报错|疑问|\?$|？$|todo|open question|blocked|pending)",
    re.I,
)
_NEXT_CUE_RE = re.compile(
    r"(?:下一步|接下来|继续|待办|计划|next step|next:|follow[- ]up)",
    re.I,
)
_ENTITY_RE = re.compile(
    r"(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+|t_[0-9a-f]{6,12}|mem_[A-Za-z0-9_-]+|PR\s*#\d+|#\d+)"
)
_REF_RE = re.compile(
    r"(?:<ref:[^>]+>|qa_sync/[^\s)\]]+|delivery/[^\s)\]]+)"
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_sid(session_id: str) -> str:
    raw = str(session_id or "").strip() or "default"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    if not cleaned:
        cleaned = "s"
    if len(cleaned) > 80 or cleaned != raw:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
        return f"{cleaned[:60]}_{digest}"
    return cleaned


def _dedupe_str_list(items: Sequence[Any], *, limit: int = 8, max_item_len: int = 220) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items or ():
        s = re.sub(r"\s+", " ", str(raw or "").strip())
        if not s:
            continue
        if len(s) > max_item_len:
            s = s[: max_item_len - 1].rstrip() + "…"
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def _coerce_json_list(val: Any) -> list[str]:
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if str(x or "").strip()]
        except Exception:
            return [val] if val.strip() else []
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val if str(x or "").strip()]
    return []


@dataclass
class SessionCheckpoint:
    """Structured continuity snapshot for a long-running or handed-off session."""

    checkpoint_id: str
    session_id: str
    parent_session_id: str = ""
    host: str = "legacy"
    trigger: str = "manual"
    goal: str = ""
    summary: str = ""
    decisions: list[str] = field(default_factory=list)
    completed_steps: list[str] = field(default_factory=list)
    open_questions: list[str] = field(default_factory=list)
    next_steps: list[str] = field(default_factory=list)
    active_entities: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    turn_count: int = 0
    message_count: int = 0
    created_at: str = field(default_factory=_now_iso)
    agent_id: str = ""
    project_id: str = ""
    scope: str = "session"

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "session_id": self.session_id,
            "parent_session_id": self.parent_session_id,
            "host": self.host,
            "trigger": self.trigger,
            "goal": self.goal,
            "summary": self.summary,
            "decisions": list(self.decisions),
            "completed_steps": list(self.completed_steps),
            "open_questions": list(self.open_questions),
            "next_steps": list(self.next_steps),
            "active_entities": list(self.active_entities),
            "evidence_refs": list(self.evidence_refs),
            "turn_count": int(self.turn_count),
            "message_count": int(self.message_count),
            "created_at": self.created_at,
            "agent_id": self.agent_id,
            "project_id": self.project_id,
            "scope": self.scope,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionCheckpoint":
        d = dict(data or {})
        created = d.get("created_at")
        if hasattr(created, "isoformat"):
            created_str = created.isoformat()
        else:
            created_str = str(created or _now_iso())
        return cls(
            checkpoint_id=str(d.get("checkpoint_id") or f"cp_{uuid.uuid4().hex[:12]}"),
            session_id=str(d.get("session_id") or ""),
            parent_session_id=str(d.get("parent_session_id") or ""),
            host=str(d.get("host") or "legacy"),
            trigger=str(d.get("trigger") or "manual"),
            goal=str(d.get("goal") or ""),
            summary=str(d.get("summary") or ""),
            decisions=_coerce_json_list(d.get("decisions")),
            completed_steps=_coerce_json_list(d.get("completed_steps")),
            open_questions=_coerce_json_list(d.get("open_questions")),
            next_steps=_coerce_json_list(d.get("next_steps")),
            active_entities=_coerce_json_list(d.get("active_entities")),
            evidence_refs=_coerce_json_list(d.get("evidence_refs")),
            turn_count=int(d.get("turn_count") or 0),
            message_count=int(d.get("message_count") or 0),
            created_at=created_str,
            agent_id=str(d.get("agent_id") or ""),
            project_id=str(d.get("project_id") or ""),
            scope=str(d.get("scope") or "session"),
        )

    def format_context_block(self, max_chars: int = 1800) -> str:
        """Format whole lines cleanly within ``max_chars`` for context injection."""
        lines: list[str] = [
            f"[任务检查点恢复] (id={self.checkpoint_id}, session={self.session_id}, trigger={self.trigger})"
        ]
        if self.goal:
            lines.append(f"目标: {self.goal}")
        if self.summary:
            lines.append(f"进展摘要: {self.summary}")
        if self.decisions:
            lines.append("已定决策: " + " | ".join(self.decisions[:5]))
        if self.completed_steps:
            lines.append("已完成: " + " | ".join(self.completed_steps[:5]))
        if self.open_questions:
            lines.append("待确认: " + " | ".join(self.open_questions[:4]))
        if self.next_steps:
            lines.append("下一步: " + " | ".join(self.next_steps[:5]))
        if self.active_entities:
            lines.append("关键实体: " + ", ".join(self.active_entities[:8]))
        if self.evidence_refs:
            lines.append("证据引用: " + ", ".join(self.evidence_refs[:6]))

        if len(lines) <= 1:
            return ""
        kept: list[str] = []
        total = 0
        for ln in lines:
            cost = len(ln) + (1 if kept else 0)
            if total + cost > max_chars:
                break
            kept.append(ln)
            total += cost
        return "\n".join(kept) if len(kept) > 1 else ""


def _msg_role_content(msg: Any) -> tuple[str, str]:
    if isinstance(msg, dict):
        return str(msg.get("role") or ""), str(msg.get("content") or "")
    return str(getattr(msg, "role", "") or ""), str(getattr(msg, "content", "") or "")


def extract_checkpoint_from_messages(
    session_id: str,
    messages: Sequence[Any],
    *,
    parent_session_id: str = "",
    host: str = "legacy",
    trigger: str = "pre_compress",
) -> SessionCheckpoint:
    """Zero-LLM deterministic extractor building a SessionCheckpoint from transcript."""
    msgs = list(messages or ())
    user_msgs: list[str] = []
    assistant_msgs: list[str] = []
    decisions: list[str] = []
    completed: list[str] = []
    open_q: list[str] = []
    next_steps: list[str] = []
    entities: list[str] = []
    refs: list[str] = []

    for msg in msgs:
        role, raw_content = _msg_role_content(msg)
        content = raw_content.strip()
        if not content:
            continue
        entities.extend(_ENTITY_RE.findall(content))
        refs.extend(_REF_RE.findall(content))
        if role == "user":
            user_msgs.append(content)
        elif role == "assistant":
            assistant_msgs.append(content)

        if role in ("user", "assistant"):
            for line in content.splitlines():
                ln = line.strip(" -*\t")
                if len(ln) < 6:
                    continue
                if _DECISION_CUE_RE.search(ln):
                    decisions.append(ln)
                if _DONE_CUE_RE.search(ln):
                    completed.append(ln)
                if _NEXT_CUE_RE.search(ln):
                    next_steps.append(ln)
                elif _OPEN_CUE_RE.search(ln):
                    open_q.append(ln)

    goal = ""
    for u in user_msgs:
        first = re.sub(r"\s+", " ", u.splitlines()[0]).strip()
        if len(first) >= 4:
            goal = first[:220]
            break

    summary_parts: list[str] = []
    if user_msgs:
        last_u = re.sub(r"\s+", " ", user_msgs[-1]).strip()[:160]
        summary_parts.append(f"最近请求: {last_u}")
    if assistant_msgs:
        last_a = re.sub(r"\s+", " ", assistant_msgs[-1]).strip()[:200]
        summary_parts.append(f"最近进展: {last_a}")
    summary = "；".join(summary_parts)

    cp_id = "cp_" + uuid.uuid4().hex[:12]
    return SessionCheckpoint(
        checkpoint_id=cp_id,
        session_id=str(session_id or ""),
        parent_session_id=str(parent_session_id or ""),
        host=str(host or "legacy"),
        trigger=str(trigger or "pre_compress"),
        goal=goal,
        summary=summary,
        decisions=_dedupe_str_list(decisions, limit=6),
        completed_steps=_dedupe_str_list(completed, limit=6),
        open_questions=_dedupe_str_list(open_q, limit=5),
        next_steps=_dedupe_str_list(next_steps, limit=5),
        active_entities=_dedupe_str_list(entities, limit=10, max_item_len=120),
        evidence_refs=_dedupe_str_list(refs, limit=10, max_item_len=160),
        turn_count=len(user_msgs),
        message_count=len(msgs),
        created_at=_now_iso(),
    )


@contextlib.contextmanager
def _pg_conn_ctx(pg: Any):
    if pg is None:
        yield None
        return
    lease_fn = getattr(pg, "lease", None)
    if callable(lease_fn):
        with pg.lease(timeout=5.0) as lease:
            yield getattr(lease, "connection", lease)
        return
    connect_fn = getattr(pg, "_connect", None)
    if callable(connect_fn):
        yield connect_fn()
        return
    if hasattr(pg, "cursor"):
        yield pg
        return
    yield None


def _has_pg_checkpoint_table(cur: Any) -> bool:
    try:
        cur.execute("SELECT to_regclass('public.session_checkpoints')")
        row = cur.fetchone()
        return bool(row and row[0])
    except Exception:
        return False


def _local_path_for(state_dir: str | Path, session_id: str) -> Path:
    return Path(state_dir) / _CHECKPOINT_DIR_NAME / f"{_safe_sid(session_id)}.json"


def _read_local_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, list) else []
    except Exception:
        return []


def _write_local_list(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _has_pg_checkpoint_scope_cols(cur: Any) -> bool:
    try:
        cur.execute(
            "SELECT count(*) FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = 'session_checkpoints' "
            "AND column_name IN ('agent_id', 'project_id', 'scope')"
        )
        row = cur.fetchone()
        return bool(row and int(row[0] or 0) >= 3)
    except Exception:
        return False


def _row_to_checkpoint(row: Sequence[Any]) -> SessionCheckpoint:
    payload: dict[str, Any] = {
        "checkpoint_id": row[0],
        "session_id": row[1],
        "parent_session_id": row[2],
        "host": row[3],
        "trigger": row[4],
        "goal": row[5],
        "summary": row[6],
        "decisions": row[7],
        "completed_steps": row[8],
        "open_questions": row[9],
        "next_steps": row[10],
        "active_entities": row[11],
        "evidence_refs": row[12],
        "turn_count": row[13],
        "message_count": row[14],
        "created_at": row[15],
    }
    if len(row) >= 19:
        payload["agent_id"] = row[16]
        payload["project_id"] = row[17]
        payload["scope"] = row[18]
    return SessionCheckpoint.from_dict(payload)


def save_checkpoint(
    checkpoint: SessionCheckpoint,
    *,
    pg: Any = None,
    state_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Persist ``checkpoint`` atomically to local JSON and (when ready) PG."""
    payload = checkpoint.to_dict()
    local_saved = False
    pg_saved = False
    local_file = ""

    if state_dir is not None:
        p = _local_path_for(state_dir, checkpoint.session_id)
        with _LOCAL_LOCK:
            existing = _read_local_list(p)
            filtered = [x for x in existing if x.get("checkpoint_id") != checkpoint.checkpoint_id]
            filtered.append(payload)
            if len(filtered) > _MAX_LOCAL_CHECKPOINTS:
                filtered = filtered[-_MAX_LOCAL_CHECKPOINTS:]
            _write_local_list(p, filtered)
        local_saved = True
        local_file = str(p)

    if pg is not None:
        try:
            with _pg_conn_ctx(pg) as conn:
                if conn is not None:
                    with conn.cursor() as cur:
                        if _has_pg_checkpoint_table(cur):
                            has_scope = _has_pg_checkpoint_scope_cols(cur)
                            if has_scope:
                                cur.execute(
                                    """
                                    INSERT INTO public.session_checkpoints (
                                        checkpoint_id, session_id, parent_session_id, host, trigger,
                                        goal, summary, decisions, completed_steps, open_questions,
                                        next_steps, active_entities, evidence_refs,
                                        turn_count, message_count, created_at,
                                        agent_id, project_id, scope
                                    ) VALUES (
                                        %s, %s, %s, %s, %s,
                                        %s, %s, %s::jsonb, %s::jsonb, %s::jsonb,
                                        %s::jsonb, %s::jsonb, %s::jsonb,
                                        %s, %s, %s::timestamptz,
                                        %s, %s, %s
                                    )
                                    ON CONFLICT (checkpoint_id) DO NOTHING
                                    """,
                                    (
                                        checkpoint.checkpoint_id,
                                        checkpoint.session_id,
                                        checkpoint.parent_session_id,
                                        checkpoint.host,
                                        checkpoint.trigger,
                                        checkpoint.goal,
                                        checkpoint.summary,
                                        json.dumps(checkpoint.decisions, ensure_ascii=False),
                                        json.dumps(checkpoint.completed_steps, ensure_ascii=False),
                                        json.dumps(checkpoint.open_questions, ensure_ascii=False),
                                        json.dumps(checkpoint.next_steps, ensure_ascii=False),
                                        json.dumps(checkpoint.active_entities, ensure_ascii=False),
                                        json.dumps(checkpoint.evidence_refs, ensure_ascii=False),
                                        int(checkpoint.turn_count),
                                        int(checkpoint.message_count),
                                        checkpoint.created_at,
                                        checkpoint.agent_id,
                                        checkpoint.project_id,
                                        checkpoint.scope or "session",
                                    ),
                                )
                            else:
                                cur.execute(
                                    """
                                    INSERT INTO public.session_checkpoints (
                                        checkpoint_id, session_id, parent_session_id, host, trigger,
                                        goal, summary, decisions, completed_steps, open_questions,
                                        next_steps, active_entities, evidence_refs,
                                        turn_count, message_count, created_at
                                    ) VALUES (
                                        %s, %s, %s, %s, %s,
                                        %s, %s, %s::jsonb, %s::jsonb, %s::jsonb,
                                        %s::jsonb, %s::jsonb, %s::jsonb,
                                        %s, %s, %s::timestamptz
                                    )
                                    ON CONFLICT (checkpoint_id) DO NOTHING
                                    """,
                                    (
                                        checkpoint.checkpoint_id,
                                        checkpoint.session_id,
                                        checkpoint.parent_session_id,
                                        checkpoint.host,
                                        checkpoint.trigger,
                                        checkpoint.goal,
                                        checkpoint.summary,
                                        json.dumps(checkpoint.decisions, ensure_ascii=False),
                                        json.dumps(checkpoint.completed_steps, ensure_ascii=False),
                                        json.dumps(checkpoint.open_questions, ensure_ascii=False),
                                        json.dumps(checkpoint.next_steps, ensure_ascii=False),
                                        json.dumps(checkpoint.active_entities, ensure_ascii=False),
                                        json.dumps(checkpoint.evidence_refs, ensure_ascii=False),
                                        int(checkpoint.turn_count),
                                        int(checkpoint.message_count),
                                        checkpoint.created_at,
                                    ),
                                )
                            if not getattr(conn, "autocommit", False):
                                conn.commit()
                            pg_saved = True
        except Exception as exc:
            logger.warning("session_checkpoint PG save fallback to local: %s", exc)

    return {
        "success": bool(local_saved or pg_saved),
        "checkpoint": payload,
        "local_saved": local_saved,
        "pg_saved": pg_saved,
        "local_path": local_file,
    }


def load_latest_checkpoint(
    session_id: str,
    *,
    pg: Any = None,
    state_dir: str | Path | None = None,
    parent_session_id: str = "",
    include_parent: bool = True,
    project_id: str = "",
    agent_id: str = "",
) -> SessionCheckpoint | None:
    """Load latest checkpoint for ``session_id`` (or ``parent_session_id`` / project scope)."""
    candidates = [str(session_id or "").strip()]
    if include_parent and parent_session_id and str(parent_session_id).strip() not in candidates:
        candidates.append(str(parent_session_id).strip())
    proj = str(project_id or "").strip()

    if pg is not None:
        try:
            with _pg_conn_ctx(pg) as conn:
                if conn is not None:
                    with conn.cursor() as cur:
                        if _has_pg_checkpoint_table(cur):
                            has_scope = _has_pg_checkpoint_scope_cols(cur)
                            cols = (
                                "checkpoint_id, session_id, parent_session_id, host, trigger, "
                                "goal, summary, decisions, completed_steps, open_questions, "
                                "next_steps, active_entities, evidence_refs, "
                                "turn_count, message_count, created_at"
                                + (", agent_id, project_id, scope" if has_scope else "")
                            )
                            for sid in candidates:
                                if not sid:
                                    continue
                                cur.execute(
                                    f"SELECT {cols} FROM public.session_checkpoints "
                                    "WHERE session_id = %s ORDER BY created_at DESC LIMIT 1",
                                    (sid,),
                                )
                                row = cur.fetchone()
                                if row is not None:
                                    return _row_to_checkpoint(row)
                            if has_scope and proj:
                                cur.execute(
                                    f"SELECT {cols} FROM public.session_checkpoints "
                                    "WHERE project_id = %s AND scope = 'project' "
                                    "ORDER BY created_at DESC LIMIT 1",
                                    (proj,),
                                )
                                row = cur.fetchone()
                                if row is not None:
                                    return _row_to_checkpoint(row)
        except Exception as exc:
            logger.warning("session_checkpoint PG load fallback to local: %s", exc)

    if state_dir is not None:
        with _LOCAL_LOCK:
            for sid in candidates:
                if not sid:
                    continue
                items = _read_local_list(_local_path_for(state_dir, sid))
                if items:
                    return SessionCheckpoint.from_dict(items[-1])
            if proj:
                cp_dir = Path(state_dir) / _CHECKPOINT_DIR_NAME
                if cp_dir.is_dir():
                    best: dict[str, Any] | None = None
                    for fp in sorted(cp_dir.glob("*.json")):
                        for item in _read_local_list(fp):
                            if str(item.get("project_id") or "") == proj and str(item.get("scope") or "") == "project":
                                if best is None or str(item.get("created_at") or "") >= str(best.get("created_at") or ""):
                                    best = item
                    if best is not None:
                        return SessionCheckpoint.from_dict(best)
    return None


def list_checkpoints(
    session_id: str,
    *,
    pg: Any = None,
    state_dir: str | Path | None = None,
    limit: int = 5,
) -> list[SessionCheckpoint]:
    """List recent checkpoints for ``session_id`` newest-first."""
    lim = max(1, min(50, int(limit or 5)))
    sid = str(session_id or "").strip()
    if not sid:
        return []

    if pg is not None:
        try:
            with _pg_conn_ctx(pg) as conn:
                if conn is not None:
                    with conn.cursor() as cur:
                        if _has_pg_checkpoint_table(cur):
                            cur.execute(
                                """
                                SELECT checkpoint_id, session_id, parent_session_id, host, trigger,
                                       goal, summary, decisions, completed_steps, open_questions,
                                       next_steps, active_entities, evidence_refs,
                                       turn_count, message_count, created_at
                                FROM public.session_checkpoints
                                WHERE session_id = %s
                                ORDER BY created_at DESC
                                LIMIT %s
                                """,
                                (sid, lim),
                            )
                            rows = cur.fetchall()
                            if rows:
                                return [_row_to_checkpoint(r) for r in rows]
        except Exception as exc:
            logger.warning("session_checkpoint PG list fallback to local: %s", exc)

    if state_dir is not None:
        with _LOCAL_LOCK:
            items = _read_local_list(_local_path_for(state_dir, sid))
            if items:
                return [SessionCheckpoint.from_dict(d) for d in reversed(items[-lim:])]
    return []


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="v3core.session_checkpoint",
        description="Inspect Phase 3B session checkpoints.",
    )
    parser.add_argument("--session", required=True, help="Session ID to inspect.")
    parser.add_argument("--parent-session", default="", help="Optional parent session ID fallback.")
    parser.add_argument("--list", action="store_true", help="List recent checkpoints.")
    parser.add_argument("--limit", type=int, default=5, help="Max checkpoints to list.")
    parser.add_argument("--json", action="store_true", help="Output JSON.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    from .config import _resolve_data_dir, resolve_config
    from .pg_store import PgEmbedStore

    cfg = resolve_config()
    state_dir = _resolve_data_dir(cfg)
    pg = None
    try:
        if getattr(cfg, "pg", None) is not None or (isinstance(cfg, dict) and cfg.get("pg")):
            pg = PgEmbedStore(cfg)
    except Exception:
        pg = None

    if args.list:
        cps = list_checkpoints(args.session, pg=pg, state_dir=state_dir, limit=args.limit)
        payload: Any = [c.to_dict() for c in cps]
    else:
        cp = load_latest_checkpoint(
            args.session,
            pg=pg,
            state_dir=state_dir,
            parent_session_id=args.parent_session,
        )
        payload = cp.to_dict() if cp is not None else None

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        if payload is None or payload == []:
            print(f"No checkpoints found for session={args.session}")
        elif isinstance(payload, list):
            for item in payload:
                print(f"- {item['checkpoint_id']} [{item['trigger']}] {item['created_at']}: {item['goal'] or item['summary']}")
        else:
            print(SessionCheckpoint.from_dict(payload).format_context_block())
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "SessionCheckpoint",
    "extract_checkpoint_from_messages",
    "save_checkpoint",
    "load_latest_checkpoint",
    "list_checkpoints",
    "main",
]
