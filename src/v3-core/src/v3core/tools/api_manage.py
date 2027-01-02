"""v3_manage — 统一维护入口 (v3_extract / v3_import_seed / v3_import_full)"""
from __future__ import annotations
import inspect
import json
import logging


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

logger = logging.getLogger("v3core.tools.api_manage")

V3_MANAGE_SCHEMA = {
    "name": "v3_manage",
    # A0 explicit-memory opt-in contract: when action="extract",
    # this dispatches to v3_extract which is opt-in (default write=False).
    # extract(write=True) is a canonical explicit-memory write and follows
    # the v3_store / v3_add opt-in authorization rule.
    "description": (
        "[4-管理] 维护操作 — 对话提取/种子导入/全量导入. action='extract' "
        "delegates to v3_extract (default write=False, preview-only / "
        "non-durable). extract(write=True) is a canonical explicit-memory "
        "write into public.explicit_memories and follows the v3_store / "
        "v3_add opt-in contract — caller MUST have explicit authorization "
        "(user asks to remember / store / save / retain a specific durable "
        "item, or an explicitly authorized host workflow requests it). NOT "
        "authorization: dev experience, reviewer findings, debugging notes, "
        "task status / summary, implementation decisions, inferred "
        "preferences / facts, generic lessons, or 'summarize tonight'."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "extract", "import_seed", "import_full",
                    "checkpoint", "checkpoint_delete", "checkpoint_prune",
                    "crl_evaluate",
                ],
                "description": (
                    "维护动作: extract=从对话提取记忆 (默认 write=False, preview-only), "
                    "import_seed=导入记忆文件到印层, import_full=全量导入(碑层), "
                    "checkpoint=保存任务检查点, checkpoint_delete=按ID删除检查点, "
                    "checkpoint_prune=按保留条数/天数清理旧检查点(默认 dry_run=true), "
                    "crl_evaluate=评估一次 CRL 认知回忆事件"
                ),
            },
            "raw_text": {"type": "string", "description": "待提取的对话文本 (extract mode, 最少200字符)"},
            # A0: default=False, description flags it as
            # opt-in canonical write (same contract as v3_extract).
            "write": {
                "type": "boolean",
                "description": (
                    "extract: OPT-IN — true=commit extracted cards into "
                    "public.explicit_memories (durable canonical write; "
                    "follows v3_store opt-in contract), false=preview only "
                    "(default)."
                ),
                "default": False,
            },
            "experts": {
                "type": "array",
                "items": {"type": "string", "enum": ["decisions", "lessons", "projects", "system"]},
                "description": "extract: 多专家模式 — 同一段 raw_text 走多个专家 prompt 各产一张碑卡. 不传/空数组 = 通用模式.",
            },
            "memory_files": {"type": "array", "items": {"type": "string"}, "description": "要导入的文件绝对路径列表 (import_seed mode)"},
            "source": {"type": "string", "enum": ["honcho", "jsonl", "yjby", "md"], "description": "源类型 (import_full mode)"},
            "source_path": {"type": "string", "description": "源文件/目录绝对路径 (import_full mode)"},
            "category": {"type": "string", "description": "目标类别 (import_seed, 默认 memory)"},
            "tags": {"type": "array", "items": {"type": "string"}, "description": "附加标签 (import_seed)"},
            "dry_run": {"type": "boolean", "description": "import_full: true=预览 (默认 true)", "default": True},
            "max_cards": {"type": "integer", "description": "import_full: 最多处理卡数 (默认 100)"},
            "session_id": {"type": "string", "description": "checkpoint / crl_evaluate: 目标 session_id"},
            "parent_session_id": {"type": "string", "description": "checkpoint: 可选父会话 session_id"},
            "goal": {"type": "string", "description": "checkpoint: 当前任务目标"},
            "summary": {"type": "string", "description": "checkpoint: 当前进展摘要"},
            "decisions": {"type": "array", "items": {"type": "string"}, "description": "checkpoint: 已定决策列表"},
            "completed_steps": {"type": "array", "items": {"type": "string"}, "description": "checkpoint: 已完成步骤"},
            "open_questions": {"type": "array", "items": {"type": "string"}, "description": "checkpoint: 未决问题"},
            "next_steps": {"type": "array", "items": {"type": "string"}, "description": "checkpoint: 下一步计划"},
            "active_entities": {"type": "array", "items": {"type": "string"}, "description": "checkpoint: 活跃实体列表"},
            "evidence_refs": {"type": "array", "items": {"type": "string"}, "description": "checkpoint: 证据引用列表"},
            "trigger": {"type": "string", "description": "checkpoint: 触发来源 (manual/pre_compress/session_switch)"},
            "checkpoint_id": {"type": "string", "description": "checkpoint_delete: 要删除的 checkpoint_id"},
            "keep_last_n": {"type": "integer", "description": "checkpoint_prune: 每个 session 保留最新 N 条 (默认 5)"},
            "max_age_days": {"type": "integer", "description": "checkpoint_prune: 清理超过 N 天的旧检查点"},
            "event_type": {"type": "string", "description": "crl_evaluate: CRL 认知事件类型"},
            "query": {"type": "string", "description": "crl_evaluate: 触发回忆查询语句"},
            "turn_id": {"type": "string", "description": "crl_evaluate: 当前 turn_id"},
            "event_id": {"type": "string", "description": "crl_evaluate: 可选幂等事件 ID"},
            "budget_seconds": {
                "type": "number",
                "description": "crl_evaluate: 可选单次召回预算秒数（默认读 prefetch.crl_budget_seconds，缺省 8.0）",
            },
        },
        "required": ["action"],
    },
}

def _accepts_scope_kwargs(fn) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return "project_id" in params and "agent_id" in params


def _core_config(core, kw: dict):
    cfg = kw.get("effective_config")
    if cfg is not None:
        return cfg
    if core is None:
        return None
    cfg = getattr(core, "config", None)
    if cfg is not None:
        return cfg
    return getattr(core, "_config", None)


def handle_v3_manage(args: dict, **kw) -> str:
    """Unified management: delegate to v3_extract / v3_import_seed / v3_import_full"""
    action = args.get("action", "extract")
    try:
        if kw.get("runtime_context") and action in {"import_seed", "import_full"}:
            return json.dumps({
                "success": False,
                "error": "import actions are offline/migration-only and cannot run from a Runtime-backed provider",
            }, ensure_ascii=False)
        if action == "extract":
            raw_text = args.get("raw_text", "")
            if len(raw_text) < 200:
                return json.dumps({"success": False, "error": "raw_text needs at least 200 chars"}, ensure_ascii=False)
            from .extract_tool import handle_v3_extract
            return handle_v3_extract({
                "raw_text": raw_text,
                "write": args.get("write", False),
                "experts": args.get("experts"),
            }, **kw)
        elif action == "import_seed":
            memory_files = args.get("memory_files", [])
            if not memory_files:
                return json.dumps({"success": False, "error": "memory_files required for import_seed"}, ensure_ascii=False)
            from .import_ import handle_v3_import_seed
            return handle_v3_import_seed({
                "memory_files": memory_files,
                "category": args.get("category", "memory"),
                "tags": args.get("tags", ["seed", "import"]),
                "with_pg": True,
            }, **kw)
        elif action == "import_full":
            source = args.get("source", "")
            source_path = args.get("source_path", "")
            if not source or not source_path:
                return json.dumps({"success": False, "error": "source and source_path required for import_full"}, ensure_ascii=False)
            from .import_ import handle_v3_import_full
            return handle_v3_import_full({
                "source": source, "source_path": source_path,
                "target": "b",
                "write": not args.get("dry_run", True),
                "max_cards": args.get("max_cards", 100),
                "dry_run": args.get("dry_run", True),
            }, **kw)
        elif action == "checkpoint":
            from ..anti_echo import ERR_ECHO_RECAPTURE_REJECTED, sanitize_checkpoint_fields
            from ..memory_scope import ScopeEnforcementError, enforce_checkpoint_write_scope

            core = kw.get("core")
            sid = str(args.get("session_id") or (getattr(core, "_active_session_id", "") if core is not None else "") or "").strip()
            if not sid:
                return json.dumps({"success": False, "error": "session_id required for checkpoint"}, ensure_ascii=False)
            fields = {
                k: args[k]
                for k in ("goal", "summary", "decisions", "completed_steps",
                          "open_questions", "next_steps", "active_entities", "evidence_refs",
                          "agent_id", "project_id", "scope")
                if k in args and args[k] is not None
            }
            fields, had_echo, provided_count, remaining_nonempty = sanitize_checkpoint_fields(fields)
            if had_echo and provided_count > 0 and not remaining_nonempty:
                return json.dumps(
                    {
                        "success": False,
                        "error_code": ERR_ECHO_RECAPTURE_REJECTED,
                        "code": ERR_ECHO_RECAPTURE_REJECTED,
                        "error": "checkpoint save contained only recalled-memory anti-echo envelope or adapter banner text",
                    },
                    ensure_ascii=False,
                )
            if core is not None and callable(getattr(core, "save_session_checkpoint", None)):
                try:
                    fields = enforce_checkpoint_write_scope(
                        _core_config(core, kw),
                        fields,
                        session_id=sid,
                    )
                except ScopeEnforcementError as e:
                    return json.dumps(e.to_tool_payload(), ensure_ascii=False)
                res = core.save_session_checkpoint(
                    sid,
                    parent_session_id=str(args.get("parent_session_id") or ""),
                    trigger=str(args.get("trigger") or "manual"),
                    **fields,
                )
                if had_echo and isinstance(res, dict) and res.get("success", True):
                    warns = list(res.get("warnings") or [])
                    if "stripped_recalled_memory_envelope" not in warns:
                        warns.append("stripped_recalled_memory_envelope")
                    res = {**res, "warnings": warns}
                return json.dumps(res, ensure_ascii=False)
            from ..config import _resolve_data_dir
            from ..session_checkpoint import SessionCheckpoint, save_checkpoint
            from .memory_correction import resolve_scope

            pool, pg, cfg = resolve_scope(kw)
            try:
                fields = enforce_checkpoint_write_scope(cfg, fields, session_id=sid)
            except ScopeEnforcementError as e:
                return json.dumps(e.to_tool_payload(), ensure_ascii=False)
            pg_target = pool if pool is not None else pg
            state_dir = _resolve_data_dir(cfg) if cfg is not None else None
            cp_payload = {"session_id": sid, "parent_session_id": str(args.get("parent_session_id") or ""), "trigger": str(args.get("trigger") or "manual")}
            cp_payload.update(fields)
            res = save_checkpoint(SessionCheckpoint.from_dict(cp_payload), pg=pg_target, state_dir=state_dir)
            if had_echo and isinstance(res, dict) and res.get("success", True):
                warns = list(res.get("warnings") or [])
                if "stripped_recalled_memory_envelope" not in warns:
                    warns.append("stripped_recalled_memory_envelope")
                res = {**res, "warnings": warns}
            return json.dumps(res, ensure_ascii=False)
        elif action == "checkpoint_delete":
            from ..memory_scope import ScopeEnforcementError, enforce_read_scope

            core = kw.get("core")
            cid = str(args.get("checkpoint_id") or "").strip()
            sid = str(args.get("session_id") or "").strip()
            req_project = str(args.get("project_id") or "")
            req_agent = str(args.get("agent_id") or "")
            if core is not None and callable(getattr(core, "delete_session_checkpoint", None)):
                try:
                    resolved = enforce_read_scope(
                        _core_config(core, kw),
                        session_id=sid,
                        project_id=req_project,
                        agent_id=req_agent,
                    )
                except ScopeEnforcementError as e:
                    return json.dumps(e.to_tool_payload(), ensure_ascii=False)
                del_fn = core.delete_session_checkpoint
                if _accepts_scope_kwargs(del_fn):
                    res = del_fn(
                        cid,
                        session_id=sid,
                        project_id=resolved.project_id,
                        agent_id=resolved.agent_id,
                    )
                elif resolved.profile_scoped or resolved.caller_scoped:
                    return json.dumps(
                        {
                            "success": False,
                            "error_code": "SCOPE_UNAVAILABLE",
                            "error": "delete_session_checkpoint does not support scope parameters",
                        },
                        ensure_ascii=False,
                    )
                else:
                    res = del_fn(cid, session_id=sid)
                return json.dumps(res, ensure_ascii=False)
            from ..config import _resolve_data_dir
            from ..session_checkpoint import delete_checkpoint
            from .memory_correction import resolve_scope

            pool, pg, cfg = resolve_scope(kw)
            try:
                resolved = enforce_read_scope(
                    cfg,
                    session_id=sid,
                    project_id=req_project,
                    agent_id=req_agent,
                )
            except ScopeEnforcementError as e:
                return json.dumps(e.to_tool_payload(), ensure_ascii=False)
            pg_target = pool if pool is not None else pg
            state_dir = _resolve_data_dir(cfg) if cfg is not None else None
            res = delete_checkpoint(
                cid,
                session_id=sid,
                pg=pg_target,
                state_dir=state_dir,
                project_id=resolved.project_id,
                agent_id=resolved.agent_id,
            )
            return json.dumps(res, ensure_ascii=False)
        elif action == "checkpoint_prune":
            from ..memory_scope import ScopeEnforcementError, enforce_read_scope

            core = kw.get("core")
            sid = str(args.get("session_id") or "").strip()
            keep_n = args.get("keep_last_n", 5)
            max_days = args.get("max_age_days")
            dry_run = bool(args.get("dry_run", True))
            req_project = str(args.get("project_id") or "")
            req_agent = str(args.get("agent_id") or "")
            if core is not None and callable(getattr(core, "prune_session_checkpoints", None)):
                try:
                    resolved = enforce_read_scope(
                        _core_config(core, kw),
                        session_id=sid,
                        project_id=req_project,
                        agent_id=req_agent,
                    )
                except ScopeEnforcementError as e:
                    return json.dumps(e.to_tool_payload(), ensure_ascii=False)
                prune_fn = core.prune_session_checkpoints
                if _accepts_scope_kwargs(prune_fn):
                    res = prune_fn(
                        session_id=sid,
                        keep_last_n=keep_n,
                        max_age_days=max_days,
                        dry_run=dry_run,
                        project_id=resolved.project_id,
                        agent_id=resolved.agent_id,
                    )
                elif resolved.profile_scoped or resolved.caller_scoped:
                    return json.dumps(
                        {
                            "success": False,
                            "error_code": "SCOPE_UNAVAILABLE",
                            "error": "prune_session_checkpoints does not support scope parameters",
                        },
                        ensure_ascii=False,
                    )
                else:
                    res = prune_fn(
                        session_id=sid,
                        keep_last_n=keep_n,
                        max_age_days=max_days,
                        dry_run=dry_run,
                    )
                return json.dumps(res, ensure_ascii=False)
            from ..config import _resolve_data_dir
            from ..session_checkpoint import prune_checkpoints
            from .memory_correction import resolve_scope

            pool, pg, cfg = resolve_scope(kw)
            try:
                resolved = enforce_read_scope(
                    cfg,
                    session_id=sid,
                    project_id=req_project,
                    agent_id=req_agent,
                )
            except ScopeEnforcementError as e:
                return json.dumps(e.to_tool_payload(), ensure_ascii=False)
            pg_target = pool if pool is not None else pg
            state_dir = _resolve_data_dir(cfg) if cfg is not None else None
            res = prune_checkpoints(
                session_id=sid,
                keep_last_n=keep_n,
                max_age_days=max_days,
                dry_run=dry_run,
                pg=pg_target,
                state_dir=state_dir,
                project_id=resolved.project_id,
                agent_id=resolved.agent_id,
            )
            return json.dumps(res, ensure_ascii=False)
        elif action == "crl_evaluate":
            core = kw.get("core")
            if core is None or not callable(getattr(core, "evaluate_crl_event", None)):
                return json.dumps({"success": False, "error": "crl_evaluate requires an initialized V3Core"}, ensure_ascii=False)
            raw_budget = args.get("budget_seconds")
            if raw_budget is None:
                raw_budget = args.get("budget_s")
            budget_s = None
            if raw_budget is not None and not isinstance(raw_budget, bool):
                budget_s = float(raw_budget)
            res = core.evaluate_crl_event(
                {
                    "event_type": str(args.get("event_type") or ""),
                    "query": str(args.get("query") or ""),
                    "session_id": str(args.get("session_id") or ""),
                    "turn_id": str(args.get("turn_id") or ""),
                    "event_id": str(args.get("event_id") or ""),
                },
                session_id=str(args.get("session_id") or ""),
                turn_id=args.get("turn_id"),
                budget_s=budget_s,
            )
            return json.dumps({"success": True, "decision": res}, ensure_ascii=False)
        else:
            return json.dumps({"success": False, "error": f"unknown action: {action}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"success": False, "error": _safe_err(e)}, ensure_ascii=False)

