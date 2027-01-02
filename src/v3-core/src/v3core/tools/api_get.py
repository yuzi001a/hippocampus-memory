"""v3_get — 统一查入口 (v3_status / v3_search / v3_moc_overview / v3_moc_get / v3_prefetch / v3_get_message_context / hm_handbook_get / hm_get / memory)"""
from __future__ import annotations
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

logger = logging.getLogger("v3core.tools.api_get")

V3_GET_SCHEMA = {
    "name": "v3_get",
    "description": (
        "状态/搜索/手帐总览/手帐条目/prefetch/消息原文/handbook条目/hm统一读/"
        "memory按ID读当前版本或完整版本历史"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "enum": [
                    "status", "search", "overview", "hand帐", "prefetch",
                    "message", "handbook", "hm", "memory", "topic_timeline",
                    "checkpoint", "checkpoints", "crl_status", "handoff", "delivery_baseline",
                ],
                "description": (
                    "查询目标: status=系统状态, search=搜索卡库, overview=手帐总览, "
                    "hand帐=手帐条目, prefetch=召回, message=消息原文, "
                    "handbook=handbook单条(key必填), hm=hm统一读(source_id必填), "
                    "memory=按 memory_id 读显式记忆 (mode=current 默认跟随更正到当前版本; "
                    "mode=history 返回原始版本+完整版本/关系历史), "
                    "topic_timeline=按 topic_id 查询 Topic V2 claim 时序轨迹 (支持 as_of/from_ts/to_ts/basis), "
                    "checkpoint=查询会话任务检查点, checkpoints=列出跨会话检查点, "
                    "crl_status=查询当前 CRL 主动回忆状态与统计, "
                    "handoff=组装跨会话/跨宿主任务接手包 (支持 task_id/session_id/parent_session_id), "
                    "delivery_baseline=查询脱敏记忆投递基线回执与聚合统计 (零 PII)"
                ),
            },
            "query": {"type": "string", "description": "搜索关键词 (search/prefetch mode)"},
            "key": {"type": "string", "description": "手帐键名 (hand帐/handbook mode)"},
            "source_id": {"type": "string", "description": "消息ID (message mode) 或 hm 统一 source_id (hm mode)"},
            "category": {"type": "string", "description": "类别筛选 (search mode)"},
            "limit": {"type": "integer", "description": "返回条数, 默认 10"},
            "format": {
                "type": "string",
                "enum": ["json", "context", "ids"],
                "description": "prefetch 输出格式 (prefetch mode)",
            },
            "memory_id": {
                "type": "string",
                "description": "memory mode 必填: 要读取的显式记忆 memory_id",
            },
            "mode": {
                "type": "string",
                "enum": ["current", "history"],
                "description": (
                    "memory mode 读法: current=跟随更正关系解析到当前有效版本 (默认); "
                    "history=返回请求的原始版本 + 完整版本/关系历史 (archived/current/"
                    "superseded 逐条标注)。没有 latest-text-wins 读法"
                ),
            },
            "include_history": {
                "type": "boolean",
                "description": "memory mode: 是否附带完整版本历史 (默认 False)",
            },
            "as_of": {
                "type": "string",
                "description": (
                    "memory mode 限定: 按某个历史时间点读取——返回该时刻的当前版本。"
                    "必须是带时区的 ISO-8601 时间戳 (如 2026-03-16T00:00:00+08:00)；"
                    "无时区或非法值会被拒绝 (不猜时区)。只与 mode='current' 组合，"
                    "与 mode='history' / include_history=True 同时使用会被拒绝。"
                    "结果依据版本关系的历史重建，不读今天的 archived/active 状态。"
                ),
            },
            "basis": {
                "type": "string",
                "enum": ["recorded", "effective"],
                "description": (
                    "配合 as_of / from_ts+to_ts 使用的时间依据 (默认 recorded): recorded=按记录时间 "
                    "(何时写进库)；effective=按用户声明的生效时间。effective 缺该次判定"
                    "必需的 effective_at 时返回 EFFECTIVE_TIME_INDETERMINATE，"
                    "不回落 recorded。不给时间参数却给 basis 会被拒绝。"
                ),
            },
            "known_at": {
                "type": "string",
                "description": "topic_timeline: with as_of + basis=effective, use only the facts known at this timezone-aware ISO-8601 cutoff.",
            },
            "from_ts": {
                "type": "string",
                "description": (
                    "memory / topic_timeline mode 限定: 时间区间起点（与 to_ts 成对提供），"
                    "必须是带时区的 ISO-8601 时间戳；返回区间内版本轨迹 segments 与 transitions。"
                ),
            },
            "to_ts": {
                "type": "string",
                "description": (
                    "memory / topic_timeline mode 限定: 时间区间终点（与 from_ts 成对提供），"
                    "必须是带时区的 ISO-8601 时间戳，且不得早于 from_ts。"
                ),
            },
            "topic_id": {
                "type": "string",
                "description": "topic_timeline mode 必填: 要查询时序轨迹的 Topic V2 topic_id",
            },
            "session_id": {
                "type": "string",
                "description": "checkpoint / crl_status / handoff mode 可选: 目标会话 session_id（省略时使用当前活跃会话；crl_status 传 '*' 返回进程级汇总）",
            },
            "task_id": {
                "type": "string",
                "description": "handoff mode 可选: 目标任务 task_id",
            },
            "parent_session_id": {
                "type": "string",
                "description": "handoff mode 可选: 父会话 session_id",
            },
        },
        "required": ["target"],
    },
}


def handle_v3_get(args: dict, **kw) -> str:
    """Unified read: delegate to various tools based on target"""
    target = args.get("target", "status")
    if "known_at" in args and (target != "topic_timeline" or args["known_at"] is None):
        return json.dumps({"success": False, "error_code": "INVALID_REQUEST",
                           "error": "known_at requires a non-null topic_timeline cutoff"})
    try:
        if target == "status":
            from .status import handle_v3_status
            return handle_v3_status({}, **kw)
        elif target == "search":
            from .search import handle_v3_search
            search_args = {
                "query": args.get("query", ""),
                "category": args.get("category"),
                "limit": args.get("limit", 10),
            }
            for key in ("project_id", "agent_id", "session_id", "include_scopes"):
                if key in args:
                    search_args[key] = args[key]
            return handle_v3_search(search_args, **kw)
        elif target == "overview":
            from .moc_tools import handle_v3_moc_overview
            moc_args = {}
            for k in ("project_id", "agent_id", "session_id", "include_scopes"):
                if k in args:
                    moc_args[k] = args[k]
            return handle_v3_moc_overview(moc_args, **kw)
        elif target == "hand帐":
            key = args.get("key", "")
            if not key:
                return json.dumps({"success": False, "error": "key required for hand帐 mode"}, ensure_ascii=False)
            from .moc_tools import handle_v3_moc_get
            moc_args = {"key": key}
            for k in ("project_id", "agent_id", "session_id", "include_scopes"):
                if k in args:
                    moc_args[k] = args[k]
            return handle_v3_moc_get(moc_args, **kw)
        elif target == "prefetch":
            from . import handle_v3_prefetch
            return handle_v3_prefetch({
                "query": args.get("query", ""),
                "limit": args.get("limit", 5),
                "format": args.get("format", "json"),
                "session_id": args.get("session_id", ""),
            }, **kw)
        elif target == "message":
            from . import handle_v3_get_message_context
            msg_args = {"source_id": args.get("source_id", "")}
            for key in ("project_id", "agent_id", "session_id", "include_scopes"):
                if key in args:
                    msg_args[key] = args[key]
            return handle_v3_get_message_context(msg_args, **kw)
        elif target == "handbook":
            key = args.get("key", "")
            if not key:
                return json.dumps({"success": False, "error": "key required for handbook mode"}, ensure_ascii=False)
            from .handbook_tools import handle_hm_handbook_get
            hb_args = {"key": key}
            for k in ("project_id", "agent_id", "session_id", "include_scopes"):
                if k in args:
                    hb_args[k] = args[k]
            return handle_hm_handbook_get(hb_args, **kw)
        elif target == "hm":
            source_id = args.get("source_id", "")
            if not source_id:
                return json.dumps({"success": False, "error": "source_id required for hm mode"}, ensure_ascii=False)
            from .get_tool import handle_hm_get
            return handle_hm_get(_hm_forward(args, source_id), **kw)
        elif target == "memory":
            from .memory_correction import handle_memory_target
            return handle_memory_target(args, **kw)
        elif target == "topic_timeline":
            return _handle_topic_timeline(args, **kw)
        elif target == "checkpoint":
            return _handle_checkpoint(args, **kw)
        elif target == "checkpoints":
            return _handle_checkpoints(args, **kw)
        elif target == "crl_status":
            return _handle_crl_status(args, **kw)
        elif target == "handoff":
            return _handle_handoff(args, **kw)
        elif target == "delivery_baseline":
            return _handle_delivery_baseline(args, **kw)
        else:
            return json.dumps({"success": False, "error": f"unknown target: {target}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"success": False, "error": _safe_err(e)}, ensure_ascii=False)


def _handle_topic_timeline(args: dict, **kw) -> str:
    """Handle ``v3_get(target='topic_timeline')`` via ``topic_v2.query_topic_claims_timeline``."""
    from ..config import _resolve_data_dir
    from ..topic_v2 import query_topic_claims_timeline
    from ..memory_scope import (
        ERR_SCOPE_UNAUTHORIZED,
        ScopeEnforcementError,
        enforce_read_scope,
        limits_recall,
        recall_read_context,
    )
    from ._scope import current_scope
    from .memory_correction import resolve_scope

    core = kw.get("core")
    init_cfg = kw.get("effective_config")
    if init_cfg is None and core is not None:
        init_cfg = getattr(core, "config", None) or getattr(core, "_config", None)
    if init_cfg is None:
        init_cfg = current_scope()
    active_sid = str(
        (getattr(core, "_active_session_id", "") if core is not None else "") or ""
    ).strip()

    def _resolve_timeline_scope(target_cfg):
        return enforce_read_scope(
            target_cfg,
            session_id=str((args or {}).get("session_id") or "").strip(),
            active_session_id=active_sid,
            project_id=str((args or {}).get("project_id") or ""),
            agent_id=str((args or {}).get("agent_id") or ""),
            include_scopes=(args or {}).get("include_scopes"),
        )

    try:
        resolved = _resolve_timeline_scope(init_cfg)
    except ScopeEnforcementError as exc:
        return json.dumps(
            {
                "success": False,
                "error_code": exc.error_code,
                "error": exc.message,
                "claims": [],
            },
            ensure_ascii=False,
        )
    if limits_recall(resolved.read_context):
        return json.dumps(
            {
                "success": False,
                "error_code": ERR_SCOPE_UNAUTHORIZED,
                "error": "unauthorized historical topic read",
                "claims": [],
            },
            ensure_ascii=False,
        )

    topic_id = str(args.get("topic_id") or "").strip()
    if not topic_id:
        return json.dumps(
            {"success": False, "error_code": "INVALID_REQUEST", "error": "topic_id is required for topic_timeline"},
            ensure_ascii=False,
        )
    try:
        pool, pg, cfg = resolve_scope(kw)
    except Exception as exc:
        return json.dumps(
            {"success": False, "error_code": "SCOPE_UNAVAILABLE", "error": _safe_err(exc)},
            ensure_ascii=False,
        )
    if init_cfg is None and cfg is not None:
        try:
            resolved = _resolve_timeline_scope(cfg)
        except ScopeEnforcementError as exc:
            return json.dumps(
                {
                    "success": False,
                    "error_code": exc.error_code,
                    "error": exc.message,
                    "claims": [],
                },
                ensure_ascii=False,
            )
        if limits_recall(resolved.read_context):
            return json.dumps(
                {
                    "success": False,
                    "error_code": ERR_SCOPE_UNAUTHORIZED,
                    "error": "unauthorized historical topic read",
                    "claims": [],
                },
                ensure_ascii=False,
            )
    pg_target = pool if pool is not None else pg
    if pg_target is None and cfg is not None:
        has_pg = bool(
            (isinstance(cfg, dict) and (cfg.get("pg") or (cfg.get("storage") or {}).get("pg")))
            or getattr(cfg, "pg", None) is not None
        )
        if has_pg:
            from ..pg_store import PgEmbedStore

            pg_target = PgEmbedStore(cfg)
    state_dir = _resolve_data_dir(cfg) if cfg is not None else None
    res = query_topic_claims_timeline(
        pg_target,
        topic_id,
        include_user_quotes=(
            cfg is not None
            and not limits_recall(resolved.read_context)
            and recall_read_context(cfg) is None
        ),
        as_of=args.get("as_of"),
        known_at=args.get("known_at"),
        from_ts=args.get("from_ts"),
        to_ts=args.get("to_ts"),
        basis=str(args.get("basis") or "recorded"),
        state_dir=state_dir,
        read_context=resolved.read_context,
    )
    return json.dumps(res, ensure_ascii=False)


def _handle_checkpoint(args: dict, **kw) -> str:
    """Handle ``v3_get(target='checkpoint')``."""
    from ..config import _resolve_data_dir
    from ..memory_scope import ScopeEnforcementError, enforce_read_scope
    from ..session_checkpoint import list_checkpoints, load_latest_checkpoint
    from .memory_correction import resolve_scope

    core = kw.get("core")
    raw_sid = str(args.get("session_id") or "").strip()
    if raw_sid == "*":
        return _handle_checkpoints(args, **kw)
    sid = str(raw_sid or (getattr(core, "_active_session_id", "") if core is not None else "") or "").strip()
    if not sid:
        return json.dumps({"success": False, "error": "session_id is required when no active session"}, ensure_ascii=False)

    cfg = kw.get("effective_config") or (getattr(core, "config", None) if core is not None else None)
    try:
        resolved = enforce_read_scope(
            cfg,
            session_id=sid,
            project_id=str(args.get("project_id") or ""),
            agent_id=str(args.get("agent_id") or ""),
        )
    except ScopeEnforcementError as e:
        return json.dumps({"success": False, "error_code": e.error_code, "error": e.message}, ensure_ascii=False)

    if core is not None and callable(getattr(core, "list_session_checkpoints", None)) and args.get("limit"):
        items = core.list_session_checkpoints(
            sid,
            limit=int(args.get("limit", 5)),
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
        )
        return json.dumps({"success": True, "session_id": sid, "checkpoints": items, "count": len(items)}, ensure_ascii=False)
    if core is not None and callable(getattr(core, "get_latest_session_checkpoint", None)):
        cp = core.get_latest_session_checkpoint(
            sid,
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
        )
        return json.dumps({"success": True, "session_id": sid, "checkpoint": cp}, ensure_ascii=False)

    pool, pg, cfg = resolve_scope(kw)
    try:
        resolved = enforce_read_scope(
            cfg,
            session_id=sid,
            project_id=str(args.get("project_id") or ""),
            agent_id=str(args.get("agent_id") or ""),
        )
    except ScopeEnforcementError as e:
        return json.dumps({"success": False, "error_code": e.error_code, "error": e.message}, ensure_ascii=False)
    pg_target = pool if pool is not None else pg
    state_dir = _resolve_data_dir(cfg) if cfg is not None else None
    if args.get("limit"):
        items = [
            c.to_dict()
            for c in list_checkpoints(
                sid,
                pg=pg_target,
                state_dir=state_dir,
                limit=int(args.get("limit", 5)),
                project_id=resolved.project_id,
                agent_id=resolved.agent_id,
            )
        ]
        return json.dumps({"success": True, "session_id": sid, "checkpoints": items, "count": len(items)}, ensure_ascii=False)
    cp_obj = load_latest_checkpoint(
        sid,
        pg=pg_target,
        state_dir=state_dir,
        project_id=resolved.project_id,
        agent_id=resolved.agent_id,
    )
    return json.dumps({"success": True, "session_id": sid, "checkpoint": cp_obj.to_dict() if cp_obj else None}, ensure_ascii=False)


def _handle_checkpoints(args: dict, **kw) -> str:
    """Handle ``v3_get(target='checkpoints')`` across all or filtered sessions."""
    from ..config import _resolve_data_dir
    from ..memory_scope import ScopeEnforcementError, enforce_read_scope
    from ..session_checkpoint import list_checkpoints
    from .memory_correction import resolve_scope

    core = kw.get("core")
    sid = str(args.get("session_id") or "*").strip() or "*"
    lim = int(args.get("limit") or 20)
    cfg = kw.get("effective_config") or (getattr(core, "config", None) if core is not None else None)
    try:
        resolved = enforce_read_scope(
            cfg,
            session_id=sid,
            project_id=str(args.get("project_id") or ""),
            agent_id=str(args.get("agent_id") or ""),
        )
    except ScopeEnforcementError as e:
        return json.dumps({"success": False, "error_code": e.error_code, "error": e.message}, ensure_ascii=False)

    if core is not None and callable(getattr(core, "list_session_checkpoints", None)):
        items = core.list_session_checkpoints(
            sid,
            limit=lim,
            all_sessions=(sid == "*"),
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
        )
        return json.dumps({"success": True, "session_id": sid, "checkpoints": items, "count": len(items)}, ensure_ascii=False)

    pool, pg, cfg = resolve_scope(kw)
    try:
        resolved = enforce_read_scope(
            cfg,
            session_id=sid,
            project_id=str(args.get("project_id") or ""),
            agent_id=str(args.get("agent_id") or ""),
        )
    except ScopeEnforcementError as e:
        return json.dumps({"success": False, "error_code": e.error_code, "error": e.message}, ensure_ascii=False)
    pg_target = pool if pool is not None else pg
    state_dir = _resolve_data_dir(cfg) if cfg is not None else None
    items = [
        c.to_dict()
        for c in list_checkpoints(
            sid,
            pg=pg_target,
            state_dir=state_dir,
            limit=lim,
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
        )
    ]
    return json.dumps({"success": True, "session_id": sid, "checkpoints": items, "count": len(items)}, ensure_ascii=False)


def _handle_crl_status(args: dict, **kw) -> str:
    """Handle ``v3_get(target='crl_status')``."""
    from ..crl import get_crl_telemetry, new_crl_state, policy_from_config

    core = kw.get("core")
    raw_sid = str(args.get("session_id") or "").strip()
    cfg = kw.get("effective_config") or (getattr(core, "config", None) if core is not None else None)
    pol = policy_from_config(cfg)
    if raw_sid == "*":
        return json.dumps(
            {
                "success": True,
                "session_id": "*",
                **get_crl_telemetry().snapshot(policy=pol),
            },
            ensure_ascii=False,
        )
    sid = str(raw_sid or (getattr(core, "_active_session_id", "") if core is not None else "") or "").strip()
    if core is not None and callable(getattr(core, "get_crl_status", None)):
        return json.dumps(core.get_crl_status(session_id=sid), ensure_ascii=False)

    st = new_crl_state()
    return json.dumps(
        {
            "success": True,
            "session_id": sid,
            "enabled": pol.enabled,
            "mode": pol.mode,
            "shadow_only": pol.shadow_only,
            "max_auto_recalls_per_turn": pol.max_auto_recalls_per_turn,
            "cooldown_seconds": pol.cooldown_seconds,
            "budget_seconds": pol.budget_seconds,
            "fast_lane": pol.fast_lane,
            "turn_id": st["turn_id"],
            "auto_recalls_in_turn": st["auto_recalls_in_turn"],
            "seen_event_count": 0,
            "injected_fingerprint_count": 0,
            "shadow_event_count": 0,
            "stats": st["stats"],
        },
        ensure_ascii=False,
    )


def _handle_handoff(args: dict, **kw) -> str:
    """Handle ``v3_get(target='handoff')`` via ``V3Core.get_task_handoff`` or store fallback."""
    from ..config import _resolve_data_dir
    from ..memory_scope import ERR_SCOPE_OWNERSHIP_CONFLICT, ReadContext
    from ..task_handoff import build_task_handoff_from_store
    from .memory_correction import resolve_scope

    core = kw.get("core")
    cfg = kw.get("effective_config") or (getattr(core, "config", None) if core is not None else None)
    sid = str(args.get("session_id") or (getattr(core, "_active_session_id", "") if core is not None else "") or "").strip()
    configured = ReadContext.from_config(cfg, session_id=sid)
    req_proj = str(args.get("project_id") or "").strip()
    req_agent = str(args.get("agent_id") or "").strip()
    if (req_proj and req_proj != configured.project_id) or (
        req_agent and req_agent != configured.agent_id
    ):
        return json.dumps(
            {
                "success": False,
                "error_code": ERR_SCOPE_OWNERSHIP_CONFLICT,
                "error": "scope conflicts with the active profile",
            },
            ensure_ascii=False,
        )

    eff_reader = ReadContext(
        agent_id=configured.agent_id,
        project_id=configured.project_id,
        session_id=sid,
        host=configured.host,
    )
    task_id = str(args.get("task_id") or "").strip()
    parent_sid = str(args.get("parent_session_id") or "").strip()
    if core is not None and callable(getattr(core, "get_task_handoff", None)):
        try:
            res = core.get_task_handoff(
                task_id=task_id,
                session_id=sid,
                parent_session_id=parent_sid,
                read_context=eff_reader,
            )
        except TypeError:
            return json.dumps(
                {
                    "success": False,
                    "error_code": "SCOPE_UNAVAILABLE",
                    "error": "get_task_handoff must accept read_context for scoped handoff",
                },
                ensure_ascii=False,
            )
        return json.dumps(res, ensure_ascii=False)

    pool, pg, resolved_cfg = resolve_scope(kw)
    if cfg is None and resolved_cfg is not None:
        configured = ReadContext.from_config(resolved_cfg, session_id=sid)
        if (req_proj and req_proj != configured.project_id) or (
            req_agent and req_agent != configured.agent_id
        ):
            return json.dumps(
                {
                    "success": False,
                    "error_code": ERR_SCOPE_OWNERSHIP_CONFLICT,
                    "error": "scope conflicts with the active profile",
                },
                ensure_ascii=False,
            )
        eff_reader = ReadContext(
            agent_id=configured.agent_id,
            project_id=configured.project_id,
            session_id=sid,
            host=configured.host,
        )
    pg_target = pool if pool is not None else pg
    state_dir = _resolve_data_dir(resolved_cfg) if resolved_cfg is not None else None
    packet = build_task_handoff_from_store(
        pg_target,
        task_id=task_id,
        session_id=sid,
        parent_session_id=parent_sid,
        read_context=eff_reader,
        state_dir=state_dir,
    )
    return json.dumps(
        {
            "success": True,
            "handoff": packet.to_dict(),
            "block": packet.format_handoff_block(),
        },
        ensure_ascii=False,
    )


def _handle_delivery_baseline(args: dict, **kw) -> str:
    """Handle ``v3_get(target='delivery_baseline')`` without PII or DB writes."""
    from ..delivery_baseline import get_delivery_baseline_tracker

    core = kw.get("core")
    sid = str(args.get("session_id") or "*").strip() or "*"
    try:
        limit = max(1, min(50, int(args.get("limit", 10) or 10)))
    except Exception:
        limit = 10
    if core is not None and callable(getattr(core, "get_delivery_baseline", None)):
        return json.dumps(core.get_delivery_baseline(session_id=sid, limit=limit), ensure_ascii=False)
    tracker = get_delivery_baseline_tracker()
    return json.dumps(
        {
            "success": True,
            "session_id": sid,
            "summary": tracker.summary(session_id=sid, window=50),
            "recent": tracker.recent(session_id=sid, limit=limit),
        },
        ensure_ascii=False,
    )


def _hm_forward(args: dict, source_id: str) -> dict:
    """Build the hm forward payload.

    History parameters are forwarded only when the caller actually
    supplied them — a legacy plain ``hm`` read keeps its exact existing
    behaviour instead of silently switching to the canonical reader.
    """
    out: dict = {"source_id": source_id}
    for key in (
        "mode", "include_history", "as_of", "basis", "from_ts", "to_ts",
        "project_id", "agent_id", "session_id", "include_scopes",
    ):
        if key in args:
            out[key] = args[key]
    return out
