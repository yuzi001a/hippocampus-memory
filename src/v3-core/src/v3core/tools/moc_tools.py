"""MOC 3 tools (note/entry removed: use v3_store category='shou_zhang')"""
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

logger = logging.getLogger("v3core.tools.moc")

V3_MOC_OVERVIEW_SCHEMA = {
    "name": "v3_moc_overview",
    "description": "[3-读取] 手帐总览 — 列表含标题/类别/日期/->卡片指针",
    "parameters": {"type": "object", "properties": {}},
}
V3_MOC_GET_SCHEMA = {
    "name": "v3_moc_get",
    "description": "[3-读取] 获取手帐条目（标题 + 摘要 + ->卡片指针）",
    "parameters": {
        "type": "object",
        "properties": {"key": {"type": "string", "description": "手帐键名（来自总览列表的条目名称）"}},
        "required": ["key"],
    },
}
V3_MOC_SYNC_SCHEMA = {
    "name": "v3_moc_sync",
    "description": "[4-管理] 同步手帐 — 扫描 cards/shou_zhang/, 补全未注册的条目到 MOC",
    "parameters": {"type": "object", "properties": {}},
}


def _get_cards_root(core=None):
    from pathlib import Path
    if core is None:
        from .. import V3Core
        core = V3Core()
    return Path(core._get_base_path()) / "cards"


def _check_moc_scope(args: dict, kw: dict, *, core_override=None) -> str | None:
    """Fail-closed scope guard for shared MOC tools."""
    from ..memory_scope import (
        ERR_SCOPE_OWNERSHIP_CONFLICT,
        ScopeEnforcementError,
        enforce_read_scope,
        limits_recall,
    )
    from ._scope import current_scope

    core = core_override if core_override is not None else kw.get("core")
    eff_cfg = kw.get("effective_config")
    if eff_cfg is None and core is not None:
        eff_cfg = getattr(core, "config", None) or getattr(core, "_config", None)
    if eff_cfg is None:
        eff_cfg = current_scope()
    active_sid = str(
        (getattr(core, "_active_session_id", "") if core is not None else "") or ""
    ).strip()
    try:
        resolved = enforce_read_scope(
            eff_cfg,
            session_id=str((args or {}).get("session_id") or "").strip(),
            active_session_id=active_sid,
            project_id=str((args or {}).get("project_id") or ""),
            agent_id=str((args or {}).get("agent_id") or ""),
            include_scopes=(args or {}).get("include_scopes"),
        )
    except ScopeEnforcementError as exc:
        return json.dumps(
            {
                "success": False,
                "error_code": exc.error_code,
                "code": exc.error_code,
                "error": exc.message,
            },
            ensure_ascii=False,
        )
    if limits_recall(resolved.read_context):
        return json.dumps(
            {
                "success": False,
                "error_code": ERR_SCOPE_OWNERSHIP_CONFLICT,
                "code": ERR_SCOPE_OWNERSHIP_CONFLICT,
                "error": "moc entry is outside caller scope",
            },
            ensure_ascii=False,
        )
    return None


def handle_v3_moc_overview(args: dict, **kw) -> str:
    try:
        denied = _check_moc_scope(args, kw)
        if denied is not None:
            return denied
        from .. import V3Core
        core = kw.get("core") or V3Core(
            effective_config=kw.get("effective_config"),
            pg_pool=kw.get("pool") if kw.get("pool") is not None else kw.get("pg_pool"),
        )
        if kw.get("core") is None and kw.get("effective_config") is None:
            denied = _check_moc_scope(args, kw, core_override=core)
            if denied is not None:
                return denied
        return json.dumps({"success": True, "overview": core.moc.overview()}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"success": False, "error": _safe_err(e)}, ensure_ascii=False)


def handle_v3_moc_get(args: dict, **kw) -> str:
    try:
        denied = _check_moc_scope(args, kw)
        if denied is not None:
            return denied
        from .. import V3Core
        core = kw.get("core") or V3Core(
            effective_config=kw.get("effective_config"),
            pg_pool=kw.get("pool") if kw.get("pool") is not None else kw.get("pg_pool"),
        )
        if kw.get("core") is None and kw.get("effective_config") is None:
            denied = _check_moc_scope(args, kw, core_override=core)
            if denied is not None:
                return denied
        return json.dumps({"success": True, "entry": core.moc.get(args.get("key", ""))}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"success": False, "error": _safe_err(e)}, ensure_ascii=False)


def handle_v3_moc_sync(args: dict, **kw) -> str:
    try:
        denied = _check_moc_scope(args, kw)
        if denied is not None:
            return denied
        from .. import V3Core
        core = kw.get("core") or V3Core(
            effective_config=kw.get("effective_config"),
            pg_pool=kw.get("pool") if kw.get("pool") is not None else kw.get("pg_pool"),
        )
        if kw.get("core") is None and kw.get("effective_config") is None:
            denied = _check_moc_scope(args, kw, core_override=core)
            if denied is not None:
                return denied
        cards_root = _get_cards_root(core)
        return core.moc.sync(cards_root=cards_root)
    except Exception as e:
        return json.dumps({"success": False, "error": _safe_err(e)}, ensure_ascii=False)
