"""v3_update — 统一整理入口 (v3_organize_memory / v3_dedup_daily / v3_moc_sync / v3_delete / v3_topic_maintain / v3_affinity / correct)"""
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

logger = logging.getLogger("v3core.tools.api_update")

V3_UPDATE_SCHEMA = {
    "name": "v3_update",
    "description": (
        "整理记忆 — organize组织MEMORY/USER/SOUL、dedup去重、sync同步手帐、"
        "delete按source_id归档/删除卡、topic_maintain主题维护、affinity共鸣度、"
        "correct显式纠正一条已存在的记忆 "
        "(explicit correction of one existing memory; the old version is kept "
        "and the new content becomes current. Only an explicit user correction "
        "or an equivalently authorized operator request is allowed — a model "
        "inference, or a merely newer statement, is NOT authorization)"
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "organize", "dedup", "sync", "delete", "topic_maintain",
                    "affinity", "correct", "propagate", "rebuild",
                ],
                "description": (
                    "整理动作: organize=读写MEMORY/USER/SOUL, dedup=去重, "
                    "sync=同步手帐, delete=按source_id删除/归档, "
                    "topic_maintain=主题维护, affinity=共鸣度, "
                    "correct=用显式更正内容替换一条已有记忆(新版本+归档旧版+关系边), "
                    "propagate=按 correction_id 重跑派生层失效传播(幂等; "
                    "修正提交后传播失败/需重放时使用), "
                    "rebuild=按 correction_id/invalidation_id 局部重建失效的 topic "
                    "(产出新件 T2 + 回写 replacement_derived_id; 仅 topic 支持, "
                    "observer_note/yin_paragraph 如实返回 REBUILD_NOT_SUPPORTED; "
                    "provider 不可用时如实 pending 且绝不编造内容)"
                ),
            },
            "organize_action": {
                "type": "string",
                "enum": ["preview", "apply"],
                "default": "preview",
                "description": "organize 的子动作 (仅 organize action 有效)",
            },
            "memory_md": {"type": "string", "description": "新 MEMORY.md 内容 (organize/apply only)"},
            "user_md": {"type": "string", "description": "新 USER.md 内容 (organize/apply only)"},
            "soul_md": {"type": "string", "description": "新 SOUL.md 内容 (organize/apply optional)"},
            "shou_zhang_append": {"type": "string", "description": "追加手帐内容 (organize/apply optional)"},
            "source_id": {"type": "string", "description": "要删除/归档的卡 source_id (delete action 必填)"},
            "yes": {
                "type": "boolean",
                "description": "delete action 确认删除开关 (必须为 true 才执行删除，默认 False)",
                "default": False,
            },
            "dry_run": {"type": "boolean", "description": "topic_maintain 预览开关 (默认 True)", "default": True},
            "mode": {
                "type": "string",
                "enum": ["replace", "withdraw"],
                "description": (
                    "correct only: 纠正模式。replace=用新内容替换一条已有记忆(默认, "
                    "省略即 replace); withdraw=撤回该记忆, 不创建任何替代版本, "
                    "且必须完全不传 replacement_content/title/tags "
                    "(即使传空串也会被拒绝)。撤回写 withdraws 关系边, replace 写 "
                    "supersedes 关系边"
                ),
            },
            "memory_id": {
                "type": "string",
                "description": (
                    "correct only: the existing explicit memory_id to correct "
                    "(must already exist and must be named by the user; no fuzzy "
                    "or inferred target selection — a lookup failure is reported "
                    "truthfully and NEVER creates a new standalone memory instead). "
                    "Model inference is not authorization. / "
                    "要被纠正的既有显式记忆 memory_id (必须已存在, 必须由用户明确指出; "
                    "不接受模糊/推断定位, 找不到就如实失败, "
                    "绝不新建一条独立记忆代替; 模型推断不是授权)"
                ),
            },
            "replacement_content": {
                "type": "string",
                "required_for": "mode=replace",
                "description": (
                    "correct only, required when mode=replace: 更正后的新内容 (必填非空)。"
                    "旧内容不会被原地改写 — 它会保留为历史版本, 新内容成为当前有效版本。"
                    "mode=withdraw 时必须完全不传本字段 (传空串也会被拒绝)"
                ),
            },
            "replacement_title": {
                "type": "string",
                "description": "correct only: 新版本标题 (可选, 省略则继承旧标题; 显式传空串会被拒绝)",
            },
            "replacement_tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "correct only: 新版本标签 (可选, 省略则继承旧标签; 必须是字符串数组)",
            },
            "correction_reason": {
                "type": "string",
                "description": "correct only: 更正原因 (可选, 作为关系边上的审计说明)",
            },
            "correction_source_id": {
                "type": "string",
                "description": (
                    "correct only: 真实来源消息的 conversation_stream.id (可选)。"
                    "必须是真实存在且 role=user 的消息; 不传则记 explicit_tool_request, "
                    "禁止编造 host/event/QA 引用"
                ),
            },
            "source_conversation_stream_id": {
                "type": "string",
                "description": (
                    "correct only: 替代版本的来源会话消息 conversation_stream.id (可选)。"
                    "必须是真实存在且 role=user 的消息; 解析不到 / 多解 / 与 "
                    "source_qa_id 不一致 → 按冻结错误码拒绝写入, 绝不降级成'无来源'"
                ),
            },
            "source_qa_id": {
                "type": "string",
                "description": (
                    "correct only: 替代版本的来源 qa_pairs.id (可选)。"
                    "必须是真实存在的行; 两个来源键解析出的规范身份必须一致, "
                    "否则拒绝写入 (SOURCE_IDENTITY_CONFLICT)"
                ),
            },
            "effective_at": {
                "type": "string",
                "description": (
                    "correct only: 声明的生效时刻, 带时区的 ISO-8601 (可选)。"
                    "仅作审计 valid-from 记录 — 不会预约未来激活, 也不做 as-of 时间推理"
                ),
            },
            "correction_id": {
                "type": "string",
                "description": (
                    "propagate only: 要重跑派生层失效传播的 M02 correction_id "
                    "(必填, 非空)。传播是幂等的 — 第二次运行不新增任何行; "
                    "缺派生侧车表时如实返回 MIGRATION_REQUIRED, 绝不静默回退"
                ),
            },
            "propagate_dry_run": {
                "type": "boolean",
                "default": False,
                "description": (
                    "propagate only: 预览开关 (默认 False = 真正重跑)。"
                    "与 topic_maintain 的 dry_run 分开, 避免 topic_maintain 的 "
                    "默认 True 把重跑静默变成预览"
                ),
            },
            "invalidation_id": {
                "type": "string",
                "description": (
                    "rebuild only: 要重建的 M03 侧车失效行 invalidation_id "
                    "(可选; 与 correction_id 至少提供其一)。"
                    "定位到 observer_note / yin_paragraph 时如实返回 "
                    "REBUILD_NOT_SUPPORTED, 不会为它们重写架构"
                ),
            },
            "rebuild_dry_run": {
                "type": "boolean",
                "default": False,
                "description": (
                    "rebuild only: 预览开关 (默认 False = 真正重建并写入新件)。"
                    "与 topic_maintain 的 dry_run / propagate 的 propagate_dry_run "
                    "分开, 避免默认 True 把重建静默变成预览。dry_run=True 时只读, "
                    "不写任何行"
                ),
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    },
}

#: correct 的授权措辞 — 只有明确的用户更正/显式授权的运维请求才是授权。
#: 模型推断出的、或仅仅"更新的"说法都不是授权。
_CORRECT_AUTHORITY_NOTE = (
    "correct 仅限用户明确要求更正这条记忆、或显式授权的运维请求; "
    "模型 inference / 推断 / 仅仅更新的一句话都不是授权"
)


def handle_v3_update(args: dict, **kw) -> str:
    """Unified update: delegate to organize / dedup / moc_sync / delete / topic_maintain / affinity / correct"""
    action = args.get("action", "sync")
    try:
        if action == "organize":
            from .organize import handle_v3_organize_memory
            return handle_v3_organize_memory({
                "action": args.get("organize_action", "preview"),
                "memory_md": args.get("memory_md", ""),
                "user_md": args.get("user_md", ""),
                "soul_md": args.get("soul_md", ""),
                "shou_zhang_append": args.get("shou_zhang_append", ""),
            }, **kw)
        elif action == "dedup":
            from .dedup_tool import handle_v3_dedup_daily
            return handle_v3_dedup_daily({}, **kw)
        elif action == "sync":
            from .moc_tools import handle_v3_moc_sync
            return handle_v3_moc_sync({}, **kw)
        elif action == "delete":
            from .api_delete import handle_v3_delete
            return handle_v3_delete({
                "source_id": args.get("source_id", ""),
                "yes": bool(args.get("yes", False)),
            }, **kw)
        elif action == "topic_maintain":
            from .topic_maintain_tool import handle_v3_topic_maintain
            return handle_v3_topic_maintain({
                "dry_run": args.get("dry_run", True),
            }, **kw)
        elif action == "affinity":
            from .affinity import handle_v3_affinity
            return handle_v3_affinity({}, **kw)
        elif action == "correct":
            from .memory_correction import handle_correct_action
            return handle_correct_action(args, **kw)
        elif action == "propagate":
            from .derived_propagation_tool import handle_v3_propagate
            prop_args = {
                "correction_id": args.get("correction_id", ""),
                "dry_run": args.get("propagate_dry_run", False),
            }
            if args.get("memory_id") is not None:
                prop_args["memory_id"] = args.get("memory_id")
            return handle_v3_propagate(prop_args, **kw)
        elif action == "rebuild":
            from .derived_rebuild_tool import handle_v3_rebuild
            return handle_v3_rebuild({
                "correction_id": args.get("correction_id", ""),
                "invalidation_id": args.get("invalidation_id", ""),
                "dry_run": args.get("rebuild_dry_run", False),
            }, **kw)
        else:
            return json.dumps({"success": False, "error": f"unknown action: {action}"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"success": False, "error": _safe_err(e)}, ensure_ascii=False)
