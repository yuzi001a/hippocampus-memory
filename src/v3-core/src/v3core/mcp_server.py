"""v3-core MCP server — stdio transport.

让任何 MCP 客户端 (dsh mcp-client / Claude Desktop / Cursor 等) 通过 MCP 协议
调用 v3 记忆能力 (与 serve.py 的 HTTP 模式并列的另一条外部调用通路).

实现方式: 官方 mcp SDK 1.28.1 + FastMCP (from mcp.server.fastmcp import FastMCP).
FastMCP 提供装饰器/注册工具 API; 我们在启动时把 13 个工具注册上去.

复用:
- 工具 dispatch: serve.py._dispatch_tool(core, name, args)
- V3Core 初始化: 与 serve.serve() 同款 (V3Core(profile).initialize()),
  启动时初始化一次, 进程生命周期内复用同一实例.

schema 处理:
- FastMCP 1.28.1 的 add_tool() 仅从 type hints 推断参数 schema, 不接受 raw JSON Schema.
- 我们用 13 工具的 union 参数集动态构造 handler 签名 — 每个参数 Optional (default=None),
  FastMCP 转 pydantic 后 schema.required 为空, 客户端可传任意子集; pydantic 会自动
  coerce int / list / bool 等 (None 默认值让字段变 Optional).
- 真实参数语义/校验在 _dispatch_tool 里完成 — 它走 v3core.tools.handle_tool_call 的原有逻辑.

入口: run_mcp(profile='default') — 阻塞, 跑 stdio 直到 MCP 客户端断开或 Ctrl+C.
CLI: python -m v3core mcp [--profile Z]
"""
from __future__ import annotations
import logging
import signal
import sys
import traceback
from typing import Any

from . import _safe_err
from .reliability.redaction import (
    install_redacting_log_filter,
    sanitize_traceback,
)

logger = logging.getLogger("v3core.mcp_server")


class _SigTermReceived(BaseException):
    """Internal BaseException used to unwind stdio mcp.run() on SIGTERM."""


# ── 暴露的 13 个工具名 (与 v3hermes.__init__.get_tool_schemas() 的 exposed 集合一致) ──
_EXPOSED_TOOLS: set[str] = {
    # 统一入口 (4)
    "v3_add", "v3_get", "v3_update", "v3_manage",
    # 高频核心 (5)
    "v3_store", "v3_search", "v3_status", "v3_extract", "v3_prefetch",
    # 主题/手帐 (3)
    "v3_topic_correct", "v3_moc_overview", "v3_moc_get",
    # 健康 (1)
    "v3_health",
}


def _filter_schemas() -> list[dict]:
    """从 v3core.tools.get_tool_schemas() 里挑出 _EXPOSED_TOOLS 13 个工具的 schema."""
    from .tools import get_tool_schemas
    all_schemas = get_tool_schemas()
    return [s for s in all_schemas if s.get("name") in _EXPOSED_TOOLS]


def _collect_union_params(schemas: list[dict]) -> list[str]:
    """收集 13 工具 parameters.properties 的并集 (用于动态构造 handler 签名)."""
    union: set[str] = set()
    for s in schemas:
        params = (s.get("parameters") or {}).get("properties") or {}
        union.update(params.keys())
    # 排除任何以下划线开头的名字 (func_metadata 视为非法)
    return sorted(p for p in union if not p.startswith("_"))


def _make_dispatcher_handler(core, tool_name: str, params: list[str], dispatch_fn):
    """动态构造一个 FastMCP 可注册的 wrapper — 签名 = 所有 13 工具 params 的并集 (全部 Optional).

    客户端可传任意子集; pydantic 自动 coerce int/list/bool; 未传的字段 = None.
    handler 把收到的 dict 透传给 dispatch_fn (它返回字符串).
    """
    # 动态拼 Python 源代码 — 所有参数 Optional (default=None).
    # FastMCP 拒绝下划线开头的参数名, 所以 closure 变量用 ddfn/dcore/dname (安全字符).
    sig_args = ", ".join(f"{p}=None" for p in params)
    body_lines = ["    _kwargs = {}"] + [
        f"    if {p} is not None:\n        _kwargs['{p}'] = {p}"
        for p in params
    ] + [
        "    return ddfn(dcore, dname, _kwargs)",
    ]
    src = (
        "def _handler(" + sig_args + ", ddfn=ddfn, dcore=dcore, dname=dname):\n"
        + "\n".join(body_lines)
    )
    ns: dict[str, Any] = {
        "ddfn": dispatch_fn,    # 实际函数引用 — 通过默认值绑定进函数闭包
        "dcore": core,
        "dname": tool_name,
    }
    exec(src, ns)
    fn = ns["_handler"]
    fn.__name__ = tool_name
    fn.__qualname__ = tool_name
    return fn


def _tool_docstring(name: str, *, schemas: list[dict] | None) -> str:
    """构造工具 docstring (透传 v3 schema.description + 参数提示)."""
    from .tools import get_tool_schemas
    if schemas is None:
        schemas = get_tool_schemas()
    s = next((x for x in schemas if x.get("name") == name), None)
    desc = (s or {}).get("description", "")
    params = (s or {}).get("parameters", {})
    props = params.get("properties", {})
    req = params.get("required", [])
    # 简短 param 列表
    lines = [f"[MCP tool] {name}", ""]
    if desc:
        lines.extend([desc, ""])
    if props:
        lines.append("参数 (所有参数均 Optional, 未传走 None):")
        for k, v in props.items():
            t = v.get("type", "?")
            d = v.get("description", "")
            star = "*" if k in req else ""
            lines.append(f"  - {star}{k} ({t}): {d}")
    return "\n".join(lines)


def _build_mcp_server(core, *, identity=None, legacy_tools: bool = False):
    """构造 FastMCP 实例并注册工具面。

    默认 (`legacy_tools=False`) 注册 7 个聚焦型强类型 scoped MCP 工具:
      memory_recall / memory_remember / memory_correct /
      memory_checkpoint / memory_handoff / memory_timeline / memory_status.
    `legacy_tools=True` 保留旧版 13 工具 union 参数面以兼容既有客户端,
    但仅在显式 unscoped full 模式下允许启动 (`identity.is_unscoped == True`,
    即 `--tier full --allow-unscoped` 且无 pinned `project_id`/`agent_id`),
    否则 fail-closed 拒绝启动.

    返回 (mcp_server, tool_names) 二元组.
    """
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as e:  # pragma: no cover
        raise RuntimeError(
            "未安装官方 mcp SDK 1.x。MCP stdio 服务依赖它且只在独立环境里需要: "
            "pip install 'v3-core[mcp]' （该 extra 锁 mcp>=1.0,<2；"
            "若宿主固定了别的 MCP 大版本, 请把本服务装到独立 venv 运行）"
        ) from e

    from .mcp_gateway import MCPGateway, build_typed_tool_handlers, resolve_caller_identity

    mcp = FastMCP("v3-memory")

    if not legacy_tools:
        eff_identity = identity or resolve_caller_identity(getattr(core, "config", None))
        gateway = MCPGateway(core, eff_identity)
        registered: list[str] = []
        for name, description, handler in build_typed_tool_handlers(gateway):
            mcp.add_tool(handler, name=name, description=description)
            registered.append(name)
        return mcp, registered

    if identity is None or not bool(getattr(identity, "is_unscoped", False)):
        raise ValueError(
            "legacy_tools=True is forbidden outside explicit unscoped full mode: "
            "--legacy-tools requires --tier full --allow-unscoped on an unscoped profile "
            "(no pinned project_id or agent_id). Use the default 7 focused scoped MCP tools instead."
        )

    from .serve import _dispatch_tool

    schemas = _filter_schemas()
    union_params = _collect_union_params(schemas)
    logger.info("MCP 工具 union 参数集 (%d 个): %s", len(union_params), union_params)

    for schema in schemas:
        name = schema["name"]
        description = schema.get("description", "")

        # 构造 wrapper — 签名 = union_params (全部 Optional).
        handler = _make_dispatcher_handler(core, name, union_params, _dispatch_tool)
        # 透传 v3 description 作为 MCP description; 完整 docstring 用作附加文档.
        handler.__doc__ = _tool_docstring(name, schemas=schemas)
        mcp.add_tool(handler, name=name, description=description)

    return mcp, [s["name"] for s in schemas]


def run_mcp(
    profile: str = "default",
    *,
    harness: str = "",
    machine_id: str = "",
    project_id: str = "",
    agent_id: str = "",
    session_id: str = "",
    permission_tier: str = "scoped_write",
    allow_unscoped: bool = False,
    legacy_tools: bool = False,
) -> None:
    """入口 — 初始化 V3Core + 起 stdio MCP server, 阻塞直到客户端断开."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
    )
    install_redacting_log_filter(logger)
    logger.info("v3core.mcp_server 启动: profile=%s", profile)

    # 1. 初始化 V3Core (与 serve.serve() 同款)
    try:
        from . import V3Core
        core = V3Core(profile=profile)
        core.initialize()
    except Exception as e:
        logger.error("V3Core 初始化失败: %s\n%s", _safe_err(e), sanitize_traceback())
        sys.exit(1)

    # 2. 解析并锁定服务端身份与权限等级 (fail-closed)
    try:
        from .mcp_gateway import resolve_caller_identity

        identity = resolve_caller_identity(
            getattr(core, "config", None),
            profile=profile,
            harness=harness,
            machine_id=machine_id,
            project_id=project_id,
            agent_id=agent_id,
            session_id=session_id,
            permission_tier=permission_tier,
            allow_unscoped=allow_unscoped,
        )
    except Exception as e:
        logger.error("MCP 身份/权限校验失败: %s", _safe_err(e))
        try:
            core.shutdown()
        except Exception:
            pass
        sys.exit(2)

    # 3. 注册工具
    try:
        mcp, tool_names = _build_mcp_server(core, identity=identity, legacy_tools=legacy_tools)
    except ValueError as e:
        logger.error("构建 MCP server 校验失败: %s", _safe_err(e))
        try:
            core.shutdown()
        except Exception:
            pass
        sys.exit(2)
    except Exception as e:
        logger.error("构建 MCP server 失败: %s\n%s", _safe_err(e), sanitize_traceback())
        try:
            core.shutdown()
        except Exception:
            pass
        sys.exit(1)

    if legacy_tools:
        logger.info(
            "MCP server 已注册 %d 个工具 (mode=legacy_unscoped): body_id=%s tier=%s scope_mode=unscoped project_id=- tools=%s",
            len(tool_names),
            identity.body_id,
            identity.permission_tier,
            ", ".join(tool_names),
        )
        logger.warning(
            "MCP server running in mode=legacy_unscoped: gateway scope isolation, "
            "permission tier enforcement, and anti-echo guards are INACTIVE for the 13 legacy v3_* tools. "
            "Remove --legacy-tools to use the 7 focused scoped MCP tools."
        )
    else:
        logger.info(
            "MCP server 已注册 %d 个工具 (mode=focused): body_id=%s tier=%s scope_mode=%s project_id=%s tools=%s",
            len(tool_names),
            identity.body_id,
            identity.permission_tier,
            "unscoped" if identity.is_unscoped else "scoped",
            identity.project_id or "-",
            ", ".join(tool_names),
        )
    # B01: stdio 面与 HTTP 面共用同一 capability 真值（get_bridge_capabilities）
    try:
        from .bridge_contract import get_bridge_capabilities
        _caps = get_bridge_capabilities()
        logger.info(
            "bridge handshake: protocol=%s core=%s capabilities=%s",
            _caps.get("bridge_protocol_version"), _caps.get("core_package_version"),
            ",".join(sorted((_caps.get("capabilities") or {}).keys())),
        )
    except Exception as e:
        logger.warning("bridge capability 汇报失败: %s", _safe_err(e))
    # 注意: 不要 print 到 stdout — 会污染 JSON-RPC 流 (stdio transport).
    # 启动信息走 logger (stderr).

    # 3. 阻塞运行 stdio (注册 SIGTERM 处理器, 确保宿主终止时执行 core.shutdown())
    sigterm_received = False

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        nonlocal sigterm_received
        if sigterm_received:
            return
        sigterm_received = True
        logger.info("收到 SIGTERM, 准备关闭…")
        raise _SigTermReceived()

    prev_sigterm: Any = None
    sigterm_registered = False
    try:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_sigterm)
        sigterm_registered = True
    except (ValueError, OSError, AttributeError) as e:
        logger.warning("SIGTERM handler 注册跳过: %s", _safe_err(e))

    try:
        mcp.run(transport="stdio")
    except (_SigTermReceived, KeyboardInterrupt):
        if not sigterm_received:
            logger.info("收到 KeyboardInterrupt, 准备关闭…")
    except Exception as e:
        logger.error("MCP server 运行异常: %s\n%s", _safe_err(e), sanitize_traceback())
    finally:
        if sigterm_registered:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, OSError, AttributeError):
                pass
        try:
            core.shutdown()
        except Exception as e:
            logger.warning("core.shutdown() 异常: %s", _safe_err(e))
        logger.info("v3core.mcp_server 已退出")


if __name__ == "__main__":
    run_mcp()