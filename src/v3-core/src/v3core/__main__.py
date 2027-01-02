"""v3-core CLI — init / migrate / status / config"""
from __future__ import annotations
import argparse, json, os, shutil, sys
from pathlib import Path

# Thin config CLI control plane. Imported defensively at module load;
# the service itself is only used when the user invokes ``config``.


_CONFIG_CLI_IMPORT_ERROR = None
try:
    from .config_cli import add_config_parser, run_config
except Exception as exc:  # pragma: no cover - exercised by import-failure tests
    # Keep legacy commands usable when the optional config surface cannot
    # import, but retain the exception so an explicit ``config`` request
    # fails visibly and safely in ``main`` below.
    add_config_parser = None  # type: ignore[assignment]
    run_config = None  # type: ignore[assignment]
    _CONFIG_CLI_IMPORT_ERROR = exc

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

def _prompt(label: str, default: str = "", secret: bool = False) -> str:
    """交互式问答，支持默认值和密码模式"""
    if default:
        label = f"{label} [{default}]"
    try:
        val = input(f"  {label}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return default
    if not val:
        return default
    return val


def _run_init_wizard():
    """交互式配置向导：生成 ~/.v3-core/profiles/<profile>/config.yaml"""
    print("v3-core 初始化配置向导")
    print("（留空=跳过/使用默认值，API key 建议稍后手动编辑文件填入）")
    print()

    profile = _prompt("Profile 名称", "default")
    config_dir = Path.home() / ".v3-core" / "profiles" / profile
    config_path = config_dir / "config.yaml"

    if config_path.exists():
        ok = _prompt(f"  {config_path} 已存在，覆盖？[y/N]", "N")
        if ok.lower() != "y":
            print("已取消。")
            return

    llm_provider = _prompt("LLM provider (留空跳过；可选 minimax/openai/ollama 或其他 OpenAI 兼容名)", "")
    llm_model = _prompt("LLM model", "" if not llm_provider else ("minimax-m3-4" if llm_provider == "minimax" else ""))
    llm_key = _prompt("LLM API key（留空跳过，稍后手动编辑）", "")
    embed_ep = _prompt("Embed endpoint（如 http://localhost:9999/v1/embeddings，留空跳过）", "")
    embed_key = _prompt("Embed API key", "")
    embed_proxy = _prompt("Embed proxy（如 http://127.0.0.1:10808）", "")
    rerank_ep = _prompt("Rerank endpoint（如 http://localhost:9998/v1/rerank）", "")
    rerank_key = _prompt("Rerank API key", "")
    rerank_proxy = _prompt("Rerank proxy", "")
    pg_host = _prompt("PG host", "localhost")
    pg_port = _prompt("PG port", "5433")
    pg_db = _prompt("PG database", "v3core")
    pg_user = _prompt("PG user", "v3user")
    pg_pass = _prompt("PG password", "")

    cfg = {"mode": "cloud", "basePath": str(config_dir)}

    llm = {"provider": llm_provider, "model": llm_model}
    if llm_key:
        llm["apiKey"] = "***  # 请手动编辑填入实际 key"
    cfg["llm"] = llm

    storage = {}
    if embed_ep:
        embed = {"endpoint": embed_ep, "dim": 1024}
        if embed_key:
            embed["apiKey"] = "***  # 请手动编辑填入实际 key"
        if embed_proxy:
            embed["proxy"] = embed_proxy
        storage["embed"] = embed
    if rerank_ep:
        rerank = {"endpoint": rerank_ep}
        if rerank_key:
            rerank["apiKey"] = "***  # 请手动编辑填入实际 key"
        if rerank_proxy:
            rerank["proxy"] = rerank_proxy
        storage["rerank"] = rerank
    storage["pg"] = {
        "host": pg_host,
        "port": int(pg_port) if pg_port.isdigit() else 5433,
        "database": pg_db,
        "user": pg_user,
    }
    if pg_pass:
        storage["pg"]["password"] = pg_pass
    cfg["storage"] = storage

    config_dir.mkdir(parents=True, exist_ok=True)
    try:
        import yaml
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)
    except ImportError:
        print("错误：缺少 yaml 库（pip install pyyaml）")
        return 1

    print()
    print(f"配置文件已写入：{config_path}")
    print()
    print("下一步：")
    if llm_key or embed_key or rerank_key:
        print("  1. 编辑配置文件，把 *** 替换为实际的 API key")
    print("  2. 运行 v3-core status 验证配置")
    print()
    return 0


def _do_migrate(source: str, target: str | None):
    # ... unchanged from original ...
    src = Path(source).expanduser()
    if not src.exists():
        print(f"错误: 源目录不存在: {src}")
        return 1
    if target:
        dst = Path(target).expanduser()
    else:
        dst = Path.home() / ".v3-core" / "profiles" / "default"
    print(f"迁移: {src} -> {dst}")

    src_b = src / "b"
    dst_cards = dst / "cards"
    if src_b.exists():
        for cat_dir in src_b.iterdir():
            if cat_dir.is_dir():
                dst_cat = dst_cards / cat_dir.name
                dst_cat.mkdir(parents=True, exist_ok=True)
                count = 0
                for md_file in cat_dir.glob("*.md"):
                    shutil.copy2(md_file, dst_cat / md_file.name)
                    count += 1
                print(f"  b/{cat_dir.name}/ -> cards/{cat_dir.name}/: {count} 张卡")

    src_j = src / "j"
    dst_j = dst / "journal"
    if src_j.exists():
        dst_j.mkdir(parents=True, exist_ok=True)
        count = 0
        for f in src_j.iterdir():
            if f.is_file():
                shutil.copy2(f, dst_j / f.name)
                count += 1
        print(f"  j/ -> journal/: {count} 个文件")

    src_s = src / "src"
    dst_s = dst / "sources"
    if src_s.exists():
        dst_s.mkdir(parents=True, exist_ok=True)
        count = 0
        for f in src_s.iterdir():
            if f.is_file():
                shutil.copy2(f, dst_s / f.name)
                count += 1
        print(f"  src/ -> sources/: {count} 个文件")

    src_p = src / "prompts"
    dst_p = dst / "prompts"
    if src_p.exists():
        dst_p.mkdir(parents=True, exist_ok=True)
        count = 0
        for f in src_p.iterdir():
            if f.is_file():
                shutil.copy2(f, dst_p / f.name)
                count += 1
        print(f"  prompts/ -> prompts/: {count} 个文件")

    src_cfg = src / "config.json"
    if src_cfg.exists():
        try:
            with open(src_cfg, encoding="utf-8") as fh:
                old_cfg = json.load(fh)
            yaml_cfg = {
                "mode": "cloud",
                "storage": {
                    "pg": {
                        "host": os.environ.get("V3CORE_PG_HOST", "localhost"),
                        "port": int(os.environ.get("V3CORE_PG_PORT", "5433")),
                        "database": os.environ.get("V3CORE_PG_DB", "v3core"),
                        "user": os.environ.get("V3CORE_PG_USER", "v3user"),
                        "password": os.environ.get("V3CORE_PG_PASSWORD", ""),
                    },
                    "embed": {
                        "endpoint": old_cfg.get("vectors", {}).get("endpoint", os.environ.get("V3CORE_BGE_ENDPOINT", "")),
                        "dim": old_cfg.get("vectors", {}).get("dim", 1024),
                    },
                },
                "llm": {
                    "provider": "",
                    "model": old_cfg.get("llm", {}).get("e1", {}).get("model", ""),
                },
            }
            try:
                import yaml
                with open(dst / "config.yaml", "w", encoding="utf-8") as fh:
                    yaml.dump(yaml_cfg, fh, default_flow_style=False, allow_unicode=True)
                print("  config.json -> config.yaml (已合并 pg/bge/llm 配置)")
            except ImportError:
                print("  config.json 转换跳过 (缺少 yaml 库)")
        except Exception as e:
            print(f"  配置迁移失败: {_safe_err(e)}")

    dst.mkdir(parents=True, exist_ok=True)
    from datetime import datetime
    state = {"migrated_at": datetime.now().isoformat(), "source": str(src)}
    with open(dst / "state.json", "w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=2)

    print(f"\n迁移完成。数据在: {dst}")
    print("运行 'v3-core init' 完成配置向导。")
    return 0


def main():
    parser = argparse.ArgumentParser(description="v3-core 记忆系统")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("init", help="初始化配置向导")
    sub.add_parser("status", help="查看状态", aliases=["info"])
    migrate_p = sub.add_parser("migrate", help="从 yjby 迁移数据")
    migrate_p.add_argument("source", help="源目录 (如 ~/柚Deep/yjby)")
    migrate_p.add_argument("target", nargs="?", default=None, help="目标目录 (默认 ~/.v3-core/profiles/<profile>); 实际默认由 config.yaml basePath 决定")
    mcp_p = sub.add_parser("mcp", help="MCP server 模式 (stdio / Streamable HTTP) — 让外部进程通过 MCP 协议调用 v3 记忆能力")
    mcp_p.add_argument("--profile", default=os.environ.get("V3CORE_MCP_PROFILE", "default"),
                       help="V3Core profile (默认 default 或 V3CORE_MCP_PROFILE)")
    mcp_p.add_argument("--transport", choices=["stdio", "http"],
                       default=os.environ.get("V3CORE_MCP_TRANSPORT", "stdio"),
                       help="传输模式: stdio (默认) 或 http (Streamable HTTP)")
    mcp_p.add_argument("--host", default=os.environ.get("V3CORE_MCP_HOST", "127.0.0.1"),
                       help="Streamable HTTP 监听地址 (默认 127.0.0.1)")
    mcp_p.add_argument("--port", type=int, default=int(os.environ.get("V3CORE_MCP_PORT", "39091")),
                       help="Streamable HTTP 监听端口 (默认 39091)")
    mcp_p.add_argument("--tokens-file", default=os.environ.get("V3CORE_MCP_TOKENS_FILE", ""),
                       help="Streamable HTTP 多 token 身份映射文件 (JSON/YAML)")
    mcp_p.add_argument("--token-env", default=os.environ.get("V3CORE_MCP_TOKEN_ENV", "V3CORE_MCP_TOKEN"),
                       help="Streamable HTTP 单 token 环境变量名 (默认 V3CORE_MCP_TOKEN)")
    mcp_p.add_argument("--ready-json", action="store_true",
                       help="Streamable HTTP 绑定成功后打印一行确定性 ready JSON (含实际端口)")
    mcp_p.add_argument("--harness", default=os.environ.get("V3CORE_MCP_HARNESS", ""),
                       help="服务端锁定宿主标识 (如 codex/claude-code/antigravity/cursor)")
    mcp_p.add_argument("--machine", default=os.environ.get("V3CORE_MCP_MACHINE", ""),
                       help="服务端锁定机器标识 (默认 hostname)")
    mcp_p.add_argument("--project", default=os.environ.get("V3CORE_MCP_PROJECT", ""),
                       help="服务端锁定 project_id (须与 scoped profile 一致)")
    mcp_p.add_argument("--agent", default=os.environ.get("V3CORE_MCP_AGENT", ""),
                       help="服务端锁定 agent_id (默认 <harness>@<machine>)")
    mcp_p.add_argument("--session", default=os.environ.get("V3CORE_MCP_SESSION", ""),
                       help="服务端锁定默认 session_id")
    mcp_p.add_argument("--tier", choices=["read_only", "scoped_write", "full"],
                       default=os.environ.get("V3CORE_MCP_TIER", "scoped_write"),
                       help="权限等级: read_only / scoped_write (默认) / full")
    mcp_p.add_argument("--allow-unscoped", action="store_true",
                       help="显式允许 unscoped full 访问 (仅限无 project/agent 的 default profile + --tier full)")
    mcp_p.add_argument("--legacy-tools", action="store_true",
                       help="兼容模式: 暴露旧版 13 个 v3_* union 工具 (仅限无 project/agent 的 unscoped profile + --tier full --allow-unscoped；跳过 gateway 隔离/权限/anti-echo 守卫)")
    serve_p = sub.add_parser("serve", help="HTTP serve 模式 — 让外部进程通过 HTTP 调用 v3 记忆能力")
    serve_p.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=39090, help="监听端口 (默认 39090)")
    serve_p.add_argument("--profile", default="default", help="V3Core profile (默认 default)")
    serve_p.add_argument("--tokens-file", default=os.environ.get("V3CORE_SERVE_TOKENS_FILE", ""),
                         help="HTTP serve 多 token 身份映射文件 (JSON/YAML)")
    serve_p.add_argument("--token-env", default=os.environ.get("V3CORE_SERVE_TOKEN_ENV", ""),
                         help="HTTP serve 单 token 环境变量名 (如 V3CORE_SERVE_TOKEN)")
    serve_p.add_argument("--require-auth", action="store_true",
                         help="强制启用 Bearer token 认证 (若未指定 --tokens-file/--token-env 则读取 V3CORE_SERVE_TOKEN)")
    serve_p.add_argument("--ready-json", action="store_true",
                         help="绑定成功后向 stdout 打印一条确定性 ready JSON(含实际端口)")

    tv2_p = sub.add_parser("topics-v2", help="查看或增量整理 Topic V2 结构化主题档案")
    tv2_p.add_argument("--inspect", action="store_true", help="查看当前 Topic V2 水位线与主题档案摘要")
    tv2_p.add_argument("--inspect-dead-letters", action="store_true", help="查看 Topic V2 死信 QA、失败计数与积压状态")
    tv2_p.add_argument("--retry-dead-letter", nargs="+", metavar="QA_ID_OR_ALL", help="将指定死信 QA ID（或 all）重新放回重处理队列")
    tv2_p.add_argument("--run-now", action="store_true", help="配合 --retry-dead-letter 立即执行一次增量整理")
    tv2_p.add_argument("--dry-run", action="store_true", help="仅预览增量整理结果，不写入数据库与状态文件")
    tv2_p.add_argument("--limit", type=int, default=100, help="单次最多处理的增量 QA 条数 (默认 100)")
    tv2_p.add_argument("--deterministic", action="store_true", help="强制使用离线规则整理，不调用 LLM")
    tv2_p.add_argument("--state-dir", default="", help="覆盖状态与档案目录")
    tv2_p.add_argument("--hygiene", action="store_true", help="只读巡检 Topic V2 claim 膨胀与 effective_at 覆盖率")
    tv2_p.add_argument("--backfill-effective-at", action="store_true", help="回填 topic_claims.effective_at（默认 dry-run，加 --apply 落库）")
    tv2_p.add_argument("--compact", action="store_true", help="压缩膨胀主题内的重复 active claims（默认 dry-run，加 --apply 落库）")
    tv2_p.add_argument("--apply", action="store_true", help="实际写入 --backfill-effective-at 或 --compact 的变更")
    tv2_p.add_argument("--topic-id", default="", help="限定处理的 topic_id")
    tv2_p.add_argument("--bloat-threshold", type=int, default=None, help="膨胀判定阈值（hygiene 默认 40 / compact 默认 25）")
    tv2_p.add_argument("--json", action="store_true", help="以 JSON 格式输出")

    # Thin config control plane (subcommands: show / validate /
    # set-provider / set-key / set-toggle / test). Keep legacy commands
    # usable if the config surface cannot import or register, but fail
    # visibly when the user explicitly requests ``config``.
    _requested_command = sys.argv[1] if len(sys.argv) > 1 else None
    _config_registration_error = _CONFIG_CLI_IMPORT_ERROR
    if _config_registration_error is None:
        try:
            add_config_parser(sub)
        except Exception as exc:  # pragma: no cover - focused regression
            _config_registration_error = exc
    if _config_registration_error is not None and _requested_command == "config":
        try:
            _diag = _safe_err(_config_registration_error, 200)
        except Exception:
            _diag = f"{type(_config_registration_error).__name__}: config CLI unavailable"
        sys.stderr.write("v3-core: config CLI unavailable: " + _diag + "\n")
        sys.stderr.flush()
        sys.exit(2)

    args = parser.parse_args()
    if args.command == "info":
        args.command = "status"
    if args.command == "init":
        sys.exit(_run_init_wizard())
    elif args.command == "status":
        from . import V3Core
        core = V3Core()
        s = core.get_status()
        print(f"Status: {s}")
    elif args.command == "migrate":
        sys.exit(_do_migrate(args.source, args.target))
    elif args.command == "mcp":
        if getattr(args, "transport", "stdio") == "http":
            from .mcp_http import run_mcp_http
            run_mcp_http(
                profile=args.profile,
                host=args.host,
                port=args.port,
                tokens_file=args.tokens_file,
                token_env=args.token_env,
                harness=args.harness,
                machine_id=args.machine,
                project_id=args.project,
                agent_id=args.agent,
                session_id=args.session,
                permission_tier=args.tier,
                allow_unscoped=bool(args.allow_unscoped),
                ready_json=bool(args.ready_json),
            )
        else:
            from .mcp_server import run_mcp
            run_mcp(
                profile=args.profile,
                harness=args.harness,
                machine_id=args.machine,
                project_id=args.project,
                agent_id=args.agent,
                session_id=args.session,
                permission_tier=args.tier,
                allow_unscoped=bool(args.allow_unscoped),
                legacy_tools=bool(args.legacy_tools),
            )
    elif args.command == "serve":
        from .serve import serve
        serve(
            host=args.host,
            port=args.port,
            profile=args.profile,
            ready_json=bool(getattr(args, "ready_json", False)),
            token_env=str(getattr(args, "token_env", "") or ""),
            tokens_file=str(getattr(args, "tokens_file", "") or ""),
            require_auth=bool(getattr(args, "require_auth", False)),
        )
    elif args.command == "config":
        if run_config is None:
            print("error: config CLI unavailable (config_cli import failed)", file=sys.stderr)
            sys.exit(2)
        sys.exit(run_config(args))
    elif args.command == "topics-v2":
        from .topic_v2 import main as topic_v2_main

        tv2_argv: list[str] = []
        if args.inspect:
            tv2_argv.append("--inspect")
        if args.inspect_dead_letters:
            tv2_argv.append("--inspect-dead-letters")
        if args.retry_dead_letter:
            tv2_argv.append("--retry-dead-letter")
            tv2_argv.extend(str(x) for x in args.retry_dead_letter)
        if args.run_now:
            tv2_argv.append("--run-now")
        if args.dry_run:
            tv2_argv.append("--dry-run")
        if args.limit != 100:
            tv2_argv.extend(["--limit", str(args.limit)])
        if args.deterministic:
            tv2_argv.append("--deterministic")
        if args.state_dir:
            tv2_argv.extend(["--state-dir", args.state_dir])
        if getattr(args, "hygiene", False):
            tv2_argv.append("--hygiene")
        if getattr(args, "backfill_effective_at", False):
            tv2_argv.append("--backfill-effective-at")
        if getattr(args, "compact", False):
            tv2_argv.append("--compact")
        if getattr(args, "apply", False):
            tv2_argv.append("--apply")
        if getattr(args, "topic_id", ""):
            tv2_argv.extend(["--topic-id", args.topic_id])
        if getattr(args, "bloat_threshold", None) is not None:
            tv2_argv.extend(["--bloat-threshold", str(args.bloat_threshold)])
        if args.json:
            tv2_argv.append("--json")
        sys.exit(topic_v2_main(tv2_argv))
    else:
        parser.print_help()

if __name__ == "__main__":
    sys.exit(main())
