"""v3_topic_maintain — Topic V2 增量巩固工具包装"""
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

logger = logging.getLogger("v3core.tools.topic_maintain")

V3_TOPIC_MAINTAIN_SCHEMA = {
    "name": "v3_topic_maintain",
    "description": "Topic V2 增量主题巩固 — 结构化 dossier 提炼与新旧替代状态同步。dry_run=True 预览不执行。",
    "parameters": {
        "type": "object",
        "properties": {
            "dry_run": {
                "type": "boolean",
                "description": "True=仅预览不做改动，False=实际执行",
                "default": True,
            },
            "reset_worker": {
                "type": "boolean",
                "description": "True=在非 dry_run 下重置已暂停的 Topic V2 后台 worker 恢复预算",
                "default": False,
            },
        },
    },
}


def handle_v3_topic_maintain(args: dict, **kw) -> str:
    dry_run = bool((args or {}).get("dry_run", True))
    reset_worker = bool((args or {}).get("reset_worker", False))
    try:
        from ..config import _resolve_data_dir, resolve_config
        from ..config_model import resolve_topic_v2_auto_effective_at
        from ..embedding import safe_embed_cfg
        from ..pg_store import PgEmbedStore
        from ..topic_v2 import (
            consolidate_pg_incremental,
            make_gateway_llm_fn,
            make_routing_embed_fn,
        )

        pool = kw.get("pool") if kw.get("pool") is not None else kw.get("pg_pool")
        if kw.get("runtime_context") and pool is None:
            return json.dumps({
                "success": False,
                "error": "Runtime-backed topic maintenance requires its PgPool owner",
            }, ensure_ascii=False)

        core = kw.get("core")
        cfg = kw.get("effective_config")
        if cfg is None and core is not None:
            cfg = getattr(core, "_config", None) or getattr(core, "config", None)
        if cfg is None:
            try:
                cfg = resolve_config()
            except Exception:
                cfg = None

        eff_embed_fn = kw.get("embed_fn")
        eff_embed_model = str(kw.get("embed_model") or "")
        if eff_embed_fn is None:
            embed_cfg = safe_embed_cfg(cfg) if cfg is not None else None
            if embed_cfg is None:
                return json.dumps({
                    "success": False,
                    "error": "Topic V2 maintenance requires embedding configuration",
                }, ensure_ascii=False)
            eff_embed_model = str(embed_cfg.get("_fingerprint") or "")
            eff_embed_fn = make_routing_embed_fn(embed_cfg)

        eff_llm_fn = kw.get("llm_fn")
        if eff_llm_fn is None and "llm_fn" not in kw and cfg is not None:
            try:
                eff_llm_fn = make_gateway_llm_fn(cfg)
            except Exception:
                eff_llm_fn = None

        pg = pool
        if pg is None and core is not None:
            pg = getattr(core, "_pg", None) or getattr(core, "pg", None)
        if pg is None and cfg is not None:
            pg = PgEmbedStore(cfg)
        if pg is None:
            return json.dumps({
                "success": False,
                "error": "Topic V2 maintenance requires a PG store/pool",
            }, ensure_ascii=False)

        state_dir = _resolve_data_dir(cfg)
        backfill_history = bool((args or {}).get("backfill_history", False))
        auto_effective_at = resolve_topic_v2_auto_effective_at(cfg)
        result = consolidate_pg_incremental(
            pg,
            embed_fn=eff_embed_fn,
            llm_fn=eff_llm_fn,
            state_dir=state_dir,
            dry_run=dry_run,
            embed_model=eff_embed_model,
            backfill_history=backfill_history,
            auto_effective_at=auto_effective_at,
        )
        result["engine"] = "topic_v2"
        if not dry_run:
            reset_fn = getattr(core, "reset_topic_v2_worker_recovery", None) if core is not None else None
            wake_fn = getattr(core, "wake_topic_v2_worker", None) if core is not None else None
            if reset_worker:
                if callable(reset_fn):
                    woken = reset_fn(wake=True)
                    result["worker_recovery_reset"] = True
                    result["worker_woken"] = True if woken is None else bool(woken)
                else:
                    result["worker_recovery_reset"] = False
                    result["worker_woken"] = False
            else:
                result["worker_recovery_reset"] = False
                if not (result.get("failed_qa_ids") or []) and callable(wake_fn):
                    result["worker_woken"] = bool(wake_fn())
                else:
                    result["worker_woken"] = False
        elif reset_worker:
            result["worker_recovery_reset"] = False
        if not dry_run and int(result.get("upserted_topics") or 0) > 0:
            notify = getattr(core, "_notify_topic_recall_invalidation", None)
            if callable(notify):
                try:
                    notify()
                except Exception as e:
                    logger.warning(
                        "topic_maintain on_topics_commit 失败 (非阻塞): %s",
                        _safe_err(e)[:120],
                    )
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": _safe_err(e)}, ensure_ascii=False)
