"""v3-core — v3 记忆系统业务核心

零依赖 Hermes。4 档 mode: cloud / cloud-embed / cloud-llm / fully-local
"""
from __future__ import annotations
import contextlib
import hashlib
import json
import os
import queue
import re
import logging
import threading
import time
from collections.abc import Mapping, MutableMapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
import psycopg2

from .config import resolve_config, _resolve_prompt
from . import schema_contract as _schema_contract
from .card_store import DeepStore
from .pg_store import PgEmbedStore
from .embedding import (
    _EMBED_CACHE, call_embedding, call_query_embedding,
    build_embed_cfg, safe_embed_cfg,
    get_embed_fingerprint, get_embed_profile, EmbedProfile,
)
from .prefetch import format_scoped_recall, prefetch_to_context_block
from .memory_scope import (
    MemoryScope,
    ReadContext,
    has_table_scope_columns,
    recall_read_context,
    resolve_scoped_write_scope,
)
from ._deadline import (
    DEFAULT_WARMUP_BUDGET_SECONDS,
    PREFETCH_CONNECT_TIMEOUT_SECONDS,
    PrefetchDeadline,
    PrefetchDeadlineExceeded,
    bind_store_deadline,
    coerce_deadline,
)
from .ingest import LiveBuffer
from .types import CardResult
from .llm import LLMClient
from .generated_context_contract import (
    GeneratedContextError,
    validate_identity_block,
    validate_situation_overview,
)
from .scheduler import E1Scheduler
from .injector import MemoryInjector
from .session_context import V3SessionContext
from .offload import ToolLogOffloader


@contextlib.contextmanager
def _lease_pg_store(pg: Any, timeout: float | None = 5, *, deadline=None):
    """Context manager for leasing a connection from PgEmbedStore or legacy store/mock.

    - If `pg` is None: yields None.
    - If `pg` has an active pool and callable `lease`:
      uses `with pg.lease(timeout=timeout) as conn: yield conn`.
    - Otherwise: preserves legacy `pg._connect()` raw connection behavior without
      requiring legacy fakes or mocks to implement lease.
    """
    deadline = coerce_deadline(deadline)
    if deadline is not None:
        deadline.check(context="core lease")
        pg = bind_store_deadline(pg, deadline)

    if pg is None:
        yield None
        return

    pool = getattr(pg, "pool", None)
    if pool is None:
        pool = getattr(pg, "_pool", None)

    is_mock_pool = hasattr(pool, "_mock_return_value") or hasattr(pool, "_mock_methods")
    is_real_pool = pool is not None and not is_mock_pool

    lease_fn = getattr(pg, "lease", None)
    is_mock_lease = hasattr(lease_fn, "_mock_return_value") or hasattr(lease_fn, "_mock_methods")
    is_real_lease = callable(lease_fn) and not is_mock_lease

    if is_real_pool and is_real_lease:
        with pg.lease(timeout=timeout) as conn:
            yield conn
    else:
        conn = None
        connect_fn = getattr(pg, "_connect", None)
        if callable(connect_fn):
            conn = connect_fn()
        yield conn


def _jsonb_str_list(value: Any) -> list[str]:
    """Coerce a JSONB array column (list, or its JSON text form) to a str list.

    psycopg2 decodes ``jsonb`` to a Python list, but fakes/legacy drivers may
    hand back the raw text.  A malformed/absent value yields ``[]`` — never an
    exception, because this feeds a correctness-critical membership test.
    """
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            return []
    return []


def _resolve_base_path_for_lock(core: "V3Core") -> str:
    """P0-C (2026-08-26): 解析 core 的 basePath 供 advisory-lock 工厂用。

    独立小函数便于测试 monkeypatch（test_p0c_singleton_lock_contract）。
    """
    try:
        return core._get_base_path()
    except Exception:
        return ""

logger = logging.getLogger("v3core")

# Source-ingest policy (v0.2): conversation_stream is the raw experience store.
# Provider/token limits belong to the derived embedding representation, not to
# source acceptance. Normal user/assistant messages therefore have no ordinary
# character ceiling here; the token-safe QA representation is enforced later by
# ``embed_chunks``. Tool/tool_result payloads remain on their existing
# provenance-only path and do not become semantic vectors merely because this
# source gate was removed.


# -- 日志脱敏 (v3-hermes-plugin 依赖 _safe_err; 统一委托至 reliability.redaction.sanitize_text) --


# -- 系统态势总览注入前缀 (手帐机制 C) --
# 注入格式与身份块的"## 我是谁"段平级。定义在这里是因为读侧需要在**加前缀之前**
# 校验产物，而缓存里存的是已加前缀的成品 —— 退化路径（读异常）要用同一个常量
# 把 payload 剥回来再校验一次。
_SITUATION_INJECT_PREFIX = "## 系统态势\n"


def _situation_payload_of(injected_block: str) -> str:
    """从"已加注入前缀"的成品里剥回可校验的 payload（校验器只认 payload）。"""
    text = injected_block or ""
    if text.startswith(_SITUATION_INJECT_PREFIX):
        return text[len(_SITUATION_INJECT_PREFIX):]
    return text


def _extract_base_path(cfg) -> str:
    """兼容 V3Config / dict / None 解析 basePath."""
    if cfg is None:
        return ""
    if isinstance(cfg, dict):
        return cfg.get("basePath", "") or ""
    # V3Config dataclass
    return getattr(cfg, "base_path", "") or ""


def _extract_embed_cfg(cfg):
    """Compatibility alias for the strict embedding configuration factory.

    Callers must receive either ``None`` (embedding section completely absent)
    or a factory-built config carrying ``_profile``/``_fingerprint``.  Incomplete
    explicit configuration is fail-closed by ``safe_embed_cfg``.
    """
    return safe_embed_cfg(cfg)


def _extract_rerank_cfg(cfg) -> dict:
    """兼容 V3Config / dict / None 解析 rerank 子配置, 总返回 raw dict."""
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return cfg.get("storage", {}).get("rerank", {}) or {}
    if hasattr(cfg, "rerank") and cfg.rerank:
        return cfg.rerank.to_legacy_dict()
    return {}


def _resolve_rerank_top_n(rerank_cfg: dict | None, *, default: int = 30) -> int | None:
    """Resolve effective ``rerank_top_n`` from rerank config dict (None when unconfigured)."""
    if not isinstance(rerank_cfg, dict) or not rerank_cfg.get("endpoint"):
        return None
    raw = rerank_cfg.get("top_n")
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = int(raw)
        return val if val > 0 else default
    except (TypeError, ValueError):
        return default


def _safe_err(e: Exception, max_len: int = 80) -> str:
    """脱敏异常信息 -- 屏蔽 password/DSN/Bearer/apiKey/token/secret 与 JSON 凭据"""
    from .reliability.redaction import sanitize_text

    return sanitize_text(str(e), max_len=max_len)


def _parse_msg_timestamp(ts: Any) -> Optional["datetime"]:
    """安全地把 msg["timestamp"] 解析成 tz-aware datetime（UTC）。

    支持输入类型（agent runtime / 各类适配器都会塞进来）：
    - None → None（让调用方走 NOW() 兜底）
    - datetime 对象 → 直接用 / 强制 tz-aware
    - float / int（Unix 秒或毫秒） → 自动判断（>1e12 视为毫秒）
    - str（ISO 8601 / 带时区后缀 / 不带时区 → 默认 UTC） → 解析
    - 解析失败 → None（不抛异常，让调用方走 NOW() 兜底）

    设计：宁可返回 None 走 NOW()，绝不抛——sync_turn 是热路径。
    """
    import datetime as _dt
    if ts is None:
        return None
    # datetime
    if isinstance(ts, _dt.datetime):
        if ts.tzinfo is None:
            return ts.replace(tzinfo=_dt.timezone.utc)
        return ts.astimezone(_dt.timezone.utc)
    # float / int
    if isinstance(ts, (int, float)):
        try:
            v = float(ts)
            # 毫秒 vs 秒 自动判断（毫秒通常 > 1e12）
            if v > 1e12:
                v = v / 1000.0
            return _dt.datetime.fromtimestamp(v, tz=_dt.timezone.utc)
        except Exception:
            return None
    # str
    if isinstance(ts, str) and ts.strip():
        try:
            s = ts.strip().replace("Z", "+00:00")
            dt = _dt.datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=_dt.timezone.utc)
            return dt.astimezone(_dt.timezone.utc)
        except Exception:
            return None
    return None


def _assistant_content_digest(text: str) -> str:
    """Normalized SHA-256 digest for assistant shadow/reverse-order dedupe."""
    return hashlib.sha256(str(text or "").strip().encode("utf-8", errors="ignore")).hexdigest()


def _is_provider_event_key(key: str, reliable: bool) -> bool:
    """True only for provider-assigned canonical IDs (not ``ts:`` or ``fb:`` fallbacks)."""
    return bool(reliable and key and not key.startswith(("ts:", "fb:")))


def _stable_message_key(msg: dict) -> tuple[str, bool]:
    """Return ``(stable_key, reliable)`` for a sync_turn message.

    Compression-aware source-ingest durability (2026-09-07):
    ``sync_turn`` no longer relies on list-index / positional cursors.
    Every message must carry a stable idempotency key so re-syncing a
    compressed snapshot never silently drops or duplicates a turn.

    Preference order (first non-empty wins):
      1. Provider-assigned ids (canonical row identity):
         ``_row_id`` → ``id`` → ``message_id`` → ``platform_message_id``
         → ``event_id``.
      2. Identity correction (2026-09-07 mid-turn): when the provider
         preserves the durable row ``timestamp`` while rewriting content
         (Hermes ``drop_stale_api_content`` / image shrink / summary-tail
         rewrite), the canonical fallback is ``timestamp + role`` —
         NEVER content hash, because the same durable row with rewritten
         content must collapse to the same key (otherwise re-sync would
         enqueue a duplicate durable row).
      3. Truly-no-timestamp legacy fallback: ``role + sha256(content)``,
         marked ``reliable=False`` for diagnostics only.  New callers
         MUST emit a stable id or a normalized timestamp.

    Never use list index or fuzzy text for the key.
    """
    if not isinstance(msg, dict):
        return ("", False)
    for field_name in ("_row_id", "id", "message_id", "platform_message_id", "event_id"):
        v = msg.get(field_name)
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return (s, True)
    # canonical timestamp + role fallback — survives content rewrites of
    # the same durable row (Hermes drop_stale_api_content / image shrink /
    # summary-tail rewrite).  ``reliable=True`` because normalized
    # timestamp is a durable, stable row identity.
    try:
        role = str(msg.get("role", "") or "")
        dt = _parse_msg_timestamp(msg.get("timestamp"))
        if dt is not None:
            return (f"ts:{dt.isoformat()}|{role}", True)
    except Exception:
        pass
    # legacy: no provider id AND no timestamp → content hash, unreliable
    try:
        import hashlib as _hl
        role = str(msg.get("role", "") or "")
        content = str(msg.get("content", "") or "")
        digest = _hl.sha256(content.encode("utf-8", errors="ignore")).hexdigest()
        return (f"fb:{role}|{digest}", False)
    except Exception:
        return ("", False)



# ─ 多专家 prompt 模板 (v3_extract multi-expert mode) ─
EXTRACTOR_PROMPTS: dict[str, str] = {
    "decisions": "从以下对话中提取关键决策。每项：什么决策 + 为什么做这个选择 + 影响。输出格式：- <决策>：<原因> → <影响>",
    "lessons": "从以下对话中提取踩坑教训。每项：踩到什么坑 + 根因 + 怎么避免。输出格式：- <坑>：<根因> → <对策>",
    "projects": "从以下对话中提取项目进展。每项：项目名 + 当前状态 + 阻塞/下一步。输出格式：- <项目>：<状态> -> <下一步>",
    "system": "从以下对话中提取系统/配置变更。每项：什么变了 + 原因 + 影响范围。输出格式：- <变更>：<原因> → <影响>",
}


class _PendingQAView(MutableMapping[str, dict]):
    """Backward-compatible mapping view over per-session Context.pending_qa.

    The view is deliberately not a second store.  Existing tests and legacy
    callers can still inspect ``core._pending_qa`` while the Context registry
    remains the only mutable source of truth.
    """

    def __init__(self, core: "V3Core") -> None:
        self._core = core

    def _contexts(self) -> dict[str, V3SessionContext]:
        contexts = getattr(self._core, "_session_contexts", None)
        return contexts if isinstance(contexts, dict) else {}

    def __getitem__(self, session_id: str) -> dict:
        context = self._contexts().get(session_id)
        if context is None or context.pending_qa is None:
            raise KeyError(session_id)
        return context.pending_qa

    def __setitem__(self, session_id: str, pending: dict) -> None:
        context = self._core.get_session_context(session_id)
        context.pending_qa = pending

    def __delitem__(self, session_id: str) -> None:
        context = self._contexts().get(session_id)
        if context is None or context.pending_qa is None:
            raise KeyError(session_id)
        context.pending_qa = None

    def __iter__(self):
        for session_id, context in list(self._contexts().items()):
            if context.pending_qa is not None:
                yield session_id

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, MutableMapping):
            other = dict(other.items())
        return dict(self.items()) == other


class V3Core:
    """v3-core 统一入口"""

    def __init__(self, profile: str = "default", config_path: str | None = None,
                 hermes_home: str | None = None, pg_pool: Any | None = None,
                 effective_config: Any | None = None, runtime: Any | None = None):
        from .config_model import V3Config
        if runtime is not None:
            if pg_pool is None:
                pg_pool = getattr(runtime, "pg_pool", None)
            if effective_config is None:
                effective_config = getattr(runtime, "effective_config", None)
            identity = getattr(runtime, "identity", None)
            if not hermes_home and identity is not None:
                hermes_home = identity.canonical_hermes_home
        self._runtime = runtime
        self._profile = profile
        self._config_path = config_path
        self._pg_pool = pg_pool
        # hermes_home (官方 MemoryProvider 协议): 全新安装场景下, 数据根放 hermes_home 下.
        # 老路径 ~/.v3-core/profiles/<profile>/ 存在时, _find_config 会优先用它,
        # 所以本机生产路径零变化 (见 config._find_config / resolve_config 的 hermes_home 契约).
        # B02: 入口没传时取 HERMES_HOME —— 否则同一 profile 在直接进程可解析、在 MCP 子进程
        # 解析不到 (工具面正常列出、第一次调用才失败)。
        if not hermes_home:
            hermes_home = os.environ.get("HERMES_HOME", "") or ""
        self._hermes_home: str = hermes_home or ""
        # Runtime-backed facades receive the already-resolved generation snapshot.
        # Legacy facades keep lazy config resolution for compatibility.
        self._config: V3Config | dict | None = effective_config
        self._store: DeepStore | None = None
        self._pg: PgEmbedStore | None = None
        self._live_buffer: LiveBuffer | None = None
        self._live_buffer_pg: PgEmbedStore | None = None
        self._pg_was_connected: bool = False  # track PG state for fail detection
        self._moc: Any | None = None
        self._initialized = False
        self._identity_block: str | None = None  # cached identity block (session scope)
        self._identity_block_mtime: float = 0.0  # cache timestamp
        # 手帐机制 C: 系统态势总览缓存（毫秒级纯读 + mtime）
        self._situation_overview: str | None = None
        self._situation_overview_mtime: float = 0.0
        self._e1_scheduler: E1Scheduler | None = None  # 内部 e1 调度线程

        self._injector: MemoryInjector | None = None  # 统一注入器 (lazy init)
        # topic_recall 缓存（后台静默刷新）
        self._topic_recall: Any | None = None
        self._topic_recall_count: int = 0
        self._topic_refresher_stop = threading.Event()
        self._topic_refresher_thread: threading.Thread | None = None
        # Runtime-backed providers pay jieba's one-time dictionary load during
        # startup, not inside the first deadline-bound prefetch.  If the
        # optional tokenizer cannot warm here, the original lazy path remains.
        if runtime is not None:
            try:
                from .tokenizer import build_query_tokens as _warm_query_tokenizer
                _warm_query_tokenizer("__v3core_tokenizer_warmup__")
            except Exception:
                pass
        # Optional v1.4 anchor table capability.  ``None`` means unknown;
        # False is learned only from an explicit UndefinedTable/42P01 error.
        self._note_segments_available: bool | None = None
        # Schema contract gate. ``(SchemaStatus, monotonic_ts)`` once probed.
        # A blocked verdict is re-probed at most once a minute so an operator
        # who applies the additive upgrade does not need a process restart;
        # a healthy verdict is cached for the process lifetime.
        self._schema_status_cache: tuple[Any, float] | None = None
        self._schema_blocked_logged = False
        # Session-local state belongs to one lightweight context per session.
        self._session_contexts: dict[str, V3SessionContext] = {}
        self._active_session_id: str = ""
        self._session_context_lock = threading.RLock()
        # Compatibility view only; Context.pending_qa is the source of truth.
        self._pending_qa = _PendingQAView(self)
        self._qa_lock = threading.Lock()
        self._qa_flush_timer: threading.Timer | None = None
        # --- core-local quiesce/durability/fence (RC3/RC4) ---
        self._core_accepting = True
        self._core_fenced = False
        self._core_generation = 0
        self._core_closed = False
        self._qa_stop = threading.Event()
        self._qa_stop_sentinel = object()
        self._core_shutdown_handoff = False
        self._flush_queue: queue.Queue = queue.Queue()
        self._flush_worker: threading.Thread | None = None
        self._qa_active_lock = threading.Lock()
        self._qa_active_jobs: set[str] = set()
        self._qa_redrive_interval_s: float = 15.0
        self._qa_redrive_batch_limit: int = 50
        self._qa_durability_lock = threading.RLock()
        self._core_lock = threading.RLock()
        self._user_recall_lock = threading.Lock()
        self._active_user_recalls: int = 0
        self._user_recall_idle = threading.Event()
        self._user_recall_idle.set()

    # ── 配置 ──

    @property
    def pg_pool(self) -> Any:
        return self._pg_pool

    @property
    def e1_service(self) -> Any:
        """Runtime-owned E1 service exposed through the Core façade."""
        runtime = getattr(self, "_runtime", None)
        if runtime is None:
            return None
        return getattr(runtime, "e1_service", None)

    @property
    def observer_service(self) -> Any:
        """Runtime-owned Observer service exposed through the Core façade."""
        runtime = getattr(self, "_runtime", None)
        if runtime is None:
            return None
        return getattr(runtime, "observer_service", None)

    @property
    def topic_recall_cache(self) -> Any:
        runtime = getattr(self, "_runtime", None)
        if runtime is None:
            return None
        return getattr(runtime, "topic_recall_cache", None)

    @property
    def config(self):
        """Return V3Config (or dict for legacy callers).

        Tries to return ``V3Config`` first; falls back to raw dict if the
        loader somehow returns one (e.g. user passes return_legacy=True).

        hermes_home 透传给 resolve_config — 老路径存在时仍用老路径 (本机生产
        零变化), 只有全新安装才会被 hermes_home 接管.
        """
        if self._config is None:
            self._config = resolve_config(self._profile, hermes_home=self._hermes_home)
        return self._config

    @config.setter
    def config(self, value):
        self._config = value

    def get_session_context(
        self,
        session_id: str | None = None,
        *,
        create: bool = True,
    ) -> V3SessionContext | None:
        """Return the lightweight context for one session.

        The registry is owned by this Core facade, while each value contains
        only disposable session state.  ``create=False`` is used by flush and
        lifecycle paths that must not manufacture a new session.
        """
        contexts = getattr(self, "_session_contexts", None)
        if not isinstance(contexts, dict):
            if not create:
                return None
            contexts = {}
            self._session_contexts = contexts
        lock = getattr(self, "_session_context_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._session_context_lock = lock
        sid = session_id or getattr(self, "_active_session_id", "") or ""
        with lock:
            context = contexts.get(sid)
            if context is None and create:
                context = V3SessionContext(session_id=sid)
                contexts[sid] = context
            return context

    @property
    def session_contexts(self) -> dict[str, V3SessionContext]:
        """Read-only-by-convention view used by the provider compatibility layer."""
        contexts = getattr(self, "_session_contexts", None)
        return contexts if isinstance(contexts, dict) else {}

    @staticmethod
    def _normalize_pending_host(host: str | None) -> str:
        h = str(host or "").strip()
        return "" if (not h or h == "legacy") else h

    def _get_context_pending(self, context: V3SessionContext, host: str | None) -> dict | None:
        slot = self._normalize_pending_host(host)
        by_host = getattr(context, "pending_qa_by_host", None)
        if isinstance(by_host, dict) and slot in by_host:
            return by_host[slot]
        if context.pending_qa is not None:
            if self._normalize_pending_host(context.pending_qa.get("host")) == slot:
                return context.pending_qa
        return None

    def _set_context_pending(
        self,
        context: V3SessionContext,
        host: str | None,
        pending: dict | None,
    ) -> None:
        slot = self._normalize_pending_host(host)
        by_host = getattr(context, "pending_qa_by_host", None)
        if not isinstance(by_host, dict):
            by_host = {}
            context.pending_qa_by_host = by_host
        if pending is None:
            removed = by_host.pop(slot, None)
            if context.pending_qa is removed or (
                context.pending_qa is not None
                and self._normalize_pending_host(context.pending_qa.get("host")) == slot
            ):
                context.pending_qa = next(iter(by_host.values()), None)
        else:
            by_host[slot] = pending
            context.pending_qa = pending

    def _iter_context_pendings(self, context: V3SessionContext) -> list[tuple[str, dict]]:
        result: list[tuple[str, dict]] = []
        seen_ids: set[int] = set()
        by_host = getattr(context, "pending_qa_by_host", None)
        if isinstance(by_host, dict):
            for slot, pend in list(by_host.items()):
                if pend is not None and id(pend) not in seen_ids:
                    seen_ids.add(id(pend))
                    result.append((slot, pend))
        if context.pending_qa is not None and id(context.pending_qa) not in seen_ids:
            slot = self._normalize_pending_host(context.pending_qa.get("host"))
            result.append((slot, context.pending_qa))
        return result

    @property
    def store(self) -> DeepStore:
        if self._store is None:
            self._store = DeepStore(self.config)
        return self._store

    @property
    def pg(self) -> PgEmbedStore:
        if self._pg is None:
            self._pg = PgEmbedStore(self.config, pool=self._pg_pool)
            invalidate = getattr(self.topic_recall_cache, "invalidate", None)
            if callable(invalidate):
                self._pg._on_topics_commit = invalidate
        return self._pg

    # ── schema contract gate ──

    def _schema_readiness(self, conn: Any, *, max_age: float = 60.0) -> Any:
        """Probe (or reuse) the schema contract verdict for this connection.

        Never raises: a probe failure must not stop writes that would work.
        A healthy verdict is cached for the process lifetime; a blocked one is
        re-probed at most once per ``max_age`` so applying the additive upgrade
        unblocks a running process without a restart.
        """
        cached = getattr(self, "_schema_status_cache", None)
        if cached is not None:
            status, stamped = cached
            if not status.write_blocked or (time.monotonic() - stamped) < max_age:
                return status
        status = _schema_contract.probe(conn)
        self._schema_status_cache = (status, time.monotonic())
        return status

    def _log_schema_blocked(self, status: Any) -> None:
        """Say it once, say what to do — not 126 identical 42703 lines."""
        if getattr(self, "_schema_blocked_logged", False):
            return
        try:
            summary = status.summary()
        except Exception:  # noqa: BLE001
            summary = "schema drift"
        logger.warning(
            "_flush_pending_qa blocked by schema gate: %s. "
            "Pending QA marker retained; no acknowledgment. "
            "Run `hippocampus upgrade --target <DSN> --dry-run` "
            "and apply the additive upgrade.",
            summary,
        )
        self._schema_blocked_logged = True

    def schema_status(self, *, refresh: bool = False) -> Any:
        """Public, side-effect-free view of the schema verdict (or None)."""
        if refresh:
            self._schema_status_cache = None
        cached = getattr(self, "_schema_status_cache", None)
        if cached is not None and not refresh:
            return cached[0]
        try:
            pg = self._pg or self.pg
            with _lease_pg_store(pg) as conn:
                if not conn:
                    return None
                return self._schema_readiness(conn, max_age=0)
        except Exception:  # noqa: BLE001
            return None

    def _ensure_topic_v2_baseline(self, pg_override: Any = None) -> bool:
        """Pin first-boot Topic V2 baseline watermark BEFORE LiveBuffer accepts new turns."""
        if getattr(self, "_topic_v2_baseline_checked", False):
            return True
        try:
            cfg = getattr(self, "_config", None) or getattr(self, "config", None)
            if not self._is_topic_v2_enabled(cfg):
                self._topic_v2_baseline_checked = True
                return True
            backfill = self._is_topic_v2_backfill_enabled(cfg)
            if backfill:
                self._topic_v2_baseline_checked = True
                return True
            pg = pg_override
            if pg is None:
                pg = getattr(self, "_pg", None)
                if pg is None:
                    try:
                        pg = self.pg
                    except Exception:
                        pg = None
                if pg is None:
                    return False
                if hasattr(pg, "is_connected") and callable(pg.is_connected):
                    try:
                        if not pg.is_connected() and getattr(self, "_pg_pool", None) is None:
                            return False
                    except Exception:
                        return False
            from .config import _resolve_data_dir
            from .topic_v2 import ensure_topic_v2_baseline_watermark

            res = ensure_topic_v2_baseline_watermark(
                pg,
                state_dir=_resolve_data_dir(cfg),
                backfill_history=False,
            )
            if isinstance(res, dict) and res.get("reason") in (
                "baseline_pinned",
                "pg_state_exists",
                "local_state_exists",
                "local_state_migrated",
                "backfill_enabled",
            ):
                self._topic_v2_baseline_checked = True
                return True
        except Exception as e:
            logger.debug("_ensure_topic_v2_baseline skipped (non-blocking): %s", _safe_err(e)[:120])
        return bool(getattr(self, "_topic_v2_baseline_checked", False))

    @property
    def live_buffer(self) -> LiveBuffer:
        if self._live_buffer is None:
            pg_connected = self.pg and self.pg.is_connected()
            if pg_connected:
                self._pg_was_connected = True
            pg = self.pg if pg_connected or getattr(self, "_pg_pool", None) is not None else None
            if pg is not None:
                self._ensure_topic_v2_baseline()
            self._live_buffer = LiveBuffer(pg=pg, config=self.config)
            # Phase 6.2: PG 写成功后触发轻量主题匹配.
            # Bind the V3Core method (not LiveBuffer self) so flush invalidation
            # can reach runtime.topic_recall_cache after the lease is released.
            self._live_buffer._post_flush = self._on_live_flush
        elif not getattr(self, "_topic_v2_baseline_checked", False):
            self._ensure_topic_v2_baseline()
        return self._live_buffer

    @property
    def moc(self) -> Any:
        """手帐索引 (lazy-load MOCManager)"""
        if self._moc is None:
            from .moc import MOCManager
            self._moc = MOCManager(self._get_base_path())
        return self._moc

    def _get_base_path(self) -> Path:
        """解析 profile 根目录 — 落盘方法依赖它"""
        cfg = self.config
        base = _extract_base_path(cfg)
        if not base:
            base = str(Path.home() / ".v3-core" / "profiles" / self._profile)
        return Path(base)

    # ── 生命周期 ──

    def initialize(self) -> None:
        """初始化 — 验证配置 + 启动 E1 内部调度"""
        # B02 (one effective config truth): bind THIS core's profile + config for
        # the process lifetime. Core-internal leaves call bare ``resolve_config()``
        # (no profile argument to pass), and a bare call means "the ambient booted
        # core" — without this bind they resolved ``default`` and a non-default
        # core read another profile's database.
        try:
            from ._tool_scope import bind_booted

            # ``self.config`` (property), not ``self._config``: the attribute is
            # still None until the property resolves it.
            self._scope_tokens = bind_booted(self._profile, self.config)
        except Exception as e:
            logger.warning("booted scope bind 失败 (不阻塞): %s", _safe_err(e)[:100])
        # Runtime-backed Core only starts the Runtime-owned services.  A
        # legacy standalone Core keeps the old per-Core scheduler for
        # compatibility.
        try:
            runtime = getattr(self, "_runtime", None)
            if runtime is not None:
                start_services = getattr(runtime, "start_services", None)
                if callable(start_services):
                    start_services()
            else:
                base_path = self._get_base_path()
                # P0-C (2026-08-26): legacy standalone Core keeps the
                # injected PG advisory singleflight behavior.
                from .daemon import build_default_lock_provider

                sched = E1Scheduler(
                    state_dir=base_path,
                    callback=self._run_e1,
                    lock_provider=build_default_lock_provider(
                        config=self._config,
                        name="e1_singleton",
                        pool=getattr(self, "_pg_pool", None),
                    ),
                )
                sched.start()
                self._e1_scheduler = sched
                logger.info("E1 内部调度器已启动 (base=%s)", base_path)
        except Exception as e:
            logger.warning("E1 内部调度器启动失败 (不阻塞): %s", _safe_err(e)[:100])


        self._initialized = True
        logger.info("V3Core 初始化 (profile=%s)", self._profile)
        # Pin Topic V2 baseline watermark BEFORE recovering/accepting new live QA turns so
        # pre-existing historical QAs are not backfilled while first-session turns are never skipped.
        self._ensure_topic_v2_baseline()
        # recover durable QA markers deterministically (sorted, dedup)
        try:
            self._recover_pending_qa()
        except Exception as e:
            logger.warning("recover pending QA failed: %s", _safe_err(e))
        # also LiveBuffer will recover its own pending on its init; ensure it exists
        # touch live_buffer to trigger its recovery via its __init__ already

        # Runtime-backed Core uses the Runtime-owned cache/refresher.
        if getattr(self, "_runtime", None) is None:
            self._start_topic_recall_refresher()
        # Ensure the Topic V2 worker is running on boot so pre-existing or
        # cross-process backlog drains via the periodic fallback poll even
        # during quiet periods with no LiveBuffer flushes.
        try:
            cfg_v2 = getattr(self, "_config", None) or getattr(self, "config", None)
            if self._is_topic_v2_enabled(cfg_v2) and not getattr(self, "_topic_v2_stop_requested", False):
                self._ensure_topic_v2_worker()
        except Exception as e:
            logger.warning("Topic V2 后台 worker 启动失败 (不阻塞): %s", _safe_err(e)[:100])

    def _run_e1(self) -> str:
        """调用 e1 合成印 + dreamer 置信度验证 — 外部 cron 也通过此路径"""
        from .e1 import synthesize_yin
        on_topics_commit = self._notify_topic_recall_invalidation
        if getattr(self, "_pg_pool", None) is not None:
            result = synthesize_yin(
                config=self._config,
                pool=self._pg_pool,
                on_topics_commit=on_topics_commit,
            )
        else:
            result = synthesize_yin(
                config=self._config,
                on_topics_commit=on_topics_commit,
            )
        # e1 成功后顺带跑 dreamer 验证
        try:
            base_path = self._get_base_path()
            cards_dir = base_path / "cards"
            if cards_dir.exists():
                from .dreamer import run_dreamer_pass
                dreamer_result = run_dreamer_pass(base_path)
                if dreamer_result.get("boosted", 0) > 0 or dreamer_result.get("verified", 0) > 0:
                    logger.info("dreamer: boosted=%d verified=%d",
                                dreamer_result["boosted"], dreamer_result["verified"])
        except Exception as e:
            logger.warning("dreamer pass 失败 (不阻塞): %s", _safe_err(e)[:200])
        return result

    def is_available(self) -> bool:
        """轻量可用性检查 — PG 通或文件卡库可用即认为 v3-core 在线"""
        try:
            if self.pg and self.pg.is_connected():
                return True
            # 没有 PG 也可用（纯文件模式）
            return self.store is not None
        except Exception:
            return False

    def _start_topic_recall_refresher(self) -> None:
        """启动 topic_recall 后台刷新线程

        每 60s 检查 topic 数量是否变化, 有变化则静默重建缓存.
        新建 TopicRecall 实例后原子替换 self._topic_recall,
        旧实例在被替换后由 GC 回收, 不影响正在使用旧实例的 prefetch 调用.
        """
        if self._topic_refresher_stop.is_set():
            self._topic_refresher_stop.clear()

        def _refresh_loop():
            # 冷启动优化: 首轮先 wait(60) 让 prefetch 主线程先完成加载,
            # 避免与 prefetch_to_context_block / recall_pool 并发抢 PG 全量加载.
            # 第二次循环起 wait(60) 仍然在末尾 (相当于"先睡再检查, 间隔仍是 60s").
            self._topic_refresher_stop.wait(60)
            while not self._topic_refresher_stop.is_set():
                try:
                    pg = self._pg or self.pg
                    with _lease_pg_store(pg) as conn:
                        if conn:
                            cur = conn.cursor()
                            cur.execute(
                                "SELECT COUNT(*) FROM topics "
                                "WHERE status='active' AND embedding IS NOT NULL"
                            )
                            new_count = cur.fetchone()[0]
                            cur.close()
                            if new_count != self._topic_recall_count:
                                from .topic_recall import TopicRecall
                                embed_cfg = safe_embed_cfg(self.config)
                                new_recall = TopicRecall(embed_cfg, pool=self._pg_pool)
                                new_recall._ensure_loaded()
                                self._topic_recall = new_recall
                                self._topic_recall_count = new_count
                                logger.info(
                                    "topic_recall 缓存已刷新: %d topics",
                                    new_count,
                                )
                except Exception:
                    pass  # 刷新失败不影响现有缓存
                self._topic_refresher_stop.wait(60)

        t = threading.Thread(
            target=_refresh_loop,
            name="v3core-topic-refresher",
            daemon=True,
        )
        self._topic_refresher_thread = t
        t.start()

    # --- QA durable owner (RC3) ---
    def _qa_pending_dir(self) -> Path | None:
        try:
            base = self._get_base_path()
            if not base:
                return None
            # ensure Path
            if isinstance(base, str):
                base = Path(base)
            # guard against mock objects in tests that return MagicMock for base path
            if type(base).__module__.startswith("unittest.mock"):
                return None
            if not isinstance(base, Path):
                return None
            return base / "j" / "pending_qa"
        except Exception:
            return None

    def _qa_job_id(self, session_id: str, pending: dict) -> str:
        try:
            payload = {
                "session_id": session_id,
                "q": pending.get("q", ""),
                "a": pending.get("a", ""),
                "q_msg_id": pending.get("q_msg_id", ""),
                "q_turn": pending.get("q_turn", ""),
                "q_ts": str(pending.get("q_ts", "")) if pending.get("q_ts") is not None else "",
                "tool_calls": pending.get("tool_calls", []),
                "tool_results": pending.get("tool_results", []),
            }
            data = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
            return hashlib.sha256(data).hexdigest()
        except Exception:
            return hashlib.sha256(f"{session_id}:{pending.get('q_msg_id','')}:{id(pending)}".encode()).hexdigest()

    def _persist_qa_pending(self, session_id: str, pending: dict) -> Path | None:
        try:
            dirp = self._qa_pending_dir()
            if dirp is None:
                return None
            job_id = self._qa_job_id(session_id, pending)
            path = dirp / f"{job_id}.json"
            if path.exists():
                return path
            payload = {
                "version": 1,
                "job_id": job_id,
                "session_id": session_id,
                "pending": pending,
            }
            # need to handle datetime in pending: default=str handles
            with self._qa_durability_lock:
                dirp.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                data = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(data + "\n")
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except Exception:
                        pass
                os.replace(str(tmp), str(path))
                try:
                    fd = os.open(str(dirp), os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                except Exception:
                    pass
            return path
        except Exception as e:
            logger.warning("QA _persist_qa_pending failed: %s", _safe_err(e)[:120])
            return None

    def _ack_qa_pending(self, session_id: str, pending: dict):
        try:
            dirp = self._qa_pending_dir()
            if dirp is None:
                return
            job_id = self._qa_job_id(session_id, pending)
            path = dirp / f"{job_id}.json"
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass
        except Exception:
            pass

    @staticmethod
    def _qa_failure_details(error: BaseException, phase: str) -> dict[str, Any]:
        """Classify a QA failure without persisting secrets or raw payloads."""
        text = _safe_err(error, 240)
        lower = text.lower()
        response = getattr(error, "response", None)
        provider_status = getattr(response, "status_code", None)
        if provider_status is None:
            provider_status = getattr(error, "status_code", None)
        try:
            provider_status = int(provider_status) if provider_status is not None else None
        except (TypeError, ValueError):
            provider_status = None
        name = type(error).__name__.lower()
        if phase == "tokenizer" or "tokenizer" in name or "tokenizer" in lower:
            error_class, retryable = "tokenizer_unavailable", True
        elif phase == "db_write":
            error_class, retryable = "db_write_failure", True
        elif phase == "db_unavailable":
            error_class, retryable = "db_unavailable", True
        elif provider_status == 401:
            error_class, retryable = "provider_401", False
        elif provider_status == 402:
            error_class, retryable = "provider_402", False
        elif provider_status == 429:
            error_class, retryable = "provider_429", True
        elif provider_status in {413} or any(
            token in lower for token in ("context length", "too long", "max input", "input length", "over-limit")
        ):
            error_class, retryable = "provider_input_over_limit", False
        elif provider_status is not None and provider_status >= 500:
            error_class, retryable = "provider_5xx", True
        elif provider_status is not None and provider_status >= 400:
            error_class, retryable = "provider_4xx", False
        elif "timeout" in name or "timed out" in lower:
            error_class, retryable = "timeout", True
        elif any(token in name or token in lower for token in ("connection", "connecterror", "network")):
            error_class, retryable = "connection_error", True
        elif phase == "chunk_embedding":
            error_class, retryable = "chunk_embedding_failure", True
        else:
            error_class, retryable = "unknown", True
        fingerprint = hashlib.sha256(
            f"{error_class}:{type(error).__name__}:{text}".encode("utf-8", errors="replace")
        ).hexdigest()
        return {
            "error_class": error_class,
            "error_phase": phase,
            "error_fingerprint": fingerprint,
            "provider_status": provider_status,
            "retryable": retryable,
            "error_type": type(error).__name__,
        }

    def _update_qa_marker(self, session_id: str, pending: dict, **updates: Any) -> None:
        path = self._persist_qa_pending(session_id, pending)
        if path is None:
            logger.warning("QA state has no durable marker (session=%s)", session_id)
            return
        try:
            with self._qa_durability_lock:
                data = json.loads(path.read_text(encoding="utf-8"))
                now = datetime.now(timezone.utc).isoformat()
                if updates.pop("increment_attempt", False):
                    data["embedding_attempts"] = int(data.get("embedding_attempts", 0) or 0) + 1
                if updates.get("error_class"):
                    data.setdefault("first_failure_at", now)
                    data["last_failure_at"] = now
                    data["failure_count"] = int(data.get("failure_count", 0) or 0) + 1
                data.update(updates)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(json.dumps(data, ensure_ascii=False, sort_keys=True, default=str) + "\n")
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except Exception:
                        pass
                os.replace(str(tmp), str(path))
        except Exception as e:
            logger.warning("QA durable state update failed: %s", _safe_err(e, 120))

    def _mark_qa_embedding_started(self, session_id: str, pending: dict) -> None:
        self._update_qa_marker(
            session_id,
            pending,
            embedding_status="in_flight",
            embedding_attempt_started_at=datetime.now(timezone.utc).isoformat(),
            increment_attempt=True,
        )

    def _mark_qa_embedding_success_pending_db(self, session_id: str, pending: dict) -> None:
        self._update_qa_marker(
            session_id,
            pending,
            embedding_status="embedding_succeeded_pending_db",
            embedding_attempt_started_at=None,
        )

    def _mark_qa_embedding_failure(
        self, session_id: str, pending: dict, error: BaseException, *, phase: str = "embedding"
    ) -> None:
        """Keep a durable marker with class, retryability, attempts and timestamps."""
        details = self._qa_failure_details(error, phase)
        path = self._persist_qa_pending(session_id, pending)
        if path is None:
            logger.warning("QA %s failure has no durable marker (session=%s)", phase, session_id)
            return
        try:
            with self._qa_durability_lock:
                data = json.loads(path.read_text(encoding="utf-8"))
                attempts = int(data.get("embedding_attempts", 0) or 0)
                # Direct callers from legacy paths may not mark in_flight first.
                if data.get("embedding_status") != "in_flight":
                    attempts += 1
                max_attempts = 3
                retryable = bool(details.get("retryable"))
                poisoned = attempts >= max_attempts or not retryable
                delay_s = min(3600.0, 60.0 * (2 ** min(max(attempts - 1, 0), 5)))
                now = datetime.now(timezone.utc).isoformat()
                data.update(
                    {
                        **details,
                        "embedding_status": "poisoned" if poisoned else "failed",
                        "embedding_attempts": attempts,
                        "embedding_next_retry_at": (time.time() + delay_s) if retryable else None,
                        "first_failure_at": data.get("first_failure_at") or now,
                        "last_failure_at": now,
                        "failure_count": int(data.get("failure_count", 0) or 0) + 1,
                    }
                )
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(json.dumps(data, ensure_ascii=False, sort_keys=True, default=str) + "\n")
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except Exception:
                        pass
                os.replace(str(tmp), str(path))
        except Exception as e:
            logger.warning("QA embedding failure state update failed: %s", _safe_err(e, 120))

    # Structural failures are OUR fault: the database did not have the shape
    # the writer needs. Quarantine exists to stop a poison loop, not to throw
    # away the user's words once the schema is repaired.
    _STRUCTURAL_ERROR_TYPES = frozenset(
        {
            "UndefinedColumn",
            "UndefinedTable",
            "UndefinedObject",
            "UndefinedFunction",
            "InvalidSchemaName",
            "WrongObjectType",
        }
    )

    def _revive_structural_marker(self, path: Path, data: dict) -> bool:
        """Clear a quarantine caused by missing schema structure, once.

        Only when the contract now probes clean: a marker that failed on
        ``UndefinedColumn``/``UndefinedTable`` is replayable as soon as the
        additive upgrade has been applied. Every other poison (data problems,
        provider errors marked non-retryable) stays quarantined.
        """
        if str(data.get("error_type") or "") not in self._STRUCTURAL_ERROR_TYPES:
            return False
        try:
            status = self.schema_status(refresh=True)
        except Exception:  # noqa: BLE001
            return False
        if status is None or getattr(status, "write_blocked", True):
            return False
        try:
            with self._qa_durability_lock:
                data["embedding_status"] = "failed"
                data["embedding_attempts"] = 0
                data["embedding_next_retry_at"] = None
                data["revived_at"] = datetime.now(timezone.utc).isoformat()
                data["revived_from_error_type"] = data.get("error_type")
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(json.dumps(data, ensure_ascii=False, sort_keys=True, default=str) + "\n")
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except Exception:
                        pass
                os.replace(str(tmp), str(path))
        except Exception as e:  # noqa: BLE001
            logger.warning("QA marker revive failed %s: %s", path.name, _safe_err(e)[:80])
            return False
        logger.info(
            "QA marker revived after schema repair: %s previous=%s",
            path.name,
            data.get("revived_from_error_type"),
        )
        return True

    def _qa_active_state(self) -> tuple[threading.Lock, set[str]]:
        lock = getattr(self, "_qa_active_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._qa_active_lock = lock
        jobs = getattr(self, "_qa_active_jobs", None)
        if jobs is None:
            jobs = set()
            self._qa_active_jobs = jobs
        return lock, jobs

    def _try_mark_qa_job_active(self, job_id: str) -> bool:
        if not job_id:
            return True
        lock, jobs = self._qa_active_state()
        with lock:
            if job_id in jobs:
                return False
            jobs.add(job_id)
            return True

    def _mark_qa_job_inactive(self, job_id: str) -> None:
        if not job_id:
            return
        lock, jobs = self._qa_active_state()
        with lock:
            jobs.discard(job_id)

    def _is_qa_job_active(self, job_id: str) -> bool:
        if not job_id:
            return False
        lock, jobs = self._qa_active_state()
        with lock:
            return job_id in jobs

    def _ensure_flush_worker_started(self, *, allow_shutdown_handoff: bool = False) -> bool:
        if self._is_core_fenced():
            return False
        qa_stop = getattr(self, "_qa_stop", None)
        if qa_stop is not None and qa_stop.is_set():
            return False
        accepting = getattr(self, "_core_accepting", True)
        handoff = allow_shutdown_handoff and getattr(self, "_core_shutdown_handoff", False)
        if not accepting and not handoff:
            return False
        if getattr(self, "_flush_queue", None) is None:
            self._flush_queue = queue.Queue()
        core_lock = getattr(self, "_core_lock", None)
        if core_lock is None:
            core_lock = threading.RLock()
            self._core_lock = core_lock
        with core_lock:
            if self._is_core_fenced():
                return False
            if qa_stop is not None and qa_stop.is_set():
                return False
            accepting = getattr(self, "_core_accepting", True)
            handoff = allow_shutdown_handoff and getattr(self, "_core_shutdown_handoff", False)
            if not accepting and not handoff:
                return False
            wk = getattr(self, "_flush_worker", None)
            if wk is None or not wk.is_alive():
                self._flush_worker = threading.Thread(
                    target=self._flush_worker_loop,
                    name="v3-qa-flush",
                    daemon=True,
                )
                self._flush_worker.start()
        return True

    def _sweep_pending_qa_markers(
        self,
        *,
        max_enqueue: int | None = None,
        start_worker: bool = False,
        source: str = "redrive",
    ) -> bool:
        """Bounded O(n) scan of ``j/pending_qa`` to enqueue due markers.

        Returns True if any future-due retryable markers remain on disk.
        """
        qa_stop = getattr(self, "_qa_stop", None)
        if (
            self._is_core_fenced()
            or (qa_stop is not None and qa_stop.is_set())
            or not getattr(self, "_core_accepting", True)
        ):
            return False
        dirp = self._qa_pending_dir()
        if dirp is None or not dirp.exists():
            return False
        if max_enqueue is None:
            try:
                max_enqueue = int(getattr(self, "_qa_redrive_batch_limit", 50))
            except Exception:
                max_enqueue = 50
        files = sorted(dirp.glob("*.json"))
        seen: set[str] = set()
        now = time.time()
        scanned = 0
        enqueued = 0
        skipped_active = 0
        skipped_future = 0
        skipped_poisoned = 0
        revived = 0
        has_future_due = False

        for p in files:
            if (
                self._is_core_fenced()
                or (qa_stop is not None and qa_stop.is_set())
                or not getattr(self, "_core_accepting", True)
            ):
                break
            try:
                scanned += 1
                data = json.loads(p.read_text(encoding="utf-8"))
                session_id = str(data.get("session_id", ""))
                pending = data.get("pending")
                if not isinstance(pending, dict) or not pending.get("q"):
                    continue
                # P0-A: pre-fix durable markers have no a_event_ids; keep
                # them loadable (flush also reads it via .get()).
                pending.setdefault("a_event_ids", [])
                canonical_job_id = self._qa_job_id(session_id, pending)
                marker_job_id = str(data.get("job_id") or canonical_job_id)
                if canonical_job_id in seen or marker_job_id in seen:
                    continue
                if self._is_qa_job_active(canonical_job_id) or (
                    marker_job_id != canonical_job_id and self._is_qa_job_active(marker_job_id)
                ):
                    skipped_active += 1
                    continue
                if data.get("embedding_status") == "recovered":
                    continue
                attempts = int(data.get("embedding_attempts", 0) or 0)
                if attempts >= 3 or data.get("retryable") is False or data.get("embedding_status") == "poisoned":
                    if not self._revive_structural_marker(p, data):
                        skipped_poisoned += 1
                        if source == "recover":
                            logger.warning(
                                "QA embedding marker quarantined: %s class=%s",
                                p.name,
                                data.get("error_class"),
                            )
                        continue
                    revived += 1
                retry_at = data.get("embedding_next_retry_at")
                if retry_at is not None and float(retry_at) > now:
                    skipped_future += 1
                    has_future_due = True
                    continue
                if max_enqueue > 0 and enqueued >= max_enqueue:
                    break
                if (
                    self._is_core_fenced()
                    or (qa_stop is not None and qa_stop.is_set())
                    or not getattr(self, "_core_accepting", True)
                ):
                    break
                seen.add(canonical_job_id)
                seen.add(marker_job_id)
                if not self._try_mark_qa_job_active(canonical_job_id):
                    skipped_active += 1
                    continue
                q = getattr(self, "_flush_queue", None)
                if q is None:
                    q = queue.Queue()
                    self._flush_queue = q
                try:
                    q.put((session_id, pending))
                    enqueued += 1
                    logger.debug(
                        "QA %s enqueued marker: job_id=%s error_class=%s error_phase=%s",
                        source,
                        marker_job_id,
                        data.get("error_class"),
                        data.get("error_phase"),
                    )
                except Exception:
                    self._mark_qa_job_inactive(canonical_job_id)
            except Exception as e:
                logger.warning("QA %s skip %s: %s", source, p.name, _safe_err(e)[:80])

        if start_worker and (enqueued > 0 or has_future_due):
            self._ensure_flush_worker_started()

        if enqueued > 0 or revived > 0:
            logger.info(
                "QA %s sweep: scanned=%d enqueued=%d revived=%d future_due=%d active=%d poisoned=%d",
                source,
                scanned,
                enqueued,
                revived,
                skipped_future,
                skipped_active,
                skipped_poisoned,
            )
        elif skipped_future > 0 or skipped_poisoned > 0 or skipped_active > 0:
            logger.debug(
                "QA %s sweep: scanned=%d enqueued=0 future_due=%d active=%d poisoned=%d",
                source,
                scanned,
                skipped_future,
                skipped_active,
                skipped_poisoned,
            )
        return has_future_due

    def _recover_pending_qa(self) -> bool:
        try:
            limit = getattr(self, "_qa_redrive_batch_limit", 50)
            return self._sweep_pending_qa_markers(
                max_enqueue=limit,
                start_worker=True,
                source="recover",
            )
        except Exception:
            return False

    def _spill_all_pending_qa_to_durable(self):
        items: list = []
        try:
            contexts = getattr(self, "_session_contexts", None)
            if isinstance(contexts, dict):
                with self._qa_lock:
                    for sid, ctx in list(contexts.items()):
                        for _slot, pend in self._iter_context_pendings(ctx):
                            if pend and pend.get("q"):
                                items.append((sid, ctx, pend))
            else:
                pending_dict = getattr(self, "_pending_qa", {})
                items = [(sid, None, pending) for sid, pending in list(pending_dict.items()) if pending and pending.get("q")]
        except Exception:
            return items
        try:
            for sid, ctx, pending in items:
                try:
                    self._persist_qa_pending(sid, pending)
                except Exception:
                    pass
            # also spill any already-queued items that may not have durable yet (ensure each queued pending has file)
            q = getattr(self, "_flush_queue", None)
            if q is not None:
                try:
                    # queue.queue is deque under lock; iterate snapshot
                    with q.mutex:
                        queued = list(q.queue)
                    for sess, pend in queued:
                        try:
                            self._persist_qa_pending(sess, pend)
                        except Exception:
                            pass
                except Exception:
                    pass
        except Exception:
            pass
        return items

    def _is_core_fenced(self) -> bool:
        return bool(getattr(self, '_core_fenced', False) or getattr(self, '_core_closed', False))

    def shutdown(self, timeout: float | None = 1.0) -> None:
        """关闭 — bounded quiesce + durable handoff + fence (monotonic deadline)"""
        # Release this core's process-level scope binding (B02): a later core in
        # the same process (tests, multi-profile hosts) must not inherit it.
        _tokens = getattr(self, "_scope_tokens", None)
        if _tokens:
            self._scope_tokens = None
            try:
                from ._tool_scope import unbind_booted

                unbind_booted(_tokens)
            except Exception:  # noqa: BLE001
                pass
        # compatible: timeout default 1.0, legacy callers with no args still work
        if timeout is None:
            timeout = 1.0
        try:
            timeout = float(timeout)
        except Exception:
            timeout = 1.0
        if timeout < 0:
            timeout = 0.0
        deadline = time.monotonic() + timeout
        # 1. stop accepting
        with self._core_lock:
            if getattr(self, '_core_closed', False):
                return
            self._core_accepting = False
            self._core_generation += 1
        # 1b. stop topic refresher if legacy — bounded join with remaining deadline
        if getattr(self, "_runtime", None) is None:
            try:
                self._topic_refresher_stop.set()
            except Exception:
                pass
            try:
                t = getattr(self, "_topic_refresher_thread", None)
                if t is not None and t.is_alive() and t is not threading.current_thread():
                    remaining = max(0.0, deadline - time.monotonic())
                    # daemon refresher: bounded join, no unbounded wait
                    t.join(timeout=remaining if remaining > 0 else 0)
                    if t.is_alive():
                        logger.warning("V3Core shutdown bounded: topic refresher still alive after %.2fs, fenced (daemon)", timeout)
            except Exception:
                pass
        # 2. cancel timer
        try:
            if self._qa_flush_timer is not None:
                self._qa_flush_timer.cancel()
        except Exception:
            pass
        self._qa_flush_timer = None
        # 3. durably persist every open Context.pending_qa and already-submitted QA job
        try:
            self._spill_all_pending_qa_to_durable()
        except Exception as e:
            logger.warning("shutdown spill pending failed: %s", _safe_err(e))
        # 3b. shutdown handoff: dispatch normal q+a pending to existing worker bounded drain
        try:
            with self._core_lock:
                self._core_shutdown_handoff = True
            remaining = max(0.0, deadline - time.monotonic())
            self._flush_all_pending_qa(timeout=remaining)
        finally:
            with self._core_lock:
                self._core_shutdown_handoff = False
        # 4. stop / bounded join QA worker (prohibit q.join without deadline) — remaining deadline
        try:
            self._qa_stop.set()
        except Exception:
            pass
        worker = getattr(self, '_flush_worker', None)
        if worker is not None and worker.is_alive():
            try:
                remaining = max(0.0, deadline - time.monotonic())
                worker.join(timeout=remaining if remaining > 0 else 0)
            except Exception:
                pass
            if worker.is_alive():
                logger.warning("V3Core shutdown bounded: QA worker still alive after %.2fs, fenced", timeout)
            # bounded drain: empty queue without blocking, keep durable files for later recovery
            q = getattr(self, '_flush_queue', None)
            if q is not None:
                try:
                    while True:
                        try:
                            drained = q.get_nowait()
                        except queue.Empty:
                            break
                        try:
                            if isinstance(drained, tuple) and len(drained) == 2:
                                self._mark_qa_job_inactive(self._qa_job_id(drained[0], drained[1]))
                        except Exception:
                            pass
                        try:
                            q.task_done()
                        except Exception:
                            pass
                except Exception:
                    pass
        # set fenced after bounded join so late embedding returns cannot lease PG
        with self._core_lock:
            self._core_closed = True
            self._core_fenced = True
        # 5. bounded LiveBuffer shutdown — remaining deadline (allow final post_flush to signal Topic V2 worker)
        if self._live_buffer:
            try:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    self._live_buffer.shutdown(timeout=remaining if remaining > 0 else 0)
                except TypeError:
                    logger.warning("LiveBuffer shutdown skip: remaining=%.2fs no timeout support, bounded detach fenced", remaining)
            except Exception as e:
                logger.warning("LiveBuffer shutdown failed: %s", _safe_err(e))
        # 6. bounded Topic V2 background worker drain & shutdown — remaining deadline
        try:
            remaining = max(0.0, deadline - time.monotonic())
            if remaining > 0 and getattr(self, "_topic_v2_worker", None) is not None:
                self.wait_topic_v2_idle(timeout=min(remaining * 0.5, 0.5))
            remaining = max(0.0, deadline - time.monotonic())
            self._stop_topic_v2_worker(timeout=remaining)
        except Exception as e:
            logger.warning("Topic V2 worker shutdown failed: %s", _safe_err(e))
        # 7. bounded legacy E1 scheduler shutdown — remaining deadline
        if getattr(self, "_runtime", None) is None and self._e1_scheduler:
            try:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    self._e1_scheduler.shutdown(timeout=remaining if remaining > 0 else 0)
                except TypeError:
                    logger.warning("E1Scheduler shutdown skip: remaining=%.2fs no timeout support, bounded detach fenced", remaining)
            except TimeoutError as te:
                logger.warning("E1Scheduler shutdown timed out after remaining %.2fs: %s", remaining, _safe_err(te))
            except Exception:
                pass
            self._e1_scheduler = None
        if self._pg:
            try:
                self._pg.close()
            except Exception:
                pass
        logger.info("V3Core shutdown (bounded)")

    def _notify_topic_recall_invalidation(self) -> None:
        cache = getattr(self, "topic_recall_cache", None)
        invalidate = getattr(cache, "invalidate", None)
        if callable(invalidate):
            invalidate()
        self._identity_block = None
        self._identity_block_mtime = 0.0
        self._situation_overview = None
        self._situation_overview_mtime = 0.0

    def _record_derived_context_status(
        self,
        key: str,
        freshness: Any,
        *,
        rebuild_requested: bool = False,
    ) -> None:
        status_map = getattr(self, "_derived_context_status", None)
        if not isinstance(status_map, dict):
            status_map = {}
            self._derived_context_status = status_map
        status_map[key] = {
            "stale": bool(getattr(freshness, "stale", False)),
            "rebuild_needed": bool(getattr(freshness, "rebuild_needed", False)),
            "reasons": tuple(getattr(freshness, "reasons", ()) or ()),
            "degraded": bool(getattr(freshness, "degraded", False)),
            "degraded_reason": str(getattr(freshness, "degraded_reason", "") or ""),
            "rebuild_requested": bool(rebuild_requested),
        }

    def _request_derived_rebuild_async(
        self, *, reason: str, topic_id: str = "", coalesce: bool = True,
        wake_pending: bool = False,
    ) -> bool:
        from .derived_dependency import request_derived_rebuild

        # Wake is optional; a durable request survives a sleeping/absent host.
        try:
            base_path = self._get_base_path()
            enqueued = request_derived_rebuild(
                base_path, reason=reason, topic_id=topic_id, coalesce=coalesce,
            )
        except Exception as exc:
            logger.warning("derived rebuild request unavailable: %s", type(exc).__name__)
            return False
        if not enqueued and not wake_pending:
            return True  # already pending; do not wake again on every prompt
        sched = getattr(self, "_e1_scheduler", None)
        if sched is None:
            svc = getattr(self, "e1_service", None)
            if svc is not None:
                sched = getattr(svc, "scheduler", None)
        waker = getattr(sched, "wake_for_rebuild", None)
        thread = getattr(sched, "thread", None)
        if callable(waker) and (thread is None or thread.is_alive()):
            try:
                waker()
            except Exception as exc:
                logger.debug("derived rebuild wake skipped: %s", type(exc).__name__)
        return True

    def get_status_report(self) -> str:
        """全量状态报告（含调度器状态）"""
        from .config_model import format_status
        sched_status = ""
        if self._e1_scheduler:
            sched_status = self._e1_scheduler.status
        else:
            service = self.e1_service
            if service is not None:
                sched_status = getattr(service, "status", "")
        return format_status(self._config, scheduler_status=sched_status, compression_status="")

    def _flush_completed_pending_qa(self, session_id: str) -> None:
        """Flush one session's completed QA without discarding an open question -- durable submit."""
        if not session_id:
            return
        if self._is_core_fenced():
            return
        if not getattr(self, '_core_accepting', True) and not getattr(self, '_core_shutdown_handoff', False):
            return
        context = self.get_session_context(session_id, create=False)
        if context is None:
            return
        with self._qa_lock:
            candidates = [
                (slot, pend)
                for slot, pend in self._iter_context_pendings(context)
                if pend and pend.get("q") and pend.get("a")
            ]
        if not candidates:
            return
        for slot, pending in candidates:
            success = False
            try:
                # durable submit, not synchronous remote LLM -- bool-gated, failure not clear pending
                success = bool(self._submit_flush(session_id, pending))
                if not success:
                    # truthful handoff failed without exception -- try exact per-job fallback
                    try:
                        fb = self._persist_qa_pending(session_id, pending)
                        if fb is not None and Path(fb).exists():
                            success = True
                    except Exception:
                        success = False
            except Exception as e:
                logger.warning("_flush_completed_pending_qa submit failed: %s", _safe_err(e))
                # try exact per-job fallback before deciding to preserve
                try:
                    fb = self._persist_qa_pending(session_id, pending)
                    if fb is not None and Path(fb).exists():
                        success = True
                    else:
                        # keep marker visible via spill fallback — do not clear context
                        success = False
                except Exception:
                    success = False
            finally:
                if success and context is not None:
                    with self._qa_lock:
                        if self._get_context_pending(context, slot) is pending:
                            self._set_context_pending(context, slot, None)
                # if not success, preserve pending for next spill/retry (no silent loss)

    def switch_session(self, session_id: str, *,
                       parent_session_id: str = "",
                       reset: bool = False,
                       rewound: bool = False) -> None:
        """session 切换时刷新内部状态

        on_session_switch 驱动: 重建 live_buffer (flush 旧的), reset=True 时也清身份缓存.
        已完成 q+a 在切换时 flush；未完成 open-q 留在各自 SessionContext，
        由 shutdown/watchdog 的全量 flush 兜底。
        """
        # Keep unfinished q in its own Context so an interleaved session can resume it.
        old_session_id = getattr(self, "_active_session_id", "") or ""
        if old_session_id and old_session_id != session_id:
            old_context = self.get_session_context(old_session_id, create=False)
            if old_context is not None:
                old_context.summary_lifecycle["state"] = "suspended"
            try:
                self._flush_completed_pending_qa(old_session_id)
            except Exception as e:
                logger.warning("switch_session completed pending flush 失败: %s", _safe_err(e))
        # flush 旧 live buffer (对应 old session)
        if self._live_buffer:
            self._live_buffer.shutdown()
            self._live_buffer = None
        # 如果 reset=True, 清理身份缓存让新 session 重新压缩印
        if reset:
            self.reset_injector(session_id=session_id)
            self._identity_block = None
            self._identity_block_mtime = 0.0
            # 手帐机制 C: 同时清态势总览缓存
            self._situation_overview = None
            self._situation_overview_mtime = 0.0
        # 更新 profile (如果 session_id 变了)
        # ⚠️ 注意：不改 self._profile！profile 是部署配置名（如 "default"），
        #   session_id 是对话标识，两者不同。Runtime-backed Core 保留其
        #   effective_config snapshot；只有 legacy (无 pg_pool) facade 才在
        #   session switch 时按历史语义懒加载默认配置。
        if session_id and session_id != self._profile:
            # A Runtime-backed Core belongs to one frozen generation.  Session
            # changes reset facade caches, never reload the generation config.
            # 不清 _config（保留 generation snapshot，不因 session 切换重载）。
            self._store = None
            # bounded drain old QA queue before closing old _pg；未排空保留旧 _pg
            old_pg = self._pg
            if old_pg is not None:
                try:
                    self._drain_flush_queue(timeout=0.5)
                except Exception:
                    pass
                drained = True
                try:
                    q = getattr(self, "_flush_queue", None)
                    if q is not None:
                        try:
                            unfinished = int(getattr(q, "unfinished_tasks", 0))
                        except Exception:
                            unfinished = 0
                        try:
                            is_empty = q.empty()
                        except Exception:
                            is_empty = (unfinished == 0)
                        if unfinished != 0 or not is_empty:
                            drained = False
                        if drained:
                            try:
                                if q.qsize() != 0:
                                    drained = False
                            except Exception:
                                pass
                except Exception:
                    drained = True
                if drained:
                    try:
                        old_pg.close()
                    except Exception as _pg_close_err:
                        logger.warning("switch_session 关闭旧 PG 失败 (继续切换): %s",
                                       _safe_err(_pg_close_err))
                    self._pg = None
                else:
                    logger.warning("switch_session queue not drained (unfinished), retain old _pg")
                    # retain old_pg: do not clear reference
                    pass
            else:
                self._pg = None
            self._moc = None
        if session_id:
            self._active_session_id = session_id
            new_context = self.get_session_context(session_id)
            if new_context is not None:
                new_context.summary_lifecycle["state"] = "active"
                if parent_session_id:
                    new_context.parent_session_id = str(parent_session_id)
        logger.info("V3Core.switch_session → %s (parent=%s, reset=%s, rewound=%s)",
                     session_id, parent_session_id, reset, rewound)

    def get_high_signal_snippets(self, messages) -> str:
        """从即将压缩的消息中提取高信号片段

        on_pre_compress 驱动: 扫最后 20 条 user/assistant 消息中的关键内容.
        返回空字符串 = 无贡献 (MemoryManager 会忽略).
        """
        if not messages:
            return ""
        snippets = []
        # 从尾往前取最近 20 条消息
        for msg in (messages or [])[-20:]:
            role = msg.get("role", "")
            content = str(msg.get("content", "") or "")
            if not content:
                continue
            # 只取有价值的内容: 长 user 消息, 或含关键字的 assistant 响应
            if role == "user" and len(content) > 50:
                snippets.append(f"[User]: {content[:200]}")
            elif role == "assistant" and any(k in content for k in ("决策", "结论", "修复", "方案", "根因", "原因")):
                snippets.append(f"[Assistant]: {content[:200]}")
        return "\n\n".join(snippets[-5:]) if snippets else ""

    def offload_messages(self, session_id: str, messages: list) -> str:
        """on_pre_compress 驱动: 把大工具输出外置到 refs/

        遍历 messages 列表, 把 role=="tool" 且 content > 5KB 的消息摘要化,
        完整原文写到 {v3_data_root}/refs/{session_id}/{turn_index}.txt.
        原地修改 messages 中的 content.

        返回
        ----
        str: JSON 格式压缩报告 — `json.dumps({"offloaded": N, "saved_chars": M})`.
        Hermes 的 on_pre_compress hook 拿到这个字符串后会作为高信号片段注入.
        """
        try:
            refs_root = Path(self.get_v3_data_root())
            offloaded, saved = ToolLogOffloader.offload_tool_logs(
                messages, session_id=session_id, refs_root=refs_root,
            )
        except Exception as e:
            logger.warning("offload_messages 失败: %s", _safe_err(e))
            return json.dumps({"offloaded": 0, "saved_chars": 0})

        return json.dumps({"offloaded": offloaded, "saved_chars": saved})

    # ── Phase 3B: Session Checkpoints & Cognitive Recall Loop (CRL) ────────

    def _checkpoint_state_dir(self) -> Path:
        try:
            from .config import _resolve_data_dir

            return Path(_resolve_data_dir(self._config))
        except Exception:
            return Path(self.get_v3_data_root())

    def _checkpoint_pg_target(self):
        return getattr(self, "_pg_pool", None) or getattr(self, "_pg", None)

    def save_session_checkpoint(
        self,
        session_id: str,
        *,
        messages: list | None = None,
        checkpoint: dict[str, Any] | None = None,
        parent_session_id: str = "",
        host: str = "legacy",
        trigger: str = "manual",
        **fields,
    ) -> dict[str, Any]:
        """Extract or construct a SessionCheckpoint and persist it durably."""
        from .anti_echo import (
            CHECKPOINT_LIST_FIELDS,
            CHECKPOINT_TEXT_FIELDS,
            ERR_ECHO_RECAPTURE_REJECTED,
            sanitize_checkpoint_fields,
            sanitize_checkpoint_messages,
        )
        from .session_checkpoint import (
            SessionCheckpoint,
            extract_checkpoint_from_messages,
            save_checkpoint,
        )

        sid = str(session_id or getattr(self, "_active_session_id", "") or "").strip()
        if not sid:
            return {"success": False, "error": "session_id 不能为空"}
        ctx = self.get_session_context(sid, create=True)
        eff_parent = str(parent_session_id or getattr(ctx, "parent_session_id", "") or "").strip()

        had_msg_echo = False
        msg_provided_count = 0
        clean_messages = messages
        if messages is not None:
            clean_messages, had_msg_echo, msg_provided_count, _ = sanitize_checkpoint_messages(messages)

        if isinstance(checkpoint, SessionCheckpoint):
            cp = checkpoint
        elif isinstance(checkpoint, dict):
            payload = dict(checkpoint)
            payload.setdefault("session_id", sid)
            payload.setdefault("parent_session_id", eff_parent)
            payload.setdefault("host", host)
            payload.setdefault("trigger", trigger)
            cp = SessionCheckpoint.from_dict(payload)
        elif clean_messages is not None:
            cp = extract_checkpoint_from_messages(
                sid,
                clean_messages,
                parent_session_id=eff_parent,
                host=host,
                trigger=trigger,
            )
            for k in ("goal", "summary", "decisions", "completed_steps",
                      "open_questions", "next_steps", "active_entities", "evidence_refs",
                      "agent_id", "project_id", "scope"):
                if k in fields and fields[k] is not None:
                    setattr(cp, k, fields[k])
        else:
            payload = {
                "session_id": sid,
                "parent_session_id": eff_parent,
                "host": host,
                "trigger": trigger,
                "turn_count": int(getattr(ctx, "turn", 0) or 0),
                "message_count": int(getattr(ctx, "msg_counter", 0) or 0),
            }
            payload.update({k: v for k, v in fields.items() if v is not None})
            cp = SessionCheckpoint.from_dict(payload)

        cp_fields_raw = {
            k: getattr(cp, k)
            for k in (*CHECKPOINT_TEXT_FIELDS, *CHECKPOINT_LIST_FIELDS)
        }
        cp_fields_clean, had_field_echo, field_provided_count, remaining_nonempty = sanitize_checkpoint_fields(
            cp_fields_raw
        )
        for k, v in cp_fields_clean.items():
            setattr(cp, k, v)

        had_any_echo = had_msg_echo or had_field_echo
        provided_any = (msg_provided_count + field_provided_count) > 0
        if had_any_echo and provided_any and not remaining_nonempty:
            return {
                "success": False,
                "error_code": ERR_ECHO_RECAPTURE_REJECTED,
                "code": ERR_ECHO_RECAPTURE_REJECTED,
                "error": "checkpoint save contained only recalled-memory anti-echo envelope or adapter banner text",
            }

        try:
            _cp_cfg = ReadContext.from_config(getattr(self, "_config", None), session_id=sid)
            if _cp_cfg.project_id and not cp.project_id:
                cp.project_id = _cp_cfg.project_id
            if _cp_cfg.agent_id and not cp.agent_id:
                cp.agent_id = _cp_cfg.agent_id
        except Exception:
            pass

        res = save_checkpoint(
            cp,
            pg=self._checkpoint_pg_target(),
            state_dir=self._checkpoint_state_dir(),
        )
        if had_any_echo and isinstance(res, dict) and res.get("success", True):
            warns = list(res.get("warnings") or [])
            if "stripped_recalled_memory_envelope" not in warns:
                warns.append("stripped_recalled_memory_envelope")
            res = {**res, "warnings": warns}
        if res.get("success") and ctx is not None:
            ctx.checkpoint_count = int(getattr(ctx, "checkpoint_count", 0) or 0) + 1
        return res

    def get_latest_session_checkpoint(
        self,
        session_id: str,
        *,
        parent_session_id: str = "",
        include_parent: bool = True,
        project_id: str = "",
        agent_id: str = "",
        deadline: Any = None,
    ) -> dict[str, Any] | None:
        from .memory_scope import enforce_read_scope
        from .session_checkpoint import load_latest_checkpoint

        bound = coerce_deadline(deadline)
        if bound is not None:
            bound.check(context="get_latest_session_checkpoint")
        sid = str(session_id or getattr(self, "_active_session_id", "") or "").strip()
        if not sid:
            return None
        ctx = self.get_session_context(sid, create=False)
        eff_parent = str(parent_session_id or (getattr(ctx, "parent_session_id", "") if ctx else "") or "").strip()
        resolved = enforce_read_scope(
            getattr(self, "_config", None),
            session_id=sid,
            project_id=project_id,
            agent_id=agent_id,
        )
        cp = load_latest_checkpoint(
            sid,
            pg=self._checkpoint_pg_target(),
            state_dir=self._checkpoint_state_dir(),
            parent_session_id=eff_parent,
            include_parent=include_parent,
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
            deadline=bound,
        )
        return cp.to_dict() if cp is not None else None

    def get_task_handoff(
        self,
        task_id: str = "",
        *,
        session_id: str = "",
        parent_session_id: str = "",
        read_context=None,
        text_candidates=(),
    ) -> dict[str, Any]:
        """Assemble a scoped M4 task handoff packet from task events, checkpoints, and reliable evidence."""
        from .memory_scope import ReadContext
        from .task_handoff import build_task_handoff_from_store

        sid = str(session_id or getattr(self, "_active_session_id", "") or "").strip()
        ctx = self.get_session_context(sid, create=False) if sid else None
        eff_parent = str(parent_session_id or (getattr(ctx, "parent_session_id", "") if ctx else "") or "").strip()
        eff_reader = read_context or ReadContext.from_config(
            getattr(self, "_config", None), session_id=sid
        )
        packet = build_task_handoff_from_store(
            self._checkpoint_pg_target(),
            task_id=str(task_id or "").strip(),
            session_id=sid,
            parent_session_id=eff_parent,
            read_context=eff_reader,
            state_dir=self._checkpoint_state_dir(),
            text_candidates=text_candidates,
        )
        return {
            "success": True,
            "handoff": packet.to_dict(),
            "block": packet.format_handoff_block(),
        }

    def list_session_checkpoints(
        self,
        session_id: str = "",
        *,
        limit: int = 5,
        all_sessions: bool = False,
        project_id: str = "",
        agent_id: str = "",
        scope: str = "",
    ) -> list[dict[str, Any]]:
        from .memory_scope import enforce_read_scope
        from .session_checkpoint import list_checkpoints

        raw_sid = str(session_id or "").strip()
        if all_sessions or raw_sid == "*":
            sid = "*"
        else:
            sid = str(raw_sid or getattr(self, "_active_session_id", "") or "").strip()
            if not sid:
                return []
        resolved = enforce_read_scope(
            getattr(self, "_config", None),
            session_id=sid,
            project_id=project_id,
            agent_id=agent_id,
        )
        cps = list_checkpoints(
            sid,
            pg=self._checkpoint_pg_target(),
            state_dir=self._checkpoint_state_dir(),
            limit=limit,
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
            scope=scope,
        )
        return [c.to_dict() for c in cps]

    def delete_session_checkpoint(
        self,
        checkpoint_id: str,
        *,
        session_id: str = "",
        project_id: str = "",
        agent_id: str = "",
    ) -> dict[str, Any]:
        from .memory_scope import enforce_read_scope
        from .session_checkpoint import delete_checkpoint

        resolved = enforce_read_scope(
            getattr(self, "_config", None),
            session_id=session_id,
            project_id=project_id,
            agent_id=agent_id,
        )
        return delete_checkpoint(
            checkpoint_id,
            session_id=session_id,
            pg=self._checkpoint_pg_target(),
            state_dir=self._checkpoint_state_dir(),
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
        )

    def prune_session_checkpoints(
        self,
        *,
        session_id: str = "",
        keep_last_n: int | None = 5,
        max_age_days: int | None = None,
        dry_run: bool = True,
        project_id: str = "",
        agent_id: str = "",
    ) -> dict[str, Any]:
        from .memory_scope import enforce_read_scope
        from .session_checkpoint import prune_checkpoints

        resolved = enforce_read_scope(
            getattr(self, "_config", None),
            session_id=session_id,
            project_id=project_id,
            agent_id=agent_id,
        )
        return prune_checkpoints(
            session_id=session_id,
            keep_last_n=keep_last_n,
            max_age_days=max_age_days,
            dry_run=dry_run,
            pg=self._checkpoint_pg_target(),
            state_dir=self._checkpoint_state_dir(),
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
        )

    def _resolve_crl_session_key(self, session_id: str = "") -> tuple[str, str]:
        sid = str(session_id or getattr(self, "_active_session_id", "") or "").strip()
        return sid, (sid or "__default__")

    def evaluate_crl_event(
        self,
        event: Any,
        *,
        session_id: str = "",
        turn_id: str | None = None,
        budget_s: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate a CognitiveEvent against bounded CRL policy (fail-open)."""
        from .crl import (
            CognitiveEvent,
            CognitiveRecallLoop,
            V3CoreMemoryRetriever,
            get_crl_telemetry,
            new_crl_state,
            policy_from_config,
        )

        sid, _ = self._resolve_crl_session_key(session_id)
        if isinstance(event, dict):
            ev = CognitiveEvent(
                event_type=str(event.get("event_type") or ""),
                query=str(event.get("query") or ""),
                session_id=str(event.get("session_id") or sid),
                turn_id=str(turn_id if turn_id is not None else (event.get("turn_id") or "")),
                event_id=str(event.get("event_id") or ""),
                source=str(event.get("source") or ""),
                metadata=dict(event.get("metadata") or {}),
            )
        else:
            ev = event
            if sid and not ev.session_id:
                ev.session_id = sid
            if turn_id is not None and not ev.turn_id:
                ev.turn_id = str(turn_id)

        ctx_key = str(ev.session_id or sid or "__default__").strip() or "__default__"
        ctx = self.get_session_context(ctx_key, create=True)
        state = getattr(ctx, "crl_state", None)
        if not isinstance(state, dict) or "stats" not in state:
            state = new_crl_state()
            ctx.crl_state = state
        policy = policy_from_config(self.config)
        if budget_s is not None:
            policy.budget_seconds = max(0.05, float(budget_s))
        loop = CognitiveRecallLoop(V3CoreMemoryRetriever(self), policy=policy)
        decision = loop.evaluate(ev, state=state)
        ctx.crl_state = state
        try:
            get_crl_telemetry().record(decision)
        except Exception:
            pass
        return decision.to_dict()

    def observe_tool_result(
        self,
        tool_name: str,
        tool_output: str,
        *,
        session_id: str = "",
        turn_id: str | None = None,
        is_error: bool = False,
        context_hint: str = "",
        budget_s: float | None = None,
    ) -> dict[str, Any]:
        """Detect cognitive events from a tool result and evaluate CRL (fail-open)."""
        from .crl import detect_from_tool_observation

        sid, _ = self._resolve_crl_session_key(session_id)
        events = detect_from_tool_observation(
            tool_name,
            tool_output,
            is_error=is_error,
            context_hint=context_hint,
            session_id=sid,
            turn_id=str(turn_id or ""),
        )
        if not events:
            return {
                "triggered": False,
                "reason": "no_cognitive_event",
                "event_type": "",
                "event_id": "",
                "query": "",
                "items": [],
                "item_count": 0,
                "block": "",
                "elapsed_ms": 0.0,
                "bypassed_limits": False,
            }
        return self.evaluate_crl_event(
            events[0], session_id=sid, turn_id=turn_id, budget_s=budget_s
        )

    def get_crl_status(self, session_id: str = "") -> dict[str, Any]:
        from .crl import new_crl_state, policy_from_config

        sid, ctx_key = self._resolve_crl_session_key(session_id)
        ctx = self.get_session_context(ctx_key, create=False)
        raw_st = getattr(ctx, "crl_state", None)
        st = raw_st if isinstance(raw_st, dict) else new_crl_state()
        stats = dict(st.get("stats") or {})
        stats["would_trigger"] = int(stats.get("would_trigger", 0))
        stats["skipped_by_reason"] = dict(stats.get("skipped_by_reason") or {})
        pol = policy_from_config(self.config)
        return {
            "success": True,
            "session_id": sid,
            "enabled": pol.enabled,
            "mode": pol.mode,
            "shadow_only": pol.shadow_only,
            "max_auto_recalls_per_turn": pol.max_auto_recalls_per_turn,
            "cooldown_seconds": pol.cooldown_seconds,
            "budget_seconds": pol.budget_seconds,
            "fast_lane": pol.fast_lane,
            "turn_id": st.get("turn_id", ""),
            "auto_recalls_in_turn": int(st.get("auto_recalls_in_turn", 0)),
            "seen_event_count": len(st.get("seen_event_ids") or []),
            "injected_fingerprint_count": len(st.get("injected_fingerprints") or []),
            "shadow_event_count": len(st.get("shadow_events") or []),
            "stats": stats,
        }

    def on_session_end(self, session_id: str, messages: list | None = None,
                       state_db_path: str | None = None) -> None:
        """从 PG 消息生成 session 摘要；PG 不可用时回退到 j/ 路径。"""
        from . import session_summary

        def fallback() -> None:
            try:
                if self._pg_pool is not None:
                    session_summary.on_session_end_handler(
                        session_id, messages=messages, state_db_path=state_db_path,
                        pool=self._pg_pool,
                    )
                else:
                    session_summary.on_session_end_handler(
                        session_id, messages=messages, state_db_path=state_db_path,
                    )
            except Exception as e:
                logger.warning("session_summary fallback 失败: %s", _safe_err(e))

        if not session_id:
            logger.warning("on_session_end 跳过空 session_id")
            return

        try:
            pg = self._pg or self.pg
            with _lease_pg_store(pg) as conn:
                if not conn:
                    logger.warning("on_session_end PG 不可用，回退 j/ 摘要路径")
                    fallback()
                    return

                cur = conn.cursor()
                session_pattern = f"%{session_id}%"

                # 当前 topics 映射：insert_card(category) 写入 note_ref，source_id 写入 topic_id。
                cur.execute(
                    "SELECT 1 FROM topics "
                    "WHERE note_ref = %s AND topic_id LIKE %s "
                    "AND COALESCE(status, 'active') NOT IN ('archived', 'deleted') LIMIT 1",
                    ("session_summary", session_pattern),
                )
                if cur.fetchone():
                    logger.debug("session %s 已有摘要，跳过", session_id)
                    return

                # PG 是摘要主数据源；2026-08-08 融合：v3_messages 已归档，改查 conversation_stream（按 session_id）
                try:
                    cur.execute(
                        "SELECT content, role, timestamp FROM conversation_stream "
                        "WHERE session_id = %s AND role IN ('user','assistant') "
                        "ORDER BY timestamp",
                        (session_id,),
                    )
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    cur = conn.cursor()
                    cur.execute(
                        "SELECT content, role, timestamp FROM conversation_stream "
                        "WHERE session_id = %s ORDER BY timestamp",
                        (session_id,),
                    )
                pg_rows = cur.fetchall()
        except Exception as e:
            logger.warning("on_session_end PG 查询失败，回退 j/ 摘要路径: %s", _safe_err(e))
            fallback()
            return

        # 容错: 部分驱动/mock 下 fetchall() 可能返回 None, 视作空集走 fallback。
        if not pg_rows and not messages:
            logger.info("session %s PG 无完整轮次且无内存消息，回退 j/ 摘要路径", session_id)
            fallback()
            return
        source_messages = [
            {"content": row[0], "role": row[1]}
            for row in (pg_rows or [])
        ]
        # 兼容 hook 尚未把消息 flush 到 PG 的情况，但 PG 查询本身始终优先。
        if not source_messages and messages:
            source_messages = messages

        dialogue: list[str] = []
        user_count = assistant_count = 0
        for message in source_messages:
            role = str(message.get("role", "") or "").lower()
            if role not in ("user", "assistant"):
                continue
            content = message.get("content", "")
            if isinstance(content, (dict, list)):
                content = json.dumps(content, ensure_ascii=False)
            content = str(content or "").strip()
            if not content:
                continue
            if role == "user":
                user_count += 1
                label = "用户"
            else:
                assistant_count += 1
                label = "助手"
            dialogue.append(f"[{label}]: {content}")

        turn_count = min(user_count, assistant_count)
        if turn_count < 3:
            logger.info("session %s 完整轮次不足 3，回退 j/ 摘要路径", session_id)
            fallback()
            return

        try:
            llm = LLMClient(self.config)
            # prompts.session_summary 可在 config.yaml 覆盖；缺失则走 SESSION_PROMPT 默认
            system_prompt = _resolve_prompt(self.config, "session_summary", session_summary.SESSION_PROMPT)
            result = llm.chat(
                system=system_prompt,
                messages=[{
                    "role": "user",
                    "content": "【对话原文】\n" + "\n\n".join(dialogue),
                }],
                temperature=0.3,
            )
            result = str(result or "").strip()
            if len(result) < 50:
                logger.warning("on_session_end LLM 输出过短: %d chars", len(result))
                return

            def section(name: str) -> str:
                match = re.search(
                    rf"##\s*{re.escape(name)}\s*\n([\s\S]*?)(?=\n##\s|\Z)", result,
                )
                return match.group(1).strip() if match else ""

            title_section = section("标题")
            title = title_section.splitlines()[0].strip()[:40] if title_section else ""
            summary_text = section("叙事摘要") or result
            decisions = [
                line.lstrip("-• ").strip()
                for line in section("关键决策").splitlines()
                if line.lstrip().startswith(("-", "•"))
            ]
            topics = [
                line.lstrip("-• ").strip()
                for line in section("待办").splitlines()
                if line.lstrip().startswith(("-", "•"))
            ]
            body = json.dumps({
                "summary": summary_text,
                "key_decisions": decisions,
                "key_topics": topics,
                "turn_count": turn_count,
            }, ensure_ascii=False)
            pg.insert_card(
                f"session_summary/{session_id}",
                title or f"Session {session_id}",
                body,
                "session_summary",
                tags=["auto", "session_summary"],
                on_topics_commit=self._notify_topic_recall_invalidation,
            )
            logger.info("已写入 PG session_summary: %s", session_id)
        except Exception as e:
            logger.warning("on_session_end 摘要生成或写入失败: %s", _safe_err(e))

    @staticmethod
    def get_v3_data_root() -> str:
        """返回 v3-core 数据根目录 (HERMES_HOME 外路径)

        backup_paths 驱动: 让 hermes backup 能包含 v3 数据.
        """
        try:
            from .config import resolve_config, _resolve_prompt
            cfg = resolve_config()
            base = _extract_base_path(cfg)
            if base:
                return str(base)
        except Exception:
            pass
        return str(Path.home() / ".v3-core" / "profiles" / "default")

    def append_journal(self, text: str) -> None:
        """向迹层追加一条记录

        on_delegation 驱动: 子代理协作记录.
        """
        try:
            from datetime import datetime as dt
            from pathlib import Path
            now = dt.now()
            base = self._get_base_path()
            j_dir = base / "j" / f"journal_{now.strftime('%Y%m%d')}"
            j_dir.mkdir(parents=True, exist_ok=True)
            entry = f"---\ncreated_at: {now.isoformat()}\nsource: v3core.append_journal\n---\n\n{text}\n"
            (j_dir / f"{now.strftime('%H%M%S')}_{int(now.timestamp())}.md").write_text(entry, encoding="utf-8")
        except Exception as e:
            logger.warning("append_journal 失败: %s", _safe_err(e))

    # ── 身份核心 ──
    # 身份块由 E1 每天写印时一并生成；实时注入路径只读现成文件。
    # 文件缺失时才退化为最新印原文截断，保证旧数据/首次升级仍可用。
    _IDENTITY_BLOCK_MAX_LEN = 500

    def _compress_yin_to_identity(self) -> str:
        """DEPRECATED: 旧身份注入路径，已被 MemoryInjector 替代。
        保留作向后兼容，新代码请调用 build_memory_context('')。

        身份块由 E1 每天写时生成（identity_block.md），本方法纯读；
        文件缺失时截断最新印兜底 —— 但**兜底也必须通过输出契约校验**。

        P0 (2026-09-21): ``identity_block.md`` 与 ``situation_overview.md`` 是同一
        缺陷类的两个注入面（同一写路径、同一 provider、同样被逐字注入每个新
        session）。读侧与写侧共用
        ``generated_context_contract.validate_identity_block`` 做**同一份**校验 ——
        校验在内容被返回（即将注入）之前进行。

        fail-closed 语义：
          * 校验失败 → 返回 ""，绝不返回原文；
          * mtime 缓存只可能持有**通过校验**的值；
          * 磁盘上是"更新但非法"的文件 → 返回 ""，绝不回退到更旧的缓存块；
          * 读异常不再无条件回退缓存 —— 缓存值必须在**本次调用**同样通过校验
            才允许返回；
          * 缺文件的 legacy 印截断兜底走同一个校验器：兜底不得绕过注入边界。
        """
        base_path = self._get_base_path()
        identity_path = base_path / "identity_block.md"

        # 正常路径只读 E1 生成的身份块；mtime 变化时刷新进程内缓存。
        pg_handle = getattr(self, "_pg_pool", None) or getattr(self, "_pg", None)
        if identity_path.exists():
            try:
                identity_mtime = identity_path.stat().st_mtime
                raw_disk = identity_path.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
                if pg_handle is not None and raw_disk:
                    from .derived_dependency import check_artifact_freshness, content_sha256

                    freshness = check_artifact_freshness(
                        pg_handle,
                        base_path,
                        "identity_block",
                        content_sha256_hex=content_sha256(raw_disk),
                        file_mtime=identity_mtime,
                    )
                    if freshness.stale:
                        self._identity_block = None
                        self._identity_block_mtime = 0.0
                        requested = self._request_derived_rebuild_async(
                            reason=",".join(freshness.reasons) or "stale_identity_block"
                        )
                        self._record_derived_context_status(
                            "identity_block", freshness, rebuild_requested=requested
                        )
                        logger.warning(
                            "身份核心依赖已失效，暂停注入并请求重算 (来源=%s, reasons=%s)",
                            identity_path.name,
                            ",".join(freshness.reasons),
                        )
                        return ""
                    self._record_derived_context_status("identity_block", freshness)
                if (
                    self._identity_block is not None
                    and identity_mtime <= self._identity_block_mtime
                ):
                    # 缓存只可能持有通过校验的成品（见下方写入缓存的唯一位置）。
                    return self._identity_block

                block = raw_disk
                if not block:
                    return ""

                # ── 输出契约闸门（读/注入侧，P0 2026-09-21）──
                # 校验失败 → ""，绝不注入原文；也绝不回退到更旧的缓存块。
                try:
                    validated = validate_identity_block(block)
                except GeneratedContextError as _contract_e:
                    logger.warning(
                        "身份核心未通过输出契约，已拒绝注入 (来源=%s, reason=%s, "
                        "chars=%d, detail=%s)",
                        identity_path.name, _contract_e.reason, len(block),
                        _contract_e.detail,
                    )
                    return ""

                self._identity_block = validated
                self._identity_block_mtime = identity_mtime
                logger.info("身份核心已读取 (来源=%s)", identity_path.name)
                return validated
            except Exception as e:
                logger.warning("身份块读取失败: %s", _safe_err(e))
                return self._validated_identity_cache()

        # 文件缺失：缓存若已存在，也必须在**本次调用**通过校验才允许返回。
        if self._identity_block is not None:
            return self._validated_identity_cache()

        logger.warning("E1 未生成身份块，用截断兜底")
        y_dir = base_path / "y"
        if not y_dir.exists():
            return ""

        try:
            yin_files = sorted(
                y_dir.glob("y_*.md"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not yin_files:
                return ""

            latest = yin_files[0]
            text = latest.read_text(encoding="utf-8", errors="replace")
            if pg_handle is not None and text.strip():
                try:
                    from datetime import datetime, timezone
                    from . import derived_invalidation as _di
                    from .yin_revisions import filter_recalled

                    yin_mtime = datetime.fromtimestamp(
                        latest.stat().st_mtime, tz=timezone.utc
                    )
                    with _di._lease(pg_handle) as _yconn:
                        filtered = filter_recalled(
                            _yconn, [{"content": text, "created_at": yin_mtime}]
                        )
                    if not filtered:
                        return ""
                    text = str(filtered[0].get("content") or "")
                except Exception as _yfilt_e:
                    logger.debug("身份核心 legacy 印过滤跳过: %s", _safe_err(_yfilt_e)[:100])
            # 优先从"我是谁"段落开始截取。
            match = re.search(r'(?:^|\n)\s*#+\s*我是谁[\s\S]*', text)
            block = match.group(0) if match else text
            if len(block) > self._IDENTITY_BLOCK_MAX_LEN:
                cut = block[:self._IDENTITY_BLOCK_MAX_LEN]
                boundary = max(cut.rfind('\n'), cut.rfind('。'))
                if boundary >= self._IDENTITY_BLOCK_MAX_LEN * 0.6:
                    cut = cut[:boundary + 1]
                block = cut.rstrip() + "\n（截断自印原文，500 字以内）"

            # ── 兜底也必须过同一道闸门（P0 2026-09-21）──
            # 缺文件不等于可以绕过注入边界：截断自印原文同样是"将被逐字注入"
            # 的内容，校验不通过就返回 ""（宁可不注入，也不注入未校验内容）。
            try:
                block = validate_identity_block(block)
            except GeneratedContextError as _fallback_e:
                logger.warning(
                    "身份核心兜底（截断自印原文）未通过输出契约，拒绝注入 "
                    "(来源=%s, reason=%s, chars=%d, detail=%s)",
                    latest.name, _fallback_e.reason, len(block), _fallback_e.detail,
                )
                return ""

            self._identity_block = block
            self._identity_block_mtime = 0.0
            logger.info("身份核心使用截断兜底 (%d 字, 来源=%s)", len(block), latest.name)
            return block
        except Exception as e:
            logger.warning("身份核心截断兜底失败: %s", _safe_err(e))
            return self._validated_identity_cache()

    def _validated_identity_cache(self) -> str:
        """退化路径：缓存值必须在**本次调用**通过校验才允许返回。

        不允许把"读到坏东西"降级成"继续用可能也是坏的东西" —— 缓存校验失败即
        清空缓存并返回 ""（fail-closed）。
        """
        cached = self._identity_block
        if cached:
            try:
                validate_identity_block(cached)
                return cached
            except Exception:
                self._identity_block = None
                self._identity_block_mtime = 0.0
        return ""

    # ── 系统态势总览（手帐机制 C） ──
    # 态势总览由 E1 写印后顺带生成（situation_overview.md），本方法纯读。
    # 与身份块同模式：mtime 变化时刷新缓存；文件缺失则返回空串（不注入，静默）。
    # 注入格式: "## 系统态势\n{content}" — 与身份块的"## 我是谁"段平级。
    def _read_situation_overview(self) -> str:
        """读取 E1 生成的系统态势总览（手帐机制 C：prefetch 固定注入）

        P0 (2026-09-21): 该产物被逐字注入每个新 session，所以读侧与写侧共用
        ``generated_context_contract.validate_situation_overview`` 做**同一份**
        校验 —— 校验在加 ``## 系统态势`` 前缀**之前**进行。

        fail-closed 语义：
          * 校验失败 → 返回 ""，绝不返回原文；
          * mtime 缓存只可能持有**通过校验**的值；
          * 读异常不再无条件回退缓存 —— 缓存值必须在**本次调用**同样通过校验
            才允许返回；
          * 磁盘上是"更新但非法"的文件 → 返回 ""，绝不回退到更旧的缓存块。

        Returns:
            "## 系统态势\n{content}" — 文件存在、mtime 变化且通过校验时。
            "" — 文件不存在、内容为空、未通过校验或读取失败时（静默，不阻塞注入链路）。
        """
        base_path = self._get_base_path()
        situation_path = base_path / "situation_overview.md"

        if not situation_path.exists():
            # 文件缺失 → 静默返回空串（首次升级/未跑过 E1 的正常情况）
            return ""

        try:
            situation_mtime = situation_path.stat().st_mtime
            raw_disk = situation_path.read_text(
                encoding="utf-8", errors="replace"
            ).strip()
            pg_handle = getattr(self, "_pg_pool", None) or getattr(self, "_pg", None)
            if pg_handle is not None and raw_disk:
                from .derived_dependency import check_artifact_freshness, content_sha256

                freshness = check_artifact_freshness(
                    pg_handle,
                    base_path,
                    "situation_overview",
                    content_sha256_hex=content_sha256(raw_disk),
                    file_mtime=situation_mtime,
                )
                if freshness.stale:
                    self._situation_overview = None
                    self._situation_overview_mtime = 0.0
                    requested = self._request_derived_rebuild_async(
                        reason=",".join(freshness.reasons) or "stale_situation_overview"
                    )
                    self._record_derived_context_status(
                        "situation_overview", freshness, rebuild_requested=requested
                    )
                    logger.warning(
                        "系统态势总览依赖已失效，暂停注入并请求重算 (来源=%s, reasons=%s)",
                        situation_path.name,
                        ",".join(freshness.reasons),
                    )
                    return ""
                self._record_derived_context_status("situation_overview", freshness)
            # mtime 未变 → 直接返回进程内缓存（毫秒级）
            # 缓存只可能持有通过校验的成品（见下方写入缓存的唯一位置）。
            if (
                self._situation_overview is not None
                and situation_mtime <= self._situation_overview_mtime
            ):
                return self._situation_overview

            block = raw_disk
            if not block:
                return ""

            # ── 输出契约闸门（读/注入侧，P0 2026-09-21）──
            # 必须在加注入前缀之前校验：前缀本身是一个 level-2 标题，加上去之后
            # 就再也过不了结构校验了。校验失败 → ""，绝不注入原文。
            try:
                validated = validate_situation_overview(block)
            except GeneratedContextError as _contract_e:
                logger.warning(
                    "系统态势总览未通过输出契约，已拒绝注入 (来源=%s, reason=%s, "
                    "chars=%d, detail=%s)",
                    situation_path.name, _contract_e.reason, len(block),
                    _contract_e.detail,
                )
                # fail-closed: 绝不回退到更旧的缓存块，也绝不污染缓存。
                return ""

            # 注入格式: 与身份块的"## 我是谁"平级
            formatted = _SITUATION_INJECT_PREFIX + validated
            self._situation_overview = formatted
            self._situation_overview_mtime = situation_mtime
            logger.info("系统态势总览已读取 (来源=%s, %d 字)", situation_path.name, len(formatted))
            return formatted
        except Exception as e:
            logger.warning("系统态势总览读取失败: %s", _safe_err(e))
            # 退化路径：缓存值必须在**本次调用**同样通过校验才允许返回，
            # 否则清掉缓存并返回 ""（不再无条件回退）。
            cached = self._situation_overview
            if cached:
                try:
                    validate_situation_overview(_situation_payload_of(cached))
                    return cached
                except Exception:
                    self._situation_overview = None
                    self._situation_overview_mtime = 0.0
            return ""

    # ── 卡库操作 ──

    def store_card(self, category: str, title: str, content: str,
        tags: list[str] | None = None, **kwargs) -> CardResult:
        """写一张主动记忆卡 — P2a (2026-09-09) clean-boundary 路由.

        新契约 (branch p2a/active-memory-clean-boundary-20260909):

        * **唯一真值写入路径**: ``ActiveMemoryWriter`` (来自
          :mod:`v3core.active_memory_store`). 不再调
          ``DeepStore.write_card_strict`` / ``PgEmbedStore.insert_card``
          / ``SqliteCardStore.write_card`` / ``_sync_card_to_topics`` —
          这些 legacy 主动写接口在新的 supported 面上完全停用.
        * **caller 提供的 ``source_id``/``memory_id`` 原值透传**:
          memory_id 与 source_id 同语义, 显式非空 → 原值优先; 都不
          传 → 由 ``ActiveMemoryWriter`` 走内容感知默认 id (sha256 of
          canonical JSON). ``source`` / ``source_j_ids`` 等内部
          provenance 字段原值透传, **不**伪造 QA id.
        * **不初始化 ``self.store`` (legacy DeepStore)**: 旧版入口先
          触发 ``self.store`` lazy 创建. 新版只走 ActiveMemoryWriter,
          不去碰 DeepStore; legacy 路径仍在, 但本方法不再依赖.
        * **派生侧 warning 处理**: ActiveMemoryWriter 已自带
          DERIVED_WARNING / DEDUPLICATED / DURABLE_COMMITTED /
          DURABLE_FAILED 状态机. 本方法只做 ``MemoryWriteResult`` →
          ``CardResult`` 的字段翻译, 不引入第二份状态计算.
        * **CardResult 外部 shape 保持不变**: success / path / error /
          card / source_id / durable / durable_store / status / warnings
          全部填好, 老 caller 无感. ``durable_store`` 对齐
          ``"explicit_memories"`` (writer 的 canonical 真值位置).
        """
        # Forward caller identities separately; the writer owns conflict semantics.
        source_id = kwargs.pop("source_id", "") or ""
        memory_id = kwargs.pop("memory_id", "") or ""
        receiver_id = memory_id or source_id or ""

        # Anti-echo guard: reject explicit memory writes containing any MCP
        # recalled-memory marker or host adapter recall banner before touching PG.
        from .anti_echo import ERR_ECHO_RECAPTURE_REJECTED, contains_anti_echo_in_value

        if (
            contains_anti_echo_in_value(category)
            or contains_anti_echo_in_value(title)
            or contains_anti_echo_in_value(content)
            or contains_anti_echo_in_value(tags)
            or contains_anti_echo_in_value(kwargs.get("why"))
            or contains_anti_echo_in_value(kwargs.get("provenance"))
        ):
            return CardResult(
                success=False,
                durable=False,
                status=ERR_ECHO_RECAPTURE_REJECTED,
                error_code=ERR_ECHO_RECAPTURE_REJECTED,
                durable_store="explicit_memories",
                source_id=receiver_id,
                error=(
                    f"{ERR_ECHO_RECAPTURE_REJECTED}: refusing to store text containing "
                    "a Hippocampus recalled-memory anti-echo envelope or adapter banner"
                ),
                warnings=[],
            )

        # P2a clean boundary: 唯一写入入口.
        from .active_memory_store import ActiveMemoryWriter

        # 复用既有的 PgPool (有就传 pool, 没有就退到 pg). 不开第二份 pool.
        pool = getattr(self, "_pg_pool", None)
        pg = getattr(self, "_pg", None)
        if pg is None:
            try:
                pg = self.pg
            except Exception:
                pg = None

        try:
            writer = ActiveMemoryWriter(pool=pool, pg=pg, config=self.config)
        except Exception as _w_e:
            # 无法构造 writer → 立刻 fail-closed, 不写任何东西,
            # 不去碰 legacy DeepStore.
            return CardResult(
                success=False,
                durable=False,
                status="DURABLE_FAILED",
                durable_store="explicit_memories",
                source_id=receiver_id,
                error=f"active memory writer unavailable: {_safe_err(_w_e)}",
                warnings=[],
            )

        # ActiveMemoryWriter.create 内部已做完 canonical id 派生 /
        # ON CONFLICT DO NOTHING / 回读比对 / 嵌入 (post-commit).
        # ``memory_id`` 与 ``source_id`` 等价, 显式非空 → 原值优先.
        write_kwargs: dict[str, Any] = {}
        if memory_id:
            write_kwargs["memory_id"] = memory_id
        if source_id:
            write_kwargs["source_id"] = source_id
        if tags:
            write_kwargs["tags"] = list(tags)
        # provenance: source / source_j_ids / when / where / who / why /
        # confidence / observation_count — 原值透传给 writer, 作为
        # ``provenance`` jsonb 落表. 仅作用域及对应归属参与 ID 派生.
        prov: dict[str, Any] = {}
        supplied_prov = kwargs.get("provenance")
        if isinstance(supplied_prov, dict):
            prov.update(supplied_prov)
        for k in ("source", "source_j_ids", "when", "where",
                  "who", "why", "confidence", "observation_count",
                  "scope", "project_id", "agent_id", "session_id"):
            v = kwargs.get(k)
            if v is None:
                continue
            if isinstance(v, str) and not v.strip():
                continue
            prov[k] = v
        if prov:
            write_kwargs["provenance"] = prov

        try:
            mw_result = writer.create(
                category=category,
                title=title,
                content=content,
                **write_kwargs,
            )
        except Exception as _w_run_e:
            # writer 抛了未捕获异常 — 显式 fail-closed, 不写 SQLite /
            # 不走 legacy. MemoryWriteResult.status 已经处理了
            # DURABLE_FAILED 的常规失败路径, 这里是兜底.
            logger.warning("store_card -> ActiveMemoryWriter 未捕获异常: %s", _safe_err(_w_run_e))
            return CardResult(
                success=False,
                durable=False,
                status="DURABLE_FAILED",
                durable_store="explicit_memories",
                source_id=receiver_id,
                error=f"active memory writer raised: {_safe_err(_w_run_e)}",
                warnings=[],
            )

        # MemoryWriteResult → CardResult 翻译. CardResult 外部 shape
        # 完全保持; ``durable_store`` 显式标注 ``explicit_memories``
        # (P2a clean boundary 的真值落点), 让工具层/api_delete/审计
        # 都能一眼识别 "走的是新 writer, 不是 legacy DeepStore".
        status = str(mw_result.status or "DURABLE_FAILED")
        success = bool(mw_result.success)
        durable = bool(mw_result.durable)
        warnings: list[str] = list(mw_result.warnings or [])

        # CardResult.path: 旧 caller 期望的 "文件路径" 字段. P2a
        # 新真值路径不再落文件系统; 用 memory_id / source_id 作为
        # 逻辑路径占位 (与 recall_pool / inject 链路一致). 旧 caller
        # 只把它当 receipt 字段, 不再 unlink, 不再当文件读.
        logical_path = (
            f"explicit_memories/{mw_result.memory_id}"
            if mw_result.memory_id else ""
        )

        # 把 MemoryRecord (writer 落表后回读的行) 翻译为 card dict,
        # 字段名与 DeepCard.to_dict() 对齐, 旧 caller 无感.
        card_dict: dict | None = None
        rec = mw_result.record
        if isinstance(rec, dict):
            card_dict = {
                "filename": rec.get("memory_id") or "",
                "category": rec.get("category") or category,
                "date": (rec.get("created_at") or "")[:10] if rec.get("created_at") else "",
                "title": rec.get("title") or title,
                "content": rec.get("content") or content,
                "tags": list(rec.get("tags") or []),
                "source": (rec.get("provenance") or {}).get("source", "active_memory"),
                "path": logical_path,
                "embedding": rec.get("embedding"),
                "when": (rec.get("provenance") or {}).get("when", ""),
                "where": (rec.get("provenance") or {}).get("where", ""),
                "who": (rec.get("provenance") or {}).get("who", ""),
                "why": (rec.get("provenance") or {}).get("why", ""),
                "source_j_ids": (rec.get("provenance") or {}).get("source_j_ids", []),
                "confidence": (rec.get("provenance") or {}).get("confidence", 0.3),
                "observation_count": (rec.get("provenance") or {}).get("observation_count", 1),
            }

        return CardResult(
            success=success,
            path=logical_path,
            error=str(mw_result.error or "") if not success else "",
            card=card_dict,
            source_id=str(mw_result.source_id or receiver_id or ""),
            durable=durable,
            durable_store="explicit_memories",
            status=status,
            warnings=warnings,
        )

    def _sync_card_to_topics(self, category: str, title: str, content: str,
                             tags: list[str] | None = None) -> list[str]:
        """2026-08-08 r7: 主动记忆卡同步进 topics 表 (召回池)。

        手账/主动写卡 (v3_store) 是用户显式想记住的东西 — 观察者被动提炼
        可能漏掉。同步进 topics 后, 主动记忆与被动提炼统一召回。

        P2a (2026-09-09): 这是 PG 真值写入后的派生副作用. 边界规则:
          * **可选的 embedding 派生失败** → 收集为 warnings 返回,
            caller (``store_card``) 合并到 receipt 并升级 status 为
            ``DERIVED_WARNING``. PG 真值不被抹掉.
          * **硬失败 (no-PG / lease 拿不到 / commit 抛错 / notification
            失败)** → 仍抛出 RuntimeError, 由 caller 捕获并升级
            ``DERIVED_WARNING``. 这是 P0 修复: 旧版把所有派生失败都 swallow,
            让 caller 误以为"PG + topics 都成功了", 实际召回池可能半空.

        返回值: ``list[str]`` 派生侧 warnings (可空). 即使空 list 也走
        合并逻辑, caller 不依赖返回值做 hard-error 判断.
        """
        warnings: list[str] = []
        import hashlib as _hl
        # no-PG 必须抛 — caller 必须知道召回池没拿到这条卡
        if not self.pg or not self.pg.is_connected():
            raise RuntimeError(
                "topic derived sync: postgres unavailable or not connected"
            )
        # topic_id: sha256(category+title) 前缀 shou_ 区分主动记忆
        _seed = f"{category}:{title}".encode("utf-8")
        _tid = "shou_" + _hl.sha256(_seed).hexdigest()[:12]
        _emb = None
        _embed_cfg = safe_embed_cfg(self.config)
        if _embed_cfg is not None:
            # Derived side: the card is already durable, so a failed embedding is not a
            # hard failure — but it must be ACCOUNTED FOR, not merely warned about. A
            # `warnings` entry lives in memory and dies with the process, so a repair pass
            # could never find the row; the durable marker is what makes it findable. The
            # old code also inherited call_embedding's 3s/0 realtime default here.
            from .embedding import DURABLE_WRITE_EMBED_POLICY
            from .embed_failures import embed_for_write
            _out = embed_for_write(
                f"{title}\n{content}"[:2000], _embed_cfg,
                entity_table="topics", entity_id=_tid,
                phase="topic_derived_sync",
                conn_factory=getattr(self.pg, "open_side_connection", None),
                policy=DURABLE_WRITE_EMBED_POLICY,
            )
            _emb = _out.vector
            if not _out.ok:
                logger.warning(
                    "_sync_card_to_topics embedding %s for %s: class=%s retryable=%s "
                    "marker_recorded=%s — topics 行仍写入 (派生侧降级)",
                    _out.status.value, _tid, _out.error_class, _out.retryable,
                    _out.marker_recorded,
                )
                warnings.append(
                    f"topic derived sync embedding {_out.error_class} after "
                    f"{_out.attempts} attempt(s); retryable={_out.retryable}; "
                    f"durable_marker_recorded={_out.marker_recorded}"
                )
        _emb_str = "[" + ",".join(str(x) for x in _emb) + "]" if _emb else None
        # lease 拿不到 → 抛 (派生侧问题, caller 升级为 DERIVED_WARNING).
        # commit / cursor 抛错 → 同样冒泡. 不再 catch-and-log-and-return.
        with _lease_pg_store(self.pg) as conn:
            if not conn:
                raise RuntimeError(
                    "topic derived sync: postgres lease unavailable"
                )
            with conn.cursor() as cur:
                if _emb_str:
                    cur.execute(
                        "INSERT INTO topics (topic_id, title, summary, body, keywords, status, created_at, updated_at, embedding) "
                        "VALUES (%s, %s, %s, %s, %s, 'active', NOW(), NOW(), %s::vector) "
                        "ON CONFLICT (topic_id) DO UPDATE SET title=EXCLUDED.title, body=EXCLUDED.body, "
                        "updated_at=NOW(), embedding=EXCLUDED.embedding",
                        (_tid, title, content[:200], content, tags or [], _emb_str))
                else:
                    cur.execute(
                        "INSERT INTO topics (topic_id, title, summary, body, keywords, status, created_at, updated_at) "
                        "VALUES (%s, %s, %s, %s, %s, 'active', NOW(), NOW()) "
                        "ON CONFLICT (topic_id) DO UPDATE SET title=EXCLUDED.title, body=EXCLUDED.body, updated_at=NOW()",
                        (_tid, title, content[:200], content, tags or []))
            conn.commit()
            logger.info("store_card 同步 topics: %s (%s)", _tid, category)
        # 召回缓存失效: notification 失败也是派生侧问题, 必须抛给 caller
        # 升档为 DERIVED_WARNING, 不让召回池持有陈旧索引.
        self._notify_topic_recall_invalidation()
        return warnings

    def search_cards(self, query: str, category: str | None = None, limit: int = 10,
                     *, read_context: ReadContext | None = None) -> list[dict]:
        """搜索碑卡"""
        from .recall_pool import recall_pool
        cfg = self.config
        embed_cfg = safe_embed_cfg(cfg)
        q_emb = None
        # A02 / P2-1: no `query in _EMBED_CACHE` pre-check. A caller must not duplicate the cache's
        # internal state — `cache=True` already reuses a hot query, and a cold query must reach the
        # semantic lane on its first call (the contract the prefetch path already follows).
        # Failure keeps this public path's existing degradation: q_emb=None, keyword lanes continue.
        if embed_cfg is not None:
            try:
                q_emb = call_query_embedding(query, embed_cfg, cache=True)
            except ValueError:
                raise
            except PrefetchDeadlineExceeded:
                raise
            except Exception as _qe:
                logger.debug("search_cards: query embedding 失败, 走纯关键词: %s", str(_qe)[:80])
                q_emb = None
        index = self.store.get_index()
        files_meta = index.get("files", {})
        card_index = {}
        for rel, meta in files_meta.items():
            if category and meta.get("category") != category:
                continue
            card_index[rel] = meta
        rerank_cfg = _extract_rerank_cfg(cfg)
        # PG fail detection
        pg_connected = self.pg and self.pg.is_connected()
        if pg_connected:
            self._pg_was_connected = True
        pg_fail = self._pg_was_connected and not pg_connected
        
        scope_kw = {"read_context": read_context} if read_context is not None else {}
        hits, _ = recall_pool(query, card_index=card_index, pg=self.pg, q_emb=q_emb,
                           include_card_vector=True,
                           rerank_top_n=_resolve_rerank_top_n(rerank_cfg, default=10),
                           rerank_cfg=rerank_cfg, limit=limit,
                           pg_was_connected=self._pg_was_connected,
                           config=cfg,
                           sqlite_store=self.store.sqlite,
                           **scope_kw)

        result = [{
            "source_id": h.source_id,
            "title": h.title,
            "category": h.category,
            "content_preview": h.content_preview[:500],
            "tags": h.tags,
            "cosine": h.cosine,
            "rrf_score": h.rrf_score,
        } for h in hits]
        
        if pg_fail:
            result.append({"warning": "PG disconnected - search degraded to keyword only"})
        
        return result

    def get_status(self, category: str | None = None) -> dict:
        return self.store.status(category)

    def extract_from_session(self, raw_text: str, write: bool = False,
        experts: list[str] | None = None) -> dict:
        # 多专家模式: 同一段对话 → 多个专家 prompt 各产一张卡
        if experts:
            return self._extract_multi_expert(raw_text, experts, write=write)

        # 原通用逻辑 — P2a clean-boundary: extractor 必须以 ``store=None``
        # 调用, 这样不会经由 ``DeepStore`` 走任何 active 写路径.
        # P2a 之前, 这里传 ``store=self.store`` 让 extractor 内部直接
        # 走 ``DeepStore.write_card_strict`` / ``PgEmbedStore.insert_card``
        # 等 legacy 主动写接口 — 现在统一改由 :func:`V3Core.store_card`
        # 路由到 ``ActiveMemoryWriter``. ``store=None`` 是契约; 任何
        # extractor 调用都必须能看到 ``store`` 参数并遵守 ``None``
        # 语义 (不写, 只产 card dict).
        from .extract import extract_from_session as _extract_fn
        cards = _extract_fn(raw_text, self.config, store=None)
        if not write:
            return {"success": True, "count": len(cards), "cards": cards, "write": False}
        # P2a (2026-09-09): 按 strict 真值逐张写, 把每张的 CardResult 透传上去.
        # summary 字段 (durable_written / written / failed / partial_failure /
        # success) 让 caller 能识别"PG 部分失败"而不是混在一起装作"全部成功".
        files: list[dict] = []
        durable_written = 0
        failed = 0
        for card in cards:
            # P2a clean-boundary: **绝不**把 LLM card 自带的 ``source_id``
            # 透传给 ``store_card`` 作为 canonical source_id. canonical id
            # 必须在 ActiveMemoryWriter 内部从 (category, title, 完整 content,
            # tags) 重新派生, 保证 retry → 同 id → idempotent.
            #
            # 仍然透传 ``source`` / ``source_j_ids`` 等 provenance 字段
            # (若 caller 显式给了的话), 它们是 metadata, 不参与 canonical
            # id 计算. ActiveMemoryWriter 会把它们收进 ``provenance`` jsonb.
            card_kwargs: dict = {}
            _csrc = card.get("source")
            if _csrc:
                card_kwargs["source"] = _csrc
            _cjs = card.get("source_j_ids")
            if _cjs:
                card_kwargs["source_j_ids"] = _cjs
            result = self.store_card(
                card.get("category", ""),
                card.get("title", ""),
                card.get("content", ""),
                card.get("tags", []),
                **card_kwargs,
            )
            file_summary = result.to_dict()
            # 兼容老 caller: file_summary 仍带 success/path/card;
            # 新增 durable/source_id/durable_store/status/warnings.
            if result.durable:
                durable_written += 1
            else:
                failed += 1
            files.append(file_summary)
        # P2a (2026-09-09) partial_failure 口径: 只在 0<failed<count 时为
        # True. 全失败 (failed==count) 是 failure 但不是 partial —
        # caller 需要区分"部分失败"与"全军覆没"以便决策 (是否重试).
        partial_failure = 0 < failed < len(cards)
        # ``written`` 口径与 ``durable_written`` 对齐 — 只计真正落到 PG
        # 的卡. P2a 旧版的 ``written=len(files)`` 把所有尝试都算成 "已写"
        # 是 misleading (PG 失败也被记成 written=1). 现在 ``written`` 是
        # durable_written 的同义词, caller 一眼看出"有几张真值落了".
        written = durable_written
        # success 口径:
        #   * 所有尝试都成功 (failed == 0, durable_written > 0) → True
        #   * 至少一张失败 → False (不论其他几张是否 durable=True)
        #   * 没有任何尝试 (cards 空) → True (没失败就当成功)
        overall_success = failed == 0 and (
            durable_written > 0 or written == 0
        )
        return {
            "success": overall_success,
            "count": len(cards),
            "written": written,
            "durable_written": durable_written,
            "failed": failed,
            "partial_failure": partial_failure,
            "files": files,
        }

    def _extract_multi_expert(self, raw_text: str, experts: list[str],
                                write: bool = False) -> dict:
        """多专家模式: 对同一段 raw_text, 广播类别的 prompt 各调一次 LLM, 各产一张碑卡.
        专家名称在 EXTRACTOR_PROMPTS 中有定义才会被处理, 空列表或未知名的别名静静跳过.
        write=False 时仅返回 LLM 输出 (预览); write=True 时写盘.

        P2a (2026-09-09): 聚合字段 (count / cards_count / durable_written /
        written / failed / partial_failure / success) 与
        ``extract_from_session`` 对齐. ``llm_failed`` 不再混入 ``failed`` —
        LLM 调用失败是"输入没拿到", 与 PG 真值写入失败是两件事, caller 需
        要分别审计. ``written`` 现在只计 durable 成功 (旧版
        ``written=len(results)`` 把所有结果都算"已写", 是 misleading).
        """
        llm = LLMClient(self.config)

        results: list[dict] = []   # 预览结果 / 写卡结果
        cards_count = 0            # 写入成功的碑卡数 (result.success)
        durable_written = 0        # 真值落入 PG 的卡数 (result.durable)
        written = 0                # durable_written 的同义别名, 与
                                   # extract_from_session 对齐
        failed = 0                 # PG 写失败的卡数 (result.durable=False)
        llm_failed = 0             # LLM 调用失败的专家数 (与 failed 分开)
        experts_used: list[str] = []

        for expert_name in experts:
            prompt = EXTRACTOR_PROMPTS.get(expert_name)
            if not prompt:
                # 别名不在专家表 → 静静跳过
                continue
            experts_used.append(expert_name)

            user_msg = "从以下对话提取内容:\n\n" + raw_text
            try:
                # llm.chat(system, messages, temperature) — 全 positional 参
                content = llm.chat(
                    prompt,
                    [{"role": "user", "content": user_msg}],
                    temperature=0.3,
                )
            except Exception as e:
                from . import _safe_err
                logger.warning("专家[%s] LLM 调用失败: %s", expert_name, _safe_err(e))
                llm_failed += 1
                results.append({
                    "expert": expert_name,
                    "category": expert_name,
                    "success": False,
                    "error": _safe_err(e)[:200],
                })
                continue

            content = (content or "").strip()
            if not content:
                results.append({
                    "expert": expert_name,
                    "category": expert_name,
                    "success": True,
                    "content": "",
                })
                continue

            if not write:
                # 只预览 — 不写盘
                results.append({
                    "expert": expert_name,
                    "category": expert_name,
                    "success": True,
                    "content": content,
                })
                continue

            # 写盘 — 利用 store_card
            # store_card 内部已生成 b_{category}_{date}_{ms}-{safe}.md,
            # category = expert_name, 文件名自然带专家前缀
            result = self.store_card(
                expert_name,                                   # category → 文件名前缀
                f"专家提取: {expert_name}",   # title
                content,                                       # content
                tags=[expert_name, "expert-extract", "multi-expert"],
            )
            # P2a: 用 strict 真值计数 + 透传 receipt, 让 caller 能
            # 区分"durable 成功"和"PG 部分失败".
            if result.success:
                cards_count += 1
            if result.durable:
                durable_written += 1
                written += 1
            else:
                failed += 1
            results.append({
                "expert": expert_name,
                "category": expert_name,
                "success": result.success,
                "durable": result.durable,
                "durable_store": result.durable_store,
                "source_id": result.source_id,
                "status": result.status,
                "warnings": list(result.warnings),
                "path": result.path,
                "error": result.error,
                "content": content,
            })

        # P2a (2026-09-09) 聚合口径 — 与 ``extract_from_session`` 对齐:
        #   * partial_failure: PG 真值写入失败数 > 0 即 True (与 LLM 失败分开算)
        #   * success: failed == 0 且 llm_failed == 0 且至少一张 durable=True
        #     (若 experts_used 为空 → 没失败也算 True, 但 cards_count=0)
        # P2a (2026-09-09) partial_failure 口径: 只在 0<failed<count 时为
        # True. 全失败 (failed==count) 是 failure 但不是 partial —
        # caller 需要区分"部分失败"与"全军覆没". count 是 experts_used
        # 数 (不是 experts requested 数 — 别名未匹配的不算尝试).
        partial_failure = 0 < failed < len(experts_used)
        overall_success = (
            failed == 0
            and llm_failed == 0
            and (durable_written > 0 or len(experts_used) == 0)
        )
        return {
            "success": overall_success,
            "mode": "multi-expert",
            "experts_requested": list(experts),
            "experts_used": experts_used,
            "count": len(experts_used),
            "cards_count": cards_count,
            "written": written,
            "durable_written": durable_written,
            "failed": failed,
            "llm_failed": llm_failed,
            "partial_failure": partial_failure,
            "results": results,
            "message": (
                f"提取完成: {len(experts_used)} 位专家 → {cards_count} 张卡"
            ),
        }

    # ── 召回 ──

    @contextlib.contextmanager
    def _user_recall_priority(self):
        """Mark an active user-facing recall so background warmup yields the pool."""
        lock = getattr(self, "_user_recall_lock", None)
        idle_ev = getattr(self, "_user_recall_idle", None)
        if lock is None or idle_ev is None:
            yield
            return
        with lock:
            self._active_user_recalls = int(getattr(self, "_active_user_recalls", 0)) + 1
            idle_ev.clear()
        try:
            yield
        finally:
            with lock:
                rem = max(0, int(getattr(self, "_active_user_recalls", 0)) - 1)
                self._active_user_recalls = rem
                if rem == 0:
                    idle_ev.set()

    def warmup_recall_paths(
        self,
        *,
        budget_s: float = DEFAULT_WARMUP_BUDGET_SECONDS,
        stop_event: threading.Event | None = None,
        query: str = "__v3_warmup__",
    ) -> dict[str, Any]:
        """Warm PG pool, TopicRecallCache, QA/topic snapshots, and embedding/recall paths.

        Safe to run in a background thread after ``initialize()``: uses a
        dedicated budget, yields to active user recalls, never touches
        ``MemoryInjector`` or ``_session_contexts``, and records no
        user-facing ``recall_telemetry`` samples.
        """
        import time as _t

        def _aborted() -> bool:
            return bool(
                getattr(self, "_core_closed", False)
                or getattr(self, "_core_fenced", False)
                or (stop_event is not None and stop_event.is_set())
            )

        t0 = _t.perf_counter()
        eff_budget = max(0.5, float(budget_s))
        deadline = PrefetchDeadline(budget_s=eff_budget)
        report: dict[str, Any] = {
            "ok": False,
            "elapsed_ms": 0.0,
            "budget_s": eff_budget,
            "pool_warmed": 0,
            "topic_recall_warmed": False,
            "qa_snapshot_warmed": False,
            "topic_snapshot_warmed": False,
            "embed_warmed": False,
            "prefetch_warmed": False,
            "yielded_to_user": False,
            "yield_count": 0,
            "stage_skips": {},
            "stage_errors": {},
            "aborted": False,
            "error": "",
        }

        def _yield_if_user_active() -> None:
            if (
                int(getattr(self, "_active_user_recalls", 0) or 0) > 0
                and not _aborted()
                and not deadline.is_exceeded()
            ):
                report["yielded_to_user"] = True
                report["yield_count"] = int(report["yield_count"]) + 1
                idle_ev = getattr(self, "_user_recall_idle", None)
                if idle_ev is not None:
                    idle_ev.wait(timeout=min(3.0, max(0.05, deadline.remaining())))

        def _record_stage_skip(stage: str, exc: BaseException) -> None:
            msg = f"{type(exc).__name__}: {_safe_err(exc)[:120]}"
            report["stage_skips"][stage] = msg
            logger.info("warmup_recall_paths stage=%s skipped (budget): %s", stage, msg)

        def _record_stage_error(stage: str, exc: BaseException) -> None:
            msg = f"{type(exc).__name__}: {_safe_err(exc)[:120]}"
            report["stage_errors"][stage] = msg
            logger.warning("warmup_recall_paths stage=%s failed: %s", stage, msg)

        try:
            # Stage 1: headroom-aware PG pool warmup (never starve user first turn)
            _yield_if_user_active()
            pool = getattr(self, "_pg_pool", None)
            if not _aborted() and pool is not None and callable(getattr(pool, "lease", None)):
                leases: list[Any] = []
                try:
                    pool_max = int(
                        getattr(pool, "_max_connections", 0)
                        or getattr(pool, "_max", 0)
                        or getattr(pool, "max_connections", 0)
                        or 2
                    )
                    target = min(2, max(1, pool_max - 2)) if pool_max >= 3 else 1
                    existing = 0
                    stats_fn = getattr(pool, "stats", None)
                    if callable(stats_fn):
                        try:
                            existing = int((stats_fn() or {}).get("total", 0))
                        except Exception:
                            existing = 0
                    if existing >= target:
                        report["pool_warmed"] = existing
                    else:
                        for _ in range(target):
                            if (
                                _aborted()
                                or deadline.is_exceeded()
                                or int(getattr(self, "_active_user_recalls", 0) or 0) > 0
                            ):
                                if int(getattr(self, "_active_user_recalls", 0) or 0) > 0:
                                    report["yielded_to_user"] = True
                                    report["yield_count"] = int(report["yield_count"]) + 1
                                break
                            rem = deadline.remaining()
                            lease_timeout = min(2.0, max(0.2, rem))
                            if rem > PREFETCH_CONNECT_TIMEOUT_SECONDS + 0.5:
                                lease = pool.lease(timeout=lease_timeout, deadline=deadline)
                            else:
                                lease = pool.lease(timeout=lease_timeout)
                            leases.append(lease)
                        report["pool_warmed"] = max(existing, len(leases))
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("pool", exc)
                except Exception as exc:
                    _record_stage_error("pool", exc)
                finally:
                    for lease in leases:
                        try:
                            lease.close()
                        except Exception:
                            pass

            # Stage 2: TopicRecallCache / TopicRecall matrix load
            _yield_if_user_active()
            if not _aborted() and not deadline.is_exceeded():
                try:
                    cache = getattr(self, "topic_recall_cache", None)
                    getter = getattr(cache, "get_topic_recall", None)
                    if callable(getter):
                        getter()
                        report["topic_recall_warmed"] = True
                    else:
                        tr = getattr(self, "_topic_recall", None)
                        ensure = getattr(tr, "_ensure_loaded", None)
                        if callable(ensure):
                            ensure()
                            report["topic_recall_warmed"] = True
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("topic_recall", exc)
                except Exception as exc:
                    _record_stage_error("topic_recall", exc)

            # Stage 3a: QA snapshot cache pre-load
            _yield_if_user_active()
            if not _aborted() and not deadline.is_exceeded() and self.pg is not None:
                try:
                    from .recall_pool import warm_qa_snapshot

                    report["qa_snapshot_warmed"] = bool(
                        warm_qa_snapshot(self.pg, self.config, deadline=deadline)
                    )
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("qa_snapshot", exc)
                except Exception as exc:
                    _record_stage_error("qa_snapshot", exc)

            # Stage 3b: Topic snapshot cache pre-load
            _yield_if_user_active()
            if not _aborted() and not deadline.is_exceeded() and self.pg is not None:
                try:
                    from .recall_pool import warm_topic_snapshot

                    report["topic_snapshot_warmed"] = bool(
                        warm_topic_snapshot(self.pg, self.config, deadline=deadline)
                    )
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("topic_snapshot", exc)
                except Exception as exc:
                    _record_stage_error("topic_snapshot", exc)

            # Stage 4: Embedding cold-start HTTP/TLS & model warmup
            _yield_if_user_active()
            if not _aborted() and not deadline.is_exceeded():
                try:
                    embed_cfg = safe_embed_cfg(self.config)
                    if embed_cfg is not None:
                        call_query_embedding(
                            query,
                            embed_cfg,
                            cache=True,
                            timeout=max(0.1, min(6.0, deadline.remaining())),
                            retries=0,
                        )
                        report["embed_warmed"] = True
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("embed", exc)
                except Exception as exc:
                    _record_stage_error("embed", exc)

            # Stage 5: Fast-lane throwaway prefetch (warms recall_pool SQL plans without telemetry/dedupe)
            _yield_if_user_active()
            if not _aborted() and not deadline.is_exceeded():
                try:
                    self.prefetch(
                        query,
                        limit=1,
                        deadline=deadline,
                        fast_lane=True,
                        record_telemetry=False,
                    )
                    report["prefetch_warmed"] = True
                except PrefetchDeadlineExceeded as exc:
                    _record_stage_skip("prefetch", exc)
                except Exception as exc:
                    _record_stage_error("prefetch", exc)

            report["aborted"] = _aborted()
            report["ok"] = not report["aborted"]
        except Exception as exc:
            report["error"] = _safe_err(exc)[:120]
            logger.warning("warmup_recall_paths error: %s", report["error"])
        finally:
            report["elapsed_ms"] = round((_t.perf_counter() - t0) * 1000.0, 2)
            self._last_warmup_report = report
            logger.info(
                "V3Core warmup_recall_paths elapsed=%.1fms pool=%s topic=%s qa_snap=%s topic_snap=%s embed=%s prefetch=%s yielded=%s skips=%s errors=%s aborted=%s",
                report["elapsed_ms"],
                report["pool_warmed"],
                report["topic_recall_warmed"],
                report["qa_snapshot_warmed"],
                report["topic_snapshot_warmed"],
                report["embed_warmed"],
                report["prefetch_warmed"],
                report["yielded_to_user"],
                len(report["stage_skips"]),
                len(report["stage_errors"]),
                report["aborted"],
            )
        return report

    def prefetch(
        self,
        query: str,
        limit: int = 5,
        fmt: str = "list",
        *,
        deadline=None,
        fast_lane: bool = False,
        record_telemetry: bool = True,
        read_context: ReadContext | None = None,
        trace: Any = None,
    ):
        """Recall — topic 卡优先，不足时走印→topic→原始对话链式召回"""
        deadline = coerce_deadline(deadline)
        if deadline is not None:
            deadline.check(context="core prefetch")
        priority_cm = self._user_recall_priority() if record_telemetry else contextlib.nullcontext()
        with priority_cm:
            return self._prefetch_impl(
                query,
                limit=limit,
                fmt=fmt,
                deadline=deadline,
                fast_lane=fast_lane,
                record_telemetry=record_telemetry,
                read_context=read_context,
                **({"trace": trace} if trace is not None else {}),
            )

    def _prefetch_impl(
        self,
        query: str,
        limit: int = 5,
        fmt: str = "list",
        *,
        deadline=None,
        fast_lane: bool = False,
        record_telemetry: bool = True,
        read_context: ReadContext | None = None,
        trace: Any = None,
    ):
        if read_context is None:
            read_context = recall_read_context(getattr(self, "config", None))
        scope_args = {} if read_context is None else {"read_context": read_context}
        # P1.3 + A2 outer admission — minimal local seam: acquire just
        # before the recall_pool call below and release in a finally
        # scoped to that single call.  Rejection returns a controlled
        # empty/marker outcome that does NOT fall through to the legacy
        # unguarded fallback further down.  We do not restructure the
        # surrounding try/except to keep existing semantics intact.
        outer_token = None
        pool = getattr(self, "_pg_pool", None)
        if pool is not None and hasattr(pool, "try_acquire_outer_reader"):
            outer_token = pool.try_acquire_outer_reader()
            if outer_token is None:
                logger.debug(
                    "prefetch: outer admission rejected, returning empty recall"
                )
                return [] if fmt != "chain" else {
                    "type": "recall_pool",
                    "cards": [],
                    "count": 0,
                }
        try:
            with (
                contextlib.closing(outer_token)
                if outer_token is not None
                else contextlib.nullcontext()
            ):
                import time as _t
                from .recall_pool import AsyncQueryEmbed, recall_pool
                from .recall_telemetry import RecallTimingRecord, get_recall_telemetry
                _t_total0 = _t.perf_counter()
                _stage_timings: dict[str, float] = {}
                embed_cfg = safe_embed_cfg(self.config)
                q_emb = None
                _q_emb_future = None
                # 2026-08-09: 首轮也算向量 — 原设计"query 在缓存才算"导致首轮查询
                # (用户问一次的问题) 永远只有关键词, QA 向量语义匹配(speech vs event)失效。
                # embedding 一次 ~100ms, 相对召回收益可接受。缓存仍生效(同 query 复用)。
                if embed_cfg is not None:
                    if deadline is None:
                        _q_emb_future = AsyncQueryEmbed(
                            lambda: call_query_embedding(query, embed_cfg, cache=True)
                        )
                    else:
                        deadline.check(context="query embedding")
                        _emb_timeout = max(0.001, min(3.0, deadline.remaining()))
                        _q_emb_future = AsyncQueryEmbed(
                            lambda: call_query_embedding(
                                query,
                                embed_cfg,
                                cache=True,
                                timeout=_emb_timeout,
                                retries=0,
                            )
                        )

                # 2026-09-02 P1.3.1: forward rerank cfg/top_n so this public path
                # also exercises the rerank caller (same contract as
                # prefetch_to_context_block).
                _rerank_cfg = _extract_rerank_cfg(self.config)
                _rerank_endpoint = _rerank_cfg.get("endpoint") if isinstance(_rerank_cfg, dict) else ""
                # P1.3 + A2 admission: own outer-reader token already admitted
                # above → tell recall_pool so the prefill worker reservation
                # does not double-count it; outer_token is released by
                # contextlib.closing as soon as setup/recall_pool finishes or
                # raises (the rest of the try-block below — _hit_dict / cards /
                # fmt branching — is left untouched so dedupe/PDE/legacy
                # semantics remain byte-for-byte identical).
                _timed_out = False
                try:
                    ret, _ = recall_pool(
                        query,
                        config=self.config,
                        pg=self.pg,  # 2026-08-09: 传 pg — 否则 keyword 段走 SQLite, QA 原文维不执行
                        q_emb=q_emb,
                        q_emb_future=_q_emb_future,
                        include_keyword=True,
                        # 2026-08-09: 补 include_card_vector=True — 原调用没传, recall_pool 默认 False
                        # → 向量分支 (TopicRecall + QA 原文向量检索) 整个没跑, 召回只有关键词
                        # → QA 原文 cos=0 只靠 ILIKE, RRF 被 topic 状态摘要压 (LGBTQ 查询 QA 排 17+ 名)
                        include_card_vector=True,
                        # 2026-08-06: 旧表(v3_cards/v3_messages/v3_effective)不再参与召回 —
                        # 用 recall_pool 默认 False (topics 是唯一检索索引)
                        limit=limit,
                        pg_was_connected=self._pg_was_connected,
                        core=self,
                        deadline=deadline,
                        rerank_top_n=_resolve_rerank_top_n(_rerank_cfg, default=30),
                        rerank_cfg=_rerank_cfg,
                        # P1.3 + A2 follow-up: own outer-reader token already
                        # admitted above → tell recall_pool so the prefill
                        # worker reservation does not double-count it.
                        outer_admitted=outer_token is not None,
                        fast_lane=fast_lane,
                        stage_timings=_stage_timings,
                        telemetry_source="",
                        **({"trace": trace} if trace is not None else {}),
                        **scope_args,
                    )
                except PrefetchDeadlineExceeded:
                    _timed_out = True
                    raise
                finally:
                    if record_telemetry:
                        try:
                            get_recall_telemetry().record(
                                RecallTimingRecord(
                                    total_ms=round((_t.perf_counter() - _t_total0) * 1000.0, 2),
                                    embed_ms=float(_stage_timings.get("embed_ms", 0.0)),
                                    keyword_ms=float(_stage_timings.get("keyword_ms", 0.0)),
                                    vector_ms=float(_stage_timings.get("vector_ms", 0.0)),
                                    topic_ms=float(_stage_timings.get("topic_ms", 0.0)),
                                    yin_notes_ms=float(_stage_timings.get("yin_notes_ms", 0.0)),
                                    fusion_ms=float(_stage_timings.get("fusion_ms", 0.0)),
                                    rerank_ms=float(_stage_timings.get("rerank_ms", 0.0)),
                                    fast_lane=bool(fast_lane),
                                    hit_count=len(ret) if not _timed_out and "ret" in locals() else 0,
                                    timed_out=_timed_out,
                                    rerank_skipped=bool(fast_lane or not _rerank_endpoint),
                                    source="crl" if fast_lane else "prefetch",
                                )
                            )
                        except Exception:
                            pass

            def _hit_dict(h):
                d = {
                    "source_id": h.source_id,
                    "title": h.title,
                    "score": h.rrf_score,
                    "kind": h.kind,
                    "content_preview": (h.content_preview or "")[:200],
                }
                t_intent = getattr(h, "temporal_intent", None)
                if t_intent:
                    d["temporal_intent"] = str(t_intent)
                act_claims = getattr(h, "active_claims", None)
                if act_claims:
                    d["active_claims"] = [
                        {
                            "claim_id": str(c.get("claim_id") or ""),
                            "claim_text": str(c.get("claim_text") or ""),
                            "effective_at": c.get("effective_at"),
                            "evidence_qa_ids": list(c.get("evidence_qa_ids") or ()),
                        }
                        for c in act_claims
                        if isinstance(c, dict)
                    ]
                sup_claims = getattr(h, "superseded_claims", None)
                if sup_claims:
                    d["superseded_claims"] = [
                        {
                            "claim_id": str(s.get("claim_id") or ""),
                            "claim_text": str(s.get("claim_text") or ""),
                            "supersede_reason": str(s.get("supersede_reason") or ""),
                            "superseded_at": s.get("superseded_at"),
                        }
                        for s in sup_claims
                        if isinstance(s, dict)
                    ]
                scoped_memory = read_context is not None and h.kind in ("active_memory", "qa")
                if act_claims or sup_claims or scoped_memory:
                    full_content = str(getattr(h, "content", "") or "")
                    if full_content:
                        # recall_pool already selected the passage. The context
                        # formatter must budget this whole unit, including its tail.
                        d["content"] = full_content if scoped_memory else full_content[:1200]
                return d

            cards = [_hit_dict(h) for h in ret]
            if fmt == "chain":
                # 2026-08-06: _chain_yin_segments 退役 — v3_effective yin_segment 是
                # 观察者 v2 前死数据 (155 条不更新)。链式溯源走:
                #   v3_get_message_context (按 source_id 取原文) /
                #   prefetch.chain_recall (已接 topics+topic_entries 新架构)
                return {"type": "recall_pool", "cards": cards, "count": len(ret)}
            return cards
        except PrefetchDeadlineExceeded:
            raise
        except ValueError:
            raise
        except Exception as e:
            logger.warning("prefetch topic 召回失败，回退旧路: %s", _safe_err(e)[:100])
            # 旧路兜底
            from .prefetch import prefetch as _prefetch
            embed_cfg = safe_embed_cfg(self.config)
            q_emb = None
            if embed_cfg is not None:
                # 2026-09-04 P1.3.1 deadline-closure: the legacy fallback's
                # ``call_embedding`` was an unguarded blocking call that
                # could outlive the prefetch budget.  When a deadline is
                # supplied we honour it: pre-check the budget, clamp the
                # per-call timeout to ``max(0.001, min(3.0,
                # deadline.remaining()))``, force ``retries=0``, and re-check
                # after the call so a tight budget surfaces immediately.
                # ``deadline=None`` keeps the legacy ``cache=True`` call
                # byte-for-byte (existing behaviour).  ``PrefetchDeadlineExceeded``
                # propagates through the outer ``except PrefetchDeadlineExceeded:
                # raise`` chain — no broad catch swallows the signal.
                if deadline is not None:
                    deadline.check(context="core prefetch legacy fallback")
                    _legacy_timeout = max(0.001, min(3.0, deadline.remaining()))
                    q_emb = call_query_embedding(query, embed_cfg, cache=True,
                                           timeout=_legacy_timeout, retries=0)
                    deadline.check(context="core prefetch legacy fallback post-call")
                else:
                    q_emb = call_query_embedding(query, embed_cfg, cache=True)
            index = self.store.get_index()
            return _prefetch(
                query, limit, self.config, index.get("files", {}), self.pg, q_emb,
                pg_was_connected=self._pg_was_connected, fmt=fmt, core=self,
                deadline=deadline, **scope_args,
            )

    def prefetch_to_context_block(self, query: str, session_id: str = "",
                                    max_chars: int | None = None, *, deadline=None,
                                    read_context: ReadContext | None = None,
                                    trace: Any = None) -> str:
        """格式化召回为上下文块 — topic 卡优先

        session_id 传进来时自动判断是否新 session，新 session 追加尾巴原文补漏。

        2026-08-18 follow-up 统一注入预算 (设计：docs/provider-injection-budget-design-20260818.md):
          - caller 传入的 max_chars (非 None) 必须 override config 的 10000
            budget；作用于正常 embed/recall_pool 主路径，不只在 fallback 路径
            生效；
          - 选择策略保留：完整单元 (完整 topic 卡头+正文 / 完整 QA) 贪心放入,
            放不下整体跳过, 不切字符串 (无 `body[:N]` / `yin[:N]` 切片);
          - yin 不再走 `[:min(...)]` 平切; 完整 yin 放不下就跳过;
          - 返回值 (含 prefix / content / yin / graph hint) 计入同一 budget,
            最终 ≤ max_chars;
          - 兼容旧调用: max_chars=None / 缺参 → 走 config budget (旧行为).
        """
        deadline = coerce_deadline(deadline)
        if deadline is not None:
            deadline.check(context="core context")
        config = getattr(self, "config", None)
        if read_context is None:
            read_context = recall_read_context(
                config, session_id=session_id or getattr(self, "_active_session_id", "")
            )
        if read_context is not None:
            hits = self.prefetch(query, limit=8, deadline=deadline, read_context=read_context, trace=trace)
            return format_scoped_recall(hits, max_chars, config=config, trace=trace)
        dedupe_context = None
        dedupe_snapshot = None
        legacy_given = None
        legacy_given_snapshot = None

        def _rollback_dedupe_state() -> None:
            """Undo only this invocation's session dedupe mutations on PDE."""
            if dedupe_context is not None and dedupe_snapshot is not None:
                dedupe = dedupe_context.injection_dedupe
                dedupe.clear()
                dedupe.update(dedupe_snapshot)
            if legacy_given is not None and legacy_given_snapshot is not None:
                legacy_given.clear()
                legacy_given.update(legacy_given_snapshot)

        # v4 fix: _tail_given_to 用 OrderedDict (LRU) 替换 set, maxlen=1000,
        # 防止长跑进程 (子代理/回放/test session) 累积几千个 session_id 占几十 MB。
        is_new = False
        effective_session_id = session_id or getattr(self, "_active_session_id", "")
        contexts = getattr(self, "_session_contexts", None)
        if effective_session_id and isinstance(contexts, dict):
            context = self.get_session_context(effective_session_id)
            if context is not None:
                dedupe_context = context
                dedupe_snapshot = dict(context.injection_dedupe)
                dedupe = context.injection_dedupe
                is_new = not bool(dedupe.get("tail_given"))
                # Provisional commit: PDE handlers restore the exact
                # snapshot; a successful call keeps this legacy-equivalent
                # dedupe state.
                dedupe["tail_given"] = True
        elif session_id:
            # Legacy V3Core.__new__ / fake-core compatibility only.
            from collections import OrderedDict
            given = getattr(self, "_tail_given_to", None)
            if given is None:
                given = OrderedDict()
                self._tail_given_to = given
            legacy_given = given
            legacy_given_snapshot = given.copy()
            if session_id not in given:
                is_new = True
                given[session_id] = True
                given.move_to_end(session_id)
                if len(given) > 1000:
                    given.popitem(last=False)
        try:
            embed_cfg = safe_embed_cfg(self.config)
            if deadline is None and getattr(self, "_runtime", None) is None and self._topic_recall is None:
                from .topic_recall import TopicRecall
                self._topic_recall = TopicRecall(embed_cfg, pool=getattr(self, "_pg_pool", None))
                self._topic_recall._ensure_loaded()
                # 2026-08-09 (W-5): 去掉冗余 count 查询 — _topic_recall_count 只被守护线程 (319行) 使用,
                # 此处初始化后从不更新, 且新主路径不走 TopicRecall, count 无消费方
            # 优化: 去掉 query in _EMBED_CACHE 前置条件 — 首轮也走 TopicRecall 快路径。
            # 原因: call_embedding 自带 10 分钟缓存，同 query 二次调用命中极快；
            #       若首轮因 query 不在缓存跳过 TopicRecall，会落到旧路 prefetch → chain_recall → _chain_fallback_file
            #       全文件扫描，几千文件 Python 循环 = 5-6s，贴 8s 预算线，波动即超时。
            # TopicRecall.match 内部本身有 try/except，embedding 失败会降级 (走 format_context 返回空)。
            # 2026-08-09: 主路径改走 recall_pool (与评测/prefetch 同链路) —
            # 原实现只走 TopicRecall 5 卡, QA 原文维/稀有词加权在生产注入完全不可用
            # (评测 63.6% 是 prefetch 链路的分数, 生产注入走老路 = 假实现风险)
            # ── P1.3 + A2 admission: outer reader seam (local try/finally
            # wrapping ONLY the recall_pool call below; the surrounding
            # outer try/except structure is left untouched). ──
            if embed_cfg is not None:
                # P1.3 + A2 outer admission — controlled reject returns
                # empty context and skips the recall_pool call entirely.
                outer_token = None
                pool = getattr(self, "_pg_pool", None)
                if pool is not None and hasattr(pool, "try_acquire_outer_reader"):
                    outer_token = pool.try_acquire_outer_reader()
                    if outer_token is None:
                        logger.debug(
                            "prefetch_to_context_block: outer admission rejected, returning empty context"
                        )
                        return ""
                try:
                    with (
                        contextlib.closing(outer_token)
                        if outer_token is not None
                        else contextlib.nullcontext()
                    ):
                        from .recall_pool import AsyncQueryEmbed, recall_pool
                        q_emb = None
                        _ctx_q_emb_future = None
                        if embed_cfg is not None:
                            if deadline is None:
                                _ctx_q_emb_future = AsyncQueryEmbed(
                                    lambda: call_query_embedding(query, embed_cfg, cache=True, timeout=3, retries=0)
                                )
                            else:
                                deadline.check(context="context query embedding")
                                _ctx_emb_timeout = max(0.001, min(3.0, deadline.remaining()))
                                _ctx_q_emb_future = AsyncQueryEmbed(
                                    lambda: call_query_embedding(
                                        query,
                                        embed_cfg,
                                        cache=True,
                                        timeout=_ctx_emb_timeout,
                                        retries=0,
                                    )
                                )
                        # 2026-09-02 P1.3.1: forward rerank cfg/top_n so the real PG
                        # keyword path actually exercises the rerank caller. When the
                        # endpoint is unset we pass rerank_top_n=None so recall_pool
                        # skips rerank — never silently disabling an explicit endpoint.
                        _rerank_cfg = _extract_rerank_cfg(self.config)
                        # Keep the retrieval depth fixed. A larger limit also expands
                        # keyword and vector searches before the rerank cut.
                        injection_limit = 8
                        injection_passages = []
                        # P1.3 + A2: outer token is guarded immediately across
                        # setup and recall_pool, and released as soon as
                        # recall_pool finishes. The wider block is left
                        # untouched so existing dedupe/PDE/legacy semantics
                        # remain byte-for-byte identical.
                        hits, _ = recall_pool(
                            query, config=self.config, pg=self.pg, q_emb=q_emb,
                            q_emb_future=_ctx_q_emb_future,
                            include_keyword=True, include_card_vector=True,
                            limit=injection_limit,
                            injection_passages=injection_passages,
                            core=self,
                            deadline=deadline,
                            rerank_top_n=_resolve_rerank_top_n(_rerank_cfg, default=30),
                            rerank_cfg=_rerank_cfg,
                            **({"trace": trace} if trace is not None else {}),
                            # P1.3 + A2 follow-up: own outer-reader token
                            # already admitted above → tell recall_pool so
                            # the prefill worker reservation does not
                            # double-count it.
                            outer_admitted=outer_token is not None,
                        )
                    if _ctx_q_emb_future is not None:
                        q_emb, _ = _ctx_q_emb_future.resolve(deadline=deadline)
                    if hits:
                        parts: list[str] = []
                        # 2026-08-09 (t6 围栏): 注入引导段 — 只做中性描述 + 诚实性约束
                        # 2026-08-11 修正: 原"可能包含答案线索，请从中寻找"是评测引导词(评测集答案必然在历史里=泄露测试结构),
                        # 生产=幻觉放大器(记忆里没有答案时逼模型硬找=编造)。改为通用原则: 信息不足如实说明。
                        # 2026-08-09 (C-2 修复): 引导段只在有实际内容时输出 — 全空时避免"只有引导没内容"脏输出
                        # 2026-08-16 config 化: inject.max_chars (默认 10000 = v5 实测; 甲骨文硬件可调小)
                        config_max = int((self.config.get("inject") or {}).get("max_chars", 10000))
                        # 2026-08-18 follow-up FU1: caller max_chars override
                        # 必须作用于此 embed/recall_pool 主路径 (不止 fallback)。
                        # 设计: 完整单元走"放过就放过, 放不下整体跳过"。
                        MAX_INJECT_CHARS = max_chars if max_chars is not None else config_max
                        # 直接调用时每路初选用软配额，余量交给弹性填充。
                        # 调用方传入 max_chars 时，初选使用已预扣前置块的实际预算。
                        QA_FLOOR = ANCHOR_FLOOR = TOPIC_FLOOR = 0 if max_chars is not None else 2000
                        anchor_parts: list[str] = []
                        qa_parts: list[str] = []
                        topic_parts: list[str] = []
                        passage_ids_by_index: dict[int, str] = {}
                        part_meta: dict[str, tuple[str, str]] = {}
                        try:
                            anchor_parts = self._anchor_expand(query, embed_cfg, q_emb, deadline=deadline)
                        except ValueError:
                            raise
                        except PrefetchDeadlineExceeded:
                            raise
                        except Exception:
                            pass
                        for h in [*hits[:injection_limit], *injection_passages]:
                            content = (h.content or h.content_preview or "").strip()
                            if not content:
                                continue
                            if h.kind == 'topic':
                                # v2: QA 引用回填时间戳 — 主题卡 body 的 [5904] → [5904 @2023-04-20]
                                _t_unit = f"━━━ {h.title} ━━━\n{self._attach_qa_timestamps(content, deadline=deadline)}"
                                topic_parts.append(_t_unit)
                                part_meta.setdefault(_t_unit, (h.source_id, h.kind))
                            elif h.kind == 'yin':
                                # yin 走独立完整段落通道；不混入 QA 配额，避免重复并抢占 QA 预算。
                                # 最终是否放入由下方完整 unit 预算统一决定，绝不切片。
                                continue
                            elif h.kind == 'active_memory':
                                if getattr(h, "matched_span", None) is not None:
                                    passage_ids_by_index[len(qa_parts)] = h.source_id
                                _am_unit = f"[主动记忆] {h.title}\n{content}"
                                qa_parts.append(_am_unit)
                                part_meta.setdefault(_am_unit, (h.source_id, h.kind))
                            else:
                                _q_unit = f"[{h.kind}] {content}"
                                qa_parts.append(_q_unit)
                                part_meta.setdefault(_q_unit, (h.source_id, h.kind))
                        # 2026-08-16 数量控制 v3 (混合): 数量 N + 每维保底字符 FLOOR 双约束 (先到先停)
                        # 微集实测: 纯数量 6/6/3=61.0%, 4/4/4=62.0%, 均低于字符配额 63.0%
                        # — 纯数量下大卡仍吃总预算(4张大卡=8000)挤掉 QA 兜底。
                        # 混合: 小单元数量主导(4张卡), 大单元保底兜底(每维≥2000字符)。
                        _inj = self.config.get("inject") or {}
                        N_QA = int(_inj.get("qa", 4))
                        N_ANCHOR = int(_inj.get("anchor", 4))
                        N_TOPIC = int(_inj.get("topic", 4))
                        prefix = "[以下为与当前话题相关的过往对话/笔记片段；若信息不足，请如实说明，不要编造]"
                        sep = "\n\n"
                        # yin 是独立记忆维度：先取完整段落，再从总预算预留完整 unit。
                        # 两段整体放不下时退到一段；单段仍放不下则整块跳过，绝不切片。
                        yin_block = self._recall_yin_segments(query, embed_cfg, limit=2, q_emb=q_emb, deadline=deadline)
                        if yin_block and len(prefix) + len(sep) + len(yin_block) > MAX_INJECT_CHARS:
                            yin_block = self._recall_yin_segments(query, embed_cfg, limit=1, q_emb=q_emb, deadline=deadline)
                        if yin_block and len(prefix) + len(sep) + len(yin_block) > MAX_INJECT_CHARS:
                            logger.debug(
                                "prefetch_to_context_block: 单个完整 yin 块也超上限 (yin_len=%d, max=%d)",
                                len(yin_block), MAX_INJECT_CHARS,
                            )
                            yin_block = ""
                        yin_reserve = len(yin_block) + len(sep) if yin_block else 0
                        # 选择阶段就预留最终输出中的 prefix、完整 yin unit 和每个内容
                        # unit 前的分隔符；不能等选完后才二次跳过大卡。
                        budget = MAX_INJECT_CHARS - len(prefix) - yin_reserve
                        unit_sep_cost = len(sep)
                        seen_content_parts: set[str] = set()
                        c_qa: list[str] = []
                        c_anchor: list[str] = []
                        c_topic: list[str] = []
                        # 2026-08-18 follow-up FU3: 主循环用 selected 索引集
                        # 记录实际已选候选 (continue 跳过的候选不被记录),
                        # 弹性补充按 selected 排除已选项 — 避免主循环
                        # 选了小卡后, 弹性 fallback 又从 pool[len(cur):]
                        # 把同一卡加一次的重复 bug.
                        sel_qa: set[int] = set()
                        sel_anchor: set[int] = set()
                        sel_topic: set[int] = set()
                        # 贪心放入 — 整条 topic/anchor/qa 块作为一个 unit, 放不下就跳,
                        # 不切 body. (旧 floor 软预算只在 max_chars 未 override 时保留。)
                        #
                        # 2026-08-18 follow-up FU2: 超预算/超过 floor 的当前候选必须
                        # `continue` 跳过 (而不是 `break` 整个循环), 后续候选继续尝试.
                        # 仅"数量上限"才允许 `break`. 主循环对实际入选候选
                        # 记录其 pool 索引到 sel_* 集合, 弹性补充按 sel_*
                        # 显式排除已选项, 不会重复添加同一字符串.
                        for i, p in enumerate(qa_parts):
                            if len(c_qa) >= N_QA:
                                break
                            if p in seen_content_parts:
                                continue
                            if budget - (len(p) + unit_sep_cost) < 0:
                                continue  # 超预算 → 跳过本候选, 继续试下一个
                            if QA_FLOOR and sum(len(x) for x in c_qa) + len(p) > QA_FLOOR:
                                continue  # 超 floor → 跳过本候选, 继续试下一个
                            c_qa.append(p)
                            seen_content_parts.add(p)
                            sel_qa.add(i)
                            budget -= len(p) + unit_sep_cost
                        # Try the remaining space before borrowing from the QA
                        # tail. Keep the first selected QA unit in either case.
                        from .config_model import resolve_m2_option
                        if (
                            resolve_m2_option(self.config, "m2_qa_tail_reclaim", True)
                            and passage_ids_by_index
                            and sel_qa.isdisjoint(passage_ids_by_index)
                        ):
                            qa_tail = sorted(sel_qa, reverse=True)[:-1]
                            passage_order = sorted(
                                passage_ids_by_index,
                                key=lambda i: len(qa_parts[i]) + unit_sep_cost > budget,
                            )
                            for i in passage_order:
                                p = qa_parts[i]
                                if p in seen_content_parts:
                                    continue
                                cost = len(p) + unit_sep_cost
                                available = budget
                                released_indices: list[int] = []
                                for qa_index in qa_tail:
                                    if cost <= available:
                                        break
                                    available += len(qa_parts[qa_index]) + unit_sep_cost
                                    released_indices.append(qa_index)
                                if cost > available:
                                    logger.debug(
                                        "explicit memory passage exceeds remaining injection budget "
                                        "source_id=%s needed_chars=%d remaining_chars=%d reclaimable_chars=%d",
                                        passage_ids_by_index[i], cost, max(0, budget), available - budget,
                                    )
                                    continue
                                if released_indices:
                                    for qa_index in released_indices:
                                        seen_content_parts.remove(c_qa.pop())
                                        sel_qa.remove(qa_index)
                                    logger.debug(
                                        "explicit memory passage fitted by releasing QA tail "
                                        "source_id=%s needed_chars=%d remaining_chars=%d "
                                        "released_chars=%d released_units=%d",
                                        passage_ids_by_index[i], cost, budget,
                                        available - budget, len(released_indices),
                                    )
                                c_qa.append(p)
                                seen_content_parts.add(p)
                                sel_qa.add(i)
                                budget = available - cost
                                break
                        for i, p in enumerate(anchor_parts):
                            if len(c_anchor) >= N_ANCHOR:
                                break
                            if p in seen_content_parts:
                                continue
                            if budget - (len(p) + unit_sep_cost) < 0:
                                continue  # 超预算 → 跳过本候选, 继续试下一个
                            if ANCHOR_FLOOR and sum(len(x) for x in c_anchor) + len(p) > ANCHOR_FLOOR:
                                continue  # 超 floor → 跳过本候选, 继续试下一个
                            c_anchor.append(p)
                            seen_content_parts.add(p)
                            sel_anchor.add(i)
                            budget -= len(p) + unit_sep_cost
                        for i, p in enumerate(topic_parts):
                            if len(c_topic) >= N_TOPIC:
                                break
                            if p in seen_content_parts:
                                continue
                            if budget - (len(p) + unit_sep_cost) < 0:
                                continue  # 超预算 → 跳过本候选, 继续试下一个 (e.g. 大卡 → 小卡仍可入)
                            if TOPIC_FLOOR and sum(len(x) for x in c_topic) + len(p) > TOPIC_FLOOR:
                                continue  # 超 floor → 跳过本候选, 继续试下一个
                            c_topic.append(p)
                            seen_content_parts.add(p)
                            sel_topic.add(i)
                            budget -= len(p) + unit_sep_cost
                        # 弹性: 剩余预算按优先级补 (qa → anchor → topic).
                        # 2026-08-18 follow-up FU3: 不能用 pool[len(cur):] —
                        # pool/cur 是不同列表, len(cur) 不等于 pool 中实际
                        # 已选位置, 大卡 skip 后会把同一个已选小卡重复加入.
                        # 正确做法: 用 selected 索引集 (sel_*) 显式排除已选项,
                        # 并对超预算候选 continue (不阻断后续更小的候选).
                        if budget > 200:
                            for pool, cur, sel in [
                                (qa_parts, c_qa, sel_qa),
                                (anchor_parts, c_anchor, sel_anchor),
                                (topic_parts, c_topic, sel_topic),
                            ]:
                                for i, p in enumerate(pool):
                                    if i in sel:
                                        continue  # 排除主循环已选
                                    if p in seen_content_parts:
                                        continue  # 跨维度精确去重
                                    if budget - (len(p) + unit_sep_cost) < 0:
                                        continue  # 超预算 → 跳过本候选, 继续试下一个
                                    cur.append(p)
                                    sel.add(i)
                                    seen_content_parts.add(p)
                                    budget -= len(p) + unit_sep_cost
                        content_parts = c_qa + c_anchor + c_topic
                        if not content_parts and not yin_block:
                            return ""
                        # 选择阶段已经把 prefix/分隔符/完整 yin unit 计入 budget；这里保留
                        # MAX_INJECT_CHARS 作为最终拼接的硬上限。
                        planned_parts = [prefix] + content_parts
                        chosen: list[str] = []
                        running_len = 0
                        for unit in planned_parts:
                            unit_len = len(unit)
                            sep_cost = len(sep) if chosen else 0
                            if running_len + sep_cost + unit_len > MAX_INJECT_CHARS:
                                # 完整单元超过剩余预算 → 跳过, 不切字符串
                                logger.debug(
                                    "prefetch_to_context_block: 跳超额 unit (unit_len=%d, remain=%d)",
                                    unit_len, MAX_INJECT_CHARS - running_len,
                                )
                                if trace is not None and unit != prefix:
                                    _uid, _ = part_meta.get(unit, ("", ""))
                                    if _uid:
                                        try:
                                            fn = getattr(trace, "drop", None)
                                            if callable(fn):
                                                fn(_uid, "CHAR_BUDGET", stage="injection")
                                        except Exception:
                                            pass
                                continue
                            chosen.append(unit)
                            running_len += sep_cost + unit_len
                        if not chosen or (all(u == prefix for u in chosen) and not yin_block):
                            return ""
                        block = sep.join(chosen)
                        _yin_included = False
                        # yin: 已在选择阶段预留，作为一个完整 unit 放入；不再二次计算/切片。
                        if yin_block:
                            sep_cost = len(sep) if block else 0
                            if running_len + sep_cost + len(yin_block) <= MAX_INJECT_CHARS:
                                block = block + sep + yin_block
                                running_len += sep_cost + len(yin_block)
                                _yin_included = True
                            else:
                                logger.debug(
                                    "prefetch_to_context_block: 预留后的 yin 块仍无法放入 (yin_len=%d, remain=%d)",
                                    len(yin_block), MAX_INJECT_CHARS - running_len,
                                )
                        if trace is not None:
                            _inj_fn = getattr(trace, "injection_position", None)
                            _inj_done = getattr(trace, "inject", None)
                            _pos = 0
                            _off = 0
                            for _ci, _cunit in enumerate(chosen):
                                if _ci > 0:
                                    _off += len(sep)
                                if _cunit != prefix:
                                    _pos += 1
                                    _uid, _ukind = part_meta.get(_cunit, ("anchor", "anchor"))
                                    if callable(_inj_fn):
                                        try:
                                            _inj_fn(_uid, position=_pos, char_offset=_off, char_len=len(_cunit), unit_kind=_ukind)
                                        except Exception:
                                            pass
                                    if _uid and _uid != "anchor" and callable(_inj_done):
                                        try:
                                            _inj_done(_uid, char_count=len(_cunit))
                                        except Exception:
                                            pass
                                _off += len(_cunit)
                            if _yin_included and callable(_inj_fn):
                                try:
                                    _inj_fn("yin", position=_pos + 1, char_offset=_off + len(sep), char_len=len(yin_block), unit_kind="yin")
                                except Exception:
                                    pass
                        # 2026-08-26: 图谱关联提示已砍 (三轮消融 A−B=+0.010 p≈0.79 不显著,
                        # 语义图与主召回结构性冗余) — 见 docs/graph-ablation-20260825.md。
                        # 表 v3_graph_edges/nodes 保留离线分析用, 召回链路不再注入。
                        return block
                    logger.debug("prefetch_to_context_block: recall_pool 空, 直接返回空")
                    return ""
                except PrefetchDeadlineExceeded:
                    raise
                except ValueError:
                    raise
                except Exception as _me:
                    logger.debug("prefetch_to_context_block recall_pool 失败, 落旧路: %s", str(_me)[:100])
        except PrefetchDeadlineExceeded:
            _rollback_dedupe_state()
            raise
        except ValueError:
            raise
        except Exception:
            pass
        # 旧路兜底
        try:
            cfg = self.config
            embed_cfg = safe_embed_cfg(cfg)
            q_emb = None
            if embed_cfg is not None:
                if deadline is None:
                    q_emb = call_query_embedding(query, embed_cfg, cache=True)
                else:
                    deadline.check(context="legacy context embedding")
                    q_emb = call_query_embedding(
                        query, embed_cfg,
                        cache=True,
                        timeout=max(0.001, min(3.0, deadline.remaining())),
                        retries=0,
                    )
            index = self.store.get_index()
            return prefetch_to_context_block(
                query, 5, cfg, index.get("files", {}), self.pg, q_emb,
                pg_was_connected=self._pg_was_connected, is_new_session=is_new,
                core=self, max_chars=max_chars, deadline=deadline,
            )
        except PrefetchDeadlineExceeded:
            _rollback_dedupe_state()
            raise

    def _attach_qa_timestamps(self, body: str, conn: Any = None, *, deadline=None) -> str:
        """v2 时间戳回填 (2026-08-14) — 主题卡 body 的 QA id 引用附加日期

        conv-50:0 案例: body 引用 [5904] 但无日期 → 模型看到消息文本无法做时间推断。
        代码级修复 (不赌 LLM 提炼): [5904] → [5904 @2023-04-20]。
        失败/无引用原样返回。
        """
        deadline = coerce_deadline(deadline)
        if deadline is not None:
            deadline.check(context="QA timestamp")
        pg = bind_store_deadline(self.pg, deadline)
        try:
            if not body or "[" not in body or not pg:
                return body
            if deadline is None and not pg.is_connected():
                return body
            ids = [int(m) for m in re.findall(r"\[(\d{3,7})\]", body)]
            if not ids:
                return body

            if conn is not None:
                with conn.cursor() as cur:
                    placeholders = ",".join(["%s"] * len(ids))
                    cur.execute(
                        f"SELECT id, timestamp FROM qa_pairs WHERE id IN ({placeholders})",
                        ids,
                    )
                    ts_map = {r[0]: r[1] for r in cur.fetchall()}
                if not ts_map:
                    return body

                def _rep(m):
                    i = int(m.group(1))
                    ts = ts_map.get(i)
                    if ts:
                        return f"[{i} @{str(ts)[:10]}]"
                    return m.group(0)

                return re.sub(r"\[(\d{3,7})\]", _rep, body)

            with _lease_pg_store(pg, deadline=deadline) as leased_conn:
                if not leased_conn:
                    return body
                with leased_conn.cursor() as cur:
                    placeholders = ",".join(["%s"] * len(ids))
                    cur.execute(
                        f"SELECT id, timestamp FROM qa_pairs WHERE id IN ({placeholders})",
                        ids,
                    )
                    ts_map = {r[0]: r[1] for r in cur.fetchall()}
                if not ts_map:
                    return body

                def _rep(m):
                    i = int(m.group(1))
                    ts = ts_map.get(i)
                    if ts:
                        return f"[{i} @{str(ts)[:10]}]"
                    return m.group(0)

                return re.sub(r"\[(\d{3,7})\]", _rep, body)
        except PrefetchDeadlineExceeded:
            raise
        except Exception:
            return body

    def _anchor_expand(self, query: str, embed_cfg: dict, q_emb: list, *, deadline=None) -> list[str]:
        """v1.3 锚点展开（印→卡判断层→卡关联QA）+ v1.4 句子级优先（note_segments）

        2026-08-15 v1.4: 命中粒度从整版印细化到印的一句话 — query 向量命中
        note_segments（[#N] 切分的句/事件段），段带 qa_id（生成时绑定的来源）→
        topic_entries 反向查卡 → 精准展开。段命中不足/无表回退整版路径（v1.3）。
        """
        deadline = coerce_deadline(deadline)
        if deadline is not None:
            deadline.check(context="anchor expand")
        pg = bind_store_deadline(self.pg, deadline)
        try:
            if not pg or (deadline is None and not pg.is_connected()) or not q_emb:
                return []
            with _lease_pg_store(pg, deadline=deadline) as conn:
                if not conn:
                    return []
                cur = conn.cursor()
                # ── v1.4: 句子级优先 ──
                # The production snapshot may legitimately predate this
                # optional table.  Probe it once per Core, then keep the same
                # v1.3 fallback without paying a failed round-trip each query.
                segs = []
                if getattr(self, "_note_segments_available", None) is not False:
                    try:
                        cur.execute(
                            "SELECT id, note_id, version, ref_no, qa_id, text, "
                            "embedding <=> %s::vector AS d FROM note_segments "
                            "WHERE embedding IS NOT NULL AND text IS NOT NULL "
                            "ORDER BY embedding <=> %s::vector LIMIT 4",
                            (q_emb, q_emb),
                        )
                        segs = cur.fetchall()
                        self._note_segments_available = True
                    except PrefetchDeadlineExceeded:
                        raise
                    except Exception as _note_segments_error:
                        if (
                            type(_note_segments_error).__name__ == "UndefinedTable"
                            or getattr(_note_segments_error, "pgcode", None) == "42P01"
                        ):
                            self._note_segments_available = False
                if segs:
                    parts: list[str] = []
                    used_notes: set[int] = set()
                    used_cards: set[str] = set()
                    for seg_id, note_id, version, ref_no, qa_id, text, dist in segs:
                        if dist is None or dist > 0.55:  # 句级向量距离更近 (短文本)
                            continue
                        if note_id in used_notes and qa_id is None:
                            continue
                        used_notes.add(note_id)
                        # 1. 段原文 (浓缩叙事锚点)
                        if qa_id:
                            cur.execute(
                                "SELECT timestamp FROM qa_pairs WHERE id = %s", (qa_id,))
                            row = cur.fetchone()
                            ts_str = str(row[0])[:19] if row and row[0] else ""
                            parts.append(f"[印句] [{ts_str}] {text}")
                        else:
                            parts.append(f"[印句] {text}")
                        # 2. 段来源 QA → 关联主题卡 (推理前置层: 卡 body = 跨轮浓缩关联知识)
                        if qa_id:
                            cur.execute(
                                "SELECT DISTINCT topic_id FROM topic_entries "
                                "WHERE topic_id LIKE 't_%%' AND question = ("
                                "SELECT question FROM qa_pairs WHERE id = %s) LIMIT 2",
                                (qa_id,),
                            )
                            tids = [r[0] for r in cur.fetchall()]
                            for tid in tids:
                                if tid in used_cards:
                                    continue
                                used_cards.add(tid)
                                cur.execute(
                                    "SELECT title, body FROM topics WHERE topic_id = %s", (tid,))
                                row = cur.fetchone()
                                if not row or not row[1]:
                                    continue
                                # 卡 body 全文 (跨轮关联的推理产物 — 核心注入)
                                parts.append(
                                    f"━━━ {row[0]} ━━━\n{self._attach_qa_timestamps(row[1], conn=conn, deadline=deadline)}")
                                # 3. 卡关联 QA (entries): 按与 query 相关度取, 不是 seq 前4
                                #    (卡跨轮累积, seq 前4=最早轮次旧事实 — 时间错位)
                                from .tokenizer import build_query_tokens as _bqt
                                _terms = [t for t in _bqt(query) if len(t) >= 2][:6]
                                cur.execute(
                                    "SELECT question, answer, timestamp FROM topic_entries "
                                    "WHERE topic_id = %s AND question <> ''", (tid,))
                                ent_rows = cur.fetchall()
                                if _terms and ent_rows:
                                    scored = []
                                    for q, a, ts in ent_rows:
                                        s = sum(1 for t in _terms if t in f"{q or ''} {a or ''}".lower())
                                        if s > 0:
                                            scored.append((s, q, a, ts))
                                    scored.sort(key=lambda x: -x[0])
                                    for s, q, a, ts in scored[:3]:
                                        ts2 = str(ts)[:19] if ts else ""
                                        parts.append(f"[qa] [{ts2}] Q: {q}\nA: {a}")
                                elif ent_rows:
                                    # 无词命中 → 取时间跨度代表 (首/尾各1)
                                    for q, a, ts in [ent_rows[0], ent_rows[-1]]:
                                        if not (q or "").strip():
                                            continue
                                        ts2 = str(ts)[:19] if ts else ""
                                        parts.append(f"[qa] [{ts2}] Q: {q}\nA: {a}")
                        # 4. 段来源 QA 原文 (本轮细节 + 时间戳)
                        if qa_id:
                            cur.execute(
                                "SELECT question, answer, timestamp FROM qa_pairs WHERE id = %s",
                                (qa_id,))
                            row = cur.fetchone()
                            if row and (row[0] or "").strip():
                                ts2 = str(row[2])[:19] if row[2] else ""
                                parts.append(f"[qa] [{ts2}] Q: {row[0]}\nA: {row[1]}")
                    # 5. 范围 QA 精准补漏 (v1.4.2 2026-08-15): 卡管跨轮主题, 一次性事件
                    #    (museum 案例) 不在卡 entries — 范围原文是唯一来源。但不全倒:
                    #    按 query 关键词筛选命中 QA 优先 (精准补漏, 预算内 top 8)。
                    note_ids = list(used_notes)[:2]
                    for nid in note_ids:
                        cur.execute(
                            "SELECT links::text FROM observation_notes WHERE id = %s", (nid,))
                        _row = cur.fetchone()
                        if not _row:
                            continue
                        _links = json.loads(_row[0] or "[]")
                        _qa_link = next((l for l in _links if l.get("kind") == "qa"), None)
                        if not _qa_link or not _qa_link.get("first") or not _qa_link.get("last"):
                            continue
                        cur.execute(
                            "SELECT id, question, answer, timestamp FROM qa_pairs "
                            "WHERE id BETWEEN %s AND %s ORDER BY id",
                            (_qa_link["first"], _qa_link["last"]))
                        _rows = cur.fetchall()
                        if not _rows:
                            continue
                        from .tokenizer import build_query_tokens as _bqt2
                        _t2 = [t for t in _bqt2(query) if len(t) >= 2][:8]
                        _scored = []
                        for qid, q, a, ts in _rows:
                            if not (q or "").strip():
                                continue
                            if _t2:
                                s = sum(1 for t in _t2 if t in f"{q or ''} {a or ''}".lower())
                            else:
                                s = 1
                            _scored.append((s, qid, q, a, ts))
                        _scored.sort(key=lambda x: -x[0])
                        for s, qid, q, a, ts in _scored[:8]:
                            if s <= 0:
                                continue
                            ts3 = str(ts)[:19] if ts else ""
                            parts.append(f"[qa] [{ts3}] Q: {q}\nA: {a}")
                    if parts:
                        return parts
                # ── v1.3 整版路径（句子级无命中/无表时）──
                from .tokenizer import build_query_tokens
                # 1. 向量召回印 top2 (observation_notes 全文向量, cosine distance)
                cur.execute(
                    "SELECT id, version, content, links::text, embedding <=> %s::vector AS d "
                    "FROM observation_notes WHERE embedding IS NOT NULL "
                    "ORDER BY embedding <=> %s::vector LIMIT 2",
                    (q_emb, q_emb),
                )
                notes = cur.fetchall()
                # v1.1 (2026-08-14): 停用词过滤 — what/does/her/as 等制造假命中,
                # 证据被同分挤出 top3 (conv-44:49 实锤: pets 证据排第4被丢)
                _STOP = {"what","does","her","as","when","who","where","how","was","were",
                         "is","are","did","have","has","do","the","a","an","and","or","of",
                         "to","in","on","at","for","with","your","you","their","they","she",
                         "he","it","its","that","this","these","those","not","his","him",
                         "our","we","can","could","would","will","been","being","about",
                         "there","why","which","than","then","from","into","out","over",
                         "again","once","here","all","any","both","each","few","more",
                         "most","other","some","such","only","own","same","so","too","very"}
                terms = [t for t in build_query_tokens(query) if len(t) >= 2 and t not in _STOP][:8]
                parts: list[str] = []
                for nid, version, content, links_txt, dist in notes:
                    # 阈值: 印是 3500-4300 字全文向量, 短 query 距离天然大
                    # (生产中文实测最相关 0.62-0.64, 实验英文 0.33) — 放宽到 0.70, 质量靠 QA 关键词裁剪
                    if dist is None or dist > 0.70:
                        continue
                    try:
                        links = json.loads(links_txt or "[]")
                    except Exception:
                        links = []
                    qa_link = next((l for l in links if l.get("kind") == "qa"), None)
                    tp_link = next((l for l in links if l.get("kind") == "topics"), None)
                    got = 0
                    # v1.2 (2026-08-14 用户纠正): 三段链式传播 — 印命中 → 主题卡判断层
                    # → 主题卡 body 引用的 QA 展开 (不是范围全量倒灌 = 跳过卡判断 = 偷懒)
                    # 卡 body 的 [QA id] 引用是 LLM 提炼时判断过的"相关 QA" — 精准收敛,
                    # 展开量 4-8 条/卡, 预算可控; 卡无引用时回退范围兜底 (少数场景)。
                    if tp_link:
                        tids = [t for t in (tp_link.get("topic_ids") or []) if t][:2]
                        ref_ids: list[int] = []
                        # [#N] 是观察者卡 body 的段内序号引用 → 映射到范围第 N 条 QA
                        # (2026-08-14: 不能用 first+N-1 — 范围 id 可能有空洞(其他会话穿插),
                        #  必须取范围内实际有序 id 列表再按序号取)
                        seq_ids: list[int] = []
                        if qa_link and qa_link.get("first") and qa_link.get("last"):
                            cur.execute(
                                "SELECT id FROM qa_pairs WHERE id BETWEEN %s AND %s ORDER BY id",
                                (qa_link["first"], qa_link["last"]),
                            )
                            seq_ids = [r[0] for r in cur.fetchall()]
                        for tid in tids:
                            cur.execute(
                                "SELECT title, body FROM topics WHERE topic_id = %s", (tid,),
                            )
                            row = cur.fetchone()
                            if not row or not row[1]:
                                continue
                            # 卡 body 时间戳回填 (v2) + 收集 QA 引用
                            body_ts = self._attach_qa_timestamps(row[1], conn=conn, deadline=deadline)
                            parts.append(f"━━━ {row[0]} ━━━\n{body_ts}")
                            got += 1
                            # v1.3 (2026-08-14): 卡→QA 关联优先用 topic_entries (代码向量匹配,
                            # 8/7 方案A — obs:xxx:vector:0.6x 可靠); [#N] 解析降为兜底。
                            # 评测库 8/14 建库漏拷 entries 导致评测环境断链 — 已补拷 4240 条。
                            cur.execute(
                                "SELECT question, answer, timestamp FROM topic_entries "
                                "WHERE topic_id = %s AND question <> '' ORDER BY seq LIMIT 6",
                                (tid,),
                            )
                            ent_rows = cur.fetchall()
                            if ent_rows:
                                for q, a, ts in ent_rows:
                                    if not (q or "").strip():
                                        continue
                                    ts_str = str(ts)[:19] if ts else ""
                                    parts.append(f"[qa] [{ts_str}] Q: {q}\nA: {a}")
                                    got += 1
                                continue  # entries 已覆盖, 不解析 [#N]
                            # 兜底: 无 entries → 解析卡 body [#N] 段内序号
                            if seq_ids:
                                for m in re.finditer(r"\[#(\d+)\]", row[1]):
                                    n = int(m.group(1))
                                    if 1 <= n <= len(seq_ids):
                                        ref_ids.append(seq_ids[n - 1])
                            # 格式2: [数字] 直接 QA id (聚簇卡格式)
                            ref_ids += [int(m) for m in re.findall(r"\[(\d{3,7})\]", row[1])]
                        if ref_ids:
                            ref_ids = list(dict.fromkeys(ref_ids))[:12]
                            ph = ",".join(["%s"] * len(ref_ids))
                            cur.execute(
                                f"SELECT id, question, answer, timestamp FROM qa_pairs "
                                f"WHERE id IN ({ph}) ORDER BY id", ref_ids,
                            )
                            for qid, q, a, ts in cur.fetchall():
                                if not (q or "").strip():
                                    continue
                                ts_str = str(ts)[:19] if ts else ""
                                parts.append(f"[qa] [{ts_str}] Q: {q}\nA: {a}")
                                got += 1
                            # v1.2.1 (2026-08-14): 卡引用展开后, 范围 QA 补充 (证据保底)
                            # Calvin Tokyo 案例: 证据 5921 不在命中印范围(6022-6051) — 印命中
                            # 是话题相关而非证据所在段。卡引用(LLM判断) + 范围(印提炼来源)
                            # 合并注入, 预算内由主路径 total_len 截断, 卡引用优先。
                            if qa_link and qa_link.get("first") and qa_link.get("last"):
                                cur.execute(
                                    "SELECT id, question, answer, timestamp FROM qa_pairs "
                                    "WHERE id BETWEEN %s AND %s AND id NOT IN ("
                                    + ",".join(["%s"] * len(ref_ids)) + ") ORDER BY id",
                                    [qa_link["first"], qa_link["last"]] + ref_ids,
                                )
                                for qid, q, a, ts in cur.fetchall():
                                    if not (q or "").strip():
                                        continue
                                    ts_str = str(ts)[:19] if ts else ""
                                    parts.append(f"[qa] [{ts_str}] Q: {q}\nA: {a}")
                                    got += 1
                        else:
                            # 兜底: 卡无 QA 引用 → 范围全量 (卡没提炼出关联时, 宁全勿漏)
                            if qa_link and qa_link.get("first") and qa_link.get("last"):
                                cur.execute(
                                    "SELECT id, question, answer, timestamp FROM qa_pairs "
                                    "WHERE id BETWEEN %s AND %s ORDER BY id",
                                    (qa_link["first"], qa_link["last"]),
                                )
                                for qid, q, a, ts in cur.fetchall():
                                    if not (q or "").strip():
                                        continue
                                    ts_str = str(ts)[:19] if ts else ""
                                    parts.append(f"[qa] [{ts_str}] Q: {q}\nA: {a}")
                                    got += 1
                    elif qa_link and qa_link.get("first") and qa_link.get("last"):
                        # 无 topics 链接的印 → 范围兜底
                        cur.execute(
                            "SELECT id, question, answer, timestamp FROM qa_pairs "
                            "WHERE id BETWEEN %s AND %s ORDER BY id",
                            (qa_link["first"], qa_link["last"]),
                        )
                        for qid, q, a, ts in cur.fetchall():
                            if not (q or "").strip():
                                continue
                            ts_str = str(ts)[:19] if ts else ""
                            parts.append(f"[qa] [{ts_str}] Q: {q}\nA: {a}")
                            got += 1
                    # 4. 印段本身 (前 600 字) — 只有该印有展开内容时才附带, 防噪声
                    if content and got > 0:
                        parts.append(f"━━━ 印({version}) ━━━\n{content[:600]}")
                return parts
        except PrefetchDeadlineExceeded:
            raise
        except Exception:
            return []

    def _graph_related_hint(self, hits: list) -> str:
        """[RETIRED 2026-08-26] 图谱关联提示已砍 (三轮消融不显著, 语义图与主召回冗余)。

        保留空壳方法: 测试桩 patch.object(core, "_graph_related_hint") 仍引用此名,
        删方法会让旧测试 AttributeError。返回空串 = 召回链路不再有图谱注入。
        复活路径 (观察者提炼时顺带输出关联卡) 见 docs/graph-ablation-20260825.md。
        """
        return ""

    def _recall_yin_segments(self, query: str, embed_cfg: dict, limit: int = 2,
                             *, q_emb=None, deadline=None) -> str:
        """印段落召回 — effective 池 (pool_role='yin_segment') 段落级向量匹配

        复用上游 query embedding (cache 命中即零成本)，再跑 1 次 PG 向量查询 (秒级)。
        传入 q_emb 时直接使用上游算好的向量 — 不再调 call_embedding,
        避免 prefetch 与本路径算两次 embedding (第二次 cache key 不同会真的发请求)。
        q_emb=None 表示上游 embedding 已失败 — 不为 yin 再发第二个请求,
        避免实时 P95 被重复失败/重试放大。命中段落附 metadata.topic_ids (主题卡链接)
        — 链式召回可展开。失败/超预算静默返回空 — 不阻塞主路径。

        注: embed_cfg 参数保留兼容性 — 当前实现不依赖它做二次 embedding.
        """
        deadline = coerce_deadline(deadline)
        if deadline is not None:
            deadline.check(context="yin segments")
        pg = bind_store_deadline(self.pg, deadline)
        try:
            from .embedding import call_embedding  # noqa: F401  # 保留 import: 兼容外部 monkey-patch 时仍能找到符号
            if not pg:
                return ""
            if deadline is None and not pg.is_connected():
                return ""
            if q_emb is None:
                # 上游 embedding 已失败 — 不再尝试, 避免 P95 被放大
                logger.debug("_recall_yin_segments: 上游 q_emb=None, 跳过")
                return ""
            # ── M03 (derived correction propagation): suppress invalidated yin
            # paragraphs. Injection-layer only, id-level (the SELECT now carries
            # the paragraph ``id``); a sidecar read failure fails OPEN but is
            # surfaced via the warning marker.
            from .derived_suppression import (
                DERIVED_KIND_YIN_PARAGRAPH as _M03_KIND_YIN,
                log_degraded as _m03_log_degraded,
                read_suppression as _m03_read_suppression,
                suppress_yin_hits as _m03_suppress_yin_hits,
            )
            _yin_suppression = _m03_read_suppression(self.pg, _M03_KIND_YIN)
            _m03_log_degraded(_yin_suppression, "yin paragraph recall")
            hits = pg.search_effective(q_emb, pool_role="yin_segment", limit=limit)
            if not hits:
                return ""
            hits = _m03_suppress_yin_hits(hits, _yin_suppression)
            if not hits:
                return ""
            lines = ["[印段落] "]
            for hit in hits:
                title = hit.get("title", "")
                cos = hit.get("cosine", 0.0)
                lines.append(f"- {title} (cos={cos:.3f})")
                body = (hit.get("content") or "").strip()
                if body:
                    lines.append(f"  {body}")  # 2026-08-09: 去 [:200] 截断 — 用户红线"不能截断", 印段落全文注入
            return "\n".join(lines)
        except PrefetchDeadlineExceeded:
            raise
        except Exception as e:
            logger.debug("_recall_yin_segments 失败: %s", _safe_err(e)[:100])
            return ""

    # ── 统一注入 ──

    def get_injector(self, strategy: str | None = None) -> MemoryInjector:
        """获取统一注入器（lazy init）

        Args:
            strategy: 可选, 覆盖默认 strategy (首次创建时生效)
        """
        if self._injector is None:
            self._injector = MemoryInjector(self, strategy=strategy or "identity_first")
        return self._injector

    def build_memory_context(self, query: str = "", strategy: str | None = None,
                             session_id: str = "", *, deadline=None) -> str:
        """统一注入入口——替换手动调 prefetch + system_prompt_block

        Args:
            query: 当前场景的查询 (空串=仅身份锚点)
            strategy: 可选, 临时指定注入策略
            session_id: 可选, 当前 session id — 用于首轮召回幂等。
                        同一 session_id 在 reset 之前只做一次首轮召回注入。
                        旧调用不传 session_id 时行为保持兼容。

        Returns:
            合并后的注入字符串 (identity + recall + 首轮召回)
        """
        deadline = coerce_deadline(deadline)
        session_id = session_id or getattr(self, "_active_session_id", "")
        read_context = recall_read_context(getattr(self, "config", None), session_id=session_id)
        _t0 = time.monotonic()
        _inj_ref = None
        _raw_trace = None
        _trace_sink = None
        _char_budget = 10000
        try:
            from .delivery_baseline import create_delivery_trace
            from .injector import _read_max_chars

            _char_budget = _read_max_chars(self)
            _raw_trace, _trace_sink = create_delivery_trace(max_chars=_char_budget)
        except Exception:
            _raw_trace = None
            _trace_sink = None

        def _record_delivery(*, delivered_chars: int, timed_out: bool = False, timeout_context: str = "") -> None:
            try:
                from .delivery_baseline import build_receipt_from_trace, get_delivery_baseline_tracker

                _derived_status = {}
                _supp_degraded = False
                if _inj_ref is not None:
                    _derived_status = getattr(_inj_ref, "last_derived_context_status", None) or {}
                    _supp_degraded = bool(getattr(_inj_ref, "last_suppression_degraded", False))
                if not _derived_status:
                    _derived_status = getattr(self, "_derived_context_status", None) or {}
                _host_val = ""
                if read_context is not None:
                    _host_val = str(getattr(read_context, "host", "") or "")
                _rec = build_receipt_from_trace(
                    _raw_trace,
                    session_id=session_id,
                    entry_point="prefetch_to_context_block" if read_context is not None else "build_memory_context",
                    host=_host_val,
                    strategy=str(strategy or getattr(_inj_ref, "_strategy", "") or ""),
                    scope_mode="scoped" if read_context is not None else "unscoped",
                    char_budget=_char_budget,
                    delivered_chars=delivered_chars,
                    derived_context_status=_derived_status,
                    suppression_degraded=_supp_degraded,
                    timed_out=timed_out,
                    timeout_context=timeout_context,
                    elapsed_ms=(time.monotonic() - _t0) * 1000.0,
                )
                get_delivery_baseline_tracker().record(_rec)
            except Exception:
                pass

        with self._user_recall_priority():
            try:
                if deadline is not None:
                    deadline.check(context="build_memory_context")
                if read_context is not None:
                    checkpoint_id = ""
                    checkpoint_block = ""
                    sctx = self.get_session_context(session_id, create=True) if session_id else None
                    _cfg_obj = getattr(self, "_config", None) or getattr(self, "config", None)
                    _pf_obj = _cfg_obj.get("prefetch") if isinstance(_cfg_obj, dict) else getattr(_cfg_obj, "prefetch", None)
                    _cp_enabled = True
                    if _pf_obj is not None:
                        _cp_enabled = bool(
                            _pf_obj.get("include_session_checkpoint", True)
                            if isinstance(_pf_obj, dict)
                            else getattr(_pf_obj, "include_session_checkpoint", True)
                        )
                    if _cp_enabled and session_id and callable(getattr(self, "get_latest_session_checkpoint", None)):
                        try:
                            raw_cp = self.get_latest_session_checkpoint(
                                session_id,
                                project_id=read_context.project_id,
                                agent_id=read_context.agent_id,
                            )
                        except Exception:
                            raw_cp = None
                        if isinstance(raw_cp, dict):
                            cp_id_cand = str(raw_cp.get("checkpoint_id") or "").strip()
                            last_cp_id = (
                                sctx.injection_dedupe.get("last_checkpoint_id", "")
                                if sctx is not None and hasattr(sctx, "injection_dedupe")
                                else ""
                            )
                            if cp_id_cand and cp_id_cand != last_cp_id:
                                try:
                                    from .session_checkpoint import SessionCheckpoint
                                    formatted_cp = SessionCheckpoint.from_dict(raw_cp).format_context_block(
                                        max_chars=min(1800, _char_budget)
                                    )
                                except Exception:
                                    formatted_cp = ""
                                if formatted_cp and len(formatted_cp) <= _char_budget:
                                    checkpoint_id = cp_id_cand
                                    checkpoint_block = formatted_cp

                    recall_budget = _char_budget
                    if checkpoint_block:
                        recall_budget = max(0, _char_budget - len(checkpoint_block) - 2)

                    recall_block = ""
                    _scoped_timed_out = False
                    _scoped_timeout_ctx = ""
                    if query and query.strip() and recall_budget > 0:
                        try:
                            try:
                                recall_block = self.prefetch_to_context_block(
                                    query, session_id, max_chars=recall_budget,
                                    deadline=deadline, read_context=read_context,
                                    trace=_trace_sink,
                                )
                            except TypeError:
                                try:
                                    recall_block = self.prefetch_to_context_block(
                                        query, session_id, deadline=deadline, read_context=read_context,
                                        trace=_trace_sink,
                                    )
                                except TypeError:
                                    recall_block = self.prefetch_to_context_block(
                                        query, session_id, deadline=deadline, read_context=read_context,
                                    )
                        except PrefetchDeadlineExceeded as _sp_pde:
                            if checkpoint_block:
                                recall_block = ""
                                _scoped_timed_out = True
                                _scoped_timeout_ctx = str(getattr(_sp_pde, "context", "") or "")
                                logger.warning(
                                    "build_memory_context (scoped): 召回超时 (context=%s); 降级交付任务检查点",
                                    _scoped_timeout_ctx or "-",
                                )
                            else:
                                raise

                    chosen_scoped: list[str] = []
                    if checkpoint_block:
                        chosen_scoped.append(checkpoint_block)
                    if recall_block:
                        sep_cost = 2 if chosen_scoped else 0
                        if sep_cost + len(recall_block) <= _char_budget - sum(len(p) for p in chosen_scoped):
                            chosen_scoped.append(recall_block)

                    _out = "\n\n".join(chosen_scoped)
                    if checkpoint_block and checkpoint_block in chosen_scoped and checkpoint_id:
                        if sctx is not None and hasattr(sctx, "injection_dedupe"):
                            sctx.injection_dedupe["last_checkpoint_id"] = checkpoint_id
                        if _trace_sink is not None:
                            if recall_block and recall_block in chosen_scoped:
                                _shift_fn = getattr(_trace_sink, "shift_injection_offsets", None)
                                if callable(_shift_fn):
                                    try:
                                        _shift_fn(len(checkpoint_block) + 2)
                                    except Exception:
                                        pass
                            _inj_pos_fn = getattr(_trace_sink, "injection_position", None)
                            if callable(_inj_pos_fn):
                                try:
                                    _inj_pos_fn(
                                        "checkpoint",
                                        position=0,
                                        char_offset=0,
                                        char_len=len(checkpoint_block),
                                        unit_kind="checkpoint",
                                    )
                                except Exception:
                                    pass
                    _record_delivery(
                        delivered_chars=len(_out or ""),
                        timed_out=_scoped_timed_out,
                        timeout_context=_scoped_timeout_ctx,
                    )
                    return _out
                if strategy is not None:
                    # 临时策略, 不影响 injector 内部缓存
                    _inj_ref = MemoryInjector(self, strategy=strategy)
                else:
                    _inj_ref = self.get_injector()
                _call_kw: dict[str, Any] = {"session_id": session_id}
                if deadline is not None:
                    _call_kw["deadline"] = deadline
                if _trace_sink is not None:
                    _call_kw["trace"] = _trace_sink
                try:
                    _out = _inj_ref.build_context(query, **_call_kw)
                except TypeError:
                    _call_kw.pop("trace", None)
                    _out = _inj_ref.build_context(query, **_call_kw)
                _inj_timed_out = bool(getattr(_inj_ref, "last_recall_timed_out", False))
                _inj_timeout_ctx = (
                    str(getattr(_inj_ref, "last_recall_timeout_context", "") or "")
                    if _inj_timed_out
                    else ""
                )
                _record_delivery(
                    delivered_chars=len(_out or ""),
                    timed_out=_inj_timed_out,
                    timeout_context=_inj_timeout_ctx,
                )
                return _out
            except PrefetchDeadlineExceeded as _pde:
                _record_delivery(
                    delivered_chars=0,
                    timed_out=True,
                    timeout_context=str(getattr(_pde, "context", "") or ""),
                )
                raise

    def get_delivery_baseline(self, *, session_id: str = "*", limit: int = 10) -> dict:
        """Return sanitized recent delivery receipts and aggregate summary."""
        from .delivery_baseline import get_delivery_baseline_tracker

        sid = str(session_id or "*").strip() or "*"
        tracker = get_delivery_baseline_tracker()
        return {
            "success": True,
            "session_id": sid,
            "summary": tracker.summary(session_id=sid, window=50),
            "recent": tracker.recent(session_id=sid, limit=limit),
        }

    def reset_injector(self, session_id: str | None = None) -> None:
        """Reset injection dedupe for one session (or the active legacy session)."""
        if self._injector is not None:
            self._injector.reset(session_id=session_id)

    def get_message_context(self, source_id: str, read_context: Any = None) -> str:
        """按 source_id 取原文 — PG 优先, 文件兜底"""
        import json as _json
        cfg = getattr(self, "_config", None) or getattr(self, "config", None) or {}
        if read_context is None:
            active_sid = str(getattr(self, "_active_session_id", "") or "").strip()
            read_context = recall_read_context(cfg, session_id=active_sid)
        is_scoped = read_context is not None and not getattr(read_context, "unrestricted", False)
        if self.pg:
            try:
                if read_context is not None:
                    result = self.pg.get_message_context(source_id, read_context=read_context)
                else:
                    result = self.pg.get_message_context(source_id)
                if result:
                    return _json.dumps({"success": True, "source_id": source_id, "content": result["content"], "metadata": result["metadata"]}, ensure_ascii=False)
            except Exception:
                pass
            try:
                if read_context is not None:
                    row = self.pg.get_card_by_source_id(source_id, read_context=read_context)
                else:
                    row = self.pg.get_card_by_source_id(source_id)
                if row:
                    return _json.dumps({"success": True, "source_id": source_id, "content": row.get("content", ""), "metadata": {}}, ensure_ascii=False)
            except Exception:
                pass
        if not is_scoped:
            try:
                from .j_writer import get_message_context as j_get
                result = j_get(source_id, cfg)
                if result:
                    return _json.dumps({"success": True, "source_id": source_id, "session_id": result["session_id"], "content": result["content"]}, ensure_ascii=False)
            except Exception:
                pass
        return _json.dumps({"success": False, "error": f"source_id 未找到: {source_id}"}, ensure_ascii=False)

    # ── 手帐 ──

    @staticmethod
    def _is_topic_v2_enabled(cfg: Any) -> bool:
        if cfg is None:
            return True
        if isinstance(cfg, dict):
            return bool((cfg.get("prefetch") or {}).get("topic_v2_mode", True))
        pf = getattr(cfg, "prefetch", None)
        if pf is not None:
            return bool(getattr(pf, "topic_v2_mode", True))
        return True

    @staticmethod
    def _is_topic_v2_backfill_enabled(cfg: Any) -> bool:
        if cfg is None:
            return False
        if isinstance(cfg, dict):
            return bool(
                (cfg.get("topic_v2") or {}).get("backfill_history")
                or (cfg.get("prefetch") or {}).get("topic_v2_backfill_history", False)
            )
        pf = getattr(cfg, "prefetch", None)
        if pf is not None:
            return bool(getattr(pf, "topic_v2_backfill_history", False))
        return False

    @staticmethod
    def _is_topic_v2_auto_effective_at_enabled(cfg: Any) -> bool:
        from .config_model import resolve_topic_v2_auto_effective_at

        return resolve_topic_v2_auto_effective_at(cfg)

    def consolidate_topics_v2(
        self,
        *,
        dry_run: bool = False,
        batch_limit: int = 100,
        use_llm: bool = True,
        embed_fn=None,
        llm_fn=None,
    ) -> dict:
        """Incrementally consolidate new PG QA rows into Topic V2 dossiers."""
        import threading as _threading
        from .config import _resolve_data_dir
        from .topic_v2 import consolidate_pg_incremental, make_gateway_llm_fn

        lock = getattr(self, "_topic_v2_lock", None)
        if lock is None:
            lock = _threading.Lock()
            self._topic_v2_lock = lock

        cfg = getattr(self, "_config", None) or getattr(self, "config", None)
        pg = getattr(self, "_pg", None) or getattr(self, "pg", None)
        if pg is None:
            return {"skipped": True, "reason": "no_pg"}

        eff_embed_fn = embed_fn
        eff_embed_model = ""
        if eff_embed_fn is None:
            embed_cfg = safe_embed_cfg(cfg) if cfg is not None else None
            if embed_cfg is None:
                return {"skipped": True, "reason": "no_embedding"}
            eff_embed_model = str(embed_cfg.get("_fingerprint") or "")
            # Routing/dossier embeddings clamp oversized text: one 400 from the provider
            # used to stop the whole consolidation worker for five recovery cycles.
            from .topic_v2 import make_routing_embed_fn

            eff_embed_fn = make_routing_embed_fn(embed_cfg, call_fn=call_embedding)

        eff_llm_fn = llm_fn
        if eff_llm_fn is None and use_llm:
            try:
                eff_llm_fn = make_gateway_llm_fn(cfg)
            except Exception:
                eff_llm_fn = None

        state_dir = _resolve_data_dir(cfg)
        backfill_history = self._is_topic_v2_backfill_enabled(cfg)
        auto_effective_at = self._is_topic_v2_auto_effective_at_enabled(cfg)
        with lock:
            result = consolidate_pg_incremental(
                pg,
                embed_fn=eff_embed_fn,
                llm_fn=eff_llm_fn,
                state_dir=state_dir,
                dry_run=bool(dry_run),
                batch_limit=max(int(batch_limit or 100), 1),
                embed_model=eff_embed_model,
                backfill_history=backfill_history,
                auto_effective_at=auto_effective_at,
            )
        if not dry_run and not (result.get("failed_qa_ids") or []):
            self._topic_v2_paused_reason = ""
            self._topic_v2_pending_recovery = False
            self._topic_v2_recovery_reset = True
        if not dry_run and int(result.get("upserted_topics") or 0) > 0:
            try:
                self._notify_topic_recall_invalidation()
            except Exception as e:
                logger.warning("consolidate_topics_v2 on_topics_commit 失败 (非阻塞): %s", _safe_err(e)[:100])
        return result

    def _ensure_topic_v2_worker(self):
        """Lazily initialize the background Topic V2 consolidation worker (compatible with __new__)."""
        import threading as _threading

        init_lock = getattr(self, "_topic_v2_worker_init_lock", None)
        if init_lock is None:
            init_lock = _threading.Lock()
            self._topic_v2_worker_init_lock = init_lock
        with init_lock:
            stop_ev = getattr(self, "_topic_v2_stop", None)
            if stop_ev is None:
                stop_ev = _threading.Event()
                self._topic_v2_stop = stop_ev
            wake_ev = getattr(self, "_topic_v2_wake", None)
            if wake_ev is None:
                wake_ev = _threading.Event()
                self._topic_v2_wake = wake_ev
            busy_ev = getattr(self, "_topic_v2_busy", None)
            if busy_ev is None:
                busy_ev = _threading.Event()
                self._topic_v2_busy = busy_ev
            worker = getattr(self, "_topic_v2_worker", None)
            if worker is None or not worker.is_alive():
                stop_ev.clear()
                worker = _threading.Thread(
                    target=self._topic_v2_worker_loop,
                    name="v3core-topic-v2-worker",
                    daemon=True,
                )
                self._topic_v2_worker = worker
                worker.start()
            return wake_ev

    def reset_topic_v2_worker_recovery(self, *, wake: bool = False) -> bool:
        """Reset Topic V2 background worker recovery budget after manual remediation."""
        self._topic_v2_recovery_reset = True
        self._topic_v2_paused_reason = ""
        self._topic_v2_pending_recovery = False
        if not wake:
            return False
        if getattr(self, "_topic_v2_stop_requested", False) or self._is_core_fenced():
            return False
        wake_ev = getattr(self, "_topic_v2_wake", None)
        worker = getattr(self, "_topic_v2_worker", None)
        has_runtime = (
            wake_ev is not None
            or worker is not None
            or getattr(self, "_live_buffer", None) is not None
            or getattr(self, "_initialized", False)
        )
        if not has_runtime:
            return False
        if worker is not None and worker.is_alive() and wake_ev is not None:
            wake_ev.set()
            return True
        if wake_ev is not None and worker is None:
            wake_ev.set()
            return True
        cfg_v2 = getattr(self, "_config", None) or getattr(self, "config", None)
        if self._is_topic_v2_enabled(cfg_v2):
            self._ensure_topic_v2_worker().set()
            return True
        return False

    def wake_topic_v2_worker(self) -> bool:
        """Wake (or lazily start) the Topic V2 worker when enabled and not paused."""
        if getattr(self, "_topic_v2_stop_requested", False) or self._is_core_fenced():
            return False
        if getattr(self, "_topic_v2_paused_reason", ""):
            return False
        cfg_v2 = getattr(self, "_config", None) or getattr(self, "config", None)
        if not self._is_topic_v2_enabled(cfg_v2):
            return
        if recall_read_context(cfg_v2) is not None:
            return False
        wake_ev = getattr(self, "_topic_v2_wake", None)
        worker = getattr(self, "_topic_v2_worker", None)
        has_runtime = (
            wake_ev is not None
            or worker is not None
            or getattr(self, "_live_buffer", None) is not None
            or getattr(self, "_initialized", False)
        )
        if not has_runtime:
            return False
        if wake_ev is not None and worker is None:
            wake_ev.set()
            return True
        self._ensure_topic_v2_worker().set()
        return True

    def get_topic_v2_status(self) -> dict:
        """Return a compact Topic V2 health & worker status snapshot."""
        from .topic_v2 import get_topic_v2_health_snapshot

        cfg = getattr(self, "_config", None) or getattr(self, "config", None)
        pg = getattr(self, "_pg", None) or getattr(self, "pg", None)
        return get_topic_v2_health_snapshot(cfg, pg=pg, core=self)

    def retry_topic_v2_dead_letters(
        self,
        qa_ids=None,
        *,
        all_dead_letters: bool = False,
        dry_run: bool = False,
        wake: bool = True,
    ) -> dict:
        """Re-enqueue dead-lettered QAs and wake the live Topic V2 worker."""
        from .config import _resolve_data_dir
        from .topic_v2 import retry_dead_letter_qas

        cfg = getattr(self, "_config", None) or getattr(self, "config", None)
        pg = getattr(self, "_pg_pool", None) or getattr(self, "_pg", None)
        if pg is None and getattr(self, "_initialized", False):
            pg = getattr(self, "pg", None)
        state_dir = _resolve_data_dir(cfg)
        return retry_dead_letter_qas(
            pg,
            state_dir,
            qa_ids=qa_ids,
            all_dead_letters=all_dead_letters,
            dry_run=dry_run,
            core=self,
            wake=wake,
        )

    def _has_topic_v2_pending_work(self) -> bool:
        """Read-only check used by the worker fallback poll for missed/cross-process QAs."""
        from .config import _resolve_data_dir
        from .topic_v2 import has_topic_v2_pending_work

        pg = getattr(self, "_pg_pool", None) or getattr(self, "_pg", None)
        if pg is None and getattr(self, "_initialized", False):
            pg = getattr(self, "pg", None)
        if pg is None:
            return False
        cfg = getattr(self, "_config", None) or getattr(self, "config", None)
        state_dir = _resolve_data_dir(cfg)
        return has_topic_v2_pending_work(pg, state_dir)

    def _topic_v2_worker_loop(self) -> None:
        from .topic_v2 import _is_deterministic_error, _resolve_topic_v2_worker_poll_interval_s

        stop_ev = self._topic_v2_stop
        wake_ev = self._topic_v2_wake
        busy_ev = self._topic_v2_busy
        max_batches_per_wake = 20
        batch_size = 20
        retry_base = float(getattr(self, "_topic_v2_retry_base_s", 2.0))
        recovery_base = float(getattr(self, "_topic_v2_recovery_cooldown_s", 30.0))
        recovery_max = float(getattr(self, "_topic_v2_recovery_max_s", 300.0))
        max_recovery_cycles = int(getattr(self, "_topic_v2_max_recovery_cycles", 5))
        override_poll = getattr(self, "_topic_v2_poll_interval_s", None)
        if override_poll is not None:
            poll_interval = max(0.0, float(override_poll))
        else:
            cfg_v2 = getattr(self, "_config", None) or getattr(self, "config", None)
            poll_interval = _resolve_topic_v2_worker_poll_interval_s(cfg_v2)
        last_poll_at = time.monotonic()
        pending_retry_at: float | None = None
        cooldown_step = 0
        recovery_cycles = 0
        is_recovery_wake = False
        last_failed_qa_ids: tuple[int, ...] = ()
        self._topic_v2_pending_recovery = False
        self._topic_v2_paused_reason = ""

        while not stop_ev.is_set():
            wait_s = 0.5
            if poll_interval > 0.0:
                wait_s = min(wait_s, max(0.01, poll_interval))
            if pending_retry_at is not None:
                remaining = pending_retry_at - time.monotonic()
                if remaining <= 0.0:
                    pending_retry_at = None
                    is_recovery_wake = True
                    wake_ev.set()
                else:
                    wait_s = min(wait_s, remaining)
            if not wake_ev.is_set():
                if not wake_ev.wait(timeout=wait_s):
                    if pending_retry_at is not None and time.monotonic() >= pending_retry_at:
                        pending_retry_at = None
                        is_recovery_wake = True
                        wake_ev.set()
                    elif (
                        poll_interval > 0.0
                        and pending_retry_at is None
                        and not getattr(self, "_topic_v2_paused_reason", "")
                        and not getattr(self, "_topic_v2_stop_requested", False)
                        and not self._is_core_fenced()
                        and (time.monotonic() - last_poll_at) >= poll_interval
                    ):
                        last_poll_at = time.monotonic()
                        try:
                            if self._has_topic_v2_pending_work():
                                wake_ev.set()
                        except Exception as _poll_e:
                            logger.debug("_topic_v2_worker fallback poll error: %s", _safe_err(_poll_e)[:100])
                    if not wake_ev.is_set():
                        continue
            while wake_ev.is_set() and not stop_ev.is_set():
                if getattr(self, "_topic_v2_recovery_reset", False):
                    self._topic_v2_recovery_reset = False
                    recovery_cycles = 0
                    cooldown_step = 0
                    pending_retry_at = None
                    last_failed_qa_ids = ()
                    self._topic_v2_paused_reason = ""
                if is_recovery_wake:
                    is_recovery_wake = False
                else:
                    # External flushes must never clear recovery_cycles/cooldown_step or bypass pause.
                    if getattr(self, "_topic_v2_paused_reason", ""):
                        wake_ev.clear()
                        continue
                    if pending_retry_at is not None and time.monotonic() < pending_retry_at:
                        wake_ev.clear()
                        continue
                busy_ev.set()
                wake_ev.clear()
                try:
                    retry_attempt = 0
                    batches = 0
                    exhausted_failure = False
                    deterministic_abort = False
                    in_ongoing_recovery = recovery_cycles > 0
                    while not stop_ev.is_set() and not getattr(self, "_topic_v2_stop_requested", False):
                        try:
                            res = self.consolidate_topics_v2(dry_run=False, batch_limit=batch_size) or {}
                        except Exception as e:
                            if _is_deterministic_error(e):
                                deterministic_abort = True
                                pending_retry_at = None
                                self._topic_v2_pending_recovery = False
                                self._topic_v2_paused_reason = f"deterministic_error:{type(e).__name__}"
                                logger.error(
                                    "_topic_v2_worker halted on deterministic error (%s): %s",
                                    type(e).__name__,
                                    _safe_err(e)[:120],
                                )
                                break
                            logger.warning("_topic_v2_worker consolidation error: %s", _safe_err(e)[:100])
                            if in_ongoing_recovery or retry_attempt >= 2:
                                exhausted_failure = True
                                break
                            if stop_ev.wait(timeout=retry_base * (2 ** retry_attempt)):
                                break
                            retry_attempt += 1
                            continue
                        failed_qas = tuple(res.get("failed_qa_ids") or ())
                        if failed_qas:
                            if (in_ongoing_recovery and failed_qas == last_failed_qa_ids) or retry_attempt >= 2:
                                last_failed_qa_ids = failed_qas
                                exhausted_failure = True
                                break
                            last_failed_qa_ids = failed_qas
                            if stop_ev.wait(timeout=retry_base * (2 ** retry_attempt)):
                                break
                            retry_attempt += 1
                            continue
                        if res.get("skipped_reason") == "pg_advisory_lock_busy":
                            logger.debug(
                                "_topic_v2_worker consolidation skipped (pg_advisory_lock_busy); attempt=%d",
                                retry_attempt,
                            )
                            if in_ongoing_recovery or retry_attempt >= 2:
                                exhausted_failure = True
                                break
                            if stop_ev.wait(timeout=retry_base * (2 ** retry_attempt)):
                                break
                            retry_attempt += 1
                            continue
                        retry_attempt = 0
                        cooldown_step = 0
                        recovery_cycles = 0
                        last_failed_qa_ids = ()
                        pending_retry_at = None
                        self._topic_v2_pending_recovery = False
                        self._topic_v2_paused_reason = ""
                        batches += 1
                        processed = int(res.get("processed_qas") or 0)
                        if processed >= batch_size:
                            if batches >= max_batches_per_wake:
                                wake_ev.set()
                                break
                            continue
                        break
                    if (
                        exhausted_failure
                        and not deterministic_abort
                        and not stop_ev.is_set()
                        and not getattr(self, "_topic_v2_stop_requested", False)
                    ):
                        if max_recovery_cycles > 0 and recovery_cycles >= max_recovery_cycles:
                            pending_retry_at = None
                            self._topic_v2_pending_recovery = False
                            self._topic_v2_paused_reason = "recovery_budget_exhausted"
                            logger.warning(
                                "_topic_v2_worker exhausted %d recovery cycles; pausing auto-recovery until manual reset",
                                max_recovery_cycles,
                            )
                        else:
                            delay = min(recovery_base * (2 ** cooldown_step), recovery_max)
                            pending_retry_at = time.monotonic() + max(0.01, delay)
                            cooldown_step = min(cooldown_step + 1, 6)
                            recovery_cycles += 1
                            self._topic_v2_pending_recovery = True
                            logger.warning(
                                "_topic_v2_worker retries exhausted; scheduled automatic recovery %d/%d in %.1fs",
                                recovery_cycles,
                                max_recovery_cycles,
                                delay,
                            )
                finally:
                    last_poll_at = time.monotonic()
                    busy_ev.clear()

    def wait_topic_v2_idle(self, timeout: float = 2.0) -> bool:
        """Wait until pending background Topic V2 flush consolidation has finished."""
        wake_ev = getattr(self, "_topic_v2_wake", None)
        busy_ev = getattr(self, "_topic_v2_busy", None)
        if wake_ev is None and busy_ev is None:
            return True
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() <= deadline:
            if (wake_ev is None or not wake_ev.is_set()) and (busy_ev is None or not busy_ev.is_set()):
                return True
            time.sleep(0.01)
        return (wake_ev is None or not wake_ev.is_set()) and (busy_ev is None or not busy_ev.is_set())

    def _stop_topic_v2_worker(self, timeout: float = 0.5) -> None:
        self._topic_v2_stop_requested = True
        stop_ev = getattr(self, "_topic_v2_stop", None)
        wake_ev = getattr(self, "_topic_v2_wake", None)
        worker = getattr(self, "_topic_v2_worker", None)
        if stop_ev is not None:
            stop_ev.set()
        if wake_ev is not None:
            wake_ev.set()
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=max(0.0, float(timeout)))

    def _on_live_flush(self, items: list):
        """LiveBuffer 刷入 PG 后的回调 — 异步唤醒后台 Topic V2 巩固线程.

        Never performs remote LLM calls on LiveBuffer's ingestion thread.
        """
        if not items:
            return
        if getattr(self, "_topic_v2_stop_requested", False):
            return
        cfg_v2 = getattr(self, "_config", None) or getattr(self, "config", None)
        if not self._is_topic_v2_enabled(cfg_v2):
            return
        if recall_read_context(cfg_v2) is not None:
            return
        wake_ev = self._ensure_topic_v2_worker()
        wake_ev.set()

    def _resolve_msg_trusted_attribution(self, msg: dict) -> tuple[str, str, str]:
        """Return normalized trusted ``(scope, project_id, agent_id)`` for one event.

        Only ``serve.py``'s validated ``_trusted_attribution`` or this Core's
        bound ``ReadContext.from_config(...)`` can grant attribution; request
        fields alone on an unscoped profile stay ``("", "", "")``.
        """
        raw = msg.get("_trusted_attribution") if isinstance(msg, Mapping) else None
        if isinstance(raw, Mapping):
            return (
                str(raw.get("scope") or "").strip().lower(),
                str(raw.get("project_id") or "").strip(),
                str(raw.get("agent_id") or "").strip(),
            )
        cfg = getattr(self, "_config", None) or getattr(self, "config", None)
        configured = ReadContext.from_config(cfg)
        if not configured.project_id and not configured.agent_id:
            return ("", "", "")
        req_scope = str(msg.get("scope") or "").strip().lower() if isinstance(msg, Mapping) else ""
        msg_sid = str(msg.get("session_id") or "").strip() if isinstance(msg, Mapping) else ""
        eff_scope, err = resolve_scoped_write_scope(cfg, configured, req_scope, session_id=msg_sid)
        if err:
            eff_scope, _ = resolve_scoped_write_scope(cfg, configured, "", session_id=msg_sid)
        return (eff_scope, configured.project_id, configured.agent_id)

    def _check_pg_event_attribution_conflict(
        self,
        host: str,
        session_id: str,
        event_id: str,
        attr: tuple[str, str, str],
    ) -> str | None:
        """Check durable PG truth for cross-process scoped attribution conflicts."""
        if not any(attr):
            return None
        pg = getattr(self, "_pg", None)
        if pg is None:
            return None
        host_key = str(host or "").strip() or "legacy"
        try:
            with _lease_pg_store(pg) as conn:
                if not conn:
                    return None
                with conn.cursor() as cur:
                    try:
                        cur.execute("SELECT to_regclass('public.conversation_stream')")
                        trow = cur.fetchone()
                        if not trow or not trow[0]:
                            return None
                    except Exception:
                        return None
                    if not has_table_scope_columns(cur, "conversation_stream"):
                        return "schema_required"
                    cur.execute(
                        "SELECT COALESCE(scope, ''), COALESCE(project_id, ''), COALESCE(agent_id, '') "
                        "FROM conversation_stream WHERE host = %s AND session_id = %s AND event_id = %s LIMIT 1",
                        (host_key, session_id, event_id),
                    )
                    row = cur.fetchone()
                    if row is None:
                        return None
                    existing = (
                        str(row[0] or "").strip().lower(),
                        str(row[1] or "").strip(),
                        str(row[2] or "").strip(),
                    )
                    return "durable" if existing == attr else "conflict"
        except Exception:
            return None

    def _enqueue_live_message_status(self, session_id: str, msg_id: str,
                                     content: str, role: str, turn_id: str,
                                     timestamp=None, tool_calls=None,
                                     tool_results=None, host: str = "",
                                     item=None) -> str:
        """Accept a live message and report WHICH state held.

        Returns ``duplicate`` / ``accepted`` / ``conflict`` / ``rejected``.
        """
        live = self.live_buffer
        _host_turn = ""
        _session_source = ""
        _attribution = None
        try:
            if item is not None and len(item) > 9:
                _host_turn = str(item[9] or "")
            if item is not None and len(item) > 10:
                _session_source = str(item[10] or "")
            if item is not None and len(item) > 11:
                _attribution = item[11]
        except Exception:
            _host_turn = ""
            _session_source = ""
            _attribution = None
        probe = getattr(live, "event_status", None)
        if callable(probe):
            _state = None
            try:
                if item is not None:
                    _state = probe(
                        session_id, msg_id, host=host, item=item,
                        attribution=_attribution,
                    )
                else:
                    _state = probe(
                        session_id, msg_id, host=host,
                        attribution=_attribution,
                    )
            except TypeError:
                try:
                    if item is not None:
                        _state = probe(session_id, msg_id, host=host, item=item)
                    else:
                        _state = probe(session_id, msg_id, host=host)
                except Exception:
                    _state = None
            except Exception:
                _state = None
            if _state == "conflict":
                return "conflict"
            if _state in ("durable", "pending"):
                return "duplicate"
        if isinstance(_attribution, (tuple, list)) and any(_attribution):
            _pg_state = self._check_pg_event_attribution_conflict(
                host, session_id, msg_id, tuple(_attribution)
            )
            if _pg_state == "conflict":
                return "conflict"
            if _pg_state == "schema_required":
                return "rejected"
            if _pg_state == "durable":
                return "duplicate"
        checker = getattr(live, "has_durable_marker", None)
        if callable(checker):
            try:
                _marker = checker(session_id, msg_id, content, role, turn_id,
                                  timestamp, tool_calls or [], tool_results or [],
                                  host=host)
            except TypeError:
                try:
                    _marker = checker(session_id, msg_id, content, role, turn_id,
                                      timestamp, tool_calls or [], tool_results or [])
                except Exception:
                    _marker = None
            except Exception:
                _marker = None
            if _marker is True:
                return "duplicate"
        try:
            _ok = live.enqueue(
                session_id, msg_id, content, role, turn_id,
                timestamp=timestamp,
                tool_calls=tool_calls or [],
                tool_results=tool_results or [],
                host=host or "",
                host_turn=_host_turn,
                session_source=_session_source,
                attribution=_attribution,
            )
        except TypeError:
            try:
                _ok = live.enqueue(
                    session_id, msg_id, content, role, turn_id,
                    timestamp=timestamp,
                    tool_calls=tool_calls or [],
                    tool_results=tool_results or [],
                    host=host or "",
                    host_turn=_host_turn,
                )
            except TypeError:
                _ok = live.enqueue(
                    session_id, msg_id, content, role, turn_id,
                    timestamp=timestamp,
                    tool_calls=tool_calls or [],
                    tool_results=tool_results or [],
                )
        if _ok is False:
            if callable(probe):
                try:
                    if probe(session_id, msg_id, host=host, item=item, attribution=_attribution) == "conflict":
                        return "conflict"
                except Exception:
                    pass
            return "rejected"
        return "accepted"

    def _enqueue_live_message(self, session_id: str, msg_id: str,
                              content: str, role: str, turn_id: str,
                              timestamp=None, tool_calls=None,
                              tool_results=None, host: str = ""):
        """Accept a live message only when its canonical identity is new.

        Thin backward-compatible wrapper over
        ``_enqueue_live_message_status`` (True / False as before).
        """
        _status = self._enqueue_live_message_status(
            session_id, msg_id, content, role, turn_id,
            timestamp=timestamp, tool_calls=tool_calls,
            tool_results=tool_results, host=host,
        )
        return _status != "rejected"

    def sync_turn(self, session_id: str, messages: list[dict] | None = None,
                   host: str | None = None) -> dict | None:
        # B01: returns a per-event receipt so the transport layer can ACK
        # truthfully.  Legacy callers that ignore the return value are
        # unaffected (previously returned None).
        """每轮 turn 调用 — 入队 live buffer + 就地 QA 配对 + 写 qa_pairs

        Phase v4 改造:
          - 沿用原逻辑: enqueue 到 live_buffer (写 v3_messages)
          - 新增: 就地追踪 user→assistant 配对, 当新 user 消息到达时
                  flush 上一个 QA 对 (算 embedding + 写 qa_pairs)
          - 不依赖 mapper cron (mapper 仍可做历史积压回填, 走 ON CONFLICT DO NOTHING)

        状态:
          - _pending_qa[session_id] = {
                "q": str, "a": str,
                "q_msg_id": str, "q_turn": str, "q_ts": datetime,
                "tool_calls": list, "tool_results": list
            }

        配对规则:
          - role=user: 触发 flush (上回合配对) → reset pending → 存新 q
          - role=assistant: 追加到 pending.a
          - tool/function 消息: 不进 pending, 但记到 tool_calls/tool_results (给下个 q 配)
        """
        from .bridge_contract import LEGACY_HOST as _BC_LEGACY_HOST
        from .bridge_contract import qa_pairing_decision as _qa_pairing_decision
        from .host_events import (
            HOST_EVENT_ASYNC_BOUNDARY,
            HOST_EVENT_CONTINUATION,
            HOST_EVENT_CONTROL,
            HOST_EVENT_NEW_ROOT,
            HOST_EVENT_NORMAL_ASSISTANT,
            HOST_EVENT_NORMAL_TOOL,
            HOST_EVENT_REAL_USER,
            HOST_EVENT_TERMINAL,
            classify_host_event,
            extract_oob_payload,
        )
        from . import assistant_delivery as _assistant_delivery

        _call_host = str(host or "").strip()
        _receipt: dict = {
            "ok": True,
            "host": _call_host or _BC_LEGACY_HOST,
            "accepted": [],
            "duplicate": [],
            "conflict": [],
            "rejected": [],
            "incomplete": [],
            "held": [],
            "events": {},
            "source_ids": {},
        }
        if not session_id or not messages:
            if not session_id:
                logger.warning("sync_turn 收到空 session_id, 跳过")
            if not messages:
                logger.warning("sync_turn 收到空 messages (session=%s), 跳过", session_id or "?")
            return _receipt
        if getattr(self, '_core_fenced', False) or not getattr(self, '_core_accepting', True) or getattr(self, '_core_closed', False):
            _receipt["ok"] = False
            return _receipt
        import hashlib

        # Anti-echo guard: strip recalled-memory envelopes and adapter banners
        # from message content, tool_calls, and tool_results before Pass 1/2 so
        # recalled blocks never enter conversation_stream or qa_pairs.
        from .anti_echo import strip_anti_echo_envelopes, strip_anti_echo_in_value

        _sanitized_messages: list[dict] = []
        for _raw_m in messages:
            if not isinstance(_raw_m, dict):
                _sanitized_messages.append(_raw_m)
                continue
            _clean_m = dict(_raw_m)
            if "content" in _clean_m and _clean_m["content"] is not None:
                _clean_c, _had_c = strip_anti_echo_envelopes(str(_clean_m["content"]))
                if _had_c:
                    _clean_m["content"] = _clean_c
            for _tfield in ("tool_calls", "tool_results", "tool_result"):
                if _tfield in _clean_m and _clean_m[_tfield]:
                    _clean_tv, _had_tv = strip_anti_echo_in_value(_clean_m[_tfield])
                    if _had_tv:
                        _clean_m[_tfield] = _clean_tv
            _sanitized_messages.append(_clean_m)
        messages = _sanitized_messages



        # The active id is only a routing pointer; all mutable session data
        # lives in the selected Context.
        self._active_session_id = session_id
        context = self.get_session_context(session_id)
        if context is None:
            return
        with self._qa_lock:
            context.turn += 1
            session_turn = str(context.turn)
            pending = self._get_context_pending(context, _call_host)
            prior_seen = set(context.synced_message_ids)
        # 2026-09-07 compression-aware source-ingest durability:
        # walk the FULL snapshot in order; the per-session identity set
        # ``context.synced_message_ids`` is the AUTHORITATIVE delta cursor.
        # The previous positional cursor (``synced_count = len(messages)``)
        # was unsafe: compression shrinks the re-assembled history, so
        # ``len(messages) <= prev_count`` early-returned and dropped the
        # new turn.  ``synced_count`` is retained as an observable signal
        # of the most recent snapshot length.
        #
        # Algorithm (compression-aware):
        #   1. Freeze ``prior_seen`` from the persistent context set BEFORE
        #      iteration — this snapshot's delta is computed against what
        #      was already accepted in prior calls, NOT what this snapshot
        #      contains.
        #   2. Walk ``messages`` in order.  Only ``key in prior_seen`` skips.
        #   3. ``processed_this_call`` accumulates keys that either got a
        #      durable enqueue, or hit an explicit NON-LIVE-SYNC-BY-DESIGN
        #      branch (tool/injection/empty/oversize/todo-snapshot-synthetic)
        #      so re-sync of the same snapshot is a clean no-op.
        #   4. At end of snapshot: ``synced_message_ids |= processed_this_call``.
        processed_this_call: set[str] = set()
        processed_attributions: dict[str, tuple[str, str, str]] = {}
        source_ingest_failed = False
        # P0-C1 (2026-10-04) §4: snapshot-local task structure.
        # ``_struct_anchor`` is the most recent REAL_USER row seen anywhere in
        # THIS snapshot (already-seen or new); ``_struct_boundary`` records that
        # an autonomous boundary (async completion / cron / skill root) has
        # shadowed that anchor.  Structure is truth for pairing; the delta
        # cursor is only source-idempotency.
        _struct_anchor: dict | None = None
        _struct_boundary = False
        # ── P0-C2: derived autonomous-delivery structure ──
        # Rebuilt from the FULL snapshot on every sync (seen or not), so a
        # replay/restart re-derives the same groups and the idempotent write
        # collapses them to exactly one delivery row.  Structure only here;
        # the durable write happens after the loop.
        _delivery_groups: list = []
        _open_delivery = None
        _session_rel_fps_map = getattr(self, "_reliable_assistant_fps", None)
        if not isinstance(_session_rel_fps_map, dict):
            _session_rel_fps_map = {}
            self._reliable_assistant_fps = _session_rel_fps_map
        _session_user_fps_map = getattr(self, "_reliable_user_content_fps", None)
        if not isinstance(_session_user_fps_map, dict):
            _session_user_fps_map = {}
            self._reliable_user_content_fps = _session_user_fps_map
        _session_digest_map = getattr(self, "_reliable_session_digests", None)
        if not isinstance(_session_digest_map, dict):
            _session_digest_map = {}
            self._reliable_session_digests = _session_digest_map
        _session_provider_u_ts_map = getattr(self, "_provider_user_ts_epochs", None)
        if not isinstance(_session_provider_u_ts_map, dict):
            _session_provider_u_ts_map = {}
            self._provider_user_ts_epochs = _session_provider_u_ts_map
        _session_provider_u_digest_map = getattr(self, "_provider_user_digests", None)
        if not isinstance(_session_provider_u_digest_map, dict):
            _session_provider_u_digest_map = {}
            self._provider_user_digests = _session_provider_u_digest_map
        _session_fb_fps_map = getattr(self, "_fallback_assistant_fps", None)
        if not isinstance(_session_fb_fps_map, dict):
            _session_fb_fps_map = {}
            self._fallback_assistant_fps = _session_fb_fps_map
        with self._qa_lock:
            _known_reliable_fps: set[tuple[str, str, str, str]] = set(
                _session_rel_fps_map.get(session_id) or ()
            )
            _known_reliable_user_fps: set[tuple[str, str, str, str]] = set(
                _session_user_fps_map.get(session_id) or ()
            )
            _known_reliable_session_fps: set[tuple[str, str, str]] = set(
                _session_digest_map.get(session_id) or ()
            )
            _known_provider_user_ts_epochs: dict[tuple[str, str], list[tuple[float, str]]] = {
                k: [
                    (float(item[0]), str(item[1] or ""))
                    if isinstance(item, tuple)
                    else (float(item), "")
                    for item in v
                ]
                for k, v in (_session_provider_u_ts_map.get(session_id) or {}).items()
            }
            _raw_known_pu_dig = _session_provider_u_digest_map.get(session_id)
            if isinstance(_raw_known_pu_dig, dict):
                _known_provider_user_digests: dict[tuple[str, str], str] = dict(_raw_known_pu_dig)
            else:
                _known_provider_user_digests = {k: "" for k in (_raw_known_pu_dig or ())}
            _known_fallback_fps: dict[tuple[str, str, str, str], str] = dict(
                _session_fb_fps_map.get(session_id) or {}
            )
        _snapshot_reliable_fps: set[tuple[str, str, str, str]] = set()
        _snapshot_reliable_user_fps: set[tuple[str, str, str, str]] = set()
        _snapshot_reliable_session_fps: set[tuple[str, str, str]] = set()
        _snapshot_provider_user_ts_epochs: dict[tuple[str, str], list[tuple[float, str]]] = {}
        _snapshot_provider_user_digests: dict[tuple[str, str], str] = {}
        _snapshot_fallback_fps: dict[tuple[str, str, str, str], str] = {}
        _promoted_fallback_fps: set[tuple[str, str, str, str]] = set()
        _scan_anchor = ""
        _scan_user_digest = ""
        _last_real_user_idx = -1
        for _sidx, _smsg in enumerate(messages):
            if not isinstance(_smsg, dict):
                continue
            _srole = str(_smsg.get("role", ""))
            _skey, _srel = _stable_message_key(_smsg)
            if not _skey:
                continue
            _scontent = str(_smsg.get("content", ""))
            _srow_host = str(_smsg.get("host") or _call_host or _BC_LEGACY_HOST).strip()
            _skind = classify_host_event(
                role=_srole,
                content=_scontent,
                display_kind=_smsg.get("display_kind"),
                session_source=_smsg.get("session_source") or _smsg.get("source"),
                host=_srow_host,
            )
            if _skind == HOST_EVENT_REAL_USER:
                if _scontent.strip():
                    _scan_anchor = f"u:{_skey}"
                    _scan_user_digest = _assistant_content_digest(_scontent)
                    _last_real_user_idx = _sidx
                    if _is_provider_event_key(_skey, _srel):
                        _su_host = str(_smsg.get("host") or _call_host or _BC_LEGACY_HOST).strip()
                        _snapshot_provider_user_digests[(_su_host, _scan_user_digest)] = _skey
                        _su_dt = _parse_msg_timestamp(_smsg.get("timestamp"))
                        if _su_dt is not None:
                            _snapshot_provider_user_ts_epochs.setdefault(
                                (_su_host, _scan_user_digest), []
                            ).append((_su_dt.timestamp(), _skey))
            elif _skind in (HOST_EVENT_ASYNC_BOUNDARY, HOST_EVENT_NEW_ROOT):
                _scan_anchor = f"b:{_skey}"
                _scan_user_digest = ""
            if _srel and _srole == "assistant" and _scontent.strip():
                _shost = str(_smsg.get("host") or _call_host or _BC_LEGACY_HOST).strip()
                _sdigest = _assistant_content_digest(_scontent)
                _snapshot_reliable_fps.add((_shost, _scan_anchor, _srole, _sdigest))
                if _scan_user_digest:
                    _snapshot_reliable_user_fps.add((_shost, _scan_user_digest, _srole, _sdigest))
                _snapshot_reliable_session_fps.add((_shost, _srole, _sdigest))
        _reliable_segment_fps = _known_reliable_fps | _snapshot_reliable_fps
        _reliable_user_fps = _known_reliable_user_fps | _snapshot_reliable_user_fps
        _reliable_session_fps = _known_reliable_session_fps | _snapshot_reliable_session_fps
        _provider_user_digests_all: dict[tuple[str, str], str] = {
            **_known_provider_user_digests,
            **_snapshot_provider_user_digests,
        }
        _segment_anchor = ""
        _segment_user_digest = ""
        _segment_user_content = ""
        _segment_is_new_user = False
        for _msg_idx, msg in enumerate(messages):
            role = str(msg.get("role", ""))
            key, _reliable = _stable_message_key(msg)
            # B01 (G4): 进程内 delta 游标必须按 host 作用域，否则同一
            # native session/event 在不同宿主之间会互判重复。来源/QA
            # 身份仍用裸 key —— host 由各自的身份空间承载。
            cursor_key = key
            _cursor_host = str(msg.get("host") or host or "").strip()
            if cursor_key and _cursor_host and _cursor_host != _BC_LEGACY_HOST:
                cursor_key = f"{_cursor_host}|{cursor_key}"
            if not key:
                # No stable id and no fallback — skip silently to avoid
                # silent acceptance of unknown deltas (I4).
                continue
            # ── P0-C1: Hermes host-event semantics ──
            # Classification runs for EVERY row of the snapshot, including rows
            # already accepted in a prior sync: an already-seen CTX / OOB row is
            # still part of this snapshot's task structure.  The old binary
            # "is this an injection → skip" test threw the structure away
            # together with the body.
            _content = str(msg.get("content", ""))
            _row_host = str(msg.get("host") or _call_host or _BC_LEGACY_HOST).strip()
            _kind = classify_host_event(
                role=role,
                content=_content,
                display_kind=msg.get("display_kind"),
                session_source=msg.get("session_source") or msg.get("source"),
                host=_row_host,
            )
            if _kind == HOST_EVENT_REAL_USER:
                # Anchor = the owning real user turn for structural continuation
                # recovery (§4) and the boundary autonomous output must not cross.
                # NB: an empty-content user row classifies as REAL_USER but is
                # dropped by the empty-content delta filter below, so it must not
                # become the anchor either — a later assistant would then try to
                # durably attach to a row that was never written to source.
                if _content.strip():
                    _u_digest = _assistant_content_digest(_content)
                    if (
                        not _is_provider_event_key(key, _reliable)
                        and cursor_key not in prior_seen
                        and cursor_key not in processed_this_call
                    ):
                        _u_suppressed = False
                        _u_canonical_id = ""
                        _u_dt = _parse_msg_timestamp(msg.get("timestamp"))
                        if key.startswith("ts:") and _u_dt is not None:
                            _u_ep = _u_dt.timestamp()
                            _ep_key = (_row_host, _u_digest)
                            for _cand_ep, _cand_eid in reversed((
                                *_known_provider_user_ts_epochs.get(_ep_key, ()),
                                *_snapshot_provider_user_ts_epochs.get(_ep_key, ()),
                            )):
                                if abs(_cand_ep - _u_ep) <= 0.01:
                                    _u_suppressed = True
                                    _u_canonical_id = str(_cand_eid or "").strip()
                                    break
                            if not _u_suppressed:
                                _pg_chk = getattr(self, "_pg", None) or getattr(self, "pg", None)
                                if _pg_chk is not None:
                                    _find_u_fn = getattr(_pg_chk, "find_reliable_user_event_id", None)
                                    if callable(_find_u_fn):
                                        try:
                                            _found_u_eid = _find_u_fn(
                                                session_id,
                                                _content,
                                                host=_row_host,
                                                timestamp=_u_dt,
                                            )
                                            _found_u_eid_str = str(_found_u_eid or "").strip()
                                            if _found_u_eid_str:
                                                _u_suppressed = True
                                                _u_canonical_id = _found_u_eid_str
                                                _snapshot_provider_user_ts_epochs.setdefault(
                                                    _ep_key, []
                                                ).append((_u_ep, _u_canonical_id))
                                                _snapshot_provider_user_digests[_ep_key] = _u_canonical_id
                                                _provider_user_digests_all[_ep_key] = _u_canonical_id
                                        except Exception:
                                            _u_suppressed = False
                                            _u_canonical_id = ""
                                    elif callable(getattr(_pg_chk, "has_reliable_user_message", None)):
                                        try:
                                            _u_suppressed = bool(
                                                _pg_chk.has_reliable_user_message(
                                                    session_id,
                                                    _content,
                                                    host=_row_host,
                                                    timestamp=_u_dt,
                                                )
                                            )
                                        except Exception:
                                            _u_suppressed = False
                        elif not _reliable and _msg_idx < _last_real_user_idx:
                            _dig_key = (_row_host, _u_digest)
                            if _dig_key in _provider_user_digests_all:
                                _u_suppressed = True
                                _u_canonical_id = str(_provider_user_digests_all.get(_dig_key) or "").strip()
                            if not _u_suppressed:
                                _pg_chk = getattr(self, "_pg", None) or getattr(self, "pg", None)
                                if _pg_chk is not None:
                                    _find_u_fn = getattr(_pg_chk, "find_reliable_user_event_id", None)
                                    if callable(_find_u_fn):
                                        try:
                                            _found_u_eid = _find_u_fn(
                                                session_id,
                                                _content,
                                                host=_row_host,
                                                timestamp=None,
                                            )
                                            _found_u_eid_str = str(_found_u_eid or "").strip()
                                            if _found_u_eid_str:
                                                _u_suppressed = True
                                                _u_canonical_id = _found_u_eid_str
                                                _snapshot_provider_user_digests[_dig_key] = _u_canonical_id
                                                _provider_user_digests_all[_dig_key] = _u_canonical_id
                                        except Exception:
                                            _u_suppressed = False
                                            _u_canonical_id = ""
                                    elif callable(getattr(_pg_chk, "has_reliable_user_message", None)):
                                        try:
                                            _u_suppressed = bool(
                                                _pg_chk.has_reliable_user_message(
                                                    session_id,
                                                    _content,
                                                    host=_row_host,
                                                    timestamp=None,
                                                )
                                            )
                                        except Exception:
                                            _u_suppressed = False
                        if _u_suppressed:
                            _resolved_anchor_id = _u_canonical_id or key
                            _struct_anchor = {
                                "msg_id": _resolved_anchor_id,
                                "turn": str(msg.get("turn_id") or ""),
                            }
                            _struct_boundary = False
                            _segment_anchor = f"u:{_resolved_anchor_id}"
                            _segment_user_digest = _u_digest
                            _segment_user_content = _content
                            _segment_is_new_user = False
                            if _open_delivery is not None and _open_delivery.event_ids:
                                _delivery_groups.append(_open_delivery)
                            _open_delivery = None
                            _u_attr = self._resolve_msg_trusted_attribution(msg)
                            _receipt["duplicate"].append(key)
                            _receipt["events"][key] = "duplicate"
                            processed_this_call.add(cursor_key)
                            processed_attributions[cursor_key] = _u_attr
                            continue
                    _anchor_msg_id = key
                    if not _is_provider_event_key(key, _reliable):
                        _u_dt_seen = _parse_msg_timestamp(msg.get("timestamp"))
                        if key.startswith("ts:") and _u_dt_seen is not None:
                            _u_ep_seen = _u_dt_seen.timestamp()
                            _ep_key_seen = (_row_host, _u_digest)
                            for _cand_ep, _cand_eid in reversed((
                                *_known_provider_user_ts_epochs.get(_ep_key_seen, ()),
                                *_snapshot_provider_user_ts_epochs.get(_ep_key_seen, ()),
                            )):
                                if abs(_cand_ep - _u_ep_seen) <= 0.01:
                                    _cand_eid_str = str(_cand_eid or "").strip()
                                    if _cand_eid_str:
                                        _anchor_msg_id = _cand_eid_str
                                    break
                        elif not _reliable and _msg_idx < _last_real_user_idx:
                            _cand_eid_str = str(
                                _provider_user_digests_all.get((_row_host, _u_digest)) or ""
                            ).strip()
                            if _cand_eid_str:
                                _anchor_msg_id = _cand_eid_str
                    _struct_anchor = {
                        "msg_id": _anchor_msg_id,
                        "turn": str(msg.get("turn_id") or ""),
                    }
                    _struct_boundary = False
                    _segment_anchor = f"u:{_anchor_msg_id}"
                    _segment_user_digest = _u_digest
                    _segment_user_content = _content
                    _segment_is_new_user = (
                        cursor_key not in prior_seen and cursor_key not in processed_this_call
                    )
            elif _kind in (HOST_EVENT_ASYNC_BOUNDARY, HOST_EVENT_NEW_ROOT):
                _struct_boundary = True
                _segment_anchor = f"b:{key}"
                _segment_user_digest = ""
                _segment_user_content = ""
                _segment_is_new_user = False
            # ── P0-C2: autonomous delivery structure ──
            # Runs for EVERY row of the snapshot (already-seen included): the
            # delta cursor gates source idempotency only, so grouping is
            # rebuilt from structure on every sync and a replay/restart yields
            # the identical groups (C2.3/C2.4).
            if not _reliable and role == "assistant" and _content.strip():
                _fb_digest = _assistant_content_digest(_content)
                _fb_suppressed = (
                    (_row_host, _segment_anchor, role, _fb_digest) in _reliable_segment_fps
                    or (
                        bool(_segment_user_digest)
                        and (_row_host, _segment_user_digest, role, _fb_digest) in _reliable_user_fps
                    )
                    or (
                        not _segment_is_new_user
                        and (_row_host, role, _fb_digest) in _reliable_session_fps
                    )
                )
                if not _fb_suppressed and (not _segment_is_new_user or _msg_idx < _last_real_user_idx):
                    _pg_chk = getattr(self, "_pg", None) or getattr(self, "pg", None)
                    if _pg_chk is not None and callable(getattr(_pg_chk, "has_reliable_assistant_content", None)):
                        _chk_uid = _segment_anchor[2:] if _segment_anchor.startswith("u:") else ""
                        try:
                            _fb_suppressed = bool(
                                _pg_chk.has_reliable_assistant_content(
                                    session_id,
                                    _content,
                                    host=_row_host,
                                    anchor_user_event_id=_chk_uid,
                                    anchor_user_content=_segment_user_content,
                                )
                            )
                        except Exception:
                            _fb_suppressed = False
                if _fb_suppressed:
                    _fb_attr = self._resolve_msg_trusted_attribution(msg)
                    _receipt["duplicate"].append(key)
                    _receipt["events"][key] = "duplicate"
                    processed_this_call.add(cursor_key)
                    processed_attributions[cursor_key] = _fb_attr
                    continue
            if _kind in (HOST_EVENT_ASYNC_BOUNDARY, HOST_EVENT_NEW_ROOT):
                if _open_delivery is not None and _open_delivery.event_ids:
                    _delivery_groups.append(_open_delivery)
                _open_delivery = _assistant_delivery.DeliveryGroup(
                    trigger_event_id=key,
                    trigger_kind=_kind,
                    host=_row_host,
                    session_id=session_id,
                    started_at=_parse_msg_timestamp(msg.get("timestamp")),
                )
            elif _kind == HOST_EVENT_REAL_USER:
                if _open_delivery is not None and _open_delivery.event_ids:
                    _delivery_groups.append(_open_delivery)
                _open_delivery = None
            elif _kind == HOST_EVENT_NORMAL_ASSISTANT and _open_delivery is not None:
                if _content.strip():
                    _open_delivery.event_ids.append(key)
                    _open_delivery.segments.append((key, _content))
                    _open_delivery.content = (
                        f"{_open_delivery.content}\n{_content}"
                        if _open_delivery.content else _content
                    )
            _msg_session_source = str(msg.get("session_source") or msg.get("source") or "").strip()
            _msg_attr = self._resolve_msg_trusted_attribution(msg)
            if cursor_key in prior_seen or cursor_key in processed_this_call:
                prev_attr = processed_attributions.get(
                    cursor_key,
                    getattr(context, "synced_message_attributions", {}).get(cursor_key, ("", "", "")),
                )
                if _msg_attr != prev_attr:
                    source_ingest_failed = True
                    _receipt["ok"] = False
                    _receipt["conflict"].append(key)
                    _receipt["events"][key] = "conflict"
                    continue
                # Already accepted in a prior sync or earlier in this snapshot — historical replay
                # within the same session must NOT re-enqueue (I3, I6).
                # Also record in processed_this_call so a replay of this
                # exact snapshot in the same call (rare) stays idempotent.
                # B01: 这条事件的身份此前已被接受 → 对调用方就是 duplicate，
                # 传输层据此说真话（而不是再报一次 accepted）。
                _receipt["duplicate"].append(key)
                _receipt["events"][key] = "duplicate"
                processed_this_call.add(cursor_key)
                processed_attributions[cursor_key] = _msg_attr
                continue
            if (
                _reliable
                and role == "assistant"
                and _content.strip()
                and _kind == HOST_EVENT_NORMAL_ASSISTANT
            ):
                _rel_digest = _assistant_content_digest(_content)
                _rel_fp_key = (_row_host, _segment_anchor, role, _rel_digest)
                _prior_fb_key = _known_fallback_fps.get(_rel_fp_key) or _snapshot_fallback_fps.get(_rel_fp_key)
                _anchor_uid = _segment_anchor[2:] if _segment_anchor.startswith("u:") else ""
                _cand_fb_keys: list[str] = []
                if _prior_fb_key:
                    _cand_fb_keys.append(_prior_fb_key)
                elif _anchor_uid:
                    _raw_h = hashlib.sha256(_content.encode("utf-8", errors="ignore")).hexdigest()
                    _cand_fb_keys.append(f"fb:assistant|{_raw_h}")
                    if _content != _content.strip():
                        _cand_fb_keys.append(f"fb:assistant|{_rel_digest}")
                _promoted_fb_key = ""
                _rel_ts = _parse_msg_timestamp(msg.get("timestamp"))
                _lb = getattr(self, "_live_buffer", None)
                for _cfb in _cand_fb_keys:
                    if _lb is not None and callable(getattr(_lb, "promote_pending_event_id", None)):
                        try:
                            if _lb.promote_pending_event_id(
                                session_id,
                                _cfb,
                                key,
                                host=_row_host,
                                timestamp=_rel_ts,
                            ):
                                _promoted_fb_key = _cfb
                                break
                        except Exception:
                            pass
                    _pg_target = getattr(self, "_pg", None) or getattr(self, "pg", None)
                    if _pg_target is not None and callable(getattr(_pg_target, "promote_fallback_event_id", None)):
                        try:
                            if _pg_target.promote_fallback_event_id(
                                session_id,
                                _cfb,
                                key,
                                host=_row_host,
                                anchor_user_event_id=_anchor_uid,
                                timestamp=_rel_ts,
                            ):
                                _promoted_fb_key = _cfb
                                break
                        except Exception:
                            pass
                if _promoted_fb_key or _prior_fb_key:
                    _matched_fb = _promoted_fb_key or _prior_fb_key
                    with self._qa_lock:
                        _p_cur = self._get_context_pending(context, _row_host)
                        if isinstance(_p_cur, dict):
                            _m_ids = _p_cur.get("a_event_ids")
                            if isinstance(_m_ids, list) and _matched_fb in _m_ids:
                                _m_ids[_m_ids.index(_matched_fb)] = key
                    if _open_delivery is not None and _matched_fb in _open_delivery.event_ids:
                        _d_idx = _open_delivery.event_ids.index(_matched_fb)
                        _open_delivery.event_ids[_d_idx] = key
                        if _d_idx < len(_open_delivery.segments) and _open_delivery.segments[_d_idx][0] == _matched_fb:
                            _open_delivery.segments[_d_idx] = (key, _open_delivery.segments[_d_idx][1])
                    _receipt["duplicate"].append(key)
                    _receipt["events"][key] = "duplicate"
                    processed_this_call.add(cursor_key)
                    processed_attributions[cursor_key] = _msg_attr
                    _snapshot_reliable_fps.add(_rel_fp_key)
                    if _segment_user_digest:
                        _snapshot_reliable_user_fps.add((_row_host, _segment_user_digest, role, _rel_digest))
                    _snapshot_reliable_session_fps.add((_row_host, role, _rel_digest))
                    _promoted_fallback_fps.add(_rel_fp_key)
                    _snapshot_fallback_fps.pop(_rel_fp_key, None)
                    continue
            processed_attributions[cursor_key] = _msg_attr
            # NON-LIVE-SYNC-BY-DESIGN: Hermes compression may inject a
            # synthetic user turn tagged ``_todo_snapshot_synthetic=True``
            # as part of the rolling compactor's todo snapshot.  This is
            # not a direct durable turn; the durable contract is the
            # [CONTEXT COMPACTION] prefix branch below.  Acknowledge it
            # as processed so it does not re-enter on every replay.
            if msg.get("_todo_snapshot_synthetic") is True:
                processed_this_call.add(cursor_key)
                continue
            # 跳过 tool 消息，只写 user/assistant
            if _kind == HOST_EVENT_NORMAL_TOOL or role in ("tool", "tool_call", "tool_result", "function"):
                # 收集 tool 上下文到 pending (下个 user 配对时一起入 qa_pairs)
                _t_host = str(msg.get("host") or _call_host or "").strip()
                with self._qa_lock:
                    _t_pending = self._get_context_pending(context, _t_host)
                    if _t_pending is not None:
                        tc = msg.get("tool_calls") or []
                        tr = msg.get("tool_result") or msg.get("tool_results") or []
                        if isinstance(tc, list) and tc:
                            _t_pending["tool_calls"].extend(tc)
                        if isinstance(tr, list) and tr:
                            _t_pending["tool_results"].extend(tr)
                # tool branches are NON-LIVE-SYNC-BY-DESIGN for the live
                # buffer (tool context only feeds pending); still mark
                # processed so re-sync is idempotent.
                processed_this_call.add(cursor_key)
                continue
            content = _content
            if not content and _kind not in (HOST_EVENT_ASYNC_BOUNDARY, HOST_EVENT_NEW_ROOT):
                # empty content — accept as processed (NON-LIVE-SYNC-BY-DESIGN).
                # A metadata-only async boundary is exempt: its whole point is
                # that it carries no text, and its durable source row is the
                # only thing that makes the delivery trigger traceable and the
                # group rebuildable (P0-C2 §3/§5).  Dropping it here would leave
                # the trigger unpersisted while the group was already opened.
                processed_this_call.add(cursor_key)
                continue
            # ── P0-C1: per-kind behaviour replaces the binary injection skip ──
            # IGNORE CONTENT ≠ IGNORE STRUCTURE: continuation and control rows
            # are transparent to pairing state, terminal rows are display-only,
            # and an autonomous boundary cuts the chain instead of being folded
            # into the previous human QA (task-book §3/§6/§7/§8).
            if _kind in (HOST_EVENT_CONTINUATION, HOST_EVENT_CONTROL):
                processed_this_call.add(cursor_key)
                continue
            if _kind == HOST_EVENT_TERMINAL:
                # transcript boundary / display-only row — never an answer
                processed_this_call.add(cursor_key)
                continue
            if _kind in (HOST_EVENT_ASYNC_BOUNDARY, HOST_EVENT_NEW_ROOT):
                # Cut the boundary: close the previous human QA (flush it when it
                # has an answer) and clear pending, so the autonomous output that
                # follows can never be folded into it.
                _b_host = str(msg.get("host") or _call_host or "").strip()
                with self._qa_lock:
                    _b_pending = self._get_context_pending(context, _b_host)
                if _b_pending is not None and _b_pending.get("q"):
                    if not _b_pending.get("a"):
                        _receipt["incomplete"].append(_b_pending.get("q_msg_id") or "")
                    else:
                        try:
                            self._submit_flush(session_id, _b_pending)
                        except Exception as _e_boundary:
                            logger.warning(
                                "sync_turn autonomous-boundary flush 失败 (不阻塞): %s",
                                _safe_err(_e_boundary),
                            )
                with self._qa_lock:
                    self._set_context_pending(context, _b_host, None)
                    pending = None
                # ── P0-C2: the boundary row is durable source truth ──
                # The delivery trigger must be traceable to a conversation_stream
                # row, so the boundary is enqueued with a distinct host_event
                # role.  It is never user/assistant, so it can never open a QA.
                _b_ts = _parse_msg_timestamp(msg.get("timestamp"))
                _b_role = _assistant_delivery.host_event_role(_kind)
                _b_item = (session_id, key, _content, _b_role, session_turn,
                           _b_ts, [], [], _row_host,
                           str(msg.get("turn_id") or ""),
                           _msg_session_source, _msg_attr)
                try:
                    _b_status = self._enqueue_live_message_status(
                        session_id, key, _content, _b_role, session_turn,
                        timestamp=_b_ts, tool_calls=[], tool_results=[],
                        host=_row_host, item=_b_item,
                    )
                except Exception as _e_b_src:
                    logger.warning(
                        "sync_turn boundary source enqueue 失败 (不阻塞): %s",
                        _safe_err(_e_b_src)[:120],
                    )
                    _b_status = "rejected"
                _receipt["events"][key] = _b_status
                if _b_status == "conflict":
                    source_ingest_failed = True
                    _receipt["ok"] = False
                    _receipt["conflict"].append(key)
                    continue
                if _b_status == "rejected":
                    source_ingest_failed = True
                    _receipt["ok"] = False
                    _receipt["rejected"].append(key)
                    # Not durable → do not advance the cursor; retry next sync.
                    continue
                if _b_status == "duplicate":
                    _receipt["duplicate"].append(key)
                else:
                    _receipt["accepted"].append(key)
                processed_this_call.add(cursor_key)
                processed_attributions[cursor_key] = _msg_attr
                continue
            # Source acceptance is complete for normal user/assistant messages.
            # Do not let provider limits delete raw experience or manufacture
            # an answer-empty QA row; ``embed_chunks`` owns derived limits.
            # LiveBuffer identity must follow the canonical stable key,
            # not a content-derived surrogate that changes on compression.
            msg_id = key
            _msg_ts = _parse_msg_timestamp(msg.get("timestamp"))
            _msg_tools = msg.get("tool_calls") or []
            _msg_tool_results = msg.get("tool_results") or msg.get("tool_result") or []
            _msg_host = str(msg.get("host") or _call_host or "").strip()
            _msg_item = (session_id, msg_id, content, role, session_turn,
                         _msg_ts, _msg_tools, _msg_tool_results, _msg_host,
                         str(msg.get("turn_id") or ""),
                         _msg_session_source, _msg_attr)


            # ── Phase v4: 就地 QA 配对 ──
            if role == "user":
                # P0-C1 §5: an OUT-OF-BAND row is a REAL user message.  The raw
                # source keeps the full wrapper (trace preserved); the derived QA
                # question uses the extracted payload, never the wrapper prefix.
                _q_text = extract_oob_payload(content) or content
                _status = self._enqueue_live_message_status(
                    session_id, msg_id, content, role, session_turn,
                    timestamp=_msg_ts, tool_calls=_msg_tools,
                    tool_results=_msg_tool_results, host=_msg_host,
                    item=_msg_item,
                )
                _receipt["events"][msg_id] = _status
                if _status == "conflict":
                    source_ingest_failed = True
                    _receipt["ok"] = False
                    _receipt["conflict"].append(msg_id)
                    continue
                if _status == "rejected":
                    source_ingest_failed = True
                    _receipt["ok"] = False
                    _receipt["rejected"].append(msg_id)
                    # Do not flush or replace pending QA until source ingest accepts.
                    continue
                if _status == "duplicate":
                    # 源层已 durable: 不重复派生 QA —— 重启后重复的根治点.
                    _receipt["duplicate"].append(msg_id)
                    processed_this_call.add(cursor_key)
                    processed_attributions[cursor_key] = _msg_attr
                    continue
                _receipt["accepted"].append(msg_id)
                # 新 user 来了 → 上一回合结束, flush 该 host 的 pending (若有)
                _p_host = _msg_host or _call_host
                with self._qa_lock:
                    pending = self._get_context_pending(context, _p_host)
                if pending is not None and pending.get("q"):
                    if not pending.get("a"):
                        # 答案从未到达 → 记 incomplete(允许), 绝不配到别的 turn
                        _receipt["incomplete"].append(pending.get("q_msg_id") or "")
                    try:
                        # 2026-08-02: 异步化 — 入队后台 worker (embedding 0.5-2s 不阻塞 turn 结束)
                        self._submit_flush(session_id, pending)
                    except Exception as e:
                        # v4 fix: 立即捕获异常消息到本地变量, 避免 Python 嵌套作用域下 e 未绑定
                        _err_msg = _safe_err(e)
                        logger.warning("sync_turn flush pending 失败 (不阻塞): %s", _err_msg)
                        try:
                            import json as _json
                            import os as _os
                            from datetime import datetime as _dt
                            from .config import _resolve_data_dir
                            lost_dir = str(_resolve_data_dir(self._config) / "j" / "_pending_lost")
                            _os.makedirs(lost_dir, exist_ok=True)
                            _ts = _dt.now().strftime("%Y%m%d_%H%M%S")
                            _fname = f"{session_id[:12]}_{_ts}.json"
                            _dump = {
                                "session_id": session_id,
                                "failed_at": _ts,
                                "error": _err_msg,
                                "pending": pending,
                            }
                            _json.dump(_dump, open(_os.path.join(lost_dir, _fname), "w"),
                                       ensure_ascii=False, indent=2)
                        except Exception:
                            pass  # 兜底也失败就算了, 不阻塞
                # 启动新 pending
                pending = {
                    "q": _q_text,
                    "a": "",
                    "q_msg_id": msg_id,
                    "q_turn": session_turn,
                    "q_event_turn": str(msg.get("turn_id") or ""),
                    "host": _msg_host,
                    "q_ts": datetime.now(timezone.utc),
                    "tool_calls": [],
                    "tool_results": [],
                    "a_event_ids": [],
                }
                if any(_msg_attr):
                    pending["attribution"] = {
                        "scope": _msg_attr[0],
                        "project_id": _msg_attr[1],
                        "agent_id": _msg_attr[2],
                    }
                try:
                    _receipt["source_ids"][msg_id] = self._qa_source_id(
                        session_id, session_turn, msg_id, host=_msg_host)
                except Exception:
                    pass
                with self._qa_lock:
                    self._set_context_pending(context, _p_host, pending)
                processed_this_call.add(cursor_key)
                processed_attributions[cursor_key] = _msg_attr
                continue
            elif role == "assistant":
                _status = self._enqueue_live_message_status(
                    session_id, msg_id, content, role, session_turn,
                    timestamp=_msg_ts, tool_calls=_msg_tools,
                    tool_results=_msg_tool_results, host=_msg_host,
                    item=_msg_item,
                )
                _receipt["events"][msg_id] = _status
                if _status == "conflict":
                    source_ingest_failed = True
                    _receipt["ok"] = False
                    _receipt["conflict"].append(msg_id)
                    continue
                if _status == "rejected":
                    source_ingest_failed = True
                    _receipt["ok"] = False
                    _receipt["rejected"].append(msg_id)
                    # Do not mutate pending QA until source ingest accepts.
                    continue
                if not _reliable and _content.strip():
                    _snapshot_fallback_fps[
                        (_row_host, _segment_anchor, role, _assistant_content_digest(_content))
                    ] = msg_id
                _is_dup = (_status == "duplicate")
                # ── P0-A (2026-10-04): source-accepted != QA-derived ──
                # The late-derivation state machine is gated to a REAL host.
                # With an empty/legacy host the historical behaviour is kept
                # byte-for-byte: duplicate -> continue, hold_orphan -> held,
                # pending None -> skip.  Only a namespaced host gets the
                # durable re-derivation path (see _resolve_late_assistant_derivation).
                _late_recovery_host = bool(_msg_host) and _msg_host != _BC_LEGACY_HOST
                if not _late_recovery_host:
                    if _is_dup:
                        _receipt["duplicate"].append(msg_id)
                        processed_this_call.add(cursor_key)
                        continue
                    _receipt["accepted"].append(msg_id)
                    _p_host = _msg_host or _call_host
                    _hold_orphan = False
                    _no_pending = False
                    with self._qa_lock:
                        pending = self._get_context_pending(context, _p_host)
                        _pairing = _qa_pairing_decision(
                            role="assistant",
                            event_turn_id=msg.get("turn_id"),
                            pending_turn_id=(pending or {}).get("q_event_turn") if isinstance(pending, dict) else None,
                            pending_has_answer=bool((pending or {}).get("a")) if isinstance(pending, dict) else False,
                            pending_has_question=bool((pending or {}).get("q")) if isinstance(pending, dict) else False,
                        )
                        if _pairing == "hold_orphan":
                            _hold_orphan = True
                        elif pending is None:
                            _no_pending = True
                        elif isinstance(pending, dict) and any(pending.get("attribution") or ()) and (
                            _msg_attr != (
                                str((pending.get("attribution") or {}).get("scope") or "").strip().lower(),
                                str((pending.get("attribution") or {}).get("project_id") or "").strip(),
                                str((pending.get("attribution") or {}).get("agent_id") or "").strip(),
                            )
                        ):
                            _hold_orphan = True
                        else:
                            # 累加 a (可能有多个 assistant 段落, 用换行合并)
                            if pending["a"]:
                                pending["a"] += "\n" + content
                            else:
                                pending["a"] = content
                            # 收集 assistant 自己的 tool_calls
                            tc = msg.get("tool_calls") or []
                            if isinstance(tc, list) and tc:
                                pending["tool_calls"].extend(tc)
                    if _hold_orphan:
                        # 乱序/跨 turn: 源层已收下, 但不猜配对 (宁可不派生)
                        _receipt["held"].append(msg_id)
                        processed_this_call.add(cursor_key)
                        continue
                    if _no_pending:
                        # 没有 pending q → 跳过 (避免孤儿 answer)
                        processed_this_call.add(cursor_key)
                        continue
                    processed_this_call.add(cursor_key)
                    continue
                # ── P0-A new path (real host) ──
                # accepted/duplicate both continue into pairing; duplicate no
                # longer early-exits, because "source accepted" does not mean
                # "QA derived".
                if _is_dup:
                    _receipt["duplicate"].append(msg_id)
                else:
                    _receipt["accepted"].append(msg_id)
                _p_host = _msg_host or _call_host
                _handled_append = False
                _append_status = "applied"
                with self._qa_lock:
                    pending = self._get_context_pending(context, _p_host)
                    _pairing = _qa_pairing_decision(
                        role="assistant",
                        event_turn_id=msg.get("turn_id"),
                        pending_turn_id=(pending or {}).get("q_event_turn") if isinstance(pending, dict) else None,
                        pending_has_answer=bool((pending or {}).get("a")) if isinstance(pending, dict) else False,
                        pending_has_question=bool((pending or {}).get("q")) if isinstance(pending, dict) else False,
                    )
                    _anchor_ok = (
                        not _struct_boundary
                        and (
                            not _struct_anchor
                            or not isinstance(pending, dict)
                            or not pending.get("q_msg_id")
                            or _struct_anchor.get("msg_id") == pending.get("q_msg_id")
                        )
                    )
                    if _pairing == "append" and _anchor_ok and pending is not None and (
                        not (isinstance(pending, dict) and pending.get("attribution"))
                        or _msg_attr == (
                            str((pending.get("attribution") or {}).get("scope") or "").strip().lower(),
                            str((pending.get("attribution") or {}).get("project_id") or "").strip(),
                            str((pending.get("attribution") or {}).get("agent_id") or "").strip(),
                        )
                    ):
                        _members = pending.get("a_event_ids")
                        if not isinstance(_members, list):
                            _members = []
                            pending["a_event_ids"] = _members
                        if _is_dup and msg_id in _members:
                            # This very event is already merged into this pending:
                            # nothing to append, no double content.
                            _append_status = "already_merged"
                        elif (
                            pending.get("a")
                            and any(str(m).startswith("fb:assistant|") for m in _members)
                            and content.strip() == str(pending.get("a") or "").strip()
                        ):
                            for _mi, _mv in enumerate(_members):
                                if str(_mv).startswith("fb:assistant|"):
                                    _members[_mi] = msg_id
                                    break
                            _append_status = "already_merged"
                        else:
                            if pending.get("a"):
                                pending["a"] += "\n" + content
                            else:
                                pending["a"] = content
                            tc = msg.get("tool_calls") or []
                            if isinstance(tc, list) and tc:
                                pending["tool_calls"].extend(tc)
                            if msg_id not in _members:
                                _members.append(msg_id)
                        _handled_append = True
                if _handled_append:
                    _receipt.setdefault("derivation", {})[msg_id] = _append_status
                    processed_this_call.add(cursor_key)
                    continue
                # hold_orphan / pending None / duplicate not yet merged:
                # resolve against durable truth.  On None keep the pre-existing
                # held/skip semantics (never guess a pairing).
                _late_status = None
                if msg.get("turn_id"):
                    try:
                        _late_status = self._resolve_late_assistant_derivation(
                            session_id=session_id, host=_msg_host, msg_id=msg_id,
                            content=content, event_turn=msg.get("turn_id"),
                            timestamp=_msg_ts,
                        )
                    except Exception as _e_late:
                        logger.warning(
                            "sync_turn late derivation 失败 (非阻塞): %s",
                            _safe_err(_e_late)[:120],
                        )
                        _late_status = None
                # ── P0-C1 §4: structural continuation ──
                # pending is gone (watchdog flush / replaced), but this
                # snapshot's structure still says which real user turn this
                # assistant continues — unless an autonomous boundary shadowed
                # the anchor.  The anchor comes from the snapshot, NOT from
                # turn_id: context compaction changes turn identity.
                if not _late_status and _struct_anchor and not _struct_boundary:
                    try:
                        _late_status = self._resolve_late_assistant_derivation(
                            session_id=session_id, host=_msg_host, msg_id=msg_id,
                            content=content, event_turn=msg.get("turn_id"),
                            timestamp=_msg_ts,
                            anchor_event_id=_struct_anchor.get("msg_id") or "",
                        )
                    except Exception as _e_struct:
                        logger.warning(
                            "sync_turn structural continuation 失败 (非阻塞): %s",
                            _safe_err(_e_struct)[:120],
                        )
                        _late_status = None
                if _late_status:
                    _receipt.setdefault("derivation", {})[msg_id] = _late_status
                    processed_this_call.add(cursor_key)
                    continue
                if _pairing == "hold_orphan":
                    _receipt["held"].append(msg_id)
                processed_this_call.add(cursor_key)
                continue
            # 写 live_buffer (融合后: LiveBuffer 是唯一消息河写入路径 — conversation_stream)
            _status = self._enqueue_live_message_status(
                session_id, msg_id, content, role, session_turn,
                timestamp=_msg_ts, tool_calls=_msg_tools,
                tool_results=_msg_tool_results, host=_msg_host,
                item=_msg_item,
            )
            _receipt["events"][msg_id] = _status
            # truthful contract: explicit rejected/conflict => NOT accepted,
            # do NOT mark processed.  duplicate => already durable.
            if _status == "conflict":
                source_ingest_failed = True
                _receipt["ok"] = False
                _receipt["conflict"].append(msg_id)
                continue
            if _status == "rejected":
                source_ingest_failed = True
                _receipt["ok"] = False
                _receipt["rejected"].append(msg_id)
                continue
            if _status == "duplicate":
                _receipt["duplicate"].append(msg_id)
            else:
                _receipt["accepted"].append(msg_id)
            if not _reliable and _content.strip():
                _snapshot_fallback_fps[
                    (_row_host, _segment_anchor, role, _assistant_content_digest(_content))
                ] = msg_id
            processed_this_call.add(cursor_key)
            processed_attributions[cursor_key] = _msg_attr
        # End-of-snapshot cursor commit (A): ONLY now do we advance the
        # authoritative delta cursor.  Until this point, ``prior_seen``
        # is what the algorithm consults for "already accepted".
        with self._qa_lock:
            context.synced_message_ids.update(processed_this_call)
            if hasattr(context, "synced_message_attributions"):
                for _ck in processed_this_call:
                    if _ck in processed_attributions:
                        context.synced_message_attributions[_ck] = processed_attributions[_ck]
            if _snapshot_reliable_fps:
                _cur_fps = _session_rel_fps_map.setdefault(session_id, set())
                if len(_cur_fps) > 512:
                    _cur_fps.clear()
                _cur_fps.update(_snapshot_reliable_fps)
            if _snapshot_reliable_user_fps:
                _cur_ufps = _session_user_fps_map.setdefault(session_id, set())
                if len(_cur_ufps) > 512:
                    _cur_ufps.clear()
                _cur_ufps.update(_snapshot_reliable_user_fps)
            if _snapshot_reliable_session_fps:
                _cur_sfps = _session_digest_map.setdefault(session_id, set())
                if len(_cur_sfps) > 512:
                    _cur_sfps.clear()
                _cur_sfps.update(_snapshot_reliable_session_fps)
            if _snapshot_provider_user_ts_epochs:
                _cur_pu_ts = _session_provider_u_ts_map.setdefault(session_id, {})
                if len(_cur_pu_ts) > 512:
                    _cur_pu_ts.clear()
                for _pu_k, _pu_entries in _snapshot_provider_user_ts_epochs.items():
                    _dst_entries = _cur_pu_ts.setdefault(_pu_k, [])
                    for _pu_ep, _pu_eid in _pu_entries:
                        _matched_idx = next(
                            (
                                i
                                for i, _item in enumerate(_dst_entries)
                                if abs((float(_item[0]) if isinstance(_item, tuple) else float(_item)) - _pu_ep) <= 0.01
                            ),
                            None,
                        )
                        if _matched_idx is None:
                            _dst_entries.append((_pu_ep, _pu_eid))
                        elif _pu_eid:
                            _dst_entries[_matched_idx] = (_pu_ep, _pu_eid)
                    if len(_dst_entries) > 32:
                        _cur_pu_ts[_pu_k] = _dst_entries[-32:]
            if _snapshot_provider_user_digests:
                _cur_pu_dig = _session_provider_u_digest_map.get(session_id)
                if not isinstance(_cur_pu_dig, dict):
                    _cur_pu_dig = {}
                    _session_provider_u_digest_map[session_id] = _cur_pu_dig
                if len(_cur_pu_dig) > 512:
                    _cur_pu_dig.clear()
                _cur_pu_dig.update(_snapshot_provider_user_digests)
            if _snapshot_fallback_fps or _promoted_fallback_fps:
                _cur_fb_fps = _session_fb_fps_map.setdefault(session_id, {})
                if len(_cur_fb_fps) > 512:
                    _cur_fb_fps.clear()
                _cur_fb_fps.update(_snapshot_fallback_fps)
                for _pfp in _promoted_fallback_fps:
                    _cur_fb_fps.pop(_pfp, None)
        # ── P0-C2: persist derived autonomous deliveries (idempotent) ──
        # Only derive when every source enqueue in this snapshot succeeded or
        # was already durable.  Otherwise retry the whole snapshot later; a
        # sidecar must never claim source events that were rejected.
        try:
            if _open_delivery is not None and _open_delivery.event_ids:
                _delivery_groups.append(_open_delivery)
            if _delivery_groups and not source_ingest_failed:
                _delivery_pg = self._pg or self.pg
                _delivery_embed_cfg = safe_embed_cfg(self._config) if self._config else None
                for _dg in _delivery_groups:
                    try:
                        _assistant_delivery.write_delivery(
                            _delivery_pg, _dg, strict=True, embed_cfg=_delivery_embed_cfg
                        )
                    except Exception as _e_del:
                        logger.warning(
                            "sync_turn delivery write 失败 (非阻塞): %s",
                            _safe_err(_e_del)[:120],
                        )
        except Exception as _e_delivery:
            logger.warning(
                "sync_turn delivery derivation failed (non-blocking): %s",
                _safe_err(_e_delivery)[:120],
            )

        # unconditional sync_count update — even on no-op replays (I3, I6).
        # We retain it for backward compatibility and as an observable
        # signal of the most recent snapshot length.  The per-session
        # identity set ``synced_message_ids`` remains the AUTHORITATIVE
        # delta cursor.
        if not source_ingest_failed:
            context.synced_count = len(messages)
        # 写 j/ trace — 已禁用（PG 断连时用 state.db 恢复，不写碎片 .md 文件）
        # if not self.pg or not self.pg.is_connected():
        #     try:
        #         from .j_writer import write_turn
        #         cfg = self._config or {}
        #         write_turn(session_id, messages, cfg)
        #     except Exception:
        #         pass
        # v4 fix: checkpoint 机制已禁用 — sync_turn 已实时写 QA 对到 qa_pairs,
        # 旧的每 10 轮写一张空内容 projects 卡会污染 projects 类目, 且文件名
        # checkpoint_{sid}_{YYYY-MM-DD}.md 同日多次会撞名覆盖, 现在直接注释掉。
        # 计数仍保留 (_checkpoint_counter) 以便后续如果需要再启用时无缝接入。
        # Checkpoint creation remains disabled; keep its counter per session.
        context.checkpoint_count += 1
        ck_count = context.checkpoint_count
        # if ck_count % 10 == 0:
        #     try:
        #         from .card_store import DeepStore
        #         store = DeepStore(self._config or {})
        #         now = datetime.now().strftime("%Y-%m-%d %H:%M")
        #         content = f"Session {session_id[:12]} checkpoint at {now} (turn {ck_count})"
        #         store.write_card(
        #             category="projects",
        #             filename=f"checkpoint_{session_id[:12]}_{now[:16].replace(':', '').replace(' ', '_')}.md",
        #             title=f"checkpoint-{session_id[:8]}",
        #             content=content,
        #             tags=["checkpoint"],
        #         )
        #     except Exception:
        #         pass

        # Phase 6.2: 由 post_flush hook 触发（替代旧 Phase 1 每 5 轮匹配）
        # 旧代码已禁用，逻辑移至 _on_live_flush

        # ── watchdog timer: 60s 自动排空 pending QA ──
        try:
            if self._qa_flush_timer:
                self._qa_flush_timer.cancel()
            self._qa_flush_timer = threading.Timer(60.0, self._flush_all_pending_qa)
            self._qa_flush_timer.daemon = True
            self._qa_flush_timer.start()
        except Exception:
            pass  # timer 启动失败不阻塞 sync_turn

        # ── 观察者触发链 (P1: sync_turn 末尾旁路检查 — 四信号触发, 失败不阻塞热路径) ──
        try:
            on_topics_commit = self._notify_topic_recall_invalidation
            runtime = getattr(self, "_runtime", None)
            observer_service = getattr(runtime, "observer_service", None)
            if observer_service is not None:
                observer_service.trigger(
                    config=self._config,
                    on_topics_commit=on_topics_commit,
                )
            else:
                from .observer import maybe_observe
                if self._pg_pool is not None:
                    maybe_observe(
                        self._config,
                        pool=self._pg_pool,
                        on_topics_commit=on_topics_commit,
                    )
                else:
                    maybe_observe(self._config, on_topics_commit=on_topics_commit)
        except Exception:
            pass  # 观察者触发失败不阻塞 sync_turn

        # B01: 逐事件回执 — 传输层据此说真话
        return _receipt

    def _submit_flush(self, session_id: str, pending: dict) -> bool:
        """异步提交 QA flush — durable first, then queue (fence-aware, truthful handoff).

        Never enqueue without a verifiable durable marker/fallback for THIS item.
        Returns/bounces via bool if durable cannot be verified, so callers
        can preserve context or write exact per-job fallback.
        """
        if not pending or not pending.get("q"):
            return False
        if not getattr(self, '_core_accepting', True) and not getattr(self, '_core_shutdown_handoff', False):
            return False
        if self._is_core_fenced():
            # after fence, only persist, do not enqueue
            try:
                self._persist_qa_pending(session_id, pending)
            except Exception:
                pass
            return False
        # durable outbox first: atomic temp+flush+fsync+replace — must be verifiable
        try:
            persisted = self._persist_qa_pending(session_id, pending)
            # truthful verification: file must exist for THIS job_id
            verified = False
            if persisted is not None:
                try:
                    if isinstance(persisted, Path) and persisted.exists():
                        verified = True
                    elif isinstance(persisted, (str, Path)) and Path(persisted).exists():
                        verified = True
                except Exception:
                    verified = False
            if not verified:
                # durable failure must not silently accept — return False
                return False
        except Exception as e:
            logger.warning("_submit_flush persist failed: %s", _safe_err(e))
            # truthful handoff: do not enqueue without verifiable durable; propagate as False
            return False
        # now enqueue if still accepting — verified durable exists
        if self._is_core_fenced():
            return False
        if not getattr(self, '_core_accepting', True) and not getattr(self, '_core_shutdown_handoff', False):
            return False
        try:
            q = getattr(self, '_flush_queue', None)
            if q is None:
                q = queue.Queue()
                self._flush_queue = q
            # ensure worker running
            if not self._ensure_flush_worker_started(allow_shutdown_handoff=True):
                return False
            q = self._flush_queue
            # check fence again after acquiring lock
            if self._is_core_fenced():
                return False
            if not getattr(self, '_core_accepting', True) and not getattr(self, '_core_shutdown_handoff', False):
                return False
            job_id = self._qa_job_id(session_id, pending)
            if not self._try_mark_qa_job_active(job_id):
                return True
            try:
                q.put((session_id, pending))
            except Exception:
                self._mark_qa_job_inactive(job_id)
                raise
            return True
        except Exception as e:
            logger.warning("_submit_flush 入队失败: %s", _safe_err(e))
            # do not synchronous fallback to _flush_pending_qa here to avoid blocking hot path
            # keep pending durable for retry
            return False

    def _flush_worker_loop(self) -> None:
        """后台 worker — 顺序处理 flush 队列 (FIFO) with stop signal, fence, and periodic disk redrive"""
        import queue as _queue
        last_redrive_mono = time.monotonic()
        while not self._qa_stop.is_set() and not self._is_core_fenced():
            try:
                interval_s = float(getattr(self, "_qa_redrive_interval_s", 15.0))
            except Exception:
                interval_s = 15.0
            if interval_s <= 0:
                interval_s = 15.0
            now_mono = time.monotonic()
            if (now_mono - last_redrive_mono) >= interval_s:
                last_redrive_mono = now_mono
                if (
                    not self._qa_stop.is_set()
                    and not self._is_core_fenced()
                    and getattr(self, "_core_accepting", True)
                ):
                    try:
                        limit = getattr(self, "_qa_redrive_batch_limit", 50)
                        self._sweep_pending_qa_markers(
                            max_enqueue=limit,
                            start_worker=False,
                            source="redrive",
                        )
                    except Exception as e:
                        logger.warning("_flush_worker redrive sweep failed: %s", _safe_err(e))
            try:
                wait_s = min(0.2, max(0.01, interval_s - (time.monotonic() - last_redrive_mono)))
                item = self._flush_queue.get(timeout=wait_s)
            except _queue.Empty:
                continue
            except Exception:
                return
            if item is getattr(self, '_qa_stop_sentinel', None):
                try:
                    self._flush_queue.task_done()
                except Exception:
                    pass
                break
            try:
                session_id, pending = item
            except Exception:
                try:
                    self._flush_queue.task_done()
                except Exception:
                    pass
                continue
            job_id = self._qa_job_id(session_id, pending)
            # fence check before processing: if fenced after dequeue, keep durable marker and skip PG
            if self._is_core_fenced():
                try:
                    self._mark_qa_job_inactive(job_id)
                except Exception:
                    pass
                try:
                    self._flush_queue.task_done()
                except Exception:
                    pass
                continue
            try:
                self._flush_pending_qa(session_id, pending)
            except Exception as e:
                logger.warning("_flush_worker 处理失败: %s", _safe_err(e))
            finally:
                try:
                    self._mark_qa_job_inactive(job_id)
                except Exception:
                    pass
                try:
                    self._flush_queue.task_done()
                except Exception:
                    pass

    @staticmethod
    def _qa_source_id(session_id: str, q_turn, q_msg_id: str, host: str = "") -> str:
        """Durable derived-QA identity.

        Legacy callers (no host) keep the historical template byte-for-byte,
        so rows already in qa_pairs keep their identity.  An explicit host is
        namespaced, so identical session/qa ids from two hosts cannot collide.
        """
        try:
            from .bridge_contract import LEGACY_HOST
        except Exception:  # pragma: no cover
            LEGACY_HOST = "legacy"
        host_key = str(host or "").strip()
        if q_msg_id:
            if host_key and host_key != LEGACY_HOST:
                return f"qa_sync/{host_key}/{session_id}/{q_msg_id}"
            return f"qa_sync/{session_id}/{q_turn}/{q_msg_id[:16]}"
        return f"qa_sync/{session_id}/{q_turn}"

    @staticmethod
    def _qa_canonical_identity(session_id: str, q_msg_id: str, host: str = "") -> tuple[str | None, str | None]:
        """Return (source_host, source_event_id) for canonical non-legacy turns, else (None, None)."""
        try:
            from .bridge_contract import LEGACY_HOST
        except Exception:  # pragma: no cover
            LEGACY_HOST = "legacy"
        host_key = str(host or "").strip()
        sess_key = str(session_id or "").strip()
        ev_key = str(q_msg_id or "").strip()
        if host_key and host_key.lower() != LEGACY_HOST and sess_key and ev_key:
            return host_key, ev_key
        return None, None

    def _resolve_late_assistant_derivation(self, *, session_id: str, host: str,
                                           msg_id: str, content: str,
                                           event_turn, timestamp=None,
                                           anchor_event_id: str | None = None) -> str | None:
        """P0-A: durably re-derive a late assistant event into its owning QA.

        Called from ``sync_turn`` when an assistant event was already accepted
        by the source layer but its QA derivation did not happen — pending was
        flushed, replaced by a newer user turn, or lost to a restart.

        Returns one of:

        * ``"completed_late"`` — the owning QA row existed and this event was
          atomically appended to its answer + merged_event_ids.
        * ``"recovered_late"`` — the owning QA row did not exist yet; the pair
          was rebuilt from the durable U1 and submitted through the normal
          flush chain (NOT parked on ``context.pending_qa``).
        * ``"already_merged"`` — durable truth proves this event is already in
          the owning QA (replay / concurrent double-write).
        * ``None`` — not resolvable (no host turn, no U1, no PG, any error):
          the caller keeps its pre-existing held/skip semantics.  Never raises.

        Correctness rests entirely on the durable queries + the SQL guard; the
        per-session memo is only a replay accelerator (DESIGN-p0a §7).
        """
        try:
            if not session_id or not msg_id or not (event_turn or anchor_event_id):
                return None
            try:
                from .bridge_contract import LEGACY_HOST as _LEGACY
            except Exception:  # pragma: no cover
                _LEGACY = "legacy"
            host_key = str(host or "").strip()
            if not host_key or host_key == _LEGACY:
                return None
            try:
                _content_hash = hashlib.sha1(
                    (content or "").encode("utf-8", errors="replace")
                ).hexdigest()[:12]
            except Exception:
                _content_hash = ""
            memo_key = f"{host_key}|{msg_id}|{_content_hash}"

            context = None
            try:
                context = self.get_session_context(session_id, create=False)
            except Exception:
                context = None
            if context is not None:
                try:
                    with self._qa_lock:
                        if context.late_derivation_memo.get(memo_key) == "done":
                            return "already_merged"
                except Exception:
                    pass

            def _remember() -> None:
                if context is None:
                    return
                try:
                    with self._qa_lock:
                        context.late_derivation_memo[memo_key] = "done"
                except Exception:
                    pass

            pg = self._pg or self.pg
            if pg is None:
                return None

            # ── step 1+2: locate U1 and the QA row it owns (durable) ──
            u1 = None
            qa_row = None
            try:
                with _lease_pg_store(pg) as conn:
                    if not conn:
                        return None
                    with conn.cursor() as cur:
                        if anchor_event_id:
                            # P0-C1 §4: the owning user turn is located by the
                            # snapshot's structural anchor (event identity), not
                            # by turn identity — compaction rewrites turns.
                            cur.execute(
                                "SELECT id, event_id, turn_id, content, timestamp, "
                                "tool_calls, tool_results "
                                "FROM conversation_stream "
                                "WHERE session_id=%s AND role='user' AND host=%s "
                                "AND event_id=%s ORDER BY id DESC LIMIT 1",
                                (session_id, host_key, str(anchor_event_id)),
                            )
                        else:
                            cur.execute(
                                "SELECT id, event_id, turn_id, content, timestamp, "
                                "tool_calls, tool_results "
                                "FROM conversation_stream "
                                "WHERE session_id=%s AND role='user' AND host=%s "
                                "AND host_turn_id=%s ORDER BY id DESC LIMIT 1",
                                (session_id, host_key, str(event_turn)),
                            )
                        u1 = cur.fetchone()
                        if u1 is None:
                            return None
                        qa_source_id = self._qa_source_id(
                            session_id, str(u1[2]), u1[1], host=host_key)
                        c_host, c_event_id = self._qa_canonical_identity(
                            session_id, u1[1], host=host_key)
                        if c_host is not None and c_event_id is not None:
                            cur.execute(
                                "SELECT id, answer, merged_event_ids, question "
                                "FROM qa_pairs WHERE source_id=%s "
                                "OR (source_host=%s AND session_id=%s AND source_event_id=%s) "
                                "LIMIT 1",
                                (qa_source_id, c_host, session_id, c_event_id),
                            )
                        else:
                            cur.execute(
                                "SELECT id, answer, merged_event_ids, question "
                                "FROM qa_pairs WHERE source_id=%s LIMIT 1",
                                (qa_source_id,),
                            )
                        qa_row = cur.fetchone()
            except Exception as e:
                logger.warning(
                    "_resolve_late_assistant_derivation 查询失败 (非阻塞): %s",
                    _safe_err(e)[:120],
                )
                return None

            if qa_row is not None:
                return self._late_merge_into_qa(
                    pg=pg, qa_row=qa_row, msg_id=msg_id, content=content,
                    remember=_remember,
                )

            # ── step 5: Q not flushed yet → rebuild the pair and flush ──
            u1_content = str(u1[3] or "")
            if not u1_content.strip():
                return None
            pending = {
                "q": u1_content,
                "a": content,
                "q_msg_id": u1[1],
                "q_turn": str(u1[2]),
                "q_event_turn": str(event_turn or u1[2] or ""),
                "host": host_key,
                "q_ts": u1[4],
                "tool_calls": u1[5] or [],
                "tool_results": u1[6] or [],
                "a_event_ids": [msg_id],
            }
            ok = False
            try:
                ok = bool(self._submit_flush(session_id, pending))
            except Exception as e:
                logger.warning(
                    "_resolve_late_assistant_derivation submit 失败: %s",
                    _safe_err(e)[:120],
                )
                ok = False
            if not ok:
                try:
                    _p = self._persist_qa_pending(session_id, pending)
                    ok = _p is not None and Path(_p).exists()
                except Exception:
                    ok = False
            if ok:
                _remember()
                return "recovered_late"
            return None
        except Exception as e:
            logger.warning(
                "_resolve_late_assistant_derivation 失败 (非阻塞): %s",
                _safe_err(e)[:120],
            )
            return None

    def _late_merge_into_qa(self, *, pg, qa_row, msg_id: str, content: str,
                            remember) -> str | None:
        """Atomically append one late event to an existing QA row.

        Returns ``"completed_late"`` / ``"already_merged"`` / ``None``.  The
        UPDATE guard ``NOT (merged_event_ids @> [msg_id])`` makes concurrent
        double-writes collapse to exactly one append.
        """
        try:
            qa_id = qa_row[0]
            old_answer = qa_row[1] or ""
            members = _jsonb_str_list(qa_row[2])
            question = qa_row[3] or ""
            if msg_id in members:
                remember()
                return "already_merged"
            if (
                old_answer
                and any(str(m).startswith("fb:assistant|") for m in members)
                and content.strip() == old_answer.strip()
            ):
                remember()
                return "already_merged"
            new_answer = content if not old_answer else old_answer + "\n" + content
            members_json = json.dumps([msg_id])

            # Embedding recompute (mirrors _flush_pending_qa): short path =
            # one vector; long path = rebuild qa_embedding_chunks + aggregate
            # parent.  Any failure keeps the OLD vector and records a durable
            # embedding_failure marker — the answer merge still lands.
            embed_cfg = safe_embed_cfg(self._config) if self._config else None
            emb_str = None
            fp = ""
            embedding_error: BaseException | None = None
            pending_long_chunks: list[tuple] = []
            if embed_cfg is not None:
                try:
                    from .embedding import embed_batch
                    from .embed_chunks import (
                        build_qa_embedding_representation,
                        aggregate_parent_embedding,
                    )
                    from .pg_store import _resolve_embed_cfg
                    fp, _ = _resolve_embed_cfg(embed_cfg)
                    short_text_for_emb = (
                        f"{question}\n{new_answer}" if new_answer else question)
                    representation = build_qa_embedding_representation(
                        question, new_answer, embed_cfg,
                        short_text_for_emb=short_text_for_emb,
                    )
                    if representation.is_long:
                        chunk_texts = [c.embed_text for c in representation.chunks]
                        child_vecs = embed_batch(
                            chunk_texts, embed_cfg, collision_safe_key=True)
                        if len(child_vecs) != len(representation.chunks):
                            raise RuntimeError(
                                f"late-merge provider returned {len(child_vecs)} "
                                f"vectors for {len(representation.chunks)} chunks")
                        parent = aggregate_parent_embedding(child_vecs)
                        emb_str = "[" + ",".join(str(x) for x in parent) + "]"
                        pending_long_chunks = list(
                            zip(representation.chunks, child_vecs))
                    else:
                        embeds = embed_batch([representation.embed_text], embed_cfg)
                        if embeds and embeds[0] and any(x != 0.0 for x in embeds[0]):
                            emb_str = "[" + ",".join(str(x) for x in embeds[0]) + "]"
                        else:
                            raise RuntimeError(
                                "embedding API returned an empty vector")
                except Exception as e:
                    embedding_error = e
                    emb_str = None
                    fp = ""
                    pending_long_chunks = []

            cfg_v2_pre = getattr(self, "_config", None) or getattr(self, "config", None)
            if (
                self._is_topic_v2_enabled(cfg_v2_pre)
                and not getattr(self, "_topic_v2_baseline_checked", False)
            ):
                try:
                    self._ensure_topic_v2_baseline()
                except Exception:
                    pass

            rowcount = 0
            with _lease_pg_store(pg) as conn:
                if not conn:
                    return None
                manual_tx = getattr(conn, "autocommit", None) is True
                try:
                    with conn.cursor() as cur:
                        if manual_tx:
                            cur.execute("BEGIN")
                        if emb_str:
                            cur.execute(
                                "UPDATE qa_pairs "
                                "SET answer = CASE WHEN COALESCE(answer,'') = '' "
                                "THEN %s ELSE answer || E'\\n' || %s END, "
                                "merged_event_ids = merged_event_ids || %s::jsonb, "
                                "embedding = %s::vector, embed_model = %s "
                                "WHERE id = %s AND NOT (merged_event_ids @> %s::jsonb)",
                                (content, content, members_json,
                                 emb_str, fp, qa_id, members_json),
                            )
                        else:
                            cur.execute(
                                "UPDATE qa_pairs "
                                "SET answer = CASE WHEN COALESCE(answer,'') = '' "
                                "THEN %s ELSE answer || E'\\n' || %s END, "
                                "merged_event_ids = merged_event_ids || %s::jsonb "
                                "WHERE id = %s AND NOT (merged_event_ids @> %s::jsonb)",
                                (content, content, members_json,
                                 qa_id, members_json),
                            )
                        try:
                            rowcount = int(getattr(cur, "rowcount", 0) or 0)
                        except Exception:
                            rowcount = 0
                        if rowcount > 0 and pending_long_chunks:
                            self._replace_qa_embedding_chunks(
                                cur, qa_id, pending_long_chunks, fp)
                        if rowcount > 0 and embedding_error is not None:
                            try:
                                from .embed_failures import record_embedding_failure
                                record_embedding_failure(
                                    conn=conn, entity_table="qa_pairs",
                                    entity_id=str(qa_id), phase="late_merge",
                                    error=embedding_error, commit=False,
                                )
                            except Exception:
                                pass
                        cfg_v2_late = getattr(self, "_config", None) or getattr(self, "config", None)
                        if rowcount > 0 and qa_id and self._is_topic_v2_enabled(cfg_v2_late):
                            has_tv2_state = False
                            try:
                                cur.execute("SELECT to_regclass('public.topic_v2_state')")
                                trow = cur.fetchone()
                                has_tv2_state = bool(trow and trow[0])
                            except Exception as probe_err:
                                if "unmodelled sql" not in str(probe_err).lower():
                                    raise
                            if has_tv2_state:
                                cur.execute(
                                    "UPDATE public.topic_v2_state "
                                    "SET reprocess_qa_ids = CASE "
                                    "    WHEN COALESCE(reprocess_qa_ids, '[]'::jsonb) @> to_jsonb(ARRAY[%s::bigint]) "
                                    "        THEN reprocess_qa_ids "
                                    "    ELSE COALESCE(reprocess_qa_ids, '[]'::jsonb) || to_jsonb(%s::bigint) "
                                    "END, "
                                    "reprocess_qa_versions = COALESCE(reprocess_qa_versions, '{}'::jsonb) || jsonb_build_object("
                                    "    %s::text, "
                                    "    COALESCE((reprocess_qa_versions ->> %s::text)::bigint, 0) + 1"
                                    "), "
                                    "updated_at = NOW() "
                                    "WHERE state_key = 'default'",
                                    (int(qa_id), int(qa_id), str(int(qa_id)), str(int(qa_id))),
                                )
                                try:
                                    _rq_rows = int(getattr(cur, "rowcount", 0) or 0)
                                except Exception:
                                    _rq_rows = 0
                                if _rq_rows <= 0:
                                    raise RuntimeError(
                                        "topic_v2_state default row missing; late-merge reprocess enqueue not persisted"
                                    )
                        if manual_tx:
                            cur.execute("COMMIT")
                    if not manual_tx:
                        conn.commit()
                except Exception as e:
                    if manual_tx:
                        try:
                            with conn.cursor() as rcur:
                                rcur.execute("ROLLBACK")
                        except Exception:
                            pass
                    else:
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                    logger.warning(
                        "_late_merge_into_qa UPDATE 失败 (非阻塞): %s",
                        _safe_err(e)[:120],
                    )
                    return None
            if rowcount > 0:
                remember()
                try:
                    cfg_v2 = getattr(self, "_config", None) or getattr(self, "config", None)
                    if (
                        self._is_topic_v2_enabled(cfg_v2)
                        and not getattr(self, "_topic_v2_stop_requested", False)
                        and (
                            getattr(self, "_topic_v2_worker", None) is not None
                            or getattr(self, "_live_buffer", None) is not None
                        )
                    ):
                        wake_ev = self._ensure_topic_v2_worker()
                        wake_ev.set()
                except Exception:
                    pass
                return "completed_late"
            # guard says a concurrent writer already merged this event
            remember()
            return "already_merged"
        except Exception as e:
            logger.warning(
                "_late_merge_into_qa 失败 (非阻塞): %s", _safe_err(e)[:120],
            )
            return None

    @staticmethod
    def _replace_qa_embedding_chunks(cur, qa_id, chunks: list[tuple], fp: str) -> None:
        """Rebuild qa_embedding_chunks for a late-merged long QA (flush parity)."""
        cur.execute("DELETE FROM qa_embedding_chunks WHERE qa_id=%s", (qa_id,))
        for chunk, child_vec in chunks:
            child_str = "[" + ",".join(str(x) for x in child_vec) + "]"
            cur.execute(
                """
                INSERT INTO qa_embedding_chunks
                    (qa_id, chunk_index, source_field, source_start,
                     source_end, source_sha256, token_count,
                     representation_version, embedding, embed_model,
                     content, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s,
                        %s::vector, %s, %s, NOW())
                ON CONFLICT (qa_id, chunk_index) DO UPDATE SET
                    source_field=EXCLUDED.source_field,
                    source_start=EXCLUDED.source_start,
                    source_end=EXCLUDED.source_end,
                    source_sha256=EXCLUDED.source_sha256,
                    token_count=EXCLUDED.token_count,
                    representation_version=EXCLUDED.representation_version,
                    embedding=EXCLUDED.embedding,
                    embed_model=EXCLUDED.embed_model,
                    content=EXCLUDED.content
                """,
                (
                    qa_id, chunk.chunk_index, chunk.source_field,
                    chunk.source_start, chunk.source_end, chunk.source_sha256,
                    chunk.token_count, chunk.representation_version,
                    child_str, fp, chunk.text,
                ),
            )

    def _flush_pending_qa(self, session_id: str, pending: dict) -> None:
        """把 pending 的 (q, a) 配对算 embedding + 写 qa_pairs -- fence-aware, durable ack"""
        # fence check before any remote work
        if self._is_core_fenced():
            return
        job_id = self._qa_job_id(session_id, pending) if isinstance(pending, dict) else ""
        added_active = self._try_mark_qa_job_active(job_id) if job_id else False
        try:
            self._flush_pending_qa_impl(session_id, pending)
        finally:
            if added_active:
                self._mark_qa_job_inactive(job_id)

    def _flush_pending_qa_impl(self, session_id: str, pending: dict) -> None:
        from .embedding import embed_batch
        q = (pending.get("q") or "").strip()
        a = (pending.get("a") or "").strip()
        q_msg_id = pending.get("q_msg_id", "")
        q_turn = pending.get("q_turn", "")
        if not q:
            return  # 空 q 直接跳过 (理论上不会到这里, sync_turn 已防)
        # open q without answer is also durable but not flushed to PG yet? Spec says open q must be retained as marker.
        # For flush, we allow empty a as valid (existing write contract writes q with empty a)
        # So do not return if a empty; instead insert with a="" (worker will handle)
        _pending_host = ""
        try:
            _pending_host = str((pending or {}).get("host") or "").strip()
        except Exception:
            _pending_host = ""
        from .ingest import _normalize_attribution
        p_attr = _normalize_attribution((pending or {}).get("attribution"))
        has_scope = any(p_attr)
        if has_scope:
            MemoryScope(
                scope=p_attr[0],
                project_id=p_attr[1],
                agent_id=p_attr[2],
                session_id=session_id,
            ).validate()
        source_id = self._qa_source_id(session_id, q_turn, q_msg_id, host=_pending_host)
        source_host, source_event_id = self._qa_canonical_identity(
            session_id, q_msg_id, host=_pending_host
        )

        parsed_q_ts = _parse_msg_timestamp(pending.get("q_ts"))
        if not isinstance(parsed_q_ts, datetime):
            parsed_q_ts = datetime.now(timezone.utc)
        timestamp = parsed_q_ts

        # Schema gate (early): refuse before spending an embedding call and
        # before touching the marker's attempt counters. The verdict is cached
        # for the process lifetime when healthy, so this costs nothing on the
        # hot path; while blocked it is re-probed at most once a minute.
        try:
            pre_status = self.schema_status()
        except Exception:  # noqa: BLE001
            pre_status = None
        if pre_status is not None and getattr(pre_status, "write_blocked", False):
            self._log_schema_blocked(pre_status)
            return

        if not getattr(self, "_topic_v2_baseline_checked", False):
            self._ensure_topic_v2_baseline()

        # 1. 算 embedding — short path unchanged, long path via v3core.embed_chunks
            # (v0.2 closing round, docs/QA-EMBEDDING-INDEX-DESIGN.md §2, §3).
        #
        # Short QA: exact representation (question + "\n" + answer) is byte-
        # identical to the previous contract. Long QA: token-safe non-
        # overlapping chunks are persisted in qa_embedding_chunks; the parent
        # qa_pairs.embedding is the L2-normalized mean of successful child
        # vectors (aggregate_parent_embedding). A long-QA failure leaves a
        # retryable marker and never acknowledges fully durable.
        embed_cfg = safe_embed_cfg(self._config) if self._config else None
        emb = None
        embedding_failed = False
        embedding_error: BaseException | None = None
        # chunks to persist alongside the parent qa_pairs row when the
        # long path succeeds. Each tuple is (EmbedChunk, embedding_vector).
        # Empty list on the short path or on long failure.
        pending_long_chunks: list[tuple] = []
        if embed_cfg is not None:
            # Mark before remote work: if the process dies after the provider
            # call but before the DB commit, restart sees an in-flight durable
            # marker instead of an unexplained NULL embedding.
            self._mark_qa_embedding_started(session_id, pending)
            # fence before embedding
            if self._is_core_fenced():
                return
            embed_phase = "embedding"
            try:
                from .embed_chunks import (
                    build_qa_embedding_representation,
                    aggregate_parent_embedding,
                    TokenizerUnavailableError,
                )
                short_text_for_emb = f"{q}\n{a}" if a else q
                representation = build_qa_embedding_representation(
                    q, a, embed_cfg,
                    short_text_for_emb=short_text_for_emb,
                )
                if representation.is_long:
                    embed_phase = "chunk_embedding"
                    # Long path: tokenizer-aware split, embed each chunk,
                    # aggregate the parent. collision_safe_key=True ensures
                    # distinct long chunks that share a 500-char prefix
                    # don't collapse (one-chunk-one-vector contract).
                    chunk_texts = [
                        c.embed_text for c in representation.chunks
                    ]
                    child_vecs = embed_batch(
                        chunk_texts, embed_cfg, collision_safe_key=True,
                    )
                    if len(child_vecs) != len(representation.chunks):
                        # Defensive: provider returned a partial / mismatched
                        # result. We refuse to fabricate a parent vector.
                        raise RuntimeError(
                            f"long-QA provider returned {len(child_vecs)} "
                            f"vectors for {len(representation.chunks)} chunks "
                            f"(model={embed_cfg.get('model')!r})"
                        )
                    emb = aggregate_parent_embedding(child_vecs)
                    pending_long_chunks = list(
                        zip(representation.chunks, child_vecs)
                    )
                else:
                    # Short path: byte-identical to the previous contract
                    # (legacy t[:500] dedup key is fine because the text is
                    # short and never collides).
                    embeds = embed_batch([representation.embed_text], embed_cfg)
                    if embeds and embeds[0] and any(x != 0.0 for x in embeds[0]):
                        emb = embeds[0]
                    else:
                        embedding_failed = True
                        embedding_error = RuntimeError(
                            "embedding API returned an empty vector"
                        )
            except TokenizerUnavailableError as e:
                # Fail-closed: the configured tokenizer cannot be loaded
                # AND no override was supplied. We MUST NOT send an unsafe
                # over-limit request. Leave the marker for retry; do not
                # acknowledge fully durable.
                logger.warning(
                    "_flush_pending_qa long-QA tokenizer unavailable: %s",
                    _safe_err(e),
                )
                embedding_failed = True
                embedding_error = e
                emb = None
                pending_long_chunks = []
                embed_phase = "tokenizer"
            except ValueError as e:
                # Configuration/dimension/input-limit failures are durable
                # failures, not reasons to manufacture an acknowledged NULL.
                embedding_failed = True
                embedding_error = e
                emb = None
                pending_long_chunks = []
            except Exception as e:
                logger.warning("_flush_pending_qa embedding 失败: %s", _safe_err(e))
                embedding_failed = True
                embedding_error = e
                emb = None
            if not embedding_failed:
                self._mark_qa_embedding_success_pending_db(session_id, pending)
            elif embedding_error is not None:
                self._mark_qa_embedding_failure(
                    session_id, pending, embedding_error, phase=embed_phase
                )
            # fence after embedding
            if self._is_core_fenced():
                return

        # 2. 写 qa_pairs (PG) -- fence before lease
        if self._is_core_fenced():
            return
        should_ack = False
        existing_already_durable = False
        existing_requires_repair = False
        repair_committed = False
        new_insert_committed = False
        new_fully_durable_insert = False

        try:
            pg = self._pg or self.pg  # property — lazy connect
            with _lease_pg_store(pg) as conn:
                if not conn:
                    logger.debug("_flush_pending_qa PG 不可用, 跳过写入 (q_turn=%s)", q_turn)
                    self._mark_qa_embedding_failure(
                        session_id,
                        pending,
                        RuntimeError("PG connection unavailable"),
                        phase="db_unavailable",
                    )
                    return
                # fence re-check after lease acquired? if fenced, skip PG use
                if self._is_core_fenced():
                    return
                # Schema gate: refuse to attempt an INSERT the database cannot
                # accept. Without this the flush raises 42703 on every turn
                # (the 2026-10-19 failure: 126 logged attempts, no row, no
                # actionable message). The marker is retained, so the pending
                # QA stays recoverable once the additive upgrade is applied.
                schema_status = self._schema_readiness(conn)
                if schema_status is not None and schema_status.write_blocked:
                    self._log_schema_blocked(schema_status)
                    should_ack = False
                    return
                if not getattr(self, "_topic_v2_baseline_checked", False):
                    self._ensure_topic_v2_baseline(pg_override=conn)
                cfg_v2_gate = getattr(self, "_config", None) or getattr(self, "config", None)
                if (
                    self._is_topic_v2_enabled(cfg_v2_gate)
                    and not self._is_topic_v2_backfill_enabled(cfg_v2_gate)
                    and not getattr(self, "_topic_v2_baseline_checked", False)
                ):
                    logger.warning(
                        "_flush_pending_qa deferred: Topic V2 baseline watermark not initialized (q_turn=%s)",
                        q_turn,
                    )
                    should_ack = False
                    return
                with conn.cursor() as cur:
                    emb_str = None
                    fp = ""
                    if emb:
                        emb_str = "[" + ",".join(str(x) for x in emb) + "]"
                        if embed_cfg:
                            try:
                                from .pg_store import _resolve_embed_cfg
                                fp, _ = _resolve_embed_cfg(embed_cfg)
                            except Exception as _e_fp:
                                logger.warning("_flush_pending_qa 解析 fingerprint 失败: %s", _safe_err(_e_fp))
                                raise
                    def _persist_long_chunks(parent_id: int) -> None:
                        """Persist derived spans only after every child vector succeeded."""
                        if not pending_long_chunks:
                            return
                        cur.execute("DELETE FROM qa_embedding_chunks WHERE qa_id=%s", (parent_id,))
                        for chunk, child_vec in pending_long_chunks:
                            child_str = "[" + ",".join(str(x) for x in child_vec) + "]"
                            cur.execute(
                                """
                                INSERT INTO qa_embedding_chunks
                                    (qa_id, chunk_index, source_field, source_start,
                                     source_end, source_sha256, token_count,
                                     representation_version, embedding, embed_model,
                                     content, created_at)
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s,
                                        %s::vector, %s, %s, NOW())
                                ON CONFLICT (qa_id, chunk_index) DO UPDATE SET
                                    source_field=EXCLUDED.source_field,
                                    source_start=EXCLUDED.source_start,
                                    source_end=EXCLUDED.source_end,
                                    source_sha256=EXCLUDED.source_sha256,
                                    token_count=EXCLUDED.token_count,
                                    representation_version=EXCLUDED.representation_version,
                                    embedding=EXCLUDED.embedding,
                                    embed_model=EXCLUDED.embed_model,
                                    content=EXCLUDED.content
                                """,
                                (
                                    parent_id, chunk.chunk_index, chunk.source_field,
                                    chunk.source_start, chunk.source_end, chunk.source_sha256,
                                    chunk.token_count, chunk.representation_version,
                                    child_str, fp, chunk.text,
                                ),
                            )

                    if has_scope and not has_table_scope_columns(cur, "qa_pairs"):
                        logger.warning(
                            "_flush_pending_qa deferred: qa_pairs scope columns missing "
                            "(run m1_scope_attribution migration; marker retained)"
                        )
                        should_ack = False
                        return
                    if has_scope:
                        if source_host is not None and source_event_id is not None:
                            cur.execute(
                                "SELECT id, (embedding IS NOT NULL), COALESCE(scope, ''), COALESCE(project_id, ''), COALESCE(agent_id, '') "
                                "FROM qa_pairs WHERE source_id=%s "
                                "OR (source_host=%s AND session_id=%s AND source_event_id=%s) LIMIT 1",
                                (source_id, source_host, session_id, source_event_id),
                            )
                        else:
                            cur.execute(
                                "SELECT id, (embedding IS NOT NULL), COALESCE(scope, ''), COALESCE(project_id, ''), COALESCE(agent_id, '') "
                                "FROM qa_pairs WHERE source_id=%s LIMIT 1",
                                (source_id,),
                            )
                        existing = cur.fetchone()
                        if existing is not None:
                            ex_attr = (
                                str(existing[2] or "").strip().lower(),
                                str(existing[3] or "").strip(),
                                str(existing[4] or "").strip(),
                            )
                            if ex_attr != p_attr:
                                logger.warning(
                                    "_flush_pending_qa attribution conflict on source_id=%s; marker retained",
                                    source_id,
                                )
                                should_ack = False
                                return
                    else:
                        if source_host is not None and source_event_id is not None:
                            cur.execute(
                                "SELECT id, (embedding IS NOT NULL) FROM qa_pairs "
                                "WHERE source_id=%s "
                                "OR (source_host=%s AND session_id=%s AND source_event_id=%s) LIMIT 1",
                                (source_id, source_host, session_id, source_event_id),
                            )
                        else:
                            cur.execute(
                                "SELECT id, (embedding IS NOT NULL) FROM qa_pairs "
                                "WHERE source_id=%s LIMIT 1",
                                (source_id,),
                            )
                        existing = cur.fetchone()
                    if existing is None and not has_scope:
                        cur.execute(
                            "SELECT id, (embedding IS NOT NULL) FROM qa_pairs "
                            "WHERE session_id=%s AND question=%s AND answer=%s LIMIT 1",
                            (session_id, q, a),
                        )
                        existing = cur.fetchone()
                    if existing:
                        existing_id = existing[0] if isinstance(existing, (tuple, list)) else None
                        # A one-column legacy SELECT can only prove existence;
                        # preserve its old already-durable/no-op meaning.
                        has_embedding = (
                            True if not isinstance(existing, (tuple, list)) or len(existing) < 2
                            else bool(existing[1])
                        )
                        existing_requires_repair = not has_embedding and embed_cfg is not None
                        existing_already_durable = has_embedding or embed_cfg is None
                        if existing_already_durable:
                            # A legacy long QA may have a parent vector but no sidecar yet.
                            # Complete the derived index without touching the source row.
                            if has_embedding and pending_long_chunks and existing_id is not None:
                                _persist_long_chunks(int(existing_id))
                                conn.commit()
                            should_ack = existing_already_durable
                            return
                        if existing_requires_repair and emb_str is None:
                            logger.warning(
                                "_flush_pending_qa existing row has NULL embedding; marker retained"
                            )
                            should_ack = False
                            return
                        cur.execute(
                            "UPDATE qa_pairs SET embedding=%s::vector, embed_model=%s "
                            "WHERE id=%s AND embedding IS NULL",
                            (emb_str, fp, existing_id),
                        )
                        rowcount = getattr(cur, "rowcount", None)
                        if rowcount is not None and int(rowcount) == 0:
                            conn.rollback()
                            should_ack = False
                            return
                        _persist_long_chunks(existing_id)
                        conn.commit()
                        repair_committed = True
                        should_ack = repair_committed
                        return
                    if has_scope:
                        _scope_cols = ", scope, project_id, agent_id"
                        _scope_vals = ", %s, %s, %s"
                        _scope_params = (p_attr[0], p_attr[1] or None, p_attr[2] or None)
                    else:
                        _scope_cols = ""
                        _scope_vals = ""
                        _scope_params = ()
                    if emb_str:
                        cur.execute(
                            f"""
                            INSERT INTO qa_pairs
                                (source_id, session_id, turn_id, question, answer,
                                 tool_calls, tool_results, timestamp, source, embedding, embed_model,
                                 merged_event_ids, source_host, source_event_id{_scope_cols}, created_at)
                            VALUES (%s, %s, %s, %s, %s,
                                    %s::jsonb, %s::jsonb, %s, %s, %s::vector, %s,
                                    %s::jsonb, %s, %s{_scope_vals}, NOW())
                            ON CONFLICT DO NOTHING
                            """,
                            (
                                source_id, session_id, q_turn, q, a,
                                json.dumps(pending.get("tool_calls") or [], ensure_ascii=False),
                                json.dumps(pending.get("tool_results") or [], ensure_ascii=False),
                                timestamp, "live_sync",
                                emb_str, fp,
                                json.dumps(pending.get("a_event_ids") or [], ensure_ascii=False),
                                source_host, source_event_id,
                                *_scope_params,
                            ),
                        )
                    else:
                        cur.execute(
                            f"""
                            INSERT INTO qa_pairs
                                (source_id, session_id, turn_id, question, answer,
                                 tool_calls, tool_results, timestamp, source,
                                 merged_event_ids, source_host, source_event_id{_scope_cols}, created_at)
                            VALUES (%s, %s, %s, %s, %s,
                                    %s::jsonb, %s::jsonb, %s, %s,
                                    %s::jsonb, %s, %s{_scope_vals}, NOW())
                            ON CONFLICT DO NOTHING
                            """,
                            (
                                source_id, session_id, q_turn, q, a,
                                json.dumps(pending.get("tool_calls") or [], ensure_ascii=False),
                                json.dumps(pending.get("tool_results") or [], ensure_ascii=False),
                                timestamp, "live_sync",
                                json.dumps(pending.get("a_event_ids") or [], ensure_ascii=False),
                                source_host, source_event_id,
                                *_scope_params,
                            ),
                        )
                    insert_rc = getattr(cur, "rowcount", None)
                    if (
                        insert_rc is not None
                        and int(insert_rc) == 0
                        and emb_str
                        and source_host is not None
                        and source_event_id is not None
                    ):
                        # A concurrent import may have won the canonical insert race
                        # with embedding=NULL; repair it in-place without duplicating.
                        cur.execute(
                            "UPDATE qa_pairs SET embedding=%s::vector, embed_model=%s "
                            "WHERE source_host=%s AND session_id=%s AND source_event_id=%s "
                            "AND embedding IS NULL",
                            (emb_str, fp, source_host, session_id, source_event_id),
                        )
                    if pending_long_chunks:
                        if source_host is not None and source_event_id is not None:
                            cur.execute(
                                "SELECT id FROM qa_pairs WHERE source_id=%s "
                                "OR (source_host=%s AND session_id=%s AND source_event_id=%s) LIMIT 1",
                                (source_id, source_host, session_id, source_event_id),
                            )
                        else:
                            cur.execute("SELECT id FROM qa_pairs WHERE source_id=%s LIMIT 1", (source_id,))
                        parent_row = cur.fetchone()
                        if not parent_row:
                            raise RuntimeError("qa_pairs parent row missing after INSERT")
                        _persist_long_chunks(int(parent_row[0]))
                    conn.commit()
                    new_insert_committed = True
                    # A configured embedding is a durability requirement.  A
                    # raw row is still valuable, but it cannot acknowledge the
                    # durable outbox until its vector exists.
                    new_fully_durable_insert = new_insert_committed and not (
                        embed_cfg is not None and embedding_failed
                    )
                    should_ack = new_fully_durable_insert
                logger.debug(
                    "_flush_pending_qa 已写入 (session=%s turn=%s source_id=%s emb=%s)",
                    session_id, q_turn, source_id, "yes" if emb else "no",
                )
        except Exception as e:
            # Any exception means the configured durability contract is not
            # proven. Keep the marker and classify the DB write failure so a
            # repair planner can distinguish it from provider failures.
            logger.warning("_flush_pending_qa 写 qa_pairs 失败: %s", _safe_err(e))
            self._mark_qa_embedding_failure(
                session_id, pending, e, phase="db_write"
            )
            should_ack = False
            return
        finally:
            if should_ack:
                try:
                    self._ack_qa_pending(session_id, pending)
                except Exception:
                    pass
                # also handle duplicate source_id conflict already
                pass
            # compression trigger only if not fenced and acked
            if should_ack and not self._is_core_fenced():
                try:
                    from .compression_trigger import maybe_compress
                    if getattr(self, "_pg_pool", None) is not None:
                        maybe_compress(self._config, pool=self._pg_pool)
                    else:
                        maybe_compress(self._config)
                except Exception as e:
                    logger.warning("maybe_compress 触发失败(非阻塞): %s", _safe_err(e))
            if new_insert_committed and a and not self._is_core_fenced():
                try:
                    self.wake_topic_v2_worker()
                except Exception:
                    pass

        # keep original duplicate handling outside PG block (already acked)

    def _flush_all_pending_qa(self, timeout: float | None = 0.5) -> None:
        """Flush every Context.pending_qa -- watchdog: durable spill + bounded drain (no sync _flush_pending_qa)."""
        # spill all pending_qa to durable first (including open q)
        try:
            self._spill_all_pending_qa_to_durable()
        except Exception:
            pass
        contexts = getattr(self, "_session_contexts", None)
        if isinstance(contexts, dict):
            with self._qa_lock:
                items = [
                    (sid, context, slot, pend)
                    for sid, context in list(contexts.items())
                    for slot, pend in self._iter_context_pendings(context)
                    if pend and pend.get("q") and pend.get("a")
                ]
        else:
            pending_dict = getattr(self, "_pending_qa", {})
            items = [(sid, None, "", pending) for sid, pending in list(pending_dict.items()) if pending and pending.get("q") and pending.get("a")]
        # async submit completed qa via durable outbox, not sync _flush_pending_qa — only clear on verifiable success
        for sid, context, slot, pending in items:
            success = False
            try:
                success = bool(self._submit_flush(sid, pending))
                if not success:
                    try:
                        fb = self._persist_qa_pending(sid, pending)
                        if fb is not None and Path(fb).exists():
                            success = True
                    except Exception:
                        success = False
            except Exception as e:
                logger.warning("_flush_all_pending_qa submit session=%s 失败: %s", sid, _safe_err(e))
                # attempt exact per-job durable before preserving
                try:
                    fb = self._persist_qa_pending(sid, pending)
                    if fb is not None and Path(fb).exists():
                        success = True
                except Exception:
                    success = False
            if success:
                if context is not None:
                    with self._qa_lock:
                        if self._get_context_pending(context, slot) is pending:
                            self._set_context_pending(context, slot, None)
                elif context is None:
                    # legacy: per-job delete, retain failures
                    try:
                        pm = getattr(self, "_pending_qa", None)
                        if isinstance(pm, dict):
                            pm.pop(sid, None)
                        elif pm is not None:
                            try:
                                del pm[sid]
                            except KeyError:
                                pass
                            except Exception:
                                pass
                    except Exception:
                        pass
            # else preserve: not verifiable, keep for next retry/shutdown spill
        self._drain_flush_queue(timeout=timeout)

    def _drain_flush_queue(self, timeout: float | None = 0.5) -> None:
        """bounded drain -- never unbounded q.join()"""
        try:
            q = getattr(self, "_flush_queue", None)
            if q is None:
                return
            # bounded wait for unfinished_tasks to drain
            if timeout is None:
                timeout = 0.5
            try:
                timeout = float(timeout)
            except Exception:
                timeout = 0.5
            deadline = time.monotonic() + max(0.0, timeout)
            while True:
                try:
                    # q.unfinished_tasks is protected by mutex but we can read via qsize check
                    if q.unfinished_tasks == 0:  # type: ignore
                        break
                except Exception:
                    # fallback: if we can't read, check empty
                    if q.empty():
                        break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.05)
        except Exception:
            pass

    def ingest_signals(self, signals) -> int:
        """Phase 3 入口 — 接收标准化 Signal 列表, 路由到对应处理路径.

        当前实现：仅记录日志 + 累加计数 (placeholder)。Phase 4 会把
        turn / session_end / feedback 信号真正接到现有 pipeline
        (live_buffer / j_writer / extract_from_session)。

        返回实际处理的 signal 数 (供调用方核对)。
        """
        from .signals import Signal
        if not signals:
            return 0
        n = 0
        for sig in signals:
            if not isinstance(sig, Signal):
                continue
            n += 1
            try:
                logger.debug(
                    "ingest_signal source=%s type=%s subject=%s",
                    sig.source, sig.type, sig.subject,
                )
            except Exception:
                pass
        return n

    # ── Port-friendly wrappers (Phase 4 — 六边形端口) ──
    # 这些方法不替换现有 sync_turn/on_session_end 等;
    # 只是给 HermesInputAdapter 一个稳定的入口, 让 plugin 改造时
    # 不必关心 core 内部细节.

    def ingest_turn(self, signal: Signal) -> None:
        """Port-friendly wrapper for sync_turn.

        Signal.payload 形状 (来源: hermes_turn_to_signal):
          {
            "role": "user" | "assistant",
            "content": str,
            "turn_id": int,
          }
        Signal.subject = session_id
        """
        from .signals import Signal
        if not isinstance(signal, Signal):
            return
        payload = signal.payload or {}
        role = str(payload.get("role", ""))
        content = str(payload.get("content", "") or "")
        session_id = str(signal.subject or "")
        if not session_id:
            return
        # 构造 messages 形状, 复用现有 sync_turn (写 live_buffer + j trace)
        messages = [{"id": payload.get("turn_id", 0), "role": role, "content": content}]
        try:
            self.sync_turn(session_id=session_id, messages=messages)
        except Exception as e:
            logger.warning("ingest_turn 失败: %s", _safe_err(e))

    def ingest_session_end(self, signal: Signal) -> None:
        """Port-friendly wrapper — session_end 信号.

        当前实现: 占位. session_end 真正的提炼逻辑在 plugin 的
        on_session_end 里 (extract_from_session); 未来可迁到这里.
        """
        try:
            logger.debug(
                "ingest_session_end subject=%s source=%s",
                signal.subject if signal else "", signal.source if signal else "",
            )
        except Exception:
            pass

    def ingest_session_start(self, signal: Signal) -> None:
        """Port-friendly wrapper — session_start 信号.

        当前实现: 占位. session_start 在 plugin 里通常调用
        switch_session; 未来可迁到这里.
        """
        try:
            logger.debug(
                "ingest_session_start subject=%s payload=%s",
                signal.subject if signal else "",
                (signal.payload or {}) if signal else {},
            )
        except Exception:
            pass

    def ingest_feedback(self, signal: Signal) -> None:
        """Port-friendly wrapper — feedback 信号.

        当前实现: 占位. 未来可在此处落一张 feedback 卡到碑库.
        """
        try:
            logger.debug(
                "ingest_feedback subject=%s payload_keys=%s",
                signal.subject if signal else "",
                list((signal.payload or {}).keys()) if signal else [],
            )
        except Exception:
            pass