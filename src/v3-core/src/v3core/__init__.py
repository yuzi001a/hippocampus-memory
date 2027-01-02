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
from ._core_cards import _CardStoreMixin
from ._core_checkpoints import _CheckpointsCrlMixin
from ._core_topic_worker import _TopicV2WorkerMixin
from ._core_qa_flush import _QaFlushMixin
from ._core_recall import _RecallAssemblyMixin
from ._core_sync_turn import _SyncTurnMixin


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


class V3Core(_CardStoreMixin, _CheckpointsCrlMixin, _TopicV2WorkerMixin, _QaFlushMixin, _RecallAssemblyMixin, _SyncTurnMixin):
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
