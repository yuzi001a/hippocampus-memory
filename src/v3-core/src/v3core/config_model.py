"""v3-core typed config model (P3).

Dataclass hierarchy with per-component None-able optionality. No external
dependency — stdlib ``dataclasses`` only.

Migration notes:
  - Old: ``cfg.get("storage", {}).get("embed", {}).get("endpoint")``
  - New: ``cfg.embed.endpoint if cfg.embed else ""``

``resolve_config()`` (in config.py) returns ``V3Config`` instances. Sub-dicts
(passed to ``embedding.py`` / ``rerank.py`` helpers) still expect dicts — use
``cfg.embed.to_legacy_dict()`` or ``cfg._embed_legacy()`` to bridge when
needed.

The ``half_life`` field controls the time-decay weighting in ``recall_pool``.
"""
from __future__ import annotations
from collections.abc import Mapping
import copy
import logging
from dataclasses import dataclass, field, fields, asdict
from typing import Any

from ._deadline import DEFAULT_WARMUP_BUDGET_SECONDS, INTERNAL_PREFETCH_BUDGET_SECONDS
from .memory_scope import normalize_rerank_scopes

logger = logging.getLogger(__name__)


# ── Component configs ────────────────────────────────────────────────


@dataclass
class PGConfig:
    """Postgres + pgvector storage backend. None = 文件模式."""
    host: str = "localhost"
    port: int = 5433
    database: str = "v3embeddings"
    user: str = "v3user"
    password: str = ""
    # Pool limits are part of the effective PG runtime configuration.  Keep
    # them in the profile so the RuntimeRegistry fingerprint covers them and
    # the provider never has to invent connection limits at runtime.
    pool_max_connections: int = 4
    pool_min_connections: int = 0

    def to_legacy_dict(self) -> dict:
        d = asdict(self)
        return d

    def __repr__(self):
        return f"PGConfig(host={self.host!r}, port={self.port}, database={self.database!r}, user={self.user!r}, password='***')"


@dataclass
class EmbedConfig:
    """Embedding API 客户端配置. ``endpoint == ''`` 表示未配置向量召回."""
    endpoint: str = ""
    dim: int = 1024
    max_input_tokens: int = 8192
    chunk_safety_margin: int = 512
    tokenizer: str = ""
    api_key: str = ""  # canonical; YAML 既支持 api_key 也支持 apiKey
    proxy: str = ""  # 例如 http://127.0.0.1:10808
    model: str = ""  # 默认空: 必须显式配置, 禁止隐式 fallback 模型

    @property
    def configured(self) -> bool:
        return bool(self.endpoint)

    def to_legacy_dict(self) -> dict:
        """输出历史上 ``storage.embed`` 字典的形状, 包含 apiKey 驼峰别名,
        让 embedding.py / pg_store.py 这些沿用 dict 形态的下游无需修改.
        返回的是新 dict, 不修改原 dataclass 状态."""
        d = asdict(self)
        api_key = d.pop("api_key", "")
        d["apiKey"] = api_key
        d["api_key"] = api_key  # 双保留 — 历史代码两种拼写都用
        return d

    def __repr__(self):
        return f"EmbedConfig(endpoint={self.endpoint!r}, dim={self.dim}, api_key='***')"


@dataclass
class RerankConfig:
    """Rerank API 配置. ``endpoint == ''`` 表示不启用 rerank."""
    endpoint: str = ""
    proxy: str = ""
    timeout: int = 30
    api_key: str = ""
    model: str = ""
    # 2026-09-02 P1.3.1 resilience: 当 prefetch deadline 剩余预算 < 该值时,
    # ``recall_pool._rerank`` 走受控的 RRF 回退 (skip + log), 不发起 remote HTTP.
    # 缺省 1.5s — 与 P1.2-A1 internal 6.5s budget 与外部 8.0s join timeout 的
    # 间隙一致; 不存在 / 非正数 / 类型异常均回落 1.5.
    min_remaining_s: float = 1.5
    top_n: int = 30
    allowed_scopes: tuple[str, ...] | None = None

    @property
    def configured(self) -> bool:
        return bool(self.endpoint)

    def to_legacy_dict(self) -> dict:
        d = asdict(self)
        api_key = d.pop("api_key", "")
        d["apiKey"] = api_key
        d["api_key"] = api_key
        if self.allowed_scopes is None:
            d.pop("allowed_scopes")
        else:
            d["allowed_scopes"] = list(self.allowed_scopes)
        return d

    def __repr__(self):
        return f"RerankConfig(endpoint={self.endpoint!r}, api_key='***')"


@dataclass
class LLMConfig:
    """LLM provider config — 空默认，支持任意 OpenAI 兼容端点."""
    provider: str = ""  # 空 = 不显式配置就不发数据（运行时由 config.yaml 覆盖）
    model: str = ""  # 空 = 不显式配置就不发数据（运行时由 config.yaml 覆盖）
    api_key: str = ""
    base_url: str = ""  # 自定义端点；空 = 按 provider 用官方默认
    # Optional, provider-shaped knobs. None = use the client's default, so an
    # existing profile behaves exactly as before. Without these fields a profile
    # could state `thinking: false` / `max_tokens: 8192` and the parser would
    # drop them silently, sending another vendor's defaults (131072 max_tokens
    # got rejected by SiliconFlow with "exceeded max_seq_len").
    thinking: bool | None = None
    max_tokens: int | None = None
    thinking_mode: str = "auto"
    timeout: int = 600
    # adaptive-thinking 族 (M3.1) 的思考档位。None = 不显式下发 (llm.py 只认显式配置)。
    # 没有字段时 `llm.reasoning_effort: high` 会被解析层静默丢掉, 表现为"写了没用"。
    reasoning_effort: str | None = None

    def __repr__(self):
        return f"LLMConfig(provider={self.provider!r}, model={self.model!r}, api_key='***')"


@dataclass
class E1Config:
    """E1 每日印合成 (印 = yin, identity-layer synthesis)."""
    enabled: bool = True
    # Phase 2 confidence gating: cards with confidence < this threshold are
    # filtered out of yin synthesis. Default 0.3 — single-extraction cards
    # land here and need dreamer verification to be promoted.
    confidence_threshold: float = 0.3


@dataclass
class TKGConfig:
    """TKG 时序知识图谱配置."""
    enabled: bool = False
    conflict_threshold: float = 0.85


@dataclass
class PrefetchConfig:
    """prefetch 召回策略配置."""
    enabled: bool = True
    default_limit: int = 5
    dual_path: bool = True
    rrf_k: int = 60
    include_message_vector: bool = True
    # 2026-09-03 P1.3.1: 长 term 时启用 QA snapshot (in-Python 子串匹配) 的阈值.
    # 5-term boundary / term_frequency tail: 默认 5 — 实证默认从 7 下调到 5, 以更早
    # 触发 snapshot 路径 (相同 5435 snapshot 上 integrated 200 eval 唯一 5-term 冷跑
    # 仍有 ~6502ms 拖尾; 进程内 threshold=5 前 12 eval=24 calls、max 4072ms、0 deadline,
    # counts unchanged, 见设计文档 2026-09-03 迭代证据段). 中/短 term 仍走
    # combined/parallel PG ILIKE 路径, 行为不变; 设 0 / 负值 = 禁用 snapshot (回落到
    # combined/parallel + A2 worker path, 不静默改 rerank/topic/A2 行为); 显式 1–4
    # 仍走 snapshot 但等于「低于默认」, 显式 32 仅作对照.
    qa_snapshot_min_terms: int = 5
    # 2026-10-08 P0-B3: 附加 QA 关键词候选尾部配额 T. 既有每词 head cap C 不变,
    # T 追加紧邻 head 之后的最多 T 条 eligible 行 (仍 id ASC) — head+tail 是旧结果的
    # 严格超集, 不淘汰/重排任何 head 行, T=0 与旧输出逐字节一致. 默认 3 仅来自确定性
    # 合成 B3 sweep, 生产全库 frequency/rank 分布未标定 → 可配置/临时值. 显式 0 关闭;
    # 负数原样保留并触发校验告警, 由 recall_pool._resolve_qa_tail_quota 回落默认 3.
    qa_tail_quota: int = 3
    # Codex-style structured topic consolidation + freshness guard (default on).
    topic_v2_mode: bool = True
    # Opt-in full-history QA backfill on first Topic V2 boot (default False: start from MAX completed QA ID).
    topic_v2_backfill_history: bool = False
    # Opt-in automatic effective_at extraction during Topic V2 consolidation (default False: manual only).
    topic_v2_auto_effective_at: bool = False
    # Phase 3B: Session Checkpoint continuity injection + Cognitive Recall Loop (CRL).
    include_session_checkpoint: bool = True
    crl_enabled: bool = True
    crl_max_auto_recalls_per_turn: int = 2
    crl_cooldown_seconds: float = 30.0
    crl_budget_seconds: float = 8.0
    crl_fast_lane: bool = True
    crl_mode: str = "event_driven"
    crl_shadow_only: bool = False
    internal_budget_seconds: float = INTERNAL_PREFETCH_BUDGET_SECONDS
    warmup_on_init: bool = True
    warmup_budget_seconds: float = DEFAULT_WARMUP_BUDGET_SECONDS
    claim_aware_topic_recall: bool = True
    scoped_qa_recall: bool = False
    # M2 effective evidence selection (opt-in behavior flags + ablation toggles).
    m2_shadow_mode: bool = False
    m2_rerank_window: bool = False
    m2_source_dedupe: bool = False
    m2_bounded_complement: bool = False
    m2_last_slot_rerank: bool = True
    m2_extra_injection_passage: bool = True
    m2_qa_tail_reclaim: bool = True
    # Unified confidence-gated abstention thresholds across recall, selection, and claims.
    abstention_enabled: bool = True
    min_rerank_score: float = 0.15
    min_rrf_score: float = 0.005
    min_vector_cosine: float = 0.30
    min_keyword_score: float = 0.60
    min_claim_lex_score: float = 0.05
    rerank_single_candidate: bool = False


@dataclass
class IngestConfig:
    """ingest 引擎配置 — LiveBuffer + cron."""
    cron: str = "0 2 * * *"
    live_buffer_batch: int = 8
    live_buffer_flush_sec: float = 30.0
    live_buffer_redrive_base_backoff_sec: float = 1.0
    live_buffer_redrive_max_backoff_sec: float = 60.0
    live_buffer_redrive_reconcile_sec: float = 5.0
    live_buffer_redrive_jitter_ratio: float = 0.2


@dataclass
class BodyIdentityConfig:
    """Phase 4 Local Body identity & default scope for Shared Brain."""
    agent_id: str = ""
    project_id: str = ""
    host: str = ""
    default_scope: str = "global"


# ── 兼容性映射 ──
_LEGACY_KEY_MAP = {
    "basePath": "base_path",
    "base_path": "base_path",
}


def _key_to_attr(key: str) -> str:
    return _LEGACY_KEY_MAP.get(key, key)


# ── Top-level V3Config ────────────────────────────────────────────────


@dataclass
class V3Config:
    """v3-core 顶层配置 (Typed).

    每个 sub-component 都可以为 None (用户禁用 / 未配置), 也有自己的状态报告
    (``format_status``).

    新增: ``half_life`` 字段控制 RRF 时间衰减半衰期 (P3).
    """
    def get(self, key: str, default=None):
        """向后兼容: 旧脚本用 cfg.get('key') 调 V3Config"""
        if key == "basePath":
            return self.base_path or default
        if key == "storage":
            return self._legacy_storage()
        if key == "llm":
            if self.llm:
                return {"api_key": self.llm.api_key}
            return {}
        if key == "tkg":
            if self.tkg:
                return {"conflict_threshold": self.tkg.conflict_threshold}
            return {}
        # 普通属性
        attr = _key_to_attr(key)
        return getattr(self, attr, default) if hasattr(self, attr) else default

    def __repr__(self):
        return (f"V3Config(mode={self.mode!r}, "
                f"llm={repr(self.llm) if self.llm else None}, "
                f"embed={repr(self.embed) if self.embed else None}, "
                f"rerank={repr(self.rerank) if self.rerank else None})")

    def _legacy_storage(self) -> dict:
        """返回旧格式的 storage dict — 给旧 cron 脚本用"""
        d: dict = {}
        if self.pg:
            d["pg"] = {
                "host": self.pg.host,
                "port": self.pg.port,
                "database": self.pg.database,
                "user": self.pg.user,
                "password": self.pg.password,
            }
        if self.embed and self.embed.endpoint:
            d["embed"] = {
                "endpoint": self.embed.endpoint,
                "dim": self.embed.dim,
                "proxy": self.embed.proxy or "",
            }
        return d

    mode: str = "cloud"  # "cloud" | "local"
    base_path: str = ""
    llm: LLMConfig = field(default_factory=LLMConfig)
    pg: PGConfig | None = field(default_factory=PGConfig)  # None = 文件模式
    embed: EmbedConfig | None = None  # None = 不使用向量
    rerank: RerankConfig | None = None  # None = 不 rerank
    e1: E1Config = field(default_factory=E1Config)
    tkg: TKGConfig = field(default_factory=TKGConfig)
    prefetch: PrefetchConfig = field(default_factory=PrefetchConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    body: BodyIdentityConfig = field(default_factory=BodyIdentityConfig)
    prompts: dict[str, str] = field(default_factory=dict)
    # 模型参数形状表 (config.yaml 的 models: 段) — 见 v3core.model_params
    models: dict[str, dict] = field(default_factory=dict)
    # 通道画像 (config.yaml 的 providers: 段) — 见 v3core.providers
    #
    # 这个字段曾经缺位: V3Config 只解析 llm/embed/pg/models, providers: 整段被丢掉,
    # 于是 providers.*.api_mode / base_url / supports 改了也不生效 (用户以为改配置能换
    # 通道形状, 实际一直走内置默认)。profiles 又只能通过 _cfg_section(getattr) 读,
    # 所以缺字段 = 静默回落到内置画像。
    providers: dict[str, dict] = field(default_factory=dict)
    # Topic V2 整合参数 (config.yaml 的 topic_v2: 段) — 见 v3core.topic_v2
    topic_v2: dict[str, Any] = field(default_factory=dict)
    # 兼容老字段 cfg.get("prompts", {}).get("extract") — 仍可单值配置到 prompts_extract
    prompts_extract: str = ""
    half_life: int = 30  # P3 — 时间衰减半衰期 (recall_pool)
    observer_state_path: str = ""
    inject: dict[str, Any] = field(default_factory=dict)

    # -- Backward-compat: legacy dict access -------------------------------
    def to_legacy_dict(self) -> dict:
        """给仍然期望 raw dict 的下游一个 escape hatch. 不推荐新代码使用."""
        out: dict[str, Any] = {
            "mode": self.mode,
            "basePath": self.base_path,
            "llm": asdict(self.llm),
            "e1": asdict(self.e1),
            "tkg": asdict(self.tkg),
            "prefetch": asdict(self.prefetch),
            "ingest": {
                "cron": self.ingest.cron,
                "live_buffer": {
                    "batch": self.ingest.live_buffer_batch,
                    "flush_sec": self.ingest.live_buffer_flush_sec,
                    "redrive_base_backoff_sec": self.ingest.live_buffer_redrive_base_backoff_sec,
                    "redrive_max_backoff_sec": self.ingest.live_buffer_redrive_max_backoff_sec,
                    "redrive_reconcile_sec": self.ingest.live_buffer_redrive_reconcile_sec,
                    "redrive_jitter_ratio": self.ingest.live_buffer_redrive_jitter_ratio,
                },
            },
            # 优先 dumps 整个 prompts dict; 若为空但有 legacy 字段, 透传
            "prompts": {**(self.prompts or {}), **(
                {"extract": self.prompts_extract} if self.prompts_extract and "extract" not in (self.prompts or {})
                else {}
            )},
            "half_life": self.half_life,
            # models: 是用户可见的配置面; escape hatch 丢了它, 任何走 to_legacy_dict
            # 的下游 (迁移脚本 / LLMClient / init 重写 config.yaml) 都会退回内置表。
            "models": {k: copy.deepcopy(v) for k, v in (self.models or {}).items()},
            # providers: 同理 —— 丢了它, 走 legacy dict 的下游会把用户配置的通道形状
            # (api_mode / base_url / supports) 当成没配过, 静默回到内置画像。
            "providers": {k: copy.deepcopy(v) for k, v in (self.providers or {}).items()},
            # topic_v2: 同理 —— 丢了它, llm_max_tokens 等字段会在 typed 配置路径被静默吞掉。
            "topic_v2": copy.deepcopy(self.topic_v2 or {}),
            "storage": {
                "pg": self.pg.to_legacy_dict() if self.pg else {},
                "embed": self.embed.to_legacy_dict() if self.embed else {},
                "rerank": self.rerank.to_legacy_dict() if self.rerank else {},
            },
        }
        if self.body and (self.body.agent_id or self.body.project_id):
            out["body"] = asdict(self.body)
        if self.inject:
            out["inject"] = copy.deepcopy(self.inject)
        return out

    def _embed_legacy(self) -> dict:
        return self.embed.to_legacy_dict() if self.embed else {}

    def _rerank_legacy(self) -> dict:
        return self.rerank.to_legacy_dict() if self.rerank else {}

    def _ingest_legacy(self) -> dict:
        return {
            "cron": self.ingest.cron,
            "live_buffer": {
                "batch": self.ingest.live_buffer_batch,
                "flush_sec": self.ingest.live_buffer_flush_sec,
                "redrive_base_backoff_sec": self.ingest.live_buffer_redrive_base_backoff_sec,
                "redrive_max_backoff_sec": self.ingest.live_buffer_redrive_max_backoff_sec,
                "redrive_reconcile_sec": self.ingest.live_buffer_redrive_reconcile_sec,
                "redrive_jitter_ratio": self.ingest.live_buffer_redrive_jitter_ratio,
            },
        }


# ── Migration: legacy dict -> V3Config ───────────────────────────────


def _coerce_int(v: Any, default: int) -> int:
    """yaml 加载到的可能是字符串, 转 int 时保护."""
    if v is None or v == "":
        return default
    try:
        return int(v)
    except (ValueError, TypeError, OverflowError):
        return default


def _coerce_float(v: Any, default: float) -> float:
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


def _coerce_nonneg_float(v: Any, default: float) -> float:
    if v is None or v == "" or isinstance(v, bool):
        return default
    try:
        num = float(v)
    except (ValueError, TypeError):
        return default
    if num < 0.0 or num == float("inf") or num != num:
        return default
    return num


def _coerce_bool(v: Any, default: bool) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return default
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "1", "on"):
            return True
        if s in ("false", "no", "0", "off"):
            return False
    return default


def resolve_topic_v2_auto_effective_at(cfg: Any = None) -> bool:
    """Resolve boolean ``topic_v2.auto_effective_at`` flag (default ``False``).

    Unrecognized non-boolean strings or missing values fail closed to ``False``
    so consolidation never heuristically stamps ``effective_at`` unless enabled.
    """
    if cfg is None:
        return False
    tv2 = cfg.get("topic_v2") if isinstance(cfg, Mapping) else getattr(cfg, "topic_v2", None)
    if isinstance(tv2, Mapping) and "auto_effective_at" in tv2 and tv2.get("auto_effective_at") is not None:
        return _coerce_bool(tv2.get("auto_effective_at"), False)
    if tv2 is not None and not isinstance(tv2, Mapping) and hasattr(tv2, "auto_effective_at"):
        raw = getattr(tv2, "auto_effective_at", None)
        if raw is not None:
            return _coerce_bool(raw, False)
    pf = cfg.get("prefetch") if isinstance(cfg, Mapping) else getattr(cfg, "prefetch", None)
    if isinstance(pf, Mapping) and "topic_v2_auto_effective_at" in pf and pf.get("topic_v2_auto_effective_at") is not None:
        return _coerce_bool(pf.get("topic_v2_auto_effective_at"), False)
    if pf is not None and not isinstance(pf, Mapping) and hasattr(pf, "topic_v2_auto_effective_at"):
        raw = getattr(pf, "topic_v2_auto_effective_at", None)
        if raw is not None:
            return _coerce_bool(raw, False)
    return False


def resolve_scoped_qa_recall(cfg: Any = None) -> bool:
    """Resolve boolean ``prefetch.scoped_qa_recall`` opt-in flag (default ``False``)."""
    return resolve_m2_option(cfg, "scoped_qa_recall", False)


def resolve_m2_option(cfg: Any = None, name: str = "", default: bool = False) -> bool:
    """Resolve a boolean ``prefetch.<name>`` option across dict or dataclass configs."""
    if cfg is None or not name:
        return bool(default)
    pf = cfg.get("prefetch") if isinstance(cfg, Mapping) else getattr(cfg, "prefetch", None)
    if isinstance(pf, Mapping) and name in pf and pf.get(name) is not None:
        return _coerce_bool(pf.get(name), default)
    if pf is not None and not isinstance(pf, Mapping) and hasattr(pf, name):
        raw = getattr(pf, name, None)
        if raw is not None:
            return _coerce_bool(raw, default)
    return bool(default)


def _resolve_prefetch_float(cfg: Any, name: str, default: float) -> float:
    """Resolve a non-negative float ``prefetch.<name>`` option across dict or dataclass configs."""
    if cfg is None or not name:
        return float(default)
    pf = cfg.get("prefetch") if isinstance(cfg, Mapping) else getattr(cfg, "prefetch", None)
    raw = None
    if isinstance(pf, Mapping) and name in pf:
        raw = pf.get(name)
    elif pf is not None and not isinstance(pf, Mapping) and hasattr(pf, name):
        raw = getattr(pf, name, None)
    if raw is None or isinstance(raw, bool):
        return float(default)
    val = _coerce_float(raw, default)
    return float(val) if val >= 0.0 else float(default)


def resolve_abstention_config(cfg: Any = None) -> dict[str, Any]:
    """Resolve confidence-gated abstention settings from dict or dataclass configs."""
    return {
        "abstention_enabled": resolve_m2_option(cfg, "abstention_enabled", True),
        "min_rerank_score": _resolve_prefetch_float(cfg, "min_rerank_score", 0.15),
        "min_rrf_score": _resolve_prefetch_float(cfg, "min_rrf_score", 0.005),
        "min_vector_cosine": _resolve_prefetch_float(cfg, "min_vector_cosine", 0.30),
        "min_keyword_score": _resolve_prefetch_float(cfg, "min_keyword_score", 0.60),
        "min_claim_lex_score": _resolve_prefetch_float(cfg, "min_claim_lex_score", 0.05),
        "rerank_single_candidate": resolve_m2_option(cfg, "rerank_single_candidate", False),
    }


def from_legacy_dict(src: dict | None) -> V3Config:
    """从历史 raw dict (config.yaml + defaults merged) 构造 V3Config.

    容错设计: dict 缺字段 / 类型异常都走默认值, 不抛错. 已知 bug 模式下
    ``validate_config()`` 会给出警告.
    """
    src = src or {}

    storage = src.get("storage") or {}
    pg_raw = storage.get("pg") or {}
    embed_raw = storage.get("embed") or {}
    rerank_raw = storage.get("rerank") or {}

    llm_raw = src.get("llm") or {}
    e1_raw = src.get("e1") or {}
    tkg_raw = src.get("tkg") or {}
    prefetch_raw = src.get("prefetch") or {}
    ingest_raw = src.get("ingest") or {}
    observer_raw = src.get("observer")
    prompts = src.get("prompts") or {}
    models_raw = src.get("models") or {}
    if not isinstance(models_raw, dict):
        logger.warning(
            "config: models: 段应该是 mapping (模型名 → {thinking, reasoning_effort}), "
            "收到 %s — 已忽略, 全部按内置表解析", type(models_raw).__name__,
        )
        models_raw = {}
    providers_raw = src.get("providers") or {}
    if not isinstance(providers_raw, dict):
        logger.warning(
            "config: providers: 段应该是 mapping (通道名 → {api_mode, base_url, supports...}), "
            "收到 %s — 已忽略, 全部按内置画像解析", type(providers_raw).__name__,
        )
        providers_raw = {}
    topic_v2_raw = src.get("topic_v2") or {}
    if not isinstance(topic_v2_raw, dict):
        logger.warning(
            "config: topic_v2: 段应该是 mapping (如 {llm_max_tokens, backfill_history...}), "
            "收到 %s — 已忽略, 全部按默认值解析", type(topic_v2_raw).__name__,
        )
        topic_v2_raw = {}

    # -- LLM --
    _llm_max_tokens = llm_raw.get("max_tokens")
    try:
        _llm_max_tokens = int(_llm_max_tokens) if _llm_max_tokens is not None else None
    except (TypeError, ValueError):
        _llm_max_tokens = None
    llm = LLMConfig(
        provider=str(llm_raw.get("provider", "")),
        model=str(llm_raw.get("model", "")),
        api_key=str(llm_raw.get("api_key", "") or llm_raw.get("apiKey", "")),
        base_url=str(llm_raw.get("base_url", "") or llm_raw.get("baseUrl", "") or ""),
        thinking=(bool(llm_raw["thinking"]) if "thinking" in llm_raw else None),
        thinking_mode=str(llm_raw.get("thinking_mode", "auto") or "auto").strip().lower(),
        max_tokens=_llm_max_tokens,
        timeout=_coerce_int(llm_raw.get("timeout"), 600),
        reasoning_effort=(
            str(llm_raw.get("reasoning_effort")).strip().lower()
            if llm_raw.get("reasoning_effort") not in (None, "") else None
        ),
    )

    # -- PG --
    if pg_raw:
        pool_raw = pg_raw.get("pool") or {}
        pool_max = pg_raw.get(
            "pool_max_connections",
            pg_raw.get("max_connections", pool_raw.get("max_connections")),
        )
        pool_min = pg_raw.get(
            "pool_min_connections",
            pg_raw.get("min_connections", pool_raw.get("min_connections")),
        )
        pg = PGConfig(
            host=str(pg_raw.get("host", "localhost")),
            port=_coerce_int(pg_raw.get("port"), 5433),
            database=str(pg_raw.get("database", "v3core")),
            user=str(pg_raw.get("user", "v3user")),
            password=str(pg_raw.get("password", "")),
            pool_max_connections=_coerce_int(pool_max, 4),
            pool_min_connections=_coerce_int(pool_min, 0),
        )
    else:
        pg = None

    # -- Embed --
    if embed_raw:
        embed = EmbedConfig(
            endpoint=str(embed_raw.get("endpoint", "") or ""),
            dim=_coerce_int(embed_raw.get("dim"), 1024),
            api_key=str(embed_raw.get("api_key", "") or embed_raw.get("apiKey", "")),
            proxy=str(embed_raw.get("proxy", "") or ""),
            model=str(embed_raw.get("model", "") or ""),
        )
    else:
        embed = None

    # -- Rerank --
    if rerank_raw:
        rerank = RerankConfig(
            endpoint=str(rerank_raw.get("endpoint", "") or ""),
            proxy=str(rerank_raw.get("proxy", "") or ""),
            timeout=_coerce_int(rerank_raw.get("timeout"), 30),
            api_key=str(rerank_raw.get("api_key", "") or rerank_raw.get("apiKey", "")),
            model=str(rerank_raw.get("model", "") or ""),
            # 2026-09-02 P1.3.1: 缺默 1.5; 字段缺失 / 非正数 / 类型异常回落 1.5.
            min_remaining_s=_coerce_float(rerank_raw.get("min_remaining_s"), 1.5),
            top_n=_coerce_int(rerank_raw.get("top_n"), 30),
            allowed_scopes=(
                normalize_rerank_scopes(rerank_raw["allowed_scopes"])
                if "allowed_scopes" in rerank_raw else None
            ),
        )
    else:
        rerank = None
    # -- Component bool/int flags --
    e1 = E1Config(
        enabled=_coerce_bool(e1_raw.get("enabled"), True),
        confidence_threshold=_coerce_float(e1_raw.get("confidence_threshold"), 0.3),
    )
    tkg = TKGConfig(
        enabled=_coerce_bool(tkg_raw.get("enabled"), False),
        conflict_threshold=_coerce_float(tkg_raw.get("conflict_threshold"), 0.85),
    )
    prefetch = PrefetchConfig(
        enabled=_coerce_bool(prefetch_raw.get("enabled"), True),
        default_limit=_coerce_int(prefetch_raw.get("default_limit"), 5),
        dual_path=_coerce_bool(prefetch_raw.get("dual_path"), True),
        rrf_k=_coerce_int(prefetch_raw.get("rrf_k"), 60),
        include_message_vector=_coerce_bool(prefetch_raw.get("include_message_vector"), True),
        # 2026-09-03 P1.3.1: 字段缺失 / 类型异常回落 5 (term_frequency tail; 5-term boundary).
        qa_snapshot_min_terms=_coerce_int(prefetch_raw.get("qa_snapshot_min_terms"), 5),
        # 2026-10-08 P0-B3: 附加 QA 候选尾部配额 T — 显式 0 保留; 负数按既有
        # qa_snapshot_min_terms 契约原样保留 (校验告警), 由 recall_pool 的
        # _resolve_qa_tail_quota 回落到默认 3.
        # bool 是 int 的子类；YAML true/false 必须回落默认，而不能变成 1/0.
        qa_tail_quota=(
            3
            if isinstance(prefetch_raw.get("qa_tail_quota"), bool)
            else _coerce_int(prefetch_raw.get("qa_tail_quota"), 3)
        ),
        topic_v2_mode=_coerce_bool(prefetch_raw.get("topic_v2_mode"), True),
        topic_v2_backfill_history=_coerce_bool(
            prefetch_raw.get("topic_v2_backfill_history")
            if "topic_v2_backfill_history" in prefetch_raw
            else topic_v2_raw.get("backfill_history"),
            False,
        ),
        topic_v2_auto_effective_at=_coerce_bool(
            topic_v2_raw.get("auto_effective_at")
            if "auto_effective_at" in topic_v2_raw
            else prefetch_raw.get("topic_v2_auto_effective_at"),
            False,
        ),
        include_session_checkpoint=_coerce_bool(prefetch_raw.get("include_session_checkpoint"), True),
        crl_enabled=_coerce_bool(prefetch_raw.get("crl_enabled"), True),
        crl_max_auto_recalls_per_turn=_coerce_int(prefetch_raw.get("crl_max_auto_recalls_per_turn"), 2),
        crl_cooldown_seconds=float(
            prefetch_raw.get("crl_cooldown_seconds", 30.0)
            if prefetch_raw.get("crl_cooldown_seconds") is not None
            else 30.0
        ),
        crl_budget_seconds=(
            8.0
            if isinstance(prefetch_raw.get("crl_budget_seconds"), bool)
            else _coerce_float(prefetch_raw.get("crl_budget_seconds"), 8.0)
        ),
        crl_fast_lane=_coerce_bool(prefetch_raw.get("crl_fast_lane"), True),
        crl_mode=(
            prefetch_raw.get("crl_mode").strip().lower()
            if isinstance(prefetch_raw.get("crl_mode"), str) and prefetch_raw.get("crl_mode").strip()
            else "event_driven"
        ),
        crl_shadow_only=_coerce_bool(prefetch_raw.get("crl_shadow_only"), False),
        internal_budget_seconds=(
            INTERNAL_PREFETCH_BUDGET_SECONDS
            if isinstance(prefetch_raw.get("internal_budget_seconds"), bool)
            else _coerce_float(
                prefetch_raw.get("internal_budget_seconds"),
                INTERNAL_PREFETCH_BUDGET_SECONDS,
            )
        ),
        warmup_on_init=_coerce_bool(prefetch_raw.get("warmup_on_init"), True),
        warmup_budget_seconds=(
            DEFAULT_WARMUP_BUDGET_SECONDS
            if isinstance(prefetch_raw.get("warmup_budget_seconds"), bool)
            else _coerce_float(
                prefetch_raw.get("warmup_budget_seconds"),
                DEFAULT_WARMUP_BUDGET_SECONDS,
            )
        ),
        scoped_qa_recall=_coerce_bool(prefetch_raw.get("scoped_qa_recall"), False),
        claim_aware_topic_recall=_coerce_bool(prefetch_raw.get("claim_aware_topic_recall"), True),
        m2_shadow_mode=_coerce_bool(prefetch_raw.get("m2_shadow_mode"), False),
        m2_rerank_window=_coerce_bool(prefetch_raw.get("m2_rerank_window"), False),
        m2_source_dedupe=_coerce_bool(prefetch_raw.get("m2_source_dedupe"), False),
        m2_bounded_complement=_coerce_bool(prefetch_raw.get("m2_bounded_complement"), False),
        m2_last_slot_rerank=_coerce_bool(prefetch_raw.get("m2_last_slot_rerank"), True),
        m2_extra_injection_passage=_coerce_bool(prefetch_raw.get("m2_extra_injection_passage"), True),
        m2_qa_tail_reclaim=_coerce_bool(prefetch_raw.get("m2_qa_tail_reclaim"), True),
        abstention_enabled=_coerce_bool(prefetch_raw.get("abstention_enabled"), True),
        min_rerank_score=(
            0.15
            if isinstance(prefetch_raw.get("min_rerank_score"), bool)
            else _coerce_float(prefetch_raw.get("min_rerank_score"), 0.15)
        ),
        min_rrf_score=(
            0.005
            if isinstance(prefetch_raw.get("min_rrf_score"), bool)
            else _coerce_float(prefetch_raw.get("min_rrf_score"), 0.005)
        ),
        min_vector_cosine=(
            0.30
            if isinstance(prefetch_raw.get("min_vector_cosine"), bool)
            else _coerce_float(prefetch_raw.get("min_vector_cosine"), 0.30)
        ),
        min_keyword_score=(
            0.60
            if isinstance(prefetch_raw.get("min_keyword_score"), bool)
            else _coerce_float(prefetch_raw.get("min_keyword_score"), 0.60)
        ),
        min_claim_lex_score=(
            0.05
            if isinstance(prefetch_raw.get("min_claim_lex_score"), bool)
            else _coerce_float(prefetch_raw.get("min_claim_lex_score"), 0.05)
        ),
        rerank_single_candidate=_coerce_bool(
            prefetch_raw.get("rerank_single_candidate"), False
        ),
    )

    # -- Ingest --
    live_buf = ingest_raw.get("live_buffer") or {}
    _redrive_base = _coerce_nonneg_float(live_buf.get("redrive_base_backoff_sec"), 1.0)
    _redrive_max = max(
        _redrive_base,
        _coerce_nonneg_float(live_buf.get("redrive_max_backoff_sec"), 60.0),
    )
    _redrive_reconcile = max(
        0.05,
        _coerce_nonneg_float(live_buf.get("redrive_reconcile_sec"), 5.0),
    )
    _redrive_jitter = min(
        0.5,
        _coerce_nonneg_float(live_buf.get("redrive_jitter_ratio"), 0.2),
    )
    ingest = IngestConfig(
        cron=str(ingest_raw.get("cron", "0 2 * * *") or "0 2 * * *"),
        live_buffer_batch=_coerce_int(live_buf.get("batch"), 8),
        live_buffer_flush_sec=_coerce_float(live_buf.get("flush_sec"), 30.0),
        live_buffer_redrive_base_backoff_sec=_redrive_base,
        live_buffer_redrive_max_backoff_sec=_redrive_max,
        live_buffer_redrive_reconcile_sec=_redrive_reconcile,
        live_buffer_redrive_jitter_ratio=_redrive_jitter,
    )

    # -- Half life (P3) --
    # 既支持 cfg.get("half_life") 也支持 cfg.get("decay", {}).get("half_life_days")
    half_life = _coerce_int(src.get("half_life"), 30)
    decay_block = src.get("decay") or {}
    if half_life == 30 and decay_block:
        # 如果显式给了 decay 块, 用它
        half_life = _coerce_int(decay_block.get("half_life_days"), half_life)

    body_raw = src.get("body") or src.get("identity") or {}
    body_cfg = BodyIdentityConfig(
        agent_id=str(body_raw.get("agent_id") or "").strip(),
        project_id=str(body_raw.get("project_id") or "").strip(),
        host=str(body_raw.get("host") or "").strip(),
        default_scope=str(body_raw.get("default_scope") or "global").strip() or "global",
    )

    return V3Config(
        mode=str(src.get("mode", "cloud") or "cloud"),
        base_path=str(src.get("basePath", "") or src.get("base_path", "") or ""),
        llm=llm,
        pg=pg,
        embed=embed,
        rerank=rerank,
        e1=e1,
        tkg=tkg,
        prefetch=prefetch,
        ingest=ingest,
        body=body_cfg,
        inject=copy.deepcopy(src["inject"]) if isinstance(src.get("inject"), dict) else {},
        # 整个 prompts dict 入新版字段
        prompts={k: str(v) for k, v in prompts.items() if isinstance(k, str) and v is not None}
                if isinstance(prompts, dict) else {},
        # 兼容老字段: extract 单值同时保留在 prompts_extract
        prompts_extract=str(prompts.get("extract", "") or ""),
        half_life=half_life if half_life > 0 else 30,
        models={str(k): copy.deepcopy(v) for k, v in models_raw.items() if isinstance(v, dict)},
        providers={
            str(k): copy.deepcopy(v) for k, v in providers_raw.items() if isinstance(v, dict)
        },
        topic_v2={
            str(k): (
                _coerce_bool(v, False)
                if str(k) == "auto_effective_at"
                else copy.deepcopy(v)
            )
            for k, v in topic_v2_raw.items()
        },
        observer_state_path=(
            str(observer_raw.get("state_path") or "") if isinstance(observer_raw, dict) else ""
        ),
    )


# ── Validation & status reporting ─────────────────────────────────────


def validate_config(cfg: V3Config) -> list[str]:
    """对 V3Config 做组件级校验, 返回人类可读的 warnings (不抛异常).

    这些警告适合注入到 status prompt, 让运维一眼看到系统缺口.
    """
    warnings: list[str] = []

    if cfg.llm.thinking_mode not in ("auto", "enabled", "disabled"):
        warnings.append("llm.thinking_mode 应为 auto/enabled/disabled")

    # 2026-11-19: 模型参数形状 (thinking / reasoning_effort) 由 models: 表声明。
    # 表里没有的模型会走保守默认, 在配置校验阶段就说清楚, 不要等运行期才发现。
    from . import model_params as _model_params
    warnings.extend(_model_params.warnings_for(cfg, getattr(cfg.llm, "model", "") or ""))

    if cfg.mode not in ("cloud", "local"):
        warnings.append(f"未知 mode '{cfg.mode}'，默认 cloud")

    if cfg.pg and not cfg.pg.password:
        warnings.append("PG 密码为空，生产环境建议配置")

    if cfg.embed and cfg.embed.endpoint:
        if cfg.embed.proxy:
            warnings.append(f"Embed 走代理 {cfg.embed.proxy}")
        if not cfg.embed.api_key:
            warnings.append("Embed endpoint 已配置但 api_key 缺失，可能 403")
    elif cfg.embed is not None:
        # 显式给 embed 但 endpoint 为空 — 不会被用到, 提示
        warnings.append("Embed 已实例化但 endpoint 为空，无向量召回")

    if cfg.rerank and cfg.rerank.endpoint:
        if cfg.rerank.proxy:
            warnings.append(f"Rerank 走代理 {cfg.rerank.proxy}")
        if isinstance(cfg.rerank.top_n, bool) or int(cfg.rerank.top_n) <= 0:
            warnings.append("Rerank top_n 必须为正整数，运行时将回落默认值 30")

    if not cfg.embed or not cfg.embed.endpoint:
        warnings.append("Embed 未配置，向量搜索/召回依赖文件模式")

    if cfg.half_life <= 0:
        warnings.append("half_life 应为正数，使用默认 30")

    # 2026-09-03 P1.3.1: qa_snapshot_min_terms 应为非负整数; 负值会被回落到默认 5
    # (5-term boundary / term_frequency tail).
    if getattr(cfg.prefetch, "qa_snapshot_min_terms", 5) < 0:
        warnings.append("prefetch.qa_snapshot_min_terms 应为非负整数，使用默认 5")

    # 2026-10-08 P0-B3: qa_tail_quota 应为非负整数; 负值会被回落到默认 3.
    if getattr(cfg.prefetch, "qa_tail_quota", 3) < 0:
        warnings.append("prefetch.qa_tail_quota 应为非负整数，使用默认 3")

    if getattr(cfg.prefetch, "crl_budget_seconds", 8.0) <= 0:
        warnings.append("prefetch.crl_budget_seconds 应为正数，使用默认 8.0")

    if getattr(cfg.prefetch, "crl_mode", "event_driven") not in ("off", "first_turn_only", "event_driven"):
        warnings.append("prefetch.crl_mode 应为 off/first_turn_only/event_driven，使用默认 event_driven")

    if getattr(cfg.body, "default_scope", "global") not in ("global", "project", "agent", "session"):
        warnings.append("body.default_scope 应为 global/project/agent/session")

    if getattr(cfg.prefetch, "internal_budget_seconds", INTERNAL_PREFETCH_BUDGET_SECONDS) <= 0:
        warnings.append("prefetch.internal_budget_seconds 应为正数，使用默认 6.5")

    if getattr(cfg.prefetch, "warmup_budget_seconds", DEFAULT_WARMUP_BUDGET_SECONDS) <= 0:
        warnings.append("prefetch.warmup_budget_seconds 应为正数，使用默认 25.0")

    for _thr_name, _thr_default in (
        ("min_rerank_score", 0.15),
        ("min_rrf_score", 0.005),
        ("min_vector_cosine", 0.30),
        ("min_keyword_score", 0.60),
        ("min_claim_lex_score", 0.05),
    ):
        if getattr(cfg.prefetch, _thr_name, _thr_default) < 0:
            warnings.append(f"prefetch.{_thr_name} 应为非负数，使用默认 {_thr_default}")

    if cfg.pg and cfg.pg.port and not (1 <= cfg.pg.port <= 65535):
        warnings.append(f"PG 端口异常: {cfg.pg.port}")

    return warnings


def format_status(cfg: V3Config, scheduler_status: str = "", compression_status: str = "") -> str:
    """组件状态报告 — 人类可读, 每项标出 ✅ / ⏸ / ⚠️.

    输出 ~20 行以内, 可注入 system prompt.
    """
    lines: list[str] = []
    lines.append("v3 记忆系统 — 组件状态")
    lines.append("")

    # LLM
    api = "API key 已配置" if cfg.llm.api_key else "⚠️ 无 API key"
    lines.append(f"  LLM:        ✅ {cfg.llm.provider}/{cfg.llm.model} ({api})")

    # PG
    if cfg.pg:
        lines.append(
            f"  PG 存储:    ✅ {cfg.pg.host}:{cfg.pg.port}/{cfg.pg.database} (user={cfg.pg.user})"
        )
    else:
        lines.append(f"  PG 存储:    ⏸ 未配置，使用文件模式")

    # Embed
    if cfg.embed and cfg.embed.endpoint:
        proxy_note = f" (代理 {cfg.embed.proxy})" if cfg.embed.proxy else ""
        dim_note = f" dim={cfg.embed.dim}"
        lines.append(f"  Embed:      ✅ {cfg.embed.endpoint}{dim_note}{proxy_note}")
    else:
        lines.append(f"  Embed:      ⏸ 未配置，无向量召回")

    # Rerank
    if cfg.rerank and cfg.rerank.endpoint:
        proxy_note = f" (代理 {cfg.rerank.proxy})" if cfg.rerank.proxy else ""
        lines.append(f"  Rerank:     ✅ {cfg.rerank.endpoint}{proxy_note}")
    else:
        lines.append(f"  Rerank:     ⏸ 未配置，跳过语义排序")

    # E1
    e1_line = scheduler_status if scheduler_status else (
        f"  E1 印合成:  ✅ 内部调度 (period={cfg.e1.period_h or 24}h)"
        if cfg.e1.enabled else "  E1 印合成:  ⏸ 已禁用"
    )
    lines.append(e1_line)

    # Compression daemon (可选 — 只有 V3Core 拉起 daemon 时才有 status)
    if compression_status:
        lines.append(compression_status)

    # TKG
    if cfg.tkg.enabled:
        lines.append(
            f"  TKG 事实图: ✅ 已启用 (conflict_threshold={cfg.tkg.conflict_threshold})"
        )
    else:
        lines.append(f"  TKG 事实图: ⏸ 已禁用")

    # Prefetch
    if cfg.prefetch.enabled:
        paths = ["A链/B链双路径"] if cfg.prefetch.dual_path else ["单路径"]
        if cfg.prefetch.include_message_vector:
            paths.append("含消息向量")
        lines.append(f"  Prefetch:   ✅ {' / '.join(paths)} (limit={cfg.prefetch.default_limit})")
    else:
        lines.append(f"  Prefetch:   ⏸ 已禁用")

    # 时间衰减
    lines.append(f"  时间衰减:    ✅ exp(-age_days/{cfg.half_life})")

    # 模式
    lines.append(f"  模式:        {cfg.mode}")

    # 降级警告
    warns = validate_config(cfg)
    if warns:
        lines.append("")
        lines.append("  ⚠️ 注意：")
        for w in warns:
            lines.append(f"    • {w}")

    return "\n".join(lines)


__all__ = [
    "PGConfig",
    "EmbedConfig",
    "RerankConfig",
    "LLMConfig",
    "E1Config",
    "TKGConfig",
    "PrefetchConfig",
    "IngestConfig",
    "V3Config",
    "from_legacy_dict",
    "resolve_abstention_config",
    "resolve_topic_v2_auto_effective_at",
    "validate_config",
    "format_status",
]
