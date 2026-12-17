"""Cognitive Recall Loop (CRL) — event-driven mid-turn recall orchestration.

Separates *when* to recall (cognitive events + bounded policy) from *how*
memories are stored and retrieved (Hippocampus ``V3Core.prefetch``).
All production paths are fail-open and zero-LLM.
"""
from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from ._deadline import PrefetchDeadline, PrefetchDeadlineExceeded

logger = logging.getLogger("v3core.crl")

CRL_EVENT_TYPES: tuple[str, ...] = (
    "HYPOTHESIS_CONFLICT",
    "NEW_ENTITY",
    "PHASE_CHANGE",
    "CONTEXT_GROWTH",
    "HIGH_IMPACT_DECISION",
    "EXPLICIT_MEMORY_CUE",
    "TOOL_OBSERVATION",
)
CRL_MODES: tuple[str, ...] = ("off", "first_turn_only", "event_driven")

_MAX_SEEN_IDS = 200
_MAX_FINGERPRINTS = 200

_CONFLICT_RE = re.compile(
    r"(traceback|exception|error:|failed|conflict|mismatch|refused|denied|"
    r"oom|pool exhausted|timeout|deadlock|rate limit|503|connection refused|"
    r"报错|异常|失败|冲突|不一致|推翻|证伪|磁盘满|连接池耗尽|超时|死锁|复发|再次出现|旧事故)",
    re.I,
)
_EXPLICIT_CUE_RE = re.compile(
    r"(还记得|之前说过|上次|回忆一下|查一下历史|earlier|last time|"
    r"remember when|what did we decide)",
    re.I,
)
_DECISION_RE = re.compile(
    r"(决定|拍板|定下来|切换到|改为|迁移到|采用|decided|switch to|migrate to)",
    re.I,
)
_PHASE_RE = re.compile(
    r"(进入下一阶段|阶段[一二三四]|phase\s*\d|milestone|切换到.*阶段|下一步)",
    re.I,
)
_ENTITY_RE = re.compile(
    r"(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+|t_[0-9a-f]{6,12}|mem_[A-Za-z0-9_-]+|#[0-9]+)"
)


@dataclass
class CognitiveEvent:
    """One cognitive trigger emitted during an agent turn or tool loop."""

    event_type: str
    query: str
    session_id: str = ""
    turn_id: str = ""
    event_id: str = ""
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_event_id(self) -> str:
        if self.event_id:
            return str(self.event_id)
        basis = f"{self.event_type}|{self.session_id}|{self.turn_id}|{self.query.strip()}"
        return "crl_" + hashlib.sha1(basis.encode("utf-8")).hexdigest()[:12]


@dataclass
class RecallPolicy:
    """Bounded policy guarding CRL auto-recall frequency, cooldown, and budget."""

    enabled: bool = True
    max_auto_recalls_per_turn: int = 2
    cooldown_seconds: float = 30.0
    default_limit: int = 3
    budget_seconds: float = 8.0
    max_block_chars: int = 2400
    min_query_chars: int = 4
    bypass_events: tuple[str, ...] = ("EXPLICIT_MEMORY_CUE",)
    fast_lane: bool = True
    mode: str = "event_driven"
    shadow_only: bool = False


@dataclass
class CRLDecision:
    """Result of evaluating one CognitiveEvent."""

    triggered: bool
    reason: str
    event_type: str
    event_id: str
    query: str
    items: list[dict[str, Any]] = field(default_factory=list)
    block: str = ""
    elapsed_ms: float = 0.0
    bypassed_limits: bool = False
    would_trigger: bool = False
    shadow_only: bool = False
    advisory_only: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "triggered": self.triggered,
            "would_trigger": self.would_trigger,
            "shadow_only": self.shadow_only,
            "advisory_only": self.advisory_only,
            "reason": self.reason,
            "event_type": self.event_type,
            "event_id": self.event_id,
            "query": self.query,
            "items": list(self.items),
            "item_count": len(self.items),
            "block": self.block,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "bypassed_limits": self.bypassed_limits,
        }


class MemoryRetriever(Protocol):
    """Protocol decoupling CRL from concrete Hippocampus storage."""

    def recall(
        self,
        query: str,
        *,
        limit: int = 3,
        session_id: str = "",
        deadline: PrefetchDeadline | None = None,
        fast_lane: bool = False,
    ) -> list[dict[str, Any]]:
        ...


class InMemoryRetriever:
    """Deterministic keyword/substring retriever for unit tests & standalone runs."""

    def __init__(self, items: Sequence[dict[str, Any]] | None = None) -> None:
        self._items = [dict(it) for it in (items or ())]

    def recall(
        self,
        query: str,
        *,
        limit: int = 3,
        session_id: str = "",
        deadline: PrefetchDeadline | None = None,
        fast_lane: bool = False,
    ) -> list[dict[str, Any]]:
        if deadline is not None:
            deadline.check(context="crl.in_memory_retriever")
        tokens = [t.lower() for t in re.split(r"\s+", query.strip()) if len(t) >= 2]
        scored: list[tuple[int, dict[str, Any]]] = []
        for it in self._items:
            hay = f"{it.get('title', '')} {it.get('content', '')}".lower()
            hits = sum(1 for tok in tokens if tok in hay)
            if hits > 0 or (query.strip().lower() in hay):
                scored.append((hits, dict(it)))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in scored[: max(1, int(limit))]]


class V3CoreMemoryRetriever:
    """Adapter delegating CRL recall to ``V3Core.prefetch`` (fail-open)."""

    def __init__(self, core: Any) -> None:
        self._core = core

    def recall(
        self,
        query: str,
        *,
        limit: int = 3,
        session_id: str = "",
        deadline: PrefetchDeadline | None = None,
        fast_lane: bool = False,
    ) -> list[dict[str, Any]]:
        if self._core is None:
            return []
        prefetch_fn = getattr(self._core, "prefetch", None)
        if not callable(prefetch_fn):
            return []
        try:
            from .memory_scope import recall_read_context

            rc = recall_read_context(getattr(self._core, "config", None), session_id=session_id)
        except Exception:
            rc = None
        try:
            if rc is not None:
                try:
                    raw = prefetch_fn(
                        query, limit=limit, deadline=deadline, fast_lane=fast_lane, read_context=rc
                    )
                except TypeError:
                    try:
                        raw = prefetch_fn(
                            query, limit=limit, deadline=deadline, fast_lane=fast_lane
                        )
                    except TypeError:
                        try:
                            raw = prefetch_fn(query, limit=limit, deadline=deadline)
                        except TypeError:
                            raw = prefetch_fn(query, limit=limit)
            else:
                try:
                    raw = prefetch_fn(
                        query, limit=limit, deadline=deadline, fast_lane=fast_lane
                    )
                except TypeError:
                    try:
                        raw = prefetch_fn(query, limit=limit, deadline=deadline)
                    except TypeError:
                        raw = prefetch_fn(query, limit=limit)
        except PrefetchDeadlineExceeded:
            raise
        except Exception as exc:
            logger.debug("CRL V3CoreMemoryRetriever fail-open: %s", exc)
            return []
        out: list[dict[str, Any]] = []
        for item in raw or []:
            if not isinstance(item, dict):
                continue
            out.append(
                {
                    "source_id": str(item.get("source_id") or item.get("id") or ""),
                    "title": str(item.get("title") or ""),
                    "content": str(
                        item.get("content")
                        or item.get("summary")
                        or item.get("snippet")
                        or ""
                    ),
                    "kind": str(item.get("kind") or item.get("source") or "memory"),
                    "score": float(item.get("score") or item.get("rrf_score") or 0.0),
                }
            )
        return out[: max(1, int(limit))]


def new_crl_state() -> dict[str, Any]:
    """Create a fresh scalar/list/dict CRL state matching V3SessionContext."""
    return {
        "turn_id": "",
        "first_turn_id": "",
        "auto_recalls_in_turn": 0,
        "last_recall_ts": 0.0,
        "seen_event_ids": [],
        "injected_fingerprints": [],
        "shadow_events": [],
        "stats": {
            "evaluated": 0,
            "triggered": 0,
            "would_trigger": 0,
            "injected": 0,
            "skipped_by_reason": {},
        },
    }


def _bump_skip(state: dict[str, Any], reason: str) -> None:
    stats = state.setdefault("stats", {})
    skipped = stats.setdefault("skipped_by_reason", {})
    skipped[reason] = int(skipped.get(reason, 0)) + 1


def _append_bounded(lst: list[str], value: str, cap: int) -> None:
    if value in lst:
        return
    lst.append(value)
    if len(lst) > cap:
        del lst[: len(lst) - cap]


def _item_fingerprint(item: dict[str, Any]) -> str:
    sid = str(item.get("source_id") or "").strip()
    if sid:
        return f"sid:{sid}"
    title = re.sub(r"\s+", " ", str(item.get("title") or "").strip().lower())
    content = re.sub(r"\s+", " ", str(item.get("content") or "").strip().lower())[:120]
    digest = hashlib.sha1(f"{title}|{content}".encode("utf-8")).hexdigest()[:16]
    return f"h:{digest}"


def _format_crl_block(event_type: str, items: Sequence[dict[str, Any]], max_chars: int) -> str:
    if not items:
        return ""
    header = f"[CRL 主动回忆 | {event_type}]"
    lines: list[str] = [header]
    total = len(header)
    for item in items:
        title = str(item.get("title") or "").strip()
        content = str(item.get("content") or "").strip().replace("\n", " ")
        sid = str(item.get("source_id") or "").strip()
        prefix = f"- [{title}] " if title else "- "
        suffix = f" ({sid})" if sid else ""
        snippet_budget = max(40, min(220, max_chars - total - len(prefix) - len(suffix) - 2))
        if len(content) > snippet_budget:
            content = content[: max(0, snippet_budget - 1)].rstrip() + "…"
        line = f"{prefix}{content}{suffix}"
        if total + 1 + len(line) > max_chars:
            break
        lines.append(line)
        total += 1 + len(line)
    if len(lines) <= 1:
        return ""
    return "\n".join(lines)


def detect_from_tool_observation(
    tool_name: str,
    tool_output: str,
    *,
    is_error: bool = False,
    context_hint: str = "",
    session_id: str = "",
    turn_id: str = "",
) -> list[CognitiveEvent]:
    """Zero-LLM detector converting a tool result into 0 or 1 CognitiveEvent."""
    out = str(tool_output or "").strip()
    tname = str(tool_name or "").strip()
    if not out and not is_error:
        return []
    first_line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
    if is_error or _CONFLICT_RE.search(out[:1000]):
        query_parts = [p for p in (tname, context_hint.strip(), first_line[:160]) if p]
        query = " ".join(query_parts)[:240]
        if len(query.strip()) < 4:
            return []
        return [
            CognitiveEvent(
                event_type="HYPOTHESIS_CONFLICT",
                query=query,
                session_id=session_id,
                turn_id=turn_id,
                source=f"tool:{tname or 'unknown'}",
                metadata={"is_error": bool(is_error)},
            )
        ]
    if len(out) > 120:
        entities = _ENTITY_RE.findall(out[:1200])
        if entities:
            query = f"{context_hint.strip()} {' '.join(entities[:4])}".strip()[:240]
            if len(query) >= 4:
                return [
                    CognitiveEvent(
                        event_type="NEW_ENTITY",
                        query=query,
                        session_id=session_id,
                        turn_id=turn_id,
                        source=f"tool:{tname or 'unknown'}",
                    )
                ]
        query = f"{context_hint.strip()} {first_line[:160]}".strip()[:240]
        if len(query) >= 4:
            return [
                CognitiveEvent(
                    event_type="TOOL_OBSERVATION",
                    query=query,
                    session_id=session_id,
                    turn_id=turn_id,
                    source=f"tool:{tname or 'unknown'}",
                )
            ]
    return []


def detect_from_text(
    text: str,
    *,
    role: str = "user",
    session_id: str = "",
    turn_id: str = "",
) -> list[CognitiveEvent]:
    """Zero-LLM detector for user/assistant text cues."""
    body = str(text or "").strip()
    if len(body) < 4:
        return []
    events: list[CognitiveEvent] = []
    if _EXPLICIT_CUE_RE.search(body):
        events.append(
            CognitiveEvent(
                event_type="EXPLICIT_MEMORY_CUE",
                query=body[:240],
                session_id=session_id,
                turn_id=turn_id,
                source=f"text:{role}",
            )
        )
    elif _DECISION_RE.search(body):
        events.append(
            CognitiveEvent(
                event_type="HIGH_IMPACT_DECISION",
                query=body[:240],
                session_id=session_id,
                turn_id=turn_id,
                source=f"text:{role}",
            )
        )
    elif _PHASE_RE.search(body):
        events.append(
            CognitiveEvent(
                event_type="PHASE_CHANGE",
                query=body[:240],
                session_id=session_id,
                turn_id=turn_id,
                source=f"text:{role}",
            )
        )
    return events


def policy_from_config(cfg: Any) -> RecallPolicy:
    """Build RecallPolicy from a V3Config or legacy dict (with safe defaults)."""
    prefetch_cfg = None
    if isinstance(cfg, dict):
        prefetch_cfg = cfg.get("prefetch")
    elif cfg is not None:
        prefetch_cfg = getattr(cfg, "prefetch", None)

    def _get(name: str, default: Any) -> Any:
        if prefetch_cfg is None:
            return default
        if isinstance(prefetch_cfg, dict):
            val = prefetch_cfg.get(name, default)
        else:
            val = getattr(prefetch_cfg, name, default)
        return default if val is None else val

    raw_cooldown = _get("crl_cooldown_seconds", 30.0)
    if isinstance(raw_cooldown, bool):
        cooldown_s = 30.0
    else:
        try:
            cooldown_s = max(0.0, float(raw_cooldown))
        except (TypeError, ValueError):
            cooldown_s = 30.0

    raw_budget = _get("crl_budget_seconds", 8.0)
    if isinstance(raw_budget, bool):
        budget_s = 8.0
    else:
        try:
            parsed_budget = float(raw_budget)
            budget_s = max(0.05, parsed_budget) if parsed_budget > 0 else 8.0
        except (TypeError, ValueError):
            budget_s = 8.0

    raw_mode = str(_get("crl_mode", "event_driven") or "event_driven").strip().lower()
    mode = raw_mode if raw_mode in CRL_MODES else "event_driven"

    return RecallPolicy(
        enabled=bool(_get("crl_enabled", True)),
        max_auto_recalls_per_turn=max(0, int(_get("crl_max_auto_recalls_per_turn", 2))),
        cooldown_seconds=cooldown_s,
        budget_seconds=budget_s,
        fast_lane=bool(_get("crl_fast_lane", True)),
        mode=mode,
        shadow_only=bool(_get("crl_shadow_only", False)),
    )


class CognitiveRecallLoop:
    """Stateful, bounded, fail-open Cognitive Recall Loop evaluator."""

    def __init__(
        self,
        retriever: MemoryRetriever | None,
        policy: RecallPolicy | None = None,
    ) -> None:
        self._retriever = retriever
        self._policy = policy or RecallPolicy()

    def evaluate(
        self,
        event: CognitiveEvent,
        *,
        state: dict[str, Any] | None = None,
        now: float | None = None,
    ) -> CRLDecision:
        t0 = time.monotonic()
        st = state if state is not None else new_crl_state()
        stats = st.setdefault("stats", {})
        stats["evaluated"] = int(stats.get("evaluated", 0)) + 1

        event_id = event.resolved_event_id()
        query = str(event.query or "").strip()
        ts = float(now if now is not None else time.monotonic())

        def _skip(reason: str, *, bypassed: bool = False) -> CRLDecision:
            _bump_skip(st, reason)
            return CRLDecision(
                triggered=False,
                reason=reason,
                event_type=event.event_type,
                event_id=event_id,
                query=query,
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
                bypassed_limits=bypassed,
            )

        if not self._policy.enabled or self._policy.mode == "off":
            return _skip("disabled")
        if event.event_type not in CRL_EVENT_TYPES:
            return _skip("unsupported_event_type")
        if len(query) < self._policy.min_query_chars:
            return _skip("query_too_short")

        if self._policy.mode == "first_turn_only":
            raw_tidx = (event.metadata or {}).get("turn_index")
            if raw_tidx is not None:
                try:
                    if int(raw_tidx) > 1:
                        return _skip("first_turn_only_mode")
                except (TypeError, ValueError):
                    pass
            if event.turn_id:
                if not st.get("first_turn_id"):
                    st["first_turn_id"] = event.turn_id
                elif st.get("first_turn_id") != event.turn_id:
                    return _skip("first_turn_only_mode")

        seen_ids = st.setdefault("seen_event_ids", [])
        if event_id in seen_ids:
            return _skip("duplicate_event")

        if event.turn_id and st.get("turn_id") != event.turn_id:
            st["turn_id"] = event.turn_id
            st["auto_recalls_in_turn"] = 0

        bypass = event.event_type in self._policy.bypass_events
        if not bypass:
            if int(st.get("auto_recalls_in_turn", 0)) >= self._policy.max_auto_recalls_per_turn:
                return _skip("turn_budget_exhausted")
            last_ts = float(st.get("last_recall_ts", 0.0) or 0.0)
            if last_ts > 0.0 and (ts - last_ts) < self._policy.cooldown_seconds:
                return _skip("cooldown_active")

        if self._retriever is None:
            return _skip("no_retriever", bypassed=bypass)

        deadline = PrefetchDeadline(budget_s=max(0.05, float(self._policy.budget_seconds)))
        try:
            try:
                raw_items = self._retriever.recall(
                    query,
                    limit=self._policy.default_limit,
                    session_id=event.session_id,
                    deadline=deadline,
                    fast_lane=bool(self._policy.fast_lane),
                )
            except TypeError:
                raw_items = self._retriever.recall(
                    query,
                    limit=self._policy.default_limit,
                    session_id=event.session_id,
                    deadline=deadline,
                )
        except PrefetchDeadlineExceeded:
            return _skip("retriever_timeout", bypassed=bypass)
        except Exception as exc:
            logger.debug("CRL retriever error (fail-open): %s", exc)
            return _skip("retriever_error", bypassed=bypass)

        _append_bounded(seen_ids, event_id, _MAX_SEEN_IDS)
        if not bypass:
            st["auto_recalls_in_turn"] = int(st.get("auto_recalls_in_turn", 0)) + 1
            st["last_recall_ts"] = ts

        fingerprints = st.setdefault("injected_fingerprints", [])
        fresh_items: list[dict[str, Any]] = []
        for item in raw_items or []:
            if not isinstance(item, dict):
                continue
            fp = _item_fingerprint(item)
            if fp in fingerprints:
                continue
            fresh_items.append(dict(item))

        if not fresh_items:
            reason = "duplicate_results" if raw_items else "no_results"
            return _skip(reason, bypassed=bypass)

        block = _format_crl_block(
            event.event_type, fresh_items, self._policy.max_block_chars
        )
        if not block:
            return _skip("block_budget_exceeded", bypassed=bypass)

        if self._policy.shadow_only:
            stats["would_trigger"] = int(stats.get("would_trigger", 0)) + 1
            shadow_log = st.setdefault("shadow_events", [])
            shadow_log.append(
                {
                    "event_id": event_id,
                    "event_type": event.event_type,
                    "turn_id": event.turn_id,
                    "item_count": len(fresh_items),
                    "bypassed_limits": bypass,
                }
            )
            if len(shadow_log) > _MAX_SEEN_IDS:
                del shadow_log[: len(shadow_log) - _MAX_SEEN_IDS]
            return CRLDecision(
                triggered=False,
                would_trigger=True,
                shadow_only=True,
                advisory_only=True,
                reason="shadow_would_trigger",
                event_type=event.event_type,
                event_id=event_id,
                query=query,
                items=[],
                block="",
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
                bypassed_limits=bypass,
            )

        for item in fresh_items:
            _append_bounded(fingerprints, _item_fingerprint(item), _MAX_FINGERPRINTS)

        stats["triggered"] = int(stats.get("triggered", 0)) + 1
        stats["would_trigger"] = int(stats.get("would_trigger", 0)) + 1
        stats["injected"] = int(stats.get("injected", 0)) + len(fresh_items)
        return CRLDecision(
            triggered=True,
            would_trigger=True,
            shadow_only=False,
            advisory_only=True,
            reason="ok",
            event_type=event.event_type,
            event_id=event_id,
            query=query,
            items=fresh_items,
            block=block,
            elapsed_ms=(time.monotonic() - t0) * 1000.0,
            bypassed_limits=bypass,
        )


class CRLTelemetry:
    """Thread-safe, PII-free in-memory telemetry for CRL evaluations."""

    def __init__(self, capacity: int = 20) -> None:
        self._capacity = max(1, int(capacity))
        self._lock = threading.Lock()
        self._evaluated = 0
        self._would_trigger = 0
        self._triggered = 0
        self._injected = 0
        self._shadow_only_evaluated = 0
        self._skipped_by_reason: dict[str, int] = {}
        self._by_event_type: dict[str, int] = {}
        self._recent: deque[dict[str, Any]] = deque(maxlen=self._capacity)

    def record(self, decision: CRLDecision) -> None:
        """Record one CRLDecision without retaining query text, items, or session IDs."""
        etype = str(getattr(decision, "event_type", "") or "")
        reason = str(getattr(decision, "reason", "") or "")
        triggered = bool(getattr(decision, "triggered", False))
        would_trigger = bool(getattr(decision, "would_trigger", False))
        shadow_only = bool(getattr(decision, "shadow_only", False))
        item_count = len(getattr(decision, "items", ()) or ())
        elapsed_ms = round(float(getattr(decision, "elapsed_ms", 0.0) or 0.0), 2)
        entry = {
            "event_type": etype,
            "reason": reason,
            "triggered": triggered,
            "would_trigger": would_trigger,
            "shadow_only": shadow_only,
            "item_count": item_count,
            "elapsed_ms": elapsed_ms,
            "recorded_at": round(time.time(), 3),
        }
        with self._lock:
            self._evaluated += 1
            if would_trigger:
                self._would_trigger += 1
            if triggered:
                self._triggered += 1
                self._injected += item_count
            if shadow_only:
                self._shadow_only_evaluated += 1
            if etype:
                self._by_event_type[etype] = int(self._by_event_type.get(etype, 0)) + 1
            if not triggered and reason:
                self._skipped_by_reason[reason] = int(self._skipped_by_reason.get(reason, 0)) + 1
            self._recent.append(entry)

    def reset(self) -> None:
        with self._lock:
            self._evaluated = 0
            self._would_trigger = 0
            self._triggered = 0
            self._injected = 0
            self._shadow_only_evaluated = 0
            self._skipped_by_reason.clear()
            self._by_event_type.clear()
            self._recent.clear()

    def snapshot(self, policy: RecallPolicy | None = None, recent_limit: int = 5) -> dict[str, Any]:
        lim = max(0, int(recent_limit))
        with self._lock:
            stats = {
                "evaluated": self._evaluated,
                "would_trigger": self._would_trigger,
                "triggered": self._triggered,
                "injected": self._injected,
                "shadow_only_evaluated": self._shadow_only_evaluated,
                "skipped_by_reason": dict(self._skipped_by_reason),
                "by_event_type": dict(self._by_event_type),
            }
            recent = list(self._recent)[-lim:] if lim > 0 else []
        out: dict[str, Any] = {}
        if policy is not None:
            out.update(
                {
                    "enabled": bool(policy.enabled),
                    "mode": str(policy.mode),
                    "shadow_only": bool(policy.shadow_only),
                    "fast_lane": bool(policy.fast_lane),
                    "max_auto_recalls_per_turn": int(policy.max_auto_recalls_per_turn),
                    "cooldown_seconds": float(policy.cooldown_seconds),
                    "budget_seconds": float(policy.budget_seconds),
                }
            )
        out["stats"] = stats
        out["recent"] = recent
        return out


_DEFAULT_CRL_TELEMETRY = CRLTelemetry(capacity=20)


def get_crl_telemetry() -> CRLTelemetry:
    """Return the process-wide PII-free CRL telemetry singleton."""
    return _DEFAULT_CRL_TELEMETRY


def authorize_action_from_memory(
    *,
    historical_approval: bool,
    current_host_authorized: bool,
) -> dict[str, Any]:
    """Enforce that historical memory authorization never replaces current host authorization."""
    if current_host_authorized:
        return {"allowed": True, "reason": "ok"}
    return {
        "allowed": False,
        "reason": "HISTORICAL_AUTH_NOT_CURRENT" if historical_approval else "CURRENT_AUTH_REQUIRED",
    }


__all__ = [
    "CRL_EVENT_TYPES",
    "CRL_MODES",
    "CognitiveEvent",
    "RecallPolicy",
    "CRLDecision",
    "CRLTelemetry",
    "MemoryRetriever",
    "InMemoryRetriever",
    "V3CoreMemoryRetriever",
    "CognitiveRecallLoop",
    "authorize_action_from_memory",
    "detect_from_tool_observation",
    "detect_from_text",
    "get_crl_telemetry",
    "new_crl_state",
    "policy_from_config",
]
