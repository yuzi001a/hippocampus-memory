"""6 项 ingest 引擎 — 处理迹->碑->pg 全链路"""
from __future__ import annotations
import json
import logging
import os
import random
import time
import queue
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping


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

logger = logging.getLogger("v3core.ingest")
import hashlib
from .embedding import call_embedding, STREAM_PRIMARY_EMBED_POLICY, BATCH_EMBED_POLICY
from .embed_failures import embed_for_write, EmbedOutcomeStatus
from .config import resolve_config, _resolve_data_dir, _test_mode_requested

# ── LiveBuffer (实时 ingest) ──

_LEGACY_HOST = "legacy"


def _normalize_attribution(attr: Any) -> tuple[str, str, str]:
    """Normalize trusted attribution to ``(scope, project_id, agent_id)``."""
    if attr is None:
        return ("", "", "")
    if isinstance(attr, Mapping):
        scope = str(attr.get("scope") or "").strip().lower()
        project_id = str(attr.get("project_id") or "").strip()
        agent_id = str(attr.get("agent_id") or "").strip()
        return (scope, project_id, agent_id)
    if isinstance(attr, (tuple, list)):
        scope = str(attr[0] or "").strip().lower() if len(attr) > 0 else ""
        project_id = str(attr[1] or "").strip() if len(attr) > 1 else ""
        agent_id = str(attr[2] or "").strip() if len(attr) > 2 else ""
        return (scope, project_id, agent_id)
    return ("", "", "")


def _attribution_dict(attr: tuple[str, str, str]) -> dict[str, str]:
    """Return compact non-empty attribution dict (empty when unscoped)."""
    out: dict[str, str] = {}
    if attr[0]:
        out["scope"] = attr[0]
    if attr[1]:
        out["project_id"] = attr[1]
    if attr[2]:
        out["agent_id"] = attr[2]
    return out


def _attributions_conflict(
    incoming: tuple[str, str, str],
    existing: tuple[str, str, str],
) -> bool:
    """True when two normalized attributions disagree (fail-closed)."""
    return incoming != existing


def _identity_key(host: str, session_id: str, msg_id: str) -> tuple[str, str, str]:
    host_key = str(host or "").strip() or _LEGACY_HOST
    return (host_key, str(session_id or ""), str(msg_id or ""))


def _live_identity_hash(session_id: str, msg_id: str) -> str:
    """Hash only the canonical durable identity, never message content."""
    identity = f"{session_id}\x00{msg_id}".encode("utf-8", errors="ignore")
    return hashlib.sha256(identity).hexdigest()


def _accepted_tombstone_path(
    config: Any, session_id: str, msg_id: str, host: str = ""
) -> tuple[Path | None, Path | None]:
    """Return ``(accepted_dir, tombstone_path)`` for a canonical identity."""
    try:
        base = _resolve_data_dir(config)
        if not base:
            return None, None
        dirp = Path(base) / "j" / "accepted_live_buffer"
    except Exception:
        return None, None
    host_key = str(host or "").strip()
    ident = _live_identity_hash(session_id, msg_id)
    if host_key and host_key != _LEGACY_HOST:
        safe_host = host_key.replace("..", "_").replace("/", "_").replace("\\", "_")
        return dirp, dirp / safe_host / f"{ident}.json"
    return dirp, dirp / f"{ident}.json"


def persist_accepted_tombstone(
    config: Any,
    session_id: str,
    msg_id: str,
    host: str = "",
    *,
    attribution: Any = None,
    fallback_event_id: str = "",
) -> bool:
    """Persist a canonical accepted-identity tombstone (shared by LiveBuffer and PgEmbedStore)."""
    try:
        sid = str(session_id or "").strip()
        mid = str(msg_id or "").strip()
        if not sid or not mid:
            return False
        dirp, path = _accepted_tombstone_path(config, sid, mid, host)
        if dirp is None or path is None:
            return False
        if path.exists():
            return True
        norm_attr = _normalize_attribution(attribution)
        if not any(norm_attr) and fallback_event_id:
            _, fb_path = _accepted_tombstone_path(config, sid, str(fallback_event_id).strip(), host)
            if fb_path is not None and fb_path.exists():
                try:
                    fb_data = json.loads(fb_path.read_text(encoding="utf-8"))
                    norm_attr = _normalize_attribution(fb_data.get("attribution"))
                except Exception:
                    pass
        payload: dict[str, Any] = {
            "version": 1,
            "session_id": sid,
            "msg_id": mid,
            "accepted": True,
            "host": str(host or ""),
        }
        attr_dict = _attribution_dict(norm_attr)
        if attr_dict:
            payload["attribution"] = attr_dict
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            try:
                os.fsync(f.fileno())
            except Exception:
                pass
        os.replace(str(tmp), str(path))
        try:
            fd = os.open(str(path.parent), os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except Exception:
            pass
        return True
    except Exception as e:
        logger.warning("persist_accepted_tombstone failed: %s", _safe_err(e)[:120])
        return False

LIVE_BATCH = 8
LIVE_FLUSH_SEC = 30.0
# 2026-08-27 pool-owner 回归修复: 断线重连参数显式化
LIVE_RECONNECT_THROTTLE_SEC = 5.0        # 重连节流窗口(秒), 语义与原硬编码 5.0 一致
LIVE_RECONNECT_LEASE_TIMEOUT_SEC = 5.0   # pool-backed 探测的有界 lease 上限(秒)
# In-process per-event backoff redrive defaults (stdlib-only)
LIVE_REDRIVE_BASE_BACKOFF_SEC = 1.0
LIVE_REDRIVE_MAX_BACKOFF_SEC = 60.0
LIVE_REDRIVE_JITTER_RATIO = 0.2
LIVE_REDRIVE_POLL_SEC = 0.2
LIVE_REDRIVE_RECONCILE_SEC = 5.0


def _is_pg_connection_error(exc: BaseException) -> bool:
    """Return True if *exc* indicates a transient PG or network connection failure."""
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True
    try:
        import psycopg2
        if isinstance(exc, (psycopg2.OperationalError, psycopg2.InterfaceError)):
            return True
    except Exception:
        pass
    msg = str(exc).lower()
    for needle in (
        "server closed the connection",
        "connection already closed",
        "could not connect",
        "connection refused",
        "terminating connection",
        "connection reset",
        "connection timed out",
        "ssl syscall error",
        "broken pipe",
        "not connected",
        "pool exhausted",
        "lease timeout",
    ):
        if needle in msg:
            return True
    return False

class LiveBuffer:
    """sync_turn -> queue -> writer 线程 -> pg"""

    def __init__(self, pg=None, config=None):
        """兼容 V3Config | dict | None."""
        self._q: queue.Queue[tuple[str, str, str, str, str]] = queue.Queue()  # session_id, msg_id, content, role, turn_id
        self._writer: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_flush_ts: float = 0
        self._stop = threading.Event()
        self._pg = pg
        self._pg_config = config  # 存 config 用于断线重连
        self._started_in_test_mode: bool = _test_mode_requested()
        self._cached_base_dir: Path | None = None
        if not self._started_in_test_mode:
            try:
                _init_base = _resolve_data_dir(self._pg_config)
                if _init_base:
                    self._cached_base_dir = Path(_init_base)
            except Exception:
                self._cached_base_dir = None
        # 2026-08-27 pool-owner fix: 若 pg 是 pool-backed store (携带 .pool owner),
        # 记录该共享 PgPool — 断线重连时以 ``PgEmbedStore(config, pool=shared_pool)``
        # 重建并保留同一 owner, 绝不退回 direct (无池) 构造。
        # 只从传入的 pool-backed store 推导 pool, 不触碰 v3core/__init__.py 的 wiring。
        self._shared_pool = self._derive_shared_pool(pg)
        self._last_reconnect_ts: float = 0.0  # 距上次重连时间(秒),用于节流
        # --- durability/fence generation (RC1/RC5/RC6) ---
        self._accepting = True
        self._fenced = False
        self._closed = False
        self._inflight: list = []
        self._inflight_lock = threading.Lock()
        self._generation = 0
        self._durability_lock = threading.Lock()
        # 2026-09-07 compression-aware ingest durability (C):
        # in-memory pending job set — dedupes same-job re-enqueues within
        # this LiveBuffer instance, and lets ``ack_live_item`` (post-PG
        # write) clear the slot so the next legitimate enqueue of the
        # same key is treated as fresh.  Persisted durable markers on
        # disk remain the authoritative cross-process record; this set
        # is the in-process idempotency cache.
        self._pending_jobs: set[str] = set()
        self._pending_identities: dict[tuple[str, str, str], tuple[str, str, str]] = {}
        self._pending_identity_jobs: dict[tuple[str, str, str], set[str]] = {}
        self._promoted_event_ids: dict[tuple[str, str, str], tuple[str, Any]] = {}
        # In-memory per-event exponential backoff schedule keyed by job_id
        # (never persisted into j/pending_live_buffer/<job_id>.json).
        self._backoff_schedule: dict[str, dict[str, Any]] = {}
        self._queued_jobs: set[str] = set()
        self._fallback_written_jobs: set[str] = set()
        self._pending_jobs_lock = threading.Lock()

        # 从 config 提取 (V3Config / dict / None)
        embed_cfg, ib = self._extract_cfg(config)
        self._embed_cfg = embed_cfg
        if ib:
            self._batch = ib.get("batch", LIVE_BATCH)
            self._flush_sec = ib.get("flush_sec", LIVE_FLUSH_SEC)
            self._redrive_base_backoff_sec = self._coerce_nonneg_float(
                ib.get("redrive_base_backoff_sec"), LIVE_REDRIVE_BASE_BACKOFF_SEC
            )
            self._redrive_max_backoff_sec = max(
                self._redrive_base_backoff_sec,
                self._coerce_nonneg_float(
                    ib.get("redrive_max_backoff_sec"), LIVE_REDRIVE_MAX_BACKOFF_SEC
                ),
            )
            self._redrive_reconcile_sec = max(
                0.05,
                self._coerce_nonneg_float(
                    ib.get("redrive_reconcile_sec"), LIVE_REDRIVE_RECONCILE_SEC
                ),
            )
            self._redrive_jitter_ratio = min(
                0.5,
                self._coerce_nonneg_float(
                    ib.get("redrive_jitter_ratio"), LIVE_REDRIVE_JITTER_RATIO
                ),
            )
        else:
            self._batch = LIVE_BATCH
            self._flush_sec = LIVE_FLUSH_SEC
            self._redrive_base_backoff_sec = LIVE_REDRIVE_BASE_BACKOFF_SEC
            self._redrive_max_backoff_sec = LIVE_REDRIVE_MAX_BACKOFF_SEC
            self._redrive_reconcile_sec = LIVE_REDRIVE_RECONCILE_SEC
            self._redrive_jitter_ratio = LIVE_REDRIVE_JITTER_RATIO
        # deterministic recovery of prior generation markers
        try:
            self._recover_live_pending()
        except Exception:
            pass

    @staticmethod
    def _coerce_nonneg_float(value: Any, default: float) -> float:
        if value is None or isinstance(value, bool):
            return default
        try:
            num = float(value)
        except (TypeError, ValueError):
            return default
        if num < 0.0 or num == float("inf") or num != num:
            return default
        return num

    @staticmethod
    def _extract_cfg(config):
        """兼容 V3Config / dict / None. 返回 (embed_cfg_dict, ingest_block_dict).

        阶段1 (2026-08-20): embed_cfg 改走 ``safe_embed_cfg`` 工厂.
        * cfg 为 None / 无 embed 子配置 → embed_cfg = None (disabled)
        * cfg 有 embed 但缺 model/endpoint → ValueError (fail-closed, 不吞配置错误)
        * 正常配置 → 返回 ``build_embed_cfg(cfg)`` 产出的 dict (含 _fingerprint)
        """
        if config is None:
            return None, None
        # V3Config
        if not isinstance(config, dict) and hasattr(config, "embed") and hasattr(config, "ingest"):
            from .embedding import safe_embed_cfg as _safe_embed_cfg
            embed_cfg = _safe_embed_cfg(config)
            ib = {
                "batch": config.ingest.live_buffer_batch,
                "flush_sec": config.ingest.live_buffer_flush_sec,
                "redrive_base_backoff_sec": getattr(
                    config.ingest,
                    "live_buffer_redrive_base_backoff_sec",
                    LIVE_REDRIVE_BASE_BACKOFF_SEC,
                ),
                "redrive_max_backoff_sec": getattr(
                    config.ingest,
                    "live_buffer_redrive_max_backoff_sec",
                    LIVE_REDRIVE_MAX_BACKOFF_SEC,
                ),
                "redrive_reconcile_sec": getattr(
                    config.ingest,
                    "live_buffer_redrive_reconcile_sec",
                    LIVE_REDRIVE_RECONCILE_SEC,
                ),
                "redrive_jitter_ratio": getattr(
                    config.ingest,
                    "live_buffer_redrive_jitter_ratio",
                    LIVE_REDRIVE_JITTER_RATIO,
                ),
            }
            return embed_cfg, ib
        # dict
        if isinstance(config, dict):
            from .embedding import safe_embed_cfg as _safe_embed_cfg
            embed_cfg = _safe_embed_cfg(config)
            ib = config.get("ingest", {}).get("live_buffer", {}) or {}
            return embed_cfg, ib
        return None, None

    def enqueue(self, session_id: str, msg_id: str, content: str = '', role: str = '',
                turn_id: str = '', timestamp=None, tool_calls=None, tool_results=None,
                host: str = '', host_turn: str = '', session_source: str = '',
                attribution: Any = None) -> bool | None:
        """Enqueue a live message.

        Return contract (2026-09-07 compression-aware durability, B + C):
          * ``True``  — accepted: durable marker written and (when writer
            is running) the item has been queued for PG insert.
          * ``False`` — explicitly rejected: fence closed / attribution
            conflict / no durable marker / no fallback. Caller MUST treat
            this as "not yet accepted" and retry or surface conflict.
          * ``None``  — legacy accepted (backward-compatible).  Pre-C
            callers and ``MagicMock`` instances that don't implement the
            bool return contract still get this value, which Python
            ``if _ok is False`` checks treat as "accepted".

        Idempotency (C): if a pending job for the same content-hash
        already exists in this LiveBuffer instance, the enqueue is a
        no-op and returns ``True`` (already accepted previously).  The
        disk-side durable marker is the cross-process guard; the
        in-memory ``_pending_jobs`` is the same-process dedupe.
        """
        if not session_id or not msg_id:
            return False
        # fence: after shutdown, reject new accepts
        if getattr(self, '_closed', False) or getattr(self, '_fenced', False) or not getattr(self, '_accepting', True):
            return False
        try:
            from . import _parse_msg_timestamp
            timestamp = _parse_msg_timestamp(timestamp)
        except (ImportError, AttributeError):
            pass
        norm_ss = str(session_source or '').strip()
        norm_attr = _normalize_attribution(attribution)
        # P0-A: host_turn is element 9; M1-2: session_source is 10, attribution is 11.
        item = (session_id, msg_id, content, role, turn_id, timestamp, tool_calls,
                tool_results, str(host or ''), str(host_turn or ''),
                norm_ss, norm_attr)
        # Cross-process accepted/pending/conflict identity gate: do this before
        # computing or persisting a new content-sensitive job id.
        st = self.event_status(
            session_id, msg_id, host=str(host or ''), item=item, attribution=norm_attr
        )
        if st == "conflict":
            return False
        if st == "durable":
            return True
        if st == "pending":
            self._ensure_writer_running()
            return True
        if self.has_durable_marker(session_id, msg_id, content, role, turn_id,
                                   timestamp, tool_calls, tool_results,
                                   host=str(host or '')):
            self._ensure_writer_running()
            return True
        # Compute the same job_id we will persist on disk; cheap sha256
        # over the deterministic payload.
        try:
            job_id = self._live_job_id(item)
        except Exception:
            job_id = None
        # In-process dedupe: if same job is already pending in this
        # LiveBuffer instance, treat as already accepted and return True.
        ident_key = _identity_key(str(host or ''), session_id, msg_id)
        if job_id is not None:
            already_pending = False
            with self._pending_jobs_lock:
                existing_attr = self._pending_identities.get(ident_key)
                if existing_attr is not None and _attributions_conflict(norm_attr, existing_attr):
                    return False
                if job_id in self._pending_jobs:
                    already_pending = True
            if already_pending:
                self._ensure_writer_running()
                return True
        # durable outbox first: atomic temp+flush+fsync+replace
        persisted = False
        try:
            persisted = self._persist_live_item(item)
        except Exception:
            persisted = False
        if not persisted:
            # no silent loss: if durable marker cannot be created, use legacy _lost fallback
            # and do NOT pretend to have accepted without verifiable evidence for THIS item
            fallback_ok = False
            try:
                self._write_fallback([item])
                # verify fallback for this specific session/item was created
                from .config import _resolve_data_dir
                base = _resolve_data_dir(self._pg_config)
                safe_sid = str(session_id).replace("..", "_").replace("/", "_").replace("\\", "_")
                fallback_path = base / "j" / "_lost" / safe_sid / "turns.md"
                if fallback_path.exists():
                    # ensure fallback contains this msg_id (verifiable)
                    try:
                        txt = fallback_path.read_text(encoding="utf-8", errors="ignore")
                        if msg_id in txt:
                            fallback_ok = True
                        else:
                            # fallback file exists but not for this item -> still consider not verifiable
                            fallback_ok = False
                    except Exception:
                        fallback_ok = fallback_path.stat().st_size > 0
            except Exception:
                fallback_ok = False
            if not fallback_ok:
                logger.warning("LiveBuffer enqueue rejected: durable marker failed and verifiable fallback not available for %s/%s", session_id, msg_id)
                return False
        # Reserve the in-process pending slot BEFORE the queue put, so
        # even a re-entrant enqueue of the same job (within the same
        # tick) cannot race past us into a double-write.
        if job_id is not None:
            with self._pending_jobs_lock:
                self._pending_jobs.add(job_id)
                self._queued_jobs.add(job_id)
                self._pending_identities[ident_key] = norm_attr
                self._pending_identity_jobs.setdefault(ident_key, set()).add(job_id)
        self._ensure_writer_running()
        try:
            self._q.put(item)
        except Exception:
            # enqueue failure: drop the reserved slot so the next call
            # can retry.  Do NOT swallow silently — surface as False.
            if job_id is not None:
                with self._pending_jobs_lock:
                    self._pending_jobs.discard(job_id)
                    self._queued_jobs.discard(job_id)
                    if self._pending_identities.get(ident_key) == norm_attr:
                        self._pending_identities.pop(ident_key, None)
                    _jset = self._pending_identity_jobs.get(ident_key)
                    if _jset is not None:
                        _jset.discard(job_id)
                        if not _jset:
                            self._pending_identity_jobs.pop(ident_key, None)
            return False
        return True

    def _persist_pending_promotion(
        self,
        host_key: str,
        session_id: str,
        fb_event_id: str,
        canonical_event_id: str,
        timestamp: Any = None,
        *,
        job_ids: list[str] | None = None,
    ) -> bool:
        """Persist a canonical event_id promotion onto the on-disk pending marker(s)."""
        dirp = self._live_pending_dir()
        if dirp is None or not dirp.exists():
            return False
        fb_ident = _identity_key(host_key, session_id, fb_event_id)
        updated = False
        try:
            with self._durability_lock:
                candidates: list[Path] = []
                if job_ids:
                    for jid in job_ids:
                        p = dirp / f"{jid}.json"
                        if p.exists():
                            candidates.append(p)
                if not candidates:
                    candidates = sorted(dirp.glob("*.json"))
                for path in candidates:
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    p_ident = _identity_key(
                        str(payload.get("host") or ""),
                        str(payload.get("session_id") or ""),
                        str(payload.get("msg_id") or ""),
                    )
                    if p_ident != fb_ident:
                        continue
                    payload["promoted_event_id"] = canonical_event_id
                    if timestamp is not None:
                        payload["promoted_timestamp"] = str(timestamp)
                    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
                    with open(tmp, "w", encoding="utf-8") as f:
                        f.write(data + "\n")
                        f.flush()
                        try:
                            os.fsync(f.fileno())
                        except Exception:
                            pass
                    os.replace(str(tmp), str(path))
                    updated = True
                if updated:
                    try:
                        fd = os.open(str(dirp), os.O_DIRECTORY)
                        try:
                            os.fsync(fd)
                        finally:
                            os.close(fd)
                    except Exception:
                        pass
        except Exception as e:
            logger.warning("LiveBuffer _persist_pending_promotion failed: %s", _safe_err(e)[:120])
        return updated

    def promote_pending_event_id(
        self,
        session_id: str,
        fb_event_id: str,
        canonical_event_id: str,
        *,
        host: str = "",
        timestamp: Any = None,
    ) -> bool:
        """Promote a queued fallback ``fb:assistant|...`` event_id before PG flush."""
        sid = str(session_id or "").strip()
        fb_eid = str(fb_event_id or "").strip()
        canon_eid = str(canonical_event_id or "").strip()
        if not sid or not fb_eid.startswith("fb:assistant|") or not canon_eid or canon_eid.startswith("fb:"):
            return False
        host_key = str(host or "").strip()
        fb_ident = _identity_key(host_key, sid, fb_eid)
        canon_ident = _identity_key(host_key, sid, canon_eid)
        with self._pending_jobs_lock:
            existing_attr = self._pending_identities.get(fb_ident)
            if existing_attr is None:
                return False
            job_ids = list(self._pending_identity_jobs.get(fb_ident) or ())
            self._promoted_event_ids[fb_ident] = (canon_eid, timestamp)
            self._pending_identities[canon_ident] = existing_attr
        self._persist_pending_promotion(
            host_key, sid, fb_eid, canon_eid, timestamp, job_ids=job_ids
        )
        return True
    
    def _ensure_writer_running(self):
        with self._lock:
            if self._writer is None or not self._writer.is_alive():
                if not getattr(self, '_closed', False) and not getattr(self, '_fenced', False) and getattr(self, '_accepting', True):
                    self._start_writer()

    def _start_writer(self):
        if getattr(self, '_closed', False) or getattr(self, '_fenced', False) or not getattr(self, '_accepting', True):
            return
        self._stop.clear()
        self._writer = threading.Thread(target=self._run, name="v3-live-writer", daemon=True)
        self._writer.start()

    def _resolve_live_base_dir(self) -> Path | None:
        if not getattr(self, "_started_in_test_mode", False) and _test_mode_requested():
            return getattr(self, "_cached_base_dir", None)
        base = _resolve_data_dir(self._pg_config)
        return Path(base) if base else None

    def _live_pending_dir(self):
        try:
            base = self._resolve_live_base_dir()
            if not base:
                return None
            return Path(base) / "j" / "pending_live_buffer"
        except Exception:
            return None

    def _live_accepted_dir(self):
        try:
            base = self._resolve_live_base_dir()
            if not base:
                return None
            return Path(base) / "j" / "accepted_live_buffer"
        except Exception:
            return None

    @staticmethod
    def _live_identity_id(session_id: str, msg_id: str) -> str:
        """Hash only the canonical durable identity, never message content."""
        identity = f"{session_id}\x00{msg_id}".encode("utf-8", errors="ignore")
        return hashlib.sha256(identity).hexdigest()

    def _live_accepted_path(self, session_id: str, msg_id: str, host: str = ""):
        """Durable accepted-identity tombstone path.

        B01 backward compatibility: a missing/empty host OR the explicit
        legacy namespace resolves to the SAME template as before, so every
        tombstone already on disk keeps resolving.  A real host gets its own
        namespace, so identical session/event ids from two hosts do not
        collide.
        """
        dirp = self._live_accepted_dir()
        if dirp is None:
            return None
        host_key = str(host or "").strip()
        if host_key and host_key != _LEGACY_HOST:
            safe_host = host_key.replace("..", "_").replace("/", "_").replace("\\", "_")
            return dirp / safe_host / f"{self._live_identity_id(session_id, msg_id)}.json"
        return dirp / f"{self._live_identity_id(session_id, msg_id)}.json"

    def event_status(self, session_id: str, msg_id: str, host: str = "",
                     item=None, attribution: Any = None) -> str:
        """Durable ingest status for one canonical event identity.

        * ``durable``  — accepted tombstone exists (PG ack already happened);
          survives a process restart.
        * ``pending``  — durable outbox marker exists, PG write not yet acked.
        * ``conflict`` — same canonical ``(host, session_id, event_id)``
          exists with a conflicting trusted attribution.
        * ``absent``   — no durable trace.
        """
        if not session_id or not msg_id:
            return "absent"
        incoming_attr = _normalize_attribution(
            attribution
            if attribution is not None
            else (item[11] if item is not None and len(item) > 11 else None)
        )
        try:
            path = self._live_accepted_path(str(session_id), str(msg_id), host)
            if path is not None and path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    existing_attr = _normalize_attribution(data.get("attribution"))
                except Exception:
                    if any(incoming_attr):
                        return "conflict"
                    return "durable"
                if _attributions_conflict(incoming_attr, existing_attr):
                    return "conflict"
                return "durable"
        except Exception:
            return "absent"
        ident_key = _identity_key(host, str(session_id), str(msg_id))
        with self._pending_jobs_lock:
            pending_attr = self._pending_identities.get(ident_key)
        if pending_attr is not None:
            if _attributions_conflict(incoming_attr, pending_attr):
                return "conflict"
            return "pending"
        if item is None:
            return "absent"
        try:
            job_id = self._live_job_id(item)
            dirp = self._live_pending_dir()
            pfile = (dirp / f"{job_id}.json") if dirp is not None else None
            if pfile is not None and pfile.exists():
                try:
                    data = json.loads(pfile.read_text(encoding="utf-8"))
                    existing_attr = _normalize_attribution(data.get("attribution"))
                except Exception:
                    if any(incoming_attr):
                        return "conflict"
                    return "pending"
                if _attributions_conflict(incoming_attr, existing_attr):
                    return "conflict"
                return "pending"
        except Exception:
            pass
        return "absent"

    def _persist_live_accepted(self, item, host: str = "") -> bool:
        """Persist a post-PG-ack identity tombstone before deleting outbox."""
        try:
            session_id = str(item[0]) if len(item) > 0 else ""
            msg_id = str(item[1]) if len(item) > 1 else ""
            if not host and len(item) > 8 and item[8]:
                host = str(item[8])
            path = self._live_accepted_path(session_id, msg_id, host)
            dirp = self._live_accepted_dir()
            if path is None or dirp is None:
                return False
            if path.exists():
                return True
            payload = {"version": 1, "session_id": session_id,
                       "msg_id": msg_id, "accepted": True,
                       # F2: keep the host scope on the tombstone so the
                       # identity it guards stays readable (existence of the
                       # file is still the only signal readers rely on).
                       "host": str(host or "")}
            _attr = _normalize_attribution(item[11]) if len(item) > 11 else ("", "", "")
            _attr_dict = _attribution_dict(_attr)
            if _attr_dict:
                payload["attribution"] = _attr_dict
            with self._durability_lock:
                # F2-D: mkdir the directory the FILE actually lands in. A real
                # host resolves to ``accepted_live_buffer/<host>/<ident>.json``,
                # so ``tmp`` — a sibling of ``path`` — is written inside the host
                # namespace folder, not inside ``dirp``. Creating only the root
                # left the namespace missing and ``open(tmp, "w")`` raised
                # FileNotFoundError, which this method's own ``except`` turned
                # into a bare False: the accepted tombstone never appeared AND
                # ``_ack_live_item`` therefore never unlinked the pending marker.
                # ``parents=True`` still creates ``dirp`` itself, so the
                # directory fsync below keeps a directory that always exists.
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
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
            return True
        except Exception as e:
            logger.warning("LiveBuffer accepted identity persist failed: %s", _safe_err(e)[:120])
            return False

    def has_durable_marker(self, session_id: str, msg_id: str, content: str = "",
                           role: str = "", turn_id: str = "", timestamp=None,
                           tool_calls=None, tool_results=None,
                           host: str = "") -> bool:
        """Return whether this canonical identity is pending or already accepted."""
        try:
            accepted = self._live_accepted_path(str(session_id), str(msg_id), host)
            if accepted is not None and accepted.exists():
                return True
            try:
                from . import _parse_msg_timestamp
                timestamp = _parse_msg_timestamp(timestamp)
            except Exception:
                pass
            item = (session_id, msg_id, content, role, turn_id, timestamp,
                    tool_calls, tool_results, str(host or ""))
            job_id = self._live_job_id(item)
            with self._pending_jobs_lock:
                if job_id in self._pending_jobs:
                    return True
            pending = self._live_pending_dir()
            return pending is not None and (pending / f"{job_id}.json").exists()
        except Exception:
            return False

    def _live_job_id(self, item) -> str:
        try:
            import hashlib, json
            # stable hash over all tuple fields
            session_id = item[0] if len(item) > 0 else ""
            msg_id = item[1] if len(item) > 1 else ""
            content = item[2] if len(item) > 2 else ""
            role = item[3] if len(item) > 3 else ""
            turn_id = item[4] if len(item) > 4 else ""
            ts = item[5] if len(item) > 5 else None
            tc = item[6] if len(item) > 6 else None
            tr = item[7] if len(item) > 7 else None
            _payload = {"session_id": session_id, "msg_id": msg_id, "content": content, "role": role, "turn_id": turn_id, "ts": str(ts) if ts is not None else "", "tc": tc, "tr": tr}
            _item_host = str(item[8]).strip() if len(item) > 8 and item[8] else ""
            if _item_host and _item_host != _LEGACY_HOST:
                _payload["host"] = _item_host
            # P0-A: only fold host_turn into the hash when it is present, so an
            # item without provenance keeps the exact pre-P0-A job_id (old
            # durable markers stay addressable).
            _item_host_turn = str(item[9]).strip() if len(item) > 9 and item[9] else ""
            if _item_host_turn:
                _payload["ht"] = _item_host_turn
            _item_ss = str(item[10]).strip() if len(item) > 10 and item[10] else ""
            if _item_ss:
                _payload["ss"] = _item_ss
            _item_attr = _normalize_attribution(item[11]) if len(item) > 11 else ("", "", "")
            if any(_item_attr):
                _payload["attr"] = list(_item_attr)
            payload = json.dumps(_payload, sort_keys=True, ensure_ascii=False, default=str)
            return hashlib.sha256(payload.encode("utf-8")).hexdigest()
        except Exception:
            import hashlib
            return hashlib.sha256(f"{item[0]}:{item[1]}:{id(item)}".encode()).hexdigest()

    def _persist_live_item(self, item) -> bool:
        try:
            dirp = self._live_pending_dir()
            if dirp is None:
                return False
            job_id = self._live_job_id(item)
            path = dirp / f"{job_id}.json"
            if path.exists():
                return True
            payload = {
                "version": 1,
                "job_id": job_id,
                "session_id": item[0] if len(item)>0 else "",
                "msg_id": item[1] if len(item)>1 else "",
                # F2: host is part of the canonical (host, session, event)
                # identity and must survive a process restart (contract §2).
                # msg_id is the event_id (legacy alias); both are kept so
                # the recovery reader rebuilds the full 9-tuple.
                "host": str(item[8]) if len(item) > 8 and item[8] else "",
                "content": item[2] if len(item)>2 else "",
                "role": item[3] if len(item)>3 else "",
                "turn_id": item[4] if len(item)>4 else "",
                "timestamp": str(item[5]) if len(item)>5 and item[5] is not None else None,
                "tool_calls": item[6] if len(item)>6 else None,
                "tool_results": item[7] if len(item)>7 else None,
            }
            # P0-A: carry host-turn provenance across a restart. Written only
            # when present so pre-existing markers (no key) stay unchanged.
            _ht = str(item[9]).strip() if len(item) > 9 and item[9] else ""
            if _ht:
                payload["host_turn"] = _ht
            _ss = str(item[10]).strip() if len(item) > 10 and item[10] else ""
            if _ss:
                payload["session_source"] = _ss
            _attr = _normalize_attribution(item[11]) if len(item) > 11 else ("", "", "")
            _attr_dict = _attribution_dict(_attr)
            if _attr_dict:
                payload["attribution"] = _attr_dict
            with self._durability_lock:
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
                # also fsync dir for durability (best effort)
                try:
                    fd = os.open(str(dirp), os.O_DIRECTORY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                except Exception:
                    pass
            return True
        except Exception as e:
            logger.warning("LiveBuffer _persist_live_item failed: %s", _safe_err(e)[:120])
            return False

    def _ack_live_item(self, item):
        try:
            dirp = self._live_pending_dir()
            if dirp is None:
                return
            job_id = self._live_job_id(item)
            # Never delete the pending marker until the accepted identity
            # tombstone is durable; otherwise a fresh Core could replay it.
            if not self._persist_live_accepted(item):
                return
            path = dirp / f"{job_id}.json"
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass
            # 2026-09-07 (C): drop the in-process pending slot so a fresh
            # enqueue of the same job (e.g. from a re-sync after the
            # writer drained) is treated as a real delta, not a duplicate.
            try:
                _host = str(item[8]) if len(item) > 8 and item[8] else ""
                _sid = str(item[0]) if len(item) > 0 else ""
                _mid = str(item[1]) if len(item) > 1 else ""
                _ident = _identity_key(_host, _sid, _mid)
                with self._pending_jobs_lock:
                    self._pending_jobs.discard(job_id)
                    self._queued_jobs.discard(job_id)
                    self._backoff_schedule.pop(job_id, None)
                    self._fallback_written_jobs.discard(job_id)
                    self._pending_identities.pop(_ident, None)
                    _jset = self._pending_identity_jobs.get(_ident)
                    if _jset is not None:
                        _jset.discard(job_id)
                        if not _jset:
                            self._pending_identity_jobs.pop(_ident, None)
            except Exception:
                pass
        except Exception:
            pass

    def _schedule_backoff(self, item, *, error_class: str) -> dict[str, Any] | None:
        """Schedule or advance bounded exponential backoff for a failed item in memory."""
        if getattr(self, '_fenced', False) or getattr(self, '_closed', False):
            return None
        try:
            job_id = self._live_job_id(item)
        except Exception:
            return None
        _host = str(item[8]).strip() if len(item) > 8 and item[8] else ""
        _sid = str(item[0]) if len(item) > 0 else ""
        _mid = str(item[1]) if len(item) > 1 else ""
        _attr = _normalize_attribution(item[11]) if len(item) > 11 else ("", "", "")
        _ident = _identity_key(_host, _sid, _mid)

        now_mono = time.monotonic()
        base = max(0.0, float(getattr(self, "_redrive_base_backoff_sec", LIVE_REDRIVE_BASE_BACKOFF_SEC)))
        cap = max(base, float(getattr(self, "_redrive_max_backoff_sec", LIVE_REDRIVE_MAX_BACKOFF_SEC)))
        jitter_ratio = max(0.0, float(getattr(self, "_redrive_jitter_ratio", LIVE_REDRIVE_JITTER_RATIO)))

        with self._pending_jobs_lock:
            self._pending_jobs.add(job_id)
            self._pending_identities.setdefault(_ident, _attr)
            self._pending_identity_jobs.setdefault(_ident, set()).add(job_id)
            self._queued_jobs.discard(job_id)
            prev = self._backoff_schedule.get(job_id)
            attempts = (int(prev["attempts"]) + 1) if prev is not None else 1
            raw_delay = min(cap, base * (2 ** min(attempts - 1, 20)))
            if jitter_ratio > 0.0 and raw_delay > 0.0:
                delay = min(cap, max(0.0, raw_delay * (1.0 + random.uniform(-jitter_ratio, jitter_ratio))))
            else:
                delay = raw_delay
            entry = {
                "attempts": attempts,
                "next_retry_mono": now_mono + delay,
                "last_error_class": str(error_class or "UnknownError"),
                "item": item,
                "queued": False,
            }
            self._backoff_schedule[job_id] = entry
            return dict(entry)

    def _next_backoff_wait_s(self) -> float:
        """Return bounded poll timeout for _run based on the earliest due backoff entry."""
        now_mono = time.monotonic()
        wait_s = LIVE_REDRIVE_POLL_SEC
        with self._pending_jobs_lock:
            for entry in self._backoff_schedule.values():
                if entry.get("queued"):
                    continue
                rem = float(entry["next_retry_mono"]) - now_mono
                if rem <= 0.0:
                    return 0.01
                if rem < wait_s:
                    wait_s = rem
        return max(0.01, min(LIVE_REDRIVE_POLL_SEC, wait_s))

    def _drain_due_backoff_items(self) -> int:
        """Re-enqueue backoff entries whose next_retry_mono has elapsed."""
        if getattr(self, '_fenced', False) or getattr(self, '_closed', False) or self._stop.is_set():
            return 0
        now_mono = time.monotonic()
        due: list[tuple[str, Any]] = []
        with self._pending_jobs_lock:
            for job_id, entry in self._backoff_schedule.items():
                if entry.get("queued"):
                    continue
                if now_mono >= float(entry["next_retry_mono"]):
                    entry["queued"] = True
                    self._queued_jobs.add(job_id)
                    due.append((job_id, entry["item"]))
        enqueued = 0
        for job_id, item in due:
            if getattr(self, '_fenced', False) or getattr(self, '_closed', False) or self._stop.is_set():
                with self._pending_jobs_lock:
                    entry = self._backoff_schedule.get(job_id)
                    if entry is not None:
                        entry["queued"] = False
                    self._queued_jobs.discard(job_id)
                break
            try:
                self._q.put(item)
                enqueued += 1
            except Exception:
                with self._pending_jobs_lock:
                    entry = self._backoff_schedule.get(job_id)
                    if entry is not None:
                        entry["queued"] = False
                    self._queued_jobs.discard(job_id)
        return enqueued

    def _load_pending_marker(self, path: Path) -> tuple[str, tuple, tuple[str, str, str], tuple[str, str, str], tuple[str, Any] | None]:
        """Parse an immutable pending marker JSON file into canonical tuple + metadata."""
        data = json.loads(path.read_text(encoding="utf-8"))
        session_id = data.get("session_id", "")
        msg_id = data.get("msg_id", "")
        content = data.get("content", "")
        role = data.get("role", "")
        turn_id = data.get("turn_id", "")
        ts_raw = data.get("timestamp")
        ts = None
        if ts_raw:
            try:
                from . import _parse_msg_timestamp
                ts = _parse_msg_timestamp(ts_raw)
            except Exception:
                ts = None
        tc = data.get("tool_calls")
        tr = data.get("tool_results")
        host = str(data.get("host") or "")
        host_turn = str(data.get("host_turn") or "")
        session_source = str(data.get("session_source") or "").strip()
        attribution = _normalize_attribution(data.get("attribution"))
        item = (session_id, msg_id, content, role, turn_id, ts, tc, tr,
                host, host_turn, session_source, attribution)
        rid = data.get("job_id") or self._live_job_id(item)
        ident_key = _identity_key(host, session_id, msg_id)
        promo_info: tuple[str, Any] | None = None
        promo_eid = str(data.get("promoted_event_id") or "").strip()
        if promo_eid and str(msg_id).startswith("fb:assistant|") and not promo_eid.startswith("fb:"):
            promo_ts_raw = data.get("promoted_timestamp")
            promo_ts = None
            if promo_ts_raw:
                try:
                    from . import _parse_msg_timestamp
                    promo_ts = _parse_msg_timestamp(promo_ts_raw)
                except Exception:
                    promo_ts = promo_ts_raw
            promo_info = (promo_eid, promo_ts)
        return rid, item, ident_key, attribution, promo_info

    def _reconcile_pending_disk_markers(self) -> int:
        """Scan j/pending_live_buffer/*.json and re-enqueue markers not tracked in memory."""
        if getattr(self, '_fenced', False) or getattr(self, '_closed', False) or self._stop.is_set():
            return 0
        if not getattr(self, "_started_in_test_mode", False) and _test_mode_requested():
            return 0
        try:
            dirp = self._live_pending_dir()
            if dirp is None or not dirp.exists():
                return 0
            with self._inflight_lock:
                inflight_snapshot = list(self._inflight) if isinstance(self._inflight, list) else []
            inflight_job_ids: set[str] = set()
            for it in inflight_snapshot:
                try:
                    inflight_job_ids.add(self._live_job_id(it))
                except Exception:
                    pass
            reconciled = 0
            with os.scandir(dirp) as entries:
                marker_paths = sorted(
                    Path(e.path)
                    for e in entries
                    if e.name.endswith(".json") and e.is_file(follow_symlinks=False)
                )
            for p in marker_paths:
                if getattr(self, '_fenced', False) or getattr(self, '_closed', False) or self._stop.is_set():
                    break
                stem_id = p.stem
                with self._pending_jobs_lock:
                    if (
                        stem_id in self._queued_jobs
                        or stem_id in self._backoff_schedule
                        or stem_id in inflight_job_ids
                    ):
                        continue
                try:
                    rid, item, ident_key, attribution, promo_info = self._load_pending_marker(p)
                except Exception as e:
                    logger.warning("LiveBuffer reconcile skip %s: %s", p.name, _safe_err(e)[:80])
                    continue
                with self._pending_jobs_lock:
                    if (
                        rid in self._queued_jobs
                        or rid in self._backoff_schedule
                        or rid in inflight_job_ids
                    ):
                        continue
                    self._pending_jobs.add(rid)
                    self._queued_jobs.add(rid)
                    self._pending_identities[ident_key] = attribution
                    self._pending_identity_jobs.setdefault(ident_key, set()).add(rid)
                    if promo_info is not None:
                        promo_eid, promo_ts = promo_info
                        self._promoted_event_ids[ident_key] = (promo_eid, promo_ts)
                        self._pending_identities[
                            _identity_key(ident_key[0], ident_key[1], promo_eid)
                        ] = attribution
                try:
                    self._q.put(item)
                    reconciled += 1
                except Exception:
                    with self._pending_jobs_lock:
                        self._queued_jobs.discard(rid)
            return reconciled
        except Exception:
            return 0

    def _recover_live_pending(self):
        try:
            dirp = self._live_pending_dir()
            if dirp is None or not dirp.exists():
                return
            files = sorted(dirp.glob("*.json"))
            recovered = 0
            for p in files:
                try:
                    rid, item, ident_key, attribution, promo_info = self._load_pending_marker(p)
                    # 2026-09-07 (C): register the recovered job into the
                    # in-process pending set so the same LiveBuffer
                    # instance does not double-enqueue it.  The durable
                    # marker on disk is the cross-process guard; the
                    # in-memory set is the same-process dedupe.
                    try:
                        with self._pending_jobs_lock:
                            self._pending_jobs.add(rid)
                            self._queued_jobs.add(rid)
                            self._pending_identities[ident_key] = attribution
                            self._pending_identity_jobs.setdefault(ident_key, set()).add(rid)
                            if promo_info is not None:
                                promo_eid, promo_ts = promo_info
                                self._promoted_event_ids[ident_key] = (promo_eid, promo_ts)
                                self._pending_identities[
                                    _identity_key(ident_key[0], ident_key[1], promo_eid)
                                ] = attribution
                    except Exception:
                        pass
                    # direct put without re-persist
                    self._q.put(item)
                    recovered += 1
                except Exception as e:
                    logger.warning("LiveBuffer recover skip %s: %s", p.name, _safe_err(e)[:80])
            # ensure writer is running to drain recovered items (RC6: new generation must auto flush after unblock)
            if recovered > 0:
                self._ensure_writer_running()
        except Exception:
            pass

    def _run(self):
        # durability + fence aware loop with stop signal, bounded backoff wake, and disk reconcile
        deadline = time.time() + self._flush_sec
        reconcile_interval = max(
            0.05, float(getattr(self, "_redrive_reconcile_sec", LIVE_REDRIVE_RECONCILE_SEC))
        )
        next_reconcile_mono = time.monotonic() + reconcile_interval
        while not self._stop.is_set() and not getattr(self, '_fenced', False) and not getattr(self, '_closed', False):
            try:
                self._drain_due_backoff_items()
                now_mono = time.monotonic()
                if now_mono >= next_reconcile_mono:
                    self._reconcile_pending_disk_markers()
                    next_reconcile_mono = time.monotonic() + reconcile_interval
                wait_s = self._next_backoff_wait_s()
                try:
                    item = self._q.get(timeout=wait_s)
                except queue.Empty:
                    if time.time() >= deadline:
                        # periodic flush (no items) -- only if not fenced
                        if not getattr(self, '_fenced', False) and not getattr(self, '_closed', False):
                            self._flush()
                        deadline = time.time() + self._flush_sec
                    continue
                batch = [item]
                # hold inflight for drain re-queue visibility
                with self._inflight_lock:
                    self._inflight = list(batch)
                while len(batch) < self._batch:
                    try:
                        nxt = self._q.get_nowait()
                        batch.append(nxt)
                        with self._inflight_lock:
                            self._inflight = list(batch)
                    except queue.Empty:
                        break
                with self._pending_jobs_lock:
                    for it in batch:
                        try:
                            self._queued_jobs.discard(self._live_job_id(it))
                        except Exception:
                            pass
                # fence check before flush: if fenced after dequeue, put back and exit
                if getattr(self, '_fenced', False) or getattr(self, '_closed', False):
                    # put batch back to queue (preserve) and exit loop
                    for it in batch:
                        try:
                            self._q.put(it)
                        except Exception:
                            pass
                    with self._inflight_lock:
                        self._inflight = []
                    break
                self._flush(batch_size=len(batch), items=batch)
                deadline = time.time() + self._flush_sec
                with self._inflight_lock:
                    self._inflight = []
                # mark queue task done for each consumed item
                for _ in batch:
                    try:
                        self._q.task_done()
                    except Exception:
                        pass
            except Exception as e:
                # 不让 writer 线程崩;sleep 1s (reduced) 防止无限 crash loop
                logger.error("LiveBuffer writer 异常: %s", _safe_err(e)[:200])
                time.sleep(1)
                deadline = time.time() + self._flush_sec
                with self._inflight_lock:
                    self._inflight = []
        # drain on stop -- bounded, respects fence: do not PG-write if fenced, just keep markers
        try:
            remaining = []
            while not self._q.empty():
                try:
                    remaining.append(self._q.get_nowait())
                except queue.Empty:
                    break
            if remaining and not getattr(self, '_fenced', False) and not getattr(self, '_closed', False):
                self._flush(items=remaining)
                for _ in remaining:
                    try:
                        self._q.task_done()
                    except Exception:
                        pass
            elif remaining:
                # fenced: put back for recovery and mark done to avoid join hang
                for it in remaining:
                    try:
                        self._q.put(it)
                    except Exception:
                        pass
                    try:
                        self._q.task_done()
                    except Exception:
                        pass
                # also re-queue inflight if any
                with self._inflight_lock:
                    infl = list(self._inflight) if isinstance(self._inflight, list) else []
                    self._inflight = []
                for it in infl:
                    try:
                        self._q.put(it)
                    except Exception:
                        pass
        except Exception as e:
            logger.warning("LiveBuffer drain on stop 失败: %s", _safe_err(e)[:200])
    
    @staticmethod
    def _derive_shared_pool(pg) -> Any:
        """从传入的 store 推导共享 PgPool owner (pool-backed 模式才返回非 None).

        2026-08-27 pool-owner fix: 只认 ``store.pool`` 属性 (PgEmbedStore 的
        public owner accessor)。legacy / mock store 无 pool → 返回 None,
        重连走 legacy pg/config 模式。
        """
        if pg is None:
            return None
        pool = getattr(pg, "pool", None)
        # duck-typing: 共享池必须可 lease (排掉 MagicMock/任意真值误伤)
        if pool is not None and callable(getattr(pool, "lease", None)):
            return pool
        return None

    def _try_reconnect(self) -> bool:
        """尝试重连 PG — 用于 _flush 时 pg=None 的断线重连

        P1 加强: 5s 内不重复重试(避免每次 flush 都尝试建连);失败时 warn 级别日志辅助排查

        2026-08-27 pool-owner fix:
        * pool-backed 初始化过的实例 (_shared_pool 非 None): 重连一律
          ``PgEmbedStore(self._pg_config, pool=self._shared_pool)`` — 保留同一
          PgPool owner, 探测用 **有界 public lease/is_connected**, 不触碰 raw
          _connect()。探测失败时新 store 即刻 close, 不泄漏 store/连接。
        * legacy 模式 (config-only, 从未持有 pool): 维持原 direct 构造路径不变。
        """
        # 节流: LIVE_RECONNECT_THROTTLE_SEC 内不重复尝试
        if time.time() - self._last_reconnect_ts < LIVE_RECONNECT_THROTTLE_SEC:
            return False
        self._last_reconnect_ts = time.time()
        if not self._pg_config:
            logger.warning("LiveBuffer _try_reconnect 失败: 无 _pg_config, 无法重连")
            return False
        try:
            from .pg_store import PgEmbedStore
            shared_pool = self._shared_pool
            if shared_pool is not None:
                # pool-backed 路径: 同一 PgPool owner 重建 (direct 构造被禁止)
                pg = PgEmbedStore(self._pg_config, pool=shared_pool)
                ok = self._probe_store(pg)
                if ok:
                    old_pg = self._pg
                    self._pg = pg
                    # 旧 store 若是同代 pool-backed 实例则只清引用; pool 本体
                    # 由 V3Core owner 持有, 此处绝不 shutdown/close 物理池。
                    if old_pg is not None and old_pg is not pg:
                        try:
                            old_pg.close()
                        except Exception as e_close:
                            logger.debug(
                                "LiveBuffer 重连后旧 store close 失败(忽略): %s",
                                _safe_err(e_close)[:120],
                            )
                    logger.info("LiveBuffer 重连 PG 成功 (shared pool owner 保留)")
                    return True
                # 探测失败: 立即释放空壳 store, 不留悬挂引用/资源
                try:
                    pg.close()
                except Exception:
                    pass
                logger.warning(
                    "LiveBuffer 重连 PG 失败: pool-backed PgEmbedStore.is_connected()=False"
                )
                return False
            # legacy 模式 (无 pool owner): 维持原 direct 构造 + is_connected 探测
            pg = PgEmbedStore(self._pg_config)
            if pg and pg.is_connected():
                self._pg = pg
                logger.info("LiveBuffer 重连 PG 成功")
                return True
            logger.warning("LiveBuffer 重连 PG 失败: PgEmbedStore.is_connected()=False")
        except Exception as e:
            logger.warning("LiveBuffer 重连 PG 异常: %s", _safe_err(e)[:200])
        return False

    @staticmethod
    def _probe_store(pg) -> bool:
        """有界连通性探测 — 只经 public lease(timeout)/is_connected.

        * pool-backed store: 用 ``with lease(LIVE_RECONNECT_LEASE_TIMEOUT_SEC)``
          执行 ``SELECT 1``。绝不调用 raw ``_connect()`` (pool-backed 下它被
          设计为 raise)。归还由 lease context 保证 — 成功/失败都不泄漏借出槽位。
        * legacy store (无 pool): 退回 ``is_connected()``, 内部同样走 lease()
          路径 (legacy 直连), 语义与历史行为一致。
        """
        pool = getattr(pg, "pool", None)
        if pool is None:
            # legacy store
            try:
                return bool(pg.is_connected())
            except Exception:
                return False
        timeout = LIVE_RECONNECT_LEASE_TIMEOUT_SEC
        try:
            with pg.lease(timeout) as conn:
                if not conn:
                    return False
                cur = conn.cursor()
                cur.execute("SELECT 1")
                return True
        except Exception as e:
            logger.warning(
                "LiveBuffer _probe_store via pool lease 失败: %s", _safe_err(e)[:160]
            )
            return False

    def _write_fallback(self, items: list):
        """PG 不通时写原始消息到 j/_lost/<session_id>/turns.md 兜底

        P1 改写: 不再依赖 j_writer.write_turn (journal 格式), 改为直接写
        与旧 turns.md 一致的 raw markdown 格式, 保留 role/content/msg_id 信息
        """
        if not items:
            return
        try:
            from .assistant_delivery import BOUNDARY_KINDS, kind_from_role

            # group by session_id, skipping empty non-boundary rows and duplicate job_ids
            sessions: dict[str, list[tuple[str | None, Any]]] = {}
            seen_in_batch: set[str] = set()
            with self._pending_jobs_lock:
                already_written = set(self._fallback_written_jobs)
            for item in items:
                if not isinstance(item, (tuple, list)) or len(item) < 2:
                    continue
                sid = item[0]
                if not sid:
                    continue
                content = item[2] if len(item) > 2 else ""
                role = item[3] if len(item) > 3 else ""
                if not content and kind_from_role(role) not in BOUNDARY_KINDS:
                    continue
                try:
                    job_id: str | None = self._live_job_id(item)
                except Exception:
                    job_id = None
                if job_id is not None:
                    if job_id in already_written or job_id in seen_in_batch:
                        continue
                    seen_in_batch.add(job_id)
                sessions.setdefault(sid, []).append((job_id, item))

            if not sessions:
                return

            resolved_base = self._resolve_live_base_dir()
            if resolved_base is None:
                return
            base = resolved_base / "j" / "_lost"
            base.mkdir(parents=True, exist_ok=True)

            for sid, session_entries in sessions.items():
                # 把 sid 中的不安全字符替换成下划线,避免路径遍历
                safe_sid = str(sid).replace("..", "_").replace("/", "_").replace("\\", "_")
                session_dir = base / safe_sid
                session_dir.mkdir(parents=True, exist_ok=True)
                path = session_dir / "turns.md"
                ts = datetime.now().isoformat(timespec="seconds")
                written_job_ids: list[str] = []
                with open(path, "a", encoding="utf-8") as f:
                    for job_id, it in session_entries:
                        msg_id = it[1] if len(it) > 1 else "?"
                        content = it[2] if len(it) > 2 else ""
                        role = it[3] if len(it) > 3 else ""
                        # 与旧 turns.md 一致的 raw 格式: role + content, msg_id 写在 header 上
                        f.write(f"\n## {role or 'unknown'} ({msg_id}) {ts}\n")
                        f.write(f"{content}\n")
                        if job_id is not None:
                            written_job_ids.append(job_id)
                if written_job_ids:
                    with self._pending_jobs_lock:
                        self._fallback_written_jobs.update(written_job_ids)
                logger.warning(
                    "LiveBuffer fallback 写入 %d 条原始消息到 %s",
                    len(session_entries), path,
                )
        except Exception as e:
            logger.warning("LiveBuffer fallback 写原始消息失败: %s", _safe_err(e)[:200])

    def _flush(self, batch_size: int = 0, items: list | None = None):
        """flush live buffer — 写 pg v3_messages，PG 不通时尝试重连; fence-aware"""
        logger.debug("LiveBuffer flush (batch=%d)", batch_size)
        # fence check before any remote work
        if getattr(self, '_fenced', False) or getattr(self, '_closed', False):
            # keep durable markers, do not attempt PG
            return
        if not hasattr(self, '_pg') or not self._pg:
            # P0 fix: PG 断连时尝试重连，而非静默丢弃
            if not self._try_reconnect():
                self._last_flush_ts = time.time()
                # 仍写不了 PG → 调度退避重驱并写 j/ 文件兜底（fallback）
                fallback_items = []
                with self._pending_jobs_lock:
                    written_jobs = set(self._fallback_written_jobs)
                for _it in (items or []):
                    if isinstance(_it, (tuple, list)) and len(_it) >= 2:
                        self._schedule_backoff(_it, error_class="PgUnavailable")
                        try:
                            _jid = self._live_job_id(_it)
                        except Exception:
                            _jid = None
                        if _jid is None or _jid not in written_jobs:
                            fallback_items.append(_it)
                if fallback_items:
                    self._write_fallback(fallback_items)
                return
        if not items:
            items = []
        flushed = 0
        deduped = 0
        acked_items = []
        promoted_ack_items = []
        for item in items:
            if len(item) < 2:
                continue
            # fence re-check per item after potential long block from previous item
            if getattr(self, '_fenced', False) or getattr(self, '_closed', False):
                break
            session_id, msg_id = item[0], item[1]
            content = item[2] if len(item) > 2 else ''
            role = item[3] if len(item) > 3 else ''
            turn_id = item[4] if len(item) > 4 else ''
            # 2026-08-08 融合: 8 元组扩展字段 (timestamp/tool_calls/tool_results)
            ts_value = item[5] if len(item) > 5 else None
            tool_calls = item[6] if len(item) > 6 else None
            tool_results = item[7] if len(item) > 7 else None
            from .assistant_delivery import BOUNDARY_KINDS, kind_from_role
            if not content and kind_from_role(role) not in BOUNDARY_KINDS:
                # content empty -> ack to avoid leak (nothing to insert)
                try:
                    self._ack_live_item(item)
                except Exception:
                    pass
                continue
            _flush_host = str(item[8]).strip() if len(item) > 8 and item[8] else ""
            _fb_ident = _identity_key(_flush_host, session_id, msg_id)
            effective_msg_id = msg_id
            with self._pending_jobs_lock:
                _promo = self._promoted_event_ids.get(_fb_ident)
            if _promo is not None:
                _promo_eid, _promo_ts = _promo
                if _promo_eid:
                    effective_msg_id = str(_promo_eid)
                if ts_value is None and _promo_ts is not None:
                    try:
                        from . import _parse_msg_timestamp
                        ts_value = _parse_msg_timestamp(_promo_ts)
                    except Exception:
                        pass
            source_id = f'live/{session_id}/{effective_msg_id}'
            # check fence before embedding
            if getattr(self, '_fenced', False) or getattr(self, '_closed', False):
                break
            # Embedding is a DERIVED index; the source row is the asset. A failure
            # here must not destroy the row, must not be swallowed, and must leave a
            # durable marker — an *unexplained* NULL is the production memory hole
            # this replaces.
            #
            # `_flush` runs on the v3-live-writer DAEMON THREAD (sync_turn → queue →
            # writer), NOT inside the user's 8s realtime budget, so it uses the
            # bounded stream-primary policy (5s/0 single shot) instead of
            # silently inheriting the 3s/0 realtime default — which is exactly
            # how 3.5–5s provider responses used to become permanent holes.
            # A 10s/2 chain inline would head-of-line-block the single-threaded
            # serial writer (worst case ~33s/item vs ~13 rows/min peak arrival),
            # so the patient 10s/2 retry lives on the deferred repair/backfill
            # path: on primary failure the source row is kept, a retryable
            # marker is recorded, and the writer moves to the next item.
            outcome = embed_for_write(
                (content[:2000] if content else ""),
                self._embed_cfg or {},
                entity_table="conversation_stream",
                entity_id=source_id,
                phase="live_ingest",
                conn_factory=getattr(self._pg, "open_side_connection", None),
                policy=STREAM_PRIMARY_EMBED_POLICY,
            )
            ev = outcome.vector
            if not outcome.ok:
                _log = (logger.error if outcome.status is EmbedOutcomeStatus.FAILED
                        else logger.warning)
                _log(
                    "LiveBuffer embedding %s: source_id=%s class=%s retryable=%s "
                    "attempts=%s policy=%s marker_recorded=%s — 源记录保留, embedding 待修复",
                    outcome.status.value, source_id, outcome.error_class,
                    outcome.retryable, outcome.attempts, outcome.policy,
                    outcome.marker_recorded,
                )
            # fence re-check after embedding (late return must not use PG)
            if getattr(self, '_fenced', False) or getattr(self, '_closed', False):
                break
            metadata = {"role": role}
            if session_id:
                metadata["session_id"] = session_id
            if turn_id:
                metadata["turn_id"] = turn_id
            if ts_value is not None:
                metadata["timestamp"] = ts_value
            if tool_calls:
                metadata["tool_calls"] = tool_calls
            if tool_results:
                metadata["tool_results"] = tool_results
            # F2: carry the canonical (host, session, event) identity to the
            # source row so the PG partial unique index can enforce
            # insert-if-absent atomically (msg_id is the event_id).
            _flush_host = str(item[8]).strip() if len(item) > 8 and item[8] else ""
            if _flush_host:
                metadata["host"] = _flush_host
            # P0-A: carry the host turn to the source row so a late assistant
            # event can resolve its QA identity deterministically.
            _flush_host_turn = str(item[9]).strip() if len(item) > 9 and item[9] else ""
            if _flush_host_turn:
                metadata["host_turn_id"] = _flush_host_turn
            _flush_ss = str(item[10]).strip() if len(item) > 10 and item[10] else ""
            if _flush_ss:
                metadata["session_source"] = _flush_ss
            _flush_attr = _normalize_attribution(item[11]) if len(item) > 11 else ("", "", "")
            if any(_flush_attr):
                metadata["_trusted_attribution"] = True
                metadata["scope"] = _flush_attr[0]
                if _flush_attr[1]:
                    metadata["project_id"] = _flush_attr[1]
                if _flush_attr[2]:
                    metadata["agent_id"] = _flush_attr[2]
            if effective_msg_id:
                metadata["event_id"] = effective_msg_id
            # check fence before PG lease
            if getattr(self, '_fenced', False) or getattr(self, '_closed', False):
                break
            # 尝试插入 + 3次重试 (应对PG短暂断连) -- but fence must prevent retry after fenced
            _inserted = False
            for _attempt in range(4):
                if getattr(self, '_fenced', False) or getattr(self, '_closed', False):
                    break
                try:
                    self._pg.insert_message(source_id, content, embedding=ev, metadata=metadata)
                    flushed += 1
                    _inserted = True
                    acked_items.append(item)
                    if effective_msg_id != msg_id:
                        with self._pending_jobs_lock:
                            self._promoted_event_ids.pop(_fb_ident, None)
                        _p_list = list(item)
                        _p_list[1] = effective_msg_id
                        promoted_ack_items.append(tuple(_p_list))
                    break
                except Exception as _e:
                    from .pg_store import (
                        AttributionConflictError,
                        ScopeSchemaRequiredError,
                        is_semantic_duplicate_error,
                    )

                    if isinstance(_e, AttributionConflictError):
                        logger.warning(
                            "LiveBuffer flush attribution conflict (dropping pending marker without tombstone): %s",
                            _safe_err(_e)[:160],
                        )
                        try:
                            dirp = self._live_pending_dir()
                            if dirp is not None:
                                (dirp / f"{self._live_job_id(item)}.json").unlink(missing_ok=True)
                            ident = _identity_key(_flush_host, session_id, msg_id)
                            with self._pending_jobs_lock:
                                _jid = self._live_job_id(item)
                                self._pending_jobs.discard(_jid)
                                self._queued_jobs.discard(_jid)
                                self._backoff_schedule.pop(_jid, None)
                                self._fallback_written_jobs.discard(_jid)
                                self._pending_identities.pop(ident, None)
                                self._promoted_event_ids.pop(ident, None)
                                _jset = self._pending_identity_jobs.get(ident)
                                if _jset is not None:
                                    _jset.discard(_jid)
                                    if not _jset:
                                        self._pending_identity_jobs.pop(ident, None)
                                if effective_msg_id != msg_id:
                                    self._pending_identities.pop(
                                        _identity_key(_flush_host, session_id, effective_msg_id),
                                        None,
                                    )
                        except Exception:
                            pass
                        break
                    if isinstance(_e, ScopeSchemaRequiredError):
                        logger.warning(
                            "LiveBuffer flush deferred (scope schema required; marker retained): %s",
                            _safe_err(_e)[:160],
                        )
                        break

                    if is_semantic_duplicate_error(_e):
                        deduped += 1
                        _inserted = True
                        acked_items.append(item)
                        if effective_msg_id != msg_id:
                            with self._pending_jobs_lock:
                                self._promoted_event_ids.pop(_fb_ident, None)
                            _p_list = list(item)
                            _p_list[1] = effective_msg_id
                            promoted_ack_items.append(tuple(_p_list))
                        break
                    # if fenced during retry, stop
                    if getattr(self, '_fenced', False) or getattr(self, '_closed', False):
                        break
                    if _is_pg_connection_error(_e):
                        self._try_reconnect()
                    if _attempt < 3:
                        time.sleep(0.2)
                    else:
                        entry = self._schedule_backoff(item, error_class=type(_e).__name__)
                        logger.warning(
                            "LiveBuffer flush insert 失败 (重试3次后进入退避重驱, attempts=%s, error_class=%s): %s",
                            entry["attempts"] if entry else "?",
                            type(_e).__name__,
                            str(_e)[:200],
                        )
        # ack only successful PG inserts; failed/blocked retain marker for recovery
        for it in acked_items:
            try:
                self._ack_live_item(it)
            except Exception:
                pass
        for pit in promoted_ack_items:
            try:
                self._persist_live_accepted(pit)
                _p_host = str(pit[8]) if len(pit) > 8 and pit[8] else ""
                _p_sid = str(pit[0]) if len(pit) > 0 else ""
                _p_eid = str(pit[1]) if len(pit) > 1 else ""
                _p_ident = _identity_key(_p_host, _p_sid, _p_eid)
                with self._pending_jobs_lock:
                    self._pending_identities.pop(_p_ident, None)
            except Exception:
                pass
        if flushed:
            logger.info("LiveBuffer flush: 写入 %d 条消息到 pg", flushed)
        if deduped:
            logger.info(
                "LiveBuffer flush: %d 条语义重复(已在库) 视为成功并 ack", deduped
            )
        if flushed:
            # Phase 6.2: PG 写成功 → 触发轻量主题匹配 (only if not fenced)
            if not getattr(self, '_fenced', False) and not getattr(self, '_closed', False):
                self._trigger_post_flush(items)
        self._last_flush_ts = time.time()
    
    def _post_flush(self, items: list):
        """post_flush 钩子 — 子类/调用方可覆写, 用于触发后续处理"""
        pass
    
    def _trigger_post_flush(self, items: list):
        """触发 post_flush 回调"""
        try:
            self._post_flush(items)
        except Exception as e:
            logger.debug("post_flush 回调失败: %s", _safe_err(e)[:100])
    
    def shutdown(self, timeout: float | None = 1.0):
        # bounded shutdown: stop accepting, bounded join, then fence late workers
        # compatible with legacy callers with no args -> default 1.0s
        if timeout is None:
            timeout = 1.0
        try:
            timeout = float(timeout)
        except Exception:
            timeout = 1.0
        if timeout < 0:
            timeout = 0.0
        # idempotent stop accepting (do not fence immediately so normal drain can ack)
        with self._lock:
            if getattr(self, '_closed', False):
                return
            self._accepting = False
            # generation bump for fencing late workers after deadline
            try:
                self._generation += 1
            except Exception:
                self._generation = 1
        # signal writer to exit after current batch
        self._stop.set()
        # bounded join -- allow daemon detach if permanently blocked
        writer = self._writer
        if writer and writer.is_alive():
            writer.join(timeout=timeout)
            if writer.is_alive():
                # still blocked on embedding -> now fence to prevent PG lease on return
                with self._lock:
                    self._fenced = True
                    self._closed = True
                try:
                    with self._inflight_lock:
                        infl = list(self._inflight) if isinstance(self._inflight, list) and self._inflight else []
                    for it in infl:
                        try:
                            self._q.put(it)
                        except Exception:
                            pass
                except Exception:
                    pass
                logger.warning("LiveBuffer shutdown bounded: writer still alive after %.2fs, fenced", timeout)
            else:
                # graceful exit within deadline: fence now for late returns, but allow acked items to be cleaned
                with self._lock:
                    self._fenced = True
                    self._closed = True
        else:
            # no writer or already exited
            with self._lock:
                self._fenced = True
                self._closed = True
        # ensure queue consumers don't hang on task_done: drain any remaining unfinished count without losing durable
        # For normal case, queue should be empty and markers acked; for fenced blocked case, queue now contains re-queued inflight + queued
        # and durable files remain for RC6 recovery. No additional PG work here.
        try:
            pass
        except Exception:
            pass


# ── Ingest 引擎 ──

def _parse_md_messages(text: str, source_prefix=None) -> list[dict]:  # noqa: ANN001
    """Parse j_writer markdown format into message dicts.

    Bug 3.2 fix: source_prefix (typically the j/ file stem or a session_id)
    is used as the source_id stem so multiple j/*.md files do NOT collide on
    "msg_0" / "msg_1" when their messages land in v3_messages.
    """
    import re
    msgs = []
    lines = text.split(chr(10))
    current_role = None
    current_content = []
    for line in lines:
        if line.startswith("## ") and not current_role:
            continue  # skip title header
        if line.strip().startswith("user:") or line.strip() == "user:":
            if current_role and current_content:
                msgs.append({"role": current_role, "content": chr(10).join(current_content).strip()})
            current_role = "user"
            rest = line.split("user:", 1)[1].strip() if "user:" in line else ""
            current_content = [rest] if rest else []
        elif line.strip().startswith("assistant:") or line.strip() == "assistant:":
            if current_role and current_content:
                msgs.append({"role": current_role, "content": chr(10).join(current_content).strip()})
            current_role = "assistant"
            rest = line.split("assistant:", 1)[1].strip() if "assistant:" in line else ""
            current_content = [rest] if rest else []
        elif line.strip().startswith("tool_calls:") or current_role == "tool_calls":
            if current_role == "tool_calls" or line.strip().startswith("tool_calls:"):
                pass  # skip tool call blocks
            else:
                current_content.append(line)
        else:
            if current_role:
                current_content.append(line)
    if current_role and current_content:
        msgs.append({"role": current_role, "content": chr(10).join(current_content).strip()})
    # Convert to expected format
    result = []
    for i, m in enumerate(msgs):
        # Bug 3.2 fix: prefix source_id with the file stem (or caller-supplied
        # source_prefix) so msg_0 from j/a.md does NOT collide with msg_0 from
        # j/b.md when both end up in v3_messages.
        prefix = source_prefix or "msg"
        result.append({"id": f"{prefix}_{i}", "role": m["role"], "content": m["content"]})
    return result

def ingest_session(j_dir: Path, pg, embed_cfg: dict, max_count: int = 100):
    """Ingest 1: 会话原始 -> pg messages"""
    count = 0
    if not j_dir.exists():
        return count
    for f in sorted(list(j_dir.glob("*.json")) + list(j_dir.glob("*.md")))[:max_count]:
        try:
            if f.suffix == ".json":
                data = json.loads(f.read_text(encoding="utf-8"))
                msgs = data.get("messages", [])
            elif f.suffix == ".md":
                # Bug 3.2 fix: pass f.stem so source_id becomes "{stem}_{i}"
                # instead of the global msg_{i} that would collide across j/ files.
                msgs = _parse_md_messages(f.read_text(encoding="utf-8"), source_prefix=f.stem)
            else:
                continue
            for msg in msgs:
                source_id = msg.get("id", "")
                content = msg.get("content", "")
                if source_id and content:
                    # j/ file import is a BATCH path, not the 8s realtime budget, so
                    # it takes the batch policy and records failures durably rather
                    # than writing an unexplained NULL.
                    outcome = embed_for_write(
                        content[:2000],
                        embed_cfg or {},
                        entity_table="conversation_stream",
                        entity_id=source_id,
                        phase="j_import",
                        conn_factory=getattr(pg, "open_side_connection", None),
                        policy=BATCH_EMBED_POLICY,
                    )
                    if not outcome.ok:
                        logger.warning(
                            "j import embedding %s: source_id=%s class=%s "
                            "retryable=%s attempts=%s marker_recorded=%s",
                            outcome.status.value, source_id, outcome.error_class,
                            outcome.retryable, outcome.attempts,
                            outcome.marker_recorded,
                        )
                    pg.insert_message(source_id, content, embedding=outcome.vector)
                    count += 1
        except ValueError:
            raise
        except Exception as e:
            logger.warning("ingest session %s 失败: %s", f.name, _safe_err(e)[:200])
    return count

def ingest_session_summary(b_dir: Path, pg, embed_cfg: dict, max_cards: int = 10):
    """Ingest 2: session 摘要 -> pg.

    Bug 3.1 fix: this function previously did pg.insert_message(...) which
    double-stored every summary: once as the canonical file at
    b/session_summaries/{stem}.md and once as a raw row in v3_messages.
    Recall could then surface the same summary twice (once via the file scan,
    once via the raw messages query). The new
    v3core.effective.ingest_session_summary path already routes summaries into
    v3_messages.effective_pool with pool_role="session_summary" via UPSERT on
    source_id, so the canonical store is the file on disk plus the
    effective_pool row.

    Resolution:
      * If pg.insert_effective is available, write the summary there with
        pool_role="session_summary". This is idempotent and is the
        non-duplicating path.
      * Otherwise (no insert_effective -- older pg shim), fall back to a raw
        pg.insert_message so the summary is still retrievable. Callers are
        advised to prefer running v3core.effective.run_all_ingests which uses
        the pool_role path and does not double-write.
    """
    summaries_dir = b_dir / "session_summaries"
    count = 0
    if summaries_dir.exists():
        for f in sorted(summaries_dir.glob("*.md"))[:max_cards]:
            try:
                content = f.read_text(encoding="utf-8")
                source_id = f"summ_{f.stem}"
                # Bug 3.1 fix: prefer the effective_pool path; only fall back
                # to the raw message table when insert_effective is unavailable.
                inserted = False
                insert_effective = getattr(pg, "insert_effective", None)
                if callable(insert_effective):
                    try:
                        insert_effective(
                            source_id,
                            content,
                            pool_role="session_summary",
                            extra={"path": str(f), "kind": "session_summary"},
                        )
                        inserted = True
                    except Exception as e:  # noqa: BLE001
                        logger.warning(
                            "ingest_session_summary insert_effective failed, "
                            "fallback to insert_message: %s",
                            _safe_err(e)[:200],
                        )
                if not inserted:
                    pg.insert_message(source_id, content)
                count += 1
            except Exception:
                pass
    return count

def ingest_key_decisions(decisions_dir: Path, pg, embed_cfg: dict, max_cards: int = 10):
    """Ingest 3: 关键决策 -> pg"""
    count = 0
    if decisions_dir.exists():
        for f in sorted(decisions_dir.glob("*.md"))[:max_cards]:
            try:
                content = f.read_text(encoding="utf-8")
                pg.insert_card(f"dec_{f.stem}", f.stem, content, "decisions")
                count += 1
            except Exception:
                pass
    return count