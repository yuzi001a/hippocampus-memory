"""Internal mixin: Topic V2 Worker and consolidation lifecycle for V3Core."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

from .memory_scope import recall_read_context

logger = logging.getLogger("v3core")


def _v3core():
    import v3core

    return v3core


class _TopicV2WorkerMixin:
    """Topic V2 worker, consolidation, recovery, and dead-letter retry methods for V3Core."""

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
            embed_cfg = _v3core().safe_embed_cfg(cfg) if cfg is not None else None
            if embed_cfg is None:
                return {"skipped": True, "reason": "no_embedding"}
            eff_embed_model = str(embed_cfg.get("_fingerprint") or "")
            # Routing/dossier embeddings clamp oversized text: one 400 from the provider
            # used to stop the whole consolidation worker for five recovery cycles.
            from .topic_v2 import make_routing_embed_fn

            eff_embed_fn = make_routing_embed_fn(embed_cfg, call_fn=_v3core().call_embedding)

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
        if (
            not dry_run
            and not (result.get("failed_qa_ids") or [])
            and not result.get("skipped")
            and not result.get("skipped_reason")
        ):
            self._topic_v2_paused_reason = ""
            self._topic_v2_pending_recovery = False
            self._topic_v2_recovery_reset = True
        if not dry_run and int(result.get("upserted_topics") or 0) > 0:
            try:
                self._notify_topic_recall_invalidation()
            except Exception as e:
                logger.warning("consolidate_topics_v2 on_topics_commit 失败 (非阻塞): %s", _v3core()._safe_err(e)[:100])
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
        paused_probe_interval = float(getattr(self, "_topic_v2_paused_probe_interval_s", 900.0))
        override_poll = getattr(self, "_topic_v2_poll_interval_s", None)
        if override_poll is not None:
            poll_interval = max(0.0, float(override_poll))
        else:
            cfg_v2 = getattr(self, "_config", None) or getattr(self, "config", None)
            poll_interval = _resolve_topic_v2_worker_poll_interval_s(cfg_v2)
        last_poll_at = time.monotonic()
        pending_retry_at: float | None = None
        cooldown_step = 0
        lock_busy_step = 0
        recovery_cycles = 0
        is_recovery_wake = False
        is_paused_probe = False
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
                    if getattr(self, "_topic_v2_paused_reason", "") == "recovery_budget_exhausted":
                        is_paused_probe = True
                    else:
                        is_recovery_wake = True
                    wake_ev.set()
                else:
                    wait_s = min(wait_s, remaining)
            if not wake_ev.is_set():
                if not wake_ev.wait(timeout=wait_s):
                    if pending_retry_at is not None and time.monotonic() >= pending_retry_at:
                        pending_retry_at = None
                        if getattr(self, "_topic_v2_paused_reason", "") == "recovery_budget_exhausted":
                            is_paused_probe = True
                        else:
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
                            logger.debug("_topic_v2_worker fallback poll error: %s", _v3core()._safe_err(_poll_e)[:100])
                    if not wake_ev.is_set():
                        continue
            while wake_ev.is_set() and not stop_ev.is_set():
                if getattr(self, "_topic_v2_recovery_reset", False):
                    self._topic_v2_recovery_reset = False
                    recovery_cycles = 0
                    cooldown_step = 0
                    lock_busy_step = 0
                    pending_retry_at = None
                    is_paused_probe = False
                    last_failed_qa_ids = ()
                    self._topic_v2_paused_reason = ""
                current_is_paused_probe = False
                if is_paused_probe:
                    is_paused_probe = False
                    current_is_paused_probe = True
                    if getattr(self, "_topic_v2_paused_reason", "") != "recovery_budget_exhausted":
                        wake_ev.clear()
                        continue
                elif is_recovery_wake:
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
                    lock_busy_defer = False
                    deterministic_abort = False
                    in_ongoing_recovery = recovery_cycles > 0 or current_is_paused_probe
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
                                    _v3core()._safe_err(e)[:120],
                                )
                                break
                            logger.warning("_topic_v2_worker consolidation error: %s", _v3core()._safe_err(e)[:100])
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
                                lock_busy_defer = True
                                break
                            if stop_ev.wait(timeout=retry_base * (2 ** retry_attempt)):
                                break
                            retry_attempt += 1
                            continue
                        retry_attempt = 0
                        cooldown_step = 0
                        lock_busy_step = 0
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
                        lock_busy_defer
                        and not deterministic_abort
                        and not stop_ev.is_set()
                        and not getattr(self, "_topic_v2_stop_requested", False)
                    ):
                        if current_is_paused_probe and paused_probe_interval > 0.0:
                            pending_retry_at = time.monotonic() + max(0.01, paused_probe_interval)
                        else:
                            delay = min(recovery_base * (2 ** lock_busy_step), recovery_max)
                            pending_retry_at = time.monotonic() + max(0.01, delay)
                            lock_busy_step = min(lock_busy_step + 1, 6)
                            self._topic_v2_pending_recovery = True
                            logger.debug(
                                "_topic_v2_worker deferred on pg_advisory_lock_busy; next retry in %.1fs (step=%d)",
                                delay,
                                lock_busy_step,
                            )
                    elif (
                        exhausted_failure
                        and not deterministic_abort
                        and not stop_ev.is_set()
                        and not getattr(self, "_topic_v2_stop_requested", False)
                    ):
                        if max_recovery_cycles > 0 and recovery_cycles >= max_recovery_cycles:
                            self._topic_v2_paused_reason = "recovery_budget_exhausted"
                            if paused_probe_interval > 0.0:
                                pending_retry_at = time.monotonic() + max(0.01, paused_probe_interval)
                                self._topic_v2_pending_recovery = True
                                logger.warning(
                                    "_topic_v2_worker exhausted %d recovery cycles; pausing with recovery probe in %.1fs",
                                    max_recovery_cycles,
                                    paused_probe_interval,
                                )
                            else:
                                pending_retry_at = None
                                self._topic_v2_pending_recovery = False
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
