"""Internal mixin: QA Durable Outbox, shutdown handoff, and flush worker for V3Core."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .memory_scope import MemoryScope, has_table_scope_columns

logger = logging.getLogger("v3core")


def _v3core():
    import v3core

    return v3core


class _QaFlushMixin:
    """QA durable outbox, late merge, shutdown handoff, and flush worker methods for V3Core."""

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
            logger.warning("QA _persist_qa_pending failed: %s", _v3core()._safe_err(e)[:120])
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
        text = _v3core()._safe_err(error, 240)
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
            logger.warning("QA durable state update failed: %s", _v3core()._safe_err(e, 120))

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
            logger.warning("QA embedding failure state update failed: %s", _v3core()._safe_err(e, 120))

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
            logger.warning("QA marker revive failed %s: %s", path.name, _v3core()._safe_err(e)[:80])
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
                logger.warning("QA %s skip %s: %s", source, p.name, _v3core()._safe_err(e)[:80])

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
            logger.warning("shutdown spill pending failed: %s", _v3core()._safe_err(e))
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
                logger.warning("LiveBuffer shutdown failed: %s", _v3core()._safe_err(e))
        # 6. bounded Topic V2 background worker drain & shutdown — remaining deadline
        try:
            remaining = max(0.0, deadline - time.monotonic())
            if remaining > 0 and getattr(self, "_topic_v2_worker", None) is not None:
                self.wait_topic_v2_idle(timeout=min(remaining * 0.5, 0.5))
            remaining = max(0.0, deadline - time.monotonic())
            self._stop_topic_v2_worker(timeout=remaining)
        except Exception as e:
            logger.warning("Topic V2 worker shutdown failed: %s", _v3core()._safe_err(e))
        # 7. bounded legacy E1 scheduler shutdown — remaining deadline
        if getattr(self, "_runtime", None) is None and self._e1_scheduler:
            try:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    self._e1_scheduler.shutdown(timeout=remaining if remaining > 0 else 0)
                except TypeError:
                    logger.warning("E1Scheduler shutdown skip: remaining=%.2fs no timeout support, bounded detach fenced", remaining)
            except TimeoutError as te:
                logger.warning("E1Scheduler shutdown timed out after remaining %.2fs: %s", remaining, _v3core()._safe_err(te))
            except Exception:
                pass
            self._e1_scheduler = None
        if self._pg:
            try:
                self._pg.close()
            except Exception:
                pass
        logger.info("V3Core shutdown (bounded)")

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
            logger.warning("_submit_flush persist failed: %s", _v3core()._safe_err(e))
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
            logger.warning("_submit_flush 入队失败: %s", _v3core()._safe_err(e))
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
                        logger.warning("_flush_worker redrive sweep failed: %s", _v3core()._safe_err(e))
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
                logger.warning("_flush_worker 处理失败: %s", _v3core()._safe_err(e))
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
                with _v3core()._lease_pg_store(pg) as conn:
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
                    _v3core()._safe_err(e)[:120],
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
                    _v3core()._safe_err(e)[:120],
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
                _v3core()._safe_err(e)[:120],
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
            members = _v3core()._jsonb_str_list(qa_row[2])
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
            embed_cfg = _v3core().safe_embed_cfg(self._config) if self._config else None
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
            with _v3core()._lease_pg_store(pg) as conn:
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
                        _v3core()._safe_err(e)[:120],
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
                "_late_merge_into_qa 失败 (非阻塞): %s", _v3core()._safe_err(e)[:120],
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

        parsed_q_ts = _v3core()._parse_msg_timestamp(pending.get("q_ts"))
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
        embed_cfg = _v3core().safe_embed_cfg(self._config) if self._config else None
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
                    _v3core()._safe_err(e),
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
                logger.warning("_flush_pending_qa embedding 失败: %s", _v3core()._safe_err(e))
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
            with _v3core()._lease_pg_store(pg) as conn:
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
                                logger.warning("_flush_pending_qa 解析 fingerprint 失败: %s", _v3core()._safe_err(_e_fp))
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
            logger.warning("_flush_pending_qa 写 qa_pairs 失败: %s", _v3core()._safe_err(e))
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
                    logger.warning("maybe_compress 触发失败(非阻塞): %s", _v3core()._safe_err(e))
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
                logger.warning("_flush_all_pending_qa submit session=%s 失败: %s", sid, _v3core()._safe_err(e))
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
