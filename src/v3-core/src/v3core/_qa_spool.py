"""Internal file-backed QA durable spool helpers for V3Core.

Owns atomic marker JSON persistence and all twelve QA durable spool state
transition, failure classification, structural revival, recovery, and spill
helpers extracted from ``v3core.__init__.V3Core``.
"""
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

from .reliability.redaction import sanitize_text

logger = logging.getLogger("v3core")

# Structural failures are OUR fault: the database did not have the shape
# the writer needs. Quarantine exists to stop a poison loop, not to throw
# away the user's words once the schema is repaired.
STRUCTURAL_ERROR_TYPES = frozenset(
    {
        "UndefinedColumn",
        "UndefinedTable",
        "UndefinedObject",
        "UndefinedFunction",
        "InvalidSchemaName",
        "WrongObjectType",
    }
)


def _safe_err(e: BaseException, max_len: int = 80) -> str:
    return sanitize_text(str(e), max_len=max_len)


def atomic_write_json(path: Path, payload: dict[str, Any], *, fsync_dir: bool = False) -> None:
    """Atomically write JSON to ``path`` via a PID-scoped temp file, fsync, and replace."""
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
    if fsync_dir:
        try:
            fd = os.open(str(path.parent), os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except Exception:
            pass


def qa_pending_dir(core: Any) -> Path | None:
    """Resolve the durable ``j/pending_qa`` spool directory for ``core``."""
    try:
        base = core._get_base_path()
        if not base:
            return None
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


def qa_job_id(session_id: str, pending: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 job id for a pending QA payload."""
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
        return hashlib.sha256(
            f"{session_id}:{pending.get('q_msg_id', '')}:{id(pending)}".encode()
        ).hexdigest()


def persist_qa_pending(core: Any, session_id: str, pending: dict[str, Any]) -> Path | None:
    """Persist a pending QA payload into the durable spool directory if absent."""
    try:
        dirp = core._qa_pending_dir()
        if dirp is None:
            return None
        job_id = core._qa_job_id(session_id, pending)
        path = dirp / f"{job_id}.json"
        if path.exists():
            return path
        payload = {
            "version": 1,
            "job_id": job_id,
            "session_id": session_id,
            "pending": pending,
        }
        with core._qa_durability_lock:
            dirp.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, payload, fsync_dir=True)
        return path
    except Exception as e:
        logger.warning("QA _persist_qa_pending failed: %s", _safe_err(e, 120))
        return None


def ack_qa_pending(core: Any, session_id: str, pending: dict[str, Any]) -> None:
    """Remove a durable QA pending marker after successful persistence."""
    try:
        dirp = core._qa_pending_dir()
        if dirp is None:
            return
        job_id = core._qa_job_id(session_id, pending)
        path = dirp / f"{job_id}.json"
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
    except Exception:
        pass


def qa_failure_details(error: BaseException, phase: str) -> dict[str, Any]:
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
        token in lower
        for token in ("context length", "too long", "max input", "input length", "over-limit")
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


def update_qa_marker(core: Any, session_id: str, pending: dict[str, Any], **updates: Any) -> None:
    """Atomically update fields on an existing (or newly persisted) QA marker."""
    path = core._persist_qa_pending(session_id, pending)
    if path is None:
        logger.warning("QA state has no durable marker (session=%s)", session_id)
        return
    try:
        with core._qa_durability_lock:
            data = json.loads(path.read_text(encoding="utf-8"))
            now = datetime.now(timezone.utc).isoformat()
            if updates.pop("increment_attempt", False):
                data["embedding_attempts"] = int(data.get("embedding_attempts", 0) or 0) + 1
            if updates.get("error_class"):
                data.setdefault("first_failure_at", now)
                data["last_failure_at"] = now
                data["failure_count"] = int(data.get("failure_count", 0) or 0) + 1
            data.update(updates)
            atomic_write_json(path, data)
    except Exception as e:
        logger.warning("QA durable state update failed: %s", _safe_err(e, 120))


def mark_qa_embedding_started(core: Any, session_id: str, pending: dict[str, Any]) -> None:
    """Transition a QA marker to ``in_flight`` and increment embedding attempts."""
    core._update_qa_marker(
        session_id,
        pending,
        embedding_status="in_flight",
        embedding_attempt_started_at=datetime.now(timezone.utc).isoformat(),
        increment_attempt=True,
    )


def mark_qa_embedding_success_pending_db(
    core: Any, session_id: str, pending: dict[str, Any]
) -> None:
    """Transition a QA marker to ``embedding_succeeded_pending_db``."""
    core._update_qa_marker(
        session_id,
        pending,
        embedding_status="embedding_succeeded_pending_db",
        embedding_attempt_started_at=None,
    )


def mark_qa_embedding_failure(
    core: Any,
    session_id: str,
    pending: dict[str, Any],
    error: BaseException,
    *,
    phase: str = "embedding",
) -> None:
    """Keep a durable marker with class, retryability, attempts and timestamps."""
    details = core._qa_failure_details(error, phase)
    path = core._persist_qa_pending(session_id, pending)
    if path is None:
        logger.warning("QA %s failure has no durable marker (session=%s)", phase, session_id)
        return
    try:
        with core._qa_durability_lock:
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
            atomic_write_json(path, data)
    except Exception as e:
        logger.warning("QA embedding failure state update failed: %s", _safe_err(e, 120))


def revive_structural_marker(core: Any, path: Path, data: dict[str, Any]) -> bool:
    """Clear a quarantine caused by missing schema structure, once.

    Only when the contract now probes clean: a marker that failed on
    ``UndefinedColumn``/``UndefinedTable`` is replayable as soon as the
    additive upgrade has been applied. Every other poison (data problems,
    provider errors marked non-retryable) stays quarantined.
    """
    structural_types = getattr(core, "_STRUCTURAL_ERROR_TYPES", STRUCTURAL_ERROR_TYPES)
    if str(data.get("error_type") or "") not in structural_types:
        return False
    try:
        status = core.schema_status(refresh=True)
    except Exception:  # noqa: BLE001
        return False
    if status is None or getattr(status, "write_blocked", True):
        return False
    try:
        with core._qa_durability_lock:
            data["embedding_status"] = "failed"
            data["embedding_attempts"] = 0
            data["embedding_next_retry_at"] = None
            data["revived_at"] = datetime.now(timezone.utc).isoformat()
            data["revived_from_error_type"] = data.get("error_type")
            atomic_write_json(path, data)
    except Exception as e:  # noqa: BLE001
        logger.warning("QA marker revive failed %s: %s", path.name, _safe_err(e)[:80])
        return False
    logger.info(
        "QA marker revived after schema repair: %s previous=%s",
        path.name,
        data.get("revived_from_error_type"),
    )
    return True


def recover_pending_qa(core: Any) -> None:
    """Scan durable pending QA markers and re-enqueue eligible items."""
    try:
        dirp = core._qa_pending_dir()
        if dirp is None or not dirp.exists():
            return
        files = sorted(dirp.glob("*.json"))
        seen: set[str] = set()
        for p in files:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                session_id = str(data.get("session_id", ""))
                pending = data.get("pending")
                if not isinstance(pending, dict) or not pending.get("q"):
                    continue
                # P0-A: pre-fix durable markers have no a_event_ids; keep
                # them loadable (flush also reads it via .get()).
                pending.setdefault("a_event_ids", [])
                job_id = str(data.get("job_id") or core._qa_job_id(session_id, pending))
                attempts = int(data.get("embedding_attempts", 0) or 0)
                if (
                    attempts >= 3
                    or data.get("retryable") is False
                    or data.get("embedding_status") == "poisoned"
                ):
                    if not core._revive_structural_marker(p, data):
                        logger.warning(
                            "QA embedding marker quarantined: %s class=%s",
                            p.name,
                            data.get("error_class"),
                        )
                        continue
                retry_at = data.get("embedding_next_retry_at")
                if retry_at is not None and float(retry_at) > time.time():
                    continue
                if job_id in seen:
                    continue
                seen.add(job_id)
                # directly put into queue if accepting
                if getattr(core, "_core_fenced", False) or not getattr(
                    core, "_core_accepting", True
                ):
                    continue
                # ensure worker exists
                q = getattr(core, "_flush_queue", None)
                if q is None:
                    q = queue.Queue()
                    core._flush_queue = q
                try:
                    q.put((session_id, pending))
                except Exception:
                    pass
                # also ensure worker running
                with core._core_lock:
                    if not getattr(core, "_core_fenced", False) and getattr(
                        core, "_core_accepting", True
                    ):
                        wk = getattr(core, "_flush_worker", None)
                        if wk is None or not wk.is_alive():
                            core._flush_worker = threading.Thread(
                                target=core._flush_worker_loop,
                                name="v3-qa-flush",
                                daemon=True,
                            )
                            core._flush_worker.start()
            except Exception as e:
                logger.warning("QA recover skip %s: %s", p.name, _safe_err(e)[:80])
    except Exception:
        pass


def spill_all_pending_qa_to_durable(core: Any) -> list[Any]:
    """Spill all in-memory and queued pending QA items to durable markers."""
    items: list[Any] = []
    try:
        contexts = getattr(core, "_session_contexts", None)
        if isinstance(contexts, dict):
            with core._qa_lock:
                for sid, ctx in list(contexts.items()):
                    for _slot, pend in core._iter_context_pendings(ctx):
                        if pend and pend.get("q"):
                            items.append((sid, ctx, pend))
        else:
            pending_dict = getattr(core, "_pending_qa", {})
            items = [
                (sid, None, pending)
                for sid, pending in list(pending_dict.items())
                if pending and pending.get("q")
            ]
    except Exception:
        return items
    try:
        for sid, _ctx, pending in items:
            try:
                core._persist_qa_pending(sid, pending)
            except Exception:
                pass
        # also spill any already-queued items that may not have durable yet
        q = getattr(core, "_flush_queue", None)
        if q is not None:
            try:
                with q.mutex:
                    queued = list(q.queue)
                for sess, pend in queued:
                    try:
                        core._persist_qa_pending(sess, pend)
                    except Exception:
                        pass
            except Exception:
                pass
    except Exception:
        pass
    return items
