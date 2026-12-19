# -*- coding: utf-8 -*-
"""v3core.derived_dependency — Versioned dependency manifests and staleness checks.

Zero-DDL, pure-Python + bounded-PG sidecar for file-backed derived artifacts
(``identity_block.md``, ``situation_overview.md``, ``y_*.md``).

Reads ``derived_context_deps.json`` strictly read-only when checking freshness;
writes occur atomically ONLY after validated generation or rebuild scheduling.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4
from typing import Any

logger = logging.getLogger("v3core.derived_dependency")

DEPS_MANIFEST_FILENAME = "derived_context_deps.json"
_RETIREMENT_KINDS = ("retired", "inactive", "unsupported", "missing")


@dataclass(frozen=True)
class ArtifactFreshness:
    """Freshness and rebuild status for one derived file artifact."""

    artifact: str
    stale: bool
    rebuild_needed: bool
    reasons: tuple[str, ...] = ()
    degraded: bool = False
    degraded_reason: str = ""


def content_sha256(text: str) -> str:
    """Return SHA-256 hex digest of normalized (stripped) UTF-8 text."""
    return hashlib.sha256((text or "").strip().encode("utf-8", errors="replace")).hexdigest()


def _parse_utc(value: Any) -> datetime | None:
    """Parse a datetime or ISO string into a UTC-aware datetime, or None."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError:
            return None
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    return None


def _table_installed(cur: Any, table_name: str) -> bool:
    """Check exact table existence via ``to_regclass`` (immune to fake broad matches)."""
    cur.execute("SELECT to_regclass(%s)::text", (f"public.{table_name}",))
    row = cur.fetchone()
    return bool(row and row[0] in (table_name, f"public.{table_name}"))


def read_pg_invalidation_watermark(cur: Any) -> tuple[int, str]:
    """Return ``(count, max_created_at_utc_iso)`` from ``derived_memory_invalidations``."""
    if not _table_installed(cur, "derived_memory_invalidations"):
        return 0, ""
    cur.execute(
        "SELECT COUNT(*), MAX(created_at) FROM public.derived_memory_invalidations"
    )
    row = cur.fetchone()
    if not row:
        return 0, ""
    cnt = int(row[0] or 0)
    max_dt = _parse_utc(row[1])
    return cnt, (max_dt.isoformat() if max_dt is not None else "")


def read_pg_max_revision_id(cur: Any) -> int:
    """Return ``COALESCE(MAX(revision_id), 0)`` from ``yin_topic_revisions``."""
    from . import yin_revisions

    if not yin_revisions.installed(cur):
        return 0
    cur.execute("SELECT COALESCE(MAX(revision_id), 0) FROM public.yin_topic_revisions")
    row = cur.fetchone()
    return int(row[0] or 0) if row else 0


def read_dependency_manifest(base_path: Path) -> dict[str, Any]:
    """Strictly read-only load of ``derived_context_deps.json``."""
    manifest_path = Path(base_path) / DEPS_MANIFEST_FILENAME
    try:
        if not manifest_path.exists():
            return {}
        raw = manifest_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_manifest_atomic(base_path: Path, data: dict[str, Any]) -> None:
    """Atomically write ``derived_context_deps.json`` under ``base_path``."""
    target_dir = Path(base_path)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / DEPS_MANIFEST_FILENAME
    payload = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target_dir, delete=False
    ) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.close()
            os.replace(tmp_path, target_path)
        finally:
            tmp_path.unlink(missing_ok=True)


@contextmanager
def _update_manifest(base_path: Path):
    # The E1 host, correction writer and front-door reader can all live in
    # different processes sharing one state directory. Atomic replace alone
    # prevents torn JSON, not lost concurrent read/modify/write updates.
    from .topic_v2 import _state_dir_file_lock

    with _state_dir_file_lock(Path(base_path), timeout=0.15, filename=".derived_context.lock"):
        data = read_dependency_manifest(base_path)
        yield data


def record_artifact_dependency(
    base_path: Path,
    artifact_key: str,
    *,
    content: str,
    yin_version: str = "",
    cited_revision_ids: Sequence[int] = (),
    revision_guards: dict[str, dict[str, Any]] | None = None,
    topic_ids: Sequence[str] = (),
    max_revision_id: int = 0,
    invalidation_count: int = 0,
    latest_invalidation_at: str = "",
    generated_at: str = "",
) -> None:
    """Record dependency metadata without acknowledging any rebuild request."""
    clean_cites = sorted({int(r) for r in cited_revision_ids if int(r) > 0})
    clean_topics = sorted({str(t).strip() for t in topic_ids if str(t or "").strip()})
    artifact = {
        "artifact_sha256": content_sha256(content),
        "yin_version": str(yin_version or ""),
        "cited_revision_ids": clean_cites,
        "revision_guards": dict(revision_guards or {}),
        "topic_ids": clean_topics,
        "max_revision_id": int(max_revision_id or 0),
        "invalidation_count": int(invalidation_count or 0),
        "latest_invalidation_at": str(latest_invalidation_at or ""),
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
    }
    with _update_manifest(base_path) as data:
        artifacts = data.get("artifacts")
        if not isinstance(artifacts, dict):
            artifacts = {}
            data["artifacts"] = artifacts
        artifacts[artifact_key] = artifact
        _write_manifest_atomic(base_path, data)


def request_derived_rebuild(
    base_path: Path,
    *,
    reason: str,
    artifacts: Sequence[str] = ("yin", "identity_block", "situation_overview"),
    topic_id: str = "",
    coalesce: bool = False,
) -> bool:
    """Durably enqueue. Return False if an existing request covers a read-triggered wake."""
    if coalesce and has_pending_derived_rebuild(base_path) is not None:
        return False  # the common stale-read path only pays for a manifest read
    with _update_manifest(base_path) as data:
        prior = data.get("pending_rebuild")
        if coalesce and isinstance(prior, dict):
            return False
        data["pending_rebuild"] = {
            "request_id": uuid4().hex,
            "requested_at": datetime.now(timezone.utc).isoformat(),
            "reason": str(reason or "invalidation")[:200],
            "artifacts": list(artifacts),
            "topic_id": str(topic_id or ""),
        }
        # New evidence is not permission to bypass a failed-attempt cooldown.
        if isinstance(prior, dict):
            for key in ("last_attempt_at", "attempt_count"):
                if key in prior:
                    data["pending_rebuild"][key] = prior[key]
        _write_manifest_atomic(base_path, data)
        return True


def rebuild_request_token(request: dict[str, Any] | None) -> str:
    if not request:
        return ""
    return str(request.get("request_id") or request.get("requested_at") or "")


def clear_pending_derived_rebuild(
    base_path: Path, *, rebuilt_version: str = "", expected_request: str | None = None,
) -> bool:
    """Acknowledge only the generation observed before its inputs were read."""
    if not (Path(base_path) / DEPS_MANIFEST_FILENAME).is_file():
        return False
    with _update_manifest(base_path) as data:
        pending = data.get("pending_rebuild")
        if not isinstance(pending, dict):
            return False
        if expected_request is not None and rebuild_request_token(pending) != expected_request:
            return False
        data.pop("pending_rebuild", None)
        if rebuilt_version:
            data["last_rebuilt_version"] = str(rebuilt_version)
        _write_manifest_atomic(base_path, data)
        return True


def mark_derived_rebuild_attempt(
    base_path: Path, expected_request: str, *, now: datetime,
    cooldown_seconds: float, max_backoff_seconds: float,
) -> bool:
    """Record the attempt under E1's single-flight lock before model I/O."""
    with _update_manifest(base_path) as data:
        pending = data.get("pending_rebuild")
        if not isinstance(pending, dict) or rebuild_request_token(pending) != expected_request:
            return False
        prior_attempt = _parse_utc(pending.get("last_attempt_at"))
        attempts = min(10, max(0, int(pending.get("attempt_count") or 0)))
        delay = min(max_backoff_seconds, cooldown_seconds * 2 ** max(0, attempts - 1))
        if prior_attempt is not None and (now - prior_attempt).total_seconds() < delay:
            return False
        pending["last_attempt_at"] = now.isoformat()
        pending["attempt_count"] = min(10, attempts + 1)
        _write_manifest_atomic(base_path, data)
        return True


def has_pending_derived_rebuild(
    base_path: Path, *, last_run: datetime | None = None,
) -> dict[str, Any] | None:
    """Read an unacknowledged generation; a partial E1 run may advance lastE1Run."""
    data = read_dependency_manifest(base_path)
    pending = data.get("pending_rebuild") if isinstance(data, dict) else None
    if not isinstance(pending, dict):
        return None
    if not pending.get("request_id") and last_run is not None:
        last_utc = _parse_utc(last_run)
        req_utc = _parse_utc(pending.get("requested_at"))
        if last_utc is not None and req_utc is not None and req_utc <= last_utc:
            return None
    return pending


def check_artifact_freshness(
    pg: Any,
    base_path: Path,
    artifact_key: str,
    *,
    content_sha256_hex: str = "",
    file_mtime: float | None = None,
) -> ArtifactFreshness:
    """Check whether a file-backed derived artifact is stale relative to PG state.

    Strictly read-only on disk. Fails OPEN on PG read errors with
    ``degraded=True`` and a ``suppression_degraded=True`` WARNING log.
    """
    if pg is None:
        return ArtifactFreshness(artifact_key, stale=False, rebuild_needed=False)

    manifest = read_dependency_manifest(base_path)
    artifacts = manifest.get("artifacts") if isinstance(manifest, dict) else None
    entry: dict[str, Any] | None = None
    if isinstance(artifacts, dict):
        cand = artifacts.get(artifact_key)
        if isinstance(cand, dict):
            if content_sha256_hex and cand.get("artifact_sha256") != content_sha256_hex:
                entry = None
            else:
                entry = cand

    from . import derived_invalidation as _di
    from . import yin_revisions

    reasons: list[str] = []
    try:
        with _di._lease(pg) as conn:
            cur = conn.cursor()
            has_rev = yin_revisions.installed(cur)
            has_inv = _table_installed(cur, "derived_memory_invalidations")

            if entry is not None:
                raw_guards = entry.get("revision_guards")
                guards = raw_guards if isinstance(raw_guards, dict) else {}
                cited_ids = [
                    int(x) for x in (entry.get("cited_revision_ids") or ())
                    if isinstance(x, (int, str)) and str(x).isdigit() and int(x) > 0
                ]
                if has_rev and (guards or cited_ids):
                    guard_map: dict[tuple[str, str], tuple[int, str]] = {}
                    covered_rev_ids: set[int] = set()
                    for k, meta in guards.items():
                        if not isinstance(k, str) or "|" not in k or not isinstance(meta, dict):
                            continue
                        tid, _, cid = k.partition("|")
                        try:
                            rid = int(meta.get("revision_id") or 0)
                        except (TypeError, ValueError):
                            rid = 0
                        fp = str(meta.get("fingerprint") or "")
                        if tid and cid and rid > 0 and fp:
                            guard_map[(tid, cid)] = (rid, fp)
                            covered_rev_ids.add(rid)

                    uncovered_cites = [r for r in cited_ids if r not in covered_rev_ids]
                    if uncovered_cites:
                        cur.execute(
                            "SELECT revision_id, topic_id, claim_id, fingerprint "
                            "FROM public.yin_topic_revisions WHERE revision_id = ANY(%s)",
                            (uncovered_cites,),
                        )
                        found_rows = cur.fetchall() or []
                        found_ids = {int(r[0]) for r in found_rows if r and r[0] is not None}
                        if any(r not in found_ids for r in uncovered_cites):
                            reasons.append("cited_revision_invalidated")
                        for rid, tid, cid, fp in found_rows:
                            guard_map.setdefault((str(tid), str(cid)), (int(rid), str(fp)))

                    if guard_map:
                        guard_topics = sorted({tid for tid, _ in guard_map})
                        heads = yin_revisions._heads(cur, guard_topics)
                        live = yin_revisions._snapshot(cur, guard_topics, existing=set(guard_map))
                        for key, (rid, fp) in guard_map.items():
                            src = live.get(key, yin_revisions.Source("missing"))
                            if heads.get(key) != (rid, fp) or src.status != "active" or src.fingerprint != fp:
                                tag = "revision_superseded" if key in {
                                    tuple(k.partition("|")[0::2]) for k in guards
                                } else "cited_revision_invalidated"
                                reasons.append(tag)
                                break

                topic_ids = sorted({str(t).strip() for t in (entry.get("topic_ids") or ()) if str(t or "").strip()})
                max_rev_id = int(entry.get("max_revision_id") or 0)
                if topic_ids:
                    if has_inv:
                        cur.execute(
                            "SELECT 1 FROM public.derived_memory_invalidations "
                            "WHERE derived_kind = 'topic' AND derived_id = ANY(%s) LIMIT 1",
                            (topic_ids,),
                        )
                        if cur.fetchone() is not None:
                            reasons.append("tracked_topic_invalidated")
                    if _table_installed(cur, "topics"):
                        cur.execute(
                            "SELECT 1 FROM public.topics "
                            "WHERE topic_id = ANY(%s) AND status <> 'active' LIMIT 1",
                            (topic_ids,),
                        )
                        if cur.fetchone() is not None:
                            reasons.append("tracked_topic_inactive")
                    if has_rev:
                        cur.execute(
                            "SELECT 1 FROM public.yin_topic_revisions "
                            "WHERE topic_id = ANY(%s) AND revision_id > %s "
                            "AND revision_kind = ANY(%s) LIMIT 1",
                            (topic_ids, max_rev_id, list(_RETIREMENT_KINDS)),
                        )
                        if cur.fetchone() is not None:
                            reasons.append("tracked_topic_claim_retired")

                if has_rev:
                    cur.execute(
                        "SELECT 1 FROM public.yin_topic_revisions "
                        "WHERE consumed_version IS NULL AND revision_kind = ANY(%s) "
                        "AND revision_id > %s LIMIT 1",
                        (list(_RETIREMENT_KINDS), max_rev_id),
                    )
                    if cur.fetchone() is not None:
                        reasons.append("pending_retirement_after_build")

                if has_inv:
                    cnt, max_ts = read_pg_invalidation_watermark(cur)
                    rec_cnt = int(entry.get("invalidation_count") or 0)
                    max_ts_dt = _parse_utc(max_ts)
                    rec_ref_dt = _parse_utc(entry.get("latest_invalidation_at")) or _parse_utc(entry.get("generated_at"))
                    if cnt > rec_cnt or (
                        max_ts_dt is not None and (rec_ref_dt is None or max_ts_dt > rec_ref_dt)
                    ):
                        reasons.append("invalidation_after_build")
            else:
                file_dt = (
                    datetime.fromtimestamp(float(file_mtime), tz=timezone.utc)
                    if file_mtime is not None
                    else None
                )
                if has_rev:
                    cur.execute(
                        "SELECT MAX(recorded_at) FROM public.yin_topic_revisions "
                        "WHERE consumed_version IS NULL AND revision_kind = ANY(%s)",
                        (list(_RETIREMENT_KINDS),),
                    )
                    rrow = cur.fetchone()
                    max_ret_dt = _parse_utc(rrow[0]) if rrow else None
                    if max_ret_dt is not None and (file_dt is None or max_ret_dt > file_dt):
                        reasons.append("legacy_predates_pending_retirement")
                if has_inv:
                    cur.execute(
                        "SELECT MAX(created_at) FROM public.derived_memory_invalidations"
                    )
                    irow = cur.fetchone()
                    max_inv_dt = _parse_utc(irow[0]) if irow else None
                    if max_inv_dt is not None and (file_dt is None or max_inv_dt > file_dt):
                        reasons.append("legacy_predates_invalidation")
    except Exception as exc:
        reason_str = f"{type(exc).__name__}: {exc}"[:200]
        logger.warning(
            "M03 suppression_degraded=True (derived_dependency %s): %s — "
            "artifact freshness CANNOT be determined; failing OPEN",
            artifact_key,
            reason_str,
        )
        return ArtifactFreshness(
            artifact_key,
            stale=False,
            rebuild_needed=False,
            degraded=True,
            degraded_reason=reason_str,
        )

    deduped = tuple(dict.fromkeys(reasons))
    return ArtifactFreshness(
        artifact_key,
        stale=bool(deduped),
        rebuild_needed=bool(deduped),
        reasons=deduped,
    )


__all__ = [
    "DEPS_MANIFEST_FILENAME",
    "ArtifactFreshness",
    "content_sha256",
    "read_pg_invalidation_watermark",
    "read_pg_max_revision_id",
    "read_dependency_manifest",
    "record_artifact_dependency",
    "request_derived_rebuild",
    "rebuild_request_token",
    "mark_derived_rebuild_attempt",
    "clear_pending_derived_rebuild",
    "has_pending_derived_rebuild",
    "check_artifact_freshness",
]
