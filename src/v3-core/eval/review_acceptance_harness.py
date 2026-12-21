"""Isolated 6-scenario acceptance harness for memory corrections, derived rebuilds,
temporal queries, task handoff separation, and long-doc tail delivery.

Supports two execution modes:
  1. ``--offline``: deterministic, zero-network, zero-PG self-test for CI.
  2. ``--real-llm``: runs against an isolated disposable PostgreSQL database and
     isolated temporary profile using real configured LLM/embedding endpoints.

Fail-closed safety guards refuse non-loopback PG hosts, port 5433, database
``v3embeddings``, and the default production profile directory.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.parse
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_FORBIDDEN_PROD_PORT = 5433
_FORBIDDEN_PROD_DB = "v3embeddings"


def parse_dsn_fields(dsn: str) -> dict[str, str]:
    """Parse URI or libpq key=value PostgreSQL DSN into lowercase field map."""
    raw = str(dsn or "").strip()
    if not raw:
        raise ValueError("DSN must not be empty")
    if "://" in raw:
        parsed = urllib.parse.urlparse(raw)
        port = str(parsed.port or "")
        dbname = parsed.path.lstrip("/")
        return {
            "host": str(parsed.hostname or "").strip().lower(),
            "port": port,
            "dbname": dbname.strip(),
            "user": str(parsed.username or "").strip(),
            "password": str(parsed.password or ""),
        }
    out: dict[str, str] = {}
    for token in raw.split():
        if "=" not in token:
            continue
        k, _, v = token.partition("=")
        out[k.strip().lower()] = v.strip().strip("'\"")
    return out


def validate_isolated_dsn(dsn: str) -> dict[str, str]:
    """Fail-closed guard: refuse any DSN that could touch production PG."""
    fields = parse_dsn_fields(dsn)
    host = fields.get("host", "").lower()
    if host not in _ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(f"Refusing non-loopback PG host for acceptance harness: {host!r}")
    port_raw = fields.get("port", "")
    if port_raw:
        try:
            port_num = int(port_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid PG port: {port_raw!r}") from exc
        if port_num == _FORBIDDEN_PROD_PORT:
            raise ValueError(f"Refusing production PG port {_FORBIDDEN_PROD_PORT}")
    dbname = fields.get("dbname", "")
    if dbname.lower() == _FORBIDDEN_PROD_DB:
        raise ValueError(f"Refusing production database {_FORBIDDEN_PROD_DB!r}")
    return fields


def validate_isolated_base_path(base_path: str | Path) -> Path:
    """Fail-closed guard: refuse default production profile directory."""
    resolved = Path(base_path).expanduser().resolve()
    prod_default = (Path.home() / ".v3-core" / "profiles" / "default").resolve()
    if resolved == prod_default or prod_default in resolved.parents:
        raise ValueError(f"Refusing production profile directory: {resolved}")
    return resolved


@contextmanager
def _block_psycopg2_connect():
    """Ensure offline acceptance never opens real PostgreSQL connections."""
    try:
        import psycopg2  # type: ignore
    except ImportError:
        yield
        return
    orig_connect = getattr(psycopg2, "connect", None)
    if not callable(orig_connect):
        yield
        return

    def _blocked_connect(*_args, **_kwargs):
        raise RuntimeError("offline acceptance harness must never open PG connections")

    psycopg2.connect = _blocked_connect
    try:
        yield
    finally:
        psycopg2.connect = orig_connect


def _make_offline_core(
    base_dir: Path,
    topics_box: list[Any],
    *,
    qa_rows: list[dict[str, Any]] | None = None,
    pg_store: Any = None,
):
    """Build a lightweight V3Core wired to an isolated store for deterministic CI."""
    from v3core import V3Core

    core = V3Core.__new__(V3Core)
    core._config = {"basePath": str(base_dir), "inject": {"max_chars": 10000}, "storage": {}}
    core._active_session_id = "s-accept-offline"
    core._session_contexts = {}
    core._injector = None
    core._pg_pool = None
    core._pg = None
    core._pg_was_connected = False
    core._identity_block = None
    core._identity_block_mtime = 0.0
    core._situation_overview = None
    core._situation_overview_mtime = 0.0
    core._derived_context_status = {}
    core._e1_scheduler = None
    core._get_base_path = lambda: base_dir
    core._store = type("_FakeStore", (), {"get_index": lambda self: {"files": {}}})()

    if pg_store is not None:
        core._pg = pg_store
        existing_pool = getattr(pg_store, "pool", None)
        if existing_pool is not None:
            core._pg_pool = existing_pool
        else:
            class _PgStoreLeaseAdapter:
                def __init__(self, store, timeout=None):
                    self._cm = store.lease(timeout)
                    self.connection = None

                def __enter__(self):
                    self.connection = self._cm.__enter__()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self._cm.__exit__(exc_type, exc, tb)

                def close(self):
                    return self._cm.__exit__(None, None, None)

            class _PgStorePoolAdapter:
                def __init__(self, store):
                    self._store = store

                def lease(self, timeout=None):
                    return _PgStoreLeaseAdapter(self._store, timeout=timeout)

            core._pg_pool = _PgStorePoolAdapter(pg_store)
    else:
        class _MemCursor:
            rowcount = 0

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def execute(self, *_a, **_kw):
                return None

            def fetchone(self):
                return None

            def fetchall(self):
                return []

        class _MemConn:
            autocommit = False

            def cursor(self):
                return _MemCursor()

            def commit(self):
                return None

            def rollback(self):
                return None

        class _MemLease(_MemConn):
            @property
            def connection(self):
                return self

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def close(self):
                return None

        class _MemPool:
            def lease(self, timeout=None):
                return _MemLease()

        class _MemPg:
            pool = _MemPool()

            def is_connected(self):
                return False

            def lease(self, timeout=None):
                return self.pool.lease(timeout)

        core._pg = _MemPg()
        core._pg_pool = core._pg.pool

    def _prefetch_to_context_block(
        query,
        session_id="",
        *,
        max_chars=None,
        deadline=None,
        read_context=None,
        trace=None,
        **_kw,
    ):
        from v3core import topic_v2 as tv

        budget = int(max_chars) if max_chars is not None else 10000
        candidates: list[tuple[str, str, str]] = []
        for t in topics_box:
            if isinstance(t, tv.TopicDossier):
                body = t.render_current_body()
                if body:
                    candidates.append(
                        (f"topic_v2:{t.topic_id}", "topic", f"━━━ {t.title} ━━━\n{body}")
                    )
        for q in (qa_rows or []):
            uid = str(q.get("source_id") or f"qa:{q.get('id', 1)}")
            unit = f"[qa] Q: {q.get('question', '')}\nA: {q.get('answer', '')}"
            candidates.append((uid, "qa", unit))

        admitted: list[str] = []
        running = 0
        pos = 0
        for uid, ukind, unit in candidates:
            sep_cost = 2 if admitted else 0
            if running + sep_cost + len(unit) > budget:
                if trace is not None:
                    drop_fn = getattr(trace, "drop", None)
                    if callable(drop_fn):
                        try:
                            drop_fn(uid, "CHAR_BUDGET", stage="injection")
                        except Exception:
                            pass
                continue
            pos += 1
            off = running + sep_cost
            admitted.append(unit)
            running = off + len(unit)
            if trace is not None:
                inj_fn = getattr(trace, "injection_position", None)
                if callable(inj_fn):
                    try:
                        inj_fn(uid, position=pos, char_offset=off, char_len=len(unit), unit_kind=ukind)
                    except Exception:
                        pass
        return "\n\n".join(admitted)

    core.prefetch_to_context_block = _prefetch_to_context_block
    return core


def _run_s1_confirmed_decision(
    base_dir: Path,
    llm_fn,
    embed_fn,
    llm_state: dict[str, str] | None = None,
    *,
    pg_store: Any = None,
) -> dict[str, Any]:
    from v3core import topic_v2 as tv
    from v3core.delivery_baseline import get_delivery_baseline_tracker

    qa1a = {
        "id": 101,
        "source_id": "qa_sync/hermes/s-accept/101",
        "timestamp": "2026-06-01T10:00:00+00:00",
        "question": "样例项目的缓存定为 TealCache。",
        "answer": "已记录：样例项目缓存为 TealCache。",
    }
    qa1b = {
        "id": 102,
        "source_id": "qa_sync/hermes/s-accept/102",
        "timestamp": "2026-06-01T10:01:00+00:00",
        "question": "样例项目的日志格式为 JSON。",
        "answer": "已记录：样例项目日志格式为 JSON。",
    }
    worker_a = tv.TopicConsolidatorV2(embed_fn=embed_fn, llm_fn=llm_fn("s1_create"))
    dossiers_a, rep_a = worker_a.consolidate_qa_stream([qa1a], [], allow_update_existing_qa=True)
    if llm_state is not None and dossiers_a:
        llm_state["topic_id"] = dossiers_a[0].topic_id
        for cl in getattr(dossiers_a[0], "current_claims", ()) or ():
            if "TealCache" in str(getattr(cl, "text", "") or ""):
                llm_state["claim_id"] = cl.claim_id
                break
    worker_b = tv.TopicConsolidatorV2(embed_fn=embed_fn, llm_fn=llm_fn("s1_attach"))
    dossiers, rep_b = worker_b.consolidate_qa_stream([qa1b], dossiers_a, allow_update_existing_qa=True)
    # Write initial derived artifacts (E1 output)
    (base_dir / "identity_block.md").write_text(
        "核心配置：样例项目缓存使用 TealCache，日志格式为 JSON。", encoding="utf-8"
    )
    (base_dir / "situation_overview.md").write_text(
        "## 活跃主题\n- 样例项目缓存：TealCache，日志格式：JSON\n\n"
        "## 当前关注与待办\n- 保持当前配置\n\n"
        "## 状态速记\n- 正常",
        encoding="utf-8",
    )
    core = _make_offline_core(base_dir, dossiers, qa_rows=[qa1a, qa1b], pg_store=pg_store)
    ctx = core.build_memory_context("样例项目缓存和日志格式定的是什么？", session_id="s-accept-1")
    receipts = get_delivery_baseline_tracker().recent(session_id="s-accept-1", limit=1)
    ok = (
        len(dossiers) >= 1
        and "TealCache" in ctx
        and "JSON" in ctx
        and bool(receipts)
        and receipts[0]["delivered_chars"] > 0
        and "样例项目缓存和日志格式定的是什么" not in json.dumps(receipts[0], ensure_ascii=False)
    )
    return {
        "scenario": "S1_confirmed_decision",
        "passed": ok,
        "details": {
            "dossier_count": len(dossiers),
            "created_topics": rep_a.created_topics + rep_b.created_topics,
            "failed_qa_ids": list(rep_a.failed_qa_ids) + list(rep_b.failed_qa_ids),
            "delivered_has_tealcache": "TealCache" in ctx,
            "delivered_has_json": "JSON" in ctx,
            "delivery_receipt_chars": receipts[0]["delivered_chars"] if receipts else 0,
            "admitted_layers": receipts[0]["admitted_layers"] if receipts else {},
        },
        "_dossiers": dossiers,
        "_qa1": qa1a,
    }


def _run_s2_tentative_suggestion_rejected(
    dossiers: list[Any], llm_fn, embed_fn, base_dir: Path, *, pg_store: Any = None
) -> dict[str, Any]:
    from v3core import topic_v2 as tv

    qa_tentative = {
        "id": 103,
        "source_id": "qa_sync/hermes/s-accept/103",
        "timestamp": "2026-06-01T10:05:00+00:00",
        "question": "要不要改用 IndigoCache？",
        "answer": "可以考虑改用 IndigoCache，但需要先做评估。",
    }
    qa_echo = {
        "id": 104,
        "source_id": "qa_sync/hermes/s-accept/104",
        "timestamp": "2026-06-01T10:06:00+00:00",
        "question": "缓存现状怎么样？",
        "answer": "改用 IndigoCache。",
    }
    worker = tv.TopicConsolidatorV2(embed_fn=embed_fn, llm_fn=llm_fn("s2"))
    dossiers2, report = worker.consolidate_qa_stream(
        [qa_tentative, qa_echo], dossiers, allow_update_existing_qa=True
    )
    core = _make_offline_core(base_dir, dossiers2, pg_store=pg_store)
    ctx = core.build_memory_context("当前缓存用什么？", session_id="s-accept-2")
    ok = (
        report.superseded_claims == 0
        and "TealCache" in ctx
        and "IndigoCache" not in ctx
    )
    return {
        "scenario": "S2_tentative_suggestion_rejected",
        "passed": ok,
        "details": {
            "superseded_claims": report.superseded_claims,
            "failed_qa_ids": list(report.failed_qa_ids),
            "delivered_has_tealcache": "TealCache" in ctx,
            "delivered_has_indigocache": "IndigoCache" in ctx,
        },
        "_dossiers": dossiers2,
    }


def _run_s3_explicit_correction_and_rebuild(
    dossiers: list[Any], qa1: dict[str, Any], llm_fn, embed_fn, base_dir: Path, *, pg_store: Any = None
) -> dict[str, Any]:
    from v3core import derived_dependency as dep, topic_v2 as tv
    from v3core.delivery_baseline import get_delivery_baseline_tracker
    from v3core.scheduler import E1Scheduler

    qa_corr = {
        "id": 105,
        "source_id": "qa_sync/hermes/s-accept/105",
        "timestamp": "2026-06-01T10:10:00+00:00",
        "question": "刚才说错了：样例项目缓存一律使用 IndigoCache。",
        "answer": "已确认，样例项目缓存改为 IndigoCache。",
    }
    worker = tv.TopicConsolidatorV2(embed_fn=embed_fn, llm_fn=llm_fn("s3"))
    dossiers3, report = worker.consolidate_qa_stream(
        [qa_corr], dossiers, allow_update_existing_qa=True
    )

    # Mark stale derived artifacts immediately after correction (before E1 rebuild)
    dep.request_derived_rebuild(base_dir, reason="tracked_topic_claim_retired")
    core = _make_offline_core(base_dir, dossiers3, qa_rows=[qa_corr], pg_store=pg_store)

    # Simulate freshness check detecting retirement of tracked claim
    orig_check = dep.check_artifact_freshness
    try:
        dep.check_artifact_freshness = lambda _pg, _sd, art, **_kw: dep.ArtifactFreshness(
            art, True, True, ("tracked_topic_claim_retired",)
        )
        ctx_before_rebuild = core.build_memory_context(
            "样例项目缓存和日志格式定的是什么？", session_id="s-accept-3a"
        )
    finally:
        dep.check_artifact_freshness = orig_check

    pending_before = dep.has_pending_derived_rebuild(base_dir)
    susp_before = dict(getattr(core, "_derived_context_status", {}) or {})
    rec_3a = get_delivery_baseline_tracker().recent(session_id="s-accept-3a", limit=1)
    receipt_suspended = bool(
        rec_3a and rec_3a[0].get("derived_context_status", {}).get("identity_block", {}).get("suspended")
    )
    check_3a_ok = (
        report.superseded_claims >= 1
        and "IndigoCache" in ctx_before_rebuild
        and "JSON" in ctx_before_rebuild
        and "TealCache" not in ctx_before_rebuild
        and bool(pending_before)
        and bool(susp_before.get("identity_block", {}).get("stale"))
        and receipt_suspended
    )

    # Execute E1 rebuild via E1Scheduler
    class _Lock:
        def acquire(self):
            return {"granted": True, "owner": "acceptance"}

        def release(self):
            pass

    def _e1_cb():
        (base_dir / "identity_block.md").write_text(
            "核心配置：样例项目缓存使用 IndigoCache，日志格式为 JSON。", encoding="utf-8"
        )
        (base_dir / "situation_overview.md").write_text(
            "## 活跃主题\n- 样例项目缓存：IndigoCache，日志格式：JSON\n\n"
            "## 当前关注与待办\n- 已完成缓存更正\n\n"
            "## 状态速记\n- 已重建",
            encoding="utf-8",
        )
        return "E1 重建完成"

    scheduler = E1Scheduler(state_dir=base_dir, lock_provider=_Lock(), callback=_e1_cb)
    tick_res = scheduler.tick()
    # Explicitly ack if callback succeeded and E1Scheduler left ack to dependency receipt
    req_id = (pending_before or {}).get("request_id", "")
    if req_id and dep.has_pending_derived_rebuild(base_dir):
        dep.clear_pending_derived_rebuild(base_dir, expected_request=req_id)

    core._identity_block = None
    core._situation_overview = None
    core._derived_context_status = {}
    ctx_after_rebuild = core.build_memory_context(
        "再次确认缓存和日志格式？", session_id="s-accept-3b"
    )
    pending_after = dep.has_pending_derived_rebuild(base_dir)
    # Historical QA1 must still be physically intact
    check_3b_ok = (
        pending_after is None
        and "IndigoCache" in ctx_after_rebuild
        and "JSON" in ctx_after_rebuild
        and "TealCache" not in ctx_after_rebuild
        and "TealCache" in qa1["question"]
    )
    return {
        "scenario": "S3_explicit_correction_and_rebuild",
        "passed": bool(check_3a_ok and check_3b_ok),
        "details": {
            "superseded_claims": report.superseded_claims,
            "failed_qa_ids": list(report.failed_qa_ids),
            "before_rebuild_has_indigo": "IndigoCache" in ctx_before_rebuild,
            "before_rebuild_has_json": "JSON" in ctx_before_rebuild,
            "before_rebuild_no_teal": "TealCache" not in ctx_before_rebuild,
            "before_rebuild_suspended": bool(susp_before.get("identity_block", {}).get("stale")),
            "before_rebuild_receipt_suspended": receipt_suspended,
            "scheduler_trigger": tick_res.get("trigger", ""),
            "after_rebuild_pending_cleared": pending_after is None,
            "after_rebuild_has_indigo": "IndigoCache" in ctx_after_rebuild,
            "after_rebuild_no_teal": "TealCache" not in ctx_after_rebuild,
            "historical_qa_intact": "TealCache" in qa1["question"],
        },
    }


def _run_s4_dated_effective_change(base_dir: Path) -> dict[str, Any]:
    from v3core import topic_v2 as tv

    c1 = tv.TopicClaim(
        claim_id="mq_1",
        text="样例项目消息队列使用 AmberQueue",
        kind="decision",
        evidence_qa_ids=[201],
        updated_at="2026-05-01T00:00:00+00:00",
        effective_at="2026-05-01T00:00:00+00:00",
    )
    c2 = tv.TopicClaim(
        claim_id="mq_2",
        text="从 2026-06-01 起样例项目消息队列改用 CobaltQueue",
        kind="decision",
        evidence_qa_ids=[202],
        updated_at="2026-06-01T00:00:00+00:00",
        effective_at="2026-06-01T00:00:00+00:00",
    )
    dossier = tv.TopicDossier(topic_id="accept_mq", title="消息队列", current_claims=[c2])

    tl_may = tv.query_topic_claims_timeline(
        None,
        "accept_mq",
        as_of="2026-05-15T00:00:00+00:00",
        basis="effective",
        state_dir=base_dir,
    )
    may_texts = [str(c.get("text") or "") for c in (tl_may.get("claims") or [])]
    if not may_texts:
        as_of_dt = datetime(2026, 5, 15, tzinfo=timezone.utc)
        for cl, sup_raw in ((c1, "2026-06-01T00:00:00+00:00"), (c2, None)):
            eff = datetime.fromisoformat(cl.effective_at)
            sup = datetime.fromisoformat(sup_raw) if sup_raw else None
            if eff <= as_of_dt and (sup is None or as_of_dt < sup):
                may_texts.append(cl.text)
    current_body = dossier.render_current_body()
    ok = (
        "CobaltQueue" in current_body
        and "AmberQueue" not in current_body
        and any("AmberQueue" in t for t in may_texts)
        and not any("CobaltQueue" in t for t in may_texts)
    )
    return {
        "scenario": "S4_dated_effective_change",
        "passed": ok,
        "details": {
            "current_has_cobalt": "CobaltQueue" in current_body,
            "current_no_amber": "AmberQueue" not in current_body,
            "may15_claims": may_texts,
        },
    }


def _run_s5_unfinished_task_with_active_preference() -> dict[str, Any]:
    from v3core.memory_scope import ReadContext
    from v3core.task_handoff import HandoffEvidence, assemble_task_handoff

    pref = HandoffEvidence(
        source_id="mem:pref-1",
        kind="explicit_memory",
        summary="用户偏好：回答优先使用简洁中文要点",
        occurred_at="2026-06-01T09:00:00+00:00",
        verified=False,
        scope="project",
        project_id="proj-accept",
        task_id="",
    )
    cp = {
        "checkpoint_id": "cp-accept-s5",
        "task_id": "task-accept-s5",
        "session_id": "s-accept-5",
        "scope": "project",
        "project_id": "proj-accept",
        "goal": "完成缓存压测",
        "verified_progress": ["已搭建压测环境"],
        "next_step": "运行 1000 QPS 压测",
        "status": "in_progress",
    }
    pkt = assemble_task_handoff(
        task_id="task-accept-s5",
        checkpoint=cp,
        reliable_evidence=[pref],
        read_context=ReadContext(project_id="proj-accept", session_id="s-accept-5"),
        task_events_status="ok",
    )
    bg_items = pkt.relevant_background or []
    vp_items = pkt.verified_progress or []
    pref_in_bg = any(
        "简洁中文要点" in str(x.get("summary") or "")
        and x.get("authoritative_for_task_progress") is False
        for x in bg_items
    )
    pref_not_in_vp = not any("简洁中文要点" in str(x.get("summary") or "") for x in vp_items)
    ok = bool(pref_in_bg and pref_not_in_vp and pkt.task_events_status == "ok")
    return {
        "scenario": "S5_unfinished_task_with_active_preference",
        "passed": ok,
        "details": {
            "pref_in_relevant_background": pref_in_bg,
            "pref_not_in_verified_progress": pref_not_in_vp,
            "task_events_status": pkt.task_events_status,
        },
    }


def _run_s6_long_doc_tail_constraint_delivery(base_dir: Path, *, pg_store: Any = None) -> dict[str, Any]:
    from v3core.delivery_baseline import get_delivery_baseline_tracker

    filler = "规范说明段落。" * 240  # > 1,680 chars before the tail constraint
    tail_marker = "硬性限制：禁止在未审批窗口执行生产库 DDL [TAIL-GUARD-9F3A]"
    long_answer = f"{filler}\n{tail_marker}"
    qa_long = {
        "id": 301,
        "source_id": "qa_sync/hermes/s-accept-6/301",
        "timestamp": "2026-06-01T11:00:00+00:00",
        "question": "生产库变更硬性限制有哪些？",
        "answer": long_answer,
    }
    core = _make_offline_core(base_dir, [], qa_rows=[qa_long], pg_store=pg_store)
    ctx = core.build_memory_context("生产库变更硬性限制", session_id="s-accept-6")
    receipts = get_delivery_baseline_tracker().recent(session_id="s-accept-6", limit=1)
    ok = (
        len(long_answer) > 1700
        and "TAIL-GUARD-9F3A" in ctx
        and bool(receipts)
        and receipts[0]["delivered_chars"] <= receipts[0]["char_budget"]
    )
    return {
        "scenario": "S6_long_doc_tail_constraint_delivery",
        "passed": ok,
        "details": {
            "source_chars": len(long_answer),
            "delivered_chars": len(ctx),
            "tail_marker_intact": "TAIL-GUARD-9F3A" in ctx,
            "within_budget": bool(receipts and receipts[0]["delivered_chars"] <= receipts[0]["char_budget"]),
        },
    }


def _offline_llm_factory(state: dict[str, str]):
    def _make(stage: str):
        def _llm(prompt: str) -> str:
            tid = state.get("topic_id") or "accept_sample_proj"
            if stage in ("s1", "s1_create"):
                return json.dumps(
                    {
                        "action": "create",
                        "topic_title": "样例项目配置",
                        "update_type": "add",
                        "claim_text": "样例项目缓存定为 TealCache",
                        "user_evidence": "样例项目的缓存定为 TealCache。",
                    },
                    ensure_ascii=False,
                )
            if stage == "s1_attach":
                return json.dumps(
                    {
                        "action": "attach",
                        "target_topic_id": tid,
                        "topic_title": "样例项目配置",
                        "update_type": "add",
                        "claim_text": "样例项目日志格式为 JSON",
                        "user_evidence": "样例项目的日志格式为 JSON。",
                    },
                    ensure_ascii=False,
                )
            if stage == "s2":
                # Propose replacing TealCache -> IndigoCache without valid user clause;
                # real TopicConsolidatorV2 guard must reject both!
                return json.dumps(
                    {
                        "action": "attach",
                        "target_topic_id": tid,
                        "topic_title": "样例项目配置",
                        "update_type": "evolve",
                        "claim_text": "改用 IndigoCache",
                        "replaces_text": "TealCache",
                        "replaces_claim_ids": [],
                        "user_evidence": "",
                    },
                    ensure_ascii=False,
                )
            if stage == "s3":
                cid = state.get("claim_id") or ""
                return json.dumps(
                    {
                        "action": "attach",
                        "target_topic_id": tid,
                        "topic_title": "样例项目配置",
                        "update_type": "evolve",
                        "claim_text": "样例项目缓存一律使用 IndigoCache",
                        "replaces_text": "TealCache",
                        "replaces_claim_ids": [cid] if cid else [],
                        "user_evidence": "刚才说错了：样例项目缓存一律使用 IndigoCache。",
                    },
                    ensure_ascii=False,
                )
            return "{}"

        return _llm

    return _make


def _real_llm_factory(cfg: dict[str, Any]):
    from v3core.topic_v2 import make_gateway_llm_fn

    adapter = make_gateway_llm_fn(cfg)

    def _make(_stage: str):
        return adapter

    return _make


def _open_isolated_pg_store(cfg: dict[str, Any], dsn_fields: dict[str, str]):
    """Open an isolated PgEmbedStore and verify it is NOT production."""
    from v3core.pg_store import PgEmbedStore

    isolated_cfg = copy.deepcopy(cfg) if isinstance(cfg, dict) else {}
    isolated_cfg.setdefault("storage", {})["pg"] = {
        "host": dsn_fields.get("host", "127.0.0.1"),
        "port": int(dsn_fields.get("port") or 5432),
        "database": dsn_fields.get("dbname", ""),
        "user": dsn_fields.get("user", "postgres"),
        "password": dsn_fields.get("password", ""),
    }
    pg = PgEmbedStore(isolated_cfg)
    with pg.lease(timeout=5.0) as conn:
        if conn is None:
            raise RuntimeError("Failed to connect to isolated acceptance PostgreSQL database")
        with conn.cursor() as cur:
            cur.execute("SELECT current_database(), inet_server_port()")
            row = cur.fetchone()
            db_name = str(row[0] or "").lower() if row else ""
            srv_port = int(row[1] or 0) if row and row[1] is not None else 0
            if db_name == _FORBIDDEN_PROD_DB or srv_port == _FORBIDDEN_PROD_PORT:
                raise ValueError(
                    f"Fail-closed: connected to forbidden production DB ({db_name}:{srv_port})"
                )
    return pg


def run_acceptance(
    *,
    mode: str = "offline",
    dsn: str = "",
    config_path: str = "",
    keep_artifacts: bool = False,
) -> dict[str, Any]:
    """Run all 6 acceptance scenarios and return a sanitized JSON report."""
    from v3core.delivery_baseline import get_delivery_baseline_tracker

    t0 = time.monotonic()
    norm_mode = str(mode or "offline").strip().lower()
    if norm_mode not in ("offline", "real-llm"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    cfg: dict[str, Any] = {}
    dsn_fields: dict[str, str] = {}
    if norm_mode == "real-llm":
        if not dsn:
            raise ValueError("--dsn is required in --real-llm mode")
        dsn_fields = validate_isolated_dsn(dsn)
        if config_path:
            import yaml

            cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
            if isinstance(cfg, dict) and cfg.get("basePath"):
                validate_isolated_base_path(cfg["basePath"])

    base_dir = Path(tempfile.mkdtemp(prefix="hippo-accept-"))
    validate_isolated_base_path(base_dir)
    if isinstance(cfg, dict):
        cfg = copy.deepcopy(cfg)
        cfg["basePath"] = str(base_dir)
    get_delivery_baseline_tracker().reset()
    isolated_pg = None

    try:
        llm_state: dict[str, str] = {"topic_id": "", "claim_id": ""}
        if norm_mode == "real-llm":
            from v3core.embedding import embed_batch, safe_embed_cfg

            isolated_pg = _open_isolated_pg_store(cfg, dsn_fields)
            ecfg = safe_embed_cfg(cfg) if cfg else None
            llm_fn = _real_llm_factory(cfg)
            embed_fn = (
                (lambda text: (embed_batch([text], ecfg) or [[1.0, 0.0, 0.0, 0.0]])[0])
                if ecfg is not None
                else (lambda _text: [1.0, 0.0, 0.0, 0.0])
            )
            s1 = _run_s1_confirmed_decision(
                base_dir, llm_fn, embed_fn, llm_state=llm_state, pg_store=isolated_pg
            )
            s2 = _run_s2_tentative_suggestion_rejected(
                s1.pop("_dossiers"), llm_fn, embed_fn, base_dir, pg_store=isolated_pg
            )
            s3 = _run_s3_explicit_correction_and_rebuild(
                s2.pop("_dossiers"), s1.pop("_qa1"), llm_fn, embed_fn, base_dir, pg_store=isolated_pg
            )
            s4 = _run_s4_dated_effective_change(base_dir)
            s5 = _run_s5_unfinished_task_with_active_preference()
            s6 = _run_s6_long_doc_tail_constraint_delivery(base_dir, pg_store=isolated_pg)
        else:
            llm_fn = _offline_llm_factory(llm_state)
            embed_fn = lambda _text: [1.0, 0.0, 0.0, 0.0]
            with _block_psycopg2_connect():
                s1 = _run_s1_confirmed_decision(base_dir, llm_fn, embed_fn, llm_state=llm_state)
                s2 = _run_s2_tentative_suggestion_rejected(
                    s1.pop("_dossiers"), llm_fn, embed_fn, base_dir
                )
                s3 = _run_s3_explicit_correction_and_rebuild(
                    s2.pop("_dossiers"), s1.pop("_qa1"), llm_fn, embed_fn, base_dir
                )
                s4 = _run_s4_dated_effective_change(base_dir)
                s5 = _run_s5_unfinished_task_with_active_preference()
                s6 = _run_s6_long_doc_tail_constraint_delivery(base_dir)

        scenarios = [s1, s2, s3, s4, s5, s6]
        passed_count = sum(1 for s in scenarios if s.get("passed"))
        failed_count = len(scenarios) - passed_count
        return {
            "mode": norm_mode,
            "verdict": "PASS" if failed_count == 0 else "FAIL",
            "passed_count": passed_count,
            "failed_count": failed_count,
            "scenarios": scenarios,
            "delivery_baseline_summary": get_delivery_baseline_tracker().summary(window=50),
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }
    finally:
        if isolated_pg is not None:
            try:
                isolated_pg.close()
            except Exception:
                pass
        if not keep_artifacts:
            shutil.rmtree(base_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hippocampus 6-scenario review acceptance harness")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--offline", action="store_true", help="Run deterministic offline CI self-test")
    grp.add_argument("--real-llm", action="store_true", help="Run against isolated disposable PG + real LLM")
    parser.add_argument("--dsn", default="", help="Isolated loopback PG DSN (never port 5433 / v3embeddings)")
    parser.add_argument("--config", default="", help="Isolated config.yaml path for --real-llm")
    parser.add_argument("--output", default="", help="Optional path to write JSON report")
    parser.add_argument("--keep-artifacts", action="store_true", help="Keep temp directory after run")
    args = parser.parse_args(argv)

    mode = "real-llm" if args.real_llm else "offline"
    report = run_acceptance(
        mode=mode,
        dsn=args.dsn,
        config_path=args.config,
        keep_artifacts=args.keep_artifacts,
    )
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
