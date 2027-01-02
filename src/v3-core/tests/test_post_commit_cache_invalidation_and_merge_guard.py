"""Offline regression tests for post-commit cache invalidation, rebuild
enqueueing, live core notifications, and the invalidated-source topic merge
guard.

All tests use deterministic in-memory fake pools/cursors and never open a live
PostgreSQL connection or require provider secrets.
"""
from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from v3core.active_memory_store import ActiveMemoryWriter, MemoryArchiveResult
from v3core.derived_dependency import has_pending_derived_rebuild
from v3core.tools import api_delete, memory_correction
from v3core.tools.topic_correct import (
    ERR_INVALIDATION_CHECK_FAILED,
    ERR_SOURCE_TOPIC_INVALIDATED,
    handle_v3_topic_correct,
)


def _populate_pool_caches(owner: Any) -> None:
    """Attach all 6 pool-owner recall cache structures cleared by invalidate_recall_caches."""
    owner._prefetch_qa_snapshot_lru_lock = threading.Lock()
    owner._prefetch_qa_snapshot_lru = {
        "scope_a": {
            "lock": threading.Lock(),
            "version": 42,
            "rows": [("qa_1", "old fact")],
            "term_cache": {"old": [1]},
            "scope_key": "scope_a",
        }
    }
    owner._prefetch_qa_snapshot_cache = {
        "lock": threading.Lock(),
        "version": 42,
        "rows": [("qa_1", "old fact")],
        "scope_key": "scope_a",
    }
    owner._prefetch_topic_snapshot_cache = {
        "lock": threading.Lock(),
        "version": 7,
        "rows": [("t_1", "stale topic")],
        "scope_key": "scope_a",
    }
    owner._prefetch_qa_keyword_cache = {
        "lock": threading.Lock(),
        "version": 9,
        "rows": [("qa_1", "kw")],
        "params": {"limit": 10},
    }
    owner._identity_block = "stale identity"
    owner._identity_block_mtime = 1234.5
    owner._situation_overview = "stale overview"
    owner._situation_overview_mtime = 1234.5


def _assert_pool_caches_cleared(owner: Any) -> None:
    assert owner._prefetch_qa_snapshot_lru == {}
    assert owner._prefetch_qa_snapshot_cache["version"] is None
    assert owner._prefetch_qa_snapshot_cache["rows"] is None
    assert owner._prefetch_qa_snapshot_cache["scope_key"] is None
    assert owner._prefetch_topic_snapshot_cache["version"] is None
    assert owner._prefetch_topic_snapshot_cache["rows"] is None
    assert owner._prefetch_topic_snapshot_cache["scope_key"] is None
    assert owner._prefetch_qa_keyword_cache["version"] is None
    assert owner._prefetch_qa_keyword_cache["rows"] is None
    assert owner._prefetch_qa_keyword_cache["params"] is None
    assert owner._identity_block is None
    assert owner._identity_block_mtime == 0.0
    assert owner._situation_overview is None
    assert owner._situation_overview_mtime == 0.0


def _assert_pool_caches_untouched(owner: Any) -> None:
    assert "scope_a" in owner._prefetch_qa_snapshot_lru
    assert owner._prefetch_qa_snapshot_cache["version"] == 42
    assert owner._prefetch_topic_snapshot_cache["version"] == 7
    assert owner._prefetch_qa_keyword_cache["version"] == 9
    assert owner._identity_block == "stale identity"
    assert owner._situation_overview == "stale overview"


# ---------------------------------------------------------------------------
# 1. ActiveMemoryWriter post-commit cache invalidation & durable rebuild
# ---------------------------------------------------------------------------


def test_active_memory_writer_archive_clears_caches_and_enqueues_rebuild(
    monkeypatch, tmp_path: Path
):
    from v3core import derived_invalidation as di

    pool = SimpleNamespace()
    _populate_pool_caches(pool)

    writer = ActiveMemoryWriter(pool=pool, config={"basePath": str(tmp_path)})

    def _fake_propagate_archive(pg, *, memory_id, provenance):
        return {
            "status": di.PROPAGATION_APPLIED,
            "success": True,
            "correction_id": di.archive_correction_id(memory_id),
            "source_memory_id": memory_id,
            "derived_propagation": di.DERIVED_PROPAGATION_APPLIED,
            "counts": {"mapped": 1, "invalidated": 1, "unmapped": 0},
        }

    monkeypatch.setattr(di, "propagate_archive", _fake_propagate_archive)

    prop, receipt = writer._maybe_propagate_after_archive(
        "mem_1", {"source_qa_id": 42}
    )

    assert prop == di.DERIVED_PROPAGATION_APPLIED
    _assert_pool_caches_cleared(pool)
    assert receipt["caches_cleared"] == {
        "qa_snapshot": True,
        "topic_snapshot": True,
        "qa_keyword": True,
    }
    assert receipt["derived_rebuild_requested"] is True
    pending = has_pending_derived_rebuild(tmp_path)
    assert pending is not None
    assert "memory_archive:mem_1" in pending["reason"]


def test_active_memory_writer_correction_clears_caches_and_enqueues_rebuild(
    monkeypatch, tmp_path: Path
):
    from v3core import derived_invalidation as di

    pool = SimpleNamespace()
    _populate_pool_caches(pool)

    writer = ActiveMemoryWriter(pool=pool, config={"basePath": str(tmp_path)})

    def _fake_propagate_correction(pg, *, correction_id):
        return {
            "status": di.PROPAGATION_APPLIED,
            "success": True,
            "correction_id": correction_id,
            "derived_propagation": di.DERIVED_PROPAGATION_APPLIED,
            "counts": {"mapped": 1, "invalidated": 1, "unmapped": 0},
        }

    monkeypatch.setattr(di, "propagate_correction", _fake_propagate_correction)

    prop, receipt = writer._maybe_propagate_after_correction(
        "cor_abc", {"source_qa_id": 99}
    )

    assert prop == di.DERIVED_PROPAGATION_APPLIED
    _assert_pool_caches_cleared(pool)
    assert receipt["caches_cleared"]["qa_snapshot"] is True
    assert receipt["caches_cleared"]["topic_snapshot"] is True
    assert receipt["caches_cleared"]["qa_keyword"] is True
    assert receipt["derived_rebuild_requested"] is True
    pending = has_pending_derived_rebuild(tmp_path)
    assert pending is not None
    assert "memory_correct:cor_abc" in pending["reason"]


def test_active_memory_writer_correction_no_source_still_clears_caches(
    tmp_path: Path,
):
    from v3core import derived_invalidation as di

    pool = SimpleNamespace()
    _populate_pool_caches(pool)

    writer = ActiveMemoryWriter(pool=pool, config={"basePath": str(tmp_path)})

    prop, receipt = writer._maybe_propagate_after_correction("cor_nosrc", {})

    assert prop == di.DERIVED_PROPAGATION_NONE
    _assert_pool_caches_cleared(pool)
    assert receipt["caches_cleared"]["qa_snapshot"] is True
    assert receipt["derived_rebuild_requested"] is False
    assert has_pending_derived_rebuild(tmp_path) is None


def test_active_memory_writer_post_commit_faults_fail_open(
    monkeypatch, tmp_path: Path
):
    from v3core import derived_dependency as dd
    from v3core import derived_invalidation as di
    from v3core import revision_guard as rg

    pool = SimpleNamespace()
    _populate_pool_caches(pool)
    writer = ActiveMemoryWriter(pool=pool, config={"basePath": str(tmp_path)})

    monkeypatch.setattr(
        di,
        "propagate_archive",
        lambda pg, *, memory_id, provenance: {
            "status": di.PROPAGATION_APPLIED,
            "success": True,
            "correction_id": di.archive_correction_id(memory_id),
            "source_memory_id": memory_id,
            "derived_propagation": di.DERIVED_PROPAGATION_APPLIED,
            "counts": {"mapped": 1, "invalidated": 1},
        },
    )
    monkeypatch.setattr(
        rg,
        "invalidate_recall_caches",
        lambda target: (_ for _ in ()).throw(RuntimeError("cache lock fault")),
    )
    monkeypatch.setattr(
        dd,
        "request_derived_rebuild",
        lambda *a, **kw: (_ for _ in ()).throw(OSError("manifest read-only")),
    )

    prop, receipt = writer._maybe_propagate_after_archive(
        "mem_fault", {"source_qa_id": 7}
    )

    assert prop == di.DERIVED_PROPAGATION_APPLIED
    assert receipt["success"] is True
    assert receipt["derived_rebuild_requested"] is False
    assert "cache_invalidation_error" in receipt
    assert "derived_rebuild_error" in receipt


# ---------------------------------------------------------------------------
# 2. Live V3Core notification in memory_correction, api_delete, mcp_gateway
# ---------------------------------------------------------------------------


def _make_live_core(tmp_path: Path):
    calls: dict[str, Any] = {"invalidated": 0, "rebuilds": []}

    class _FakeTopicRecallCache:
        def __init__(self):
            self.entries = {"k": "stale"}

        def invalidate(self):
            self.entries.clear()

    topic_cache = _FakeTopicRecallCache()

    def _notify():
        topic_cache.invalidate()
        core._identity_block = None
        core._situation_overview = None
        calls["invalidated"] += 1

    def _req_rebuild(*, reason: str, topic_id: str = "", coalesce: bool = True, wake_pending: bool = False):
        calls["rebuilds"].append(
            {
                "reason": reason,
                "topic_id": topic_id,
                "coalesce": coalesce,
                "wake_pending": wake_pending,
            }
        )
        return True

    core = SimpleNamespace(
        topic_recall_cache=topic_cache,
        _identity_block="stale id",
        _situation_overview="stale ov",
        _active_session_id="sess_1",
        config={"basePath": str(tmp_path)},
        _config={"basePath": str(tmp_path)},
        _notify_topic_recall_invalidation=_notify,
        _request_derived_rebuild_async=_req_rebuild,
    )
    return core, calls


def test_handle_correct_action_notifies_live_core(monkeypatch, tmp_path: Path):
    core, calls = _make_live_core(tmp_path)

    monkeypatch.setattr(
        memory_correction,
        "resolve_scope",
        lambda kw: (SimpleNamespace(), None, {"basePath": str(tmp_path)}),
    )
    monkeypatch.setattr(
        memory_correction,
        "correct",
        lambda memory_id, **kw: {
            "success": True,
            "status": "CORRECTION_COMMITTED",
            "mode": "replace",
            "durable": True,
            "deduplicated": False,
            "old_memory_id": memory_id,
            "new_memory_id": "mem_new",
            "old_status": "archived",
            "new_status": "active",
            "current_memory_id": "mem_new",
            "relation": "supersedes",
            "derived_propagation": "applied",
            "derived_receipt": {"status": "PROPAGATION_APPLIED", "success": True},
        },
    )

    out = json.loads(
        memory_correction.handle_correct_action(
            {
                "memory_id": "mem_old",
                "replacement_content": "updated fact",
                "mode": "replace",
            },
            core=core,
        )
    )
    assert out["success"] is True
    assert out["new_memory_id"] == "mem_new"
    assert calls["invalidated"] == 1
    assert core.topic_recall_cache.entries == {}
    assert len(calls["rebuilds"]) == 1
    assert calls["rebuilds"][0]["reason"] == "memory_correct:replace"
    assert calls["rebuilds"][0]["wake_pending"] is True


def test_handle_correct_action_core_hook_fault_fails_open(
    monkeypatch, tmp_path: Path
):
    bad_core = SimpleNamespace(
        _active_session_id="sess_1",
        _notify_topic_recall_invalidation=lambda: (_ for _ in ()).throw(
            RuntimeError("notify boom")
        ),
        _request_derived_rebuild_async=lambda **kw: (_ for _ in ()).throw(
            RuntimeError("rebuild boom")
        ),
    )
    monkeypatch.setattr(
        memory_correction,
        "resolve_scope",
        lambda kw: (SimpleNamespace(), None, {"basePath": str(tmp_path)}),
    )
    monkeypatch.setattr(
        memory_correction,
        "correct",
        lambda memory_id, **kw: {
            "success": True,
            "status": "CORRECTION_COMMITTED",
            "mode": "withdraw",
            "durable": True,
            "deduplicated": False,
            "old_memory_id": memory_id,
            "old_status": "archived",
        },
    )

    out = json.loads(
        memory_correction.handle_correct_action(
            {"memory_id": "mem_old", "mode": "withdraw"},
            core=bad_core,
        )
    )
    assert out["success"] is True
    assert out["durable"] is True


def test_handle_v3_delete_notifies_live_core(monkeypatch, tmp_path: Path):
    core, calls = _make_live_core(tmp_path)

    class _FakeWriter:
        def archive(self, source_id, *, hard=False, actor=None):
            return MemoryArchiveResult(
                memory_id=source_id,
                found=True,
                archived=True,
                status="archived",
                derived_propagation="applied",
                derived_receipt={"status": "PROPAGATION_APPLIED", "success": True},
            )

    monkeypatch.setattr(
        api_delete, "_build_writer_and_pool", lambda kw: (_FakeWriter(), None, None)
    )

    out = json.loads(
        api_delete.handle_v3_delete(
            {"source_id": "mem_del_live", "yes": True},
            core=core,
            effective_config={"basePath": str(tmp_path)},
        )
    )
    assert out["success"] is True
    assert out["mode"] == "archived"
    assert calls["invalidated"] == 1
    assert core.topic_recall_cache.entries == {}
    assert len(calls["rebuilds"]) == 1
    assert calls["rebuilds"][0]["reason"] == "memory_archive"
    assert calls["rebuilds"][0]["wake_pending"] is True


def test_mcp_gateway_memory_correct_notifies_live_core(
    monkeypatch, tmp_path: Path
):
    from v3core import active_memory_store as ams
    from v3core.mcp_gateway import MCPCallerIdentity, MCPGateway

    core, calls = _make_live_core(tmp_path)
    pool = SimpleNamespace()
    core._pg_pool = pool

    class _FakeReader:
        def __init__(self, *, pool=None, pg=None):
            pass

        def get_by_memory_id(self, mid):
            return {"memory_id": mid, "provenance": {}}

    class _FakeWriter:
        def __init__(self, *, pool=None, pg=None, config=None):
            pass

        def correct(self, mid, **kw):
            return {
                "success": True,
                "status": "CORRECTION_COMMITTED",
                "mode": kw.get("mode", "replace"),
                "durable": True,
                "deduplicated": False,
                "old_memory_id": mid,
                "new_memory_id": "mem_v2",
                "derived_propagation": "applied",
            }

    monkeypatch.setattr(ams, "ActiveMemoryReader", _FakeReader)
    monkeypatch.setattr(ams, "ActiveMemoryWriter", _FakeWriter)

    gw = MCPGateway(
        core=core,
        identity=MCPCallerIdentity(
            harness="test",
            machine_id="local",
            permission_tier="full",
            allow_unscoped=True,
        ),
    )
    out = json.loads(
        gw.memory_correct(
            memory_id="mem_v1",
            replacement_content="new truth",
            mode="replace",
        )
    )
    assert out["success"] is True
    assert out["new_memory_id"] == "mem_v2"
    assert calls["invalidated"] == 1
    assert core.topic_recall_cache.entries == {}
    assert len(calls["rebuilds"]) == 1
    assert calls["rebuilds"][0]["reason"] == "memory_correct:replace"
    assert calls["rebuilds"][0]["wake_pending"] is True


# ---------------------------------------------------------------------------
# 3. Topic merge guard & pool-owner cache invalidation in topic_correct.py
# ---------------------------------------------------------------------------


def _make_merge_harness(
    tmp_path: Path,
    *,
    invalidated_topics: set[str] | None = None,
    has_invalidation_table: bool = True,
    fail_invalidation_query: bool = False,
    fail_regclass: bool = False,
):
    inv_rows: list[tuple[str, str]] = [
        ("topic", tid) for tid in sorted(invalidated_topics or ())
    ]
    topics_db: dict[str, dict[str, Any]] = {
        "t_target": {
            "topic_id": "t_target",
            "title": "Active Target",
            "summary": "Target summary",
            "body": '<!-- topic_v2:{"v":2,"active_qas":[10]} -->\nTarget claim',
            "keywords": ["target"],
            "status": "active",
        },
        "t_source": {
            "topic_id": "t_source",
            "title": "Source Topic",
            "summary": "Source summary",
            "body": '<!-- topic_v2:{"v":2,"active_qas":[20]} -->\nSource claim',
            "keywords": ["source"],
            "status": "active",
        },
    }
    entries_db: list[dict[str, Any]] = [
        {"topic_id": "t_target", "seq": 1, "question": "q1", "answer": "a1"},
        {"topic_id": "t_source", "seq": 1, "question": "q2", "answer": "a2"},
    ]
    claims_db: dict[str, dict[str, Any]] = {
        "c_target": {
            "claim_id": "c_target",
            "topic_id": "t_target",
            "claim_text": "Target claim",
            "kind": "fact",
            "status": "active",
            "replaced_by_claim_id": "",
            "supersede_reason": "",
            "updated_at": "2026-12-06T00:00:00Z",
            "superseded_at": None,
        },
        "c_source": {
            "claim_id": "c_source",
            "topic_id": "t_source",
            "claim_text": "Source claim",
            "kind": "fact",
            "status": "active",
            "replaced_by_claim_id": "",
            "supersede_reason": "",
            "updated_at": "2026-12-06T00:00:00Z",
            "superseded_at": None,
        },
    }
    ev_db: list[tuple[str, str, int, str]] = [
        ("c_target", "t_target", 10, "supports"),
        ("c_source", "t_source", 20, "supports"),
    ]

    class _Cur:
        def __init__(self):
            self._one = None
            self._many = []
            self.rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            sl = s.lower()
            p = tuple(params or ())
            self._one = None
            self._many = []
            self.rowcount = 0
            if s in ("BEGIN", "COMMIT", "ROLLBACK"):
                return
            if "pg_try_advisory_lock" in sl or "pg_advisory_unlock" in sl:
                self._one = (True,)
                return
            if "to_regclass('public.topic_claims')" in sl:
                self._one = ("public.topic_claims", "public.topic_claim_evidence")
                return
            if "select to_regclass(%s)" in sl:
                tbl = p[0]
                if tbl == "public.derived_memory_invalidations":
                    if fail_regclass:
                        self._one = None
                        return
                    self._one = (tbl if has_invalidation_table else None,)
                    return
                self._one = (tbl,)
                return
            if "from public.derived_memory_invalidations" in sl:
                if fail_invalidation_query:
                    raise RuntimeError("permission denied for derived_memory_invalidations")
                tid = p[0]
                hit = any(k == "topic" and d == tid for (k, d) in inv_rows)
                self._one = (1,) if hit else None
                return
            if "information_schema.columns" in sl:
                self._one = None
                return
            if sl.startswith("select ") and "from public.topics where topic_id = %s" in sl:
                row = topics_db.get(p[0])
                if row:
                    self._one = (
                        row["topic_id"],
                        row["title"],
                        row["summary"],
                        row["body"],
                        row["keywords"],
                        row["status"],
                    )
                return
            if "from public.topic_claims" in sl and "where topic_id = any(%s)" in sl:
                tids = set(p[0])
                self._many = [
                    (
                        c["claim_id"],
                        c["topic_id"],
                        c["claim_text"],
                        c["kind"],
                        c["status"],
                        c["replaced_by_claim_id"],
                        c["supersede_reason"],
                        c["updated_at"],
                        c["superseded_at"],
                    )
                    for c in claims_db.values()
                    if c["topic_id"] in tids
                ]
                return
            if "select 1 from public.topic_claims" in sl:
                self._one = None
                return
            if "from public.topic_claim_evidence" in sl and "where topic_id = any(%s)" in sl:
                tids = set(p[0])
                self._many = [
                    (cid, qid, rel)
                    for (cid, tid, qid, rel) in ev_db
                    if tid in tids and rel == "supports"
                ]
                return
            if sl.startswith("update public.topic_entries set topic_id"):
                for e in entries_db:
                    if e["topic_id"] == p[1]:
                        e["topic_id"] = p[0]
                return
            if "select count(*) from public.topic_entries" in sl:
                self._one = (sum(1 for e in entries_db if e["topic_id"] == p[0]),)
                return
            if sl.startswith("update public.topic_claims set topic_id"):
                for c in claims_db.values():
                    if c["topic_id"] == p[1]:
                        c["topic_id"] = p[0]
                return
            if sl.startswith("delete from public.topic_claim_evidence e"):
                return
            if sl.startswith("update public.topic_claim_evidence set topic_id"):
                ev_db[:] = [
                    (cid, p[0] if tid == p[1] else tid, qid, rel)
                    for (cid, tid, qid, rel) in ev_db
                ]
                return
            if sl.startswith("insert into public.topic_claims"):
                self.rowcount = 1
                return
            if sl.startswith("insert into public.topic_claim_evidence"):
                self.rowcount = 1
                return
            if sl.startswith("insert into public.topics"):
                tid, title, summary, body, kw, status, fp, emb_str = p
                topics_db[tid] = {
                    "topic_id": tid,
                    "title": title,
                    "summary": summary,
                    "body": body,
                    "keywords": list(kw),
                    "status": status,
                }
                self.rowcount = 1
                return
            if sl.startswith("delete from public.topics"):
                topics_db.pop(p[0], None)
                return

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    class _Conn:
        autocommit = True

        def cursor(self):
            return _Cur()

    class _Pool:
        @contextlib.contextmanager
        def lease(self, timeout=10.0):
            yield SimpleNamespace(connection=_Conn())

    pool = _Pool()
    _populate_pool_caches(pool)
    core, calls = _make_live_core(tmp_path)
    state = {
        "topics": topics_db,
        "entries": entries_db,
        "claims": claims_db,
        "ev": ev_db,
        "inv": inv_rows,
    }
    return pool, core, calls, state


def test_topic_merge_rejects_invalidated_source_and_leaves_tables_unchanged(
    tmp_path: Path,
):
    pool, core, calls, state = _make_merge_harness(
        tmp_path, invalidated_topics={"t_source"}
    )
    topics_before = {k: dict(v) for k, v in state["topics"].items()}
    entries_before = [dict(e) for e in state["entries"]]
    claims_before = {k: dict(v) for k, v in state["claims"].items()}
    ev_before = list(state["ev"])
    inv_before = list(state["inv"])

    res = json.loads(
        handle_v3_topic_correct(
            {"action": "merge", "topic_id": "t_target", "source_topic_id": "t_source"},
            pool=pool,
            core=core,
            effective_config={"basePath": str(tmp_path)},
            embed_fn=lambda _: [0.1, 0.2],
            embed_model="fp1",
            runtime_context=True,
        )
    )

    assert res["success"] is False
    assert res["error_code"] == ERR_SOURCE_TOPIC_INVALIDATED
    assert state["topics"] == topics_before
    assert state["entries"] == entries_before
    assert state["claims"] == claims_before
    assert state["ev"] == ev_before
    assert state["inv"] == inv_before
    assert calls["invalidated"] == 0
    assert calls["rebuilds"] == []
    _assert_pool_caches_untouched(pool)


def test_topic_merge_fails_closed_when_invalidation_table_cannot_be_verified(
    tmp_path: Path,
):
    for fail_kwargs in (
        {"fail_invalidation_query": True},
        {"fail_regclass": True},
    ):
        pool, core, calls, state = _make_merge_harness(tmp_path, **fail_kwargs)
        topics_before = set(state["topics"].keys())

        res = json.loads(
            handle_v3_topic_correct(
                {"action": "merge", "topic_id": "t_target", "source_topic_id": "t_source"},
                pool=pool,
                core=core,
                effective_config={"basePath": str(tmp_path)},
                embed_fn=lambda _: [0.1, 0.2],
                embed_model="fp1",
                runtime_context=True,
            )
        )

        assert res["success"] is False
        assert res["error_code"] == ERR_INVALIDATION_CHECK_FAILED
        assert set(state["topics"].keys()) == topics_before
        assert calls["invalidated"] == 0


def test_topic_merge_allows_legacy_schema_without_invalidation_table(
    tmp_path: Path,
):
    pool, core, calls, state = _make_merge_harness(
        tmp_path, has_invalidation_table=False
    )

    res = json.loads(
        handle_v3_topic_correct(
            {"action": "merge", "topic_id": "t_target", "source_topic_id": "t_source"},
            pool=pool,
            core=core,
            effective_config={"basePath": str(tmp_path)},
            embed_fn=lambda _: [0.1, 0.2],
            embed_model="fp1",
            runtime_context=True,
        )
    )

    assert res["success"] is True
    assert "t_source" not in state["topics"]
    assert calls["invalidated"] == 1
    _assert_pool_caches_cleared(pool)


def test_topic_merge_non_invalidated_succeeds_and_clears_core_and_pool_caches(
    tmp_path: Path,
):
    pool, core, calls, state = _make_merge_harness(
        tmp_path, invalidated_topics={"t_unrelated"}
    )

    res = json.loads(
        handle_v3_topic_correct(
            {"action": "merge", "topic_id": "t_target", "source_topic_id": "t_source"},
            pool=pool,
            core=core,
            effective_config={"basePath": str(tmp_path)},
            embed_fn=lambda _: [0.1, 0.2],
            embed_model="fp1",
            runtime_context=True,
        )
    )

    assert res["success"] is True
    assert "t_source" not in state["topics"]
    assert all(e["topic_id"] == "t_target" for e in state["entries"])
    assert calls["invalidated"] == 1
    assert core.topic_recall_cache.entries == {}
    assert len(calls["rebuilds"]) == 1
    assert calls["rebuilds"][0]["reason"] == "topic_merge"
    _assert_pool_caches_cleared(pool)
