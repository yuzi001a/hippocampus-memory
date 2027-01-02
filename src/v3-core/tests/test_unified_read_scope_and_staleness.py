# -*- coding: utf-8 -*-
"""Regression tests for unified read scope enforcement and staleness checks across recall paths."""
from __future__ import annotations

import contextlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from v3core.config import from_legacy_dict
from v3core.memory_scope import (
    ERR_INVALID_SCOPE,
    ERR_SCOPE_OWNERSHIP_CONFLICT,
    ReadContext,
)
from v3core.revision_guard import filter_stale_checkpoint
from v3core.session_checkpoint import SessionCheckpoint
from v3core.tools import handle_v3_prefetch
from v3core.tools.api_get import handle_v3_get
from v3core.tools.search import handle_v3_search
from v3core.topic_recall import (
    CANDIDATE_PROJECTION_VERSION,
    TOPIC_META_NAME,
    TopicRecall,
)


# ── Requirements 1 & 2: handle_v3_search & v3_get(target='search') ───────────


def test_search_and_v3_get_search_enforce_scope_conflicts_and_include_scopes():
    seen: list[ReadContext] = []

    class _ScopedSearchCore:
        config = from_legacy_dict({"body": {"project_id": "proj-a", "agent_id": "ag-1"}})
        _active_session_id = "sess-active"

        def search_cards(self, query, category=None, limit=10, *, read_context=None):
            seen.append(read_context)
            return [{"source_id": "mem_1", "title": "Scoped"}]

    core = _ScopedSearchCore()
    cfg = core.config

    # Conflicting project_id / agent_id / session_id -> SCOPE_OWNERSHIP_CONFLICT
    for fn, base_args in (
        (handle_v3_search, {"query": "hello"}),
        (handle_v3_get, {"target": "search", "query": "hello"}),
    ):
        for bad_override in (
            {"project_id": "proj-other"},
            {"agent_id": "ag-other"},
            {"session_id": "sess-other"},
        ):
            res = json.loads(fn({**base_args, **bad_override}, core=core, effective_config=cfg))
            assert res["success"] is False, (fn.__name__, bad_override, res)
            assert res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

        # Invalid include_scopes -> INVALID_SCOPE
        bad_inc = json.loads(
            fn({**base_args, "include_scopes": ["bogus_scope"]}, core=core, effective_config=cfg)
        )
        assert bad_inc["success"] is False
        assert bad_inc["error_code"] == ERR_INVALID_SCOPE

        # Valid include_scopes propagates onto ReadContext
        ok = json.loads(
            fn(
                {
                    **base_args,
                    "project_id": "proj-a",
                    "agent_id": "ag-1",
                    "include_scopes": ["project", "global"],
                },
                core=core,
                effective_config=cfg,
            )
        )
        assert ok["success"] is True
        assert ok["source"] == "scoped_recall"
        assert seen[-1].project_id == "proj-a"
        assert seen[-1].agent_id == "ag-1"
        assert seen[-1].session_id == "sess-active"
        assert seen[-1].include_scopes == ("project", "global")


def test_handle_v3_search_fails_closed_on_typeerror_without_unscoped_fallback():
    unscoped_calls = 0

    class _LegacySearchCore:
        config = from_legacy_dict({"body": {"project_id": "proj-a", "agent_id": "ag-1"}})

        def search_cards(self, query, category=None, limit=10):
            nonlocal unscoped_calls
            unscoped_calls += 1
            return [{"source_id": "leaked", "title": "LEAK"}]

    res = json.loads(
        handle_v3_search(
            {"query": "secret"},
            core=_LegacySearchCore(),
            effective_config=_LegacySearchCore.config,
        )
    )
    assert res["success"] is False
    assert res["error_code"] == "SCOPE_UNAVAILABLE"
    assert unscoped_calls == 0


# ── Requirement 3: v3_get(target='prefetch') & handle_v3_prefetch ────────────


def test_prefetch_and_v3_get_prefetch_enforce_scope_and_forward_include_scopes():
    seen: list[ReadContext] = []

    class _ScopedPrefetchCore:
        config = from_legacy_dict({"body": {"project_id": "proj-a", "agent_id": "ag-1"}})
        _active_session_id = "sess-p"

        def prefetch(self, query, limit=5, *, read_context=None):
            seen.append(read_context)
            return [{"source_id": "mem_p1", "title": "Prefetched", "content": "ok"}]

    core = _ScopedPrefetchCore()
    cfg = core.config

    for fn, base_args in (
        (handle_v3_prefetch, {"query": "hello", "limit": 3}),
        (handle_v3_get, {"target": "prefetch", "query": "hello", "limit": 3}),
    ):
        for bad_override in (
            {"project_id": "proj-b"},
            {"agent_id": "ag-b"},
            {"session_id": "sess-other"},
        ):
            res = json.loads(fn({**base_args, **bad_override}, core=core, effective_config=cfg))
            assert res["success"] is False, (fn.__name__, bad_override, res)
            assert res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

        bad_inc = json.loads(
            fn({**base_args, "include_scopes": ["not_a_scope"]}, core=core, effective_config=cfg)
        )
        assert bad_inc["success"] is False
        assert bad_inc["error_code"] == ERR_INVALID_SCOPE

        ok = json.loads(
            fn(
                {
                    **base_args,
                    "project_id": "proj-a",
                    "agent_id": "ag-1",
                    "include_scopes": ["project", "session"],
                },
                core=core,
                effective_config=cfg,
            )
        )
        assert ok["success"] is True
        assert ok["source"] == "recall_pool"
        assert seen[-1].project_id == "proj-a"
        assert seen[-1].agent_id == "ag-1"
        assert seen[-1].session_id == "sess-p"
        assert seen[-1].include_scopes == ("project", "session")


# ── Requirement 4: _handle_handoff via enforce_read_scope ────────────────────


def test_v3_get_handoff_enforces_include_scopes_and_active_session_rules():
    seen: list[tuple[str, ReadContext]] = []

    class _ScopedHandoffCore:
        config = {"body": {"project_id": "proj-a", "agent_id": "ag-1"}}
        _active_session_id = "sess-active"

        def get_task_handoff(self, task_id="", session_id="", parent_session_id="", read_context=None):
            seen.append((session_id, read_context))
            return {"success": True, "handoff": {"task_id": task_id}, "block": "[handoff]"}

    core = _ScopedHandoffCore()

    # Conflicting active session_id must fail closed
    bad_sid = json.loads(
        handle_v3_get(
            {"target": "handoff", "task_id": "t1", "session_id": "sess-spoofed"},
            core=core,
        )
    )
    assert bad_sid["success"] is False
    assert bad_sid["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

    # Invalid include_scopes must return INVALID_SCOPE
    bad_inc = json.loads(
        handle_v3_get(
            {"target": "handoff", "task_id": "t1", "include_scopes": ["invalid"]},
            core=core,
        )
    )
    assert bad_inc["success"] is False
    assert bad_inc["error_code"] == ERR_INVALID_SCOPE

    # Valid include_scopes propagates onto ReadContext and active session_id is preserved
    ok = json.loads(
        handle_v3_get(
            {
                "target": "handoff",
                "task_id": "t1",
                "project_id": "proj-a",
                "agent_id": "ag-1",
                "include_scopes": ["project", "global"],
            },
            core=core,
        )
    )
    assert ok["success"] is True
    assert len(seen) == 1
    assert seen[0][0] == "sess-active"
    assert seen[0][1].project_id == "proj-a"
    assert seen[0][1].agent_id == "ag-1"
    assert seen[0][1].include_scopes == ("project", "global")


# ── Requirement 5: filter_stale_checkpoint scans open_questions & next_steps ─


@pytest.mark.parametrize("field_name", ["open_questions", "next_steps"])
def test_filter_stale_checkpoint_detects_stale_refs_in_open_questions_and_next_steps(field_name: str):
    # Dict payload with stale topic, memory, and QA refs exclusively in the target field
    cp_topic = {"summary": "clean", field_name: ["Re-check cl_stale_01 before release"]}
    stale_t, refs_t = filter_stale_checkpoint(cp_topic, invalidated_topic_ids=["topic_cl_stale_01"])
    assert stale_t is True
    assert refs_t == ["topic:cl_stale_01"]

    cp_mem = {"goal": "clean", field_name: ["Verify mem_dead_99 status"]}
    stale_m, refs_m = filter_stale_checkpoint(cp_mem, invalidated_memory_ids=["mem_dead_99"])
    assert stale_m is True
    assert refs_m == ["memory:mem_dead_99"]

    cp_qa = SessionCheckpoint(
        checkpoint_id="cp_qa_1",
        session_id="s1",
        summary="clean summary",
        goal="clean goal",
        **{field_name: ["Follow up on qa_42 decision"]},
    )
    stale_q, refs_q = filter_stale_checkpoint(cp_qa, superseded_qa_ids=[42])
    assert stale_q is True
    assert refs_q == ["qa:42"]

    # Clean checkpoint returns (False, [])
    cp_clean = SessionCheckpoint(
        checkpoint_id="cp_clean_1",
        session_id="s1",
        summary="clean summary",
        **{field_name: ["Check unrelated item"]},
    )
    assert filter_stale_checkpoint(
        cp_clean,
        invalidated_topic_ids=["topic_cl_stale_01"],
        invalidated_memory_ids=["mem_dead_99"],
        superseded_qa_ids=[42],
    ) == (False, [])


# ── Requirement 6: TopicRecall.chain_recall M03 QA invalidation filtering ────


class _FakeChainPg:
    """In-memory fake PG pool for TopicRecall.chain_recall tests."""

    def __init__(
        self,
        *,
        invalidated_qa_ids: list[int] | None = None,
        sidecar_error: Exception | None = None,
        vector_rows: list[tuple] | None = None,
        seq_rows: list[tuple] | None = None,
    ):
        self.invalidated_qa_ids = invalidated_qa_ids or []
        self.sidecar_error = sidecar_error
        self.vector_rows = vector_rows or []
        self.seq_rows = seq_rows or []
        self.executed_sql: list[tuple[str, tuple | None]] = []
        self.rollbacks = 0

    def lease(self, timeout=None):
        pg = self

        class _Cur:
            def __init__(self):
                self._rows: list[tuple] = []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def execute(self, sql, params=None):
                pg.executed_sql.append((sql, params))
                if "derived_memory_invalidations" in sql:
                    if pg.sidecar_error is not None:
                        raise pg.sidecar_error
                    self._rows = [(qid,) for qid in pg.invalidated_qa_ids]
                elif "LEFT JOIN qa_pairs" in sql:
                    # Respect SQL ANY(%s) filter if present, and also allow testing Python guard
                    excl = set(params[2]) if params and len(params) >= 3 else set()
                    self._rows = [r for r in pg.vector_rows if r[3] not in excl]
                elif "FROM topic_entries" in sql:
                    excl = set(params[1]) if params and len(params) >= 2 else set()
                    self._rows = [r for r in pg.seq_rows if (len(r) <= 4 or r[4] not in excl)]
                else:
                    self._rows = []

            def fetchall(self):
                return list(self._rows)

            def fetchone(self):
                return self._rows[0] if self._rows else None

        class _Conn:
            def cursor(self):
                return _Cur()

            def rollback(self):
                pg.rollbacks += 1

        return SimpleNamespace(connection=_Conn(), close=lambda: None)


def test_chain_recall_filters_invalidated_qa_rows_on_cosine_and_seq_paths(monkeypatch):
    import v3core.topic_recall as tr_mod

    # 1. Cosine path (q_emb available)
    pg_cos = _FakeChainPg(
        invalidated_qa_ids=[101],
        vector_rows=[
            (1, "stale q", "stale a", 101, "STALE FULL Q", "STALE FULL A", 0.95),
            (2, "valid q", "valid a", 102, "VALID FULL Q", "VALID FULL A", 0.85),
            (3, "no qa q", "no qa a", None, None, None, 0.80),
        ],
    )
    recall = TopicRecall(embed_cfg={"endpoint": "http://fake"}, pool=pg_cos)
    monkeypatch.setattr(
        recall,
        "match",
        lambda q: [(0.9, {"id": "t1", "title": "T1", "summary": "S", "body": "B"})],
    )
    monkeypatch.setattr(tr_mod, "call_embedding", lambda *a, **k: [0.1, 0.2, 0.3])

    res_cos = recall.chain_recall("test query")
    assert "suppression_degraded" not in res_cos
    assert len(res_cos["entries"]) == 1
    entries = res_cos["entries"][0]["entries"]
    assert [e["seq"] for e in entries] == [2, 3]
    assert all(e.get("source_qa_id") != 101 for e in entries)
    assert any("ANY(%s)" in sql for sql, _ in pg_cos.executed_sql)

    # 2. Seq fallback path (q_emb is None)
    pg_seq = _FakeChainPg(
        invalidated_qa_ids=[201],
        seq_rows=[
            (1, "stale seq q", "stale seq a", "2026-01-01", 201),
            (2, "valid seq q", "valid seq a", "2026-01-02", 202),
            (3, "legacy seq q", "legacy seq a", "2026-01-03", None),
        ],
    )
    recall_seq = TopicRecall(embed_cfg=None, pool=pg_seq)
    monkeypatch.setattr(
        recall_seq,
        "match",
        lambda q: [(0.9, {"id": "t1", "title": "T1", "summary": "S", "body": "B"})],
    )

    res_seq = recall_seq.chain_recall("test query")
    assert "suppression_degraded" not in res_seq
    assert len(res_seq["entries"]) == 1
    seq_entries = res_seq["entries"][0]["entries"]
    assert [e["seq"] for e in seq_entries] == [2, 3]
    assert all("stale seq" not in e["q"] for e in seq_entries)


def test_chain_recall_fails_open_visibly_on_sidecar_read_error(monkeypatch, caplog):
    pg_broken = _FakeChainPg(
        sidecar_error=RuntimeError("relation derived_memory_invalidations does not exist"),
        seq_rows=[
            (1, "still visible q", "still visible a", "2026-01-01", 301),
        ],
    )
    recall = TopicRecall(embed_cfg=None, pool=pg_broken)
    monkeypatch.setattr(
        recall,
        "match",
        lambda q: [(0.9, {"id": "t1", "title": "T1", "summary": "S", "body": "B"})],
    )

    with caplog.at_level(logging.WARNING, logger="v3core.topic_recall"):
        res = recall.chain_recall("test query")

    assert res.get("suppression_degraded") is True
    assert pg_broken.rollbacks >= 1
    assert len(res["entries"]) == 1
    assert res["entries"][0]["entries"][0]["q"] == "still visible q"
    assert any("suppression_degraded=True" in rec.getMessage() for rec in caplog.records)


# ── Requirement 7: TopicRecall npz cache composite freshness watermark ───────


class _FakeTopicPg:
    """In-memory fake PG pool simulating public.topics with in-place updates."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.full_load_queries = 0
        self.watermark_queries = 0

    def lease(self, timeout=None):
        pg = self

        class _Cur:
            def __init__(self):
                self._res: list[tuple] = []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def execute(self, sql, params=None):
                if "SELECT topic_id, title," in sql:
                    pg.full_load_queries += 1
                    self._res = [
                        (r["topic_id"], r["title"], r["summary"], r["body"], r["embedding"], r["updated_at"])
                        for r in sorted(pg.rows, key=lambda x: x["topic_id"])
                    ]
                elif "SELECT topic_id, updated_at FROM topics" in sql:
                    pg.watermark_queries += 1
                    self._res = [
                        (r["topic_id"], r["updated_at"])
                        for r in sorted(pg.rows, key=lambda x: x["topic_id"])
                    ]
                elif "to_regclass" in sql or "information_schema" in sql:
                    self._res = [(None,)]
                else:
                    self._res = []

            def fetchall(self):
                return list(self._res)

            def fetchone(self):
                return self._res[0] if self._res else None

        return SimpleNamespace(connection=SimpleNamespace(cursor=lambda: _Cur()), close=lambda: None)


def test_npz_cache_invalidates_on_in_place_topic_update_with_constant_count(tmp_path: Path):
    t1_ts = datetime(2026, 8, 1, 10, 0, 0, tzinfo=timezone.utc)
    t2_ts = datetime(2026, 8, 1, 12, 0, 0, tzinfo=timezone.utc)
    pg = _FakeTopicPg(
        [
            {
                "topic_id": "t1",
                "title": "Topic 1",
                "summary": "s1",
                "body": "original body 1",
                "embedding": [1.0, 0.0, 0.0],
                "updated_at": t1_ts,
            },
            {
                "topic_id": "t2",
                "title": "Topic 2",
                "summary": "s2",
                "body": "original body 2",
                "embedding": [0.0, 1.0, 0.0],
                "updated_at": t2_ts,
            },
        ]
    )

    # 1. Cold load populates npz + meta with version 2 and composite watermark
    r1 = TopicRecall(embed_cfg=None, pool=pg)
    r1._cache_dir = tmp_path
    r1._ensure_loaded()
    assert pg.full_load_queries == 1
    meta = json.loads((tmp_path / TOPIC_META_NAME).read_text(encoding="utf-8"))
    assert meta["candidate_projection_version"] == CANDIDATE_PROJECTION_VERSION == 2
    assert meta["source_watermark"]["count"] == 2
    assert meta["source_watermark"]["max_updated_at"] == t2_ts.isoformat()
    assert len(meta["source_watermark"]["fingerprint"]) == 64

    # 2. Unchanged PG rows -> cache hit (no full reload)
    r2 = TopicRecall(embed_cfg=None, pool=pg)
    r2._cache_dir = tmp_path
    assert r2._try_load_npz_cache() is True
    assert pg.full_load_queries == 1
    assert [t["body"] for t in r2._topics] == ["original body 1", "original body 2"]

    # 3. In-place edit on older topic t1 (keeping count=2 AND MAX(updated_at)=t2_ts constant!)
    pg.rows[0]["body"] = "updated body 1"
    pg.rows[0]["embedding"] = [0.5, 0.5, 0.0]
    pg.rows[0]["updated_at"] = datetime(2026, 8, 1, 11, 0, 0, tzinfo=timezone.utc)

    r3 = TopicRecall(embed_cfg=None, pool=pg)
    r3._cache_dir = tmp_path
    assert r3._try_load_npz_cache() is False
    r3._ensure_loaded()
    assert pg.full_load_queries == 2
    assert r3._topics[0]["body"] == "updated body 1"
    assert np.allclose(r3._topics[0]["emb"], np.array([0.5, 0.5, 0.0], dtype=np.float32))

    # 4. Pre-fix cache (candidate_projection_version == 1) is rejected and rebuilt once
    old_meta = json.loads((tmp_path / TOPIC_META_NAME).read_text(encoding="utf-8"))
    old_meta["candidate_projection_version"] = 1
    old_meta.pop("source_watermark", None)
    (tmp_path / TOPIC_META_NAME).write_text(json.dumps(old_meta), encoding="utf-8")

    r4 = TopicRecall(embed_cfg=None, pool=pg)
    r4._cache_dir = tmp_path
    assert r4._try_load_npz_cache() is False
    r4._ensure_loaded()
    assert pg.full_load_queries == 3
    rebuilt_meta = json.loads((tmp_path / TOPIC_META_NAME).read_text(encoding="utf-8"))
    assert rebuilt_meta["candidate_projection_version"] == CANDIDATE_PROJECTION_VERSION == 2
    assert rebuilt_meta["source_watermark"]["count"] == 2
