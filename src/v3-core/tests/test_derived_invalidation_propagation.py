# -*- coding: utf-8 -*-
"""Offline contract tests for PR-B: derived-layer invalidation propagation,
dependency-manifest suspension, and on-demand E1 rebuild scheduling.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from v3core import V3Core, e1 as e1_mod, observer as observer_mod, yin_revisions as rev
from v3core.derived_dependency import (
    DEPS_MANIFEST_FILENAME,
    check_artifact_freshness,
    clear_pending_derived_rebuild,
    content_sha256,
    has_pending_derived_rebuild,
    read_dependency_manifest,
    record_artifact_dependency,
    request_derived_rebuild,
)
from v3core.derived_invalidation import (
    DERIVED_KIND_OBSERVER_NOTE,
    DERIVED_KIND_TOPIC,
    DERIVED_KIND_YIN_PARAGRAPH,
    propagate_topic_claim_invalidations,
)
from v3core.derived_suppression import select_admissible_observer_note
from v3core.injector import MemoryInjector
from v3core.scheduler import E1Scheduler


# ---------------------------------------------------------------------------
# 1. Topic-claim -> observation_notes invalidation propagation
# ---------------------------------------------------------------------------


def test_propagate_topic_claim_invalidations_structural_and_idempotent():
    inserted_rows: dict[str, tuple] = {}
    queries: list[tuple[str, tuple]] = []

    class _Cur:
        def __init__(self):
            self._one = None
            self._many = []

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            p = tuple(params or ())
            queries.append((s, p))
            self._one = None
            self._many = []
            if s.startswith("SELECT to_regclass"):
                if p == ("public.derived_memory_invalidations",):
                    self._one = ("public.derived_memory_invalidations",)
                elif p == ("public.observation_notes",):
                    self._one = ("public.observation_notes",)
            elif "FROM public.observation_notes WHERE source_qa_range @> %s::bigint" in s:
                qid = p[0]
                if qid == 101:
                    self._many = [(11,), (12,)]
            elif s.startswith("INSERT INTO public.derived_memory_invalidations"):
                inv_id = p[0]
                if inv_id not in inserted_rows:
                    inserted_rows[inv_id] = p
                    self._one = (inv_id,)

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    cur = _Cur()
    # compacted_duplicate must be skipped
    assert propagate_topic_claim_invalidations(
        cur,
        topic_id="t1",
        superseded_claim_id="c1",
        evidence_qa_ids=[101],
        replacement_claim_id="c2",
        reason="compacted_duplicate",
    ) == 0

    # First propagation inserts 2 observation_note rows with canonical_qa_id=None
    cnt = propagate_topic_claim_invalidations(
        cur,
        topic_id="t1",
        superseded_claim_id="c1",
        evidence_qa_ids=[101, 102],
        replacement_claim_id="c2",
        reason="user_correction",
    )
    assert cnt == 2
    assert len(inserted_rows) == 2
    for row in inserted_rows.values():
        assert len(row) == 12
        assert row[3] == DERIVED_KIND_OBSERVER_NOTE
        assert row[7] == "pending_rebuild"
        assert row[9] is None  # canonical_qa_id MUST stay NULL
        assert row[10] == "qa_pairs"
        assert row[11] == "101"

    # Explicit ::bigint cast is required
    assert any("source_qa_range @> %s::bigint" in q[0] for q in queries)

    # Idempotent replay inserts 0 new rows
    assert propagate_topic_claim_invalidations(
        cur,
        topic_id="t1",
        superseded_claim_id="c1",
        evidence_qa_ids=[101],
        replacement_claim_id="c2",
        reason="user_correction",
    ) == 0


# ---------------------------------------------------------------------------
# 2. Legacy / uncited Yin paragraph & premise-linked suppression
# ---------------------------------------------------------------------------


def test_filter_recalled_suppresses_legacy_and_premise_and_explicit_yin_id():
    t_old = datetime(2026, 12, 18, 0, 0, 0, tzinfo=timezone.utc)
    t_ret = datetime(2026, 12, 19, 0, 0, 0, tzinfo=timezone.utc)
    t_new = datetime(2026, 12, 20, 0, 0, 0, tzinfo=timezone.utc)

    class _Cur:
        def __init__(self):
            self._one = None
            self._many = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            p = tuple(params or ())
            self._one = None
            self._many = []
            if "to_regclass('public.yin_topic_revisions')" in s or p == ("public.yin_topic_revisions",):
                self._one = ("public.yin_topic_revisions",)
            elif s.startswith("SELECT to_regclass") and p == ("public.derived_memory_invalidations",):
                self._one = ("public.derived_memory_invalidations",)
            elif s.startswith("SELECT to_regclass") and p == ("public.topics",):
                self._one = ("public.topics",)
            elif s.startswith("SELECT to_regclass") and p == ("public.topic_claims",):
                self._one = None
            elif "FROM public.derived_memory_invalidations WHERE derived_kind = %s" in s:
                self._many = [("99",)]
            elif "SELECT MAX(created_at) FROM public.derived_memory_invalidations" in s:
                self._one = (t_ret,)
            elif "COALESCE(BOOL_OR(consumed_version IS NULL), FALSE)" in s:
                self._one = (True, t_ret)
            elif "SELECT title FROM public.topics" in s:
                self._many = [("LegacyOldTopic",)]

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    class _Conn:
        def cursor(self):
            return _Cur()

    hits = [
        {"id": 99, "content": "explicitly invalidated", "created_at": t_new.isoformat()},
        {"id": 100, "content": "old uncited legacy claim", "created_at": t_old.isoformat()},
        {
            "id": 101,
            "content": "<!-- premise: topic/LegacyOldTopic -->\nstill mentions old topic",
            "created_at": t_new.isoformat(),
        },
        {"id": 102, "content": "fresh valid uncited paragraph", "created_at": t_new.isoformat()},
    ]
    kept = rev.filter_recalled(_Conn(), hits)
    assert [h["id"] for h in kept] == [102]


def test_filter_recalled_keeps_legacy_when_no_retirements_or_invalidations():
    class _Cur:
        def __init__(self):
            self._one = None
            self._many = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            p = tuple(params or ())
            self._one = None
            self._many = []
            if "to_regclass('public.yin_topic_revisions')" in s or p == ("public.yin_topic_revisions",):
                self._one = ("public.yin_topic_revisions",)
            elif s.startswith("SELECT to_regclass") and p == ("public.derived_memory_invalidations",):
                self._one = ("public.derived_memory_invalidations",)
            elif "COALESCE(BOOL_OR(consumed_version IS NULL), FALSE)" in s:
                self._one = (False, None)
            elif "SELECT MAX(created_at)" in s:
                self._one = (None,)

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    class _Conn:
        def cursor(self):
            return _Cur()

    hits = [{"id": 1, "content": "healthy legacy paragraph", "created_at": "2026-12-10T00:00:00+00:00"}]
    assert rev.filter_recalled(_Conn(), hits) == hits


# ---------------------------------------------------------------------------
# 3. Observer prev_id chain walk & identity_layer filtering
# ---------------------------------------------------------------------------


def test_select_admissible_observer_note_walks_past_invalidated():
    t1 = datetime(2026, 12, 18, 0, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 19, 0, 0, 0, tzinfo=timezone.utc)
    notes = {
        2: (2, "v2", "STALE_NOTE", None, [], t2, 1),
        1: (1, "v1", "VALID_NOTE", None, [], t1, None),
    }

    class _Cur:
        def __init__(self):
            self._one = None
            self._many = []

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            p = tuple(params or ())
            self._one = None
            self._many = []
            if s.startswith("SELECT to_regclass") and p == ("public.derived_memory_invalidations",):
                self._one = ("public.derived_memory_invalidations",)
            elif "SELECT derived_id FROM public.derived_memory_invalidations" in s:
                self._many = [("2",)]
            elif "ORDER BY id DESC LIMIT 1" in s:
                self._one = notes[2]
            elif "WHERE id = %s" in s:
                self._one = notes.get(p[0])

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    row, sup = select_admissible_observer_note(_Cur(), notes_table="observation_notes")
    assert sup.degraded is False
    assert row is not None and row[0] == 1 and row[2] == "VALID_NOTE"


def test_observer_filter_identity_layer_keeps_1arg_loader_signature(tmp_path):
    y_dir = tmp_path / "y"
    y_dir.mkdir(parents=True)
    y_file = y_dir / "y_2026-12-19_000000.md"
    y_file.write_text("# 印\n- 有效条目【依据:R1】\n- 失效条目【依据:R2】\n", encoding="utf-8")

    # 1-arg _load_identity_layer remains unchanged
    loaded = observer_mod._load_identity_layer({"basePath": str(tmp_path)})
    assert "失效条目" in loaded

    fp1 = rev.Source("active", (10,), text="有效条目", kind="fact", title="T1").fingerprint

    class _Cur:
        def __init__(self):
            self._one = None
            self._many = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            p = tuple(params or ())
            self._one = None
            self._many = []
            if "to_regclass('public.yin_topic_revisions')" in s or p == ("public.yin_topic_revisions",):
                self._one = ("public.yin_topic_revisions",)
            elif "FROM public.yin_topic_revisions WHERE revision_id=ANY(%s)" in s:
                self._many = [(1, "t1"), (2, "t2")]
            elif "FROM public.yin_topic_revisions" in s and "DISTINCT ON" in s:
                self._many = [("t1", "c1", 1, fp1), ("t2", "c2", 2, "fp2")]
            elif "FROM public.topic_claims c" in s:
                self._many = [
                    ("t1", "c1", "active", "T1", "active", "有效条目", "fact", None, "", [10]),
                    ("t2", "c2", "active", "T2", "superseded", "失效条目", "fact", None, "c3", [11]),
                ]
            elif "FROM public.conversation_stream s" in s:
                self._many = []
            elif s.startswith("SELECT to_regclass") and p == ("public.derived_memory_invalidations",):
                self._one = None

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    class _Conn:
        def cursor(self):
            return _Cur()

    filtered = observer_mod._filter_identity_layer_for_observer(
        loaded, pg=_Conn(), cfg={"basePath": str(tmp_path)}
    )
    assert "有效条目" in filtered
    assert "失效条目" not in filtered


# ---------------------------------------------------------------------------
# 4. Dependency manifest, read-time suspension & MemoryInjector dedupe clearing
# ---------------------------------------------------------------------------


def test_dependency_manifest_suspension_preserves_disk_and_clears_dedupe(tmp_path):
    id_text = "我是合成身份核心，服务于长期协作与真值校验。"
    sit_text = (
        "## 活跃主题\n- 合成占位主题条目。\n\n"
        "## 当前关注与待办\n- 合成占位待办条目。\n\n"
        "## 状态速记\n- 合成占位状态条目。\n"
    )
    id_path = tmp_path / "identity_block.md"
    sit_path = tmp_path / "situation_overview.md"
    id_path.write_text(id_text, encoding="utf-8")
    sit_path.write_text(sit_text, encoding="utf-8")

    record_artifact_dependency(
        tmp_path,
        "identity_block",
        content=id_text,
        yin_version="2026-12-19_000000",
        topic_ids=["t_1"],
        max_revision_id=10,
        invalidation_count=0,
    )
    record_artifact_dependency(
        tmp_path,
        "situation_overview",
        content=sit_text,
        yin_version="2026-12-19_000000",
        topic_ids=["t_1"],
        max_revision_id=10,
        invalidation_count=0,
    )

    state = {"invalidated_t1": False}

    class _Cur:
        def __init__(self):
            self._one = None
            self._many = []

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            p = tuple(params or ())
            self._one = None
            self._many = []
            if "to_regclass('public.yin_topic_revisions')" in s or p == ("public.yin_topic_revisions",):
                self._one = ("public.yin_topic_revisions",)
            elif s.startswith("SELECT to_regclass") and p == ("public.derived_memory_invalidations",):
                self._one = ("public.derived_memory_invalidations",)
            elif s.startswith("SELECT to_regclass") and p == ("public.topics",):
                self._one = ("public.topics",)
            elif "FROM public.derived_memory_invalidations WHERE derived_kind = 'topic'" in s:
                self._one = (1,) if state["invalidated_t1"] else None
            elif "FROM public.topics WHERE topic_id = ANY(%s) AND status <> 'active'" in s:
                self._one = None
            elif "FROM public.yin_topic_revisions" in s and "revision_kind = ANY(%s)" in s:
                self._one = (1,) if state["invalidated_t1"] else None
            elif "SELECT COUNT(*), MAX(created_at)" in s:
                self._one = (1, datetime.now(timezone.utc)) if state["invalidated_t1"] else (0, None)

        def fetchone(self):
            return self._one

        def fetchall(self):
            return list(self._many)

    class _Conn:
        autocommit = True

        def cursor(self):
            return _Cur()

    class _Lease:
        def __init__(self):
            self.connection = _Conn()

        def close(self):
            return None

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()
            return False

    class _Pool:
        def lease(self, timeout=None):
            return _Lease()

    core = V3Core.__new__(V3Core)
    core.config = {"basePath": str(tmp_path)}
    core._pg_pool = _Pool()
    core._pg = None
    core._identity_block = None
    core._identity_block_mtime = 0.0
    core._situation_overview = None
    core._situation_overview_mtime = 0.0
    core._e1_scheduler = None
    core._session_contexts = {}
    core.prefetch_to_context_block = lambda *a, **kw: ""

    injector = MemoryInjector(core, strategy="identity_first")
    # 1. Healthy: both inject and populate mtime cache
    ctx_healthy = injector.build_context("hello", session_id="")
    assert id_text in ctx_healthy
    assert "活跃主题" in ctx_healthy
    assert core._identity_block is not None
    assert core._situation_overview is not None

    # 2. Invalidate t_1: even with cached mtime, both MUST suspend immediately
    state["invalidated_t1"] = True
    freshness = check_artifact_freshness(
        core._pg_pool,
        tmp_path,
        "identity_block",
        content_sha256_hex=content_sha256(id_text),
        file_mtime=id_path.stat().st_mtime,
    )
    assert freshness.stale is True

    ctx_stale = injector.build_context("hello", session_id="")
    assert ctx_stale == ""
    assert injector._last_identity_injected == ""
    assert injector._last_situation_injected == ""
    assert injector.last_derived_context_status["identity_block"]["stale"] is True
    assert injector.last_derived_context_status["situation_overview"]["stale"] is True
    # Disk files preserved verbatim
    assert id_path.read_text(encoding="utf-8") == id_text
    assert sit_path.read_text(encoding="utf-8") == sit_text


# ---------------------------------------------------------------------------
# 5. E1Scheduler on-demand rebuild under lock & cooldown
# ---------------------------------------------------------------------------


def test_scheduler_on_demand_rebuild_respects_lock_and_cooldown(tmp_path):
    now = datetime.now(timezone.utc)
    state_file = tmp_path / "state.json"
    # Ran 10s ago -> within REBUILD_MIN_COOLDOWN_SECONDS (30s)
    state_file.write_text(
        json.dumps({"processed": {"lastE1Run": (now - timedelta(seconds=10)).isoformat()}}),
        encoding="utf-8",
    )
    request_derived_rebuild(tmp_path, reason="topic_correct_claim", topic_id="t1")
    assert has_pending_derived_rebuild(tmp_path) is not None

    calls = 0

    class _Lock:
        def acquire(self):
            return {"granted": True, "owner": "test"}

        def release(self):
            return None

    def _cb():
        nonlocal calls
        calls += 1
        # Advance lastE1Run and clear pending_rebuild on completion
        state_file.write_text(
            json.dumps({"processed": {"lastE1Run": datetime.now(timezone.utc).isoformat()}}),
            encoding="utf-8",
        )
        clear_pending_derived_rebuild(tmp_path, rebuilt_version="v_rebuilt")
        return "E1 完成"

    sched = E1Scheduler(state_dir=tmp_path, callback=_cb, lock_provider=_Lock())
    # Cooldown blocks immediate rerun
    out_cool = sched.tick()
    assert out_cool["ran"] is False
    assert calls == 0

    # Move lastE1Run back > cooldown (e.g. 120s ago), still < 24h period
    state_file.write_text(
        json.dumps({"processed": {"lastE1Run": (now - timedelta(seconds=120)).isoformat()}}),
        encoding="utf-8",
    )
    request_derived_rebuild(tmp_path, reason="topic_correct_claim", topic_id="t1")
    out_run = sched.tick()
    assert out_run["ran"] is True
    assert out_run["trigger"] == "derived_rebuild"
    assert calls == 1
    assert has_pending_derived_rebuild(tmp_path) is None
    assert (tmp_path / DEPS_MANIFEST_FILENAME).exists()
    manifest = read_dependency_manifest(tmp_path)
    assert manifest.get("last_rebuilt_version") == "v_rebuilt"
