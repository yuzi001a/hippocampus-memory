# -*- coding: utf-8 -*-
"""Regression tests for canonical topic-prefix matching and centralized checkpoint invalidation loading."""
from __future__ import annotations

import contextlib
import time
from types import SimpleNamespace
from typing import Any

import pytest

from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
from v3core.injector import MemoryInjector
from v3core.memory_scope import ReadContext
from v3core.revision_guard import (
    CheckpointInvalidations,
    filter_stale_checkpoint,
    load_checkpoint_invalidations,
)
from v3core.session_checkpoint import SessionCheckpoint
from v3core.task_handoff import build_task_handoff_from_store


class _FakeInvalidationCursor:
    def __init__(
        self,
        *,
        reg: tuple[Any, ...] = (
            "public.explicit_memories",
            "public.memory_relations",
            "public.derived_memory_invalidations",
        ),
        archived_memories: list[tuple[str]] = (),
        relation_memories: list[tuple[str]] = (),
        topic_ids: list[tuple[str]] = (),
        qa_ids: list[tuple[int]] = (),
        raise_on_execute: Exception | None = None,
    ) -> None:
        self._reg = reg
        self._archived = list(archived_memories)
        self._relations = list(relation_memories)
        self._topics = list(topic_ids)
        self._qas = list(qa_ids)
        self._raise_on_execute = raise_on_execute
        self._last_sql = ""

    def execute(self, sql: str, params: Any = None) -> None:
        if self._raise_on_execute is not None:
            raise self._raise_on_execute
        self._last_sql = " ".join(str(sql).split())

    def fetchone(self) -> tuple[Any, ...] | None:
        if "to_regclass" in self._last_sql:
            return self._reg
        return None

    def fetchall(self) -> list[tuple[Any, ...]]:
        sql = self._last_sql
        if "FROM public.explicit_memories WHERE status = 'archived'" in sql:
            return list(self._archived)
        if "FROM public.memory_relations" in sql:
            return list(self._relations)
        if "SELECT derived_id FROM public.derived_memory_invalidations" in sql:
            return list(self._topics)
        if "SELECT DISTINCT canonical_qa_id FROM public.derived_memory_invalidations" in sql:
            return list(self._qas)
        return []

    def close(self) -> None:
        return None


class _FakeInvalidationPg:
    def __init__(self, cursor_factory) -> None:
        self._cursor_factory = cursor_factory
        self.lease_count = 0

    @contextlib.contextmanager
    def lease(self, timeout: float = 5.0):
        self.lease_count += 1
        cur = self._cursor_factory()
        yield SimpleNamespace(cursor=lambda: cur)


@pytest.mark.parametrize("inv_entry", ["topic_42", "42", "topic:42"])
@pytest.mark.parametrize("citation", ["topic_42", "topic:42"])
def test_filter_stale_checkpoint_matches_canonical_numeric_topic_prefixes(inv_entry: str, citation: str):
    cp = {
        "checkpoint_id": "cp_num",
        "summary": f"Follow up on {citation} before shipping",
    }
    is_stale, refs = filter_stale_checkpoint(cp, invalidated_topic_ids=[inv_entry])
    assert is_stale is True
    assert refs == ["topic:42"]


@pytest.mark.parametrize("inv_entry", ["topic_t_abc12345", "t_abc12345", "topic:t_abc12345"])
@pytest.mark.parametrize("citation", ["topic_t_abc12345", "topic:t_abc12345"])
def test_filter_stale_checkpoint_matches_canonical_slug_topic_prefixes(inv_entry: str, citation: str):
    cp = {
        "checkpoint_id": "cp_slug",
        "evidence_refs": [citation],
        "summary": f"Continue {citation}",
    }
    is_stale, refs = filter_stale_checkpoint(cp, invalidated_topic_ids=[inv_entry])
    assert is_stale is True
    assert refs == ["topic:t_abc12345"]


@pytest.mark.parametrize("inv_entry", ["topic_42", "42", "topic:42"])
def test_filter_stale_checkpoint_ignores_bare_numbers_and_substrings(inv_entry: str):
    cp = {
        "checkpoint_id": "cp_valid",
        "summary": "Fixed 42 unit tests in PR #42; checked topic_420 and my_topic_42",
        "next_steps": ["Verify 42 remaining benchmarks"],
    }
    is_stale, refs = filter_stale_checkpoint(cp, invalidated_topic_ids=[inv_entry])
    assert is_stale is False
    assert refs == []


def test_filter_stale_checkpoint_deduplicates_normalized_topic_ids():
    cp = {"summary": "Review topic_42"}
    is_stale, refs = filter_stale_checkpoint(
        cp,
        invalidated_topic_ids=["topic_42", "42", "topic:42"],
    )
    assert is_stale is True
    assert refs == ["topic:42"]


def test_load_checkpoint_invalidations_loads_all_three_sets_in_one_lease():
    pg = _FakeInvalidationPg(
        lambda: _FakeInvalidationCursor(
            archived_memories=[("mem_archived_1",)],
            relation_memories=[("mem_deadbeef1234",)],
            topic_ids=[("42",), ("t_abc12345",)],
            qa_ids=[(99,)],
        )
    )
    inv = load_checkpoint_invalidations(pg)
    assert isinstance(inv, CheckpointInvalidations)
    assert inv.topic_ids == ("42", "t_abc12345")
    assert inv.memory_ids == ("mem_archived_1", "mem_deadbeef1234")
    assert inv.superseded_qa_ids == (99,)
    assert pg.lease_count == 1


def test_load_checkpoint_invalidations_propagates_deadline_and_fails_open_on_db_error():
    expired = PrefetchDeadline(deadline=time.monotonic() - 1.0)
    with pytest.raises(PrefetchDeadlineExceeded):
        load_checkpoint_invalidations(object(), deadline=expired)

    pg_pde = _FakeInvalidationPg(
        lambda: _FakeInvalidationCursor(raise_on_execute=PrefetchDeadlineExceeded("query timed out"))
    )
    with pytest.raises(PrefetchDeadlineExceeded):
        load_checkpoint_invalidations(pg_pde)

    pg_err = _FakeInvalidationPg(
        lambda: _FakeInvalidationCursor(raise_on_execute=RuntimeError("db connection lost"))
    )
    assert load_checkpoint_invalidations(pg_err) == CheckpointInvalidations()


@pytest.mark.parametrize(
    "checkpoint_payload",
    [
        {
            "checkpoint_id": "cp_withdrawn_mem",
            "session_id": "s1",
            "goal": "Resume work",
            "evidence_refs": ["mem_deadbeef1234"],
        },
        {
            "checkpoint_id": "cp_archived_mem",
            "session_id": "s1",
            "goal": "Resume work",
            "summary": "Based on mem_archived_1",
        },
        {
            "checkpoint_id": "cp_superseded_qa",
            "session_id": "s1",
            "goal": "Resume work",
            "evidence_refs": ["qa_99"],
        },
        {
            "checkpoint_id": "cp_invalid_topic_num",
            "session_id": "s1",
            "goal": "Resume work",
            "summary": "Follow up on topic_42",
        },
        {
            "checkpoint_id": "cp_invalid_topic_slug",
            "session_id": "s1",
            "goal": "Resume work",
            "summary": "Follow up on topic_t_abc12345",
        },
    ],
)
def test_injector_session_checkpoint_suppresses_withdrawn_mem_superseded_qa_and_invalidated_topics(
    tmp_path, checkpoint_payload: dict[str, Any]
):
    pg = _FakeInvalidationPg(
        lambda: _FakeInvalidationCursor(
            archived_memories=[("mem_archived_1",)],
            relation_memories=[("mem_deadbeef1234",)],
            topic_ids=[("42",), ("t_abc12345",)],
            qa_ids=[(99,)],
        )
    )
    fake_core = SimpleNamespace(
        _config={"basePath": str(tmp_path)},
        pg=pg,
        get_latest_session_checkpoint=lambda *a, **k: checkpoint_payload,
    )
    inj = MemoryInjector(fake_core)
    assert inj._get_session_checkpoint("s1") == ("", "")
    assert pg.lease_count == 1


def test_injector_session_checkpoint_preserves_valid_checkpoint_with_bare_numbers(tmp_path):
    pg = _FakeInvalidationPg(
        lambda: _FakeInvalidationCursor(
            archived_memories=[("mem_archived_1",)],
            relation_memories=[("mem_deadbeef1234",)],
            topic_ids=[("42",)],
            qa_ids=[(99,)],
        )
    )
    valid_cp = {
        "checkpoint_id": "cp_valid_42",
        "session_id": "s1",
        "goal": "Finish test suite",
        "summary": "Fixed 42 unit tests in PR #42",
    }
    fake_core = SimpleNamespace(
        _config={"basePath": str(tmp_path)},
        pg=pg,
        get_latest_session_checkpoint=lambda *a, **k: valid_cp,
    )
    inj = MemoryInjector(fake_core)
    cp_id, block = inj._get_session_checkpoint("s1")
    assert cp_id == "cp_valid_42"
    assert "Fixed 42 unit tests in PR #42" in block
    assert pg.lease_count == 1


def test_injector_and_handoff_both_consume_shared_invalidation_loader(tmp_path, monkeypatch):
    calls: list[tuple[str, Any]] = []

    def _spy_loader(pg: Any, *, deadline: Any = None) -> CheckpointInvalidations:
        calls.append(("load_checkpoint_invalidations", deadline))
        return CheckpointInvalidations(
            topic_ids=("42",),
            memory_ids=("mem_deadbeef1234",),
            superseded_qa_ids=(99,),
        )

    monkeypatch.setattr("v3core.revision_guard.load_checkpoint_invalidations", _spy_loader)
    monkeypatch.setattr("v3core.task_handoff.load_checkpoint_invalidations", _spy_loader)
    monkeypatch.setattr("v3core.task_handoff._load_scoped_explicit_evidence", lambda pg, read_context=None: [])

    stale_cp_dict = {
        "checkpoint_id": "cp_shared_1",
        "session_id": "s1",
        "goal": "Use mem_deadbeef1234",
        "evidence_refs": ["mem_deadbeef1234"],
        "created_at": "2026-12-14T11:00:00+00:00",
        "project_id": "proj-a",
        "scope": "project",
    }
    live = PrefetchDeadline(budget_s=5.0)
    fake_core = SimpleNamespace(
        _config={"basePath": str(tmp_path)},
        pg=object(),
        get_latest_session_checkpoint=lambda *a, **k: stale_cp_dict,
    )
    inj = MemoryInjector(fake_core)
    assert inj._get_session_checkpoint("s1", deadline=live) == ("", "")

    monkeypatch.setattr(
        "v3core.task_handoff.load_latest_checkpoint",
        lambda *a, **k: SessionCheckpoint.from_dict(stale_cp_dict),
    )
    pkt = build_task_handoff_from_store(
        object(),
        session_id="s1",
        read_context=ReadContext(project_id="proj-a"),
    )
    assert pkt.goal == ""
    assert pkt.superseded_checkpoint_fields[0]["reason"] == "invalidated_artifact_ref"
    assert "memory:mem_deadbeef1234" in pkt.superseded_checkpoint_fields[0]["refs"]
    assert calls == [
        ("load_checkpoint_invalidations", live),
        ("load_checkpoint_invalidations", None),
    ]
