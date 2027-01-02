# -*- coding: utf-8 -*-
"""Regression tests for symmetric session owner checks across all four core read paths.

Covers:
  1. ``memory_scope.is_visible``
  2. ``memory_scope.qa_scope_sql_filter`` (+ ``session_scope_sql_predicate``)
  3. ``active_memory_store._read_scope_filter`` and ``_row_visible_for_read_context``
  4. ``task_handoff._explicit_evidence_scope_sql`` (and ``build_task_handoff``)
"""
from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

import pytest

from v3core.active_memory_store import _read_scope_filter, _row_visible_for_read_context
from v3core.memory_scope import (
    MemoryScope,
    ReadContext,
    can_mutate,
    is_visible,
    qa_scope_sql_filter,
    session_scope_sql_predicate,
)
from v3core.task_handoff import HandoffEvidence, _explicit_evidence_scope_sql, assemble_task_handoff


# ── Helpers to execute generated PG SQL predicates against in-memory SQLite ──


def _sqlite_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.create_function("btrim", 1, lambda s: None if s is None else str(s).strip())
    conn.create_function("BTRIM", 1, lambda s: None if s is None else str(s).strip())
    conn.create_function("json_get_text", 2, _json_get_text)
    conn.create_function("json_has_key", 2, _json_has_key)
    return conn


def _json_get_text(raw: Any, key: str) -> str | None:
    if raw is None:
        return None
    obj = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(obj, dict):
        return None
    val = obj.get(key)
    return None if val is None else str(val)


def _json_has_key(raw: Any, key: str) -> int:
    if raw is None:
        return 0
    obj = json.loads(raw) if isinstance(raw, str) else raw
    return int(isinstance(obj, dict) and key in obj)


def _pg_sql_to_sqlite(sql: str, params: tuple[Any, ...] | list[Any]) -> tuple[str, list[Any]]:
    """Translate parameterized PG JSONB/array snippets used in scope filters to SQLite."""
    # Replace ``col->>'key'`` -> ``json_get_text(col, 'key')``
    translated = re.sub(
        r"([a-zA-Z_][a-zA-Z0-9_.]*)->>'([^']+)'",
        r"json_get_text(\1, '\2')",
        sql,
    )
    # Replace ``col ? 'key'`` -> ``json_has_key(col, 'key') = 1``
    translated = re.sub(
        r"([a-zA-Z_][a-zA-Z0-9_.]*)\s*\?\s*'([^']+)'",
        r"json_has_key(\1, '\2') = 1",
        translated,
    )
    # Replace ``= ANY(%s::text[])`` or ``= ANY(%s)`` with ``IN (?, ...)``
    out_params: list[Any] = []
    param_iter = iter(params)

    def _replace_any(match: re.Match[str]) -> str:
        arr = list(next(param_iter))
        if not arr:
            return "IN (SELECT 1 WHERE 0)"
        out_params.extend(arr)
        return "IN (" + ", ".join("?" for _ in arr) + ")"

    # Walk tokens in order so parameter ordering is preserved verbatim.
    token_re = re.compile(r"=\s*ANY\(%s(?:::text\[\])?\)|%s")
    pieces: list[str] = []
    last = 0
    for m in token_re.finditer(translated):
        pieces.append(translated[last : m.start()])
        if m.group(0) == "%s":
            out_params.append(next(param_iter))
            pieces.append("?")
        else:
            pieces.append(_replace_any(m))
        last = m.end()
    pieces.append(translated[last:])
    return "".join(pieces), out_params


# ── Shared test matrix ───────────────────────────────────────────────────────

_SESSION_RECORDS: list[tuple[str, dict[str, Any]]] = [
    ("legacy_session_only", {"scope": "session", "session_id": "main"}),
    ("legacy_empty_owners", {"scope": "session", "session_id": "main", "project_id": "", "agent_id": ""}),
    ("proj_a_only", {"scope": "session", "session_id": "main", "project_id": "proj-a"}),
    ("proj_b_only", {"scope": "session", "session_id": "main", "project_id": "proj-b"}),
    ("ag_1_only", {"scope": "session", "session_id": "main", "agent_id": "ag-1"}),
    ("ag_2_only", {"scope": "session", "session_id": "main", "agent_id": "ag-2"}),
    ("proj_a_ag_1", {"scope": "session", "session_id": "main", "project_id": "proj-a", "agent_id": "ag-1"}),
    ("proj_a_ag_2", {"scope": "session", "session_id": "main", "project_id": "proj-a", "agent_id": "ag-2"}),
    ("proj_b_ag_1", {"scope": "session", "session_id": "main", "project_id": "proj-b", "agent_id": "ag-1"}),
    ("other_session_same_owner", {"scope": "session", "session_id": "other", "project_id": "proj-a", "agent_id": "ag-1"}),
]

_READERS: list[tuple[str, ReadContext, set[str]]] = [
    (
        "full_proj_a_ag_1",
        ReadContext(project_id="proj-a", agent_id="ag-1", session_id="main"),
        {"legacy_session_only", "legacy_empty_owners", "proj_a_only", "ag_1_only", "proj_a_ag_1"},
    ),
    (
        "full_proj_b_ag_1",
        ReadContext(project_id="proj-b", agent_id="ag-1", session_id="main"),
        {"legacy_session_only", "legacy_empty_owners", "proj_b_only", "ag_1_only", "proj_b_ag_1"},
    ),
    (
        "full_proj_a_ag_2",
        ReadContext(project_id="proj-a", agent_id="ag-2", session_id="main"),
        {"legacy_session_only", "legacy_empty_owners", "proj_a_only", "ag_2_only", "proj_a_ag_2"},
    ),
    (
        "agent_only_ag_1",
        ReadContext(agent_id="ag-1", session_id="main"),
        {"legacy_session_only", "legacy_empty_owners", "ag_1_only"},
    ),
    (
        "project_only_proj_a",
        ReadContext(project_id="proj-a", session_id="main"),
        {"legacy_session_only", "legacy_empty_owners", "proj_a_only"},
    ),
    (
        "session_only_main",
        ReadContext(session_id="main"),
        {"legacy_session_only", "legacy_empty_owners"},
    ),
    (
        "no_session_id",
        ReadContext(project_id="proj-a", agent_id="ag-1"),
        set(),
    ),
    (
        "different_session_id",
        ReadContext(project_id="proj-a", agent_id="ag-1", session_id="other"),
        {"other_session_same_owner"},
    ),
]


# ── 1. memory_scope.is_visible ───────────────────────────────────────────────


@pytest.mark.parametrize("reader_name,reader,expected_visible", _READERS)
def test_is_visible_enforces_symmetric_session_owner_checks(
    reader_name: str,
    reader: ReadContext,
    expected_visible: set[str],
):
    actual: set[str] = set()
    for name, rec in _SESSION_RECORDS:
        ms = MemoryScope(
            scope=rec["scope"],
            session_id=rec.get("session_id", ""),
            project_id=rec.get("project_id", ""),
            agent_id=rec.get("agent_id", ""),
        )
        vis = is_visible(ms, reader)
        mut_ok, _ = can_mutate(ms, reader)
        assert vis is mut_ok, f"{reader_name}/{name}: is_visible ({vis}) != can_mutate ({mut_ok})"
        if vis:
            actual.add(name)
    assert actual == expected_visible, f"{reader_name}: expected {expected_visible}, got {actual}"


# ── 2. memory_scope.qa_scope_sql_filter & session_scope_sql_predicate ────────


def test_session_scope_sql_predicate_fails_closed_without_session_id():
    sql, params = session_scope_sql_predicate(
        ReadContext(project_id="proj-a", agent_id="ag-1", session_id=""),
        scope_expr="q.scope",
        session_expr="q.session_id",
        project_expr="q.project_id",
        agent_expr="q.agent_id",
    )
    assert sql == "FALSE"
    assert params == ()


@pytest.mark.parametrize("reader_name,reader,expected_visible", _READERS)
def test_qa_scope_sql_filter_enforces_session_owner_isolation(
    reader_name: str,
    reader: ReadContext,
    expected_visible: set[str],
):
    conn = _sqlite_conn()
    conn.execute(
        "CREATE TABLE qa_pairs (name TEXT, scope TEXT, session_id TEXT, project_id TEXT, agent_id TEXT)"
    )
    for name, rec in _SESSION_RECORDS:
        conn.execute(
            "INSERT INTO qa_pairs VALUES (?, ?, ?, ?, ?)",
            (
                name,
                rec["scope"],
                rec.get("session_id"),
                rec.get("project_id"),
                rec.get("agent_id"),
            ),
        )
    # Also verify whitespace-only owner values behave as unattributed legacy rows
    conn.execute(
        "INSERT INTO qa_pairs VALUES (?, ?, ?, ?, ?)",
        ("legacy_whitespace_owners", "session", "main", "   ", "  "),
    )

    sql_pg, params_pg = qa_scope_sql_filter(reader, alias="q")
    assert "lower(btrim(q.scope))" not in sql_pg
    sql_lite, params_lite = _pg_sql_to_sqlite(sql_pg, params_pg)
    rows = {
        r[0]
        for r in conn.execute(f"SELECT q.name FROM qa_pairs q WHERE {sql_lite}", params_lite).fetchall()
    }
    expected = set(expected_visible)
    if reader.session_id == "main":
        expected.add("legacy_whitespace_owners")
    assert rows == expected, f"{reader_name}: SQL={sql_pg!r} params={params_pg!r} got={rows}"


# ── 3. active_memory_store._read_scope_filter & _row_visible_for_read_context ─


def test_active_memory_read_scope_filter_and_row_visible_parity():
    extra_records: list[tuple[str, dict[str, Any]]] = [
        *_SESSION_RECORDS,
        ("legacy_project_key", {"scope": "session", "session_id": "main", "project": "proj-a"}),
        ("legacy_agent_key", {"scope": "session", "session_id": "main", "agent": "ag-1"}),
        ("legacy_other_project_key", {"scope": "session", "session_id": "main", "project": "proj-b"}),
        ("global_row", {"scope": "global"}),
        ("project_a_row", {"scope": "project", "project_id": "proj-a"}),
        ("agent_1_row", {"scope": "agent", "agent_id": "ag-1"}),
        ("unscoped_legacy_row", {}),
    ]

    conn = _sqlite_conn()
    conn.execute("CREATE TABLE explicit_memories (name TEXT, provenance TEXT)")
    for name, prov in extra_records:
        conn.execute("INSERT INTO explicit_memories VALUES (?, ?)", (name, json.dumps(prov)))

    readers_to_check: list[tuple[str, ReadContext]] = [
        *[(n, r) for n, r, _ in _READERS],
        ("default_unscoped_ctx", ReadContext()),
        ("unrestricted_ctx", ReadContext(unrestricted=True)),
        (
            "session_only_include_scopes",
            ReadContext(project_id="proj-a", agent_id="ag-1", session_id="main", include_scopes=("session",)),
        ),
        (
            "agent_only_include_session",
            ReadContext(agent_id="ag-1", session_id="main", include_scopes=("session",)),
        ),
    ]

    for reader_name, reader in readers_to_check:
        sql_suffix, params_pg = _read_scope_filter(reader)
        sql_lite, params_lite = _pg_sql_to_sqlite(f"1=1{sql_suffix}", params_pg)
        sql_visible = {
            r[0]
            for r in conn.execute(
                f"SELECT name FROM explicit_memories WHERE {sql_lite}", params_lite
            ).fetchall()
        }
        py_visible = {
            name
            for name, prov in extra_records
            if _row_visible_for_read_context({"provenance": prov}, reader)
        }
        assert sql_visible == py_visible, (
            f"{reader_name}: SQL/Python mismatch! sql_only={sql_visible - py_visible}, "
            f"py_only={py_visible - sql_visible}, sql={sql_suffix!r}, params={params_pg!r}"
        )

    # Explicit checks for the previously leaking cases
    agent_only = ReadContext(agent_id="ag-1", session_id="main")
    assert _row_visible_for_read_context(
        {"provenance": {"scope": "session", "session_id": "main", "project_id": "proj-a", "agent_id": "ag-1"}},
        agent_only,
    ) is False
    assert _row_visible_for_read_context(
        {"provenance": {"scope": "session", "session_id": "main", "project_id": "proj-a"}},
        agent_only,
    ) is False
    assert _row_visible_for_read_context(
        {"provenance": {"scope": "session", "session_id": "main", "agent_id": "ag-1"}},
        agent_only,
    ) is True
    assert _row_visible_for_read_context(
        {"provenance": {"scope": "session", "session_id": "main"}},
        agent_only,
    ) is True

    proj_only = ReadContext(project_id="proj-a", session_id="main")
    assert _row_visible_for_read_context(
        {"provenance": {"scope": "session", "session_id": "main", "project_id": "proj-a", "agent_id": "ag-1"}},
        proj_only,
    ) is False
    assert _row_visible_for_read_context(
        {"provenance": {"scope": "session", "session_id": "main", "project_id": "proj-a"}},
        proj_only,
    ) is True


# ── 4. task_handoff._explicit_evidence_scope_sql & build_task_handoff ────────


@pytest.mark.parametrize("reader_name,reader,expected_visible", _READERS)
def test_explicit_evidence_scope_sql_enforces_session_owner_isolation(
    reader_name: str,
    reader: ReadContext,
    expected_visible: set[str],
):
    conn = _sqlite_conn()
    conn.execute("CREATE TABLE explicit_memories (name TEXT, provenance TEXT)")
    for name, rec in _SESSION_RECORDS:
        conn.execute("INSERT INTO explicit_memories VALUES (?, ?)", (name, json.dumps(rec)))

    sql_pg, params_pg = _explicit_evidence_scope_sql(reader, alias="m")
    sql_lite, params_lite = _pg_sql_to_sqlite(sql_pg, params_pg)
    rows = {
        r[0]
        for r in conn.execute(
            f"SELECT m.name FROM explicit_memories m WHERE {sql_lite}", params_lite
        ).fetchall()
    }
    assert rows == expected_visible, f"{reader_name}: SQL={sql_pg!r} params={params_pg!r} got={rows}"


def test_build_task_handoff_excludes_colliding_session_evidence():
    evidence = [
        HandoffEvidence(
            source_id="ev_own",
            kind="explicit_memory",
            summary="Project A secret progress",
            verified=True,
            scope="session",
            project_id="proj-a",
            agent_id="ag-1",
            session_id="main",
        ),
        HandoffEvidence(
            source_id="ev_other_proj",
            kind="explicit_memory",
            summary="Project B colliding session secret",
            verified=True,
            scope="session",
            project_id="proj-b",
            agent_id="ag-1",
            session_id="main",
        ),
        HandoffEvidence(
            source_id="ev_other_agent",
            kind="explicit_memory",
            summary="Agent 2 colliding session secret",
            verified=True,
            scope="session",
            project_id="proj-a",
            agent_id="ag-2",
            session_id="main",
        ),
        HandoffEvidence(
            source_id="ev_legacy",
            kind="explicit_memory",
            summary="Legacy session-only note",
            verified=True,
            scope="session",
            session_id="main",
        ),
    ]
    reader_a = ReadContext(project_id="proj-a", agent_id="ag-1", session_id="main")
    bundle = assemble_task_handoff(
        task_id="t1",
        reliable_evidence=evidence,
        read_context=reader_a,
    )
    visible_ids = {item["source_id"] for item in bundle.relevant_background}
    assert visible_ids == {"ev_own", "ev_legacy"}
    assert bundle.skipped_by_scope == 2
