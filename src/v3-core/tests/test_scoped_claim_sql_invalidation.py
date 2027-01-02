# -*- coding: utf-8 -*-
"""Unit tests for unified scoped claim SQL, invalidation filtering, and context wiring."""
from __future__ import annotations

import contextlib
from types import SimpleNamespace
from typing import Any

import pytest

from v3core.claim_recall import fetch_claims_for_topics
from v3core.memory_scope import ReadContext
from v3core.topic_recall import TopicRecall


class _RecordingCursor:
    """In-memory fake cursor that records executed SQL and optionally evaluates scope/invalidation."""

    def __init__(
        self,
        *,
        has_evidence: bool = True,
        has_invalidations: bool = True,
        reg_tuple: tuple[Any, ...] | None = None,
        rows: list[tuple[Any, ...]] | None = None,
    ) -> None:
        self.executed: list[tuple[str, tuple[Any, ...] | None]] = []
        self._has_evidence = has_evidence
        self._has_invalidations = has_invalidations
        self._reg_tuple = reg_tuple
        self._rows = list(rows or [])
        self._one: Any = None

    def __enter__(self) -> "_RecordingCursor":
        return self

    def __exit__(self, *args: Any) -> bool:
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        norm = " ".join(str(sql).split())
        self.executed.append((norm, tuple(params) if params is not None else None))
        low = norm.lower()
        if "to_regclass('public.topic_claims')" in low:
            if self._reg_tuple is not None:
                self._one = self._reg_tuple
            else:
                self._one = (
                    "public.topic_claims",
                    "public.topic_claim_evidence" if self._has_evidence else None,
                    "public.derived_memory_invalidations" if self._has_invalidations else None,
                )

    def fetchone(self) -> Any:
        return self._one

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class _RecordingPool:
    def __init__(self, cursor: _RecordingCursor) -> None:
        self._cursor = cursor

    @contextlib.contextmanager
    def lease(self, timeout: float = 5.0):
        yield SimpleNamespace(connection=SimpleNamespace(cursor=lambda: self._cursor))


class _SimulatedClaimDB:
    """Mini relational evaluator for topic_claims + topic_claim_evidence + qa_pairs + invalidations."""

    def __init__(
        self,
        *,
        claims: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
        qa_pairs: dict[int, dict[str, Any]],
        invalidated_qa_ids: set[int] | None = None,
        has_invalidations_table: bool = True,
    ) -> None:
        self.claims = claims
        self.evidence = evidence
        self.qa_pairs = qa_pairs
        self.invalidated_qa_ids = set(invalidated_qa_ids or ())
        self.has_invalidations_table = has_invalidations_table
        self.executed: list[tuple[str, tuple[Any, ...] | None]] = []

    def _qa_visible(self, qa: dict[str, Any], sql: str, params: tuple[Any, ...]) -> bool:
        scope = str(qa.get("scope") or "").strip().lower()
        if "q.scope is null or btrim(q.scope) = '' or lower(btrim(q.scope)) = 'global'" in sql.lower():
            return scope in ("", "global")
        if "on q.id = e.qa_id and (true)" in sql.lower():
            return True
        if scope == "global" and "q.scope = 'global'" in sql.lower():
            return True
        if scope == "project" and "q.project_id = %s" in sql.lower():
            return qa.get("project_id") in params
        if scope == "agent" and "q.agent_id = %s" in sql.lower():
            return qa.get("agent_id") in params
        if scope == "session" and "q.session_id = %s" in sql.lower():
            return qa.get("session_id") in params
        return False

    def cursor(self) -> Any:
        db = self

        class _SimCur:
            def __init__(self) -> None:
                self._one: Any = None
                self._rows: list[tuple[Any, ...]] = []

            def __enter__(self) -> "_SimCur":
                return self

            def __exit__(self, *args: Any) -> bool:
                return False

            def execute(self, sql: str, params: Any = None) -> None:
                norm = " ".join(str(sql).split())
                ptup = tuple(params) if params is not None else ()
                db.executed.append((norm, ptup))
                low = norm.lower()
                if "to_regclass('public.topic_claims')" in low:
                    self._one = (
                        "public.topic_claims",
                        "public.topic_claim_evidence",
                        "public.derived_memory_invalidations" if db.has_invalidations_table else None,
                    )
                    return

                check_invalidation = "derived_memory_invalidations" in low and "not exists" in low
                inner_joins_qa = "inner join public.qa_pairs q" in low
                left_joins_qa = "left join public.qa_pairs q" in low
                joins_qa = inner_joins_qa or left_joins_qa
                allow_unlinked = "having count(e.qa_id) = 0 or count(q.id) > 0" in low
                include_superseded = "c.status = any(%s)" in low
                tids = ptup[-2] if include_superseded else ptup[-1]
                allowed_statuses = set(ptup[-1]) if include_superseded else {"active"}
                scope_params = ptup[:-2] if include_superseded else ptup[:-1]

                out: list[tuple[Any, ...]] = []
                for c in db.claims:
                    if c["topic_id"] not in tids:
                        continue
                    if c.get("status", "active") not in allowed_statuses:
                        continue
                    if c.get("kind", "fact") == "candidate":
                        continue
                    raw_ev_count = 0
                    ev_qas: list[int] = []
                    for ev in db.evidence:
                        if ev["claim_id"] != c["claim_id"] or ev.get("relation", "supports") != "supports":
                            continue
                        raw_ev_count += 1
                        qid = int(ev["qa_id"])
                        if joins_qa:
                            qa = db.qa_pairs.get(qid)
                            if qa is None or not db._qa_visible(qa, norm, scope_params):
                                continue
                        if check_invalidation and qid in db.invalidated_qa_ids:
                            continue
                        ev_qas.append(qid)
                    if inner_joins_qa and not ev_qas:
                        continue
                    if left_joins_qa and allow_unlinked and raw_ev_count > 0 and not ev_qas:
                        continue
                    if include_superseded:
                        out.append(
                            (
                                c["claim_id"],
                                c["topic_id"],
                                c["claim_text"],
                                c.get("kind", "fact"),
                                c.get("status", "active"),
                                c.get("effective_at"),
                                c.get("updated_at", "2026-12-01T00:00:00+00:00"),
                                c.get("replaced_by_claim_id", ""),
                                c.get("supersede_reason", ""),
                                c.get("superseded_at"),
                                sorted(set(ev_qas)),
                            )
                        )
                    else:
                        out.append(
                            (
                                c["claim_id"],
                                c["topic_id"],
                                c["claim_text"],
                                c.get("kind", "fact"),
                                c.get("status", "active"),
                                c.get("effective_at"),
                                c.get("updated_at", "2026-12-01T00:00:00+00:00"),
                                sorted(set(ev_qas)),
                            )
                        )
                self._rows = out

            def fetchone(self) -> Any:
                return self._one

            def fetchall(self) -> list[tuple[Any, ...]]:
                return list(self._rows)

        return _SimCur()

    @contextlib.contextmanager
    def lease(self, timeout: float = 5.0):
        yield SimpleNamespace(connection=SimpleNamespace(cursor=self.cursor))


@pytest.mark.parametrize("include_superseded", [False, True])
def test_unscoped_fetch_claims_joins_qa_pairs_with_unscoped_predicate_and_invalidation(
    include_superseded: bool,
):
    cur = _RecordingCursor(has_evidence=True, has_invalidations=True)
    fetch_claims_for_topics(
        _RecordingPool(cur),
        ["t_1"],
        include_superseded=include_superseded,
        read_context=None,
    )
    assert len(cur.executed) == 2
    probe_sql, _ = cur.executed[0]
    assert "to_regclass('public.derived_memory_invalidations')" in probe_sql

    claim_sql, params = cur.executed[1]
    assert "LEFT JOIN public.topic_claim_evidence e" in claim_sql
    assert "LEFT JOIN public.qa_pairs q ON q.id = e.qa_id AND ((q.scope IS NULL OR btrim(q.scope) = '' OR lower(btrim(q.scope)) = 'global'))" in claim_sql
    assert "HAVING COUNT(e.qa_id) = 0 OR COUNT(q.id) > 0" in claim_sql
    assert (
        "NOT EXISTS (SELECT 1 FROM public.derived_memory_invalidations d WHERE d.canonical_qa_id = e.qa_id)"
        in claim_sql
    )
    assert params is not None and params[0] == ["t_1"]


@pytest.mark.parametrize("include_superseded", [False, True])
def test_scoped_fetch_claims_includes_invalidation_filter_when_table_exists(
    include_superseded: bool,
):
    cur = _RecordingCursor(has_evidence=True, has_invalidations=True)
    fetch_claims_for_topics(
        _RecordingPool(cur),
        ["t_1"],
        include_superseded=include_superseded,
        read_context=ReadContext(project_id="proj-a"),
    )
    assert len(cur.executed) == 2
    claim_sql, params = cur.executed[1]
    assert "INNER JOIN public.topic_claim_evidence e" in claim_sql
    assert "INNER JOIN public.qa_pairs q ON q.id = e.qa_id AND (" in claim_sql
    assert "q.project_id = %s" in claim_sql
    assert (
        "NOT EXISTS (SELECT 1 FROM public.derived_memory_invalidations d WHERE d.canonical_qa_id = e.qa_id)"
        in claim_sql
    )
    assert params is not None and params[0] == "proj-a" and params[1] == ["t_1"]


def test_fetch_claims_omits_invalidation_clause_when_invalidation_table_missing():
    cur = _RecordingCursor(has_evidence=True, has_invalidations=False)
    fetch_claims_for_topics(_RecordingPool(cur), ["t_1"], read_context=ReadContext(project_id="proj-a"))
    claim_sql, _ = cur.executed[1]
    assert "derived_memory_invalidations" not in claim_sql


def test_fetch_claims_excludes_private_and_invalidated_claims_end_to_end():
    db = _SimulatedClaimDB(
        claims=[
            {"claim_id": "cl_global", "topic_id": "t_1", "claim_text": "Global fact"},
            {"claim_id": "cl_manual_unlinked", "topic_id": "t_1", "claim_text": "Manual correction without QA link"},
            {"claim_id": "cl_proj", "topic_id": "t_1", "claim_text": "Project A secret"},
            {"claim_id": "cl_agent", "topic_id": "t_1", "claim_text": "Agent 1 secret"},
            {"claim_id": "cl_sess", "topic_id": "t_1", "claim_text": "Session 1 secret"},
            {"claim_id": "cl_retracted_proj", "topic_id": "t_1", "claim_text": "Retracted project claim"},
            {"claim_id": "cl_retracted_global", "topic_id": "t_1", "claim_text": "Retracted global claim"},
            {"claim_id": "cl_mixed", "topic_id": "t_1", "claim_text": "Mixed valid and retracted"},
        ],
        evidence=[
            {"claim_id": "cl_global", "qa_id": 1},
            {"claim_id": "cl_proj", "qa_id": 2},
            {"claim_id": "cl_agent", "qa_id": 3},
            {"claim_id": "cl_sess", "qa_id": 4},
            {"claim_id": "cl_retracted_proj", "qa_id": 5},
            {"claim_id": "cl_retracted_global", "qa_id": 6},
            {"claim_id": "cl_mixed", "qa_id": 6},
            {"claim_id": "cl_mixed", "qa_id": 1},
        ],
        qa_pairs={
            1: {"scope": "global"},
            2: {"scope": "project", "project_id": "proj-a"},
            3: {"scope": "agent", "agent_id": "agent-1"},
            4: {"scope": "session", "session_id": "sess-1"},
            5: {"scope": "project", "project_id": "proj-a"},
            6: {"scope": "global"},
        },
        invalidated_qa_ids={5, 6},
    )

    # Unscoped caller sees non-invalidated global claims + authorized manual_unlinked claims;
    # zero private or retracted claims leak.
    unscoped = fetch_claims_for_topics(db, ["t_1"], read_context=None)
    unscoped_ids = {c["claim_id"] for c in unscoped.get("t_1", [])}
    assert unscoped_ids == {"cl_global", "cl_manual_unlinked", "cl_mixed"}
    mixed_claim = next(c for c in unscoped["t_1"] if c["claim_id"] == "cl_mixed")
    assert mixed_claim["evidence_qa_ids"] == [1]
    manual_claim = next(c for c in unscoped["t_1"] if c["claim_id"] == "cl_manual_unlinked")
    assert manual_claim["evidence_qa_ids"] == []

    # Scoped project caller sees global + proj-a active claims with verified in-scope evidence,
    # excluding manual_unlinked, retracted proj-a, and retracted global claims.
    scoped = fetch_claims_for_topics(db, ["t_1"], read_context=ReadContext(project_id="proj-a"))
    scoped_ids = {c["claim_id"] for c in scoped.get("t_1", [])}
    assert scoped_ids == {"cl_global", "cl_proj", "cl_mixed"}


def test_fetch_claims_fails_closed_on_false_scope_and_missing_pg_scope_columns(monkeypatch):
    cur = _RecordingCursor(has_evidence=True, has_invalidations=True)
    # 1. qa_scope_sql_filter returns FALSE -> fail closed without executing any SQL
    res_false = fetch_claims_for_topics(
        _RecordingPool(cur),
        ["t_1"],
        read_context=ReadContext(include_scopes=()),
    )
    assert res_false == {}
    assert cur.executed == []

    # 2. Real PG cursor where qa_pairs lacks scope columns -> fail closed for both scoped and unscoped
    monkeypatch.setattr("v3core.claim_recall._is_real_pg_cursor", lambda _cur: True)
    monkeypatch.setattr("v3core.claim_recall.has_table_scope_columns", lambda _cur, _tbl: False)

    cur_unscoped = _RecordingCursor(has_evidence=True, has_invalidations=True)
    assert fetch_claims_for_topics(_RecordingPool(cur_unscoped), ["t_1"], read_context=None) == {}
    assert len(cur_unscoped.executed) == 1  # only to_regclass probe ran

    cur_scoped = _RecordingCursor(has_evidence=True, has_invalidations=True)
    assert (
        fetch_claims_for_topics(
            _RecordingPool(cur_scoped),
            ["t_1"],
            read_context=ReadContext(project_id="proj-a"),
        )
        == {}
    )
    assert len(cur_scoped.executed) == 1  # only to_regclass probe ran


def test_topic_recall_enrich_matches_with_claims_forwards_read_context_and_preserves_default(
    monkeypatch,
):
    seen_contexts: list[Any] = []

    def _fake_fetch_claims(pg, topic_ids, **kwargs):
        seen_contexts.append(kwargs.get("read_context"))
        return {
            "t_1": [
                {
                    "claim_id": "cl_1",
                    "topic_id": "t_1",
                    "claim_text": "PostgreSQL 16 is the primary database",
                    "kind": "decision",
                    "status": "active",
                    "effective_at": "2026-12-01T00:00:00+00:00",
                    "updated_at": "2026-12-01T00:00:00+00:00",
                    "replaced_by_claim_id": "",
                    "supersede_reason": "",
                    "superseded_at": None,
                    "evidence_qa_ids": [42],
                }
            ]
        }

    monkeypatch.setattr("v3core.claim_recall.fetch_claims_for_topics", _fake_fetch_claims)

    tr = TopicRecall(pool=object())
    matches = [(0.9, {"id": "t_1", "title": "DB", "summary": "", "body": "raw"})]

    # Backward-compatible call without read_context
    enriched_default = tr.enrich_matches_with_claims("PostgreSQL database", matches)
    assert len(enriched_default) == 1
    assert "PostgreSQL 16 is the primary database" in enriched_default[0][1]["body"]
    assert seen_contexts[-1] is None

    # Explicit read_context is forwarded directly to fetch_claims_for_topics
    rc = ReadContext(project_id="proj-a", agent_id="agent-1")
    enriched_scoped = tr.enrich_matches_with_claims("PostgreSQL database", matches, read_context=rc)
    assert len(enriched_scoped) == 1
    assert seen_contexts[-1] is rc
