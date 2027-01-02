# -*- coding: utf-8 -*-
"""Regression tests for chain recall scope isolation and fallback term-frequency filtering."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from v3core import chain_recall as cr_mod
from v3core import recall_pool as rp_mod
from v3core import topic_recall as tr_mod
from v3core.config import V3Config
from v3core.config_model import BodyIdentityConfig
from v3core.memory_scope import ReadContext, qa_scope_sql_filter
from v3core.recall_pool import RecallHit
from v3core.topic_recall import TopicRecall


# ─────────────────────────────────────────────────────────────────────────────
# 1. TopicRecall.chain_recall hydration & seq fallback scope isolation
# ─────────────────────────────────────────────────────────────────────────────


class _ScopeAwareTopicPg:
    """In-memory fake PG for TopicRecall.chain_recall verifying SQL scope predicates."""

    def __init__(
        self,
        *,
        qa_rows: dict[int, dict[str, Any]],
        topic_entries: list[dict[str, Any]],
        force_unfiltered_return: bool = False,
        raise_on_cosine: Exception | None = None,
    ) -> None:
        self.qa_rows = qa_rows
        self.topic_entries = topic_entries
        self.force_unfiltered_return = force_unfiltered_return
        self.raise_on_cosine = raise_on_cosine
        self.executed_sql: list[tuple[str, tuple | None]] = []
        self.rollbacks = 0

    @staticmethod
    def _is_global_or_legacy(qa: dict[str, Any] | None) -> bool:
        if qa is None:
            return False
        scope = qa.get("scope")
        if scope is None:
            return True
        return str(scope).strip().lower() in ("", "global")

    def lease(self, timeout=None):
        pg = self

        class _Cur:
            def __init__(self) -> None:
                self._rows: list[tuple] = []

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def execute(self, sql, params=None):
                sql_str = str(sql)
                pg.executed_sql.append((sql_str, tuple(params) if params is not None else None))
                if "derived_memory_invalidations" in sql_str:
                    self._rows = []
                elif "LEFT JOIN qa_pairs" in sql_str:
                    if pg.raise_on_cosine is not None:
                        raise pg.raise_on_cosine
                    scope_pred, _ = qa_scope_sql_filter(None, alias="qp")
                    has_scope_pred = scope_pred in sql_str
                    has_nonnull_guard = "te.source_qa_id IS NULL OR qp.id IS NOT NULL" in sql_str
                    out = []
                    for entry in pg.topic_entries:
                        sqaid = entry.get("source_qa_id")
                        qa = pg.qa_rows.get(sqaid) if sqaid is not None else None
                        if sqaid is not None:
                            if pg.force_unfiltered_return:
                                # Simulate LEFT JOIN miss without WHERE guard (q_full=None)
                                matched_qa = qa if pg._is_global_or_legacy(qa) else None
                            else:
                                matched_qa = qa if (not has_scope_pred or pg._is_global_or_legacy(qa)) else None
                                if has_nonnull_guard and matched_qa is None:
                                    continue
                        else:
                            matched_qa = None
                        out.append((
                            entry["seq"],
                            entry["question"],
                            entry["answer"],
                            sqaid,
                            matched_qa["question"] if matched_qa is not None else None,
                            matched_qa["answer"] if matched_qa is not None else None,
                            entry.get("cosine", 0.9),
                        ))
                    self._rows = out
                elif "FROM topic_entries" in sql_str:
                    scope_pred, _ = qa_scope_sql_filter(None, alias="qp")
                    has_exists_scope = "EXISTS" in sql_str and scope_pred in sql_str
                    out = []
                    for entry in pg.topic_entries:
                        sqaid = entry.get("source_qa_id")
                        if sqaid is not None and has_exists_scope:
                            qa = pg.qa_rows.get(sqaid)
                            if not pg._is_global_or_legacy(qa):
                                continue
                        out.append((
                            entry["seq"],
                            entry["question"],
                            entry["answer"],
                            "2026-01-01",
                            sqaid,
                        ))
                    self._rows = out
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


def _sample_scoped_dataset():
    qa_rows = {
        1: {"scope": "global", "question": "GLOBAL FULL Q", "answer": "GLOBAL FULL A"},
        2: {"scope": None, "question": "LEGACY FULL Q", "answer": "LEGACY FULL A"},
        3: {"scope": "project", "question": "PROJECT SECRET Q", "answer": "PROJECT SECRET A"},
        4: {"scope": "agent", "question": "AGENT SECRET Q", "answer": "AGENT SECRET A"},
        5: {"scope": "session", "question": "SESSION SECRET Q", "answer": "SESSION SECRET A"},
    }
    topic_entries = [
        {"seq": 1, "question": "global trunc q", "answer": "global trunc a", "source_qa_id": 1, "cosine": 0.95},
        {"seq": 2, "question": "legacy trunc q", "answer": "legacy trunc a", "source_qa_id": 2, "cosine": 0.92},
        {"seq": 3, "question": "proj trunc secret", "answer": "proj trunc secret", "source_qa_id": 3, "cosine": 0.90},
        {"seq": 4, "question": "agent trunc secret", "answer": "agent trunc secret", "source_qa_id": 4, "cosine": 0.88},
        {"seq": 5, "question": "sess trunc secret", "answer": "sess trunc secret", "source_qa_id": 5, "cosine": 0.86},
        {"seq": 6, "question": "no source qa q", "answer": "no source qa a", "source_qa_id": None, "cosine": 0.80},
    ]
    return qa_rows, topic_entries


def test_topic_recall_chain_recall_applies_scope_predicate_and_excludes_private_qa(monkeypatch):
    qa_rows, topic_entries = _sample_scoped_dataset()
    pg = _ScopeAwareTopicPg(qa_rows=qa_rows, topic_entries=topic_entries)
    recall = TopicRecall(embed_cfg={"endpoint": "http://fake"}, pool=pg)
    monkeypatch.setattr(
        recall,
        "match",
        lambda q: [(0.9, {"id": "t1", "title": "T1", "summary": "S", "body": "B"})],
    )
    monkeypatch.setattr(tr_mod, "call_embedding", lambda *a, **k: [0.1, 0.2, 0.3])

    res = recall.chain_recall("test query")
    scope_pred, _ = qa_scope_sql_filter(None, alias="qp")

    join_queries = [sql for sql, _ in pg.executed_sql if "LEFT JOIN qa_pairs" in sql]
    assert len(join_queries) == 1
    assert scope_pred in join_queries[0]
    assert "te.source_qa_id IS NULL OR qp.id IS NOT NULL" in join_queries[0]

    assert len(res["entries"]) == 1
    entries = res["entries"][0]["entries"]
    assert [e["seq"] for e in entries] == [1, 2, 6]
    # Unscoped global / legacy output shape preserved
    assert entries[0] == {
        "seq": 1,
        "q": "GLOBAL FULL Q",
        "a": "GLOBAL FULL A",
        "source_qa_id": 1,
        "full": True,
    }
    assert entries[1] == {
        "seq": 2,
        "q": "LEGACY FULL Q",
        "a": "LEGACY FULL A",
        "source_qa_id": 2,
        "full": True,
    }
    assert entries[2] == {
        "seq": 6,
        "q": "no source qa q",
        "a": "no source qa a",
    }

    serialized = str(res)
    for forbidden in ("PROJECT SECRET", "AGENT SECRET", "SESSION SECRET", "trunc secret"):
        assert forbidden not in serialized


def test_topic_recall_chain_recall_python_guard_suppresses_unhydrated_source_qa(monkeypatch):
    """Defense in depth: if a LEFT JOIN row has source_qa_id set but qp.question is NULL, skip it."""
    qa_rows, topic_entries = _sample_scoped_dataset()
    pg = _ScopeAwareTopicPg(
        qa_rows=qa_rows,
        topic_entries=topic_entries,
        force_unfiltered_return=True,
    )
    recall = TopicRecall(embed_cfg={"endpoint": "http://fake"}, pool=pg)
    monkeypatch.setattr(
        recall,
        "match",
        lambda q: [(0.9, {"id": "t1", "title": "T1", "summary": "S", "body": "B"})],
    )
    monkeypatch.setattr(tr_mod, "call_embedding", lambda *a, **k: [0.1, 0.2, 0.3])

    res = recall.chain_recall("test query")
    entries = res["entries"][0]["entries"]
    assert [e["seq"] for e in entries] == [1, 2, 6]
    assert "trunc secret" not in str(res)


def test_topic_recall_chain_recall_seq_fallback_applies_scope_predicate(monkeypatch):
    qa_rows, topic_entries = _sample_scoped_dataset()
    pg = _ScopeAwareTopicPg(qa_rows=qa_rows, topic_entries=topic_entries)
    recall = TopicRecall(embed_cfg=None, pool=pg)
    monkeypatch.setattr(
        recall,
        "match",
        lambda q: [(0.9, {"id": "t1", "title": "T1", "summary": "S", "body": "B"})],
    )

    res = recall.chain_recall("test query")
    scope_pred, _ = qa_scope_sql_filter(None, alias="qp")

    seq_queries = [sql for sql, _ in pg.executed_sql if "FROM topic_entries" in sql]
    assert len(seq_queries) == 1
    assert "EXISTS" in seq_queries[0]
    assert scope_pred in seq_queries[0]

    entries = res["entries"][0]["entries"]
    assert [e["seq"] for e in entries] == [1, 2, 6]
    assert "trunc secret" not in str(res)


def test_topic_recall_chain_recall_fails_closed_on_real_pg_missing_scope_columns(monkeypatch, caplog):
    qa_rows, topic_entries = _sample_scoped_dataset()
    pg = _ScopeAwareTopicPg(qa_rows=qa_rows, topic_entries=topic_entries)
    recall = TopicRecall(embed_cfg={"endpoint": "http://fake"}, pool=pg)

    sqlite_called = False

    class _DummySqliteConn:
        def execute(self, *a, **k):
            nonlocal sqlite_called
            sqlite_called = True
            return SimpleNamespace(fetchall=lambda: [(1, "SQLITE SECRET", "SQLITE SECRET", "2026-01-01")])

    recall._store = SimpleNamespace(conn=_DummySqliteConn())
    monkeypatch.setattr(
        recall,
        "match",
        lambda q: [(0.9, {"id": "t1", "title": "T1", "summary": "S", "body": "B"})],
    )
    monkeypatch.setattr(tr_mod, "call_embedding", lambda *a, **k: [0.1, 0.2, 0.3])
    monkeypatch.setattr(tr_mod, "_is_real_pg_cursor", lambda _cur: True)
    monkeypatch.setattr(tr_mod, "has_table_scope_columns", lambda _cur, _table: False)

    with caplog.at_level(logging.WARNING, logger="v3core.topic_recall"):
        res = recall.chain_recall("test query")

    assert res["entries"] == []
    assert not any("qa_pairs" in sql or "topic_entries" in sql for sql, _ in pg.executed_sql)
    assert sqlite_called is False
    assert any("failing closed" in rec.getMessage().lower() for rec in caplog.records)
    assert "SECRET" not in " ".join(rec.getMessage() for rec in caplog.records)


def test_topic_recall_chain_recall_fails_closed_on_missing_scope_column_sql_error(monkeypatch):
    qa_rows, topic_entries = _sample_scoped_dataset()
    pg = _ScopeAwareTopicPg(
        qa_rows=qa_rows,
        topic_entries=topic_entries,
        raise_on_cosine=RuntimeError('column qp.scope does not exist'),
    )
    recall = TopicRecall(embed_cfg={"endpoint": "http://fake"}, pool=pg)
    monkeypatch.setattr(
        recall,
        "match",
        lambda q: [(0.9, {"id": "t1", "title": "T1", "summary": "S", "body": "B"})],
    )
    monkeypatch.setattr(tr_mod, "call_embedding", lambda *a, **k: [0.1, 0.2, 0.3])

    res = recall.chain_recall("test query")
    assert res["entries"] == []
    assert pg.rollbacks >= 1
    assert not any("ORDER BY seq DESC" in sql for sql, _ in pg.executed_sql)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Direct chain_recall scoped fail-closed routing to Path B
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "case_name,config,core,read_context,expected_project,expected_agent",
    [
        ("dict_project", {"body": {"project_id": "proj-alpha"}}, None, None, "proj-alpha", ""),
        ("dict_agent", {"body": {"agent_id": "agent-secret"}}, None, None, "", "agent-secret"),
        (
            "v3config_project",
            V3Config(body=BodyIdentityConfig(project_id="proj-v3cfg")),
            None,
            None,
            "proj-v3cfg",
            "",
        ),
        (
            "core_config_project",
            None,
            SimpleNamespace(config={"body": {"project_id": "proj-core"}}),
            None,
            "proj-core",
            "",
        ),
        (
            "explicit_read_context",
            None,
            None,
            ReadContext(project_id="proj-explicit", agent_id="ag-explicit"),
            "proj-explicit",
            "ag-explicit",
        ),
    ],
)
def test_direct_chain_recall_routes_scoped_callers_to_fallback_b(
    monkeypatch,
    case_name,
    config,
    core,
    read_context,
    expected_project,
    expected_agent,
):
    path_a_called = False
    file_fallback_called = False
    recall_pool_calls: list[dict[str, Any]] = []

    def _forbidden_path_a(*args, **kwargs):
        nonlocal path_a_called
        path_a_called = True
        raise AssertionError("Path A topic search must not execute for scoped callers")

    def _forbidden_file_fallback(*args, **kwargs):
        nonlocal file_fallback_called
        file_fallback_called = True
        raise AssertionError("File fallback must not execute for scoped callers")

    def _fake_recall_pool(**kwargs):
        recall_pool_calls.append(kwargs)
        return (
            [
                RecallHit(
                    source_id="qa_scoped_1",
                    title="Scoped Hit",
                    content_preview="Scoped content",
                    rrf_score=0.9,
                    kind="qa",
                )
            ],
            False,
        )

    hooks = SimpleNamespace(
        _pg_is_connected=lambda pg, deadline=None: bool(pg),
        _safe_err=lambda e: str(e),
        recall_pool=_fake_recall_pool,
    )
    monkeypatch.setattr(cr_mod, "_chain_search_by_embedding", _forbidden_path_a)
    monkeypatch.setattr(cr_mod, "_chain_fallback_file", _forbidden_file_fallback)

    # Test via recall_pool.chain_recall (public facade) with PG + q_emb present
    res = rp_mod.chain_recall(
        "secret project query",
        pg=object(),
        q_emb=[0.1, 0.2, 0.3],
        config=config,
        core=core,
        hooks=hooks,
        read_context=read_context,
    )

    assert path_a_called is False
    assert file_fallback_called is False
    assert res["type"] == "fallback"
    assert res["reason"] == "scoped_read_context"
    assert len(res["cards"]) == 1
    assert res["cards"][0]["source_id"] == "qa_scoped_1"
    assert len(recall_pool_calls) == 1
    rc = recall_pool_calls[0]["read_context"]
    assert isinstance(rc, ReadContext)
    assert rc.project_id == expected_project
    assert rc.agent_id == expected_agent

    # Also verify pg=None, q_emb=None still routes to Path B (never Path 2 file fallback)
    res_no_pg = cr_mod.chain_recall(
        "secret project query",
        pg=None,
        q_emb=None,
        config=config,
        core=core,
        hooks=hooks,
        read_context=read_context,
    )
    assert file_fallback_called is False
    assert res_no_pg["type"] == "fallback"
    assert res_no_pg["reason"] == "scoped_read_context"


def test_direct_chain_recall_unscoped_still_executes_path_a(monkeypatch):
    monkeypatch.setattr(
        cr_mod,
        "_read_chain_topic_suppression",
        lambda *a, **k: SimpleNamespace(ids=frozenset(), degraded=False),
    )
    monkeypatch.setattr(
        cr_mod,
        "_read_chain_invalidated_qa_ids",
        lambda *a, **k: (frozenset(), False),
    )
    monkeypatch.setattr(
        cr_mod,
        "_chain_search_by_embedding",
        lambda pg, emb, table, kind, top_n, **k: [
            {"source_id": "t_global_1", "title": "Global Topic", "cosine": 0.91, "content_preview": "Global preview"}
        ]
        if table == "topics"
        else [],
    )
    monkeypatch.setattr(cr_mod, "_get_topic_embedding", lambda *a, **k: None)

    hooks = SimpleNamespace(
        _pg_is_connected=lambda pg, deadline=None: True,
        _parse_premise_ids=lambda _body: [],
        _chain_premise_lookup=lambda *a, **k: [],
        _safe_err=lambda e: str(e),
    )

    res = cr_mod.chain_recall(
        "global query",
        pg=object(),
        q_emb=[0.1, 0.2, 0.3],
        config={},
        hooks=hooks,
    )
    assert res["type"] == "chain"
    assert res["anchor"]["source_id"] == "t_global_1"


# ─────────────────────────────────────────────────────────────────────────────
# 3. recall_pool fallback term-frequency COUNT(*) scope predicate
# ─────────────────────────────────────────────────────────────────────────────


def test_recall_pool_fallback_term_freq_applies_unscoped_qa_clause(monkeypatch):
    executed: list[tuple[str, tuple | None]] = []

    class _FakeCur:
        def __init__(self) -> None:
            self._rows: list[tuple] = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            sql_str = str(sql)
            executed.append((sql_str, tuple(params) if params is not None else None))
            if "SELECT count(*), COALESCE(max(id), 0) FROM qa_pairs" in sql_str:
                self._rows = [(5, 5)]
            elif "SELECT p, COUNT(*) FROM qa_pairs, unnest(%s::text[]) AS p" in sql_str:
                self._rows = [("%alpha%", 1)]
            else:
                self._rows = []

        def fetchone(self):
            return self._rows[0] if self._rows else None

        def fetchall(self):
            return list(self._rows)

    class _FakeConn:
        def cursor(self):
            return _FakeCur()

        def rollback(self):
            return None

    class _FakePg:
        def _connect(self):
            return _FakeConn()

    monkeypatch.setattr(rp_mod, "_pg_is_connected", lambda pg, deadline=None: True)
    monkeypatch.setattr(rp_mod, "has_table_scope_columns", lambda cur, table: table == "qa_pairs")
    monkeypatch.setattr(rp_mod, "_resolve_qa_snapshot_min_terms", lambda cfg: 0)
    monkeypatch.setattr(rp_mod, "_qa_parallel_allowed", lambda *a, **k: False)
    # Force _combined_qa_keyword_lookup to fail so execution reaches the fallback COUNT(*) query
    monkeypatch.setattr(
        rp_mod,
        "_combined_qa_keyword_lookup",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("force term-freq fallback")),
    )

    rp_mod.recall_pool(
        query="alpha",
        card_index={},
        pg=_FakePg(),
        q_emb=None,
        include_keyword=True,
        include_card_vector=False,
        include_message_vector=False,
        include_effective=False,
        include_topic=False,
        include_yin=False,
        include_notes=False,
        rerank_top_n=None,
        limit=5,
        pg_was_connected=True,
        config={"recall": {"use_combined_qa": True}},
    )

    scope_sql, _ = qa_scope_sql_filter(None)
    tf_queries = [
        (sql, params)
        for sql, params in executed
        if "SELECT p, COUNT(*) FROM qa_pairs, unnest(%s::text[]) AS p" in sql
    ]
    assert len(tf_queries) == 1
    tf_sql, tf_params = tf_queries[0]
    assert f"WHERE ({scope_sql}) AND (question ILIKE p OR answer ILIKE p) GROUP BY p" in tf_sql
    assert tf_params == (["%alpha%"],)
