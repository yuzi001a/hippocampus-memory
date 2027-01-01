"""Offline tests for M1-1 read-only evidence resolver & audit safety."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from v3core import evidence_resolver as er


def test_classify_explicit_scope_cases():
    assert er.classify_explicit_scope({"scope": "project", "project_id": "p1"}).status == er.SCOPE_VERIFIED
    assert er.classify_explicit_scope({"scope": "agent", "agent_id": "a1"}).status == er.SCOPE_VERIFIED
    assert er.classify_explicit_scope({"scope": "session", "session_id": "s1"}).status == er.SCOPE_VERIFIED
    assert er.classify_explicit_scope({"scope": "global"}).status == er.SCOPE_VERIFIED

    assert er.classify_explicit_scope({"scope": "project"}).status == er.SCOPE_INVALID
    assert er.classify_explicit_scope({"scope": "bogus"}).status == er.SCOPE_INVALID
    assert er.classify_explicit_scope("not-json").status == er.SCOPE_INVALID

    legacy_unscoped = er.classify_explicit_scope({"host": "pi"})
    assert legacy_unscoped.status == er.SCOPE_LEGACY_UNSCOPED
    assert legacy_unscoped.scope == ""

    legacy_corr = er.classify_explicit_scope({"corrected_from": "mem_old"})
    assert legacy_corr.status == er.SCOPE_MISSING
    assert legacy_corr.reason == "legacy_correction_missing_scope"

    target_corr = er.classify_explicit_scope({}, is_correction_target=True)
    assert target_corr.status == er.SCOPE_MISSING


def test_classify_qa_source_id_and_parse_ref():
    assert er.classify_qa_source_id("qa_sync/pi/s1/e1", "s1") == "canonical_sync"
    assert er.classify_qa_source_id("qa_import/hermes/s1/e1", "s1") == "canonical_import"
    assert er.classify_qa_source_id("qa_sync/legacy/s1/e1", "s1") == "legacy_sync"
    assert er.classify_qa_source_id("qa_sync/s1/1/e1", "s1") == "legacy_sync"
    assert er.classify_qa_source_id("qa_import/state/m1") == "legacy_import"
    assert er.classify_qa_source_id("") == "missing"
    assert er.classify_qa_source_id("custom/1") == "other"

    assert er.parse_artifact_ref("qa_42") == ("qa", "42")
    assert er.parse_artifact_ref("mem_abc") == ("explicit_memory", "mem_abc")
    assert er.parse_artifact_ref("delivery/pi/s1/t1") == ("assistant_delivery", "delivery/pi/s1/t1")
    assert er.parse_artifact_ref("topic_t1") == ("topic", "t1")
    assert er.parse_artifact_ref(("claim", "c1")) == ("topic_claim", "c1")
    with pytest.raises(ValueError):
        er.parse_artifact_ref("unknown_prefix")


def test_can_dedupe_by_source_requires_verified_source():
    scope_ok = er.ScopeAttribution(er.SCOPE_VERIFIED, "project", "p1", "", "", "", "explicit")
    ref = er.SourceRef(1, "pi", "s1", "e1", "user", "tui", None)
    ok_item = er.ResolvedEvidence(
        "qa", "1", "", er.RESOLVE_OK, (ref,), ("user",), "active", None, (), scope_ok, "canonical_sync", False, False
    )
    assert er.can_dedupe_by_source(ok_item) is True

    for bad_status in (er.NO_SOURCE, er.SOURCE_NOT_MAPPED, er.SOURCE_AMBIGUOUS, er.SOURCE_IDENTITY_CONFLICT, er.RESOLVE_PARTIAL):
        bad_item = er.ResolvedEvidence(
            "qa", "1", "", bad_status, (ref,), ("user",), "active", None, (), scope_ok, "bad", False, False
        )
        assert er.can_dedupe_by_source(bad_item) is False

    empty_src = er.ResolvedEvidence(
        "qa", "1", "", er.RESOLVE_OK, (), (), "active", None, (), scope_ok, "empty", False, False
    )
    assert er.can_dedupe_by_source(empty_src) is False


class _FakeCur:
    def __init__(self, handler):
        self._handler = handler
        self._rows = []

    def execute(self, sql, params=None):
        self._rows = self._handler(sql, params)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


def test_collect_provenance_coverage_handles_missing_tables():
    now = datetime(2026, 12, 13, 0, 0, tzinfo=timezone.utc)

    def handler(sql, params):
        if "SELECT transaction_timestamp()" in sql:
            return [(now,)]
        if "SELECT to_regclass" in sql:
            tbl = params[0]
            return [(tbl,)] if tbl == "public.explicit_memories" else [(None,)]
        if "SELECT memory_id, provenance, status, created_at, updated_at" in sql:
            return [("mem_1", {"scope": "project", "project_id": "p1"}, "active", now, now)]
        if "FROM public.explicit_memories" in sql:
            return [("mem_1", {"scope": "project", "project_id": "p1"}, "active")]
        raise AssertionError(f"Unexpected SQL: {sql}")

    report = er.collect_provenance_coverage(_FakeCur(handler))
    assert report["snapshot_utc"] == now.isoformat()
    assert report["schema_capabilities"]["explicit_memories"] is True
    assert report["schema_capabilities"]["qa_pairs"] is False
    assert report["materials"]["qa_pairs"] is None
    assert report["materials"]["conversation_stream"] is None
    exp = report["materials"]["explicit_memories"]
    assert exp["total"] == 1
    assert exp["scope_attribution"]["verified"] == 1
    assert exp["source_resolution"]["no_source"] == 1


def test_resolve_batch_preserves_order_and_handles_explicit_memory_conflicts():
    now = datetime(2026, 12, 13, 0, 0, tzinfo=timezone.utc)

    def handler(sql, params):
        if "SELECT to_regclass" in sql:
            return [(params[0],)]
        if "FROM pg_attribute" in sql:
            return [(True,)]
        if "FROM public.explicit_memories" in sql:
            return [
                ("mem_proj", {"scope": "project", "project_id": "p1", "source_qa_id": "10"}, "active", now, now),
                ("mem_bad", {"scope": "project"}, "active", now, now),
                ("mem_conflict", {"scope": "global", "source_conversation_stream_id": "100", "source_qa_id": "10"}, "active", now, now),
            ]
        if "FROM public.memory_relations" in sql:
            return []
        if "HAVING COUNT(DISTINCT q.id) > 1" in sql:
            return []
        if "FROM public.conversation_stream s" in sql and "GROUP BY s.id" in sql:
            return [(100, "user", "pi", "s1", "e1", [11])]
        if "JOIN public.qa_pairs q" in sql and "FROM public.conversation_stream s" in sql and "GROUP BY" not in sql:
            return [(10, 99, "pi", "s1", "e0", "user", "tui", now), (11, 100, "pi", "s1", "e1", "user", "tui", now)]
        if "FROM public.qa_pairs q" in sql:
            return [(10, "qa_sync/pi/s1/e0", "s1", "ok", now, [], None, None, None), (11, "qa_sync/pi/s1/e1", "s1", "ok", now, [], None, None, None)]
        if "FROM public.derived_memory_invalidations" in sql:
            return []
        if "FROM public.observation_notes" in sql:
            return [(5, "v1", True, now)]
        return []

    out = er.resolve_batch(
        _FakeCur(handler),
        ["explicit_memory:mem_conflict", "note:5", "mem_bad", "mem_proj"],
    )
    assert [r.artifact_id for r in out] == ["mem_conflict", "5", "mem_bad", "mem_proj"]

    c_res, n_res, b_res, p_res = out
    assert c_res.source_status == er.SOURCE_IDENTITY_CONFLICT
    assert c_res.scoped_read_allowed is False
    assert c_res.egress_allowed is False
    assert n_res.source_status == er.RESOLVE_PARTIAL
    assert n_res.reason == "coarse_qa_range"
    assert n_res.scoped_read_allowed is False
    assert b_res.scope.status == er.SCOPE_INVALID
    assert b_res.scoped_read_allowed is False
    assert b_res.egress_allowed is False
    assert p_res.scope.status == er.SCOPE_VERIFIED
    assert p_res.scoped_read_allowed is True
    assert p_res.egress_allowed is False
    assert p_res.source_status == er.RESOLVE_OK
    assert p_res.sources[0].stream_id == 99


def test_resolve_explicit_memories_legacy_unscoped_vs_verified_global():
    now = datetime(2026, 12, 13, 0, 0, tzinfo=timezone.utc)

    def handler(sql, params):
        if "SELECT to_regclass" in sql:
            return [(params[0],)]
        if "FROM pg_attribute" in sql:
            return [(True,)]
        if "FROM public.explicit_memories" in sql:
            return [
                ("mem_legacy", {"host": "pi"}, "active", now, now),
                ("mem_global", {"scope": "global"}, "active", now, now),
            ]
        return []

    out = er.resolve_batch(_FakeCur(handler), ["mem_legacy", "mem_global"])
    legacy_res, global_res = out
    assert legacy_res.scope.status == er.SCOPE_LEGACY_UNSCOPED
    assert legacy_res.scope.scope == ""
    assert legacy_res.scoped_read_allowed is False
    assert legacy_res.egress_allowed is False

    assert global_res.scope.status == er.SCOPE_VERIFIED
    assert global_res.scope.scope == "global"
    assert global_res.scoped_read_allowed is True
    assert global_res.egress_allowed is True


def test_m1_audit_script_operational_safety(monkeypatch, capsys):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from scripts import m1_provenance_audit as audit

    monkeypatch.setattr(audit.sys, "argv", ["m1_provenance_audit.py"])
    monkeypatch.delenv("V3CORE_AUDIT_DSN", raising=False)
    monkeypatch.setenv("V3CORE_UPGRADE_DSN", "private-fallback")
    monkeypatch.setattr(audit.psycopg2, "connect", lambda *a, **kw: pytest.fail("connected"))
    assert audit.main() == 2
    assert "private" not in capsys.readouterr().out

    # Refuse CLI args even when V3CORE_AUDIT_DSN is set.
    monkeypatch.setenv("V3CORE_AUDIT_DSN", "dbname=private-dsn")
    monkeypatch.setattr(audit.sys, "argv", ["m1_provenance_audit.py", "--extra"])
    assert audit.main() == 2
    capsys.readouterr()

    # Enforce readonly + REPEATABLE READ + SHOW transaction_read_only == ('on',) + rollback/close.
    monkeypatch.setattr(audit.sys, "argv", ["m1_provenance_audit.py"])
    conn = MagicMock()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchone.return_value = ("off",)
    monkeypatch.setattr(audit.psycopg2, "connect", lambda *a, **kw: conn)
    assert audit.main() == 1
    conn.set_session.assert_called_once_with(
        readonly=True, isolation_level="REPEATABLE READ", autocommit=False
    )
    cur.execute.assert_called_once_with("SHOW transaction_read_only")
    conn.rollback.assert_called_once()
    conn.close.assert_called_once()
    conn.commit.assert_not_called()
    capsys.readouterr()

    # Redact driver error details.
    cur.execute.side_effect = RuntimeError("secret-dsn-password-leak")
    assert audit.main() == 1
    captured = capsys.readouterr()
    assert "RuntimeError" in captured.out
    assert "secret-dsn-password-leak" not in captured.out
    assert not captured.err
