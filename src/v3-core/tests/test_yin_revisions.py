"""Offline tests for source validation, scoped profiles and optional upgrades."""

import pytest

from v3core import e1
from v3core import yin_revisions as rev
from v3core.config_model import from_legacy_dict


def _batch():
    return rev.Batch(0, "", "", "", (7,), frozenset((7, 12)), {}, "", 0, frozenset())


def test_ground_validates_each_judgment_not_just_the_section():
    actual = _batch().ground(
        "## 怎么判断\n- 两件事共同支持【依据:R7,R12】\n- 未能核实 (来源: 同名标题)"
    )
    assert actual == "## 怎么判断\n- 两件事共同支持【依据:R7,R12】\n- 未能核实 【来源未确认】"


@pytest.mark.parametrize(
    "line",
    [
        "- 无关记录【依据:R1】",
        "- 编造【依据:R7,R8】",
        "- 编造【依据:R7】和【依据:未知】",
        "## 行为基线【依据:R12】",
        "- 超界【依据:R999999999999999999999】",
        "只有标题",
    ],
)
def test_unavailable_or_malformed_references_are_never_accepted(line):
    with pytest.raises(rev.RevisionConflict):
        _batch().ground(line)


@pytest.mark.parametrize("body", [{"project_id": "project-a"}, {"agent_id": "agent-a"}])
def test_scoped_e1_cannot_read_or_ack_profile_wide_revisions(monkeypatch, body):
    cfg = from_legacy_dict({"body": body, "e1": {"enabled": True}, "llm": {"api_key": "test"}})
    monkeypatch.setattr(e1, "_get_cfg_pg_conn_compat", lambda *a: pytest.fail("opened PG"))
    for config in (cfg, cfg.to_legacy_dict()):
        assert "作用域" in e1.synthesize_yin(config)


def test_semantic_fingerprint_includes_evidence_and_conditions():
    original = rev.Source("active", (7,), text="only on Fridays")
    assert (
        original.fingerprint
        == rev.Source("active", (7,), text=original.text, title="renamed").fingerprint
    )
    for other in (
        rev.Source("active", (8,), text=original.text),
        rev.Source("active", (7,), text="always"),
        rev.Source("active", (7,), text=original.text, effective="2026-12-01"),
        rev.Source("retired", successor="c2"),
    ):
        assert original.fingerprint != other.fingerprint


def test_storage_keeps_the_citation_with_the_judgment_beyond_both_old_limits():
    body = "- " + "内容" * 3100
    tagged = body + "【依据:R12】"
    for limit in (5000, 6000):
        assert rev.paragraph_text(tagged, limit) == tagged
        assert rev.paragraph_text(body, limit) == body[:limit]


def test_audit_does_not_connect_without_an_explicit_target(monkeypatch, capsys):
    from scripts import yin_revision_audit as audit

    monkeypatch.setattr(audit.sys, "argv", ["audit"])
    monkeypatch.delenv("V3CORE_AUDIT_DSN", raising=False)
    monkeypatch.setenv("V3CORE_UPGRADE_DSN", "private-fallback")
    monkeypatch.setattr(audit.psycopg2, "connect", lambda *a, **kw: pytest.fail("connected"))
    assert audit.main() == 2
    assert "private" not in capsys.readouterr().out


def test_audit_fails_closed_before_reading_data_and_redacts_errors(monkeypatch, capsys):
    from unittest.mock import MagicMock

    from scripts import yin_revision_audit as audit

    monkeypatch.setattr(audit.sys, "argv", ["audit"])
    monkeypatch.setenv("V3CORE_AUDIT_DSN", "dbname=private-dsn")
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
    cur.execute.side_effect = RuntimeError("private-dsn secret message")
    assert audit.main() == 1
    captured = capsys.readouterr()
    assert "RuntimeError" in captured.out and "private" not in captured.out and not captured.err
