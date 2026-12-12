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
