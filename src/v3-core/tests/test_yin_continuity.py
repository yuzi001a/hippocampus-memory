"""Test the replay contract. A measured miss is data, never a required outcome."""

import pytest

from eval import yin_continuity as replay


@pytest.fixture(scope="module")
def rows():
    return replay.replay()


def test_arms_use_real_rendered_evidence_under_the_same_cap(rows):
    assert len(rows) == len(replay.CASES) * 4
    assert all(r["chars"] == len(r["context"]) <= 900 for r in rows)
    for arm in replay.ARMS:
        group = [r for r in rows if r["arm"] == arm]
        assert {r["case"] for r in group} == {c.key for c in replay.CASES}
        assert any("[qa]" in r["context"] for r in group)
        assert any("[topic]" in r["context"] for r in group) == (arm != "qa")
        assert any("[yin]" in r["context"] for r in group) == (arm in replay.ARMS[2:])
        assert all(r["lookup"] == "off" for r in group) == (arm != replay.ARMS[-1])
    assert all(r["counter"] == ("北库" in r["context"]) for r in rows if r["case"] == "Cedar")
    assert all(r["silent"] == (not r["context"].strip()) for r in rows if r["case"] == "Birch")


def test_lookup_needs_a_shared_hint_and_room_for_the_whole_user_turn():
    case = next(c for c in replay.CASES if c.key == "Vega")
    pg = replay._history(case)
    original = "固定原始召回"
    updated, result = replay._verify(case.query, original, [], pg, 900)
    assert result == "added" and updated.startswith(original)
    assert updated.endswith(case.turns[-1][0]) and case.turns[-1][1] not in updated
    assert replay._verify(case.query, original, [], pg, len(updated) - 1) == (original, "no_room")
    assert replay._verify(case.query, original, ["qa_4"], pg, 900) == (original, "already_present")
    assert replay._verify("无关问题", original, [], pg, 900) == (original, "no_unique_hint")
    pg.yin_paragraphs.clear()
    assert replay._verify(case.query, original, [], pg, 900) == (original, "no_unique_hint")


def test_blind_prompts_require_matching_complete_answers(rows):
    prompts = [replay.question(row) for row in rows]
    assert all(set(p) == {"id", "context", "query", "choices"} for p in prompts)
    assert len({p["id"] for p in prompts}) == len(prompts)
    assert all(r["correct_actions"] is None for r in replay.summarize(rows).values())
    gold = {case.key: case.correct for case in replay.CASES}
    answers = [{"id": p["id"], "choice": gold[r["case"]]} for p, r in zip(prompts, rows, strict=True)]
    assert all(r["correct_actions"] == len(gold) for r in replay.summarize(rows, answers).values())
    for bad in (answers[1:], answers + answers[:1], [*answers[1:], {**answers[0], "choice": "other"}]):
        with pytest.raises(ValueError):
            replay.summarize(rows, bad)
    with pytest.raises(ValueError, match="mismatched"):
        replay.summarize([{**rows[0], "context": "other"}, *rows[1:]], answers)
