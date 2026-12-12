"""The scoring process sees labels; replay inputs and default reports never do."""
import json
from pathlib import Path

import pytest

from eval.continuity.__main__ import (
    ARMS, HERE, digest, expand, fixtures, matches, score, summarize, write_report,
)


def test_fixed_pairs_and_opaque_runtime_input():
    inputs, labels = fixtures()
    assert len({item["category"] for item in labels.values()}) == 12
    assert all(len(labels[s["id"]]["variants"]) == 2 for s in inputs)
    for story in inputs:
        left, right = [expand(story, side) for side in (0, 1)]
        assert left["query"] == right["query"]
        assert left["events"][:-1] == right["events"][:-1]
        assert left["events"][-1] != right["events"][-1]
        for stream in (left, right):
            assert set(stream) == {"query", "events"}
            assert all(set(e) <= {"text", "reply", "pad", "suffix", "host", "session",
                                  "project", "day", "source", "part", "restart", "withdrawn"}
                       for e in stream["events"])
    echoes = inputs[1]
    assert [len(expand(echoes, 0, n)["events"]) for n in (0, 5, 20, 50)] == [2, 7, 22, 52]
    assert "labels.json" not in (HERE / "worker.py").read_text(encoding="utf-8")


def test_frozen_legacy_sample_is_loadable_without_profile_parser():
    from v3core.topic_v2 import TopicDossier

    snapshot = json.loads((HERE / "legacy-418.json").read_text(encoding="utf-8"))
    assert snapshot["source_commit"].startswith("022fd0f5")
    rows = [TopicDossier.from_dict(row) for row in snapshot["dossiers"]]
    assert len(rows) == 5 and all(r.topic_id.startswith("tv2_user_fact_") for r in rows)
    assert rows[0].current_claims[0].evidence_qa_ids == [3, 4]
    assert [c.evidence_qa_ids for c in rows[0].superseded_claims] == [[1], [2]]


def test_alternative_sets_preserve_conditions_and_phrase_boundaries():
    assert matches(None, [["target"]]) is None
    assert matches([], [["target"]]) is False
    assert matches(["need", "le"], [["needle"]]) is False
    assert matches(["write"], [["write", "if signed"]]) is False
    assert matches(["write", "if signed"], [["write", "if signed"], ["override"]])
    assert matches(["override"], [["write", "if signed"], ["override"]])


@pytest.mark.parametrize(("result", "reason"), [
    ({"error": "timeout"}, "timeout"),
    ({"context": "", "probe": "probe_signature"}, "probe_signature"),
    ({"context": "", "probe": "lane_exception"}, "lane_exception"),
    ({"context": "", "candidates": [], "positions": []}, "zero_hits"),
    ({"context": "", "candidates": ["a"]}, "candidate_miss"),
    ({"context": "", "candidates": ["abc"], "rerank": ["a"]}, "rerank_input"),
    ({"context": "", "candidates": ["abc"], "selected": []}, "selection"),
    ({"context": "", "candidates": ["abc"], "selected": ["abc"], "formatted": ""}, "format_or_budget"),
    ({"context": "abcccc"}, "over_budget"),
    ({"context": "abc", "rerank": ["forbidden"]}, "ineligible_material"),
    ({"context": "abc"}, None),
])
def test_first_break_observed_or_unavailable(result, reason):
    label = {"required": [["abc"]], "forbidden": ["forbidden"]}
    row = score(result, label, 4, plugin=True)
    assert row["first_break"] == reason
    if "error" in result:
        assert row["delivered"] is None and not row["observed"]


def test_no_denominator_drift_or_plaintext(tmp_path: Path):
    payload = {"query": "profile-placeholder", "events": []}
    rows = []
    for arm in ARMS:
        response = {"context": "private-test-canary"} if arm == "A" else {"error": "worker_error"}
        rows.append({"key": arm, "arm": arm, "variant": "p010", "needs_evidence": True,
                     "input_hash": digest(payload),
                     **score(response, {"required": [["private-test-canary"]]}, 50, plugin=arm != "A")})
    s = summarize(rows)
    assert (s["scheduled"], s["observed"], s["required"], s["delivered"]) == (4, 1, 4, 1)
    assert s["paired_decision_rate"] is None
    write_report(tmp_path, {}, rows)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cases.jsonl", "diff.tsv", "failures.json", "manifest.json"]
    text = "".join(p.read_text(encoding="utf-8") for p in tmp_path.iterdir())
    assert "private-test-canary" not in text and "profile-placeholder" not in text


def test_blind_ratings_require_both_histories_and_exact_request():
    from eval.continuity.__main__ import judge

    _, labels = fixtures()
    rows = [{"request_id": str(i), "variant": f"p03{i}", "arm": "D", "key": f"p03{i}:D"}
            for i in range(2)]
    one = {"id": "0", "action": "check_runtime", "answer_ok": True}
    two = {"id": "1", "action": "verify_release", "answer_ok": True}
    assert judge(rows, labels, [one])["D"] == {"pairs": 12, "rated": 1, "passed": 0}
    assert judge(rows, labels, [one, two])["D"]["passed"] == 1
    assert not judge(rows, labels, [one, {**two, "answer_ok": False}])["D"]["passed"]
    assert not judge(rows, labels, [one, {**two, "action": "check_runtime"}])["D"]["passed"]
    for bad in ([one, one], [{**two, "id": "unknown"}], [{**one, "answer_ok": 1}]):
        with pytest.raises(ValueError):
            judge(rows, labels, bad)
