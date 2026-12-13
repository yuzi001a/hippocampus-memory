"""The scoring process sees labels; replay inputs and default reports never do."""
import json
from pathlib import Path

import pytest

from eval.continuity.__main__ import (
    ARMS,
    HERE,
    digest,
    expand,
    fixtures,
    matches,
    score,
    summarize,
    write_report,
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


def test_layer_inputs_are_history_only_and_constant_across_endings():
    from eval import topic_ablation_bench as bench
    from eval.continuity.__main__ import LAYERS
    from eval.continuity.worker import render, snapshots

    inputs, _ = fixtures()
    for story in inputs:
        first, second = (expand(story, i)["events"] for i in (0, 1))
        for arm, layers in LAYERS.items():
            topics, paragraphs = snapshots(first, layers, bench)
            other_topics, other_paragraphs = snapshots(second, layers, bench)
            assert len(topics) == len(other_topics) == int(arm in "BD")
            assert len(paragraphs) == len(other_paragraphs) == int(arm in "CD")
            if topics:
                assert topics[0]["body"] == render(first[-1])
                assert other_topics[0]["body"] == render(second[-1])
            if paragraphs:
                assert paragraphs[0]["content"] == other_paragraphs[0]["content"]
                assert paragraphs[0]["content"].endswith(render(first[0]))


@pytest.mark.parametrize("layers", [True, False])
def test_replay_isolates_layer_experiment_from_pinned_versions(monkeypatch, tmp_path, layers):
    from eval.continuity import __main__ as replay

    seen = []
    monkeypatch.setattr(replay, "checkout", lambda path, expected, **kw: {"sha": expected or "dev"})

    def worker(hermes, plugin, payload, timeout):
        assert set(payload) == ({"events", "query", "budget", "layers"} if layers else
                                {"events", "query", "budget"})
        assert hermes == tmp_path / "host"
        seen.append((plugin, payload.get("layers")))
        # Independent Yin lookup can render even if fusion did not select it.
        coverage = {name: {"candidate": True, "selected": name != "yin", "formatted": True}
                    for name in payload.get("layers", ())}
        return {"context": "synthetic", "formatted": "synthetic", "positions": [], "layers": coverage}

    monkeypatch.setattr(replay, "invoke", worker)
    out = tmp_path / "report"
    candidate = tmp_path / "d"
    args = ["--hermes", str(tmp_path / "host"), "--d", str(candidate), "--out", str(out), "--jobs", "1"]
    with pytest.raises(SystemExit):
        replay.main(args)
    extra = ["--layers"] if layers else ["--b", str(tmp_path / "b"), "--c", str(tmp_path / "c")]
    assert replay.main(args + extra) == 0
    meta = json.loads((out / "manifest.json").read_text())
    rows = [json.loads(line) for line in (out / "cases.jsonl").read_text().splitlines()]
    assert len(rows) == len(seen) == len({r["request_id"] for r in rows}) == 96
    for start in range(0, 96, 4):
        assert len({r["input_hash"] for r in rows[start:start + 4]}) == 1
    if layers:
        assert meta["mode"] == "layers" and set(meta["refs"]) == {"hermes", "D"}
        assert seen == [(candidate, extras) for extras in replay.LAYERS.values()] * 24
        assert meta["summary"]["D"]["layers"] == {
            "topic": {"candidate": 24, "selected": 24, "formatted": 24},
            "yin": {"candidate": 24, "selected": 0, "formatted": 24},
        }
    else:
        assert meta["mode"] == "versions" and set(meta["refs"]) == {"hermes", "B", "C", "D"}
        assert seen == [(path, None) for path in (None, tmp_path / "b", tmp_path / "c", candidate)] * 24


def test_layer_comparisons_count_losses_and_native_search_rescues_separately():
    from eval.continuity.__main__ import compare_layers

    def row(variant, arm, formatted, delivered, **extra):
        return {"variant": variant, "arm": arm, "observed": True, "input_hash": "same",
                "stages": {"formatted": formatted}, "delivered": delivered, "needs_evidence": True, **extra}

    comparisons = compare_layers([
        row("gain", "A", False, False), row("gain", "D", True, True),
        row("rescued", "A", True, True), row("rescued", "D", False, True),
        row("error", "A", True, True), row("error", "D", False, False, probe="lane_exception"),
        row("missing", "A", False, False),
        row("drift", "A", False, False), row("drift", "D", True, True, input_hash="other"),
        row("negative", "A", None, None, needs_evidence=False),
    ])
    assert comparisons["A_to_D"] == {
        "formatted": {"compared": 2, "unavailable": 3, "gained": 1, "lost": 1},
        "delivered": {"compared": 2, "unavailable": 3, "gained": 1, "lost": 0},
    }
    assert comparisons["B_to_D"]["formatted"]["unavailable"] == 5
