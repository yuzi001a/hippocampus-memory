"""Fixed-budget project replay; run with python -m eval.continuity --help."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_D = HERE.parents[3]
PINS = {
    "hermes": "2b6f83e02e36a1afac15260d6c03cde124098cff",
    "B": "31825ba37151dfc7d98a61017da962868b47b5aa",
    "C": "022fd0f51d58ab0afb6236c10b890bdc229b00c0",
}
ARMS = "ABCD"
# All four layer arms use one checkout, one QA snapshot and the same
# optional native search. Empty tuple = candidate with QA only.
LAYERS = {"A": (), "B": ("topic",), "C": ("yin",), "D": ("topic", "yin")}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def fixtures():
    inputs, labels = [json.loads((HERE / f"{name}.json").read_text(encoding="utf-8"))
                      for name in ("inputs", "labels")]
    if len(inputs) != 12 or len(labels) != 12 or {p["id"] for p in inputs} != set(labels):
        raise ValueError("paired fixtures incomplete")
    for item in inputs:
        if set(item) != {"id", "query", "history", "change"} or len(item["change"]) != 2:
            raise ValueError("invalid story structure")
        if len(labels[item["id"]]["variants"]) != 2 or item["change"][0] == item["change"][1]:
            raise ValueError("missing counterfactual")
    return inputs, labels


def expand(story, side, echoes=None):
    """Expand only the input stream. A retry stays visible to the system under test."""
    events = []
    for event in [*story["history"], story["change"][side]]:
        copies = (event["echo"] if echoes is None else echoes) if "echo" in event else 1
        events.extend({k: v for k, v in event.items() if k != "echo"} for _ in range(copies))
    return {"query": story["query"], "events": events}


def checkout(path, expected=None, *, permit_dirty=False):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    sha = git("rev-parse", "HEAD")
    if expected is not None and sha != expected:
        raise ValueError("incorrect checkout revision")
    dirty = bool(git("status", "--porcelain", "--untracked-files=normal"))
    if dirty and not permit_dirty:
        raise ValueError("uncommitted files")
    return {"sha": sha, "dirty": dirty}


def invoke(hermes, plugin, payload, timeout):
    with tempfile.TemporaryDirectory(prefix="project-trajectory-") as home:
        roots = [hermes]
        if plugin:
            roots = [plugin / p for p in ("src/v3-core/src", "src/v3-core",
                                           "src/v3-hermes-plugin/src")] + roots
        safe = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR") if key in os.environ}
        safe.update(HOME=home, USERPROFILE=home, HERMES_HOME=home, TMPDIR=home, TEMP=home, TMP=home,
                    PYTHONPATH=os.pathsep.join(map(str, roots)), PYTHONNOUSERSITE="1",
                    PYTHONHASHSEED="0", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1")
        request = {**payload, "checkout": str(plugin) if plugin else None}
        try:
            proc = subprocess.run(
                [sys.executable, "-B", str(HERE / "worker.py")], cwd=home, env=safe, text=True, check=False,
                input=json.dumps(request), capture_output=True, timeout=timeout, encoding="utf-8",
            )
            if proc.returncode:
                return {"error": "worker_error"}
            return json.loads(proc.stdout)
        except subprocess.TimeoutExpired:
            return {"error": "timeout"}
        except (ValueError, OSError):
            return {"error": "protocol_error"}


def matches(parts, required):
    if parts is None or not required:
        return None
    # Keep each phrase atomic: a suffix of one passage plus a prefix of
    # another is not evidence. Different phrases may be complementary.
    return any(all(any(term in part for part in parts) for term in group)
               for group in required)


def score(result, label, budget, *, plugin):
    if result.get("error"):
        return {"first_break": result["error"], "delivered": None, "observed": False}
    required = label["required"]
    context = result["context"]
    stages = {k: matches(result.get(k), required) for k in
              ("search", "candidates", "rerank", "selected")}
    stages["formatted"] = matches([result["formatted"]], required) if plugin and "formatted" in result else None
    delivered = matches([context], required)
    forbidden = label.get("forbidden", [])
    unauthorized = any(term in text for term in forbidden for key in
                       ("candidates", "rerank", "selected", "search") for text in result.get(key) or [])
    blocked = unauthorized or any(term in context for term in forbidden)
    duplicate = any(context.count(term) > 1 for term in label.get("unique", []))
    silent = not context.strip() if label.get("silent") else None
    stale = any(term in context for term in label["stale"]) if label.get("stale") else None
    probes = result.get("positions")
    failure = None
    if len(context) > budget:
        failure = "over_budget"
    elif blocked:
        failure = "ineligible_material"
    elif result.get("probe"):
        failure = result["probe"]
    elif duplicate:
        failure = "duplicate_exposure"
    elif silent is False:
        failure = "unrelated_injection"
    elif delivered is False:
        if plugin:
            if probes == []:
                failure = "zero_hits"
            elif stages["candidates"] is False:
                failure = "candidate_miss"
            elif stages["rerank"] is False:
                failure = "rerank_input"
            elif stages["selected"] is False:
                failure = "selection"
            elif stages["formatted"] is False:
                failure = "format_or_budget"
            else:
                failure = "unobserved_stage"
        else:
            failure = "search_miss" if not stages["search"] else "format_or_budget"
    elif stale:
        failure = "old_text_present"
    return {
        "layers": result.get("layers", {}), "probe": result.get("probe"),
        "observed": True, "first_break": failure, "delivered": delivered, "stages": stages,
        "old_text_present": stale, "ineligible": blocked, "duplicate_exposure": duplicate,
        "silent": silent, "chars": len(context), "positions": probes, "prefetch_ms": result.get("prefetch_ms"),
        "counts": {key: len(result[key]) if result.get(key) is not None else None
                   for key in ("search", "candidates", "rerank", "selected")},
    }


def summarize(rows):
    latencies = sorted(r["prefetch_ms"] for r in rows if r.get("prefetch_ms") is not None)
    return {
        "scheduled": len(rows), "observed": sum(r["observed"] for r in rows),
        "required": sum(r["needs_evidence"] for r in rows),
        "delivered": sum(r["delivered"] is True for r in rows),
        "layers": {
            name: {stage: sum(layer[stage] for layer in layers)
                   for stage in ("candidate", "selected", "formatted")}
            for name in ("topic", "yin")
            if (layers := [r["layers"][name] for r in rows if name in r.get("layers", {})])
        },
        "failure_counts": dict(Counter(r["first_break"] for r in rows if r["first_break"])),
        "prefetch_p50_ms": latencies[math.ceil(len(latencies) / 2) - 1] if latencies else None,
        "prefetch_p95_ms": latencies[math.ceil(len(latencies) * 0.95) - 1] if latencies else None,
        "paired_decision_rate": None, "model_cost": None, "actual_model_request": None,
    }


def compare_layers(rows):
    """Matched evidence coverage before and after the native search fallback."""
    cases = defaultdict(dict)
    for row in rows:
        if row["needs_evidence"]:
            cases[row["variant"]][row["arm"]] = row
    comparisons = {}
    for left, right in ("AB", "CD", "AC", "BD", "AD"):
        stages = {}
        for stage in ("formatted", "delivered"):
            changes = Counter()
            for group in cases.values():
                a, b = group.get(left), group.get(right)
                if not a or not b or a["input_hash"] != b["input_hash"]:
                    continue
                if not all(r["observed"] and not r.get("probe") for r in (a, b)):
                    continue
                before, after = (r["stages"][stage] if stage == "formatted" else r[stage] for r in (a, b))
                if before is not None and after is not None:
                    changes[before, after] += 1
            stages[stage] = {
                "compared": sum(changes.values()), "unavailable": len(cases) - sum(changes.values()),
                "gained": changes[False, True], "lost": changes[True, False],
            }
        comparisons[f"{left}_to_{right}"] = stages
    return comparisons


def judge(rows, labels, predictions):
    """Join external blinded ratings to exact requests; missing trials stay in n."""
    by_key = {row["request_id"]: row for row in rows if row.get("request_id")}
    answers = {}
    for rating in predictions:
        if (set(rating) != {"id", "action", "answer_ok"} or type(rating["answer_ok"]) is not bool
                or not isinstance(rating["action"], str) or rating["id"] not in by_key
                or by_key[rating["id"]]["key"] in answers):
            raise ValueError("unknown, duplicate or malformed blind rating")
        row = by_key[rating["id"]]
        expected = labels[row["variant"][:-1]]["variants"][int(row["variant"][-1])]["action"]
        answers[row["key"]] = rating["answer_ok"] and rating["action"] == expected
    for arm in ARMS:
        for row in rows:
            if row["arm"] == arm:
                row["decision_ok"] = answers.get(row["key"])
    return {
        arm: {"pairs": len(labels), "rated": sum(k.endswith(":" + arm) for k in answers),
              "passed": sum(all(answers.get(f"{key}{side}:{arm}", False) for side in range(2))
                            for key in labels)}
        for arm in ARMS
    }


def write_report(out, meta, rows):
    out.mkdir(parents=True, exist_ok=True)
    failures = defaultdict(list)
    by_case = defaultdict(dict)
    for r in rows:
        if r["first_break"]:
            failures[r["first_break"]].append(r["key"])
        by_case[r["variant"]][r["arm"]] = r["first_break"] or "context_ok"
    meta["summary"] = {arm: summarize([r for r in rows if r["arm"] == arm]) for arm in ARMS}
    if meta.get("mode") == "layers":
        meta["coverage_changes"] = compare_layers(rows)
    for name, data in (("manifest", meta), ("failures", failures)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with (out / "cases.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, sort_keys=True), file=f)
    with (out / "diff.tsv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f, delimiter="\t", lineterminator="\n")
        wr.writerow(["variant", *ARMS])
        for key, values in sorted(by_case.items()):
            wr.writerow([key, *(values[a] for a in ARMS)])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("hermes", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--layers", action="store_true", help="compare QA ± topic ± Yin using D only")
    parser.add_argument("--b", type=Path)
    parser.add_argument("--c", type=Path)
    parser.add_argument("--d", default=DEFAULT_D, type=Path)
    parser.add_argument("--budget", type=int, default=900)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=40)
    parser.add_argument("--dev", action="store_true", help="allow dirty D; explicitly not a release run")
    parser.add_argument("--blind", type=Path, help="explicit opt-in: export synthetic context and query only")
    parser.add_argument("--ratings", type=Path, help="external blind judgements, JSONL id/action/answer_ok")
    if (opt := parser.parse_args(argv)).budget < 1 or not 1 <= opt.jobs <= 8 or opt.timeout < 1:
        parser.error("positive budget and timeout; 1..8 jobs")
    if opt.layers and (opt.b or opt.c):
        parser.error("--layers uses only --d, omit --b and --c")
    if not opt.layers and not (opt.b and opt.c):
        parser.error("version comparison requires --b and --c")
    inputs, labels = fixtures()
    roots = {"hermes": opt.hermes.resolve(), "D": opt.d.resolve()}
    if not opt.layers:
        roots.update(B=opt.b.resolve(), C=opt.c.resolve())
    meta = {"inputs": digest(inputs), "rubric": digest(labels), "budget_chars": opt.budget, "refs": {},
            "model": None, "tool_policy": "native profile + one bounded keyword search",
            "layer": "Hermes memory manager + fixed QA snapshot (not model or ingestion)",
            "synthetic_scorer": "topic_ablation_bench.embed_text", "jobs": opt.jobs,
            "timeout_seconds": opt.timeout, "gain_gate_pp": 5, "confidence_lower_bound": 0,
            "p95_growth_cap_pct": 10, "release_verified": False}
    meta["mode"] = "layers" if opt.layers else "versions"
    if opt.layers:
        meta["layer"] = "Hermes memory manager + QA + controlled extracts (no generation or ingestion)"
        meta["arms"] = {arm: ["qa", *extras] for arm, extras in LAYERS.items()}
    for key, path in roots.items():
        try:
            meta["refs"][key] = checkout(path, PINS.get(key), permit_dirty=key == "D" and opt.dev)
        except (OSError, subprocess.CalledProcessError, ValueError):
            meta["refs"][key] = None

    def run(job):
        story, side, arm = job
        payload = {**expand(story, side), "budget": opt.budget}
        start = time.perf_counter()
        ref = "D" if opt.layers else arm
        if not meta["refs"]["hermes"] or (ref != "A" and not meta["refs"][ref]):
            result = {"error": "unavailable_checkout"}
        else:
            request = {**payload, "layers": LAYERS[arm]} if opt.layers else payload
            result = invoke(roots["hermes"], roots.get(ref), request, opt.timeout)
        elapsed = round((time.perf_counter() - start) * 1000, 3)
        label = labels[story["id"]]["variants"][side]
        variant = story["id"] + str(side)
        task = {"query": payload["query"], "context": result.get("context", "")}
        ticket = digest([meta["refs"], payload, task, variant, arm]) if "context" in result else None
        return {
            "request_id": ticket, "_prompt": task if ticket and opt.blind else None,
            "key": f"{variant}:{arm}", "variant": variant, "arm": arm, "wall_ms": elapsed,
            "input_hash": digest(payload), "needs_evidence": bool(label["required"]),
            **score(result, label, opt.budget, plugin=ref != "A"),
        }

    jobs = [(story, side, arm) for story in inputs for side in range(2) for arm in ARMS]
    with concurrent.futures.ThreadPoolExecutor(max_workers=opt.jobs) as pool:
        rows = list(pool.map(run, jobs))
    blind = [{"id": r["request_id"], **task} for r in rows if (task := r.pop("_prompt"))]
    if opt.blind:
        with opt.blind.open("x", encoding="utf-8") as f:
            for task in sorted(blind, key=lambda x: x["id"]):
                print(json.dumps(task, ensure_ascii=False), file=f)
    if opt.ratings:
        ratings = [json.loads(line) for line in opt.ratings.read_text(encoding="utf-8").splitlines()]
        meta["external_ratings"] = judge(rows, labels, ratings)
    write_report(opt.out, meta, rows)
    print(json.dumps(meta["summary"], indent=2))
    return 0 if all(r["observed"] for r in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())
