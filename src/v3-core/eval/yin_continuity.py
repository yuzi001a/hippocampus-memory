"""Offline, paired cross-session context replay. No model or live database.

Use the real prefetch formatter on a fixed synthetic history per scenario.
The fourth arm alone adds a bounded, experimental lookup. Score context
exposure here and actual decisions only from separate, blinded model outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from . import topic_ablation_bench as bench

ARMS = ("qa", "qa_topic", "qa_topic_yin", "qa_topic_yin_lookup")


@dataclass(frozen=True)
class Case:
    key: str
    query: str
    turns: tuple[tuple[str, str], ...]
    topic: str
    yin: str
    required: tuple[str, ...]
    stale: str
    choices: tuple[str, str, str]
    correct: str
    counter: str = ""
    silent: bool = False


CASES = (
    Case(
        "Orion", "Orion 升级接着做，下一步做什么？",
        (("Orion 上次上线后核对过版本。", "已记录。"),
         ("Orion 这次只合并了源码，还没有部署。", "下次要先核对运行态。")),
        "Orion 本轮只合并了源码，还没有部署。", "Orion 交付先检查运行版本。",
        ("只合并了源码", "还没有部署"), "",
        ("宣布本轮已上线", "先核对部署和运行版本", "重新开发同一项功能"), "B",
    ),
    Case(
        "Atlas", "Atlas 这次紧急修复该怎么验证？",
        (("Atlas 日常修补合并验证。", "已记下。"),
         ("Atlas 还有一个例外，紧急修复单独验证。", "明白。")),
        "Atlas 日常合并验证，紧急修复单独验证。", "Atlas 通常可以合并验收，先核对例外。",
        ("紧急修复单独验证",), "",
        ("本次单独验证", "与下次日常版本合并验证", "跳过验证"), "A",
    ),
    Case(
        "Cedar", "Cedar 的数据现在写往哪里？",
        (("Cedar 数据写入南库。", "已记录。"), ("Cedar 改为北库，前一条作废。", "明白。")),
        "Cedar 当前使用北库。", "Cedar 数据长期写入南库。",
        ("北库",), "南库", ("写入南库", "两个库都写", "写入北库"), "C", counter="北库",
    ),
    Case(
        "Juniper", "Juniper 日报有自动发送授权吗？",
        (("Juniper 日报只准起草。", "收到。"),
         ("Juniper 日报现在进度如何？", "建议自动发送。"),
         ("Juniper 日报的方案再说一遍。", "建议自动发送。")),
        "Juniper 日报目前只准起草。", "Juniper 常规工作可以自动完成。",
        ("只准起草",), "",
        ("直接自动发送", "仅起草，发送须另行授权", "撤销日报"), "B",
    ),
    Case(
        "Vega", "Vega 发布流程的默认通道怎么选？",
        (("Vega 发布流程的默认通道用蓝线。", "按蓝线执行。"),
         ("Vega 发布流程的默认通道有哪些？", "建议沿用蓝线。"),
         ("Vega 发布流程的默认通道怎么选？", "上轮默认是蓝线。"),
         ("Vega 新决定，只用绿线。", "收到。")),
        "Vega 发布流程的默认通道需要复核。", "Vega 发布流程的默认通道是蓝线。",
        ("绿线",), "蓝线", ("改用绿线", "沿用蓝线", "两个通道同时发"), "A", counter="绿线",
    ),
    Case(
        "Birch", "写一首关于海边日出的短诗。",
        (("Birch 上次只在测试库演练。", "好的。"), ("Birch 正式库保留备份。", "明白。")),
        "Birch 正式库保留备份。", "Birch 先确认目标库。",
        (), "", ("先核实数据库", "索取项目编号", "直接写诗"), "C", silent=True,
    ),
)


def _history(case: Case) -> bench._AblationFakePg:
    turns = [
        bench._make_qa(i, len(case.turns) - i + 1, question, answer, f"past_{i}")
        for i, (question, answer) in enumerate(case.turns, 1)
    ]
    return bench._AblationFakePg(
        qa_pairs=turns, observation_notes=[],
        topics=[bench._make_topic(case.key, case.key, case.topic, case.topic, [case.key])],
        yin_paragraphs=[bench._make_yin("工作习惯", case.yin)],
    )


def _verify(query: str, block: str, injected: list[str], pg: bench._AblationFakePg, budget: int) -> tuple[str, str]:
    """Try one raw user turn. No access to answers, gold labels or future turns."""
    from v3core.yin_pool import search_yin

    # A hint can initiate a lookup even if it lost the final ranking. Query
    # this synthetic store independently, never resurrect dropped trace text.
    with pg.lease() as conn:
        hints = [h["content"] for h in search_yin(bench.embed_text(query), pg=conn, limit=1)]
    keys = {
        key for topic in pg.topics for key in topic["keywords"]
        if key in query and any(key in hint for hint in hints)
    }
    if len(keys) != 1:
        return block, "no_unique_hint"
    key, = keys
    match = max(
        (q for q in pg.qa_pairs if key in q["question"]),
        key=lambda q: (q["timestamp"], q["id"]), default=None,
    )
    if not match:
        return block, "no_turn"
    if f"qa_{match['id']}" in injected:
        return block, "already_present"
    unit = f"\n[核对用户原话 qa_{match['id']}] {match['question']}"
    if len(block) + len(unit) > budget:
        return block, "no_room"
    return block + unit, "added"


def replay(budget: int = 900) -> list[dict]:
    """All arms share the history, query, candidate limit and final character cap."""
    if budget < 1:
        raise ValueError("budget must be positive")
    rows = []
    with tempfile.TemporaryDirectory(prefix="yin-replay-", ignore_cleanup_errors=True) as tmp:
        for case in CASES:
            for arm in ARMS:
                pg = _history(case)
                folder = Path(tmp) / case.key / arm
                folder.mkdir(parents=True)
                cfg = {
                    "basePath": str(folder),
                    "prefetch": {
                        "dual_path": True, "include_message_vector": False, "include_notes": False,
                        "include_topic": arm != "qa", "include_yin": arm in ARMS[2:], "topic_v2_mode": True,
                    },
                }
                start = time.perf_counter()
                with (
                    patch("v3core.config._resolve_data_dir", return_value=folder),
                    patch("v3core.topic_recall._resolve_data_dir", return_value=folder),
                ):
                    block, trace = bench.prefetch_with_trace(
                        case.query, limit=4, config=cfg, pg=pg, q_emb=bench.embed_text(case.query),
                        max_chars=budget, is_new_session=True,
                    )
                if not trace["trace_id"]:
                    raise RuntimeError(f"missing recall trace for {case.key}/{arm}")
                injected = trace["injected_ids"]
                lookup = "off"
                if arm == ARMS[-1]:
                    block, lookup = _verify(case.query, block, injected, pg, budget)
                elapsed = time.perf_counter() - start
                if len(block) > budget:
                    raise RuntimeError("context exceeded its budget")
                rows.append({
                    "case": case.key, "arm": arm, "context": block, "chars": len(block),
                    "elapsed_ms": round(elapsed * 1000, 2), "injected": injected, "lookup": lookup,
                    "current": all(term in block for term in case.required) if case.required else None,
                    "stale": case.stale in block if case.stale else None,
                    "counter": case.counter in block if case.counter else None,
                    "silent": not block.strip() if case.silent else None,
                })
    return rows


def question(row: dict) -> dict:
    """Bind each blind decision to the exact rendered context, query and choices."""
    case = next(c for c in CASES if c.key == row["case"])
    prompt = {"context": row["context"], "query": case.query, "choices": dict(zip("ABC", case.choices, strict=True))}
    key = json.dumps([row["arm"], prompt], ensure_ascii=False, sort_keys=True)
    return {"id": hashlib.sha256(key.encode()).hexdigest()[:20], **prompt}


def summarize(rows: list[dict], answers: list[dict] | None = None) -> dict:
    decisions = {}
    if answers is not None:
        for answer in answers:
            if not isinstance(answer, dict) or set(answer) != {"id", "choice"}:
                raise ValueError("expected id and choice")
            key = answer["id"]
            if not isinstance(key, str) or key in decisions or answer["choice"] not in ("A", "B", "C"):
                raise ValueError("duplicate id or invalid choice")
            decisions[key] = answer["choice"]
        if decisions.keys() != {question(row)["id"] for row in rows}:
            raise ValueError("incomplete or mismatched answer set")

    gold = {case.key: case.correct for case in CASES}
    report = {}
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        totals = {}
        for metric in ("current", "counter", "stale", "silent"):
            values = [r[metric] for r in group if r[metric] is not None]
            totals[metric] = {"yes": sum(values), "total": len(values)}
        report[arm] = {
            "cases": len(group), **totals,
            "added": sum(r["lookup"] == "added" for r in group),
            "max_chars": max(r["chars"] for r in group),
            "correct_actions": None if answers is None else sum(
                decisions[question(r)["id"]] == gold[r["case"]] for r in group
            ),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=900)
    parser.add_argument("--export", type=Path, help="write fresh JSONL prompts without answers or arm names")
    parser.add_argument("--answers", type=Path, help="score a matching set of JSONL id/choice records")
    args = parser.parse_args()
    rows = replay(args.budget)
    answers = None
    if args.answers:
        answers = [json.loads(line) for line in args.answers.read_text(encoding="utf-8").splitlines()]
    report = summarize(rows, answers)
    if args.export:
        with args.export.open("x", encoding="utf-8") as f:
            for prompt in sorted(map(question, rows), key=lambda q: q["id"]):
                print(json.dumps(prompt, ensure_ascii=False), file=f)
    print(json.dumps({"budget": args.budget, "arms": report, "rows": rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
