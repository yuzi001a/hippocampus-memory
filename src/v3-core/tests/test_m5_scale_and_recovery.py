# -*- coding: utf-8 -*-
"""Offline tests for M5 scale/ANN bench, fault recovery, backfill pause/yield, and progress accounting."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
for _p in (str(_CORE_SRC), str(_CORE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml  # noqa: E402
from eval.m5_fault_recovery import (  # noqa: E402
    format_markdown_report as format_fault_report,
    run_m5_fault_recovery_suite,
)
from eval.m5_scale_bench import (  # noqa: E402
    format_markdown_report as format_scale_report,
    measure_ann_recall_loss,
    plan_scale_tier,
    run_m5_scale_benchmark,
)
from v3core.pipeline_progress import collect_pipeline_progress  # noqa: E402
from v3core.tools import embedding_backfill as backfill  # noqa: E402


def test_m5_scale_tiers_controls_and_ann_recall_loss():
    p10k = plan_scale_tier("10k", distractor_density=0.9, project_selectivity=0.02, corpus_age_days=365, history_depth=80)
    p100k = plan_scale_tier("100k")
    p1m = plan_scale_tier("1m")
    assert p10k["rows"]["conversation_stream"] == 10_000
    assert p100k["rows"]["conversation_stream"] == 100_000
    assert p1m["rows"]["conversation_stream"] == 1_000_000
    assert p10k["controls"]["project_selectivity"] == 0.02
    assert p10k["controls"]["history_depth"] == 80
    assert "simulation_boundary" in p1m and "1 year" in p1m["simulation_boundary"]

    ann_low_sel = measure_ann_recall_loss(total_vectors=1500, project_selectivity=0.02, top_k=10, global_probe_k=30, distractor_density=0.9)
    assert ann_low_sel["naive_post_filter"]["recall_loss"] > 0.0
    assert ann_low_sel["scoped_pre_filter"]["recall_loss"] == 0.0
    assert ann_low_sel["scoped_pre_filter"]["recall_at_k"] == 1.0

    bench = run_m5_scale_benchmark()
    assert [t["tier"] for t in bench["tiers"]] == ["10k", "100k", "1m"]
    md = format_scale_report(bench)
    assert "1m" in md and "post_filter_loss" in md


def test_m5_fault_recovery_seven_scenarios_in_sandbox(tmp_path):
    res = run_m5_fault_recovery_suite(sandbox_dir=tmp_path)
    assert res["scenario_count"] == 7
    assert res["all_passed"] is True
    by_name = {s["scenario"]: s for s in res["scenarios"]}
    assert by_name["pg_disconnect"]["lost_items"] == 0
    assert by_name["embedding_offline_keyword_fallback"]["cross_project_leaks"] == 0
    assert by_name["crash_before_source_commit"]["duplicate_effects"] == 0
    assert by_name["crash_after_source_commit_before_ack"]["duplicate_effects"] == 0
    assert by_name["crash_after_revision_commit_before_cache_refresh"]["stale_resurrected"] is False
    assert "pg_disconnect" in format_fault_report(res)


def test_m5_backfill_pause_resume_foreground_yield_and_cli_validation(monkeypatch, tmp_path):
    remaining_rows = [
        {"topic_id": "t1", "title": "T1", "summary": "S1", "body": "B1", "keywords": [], "status": "active", "_marker_id": "t1"},
        {"topic_id": "t2", "title": "T2", "summary": "S2", "body": "B2", "keywords": [], "status": "active", "_marker_id": "t2"},
        {"topic_id": "t3", "title": "T3", "summary": "S3", "body": "B3", "keywords": [], "status": "active", "_marker_id": "t3"},
        {"topic_id": "t4", "title": "T4", "summary": "S4", "body": "B4", "keywords": [], "status": "active", "_marker_id": "t4"},
    ]
    repaired_ids: list[str] = []

    class _FakeCur:
        def __init__(self, conn):
            self._conn = conn
            self._rows = []
            self.description = [(c,) for c in ("topic_id", "title", "summary", "body", "keywords", "status", "_marker_id")]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).split())
            if "FROM public.topics t" in s:
                after_key = (params or {}).get("after_key")
                lim = int((params or {}).get("limit") or 10)
                rows = [r for r in remaining_rows if r["topic_id"] not in repaired_ids and (after_key is None or r["topic_id"] > after_key)]
                self._rows = [tuple(r[c] for c in ("topic_id", "title", "summary", "body", "keywords", "status", "_marker_id")) for r in rows[:lim]]
            else:
                self._rows = []

        def fetchall(self):
            return list(self._rows)

    class _FakeConn:
        autocommit = True

        def cursor(self):
            return _FakeCur(self)

        def commit(self):
            pass

    from contextlib import contextmanager

    @contextmanager
    def _fake_lock(*args, **kwargs):
        yield object()

    def _fake_repair(conn, row, spec, table, embed_cfg, st, marker_id, write_cursor):
        repaired_ids.append(row["topic_id"])
        st.repaired += 1
        return True

    monkeypatch.setattr(backfill, "_lock_current_row", _fake_lock)
    monkeypatch.setattr(backfill, "_repair_plain_row", _fake_repair)
    monkeypatch.setattr("v3core.embed_failures.resolve_embedding_failures_for_entity", lambda *a, **k: None)

    sleeps: list[float] = []
    clock = [0.0]

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        clock[0] += sec

    fg_checks = [True, False]
    pause_flag = [False]

    def _pause_after_yield() -> bool:
        return pause_flag[0]

    def _fg() -> bool:
        val = fg_checks.pop(0) if fg_checks else False
        if not val:
            pause_flag[0] = True
        return val

    # Pass 1: 1 batch of 2 rows, yields to foreground, then pauses cleanly
    st1 = backfill.backfill_table(
        _FakeConn(),
        "topics",
        embed_cfg={"_fingerprint": "fp"},
        apply=True,
        limit=10,
        batch_size=2,
        yield_seconds=0.05,
        foreground_active=_fg,
        pause_check=_pause_after_yield,
        sleep_fn=_sleep,
        clock_fn=lambda: clock[0],
    )
    assert st1.repaired == 2
    assert st1.batches_completed == 1
    assert st1.foreground_yields >= 1
    assert st1.paused is True

    # Pass 2: resume without pause -> finishes remaining 2 rows
    st2 = backfill.backfill_table(
        _FakeConn(),
        "topics",
        embed_cfg={"_fingerprint": "fp"},
        apply=True,
        limit=10,
        batch_size=2,
        yield_seconds=0.05,
        sleep_fn=_sleep,
        clock_fn=lambda: clock[0],
    )
    assert st2.repaired == 2
    assert st2.paused is False
    assert repaired_ids == ["t1", "t2", "t3", "t4"]

    # CLI validation rejects negative --yield-ms before touching PG
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"storage": {"embed": {"endpoint": "https://e.invalid/v1", "model": "m", "apiKey": "k", "dim": 8}, "pg": {"host": "127.0.0.1", "port": 59987, "database": "x", "user": "u", "password": "p"}}}),
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": str(_CORE_SRC), "V3CORE_CONFIG": str(cfg_path), "V3CORE_PG_PASSWORD": "p"}
    proc = subprocess.run(
        [sys.executable, "-m", "v3core.tools.embedding_backfill", "--table", "topics", "--yield-ms", "-1"],
        capture_output=True, text=True, env=env, cwd=str(_CORE_ROOT), timeout=30,
    )
    assert proc.returncode == 2 and "--yield-ms must be" in proc.stderr


def test_m5_pipeline_progress_separates_markers_from_db_rows(tmp_path):
    live_dir = tmp_path / "j" / "pending_live_buffer"
    qa_dir = tmp_path / "j" / "pending_qa"
    live_dir.mkdir(parents=True)
    qa_dir.mkdir(parents=True)
    (live_dir / "a.json").write_text(json.dumps({"id": 1}), encoding="utf-8")
    (qa_dir / "b.json").write_text(json.dumps({"id": 2}), encoding="utf-8")

    prog = collect_pipeline_progress(tmp_path, conn=None)
    assert prog["received"]["pending_live_markers"] == 1
    assert isinstance(prog["received"]["oldest_pending_live_age_s"], float)
    assert prog["processed"]["pending_qa_markers"] == 1
    assert isinstance(prog["processed"]["oldest_pending_qa_age_s"], float)
    assert prog["accounting"]["markers_and_rows_may_overlap"] is True
    assert len(prog["accounting"]["non_additive_pairs"]) == 2
