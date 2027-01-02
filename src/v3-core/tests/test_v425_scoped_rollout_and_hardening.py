"""v4.25.0: Scoped rollout continuity, readiness diagnostics, and runtime hardening tests."""
from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_scoped_checkpoint_continuity_and_timeout_fallback(tmp_path: Path):
    from v3core import V3Core
    from v3core._deadline import PrefetchDeadline, PrefetchDeadlineExceeded
    from v3core.delivery_baseline import get_delivery_baseline_tracker
    from v3core.session_checkpoint import SessionCheckpoint
    from v3core.tools.api_get import handle_v3_get

    tracker = get_delivery_baseline_tracker()
    tracker.reset()

    # Unscoped identity/situation files must NEVER leak into scoped context.
    (tmp_path / "identity_block.md").write_text("GLOBAL_IDENTITY_SECRET", encoding="utf-8")
    (tmp_path / "situation_overview.md").write_text("GLOBAL_SITUATION_SECRET", encoding="utf-8")

    core = V3Core.__new__(V3Core)
    core._config = {
        "basePath": str(tmp_path),
        "inject": {"max_chars": 10000},
        "body": {"project_id": "proj-alpha", "agent_id": "ag-alpha", "default_scope": "project"},
        "prefetch": {"include_session_checkpoint": True, "scoped_qa_recall": True},
    }
    core._active_session_id = "s-scoped-1"
    core._session_contexts = {}
    core._injector = None
    core._pg_pool = None
    core._pg = None
    core._pg_was_connected = False
    core._identity_block = None
    core._identity_block_mtime = 0.0
    core._situation_overview = None
    core._situation_overview_mtime = 0.0
    core._derived_context_status = {}
    core._get_base_path = lambda: tmp_path
    core._checkpoint_pg_target = lambda: None
    core._checkpoint_state_dir = lambda: tmp_path / "checkpoints"
    core._store = SimpleNamespace(get_index=lambda: {"files": {}})

    # Save a checkpoint under dict config: must inherit body project_id / agent_id
    saved = core.save_session_checkpoint(
        "s-scoped-1",
        checkpoint=SessionCheckpoint(
            checkpoint_id="cp_scoped_1",
            session_id="s-scoped-1",
            goal="Ship scoped rollout",
            summary="M1 columns verified",
            next_steps=["Verify doctor --scope"],
            scope="project",
        ),
    )
    assert saved["success"] is True

    latest = core.get_latest_session_checkpoint("s-scoped-1")
    assert latest is not None
    assert latest["project_id"] == "proj-alpha"
    assert latest["agent_id"] == "ag-alpha"

    # Turn 1: timeout on recall_pool degrades gracefully to checkpoint block
    def _timeout_prefetch(query, session_id="", *, max_chars=None, deadline=None, read_context=None, trace=None, **_kw):
        raise PrefetchDeadlineExceeded("sql timeout", deadline=deadline, context="SQL")

    core.prefetch_to_context_block = _timeout_prefetch
    out1 = core.build_memory_context(
        "continue rollout",
        session_id="s-scoped-1",
        deadline=PrefetchDeadline(budget_s=6.5),
    )
    assert "Ship scoped rollout" in out1
    assert "GLOBAL_IDENTITY_SECRET" not in out1
    assert "GLOBAL_SITUATION_SECRET" not in out1

    # Turn 2: checkpoint already deduped in this session -> recall timeout must raise PDE
    with pytest.raises(PrefetchDeadlineExceeded):
        core.build_memory_context(
            "another turn",
            session_id="s-scoped-1",
            deadline=PrefetchDeadline(budget_s=6.5),
        )

    # Turn 3: new session gets both checkpoint + recall block cleanly
    saved2 = core.save_session_checkpoint(
        "s-scoped-2",
        checkpoint=SessionCheckpoint(
            checkpoint_id="cp_scoped_2",
            session_id="s-scoped-2",
            goal="Second session goal",
            scope="project",
        ),
    )
    assert saved2["success"] is True
    core.prefetch_to_context_block = lambda *a, **kw: "RECALL_UNIT_SCOPED"
    out3 = core.build_memory_context("query", session_id="s-scoped-2")
    assert "Second session goal" in out3
    assert "RECALL_UNIT_SCOPED" in out3
    assert "GLOBAL_IDENTITY_SECRET" not in out3

    res = json.loads(handle_v3_get({"target": "delivery_baseline", "session_id": "s-scoped-1", "limit": 5}, core=core))
    assert res["summary"]["sample_count"] == 2
    assert res["summary"]["timeout_count"] == 2
    assert res["summary"]["empty_delivery_count"] == 1
    non_empty = [r for r in res["recent"] if r["delivered_chars"] > 0]
    assert len(non_empty) == 1
    assert non_empty[0]["timed_out"] is True
    assert non_empty[0]["timeout_context"] == "SQL"
    assert "checkpoint" in non_empty[0]["admitted_layers"]


def test_qa_scope_sql_filter_uses_index_friendly_equality_and_inv_cache():
    from v3core.memory_scope import ReadContext, qa_scope_sql_filter
    from v3core.recall_pool import _scoped_qa_invalidation_clause, clear_scoped_qa_invalidation_cache

    sql_u, params_u = qa_scope_sql_filter(None, alias="q")
    assert "q.scope IS NULL" in sql_u and params_u == ()

    r_a = ReadContext(project_id="proj-a", agent_id="ag-1", session_id="s-1")
    sql_a, params_a = qa_scope_sql_filter(r_a, alias="q")
    assert "lower(btrim(q.scope))" not in sql_a
    assert "q.scope = 'project' AND q.project_id = %s" in sql_a
    assert params_a == ("proj-a", "ag-1", "s-1", "proj-a", "ag-1")

    clear_scoped_qa_invalidation_cache()

    class _MockCur:
        def __init__(self):
            self.calls = 0

        def execute(self, sql, params=None):
            self.calls += 1

        def fetchone(self):
            return ("public.derived_memory_invalidations",)

    cur = _MockCur()
    clause1 = _scoped_qa_invalidation_clause(cur, alias="q")
    clause2 = _scoped_qa_invalidation_clause(cur, alias="q")
    assert "derived_memory_invalidations" in clause1
    assert clause1 == clause2
    assert cur.calls == 2  # mock cursor bypasses DSN cache


def test_v3_health_scope_rollout_readiness_warnings(tmp_path: Path):
    from v3core.config_model import from_legacy_dict
    from v3core.tools.health import handle_v3_health

    cfg_warn = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "storage": {
            "pg": None,
            "rerank": {"endpoint": "https://rerank.example/v1", "model": "m"},
        },
        "body": {"project_id": "proj-a", "agent_id": "ag-1", "default_scope": "project"},
        "prefetch": {"scoped_qa_recall": False},
    })
    res = json.loads(handle_v3_health({}, effective_config=cfg_warn))
    rr = res["checks"]["scope"]["rollout_readiness"]
    assert rr["rerank_configured"] is True
    assert rr["rerank_allowed_for_current_scope"] is False
    assert "scoped_qa_recall_disabled" in rr["warnings"]
    assert "rerank_blocked_by_allowed_scopes" in rr["warnings"]

    cfg_ok = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "storage": {
            "pg": None,
            "rerank": {"endpoint": "https://rerank.example/v1", "model": "m", "allowed_scopes": ["global", "project", "agent"]},
        },
        "body": {"project_id": "proj-a", "agent_id": "ag-1", "default_scope": "project"},
        "prefetch": {"scoped_qa_recall": True},
    })
    res_ok = json.loads(handle_v3_health({}, effective_config=cfg_ok))
    rr_ok = res_ok["checks"]["scope"]["rollout_readiness"]
    assert rr_ok["rerank_allowed_for_current_scope"] is True
    assert rr_ok["warnings"] == []

    # Unscoped V3Config with storage.rerank configured must report rerank_configured=True
    cfg_unscoped_rerank = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "storage": {
            "pg": None,
            "rerank": {"endpoint": "https://rerank.example/v1", "model": "m"},
        },
    })
    res_ur = json.loads(handle_v3_health({}, effective_config=cfg_unscoped_rerank))
    rr_ur = res_ur["checks"]["scope"]["rollout_readiness"]
    assert rr_ur["rerank_configured"] is True
    assert rr_ur["rerank_allowed_for_current_scope"] is True
    assert rr_ur["warnings"] == []


def test_doctor_scope_cli_detects_mixed_topology_and_redacts_secrets(tmp_path: Path, capsys):
    from v3core.distribution_cli import main

    p_default = tmp_path / "default"
    p_default.mkdir()
    (p_default / "config.yaml").write_text(
        """
mode: local
storage:
  pg:
    host: 127.0.0.1
    port: 5433
    database: hippocampus
    user: postgres
    password: SUPER_SECRET_PASSWORD_DO_NOT_LEAK
""",
        encoding="utf-8",
    )
    p_art = tmp_path / "art"
    p_art.mkdir()
    (p_art / "config.yaml").write_text(
        """
mode: local
body:
  project_id: art-proj
  agent_id: art-agent
  default_scope: project
prefetch:
  scoped_qa_recall: false
storage:
  pg:
    host: 127.0.0.1
    port: 5433
    database: hippocampus
    user: postgres
    password: ANOTHER_SECRET_PASSWORD
  rerank:
    endpoint: https://rerank.example/v1
""",
        encoding="utf-8",
    )

    rc = main(["doctor", "--scope", "--json", "--profiles-dir", str(tmp_path)])
    assert rc == 1
    out = capsys.readouterr().out
    assert "SUPER_SECRET_PASSWORD_DO_NOT_LEAK" not in out
    assert "ANOTHER_SECRET_PASSWORD" not in out
    data = json.loads(out)
    assert data["profile_count"] == 2
    assert data["mixed_mode_shared_db"] is True
    assert "127.0.0.1:5433/hippocampus" in data["shared_db_groups"]
    art_entry = next(p for p in data["profiles"] if p["profile"] == "art")
    assert "scoped_qa_recall_disabled" in art_entry["warnings"]
    assert "rerank_blocked_by_allowed_scopes" in art_entry["warnings"]

    # Clean scoped-only directory returns rc=0
    clean_dir = tmp_path / "clean"
    clean_art = clean_dir / "art"
    clean_art.mkdir(parents=True)
    (clean_art / "config.yaml").write_text(
        """
body:
  project_id: art-proj
  default_scope: project
prefetch:
  scoped_qa_recall: true
storage:
  rerank:
    endpoint: https://rerank.example/v1
    allowed_scopes: ["global", "project"]
""",
        encoding="utf-8",
    )
    rc_ok = main(["doctor", "--scope", "--json", "--profiles-dir", str(clean_dir)])
    assert rc_ok == 0
    ok_data = json.loads(capsys.readouterr().out)
    assert ok_data["status"] == "ok"


def test_runtime_integrity_ignores_pycache_mtime_but_flags_source_edit(tmp_path: Path):
    from v3core.runtime_integrity import approved_from_wheel, build_report
    from v3core.runtime_integrity.models import ProcessInfo, VERDICT_HEALTHY

    sp = tmp_path / "gen_sp"
    pkg = sp / "v3core"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("MARKER = 'APPROVED'\n", encoding="utf-8", newline="\n")
    (pkg / "embed_chunks.py").write_text("# c\n", encoding="utf-8", newline="\n")
    (pkg / "embedding.py").write_text("# e\n", encoding="utf-8", newline="\n")
    di = sp / "v3_core-4.25.0.dist-info"
    di.mkdir()
    (di / "METADATA").write_text("Name: v3-core\nVersion: 4.25.0\n", encoding="utf-8", newline="\n")

    whl = tmp_path / "v3_core-4.25.0-py3-none-any.whl"
    with zipfile.ZipFile(whl, "w") as z:
        z.writestr("v3core/__init__.py", "MARKER = 'APPROVED'\n")
        z.writestr("v3core/embed_chunks.py", "# c\n")
        z.writestr("v3core/embedding.py", "# e\n")
        z.writestr("v3_core-4.25.0.dist-info/METADATA", "Name: v3-core\nVersion: 4.25.0\n")

    past = time.time() - 3600
    for f in pkg.rglob("*"):
        os.utime(f, (past, past))
    os.utime(pkg, (past, past))

    # Simulate Python creating __pycache__ AFTER process started
    pycache = pkg / "__pycache__"
    pycache.mkdir()
    pyc = pycache / "__init__.cpython-311.pyc"
    pyc.write_bytes(b"fake-pyc")
    future = time.time() + 3600
    os.utime(pyc, (future, future))
    os.utime(pycache, (future, future))
    os.utime(pkg, (future, future))

    approved = approved_from_wheel(whl, tag="v4.25.0")
    proc = ProcessInfo(
        role="gateway",
        pid=5101,
        ppid=1,
        name="python.exe",
        executable=sys.executable,
        cmdline="python -m hermes_cli.main gateway run",
        cwd=None,
        pythonpath=str(sp),
        virtual_env="",
        path_present=True,
        path_entry_count=1,
        started_at=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time())),
    )
    report_clean = build_report(extra_roots=[sp], approved=approved, processes=[proc])
    assert report_clean.verdict == VERDICT_HEALTHY
    assert report_clean.severity == "info"

    # Now touch a real .py source file with a future mtime -> MUST trigger stale_process
    os.utime(pkg / "embedding.py", (future, future))
    report_stale = build_report(extra_roots=[sp], approved=approved, processes=[proc])
    assert report_stale.verdict == VERDICT_HEALTHY
    assert report_stale.severity == "warn"
    assert any("stale_process=True" in n for n in report_stale.live_processes[0].notes)


def test_pg_pool_evicts_expired_idle_connections_and_reuses_fresh():
    from v3core.pg_pool import PgPool

    created = []

    class _FakeConn:
        def __init__(self, idx: int):
            self.idx = idx
            self.autocommit = True
            self.closed = False

        def cursor(self):
            class _C:
                def __enter__(self): return self
                def __exit__(self, *a): return False
                def execute(self, *a, **kw): pass
            return _C()

        def get_transaction_status(self):
            return 0

        def close(self):
            self.closed = True

    def _factory():
        c = _FakeConn(len(created) + 1)
        created.append(c)
        return c

    pool = PgPool(connect=_factory, max_connections=2, min_connections=1, max_idle_age=0.05)
    try:
        assert len(created) == 1
        # Fresh reuse before max_idle_age expires
        with pool.lease() as lease1:
            assert lease1.connection is created[0]
        assert pool.stats()["evicted_idle"] == 0

        # Wait past max_idle_age -> stale idle connection must be evicted and replaced
        time.sleep(0.08)
        with pool.lease() as lease2:
            assert lease2.connection is created[1]
        assert created[0].closed is True
        st = pool.stats()
        assert st["evicted_idle"] == 1
        assert st["closed"] == 1
    finally:
        pool.shutdown(timeout=1.0)

    # max_idle_age=None disables eviction
    created_disabled = []
    pool_no_evict = PgPool(
        connect=lambda: created_disabled.append(_FakeConn(len(created_disabled) + 1)) or created_disabled[-1],
        max_connections=2,
        min_connections=1,
        max_idle_age=None,
    )
    try:
        time.sleep(0.02)
        with pool_no_evict.lease() as lease3:
            assert lease3.connection is created_disabled[0]
        assert pool_no_evict.stats()["evicted_idle"] == 0
    finally:
        pool_no_evict.shutdown(timeout=1.0)


def test_explicit_memory_read_scope_filter_keeps_legacy_rows_in_default():
    from v3core.active_memory_store import _read_scope_filter
    from v3core.evidence_selection import ComplementCandidate, fetch_bounded_complements
    from v3core.memory_scope import ReadContext

    sql_default, params_default = _read_scope_filter(ReadContext())
    assert "COALESCE(" in sql_default and "'global'" in sql_default
    assert params_default == []

    sql_scoped, params_scoped = _read_scope_filter(ReadContext(project_id="pilot"))
    assert "ELSE 'global'" not in sql_scoped
    assert "NULLIF(LOWER(BTRIM(provenance->>'scope')), '') = 'global'" in sql_scoped
    assert params_scoped == ["pilot"]

    class _Provider:
        def fetch_for_anchors(self, anchors):
            return [
                ComplementCandidate(
                    source_id="mem_legacy_unscoped",
                    kind="active_memory",
                    title="legacy",
                    content="legacy body",
                    edge_kind="revision_relation",
                    anchor_source_id="qa_1",
                    memory_scope=None,
                    validity_status="active",
                )
            ]

    anchors = [SimpleNamespace(source_id="qa_1")]
    acc_scoped, dec_scoped = fetch_bounded_complements(
        anchors, reader=ReadContext(project_id="pilot"), provider=_Provider()
    )
    assert acc_scoped == []
    assert any(d["source_id"] == "mem_legacy_unscoped" and d["reason"] == "scope_denied" for d in dec_scoped)

    acc_unscoped, _ = fetch_bounded_complements(anchors, reader=None, provider=_Provider())
    assert [c.source_id for c in acc_unscoped] == ["mem_legacy_unscoped"]
