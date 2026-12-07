# -*- coding: utf-8 -*-
"""Phase 4 tests: Shared Brain + Local Bodies, configurable vector dims, and cross-platform packaging."""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
SCRIPTS_DIR = REPO_ROOT / "src" / "v3-core" / "scripts"
for _p in (str(V3CORE_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v3core.active_memory_store import (
    ActiveMemoryReader,
    ActiveMemoryWriter,
    REQUIRED_CORRECTION_AUTHORITY,
)
from v3core.bridge_contract import get_bridge_capabilities
from v3core.config_model import from_legacy_dict
from v3core.distribution_cli import _scan_destructive_sql
from v3core.memory_scope import (
    ERR_SCOPE_OWNERSHIP_CONFLICT,
    MemoryScope,
    ReadContext,
    can_mutate,
    filter_items_by_scope,
    is_visible,
    pg_advisory_lock,
)
from v3core.session_checkpoint import SessionCheckpoint, load_latest_checkpoint, save_checkpoint
from v3core.tools.store import _extract_provenance
from v3core.vector_dim import (
    render_ddl_for_vector_dim,
    validate_embedding_vector,
    validate_vector_dim,
)


def test_memory_scope_validation_visibility_and_mutation():
    # Valid scopes
    assert MemoryScope(scope="global").validate().scope == "global"
    assert MemoryScope(scope="project", project_id="proj-a").validate().project_id == "proj-a"
    assert MemoryScope(scope="agent", agent_id="hermes-1").validate().agent_id == "hermes-1"
    assert MemoryScope(scope="session", session_id="s-1").validate().session_id == "s-1"

    # Fail-closed validation
    with pytest.raises(ValueError):
        MemoryScope(scope="unknown").validate()
    with pytest.raises(ValueError):
        MemoryScope(scope="project").validate()
    with pytest.raises(ValueError):
        MemoryScope(scope="agent").validate()
    with pytest.raises(ValueError):
        MemoryScope(scope="session").validate()

    # Visibility matrix
    r_a = ReadContext(agent_id="hermes-desktop", project_id="proj-x", session_id="s-1")
    r_b = ReadContext(agent_id="pi-laptop", project_id="proj-y", session_id="s-2")
    assert is_visible(MemoryScope(scope="global"), r_a) is True
    assert is_visible(MemoryScope(scope="global"), r_b) is True
    assert is_visible(MemoryScope(scope="project", project_id="proj-x"), r_a) is True
    assert is_visible(MemoryScope(scope="project", project_id="proj-x"), r_b) is False
    assert is_visible(MemoryScope(scope="agent", agent_id="hermes-desktop"), r_a) is True
    assert is_visible(MemoryScope(scope="agent", agent_id="hermes-desktop"), r_b) is False
    assert is_visible(MemoryScope(scope="session", session_id="s-1"), r_a) is True
    assert is_visible(MemoryScope(scope="session", session_id="s-1"), r_b) is False

    # Mutation ownership guard
    ok, err = can_mutate(MemoryScope(scope="agent", agent_id="hermes-desktop"), r_b)
    assert ok is False and err == ERR_SCOPE_OWNERSHIP_CONFLICT
    ok2, err2 = can_mutate(MemoryScope(scope="agent", agent_id="hermes-desktop"), r_a)
    assert ok2 is True and err2 == ""

    # Filter helper
    items = [
        {"title": "g", "provenance": {"scope": "global"}},
        {"title": "p", "provenance": {"scope": "project", "project_id": "proj-x"}},
        {"title": "a", "provenance": {"scope": "agent", "agent_id": "hermes-desktop"}},
    ]
    assert [x["title"] for x in filter_items_by_scope(items, r_a)] == ["g", "p", "a"]
    assert [x["title"] for x in filter_items_by_scope(items, r_b)] == ["g"]


def test_body_identity_config_and_provenance_forwarding(tmp_path: Path):
    cfg = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "body": {"agent_id": "pi-laptop", "project_id": "hippo", "host": "pi", "default_scope": "project"},
    })
    assert cfg.body.agent_id == "pi-laptop"
    assert cfg.body.project_id == "hippo"
    assert cfg.body.default_scope == "project"

    prov = _extract_provenance({"scope": "project", "project_id": "hippo", "agent_id": "pi-laptop"})
    assert prov == {"scope": "project", "project_id": "hippo", "agent_id": "pi-laptop"}

    caps = get_bridge_capabilities()["capabilities"]
    assert caps["scopes"] == "v1"
    assert caps["configurable_dim"] == "v1"


def test_active_memory_writer_and_reader_scope_enforcement():
    class _FakePool:
        @contextlib.contextmanager
        def lease(self, timeout=5.0):
            raise RuntimeError("not used for validation failure")

    writer = ActiveMemoryWriter(pool=_FakePool(), embed_cfg=None)
    # Incomplete scope fails closed before any DB lease
    res = writer.create(
        category="arch",
        title="缺失项目ID",
        content="不应写入",
        provenance={"scope": "project"},
    )
    assert res.success is False
    assert "project_id" in (res.error or "")

    # Ownership check on archive() and correct()
    class _LockCur:
        def __init__(self, prov):
            self._prov = prov
            self._one = None

        def execute(self, sql, params=None):
            sl = " ".join(str(sql).split()).lower()
            if "from public.explicit_memories" in sl and "for update" in sl:
                from datetime import datetime, timezone
                dt = datetime(2026, 12, 7, tzinfo=timezone.utc)
                self._one = (
                    "mem_1", "arch", "t", "c", [], self._prov, "active", dt, dt, None, None,
                )
            elif "from public.explicit_memories" in sl:
                self._one = ("mem_1", "active", self._prov)
            else:
                self._one = None

        def fetchone(self):
            return self._one

    class _Conn:
        autocommit = True

        def __init__(self, prov):
            self._prov = prov

        def cursor(self):
            return _LockCur(self._prov)

        def rollback(self):
            pass

        def commit(self):
            pass

    class _Pool2:
        def __init__(self, prov):
            self._prov = prov

        def lease(self, timeout=5.0):
            return SimpleNamespace(connection=_Conn(self._prov), close=lambda: None)

    w2 = ActiveMemoryWriter(pool=_Pool2({"scope": "agent", "agent_id": "agent-a"}), embed_cfg=None)
    arch = w2.archive("mem_1", actor_agent_id="agent-b")
    assert arch.hard_rejected is True
    assert arch.error == ERR_SCOPE_OWNERSHIP_CONFLICT

    corr = w2.correct(
        "mem_1",
        "越权改写",
        authority=REQUIRED_CORRECTION_AUTHORITY,
        actor_agent_id="agent-b",
    )
    assert corr["success"] is False
    assert corr["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT, corr


def test_session_checkpoint_project_scope_handoff_and_advisory_lock(tmp_path: Path):
    cp = SessionCheckpoint(
        checkpoint_id="cp_proj_1",
        session_id="hermes-s1",
        agent_id="hermes-desktop",
        project_id="proj-shared",
        scope="project",
        goal="跨设备续接",
        summary="已完成阶段四设计",
    )
    save_checkpoint(cp, state_dir=tmp_path)
    loaded = load_latest_checkpoint("pi-s2", state_dir=tmp_path, project_id="proj-shared")
    assert loaded is not None
    assert loaded.checkpoint_id == "cp_proj_1"

    # Advisory lock busy vs acquired
    class _BusyCur:
        def __init__(self, val): self._val = val
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, sql, params=None): pass
        def fetchone(self): return (self._val,)

    class _BusyPg:
        def __init__(self, val): self._val = val
        def cursor(self): return _BusyCur(self._val)

    with pg_advisory_lock(_BusyPg(False), "k1") as acq:
        assert acq is False
    with pg_advisory_lock(_BusyPg(True), "k1") as acq:
        assert acq is True


def test_configurable_vector_dim_and_cross_platform_installers(monkeypatch):
    with pytest.raises(ValueError):
        validate_vector_dim(True)
    with pytest.raises(ValueError):
        validate_vector_dim(16)
    with pytest.raises(ValueError):
        validate_vector_dim(8192)

    sample_sql = (
        "CREATE TABLE IF NOT EXISTS public.t (id TEXT PRIMARY KEY, embedding VECTOR(1024));\n"
        "CREATE INDEX IF NOT EXISTS t_ivf ON public.t USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);\n"
        "CREATE INDEX IF NOT EXISTS t_id_idx ON public.t (id);\n"
    )
    assert render_ddl_for_vector_dim(sample_sql, 1024) == sample_sql

    ddl_768 = render_ddl_for_vector_dim(sample_sql, 768)
    assert "VECTOR(768)" in ddl_768 and "USING ivfflat" in ddl_768

    ddl_3072 = render_ddl_for_vector_dim(sample_sql, 3072)
    assert "VECTOR(3072)" in ddl_3072
    assert "USING ivfflat" not in ddl_3072
    assert "t_id_idx" in ddl_3072

    # bootstrap_alpha_db.load_alpha_ddl(dim=1536) passes _scan_destructive_sql
    import bootstrap_alpha_db as bdb
    ddl_1536, _ = bdb.load_alpha_ddl(REPO_ROOT, embed_dim=1536)
    assert "VECTOR(1536)" in ddl_1536 and "VECTOR(1024)" not in ddl_1536
    scan = _scan_destructive_sql(ddl_1536)
    forbidden = [v for v in scan["violations"] if v["kind"] == "forbidden_keyword"]
    assert forbidden == [], forbidden
    from v3core.distribution_cli import _expand_alpha_include, _package_sql
    upg_1536 = render_ddl_for_vector_dim(_expand_alpha_include(_package_sql("upgrade_v0_2.sql")), 1536)
    upg_scan = _scan_destructive_sql(upg_1536)
    assert upg_scan["clean"] is True, upg_scan["violations"]

    validate_embedding_vector([0.1] * 768, 768)
    with pytest.raises(ValueError):
        validate_embedding_vector([0.1] * 1024, 768)

    # doctor_full cross-table dim skew detection
    from v3core import doctor_full as df
    monkeypatch.setattr(df, "_probe_db_vector_dims", lambda *a, **k: {"qa_pairs": 768, "topics": 1024})
    res = df._check_dimensions_consistency({"embed_dim_configured": 768}, {"host": "127.0.0.1", "port": 55432, "database": "x", "user": "u"}, 2.0)
    assert res["status"] == "fail"
    assert "skew" in res["detail"]

    # Cross-platform installers exist & match wheel prefixes
    sh_install = (REPO_ROOT / "install" / "install.sh").read_text(encoding="utf-8")
    sh_uninstall = (REPO_ROOT / "install" / "uninstall.sh").read_text(encoding="utf-8")
    assert "v3_core-*.whl" in sh_install and "v3_hermes_plugin-*.whl" in sh_install
    assert "v3-hermes-plugin" in sh_uninstall
