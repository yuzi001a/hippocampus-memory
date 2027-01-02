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
    # Colliding session_id owned by another project or agent must fail closed
    r_same_sess_other_proj = ReadContext(agent_id="hermes-desktop", project_id="proj-y", session_id="s-1")
    r_same_sess_agent_only = ReadContext(agent_id="hermes-desktop", session_id="s-1")
    assert is_visible(
        MemoryScope(scope="session", session_id="s-1", project_id="proj-x", agent_id="hermes-desktop"),
        r_a,
    ) is True
    assert is_visible(
        MemoryScope(scope="session", session_id="s-1", project_id="proj-x", agent_id="hermes-desktop"),
        r_same_sess_other_proj,
    ) is False
    assert is_visible(
        MemoryScope(scope="session", session_id="s-1", project_id="proj-x", agent_id="hermes-desktop"),
        r_same_sess_agent_only,
    ) is False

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


def test_filter_items_by_scope_legacy_and_unscoped_isolation():
    items = [
        {"title": "global", "provenance": {"scope": "global"}},
        {"title": "legacy-missing"},
        {"title": "legacy-empty", "provenance": {"scope": ""}},
        {"title": "proj-a", "provenance": {"scope": "project", "project_id": "proj-a"}},
        {"title": "proj-b", "provenance": {"scope": "project", "project_id": "proj-b"}},
        {"title": "agent-1", "provenance": {"scope": "agent", "agent_id": "agent-1"}},
        {"title": "sess-1", "provenance": {"scope": "session", "session_id": "sess-1"}},
        {"title": "invalid-proj", "provenance": {"scope": "project"}},
        {"title": "invalid-bogus", "provenance": {"scope": "bogus"}},
    ]

    # Default unscoped reader (reader=None): keep global + legacy unscoped only; drop scoped/invalid.
    assert [x["title"] for x in filter_items_by_scope(items, reader=None)] == [
        "global",
        "legacy-missing",
        "legacy-empty",
    ]

    # Scoped reader: drop legacy unscoped and invalid-scope items; keep verified global + matching scope.
    scoped_reader = ReadContext(project_id="proj-a")
    assert [x["title"] for x in filter_items_by_scope(items, reader=scoped_reader)] == [
        "global",
        "proj-a",
    ]

    # Unrestricted reader without include_scopes sees everything.
    assert len(filter_items_by_scope(items, reader=ReadContext(unrestricted=True))) == len(items)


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


def test_can_mutate_fail_closed_matrix():
    agent_only = ReadContext(agent_id="ag-a")
    proj_only = ReadContext(project_id="proj-a")
    full_a = ReadContext(agent_id="ag-a", project_id="proj-a", session_id="s-1")
    full_b = ReadContext(agent_id="ag-b", project_id="proj-b", session_id="s-2")
    unrestricted = ReadContext(agent_id="ag-a", unrestricted=True)

    # Project scope requires exact matching project_id (agent-only denied)
    assert can_mutate(MemoryScope(scope="project", project_id="proj-a"), agent_only) == (
        False, ERR_SCOPE_OWNERSHIP_CONFLICT
    )
    assert can_mutate(MemoryScope(scope="project", project_id="proj-a"), full_b) == (
        False, ERR_SCOPE_OWNERSHIP_CONFLICT
    )
    assert can_mutate(MemoryScope(scope="project", project_id="proj-a"), proj_only) == (True, "")
    assert can_mutate(MemoryScope(scope="project", project_id="proj-a"), full_a) == (True, "")

    # Agent scope requires exact matching agent_id (project-only denied)
    assert can_mutate(MemoryScope(scope="agent", agent_id="ag-a"), proj_only) == (
        False, ERR_SCOPE_OWNERSHIP_CONFLICT
    )
    assert can_mutate(MemoryScope(scope="agent", agent_id="ag-a"), full_b) == (
        False, ERR_SCOPE_OWNERSHIP_CONFLICT
    )
    assert can_mutate(MemoryScope(scope="agent", agent_id="ag-a"), agent_only) == (True, "")
    assert can_mutate(MemoryScope(scope="agent", agent_id="ag-a"), full_a) == (True, "")

    # Session scope requires exact matching session_id (plus matching project_id/agent_id when present)
    assert can_mutate(MemoryScope(scope="session", session_id="s-1"), full_b) == (
        False, ERR_SCOPE_OWNERSHIP_CONFLICT
    )
    assert can_mutate(MemoryScope(scope="session", session_id="s-1"), agent_only) == (
        False, ERR_SCOPE_OWNERSHIP_CONFLICT
    )
    assert can_mutate(MemoryScope(scope="session", session_id="s-1"), full_a) == (True, "")
    sess_bound = MemoryScope(scope="session", session_id="s-1", project_id="proj-a", agent_id="ag-a")
    assert can_mutate(sess_bound, ReadContext(project_id="proj-b", agent_id="ag-a", session_id="s-1")) == (
        False, ERR_SCOPE_OWNERSHIP_CONFLICT
    )
    assert can_mutate(sess_bound, ReadContext(project_id="proj-a", agent_id="ag-b", session_id="s-1")) == (
        False, ERR_SCOPE_OWNERSHIP_CONFLICT
    )
    assert can_mutate(sess_bound, ReadContext(agent_id="ag-a", session_id="s-1")) == (
        False, ERR_SCOPE_OWNERSHIP_CONFLICT
    )
    assert can_mutate(sess_bound, full_a) == (True, "")

    # Global, missing, or unknown scope rejected for non-unrestricted scoped actors
    for bad_scope in (
        MemoryScope(scope="global"),
        MemoryScope(scope=""),
        MemoryScope(scope="unknown"),
        MemoryScope(scope="project", project_id=""),
        MemoryScope(scope="agent", agent_id=""),
        MemoryScope(scope="session", session_id=""),
    ):
        assert can_mutate(bad_scope, full_a) == (False, ERR_SCOPE_OWNERSHIP_CONFLICT)
        assert can_mutate(bad_scope, None) == (True, "")
        assert can_mutate(bad_scope, unrestricted) == (True, "")


def test_writer_archive_and_correct_enforce_scoped_config_automatically():
    from datetime import datetime, timezone

    class _RecordingPool:
        def __init__(self, prov):
            self.prov = prov
            self.updates = 0

        def lease(self, timeout=5.0):
            pool = self

            class _Cur:
                def __init__(self):
                    self._one = None

                def execute(self, sql, params=None):
                    sl = " ".join(str(sql).split()).lower()
                    if sl.startswith("update "):
                        pool.updates += 1
                    if "from public.explicit_memories" in sl and "for update" in sl:
                        dt = datetime(2026, 12, 7, tzinfo=timezone.utc)
                        self._one = (
                            "mem_1", "arch", "t", "c", [], pool.prov, "active", dt, dt, None, None,
                        )
                    elif "from public.explicit_memories" in sl:
                        self._one = ("mem_1", "active", pool.prov)
                    else:
                        self._one = None

                def fetchone(self):
                    return self._one

            class _Conn:
                autocommit = True

                def cursor(self):
                    return _Cur()

                def rollback(self):
                    pass

                def commit(self):
                    pass

            return SimpleNamespace(connection=_Conn(), close=lambda: None)

    scoped_cfg = {"body": {"project_id": "proj-a", "agent_id": "ag-a"}}

    # Foreign project, foreign agent, session without active session_id, global, missing scope -> all denied
    for foreign_prov in (
        {"scope": "project", "project_id": "proj-b"},
        {"scope": "agent", "agent_id": "ag-b"},
        {"scope": "session", "session_id": "s-other"},
        {"scope": "global"},
        {},
    ):
        pool = _RecordingPool(foreign_prov)
        w = ActiveMemoryWriter(pool=pool, config=scoped_cfg, embed_cfg=None)
        arch = w.archive("mem_1")
        assert arch.found is True
        assert arch.hard_rejected is True
        assert arch.error == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert pool.updates == 0

        corr = w.correct("mem_1", "overwrite", authority=REQUIRED_CORRECTION_AUTHORITY)
        assert corr["success"] is False
        assert corr["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert pool.updates == 0

    # Own project and own agent succeed automatically when config matches
    for own_prov in (
        {"scope": "project", "project_id": "proj-a"},
        {"scope": "agent", "agent_id": "ag-a"},
    ):
        pool = _RecordingPool(own_prov)
        w = ActiveMemoryWriter(pool=pool, config=scoped_cfg, embed_cfg=None)
        arch = w.archive("mem_1")
        assert arch.archived is True and pool.updates == 1

    # Explicit actor ReadContext enforces session_id ownership
    sess_pool = _RecordingPool({"scope": "session", "session_id": "s-1"})
    w_sess = ActiveMemoryWriter(pool=sess_pool, config=scoped_cfg, embed_cfg=None)
    denied_sess = w_sess.archive(
        "mem_1",
        actor=ReadContext(agent_id="ag-a", project_id="proj-a", session_id="s-2"),
    )
    assert denied_sess.error == ERR_SCOPE_OWNERSHIP_CONFLICT and sess_pool.updates == 0
    ok_sess = w_sess.archive(
        "mem_1",
        actor=ReadContext(agent_id="ag-a", project_id="proj-a", session_id="s-1"),
    )
    assert ok_sess.archived is True and sess_pool.updates == 1

    # Legacy actor_agent_id kwarg on a project record fails closed
    proj_pool = _RecordingPool({"scope": "project", "project_id": "proj-a"})
    w_legacy_kw = ActiveMemoryWriter(pool=proj_pool, embed_cfg=None)
    denied_kw = w_legacy_kw.archive("mem_1", actor_agent_id="ag-a")
    assert denied_kw.error == ERR_SCOPE_OWNERSHIP_CONFLICT and proj_pool.updates == 0

    # Unscoped legacy profile preserves legacy mutation behavior on global/unscoped rows
    unscoped_pool = _RecordingPool({"scope": "global"})
    w_unscoped = ActiveMemoryWriter(pool=unscoped_pool, config={"basePath": "/tmp/legacy"}, embed_cfg=None)
    assert w_unscoped.archive("mem_1").archived is True
    assert unscoped_pool.updates == 1


def test_handle_v3_delete_and_v3_update_correct_propagate_read_context(tmp_path: Path):
    from datetime import datetime, timezone
    from v3core import V3Core
    from v3core.tools.api_delete import handle_v3_delete
    from v3core.tools.api_update import handle_v3_update

    class _Pool:
        def __init__(self, prov):
            self.prov = prov
            self.updates = 0

        def lease(self, timeout=5.0):
            pool = self

            class _Cur:
                def __init__(self):
                    self._one = None

                def execute(self, sql, params=None):
                    sl = " ".join(str(sql).split()).lower()
                    if sl.startswith("update "):
                        pool.updates += 1
                    if "from public.explicit_memories" in sl and "for update" in sl:
                        dt = datetime(2026, 12, 7, tzinfo=timezone.utc)
                        self._one = (
                            "mem_target", "arch", "t", "c", [], pool.prov, "active", dt, dt, None, None,
                        )
                    elif "from public.explicit_memories" in sl:
                        self._one = ("mem_target", "active", pool.prov)
                    else:
                        self._one = None

                def fetchone(self):
                    return self._one

            class _Conn:
                autocommit = True

                def cursor(self):
                    return _Cur()

                def rollback(self):
                    pass

                def commit(self):
                    pass

            return SimpleNamespace(connection=_Conn(), close=lambda: None)

    # Create a legacy card file with the same id to prove ownership denial never falls back to legacy unlink
    cards_dir = tmp_path / "cards"
    cards_dir.mkdir(parents=True)
    legacy_file = cards_dir / "mem_target.md"
    legacy_file.write_text("do not delete", encoding="utf-8")

    def _make_core(pool, cfg, sid="s-1"):
        c = V3Core.__new__(V3Core)
        c._config = cfg
        c._pg = None
        c._pg_pool = pool
        c._active_session_id = sid
        return c

    scoped_cfg = {
        "basePath": str(tmp_path),
        "body": {"project_id": "proj-a", "agent_id": "ag-a"},
    }

    for foreign_prov in (
        {"scope": "project", "project_id": "proj-b"},
        {"scope": "agent", "agent_id": "ag-b"},
        {"scope": "session", "session_id": "s-2"},
        {"scope": "global"},
    ):
        pool = _Pool(foreign_prov)
        core = _make_core(pool, scoped_cfg, sid="s-1")

        del_res = json.loads(
            handle_v3_delete(
                {"source_id": "mem_target", "yes": True},
                core=core,
                effective_config=scoped_cfg,
                pool=pool,
            )
        )
        assert del_res["success"] is False
        assert del_res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert pool.updates == 0
        assert legacy_file.exists(), "ownership conflict must never fall back to legacy deletion"

        corr_res = json.loads(
            handle_v3_update(
                {
                    "action": "correct",
                    "memory_id": "mem_target",
                    "replacement_content": "hijacked",
                },
                core=core,
                effective_config=scoped_cfg,
                pool=pool,
                runtime_context=True,
            )
        )
        assert corr_res["success"] is False
        assert corr_res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
        assert pool.updates == 0

    # Own session record succeeds because active session_id is propagated via ReadContext
    own_sess_pool = _Pool({"scope": "session", "session_id": "s-1"})
    own_core = _make_core(own_sess_pool, scoped_cfg, sid="s-1")
    ok_del = json.loads(
        handle_v3_delete(
            {"source_id": "mem_target", "yes": True},
            core=own_core,
            effective_config=scoped_cfg,
            pool=own_sess_pool,
        )
    )
    assert ok_del["success"] is True and ok_del["mode"] == "archived"
    assert own_sess_pool.updates == 1

    # Unscoped legacy profile continues to archive global memories even with an active session
    unscoped_cfg = {"basePath": str(tmp_path)}
    unscoped_pool = _Pool({"scope": "global"})
    unscoped_core = _make_core(unscoped_pool, unscoped_cfg, sid="s-1")
    ok_legacy = json.loads(
        handle_v3_delete(
            {"source_id": "mem_target", "yes": True},
            core=unscoped_core,
            effective_config=unscoped_cfg,
            pool=unscoped_pool,
        )
    )
    assert ok_legacy["success"] is True and ok_legacy["mode"] == "archived"
    assert unscoped_pool.updates == 1

    # Untrusted args["session_id"] must NEVER spoof session ownership when core has no active session
    victim_sess_pool = _Pool({"scope": "session", "session_id": "s-victim"})
    stateless_core = _make_core(victim_sess_pool, scoped_cfg, sid="")
    spoof_del = json.loads(
        handle_v3_delete(
            {"source_id": "mem_target", "yes": True, "session_id": "s-victim"},
            core=stateless_core,
            effective_config=scoped_cfg,
            pool=victim_sess_pool,
        )
    )
    assert spoof_del["success"] is False
    assert spoof_del["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
    assert victim_sess_pool.updates == 0

    spoof_corr = json.loads(
        handle_v3_update(
            {
                "action": "correct",
                "memory_id": "mem_target",
                "replacement_content": "hijacked",
                "session_id": "s-victim",
            },
            core=stateless_core,
            effective_config=scoped_cfg,
            pool=victim_sess_pool,
            runtime_context=True,
        )
    )
    assert spoof_corr["success"] is False
    assert spoof_corr["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
    assert victim_sess_pool.updates == 0

