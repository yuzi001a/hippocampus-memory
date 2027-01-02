"""M1-3 offline isolation matrix: DDL parity, PG attribution errors, scope filters, cache keys, egress, and consolidation guards."""
from __future__ import annotations

import contextlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
ROOT_SCHEMA = REPO_ROOT / "src" / "v3-core" / "schema"
PKG_SCHEMA = REPO_ROOT / "src" / "v3-core" / "src" / "v3core" / "schema"


# ── 1. Additive DDL parity & safety ──────────────────────────────────────────

def test_m1_scope_ddl_parity_and_non_destructive():
    from v3core.distribution_cli import _expand_alpha_include, _package_sql, _scan_destructive_sql

    root_bytes = (ROOT_SCHEMA / "m1_scope_attribution.sql").read_bytes().replace(b"\r\n", b"\n")
    pkg_bytes = (PKG_SCHEMA / "m1_scope_attribution.sql").read_bytes().replace(b"\r\n", b"\n")
    assert root_bytes == pkg_bytes

    pyproject = (REPO_ROOT / "src" / "v3-core" / "pyproject.toml").read_text(encoding="utf-8")
    assert "schema/m1_scope_attribution.sql" in pyproject

    for name in ("alpha_bootstrap.sql", "upgrade_v0_2.sql"):
        assert "ALPHA_BOOTSTRAP_INCLUDE: schema/m1_scope_attribution.sql" in (ROOT_SCHEMA / name).read_text(encoding="utf-8")
        assert "ALPHA_BOOTSTRAP_INCLUDE: schema/m1_scope_attribution.sql" in (PKG_SCHEMA / name).read_text(encoding="utf-8")

    expanded_upg = _expand_alpha_include(_package_sql("upgrade_v0_2.sql"))
    assert _scan_destructive_sql(expanded_upg)["clean"] is True
    assert "ADD COLUMN IF NOT EXISTS scope" in expanded_upg
    assert "qa_pairs_scope_project_idx" in expanded_upg


def test_schema_contract_scope_columns_non_blocking_for_unscoped_writer():
    from v3core import schema_contract as sc

    contract = sc.load_contract()
    assert "scope" in contract.required_columns()["conversation_stream"]
    assert "scope" in contract.required_columns()["qa_pairs"]

    gaps = contract.write_blocking_gaps([], {"qa_pairs": ("scope", "project_id", "agent_id")})
    assert gaps == {}

    gaps_merged = contract.write_blocking_gaps([], {"qa_pairs": ("merged_event_ids", "scope")})
    assert gaps_merged == {"qa_pairs": ["merged_event_ids"]}


# ── 2. PgEmbedStore scoped attribution & conflict errors ─────────────────────

class _PgErr(Exception):
    def __init__(self, msg: str, sqlstate: str) -> None:
        super().__init__(msg)
        self.sqlstate = sqlstate


class _ScopeCur:
    def __init__(self, *, insert_returns=None, existing_row=None, raise_err=None) -> None:
        self._insert_returns = insert_returns
        self._existing_row = existing_row
        self._raise_err = raise_err
        self.statements: list[tuple[str, tuple]] = []
        self.rolled_back = 0
        self.connection = None
        self._one = None

    def execute(self, sql, params=()):
        s = " ".join(str(sql).split())
        self.statements.append((s, tuple(params or ())))
        if s.upper().startswith("INSERT INTO CONVERSATION_STREAM"):
            if self._raise_err is not None:
                raise self._raise_err
            self._one = self._insert_returns
        elif s.upper().startswith("SELECT COALESCE(SCOPE"):
            self._one = self._existing_row
        else:
            self._one = None

    def fetchone(self):
        return self._one


class _ScopeConn:
    def __init__(self, cur) -> None:
        self._cur = cur
        self.commits = 0

    def cursor(self):
        return self._cur

    def rollback(self):
        self._cur.rolled_back += 1

    def commit(self):
        self.commits += 1


def _scoped_store(monkeypatch, cur):
    from v3core.pg_store import PgEmbedStore

    conn = _ScopeConn(cur)
    cur.connection = conn
    store = PgEmbedStore({"storage": {"pg": {}}})

    @contextlib.contextmanager
    def _fake_lease(timeout=None):
        yield conn

    monkeypatch.setattr(store, "lease", _fake_lease)
    return store, conn


def test_pg_store_scoped_write_requires_schema_and_detects_conflicts(monkeypatch):
    from v3core.pg_store import AttributionConflictError, ScopeSchemaRequiredError

    # Missing scope column on scoped write -> ScopeSchemaRequiredError (never drops scope)
    cur_missing = _ScopeCur(raise_err=_PgErr('column "scope" of relation "conversation_stream" does not exist', "42703"))
    store_missing, _ = _scoped_store(monkeypatch, cur_missing)
    with pytest.raises(ScopeSchemaRequiredError):
        store_missing.insert_message(
            "live/s/e", "hi",
            metadata={
                "session_id": "s", "role": "user", "host": "pi", "event_id": "e",
                "_trusted_attribution": True, "scope": "project", "project_id": "proj-a",
            },
        )
    assert cur_missing.rolled_back == 1

    # Matching existing attribution -> idempotent False
    cur_dup = _ScopeCur(insert_returns=None, existing_row=("project", "proj-a", ""))
    store_dup, _ = _scoped_store(monkeypatch, cur_dup)
    assert store_dup.insert_message(
        "live/s/e", "hi",
        metadata={
            "session_id": "s", "role": "user", "host": "pi", "event_id": "e",
            "_trusted_attribution": True, "scope": "project", "project_id": "proj-a",
        },
    ) is False

    # Conflicting existing attribution -> AttributionConflictError
    cur_conf = _ScopeCur(insert_returns=None, existing_row=("project", "proj-b", ""))
    store_conf, _ = _scoped_store(monkeypatch, cur_conf)
    with pytest.raises(AttributionConflictError):
        store_conf.insert_message(
            "live/s/e", "hi",
            metadata={
                "session_id": "s", "role": "user", "host": "pi", "event_id": "e",
                "_trusted_attribution": True, "scope": "project", "project_id": "proj-a",
            },
        )

    # Untrusted request fields without _trusted_attribution -> unscoped 1-statement SQL
    cur_untrusted = _ScopeCur(insert_returns=(1,))
    store_untrusted, _ = _scoped_store(monkeypatch, cur_untrusted)
    assert store_untrusted.insert_message(
        "live/s/e", "hi",
        metadata={
            "session_id": "s", "role": "user", "host": "pi", "event_id": "e",
            "scope": "project", "project_id": "proj-spoofed",
        },
    ) is True
    assert "project_id" not in cur_untrusted.statements[0][0]


# ── 3. Scope SQL filter & cache key isolation ────────────────────────────────

def test_qa_scope_sql_filter_and_cache_key_isolation():
    from v3core.memory_scope import ReadContext, qa_scope_sql_filter, read_context_cache_key

    sql_u, params_u = qa_scope_sql_filter(None, alias="q")
    assert "q.scope IS NULL" in sql_u and "global" in sql_u and params_u == ()

    r_a = ReadContext(project_id="proj-a", agent_id="ag-1", session_id="s-1")
    r_b = ReadContext(project_id="proj-b", agent_id="ag-1", session_id="s-1")
    assert read_context_cache_key(None) != read_context_cache_key(r_a)
    assert read_context_cache_key(r_a) != read_context_cache_key(r_b)

    sql_a, params_a = qa_scope_sql_filter(r_a, alias="q")
    assert "q.scope IS NULL" not in sql_a
    assert params_a == ("proj-a", "ag-1", "s-1", "proj-a", "ag-1")

    r_narrow = ReadContext(project_id="proj-a", agent_id="ag-1", session_id="s-1", include_scopes=("session",))
    sql_n, params_n = qa_scope_sql_filter(r_narrow, alias="q")
    assert "q.scope = 'project'" not in sql_n
    assert "q.scope = 'session'" in sql_n
    assert "q.project_id = %s" in sql_n and "q.agent_id = %s" in sql_n
    assert params_n == ("s-1", "proj-a", "ag-1")


# ── 4. Local mock HTTP rerank egress gate ────────────────────────────────────

def test_rerank_egress_allowlist_against_local_mock_endpoint():
    from v3core.memory_scope import MemoryScope, ReadContext
    from v3core.recall_pool import RecallHit, _rerank_allowed

    hits_seen: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            hits_seen.extend(body.get("documents") or [])
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"results": [{"index": 0, "relevance_score": 0.9}]}).encode("utf-8"))

        def log_message(self, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        proj_reader = ReadContext(project_id="proj-a")
        mixed_reader = ReadContext(project_id="proj-a", agent_id="ag-1", session_id="s-1")
        proj_hit = RecallHit(
            source_id="qa_1", title="t", content_preview="p", content="secret proj qa",
            category="qa", tags=[], kind="qa",
            memory_scope=MemoryScope(scope="project", project_id="proj-a"),
        )
        sess_hit = RecallHit(
            source_id="qa_2", title="t2", content_preview="p2", content="secret sess qa",
            category="qa", tags=[], kind="qa",
            memory_scope=MemoryScope(scope="session", session_id="s-1"),
        )
        # Default allowed_scopes (only global) -> blocks project QA egress
        assert _rerank_allowed([proj_hit], {}, proj_reader) is False
        assert _rerank_allowed([proj_hit], {"allowed_scopes": ("global",)}, proj_reader) is False
        # Explicit project allowlist -> permits project QA, still blocks mixed session hit or mixed reader
        assert _rerank_allowed([proj_hit], {"allowed_scopes": ("global", "project")}, proj_reader) is True
        assert _rerank_allowed([proj_hit, sess_hit], {"allowed_scopes": ("global", "project")}, proj_reader) is False
        assert _rerank_allowed([proj_hit], {"allowed_scopes": ("global", "project")}, mixed_reader) is False
        assert hits_seen == []

        import urllib.request
        if _rerank_allowed([proj_hit], {"allowed_scopes": ("global", "project")}, proj_reader):
            req = urllib.request.Request(
                f"http://127.0.0.1:{server.server_address[1]}/rerank",
                data=json.dumps({"query": "q", "documents": [proj_hit.content]}).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                assert resp.status == 200
        assert hits_seen == ["secret proj qa"]
    finally:
        server.shutdown()


# ── 5. Mixed-scope consolidation guard ───────────────────────────────────────

def test_consolidation_skips_scoped_profiles(tmp_path):
    from v3core import e1, observer

    scoped_cfg = {
        "basePath": str(tmp_path),
        "body": {"project_id": "proj-a", "agent_id": "ag-1"},
    }
    assert observer.maybe_observe(config=scoped_cfg) is None
    yin_msg = e1.synthesize_yin(config=scoped_cfg)
    assert "跳过" in yin_msg
