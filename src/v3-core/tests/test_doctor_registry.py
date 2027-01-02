# -*- coding: utf-8 -*-
"""Comprehensive hermetic tests for the unified composable doctor check registry.

Covers:
  1. Unified `--all` run across all 16 subsystems / 9 groups over a single
     shared read-only connection (SELECT-only SQL invariant).
  2. Composable group subset selection (`--groups`) and unknown-group refusal.
  3. Contract sync between `_doctor_probe_database`, registry `schema_tables`,
     and `schema_contract.load_contract().required_tables()`.
  4. PostgreSQL 16+ major version checks and `pg_index.indisvalid` detection.
  5. Extended scope diagnostics (`explicit_memories`, `session_checkpoints`,
     `conversation_stream`, `qa_pairs`, `task_events`) + production boundary.
  6. Spool & DB backlogs (`j/pending_qa`, `j/pending_live_buffer`,
     `j/pending_session_summaries`, `embedding_failures`,
     `derived_memory_invalidations`) without `V3CORE_CONFIG` set.
  7. HTTP bridge capabilities, `mcp_http` auth (`MCPTokenRegistry`), and
     Pi/DSH adapter config validation with zero secret/token leakage.
  8. Production boundary guard refusal before any DB connection opens.
  9. Backward compatibility of legacy doctor CLI modes.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from v3core import distribution_cli as dcli
from v3core import doctor_full
from v3core import doctor_registry as reg
from v3core import schema_contract
from v3core.memory_scope import clear_table_scope_columns_cache
from v3core.reliability.health import CANONICAL_INDEXES


# ---------------------------------------------------------------------------
# Fake PostgreSQL driver (strictly in-memory, records every SQL statement)
# ---------------------------------------------------------------------------


def _make_fake_pg(
    *,
    server_version_num: str = "160004",
    server_version_text: str = "PostgreSQL 16.4 on x86_64-pc-linux-gnu",
    pgvector_version: str | None = "0.7.0",
    present_tables: set[str] | None = None,
    missing_columns: dict[str, set[str]] | None = None,
    ledger_versions: set[str] | None = None,
    index_rows: list[tuple[str, bool, bool, str]] | None = None,
    scoped_tables: set[str] | None = None,
    explicit_memories_provenance: bool = True,
    task_events_present: bool = False,
    embedding_failure_counts: tuple[int, int, int] = (0, 0, 0),
    invalidation_rows: list[tuple[str, int]] | None = None,
    vector_dims: dict[str, int] | None = None,
    null_embedding_counts: dict[str, int] | None = None,
    max_connections: str = "100",
    statement_timeout: str = "0",
    lock_timeout: str = "0",
    total_connections: int = 5,
    active_connections: int = 1,
):
    contract = schema_contract.load_contract()
    all_tables = (
        set(contract.required_tables())
        if present_tables is None
        else set(present_tables)
    )
    all_ledger = (
        set(contract.ledger_versions)
        if ledger_versions is None
        else set(ledger_versions)
    )
    all_scoped = (
        {"conversation_stream", "qa_pairs", "session_checkpoints"}
        if scoped_tables is None
        else set(scoped_tables)
    )
    missing_cols_map = missing_columns or {}
    all_vector_dims = (
        {t: 1024 for t in contract.vector_tables() if t in all_tables}
        if vector_dims is None
        else dict(vector_dims)
    )
    null_counts_map = dict(null_embedding_counts or {})

    if index_rows is None:
        index_rows = [
            (
                idx,
                True,
                True,
                (
                    f"CREATE INDEX {idx} ON public.tbl USING ivfflat (embedding)"
                    if "ivfflat" in idx
                    else f"CREATE INDEX {idx} ON public.tbl (id)"
                ),
            )
            for idx in CANONICAL_INDEXES
        ]

    executed_sql: list[str] = []
    connect_calls: list[dict[str, Any]] = []

    class _FakeCursor:
        # Mark module as psycopg2 so memory_scope._is_real_pg_cursor() accepts it.
        __module__ = "psycopg2.extensions"

        def __init__(self, conn):
            self.connection = conn
            self._one: Any = None
            self._all: list[Any] = []

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def close(self):
            pass

        def execute(self, sql: str, params: Any = None):
            norm = " ".join(str(sql).split())
            executed_sql.append(norm)
            low = norm.lower()
            self._one = None
            self._all = []

            if low == "select 1":
                self._one = (1,)
            elif "current_setting('server_version_num')" in low:
                self._one = (server_version_num, server_version_text)
            elif "current_setting('max_connections')" in low:
                self._one = (max_connections, statement_timeout, lock_timeout)
            elif "from pg_stat_activity" in low:
                self._one = (total_connections, active_connections)
            elif low == "select version()":
                self._one = (server_version_text,)
            elif "from pg_extension" in low:
                self._one = (pgvector_version,) if pgvector_version else None
            elif "from information_schema.tables" in low and params:
                tbl = str(params[0])
                self._one = (1,) if tbl in all_tables else None
            elif "from information_schema.columns" in low:
                rows = []
                for tbl, cols in contract.required_columns().items():
                    if tbl not in all_tables:
                        continue
                    skip_cols = missing_cols_map.get(tbl, set())
                    for c in cols:
                        if c not in skip_cols:
                            rows.append((tbl, c))
                self._all = rows
            elif "from public.schema_versions" in low and params:
                ver = str(params[0])
                self._one = (1,) if ver in all_ledger else None
            elif low == "select version from schema_versions":
                self._all = [(v,) for v in sorted(all_ledger)]
            elif "from pg_index" in low:
                self._all = list(index_rows)
            elif "from pg_attribute" in low and "format_type" in low and "join pg_class" in low:
                req_tables = set(params[0]) if params else set(all_vector_dims)
                self._all = [
                    (tbl, f"vector({dim})")
                    for tbl, dim in sorted(all_vector_dims.items())
                    if tbl in req_tables
                ]
            elif "from pg_attribute" in low and "format_type" in low and "'jsonb'" in low and params:
                tbl = str(params[0])
                col = str(params[1]) if len(params) > 1 else ""
                ok = (
                    tbl == "explicit_memories"
                    and col == "provenance"
                    and explicit_memories_provenance
                )
                self._one = (ok,)
            elif "from pg_attribute" in low and params:
                tbl = str(params[0])
                self._one = (tbl in all_scoped,)
            elif "to_regclass('public.task_events')" in low:
                self._one = (task_events_present,)
            elif "from pg_tables" in low and params:
                req = set(params[0])
                self._all = [(t,) for t in sorted(all_tables) if t in req]
            elif "from public.embedding_failures" in low:
                self._one = embedding_failure_counts
            elif "from public.derived_memory_invalidations" in low:
                self._all = list(invalidation_rows or [])
            elif "where embedding is null" in low:
                tbl = low.split("from public.", 1)[1].split()[0]
                self._one = (int(null_counts_map.get(tbl, 0)),)
            else:
                raise AssertionError(f"Unexpected SQL in fake PG: {norm}")

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._all

    class _FakeConn:
        def __init__(self, dsn_label: str):
            self.dsn = dsn_label
            self.autocommit = False
            self.closed = False

        def cursor(self):
            return _FakeCursor(self)

        def rollback(self):
            pass

        def close(self):
            self.closed = True

    fake_mod = ModuleType("psycopg2")

    def _connect(*args, **kwargs):
        connect_calls.append({"args": args, "kwargs": kwargs})
        return _FakeConn(f"fake_conn_{len(connect_calls)}")

    fake_mod.connect = _connect  # type: ignore[attr-defined]
    return fake_mod, connect_calls, executed_sql


# ---------------------------------------------------------------------------
# 1. Unified --all run: 16 subsystems, 9 groups, 1 shared read-only connection
# ---------------------------------------------------------------------------


def test_unified_doctor_covers_all_16_subsystems_with_single_readonly_connection(
    monkeypatch, tmp_path: Path
):
    clear_table_scope_columns_cache()
    fake_pg, connect_calls, executed_sql = _make_fake_pg()
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    # Set up valid adapter configs + MCP token + clean profile dir.
    pi_cfg = tmp_path / "pi.json"
    pi_cfg.write_text(
        json.dumps({"enabled": True, "mode": "external", "bridgeUrl": "http://127.0.0.1:8765"}),
        encoding="utf-8",
    )
    dsh_cfg = tmp_path / "dsh.json"
    dsh_cfg.write_text(
        json.dumps({"enabled": True, "mode": "external", "bridgeUrl": "http://127.0.0.1:8765"}),
        encoding="utf-8",
    )
    profiles_dir = tmp_path / "profiles"
    profiles_dir.mkdir()
    profile_dir = tmp_path / "active_profile"
    profile_dir.mkdir()

    env = {"V3CORE_MCP_TOKEN": "super-secret-mcp-token-value-12345"}

    report = reg.run_unified_doctor(
        dsn="postgresql://tester:SUPER_SECRET_PG_PASS@127.0.0.1:55432/v3test",
        profile_dir=profile_dir,
        profiles_dir=profiles_dir,
        pi_config_path=str(pi_cfg),
        dsh_config_path=str(dsh_cfg),
        env=env,
    )

    assert report["schema_version"] == "1"
    assert report["command"] == "doctor"
    assert report["mode"] == "unified"
    assert tuple(report["groups"]) == reg.DOCTOR_GROUPS
    assert report["subsystems_checked"] == 16
    assert len(report["checks"]) >= 16

    # Valid statuses on every check.
    for chk in report["checks"]:
        assert chk["status"] in ("ok", "warn", "fail", "skip"), chk
        assert isinstance(chk["detail"], str) and chk["detail"]
        assert isinstance(chk["evidence"], dict)
        assert isinstance(chk["duration_ms"], int)

    # Single shared read-only connection opened once.
    assert len(connect_calls) == 1
    assert "default_transaction_read_only=on" in str(
        connect_calls[0]["kwargs"].get("options", "")
    )

    # Strictly SELECT-only SQL invariant.
    assert executed_sql, "expected DB probes to run"
    for stmt in executed_sql:
        assert stmt.upper().startswith("SELECT "), f"non-SELECT SQL detected: {stmt}"

    # Zero secret leakage in serialized output.
    serialized = json.dumps(report)
    assert "SUPER_SECRET_PG_PASS" not in serialized
    assert "super-secret-mcp-token-value-12345" not in serialized


def test_composable_group_selection_and_invalid_group_rejection(monkeypatch, tmp_path: Path):
    fake_pg, connect_calls, _ = _make_fake_pg()
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    report = reg.run_unified_doctor(
        groups=["database", "indexes"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
        profile_dir=tmp_path,
    )
    assert report["mode"] == "groups"
    assert report["groups"] == ["database", "indexes"]
    assert {c["id"] for c in report["checks"]} == {
        "db_reachable",
        "pg_version",
        "pgvector_available",
        "pg_indexes_valid",
    }
    assert len(connect_calls) == 1

    with pytest.raises(ValueError, match="unknown doctor group"):
        reg.run_unified_doctor(groups=["database", "nonexistent_group"])


# ---------------------------------------------------------------------------
# 2. Schema contract sync (zero hardcoded table lists)
# ---------------------------------------------------------------------------


def test_doctor_probe_database_and_registry_synced_with_schema_contract(monkeypatch):
    contract_tables = set(schema_contract.load_contract().required_tables())
    # Must include the previously omitted tables.
    for expected in (
        "qa_embedding_chunks",
        "observation_embedding_chunks",
        "session_checkpoints",
        "schema_versions",
    ):
        assert expected in contract_tables

    fake_pg, _, _ = _make_fake_pg(present_tables=contract_tables - {"session_checkpoints"})
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    # 1. _doctor_probe_database stays synced with load_contract().required_tables()
    probe = dcli._doctor_probe_database("postgresql://u:p@127.0.0.1:55432/testdb")
    assert set(probe["required_tables"].keys()) == contract_tables
    assert probe["required_tables"]["session_checkpoints"] is False
    assert probe["required_tables"]["qa_embedding_chunks"] is True
    assert probe["required_tables"]["observation_embedding_chunks"] is True
    assert probe["required_tables"]["schema_versions"] is True

    # 2. Registry schema_tables stays synced with load_contract().required_tables()
    report = reg.run_unified_doctor(
        groups=["schema"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
    )
    by_id = {c["id"]: c for c in report["checks"]}
    assert by_id["schema_tables"]["status"] == "fail"
    assert set(by_id["schema_tables"]["evidence"]["required_tables"].keys()) == contract_tables
    assert "session_checkpoints" in by_id["schema_tables"]["evidence"]["missing"]


# ---------------------------------------------------------------------------
# 3. PG 16+ major version & pg_index.indisvalid checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ver_num,ver_txt,expected_status",
    [
        ("160004", "PostgreSQL 16.4", "ok"),
        ("170001", "PostgreSQL 17.1", "ok"),
        ("150008", "PostgreSQL 15.8", "fail"),
        (None, "PostgreSQL 14.12", "fail"),
        (None, "unknown engine", "warn"),
    ],
)
def test_pg_major_version_check(monkeypatch, ver_num, ver_txt, expected_status):
    fake_pg, _, _ = _make_fake_pg(
        server_version_num=ver_num,
        server_version_text=ver_txt,
    )
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    report = reg.run_unified_doctor(
        groups=["database"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
    )
    by_id = {c["id"]: c for c in report["checks"]}
    assert by_id["pg_version"]["status"] == expected_status, by_id["pg_version"]


def test_pg_index_indisvalid_detects_invalid_pgvector_index(monkeypatch):
    bad_indexes = [
        (
            idx,
            idx != "explicit_memories_embedding_ivfflat",
            True,
            (
                f"CREATE INDEX {idx} ON public.tbl USING ivfflat (embedding)"
                if "ivfflat" in idx
                else f"CREATE INDEX {idx} ON public.tbl (id)"
            ),
        )
        for idx in CANONICAL_INDEXES
    ]
    fake_pg, _, _ = _make_fake_pg(index_rows=bad_indexes)
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    report = reg.run_unified_doctor(
        groups=["indexes"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
    )
    idx_check = report["checks"][0]
    assert idx_check["id"] == "pg_indexes_valid"
    assert idx_check["status"] == "fail"
    assert "explicit_memories_embedding_ivfflat" in idx_check["evidence"]["invalid_indexes"]
    assert "explicit_memories_embedding_ivfflat" in idx_check["evidence"]["invalid_pgvector_indexes"]
    assert "REINDEX" in (idx_check.get("remediation") or "")


def test_pg_index_missing_canonical_warns(monkeypatch):
    partial_indexes = [
        (idx, True, True, f"CREATE INDEX {idx} ON public.tbl (id)")
        for idx in CANONICAL_INDEXES[:-1]
    ]
    fake_pg, _, _ = _make_fake_pg(index_rows=partial_indexes)
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    report = reg.run_unified_doctor(
        groups=["indexes"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
    )
    idx_check = report["checks"][0]
    assert idx_check["status"] == "warn"
    assert CANONICAL_INDEXES[-1] in idx_check["evidence"]["missing_canonical"]


# ---------------------------------------------------------------------------
# 4. Extended scope diagnostics (explicit_memories + session_checkpoints)
# ---------------------------------------------------------------------------


def test_scope_diagnostics_checks_explicit_memories_and_session_checkpoints(
    monkeypatch, tmp_path: Path, capsys
):
    clear_table_scope_columns_cache()
    # Missing explicit_memories JSONB provenance and session_checkpoints scope columns.
    fake_pg, _, _ = _make_fake_pg(
        scoped_tables={"conversation_stream", "qa_pairs"},
        explicit_memories_provenance=False,
        task_events_present=False,
    )
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    # Create a scoped profile.
    pdir = tmp_path / "proj_a"
    pdir.mkdir()
    (pdir / "config.yaml").write_text(
        "body:\n  project_id: proj-a\nprefetch:\n  scoped_qa_recall: true\n",
        encoding="utf-8",
    )

    # 1. Legacy `hippocampus doctor --scope --json --dsn ...`
    rc = dcli.main(
        [
            "doctor",
            "--scope",
            "--json",
            "--profiles-dir",
            str(tmp_path),
            "--dsn",
            "postgresql://u:p@127.0.0.1:55432/testdb",
        ]
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    db = payload["database"]
    assert db["conversation_stream_scope"] is True
    assert db["qa_pairs_scope"] is True
    assert db["m1_scope_ready"] is True
    assert db["explicit_memories_provenance"] is False
    assert db["explicit_memories_scope"] is False
    assert db["session_checkpoints_scope"] is False
    assert db["all_scope_tables_ready"] is False
    assert db["task_events_ready"] is False
    assert db["task_events_optional"] is True
    assert "explicit_memories_provenance_missing" in payload["warnings"]
    assert "session_checkpoints_scope_columns_missing" in payload["warnings"]

    # 2. Registry `--groups scope` warns when provenance or session_checkpoints missing
    clear_table_scope_columns_cache()
    report = reg.run_unified_doctor(
        groups=["scope"],
        profiles_dir=tmp_path,
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
    )
    by_id = {c["id"]: c for c in report["checks"]}
    assert by_id["scope_tables"]["status"] == "warn"
    assert "explicit_memories" in by_id["scope_tables"]["detail"]
    assert "session_checkpoints" in by_id["scope_tables"]["detail"]

    # 3. Healthy bootstrapped DB (explicit_memories provenance present, task_events absent) -> OK
    clear_table_scope_columns_cache()
    healthy_pg, _, _ = _make_fake_pg(
        scoped_tables={"conversation_stream", "qa_pairs", "session_checkpoints"},
        explicit_memories_provenance=True,
        task_events_present=False,
    )
    monkeypatch.setitem(sys.modules, "psycopg2", healthy_pg)
    rep_ok = reg.run_unified_doctor(
        groups=["scope"],
        profiles_dir=tmp_path,
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
    )
    by_id_ok = {c["id"]: c for c in rep_ok["checks"]}
    assert by_id_ok["scope_tables"]["status"] == "ok", by_id_ok["scope_tables"]
    assert by_id_ok["scope_tables"]["evidence"]["explicit_memories_provenance"] is True
    assert by_id_ok["scope_tables"]["evidence"]["task_events_ready"] is False

    # 4. Explicit require_task_events=True warns when public.task_events is absent
    clear_table_scope_columns_cache()
    rep_req_te = reg.run_unified_doctor(
        groups=["scope"],
        profiles_dir=tmp_path,
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
        require_task_events=True,
    )
    by_id_req = {c["id"]: c for c in rep_req_te["checks"]}
    assert by_id_req["scope_tables"]["status"] == "warn"
    assert "task_events" in by_id_req["scope_tables"]["detail"]


# ---------------------------------------------------------------------------
# 5. Backlog checks without V3CORE_CONFIG set
# ---------------------------------------------------------------------------


def test_backlog_checks_run_without_v3core_config_and_escalate_failures(
    monkeypatch, tmp_path: Path
):
    monkeypatch.delenv("V3CORE_CONFIG", raising=False)
    monkeypatch.delenv("V3CORE_CONFIG_PATH", raising=False)

    # 1. Poisoned marker in j/pending_qa
    pqa = tmp_path / "j" / "pending_qa"
    pqa.mkdir(parents=True)
    (pqa / "job1.json").write_text(
        json.dumps(
            {
                "job_id": "job1",
                "pending": {"q_msg_id": "msg_1"},
                "embedding_status": "poisoned",
                "embedding_attempts": 5,
                "error_class": "provider_401",
                "error_fingerprint": "abc123",
                "retryable": False,
                "last_failure_at": "2027-01-01T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    # 2. Stale marker in j/pending_live_buffer
    plb = tmp_path / "j" / "pending_live_buffer"
    plb.mkdir(parents=True)
    live_marker = plb / "live1.json"
    live_marker.write_text(json.dumps({"session_id": "s1"}), encoding="utf-8")
    old_ts = time.time() - 7200
    os.utime(live_marker, (old_ts, old_ts))

    # 3. Failed marker in j/pending_session_summaries
    pss = tmp_path / "j" / "pending_session_summaries"
    pss.mkdir(parents=True)
    (pss / "sum1.json").write_text(
        json.dumps({"status": "failed", "last_error": "timeout"}),
        encoding="utf-8",
    )

    # 4. DB backlogs: unresolved non-retryable embedding_failures + stale invalidations
    fake_pg, _, _ = _make_fake_pg(
        embedding_failure_counts=(3, 1, 2),
        invalidation_rows=[("pending_rebuild", 2), ("stale", 1)],
    )
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    report = reg.run_unified_doctor(
        groups=["backlogs"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
        profile_dir=tmp_path,
        env={},  # explicitly no V3CORE_CONFIG
    )
    by_id = {c["id"]: c for c in report["checks"]}

    spool = by_id["spool_backlogs"]
    assert spool["status"] == "fail", spool
    assert spool["evidence"]["pending_qa"]["poisoned"] == 1
    assert spool["evidence"]["pending_live_buffer"]["degraded"] is True
    assert spool["evidence"]["pending_session_summaries"]["failed"] == 1

    db_bl = by_id["db_backlogs"]
    assert db_bl["status"] == "fail", db_bl
    assert db_bl["evidence"]["embedding_failures"]["unresolved_non_retryable"] == 2
    assert db_bl["evidence"]["derived_memory_invalidations"]["pending_rebuild"] == 2

    # 5. Also verify doctor_full._check_hermes_home escalates poisoned markers without V3CORE_CONFIG
    hh = doctor_full._check_hermes_home(profile_dir=tmp_path)
    assert hh["status"] == "fail", hh
    assert hh["evidence"]["qa_embedding_failure_accounting"]["poisoned"] == 1


# ---------------------------------------------------------------------------
# 6. Bridge capabilities, MCP HTTP auth, and Pi/DSH adapter configs (zero leaks)
# ---------------------------------------------------------------------------


def test_bridge_and_mcp_http_auth_checks_without_secret_leaks(tmp_path: Path):
    # Missing MCP auth -> warn
    rep_missing = reg.run_unified_doctor(groups=["bridge"], env={})
    by_id = {c["id"]: c for c in rep_missing["checks"]}
    assert by_id["bridge_capabilities"]["status"] == "ok"
    assert "bridge_protocol_version" in by_id["bridge_capabilities"]["evidence"]["handshake"]
    assert by_id["mcp_http_auth"]["status"] == "warn"

    # Valid tokens file -> ok, zero secret leak
    secret_val = "mcp-top-secret-bearer-token-99999"
    tok_file = tmp_path / "mcp_tokens.json"
    tok_file.write_text(
        json.dumps(
            {
                "tokens": [
                    {
                        "token_id": "ci-reader",
                        "token": secret_val,
                        "permission_tier": "full",
                        "allow_unscoped": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rep_ok = reg.run_unified_doctor(
        groups=["bridge"],
        mcp_tokens_file=str(tok_file),
        env={},
    )
    by_id_ok = {c["id"]: c for c in rep_ok["checks"]}
    assert by_id_ok["mcp_http_auth"]["status"] == "ok"
    assert by_id_ok["mcp_http_auth"]["evidence"]["token_count"] == 1
    assert by_id_ok["mcp_http_auth"]["evidence"]["token_ids"] == ["ci-reader"]
    assert secret_val not in json.dumps(rep_ok)

    # Invalid tokens file (empty token secret) -> fail
    bad_tok = tmp_path / "bad_tokens.json"
    bad_tok.write_text(json.dumps({"tokens": [{"token_id": "broken"}]}), encoding="utf-8")
    rep_bad = reg.run_unified_doctor(
        groups=["bridge"],
        mcp_tokens_file=str(bad_tok),
        env={},
    )
    by_id_bad = {c["id"]: c for c in rep_bad["checks"]}
    assert by_id_bad["mcp_http_auth"]["status"] == "fail"


def test_pi_and_dsh_adapter_config_checks_detect_missing_and_invalid_without_leaks(
    tmp_path: Path,
):
    # 1. Both missing -> warn
    rep_missing = reg.run_unified_doctor(groups=["adapters"], cwd=tmp_path, env={})
    by_id = {c["id"]: c for c in rep_missing["checks"]}
    assert by_id["host_adapters"]["status"] == "warn"
    assert by_id["host_adapters"]["evidence"]["pi"]["reason"] == "missing"
    assert by_id["host_adapters"]["evidence"]["dsh"]["reason"] == "missing"

    # 2. Invalid DSH config (mode != external) + valid Pi config with URL password -> fail & redact
    pi_cfg = tmp_path / "pi.json"
    pi_cfg.write_text(
        json.dumps(
            {
                "enabled": True,
                "mode": "external",
                "bridgeUrl": "http://admin:TOP_SECRET_BRIDGE_PASS@127.0.0.1:8765",
            }
        ),
        encoding="utf-8",
    )
    dsh_cfg = tmp_path / "dsh.json"
    dsh_cfg.write_text(
        json.dumps({"enabled": True, "mode": "owned", "bridgeUrl": "http://127.0.0.1:8765"}),
        encoding="utf-8",
    )
    rep_bad = reg.run_unified_doctor(
        groups=["adapters"],
        pi_config_path=str(pi_cfg),
        dsh_config_path=str(dsh_cfg),
        env={},
    )
    by_id_bad = {c["id"]: c for c in rep_bad["checks"]}
    assert by_id_bad["host_adapters"]["status"] == "fail"
    assert by_id_bad["host_adapters"]["evidence"]["pi"]["ok"] is True
    assert by_id_bad["host_adapters"]["evidence"]["dsh"]["ok"] is False
    assert by_id_bad["host_adapters"]["evidence"]["dsh"]["reason"] == "invalid-config"
    assert "TOP_SECRET_BRIDGE_PASS" not in json.dumps(rep_bad)


# ---------------------------------------------------------------------------
# 7. Production boundary guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prod_dsn",
    [
        "postgresql://admin:PROD_SECRET@127.0.0.1:5433/anydb",
        "postgresql://admin:PROD_SECRET@localhost:5432/v3embeddings",
    ],
)
def test_production_boundary_refused_before_connect(monkeypatch, prod_dsn):
    connect_called = False

    def _boom(*_a, **_kw):
        nonlocal connect_called
        connect_called = True
        raise AssertionError("psycopg2.connect must NEVER be called for production boundary")

    fake_mod = ModuleType("psycopg2")
    fake_mod.connect = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg2", fake_mod)

    report = reg.run_unified_doctor(groups=["database"], dsn=prod_dsn)
    assert connect_called is False
    assert report["status"] == "fail"
    assert report["exit_code"] == 2
    serialized = json.dumps(report)
    assert "PROD_SECRET" not in serialized


# ---------------------------------------------------------------------------
# 8. CLI integration for --all, --groups, and legacy --static backward compat
# ---------------------------------------------------------------------------


def test_cli_doctor_all_and_groups_and_static_backward_compat(monkeypatch, tmp_path: Path, capsys):
    # Legacy --static mode preserves top-level keys
    rc_static = dcli.main(["doctor", "--static"])
    assert rc_static in (0, 1)
    static_payload = json.loads(capsys.readouterr().out)
    assert static_payload["command"] == "doctor"
    assert static_payload["static"] is True
    assert "checks" in static_payload
    assert "warnings" in static_payload
    assert "errors" in static_payload

    # New --groups bridge via CLI
    rc_groups = dcli.main(["doctor", "--groups", "bridge"])
    assert rc_groups in (0, 1, 2)
    groups_payload = json.loads(capsys.readouterr().out)
    assert groups_payload["schema_version"] == "1"
    assert groups_payload["command"] == "doctor"
    assert groups_payload["groups"] == ["bridge"]

    # Unknown group via CLI returns exit code 2
    rc_err = dcli.main(["doctor", "--groups", "does_not_exist"])
    assert rc_err == 2
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["status"] == "error"


# ---------------------------------------------------------------------------
# 9. Schema-driven packaged_resources, pgvector floor, dimensions_consistency,
#    null-embedding backlogs, pg_runtime_limits, config & write_blocked parity
# ---------------------------------------------------------------------------


def test_packaged_resources_discovers_all_14_sql_files_and_fails_on_missing(monkeypatch):
    rep = reg.run_unified_doctor(groups=["runtime"], static=True)
    by_id = {c["id"]: c for c in rep["checks"]}
    pr = by_id["packaged_resources"]
    assert pr["status"] == "ok"
    assert pr["evidence"]["sql_artifact_count"] == 14
    for expected in (
        "m1_scope_attribution.sql",
        "observation_embedding_chunks.sql",
        "session_checkpoints.sql",
        "session_policies.sql",
        "task_events.sql",
        "topic_claims.sql",
    ):
        assert expected in pr["evidence"]["sql_artifacts"]

    # Simulate a missing packaged SQL artifact -> FAIL
    orig_pkg_sql = dcli._package_sql

    def _missing_one(name: str) -> str:
        if name == "topic_claims.sql":
            raise FileNotFoundError("missing topic_claims.sql")
        return orig_pkg_sql(name)

    monkeypatch.setattr(dcli, "_package_sql", _missing_one)
    rep_fail = reg.run_unified_doctor(groups=["runtime"], static=True)
    pr_fail = {c["id"]: c for c in rep_fail["checks"]}["packaged_resources"]
    assert pr_fail["status"] == "fail"
    assert "topic_claims.sql" in pr_fail["evidence"]["missing_sql"]


@pytest.mark.parametrize(
    "extversion,expected_status",
    [
        ("0.7.0", "ok"),
        ("0.5.0", "ok"),
        ("0.4.4", "fail"),
        ("unknown", "warn"),
        (None, "fail"),
    ],
)
def test_pgvector_version_floor(monkeypatch, extversion, expected_status):
    fake_pg, _, _ = _make_fake_pg(pgvector_version=extversion)
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    report = reg.run_unified_doctor(
        groups=["database"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
    )
    by_id = {c["id"]: c for c in report["checks"]}
    pv = by_id["pgvector_available"]
    assert pv["status"] == expected_status, pv
    assert pv["evidence"]["minimum_version"] == reg.MIN_PGVECTOR_VERSION


def test_dimensions_consistency_detects_skew_and_config_mismatch(monkeypatch, tmp_path: Path):
    contract = schema_contract.load_contract()
    all_v = {t: 1024 for t in contract.vector_tables()}

    # 1. All 10 vector tables uniform 1024 matching config dim=1024 -> ok
    (tmp_path / "config.yaml").write_text("storage:\n  embed:\n    dim: 1024\n", encoding="utf-8")
    fake_pg, _, _ = _make_fake_pg(vector_dims=all_v)
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)
    rep_ok = reg.run_unified_doctor(
        groups=["schema"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
        profile_dir=tmp_path,
    )
    dim_ok = {c["id"]: c for c in rep_ok["checks"]}["dimensions_consistency"]
    assert dim_ok["status"] == "ok", dim_ok
    assert len(dim_ok["evidence"]["tables"]) == len(contract.vector_tables())

    # 2. Config dim=1536 vs DB 1024 -> fail
    (tmp_path / "config.yaml").write_text("storage:\n  embed:\n    dim: 1536\n", encoding="utf-8")
    rep_mismatch = reg.run_unified_doctor(
        groups=["schema"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
        profile_dir=tmp_path,
    )
    dim_mm = {c["id"]: c for c in rep_mismatch["checks"]}["dimensions_consistency"]
    assert dim_mm["status"] == "fail", dim_mm
    assert dim_mm["evidence"]["configured_dim"] == 1536
    assert dim_mm["evidence"]["database_dim"] == 1024

    # 3. Cross-table skew (observation_embedding_chunks=768 vs others=1024) -> fail
    skewed = dict(all_v)
    skewed["observation_embedding_chunks"] = 768
    fake_skew, _, _ = _make_fake_pg(vector_dims=skewed)
    monkeypatch.setitem(sys.modules, "psycopg2", fake_skew)
    rep_skew = reg.run_unified_doctor(
        groups=["schema"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
        profile_dir=tmp_path,
    )
    dim_skew = {c["id"]: c for c in rep_skew["checks"]}["dimensions_consistency"]
    assert dim_skew["status"] == "fail", dim_skew
    assert dim_skew["evidence"]["unique_dims"] == [768, 1024]


def test_db_backlogs_reports_null_embeddings_across_vector_tables(monkeypatch, tmp_path: Path):
    fake_pg, _, _ = _make_fake_pg(
        null_embedding_counts={"qa_pairs": 7, "explicit_memories": 2},
    )
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    report = reg.run_unified_doctor(
        groups=["backlogs"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
        profile_dir=tmp_path,
    )
    db_bl = {c["id"]: c for c in report["checks"]}["db_backlogs"]
    assert db_bl["status"] == "warn", db_bl
    ne = db_bl["evidence"]["null_embeddings"]
    assert ne["total_null"] == 9
    assert ne["tables"]["qa_pairs"] == 7
    assert ne["tables"]["explicit_memories"] == 2
    assert ne["tables_with_nulls"] == ["explicit_memories", "qa_pairs"]


@pytest.mark.parametrize(
    "max_conn,used_conn,active_conn,expected_status",
    [
        ("100", 10, 2, "ok"),
        ("100", 80, 12, "warn"),
        ("100", 95, 20, "fail"),
    ],
)
def test_pg_runtime_limits_headroom_and_timeouts(
    monkeypatch, max_conn, used_conn, active_conn, expected_status
):
    fake_pg, _, _ = _make_fake_pg(
        max_connections=max_conn,
        statement_timeout="30s",
        lock_timeout="5s",
        total_connections=used_conn,
        active_connections=active_conn,
    )
    monkeypatch.setitem(sys.modules, "psycopg2", fake_pg)

    report = reg.run_unified_doctor(
        groups=["runtime"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
    )
    rl = {c["id"]: c for c in report["checks"]}["pg_runtime_limits"]
    assert rl["status"] == expected_status, rl
    assert rl["evidence"]["max_connections"] == int(max_conn)
    assert rl["evidence"]["headroom"] == int(max_conn) - used_conn
    assert rl["evidence"]["statement_timeout"] == "30s"
    assert rl["evidence"]["lock_timeout"] == "5s"


def test_abstention_freshness_config_validation(tmp_path: Path):
    # 1. Valid config -> ok
    (tmp_path / "config.yaml").write_text(
        "half_life: 45\nprefetch:\n  abstention_enabled: true\n  min_rerank_score: 0.2\n"
        "  min_rrf_score: 0.01\n  min_vector_cosine: 0.35\n  min_claim_lex_score: 0.05\n"
        "  topic_v2_mode: true\n",
        encoding="utf-8",
    )
    rep_ok = reg.run_unified_doctor(groups=["runtime"], profile_dir=tmp_path)
    af_ok = {c["id"]: c for c in rep_ok["checks"]}["abstention_freshness_config"]
    assert af_ok["status"] == "ok", af_ok
    assert af_ok["evidence"]["abstention"]["min_rerank_score"] == 0.2
    assert af_ok["evidence"]["freshness"]["half_life_days"] == 45.0

    # 2. Invalid thresholds & half_life -> fail
    (tmp_path / "config.yaml").write_text(
        "half_life: -5\nprefetch:\n  min_rerank_score: 1.5\n  min_vector_cosine: -0.2\n",
        encoding="utf-8",
    )
    rep_bad = reg.run_unified_doctor(groups=["runtime"], profile_dir=tmp_path)
    af_bad = {c["id"]: c for c in rep_bad["checks"]}["abstention_freshness_config"]
    assert af_bad["status"] == "fail", af_bad
    assert len(af_bad["evidence"]["issues"]) == 3


def test_schema_write_gate_surfaces_write_blocked_parity(monkeypatch):
    # 1. Healthy schema -> ok, write_blocked=False
    fake_ok, _, _ = _make_fake_pg()
    monkeypatch.setitem(sys.modules, "psycopg2", fake_ok)
    rep_ok = reg.run_unified_doctor(
        groups=["schema"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
    )
    wg_ok = {c["id"]: c for c in rep_ok["checks"]}["schema_write_gate"]
    assert wg_ok["status"] == "ok", wg_ok
    assert wg_ok["evidence"]["write_blocked"] is False
    assert wg_ok["evidence"]["ready"] is True

    # 2. Missing write-critical column qa_pairs.merged_event_ids -> fail, write_blocked=True
    fake_blocked, _, _ = _make_fake_pg(missing_columns={"qa_pairs": {"merged_event_ids"}})
    monkeypatch.setitem(sys.modules, "psycopg2", fake_blocked)
    rep_blocked = reg.run_unified_doctor(
        groups=["schema"],
        dsn="postgresql://u:p@127.0.0.1:55432/testdb",
    )
    wg_blocked = {c["id"]: c for c in rep_blocked["checks"]}["schema_write_gate"]
    assert wg_blocked["status"] == "fail", wg_blocked
    assert wg_blocked["evidence"]["write_blocked"] is True
    assert wg_blocked["evidence"]["blocked_write_columns"] == {"qa_pairs": ["merged_event_ids"]}

