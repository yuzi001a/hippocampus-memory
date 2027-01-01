# -*- coding: utf-8 -*-
"""Isolated PostgreSQL + pgvector acceptance tests for v4.26.0 Scoped MCP Gateway."""
from __future__ import annotations

import http.client
import json
import os
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

_TEST_DSN = os.environ.get("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", "").strip()
if not _TEST_DSN:
    pytest.skip(
        "HIPPOCAMPUS_TOPIC_V2_TEST_DSN not set — opt-in isolated-PG MCP gateway acceptance skipped",
        allow_module_level=True,
    )


def _parse_dsn(dsn: str) -> dict[str, str]:
    try:
        from psycopg2.extensions import parse_dsn as _pg_parse_dsn

        parsed = _pg_parse_dsn(dsn)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items() if v is not None}
    except Exception:
        pass
    out: dict[str, str] = {}
    for tok in dsn.split():
        if "=" in tok:
            k, _, v = tok.partition("=")
            out[k.strip()] = v.strip()
    return out


_DSN_PARTS = _parse_dsn(_TEST_DSN)
_DSN_PORT = _DSN_PARTS.get("port", "")
_DSN_HOST = _DSN_PARTS.get("host", "")
_DSN_DB = _DSN_PARTS.get("dbname", _DSN_PARTS.get("database", ""))
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "localhost.localdomain"}

if _DSN_PORT == "5433" or _DSN_DB == "v3embeddings":
    pytest.skip(
        "HIPPOCAMPUS_TOPIC_V2_TEST_DSN targets production (port 5433 / v3embeddings); refusing to run.",
        allow_module_level=True,
    )
if _DSN_HOST and _DSN_HOST.lower() not in _LOOPBACK_HOSTS:
    pytest.skip(
        f"HIPPOCAMPUS_TOPIC_V2_TEST_DSN host={_DSN_HOST!r} is not loopback; refusing to run.",
        allow_module_level=True,
    )

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
if str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))

import psycopg2  # noqa: E402
from v3core import V3Core  # noqa: E402
from v3core.active_memory_store import ActiveMemoryReader, ActiveMemoryWriter  # noqa: E402
from v3core.mcp_gateway import (  # noqa: E402
    ERR_ECHO_RECAPTURE_REJECTED,
    ERR_PERMISSION_DENIED,
    ERR_SCOPE_OWNERSHIP_CONFLICT,
    MCPGateway,
    contains_anti_echo_envelope,
    resolve_caller_identity,
)
from v3core.memory_scope import ReadContext  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.session_checkpoint import SessionCheckpoint, save_checkpoint  # noqa: E402

_REAL_CONNECT = psycopg2.connect
_PREFIX = "m426mcp_"


def _ensure_ddl(conn) -> None:
    for rel in ("schema/m1_scope_attribution.sql", "schema/task_events.sql"):
        sql_path = _CORE_ROOT / rel
        if sql_path.is_file():
            with conn.cursor() as cur:
                cur.execute(sql_path.read_text(encoding="utf-8"))
    conn.commit()


def _cleanup(conn) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM public.memory_relations "
            "WHERE from_memory_id IN (SELECT memory_id FROM public.explicit_memories WHERE memory_id LIKE %s OR provenance->>'project_id' LIKE %s) "
            "   OR to_memory_id IN (SELECT memory_id FROM public.explicit_memories WHERE memory_id LIKE %s OR provenance->>'project_id' LIKE %s)",
            (_PREFIX + "%", _PREFIX + "%", _PREFIX + "%", _PREFIX + "%"),
        )
        cur.execute(
            "DELETE FROM public.explicit_memories WHERE memory_id LIKE %s OR provenance->>'project_id' LIKE %s",
            (_PREFIX + "%", _PREFIX + "%"),
        )
        cur.execute("DELETE FROM public.session_checkpoints WHERE session_id LIKE %s OR project_id LIKE %s", (_PREFIX + "%", _PREFIX + "%"))
        cur.execute("DELETE FROM public.qa_pairs WHERE session_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.conversation_stream WHERE session_id LIKE %s", (_PREFIX + "%",))
        cur.execute("SELECT to_regclass('public.task_events')")
        if cur.fetchone()[0]:
            cur.execute("DELETE FROM public.task_events WHERE task_id LIKE %s", (_PREFIX + "%",))
    conn.commit()


def _make_pg_cfg(tmp_path: Path, *, project_id: str = "", agent_id: str = "") -> dict:
    pg_cfg = {
        "host": _DSN_HOST or "127.0.0.1",
        "port": int(_DSN_PORT or 5432),
        "database": _DSN_DB or "v3test_isolated",
        "user": _DSN_PARTS.get("user", "v3test"),
        "password": _DSN_PARTS.get("password", ""),
    }
    cfg: dict = {
        "mode": "cloud",
        "basePath": str(tmp_path),
        "storage": {"pg": pg_cfg},
    }
    if project_id or agent_id:
        cfg["body"] = {"project_id": project_id, "agent_id": agent_id}
    return cfg


def test_mcp_gateway_pg16_isolation_permissions_anti_echo_and_cross_harness(tmp_path: Path):
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _ensure_ddl(conn)
        _cleanup(conn)
        try:
            proj_alpha = _PREFIX + "alpha"
            proj_beta = _PREFIX + "beta"
            shared_sid = _PREFIX + "shared_sid"

            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            default_reader = ActiveMemoryReader(pool=pool)

            # 1) Seed legacy unscoped default row (no provenance.scope), explicit global row, and beta project row
            r_def = writer.create(
                category="facts",
                title="DefaultLegacy",
                content="m426_shared_token legacy default secret",
                memory_id=_PREFIX + "default_legacy",
                provenance={"source": "legacy_default"},
            )
            assert r_def.success is True

            r_glob = writer.create(
                category="rules",
                title="GlobalRule",
                content="m426_shared_token explicit global rule",
                memory_id=_PREFIX + "explicit_global",
                provenance={"scope": "global"},
            )
            assert r_glob.success is True

            r_beta = writer.create(
                category="decisions",
                title="BetaDecision",
                content="m426_shared_token project beta confidential",
                memory_id=_PREFIX + "beta_proj",
                provenance={"scope": "project", "project_id": proj_beta, "agent_id": "cursor@m3"},
            )
            assert r_beta.success is True

            save_checkpoint(
                SessionCheckpoint(
                    checkpoint_id=_PREFIX + "cp_beta",
                    session_id=shared_sid,
                    project_id=proj_beta,
                    agent_id="cursor@m3",
                    scope="project",
                    host="cursor",
                    goal="beta goal must not leak",
                ),
                pg=pool,
                state_dir=tmp_path / "beta_state",
            )

            # 2) Build V3Core instances sharing the PG pool
            cfg_alpha = _make_pg_cfg(tmp_path / "alpha", project_id=proj_alpha)
            core_alpha = V3Core(effective_config=cfg_alpha, pg_pool=pool)
            cfg_beta = _make_pg_cfg(tmp_path / "beta", project_id=proj_beta)
            core_beta = V3Core(effective_config=cfg_beta, pg_pool=pool)

            # 3) read_only caller on proj_alpha: sees explicit global, zero default legacy, zero beta, all writes refused
            ro_ident = resolve_caller_identity(cfg_alpha, harness="codex", machine_id="m1", permission_tier="read_only")
            ro_gw = MCPGateway(core_alpha, ro_ident)

            ro_recall = json.loads(ro_gw.call_tool("memory_recall", {"query": "m426_shared_token", "session_id": shared_sid}))
            assert ro_recall["success"] is True
            recalled_sids = {it.get("source_id") for it in ro_recall["items"]}
            assert _PREFIX + "explicit_global" in recalled_sids
            assert _PREFIX + "default_legacy" not in recalled_sids
            assert _PREFIX + "beta_proj" not in recalled_sids
            assert ro_recall["checkpoint"] is None  # beta checkpoint with same session_id must NOT leak!
            assert contains_anti_echo_envelope(ro_recall["envelope_text"])

            ro_write = json.loads(ro_gw.call_tool("memory_remember", {"category": "facts", "title": "Blocked", "content": "nope"}))
            assert ro_write["success"] is False
            assert ro_write["error_code"] == ERR_PERMISSION_DENIED

            # 4) scoped_write caller (codex@m1 on proj_alpha): writes project + agent, blocked on global & echo
            codex_ident = resolve_caller_identity(cfg_alpha, harness="codex", machine_id="m1", permission_tier="scoped_write")
            codex_gw = MCPGateway(core_alpha, codex_ident)

            w_proj = json.loads(codex_gw.call_tool("memory_remember", {
                "category": "decisions",
                "title": "AlphaChoice",
                "content": "m426_shared_token alpha uses pg16",
                "source_id": _PREFIX + "alpha_proj",
            }))
            assert w_proj["success"] is True
            assert w_proj["scope"] == "project"

            w_agent = json.loads(codex_gw.call_tool("memory_remember", {
                "category": "notes",
                "title": "CodexPrivate",
                "content": "m426_shared_token codex private note",
                "scope": "agent",
                "source_id": _PREFIX + "alpha_agent",
            }))
            assert w_agent["success"] is True
            assert w_agent["scope"] == "agent"

            w_glob_denied = json.loads(codex_gw.call_tool("memory_remember", {
                "category": "rules",
                "title": "GlobalBlocked",
                "content": "should fail",
                "scope": "global",
            }))
            assert w_glob_denied["success"] is False
            assert w_glob_denied["error_code"] == ERR_PERMISSION_DENIED

            # Anti-echo rejection using real recalled envelope
            echo_denied = json.loads(codex_gw.call_tool("memory_remember", {
                "category": "facts",
                "title": "Echo",
                "content": ro_recall["envelope_text"],
            }))
            assert echo_denied["success"] is False
            assert echo_denied["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

            # Save project checkpoint from codex@m1
            cp_saved = json.loads(codex_gw.call_tool("memory_checkpoint", {
                "action": "save",
                "session_id": shared_sid,
                "scope": "project",
                "goal": "alpha mcp rollout",
                "summary": "step 1 done",
            }))
            assert cp_saved["success"] is True

            # 5) Sibling harness (antigravity@m2 on proj_alpha) sees alpha project memory & checkpoint, NOT codex private agent memory
            agy_ident = resolve_caller_identity(cfg_alpha, harness="antigravity", machine_id="m2", permission_tier="scoped_write")
            agy_gw = MCPGateway(core_alpha, agy_ident)

            agy_recall = json.loads(agy_gw.call_tool("memory_recall", {"query": "m426_shared_token", "session_id": shared_sid}))
            agy_sids = {it.get("source_id") for it in agy_recall["items"]}
            assert _PREFIX + "alpha_proj" in agy_sids
            assert _PREFIX + "explicit_global" in agy_sids
            assert _PREFIX + "alpha_agent" not in agy_sids
            assert _PREFIX + "default_legacy" not in agy_sids
            assert _PREFIX + "beta_proj" not in agy_sids
            assert agy_recall["checkpoint"] is not None
            assert agy_recall["checkpoint"]["goal"] == "alpha mcp rollout"

            # 6) Correction + timeline on owned proj_alpha memory vs cross-project/default refusal
            corr_ok = json.loads(agy_gw.call_tool("memory_correct", {
                "memory_id": _PREFIX + "alpha_proj",
                "replacement_content": "m426_shared_token alpha uses pg16 + mcp",
                "correction_reason": "updated architecture",
            }))
            assert corr_ok["success"] is True
            new_alpha_id = corr_ok["new_memory_id"]

            tl_ok = json.loads(agy_gw.call_tool("memory_timeline", {
                "target": "memory",
                "memory_id": _PREFIX + "alpha_proj",
                "mode": "current",
                "include_history": True,
            }))
            assert tl_ok["success"] is True
            assert tl_ok["resolved_memory_id"] == new_alpha_id

            # proj_beta caller cannot read timeline or correct alpha or default legacy
            beta_ident = resolve_caller_identity(cfg_beta, harness="cursor", machine_id="m3", permission_tier="full")
            beta_gw = MCPGateway(core_beta, beta_ident)

            for forbidden_id in (_PREFIX + "alpha_proj", new_alpha_id, _PREFIX + "default_legacy"):
                tl_bad = json.loads(beta_gw.call_tool("memory_timeline", {"target": "memory", "memory_id": forbidden_id}))
                assert tl_bad["success"] is False
                assert tl_bad["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

                corr_bad = json.loads(beta_gw.call_tool("memory_correct", {"memory_id": forbidden_id, "replacement_content": "tamper"}))
                assert corr_bad["success"] is False
                assert corr_bad["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

            # 7) full caller on proj_alpha CAN write explicit global memory
            full_alpha_ident = resolve_caller_identity(cfg_alpha, harness="hermes", machine_id="m1", permission_tier="full")
            full_alpha_gw = MCPGateway(core_alpha, full_alpha_ident)
            fg = json.loads(full_alpha_gw.call_tool("memory_remember", {
                "category": "rules",
                "title": "GlobalAlpha",
                "content": "m426_shared_token shared rule from full tier",
                "scope": "global",
                "source_id": _PREFIX + "global_from_full",
            }))
            assert fg["success"] is True
            assert fg["scope"] == "global"

            # 8) default unscoped reader still sees its own legacy row
            def_hits = default_reader.search_keyword("m426_shared_token", limit=20, read_context=ReadContext())
            def_ids = {h["memory_id"] for h in def_hits}
            assert _PREFIX + "default_legacy" in def_ids
        finally:
            _cleanup(conn)


def _post_mcp_jsonrpc(port: int, payload: dict, *, token: str, mcp_session_id: str = ""):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        if mcp_session_id:
            headers["Mcp-Session-Id"] = mcp_session_id
        conn.request("POST", "/mcp", body=json.dumps(payload).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return resp.status, dict(resp.getheaders()), (json.loads(raw) if raw else None)
    finally:
        conn.close()


def test_mcp_http_pg16_multi_client_shared_core_zero_leak(tmp_path: Path):
    from v3core.mcp_http import MCPTokenRegistry, build_mcp_http_handler

    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _ensure_ddl(conn)
        _cleanup(conn)
        try:
            proj_alpha = _PREFIX + "http_alpha"
            proj_beta = _PREFIX + "http_beta"
            shared_sid = _PREFIX + "http_shared_sid"

            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            r_def = writer.create(
                category="facts",
                title="DefaultLegacyHTTP",
                content="m426_http_token default legacy secret",
                memory_id=_PREFIX + "http_default_legacy",
                provenance={"source": "legacy_default"},
            )
            assert r_def.success is True

            cfg_shared = _make_pg_cfg(tmp_path / "shared")
            core_shared = V3Core(effective_config=cfg_shared, pg_pool=pool)

            registry = MCPTokenRegistry.from_definitions(
                [
                    {
                        "token_id": "codex_alpha",
                        "token": "tok-http-alpha-sw",
                        "harness": "codex",
                        "machine_id": "m1",
                        "project_id": proj_alpha,
                        "permission_tier": "scoped_write",
                    },
                    {
                        "token_id": "agy_alpha_ro",
                        "token": "tok-http-alpha-ro",
                        "harness": "antigravity",
                        "machine_id": "m2",
                        "project_id": proj_alpha,
                        "permission_tier": "read_only",
                    },
                    {
                        "token_id": "cursor_beta",
                        "token": "tok-http-beta-sw",
                        "harness": "cursor",
                        "machine_id": "m3",
                        "project_id": proj_beta,
                        "permission_tier": "scoped_write",
                    },
                ],
                config=cfg_shared,
            )

            handler_cls = build_mcp_http_handler(core_shared, registry, bind_host="127.0.0.1")
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                # 1) codex_alpha initializes session and writes project memory + checkpoint
                st, hdrs, _ = _post_mcp_jsonrpc(
                    port,
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
                    token="tok-http-alpha-sw",
                )
                assert st == 200
                codex_sid = hdrs.get("Mcp-Session-Id") or hdrs.get("mcp-session-id")
                assert codex_sid

                st, _, resp = _post_mcp_jsonrpc(
                    port,
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_remember",
                            "arguments": {
                                "category": "decisions",
                                "title": "AlphaHTTP",
                                "content": "m426_http_token alpha shared brain",
                                "source_id": _PREFIX + "http_alpha_mem",
                            },
                        },
                    },
                    token="tok-http-alpha-sw",
                    mcp_session_id=codex_sid,
                )
                assert st == 200
                assert resp["result"]["isError"] is False

                st, _, resp = _post_mcp_jsonrpc(
                    port,
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_checkpoint",
                            "arguments": {
                                "action": "save",
                                "session_id": shared_sid,
                                "scope": "project",
                                "goal": "alpha http rollout",
                            },
                        },
                    },
                    token="tok-http-alpha-sw",
                    mcp_session_id=codex_sid,
                )
                assert st == 200
                assert resp["result"]["isError"] is False

                # 2) agy_alpha_ro reads codex_alpha's memory & checkpoint, sees 0 default legacy, writes refused
                st, _, resp = _post_mcp_jsonrpc(
                    port,
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_recall",
                            "arguments": {"query": "m426_http_token", "session_id": shared_sid},
                        },
                    },
                    token="tok-http-alpha-ro",
                )
                assert st == 200
                rec = json.loads(resp["result"]["content"][0]["text"])
                rec_sids = {it.get("source_id") for it in rec["items"]}
                assert _PREFIX + "http_alpha_mem" in rec_sids
                assert _PREFIX + "http_default_legacy" not in rec_sids
                assert rec["checkpoint"]["goal"] == "alpha http rollout"

                st, _, resp = _post_mcp_jsonrpc(
                    port,
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_remember",
                            "arguments": {"category": "facts", "title": "No", "content": "nope"},
                        },
                    },
                    token="tok-http-alpha-ro",
                )
                assert st == 200
                assert resp["result"]["isError"] is True
                assert json.loads(resp["result"]["content"][0]["text"])["error_code"] == ERR_PERMISSION_DENIED

                # 3) cursor_beta sees neither alpha nor default legacy, and gets 403 reusing codex_sid
                st, _, _ = _post_mcp_jsonrpc(
                    port,
                    {"jsonrpc": "2.0", "id": 6, "method": "ping"},
                    token="tok-http-beta-sw",
                    mcp_session_id=codex_sid,
                )
                assert st == 403

                st, _, resp = _post_mcp_jsonrpc(
                    port,
                    {
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {
                            "name": "memory_recall",
                            "arguments": {"query": "m426_http_token", "session_id": shared_sid},
                        },
                    },
                    token="tok-http-beta-sw",
                )
                assert st == 200
                beta_rec = json.loads(resp["result"]["content"][0]["text"])
                assert beta_rec["items"] == []
                assert beta_rec["checkpoint"] is None
            finally:
                server.shutdown()
                server.server_close()
        finally:
            _cleanup(conn)


def test_mcp_gateway_pg16_timeline_scope_isolation_and_intervals(tmp_path: Path):
    from datetime import datetime, timedelta, timezone
    from v3core.active_memory_store import ERR_EFFECTIVE_TIME_INDETERMINATE

    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _ensure_ddl(conn)
        _cleanup(conn)
        try:
            proj_alpha = _PREFIX + "tl_alpha"
            proj_beta = _PREFIX + "tl_beta"

            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            now = datetime.now(timezone.utc)
            t_before = (now - timedelta(hours=2)).isoformat()
            t_eff = (now + timedelta(minutes=1)).isoformat()
            t_after = (now + timedelta(hours=2)).isoformat()

            # 1) Owned proj_alpha chain with declared effective_at
            r_a1 = writer.create(
                category="decisions",
                title="AlphaTimelineV1",
                content="alpha timeline v1",
                memory_id=_PREFIX + "tl_a1",
                provenance={"scope": "project", "project_id": proj_alpha, "agent_id": "codex@m1"},
            )
            assert r_a1.success is True
            c_a2 = writer.correct(
                _PREFIX + "tl_a1",
                authority="user_explicit",
                replacement_content="alpha timeline v2",
                correction_reason="declared transition",
                effective_at=t_eff,
            )
            assert c_a2["success"] is True
            a2_id = c_a2["new_memory_id"]

            # 2) Foreign proj_beta chain WITHOUT effective_at -> EFFECTIVE_TIME_INDETERMINATE
            r_b1 = writer.create(
                category="decisions",
                title="BetaIndetSecretTitle",
                content="beta indeterminate confidential payload",
                memory_id=_PREFIX + "tl_b1",
                provenance={"scope": "project", "project_id": proj_beta, "agent_id": "cursor@m3"},
            )
            assert r_b1.success is True
            c_b2 = writer.correct(
                _PREFIX + "tl_b1",
                authority="user_explicit",
                replacement_content="beta indeterminate v2 secret",
                correction_reason="no effective_at",
            )
            assert c_b2["success"] is True

            # 3) Legacy default unscoped chain WITHOUT effective_at -> EFFECTIVE_TIME_INDETERMINATE
            r_d1 = writer.create(
                category="facts",
                title="LegacyIndetSecretTitle",
                content="legacy default indeterminate confidential payload",
                memory_id=_PREFIX + "tl_def1",
                provenance={"source": "legacy_default"},
            )
            assert r_d1.success is True
            c_d2 = writer.correct(
                _PREFIX + "tl_def1",
                authority="user_explicit",
                replacement_content="legacy default v2 secret",
                correction_reason="no effective_at",
            )
            assert c_d2["success"] is True

            # 4) Mixed chain: proj_alpha head whose successor has proj_beta provenance
            r_m1 = writer.create(
                category="decisions",
                title="MixAlphaHead",
                content="mix alpha head",
                memory_id=_PREFIX + "tl_mix1",
                provenance={"scope": "project", "project_id": proj_alpha, "agent_id": "codex@m1"},
            )
            assert r_m1.success is True
            c_m2 = writer.correct(
                _PREFIX + "tl_mix1",
                authority="user_explicit",
                replacement_content="mix leaked successor",
                correction_reason="cross scope edge",
                effective_at=t_eff,
            )
            assert c_m2["success"] is True
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE public.explicit_memories SET provenance = %s::jsonb WHERE memory_id = %s",
                    (json.dumps({"scope": "project", "project_id": proj_beta}), c_m2["new_memory_id"]),
                )
            conn.commit()

            cfg_alpha = _make_pg_cfg(tmp_path / "tl_alpha", project_id=proj_alpha)
            core_alpha = V3Core(effective_config=cfg_alpha, pg_pool=pool)
            alpha_ident = resolve_caller_identity(
                cfg_alpha, harness="codex", machine_id="m1", permission_tier="scoped_write",
            )
            alpha_gw = MCPGateway(core_alpha, alpha_ident)

            cfg_unscoped = _make_pg_cfg(tmp_path / "tl_unscoped")
            core_unscoped = V3Core(effective_config=cfg_unscoped, pg_pool=pool)
            unscoped_ident = resolve_caller_identity(
                cfg_unscoped, harness="hermes", machine_id="m1", permission_tier="full", allow_unscoped=True,
            )
            unscoped_gw = MCPGateway(core_unscoped, unscoped_ident)

            # A) Scoped proj_alpha caller querying foreign & legacy indeterminate memories -> SCOPE_OWNERSHIP_CONFLICT, 0 leaks
            for forbidden_id, secret_marker in (
                (_PREFIX + "tl_b1", "BetaIndetSecretTitle"),
                (_PREFIX + "tl_def1", "LegacyIndetSecretTitle"),
            ):
                for args in (
                    {
                        "target": "memory",
                        "memory_id": forbidden_id,
                        "as_of": t_after,
                        "basis": "effective",
                    },
                    {
                        "target": "memory",
                        "memory_id": forbidden_id,
                        "from_ts": t_before,
                        "to_ts": t_after,
                        "basis": "effective",
                    },
                ):
                    raw = alpha_gw.call_tool("memory_timeline", args)
                    parsed = json.loads(raw)
                    assert parsed["success"] is False
                    assert parsed["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT
                    assert "requested" not in parsed
                    assert "segments" not in parsed
                    assert "timeline" not in parsed
                    assert secret_marker not in raw

            # B) Scoped proj_alpha caller succeeds on owned chain across current, history, as_of, and interval
            cur_res = json.loads(alpha_gw.call_tool("memory_timeline", {
                "target": "memory", "memory_id": _PREFIX + "tl_a1", "mode": "current",
            }))
            assert cur_res["success"] is True
            assert cur_res["resolved_memory_id"] == a2_id

            hist_res = json.loads(alpha_gw.call_tool("memory_timeline", {
                "target": "memory", "memory_id": _PREFIX + "tl_a1", "mode": "history",
            }))
            assert hist_res["success"] is True
            assert len(hist_res["history"]["versions"]) == 2

            as_of_res = json.loads(alpha_gw.call_tool("memory_timeline", {
                "target": "memory",
                "memory_id": _PREFIX + "tl_a1",
                "as_of": t_after,
                "basis": "effective",
            }))
            assert as_of_res["success"] is True
            assert as_of_res["resolved_memory_id"] == a2_id

            iv_res = json.loads(alpha_gw.call_tool("memory_timeline", {
                "target": "memory",
                "memory_id": _PREFIX + "tl_a1",
                "from_ts": t_before,
                "to_ts": t_after,
                "basis": "effective",
            }))
            assert iv_res["success"] is True
            assert iv_res["segments"][0]["memory"] is None  # leading gap before creation
            assert any(
                s.get("memory") and s["memory"]["memory_id"] == a2_id
                for s in iv_res["segments"]
            )

            # C) Scoped proj_alpha caller querying mixed chain -> SCOPE_OWNERSHIP_CONFLICT
            mix_res = json.loads(alpha_gw.call_tool("memory_timeline", {
                "target": "memory", "memory_id": _PREFIX + "tl_mix1", "mode": "current",
            }))
            assert mix_res["success"] is False
            assert mix_res["error_code"] == ERR_SCOPE_OWNERSHIP_CONFLICT

            # D) Missing memory -> NOT_FOUND
            miss_res = json.loads(alpha_gw.call_tool("memory_timeline", {
                "target": "memory", "memory_id": _PREFIX + "tl_missing_404",
            }))
            assert miss_res["success"] is False
            assert miss_res["error_code"] == "NOT_FOUND"

            # E) Unscoped full-tier caller receives unchanged EFFECTIVE_TIME_INDETERMINATE diagnostics
            for target_id in (_PREFIX + "tl_b1", _PREFIX + "tl_def1"):
                u_res = json.loads(unscoped_gw.call_tool("memory_timeline", {
                    "target": "memory",
                    "memory_id": target_id,
                    "as_of": t_after,
                    "basis": "effective",
                }))
                assert u_res["success"] is False
                assert u_res["error_code"] == ERR_EFFECTIVE_TIME_INDETERMINATE
                assert u_res["requested"]["memory_id"] == target_id
                assert u_res["indeterminate_edge"] is not None
        finally:
            _cleanup(conn)

