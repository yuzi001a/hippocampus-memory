# -*- coding: utf-8 -*-
"""Isolated PostgreSQL + pgvector acceptance tests for M4 cross-host handoff & parity."""
from __future__ import annotations

import http.client
import json
import os
import sys
import threading
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from _pg_dsn import require_pg_test_dsn

pytestmark = pytest.mark.pg_integration

_TEST_DSN, _DSN_PARTS = require_pg_test_dsn(
    "HIPPOCAMPUS_TOPIC_V2_TEST_DSN",
    skip_context="opt-in isolated-PG M4 acceptance",
)
_DSN_PORT = _DSN_PARTS.get("port", "")
_DSN_HOST = _DSN_PARTS.get("host", "")
_DSN_DB = _DSN_PARTS.get("dbname", _DSN_PARTS.get("database", ""))

_CORE_ROOT = Path(__file__).resolve().parents[1]
_CORE_SRC = _CORE_ROOT / "src"
if str(_CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_CORE_SRC))

import psycopg2  # noqa: E402
from v3core.active_memory_store import ActiveMemoryReader, ActiveMemoryWriter  # noqa: E402
from v3core.memory_scope import ReadContext  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.revision_guard import invalidate_recall_caches  # noqa: E402
from v3core.serve import build_handler  # noqa: E402
from v3core.session_checkpoint import SessionCheckpoint, save_checkpoint  # noqa: E402
from v3core.task_events import TaskEvent, TaskEventStore  # noqa: E402
from v3core.task_handoff import build_task_handoff_from_store  # noqa: E402

_REAL_CONNECT = psycopg2.connect
_PREFIX = "m4pg_"


def _ensure_task_events_ddl(conn) -> None:
    sql = (_CORE_ROOT / "schema" / "task_events.sql").read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(sql)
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
        cur.execute("DELETE FROM public.session_checkpoints WHERE session_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.qa_pairs WHERE session_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.conversation_stream WHERE session_id LIKE %s", (_PREFIX + "%",))
        cur.execute("SELECT to_regclass('public.derived_memory_invalidations')")
        if cur.fetchone()[0]:
            cur.execute(
                "DELETE FROM public.derived_memory_invalidations "
                "WHERE invalidation_id LIKE %s OR correction_id LIKE %s OR source_memory_id LIKE %s",
                (_PREFIX + "%", _PREFIX + "%", _PREFIX + "%"),
            )
        cur.execute("SELECT to_regclass('public.task_events')")
        if cur.fetchone()[0]:
            cur.execute("DELETE FROM public.task_events WHERE task_id LIKE %s", (_PREFIX + "%",))
    conn.commit()


def test_m4_pg16_explicit_memory_group_retry_long_correction_and_isolation():
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _ensure_task_events_ddl(conn)
        _cleanup(conn)
        try:
            proj_a = _PREFIX + "proj_alpha"
            proj_hidden = _PREFIX + "proj_alpha_hidden"
            reader_a = ReadContext(project_id=proj_a, agent_id="hermes-1")
            reader_other = ReadContext(project_id=proj_hidden, agent_id="pi-1")
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            reader = ActiveMemoryReader(pool=pool)

            long_body = "M4长文验证：" + ("跨宿主一致正文-" * 220)
            r1 = writer.create(
                category="decision",
                title="M4 显式长文决策",
                content=long_body,
                memory_id=_PREFIX + "mem_long",
                provenance={"scope": "project", "project_id": proj_a, "agent_id": "hermes-1", "task_id": _PREFIX + "t1"},
            )
            assert r1.success is True

            # Same-scope idempotent retry -> succeeds without duplicating
            r_retry = writer.create(
                category="decision",
                title="M4 显式长文决策",
                content=long_body,
                memory_id=_PREFIX + "mem_long",
                provenance={"scope": "project", "project_id": proj_a, "agent_id": "hermes-1", "task_id": _PREFIX + "t1"},
            )
            assert r_retry.success is True and r_retry.memory_id == r1.memory_id

            # Cross-project correction must fail closed
            mem_old = r1.memory_id
            r_denied = writer.correct(
                mem_old,
                replacement_content="越权修改",
                replacement_title="越权",
                correction_reason="越权测试",
                authority="user_explicit",
                actor_agent_id="pi-1",
                actor_project_id=proj_hidden,
            )
            assert r_denied["success"] is False and r_denied["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"

            # Authorized correction -> new active version, old preserved verbatim for history
            r_cor = writer.correct(
                mem_old,
                replacement_content="更正后的权威方案",
                replacement_title="M4 显式更正后决策",
                correction_reason="更新验证",
                authority="user_explicit",
                actor_agent_id="hermes-1",
                actor_project_id=proj_a,
            )
            assert r_cor["success"] is True
            new_id = r_cor["new_memory_id"]

            res_a = reader.search_keyword("更正后的权威方案", read_context=reader_a)
            res_hidden = reader.search_keyword("更正后的权威方案", read_context=reader_other)
            assert any(m["memory_id"] == new_id for m in res_a)
            assert not any(m["memory_id"] == new_id for m in res_hidden)

            hist = reader.read_version(mem_old, mode="history")
            assert hist["success"] is True
            assert hist["memory"]["content"] == long_body
            cur_v = reader.read_version(mem_old, mode="current")
            assert cur_v["success"] is True and cur_v["resolved_memory_id"] == new_id
        finally:
            pool.shutdown()
            _cleanup(conn)


def test_m4_pg16_auto_cross_host_rotation_cache_clear_and_restart(tmp_path):
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _ensure_task_events_ddl(conn)
        _cleanup(conn)
        try:
            proj_a = _PREFIX + "proj_alpha"
            proj_hidden = _PREFIX + "proj_alpha_hidden"
            task_id = _PREFIX + "task_cross_host"
            sess_hermes = _PREFIX + "sess_hermes"
            sess_pi = _PREFIX + "sess_pi"
            sess_dsh = _PREFIX + "sess_dsh"

            store = TaskEventStore(pool)
            # 1. Hermes creates task & records rejected approach; older checkpoint saved
            store.append_many([
                TaskEvent(
                    task_id=task_id,
                    project=proj_a,
                    event_type="created",
                    status="open",
                    summary="三宿主轮流接手完成部署检查",
                    source_id="conv/hermes/s1/e1",
                    occurred_at="2026-12-14T10:00:00+00:00",
                    provenance={"scope": "project", "project_id": proj_a, "host": "hermes"},
                ),
                TaskEvent(
                    task_id=task_id,
                    project=proj_a,
                    event_type="failed",
                    status="failed",
                    summary="旧方案直连旧端口",
                    source_id="conv/hermes/s1/e2",
                    occurred_at="2026-12-14T10:02:00+00:00",
                    provenance={"scope": "project", "project_id": proj_a, "reason": "端口错误", "host": "hermes"},
                ),
            ])
            save_checkpoint(
                SessionCheckpoint(
                    checkpoint_id=_PREFIX + "cp_old",
                    session_id=sess_hermes,
                    host="hermes",
                    goal="旧 checkpoint 目标",
                    decisions=["旧方案直连旧端口"],
                    created_at="2026-12-14T09:55:00+00:00",
                    project_id=proj_a,
                    scope="project",
                ),
                pg=pool,
                state_dir=tmp_path,
            )

            # 2. pi continues & records verified_done
            store.append(
                TaskEvent(
                    task_id=task_id,
                    project=proj_a,
                    event_type="completed",
                    status="verified_done",
                    summary="pi 侧完成隔离验证",
                    source_id="conv/pi/s2/e3",
                    occurred_at="2026-12-14T10:05:00+00:00",
                    provenance={"scope": "project", "project_id": proj_a, "host": "pi", "verification": "node test pass"},
                )
            )
            # 3. DSH reports follow-up blocked item + lookalike hidden project row
            store.append_many([
                TaskEvent(
                    task_id=task_id,
                    project=proj_a,
                    event_type="blocked",
                    status="blocked",
                    summary="DSH 等待当前宿主重新授权发布",
                    source_id="conv/dsh/s3/e4",
                    occurred_at="2026-12-14T10:08:00+00:00",
                    provenance={
                        "scope": "project",
                        "project_id": proj_a,
                        "host": "dsh",
                        "precondition": "当前宿主重新授权",
                    },
                ),
                TaskEvent(
                    task_id=task_id,
                    project=proj_hidden,
                    event_type="completed",
                    status="verified_done",
                    summary="隐身同名项目机密结果",
                    source_id="conv/dsh/s9/e9",
                    occurred_at="2026-12-14T10:09:00+00:00",
                    provenance={"scope": "project", "project_id": proj_hidden, "verification": "ok"},
                ),
            ])

            # Clear caches and reopen a fresh PgPool simulating restart
            invalidate_recall_caches(pool)
            pool.shutdown()
            fresh_pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
            try:
                # Direct Hermes read
                hermes_pkt = build_task_handoff_from_store(
                    fresh_pool,
                    task_id=task_id,
                    session_id=sess_hermes,
                    read_context=ReadContext(project_id=proj_a),
                    state_dir=tmp_path,
                )

                # Local HTTP serve simulating pi & DSH hosts (with rotation via /events too)
                events_seen: list[dict] = []

                class _ServeCore:
                    config = {"body": {"project_id": proj_a}}
                    pg_pool = fresh_pool

                    def sync_turn(self, session_id, msgs, host="legacy"):
                        events_seen.extend(msgs)
                        return {"ok": True, "events": {m["event_id"]: "accepted" for m in msgs}}

                    def prefetch(self, query, limit=5, read_context=None):
                        return []

                    def prefetch_to_context_block(self, query, session_id=""):
                        return ""

                    def get_task_handoff(self, task_id="", session_id="", parent_session_id="", read_context=None):
                        pkt = build_task_handoff_from_store(
                            fresh_pool,
                            task_id=task_id,
                            session_id=session_id,
                            parent_session_id=parent_session_id,
                            read_context=read_context,
                            state_dir=tmp_path,
                        )
                        return {"success": True, "handoff": pkt.to_dict(), "block": pkt.format_handoff_block()}

                handler_cls = build_handler(_ServeCore(), {})
                server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
                t = threading.Thread(target=server.serve_forever, daemon=True)
                t.start()
                try:
                    port = server.server_address[1]

                    def _http(method, path, body=None):
                        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                        headers = {"Content-Type": "application/json"} if body is not None else {}
                        c.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
                        r = c.getresponse()
                        data = json.loads(r.read().decode("utf-8"))
                        c.close()
                        return r.status, data

                    # Reverse rotation event write via HTTP for pi and dsh
                    st_e1, _ = _http("POST", "/events", {"host": "pi", "session_id": sess_pi, "event_id": _PREFIX + "ev_pi", "role": "user", "content": "pi 继续"})
                    st_e2, _ = _http("POST", "/events", {"host": "dsh", "session_id": sess_dsh, "event_id": _PREFIX + "ev_dsh", "role": "user", "content": "dsh 核对"})
                    assert st_e1 == 200 and st_e2 == 200

                    st_h, http_handoff = _http("GET", f"/handoff?task_id={task_id}&session_id={sess_pi}")
                    assert st_h == 200
                    remote_h = http_handoff["handoff"]
                    assert remote_h["goal"] == hermes_pkt.goal == "三宿主轮流接手完成部署检查"
                    assert remote_h["latest_status"] == hermes_pkt.latest_status == "blocked"
                    assert len(remote_h["verified_progress"]) == len(hermes_pkt.verified_progress) == 1
                    assert len(remote_h["rejected_approaches"]) == len(hermes_pkt.rejected_approaches) == 1
                    assert "隐身同名项目机密结果" not in json.dumps(remote_h, ensure_ascii=False)
                    assert remote_h["skipped_by_scope"] >= 1

                    # Cross-project query fails closed with 403
                    st_403, _ = _http("GET", f"/handoff?task_id={task_id}&project_id={proj_hidden}")
                    assert st_403 == 403
                finally:
                    server.shutdown()
            finally:
                fresh_pool.shutdown()
        finally:
            pool.shutdown()
            _cleanup(conn)


def test_sprint2_pg16_scoped_omitted_scope_never_leaks_global_and_health_probes(tmp_path):
    from v3core.config_model import from_legacy_dict
    from v3core.crl import get_crl_telemetry
    from v3core.tools.health import handle_v3_health

    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            proj_a = _PREFIX + "proj_sprint2_a"
            proj_hidden = _PREFIX + "proj_sprint2_hidden"
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            reader = ActiveMemoryReader(pool=pool)

            class _ScopedStoreCore:
                config = {"body": {"project_id": proj_a}}
                pg_pool = pool

                def store_card(self, category, title, content, tags=None, **kwargs):
                    prov = dict(kwargs.get("provenance") or {})
                    for k in ("scope", "project_id", "agent_id", "session_id"):
                        if kwargs.get(k):
                            prov[k] = kwargs[k]
                    return writer.create(
                        category=category,
                        title=title,
                        content=content,
                        tags=tags,
                        memory_id=_PREFIX + "sprint2_scoped_mem",
                        provenance=prov,
                    )

            handler_cls = build_handler(_ScopedStoreCore(), {})
            server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
                c.request(
                    "POST",
                    "/tool",
                    body=json.dumps({
                        "name": "v3_store",
                        "args": {
                            "category": "decision",
                            "title": "Sprint2隔离测试",
                            "content": "Sprint2省略scope不应泄漏到global",
                        },
                    }),
                    headers={"Content-Type": "application/json"},
                )
                r = c.getresponse()
                resp = json.loads(r.read().decode("utf-8"))
                c.close()
                assert r.status == 200 and resp["ok"] is True
                inner = json.loads(resp["result"])
                assert inner["success"] is True

                # Verify persisted provenance has scope='project', visible ONLY to proj_a
                res_a = reader.search_keyword("Sprint2省略scope不应泄漏到global", read_context=ReadContext(project_id=proj_a))
                res_hidden = reader.search_keyword("Sprint2省略scope不应泄漏到global", read_context=ReadContext(project_id=proj_hidden))
                res_global = reader.search_keyword("Sprint2省略scope不应泄漏到global", read_context=ReadContext())
                assert any(m["memory_id"] == _PREFIX + "sprint2_scoped_mem" for m in res_a)
                assert not any(m["memory_id"] == _PREFIX + "sprint2_scoped_mem" for m in res_hidden)
                assert not any(m["memory_id"] == _PREFIX + "sprint2_scoped_mem" for m in res_global)
            finally:
                server.shutdown()

            get_crl_telemetry().reset()
            cfg = from_legacy_dict({
                "mode": "local",
                "basePath": str(tmp_path),
                "body": {"project_id": proj_a, "default_scope": "project"},
                "prefetch": {"scoped_qa_recall": True, "crl_mode": "event_driven", "crl_shadow_only": True},
                "storage": {"pg": {"host": _DSN_HOST or "127.0.0.1", "port": int(_DSN_PORT or 5432), "database": _DSN_DB}},
            })
            health = json.loads(handle_v3_health({}, effective_config=cfg, pool=pool))
            assert health["checks"]["scope"]["mode"] == "scoped"
            assert health["checks"]["scope"]["schema_ready"]["all_ready"] is True
            assert health["checks"]["crl"]["shadow_only"] is True
            assert health["checks"]["crl"]["stats"]["injected"] == 0
        finally:
            pool.shutdown()
            _cleanup(conn)


def test_review_pr_a_pg16_unscoped_observer_filter_and_handoff_background():
    from v3core import observer as obs
    from v3core import topic_v2 as tv2

    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _ensure_task_events_ddl(conn)
        _cleanup(conn)
        try:
            proj_a = _PREFIX + "proj_pra"
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            r_bg = writer.create(
                category="preference",
                title="PR-A 背景偏好",
                content="背景偏好不应算作任务已完成进展",
                memory_id=_PREFIX + "pra_bg_mem",
                provenance={"scope": "project", "project_id": proj_a},
            )
            assert r_bg.success is True

            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.qa_pairs (session_id, question, answer, source_id, scope, project_id) "
                    "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                    (
                        _PREFIX + "sess_scoped",
                        "PR-A 隔离问题",
                        "PR-A 隔离答案",
                        f"qa_sync/hermes/{_PREFIX}sess_scoped/ev1",
                        "project",
                        proj_a,
                    ),
                )
                scoped_qa_id = int(cur.fetchone()[0])
                conn.commit()

                obs_and = obs._unscoped_qa_scope_clause(cur)
                tv2_and = tv2._qa_unscoped_sql_and(cur)
                assert obs_and == tv2_and and "scope IS NULL" in obs_and
                cur.execute(f"SELECT COUNT(*) FROM public.qa_pairs WHERE id = %s {obs_and}", (scoped_qa_id,))
                assert int(cur.fetchone()[0]) == 0

            pkt = build_task_handoff_from_store(
                pool,
                task_id=_PREFIX + "pra_missing_task",
                read_context=ReadContext(project_id=proj_a),
            )
            assert pkt.verified_progress == []
            assert any(b["source_id"] == _PREFIX + "pra_bg_mem" for b in pkt.relevant_background)
            assert pkt.task_events_status == "empty"
            assert pkt.task_events_degraded is False
        finally:
            pool.shutdown()
            _cleanup(conn)


def test_m4_pg16_stale_checkpoint_invalidated_memory_and_superseded_qa(tmp_path):
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _ensure_task_events_ddl(conn)
        _cleanup(conn)
        try:
            proj_a = _PREFIX + "proj_stale_cp"
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)
            mem_id = _PREFIX + "mem_stale_src"
            r1 = writer.create(
                category="decision",
                title="将被更正的旧决策",
                content="旧端口 5432",
                memory_id=mem_id,
                provenance={"scope": "project", "project_id": proj_a, "agent_id": "hermes-1"},
            )
            assert r1.success is True
            r_cor = writer.correct(
                mem_id,
                replacement_content="新端口 55432",
                replacement_title="已更正的新决策",
                correction_reason="端口变更",
                authority="user_explicit",
                actor_agent_id="hermes-1",
                actor_project_id=proj_a,
            )
            assert r_cor["success"] is True

            # Insert a QA row and mark it superseded in public.derived_memory_invalidations
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO public.qa_pairs (session_id, question, answer, source_id, scope, project_id) "
                    "VALUES (%s, %s, %s, %s, %s, %s) RETURNING id",
                    (
                        _PREFIX + "sess_stale_qa",
                        "旧端口是多少？",
                        "旧端口 5432",
                        f"qa_sync/hermes/{_PREFIX}sess_stale_qa/ev1",
                        "project",
                        proj_a,
                    ),
                )
                superseded_qa_id = int(cur.fetchone()[0])
                cur.execute(
                    "INSERT INTO public.derived_memory_invalidations "
                    "(invalidation_id, correction_id, canonical_qa_id, derived_kind, derived_id, source_memory_id, state) "
                    "VALUES (%s, %s, %s, 'topic', %s, %s, 'stale')",
                    (
                        _PREFIX + "inv_qa_1",
                        _PREFIX + "cor_qa_1",
                        superseded_qa_id,
                        _PREFIX + "topic_unused",
                        mem_id,
                    ),
                )
                conn.commit()

            # 1. Checkpoint citing the superseded/archived memory ID must be marked stale
            sess_mem = _PREFIX + "sess_cp_mem"
            save_checkpoint(
                SessionCheckpoint(
                    checkpoint_id=_PREFIX + "cp_refs_mem",
                    session_id=sess_mem,
                    goal="依赖旧记忆的检查点目标",
                    evidence_refs=[mem_id],
                    created_at="2026-12-14T12:00:00+00:00",
                    project_id=proj_a,
                    scope="project",
                ),
                pg=pool,
                state_dir=tmp_path,
            )
            pkt_mem = build_task_handoff_from_store(
                pool,
                session_id=sess_mem,
                read_context=ReadContext(project_id=proj_a),
                state_dir=tmp_path,
            )
            assert pkt_mem.goal == ""
            assert pkt_mem.superseded_checkpoint_fields
            assert pkt_mem.superseded_checkpoint_fields[0]["reason"] == "invalidated_artifact_ref"
            assert f"memory:{mem_id}" in pkt_mem.superseded_checkpoint_fields[0]["refs"]

            # 2. Checkpoint citing the superseded canonical QA ID must be marked stale
            sess_qa = _PREFIX + "sess_cp_qa"
            save_checkpoint(
                SessionCheckpoint(
                    checkpoint_id=_PREFIX + "cp_refs_qa",
                    session_id=sess_qa,
                    goal="依赖旧QA的检查点目标",
                    evidence_refs=[f"qa_{superseded_qa_id}"],
                    created_at="2026-12-14T12:05:00+00:00",
                    project_id=proj_a,
                    scope="project",
                ),
                pg=pool,
                state_dir=tmp_path,
            )
            pkt_qa = build_task_handoff_from_store(
                pool,
                session_id=sess_qa,
                read_context=ReadContext(project_id=proj_a),
                state_dir=tmp_path,
            )
            assert pkt_qa.goal == ""
            assert pkt_qa.superseded_checkpoint_fields
            assert pkt_qa.superseded_checkpoint_fields[0]["reason"] == "invalidated_artifact_ref"
            assert f"qa:{superseded_qa_id}" in pkt_qa.superseded_checkpoint_fields[0]["refs"]
        finally:
            pool.shutdown()
            _cleanup(conn)


def test_m4_pg16_scoped_handoff_not_evicted_by_60_other_project_memories():
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _ensure_task_events_ddl(conn)
        _cleanup(conn)
        try:
            proj_a = _PREFIX + "proj_evict_a"
            proj_b = _PREFIX + "proj_evict_b"
            mem_a_id = _PREFIX + "mem_proj_a_keep"
            writer = ActiveMemoryWriter(pool=pool, embed_cfg=None)

            r_a = writer.create(
                category="decision",
                title="Project A 关键背景记忆",
                content="Project A 记忆不应被 Project B 挤出前 50 条",
                memory_id=mem_a_id,
                provenance={"scope": "project", "project_id": proj_a},
            )
            assert r_a.success is True

            # Insert 60 strictly newer explicit memories in Project B
            with conn.cursor() as cur:
                for idx in range(60):
                    cur.execute(
                        "INSERT INTO public.explicit_memories "
                        "(memory_id, category, title, content, provenance, status, created_at, updated_at) "
                        "VALUES (%s, 'fact', %s, %s, %s::jsonb, 'active', "
                        "        NOW() + make_interval(secs => %s), NOW() + make_interval(secs => %s))",
                        (
                            f"{_PREFIX}mem_proj_b_{idx:02d}",
                            f"Project B update {idx}",
                            f"Project B newer content {idx}",
                            json.dumps({"scope": "project", "project_id": proj_b}),
                            idx + 10,
                            idx + 10,
                        ),
                    )
                conn.commit()

            pkt = build_task_handoff_from_store(
                pool,
                task_id=_PREFIX + "task_evict_check",
                read_context=ReadContext(project_id=proj_a),
            )
            bg_ids = {item["source_id"] for item in pkt.relevant_background}
            assert mem_a_id in bg_ids
            assert not any(mid.startswith(f"{_PREFIX}mem_proj_b_") for mid in bg_ids)
        finally:
            pool.shutdown()
            _cleanup(conn)
