# -*- coding: utf-8 -*-
"""Isolated PostgreSQL + pgvector acceptance tests for M1-1 evidence resolver."""
from __future__ import annotations

import json
import os
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import pytest

_TEST_DSN = os.environ.get("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", "").strip()
if not _TEST_DSN:
    pytest.skip(
        "HIPPOCAMPUS_TOPIC_V2_TEST_DSN not set — opt-in isolated-PG M1 acceptance skipped",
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

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import psycopg2  # noqa: E402
from scripts import m1_provenance_audit as m1_audit  # noqa: E402
from v3core import evidence_resolver as er  # noqa: E402

_PREFIX = "m1prov_"


def _resolve_real_connect():
    try:
        from psycopg2._psycopg import connect as _real_connect  # type: ignore

        return _real_connect
    except Exception:
        pass
    try:
        from psycopg2._psycopg import _connect as _real_connect  # type: ignore

        return _real_connect
    except Exception:
        pass
    return psycopg2.connect


_REAL_CONNECT = _resolve_real_connect()


def _cleanup(conn) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM public.yin_topic_revisions WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.yin_paragraphs WHERE yin_version LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.yin WHERE version LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.observation_notes WHERE version LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claim_evidence WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claims WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_entries WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.topics WHERE topic_id LIKE %s", (_PREFIX + "%",))
        cur.execute(
            "DELETE FROM public.derived_memory_invalidations WHERE invalidation_id LIKE %s",
            (_PREFIX + "%",),
        )
        cur.execute(
            "DELETE FROM public.memory_relations WHERE relation_id LIKE %s",
            (_PREFIX + "%",),
        )
        cur.execute(
            "DELETE FROM public.explicit_memories WHERE memory_id LIKE %s",
            (_PREFIX + "%",),
        )
        cur.execute(
            "DELETE FROM public.assistant_deliveries WHERE source_id LIKE %s",
            ("delivery/pi/" + _PREFIX + "%",),
        )
        cur.execute("DELETE FROM public.qa_pairs WHERE session_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.conversation_stream WHERE session_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.session_checkpoints WHERE checkpoint_id LIKE %s", (_PREFIX + "%",))
    conn.commit()


def test_pg_m1_batch_resolver_and_readonly_audit(monkeypatch):
    now = datetime(2026, 12, 13, 2, 0, tzinfo=timezone.utc)
    secret_marker = "SECRET_PLAINTEXT_MUST_NOT_LEAK"
    monkeypatch.setattr(m1_audit.psycopg2, "connect", _REAL_CONNECT)
    with closing(_REAL_CONNECT(_TEST_DSN)) as conn:
        _cleanup(conn)
        try:
            with conn.cursor() as cur:
                # 1. conversation_stream: canonical pi user+asst, canonical dsh collision, legacy host
                cur.execute(
                    """
                    INSERT INTO public.conversation_stream
                        (session_id, role, content, host, event_id, host_turn_id, session_source, timestamp)
                    VALUES (%s, 'user', %s, 'pi', 'ev_u1', 't1', 'tui', %s)
                    RETURNING id
                    """,
                    (_PREFIX + "s1", f"{secret_marker} u1", now),
                )
                s_u1 = int(cur.fetchone()[0])

                cur.execute(
                    """
                    INSERT INTO public.conversation_stream
                        (session_id, role, content, host, event_id, host_turn_id, session_source, timestamp)
                    VALUES (%s, 'assistant', %s, 'pi', 'ev_a1', 't1', 'tui', %s)
                    """,
                    (_PREFIX + "s1", f"{secret_marker} a1", now),
                )
                cur.execute(
                    """
                    INSERT INTO public.conversation_stream
                        (session_id, role, content, host, event_id, timestamp)
                    VALUES (%s, 'host_event:ASYNC_BOUNDARY', '', 'pi', 'ev_b1', %s)
                    """,
                    (_PREFIX + "s1", now),
                )
                cur.execute(
                    """
                    INSERT INTO public.conversation_stream
                        (session_id, role, content, host, event_id, timestamp)
                    VALUES (%s, 'assistant', %s, 'pi', 'ev_d1', %s)
                    """,
                    (_PREFIX + "s1", f"{secret_marker} d1", now),
                )
                # Cross-host session_id collision (dsh vs pi on same session_id)
                cur.execute(
                    """
                    INSERT INTO public.conversation_stream
                        (session_id, role, content, host, event_id, session_source, timestamp)
                    VALUES (%s, 'user', %s, 'dsh', 'ev_u_dsh', 'desktop', %s)
                    """,
                    (_PREFIX + "s1", f"{secret_marker} dsh", now),
                )
                # Legacy host row
                cur.execute(
                    """
                    INSERT INTO public.conversation_stream
                        (session_id, role, content, host, event_id, timestamp)
                    VALUES (%s, 'user', %s, 'legacy', 'ev_leg', %s)
                    """,
                    (_PREFIX + "s2", f"{secret_marker} leg", now),
                )
                # Canonical user row shared by both qa_sync and qa_import (ambiguous dual-QA)
                cur.execute(
                    """
                    INSERT INTO public.conversation_stream
                        (session_id, role, content, host, event_id, session_source, timestamp)
                    VALUES (%s, 'user', %s, 'pi', 'ev_u_amb', 'tui', %s)
                    """,
                    (_PREFIX + "s1", f"{secret_marker} amb", now),
                )

                # 2. qa_pairs: canonical sync (with merged_event_ids), canonical import, legacy unmapped, dual-QA ambiguous
                cur.execute(
                    """
                    INSERT INTO public.qa_pairs
                        (source_id, session_id, turn_id, question, answer, merged_event_ids, timestamp)
                    VALUES (%s, %s, 1, %s, %s, %s::jsonb, %s)
                    RETURNING id
                    """,
                    (
                        f"qa_sync/pi/{_PREFIX}s1/ev_u1",
                        _PREFIX + "s1",
                        f"{secret_marker} u1",
                        "ans1",
                        json.dumps(["ev_a1"]),
                        now,
                    ),
                )
                qa_sync_id = int(cur.fetchone()[0])

                cur.execute(
                    """
                    INSERT INTO public.qa_pairs
                        (source_id, session_id, turn_id, question, answer, timestamp)
                    VALUES (%s, %s, 1, %s, 'ans_dsh', %s)
                    RETURNING id
                    """,
                    (f"qa_import/dsh/{_PREFIX}s1/ev_u_dsh", _PREFIX + "s1", "q_dsh", now),
                )
                qa_import_id = int(cur.fetchone()[0])

                cur.execute(
                    """
                    INSERT INTO public.qa_pairs
                        (source_id, session_id, turn_id, question, answer, timestamp)
                    VALUES (%s, %s, 1, 'q_leg', 'ans_leg', %s)
                    RETURNING id
                    """,
                    (f"qa_sync/{_PREFIX}s2/1/ev_leg", _PREFIX + "s2", now),
                )
                qa_leg_id = int(cur.fetchone()[0])

                cur.execute(
                    """
                    INSERT INTO public.qa_pairs
                        (source_id, session_id, turn_id, question, answer, timestamp)
                    VALUES (%s, %s, 1, 'q_amb_sync', 'ans_amb', %s)
                    RETURNING id
                    """,
                    (f"qa_sync/pi/{_PREFIX}s1/ev_u_amb", _PREFIX + "s1", now),
                )
                qa_amb_sync_id = int(cur.fetchone()[0])

                cur.execute(
                    """
                    INSERT INTO public.qa_pairs
                        (source_id, session_id, turn_id, question, answer, timestamp)
                    VALUES (%s, %s, 1, 'q_amb_imp', 'ans_amb', %s)
                    RETURNING id
                    """,
                    (f"qa_import/pi/{_PREFIX}s1/ev_u_amb", _PREFIX + "s1", now),
                )
                qa_amb_imp_id = int(cur.fetchone()[0])

                # 3. assistant_deliveries: one fully verified, one partial
                deliv_ok = f"delivery/pi/{_PREFIX}s1/ev_b1"
                deliv_partial = f"delivery/pi/{_PREFIX}s1/ev_b_missing"
                cur.execute(
                    """
                    INSERT INTO public.assistant_deliveries
                        (source_id, host, session_id, trigger_event_id, trigger_kind, content, event_ids)
                    VALUES
                        (%s, 'pi', %s, 'ev_b1', 'ASYNC_BOUNDARY', %s, '["ev_d1"]'::jsonb),
                        (%s, 'pi', %s, 'ev_b_missing', 'ASYNC_BOUNDARY', %s, '["ev_d1","ev_missing"]'::jsonb)
                    """,
                    (
                        deliv_ok,
                        _PREFIX + "s1",
                        secret_marker,
                        deliv_partial,
                        _PREFIX + "s1",
                        secret_marker,
                    ),
                )

                # 4. explicit_memories: verified project, legacy unscoped, legacy correction, invalid, conflict
                cur.execute(
                    """
                    INSERT INTO public.explicit_memories (memory_id, category, title, content, provenance)
                    VALUES
                        (%s, 'fact', 't', %s, %s::jsonb),
                        (%s, 'fact', 't', %s, %s::jsonb),
                        (%s, 'fact', 't', %s, %s::jsonb),
                        (%s, 'fact', 't', %s, %s::jsonb),
                        (%s, 'fact', 't', %s, %s::jsonb)
                    """,
                    (
                        _PREFIX + "mem_proj",
                        secret_marker,
                        json.dumps({"scope": "project", "project_id": "proj-1", "source_qa_id": str(qa_sync_id)}),
                        _PREFIX + "mem_leg",
                        secret_marker,
                        json.dumps({"host": "pi"}),
                        _PREFIX + "mem_lcorr",
                        secret_marker,
                        json.dumps({"corrected_from": _PREFIX + "mem_leg"}),
                        _PREFIX + "mem_inv",
                        secret_marker,
                        json.dumps({"scope": "project"}),
                        _PREFIX + "mem_conf",
                        secret_marker,
                        json.dumps(
                            {
                                "scope": "global",
                                "source_conversation_stream_id": str(s_u1),
                                "source_qa_id": str(qa_import_id),
                            }
                        ),
                    ),
                )

                # 5. topics, topic_claims, topic_claim_evidence
                cur.execute(
                    """
                    INSERT INTO public.topics (topic_id, title, body, status)
                    VALUES (%s, 'T1', %s, 'active'), (%s, 'T2', %s, 'active')
                    """,
                    (_PREFIX + "t1", secret_marker, _PREFIX + "t2", secret_marker),
                )
                cur.execute(
                    """
                    INSERT INTO public.topic_claims (claim_id, topic_id, claim_text, kind, status)
                    VALUES
                        (%s, %s, %s, 'fact', 'active'),
                        (%s, %s, %s, 'legacy_seed', 'active'),
                        (%s, %s, %s, 'fact', 'active')
                    """,
                    (
                        _PREFIX + "c_ok",
                        _PREFIX + "t1",
                        secret_marker,
                        _PREFIX + "c_seed",
                        _PREFIX + "t1",
                        secret_marker,
                        _PREFIX + "c_dang",
                        _PREFIX + "t2",
                        secret_marker,
                    ),
                )
                cur.execute(
                    """
                    INSERT INTO public.topic_claim_evidence (claim_id, topic_id, qa_id, relation)
                    VALUES (%s, %s, %s, 'supports'), (%s, %s, -999999, 'supports')
                    """,
                    (_PREFIX + "c_ok", _PREFIX + "t1", qa_sync_id, _PREFIX + "c_dang", _PREFIX + "t2"),
                )

                # 6. observation_notes
                cur.execute(
                    """
                    INSERT INTO public.observation_notes (version, content, source_qa_range)
                    VALUES (%s, %s, int8range(%s, %s, '[]'))
                    RETURNING id
                    """,
                    (_PREFIX + "n1", secret_marker, qa_sync_id, qa_sync_id + 1),
                )
                note_id = int(cur.fetchone()[0])

                # 7. yin_topic_revisions + yin_paragraphs
                cur.execute(
                    """
                    INSERT INTO public.yin_topic_revisions
                        (topic_id, claim_id, revision_kind, fingerprint, qa_ids)
                    VALUES (%s, %s, 'active', 'fp1', %s)
                    RETURNING revision_id
                    """,
                    (_PREFIX + "t1", _PREFIX + "c_ok", [qa_sync_id]),
                )
                rev_id = int(cur.fetchone()[0])
                cur.execute(
                    """
                    INSERT INTO public.yin_paragraphs (yin_version, section, content)
                    VALUES (%s, '怎么判断', %s), (%s, '怎么判断', %s)
                    RETURNING id
                    """,
                    (
                        _PREFIX + "y1",
                        f"- {secret_marker}【依据:R{rev_id}】",
                        _PREFIX + "y1",
                        f"- {secret_marker} unmarked",
                    ),
                )
                yp_cited = int(cur.fetchone()[0])
                cur.execute(
                    "SELECT id FROM public.yin_paragraphs WHERE yin_version = %s ORDER BY id DESC LIMIT 1",
                    (_PREFIX + "y1",),
                )
                yp_unmarked = int(cur.fetchone()[0])

                # 8. session_checkpoints
                cur.execute(
                    """
                    INSERT INTO public.session_checkpoints
                        (checkpoint_id, session_id, scope, project_id)
                    VALUES (%s, %s, 'project', 'proj-1')
                    """,
                    (_PREFIX + "cp1", _PREFIX + "s1"),
                )
            conn.commit()

            with conn.cursor() as cur:
                resolved = er.resolve_batch(
                    cur,
                    [
                        f"qa_{qa_sync_id}",
                        f"qa_{qa_import_id}",
                        f"qa_{qa_leg_id}",
                        f"qa_{qa_amb_sync_id}",
                        f"qa_{qa_amb_imp_id}",
                        deliv_ok,
                        deliv_partial,
                        ("explicit_memory", _PREFIX + "mem_proj"),
                        ("explicit_memory", _PREFIX + "mem_lcorr"),
                        ("explicit_memory", _PREFIX + "mem_inv"),
                        ("explicit_memory", _PREFIX + "mem_conf"),
                        ("claim", _PREFIX + "c_ok"),
                        ("claim", _PREFIX + "c_seed"),
                        ("claim", _PREFIX + "c_dang"),
                        f"note:{note_id}",
                        f"yin_paragraph:{yp_cited}",
                        f"yin_paragraph:{yp_unmarked}",
                    ],
                )
            by_id = {(r.artifact_kind, r.artifact_id): r for r in resolved}
            assert by_id[("qa", str(qa_sync_id))].source_status == er.RESOLVE_OK
            assert {"user", "assistant"} <= set(by_id[("qa", str(qa_sync_id))].roles)
            assert by_id[("qa", str(qa_import_id))].source_status == er.RESOLVE_OK
            assert by_id[("qa", str(qa_leg_id))].source_status == er.SOURCE_NOT_MAPPED
            assert by_id[("qa", str(qa_amb_sync_id))].source_status == er.SOURCE_AMBIGUOUS
            assert by_id[("qa", str(qa_amb_imp_id))].source_status == er.SOURCE_AMBIGUOUS
            assert by_id[("assistant_delivery", deliv_ok)].source_status == er.RESOLVE_OK
            assert by_id[("assistant_delivery", deliv_partial)].source_status == er.RESOLVE_PARTIAL
            assert by_id[("explicit_memory", _PREFIX + "mem_proj")].scoped_read_allowed is True
            assert by_id[("explicit_memory", _PREFIX + "mem_proj")].egress_allowed is False
            assert by_id[("explicit_memory", _PREFIX + "mem_lcorr")].scoped_read_allowed is False
            assert by_id[("explicit_memory", _PREFIX + "mem_inv")].scoped_read_allowed is False
            assert by_id[("explicit_memory", _PREFIX + "mem_conf")].source_status == er.SOURCE_IDENTITY_CONFLICT
            assert by_id[("explicit_memory", _PREFIX + "mem_conf")].scoped_read_allowed is False
            assert by_id[("explicit_memory", _PREFIX + "mem_conf")].egress_allowed is False
            assert by_id[("topic_claim", _PREFIX + "c_ok")].source_status == er.RESOLVE_OK
            assert by_id[("topic_claim", _PREFIX + "c_seed")].source_status == er.NO_SOURCE
            assert by_id[("topic_claim", _PREFIX + "c_dang")].source_status == er.SOURCE_NOT_MAPPED
            assert by_id[("observation_note", str(note_id))].source_status == er.RESOLVE_PARTIAL
            assert by_id[("yin_paragraph", str(yp_cited))].source_status == er.RESOLVE_OK
            assert by_id[("yin_paragraph", str(yp_unmarked))].source_status == er.NO_SOURCE

            report = m1_audit.audit(_TEST_DSN)
            dumped = json.dumps(report, sort_keys=True)
            assert secret_marker not in dumped
            assert _PREFIX not in dumped
            assert report["materials"]["conversation_stream"]["cross_host_session_id_collisions"] >= 1
            assert report["materials"]["qa_pairs"]["stream_resolution"]["resolvable"] >= 2
            assert report["materials"]["qa_pairs"]["stream_resolution"]["ambiguous"] >= 2
            assert report["materials"]["explicit_memories"]["scope_attribution"]["verified"] >= 1
            assert report["materials"]["explicit_memories"]["source_resolution"]["source_identity_conflict"] >= 1
            assert report["materials"]["topic_claims"]["with_dangling_qa"] >= 1
        finally:
            _cleanup(conn)


def test_m1_live_hermes_sync_resolves_qa_and_topic_evidence_on_pg16(tmp_path, monkeypatch):
    from v3core import V3Core, evidence_resolver as er, topic_evidence as te
    from v3core.ingest import LiveBuffer
    from v3core.pg_pool import PgPool
    from v3core.pg_store import PgEmbedStore

    cfg = {"basePath": str(tmp_path)}
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), min_connections=1, max_connections=2)
    store = PgEmbedStore(cfg, pool=pool)
    core = V3Core(effective_config=cfg, pg_pool=pool)
    core._pg = store
    buf = LiveBuffer(pg=store, config=cfg)
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf

    sess = _PREFIX + "live_hermes_s1"
    with closing(_REAL_CONNECT(_TEST_DSN)) as conn:
        _cleanup(conn)
        try:
            r1 = core.sync_turn(
                sess,
                [
                    {"id": _PREFIX + "u1", "role": "user", "content": "我在用 PostgreSQL 16", "turn_id": "t1", "session_source": "feishu"},
                    {"id": _PREFIX + "a1", "role": "assistant", "content": "收到，记下了", "turn_id": "t1", "session_source": "feishu"},
                ],
                host="hermes",
            )
            assert r1["ok"] is True and r1["accepted"] == [_PREFIX + "u1", _PREFIX + "a1"]
            if core._qa_flush_timer is not None:
                core._qa_flush_timer.cancel()
            drained = []
            while not buf._q.empty():
                drained.append(buf._q.get_nowait())
            buf._flush(items=drained)
            pend = core._get_context_pending(core.get_session_context(sess), "hermes")
            assert pend is not None
            core._flush_pending_qa(sess, pend)

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT host, session_source FROM public.conversation_stream WHERE session_id=%s ORDER BY id",
                    (sess,),
                )
                cs_rows = cur.fetchall()
                assert cs_rows == [("hermes", "feishu"), ("hermes", "feishu")]

                cur.execute(
                    "SELECT id, source_id, merged_event_ids FROM public.qa_pairs WHERE session_id=%s",
                    (sess,),
                )
                qa_id, qa_source_id, merged_ids = cur.fetchone()
                assert qa_source_id == f"qa_sync/hermes/{sess}/{_PREFIX}u1"
                assert merged_ids == [_PREFIX + "a1"]

                cur.execute(
                    "INSERT INTO public.topics (topic_id, title, status) VALUES (%s, %s, 'active')",
                    (_PREFIX + "live_topic", "PG16"),
                )
                cur.execute(
                    "INSERT INTO public.topic_claims (claim_id, topic_id, claim_text, kind, status, replaced_by_claim_id) "
                    "VALUES (%s, %s, %s, 'fact', 'active', '')",
                    (_PREFIX + "live_claim", _PREFIX + "live_topic", "我在用 PostgreSQL 16"),
                )
                cur.execute(
                    "INSERT INTO public.topic_claim_evidence (topic_id, claim_id, qa_id, relation) VALUES (%s, %s, %s, 'supports')",
                    (_PREFIX + "live_topic", _PREFIX + "live_claim", qa_id),
                )
            conn.commit()

            with conn.cursor() as cur:
                resolved = er.resolve_batch(cur, [f"qa_{qa_id}", ("claim", _PREFIX + "live_claim")])
                by_id = {(r.artifact_kind, r.artifact_id): r for r in resolved}
                assert by_id[("qa", str(qa_id))].source_status == er.RESOLVE_OK
                assert set(by_id[("qa", str(qa_id))].roles) == {"user", "assistant"}
                assert by_id[("qa", str(qa_id))].sources[0].session_source == "feishu"
                assert by_id[("topic_claim", _PREFIX + "live_claim")].source_status == er.RESOLVE_OK

                stmts = te.user_statements(cur, [_PREFIX + "live_topic"])
                assert (_PREFIX + "live_topic", _PREFIX + "live_claim") in stmts
        finally:
            if core._qa_flush_timer is not None:
                core._qa_flush_timer.cancel()
            buf.shutdown(timeout=0.2)
            pool.shutdown()
            _cleanup(conn)


def test_m1_pg16_full_isolation_matrix(tmp_path, monkeypatch):
    """End-to-end PG16 isolation matrix: scoped writes, cross-process conflict,
    opt-in scoped QA recall, unscoped leak prevention, and global consolidation guard.
    """
    from v3core import V3Core, evidence_resolver as er, recall_pool
    from v3core.ingest import LiveBuffer
    from v3core.memory_scope import ReadContext, has_table_scope_columns, qa_scope_sql_filter
    from v3core.pg_pool import PgPool
    from v3core.pg_store import AttributionConflictError, PgEmbedStore

    base_a = tmp_path / "a"
    base_b = tmp_path / "b"
    cfg_a = {"basePath": str(base_a), "body": {"project_id": _PREFIX + "pa", "agent_id": _PREFIX + "aa", "host": "pi"}}
    cfg_b = {"basePath": str(base_b), "body": {"project_id": _PREFIX + "pb", "agent_id": _PREFIX + "ab", "host": "pi"}}

    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), min_connections=1, max_connections=2)
    store = PgEmbedStore(cfg_a, pool=pool)
    core_a = V3Core(effective_config=cfg_a, pg_pool=pool)
    core_b = V3Core(effective_config=cfg_b, pg_pool=pool)
    core_a._pg = store
    core_b._pg = store
    buf_a = LiveBuffer(pg=store, config=cfg_a)
    buf_b = LiveBuffer(pg=store, config=cfg_b)
    monkeypatch.setattr(buf_a, "_start_writer", lambda: None)
    monkeypatch.setattr(buf_b, "_start_writer", lambda: None)
    core_a._live_buffer = buf_a
    core_b._live_buffer = buf_b

    sess_shared = _PREFIX + "iso_s1"
    sess_priv = _PREFIX + "iso_s_priv"
    with closing(_REAL_CONNECT(_TEST_DSN)) as conn:
        _cleanup(conn)
        try:
            # 1. Scoped writes into proj-a and proj-b (plus legacy NULL QA & global QA)
            ra = core_a.sync_turn(
                sess_shared,
                [
                    {"id": _PREFIX + "u_pa", "role": "user", "content": "shared_kw alpha_secret", "turn_id": "1"},
                    {"id": _PREFIX + "a_pa", "role": "assistant", "content": "alpha_reply", "turn_id": "1"},
                ],
                host="pi",
            )
            assert ra["ok"] is True and ra["accepted"] == [_PREFIX + "u_pa", _PREFIX + "a_pa"]
            buf_a._flush(items=[buf_a._q.get_nowait(), buf_a._q.get_nowait()])
            pa_pend = core_a._get_context_pending(core_a.get_session_context(sess_shared), "pi")
            core_a._flush_pending_qa(sess_shared, pa_pend)

            # Same-project replay -> duplicate
            ra_dup = core_a.sync_turn(
                sess_shared,
                [{"id": _PREFIX + "u_pa", "role": "user", "content": "shared_kw alpha_secret", "turn_id": "1"}],
                host="pi",
            )
            assert ra_dup["duplicate"] == [_PREFIX + "u_pa"]

            # Cross-process conflict: core_b (separate tmp_path) reuses (pi, sess_shared, u_pa) with proj-b -> conflict!
            rb_conf = core_b.sync_turn(
                sess_shared,
                [{"id": _PREFIX + "u_pa", "role": "user", "content": "shared_kw alpha_secret", "turn_id": "1"}],
                host="pi",
            )
            assert rb_conf["ok"] is False and rb_conf["conflict"] == [_PREFIX + "u_pa"]
            with pytest.raises(AttributionConflictError):
                store.insert_message(
                    f"live/{sess_shared}/{_PREFIX}u_pa", "shared_kw alpha_secret",
                    metadata={
                        "session_id": sess_shared, "role": "user", "host": "pi",
                        "event_id": _PREFIX + "u_pa", "_trusted_attribution": True,
                        "scope": "project", "project_id": _PREFIX + "pb",
                    },
                )

            # Cross-host same session_id & event_id -> isolated (dsh vs pi)
            rb_dsh = core_b.sync_turn(
                sess_shared,
                [
                    {"id": _PREFIX + "u_pa", "role": "user", "content": "shared_kw beta_secret", "turn_id": "1"},
                    {"id": _PREFIX + "a_pb", "role": "assistant", "content": "beta_reply", "turn_id": "1"},
                ],
                host="dsh",
            )
            assert rb_dsh["ok"] is True and rb_dsh["accepted"] == [_PREFIX + "u_pa", _PREFIX + "a_pb"]
            buf_b._flush(items=[buf_b._q.get_nowait(), buf_b._q.get_nowait()])
            pb_pend = core_b._get_context_pending(core_b.get_session_context(sess_shared), "dsh")
            core_b._flush_pending_qa(sess_shared, pb_pend)

            # Session-scoped row + legacy NULL-scope row + global QA row
            with conn.cursor() as cur:
                assert has_table_scope_columns(cur, "qa_pairs") is True
                assert has_table_scope_columns(cur, "conversation_stream") is True
                cur.execute(
                    "INSERT INTO public.qa_pairs (source_id, session_id, question, answer, scope) "
                    "VALUES (%s, %s, 'shared_kw global_fact', 'global_ans', 'global') RETURNING id",
                    (f"qa_sync/pi/{sess_priv}/{_PREFIX}g1", sess_priv),
                )
                qa_global = int(cur.fetchone()[0])
                cur.execute(
                    "INSERT INTO public.qa_pairs (source_id, session_id, question, answer) "
                    "VALUES (%s, %s, 'shared_kw legacy_null_fact', 'legacy_ans') RETURNING id",
                    (f"qa_sync/pi/{sess_priv}/{_PREFIX}leg1", sess_priv),
                )
                qa_legacy = int(cur.fetchone()[0])
                cur.execute(
                    "INSERT INTO public.qa_pairs (source_id, session_id, question, answer, scope) "
                    "VALUES (%s, %s, 'shared_kw session_only_fact', 'sess_ans', 'session') RETURNING id",
                    (f"qa_sync/pi/{sess_priv}/{_PREFIX}sess1", sess_priv),
                )
                qa_sess = int(cur.fetchone()[0])
            conn.commit()

            # 2. Unscoped recall sees ONLY legacy NULL + global, never proj-a/proj-b/session
            unscoped_hits, _ = recall_pool.recall_pool(
                "shared_kw", limit=20, pg=store,
                config={"basePath": str(base_a), "prefetch": {"include_topic": False, "include_yin": False, "include_notes": False, "include_message_vector": False}},
                include_topic=False, include_yin=False, include_notes=False, include_message_vector=False,
                include_card_vector=False,
            )
            unscoped_contents = "\n".join(h.content for h in unscoped_hits)
            assert "legacy_null_fact" in unscoped_contents
            assert "global_fact" in unscoped_contents
            assert "alpha_secret" not in unscoped_contents
            assert "beta_secret" not in unscoped_contents
            assert "session_only_fact" not in unscoped_contents

            # 3. Scoped recall default (scoped_qa_recall=False) -> no QA hits
            r_pa = ReadContext(project_id=_PREFIX + "pa", agent_id=_PREFIX + "aa", session_id=sess_shared)
            scoped_off, _ = recall_pool.recall_pool(
                "shared_kw", limit=20, pg=store,
                config={"basePath": str(base_a), "body": cfg_a["body"], "prefetch": {"scoped_qa_recall": False}},
                read_context=r_pa, include_card_vector=False,
            )
            assert all(h.kind != "qa" for h in scoped_off)

            # 4. Opt-in scoped_qa_recall=True -> sees ONLY proj-a + global (not proj-b, not legacy NULL, not other session)
            scoped_on, _ = recall_pool.recall_pool(
                "shared_kw", limit=20, pg=store,
                config={"basePath": str(base_a), "body": cfg_a["body"], "prefetch": {"scoped_qa_recall": True}},
                read_context=r_pa, include_card_vector=False,
            )
            scoped_contents = "\n".join(h.content for h in scoped_on)
            assert "alpha_secret" in scoped_contents
            assert "global_fact" in scoped_contents
            assert "beta_secret" not in scoped_contents
            assert "legacy_null_fact" not in scoped_contents
            assert "session_only_fact" not in scoped_contents

            # 5. Session overlap: reader in sess_priv sees session_only_fact
            r_priv = ReadContext(project_id=_PREFIX + "pa", agent_id=_PREFIX + "aa", session_id=sess_priv)
            priv_hits, _ = recall_pool.recall_pool(
                "shared_kw", limit=20, pg=store,
                config={"basePath": str(base_a), "body": cfg_a["body"], "prefetch": {"scoped_qa_recall": True}},
                read_context=r_priv, include_card_vector=False,
            )
            assert "session_only_fact" in "\n".join(h.content for h in priv_hits)

            # 6. Evidence resolver verifies proj-a QA & flags stream/QA mismatch
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM public.qa_pairs WHERE session_id=%s AND source_id LIKE 'qa_sync/pi/%%'", (sess_shared,))
                qa_pa_id = int(cur.fetchone()[0])
                res_ok = er.resolve_batch(cur, [f"qa_{qa_pa_id}", f"qa_{qa_legacy}"])
                by_id = {(r.artifact_kind, r.artifact_id): r for r in res_ok}
                assert by_id[("qa", str(qa_pa_id))].scoped_read_allowed is True
                assert by_id[("qa", str(qa_pa_id))].egress_allowed is False
                assert by_id[("qa", str(qa_legacy))].scope.status == er.SCOPE_MISSING
                assert by_id[("qa", str(qa_legacy))].scoped_read_allowed is False

                # Global consolidation SQL filter excludes proj-a/proj-b
                g_sql, _ = qa_scope_sql_filter(None)
                cur.execute(f"SELECT id FROM public.qa_pairs WHERE id IN (%s, %s, %s) AND {g_sql}", (qa_pa_id, qa_global, qa_legacy))
                kept_ids = {int(r[0]) for r in cur.fetchall()}
                assert kept_ids == {qa_global, qa_legacy}
        finally:
            for c in (core_a, core_b):
                if c._qa_flush_timer is not None:
                    c._qa_flush_timer.cancel()
            buf_a.shutdown(timeout=0.2)
            buf_b.shutdown(timeout=0.2)
            pool.shutdown()
            _cleanup(conn)

