"""Isolated PostgreSQL 16 integration tests for 4.23.4/4.23.6 fb:assistant dedupe."""
from __future__ import annotations

import hashlib
import os
import uuid

import psycopg2
import pytest

from _pg_dsn import parse_pg_dsn as _parse_dsn, resolve_pg_test_dsn

_REAL_CONNECT = psycopg2.connect
_TEST_DSN, _DSN_SOURCE, _DSN_REJECTION, _ = resolve_pg_test_dsn("HIPPOCAMPUS_TOPIC_V2_TEST_DSN")
pytestmark = [
    pytest.mark.pg_integration,
    pytest.mark.skipif(
        not _TEST_DSN or bool(_DSN_REJECTION),
        reason=_DSN_REJECTION or "HIPPOCAMPUS_TOPIC_V2_TEST_DSN (or HIPPOCAMPUS_CI_PG_DSN) not set",
    ),
]


def _pg_cfg() -> dict:
    parts = _parse_dsn(_TEST_DSN)
    return {
        "storage": {
            "pg": {
                "host": parts.get("host", "127.0.0.1"),
                "port": int(parts.get("port") or 5432),
                "database": parts.get("dbname", parts.get("database", "")),
                "user": parts.get("user", "postgres"),
                "password": parts.get("password", ""),
            }
        }
    }


def test_pg16_has_reliable_assistant_content_and_promote_fallback_event_id():
    from v3core.pg_pool import PgPool
    from v3core.pg_store import PgEmbedStore

    sid = f"test-fb-pg16-{uuid.uuid4().hex[:10]}"
    cfg = _pg_cfg()
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    pg = PgEmbedStore(cfg, pool=pool)
    try:
        # 1. Insert U0 (1211551), A0 (1211561, "prior reply"), U1 (1211562, no reply yet)
        assert pg.insert_message(
            f"live/{sid}/1211551",
            "Q0",
            metadata={"session_id": sid, "role": "user", "host": "hermes", "event_id": "1211551"},
        )
        assert pg.insert_message(
            f"live/{sid}/1211561",
            "prior reply\n",
            metadata={"session_id": sid, "role": "assistant", "host": "hermes", "event_id": "1211561"},
        )
        assert pg.insert_message(
            f"live/{sid}/1211562",
            "Q1",
            metadata={"session_id": sid, "role": "user", "host": "hermes", "event_id": "1211562"},
        )

        # Anchor U0 matches
        assert pg.has_reliable_assistant_content(
            sid, "prior reply", host="hermes", anchor_user_event_id="1211551"
        ) is True
        # Fallback to anchor_user_content when anchor_user_event_id drifted/absent
        assert pg.has_reliable_assistant_content(
            sid, "prior reply", host="hermes", anchor_user_content="Q0"
        ) is True
        # Empty anchor (e.g. post-restart leading fb row) matches recent reliable rows
        assert pg.has_reliable_assistant_content(
            sid, "prior reply", host="hermes"
        ) is True
        # Brand new user turn U1 (1211562) has NO reliable reply yet -> MUST return False!
        assert pg.has_reliable_assistant_content(
            sid, "prior reply", host="hermes", anchor_user_event_id="1211562", anchor_user_content="Q1"
        ) is False

        # 2. Reverse-order promotion on PG16: fb row under U1(1211562) promoted to 1211570
        fb_eid = f"fb:assistant|{hashlib.sha256(b'OK').hexdigest()}"
        assert pg.insert_message(
            f"live/{sid}/{fb_eid}",
            "OK",
            metadata={"session_id": sid, "role": "assistant", "host": "hermes", "event_id": fb_eid},
        )
        # Also insert a separate turn U2(1211571) + same fb_eid ("OK")? event_id is unique per (host,sid,event_id),
        # so test wrong anchor U2(1211571) does NOT promote U1's fb row!
        assert pg.insert_message(
            f"live/{sid}/1211571",
            "Q2",
            metadata={"session_id": sid, "role": "user", "host": "hermes", "event_id": "1211571"},
        )
        assert pg.promote_fallback_event_id(
            sid, fb_eid, "1211570", host="hermes", anchor_user_event_id="1211571"
        ) is False

        # Correct anchor U1(1211562) promotes in-place and is idempotent on retry
        assert pg.promote_fallback_event_id(
            sid, fb_eid, "1211570", host="hermes", anchor_user_event_id="1211562"
        ) is True
        assert pg.promote_fallback_event_id(
            sid, fb_eid, "1211570", host="hermes", anchor_user_event_id="1211562"
        ) is False

        with pg.lease(timeout=5.0) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT event_id, content FROM public.conversation_stream "
                    "WHERE session_id = %s AND host = 'hermes' AND role = 'assistant' ORDER BY id",
                    (sid,),
                )
                rows = cur.fetchall()
        assert rows == [("1211561", "prior reply\n"), ("1211570", "OK")]
    finally:
        try:
            with pg.lease(timeout=5.0) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM public.conversation_stream WHERE session_id = %s", (sid,))
                conn.commit()
        except Exception:
            pass
        pg.close()
        pool.shutdown()


def test_pg16_has_reliable_user_message():
    from datetime import datetime, timedelta, timezone
    from v3core.pg_pool import PgPool
    from v3core.pg_store import PgEmbedStore

    sid = f"test-ts-user-pg16-{uuid.uuid4().hex[:10]}"
    cfg = _pg_cfg()
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    pg = PgEmbedStore(cfg, pool=pool)
    ts_u0 = datetime(2026, 12, 21, 16, 45, 0, 123456, tzinfo=timezone.utc)
    ts_pure = datetime(2026, 12, 21, 16, 46, 0, 0, tzinfo=timezone.utc)
    try:
        assert pg.insert_message(
            f"live/{sid}/1211702",
            "重启完成\n",
            metadata={
                "session_id": sid,
                "role": "user",
                "host": "hermes",
                "event_id": "1211702",
                "timestamp": ts_u0,
            },
        )
        assert pg.insert_message(
            f"live/{sid}/ts:{ts_pure.isoformat()}|user",
            "纯ts消息",
            metadata={
                "session_id": sid,
                "role": "user",
                "host": "hermes",
                "event_id": f"ts:{ts_pure.isoformat()}|user",
                "timestamp": ts_pure,
            },
        )

        # Exact timestamp + newline-trimmed content matches provider-ID row
        assert pg.find_reliable_user_event_id(sid, "重启完成", host="hermes", timestamp=ts_u0) == "1211702"
        assert pg.has_reliable_user_message(sid, "重启完成", host="hermes", timestamp=ts_u0) is True
        # Within 10ms tolerance matches
        assert pg.find_reliable_user_event_id(
            sid, "重启完成", host="hermes", timestamp=ts_u0 + timedelta(milliseconds=5)
        ) == "1211702"
        assert pg.has_reliable_user_message(
            sid, "重启完成", host="hermes", timestamp=ts_u0 + timedelta(milliseconds=5)
        ) is True
        # Outside 10ms tolerance (5s later) does NOT match
        assert pg.find_reliable_user_event_id(
            sid, "重启完成", host="hermes", timestamp=ts_u0 + timedelta(seconds=5)
        ) is None
        assert pg.has_reliable_user_message(
            sid, "重启完成", host="hermes", timestamp=ts_u0 + timedelta(seconds=5)
        ) is False
        # No timestamp fallback matches newest recent provider-ID row
        assert pg.find_reliable_user_event_id(sid, "重启完成", host="hermes", timestamp=None) == "1211702"
        assert pg.has_reliable_user_message(sid, "重启完成", host="hermes", timestamp=None) is True
        # Host isolation: different host must NOT match
        assert pg.find_reliable_user_event_id(sid, "重启完成", host="other-host", timestamp=ts_u0) is None
        assert pg.find_reliable_user_event_id(sid, "重启完成", host="other-host", timestamp=None) is None
        # Newer matching provider-ID row with same content is returned for timestamp=None
        ts_u1 = ts_u0 + timedelta(seconds=30)
        assert pg.insert_message(
            f"live/{sid}/1211805",
            "重启完成",
            metadata={
                "session_id": sid,
                "role": "user",
                "host": "hermes",
                "event_id": "1211805",
                "timestamp": ts_u1,
            },
        )
        assert pg.find_reliable_user_event_id(sid, "重启完成", host="hermes", timestamp=None) == "1211805"
        assert pg.find_reliable_user_event_id(sid, "重启完成", host="hermes", timestamp=ts_u0) == "1211702"
        assert pg.find_reliable_user_event_id(sid, "重启完成", host="hermes", timestamp=ts_u1) == "1211805"
        # Pure ts: row must NEVER count as a provider-ID user row
        assert pg.find_reliable_user_event_id(sid, "纯ts消息", host="hermes", timestamp=ts_pure) is None
        assert pg.find_reliable_user_event_id(sid, "纯ts消息", host="hermes", timestamp=None) is None
        assert pg.has_reliable_user_message(sid, "纯ts消息", host="hermes", timestamp=ts_pure) is False
        assert pg.has_reliable_user_message(sid, "纯ts消息", host="hermes", timestamp=None) is False
    finally:
        try:
            with pg.lease(timeout=5.0) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM public.conversation_stream WHERE session_id = %s", (sid,))
                conn.commit()
        except Exception:
            pass
        pg.close()
        pool.shutdown()


def test_pg16_search_effective_union_pushdown_and_observation_recent_days_cte():
    from datetime import datetime, timedelta, timezone
    from v3core.pg_pool import PgPool
    from v3core.pg_store import PgEmbedStore

    sid = f"test-eff-pg16-{uuid.uuid4().hex[:10]}"
    cfg = _pg_cfg()
    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    pg = PgEmbedStore(cfg, pool=pool)
    vec_q = "[" + ",".join(["1.0"] + ["0.0"] * 1023) + "]"
    vec_hi = "[" + ",".join(["0.95", "0.05"] + ["0.0"] * 1022) + "]"
    vec_lo = "[" + ",".join(["0.1", "0.9"] + ["0.0"] * 1022) + "]"
    now = datetime.now(timezone.utc)
    try:
        with pg.lease(timeout=5.0) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO yin_paragraphs (yin_version, section, content, embedding, created_at) "
                    "VALUES (%s, %s, %s, %s::vector, %s)",
                    (f"{sid}-y1", "sec1", "yin high", vec_hi, now),
                )
                for day_off, ver, body, vlit in (
                    (0, f"{sid}-n0-lo", "obs day0 lo", vec_lo),
                    (0, f"{sid}-n0-hi", "obs day0 hi", vec_hi),
                    (1, f"{sid}-n1", "obs day1", vec_lo),
                    (2, f"{sid}-n2", "obs day2", vec_hi),
                    (3, f"{sid}-n3", "obs day3 old", vec_hi),
                ):
                    cur.execute(
                        "INSERT INTO observation_notes (version, content, embedding, created_at) "
                        "VALUES (%s, %s, %s::vector, %s)",
                        (ver, body, vlit, now - timedelta(days=day_off)),
                    )
            conn.commit()

        # 1. search_effective pushed-down UNION ALL returns top-3 ordered by cosine DESC
        eff = pg.search_effective([1.0] + [0.0] * 1023, limit=3)
        assert len(eff) == 3
        assert any(h["source_id"] == f"{sid}-y1" for h in eff)
        assert all(eff[i]["cosine"] >= eff[i + 1]["cosine"] for i in range(len(eff) - 1))

        # 2. recent_days CTE on observation_notes picks newest 3 dates and best per date
        with pg.lease(timeout=5.0) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "WITH recent_days AS ("
                    " SELECT DISTINCT created_at::date AS d"
                    " FROM observation_notes"
                    " WHERE embedding IS NOT NULL AND version LIKE %s"
                    " ORDER BY d DESC LIMIT %s"
                    ") "
                    "SELECT DISTINCT ON (n.created_at::date) n.version, "
                    " 1 - (n.embedding <=> %s::vector) AS cosine "
                    "FROM observation_notes n "
                    "JOIN recent_days r ON n.created_at::date = r.d "
                    "WHERE n.embedding IS NOT NULL AND n.version LIKE %s "
                    "ORDER BY n.created_at::date DESC, n.embedding <=> %s::vector LIMIT %s",
                    (f"{sid}-%", 3, vec_q, f"{sid}-%", vec_q, 3),
                )
                cte_rows = cur.fetchall()
        assert [r[0] for r in cte_rows] == [f"{sid}-n0-hi", f"{sid}-n1", f"{sid}-n2"]
    finally:
        try:
            with pg.lease(timeout=5.0) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM yin_paragraphs WHERE yin_version LIKE %s", (f"{sid}%",))
                    cur.execute("DELETE FROM observation_notes WHERE version LIKE %s", (f"{sid}%",))
                conn.commit()
        except Exception:
            pass
        pg.close()
        pool.shutdown()
