"""Isolated PostgreSQL 16 integration tests for 4.23.4/4.23.6 fb:assistant dedupe."""
from __future__ import annotations

import hashlib
import os
import uuid

import psycopg2
import pytest

_REAL_CONNECT = psycopg2.connect
_TEST_DSN = os.environ.get("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", "").strip()
pytestmark = pytest.mark.skipif(
    not _TEST_DSN,
    reason="HIPPOCAMPUS_TOPIC_V2_TEST_DSN not set",
)


def _parse_dsn(dsn: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in dsn.split():
        if "=" in tok:
            k, _, v = tok.partition("=")
            out[k.strip()] = v.strip().strip("'\"")
    return out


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
        assert pg.has_reliable_user_message(sid, "重启完成", host="hermes", timestamp=ts_u0) is True
        # Within 10ms tolerance matches
        assert pg.has_reliable_user_message(
            sid, "重启完成", host="hermes", timestamp=ts_u0 + timedelta(milliseconds=5)
        ) is True
        # Outside 10ms tolerance (5s later) does NOT match
        assert pg.has_reliable_user_message(
            sid, "重启完成", host="hermes", timestamp=ts_u0 + timedelta(seconds=5)
        ) is False
        # No timestamp fallback matches recent provider-ID row
        assert pg.has_reliable_user_message(sid, "重启完成", host="hermes", timestamp=None) is True
        # Pure ts: row must NEVER count as a provider-ID user row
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
