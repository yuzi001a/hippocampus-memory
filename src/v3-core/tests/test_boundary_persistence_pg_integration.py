# -*- coding: utf-8 -*-
"""Isolated PostgreSQL 16 + pgvector integration test for empty-body boundary persistence."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

from _pg_dsn import require_pg_test_dsn

pytestmark = pytest.mark.pg_integration

_TEST_DSN, _DSN_PARTS = require_pg_test_dsn(
    "HIPPOCAMPUS_TOPIC_V2_TEST_DSN",
    skip_context="opt-in isolated-PG empty-body boundary persistence acceptance",
)

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import psycopg2  # noqa: E402
from v3core import assistant_delivery as AD  # noqa: E402
from v3core.host_events import HOST_EVENT_ASYNC_BOUNDARY  # noqa: E402
from v3core.ingest import LiveBuffer  # noqa: E402
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.pg_store import PgEmbedStore  # noqa: E402

_REAL_CONNECT = psycopg2.connect
_PREFIX = "bndpg_"


def _cleanup(conn) -> None:
    conn.rollback()
    with conn.cursor() as cur:
        cur.execute("DELETE FROM public.assistant_deliveries WHERE session_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.conversation_stream WHERE session_id LIKE %s", (_PREFIX + "%",))
        cur.execute("DELETE FROM public.embedding_failures WHERE entity_id LIKE %s", (f"live/{_PREFIX}%",))
    conn.commit()


def test_live_buffer_real_writer_thread_persists_empty_boundary_and_rebuilds_delivery(tmp_path):
    """Real LiveBuffer writer thread persists empty-body ASYNC_BOUNDARY into PG16 and rebuilds delivery."""
    session_id = _PREFIX + "sess_empty_boundary"
    host = "hermes"
    boundary_event_id = "ev-meta-empty-1"
    assistant_event_id = "ev-async-ans-1"

    pool = PgPool(connect=lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=1)
    cfg = {
        "basePath": str(tmp_path),
        "storage": {"pg": {}},
        "ingest": {"live_buffer": {"flush_interval": 0.05, "batch_size": 10}},
    }
    store = PgEmbedStore(cfg, pool=pool)
    buf = None
    with _REAL_CONNECT(_TEST_DSN) as conn:
        _cleanup(conn)
        try:
            buf = LiveBuffer(pg=store, config=cfg)

            ok_boundary = buf.enqueue(
                session_id,
                boundary_event_id,
                content="",
                role=AD.host_event_role(HOST_EVENT_ASYNC_BOUNDARY),
                turn_id="1",
                timestamp="2026-10-04T01:00:01+00:00",
                host=host,
            )
            ok_assistant = buf.enqueue(
                session_id,
                assistant_event_id,
                content="Autonomous background report ready.",
                role="assistant",
                turn_id="",
                timestamp="2026-10-04T01:00:02+00:00",
                host=host,
            )
            assert ok_boundary is True
            assert ok_assistant is True
            assert buf._writer is not None and buf._writer.is_alive()

            # Wait for the real writer thread to flush both rows into PG16.
            deadline = time.time() + 10.0
            rows = []
            while time.time() < deadline:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT event_id, role, content, host FROM public.conversation_stream "
                        "WHERE session_id = %s ORDER BY id ASC",
                        (session_id,),
                    )
                    rows = cur.fetchall()
                conn.commit()
                if len(rows) >= 2:
                    break
                time.sleep(0.05)

            assert len(rows) == 2, f"expected 2 persisted rows from writer thread, got {rows}"
            by_eid = {r[0]: r for r in rows}
            assert boundary_event_id in by_eid, rows
            assert by_eid[boundary_event_id][1] == "host_event:ASYNC_BOUNDARY"
            assert by_eid[boundary_event_id][2] == ""
            assert by_eid[boundary_event_id][3] == host
            assert by_eid[assistant_event_id][1] == "assistant"
            assert by_eid[assistant_event_id][2] == "Autonomous background report ready."

            # Empty-body boundary row must not record an embedding failure marker.
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT count(*) FROM public.embedding_failures WHERE entity_id = %s",
                    (f"live/{session_id}/{boundary_event_id}",),
                )
                fail_count = cur.fetchone()[0]
            conn.commit()
            assert fail_count == 0

            # rebuild_deliveries must recover the delivery from the persisted boundary + assistant rows.
            rebuilt = AD.rebuild_deliveries(store, session_id, host)
            assert rebuilt == 1

            with conn.cursor() as cur:
                cur.execute(
                    "SELECT source_id, trigger_event_id, trigger_kind, content "
                    "FROM public.assistant_deliveries "
                    "WHERE session_id = %s AND host = %s",
                    (session_id, host),
                )
                deliveries = cur.fetchall()
            conn.commit()
            assert len(deliveries) == 1, deliveries
            assert deliveries[0][0] == AD.delivery_source_id(host, session_id, boundary_event_id)
            assert deliveries[0][1] == boundary_event_id
            assert deliveries[0][2] == HOST_EVENT_ASYNC_BOUNDARY
            assert deliveries[0][3] == "Autonomous background report ready."
        finally:
            if buf is not None:
                buf.shutdown(timeout=3.0)
            _cleanup(conn)
            pool.shutdown()
