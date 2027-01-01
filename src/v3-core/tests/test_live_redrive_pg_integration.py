# -*- coding: utf-8 -*-
"""PostgreSQL 16 integration test for LiveBuffer in-process backoff redrive and health gating."""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.request
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path

import psycopg2
import pytest

from _pg_dsn import require_pg_test_dsn

pytestmark = pytest.mark.pg_integration


def _real_connect_factory():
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


@pytest.fixture()
def pg16_redrive_env(monkeypatch, tmp_path):
    dsn, parsed = require_pg_test_dsn(
        "HIPPOCAMPUS_LIVE_REDRIVE_TEST_DSN",
        allow_module_level=False,
        skip_context="PostgreSQL 16 live redrive integration test",
    )
    real_connect = _real_connect_factory()

    def _kwargs_tolerant_connect(*args, **kwargs):
        if args or not kwargs:
            return real_connect(*args, **kwargs)
        kv = " ".join(
            f"{k}={v}"
            for k, v in kwargs.items()
            if k in ("host", "hostaddr", "port", "dbname", "database", "user", "password", "connect_timeout")
        )
        return real_connect(kv)

    monkeypatch.setattr(psycopg2, "connect", _kwargs_tolerant_connect)
    pg_dict = {
        "host": parsed.get("host", "127.0.0.1"),
        "port": int(parsed.get("port") or 5432),
        "database": parsed.get("dbname", parsed.get("database", "")),
        "user": parsed.get("user", "postgres"),
        "password": parsed.get("password", ""),
    }
    return dsn, pg_dict, tmp_path, _kwargs_tolerant_connect


def _wait_until(predicate, *, timeout: float = 10.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


class _OutageInjectingPool:
    """Wraps a real PgPool so tests can inject a transient OperationalError outage."""

    def __init__(self, real_pool) -> None:
        self._real = real_pool
        self.outage = True

    def lease(self, timeout=None, **kwargs):
        if self.outage:
            raise psycopg2.OperationalError("server closed the connection unexpectedly")
        return self._real.lease(timeout=timeout, **kwargs)

    def shutdown(self):
        return self._real.shutdown()


def test_pg16_outage_recovery_in_process_redrive_and_health_gating(pg16_redrive_env):
    """End-to-end PG16 test: outage > 0.6s -> degraded health -> recovery -> redrive -> DB readback."""
    from v3core.ingest import LiveBuffer
    from v3core.pg_pool import PgPool
    from v3core.pg_store import PgEmbedStore
    from v3core.serve import build_handler
    from v3core.tools.health import handle_v3_health

    dsn, pg_dict, tmp_path, connect_fn = pg16_redrive_env
    sid = f"test-live-redrive-pg16-{uuid.uuid4().hex[:10]}"
    cfg = {
        "basePath": str(tmp_path),
        "storage": {"pg": pg_dict},
        "ingest": {
            "live_buffer": {
                "batch": 4,
                "flush_sec": 30.0,
                "redrive_base_backoff_sec": 0.1,
                "redrive_max_backoff_sec": 0.3,
                "redrive_reconcile_sec": 0.2,
                "redrive_jitter_ratio": 0.0,
                "pending_degraded_age_s": 0.5,
            }
        },
        "e1": {"enabled": False},
        "llm": {"provider": ""},
    }

    pool = PgPool(connect=lambda: connect_fn(dsn), max_connections=4, min_connections=1)
    outage_pool = _OutageInjectingPool(pool)
    real_pg = PgEmbedStore(cfg, pool=pool)
    outage_pg = PgEmbedStore(cfg, pool=outage_pool)
    buf = LiveBuffer(pg=outage_pg, config=cfg)
    buf._embed_cfg = {}

    class _HealthCore:
        pg = outage_pg
        config = cfg

        def _get_base_path(self) -> Path:
            return tmp_path

    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(_HealthCore()))
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # 1. Enqueue messages during active PostgreSQL outage (> 0.6s)
        assert buf.enqueue(sid, "ev-pg-1", "outage message alpha", "user", "t1", host="pg16-test") is True
        assert buf.enqueue(sid, "ev-pg-2", "outage message beta", "assistant", "t1", host="pg16-test") is True

        pending_dir = tmp_path / "j" / "pending_live_buffer"
        assert _wait_until(
            lambda: len(buf._backoff_schedule) == 2 and len(list(pending_dir.glob("*.json"))) == 2,
            timeout=6.0,
        ), f"expected 2 backoff entries, got {buf._backoff_schedule}"

        # Ensure pending markers are older than the 0.5s degraded threshold
        old_ts = time.time() - 5.0
        for p in pending_dir.glob("*.json"):
            os.utime(p, (old_ts, old_ts))

        # 2. Verify GET /health reports pending_live_markers, oldest age, and live_pending_degraded
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            http_health_outage = json.loads(resp.read().decode("utf-8"))
        assert http_health_outage["pending_live_markers"] == 2
        assert http_health_outage["oldest_pending_live_age_s"] >= 0.5
        assert http_health_outage["live_pending_degraded"] is True

        # Verify handle_v3_health reports checks.live_pending and live_pending_degraded
        v3_health_outage = json.loads(handle_v3_health({}, effective_config=cfg, pool=pool))
        assert v3_health_outage["checks"]["live_pending"]["pending_live_markers"] == 2
        assert v3_health_outage["checks"]["live_pending"]["degraded"] is True
        assert v3_health_outage["live_pending_degraded"] is True

        # 3. End outage — same LiveBuffer instance automatically redrives into real PG16
        outage_pool.outage = False
        assert _wait_until(
            lambda: list(pending_dir.glob("*.json")) == [] and len(buf._backoff_schedule) == 0,
            timeout=8.0,
        ), f"pending markers did not drain after PG recovery: {list(pending_dir.glob('*.json'))}"

        # 4. Verify real PostgreSQL conversation_stream readback (no duplicates)
        with real_pg.lease(timeout=5.0) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT event_id, content, role FROM public.conversation_stream "
                    "WHERE session_id = %s AND host = 'pg16-test' ORDER BY event_id",
                    (sid,),
                )
                rows = cur.fetchall()
        assert rows == [
            ("ev-pg-1", "outage message alpha", "user"),
            ("ev-pg-2", "outage message beta", "assistant"),
        ]

        # Accepted tombstones exist on disk
        accepted_dir = tmp_path / "j" / "accepted_live_buffer" / "pg16-test"
        assert len(list(accepted_dir.glob("*.json"))) == 2

        # 5. Replay after recovery stays idempotent and creates zero duplicates
        assert buf.enqueue(sid, "ev-pg-1", "outage message alpha", "user", "t1", host="pg16-test") is True
        with real_pg.lease(timeout=5.0) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM public.conversation_stream WHERE session_id = %s",
                    (sid,),
                )
                assert cur.fetchone()[0] == 2

        # 6. Verify both health surfaces return to non-degraded state
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            http_health_ok = json.loads(resp.read().decode("utf-8"))
        assert http_health_ok["pending_live_markers"] == 0
        assert http_health_ok["oldest_pending_live_age_s"] == 0.0
        assert http_health_ok["live_pending_degraded"] is False

        v3_health_ok = json.loads(handle_v3_health({}, effective_config=cfg, pool=pool))
        assert v3_health_ok["checks"]["live_pending"]["pending_live_markers"] == 0
        assert v3_health_ok["checks"]["live_pending"]["degraded"] is False
        assert v3_health_ok["live_pending_degraded"] is False
    finally:
        buf.shutdown(timeout=1.0)
        server.shutdown()
        server.server_close()
        try:
            with real_pg.lease(timeout=5.0) as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM public.conversation_stream WHERE session_id = %s", (sid,))
                conn.commit()
        except Exception:
            pass
        outage_pg.close()
        real_pg.close()
        pool.shutdown()
