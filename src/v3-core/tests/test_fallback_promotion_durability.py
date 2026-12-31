"""Regression tests for fallback tracking, suppressed user anchors,
LiveBuffer promotion durability, and PgEmbedStore source_id/tombstone parity.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timezone

import pytest


def test_reverse_order_autonomous_assistant_promotes_via_fallback_fps(tmp_path, monkeypatch):
    """Autonomous-delivery fallback assistant must record _fallback_assistant_fps
    before early loop continue so Turn 2 reliable assistant resolves _prior_fb_key
    (where _anchor_uid is empty) and promotes cleanly.
    """
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    captured_sources: list[str] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_sources.append(source_id)
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf

    # Turn 1: autonomous delivery boundary (cron / async_completion) + fallback assistant (no _row_id)
    r1 = core.sync_turn(
        "s-auto-fb",
        [
            {
                "_row_id": 5001,
                "role": "user",
                "content": "[cron] run nightly check",
                "session_source": "cron",
            },
            {
                "role": "assistant",
                "content": "Nightly check passed.",
            },
        ],
        host="hermes",
    )
    assert r1["ok"] is True

    # Verify fallback assistant fingerprint was recorded before early continue
    fb_map = core._fallback_assistant_fps.get("s-auto-fb", {})
    assert len(fb_map) == 1
    recorded_fb_id = next(iter(fb_map.values()))
    assert recorded_fb_id.startswith("fb:assistant|")

    # Turn 2: same autonomous delivery now carries numeric _row_id=5002
    r2 = core.sync_turn(
        "s-auto-fb",
        [
            {
                "_row_id": 5001,
                "role": "user",
                "content": "[cron] run nightly check",
                "session_source": "cron",
            },
            {
                "_row_id": 5002,
                "role": "assistant",
                "content": "Nightly check passed.",
            },
        ],
        host="hermes",
    )
    assert r2["ok"] is True
    assert "5002" in r2["duplicate"]
    # Promoted fingerprint must be cleared from _fallback_assistant_fps
    assert core._fallback_assistant_fps.get("s-auto-fb", {}) == {}

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    event_ids = [str(m.get("event_id") or "") for m in captured_meta]
    assert event_ids == ["5001", "5002"]
    assert not any(eid.startswith("fb:") for eid in event_ids)
    assert captured_sources == ["live/s-auto-fb/5001", "live/s-auto-fb/5002"]


def test_suppressed_fallback_user_updates_struct_anchor(tmp_path, monkeypatch):
    """When a fallback user row is suppressed, _struct_anchor must update to
    the suppressed user's identity so a subsequent late assistant reply never
    attaches to the previous user turn via structural continuation.
    """
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    late_calls: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []
    t1 = "2026-12-21T16:40:00.000000+00:00"
    t2 = "2026-12-21T16:45:00.000000+00:00"

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            return True

        def has_reliable_user_message(self, session_id, content, *, host="", timestamp=None):
            return content.strip() == "Q2-suppressed"

        def has_reliable_assistant_content(self, *_a, **_kw):
            return False

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(
        core,
        "_submit_flush",
        lambda sid, pend: flushed_qa.append((sid, dict(pend))) or True,
    )

    def _fake_late(**kwargs):
        late_calls.append(dict(kwargs))
        return "merged"

    monkeypatch.setattr(core, "_resolve_late_assistant_derivation", _fake_late)

    # First establish U1 (1001) + A1 (1002) and clear pending to simulate watchdog flush
    core.sync_turn(
        "s-anchor",
        [
            {"_row_id": 1001, "role": "user", "content": "Q1", "timestamp": t1},
            {"_row_id": 1002, "role": "assistant", "content": "A1", "timestamp": t1},
        ],
        host="hermes",
    )
    ctx = core.get_session_context("s-anchor", create=False)
    with core._qa_lock:
        core._set_context_pending(ctx, "hermes", None)

    # Next snapshot: U1 (seen), suppressed ts: user U2, and a late assistant reply A2 (2002)
    r2 = core.sync_turn(
        "s-anchor",
        [
            {"_row_id": 1001, "role": "user", "content": "Q1", "timestamp": t1},
            {"_row_id": 1002, "role": "assistant", "content": "A1", "timestamp": t1},
            {"role": "user", "content": "Q2-suppressed", "timestamp": t2},
            {"_row_id": 2002, "role": "assistant", "content": "A2-late-reply", "timestamp": t2},
        ],
        host="hermes",
    )
    assert r2["ok"] is True
    buf.shutdown(timeout=0.2)

    assert len(late_calls) == 1
    anchor_used = late_calls[0].get("anchor_event_id") or ""
    assert anchor_used != "1001", "Late assistant reply must NOT attach to previous user turn 1001"
    assert anchor_used.startswith("ts:")


def test_livebuffer_promotion_survives_transient_write_failure_and_restart(tmp_path, monkeypatch):
    """LiveBuffer promotion must persist to pending_live_buffer, survive
    transient PG write failures and fenced/restarted flushes, and flush
    under the canonical ID once PG recovers.
    """
    from v3core.ingest import LiveBuffer

    attempts = {"count": 0}
    inserted: list[tuple[str, str, dict]] = []

    class _FlakyPg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            attempts["count"] += 1
            if attempts["count"] <= 4:
                raise RuntimeError("transient pg outage")
            inserted.append((source_id, content, dict(metadata or {})))
            return True

    cfg = {"basePath": str(tmp_path)}
    fb_eid = f"fb:assistant|{hashlib.sha256(b'hello-world').hexdigest()}"
    canon_eid = "9001"
    promo_ts = datetime(2026, 12, 21, 18, 0, 0, tzinfo=timezone.utc)

    # Phase 1: enqueue fallback, promote, then fail all 4 insert attempts in _flush
    buf1 = LiveBuffer(pg=_FlakyPg(), config=cfg)
    monkeypatch.setattr(buf1, "_start_writer", lambda: None)
    assert buf1.enqueue("s-dur", fb_eid, "hello-world", "assistant", "1", host="hermes") is True
    assert buf1.promote_pending_event_id("s-dur", fb_eid, canon_eid, host="hermes", timestamp=promo_ts) is True

    # Verify promotion metadata was persisted to pending_live_buffer marker on disk
    pending_files = list((tmp_path / "j" / "pending_live_buffer").glob("*.json"))
    assert len(pending_files) == 1
    marker_data = json.loads(pending_files[0].read_text(encoding="utf-8"))
    assert marker_data["promoted_event_id"] == canon_eid
    assert marker_data.get("promoted_timestamp")

    # Flush fails transiently — promotion must NOT be popped/lost
    drained = []
    while not buf1._q.empty():
        drained.append(buf1._q.get_nowait())
    monkeypatch.setattr("v3core.ingest.time.sleep", lambda _s: None)
    buf1._flush(items=drained)
    assert inserted == []
    assert attempts["count"] == 4
    assert ("hermes", "s-dur", fb_eid) in buf1._promoted_event_ids
    assert pending_files[0].exists()

    # Fence/close buf1 (simulating process shutdown/restart before retry)
    buf1.shutdown(timeout=0.1)
    assert pending_files[0].exists()

    # Phase 2: fresh LiveBuffer recovers pending marker + persisted promotion and flushes canon_eid
    monkeypatch.setattr(LiveBuffer, "_start_writer", lambda self: None)
    buf2 = LiveBuffer(pg=_FlakyPg(), config=cfg)
    assert buf2.event_status("s-dur", canon_eid, host="hermes") == "pending"
    assert ("hermes", "s-dur", fb_eid) in buf2._promoted_event_ids

    recovered = []
    while not buf2._q.empty():
        recovered.append(buf2._q.get_nowait())
    assert len(recovered) == 1
    buf2._flush(items=recovered)
    buf2.shutdown(timeout=0.1)

    assert len(inserted) == 1
    assert inserted[0][0] == f"live/s-dur/{canon_eid}"
    assert inserted[0][1] == "hello-world"
    assert inserted[0][2]["event_id"] == canon_eid
    assert ("hermes", "s-dur", fb_eid) not in buf2._promoted_event_ids
    assert list((tmp_path / "j" / "pending_live_buffer").glob("*.json")) == []

    # Canonical accepted tombstone must now be durable across another restart
    buf3 = LiveBuffer(pg=_FlakyPg(), config=cfg)
    monkeypatch.setattr(buf3, "_start_writer", lambda: None)
    assert buf3.event_status("s-dur", canon_eid, host="hermes") == "durable"
    buf3.shutdown(timeout=0.1)


def test_livebuffer_promotion_semantic_duplicate_clears_mapping_and_writes_tombstone(tmp_path, monkeypatch):
    """Semantic duplicate error from PG must clear _promoted_event_ids and write
    the canonical accepted tombstone.
    """
    from v3core.ingest import LiveBuffer

    class _SemDupPg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            raise RuntimeError(
                'duplicate key value violates unique constraint "conversation_stream_semantic_uniq"'
            )

    cfg = {"basePath": str(tmp_path)}
    fb_eid = f"fb:assistant|{hashlib.sha256(b'dup-reply').hexdigest()}"
    canon_eid = "9002"

    buf = LiveBuffer(pg=_SemDupPg(), config=cfg)
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    assert buf.enqueue("s-semdup", fb_eid, "dup-reply", "assistant", "1", host="hermes") is True
    assert buf.promote_pending_event_id("s-semdup", fb_eid, canon_eid, host="hermes") is True

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.1)

    assert ("hermes", "s-semdup", fb_eid) not in buf._promoted_event_ids
    assert list((tmp_path / "j" / "pending_live_buffer").glob("*.json")) == []
    assert buf.event_status("s-semdup", canon_eid, host="hermes") == "durable"


def test_pg_promote_fallback_event_id_updates_source_id_and_writes_tombstone(tmp_path):
    """PgEmbedStore.promote_fallback_event_id must rewrite source_id alongside
    event_id (guarded by NOT EXISTS on both canonical identity and source_id),
    preserve content, and persist the canonical accepted tombstone.
    """
    from v3core.ingest import LiveBuffer, persist_accepted_tombstone
    from v3core.pg_store import PgEmbedStore

    executed: list[tuple[str, tuple]] = []
    committed = {"n": 0}

    class _FakeCur:
        rowcount = 1

        def execute(self, sql, params=None):
            executed.append((sql, tuple(params or ())))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeConn:
        autocommit = False

        def cursor(self):
            return _FakeCur()

        def commit(self):
            committed["n"] += 1

        def rollback(self):
            pass

    cfg = {"basePath": str(tmp_path)}
    store = PgEmbedStore(config=cfg)

    @contextmanager
    def _fake_lease(timeout=None):
        yield _FakeConn()

    store.lease = _fake_lease  # type: ignore[method-assign]

    fb_eid = f"fb:assistant|{hashlib.sha256(b'pg-reply').hexdigest()}"
    canon_eid = "7777"
    # Pre-seed a fallback tombstone with attribution to verify attribution preservation
    assert persist_accepted_tombstone(
        cfg,
        "s-pg-promo",
        fb_eid,
        host="hermes",
        attribution={"scope": "project", "project_id": "p1", "agent_id": "a1"},
    )

    ok = store.promote_fallback_event_id(
        "s-pg-promo",
        fb_eid,
        canon_eid,
        host="hermes",
        anchor_user_event_id="7770",
    )
    assert ok is True
    assert committed["n"] == 1
    assert len(executed) == 1
    sql, params = executed[0]
    assert "SET event_id = %s," in sql
    assert "source_id = %s," in sql
    assert "content" not in sql.lower().split("set ", 1)[1].split("from ", 1)[0]
    assert "OR ex.source_id = %s" in sql
    assert f"live/s-pg-promo/{canon_eid}" in params

    # Verify canonical accepted tombstone was written with preserved attribution
    buf = LiveBuffer(pg=None, config=cfg)
    assert buf.event_status(
        "s-pg-promo",
        canon_eid,
        host="hermes",
        attribution={"scope": "project", "project_id": "p1", "agent_id": "a1"},
    ) == "durable"
    assert buf.event_status(
        "s-pg-promo",
        canon_eid,
        host="hermes",
        attribution={"scope": "project", "project_id": "other", "agent_id": "a1"},
    ) == "conflict"
    buf.shutdown(timeout=0.1)


def test_pg_promote_fallback_event_id_falls_back_when_source_id_column_missing(tmp_path):
    """On schemas where conversation_stream has no source_id column (SQLSTATE 42703),
    promote_fallback_event_id must fall back cleanly to event_id-only UPDATE and
    still write the canonical accepted tombstone.
    """
    from v3core.ingest import LiveBuffer
    from v3core.pg_store import PgEmbedStore

    executed: list[str] = []
    rollbacks = {"n": 0}
    commits = {"n": 0}

    class _UndefinedColErr(Exception):
        sqlstate = "42703"

    class _FakeCur:
        rowcount = 1

        def execute(self, sql, params=None):
            executed.append(sql)
            if "source_id" in sql:
                raise _UndefinedColErr('column "source_id" of relation "conversation_stream" does not exist')

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeConn:
        autocommit = False

        def cursor(self):
            return _FakeCur()

        def commit(self):
            commits["n"] += 1

        def rollback(self):
            rollbacks["n"] += 1

    cfg = {"basePath": str(tmp_path)}
    store = PgEmbedStore(config=cfg)

    @contextmanager
    def _fake_lease(timeout=None):
        yield _FakeConn()

    store.lease = _fake_lease  # type: ignore[method-assign]

    fb_eid = f"fb:assistant|{hashlib.sha256(b'pg-fallback').hexdigest()}"
    canon_eid = "8888"
    ok = store.promote_fallback_event_id("s-pg-nosrc", fb_eid, canon_eid, host="hermes")
    assert ok is True
    assert len(executed) == 2
    assert "source_id" in executed[0]
    assert "source_id" not in executed[1]
    assert rollbacks["n"] == 1
    assert commits["n"] == 1

    buf = LiveBuffer(pg=None, config=cfg)
    assert buf.event_status("s-pg-nosrc", canon_eid, host="hermes") == "durable"
    buf.shutdown(timeout=0.1)


def test_pg_promote_fallback_event_id_no_tombstone_when_unpromoted(tmp_path):
    """When UPDATE affects 0 rows, promote_fallback_event_id must return False
    and must NOT write a canonical accepted tombstone.
    """
    from v3core.ingest import LiveBuffer
    from v3core.pg_store import PgEmbedStore

    class _FakeCur:
        rowcount = 0

        def execute(self, sql, params=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeConn:
        autocommit = False

        def cursor(self):
            return _FakeCur()

        def commit(self):
            pass

        def rollback(self):
            pass

    cfg = {"basePath": str(tmp_path)}
    store = PgEmbedStore(config=cfg)

    @contextmanager
    def _fake_lease(timeout=None):
        yield _FakeConn()

    store.lease = _fake_lease  # type: ignore[method-assign]

    fb_eid = f"fb:assistant|{hashlib.sha256(b'none').hexdigest()}"
    canon_eid = "9999"
    assert store.promote_fallback_event_id("s-pg-none", fb_eid, canon_eid, host="hermes") is False

    buf = LiveBuffer(pg=None, config=cfg)
    assert buf.event_status("s-pg-none", canon_eid, host="hermes") == "absent"
    buf.shutdown(timeout=0.1)
