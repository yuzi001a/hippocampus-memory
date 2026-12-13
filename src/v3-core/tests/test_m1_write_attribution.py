"""M1-2 offline tests: live write provenance, trusted profile binding, and attribution conflict refusal."""
from __future__ import annotations

import contextlib
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest


def _post(port: int, path: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _get(port: int, path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=15) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _serve(core, buffer=None):
    from v3core.serve import build_handler

    handler_cls = build_handler(core, buffer if buffer is not None else {})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


# ── LiveBuffer session_source + attribution durability ───────────────────────

def test_live_buffer_persists_and_recovers_session_source_and_attribution(tmp_path, monkeypatch):
    from v3core.ingest import LiveBuffer

    cfg = {"basePath": str(tmp_path)}
    buf = LiveBuffer(pg=None, config=cfg)
    monkeypatch.setattr(buf, "_start_writer", lambda: None)

    legacy_job = buf._live_job_id(("s", "e", "hi", "user", "1", None, [], [], "h", ""))
    assert len(legacy_job) == 64

    attr = {"scope": "project", "project_id": "proj-a", "agent_id": "agent-1"}
    assert buf.enqueue(
        "s1", "ev1", "hello", "user", "1",
        timestamp="2026-12-13T01:00:00+00:00",
        tool_calls=[], tool_results=[],
        host="hermes", host_turn="t1",
        session_source="feishu", attribution=attr,
    ) is True

    buf.shutdown(timeout=0.2)

    buf2 = LiveBuffer(pg=None, config=cfg)
    monkeypatch.setattr(buf2, "_start_writer", lambda: None)
    buf2._recover_live_pending()
    item = buf2._q.get_nowait()
    assert item[10] == "feishu"
    assert item[11] == ("project", "proj-a", "agent-1")

    assert buf2.event_status("s1", "ev1", host="hermes", attribution=("project", "proj-a", "agent-1")) == "pending"
    assert buf2.event_status("s1", "ev1", host="hermes", attribution=("project", "proj-b", "agent-1")) == "conflict"
    buf2.shutdown(timeout=0.2)


def test_live_buffer_flush_forwards_session_source_and_writes_tombstone_attribution(tmp_path, monkeypatch):
    from v3core.ingest import LiveBuffer

    seen_meta: list[dict] = []

    class _FakePg:
        def insert_message(self, source_id, content, embedding=None, metadata=None):
            seen_meta.append(dict(metadata or {}))
            return True

    cfg = {"basePath": str(tmp_path)}
    buf = LiveBuffer(pg=_FakePg(), config=cfg)
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    assert buf.enqueue(
        "s1", "ev1", "hello", "user", "1",
        host="hermes", session_source="tui",
        attribution=("project", "proj-a", ""),
    ) is True
    item = buf._q.get_nowait()
    buf._flush(items=[item])

    assert len(seen_meta) == 1
    assert seen_meta[0]["session_source"] == "tui"
    assert buf.event_status("s1", "ev1", host="hermes", attribution=("project", "proj-a", "")) == "durable"
    assert buf.event_status("s1", "ev1", host="hermes", attribution=("project", "proj-b", "")) == "conflict"
    assert buf.event_status("s1", "ev1", host="hermes", attribution=("", "", "")) == "conflict"
    buf.shutdown(timeout=0.2)


# ── PgEmbedStore partial-upgrade fallback for host_turn_id / session_source ──

class _PgErr(Exception):
    def __init__(self, msg: str, sqlstate: str) -> None:
        super().__init__(msg)
        self.sqlstate = sqlstate


class _FailOnceCur:
    def __init__(self, errors: list[Exception]) -> None:
        self._errors = list(errors)
        self.statements: list[tuple[str, tuple]] = []
        self.rolled_back = 0
        self.connection = None

    def execute(self, stmt, params=()):
        self.statements.append((str(stmt), tuple(params)))
        if self._errors:
            raise self._errors.pop(0)

    def fetchone(self):
        return (1,)


class _FailConn:
    def __init__(self, cur) -> None:
        self._cur = cur
        self.commits = 0

    def cursor(self):
        return self._cur

    def rollback(self):
        self._cur.rolled_back += 1

    def commit(self):
        self.commits += 1


@pytest.mark.parametrize("missing_col,kept_col", [
    ("session_source", "host_turn_id"),
    ("host_turn_id", "session_source"),
])
def test_pg_store_partial_upgrade_drops_only_missing_provenance_column(monkeypatch, missing_col, kept_col):
    from v3core.pg_store import PgEmbedStore

    cur = _FailOnceCur([_PgErr(f'column "{missing_col}" of relation "conversation_stream" does not exist', "42703")])
    conn = _FailConn(cur)
    cur.connection = conn
    store = PgEmbedStore({"storage": {"pg": {}}})

    @contextlib.contextmanager
    def _fake_lease(timeout=None):
        yield conn

    monkeypatch.setattr(store, "lease", _fake_lease)
    res = store.insert_message(
        "live/s/e", "hello",
        metadata={
            "session_id": "s", "role": "user", "host": "hermes",
            "event_id": "e", "host_turn_id": "ht1", "session_source": "feishu",
        },
    )
    assert res is True
    assert cur.rolled_back == 1
    assert len(cur.statements) == 2
    assert "ON CONFLICT" in cur.statements[1][0]
    assert kept_col in cur.statements[1][0]
    assert missing_col not in cur.statements[1][0]
    assert conn.commits == 1


# ── HTTP /events trusted profile binding + conflict refusal ─────────────────

def test_events_scoped_profile_binds_and_rejects_conflicts(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    cfg = {
        "basePath": str(tmp_path),
        "body": {"project_id": "proj-alpha", "agent_id": "agent-a", "host": "pi"},
    }
    core = V3Core(effective_config=cfg)
    buf = LiveBuffer(pg=None, config=cfg)
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf

    msg_buffer: dict = {}
    server, port = _serve(core, msg_buffer)
    try:
        # 1. Invalid scope -> 400
        code, body = _post(port, "/events", {
            "session_id": "s1", "event_id": "e0", "role": "user", "content": "bad",
            "scope": "invalid_scope",
        })
        assert code == 400 and body["ok"] is False

        # 2. Conflicting project_id / agent_id / host / global scope -> 403, buffer untouched
        for bad_patch in (
            {"project_id": "proj-other"},
            {"agent_id": "agent-other"},
            {"host": "dsh"},
            {"scope": "global"},
        ):
            payload = {"session_id": "s1", "event_id": "e0", "role": "user", "content": "hi", **bad_patch}
            code, body = _post(port, "/events", payload)
            assert code == 403 and body["ok"] is False
        assert "s1" not in msg_buffer

        # 3. Omitted project_id/agent_id/host -> auto-filled from trusted profile
        code, body = _post(port, "/events", {
            "session_id": "s1", "event_id": "e1", "role": "user",
            "content": "hello", "session_source": "tui",
        })
        assert code == 200 and body["accepted"] is True and body["host"] == "pi"
        assert msg_buffer["s1"][0]["project_id"] == "proj-alpha"
        assert msg_buffer["s1"][0]["agent_id"] == "agent-a"

        # 4. Same-project replay -> 200 duplicate=True
        code, body = _post(port, "/events", {
            "session_id": "s1", "event_id": "e1", "role": "user",
            "content": "hello", "project_id": "proj-alpha", "agent_id": "agent-a",
        })
        assert code == 200 and body["ok"] is True and body["duplicate"] is True

        # 5. Cross-project conflict on same (host, session_id, event_id) -> 409 conflict
        core._config["body"]["project_id"] = "proj-beta"
        code, body = _post(port, "/events", {
            "session_id": "s1", "event_id": "e1", "role": "user",
            "content": "hello", "project_id": "proj-beta", "agent_id": "agent-a",
        })
        assert code == 409
        assert body["ok"] is False
        assert body["accepted"] is False
        assert body["duplicate"] is False
        assert body["status"] == "conflict"
        assert len(msg_buffer["s1"]) == 2  # duplicate added once; 409 event popped

        # 6. Post-restart conflict against accepted tombstone -> still 409
        item = buf._q.get_nowait()
        buf._ack_live_item(item)
        core2 = V3Core(effective_config={"basePath": str(tmp_path), "body": {"project_id": "proj-beta", "agent_id": "agent-a", "host": "pi"}})
        buf2 = LiveBuffer(pg=None, config=core2.config)
        monkeypatch.setattr(buf2, "_start_writer", lambda: None)
        core2._live_buffer = buf2
        server2, port2 = _serve(core2, {})
        try:
            code, body = _post(port2, "/events", {
                "session_id": "s1", "event_id": "e1", "role": "user",
                "content": "hello", "project_id": "proj-beta", "agent_id": "agent-a",
            })
            assert code == 409 and body["status"] == "conflict" and body["ok"] is False
        finally:
            server2.shutdown()
            buf2.shutdown(timeout=0.2)

        # 7. Cross-host same (session_id, event_id) -> both accepted
        core3 = V3Core(effective_config={"basePath": str(tmp_path), "body": {"project_id": "proj-beta", "agent_id": "agent-a"}})
        buf3 = LiveBuffer(pg=None, config=core3.config)
        monkeypatch.setattr(buf3, "_start_writer", lambda: None)
        core3._live_buffer = buf3
        server3, port3 = _serve(core3, {})
        try:
            code, body = _post(port3, "/events", {
                "host": "dsh", "session_id": "s1", "event_id": "e1", "role": "user", "content": "hello",
            })
            assert code == 200 and body["accepted"] is True
        finally:
            server3.shutdown()
            buf3.shutdown(timeout=0.2)
    finally:
        server.shutdown()
        buf.shutdown(timeout=0.2)


def test_checkpoints_scoped_profile_binding():
    saved: list[dict] = []
    fetched: list[dict] = []

    class _CpCore:
        config = {"body": {"project_id": "proj-1", "agent_id": "agent-1"}}

        def save_session_checkpoint(self, session_id, **kwargs):
            saved.append({"session_id": session_id, **kwargs})
            return {"success": True, "checkpoint_id": "cp-1"}

        def get_latest_session_checkpoint(self, session_id, **kwargs):
            fetched.append({"session_id": session_id, **kwargs})
            return {"checkpoint_id": "cp-1"}

    server, port = _serve(_CpCore())
    try:
        code, body = _post(port, "/checkpoints", {"session_id": "s1", "project_id": "proj-2"})
        assert code == 403 and body["ok"] is False

        code, body = _post(port, "/checkpoints", {"session_id": "s1", "scope": "global"})
        assert code == 403 and body["ok"] is False

        code, body = _post(port, "/checkpoints", {"session_id": "s1", "goal": "g"})
        assert code == 200 and body["ok"] is True
        assert saved[-1]["project_id"] == "proj-1"
        assert saved[-1]["agent_id"] == "agent-1"

        code, body = _get(port, "/checkpoints?session_id=s1&project_id=proj-2")
        assert code == 403 and body["ok"] is False

        code, body = _get(port, "/checkpoints?session_id=s1")
        assert code == 200 and body["ok"] is True
        assert fetched[-1]["project_id"] == "proj-1"
        assert fetched[-1]["agent_id"] == "agent-1"
    finally:
        server.shutdown()
