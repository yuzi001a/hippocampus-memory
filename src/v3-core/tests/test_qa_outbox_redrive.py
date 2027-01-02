from __future__ import annotations

import json
import logging
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import v3core
from v3core import V3Core


class _ProviderError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status) if status is not None else None


class _FakeCursor:
    def __init__(self, inserted_rows: list[tuple], *, fail_insert: Exception | None = None):
        self._inserted_rows = inserted_rows
        self._fail_insert = fail_insert
        self._last_result = None
        self.rowcount = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql: str, params=None):
        sql_up = " ".join(sql.strip().split()).upper()
        if sql_up.startswith("SELECT"):
            self._last_result = None
            self.rowcount = 0
        elif sql_up.startswith("INSERT INTO QA_PAIRS"):
            if self._fail_insert is not None:
                raise self._fail_insert
            self._inserted_rows.append((sql, params))
            self.rowcount = 1
        else:
            self._last_result = None
            self.rowcount = 0

    def fetchone(self):
        return self._last_result


class _FakeConn:
    def __init__(self, inserted_rows: list[tuple], *, fail_insert: Exception | None = None):
        self._inserted_rows = inserted_rows
        self._fail_insert = fail_insert
        self.committed = 0
        self.rolled_back = 0

    def cursor(self):
        return _FakeCursor(self._inserted_rows, fail_insert=self._fail_insert)

    def commit(self):
        self.committed += 1

    def rollback(self):
        self.rolled_back += 1


class _FakePg:
    def __init__(self, *, available: bool = True, fail_insert: Exception | None = None):
        self.available = available
        self.fail_insert = fail_insert
        self.inserted_rows: list[tuple] = []
        self.conn = _FakeConn(self.inserted_rows, fail_insert=fail_insert)

    def is_connected(self) -> bool:
        return self.available

    def _connect(self):
        if not self.available:
            return None
        return _FakeConn(self.inserted_rows, fail_insert=self.fail_insert)

    def get_conn(self):
        return self._connect()

    def put_conn(self, conn):
        pass

    def close(self):
        pass


def _make_core(tmp_path: Path, *, with_embed: bool = True, pg: _FakePg | None = None) -> V3Core:
    core = V3Core(profile="default")
    cfg: dict = {"basePath": str(tmp_path)}
    if with_embed:
        cfg["embed"] = {
            "provider": "openai",
            "apiKey": "sk-test-fake",
            "endpoint": "http://127.0.0.1:9/v1/embeddings",
            "model": "text-embedding-3-small",
            "dim": 4,
        }
    core._config = cfg
    core._pg = pg if pg is not None else _FakePg(available=True)
    core._schema_readiness = lambda conn=None: SimpleNamespace(write_blocked=False)
    core.schema_status = lambda **kw: SimpleNamespace(write_blocked=False)
    core._topic_v2_baseline_checked = True
    core._qa_redrive_interval_s = 0.03
    return core


def _wait_until(predicate, timeout: float = 3.0, poll: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll)
    return bool(predicate())


@pytest.mark.parametrize(
    ("error", "expected_class"),
    [
        (_ProviderError("upstream 503", 503), "provider_5xx"),
        (TimeoutError("embedding request timed out"), "timeout"),
    ],
)
def test_flush_worker_redrives_retryable_embedding_failure_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: BaseException, expected_class: str
):
    pg = _FakePg(available=True)
    core = _make_core(tmp_path, with_embed=True, pg=pg)
    fake_now = [1_700_000_000.0]
    monkeypatch.setattr(v3core.time, "time", lambda: fake_now[0])

    embed_calls = [0]

    def fake_embed_batch(texts, cfg, **kwargs):
        embed_calls[0] += 1
        if embed_calls[0] == 1:
            raise error
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    monkeypatch.setattr("v3core.embedding.embed_batch", fake_embed_batch)
    monkeypatch.setattr(
        "v3core.pg_store._resolve_embed_cfg",
        lambda cfg: ("openai/text-embedding-3-small:4", 4),
    )

    pending = {"q": "What is the deploy key?", "a": "blue-falcon", "q_msg_id": "m-embed-1", "q_turn": "T1"}
    try:
        assert core._submit_flush("sess-embed", pending) is True

        # Wait for the first (failing) attempt to persist failure metadata.
        marker_dir = tmp_path / "j" / "pending_qa"

        def _failed_recorded() -> bool:
            files = list(marker_dir.glob("*.json"))
            if not files:
                return False
            data = json.loads(files[0].read_text(encoding="utf-8"))
            return data.get("embedding_status") == "failed"

        assert _wait_until(_failed_recorded), "expected failed marker to be persisted"
        marker_path = next(marker_dir.glob("*.json"))
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        assert marker["error_class"] == expected_class
        assert marker["embedding_attempts"] == 1
        assert marker["embedding_next_retry_at"] == pytest.approx(fake_now[0] + 60.0)

        # Before backoff elapses, marker must NOT be redriven.
        time.sleep(0.1)
        assert embed_calls[0] == 1
        assert marker_path.exists()

        # Advance time past embedding_next_retry_at; worker loop should redrive and remove marker.
        fake_now[0] += 61.0
        assert _wait_until(lambda: not marker_path.exists()), "expected redrive sweep to drain marker"
        assert embed_calls[0] == 2
        assert len(pg.inserted_rows) >= 1
    finally:
        core.shutdown(timeout=1.0)


def test_fast_restart_with_future_due_marker_starts_worker_and_flushes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pg = _FakePg(available=True)
    core = _make_core(tmp_path, with_embed=False, pg=pg)
    fake_now = [1_700_000_000.0]
    monkeypatch.setattr(v3core.time, "time", lambda: fake_now[0])

    pending = {"q": "restart question", "a": "restart answer", "q_msg_id": "m-restart-1", "q_turn": "T2"}
    marker_path = core._persist_qa_pending("sess-restart", pending)
    assert marker_path is not None
    data = json.loads(marker_path.read_text(encoding="utf-8"))
    data.update(
        {
            "embedding_status": "failed",
            "embedding_attempts": 1,
            "embedding_next_retry_at": fake_now[0] + 60.0,
            "error_class": "db_unavailable",
            "error_phase": "db_unavailable",
            "retryable": True,
        }
    )
    marker_path.write_text(json.dumps(data), encoding="utf-8")

    try:
        assert core._flush_worker is None
        has_future = core._recover_pending_qa()
        assert has_future is True
        assert core._flush_worker is not None and core._flush_worker.is_alive()

        # Still inside backoff window -> marker remains on disk.
        time.sleep(0.1)
        assert marker_path.exists()
        assert len(pg.inserted_rows) == 0

        # Advance past backoff -> running worker sweeps and flushes the marker.
        fake_now[0] += 61.0
        assert _wait_until(lambda: not marker_path.exists()), "expected deferred marker to flush after backoff"
        assert len(pg.inserted_rows) == 1
    finally:
        core.shutdown(timeout=1.0)


def test_non_embedding_db_unavailable_records_failure_and_poisons_after_three_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pg = _FakePg(available=False)
    core = _make_core(tmp_path, with_embed=False, pg=pg)
    fake_now = [1_700_000_000.0]
    monkeypatch.setattr(v3core.time, "time", lambda: fake_now[0])

    pending = {"q": "offline db q", "a": "offline db a", "q_msg_id": "m-db-1", "q_turn": "T3"}
    marker_path = core._persist_qa_pending("sess-db", pending)
    assert marker_path is not None

    # Attempt 1 -> failed, 60s backoff
    core._flush_pending_qa("sess-db", pending)
    d1 = json.loads(marker_path.read_text(encoding="utf-8"))
    assert d1["embedding_status"] == "failed"
    assert d1["error_class"] == "db_unavailable"
    assert d1["error_phase"] == "db_unavailable"
    assert d1["embedding_attempts"] == 1
    assert d1["embedding_next_retry_at"] == pytest.approx(fake_now[0] + 60.0)

    # Attempt 2 -> failed, 120s backoff
    fake_now[0] += 61.0
    core._flush_pending_qa("sess-db", pending)
    d2 = json.loads(marker_path.read_text(encoding="utf-8"))
    assert d2["embedding_status"] == "failed"
    assert d2["error_class"] == "db_unavailable"
    assert d2["embedding_attempts"] == 2
    assert d2["embedding_next_retry_at"] == pytest.approx(fake_now[0] + 120.0)

    # Attempt 3 -> poisoned
    fake_now[0] += 121.0
    core._flush_pending_qa("sess-db", pending)
    d3 = json.loads(marker_path.read_text(encoding="utf-8"))
    assert d3["embedding_status"] == "poisoned"
    assert d3["error_class"] == "db_unavailable"
    assert d3["embedding_attempts"] == 3
    assert d3["failure_count"] == 3


def test_non_embedding_db_write_records_failure_and_poisons_after_three_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pg = _FakePg(available=True, fail_insert=RuntimeError("disk full"))
    core = _make_core(tmp_path, with_embed=False, pg=pg)
    fake_now = [1_700_000_000.0]
    monkeypatch.setattr(v3core.time, "time", lambda: fake_now[0])

    pending = {"q": "write fail q", "a": "write fail a", "q_msg_id": "m-dbw-1", "q_turn": "T4"}
    marker_path = core._persist_qa_pending("sess-dbw", pending)
    assert marker_path is not None

    for expected_attempts in (1, 2, 3):
        core._flush_pending_qa("sess-dbw", pending)
        data = json.loads(marker_path.read_text(encoding="utf-8"))
        assert data["error_class"] == "db_write_failure"
        assert data["error_phase"] == "db_write"
        assert data["embedding_attempts"] == expected_attempts
        if expected_attempts < 3:
            assert data["embedding_status"] == "failed"
            assert data["embedding_next_retry_at"] is not None
        else:
            assert data["embedding_status"] == "poisoned"


def test_active_queued_and_in_flight_job_id_not_enqueued_twice(tmp_path: Path):
    core = _make_core(tmp_path, with_embed=False)
    # Keep worker inert so queued item stays in queue for inspection.
    core._flush_worker_loop = lambda: None
    core._flush_queue = queue.Queue()

    pending = {"q": "dedup question", "a": "dedup answer", "q_msg_id": "m-dedup-1", "q_turn": "T5"}
    core._persist_qa_pending("sess-dedup", pending)

    # First sweep enqueues the job once and marks it active.
    core._sweep_pending_qa_markers(max_enqueue=50, start_worker=False, source="redrive")
    assert core._flush_queue.qsize() == 1

    # Second concurrent sweep sees the job is already queued/active and skips it.
    core._sweep_pending_qa_markers(max_enqueue=50, start_worker=False, source="redrive")
    assert core._flush_queue.qsize() == 1

    # Drain queue and clear active state, then verify in-flight _flush_pending_qa also blocks duplicate enqueue.
    sid, pend = core._flush_queue.get_nowait()
    core._mark_qa_job_inactive(core._qa_job_id(sid, pend))

    entered = threading.Event()
    release = threading.Event()
    orig_impl = core._flush_pending_qa_impl

    def blocking_impl(s, p):
        entered.set()
        release.wait(timeout=2.0)
        return orig_impl(s, p)

    core._flush_pending_qa_impl = blocking_impl
    t = threading.Thread(target=core._flush_pending_qa, args=("sess-dedup", pending), daemon=True)
    t.start()
    assert entered.wait(timeout=2.0)

    # While executing inside _flush_pending_qa, a redrive sweep must NOT re-enqueue it.
    core._sweep_pending_qa_markers(max_enqueue=50, start_worker=False, source="redrive")
    assert core._flush_queue.qsize() == 0

    release.set()
    t.join(timeout=2.0)


def test_poisoned_and_non_retryable_not_reenqueued_while_structural_poisons_revive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    core = _make_core(tmp_path, with_embed=False)
    core._flush_worker_loop = lambda: None
    core._flush_queue = queue.Queue()

    marker_dir = tmp_path / "j" / "pending_qa"
    marker_dir.mkdir(parents=True, exist_ok=True)

    def _plant(name: str, extra: dict) -> Path:
        p = marker_dir / f"{name}.json"
        payload = {
            "version": 1,
            "job_id": name,
            "session_id": "sess-poison",
            "pending": {"q": f"q-{name}", "a": f"a-{name}", "q_msg_id": name, "q_turn": "T1"},
            **extra,
        }
        p.write_text(json.dumps(payload), encoding="utf-8")
        return p

    # Non-retryable provider_401
    _plant(
        "job-401",
        {
            "embedding_status": "poisoned",
            "embedding_attempts": 1,
            "retryable": False,
            "error_class": "provider_401",
            "error_type": "ProviderError",
            "embedding_next_retry_at": None,
        },
    )
    # Generic 3-attempt poison
    _plant(
        "job-poison3",
        {
            "embedding_status": "poisoned",
            "embedding_attempts": 3,
            "retryable": True,
            "error_class": "provider_5xx",
            "error_type": "ProviderError",
            "embedding_next_retry_at": None,
        },
    )
    # Structural poisons: UndefinedColumn and UndefinedTable
    p_col = _plant(
        "job-undef-col",
        {
            "embedding_status": "poisoned",
            "embedding_attempts": 3,
            "retryable": True,
            "error_class": "db_write_failure",
            "error_type": "UndefinedColumn",
            "embedding_next_retry_at": None,
        },
    )
    p_tbl = _plant(
        "job-undef-tbl",
        {
            "embedding_status": "poisoned",
            "embedding_attempts": 3,
            "retryable": True,
            "error_class": "db_write_failure",
            "error_type": "UndefinedTable",
            "embedding_next_retry_at": None,
        },
    )

    # While schema is blocked, nothing is enqueued.
    monkeypatch.setattr(core, "schema_status", lambda **kw: SimpleNamespace(write_blocked=True))
    core._sweep_pending_qa_markers(max_enqueue=50, start_worker=False, source="redrive")
    assert core._flush_queue.qsize() == 0

    # Once schema reports healthy, only the two structural poisons revive and enqueue.
    monkeypatch.setattr(core, "schema_status", lambda **kw: SimpleNamespace(write_blocked=False))
    core._sweep_pending_qa_markers(max_enqueue=50, start_worker=False, source="redrive")
    assert core._flush_queue.qsize() == 2

    enqueued_msgs = set()
    while not core._flush_queue.empty():
        _, pend = core._flush_queue.get_nowait()
        enqueued_msgs.add(pend["q_msg_id"])
    assert enqueued_msgs == {"job-undef-col", "job-undef-tbl"}

    assert json.loads(p_col.read_text(encoding="utf-8"))["embedding_status"] == "failed"
    assert json.loads(p_tbl.read_text(encoding="utf-8"))["embedding_status"] == "failed"


def test_sweep_respects_per_sweep_cap_and_logs_zero_pii(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    core = _make_core(tmp_path, with_embed=False)
    core._flush_worker_loop = lambda: None
    core._flush_queue = queue.Queue()
    core._qa_redrive_batch_limit = 3

    secret_q = "TOP_SECRET_QUESTION_TEXT_12345"
    secret_a = "TOP_SECRET_ANSWER_TEXT_67890"
    for i in range(5):
        core._persist_qa_pending(
            "sess-cap",
            {"q": f"{secret_q}-{i}", "a": f"{secret_a}-{i}", "q_msg_id": f"m-cap-{i}", "q_turn": f"T{i}"},
        )

    with caplog.at_level(logging.DEBUG, logger="v3core"):
        core._sweep_pending_qa_markers(max_enqueue=3, start_worker=False, source="redrive")

    assert core._flush_queue.qsize() == 3
    log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "enqueued=3" in log_text
    assert secret_q not in log_text
    assert secret_a not in log_text
