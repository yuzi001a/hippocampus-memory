from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from v3core import V3Core, _qa_spool


class _ProviderErr(Exception):
    def __init__(self, msg: str, status_code: int | None = None, *, via_response: bool = True):
        super().__init__(msg)
        if via_response and status_code is not None:
            self.response = SimpleNamespace(status_code=status_code)
        elif status_code is not None:
            self.status_code = status_code


def _make_bare_core(tmp_path: Path | None) -> V3Core:
    core = V3Core.__new__(V3Core)
    core._qa_durability_lock = threading.RLock()
    core._qa_lock = threading.RLock()
    core._core_lock = threading.RLock()
    core._core_fenced = False
    core._core_accepting = True
    core._core_closed = False
    core._flush_queue = queue.Queue()
    core._flush_worker = None
    core._flush_worker_loop = lambda: None
    core._get_base_path = lambda: tmp_path
    return core


def _sample_pending(q: str = "What is the codename?", a: str = "Polaris") -> dict:
    return {
        "q": q,
        "a": a,
        "q_msg_id": "m1",
        "q_turn": "t1",
        "q_ts": "2026-10-23T10:00:00+00:00",
        "tool_calls": [],
        "tool_results": [],
    }


def test_atomic_write_json_creates_clean_file(tmp_path: Path):
    target = tmp_path / "marker.json"
    _qa_spool.atomic_write_json(target, {"b": 2, "a": 1}, fsync_dir=True)
    raw = target.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert json.loads(raw) == {"a": 1, "b": 2}
    assert list(tmp_path.glob(".*.tmp")) == []


def test_qa_pending_dir_guards_and_path_resolution(tmp_path: Path):
    core_path = _make_bare_core(tmp_path)
    assert core_path._qa_pending_dir() == tmp_path / "j" / "pending_qa"

    core_str = _make_bare_core(tmp_path)
    core_str._get_base_path = lambda: str(tmp_path)
    assert core_str._qa_pending_dir() == tmp_path / "j" / "pending_qa"

    core_none = _make_bare_core(None)
    assert core_none._qa_pending_dir() is None

    core_mock = _make_bare_core(tmp_path)
    core_mock._get_base_path = lambda: MagicMock()
    assert core_mock._qa_pending_dir() is None


def test_qa_job_id_deterministic_and_persist_ack_lifecycle(tmp_path: Path):
    core = _make_bare_core(tmp_path)
    pending = _sample_pending()
    jid1 = core._qa_job_id("s1", pending)
    jid2 = _qa_spool.qa_job_id("s1", dict(pending))
    assert jid1 == jid2
    assert len(jid1) == 64

    path1 = core._persist_qa_pending("s1", pending)
    assert path1 is not None and path1.exists()
    # Second call is idempotent and returns existing path without overwriting
    original_mtime = path1.stat().st_mtime_ns
    path2 = core._persist_qa_pending("s1", pending)
    assert path2 == path1
    assert path1.stat().st_mtime_ns == original_mtime

    core._ack_qa_pending("s1", pending)
    assert not path1.exists()
    # Repeated ack is a safe no-op
    core._ack_qa_pending("s1", pending)


@pytest.mark.parametrize(
    ("error", "phase", "expected_class", "expected_retryable"),
    [
        (_ProviderErr("unauthorized", 401), "embedding", "provider_401", False),
        (_ProviderErr("payment required", 402, via_response=False), "embedding", "provider_402", False),
        (_ProviderErr("rate limit", 429), "embedding", "provider_429", True),
        (_ProviderErr("payload too large", 413), "embedding", "provider_input_over_limit", False),
        (ValueError("max input tokens exceeded"), "embedding", "provider_input_over_limit", False),
        (_ProviderErr("bad gateway", 502), "embedding", "provider_5xx", True),
        (_ProviderErr("bad request", 400), "embedding", "provider_4xx", False),
        (TimeoutError("request timed out"), "embedding", "timeout", True),
        (ConnectionError("network unreachable"), "embedding", "connection_error", True),
        (RuntimeError("tokenizer missing"), "tokenizer", "tokenizer_unavailable", True),
        (RuntimeError("chunk fail"), "chunk_embedding", "chunk_embedding_failure", True),
        (RuntimeError("insert failed"), "db_write", "db_write_failure", True),
        (RuntimeError("pg down"), "db_unavailable", "db_unavailable", True),
        (RuntimeError("something odd"), "embedding", "unknown", True),
    ],
)
def test_qa_failure_details_classification(error, phase, expected_class, expected_retryable):
    details = V3Core._qa_failure_details(error, phase)
    assert details["error_class"] == expected_class
    assert details["error_phase"] == phase
    assert details["retryable"] is expected_retryable
    assert details["error_type"] == type(error).__name__
    assert len(details["error_fingerprint"]) == 64


def test_marker_state_transitions_backoff_and_poisoning(tmp_path: Path):
    core = _make_bare_core(tmp_path)
    pending = _sample_pending()

    # in_flight -> embedding_succeeded_pending_db
    core._mark_qa_embedding_started("s1", pending)
    path = core._persist_qa_pending("s1", pending)
    assert path is not None
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["embedding_status"] == "in_flight"
    assert data["embedding_attempts"] == 1
    assert data["embedding_attempt_started_at"]

    core._mark_qa_embedding_success_pending_db("s1", pending)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["embedding_status"] == "embedding_succeeded_pending_db"
    assert data["embedding_attempt_started_at"] is None

    # Retryable failure on a fresh marker: attempt 1 -> failed + backoff, attempt 3 -> poisoned
    pending2 = _sample_pending(q="Retryable question")
    before = time.time()
    core._mark_qa_embedding_started("s1", pending2)
    core._mark_qa_embedding_failure("s1", pending2, _ProviderErr("503", 503), phase="embedding")
    p2 = core._persist_qa_pending("s1", pending2)
    assert p2 is not None
    d2 = json.loads(p2.read_text(encoding="utf-8"))
    assert d2["embedding_status"] == "failed"
    assert d2["embedding_attempts"] == 1
    assert d2["embedding_next_retry_at"] >= before + 59.0

    for _ in range(2):
        core._mark_qa_embedding_started("s1", pending2)
        core._mark_qa_embedding_failure("s1", pending2, _ProviderErr("503", 503), phase="embedding")
    d2 = json.loads(p2.read_text(encoding="utf-8"))
    assert d2["embedding_status"] == "poisoned"
    assert d2["embedding_attempts"] == 3
    assert d2["failure_count"] == 3

    # Direct failure without prior in_flight increments attempts from 0 -> 1
    pending3 = _sample_pending(q="Non-retryable question")
    core._mark_qa_embedding_failure("s1", pending3, _ProviderErr("401", 401), phase="embedding")
    p3 = core._persist_qa_pending("s1", pending3)
    assert p3 is not None
    d3 = json.loads(p3.read_text(encoding="utf-8"))
    assert d3["embedding_status"] == "poisoned"
    assert d3["embedding_attempts"] == 1
    assert d3["embedding_next_retry_at"] is None


def test_revive_structural_marker_and_recover_pending_qa(tmp_path: Path):
    core = _make_bare_core(tmp_path)
    spool_dir = tmp_path / "j" / "pending_qa"
    spool_dir.mkdir(parents=True, exist_ok=True)

    # 1. Structural poison -> revived when schema is ready
    p_struct = spool_dir / "01_struct.json"
    p_struct.write_text(
        json.dumps(
            {
                "version": 1,
                "job_id": "job-struct",
                "session_id": "s1",
                "pending": {"q": "Q struct", "a": "A struct"},
                "embedding_status": "poisoned",
                "embedding_attempts": 3,
                "retryable": True,
                "error_type": "UndefinedColumn",
                "error_class": "db_write_failure",
            }
        ),
        encoding="utf-8",
    )

    # 2. Non-structural poison -> stays quarantined
    p_data = spool_dir / "02_data.json"
    p_data.write_text(
        json.dumps(
            {
                "version": 1,
                "job_id": "job-data",
                "session_id": "s1",
                "pending": {"q": "Q data", "a": "A data"},
                "embedding_status": "poisoned",
                "embedding_attempts": 3,
                "retryable": False,
                "error_type": "DataError",
                "error_class": "provider_401",
            }
        ),
        encoding="utf-8",
    )

    # 3. Future retry backoff -> skipped for now
    p_backoff = spool_dir / "03_backoff.json"
    p_backoff.write_text(
        json.dumps(
            {
                "version": 1,
                "job_id": "job-backoff",
                "session_id": "s1",
                "pending": {"q": "Q backoff", "a": "A backoff"},
                "embedding_status": "failed",
                "embedding_attempts": 1,
                "retryable": True,
                "embedding_next_retry_at": time.time() + 3600,
            }
        ),
        encoding="utf-8",
    )

    core.schema_status = lambda refresh=False: SimpleNamespace(write_blocked=False)
    core._recover_pending_qa()

    queued = []
    while not core._flush_queue.empty():
        queued.append(core._flush_queue.get_nowait())

    assert len(queued) == 1
    assert queued[0][0] == "s1"
    assert queued[0][1]["q"] == "Q struct"
    assert queued[0][1]["a_event_ids"] == []

    revived = json.loads(p_struct.read_text(encoding="utf-8"))
    assert revived["embedding_status"] == "failed"
    assert revived["embedding_attempts"] == 0
    assert revived["revived_from_error_type"] == "UndefinedColumn"

    still_poisoned = json.loads(p_data.read_text(encoding="utf-8"))
    assert still_poisoned["embedding_status"] == "poisoned"
    assert "revived_at" not in still_poisoned


def test_spill_all_pending_qa_to_durable_covers_contexts_and_queue(tmp_path: Path):
    core = _make_bare_core(tmp_path)
    p_ctx = _sample_pending(q="In context")
    p_q = _sample_pending(q="In queue")
    core._session_contexts = {"s-ctx": SimpleNamespace(pending_qa=p_ctx)}
    core._iter_context_pendings = lambda ctx: [("default", ctx.pending_qa)]
    core._flush_queue.put(("s-q", p_q))

    spilled = core._spill_all_pending_qa_to_durable()
    assert len(spilled) == 1
    files = list((tmp_path / "j" / "pending_qa").glob("*.json"))
    assert len(files) == 2


def test_v3core_delegation_respects_instance_monkeypatches(tmp_path: Path, monkeypatch):
    core = _make_bare_core(tmp_path)
    pending = _sample_pending()

    # Monkeypatching _qa_pending_dir intercepts persist/ack inside _qa_spool
    custom_dir = tmp_path / "custom_spool"
    monkeypatch.setattr(core, "_qa_pending_dir", lambda: custom_dir)
    persisted = core._persist_qa_pending("s1", pending)
    assert persisted is not None and persisted.parent == custom_dir

    # Monkeypatching _update_qa_marker intercepts _mark_qa_embedding_started
    marker_updates: list[dict] = []
    monkeypatch.setattr(core, "_update_qa_marker", lambda sid, pend, **kw: marker_updates.append(kw))
    core._mark_qa_embedding_started("s1", pending)
    assert marker_updates and marker_updates[0]["embedding_status"] == "in_flight"

    # Monkeypatching _persist_qa_pending intercepts _submit_flush
    persist_calls: list[str] = []
    monkeypatch.setattr(
        core,
        "_persist_qa_pending",
        lambda sid, pend: persist_calls.append(sid) or persisted,
    )
    assert core._submit_flush("s1", pending) is True
    assert persist_calls == ["s1"]
