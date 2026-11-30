# -*- coding: utf-8 -*-
"""LiveBuffer must treat a semantic-identity duplicate as durable success.

The host redelivers turns with a fresh ``event_id``, so the F2 identity index does not
absorb them and the insert lands on ``conversation_stream_semantic_uniq``
(host, session_id, role, timestamp, md5(content)).  Treating that as an error kept the
pending marker alive forever — 176 markers accumulated in production, each retried three
times on every flush with no chance of ever succeeding.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from v3core.ingest import LiveBuffer  # noqa: E402
from v3core.pg_store import is_semantic_duplicate_error  # noqa: E402

_DUP_MSG = (
    'duplicate key value violates unique constraint "conversation_stream_semantic_uniq"'
)


def test_semantic_duplicate_detected_from_message_text():
    assert is_semantic_duplicate_error(Exception(_DUP_MSG)) is True


def test_semantic_duplicate_detected_from_diag_constraint_name():
    class _Diag:
        constraint_name = "conversation_stream_semantic_uniq"

    class _Err(Exception):
        diag = _Diag()

    # No constraint name in the text on purpose: the diag attribute must be enough.
    assert is_semantic_duplicate_error(_Err("duplicate key value")) is True


def test_other_failures_are_not_semantic_duplicates():
    assert is_semantic_duplicate_error(Exception("read timeout")) is False
    assert is_semantic_duplicate_error(
        Exception('duplicate key value violates unique constraint "conversation_stream_host_session_event_uniq"')
    ) is False
    assert is_semantic_duplicate_error(
        Exception('duplicate key value violates unique constraint "qa_pairs_pkey"')
    ) is False


class _FakePg:
    """Raises the semantic duplicate on every insert; counts attempts."""

    def __init__(self) -> None:
        self.attempts = 0

    def insert_message(self, *args, **kwargs):
        self.attempts += 1
        raise Exception(_DUP_MSG)


def _make_buffer(pg, acked: list) -> LiveBuffer:
    buf = LiveBuffer(pg=pg)
    buf._embed_cfg = {}  # no embedding provider: the source row is what matters here
    buf._ack_live_item = lambda item: acked.append(item)  # type: ignore[assignment]
    return buf


def test_flush_acks_duplicate_after_single_attempt():
    pg = _FakePg()
    acked: list = []
    buf = _make_buffer(pg, acked)

    buf._flush(batch_size=1, items=[("s1", "m1", "同样的内容", "user", "1", None, None, None, "host", "turn")])

    assert pg.attempts == 1, "a semantic duplicate must not be retried"
    assert len(acked) == 1, "the pending marker must be acked so it can drain"


def test_flush_still_retries_and_keeps_marker_for_other_errors():
    class _BrokenPg:
        def __init__(self) -> None:
            self.attempts = 0

        def insert_message(self, *args, **kwargs):
            self.attempts += 1
            raise Exception("server closed the connection unexpectedly")

    pg = _BrokenPg()
    acked: list = []
    buf = _make_buffer(pg, acked)

    buf._flush(batch_size=1, items=[("s1", "m1", "内容", "user", "1", None, None, None, "host", "turn")])

    assert pg.attempts == 4, "transient errors keep the existing 1 + 3 retry shape"
    assert acked == [], "a genuine failure must retain its marker for recovery"
