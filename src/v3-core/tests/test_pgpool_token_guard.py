"""Regression tests for immediate PgPool outer-reader and worker token guards.

Verifies that:
1. ``_NoopToken`` implements context manager methods (``__enter__`` / ``__exit__``).
2. ``PgPool.stats()`` exposes ``outer_readers`` and ``worker_reserved`` alongside
   existing physical connection counters.
3. ``V3Core._prefetch_impl`` and ``V3Core.prefetch_to_context_block`` release
   ``outer_token`` when setup raises ``PrefetchDeadlineExceeded`` or
   ``ValueError``, preventing ``PgPool(max_connections=2)`` from wedging empty.
4. Close-only test doubles for ``outer_token`` remain supported and are closed
   once on both normal and error exits.
5. ``recall_pool`` releases ``_bg_vec_reservation`` when ``ThreadPoolExecutor``
   creation or ``submit()`` fails.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import v3core
from v3core import PrefetchDeadline, PrefetchDeadlineExceeded, V3Core
from v3core.pg_pool import PgPool, _NoopToken
from v3core.recall_pool import RecallHit
import v3core.recall_pool as rp


class _DummyConn:
    autocommit = True

    def cursor(self):
        raise AssertionError("physical SQL cursor should not be opened in this test")

    def rollback(self):
        pass

    def close(self):
        pass


class _DummyPg:
    def __init__(self, pool: PgPool):
        self.pool = pool

    def is_connected(self) -> bool:
        return True

    def lease(self, timeout: float = 5.0):
        return self.pool.lease(timeout=timeout)


def _make_minimal_core(pool: PgPool | object) -> V3Core:
    core = V3Core.__new__(V3Core)
    core.config = {
        "storage": {
            "embed": {
                "endpoint": "http://127.0.0.1:9/v1/embeddings",
                "model": "test-embed",
            }
        },
        "inject": {"max_chars": 4000},
    }
    core._pg_pool = pool
    core._pg = _DummyPg(pool) if isinstance(pool, PgPool) else SimpleNamespace(is_connected=lambda: True)
    core._pg_was_connected = True
    core._active_session_id = ""
    core._tail_given_to = {}
    core._topic_recall = object()
    core._store = SimpleNamespace(get_index=lambda: {"files": {}})
    return core


def _make_sample_hit() -> RecallHit:
    return RecallHit(
        source_id="topic_1",
        title="Sample Topic",
        content="Sample memory content for recall verification.",
        content_preview="Sample memory content",
        rrf_score=0.95,
        kind="topic",
    )


def test_noop_token_context_manager():
    tok = _NoopToken()
    assert tok._closed is False
    with tok as entered:
        assert entered is tok
        assert tok._closed is False
    assert tok._closed is True
    # Idempotent repeated close
    tok.close()
    assert tok._closed is True

    # __exit__ must not suppress exceptions
    tok2 = _NoopToken()
    with pytest.raises(RuntimeError, match="boom"):
        with tok2:
            raise RuntimeError("boom")
    assert tok2._closed is True


def test_pgpool_stats_exposes_outer_readers_and_worker_reserved():
    pool = PgPool(connect=lambda: _DummyConn(), max_connections=4, min_connections=0)
    try:
        st = pool.stats()
        for key in ("total", "idle", "in_use", "closed", "evicted_idle", "outer_readers", "worker_reserved"):
            assert key in st
        assert st["outer_readers"] == 0
        assert st["worker_reserved"] == 0

        outer_tok = pool.try_acquire_outer_reader()
        assert outer_tok is not None
        assert pool.stats()["outer_readers"] == 1
        assert pool.stats()["worker_reserved"] == 0

        res = pool.try_reserve_workers(desired=2, minimum=2, current_outer=True)
        assert res.granted == 2
        assert pool.stats()["outer_readers"] == 1
        assert pool.stats()["worker_reserved"] == 2

        res.token.close()
        assert pool.stats()["worker_reserved"] == 0
        assert pool.stats()["outer_readers"] == 1

        outer_tok.close()
        assert pool.stats()["outer_readers"] == 0
        assert pool.stats()["in_use"] == 0
    finally:
        pool.shutdown()


def test_prefetch_impl_releases_outer_token_on_expired_deadline_and_recovers(monkeypatch):
    pool = PgPool(connect=lambda: _DummyConn(), max_connections=2, min_connections=0)
    core = _make_minimal_core(pool)
    sample_hit = _make_sample_hit()

    monkeypatch.setattr(v3core, "call_query_embedding", lambda *a, **k: [0.1, 0.2])
    monkeypatch.setattr(rp, "recall_pool", lambda *a, **k: ([sample_hit], False))

    try:
        expired = PrefetchDeadline(budget_s=0.0)
        with pytest.raises(PrefetchDeadlineExceeded):
            core._prefetch_impl("test query", deadline=expired, record_telemetry=False)

        st = pool.stats()
        assert st["outer_readers"] == 0
        assert st["in_use"] == 0

        # Subsequent healthy recall must NOT wedge empty on max_connections=2
        result = core._prefetch_impl("test query", deadline=None, record_telemetry=False)
        assert len(result) == 1
        assert result[0]["source_id"] == "topic_1"
        assert pool.stats()["outer_readers"] == 0
    finally:
        pool.shutdown()


def test_prefetch_impl_releases_outer_token_on_rerank_config_value_error_and_recovers(monkeypatch):
    pool = PgPool(connect=lambda: _DummyConn(), max_connections=2, min_connections=0)
    core = _make_minimal_core(pool)
    sample_hit = _make_sample_hit()

    monkeypatch.setattr(v3core, "call_query_embedding", lambda *a, **k: [0.1, 0.2])
    monkeypatch.setattr(rp, "recall_pool", lambda *a, **k: ([sample_hit], False))

    should_fail = {"flag": True}
    orig_extract = v3core._extract_rerank_cfg

    def _flaky_extract_rerank_cfg(cfg):
        if should_fail["flag"]:
            raise ValueError("invalid rerank configuration")
        return orig_extract(cfg)

    monkeypatch.setattr(v3core, "_extract_rerank_cfg", _flaky_extract_rerank_cfg)

    try:
        with pytest.raises(ValueError, match="invalid rerank configuration"):
            core._prefetch_impl("test query", deadline=None, record_telemetry=False)

        st = pool.stats()
        assert st["outer_readers"] == 0
        assert st["in_use"] == 0

        should_fail["flag"] = False
        result = core._prefetch_impl("test query", deadline=None, record_telemetry=False)
        assert len(result) == 1
        assert result[0]["source_id"] == "topic_1"
        assert pool.stats()["outer_readers"] == 0
    finally:
        pool.shutdown()


def test_prefetch_to_context_block_releases_outer_token_on_expired_deadline_and_recovers(monkeypatch):
    pool = PgPool(connect=lambda: _DummyConn(), max_connections=2, min_connections=0)
    core = _make_minimal_core(pool)
    sample_hit = _make_sample_hit()

    monkeypatch.setattr(v3core, "call_query_embedding", lambda *a, **k: [0.1, 0.2])
    monkeypatch.setattr(rp, "recall_pool", lambda *a, **k: ([sample_hit], False))

    class _ExpireOnContextEmbedDeadline(PrefetchDeadline):
        def __init__(self):
            super().__init__(budget_s=10.0)

        def check(self, context: str = "") -> None:
            if context == "context query embedding":
                raise PrefetchDeadlineExceeded(f"expired at {context}")

    try:
        with pytest.raises(PrefetchDeadlineExceeded):
            core.prefetch_to_context_block("test query", deadline=_ExpireOnContextEmbedDeadline())

        st = pool.stats()
        assert st["outer_readers"] == 0
        assert st["in_use"] == 0

        # Subsequent healthy context recall must succeed on max_connections=2
        ctx = core.prefetch_to_context_block("test query", deadline=None)
        assert "Sample Topic" in ctx
        assert pool.stats()["outer_readers"] == 0
    finally:
        pool.shutdown()


def test_prefetch_to_context_block_releases_outer_token_on_rerank_value_error_and_early_release(monkeypatch):
    pool = PgPool(connect=lambda: _DummyConn(), max_connections=2, min_connections=0)
    core = _make_minimal_core(pool)
    sample_hit = _make_sample_hit()

    monkeypatch.setattr(v3core, "call_query_embedding", lambda *a, **k: [0.1, 0.2])
    monkeypatch.setattr(rp, "recall_pool", lambda *a, **k: ([sample_hit], False))

    should_fail = {"flag": True}
    orig_extract = v3core._extract_rerank_cfg

    def _flaky_extract_rerank_cfg(cfg):
        if should_fail["flag"]:
            raise ValueError("bad rerank config")
        return orig_extract(cfg)

    monkeypatch.setattr(v3core, "_extract_rerank_cfg", _flaky_extract_rerank_cfg)

    # Also track outer_readers at the time AsyncQueryEmbed.resolve() runs after recall_pool
    outer_readers_during_resolve = []
    orig_resolve = rp.AsyncQueryEmbed.resolve

    def _spy_resolve(self, deadline=None):
        outer_readers_during_resolve.append(pool.stats()["outer_readers"])
        return orig_resolve(self, deadline=deadline)

    monkeypatch.setattr(rp.AsyncQueryEmbed, "resolve", _spy_resolve)

    try:
        with pytest.raises(ValueError, match="bad rerank config"):
            core.prefetch_to_context_block("test query", deadline=None)

        assert pool.stats()["outer_readers"] == 0
        assert pool.stats()["in_use"] == 0

        should_fail["flag"] = False
        ctx = core.prefetch_to_context_block("test query", deadline=None)
        assert "Sample Topic" in ctx
        assert pool.stats()["outer_readers"] == 0
        # outer_token must already have been released as soon as recall_pool finished
        assert outer_readers_during_resolve == [0]
    finally:
        pool.shutdown()


def test_outer_token_close_only_test_double_compatibility(monkeypatch):
    class _CloseOnlyToken:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            self.close_calls += 1

    tokens: list[_CloseOnlyToken] = []

    class _FakePool:
        def try_acquire_outer_reader(self):
            tok = _CloseOnlyToken()
            tokens.append(tok)
            return tok

    core = _make_minimal_core(_FakePool())
    sample_hit = _make_sample_hit()
    monkeypatch.setattr(v3core, "call_query_embedding", lambda *a, **k: [0.1, 0.2])
    monkeypatch.setattr(rp, "recall_pool", lambda *a, **k: ([sample_hit], False))

    # 1. Normal _prefetch_impl
    res = core._prefetch_impl("hello", deadline=None, record_telemetry=False)
    assert len(res) == 1
    assert tokens[-1].close_calls == 1

    # 2. Error in _prefetch_impl setup
    with pytest.raises(PrefetchDeadlineExceeded):
        core._prefetch_impl("hello", deadline=PrefetchDeadline(budget_s=0.0), record_telemetry=False)
    assert tokens[-1].close_calls == 1

    # 3. Normal prefetch_to_context_block
    ctx = core.prefetch_to_context_block("hello", deadline=None)
    assert "Sample Topic" in ctx
    assert tokens[-1].close_calls == 1

    # 4. Error in prefetch_to_context_block setup
    monkeypatch.setattr(v3core, "_extract_rerank_cfg", lambda cfg: (_ for _ in ()).throw(ValueError("bad")))
    with pytest.raises(ValueError, match="bad"):
        core.prefetch_to_context_block("hello", deadline=None)
    assert tokens[-1].close_calls == 1


def test_recall_pool_releases_bg_vec_reservation_on_executor_creation_and_submit_failure(monkeypatch):
    pool = PgPool(connect=lambda: _DummyConn(), max_connections=4, min_connections=0)
    pg = _DummyPg(pool)

    try:
        # Case A: ThreadPoolExecutor construction fails after try_reserve_workers(desired=2, minimum=2)
        class _FailCreateExecutor:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("executor creation failed")

        monkeypatch.setattr(rp, "ThreadPoolExecutor", _FailCreateExecutor)
        with pytest.raises(RuntimeError, match="executor creation failed"):
            rp.recall_pool(
                "hello",
                pg=pg,
                q_emb=[0.1, 0.2, 0.3],
                include_keyword=False,
                include_card_vector=False,
                include_topic=False,
                include_message_vector=True,
                limit=5,
            )
        assert pool.stats()["worker_reserved"] == 0

        # Case B: ThreadPoolExecutor.submit fails after creation
        shutdown_calls = []

        class _FailSubmitExecutor:
            def __init__(self, *args, **kwargs):
                pass

            def submit(self, *args, **kwargs):
                raise RuntimeError("executor submit failed")

            def shutdown(self, wait: bool = True):
                shutdown_calls.append(wait)

        monkeypatch.setattr(rp, "ThreadPoolExecutor", _FailSubmitExecutor)
        with pytest.raises(RuntimeError, match="executor submit failed"):
            rp.recall_pool(
                "hello",
                pg=pg,
                q_emb=[0.1, 0.2, 0.3],
                include_keyword=False,
                include_card_vector=False,
                include_topic=False,
                include_message_vector=True,
                limit=5,
            )
        assert shutdown_calls == [True]
        assert pool.stats()["worker_reserved"] == 0

        # Verify pool is not wedged: a subsequent reservation succeeds cleanly
        res = pool.try_reserve_workers(desired=2, minimum=2)
        assert res.granted == 2
        assert pool.stats()["worker_reserved"] == 2
        res.token.close()
        assert pool.stats()["worker_reserved"] == 0
    finally:
        pool.shutdown()


def test_recall_pool_bg_vec_timeout_unwinds_without_blocking_and_releases_reservation_on_exit():
    import threading
    import time

    started = threading.Event()
    release_bg = threading.Event()
    effective_called = threading.Event()
    pool = PgPool(connect=lambda: _DummyConn(), max_connections=4, min_connections=0)

    class _BlockingBgPg(_DummyPg):
        def search(self, q_emb, kind="message", limit=15):
            started.set()
            # Block well beyond the foreground deadline unless explicitly released.
            release_bg.wait(timeout=5.0)
            return []

        def search_effective(self, q_emb, limit=15):
            effective_called.set()
            return []

    class _RecordingTrace:
        def __init__(self):
            self.events = []

        def lane_finish(self, lane, **kwargs):
            self.events.append((lane, kwargs))

    pg = _BlockingBgPg(pool)
    trace = _RecordingTrace()

    try:
        t0 = time.monotonic()
        with pytest.raises(PrefetchDeadlineExceeded):
            rp.recall_pool(
                "hello",
                pg=pg,
                q_emb=[0.1, 0.2, 0.3],
                include_keyword=False,
                include_card_vector=False,
                include_topic=False,
                include_message_vector=True,
                include_effective=True,
                include_yin=False,
                include_notes=False,
                limit=5,
                deadline=PrefetchDeadline(budget_s=0.05),
                trace=trace,
            )
        elapsed = time.monotonic() - t0

        # Foreground unwound promptly without waiting for the blocked background thread.
        assert elapsed < 1.0
        assert started.is_set()
        # Vector lane timeout probe was recorded before raising.
        assert ("vector", {"timed_out": True, "reason": "deadline"}) in trace.events
        # Worker slots remain reserved while the background thread is still active.
        assert pool.stats()["worker_reserved"] == 2

        # Unblock background worker and verify cooperative cancellation + slot release.
        release_bg.set()
        deadline_wait = time.monotonic() + 2.0
        while pool.stats()["worker_reserved"] != 0 and time.monotonic() < deadline_wait:
            time.sleep(0.01)

        assert pool.stats()["worker_reserved"] == 0
        # Subsequent sub-lane must not run after cooperative cancellation was signalled.
        assert not effective_called.is_set()
    finally:
        release_bg.set()
        pool.shutdown()


def test_recall_pool_bg_vec_normal_completion_releases_reservation_synchronously():
    pool = PgPool(connect=lambda: _DummyConn(), max_connections=4, min_connections=0)

    class _FastBgPg(_DummyPg):
        def search(self, q_emb, kind="message", limit=15):
            return [
                {
                    "source_id": "msg_1",
                    "title": "Msg 1",
                    "content_preview": "hello memory",
                    "content": "hello memory",
                    "cosine": 0.9,
                    "created_at": "",
                }
            ]

    pg = _FastBgPg(pool)
    try:
        result = rp.recall_pool(
            "hello",
            pg=pg,
            q_emb=[0.1, 0.2, 0.3],
            include_keyword=False,
            include_card_vector=False,
            include_topic=False,
            include_message_vector=True,
            include_effective=False,
            include_yin=False,
            include_notes=False,
            limit=5,
            deadline=PrefetchDeadline(budget_s=2.0),
        )
        hits = result[0] if isinstance(result, tuple) else result
        assert any(h.source_id == "msg_1" for h in hits)
        assert pool.stats()["worker_reserved"] == 0
    finally:
        pool.shutdown()


def test_recall_pool_foreground_deadline_error_skips_blocking_shutdown():
    import threading
    import time

    started = threading.Event()
    release_bg = threading.Event()
    pool = PgPool(connect=lambda: _DummyConn(), max_connections=4, min_connections=0)

    class _SlowBgAndTimeoutCardPg(_DummyPg):
        def search(self, q_emb, kind="message", limit=15):
            started.set()
            release_bg.wait(timeout=5.0)
            return []

    pg = _SlowBgAndTimeoutCardPg(pool)
    try:
        # Force include_card_vector foreground check to raise PrefetchDeadlineExceeded
        # while the background worker is already running.
        class _ExpiredAfterSubmitDeadline(PrefetchDeadline):
            def __init__(self):
                super().__init__(budget_s=5.0)
                self._expired = False

            def check(self, *, context: str = "") -> None:
                if context == "topic vector path":
                    started.wait(timeout=1.0)
                    self._expired = True
                    raise PrefetchDeadlineExceeded("forced fg deadline", deadline=self, context=context)

            def is_exceeded(self) -> bool:
                return self._expired

        t0 = time.monotonic()
        with pytest.raises(PrefetchDeadlineExceeded, match="forced fg deadline"):
            rp.recall_pool(
                "hello",
                pg=pg,
                q_emb=[0.1, 0.2, 0.3],
                include_keyword=False,
                include_card_vector=True,
                include_topic=False,
                include_message_vector=True,
                include_effective=False,
                include_yin=False,
                include_notes=False,
                limit=5,
                deadline=_ExpiredAfterSubmitDeadline(),
            )
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0
        assert started.is_set()
        assert pool.stats()["worker_reserved"] == 2

        release_bg.set()
        deadline_wait = time.monotonic() + 2.0
        while pool.stats()["worker_reserved"] != 0 and time.monotonic() < deadline_wait:
            time.sleep(0.01)
        assert pool.stats()["worker_reserved"] == 0
    finally:
        release_bg.set()
        pool.shutdown()
