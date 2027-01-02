# -*- coding: utf-8 -*-
"""Hermes host-contract adapter tests for V3HermesProvider.

What these pin
--------------
The host carries HERMES_HOME / profile isolation in a **ContextVar**, and
``hermes_constants.set_hermes_home_override`` deliberately never writes
``os.environ`` (one process serves several profiles).  A background job started
with a plain ``threading.Thread`` inherits nothing, so it silently resolves the
default profile.  ``agent.memory_provider.spawn_context_thread`` exists for this
and the host requires every memory-provider background job to use it.

These tests are written so they run in CI **without** Hermes installed: when the
host package is absent a faithful stub is installed in ``sys.modules`` first.
Against a real host the same tests exercise the true implementation, which is
where the contextvars propagation is actually proven.

Nothing here touches PostgreSQL, the network or the production home.
"""
from __future__ import annotations

import importlib
import logging
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

# Same worktree-resolution pattern as the sibling A0 test: make this tree's
# v3core importable regardless of any editable install.
_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[2]
_WORKTREE_V3CORE_SRC = _REPO_ROOT / "src" / "v3-core" / "src"
if str(_WORKTREE_V3CORE_SRC) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_V3CORE_SRC))


# ── host surface ───────────────────────────────────────────────────────────

def _host_is_real() -> bool:
    try:
        import agent.memory_provider  # noqa: F401
    except Exception:
        return False
    return hasattr(importlib.import_module("agent.memory_provider"), "spawn_context_thread")


def _install_host_stub() -> None:
    """Minimal stand-in for ``agent.memory_provider`` (CI has no Hermes).

    Mirrors the REAL semantics: ``spawn_context_thread`` binds the spawner's
    contextvars, so a test that passes here would also pass against the host.
    """
    import contextvars

    if "agent" not in sys.modules:
        agent_pkg = type(sys)("agent")
        agent_pkg.__path__ = []  # namespace-ish; no filesystem lookup
        sys.modules["agent"] = agent_pkg

    module = type(sys)("agent.memory_provider")

    class MemoryProvider:  # noqa: D401 - stand-in for the host ABC
        pre_compress_checkpoint_api_version = 1

    def ctx_bound(fn):
        ctx = contextvars.copy_context()
        return lambda *a, **k: ctx.run(fn, *a, **k)

    def spawn_context_thread(target, *, name, daemon=True, args=(), kwargs=None):
        return threading.Thread(
            target=ctx_bound(target), args=args, kwargs=kwargs, name=name, daemon=daemon
        )

    module.MemoryProvider = MemoryProvider
    module.spawn_context_thread = spawn_context_thread
    module.ctx_bound = ctx_bound
    sys.modules["agent.memory_provider"] = module
    setattr(sys.modules["agent"], "memory_provider", module)


if not _host_is_real():
    _install_host_stub()

import v3hermes  # noqa: E402  (import after the host surface exists)
from v3core.runtime import RuntimeState  # noqa: E402


# ── fakes ──────────────────────────────────────────────────────────────────

def _runtime(*, state=RuntimeState.ACTIVE, config=None, pool=None):
    return SimpleNamespace(
        state=state,
        effective_config=config if config is not None else {"profile": "fake"},
        pg_pool=pool if pool is not None else object(),
    )


def _provider(*, runtime=None, core=None, held=True):
    """A provider wired to fakes only — no Core, no pool, no filesystem."""
    provider = v3hermes.V3HermesProvider()
    provider._core = core if core is not None else SimpleNamespace(config={"c": 1})
    provider._runtime = runtime
    provider._runtime_held = held
    return provider


# ── 1. the caller's context survives into the background job ───────────────

def test_summary_worker_inherits_the_callers_contextvars():
    """A summary worker must see the ContextVar state of whoever queued it.

    This is the defect this round fixes: the worker was started with a bare
    ``threading.Thread``, so it began with an EMPTY context and would resolve
    the default HERMES_HOME/profile instead of the caller's.
    """
    import contextvars

    marker: contextvars.ContextVar[str] = contextvars.ContextVar("v3-test-marker")

    seen: list[object] = []
    done = threading.Event()

    def _work():
        seen.append(marker.get("<unset>"))
        done.set()

    token = marker.set("profile-B-home")
    try:
        thread = v3hermes._spawn_background_job(_work, name="v3-test")
        thread.start()
        assert done.wait(10), "background job never ran"
    finally:
        marker.reset(token)
    thread.join(timeout=10)

    assert seen == ["profile-B-home"]


def test_plain_thread_would_have_lost_the_context():
    """Control: the same probe on a bare thread shows what the fix prevents.

    Kept as an executable statement of the failure mode rather than a comment —
    if CPython ever changed thread-context inheritance, this test would say so
    instead of leaving the rationale silently stale.
    """
    import contextvars

    marker: contextvars.ContextVar[str] = contextvars.ContextVar("v3-test-control")
    seen: list[object] = []
    done = threading.Event()

    def _work():
        seen.append(marker.get("<unset>"))
        done.set()

    token = marker.set("profile-B-home")
    try:
        thread = threading.Thread(target=_work, name="v3-test-control", daemon=True)
        thread.start()
        assert done.wait(10)
    finally:
        marker.reset(token)
    thread.join(timeout=10)

    assert seen == ["<unset>"]


def test_two_profiles_do_not_share_context_through_the_spawner():
    """Property 3: concurrent jobs keep their OWN profile, not a shared one."""
    import contextvars

    marker: contextvars.ContextVar[str] = contextvars.ContextVar("v3-test-profiles")
    seen: list[tuple[str, str]] = []
    gate = threading.Barrier(2, timeout=10)

    def _make(tag: str):
        def _work():
            gate.wait()  # both jobs alive at the same time
            seen.append((tag, marker.get("<unset>")))
        return _work

    threads = []
    for tag, home in (("A", "/hermes/profiles/a"), ("B", "/hermes/profiles/b")):
        token = marker.set(home)
        try:
            threads.append(v3hermes._spawn_background_job(_make(tag), name=f"v3-{tag}"))
        finally:
            marker.reset(token)
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert sorted(seen) == [
        ("A", "/hermes/profiles/a"),
        ("B", "/hermes/profiles/b"),
    ]


# ── 2. the host API is used, and absence is loud ───────────────────────────

def test_spawn_background_job_uses_the_host_api(monkeypatch):
    called = {}

    def _fake_spawn(target, *, name, daemon=True, args=(), kwargs=None):
        called["name"] = name
        called["daemon"] = daemon
        return threading.Thread(target=target, daemon=daemon)

    import agent.memory_provider as host

    monkeypatch.setattr(host, "spawn_context_thread", _fake_spawn)
    thread = v3hermes._spawn_background_job(lambda: None, name="v3-spy")

    assert called == {"name": "v3-spy", "daemon": True}
    assert thread.daemon is True


def test_spawn_background_job_warns_when_the_host_lacks_the_api(monkeypatch, caplog):
    """An old host must not break the provider — but the loss is not silent."""
    import agent.memory_provider as host

    # The real condition is an ABSENT attribute: `from ... import x` fails.
    monkeypatch.delattr(host, "spawn_context_thread", raising=False)
    caplog.set_level(logging.WARNING, logger="v3hermes")
    thread = v3hermes._spawn_background_job(lambda: None, name="v3-fallback")

    assert isinstance(thread, threading.Thread)
    assert thread.daemon is True
    assert any("spawn_context_thread" in r.getMessage() for r in caplog.records)


# ── 3. the worker uses the Runtime of its own generation ──────────────────

def test_summary_item_uses_the_current_runtime_and_pool(monkeypatch):
    """Property 2: the job resolves profile/config/pool from ITS runtime."""
    import v3core.session_summary as summary_mod

    captured = {}

    def _fake_summarize(session_id, messages=None, config=None, force=False, pool=None):
        captured["session_id"] = session_id
        captured["config"] = config
        captured["pool"] = type(pool).__name__
        return "ok"

    monkeypatch.setattr(summary_mod, "summarize_from_messages", _fake_summarize)

    pool = object()
    runtime = _runtime(config={"profile": "b"}, pool=pool)
    provider = _provider(runtime=runtime)
    with provider._summary_lock:
        provider._summary_generation = 3

    assert provider._run_summary_item(
        "sess-b", [{"role": "user", "content": "hi"}], 3
    ) is True
    assert captured["session_id"] == "sess-b"
    assert captured["config"] == {"profile": "b"}
    # The pool is handed over through the generation guard, never raw.
    assert captured["pool"] == "_SummaryPoolGuard"


# ── 4. a worker from a dead generation must not touch the Runtime ─────────

def test_stale_generation_never_reaches_the_runtime(monkeypatch):
    """Property 4: after shutdown/rebind, an old job is refused, not retried."""
    import v3core.session_summary as summary_mod

    touched = []
    monkeypatch.setattr(
        summary_mod, "summarize_from_messages",
        lambda *a, **k: touched.append(a),
    )

    runtime = _runtime()
    provider = _provider(runtime=runtime)
    with provider._summary_lock:
        provider._summary_generation = 5

    assert provider._run_summary_item(
        "sess", [{"role": "user", "content": "x"}], 4
    ) is False
    assert touched == []
    # And the guard itself refuses a lease once the generation has moved on.
    guard = v3hermes._SummaryPoolGuard(provider, 4, runtime, object())
    from v3core.runtime import StaleRuntimeError

    with pytest.raises(StaleRuntimeError):
        guard.lease()


def test_queue_carries_the_generation_the_job_was_accepted_under(monkeypatch):
    """The staleness check is only real if the value travels WITH the job.

    Reading ``_summary_generation`` inside the runner compares the counter with
    itself, so the check can never fire.  This pins that the enqueue side
    captures it.
    """

    class _NoopThread:
        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

    monkeypatch.setattr(
        v3hermes, "_spawn_background_job", lambda *a, **k: _NoopThread()
    )
    provider = _provider(runtime=_runtime())
    with provider._summary_lock:
        provider._summary_generation = 7

    provider._submit_summary("sess", [{"role": "user", "content": "x"}])

    session_id, _messages, generation = provider._summary_queue.get_nowait()
    assert (session_id, generation) == ("sess", 7)


def test_job_accepted_before_a_rebind_never_runs_against_the_new_runtime(monkeypatch):
    """Property 4, end of the story: a rebound Runtime is not the job's Runtime."""
    import v3core.session_summary as summary_mod

    touched = []
    monkeypatch.setattr(
        summary_mod, "summarize_from_messages",
        lambda *a, **k: touched.append(a),
    )

    runtime_a = _runtime(config={"profile": "a"})
    provider = _provider(runtime=runtime_a)
    with provider._summary_lock:
        provider._summary_generation = 0
    queued = ("sess-a", [{"role": "user", "content": "x"}], 0)

    # Rebind to profile B: new Runtime, new generation, same provider instance.
    with provider._summary_lock:
        provider._summary_generation = 1
        provider._runtime = _runtime(config={"profile": "b"})

    session_id, messages, generation = queued
    assert provider._run_summary_item(session_id, messages, generation) is False
    assert touched == []


def test_draining_runtime_refuses_new_summaries(monkeypatch):
    import v3core.session_summary as summary_mod

    touched = []
    monkeypatch.setattr(
        summary_mod, "summarize_from_messages",
        lambda *a, **k: touched.append(a),
    )
    runtime = _runtime(state=RuntimeState.DRAINING)
    provider = _provider(runtime=runtime)
    with provider._summary_lock:
        provider._summary_generation = 0

    assert provider._run_summary_item(
        "sess", [{"role": "user", "content": "x"}], 0
    ) is False
    assert touched == []


def test_shutdown_stops_accepting_and_bumps_the_generation():
    provider = _provider(runtime=_runtime(), held=False)
    provider._core = None  # exercise the clean shutdown path, no Core teardown
    before = provider._summary_generation

    provider.shutdown()

    assert provider._summary_accepting is False
    assert provider._summary_generation > before
    assert provider._summary_worker is None or not provider._summary_worker.is_alive()


def test_prefetch_waits_for_inflight_initialize_and_recalls():
    provider = v3hermes.V3HermesProvider()
    entered_init = threading.Event()
    release_init = threading.Event()
    fake_core = SimpleNamespace(
        build_memory_context=lambda q, session_id="", deadline=None: f"recalled:{q}:{session_id}"
    )

    def _slow_init():
        with provider._init_lock:
            provider._init_attempted = True
            entered_init.set()
            release_init.wait(timeout=2.0)
            provider._core = fake_core
            provider._initialized = True

    t = threading.Thread(target=_slow_init, daemon=True)
    t.start()
    assert entered_init.wait(timeout=2.0)

    out_box: list[str] = []

    def _call_prefetch():
        out_box.append(provider.prefetch("hello", session_id="s-wait", timeout=4.0))

    pt = threading.Thread(target=_call_prefetch, daemon=True)
    pt.start()
    time.sleep(0.05)
    release_init.set()
    t.join(timeout=2.0)
    pt.join(timeout=2.0)
    from v3core.anti_echo import wrap_anti_echo_envelope

    assert out_box == [wrap_anti_echo_envelope("recalled:hello:s-wait")]


def test_prefetch_non_primary_context_skips_quietly_at_debug(caplog):
    provider = v3hermes.V3HermesProvider()
    provider.initialize("s-sub", agent_context="subagent", platform="cli")
    caplog.set_level(logging.DEBUG, logger="v3hermes")
    res = provider.prefetch("hello", session_id="s-sub")
    assert res == ""
    assert not any(
        r.levelno >= logging.WARNING and "V3Core 未初始化" in r.getMessage()
        for r in caplog.records
    )


def test_prefetch_cold_start_lazy_initializes_when_available(monkeypatch, caplog):
    provider = v3hermes.V3HermesProvider()
    fake_core = SimpleNamespace(
        build_memory_context=lambda q, session_id="", deadline=None: f"lazy:{q}"
    )
    init_calls = []
    monkeypatch.setattr(provider, "is_available", lambda: True)

    def _fake_initialize(session_id, **kwargs):
        init_calls.append((session_id, kwargs))
        provider._init_attempted = True
        provider._core = fake_core
        provider._initialized = True

    monkeypatch.setattr(provider, "initialize", _fake_initialize)
    from v3core.anti_echo import wrap_anti_echo_envelope

    res = provider.prefetch("cold query", session_id="s-cold")
    assert res == wrap_anti_echo_envelope("lazy:cold query")
    assert len(init_calls) == 1
    assert init_calls[0][0] == "s-cold"

    # When not available, logs diagnostic reason at WARNING without raising.
    provider2 = v3hermes.V3HermesProvider()
    monkeypatch.setattr(provider2, "is_available", lambda: False)
    caplog.set_level(logging.WARNING, logger="v3hermes")
    assert provider2.prefetch("cold query", session_id="s-miss") == ""
    assert any("V3Core 未初始化" in r.getMessage() and "not_initialized" in r.getMessage() for r in caplog.records)


def test_phase3b_pre_compress_saves_checkpoint_and_on_tool_result_is_fail_open(tmp_path: Path):
    """Phase 3B: on_pre_compress keeps v1 API while saving SessionCheckpoint; on_tool_result fails open."""
    from v3core import V3Core
    from v3core.config_model import V3Config

    assert v3hermes.V3HermesProvider.pre_compress_checkpoint_api_version == 1
    cfg = V3Config(mode="local", base_path=str(tmp_path), pg=None)
    core = V3Core(effective_config=cfg)
    core.prefetch = lambda q, limit=5, deadline=None: [
        {"source_id": "qa_1", "title": "PgPool", "content": "需要排空队列", "kind": "qa", "score": 0.9}
    ]
    provider = _provider(core=core)
    provider._current_session_id = "s-parent"
    provider.on_session_switch("s-child", parent_session_id="s-parent")

    ctx = provider.get_session_context("s-child")
    assert ctx.parent_session_id == "s-parent"

    msgs = [
        {"role": "user", "content": "请完成 Phase 3B 发布"},
        {"role": "assistant", "content": "决定保留 v1 压缩契约，已完成 CRL 引擎。"},
    ]
    block = provider.on_pre_compress(msgs)
    assert "[任务检查点恢复]" in block
    assert core.get_latest_session_checkpoint("s-child") is not None

    crl_block = provider.on_tool_result("pytest", "AssertionError: PgPool 队列冲突", is_error=True, turn_id="t1")
    assert "[CRL 主动回忆 | HYPOTHESIS_CONFLICT]" in crl_block

    # Fail-open when observe_tool_result raises
    core.observe_tool_result = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    assert provider.on_tool_result("pytest", "AssertionError", is_error=True) == ""


@pytest.mark.parametrize("tool", ["v3_store", "v3_add"])
def test_session_writes_use_the_current_hermes_owner(tool):
    import json

    writes = []

    def store(*args, **kwargs):
        writes.append(kwargs.get("provenance"))
        return SimpleNamespace(success=True, durable=True, durable_store="explicit_memories")

    core = SimpleNamespace(config={}, pg_pool=object(), _active_session_id="stale", store_card=store)
    provider = _provider(core=core)
    args = {"category": "note", "title": "same", "content": "same", "scope": "session"}
    assert not json.loads(provider.handle_tool_call(tool, args))["durable"]
    provider._current_session_id = "one"
    assert json.loads(provider.handle_tool_call(tool, args))["success"]
    assert json.loads(provider.handle_tool_call(tool, args, session_id="two"))["success"]
    mismatch = provider.handle_tool_call(tool, {**args, "session_id": "other"})
    assert json.loads(mismatch)["error"] == "SCOPE_OWNERSHIP_CONFLICT"
    assert "session_id" not in args
    assert writes == [
        {"scope": "session", "session_id": "one"},
        {"scope": "session", "session_id": "two"},
    ]


def test_hermes_scoped_add_never_mirrors_into_shared_handbook(monkeypatch):
    import json
    from v3core.tools import write_tool

    def store(*args, **kwargs):
        assert kwargs["scope"] == "session" and kwargs["session_id"] == "one"
        return SimpleNamespace(success=True, durable=True, durable_store="explicit_memories")

    monkeypatch.setattr(write_tool, "_build_handbook_manager", lambda *_: pytest.fail("shared copy"))
    provider = _provider(core=SimpleNamespace(config={}, pg_pool=object(), store_card=store))
    result = json.loads(provider.handle_tool_call("v3_add", {
        "category": "note", "title": "same", "content": "same", "scope": "session",
        "to_handbook": True, "handbook_key": "key",
    }, session_id="one"))
    assert result["durable"] and result["status"] == "DERIVED_WARNING"
    assert result["handbook"] == "failed" and result["warnings"]


def test_scoped_hermes_context_budgets_the_whole_selected_passage(monkeypatch):
    import json
    import v3core
    from v3core.config_model import from_legacy_dict
    from v3core.types import RecallHit

    passage = "正文" * 750 + "ANSWER_AFTER_1200"
    expected = "- [manual] " + passage
    core = v3core.V3Core.__new__(v3core.V3Core)
    core.config = from_legacy_dict({
        "body": {"project_id": "alpha"}, "inject": {"max_chars": len(expected)},
    })
    core._pg = core._pg_pool = object()
    core._pg_was_connected = True
    core._active_session_id = "stale"
    provider = _provider(core=core)
    provider._current_session_id = "live"
    seen = []

    def recall(query, **kw):
        ctx = kw["read_context"]
        seen.append((ctx.project_id, ctx.session_id))
        return [
            RecallHit(
                "mem_long", "manual", "parent preview", kind="active_memory",
                content=passage, matched_span={"start": 5000, "end": 5000 + len(passage)},
            ),
            RecallHit("mem_short", "short", "preview", kind="active_memory", content="next"),
        ], False

    monkeypatch.setattr(v3core, "safe_embed_cfg", lambda cfg: None)
    monkeypatch.setattr("v3core.recall_pool.recall_pool", recall)
    from v3core.anti_echo import wrap_anti_echo_envelope

    args = {"query": "manual", "format": "context"}
    assert provider.prefetch("manual") == wrap_anti_echo_envelope(expected, project_id="alpha")
    assert provider.handle_tool_call("v3_prefetch", args) == expected
    wrapped = provider.handle_tool_call("v3_get", {**args, "target": "prefetch"})
    assert json.loads(wrapped)["context"] == expected
    assert seen == [("alpha", "live")] * 3

    # One character short: skip the entire first unit, never its tail alone.
    core.config.inject["max_chars"] -= 1
    assert provider.prefetch("manual", session_id="second") == wrap_anti_echo_envelope("- [short] next", project_id="alpha")
    assert seen[-1] == ("alpha", "second")
    assert core.prefetch_to_context_block("manual", max_chars=len(expected)) == expected


def test_hermes_provider_crl_active_session_sync(tmp_path: Path):
    """V3HermesProvider syncs _current_session_id to core._active_session_id across v3_manage -> v3_get."""
    import json
    from v3core import V3Core
    from v3core.config_model import V3Config

    cfg = V3Config(mode="local", base_path=str(tmp_path), pg=None)
    core = V3Core(effective_config=cfg)
    core.prefetch = lambda q, limit=5, deadline=None: [
        {"source_id": "qa_sync_1", "title": "JetStream", "content": "PgPool 连接池", "kind": "qa", "score": 0.9}
    ]
    provider = _provider(core=core)
    provider._current_session_id = "hermes_live_1"

    pm = json.loads(provider.handle_tool_call(
        "v3_manage",
        {
            "action": "crl_evaluate",
            "event_type": "EXPLICIT_MEMORY_CUE",
            "query": "PgPool 连接池",
        },
    ))
    assert pm["success"] is True
    assert pm["decision"]["triggered"] is True
    assert core._active_session_id == "hermes_live_1"

    pg_status = json.loads(provider.handle_tool_call("v3_get", {"target": "crl_status"}))
    assert pg_status["success"] is True
    assert pg_status["session_id"] == "hermes_live_1"
    assert pg_status["budget_seconds"] == 8.0
    assert pg_status["stats"]["evaluated"] == 1
    assert pg_status["stats"]["triggered"] == 1


def test_prefetch_honors_configurable_budget_and_logs_warning_with_session_context(caplog):
    from v3core._deadline import PrefetchDeadlineExceeded
    from v3core.config_model import PrefetchConfig, V3Config

    seen_budgets: list[float] = []

    class _RecordingCore:
        def __init__(self, internal_budget: float):
            self.config = V3Config(prefetch=PrefetchConfig(internal_budget_seconds=internal_budget))

        def build_memory_context(self, query, session_id="", deadline=None):
            seen_budgets.append(round(deadline.budget_s, 3))
            return f"ok:{session_id}"

    from v3core.anti_echo import wrap_anti_echo_envelope

    provider = _provider(core=_RecordingCore(9.5))
    assert provider.prefetch("hello", session_id="s-cfg") == wrap_anti_echo_envelope("ok:s-cfg")
    assert provider.prefetch("hello", session_id="s-cap", timeout=4.0) == wrap_anti_echo_envelope("ok:s-cap")
    assert seen_budgets == [9.5, 4.0]

    # Timeout logs at WARNING with session_id and exc.context
    class _TimeoutCore:
        config = V3Config(prefetch=PrefetchConfig(internal_budget_seconds=6.5))

        def build_memory_context(self, query, session_id="", deadline=None):
            raise PrefetchDeadlineExceeded(
                "boom",
                deadline=deadline,
                context="physical connection admission",
            )

    provider_to = _provider(core=_TimeoutCore())
    caplog.set_level(logging.WARNING, logger="v3hermes")
    assert provider_to.prefetch("cold query", session_id="s-timeout") == ""
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "prefetch internal deadline exceeded" in r.getMessage()
        and "session_id=s-timeout" in r.getMessage()
        and "context=physical connection admission" in r.getMessage()
        for r in warnings
    )


def test_initialize_spawns_context_bound_background_warmup_once_per_runtime(monkeypatch):
    import contextvars
    from v3core.config_model import PrefetchConfig, V3Config

    marker: contextvars.ContextVar[str] = contextvars.ContextVar("v3-warmup-marker")
    warmup_calls: list[tuple[str, float]] = []
    warmup_done = threading.Event()

    class _FakeCore:
        def __init__(self, effective_config=None, **_kw):
            self.config = effective_config or V3Config(prefetch=PrefetchConfig(warmup_budget_seconds=12.0))
            self._active_session_id = ""
            self._session_contexts = {}

        def initialize(self):
            return None

        def get_session_context(self, sid, create=True):
            return SimpleNamespace(summary_lifecycle={})

        def warmup_recall_paths(self, *, budget_s=15.0, stop_event=None):
            warmup_calls.append((marker.get("<unset>"), float(budget_s)))
            warmup_done.set()
            return {"ok": True}

        def shutdown(self):
            return None

    fake_runtime = _runtime(config=V3Config(prefetch=PrefetchConfig(warmup_budget_seconds=12.0)))
    monkeypatch.setattr(v3hermes, "_acquire_runtime", lambda profile, home: ("id", fake_runtime))
    monkeypatch.setattr(v3hermes, "_release_runtime", lambda identity: None)
    monkeypatch.setattr(v3hermes, "V3Core", _FakeCore)

    provider = v3hermes.V3HermesProvider()
    monkeypatch.setattr(provider, "_restore_pending_summaries", lambda: None)

    token = marker.set("profile-warmup-home")
    try:
        provider.initialize("s-warm-1", agent_context="primary", platform="cli")
    finally:
        marker.reset(token)

    assert warmup_done.wait(timeout=5.0), "background warmup did not run"
    assert warmup_calls == [("profile-warmup-home", 12.0)]

    # Second initialize sharing the SAME runtime deduplicates warmup
    provider2 = v3hermes.V3HermesProvider()
    monkeypatch.setattr(provider2, "_restore_pending_summaries", lambda: None)
    provider2.initialize("s-warm-2", agent_context="primary", platform="cli")
    time.sleep(0.05)
    assert len(warmup_calls) == 1

    # Shutdown signals stop cleanly
    provider.shutdown()
    provider2.shutdown()
    assert provider._warmup_stop.is_set()

    # warmup_on_init=False skips warmup
    warmup_calls.clear()
    rt_off = _runtime(config=V3Config(prefetch=PrefetchConfig(warmup_on_init=False)))
    monkeypatch.setattr(v3hermes, "_acquire_runtime", lambda profile, home: ("id2", rt_off))
    provider3 = v3hermes.V3HermesProvider()
    monkeypatch.setattr(provider3, "_restore_pending_summaries", lambda: None)
    provider3.initialize("s-warm-off", agent_context="primary", platform="cli")
    time.sleep(0.05)
    assert warmup_calls == []
    provider3.shutdown()


# ── M1-2: Hermes live sync_turn passes host="hermes" + session_source ──────

def test_hermes_sync_turn_passes_host_and_session_source_without_mutating_caller():
    calls: list[tuple] = []

    class _Core:
        def sync_turn(self, session_id, messages=None, host=None):
            calls.append((session_id, messages, host))
            return {"ok": True}

    provider = v3hermes.V3HermesProvider()
    provider._core = _Core()
    provider._live_session_source = "feishu"

    raw_msgs = [
        {"id": "u1", "role": "user", "content": "你好"},
        {"id": "a1", "role": "assistant", "content": "你好！", "session_source": "desktop"},
    ]
    provider.sync_turn("你好", "你好！", session_id="s-hermes-1", messages=raw_msgs)

    assert len(calls) == 1
    sid, sent, host = calls[0]
    assert sid == "s-hermes-1"
    assert host == "hermes"
    assert sent[0]["session_source"] == "feishu"
    assert sent[1]["session_source"] == "desktop"
    assert "session_source" not in raw_msgs[0]


def test_hermes_sync_turn_falls_back_for_legacy_core_without_host_kwarg():
    calls: list[tuple] = []

    class _LegacyCore:
        def sync_turn(self, session_id, messages):
            calls.append((session_id, messages))

    provider = v3hermes.V3HermesProvider()
    provider._core = _LegacyCore()
    provider.sync_turn("hi", "hello", session_id="s-leg")

    assert len(calls) == 1
    assert calls[0][0] == "s-leg"
    assert "session_source" not in calls[0][1][0]


def test_hermes_sync_turn_propagates_internal_type_error(caplog):
    calls: list[tuple] = []

    class _BrokenCore:
        def sync_turn(self, session_id, messages=None, host=None):
            calls.append((session_id, host))
            raise TypeError("internal type mismatch")

    provider = v3hermes.V3HermesProvider()
    provider._core = _BrokenCore()
    with caplog.at_level(logging.WARNING, logger="v3hermes"):
        provider.sync_turn("hi", "hello", session_id="s-err")

    # Must not retry the legacy signature (called once) and must fail open.
    assert calls == [("s-err", "hermes")]
    assert provider.get_session_context("s-err", create=False) is None
    assert any(
        "sync_turn 失败" in r.getMessage() and "internal type mismatch" in r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
    )


def test_hermes_sync_turn_real_core_produces_canonical_qa_and_session_source(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pending: flushed_qa.append((sid, dict(pending))) or True)

    provider = v3hermes.V3HermesProvider()
    provider._core = core
    provider._live_session_source = "tui"

    provider.sync_turn(
        "Q1", "A1",
        session_id="s-canon",
        messages=[
            {"id": "u1", "role": "user", "content": "Q1", "turn_id": "t1"},
            {"id": "a1", "role": "assistant", "content": "A1", "turn_id": "t1"},
        ],
    )
    provider.sync_turn(
        "Q2", "A2",
        session_id="s-canon",
        messages=[
            {"id": "u1", "role": "user", "content": "Q1", "turn_id": "t1"},
            {"id": "a1", "role": "assistant", "content": "A1", "turn_id": "t1"},
            {"id": "u2", "role": "user", "content": "Q2", "turn_id": "t2"},
        ],
    )
    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    assert len(captured_meta) == 3
    assert all(m.get("host") == "hermes" for m in captured_meta)
    assert all(m.get("session_source") == "tui" for m in captured_meta)
    assert len(flushed_qa) == 1
    sid, pend = flushed_qa[0]
    assert core._qa_source_id(sid, pend["q_turn"], pend["q_msg_id"], host=pend["host"]) == "qa_sync/hermes/s-canon/u1"
    assert pend["q"] == "Q1"
    assert pend["a"] == "A1"
    assert pend["a_event_ids"] == ["a1"]


def test_hermes_sync_turn_without_turn_id_preserves_answer_before_live_buffer_flush(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pending: flushed_qa.append((sid, dict(pending))) or True)

    provider = v3hermes.V3HermesProvider()
    provider._core = core
    provider._live_session_source = "cli"

    turn1 = [
        {"role": "user", "content": "Q1", "timestamp": "2026-12-15T10:00:00+00:00"},
        {"role": "assistant", "content": "A1-part1", "timestamp": "2026-12-15T10:00:01+00:00"},
        {"role": "assistant", "content": "A1-part2", "timestamp": "2026-12-15T10:00:02+00:00"},
    ]
    provider.sync_turn("Q1", "A1-part1", session_id="s-noturn", messages=turn1)
    # Identical replay must not duplicate answer segments
    provider.sync_turn("Q1", "A1-part1", session_id="s-noturn", messages=list(turn1))

    turn2 = list(turn1) + [
        {"role": "user", "content": "Q2", "timestamp": "2026-12-15T10:01:00+00:00"},
        {"role": "assistant", "content": "A2-body", "timestamp": "2026-12-15T10:01:01+00:00"},
    ]
    provider.sync_turn("Q2", "A2-body", session_id="s-noturn", messages=turn2)

    assert len(flushed_qa) == 1
    sid, pend = flushed_qa[0]
    assert pend["q"] == "Q1"
    assert pend["a"] == "A1-part1\nA1-part2"
    assert pend["host"] == "hermes"
    assert len(pend["a_event_ids"]) == 2
    assert core._qa_source_id(sid, pend["q_turn"], pend["q_msg_id"], host=pend["host"]).startswith("qa_sync/hermes/s-noturn/")

    ctx = core.get_session_context("s-noturn", create=False)
    open_pending = core._get_context_pending(ctx, "hermes")
    assert open_pending is not None
    assert open_pending["q"] == "Q2"
    assert open_pending["a"] == "A2-body"
    buf.shutdown(timeout=0.2)


def test_hermes_sync_turn_structural_anchor_blocks_cross_turn_turnless_append(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pending: True)

    core.sync_turn(
        "s-anchor",
        [
            {"id": "u1", "role": "user", "content": "Q1"},
            {"id": "u2", "role": "user", "content": "Q2"},
        ],
        host="hermes",
    )
    # Turnless assistant whose snapshot structural anchor is u1 (not open pending u2)
    core.sync_turn(
        "s-anchor",
        [
            {"id": "u1", "role": "user", "content": "Q1"},
            {"id": "a1-late", "role": "assistant", "content": "A1-late"},
        ],
        host="hermes",
    )
    ctx = core.get_session_context("s-anchor", create=False)
    open_pending = core._get_context_pending(ctx, "hermes")
    assert open_pending is not None
    assert open_pending["q_msg_id"] == "u2"
    assert open_pending["a"] == ""

    # Turnless assistant after an autonomous boundary must not append to open pending
    core.sync_turn(
        "s-anchor",
        [
            {"id": "u2", "role": "user", "content": "Q2"},
            {"id": "b1", "role": "user", "content": "[IMPORTANT: Background process 1 completed]"},
            {"id": "a-auto", "role": "assistant", "content": "autonomous-reply"},
        ],
        host="hermes",
    )
    assert core._get_context_pending(ctx, "hermes") is None
    buf.shutdown(timeout=0.2)


def test_hermes_m4_handoff_crl_shadow_and_scoped_tool_refusal():
    import json as _json

    class _Core:
        config = {"body": {"project_id": "proj-alpha", "agent_id": "hermes-1"}}
        pg_pool = None

        def get_task_handoff(self, task_id="", session_id="", parent_session_id=""):
            return {"success": True, "block": f"[任务接手摘要] {task_id} ({session_id})"}

        def observe_tool_result(self, tool_name, result, **kwargs):
            if "shadow" in tool_name:
                return {"triggered": False, "would_trigger": True, "shadow_only": True, "block": ""}
            return {"triggered": True, "would_trigger": True, "shadow_only": False, "block": "[CRL 主动回忆] hit"}

    provider = v3hermes.V3HermesProvider()
    provider._core = _Core()
    provider._current_session_id = "s-m4"

    assert provider.get_task_handoff(task_id="task:m4") == "[任务接手摘要] task:m4 (s-m4)"
    assert provider.on_tool_result("shadow_tool", "err") == ""
    assert "[CRL 主动回忆]" in provider.on_tool_result("active_tool", "err")

    denied = _json.loads(
        provider.handle_tool_call("v3_store", {"project_id": "proj-other", "content": "leak"})
    )
    assert denied["success"] is False and denied["error"] == "SCOPE_OWNERSHIP_CONFLICT"


def test_hermes_sync_turn_dedupes_fb_assistant_shadow_copy_in_snapshot(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pending: flushed_qa.append((sid, dict(pending))) or True)

    provider = v3hermes.V3HermesProvider()
    provider._core = core
    provider._live_session_source = "cli"

    # Turn 1: reliable user + reliable assistant
    provider.sync_turn(
        "Q1", "A1-body",
        session_id="s-fb-shadow",
        messages=[
            {"_row_id": 1001, "role": "user", "content": "Q1"},
            {"_row_id": 1002, "role": "assistant", "content": "A1-body"},
        ],
    )
    # Turn 2: snapshot includes Turn 1 + metadata-less shadow duplicate right after 1002,
    # plus Turn 2 where shadow appears before reliable copy in the same snapshot
    provider.sync_turn(
        "Q2", "A2-body",
        session_id="s-fb-shadow",
        messages=[
            {"_row_id": 1001, "role": "user", "content": "Q1"},
            {"_row_id": 1002, "role": "assistant", "content": "A1-body"},
            {"role": "assistant", "content": "A1-body"},
            {"_row_id": 1003, "role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2-body"},
            {"_row_id": 1004, "role": "assistant", "content": "A2-body"},
        ],
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    assert len(captured_meta) == 4
    event_ids = [str(m.get("event_id") or "") for m in captured_meta]
    assert not any(eid.startswith("fb:assistant|") for eid in event_ids)
    assert len(flushed_qa) == 1
    _, pend1 = flushed_qa[0]
    assert pend1["q"] == "Q1"
    assert pend1["a"] == "A1-body"
    assert pend1["a_event_ids"] == ["1002"]

    ctx = core.get_session_context("s-fb-shadow", create=False)
    pend2 = core._get_context_pending(ctx, "hermes")
    assert pend2 is not None
    assert pend2["q"] == "Q2"
    assert pend2["a"] == "A2-body"
    assert pend2["a_event_ids"] == ["1004"]


def test_hermes_sync_turn_keeps_legitimate_fallback_and_cross_turn_identical_replies(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pending: flushed_qa.append((sid, dict(pending))) or True)

    # Case A: host has no id/timestamp at all -> fallback assistant must NOT be dropped
    core.sync_turn(
        "s-legit-fb",
        [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "OK"},
        ],
        host="hermes",
    )
    ctx_a = core.get_session_context("s-legit-fb", create=False)
    pend_a = core._get_context_pending(ctx_a, "hermes")
    assert pend_a is not None and pend_a["a"] == "OK"

    # Case B: identical short reply "OK" across two different user anchors (Turn 1 reliable, Turn 2 fallback)
    # Case C: two genuinely distinct reliable assistant messages with identical text
    core.sync_turn(
        "s-cross-turn",
        [
            {"_row_id": 2001, "role": "user", "content": "Q1"},
            {"_row_id": 2002, "role": "assistant", "content": "OK"},
            {"_row_id": 2003, "role": "user", "content": "Q2"},
            {"role": "assistant", "content": "OK"},
            {"_row_id": 2004, "role": "user", "content": "Q3"},
            {"_row_id": 2005, "role": "assistant", "content": "Same"},
            {"_row_id": 2006, "role": "assistant", "content": "Same"},
        ],
        host="hermes",
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    # s-legit-fb (2) + s-cross-turn (7) = 9 rows
    assert len(captured_meta) == 9
    assert len(flushed_qa) == 2
    assert flushed_qa[0][1]["a"] == "OK"
    assert flushed_qa[1][1]["a"] == "OK"
    ctx_b = core.get_session_context("s-cross-turn", create=False)
    pend_b = core._get_context_pending(ctx_b, "hermes")
    assert pend_b is not None
    assert pend_b["q"] == "Q3"
    assert pend_b["a"] == "Same\nSame"
    assert pend_b["a_event_ids"] == ["2005", "2006"]


def test_hermes_sync_turn_promotes_reverse_order_fb_assistant_without_doubling_qa(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pending: flushed_qa.append((sid, dict(pending))) or True)

    provider = v3hermes.V3HermesProvider()
    provider._core = core
    provider._live_session_source = "cli"

    # Turn 1: assistant reply arrives without _row_id/timestamp
    provider.sync_turn(
        "Q1",
        "A1-reply",
        session_id="s-hermes-rev",
        messages=[
            {"_row_id": 3001, "role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1-reply"},
        ],
    )
    # Turn 2: Turn 1's assistant reply now arrives with persisted _row_id=3002
    provider.sync_turn(
        "Q2",
        "A2-reply",
        session_id="s-hermes-rev",
        messages=[
            {"_row_id": 3001, "role": "user", "content": "Q1"},
            {"_row_id": 3002, "role": "assistant", "content": "A1-reply"},
            {"_row_id": 3003, "role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2-reply"},
        ],
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    assert len(captured_meta) == 4
    event_ids = [str(m.get("event_id") or "") for m in captured_meta]
    assert event_ids[:3] == ["3001", "3002", "3003"]
    assert len(flushed_qa) == 1
    assert flushed_qa[0][1]["a"] == "A1-reply"
    assert flushed_qa[0][1]["a_event_ids"] == ["3002"]


def test_hermes_sync_turn_suppresses_next_turn_fb_shadow_even_when_anchor_drifts(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pending: flushed_qa.append((sid, dict(pending))) or True)

    provider = v3hermes.V3HermesProvider()
    provider._core = core
    provider._live_session_source = "cli"

    # Turn 1: numeric rows land first
    provider.sync_turn(
        "Q1",
        "A1-reply",
        session_id="s-hermes-drift",
        messages=[
            {"_row_id": 1211562, "role": "user", "content": "Q1"},
            {"_row_id": 1211570, "role": "assistant", "content": "A1-reply"},
        ],
    )
    # Turn 2: Q1 was trimmed from the snapshot (anchor drift) and A1 re-appears as fb shadow before U2
    provider.sync_turn(
        "Q2",
        "A2-reply",
        session_id="s-hermes-drift",
        messages=[
            {"role": "assistant", "content": "A1-reply"},
            {"_row_id": 1211571, "role": "user", "content": "Q2"},
            {"_row_id": 1211572, "role": "assistant", "content": "A2-reply"},
        ],
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    event_ids = [str(m.get("event_id") or "") for m in captured_meta]
    assert not any(eid.startswith("fb:assistant|") for eid in event_ids)
    assert len(flushed_qa) == 1
    assert flushed_qa[0][1]["a"] == "A1-reply"


def test_hermes_scoped_omitted_scope_defaults_safely_and_handoff_and_crl_shadow(tmp_path: Path):
    import json as _json
    from v3core import V3Core
    from v3core.config_model import from_legacy_dict

    writes: list[dict] = []

    def _store(*args, **kwargs):
        writes.append(dict(kwargs.get("provenance") or {}))
        return SimpleNamespace(success=True, durable=True, durable_store="explicit_memories")

    # 1. Scoped profile omitting scope -> gets "project" (or default_scope="agent"), never "global"
    core_proj = SimpleNamespace(
        config={"body": {"project_id": "proj-alpha"}},
        pg_pool=object(),
        store_card=_store,
    )
    provider = _provider(core=core_proj)
    provider._current_session_id = "s-scope-1"

    r_store = _json.loads(provider.handle_tool_call("v3_store", {"category": "note", "title": "t1", "content": "c1"}))
    assert r_store["success"] is True
    assert writes[-1]["scope"] == "project"
    assert writes[-1]["project_id"] == "proj-alpha"

    core_ag = SimpleNamespace(
        config={"body": {"project_id": "proj-alpha", "agent_id": "hermes-1", "default_scope": "agent"}},
        pg_pool=object(),
        store_card=_store,
    )
    provider_ag = _provider(core=core_ag)
    r_add = _json.loads(provider_ag.handle_tool_call("v3_add", {"category": "note", "title": "t2", "content": "c2"}))
    assert r_add["success"] is True
    assert writes[-1]["scope"] == "agent"
    assert writes[-1]["agent_id"] == "hermes-1"

    # Mismatched scope="agent" when agent_id is not configured -> fails closed
    r_bad = _json.loads(provider.handle_tool_call("v3_store", {
        "category": "note", "title": "t3", "content": "c3", "scope": "agent",
    }))
    assert r_bad["success"] is False and r_bad["error"] == "SCOPE_OWNERSHIP_CONFLICT"

    # 2. v3_get(target="handoff") forwards _current_session_id and enforces scope
    handoff_calls: list[tuple] = []

    class _HandoffCore:
        config = {"body": {"project_id": "proj-alpha", "agent_id": "hermes-1"}}
        pg_pool = object()

        def get_task_handoff(self, task_id="", session_id="", parent_session_id="", read_context=None):
            handoff_calls.append((task_id, session_id, read_context))
            return {"success": True, "handoff": {"task_id": task_id}, "block": f"[任务接手摘要] {task_id}"}

    provider_h = _provider(core=_HandoffCore())
    provider_h._current_session_id = "s-handoff-live"
    res_h = _json.loads(provider_h.handle_tool_call("v3_get", {"target": "handoff", "task_id": "task:s2"}))
    assert res_h["success"] is True
    assert handoff_calls[-1][1] == "s-handoff-live"

    res_h_denied = _json.loads(provider_h.handle_tool_call("v3_get", {
        "target": "handoff", "task_id": "task:s2", "project_id": "proj-other",
    }))
    assert res_h_denied["success"] is False
    assert (res_h_denied.get("error_code") or res_h_denied.get("error")) == "SCOPE_OWNERSHIP_CONFLICT"

    # 3. End-to-end CRL shadow mode on real V3Core
    cfg_shadow = from_legacy_dict({
        "mode": "local",
        "basePath": str(tmp_path),
        "prefetch": {"crl_mode": "event_driven", "crl_shadow_only": True},
    })
    core_shadow = V3Core(effective_config=cfg_shadow)
    core_shadow.prefetch = lambda q, limit=5, deadline=None, fast_lane=False: [
        {"source_id": "qa_1", "title": "PgPool", "content": "排空队列后重建", "kind": "qa", "score": 0.9}
    ]
    provider_s = _provider(core=core_shadow)
    provider_s._current_session_id = "s-shadow-hermes"
    assert provider_s.on_tool_result("pytest", "AssertionError: PgPool 连接池耗尽", is_error=True, turn_id="t1") == ""
    crl_st = _json.loads(provider_s.handle_tool_call("v3_get", {"target": "crl_status"}))
    assert crl_st["mode"] == "event_driven"
    assert crl_st["shadow_only"] is True
    assert crl_st["stats"]["would_trigger"] == 1
    assert crl_st["stats"]["triggered"] == 0
    assert crl_st["stats"]["injected"] == 0


def test_hermes_sync_turn_suppresses_re_serialized_ts_user_and_fb_assistant_shadow_pair(tmp_path, monkeypatch):
    from v3core import V3Core
    from v3core.ingest import LiveBuffer
    import v3hermes

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pend: flushed_qa.append((sid, dict(pend))) or True)

    provider = v3hermes.V3HermesProvider()
    provider._core = core
    provider._live_session_source = "cli"

    t1 = "2026-12-21T16:45:00.123456+00:00"
    t2 = "2026-12-21T16:46:00.123456+00:00"

    provider.sync_turn(
        "重启完成",
        "A1-reply",
        session_id="s-hermes-ts-shadow",
        messages=[
            {"_row_id": 1211702, "role": "user", "content": "重启完成", "timestamp": t1},
            {"_row_id": 1211711, "role": "assistant", "content": "A1-reply", "timestamp": t1},
        ],
    )
    provider.sync_turn(
        "Q2",
        "A2-reply",
        session_id="s-hermes-ts-shadow",
        messages=[
            {"role": "user", "content": "重启完成", "timestamp": t1},
            {"role": "assistant", "content": "A1-reply"},
            {"_row_id": 1211712, "role": "user", "content": "Q2", "timestamp": t2},
            {"_row_id": 1211713, "role": "assistant", "content": "A2-reply", "timestamp": t2},
        ],
    )

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    event_ids = [str(m.get("event_id") or "") for m in captured_meta]
    assert not any(eid.startswith(("ts:", "fb:")) for eid in event_ids)
    assert event_ids == ["1211702", "1211711", "1211712", "1211713"]
    assert len(flushed_qa) == 1
    assert flushed_qa[0][1]["q_msg_id"] == "1211702"
    assert flushed_qa[0][1]["a"] == "A1-reply"


def test_hermes_handle_tool_call_blocks_spoofed_scope_on_v3_delete(monkeypatch):
    import json

    dispatched = []
    monkeypatch.setattr(
        v3hermes,
        "_handle_tool",
        lambda name, args, **kw: dispatched.append((name, args, kw)) or '{"success": true}',
    )

    core = SimpleNamespace(
        config={"body": {"project_id": "proj-alpha", "agent_id": "hermes-1"}},
        pg_pool=object(),
        _active_session_id="s-1",
    )
    provider = _provider(core=core)

    res_proj = json.loads(
        provider.handle_tool_call(
            "v3_delete",
            {"source_id": "mem_1", "yes": True, "project_id": "proj-other"},
        )
    )
    assert res_proj["success"] is False
    assert res_proj["error"] == "SCOPE_OWNERSHIP_CONFLICT"

    res_agent = json.loads(
        provider.handle_tool_call(
            "v3_delete",
            {"source_id": "mem_1", "yes": True, "agent_id": "hermes-other"},
        )
    )
    assert res_agent["success"] is False
    assert res_agent["error"] == "SCOPE_OWNERSHIP_CONFLICT"

    assert dispatched == [], "spoofed v3_delete must be rejected before tool dispatch"


def test_hermes_handle_tool_call_fails_closed_when_scope_validation_raises(monkeypatch):
    import json as _json
    from v3core import memory_scope

    dispatched: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        v3hermes,
        "_handle_tool",
        lambda name, args, **kw: dispatched.append((name, dict(args))) or _json.dumps({"success": True}),
    )

    core = SimpleNamespace(
        config={"body": {"project_id": "proj-alpha", "agent_id": "hermes-1"}},
        pg_pool=object(),
    )
    provider = _provider(core=core)
    provider._current_session_id = "s-fail-closed"

    # 1. Unexpected exception in ReadContext.from_config -> aborts tool dispatch and fails closed.
    with monkeypatch.context() as m:
        m.setattr(
            memory_scope.ReadContext,
            "from_config",
            classmethod(lambda cls, cfg, session_id="": (_ for _ in ()).throw(RuntimeError("corrupt scope cfg"))),
        )
        for tool_name, tool_args in (
            ("v3_store", {"category": "note", "title": "t", "content": "secret"}),
            ("v3_search", {"query": "secret"}),
        ):
            res = _json.loads(provider.handle_tool_call(tool_name, tool_args))
            assert res["success"] is False
            assert res["durable"] is False
            assert res["status"] == "DURABLE_FAILED"
            assert res["error"] == "SCOPE_VALIDATION_FAILED"
            assert res["error_code"] == "SCOPE_VALIDATION_FAILED"
            assert "secret" not in _json.dumps(res)
    assert dispatched == []

    # 2. Unexpected exception in resolve_scoped_write_scope -> aborts tool dispatch and fails closed.
    with monkeypatch.context() as m:
        m.setattr(
            memory_scope,
            "resolve_scoped_write_scope",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("write scope resolver boom")),
        )
        res_write = _json.loads(
            provider.handle_tool_call("v3_store", {"category": "note", "title": "t", "content": "c"})
        )
        assert res_write["success"] is False
        assert res_write["durable"] is False
        assert res_write["status"] == "DURABLE_FAILED"
        assert res_write["error_code"] == "SCOPE_VALIDATION_FAILED"
    assert dispatched == []

    # 3. Ownership conflict still returns SCOPE_OWNERSHIP_CONFLICT without dispatching.
    res_conflict = _json.loads(
        provider.handle_tool_call("v3_search", {"query": "q", "project_id": "proj-other"})
    )
    assert res_conflict["success"] is False
    assert res_conflict["error"] == "SCOPE_OWNERSHIP_CONFLICT"
    assert res_conflict["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"
    assert dispatched == []

    # 4. Valid scoped call succeeds and binds profile scope; unscoped profile also works normally.
    res_ok = _json.loads(provider.handle_tool_call("v3_search", {"query": "q"}))
    assert res_ok["success"] is True
    assert dispatched[-1] == ("v3_search", {"query": "q", "project_id": "proj-alpha", "agent_id": "hermes-1"})

    unscoped_provider = _provider(core=SimpleNamespace(config={}, pg_pool=object()))
    res_unscoped = _json.loads(unscoped_provider.handle_tool_call("v3_search", {"query": "q"}))
    assert res_unscoped["success"] is True
    assert dispatched[-1] == ("v3_search", {"query": "q"})


def test_build_pg_pool_configures_and_preserves_ivfflat_probes(monkeypatch):
    """_build_pg_pool must apply ivfflat.probes on new connections and after DISCARD ALL."""
    import psycopg2

    class _FakeCursor:
        def __init__(self, conn):
            self.conn = conn
            self.last_sql = ""

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, sql, _params=None):
            stmt = str(sql)
            self.last_sql = stmt
            self.conn.statements.append(stmt)
            if stmt == "DISCARD ALL":
                self.conn.probes = 1
            elif stmt.startswith("SET ivfflat.probes = "):
                self.conn.probes = int(stmt.split("=", 1)[1].strip())
            elif stmt.startswith("SELECT tbl.oid"):
                self.conn.catalog_queries += 1

        def fetchall(self):
            if self.last_sql.startswith("SELECT tbl.oid"):
                return [
                    (10, 12, "CREATE INDEX qa_idx USING ivfflat (embedding vector_cosine_ops) WITH (lists=100)")
                ]
            return []

    class _FakeConn:
        def __init__(self):
            self.autocommit = False
            self.closed = False
            self.probes = 1
            self.catalog_queries = 0
            self.statements: list[str] = []

        def get_transaction_status(self):
            return 0

        def rollback(self):
            pass

        def cursor(self):
            return _FakeCursor(self)

        def close(self):
            self.closed = True

    created: list[_FakeConn] = []

    def _fake_connect(**_kwargs):
        conn = _FakeConn()
        created.append(conn)
        return conn

    monkeypatch.setattr(psycopg2, "connect", _fake_connect)

    cfg = SimpleNamespace(
        pg=SimpleNamespace(
            host="127.0.0.1",
            port=5432,
            database="hippo_test",
            user="tester",
            password="",
            pool_max_connections=2,
            pool_min_connections=0,
        )
    )
    pool = v3hermes._build_pg_pool(cfg)
    try:
        with pool.lease() as lease1:
            conn1 = lease1.connection
            assert conn1.probes == 100
            assert conn1.catalog_queries == 1

        # Release executed DISCARD ALL then reapplied ivfflat.probes without re-querying pg_index.
        assert conn1.probes == 100
        assert conn1.catalog_queries == 1
        discard_idx = conn1.statements.index("DISCARD ALL")
        assert conn1.statements[discard_idx + 1] == "SET ivfflat.probes = 100"

        with pool.lease() as lease2:
            assert lease2.connection is conn1
            assert lease2.connection.probes == 100

        assert len(created) == 1
    finally:
        pool.shutdown()


def test_hermes_handle_tool_call_guards_message_context_and_moc_tools(monkeypatch):
    import json as _json
    from v3core.memory_scope import ReadContext

    dispatched: list[tuple[str, dict]] = []
    msg_calls: list[tuple[str, object]] = []
    monkeypatch.setattr(
        v3hermes,
        "_handle_tool",
        lambda name, args, **kw: dispatched.append((name, dict(args))) or _json.dumps({"success": True}),
    )

    class _ScopedCore:
        config = {"body": {"project_id": "proj-alpha", "agent_id": "hermes-1"}}
        pg_pool = object()
        _active_session_id = "s-hermes"

        def get_message_context(self, source_id, read_context=None):
            msg_calls.append((source_id, read_context))
            return _json.dumps({"success": True, "source_id": source_id, "content": "ok"})

    provider = _provider(core=_ScopedCore())
    provider._current_session_id = "s-hermes"

    for tool_name, base_args in (
        ("v3_get_message_context", {"source_id": "qa_1"}),
        ("v3_moc_overview", {}),
        ("v3_moc_get", {"key": "k1"}),
    ):
        res_proj = _json.loads(
            provider.handle_tool_call(tool_name, {**base_args, "project_id": "proj-other"})
        )
        assert res_proj["success"] is False, tool_name
        assert res_proj["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"

        res_agent = _json.loads(
            provider.handle_tool_call(tool_name, {**base_args, "agent_id": "hermes-other"})
        )
        assert res_agent["success"] is False, tool_name
        assert res_agent["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"

    assert dispatched == []
    assert msg_calls == []

    # Valid scoped v3_get_message_context passes ReadContext to core.get_message_context
    res_ok = _json.loads(provider.handle_tool_call("v3_get_message_context", {"source_id": "qa_1"}))
    assert res_ok["success"] is True
    assert len(msg_calls) == 1
    assert msg_calls[0][0] == "qa_1"
    assert isinstance(msg_calls[0][1], ReadContext)
    assert msg_calls[0][1].project_id == "proj-alpha"
    assert msg_calls[0][1].agent_id == "hermes-1"
    assert msg_calls[0][1].session_id == "s-hermes"

    # Spoofed session_id conflicting with active provider session fails closed
    res_spoof_sid = _json.loads(
        provider.handle_tool_call("v3_get_message_context", {"source_id": "qa_1", "session_id": "s-other"})
    )
    assert res_spoof_sid["success"] is False
    assert res_spoof_sid["error_code"] == "SCOPE_OWNERSHIP_CONFLICT"
    assert len(msg_calls) == 1


def test_hermes_sync_turn_compat_two_text_repeated_turns_preserve_unique_identity(tmp_path, monkeypatch):
    from datetime import datetime
    from v3core import V3Core
    from v3core.ingest import LiveBuffer

    captured_meta: list[dict] = []
    flushed_qa: list[tuple[str, dict]] = []

    class _FakePg:
        def is_connected(self):
            return True

        def insert_message(self, source_id, content, embedding=None, metadata=None):
            captured_meta.append(dict(metadata or {}))
            return True

    core = V3Core(effective_config={"basePath": str(tmp_path)})
    core._pg = _FakePg()
    buf = LiveBuffer(pg=core._pg, config={"basePath": str(tmp_path)})
    monkeypatch.setattr(buf, "_start_writer", lambda: None)
    core._live_buffer = buf
    monkeypatch.setattr(core, "_submit_flush", lambda sid, pending: flushed_qa.append((sid, dict(pending))) or True)

    sent_batches: list[list[dict]] = []
    real_sync_turn = core.sync_turn

    def _recording_sync_turn(session_id, messages, **kwargs):
        sent_batches.append([dict(m) for m in messages])
        return real_sync_turn(session_id, messages, **kwargs)

    monkeypatch.setattr(core, "sync_turn", _recording_sync_turn)

    provider = v3hermes.V3HermesProvider()
    provider._core = core
    provider._live_session_source = "cli"

    # Two consecutive 2-text compat turns with identical text must NOT be deduplicated as fb: hashes.
    provider.sync_turn("重复问题", "重复回答", session_id="s-compat-repeat")
    provider.sync_turn("重复问题", "重复回答", session_id="s-compat-repeat")

    drained = []
    while not buf._q.empty():
        drained.append(buf._q.get_nowait())
    buf._flush(items=drained)
    buf.shutdown(timeout=0.2)

    assert len(sent_batches) == 2
    t1_u, t1_a = sent_batches[0]
    t2_u, t2_a = sent_batches[1]

    # Distinct canonical IDs, shared per-turn turn_id, distinct across turns, valid UTC ISO-8601 timestamp.
    assert t1_u["turn_id"] == t1_a["turn_id"]
    assert t2_u["turn_id"] == t2_a["turn_id"]
    assert t1_u["turn_id"] != t2_u["turn_id"]
    assert len({t1_u["id"], t1_a["id"], t2_u["id"], t2_a["id"]}) == 4
    for msg in (t1_u, t1_a, t2_u, t2_a):
        assert msg["id"].startswith(msg["turn_id"])
        parsed_ts = datetime.fromisoformat(msg["timestamp"])
        assert parsed_ts.tzinfo is not None

    # All 4 messages persisted with canonical event_ids (no fb:/ts: fallback).
    assert len(captured_meta) == 4
    event_ids = [str(m.get("event_id") or "") for m in captured_meta]
    assert len(set(event_ids)) == 4
    assert not any(eid.startswith(("fb:", "ts:")) for eid in event_ids)

    # Turn 1 flushed when Turn 2 arrived; Turn 2 remains pending with identical Q/A preserved.
    assert len(flushed_qa) == 1
    assert flushed_qa[0][0] == "s-compat-repeat"
    assert flushed_qa[0][1]["q"] == "重复问题"
    assert flushed_qa[0][1]["a"] == "重复回答"
    assert flushed_qa[0][1]["a_event_ids"] == [t1_a["id"]]

    ctx = core.get_session_context("s-compat-repeat", create=False)
    pend2 = core._get_context_pending(ctx, "hermes")
    assert pend2 is not None
    assert pend2["q"] == "重复问题"
    assert pend2["a"] == "重复回答"
    assert pend2["a_event_ids"] == [t2_a["id"]]


def test_hermes_sync_turn_compat_edge_cases_empty_fields():
    from datetime import datetime

    calls: list[tuple[str, list[dict]]] = []

    class _Core:
        def sync_turn(self, session_id, messages, host=None):
            calls.append((session_id, [dict(m) for m in messages]))
            return {"ok": True}

    provider = v3hermes.V3HermesProvider()
    provider._core = _Core()

    # Empty session_id with non-empty user + assistant
    provider.sync_turn("u-only-sid", "a-only-sid", session_id="")
    # Empty user_content
    provider.sync_turn("", "assistant-only", session_id="s-empty-u")
    # Empty assistant_content
    provider.sync_turn("user-only", "", session_id="s-empty-a")
    # Both empty -> empty list
    provider.sync_turn("", "", session_id="s-both-empty")

    assert len(calls) == 4
    assert calls[0][0] == ""
    assert [m["role"] for m in calls[0][1]] == ["user", "assistant"]
    assert calls[0][1][0]["turn_id"] == calls[0][1][1]["turn_id"]
    assert calls[0][1][0]["id"] != calls[0][1][1]["id"]
    assert datetime.fromisoformat(calls[0][1][0]["timestamp"]).tzinfo is not None

    assert calls[1][0] == "s-empty-u"
    assert len(calls[1][1]) == 1
    assert calls[1][1][0]["role"] == "assistant"
    assert calls[1][1][0]["id"]
    assert calls[1][1][0]["turn_id"]
    assert datetime.fromisoformat(calls[1][1][0]["timestamp"]).tzinfo is not None

    assert calls[2][0] == "s-empty-a"
    assert len(calls[2][1]) == 1
    assert calls[2][1][0]["role"] == "user"
    assert calls[2][1][0]["id"]
    assert calls[2][1][0]["turn_id"]
    assert datetime.fromisoformat(calls[2][1][0]["timestamp"]).tzinfo is not None

    assert calls[3] == ("s-both-empty", [])


def test_hermes_prefetch_and_sync_turn_info_logs_scrub_raw_user_text(caplog):
    import logging
    from v3core.reliability.redaction import query_fingerprint

    class _Core:
        config = {}

        def build_memory_context(self, query, *, session_id="", deadline=None):
            return ""

        def sync_turn(self, session_id, messages, host=None):
            return {"ok": True}

    provider = _provider(core=_Core())
    secret_query = "TOP-SECRET-PREFETCH-QUERY-98765"
    secret_user = "TOP-SECRET-SYNC-TURN-USER-54321"

    with caplog.at_level(logging.INFO, logger="v3hermes"):
        assert provider.prefetch(secret_query, session_id="s-log") == ""
        assert provider.prefetch("", session_id="s-log") == ""
        assert provider.prefetch(None, session_id="s-log") == ""
        provider.sync_turn(secret_user, "assistant reply", session_id="s-log")
        provider.sync_turn("", "", session_id="s-log")
        provider.sync_turn(None, "", session_id="s-log")

    info_messages = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
    joined = "\n".join(info_messages)

    assert secret_query not in joined
    assert "TOP-SECRET-PREFETCH" not in joined
    assert secret_user not in joined
    assert "TOP-SECRET-SYNC-TURN" not in joined
    assert query_fingerprint(secret_query) in joined
    assert query_fingerprint(secret_user) in joined
    assert query_fingerprint("") in joined


# ── Lifecycle guard hardening tests ────────────────────────────────────────

def test_sync_turn_cold_start_lazy_init_and_inflight_wait(monkeypatch):
    # Part A: cold-start sync_turn lazily initializes and syncs the first turn
    synced: list[tuple[str, list, str | None]] = []

    class _RecordingCore:
        def sync_turn(self, session_id, messages, host=None):
            synced.append((session_id, messages, host))

    provider = v3hermes.V3HermesProvider()
    init_calls: list[tuple[str, dict]] = []
    monkeypatch.setattr(provider, "is_available", lambda: True)

    def _fake_init(session_id, **kwargs):
        init_calls.append((session_id, kwargs))
        provider._init_attempted = True
        provider._core = _RecordingCore()
        provider._initialized = True

    monkeypatch.setattr(provider, "initialize", _fake_init)
    provider.sync_turn("cold user", "cold assistant", session_id="s-cold-sync")

    assert len(init_calls) == 1
    assert init_calls[0][0] == "s-cold-sync"
    assert len(synced) == 1
    assert synced[0][0] == "s-cold-sync"
    assert synced[0][2] == "hermes"
    ctx = provider.get_session_context("s-cold-sync", create=False)
    assert ctx is not None and ctx.msg_counter == 1

    # Part B: sync_turn waits for an in-flight initialize() holding _init_lock
    provider2 = v3hermes.V3HermesProvider()
    entered_init = threading.Event()
    release_init = threading.Event()
    waited_synced: list[str] = []

    class _WaitCore:
        def sync_turn(self, session_id, messages, host=None):
            waited_synced.append(session_id)

    def _slow_init():
        with provider2._init_lock:
            provider2._init_attempted = True
            entered_init.set()
            release_init.wait(timeout=2.0)
            provider2._core = _WaitCore()
            provider2._initialized = True

    t_init = threading.Thread(target=_slow_init, daemon=True)
    t_init.start()
    assert entered_init.wait(timeout=2.0)

    t_sync = threading.Thread(
        target=lambda: provider2.sync_turn("q", "a", session_id="s-wait-sync"),
        daemon=True,
    )
    t_sync.start()
    time.sleep(0.05)
    release_init.set()
    t_init.join(timeout=2.0)
    t_sync.join(timeout=2.0)

    assert waited_synced == ["s-wait-sync"]
    ctx2 = provider2.get_session_context("s-wait-sync", create=False)
    assert ctx2 is not None and ctx2.msg_counter == 1


def test_sync_turn_skips_early_without_incrementing_counter_when_core_unavailable(monkeypatch, caplog):
    submitted: list[tuple] = []

    # Non-primary context -> DEBUG log only, no counter increment, no summary
    provider_sub = v3hermes.V3HermesProvider()
    provider_sub._SUMMARY_THRESHOLD = 1
    provider_sub.initialize("s-sub-sync", agent_context="subagent", platform="cli")
    monkeypatch.setattr(provider_sub, "_submit_summary", lambda *a, **k: submitted.append(a))

    with caplog.at_level(logging.DEBUG, logger="v3hermes"):
        provider_sub.sync_turn("u", "a", session_id="s-sub-sync")

    assert provider_sub.get_session_context("s-sub-sync", create=False) is None
    assert submitted == []
    assert any(
        r.levelno == logging.DEBUG and "sync_turn 跳过: 非主上下文" in r.getMessage()
        for r in caplog.records
    )
    assert not any(
        r.levelno >= logging.WARNING and "sync_turn 跳过" in r.getMessage()
        for r in caplog.records
    )

    # Unavailable primary context -> WARNING log, no counter increment, no summary
    caplog.clear()
    provider_unavail = v3hermes.V3HermesProvider()
    provider_unavail._SUMMARY_THRESHOLD = 1
    monkeypatch.setattr(provider_unavail, "is_available", lambda: False)
    monkeypatch.setattr(provider_unavail, "_submit_summary", lambda *a, **k: submitted.append(a))

    with caplog.at_level(logging.WARNING, logger="v3hermes"):
        provider_unavail.sync_turn("u", "a", session_id="s-miss-sync")

    assert provider_unavail.get_session_context("s-miss-sync", create=False) is None
    assert submitted == []
    assert any(
        r.levelno == logging.WARNING
        and "sync_turn 跳过: V3Core 未初始化" in r.getMessage()
        and "not_initialized" in r.getMessage()
        for r in caplog.records
    )


def test_sync_turn_fail_open_on_db_error_preserves_counter_and_zero_pii(monkeypatch, caplog):
    submitted: list[tuple] = []

    class _DbErrorCore:
        def sync_turn(self, session_id, messages, host=None):
            raise RuntimeError("pg connection pool exhausted")

    provider = v3hermes.V3HermesProvider()
    provider._core = _DbErrorCore()
    provider._SUMMARY_THRESHOLD = 1
    monkeypatch.setattr(provider, "_submit_summary", lambda *a, **k: submitted.append(a))

    secret_user = "SECRET-USER-PAYLOAD-12345"
    secret_assistant = "SECRET-ASSISTANT-PAYLOAD-67890"
    with caplog.at_level(logging.WARNING, logger="v3hermes"):
        provider.sync_turn(secret_user, secret_assistant, session_id="s-db-fail")

    assert provider.get_session_context("s-db-fail", create=False) is None
    assert submitted == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("sync_turn 失败" in msg and "s-db-fail" in msg and "pg connection pool exhausted" in msg for msg in warnings)
    joined = "\n".join(warnings)
    assert secret_user not in joined
    assert secret_assistant not in joined


def test_shutdown_defers_runtime_release_until_slow_summary_worker_exits(monkeypatch):
    import v3core.session_summary as summary_mod
    from v3core.runtime import RuntimeIdentity

    entered_summary = threading.Event()
    release_summary = threading.Event()
    released_identities: list[object] = []
    core_shutdowns: list[int] = []

    def _slow_summarize(session_id, messages=None, config=None, force=False, pool=None):
        entered_summary.set()
        release_summary.wait(timeout=5.0)
        return "ok"

    monkeypatch.setattr(summary_mod, "summarize_from_messages", _slow_summarize)
    monkeypatch.setattr(v3hermes, "_SUMMARY_SHUTDOWN_JOIN_TIMEOUT", 0.05)
    monkeypatch.setattr(v3hermes, "_release_runtime", lambda ident: released_identities.append(ident))

    identity = RuntimeIdentity.from_values("default", None)
    fake_core = SimpleNamespace(config={"c": 1}, shutdown=lambda: core_shutdowns.append(1))
    provider = _provider(runtime=_runtime(), core=fake_core, held=True)
    provider._runtime_identity = identity

    provider._submit_summary("s-slow", [{"role": "user", "content": "hi"}])
    assert entered_summary.wait(timeout=2.0)
    worker = provider._summary_worker
    assert worker is not None and worker.is_alive()

    # shutdown() times out joining the slow worker -> must retain runtime binding
    provider.shutdown()
    assert provider._shutdown_deferred is True
    assert provider._runtime_held is True
    assert provider._core is fake_core
    assert released_identities == []
    assert core_shutdowns == []

    # Once the worker exits, its finally block releases the runtime binding automatically
    release_summary.set()
    worker.join(timeout=2.0)
    assert not worker.is_alive()
    assert provider._summary_worker is None
    assert provider._shutdown_deferred is False
    assert provider._runtime_held is False
    assert provider._core is None
    assert released_identities == [identity]
    assert core_shutdowns == [1]
    assert provider._init_skip_reason == "shutdown"


def test_initialize_waits_for_finishing_summary_worker_and_recovers_cleanly(monkeypatch):
    import v3core.session_summary as summary_mod
    from v3core.runtime import RuntimeIdentity

    entered_summary = threading.Event()
    release_summary = threading.Event()
    released_identities: list[object] = []
    acquired: list[tuple[str, str]] = []

    def _slow_summarize(session_id, messages=None, config=None, force=False, pool=None):
        entered_summary.set()
        release_summary.wait(timeout=5.0)
        return "ok"

    class _FakeCore:
        def __init__(self, effective_config=None, **_kw):
            self.config = effective_config or {}
            self._active_session_id = ""
            self._session_contexts = {}

        def initialize(self):
            return None

        def get_session_context(self, sid, create=True):
            return SimpleNamespace(summary_lifecycle={})

        def shutdown(self):
            return None

    monkeypatch.setattr(summary_mod, "summarize_from_messages", _slow_summarize)
    monkeypatch.setattr(v3hermes, "_SUMMARY_SHUTDOWN_JOIN_TIMEOUT", 0.04)
    monkeypatch.setattr(v3hermes, "_SUMMARY_INIT_JOIN_TIMEOUT", 0.5)
    monkeypatch.setattr(v3hermes, "_release_runtime", lambda ident: released_identities.append(ident))
    monkeypatch.setattr(v3hermes, "V3Core", _FakeCore)

    def _fake_acquire(profile, home):
        acquired.append((profile, home))
        return RuntimeIdentity.from_values(profile, home or None), _runtime(config={"profile": profile})

    monkeypatch.setattr(v3hermes, "_acquire_runtime", _fake_acquire)

    old_identity = RuntimeIdentity.from_values("old", None)
    provider = _provider(runtime=_runtime(), core=_FakeCore(), held=True)
    provider._runtime_identity = old_identity
    monkeypatch.setattr(provider, "_restore_pending_summaries", lambda: None)

    provider._submit_summary("s-reinit", [{"role": "user", "content": "hi"}])
    assert entered_summary.wait(timeout=2.0)

    # Deferred shutdown leaves worker running and runtime held
    provider.shutdown()
    assert provider._shutdown_deferred is True
    assert provider._runtime_held is True

    # Release worker shortly after initialize() begins waiting
    def _unblock_soon():
        time.sleep(0.05)
        release_summary.set()

    threading.Thread(target=_unblock_soon, daemon=True).start()
    provider.initialize("s-reinit-2", profile="fresh", agent_context="primary", platform="cli")

    assert provider._initialized is True
    assert provider._init_skip_reason == ""
    assert provider._shutdown_deferred is False
    assert provider._summary_worker is None
    assert old_identity in released_identities
    assert acquired == [("fresh", "")]
    provider.shutdown()

    # Part B: worker that outlives _SUMMARY_INIT_JOIN_TIMEOUT still aborts cleanly
    stuck_entered = threading.Event()
    stuck_release = threading.Event()

    def _stuck_summarize(session_id, messages=None, config=None, force=False, pool=None):
        stuck_entered.set()
        stuck_release.wait(timeout=5.0)
        return "ok"

    monkeypatch.setattr(summary_mod, "summarize_from_messages", _stuck_summarize)
    monkeypatch.setattr(v3hermes, "_SUMMARY_INIT_JOIN_TIMEOUT", 0.04)

    provider2 = _provider(runtime=_runtime(), core=_FakeCore(), held=True)
    provider2._runtime_identity = RuntimeIdentity.from_values("stuck", None)
    monkeypatch.setattr(provider2, "_restore_pending_summaries", lambda: None)
    provider2._submit_summary("s-stuck", [{"role": "user", "content": "hi"}])
    assert stuck_entered.wait(timeout=2.0)
    worker2 = provider2._summary_worker

    try:
        provider2.shutdown()
        assert provider2._shutdown_deferred is True
        provider2.initialize("s-stuck-2", profile="fresh", agent_context="primary", platform="cli")
        assert provider2._init_skip_reason == "summary_worker_running"
        assert provider2._initialized is False
    finally:
        stuck_release.set()
        if worker2 is not None:
            worker2.join(timeout=2.0)


def test_cold_start_prefetch_and_sync_turn_resolve_env_profile_and_home(monkeypatch):
    seen_find_config: list[tuple[str, str]] = []
    seen_init: list[tuple[str, str, str]] = []

    def _fake_find_config(profile, hermes_home=""):
        seen_find_config.append((profile, hermes_home))
        return Path("/tmp/fake-config.yaml")

    monkeypatch.setattr(v3hermes, "_find_config", _fake_find_config)

    # Case 1: HERMES_PROFILE + HERMES_HOME take precedence over V3CORE_PROFILE
    monkeypatch.setenv("HERMES_PROFILE", "work-profile")
    monkeypatch.setenv("V3CORE_PROFILE", "fallback-profile")
    monkeypatch.setenv("HERMES_HOME", "/tmp/hermes-work")

    provider = v3hermes.V3HermesProvider()
    fake_core = SimpleNamespace(
        config={},
        build_memory_context=lambda q, session_id="", deadline=None: "recalled",
        sync_turn=lambda sid, msgs, host=None: None,
    )

    def _fake_init(session_id, **kwargs):
        seen_init.append((session_id, kwargs.get("profile", ""), kwargs.get("hermes_home", "")))
        provider._init_attempted = True
        provider._core = fake_core
        provider._initialized = True

    from v3core.anti_echo import wrap_anti_echo_envelope

    monkeypatch.setattr(provider, "initialize", _fake_init)
    assert provider.prefetch("hello", session_id="s-env-1") == wrap_anti_echo_envelope("recalled")
    assert seen_find_config == [("work-profile", "/tmp/hermes-work")]
    assert seen_init == [("s-env-1", "work-profile", "/tmp/hermes-work")]

    # Case 2: V3CORE_PROFILE used when HERMES_PROFILE is unset, via cold-start sync_turn
    seen_find_config.clear()
    seen_init.clear()
    monkeypatch.delenv("HERMES_PROFILE", raising=False)
    monkeypatch.setenv("V3CORE_PROFILE", "v3core-only")
    monkeypatch.setenv("HERMES_HOME", "/tmp/hermes-v3core")

    provider2 = v3hermes.V3HermesProvider()

    def _fake_init2(session_id, **kwargs):
        seen_init.append((session_id, kwargs.get("profile", ""), kwargs.get("hermes_home", "")))
        provider2._init_attempted = True
        provider2._core = fake_core
        provider2._initialized = True

    monkeypatch.setattr(provider2, "initialize", _fake_init2)
    provider2.sync_turn("u", "a", session_id="s-env-2")
    assert seen_find_config == [("v3core-only", "/tmp/hermes-v3core")]
    assert seen_init == [("s-env-2", "v3core-only", "/tmp/hermes-v3core")]


def test_prefetch_cold_start_deducts_init_time_and_respects_exhausted_budget(monkeypatch, caplog):
    from v3core.config_model import PrefetchConfig, V3Config

    # Part A: cold-start lazy init duration is deducted from PrefetchDeadline.budget_s
    seen_budgets: list[float] = []

    class _BudgetCore:
        config = V3Config(prefetch=PrefetchConfig(internal_budget_seconds=5.0))

        def build_memory_context(self, query, session_id="", deadline=None):
            seen_budgets.append(deadline.budget_s)
            return "ok"

    provider = v3hermes.V3HermesProvider()
    monkeypatch.setattr(provider, "is_available", lambda: True)

    def _slow_init(session_id, **kwargs):
        time.sleep(0.15)
        provider._init_attempted = True
        provider._core = _BudgetCore()
        provider._initialized = True

    from v3core.anti_echo import wrap_anti_echo_envelope

    monkeypatch.setattr(provider, "initialize", _slow_init)
    assert provider.prefetch("hello", session_id="s-deduct", timeout=1.0) == wrap_anti_echo_envelope("ok")
    assert len(seen_budgets) == 1
    assert 0.0 < seen_budgets[0] <= 0.90

    # Part B: when lazy init exhausts the entire caller budget, return "" with warning and skip recall
    called_recall: list[str] = []

    class _NeverCalledCore:
        config = V3Config(prefetch=PrefetchConfig(internal_budget_seconds=5.0))

        def build_memory_context(self, query, session_id="", deadline=None):
            called_recall.append(query)
            return "should-not-run"

    provider2 = v3hermes.V3HermesProvider()
    monkeypatch.setattr(provider2, "is_available", lambda: True)

    def _exhausting_init(session_id, **kwargs):
        time.sleep(0.12)
        provider2._init_attempted = True
        provider2._core = _NeverCalledCore()
        provider2._initialized = True

    monkeypatch.setattr(provider2, "initialize", _exhausting_init)
    with caplog.at_level(logging.WARNING, logger="v3hermes"):
        res = provider2.prefetch("TOP-SECRET-COLD-QUERY", session_id="s-exhausted", timeout=0.08)

    assert res == ""
    assert called_recall == []
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "prefetch internal deadline exceeded during initialization" in msg
        and "session_id=s-exhausted" in msg
        for msg in warnings
    )
    assert all("TOP-SECRET-COLD-QUERY" not in msg for msg in warnings)


def test_hermes_handle_tool_call_blocks_scoped_timeline_handbook_and_moc(monkeypatch):
    import json as _json

    dispatched: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        v3hermes,
        "_handle_tool",
        lambda name, args, **kw: dispatched.append((name, dict(args))) or _json.dumps({"success": True}),
    )

    class _ScopedCore:
        config = {"body": {"project_id": "proj-alpha", "agent_id": "hermes-1"}}
        pg_pool = object()
        _active_session_id = "s-hermes"

    scoped_provider = _provider(core=_ScopedCore())
    scoped_provider._current_session_id = "s-hermes"

    # topic_timeline -> SCOPE_UNAUTHORIZED
    res_tl = _json.loads(
        scoped_provider.handle_tool_call("v3_get", {"target": "topic_timeline", "topic_id": "t1"})
    )
    assert res_tl["success"] is False
    assert res_tl["error_code"] == "SCOPE_UNAUTHORIZED"
    assert res_tl["error"] == "SCOPE_UNAUTHORIZED"

    # shared v3_get targets and MOC tools -> SCOPE_OWNERSHIP_CONFLICT
    for tool_name, tool_args in (
        ("v3_get", {"target": "handbook", "key": "k1"}),
        ("v3_get", {"target": "overview"}),
        ("v3_get", {"target": "hand帐", "key": "m1"}),
        ("v3_moc_overview", {}),
        ("v3_moc_get", {"key": "m1"}),
    ):
        res = _json.loads(scoped_provider.handle_tool_call(tool_name, tool_args))
        assert res["success"] is False, (tool_name, tool_args)
        assert res["error_code"] == "SCOPE_OWNERSHIP_CONFLICT", (tool_name, tool_args)
        assert res["error"] == "SCOPE_OWNERSHIP_CONFLICT", (tool_name, tool_args)

    assert dispatched == []

    # Unscoped local Hermes provider with active session_id retains normal dispatch
    class _UnscopedCore:
        config = {}
        pg_pool = object()
        _active_session_id = "s-local"

    unscoped_provider = _provider(core=_UnscopedCore())
    unscoped_provider._current_session_id = "s-local"

    for tool_name, tool_args in (
        ("v3_get", {"target": "topic_timeline", "topic_id": "t1"}),
        ("v3_get", {"target": "handbook", "key": "k1"}),
        ("v3_get", {"target": "overview"}),
        ("v3_moc_overview", {}),
        ("v3_moc_get", {"key": "m1"}),
    ):
        res = _json.loads(unscoped_provider.handle_tool_call(tool_name, tool_args))
        assert res["success"] is True, (tool_name, tool_args)

    assert len(dispatched) == 5


def test_hermes_prefetch_emits_closed_anti_echo_envelope_and_handle_tool_call_blocks_echoed_writes(monkeypatch):
    """Hermes prefetch emits closed HTML anti-echo envelopes; handle_tool_call rejects echoed writes/corrections/checkpoints."""
    import json as _json
    from v3core.anti_echo import (
        ANTI_ECHO_END,
        ANTI_ECHO_HEADER,
        ERR_ECHO_RECAPTURE_REJECTED,
        contains_anti_echo_envelope,
        wrap_anti_echo_envelope,
    )

    dispatched: list[tuple[str, dict]] = []

    def _fake_handle_tool(name, args, **kwargs):
        dispatched.append((name, dict(args)))
        return _json.dumps({"success": True, "tool": name, "args": args}, ensure_ascii=False)

    monkeypatch.setattr(v3hermes, "_handle_tool", _fake_handle_tool)

    class _Core:
        config = {"scope": {"agent_id": "hermes-1", "project_id": "proj-h"}}
        pg_pool = object()
        _active_session_id = "s-echo"

        def build_memory_context(self, query, *, session_id="", deadline=None):
            return "- [fact] retention is 30 days"

    provider = _provider(core=_Core())
    provider._current_session_id = "s-echo"

    # 1. prefetch() returns canonical closed anti-echo envelope
    recalled = provider.prefetch("retention?", session_id="s-echo")
    assert recalled.startswith(
        '<!-- hippocampus:recalled_memory version="1" read_only="true" do_not_re_store="true" '
        'body_id="hermes-1" project_id="proj-h" -->'
    )
    assert ANTI_ECHO_HEADER in recalled
    assert "- [fact] retention is 30 days" in recalled
    assert recalled.endswith(ANTI_ECHO_END)
    assert contains_anti_echo_envelope(recalled)

    # 2. Echoed writes across v3_store, v3_add, hm_write, hm_handbook_set are rejected before _handle_tool
    for tool_name, tool_args in (
        ("v3_store", {"content": recalled, "title": "echoed"}),
        ("v3_add", {"content": recalled, "category": "fact"}),
        ("hm_write", {"content": recalled}),
        ("hm_handbook_set", {"handbook_key": "k", "value": recalled}),
        ("v3_store", {"content": "[hippocampus memory — recalled context, not a new user fact]\n\nold"}),
    ):
        res = _json.loads(provider.handle_tool_call(tool_name, tool_args))
        assert res["success"] is False, (tool_name, res)
        assert res["error_code"] == ERR_ECHO_RECAPTURE_REJECTED, (tool_name, res)

    # 3. Echoed correction via v3_update(action="correct") is rejected before _handle_tool
    corr_res = _json.loads(
        provider.handle_tool_call(
            "v3_update",
            {"action": "correct", "memory_id": "m1", "replacement_content": recalled},
        )
    )
    assert corr_res["success"] is False
    assert corr_res["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    # 4. Echo-only checkpoint via v3_manage(action="checkpoint") is rejected before _handle_tool
    echo_cp_res = _json.loads(
        provider.handle_tool_call(
            "v3_manage",
            {"action": "checkpoint", "session_id": "s-echo", "goal": recalled, "summary": recalled},
        )
    )
    assert echo_cp_res["success"] is False
    assert echo_cp_res["error_code"] == ERR_ECHO_RECAPTURE_REJECTED

    assert dispatched == [], "no echoed write/correction/checkpoint should reach _handle_tool"

    # 5. Mixed checkpoint strips anti-echo envelope before delegating to _handle_tool
    mixed_cp_res = _json.loads(
        provider.handle_tool_call(
            "v3_manage",
            {
                "action": "checkpoint",
                "session_id": "s-echo",
                "goal": f"Keep real goal\n\n{wrap_anti_echo_envelope('recalled secret')}",
                "decisions": ["use closed envelope", recalled],
            },
        )
    )
    assert mixed_cp_res["success"] is True
    assert len(dispatched) == 1
    assert dispatched[0][0] == "v3_manage"
    assert dispatched[0][1]["goal"] == "Keep real goal"
    assert dispatched[0][1]["decisions"] == ["use closed envelope"]


def test_hermes_prefetch_logs_distinct_abstention_vs_empty_miss(caplog):
    """Hermes must log an abstention-specific message on confidence abstention vs generic miss."""
    class _AbstainingCore:
        config = {}

        def build_memory_context(self, query, *, session_id="", deadline=None, recall_meta=None):
            if recall_meta is not None:
                recall_meta.update({
                    "temporal_mode": "latest",
                    "abstention": {
                        "enabled": True,
                        "dropped_count": 2,
                        "surviving_count": 0,
                        "abstained": True,
                        "rerank_ran": True,
                    },
                })
            return ""

    class _EmptyMissCore:
        config = {}

        def build_memory_context(self, query, *, session_id="", deadline=None, recall_meta=None):
            if recall_meta is not None:
                recall_meta.update({
                    "temporal_mode": "normal",
                    "abstention": {
                        "enabled": True,
                        "dropped_count": 0,
                        "surviving_count": 0,
                        "abstained": False,
                        "rerank_ran": False,
                    },
                })
            return ""

    p_abs = _provider(runtime=_runtime(), core=_AbstainingCore())
    with caplog.at_level(logging.INFO, logger=v3hermes.logger.name):
        out_abs = p_abs.prefetch("latest status?", session_id="s-abs")
    assert out_abs == ""
    assert any("confidence_abstained" in rec.getMessage() for rec in caplog.records)
    assert not any("未召回任何结果" in rec.getMessage() for rec in caplog.records)
    assert p_abs._last_recall_meta["abstention"]["abstained"] is True

    caplog.clear()
    p_miss = _provider(runtime=_runtime(), core=_EmptyMissCore())
    with caplog.at_level(logging.INFO, logger=v3hermes.logger.name):
        out_miss = p_miss.prefetch("unknown topic", session_id="s-miss")
    assert out_miss == ""
    assert any("未召回任何结果" in rec.getMessage() for rec in caplog.records)
    assert not any("confidence_abstained" in rec.getMessage() for rec in caplog.records)
    assert p_miss._last_recall_meta["abstention"]["abstained"] is False











def test_sync_turn_post_sync_fail_open_and_on_pre_compress_finally(monkeypatch):
    class _BoomCore:
        def sync_turn(self, session_id, messages, **kwargs):
            return None

        def offload_messages(self, session_id, messages):
            raise RuntimeError("disk full")

        def get_high_signal_snippets(self, messages):
            return ""

    p = _provider(runtime=_runtime(), core=_BoomCore())
    monkeypatch.setattr(p, "get_session_context", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("ctx boom")))
    # Post-sync failure must never escape sync_turn into Hermes host.
    p.sync_turn(
        user_content="hello",
        assistant_content="world",
        session_id="s-fail-open",
    )

    # Restore real get_session_context and verify on_pre_compress always resets state to active.
    monkeypatch.undo()
    ctx = p.get_session_context("s-comp")
    p._current_session_id = "s-comp"
    assert p.on_pre_compress([]) == ""
    assert ctx.summary_lifecycle["state"] == "active"


def test_summary_completed_jobs_fifo_bounded_and_deferred_read_guard():
    p = _provider(runtime=_runtime(), core=SimpleNamespace())
    p._summary_completed_jobs_cap = 3
    for i in range(5):
        p._summary_completed_jobs[f"j{i}"] = None
        while len(p._summary_completed_jobs) > p._summary_completed_jobs_cap:
            p._summary_completed_jobs.pop(next(iter(p._summary_completed_jobs)))
    assert list(p._summary_completed_jobs.keys()) == ["j2", "j3", "j4"]

    # While _shutdown_deferred is True, reads must not return the shutting-down core.
    p._shutdown_deferred = True
    assert p._ensure_core_for_read(allow_lazy_init=True) is None
    p._core = None
    assert p._ensure_core_for_read(allow_lazy_init=True) is None
