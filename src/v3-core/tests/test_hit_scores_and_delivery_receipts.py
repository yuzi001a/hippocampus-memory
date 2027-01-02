"""Offline tests for hit confidence score preservation and cross-host delivery receipts."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_V3CORE_ROOT = Path(__file__).resolve().parents[1]
if str(_V3CORE_ROOT) not in sys.path:
    sys.path.insert(0, str(_V3CORE_ROOT))


# ── 1. Hit confidence score serialization ───────────────────────────────────


def test_recall_hit_to_dict_preserves_and_omits_confidence_scores():
    from v3core.types import RecallHit

    # Default (None) -> omitted for backward compatibility
    h_none = RecallHit(
        source_id="qa_1",
        title="T1",
        content_preview="preview",
        cosine=0.55,
        rrf_score=0.02,
    )
    d_none = h_none.to_dict()
    assert "rerank_score" not in d_none
    assert "pre_rerank_cosine" not in d_none
    assert d_none["source_id"] == "qa_1"
    assert d_none["cosine"] == pytest.approx(0.55)

    # Non-None floats (including 0.0) -> preserved as floats
    h_scored = RecallHit(
        source_id="qa_2",
        title="T2",
        content_preview="preview",
        cosine=0.91,
        rrf_score=0.04,
        rerank_score=0.87,
        pre_rerank_cosine=0.64,
    )
    d_scored = h_scored.to_dict()
    assert d_scored["rerank_score"] == pytest.approx(0.87)
    assert isinstance(d_scored["rerank_score"], float)
    assert d_scored["pre_rerank_cosine"] == pytest.approx(0.64)
    assert isinstance(d_scored["pre_rerank_cosine"], float)

    h_zero = RecallHit(
        source_id="qa_3",
        title="T3",
        content_preview="preview",
        rerank_score=0.0,
        pre_rerank_cosine=0.0,
    )
    d_zero = h_zero.to_dict()
    assert d_zero["rerank_score"] == 0.0
    assert d_zero["pre_rerank_cosine"] == 0.0


def test_v3core_prefetch_impl_hit_dict_preserves_and_omits_confidence_scores(monkeypatch):
    import v3core
    from v3core import V3Core
    from v3core.types import RecallHit

    hits_to_return = [
        RecallHit(
            source_id="qa_scored",
            title="Scored",
            content_preview="body 1",
            rrf_score=0.05,
            kind="qa",
            rerank_score=0.92,
            pre_rerank_cosine=0.71,
        ),
        RecallHit(
            source_id="qa_zero",
            title="Zero",
            content_preview="body 2",
            rrf_score=0.02,
            kind="qa",
            rerank_score=0.0,
            pre_rerank_cosine=0.0,
        ),
        RecallHit(
            source_id="qa_unscored",
            title="Unscored",
            content_preview="body 3",
            rrf_score=0.01,
            kind="qa",
        ),
    ]

    import v3core.recall_pool as rp_mod

    monkeypatch.setattr(rp_mod, "recall_pool", lambda *a, **kw: (list(hits_to_return), {}))
    monkeypatch.setattr(v3core, "safe_embed_cfg", lambda cfg: {"endpoint": "http://mock"})
    monkeypatch.setattr(v3core, "call_query_embedding", lambda *a, **kw: [0.1, 0.2])

    core = V3Core.__new__(V3Core)
    core._config = {}
    core.config = {}
    core._pg_pool = None
    core._pg = None
    core._pg_was_connected = False
    core._store = None

    cards = core._prefetch_impl("test query", limit=5, record_telemetry=False)
    assert len(cards) == 3

    by_id = {c["source_id"]: c for c in cards}
    assert by_id["qa_scored"]["rerank_score"] == pytest.approx(0.92)
    assert by_id["qa_scored"]["pre_rerank_cosine"] == pytest.approx(0.71)
    assert isinstance(by_id["qa_scored"]["rerank_score"], float)
    assert isinstance(by_id["qa_scored"]["pre_rerank_cosine"], float)

    assert by_id["qa_zero"]["rerank_score"] == 0.0
    assert by_id["qa_zero"]["pre_rerank_cosine"] == 0.0

    assert "rerank_score" not in by_id["qa_unscored"]
    assert "pre_rerank_cosine" not in by_id["qa_unscored"]


# ── 2. DeliveryReceipt abstention metadata & summary aggregation ────────────


def test_delivery_receipt_abstention_sanitization_and_summary():
    from v3core.delivery_baseline import (
        DeliveryBaselineTracker,
        build_receipt_from_trace,
        create_delivery_trace,
    )

    tracker = DeliveryBaselineTracker(capacity=20)
    empty_summary = tracker.summary()
    assert empty_summary["abstained_count"] == 0
    assert empty_summary["abstention_dropped_total"] == 0

    # Trace without abstention -> omitted from to_dict()
    trace_none, _ = create_delivery_trace(max_chars=4000, limit=5)
    rec_none = build_receipt_from_trace(trace_none, session_id="s1", host="hermes", delivered_chars=120)
    assert rec_none.abstention is None
    assert "abstention" not in rec_none.to_dict()
    tracker.record(rec_none)

    # Trace with abstention + injected PII key -> sanitized to 5 PII-free fields only
    trace_abs, _ = create_delivery_trace(max_chars=4000, limit=5)
    trace_abs.record_abstention(
        enabled=True,
        dropped_count=4,
        surviving_count=0,
        abstained=True,
        rerank_ran=True,
    )
    trace_abs.abstention_metadata["query_text"] = "SECRET_PII_QUERY"
    trace_abs.abstention_metadata["content"] = "SECRET_PII_MEMORY"
    rec_abs = build_receipt_from_trace(trace_abs, session_id="s1", host="pi", delivered_chars=0)
    assert rec_abs.abstention == {
        "enabled": True,
        "dropped_count": 4,
        "surviving_count": 0,
        "abstained": True,
        "rerank_ran": True,
    }
    rec_abs_dict = rec_abs.to_dict()
    assert rec_abs_dict["abstention"] == rec_abs.abstention
    serialized = json.dumps(rec_abs_dict)
    assert "SECRET_PII_QUERY" not in serialized
    assert "SECRET_PII_MEMORY" not in serialized
    tracker.record(rec_abs)

    # Partial drop (not abstained)
    trace_partial, _ = create_delivery_trace(max_chars=4000, limit=5)
    trace_partial.record_abstention(
        enabled=True,
        dropped_count=2,
        surviving_count=3,
        abstained=False,
        rerank_ran=True,
    )
    rec_partial = build_receipt_from_trace(trace_partial, session_id="s1", host="dsh", delivered_chars=300)
    tracker.record(rec_partial)

    summary = tracker.summary()
    assert summary["sample_count"] == 3
    assert summary["abstained_count"] == 1
    assert summary["abstention_dropped_total"] == 6


# ── 3. HTTP /prefetch (Pi and DSH) delivery receipts ────────────────────────


def _invoke_serve_prefetch(core, body: dict):
    from v3core import serve

    handler_cls = serve.build_handler(core, {})
    handler = object.__new__(handler_cls)
    handler.path = "/prefetch"
    handler.headers = {"Host": "127.0.0.1:39090", "Content-Type": "application/json"}
    responses: list[tuple[int, dict]] = []
    handler._send_json = lambda code, payload: responses.append((code, payload))
    handler._handle_prefetch(body)
    assert len(responses) == 1
    return responses[0]


def test_serve_prefetch_records_receipt_for_scoped_pi_and_unscoped_dsh():
    from v3core.delivery_baseline import get_delivery_baseline_tracker

    tracker = get_delivery_baseline_tracker()
    tracker.reset()

    # Scoped Pi host
    class _ScopedPiCore:
        config = {
            "body": {"project_id": "proj-pi", "agent_id": "pi-agent", "host": "pi"},
            "inject": {"max_chars": 6000},
        }
        _derived_context_status = {}

        def prefetch(self, query, limit=5, read_context=None, trace=None, **opts):
            assert read_context is not None
            assert read_context.project_id == "proj-pi"
            if trace is not None:
                trace.abstention(
                    enabled=True,
                    dropped_count=1,
                    surviving_count=1,
                    abstained=False,
                    rerank_ran=True,
                )
            return [
                {
                    "source_id": "qa_pi_1",
                    "title": "Pi Memory",
                    "content": "SECRET_PI_CONTENT",
                    "kind": "qa",
                    "rerank_score": 0.85,
                    "pre_rerank_cosine": 0.66,
                }
            ]

    code, payload = _invoke_serve_prefetch(
        _ScopedPiCore(),
        {"query": "SECRET_PI_QUERY", "session_id": "sess-pi-1", "include_diagnostics": True},
    )
    assert code == 200
    assert payload["ok"] is True
    assert "SECRET_PI_CONTENT" in payload["block"]

    recent_pi = tracker.recent(session_id="sess-pi-1", limit=5)
    assert len(recent_pi) == 1
    rec_pi = recent_pi[0]
    assert rec_pi["entry_point"] == "http_prefetch"
    assert rec_pi["host"] == "pi"
    assert rec_pi["scope_mode"] == "scoped"
    assert rec_pi["delivered_chars"] == len(payload["block"])
    assert rec_pi["char_budget"] == 6000
    assert rec_pi["abstention"] == {
        "enabled": True,
        "dropped_count": 1,
        "surviving_count": 1,
        "abstained": False,
        "rerank_ran": True,
    }
    assert "qa_pi_1" in rec_pi["admitted_source_ids"]
    serialized_pi = json.dumps(rec_pi)
    assert "SECRET_PI_QUERY" not in serialized_pi
    assert "SECRET_PI_CONTENT" not in serialized_pi

    # Unscoped DSH host (without include_diagnostics)
    class _UnscopedDshCore:
        config = {"body": {"host": "dsh"}, "inject": {"max_chars": 8000}}
        _derived_context_status = {}

        def prefetch_to_context_block(self, query, session_id="", trace=None, **opts):
            if trace is not None:
                trace.abstention(
                    enabled=True,
                    dropped_count=3,
                    surviving_count=0,
                    abstained=True,
                    rerank_ran=True,
                )
            return ""

    code_dsh, payload_dsh = _invoke_serve_prefetch(
        _UnscopedDshCore(),
        {"query": "SECRET_DSH_QUERY", "session_id": "sess-dsh-1"},
    )
    assert code_dsh == 200
    assert payload_dsh == {"ok": True, "block": ""}

    recent_dsh = tracker.recent(session_id="sess-dsh-1", limit=5)
    assert len(recent_dsh) == 1
    rec_dsh = recent_dsh[0]
    assert rec_dsh["entry_point"] == "http_prefetch"
    assert rec_dsh["host"] == "dsh"
    assert rec_dsh["scope_mode"] == "unscoped"
    assert rec_dsh["delivered_chars"] == 0
    assert rec_dsh["abstention"] == {
        "enabled": True,
        "dropped_count": 3,
        "surviving_count": 0,
        "abstained": True,
        "rerank_ran": True,
    }
    assert "SECRET_DSH_QUERY" not in json.dumps(rec_dsh)


def test_serve_prefetch_isolates_telemetry_failures(monkeypatch):
    from v3core import delivery_baseline

    class _Core:
        config = {"body": {"host": "pi"}}

        def prefetch_to_context_block(self, query, session_id="", **opts):
            return "RECALLED_OK"

    monkeypatch.setattr(
        delivery_baseline,
        "create_delivery_trace",
        lambda **kw: (_ for _ in ()).throw(RuntimeError("telemetry boom")),
    )
    code, payload = _invoke_serve_prefetch(_Core(), {"query": "hello", "session_id": "s-err"})
    assert code == 200
    assert payload == {"ok": True, "block": "RECALLED_OK"}


# ── 4. MCPGateway.memory_recall (MCP stdio and MCP HTTP) delivery receipts ──


@pytest.mark.parametrize("harness,fmt", [("mcp-stdio", "envelope"), ("mcp-http", "context")])
def test_mcp_gateway_memory_recall_records_delivery_receipt(harness, fmt):
    from v3core.delivery_baseline import get_delivery_baseline_tracker
    from v3core.mcp_gateway import MCPGateway, resolve_caller_identity

    tracker = get_delivery_baseline_tracker()
    tracker.reset()

    class _FakeMCPCore:
        config = {}
        _derived_context_status = {}

        def prefetch(self, query, limit=5, read_context=None, trace=None, **kwargs):
            assert read_context is not None
            assert read_context.host == harness
            if trace is not None:
                trace.abstention(
                    enabled=True,
                    dropped_count=2,
                    surviving_count=1,
                    abstained=False,
                    rerank_ran=True,
                )
            return [
                {
                    "source_id": f"qa_{harness}_1",
                    "title": "MCP Hit",
                    "content": "SECRET_MCP_MEMORY",
                    "kind": "qa",
                    "rerank_score": 0.77,
                    "pre_rerank_cosine": 0.61,
                }
            ]

    identity = resolve_caller_identity(
        {},
        harness=harness,
        machine_id="box1",
        project_id="proj-mcp",
        agent_id="agent-mcp",
    )
    gw = MCPGateway(_FakeMCPCore(), identity)
    res = gw.memory_recall(
        "SECRET_MCP_QUERY",
        limit=5,
        format=fmt,
        session_id=f"sess-{harness}",
        include_checkpoint=False,
        max_chars=5000,
    )
    if fmt == "context":
        assert "SECRET_MCP_MEMORY" in res
        expected_chars = len(res)
    else:
        parsed = json.loads(res)
        assert parsed["success"] is True
        assert parsed["items"][0]["rerank_score"] == pytest.approx(0.77)
        assert parsed["items"][0]["pre_rerank_cosine"] == pytest.approx(0.61)
        expected_chars = len(parsed["envelope_text"])

    recent = tracker.recent(session_id=f"sess-{harness}", limit=5)
    assert len(recent) == 1
    rec = recent[0]
    assert rec["entry_point"] == "mcp_memory_recall"
    assert rec["host"] == harness
    assert rec["scope_mode"] == "scoped"
    assert rec["char_budget"] == 5000
    assert rec["delivered_chars"] == expected_chars
    assert f"qa_{harness}_1" in rec["admitted_source_ids"]
    assert rec["abstention"] == {
        "enabled": True,
        "dropped_count": 2,
        "surviving_count": 1,
        "abstained": False,
        "rerank_ran": True,
    }
    serialized = json.dumps(rec)
    assert "SECRET_MCP_QUERY" not in serialized
    assert "SECRET_MCP_MEMORY" not in serialized


def test_mcp_gateway_memory_recall_isolates_telemetry_failures(monkeypatch):
    from v3core import delivery_baseline
    from v3core.mcp_gateway import MCPGateway, resolve_caller_identity

    class _FakeMCPCore:
        config = {}

        def prefetch(self, query, limit=5, **kwargs):
            return [{"source_id": "qa_1", "title": "T", "content": "C", "kind": "qa"}]

    identity = resolve_caller_identity({}, harness="mcp-http", machine_id="box1", project_id="p1")
    gw = MCPGateway(_FakeMCPCore(), identity)

    monkeypatch.setattr(
        delivery_baseline,
        "build_receipt_from_trace",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("receipt boom")),
    )
    out = json.loads(gw.memory_recall("hello", include_checkpoint=False))
    assert out["success"] is True
    assert out["hit_count"] == 1


# ── 5. Hermes build_memory_context populates abstention on DeliveryReceipt ──


def test_hermes_build_memory_context_populates_abstention_in_receipt(tmp_path):
    from v3core import V3Core
    from v3core.delivery_baseline import get_delivery_baseline_tracker

    tracker = get_delivery_baseline_tracker()
    tracker.reset()

    core = V3Core.__new__(V3Core)
    core._config = {"basePath": str(tmp_path), "inject": {"max_chars": 8000}}
    core.config = core._config
    core._active_session_id = "s-hermes-abs"
    core._session_contexts = {}
    core._injector = None
    core._pg_pool = None
    core._pg = None
    core._pg_was_connected = False
    core._identity_block = None
    core._identity_block_mtime = 0.0
    core._situation_overview = None
    core._situation_overview_mtime = 0.0
    core._derived_context_status = {}
    core._get_base_path = lambda: tmp_path
    core._store = SimpleNamespace(get_index=lambda: {"files": {}})

    def _prefetch_block(query, session_id="", *, max_chars=None, deadline=None, read_context=None, trace=None, **_kw):
        if trace is not None:
            trace.abstention(
                enabled=True,
                dropped_count=5,
                surviving_count=0,
                abstained=True,
                rerank_ran=True,
            )
        return ""

    core.prefetch_to_context_block = _prefetch_block
    out = core.build_memory_context("unrelated question", session_id="s-hermes-abs")
    assert out == ""

    recent = tracker.recent(session_id="s-hermes-abs", limit=5)
    assert len(recent) == 1
    rec = recent[0]
    assert rec["entry_point"] == "build_memory_context"
    assert rec["abstention"] == {
        "enabled": True,
        "dropped_count": 5,
        "surviving_count": 0,
        "abstained": True,
        "rerank_ran": True,
    }
    summary = tracker.summary(session_id="s-hermes-abs")
    assert summary["abstained_count"] == 1
    assert summary["abstention_dropped_total"] == 5
