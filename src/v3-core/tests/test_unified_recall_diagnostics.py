# -*- coding: utf-8 -*-
"""Cross-host contract tests for unified recall diagnostics propagation.

Covers:
1. recall_pool _meta["abstention"] and _meta["temporal_mode"] population
2. V3Core._prefetch_impl / prefetch, prefetch_to_context_block, and build_memory_context
   capturing and forwarding recall_meta without altering default return types
3. HTTP bridge serve.py _handle_prefetch:
   - unscoped & scoped hit_count accuracy
   - empty_reason="confidence_abstained" vs "no_matching_evidence"
   - abstention and temporal_mode in diagnostics
   - per-reference temporal_intent, active_claims, superseded_claims
   - backward compatibility when include_diagnostics is omitted/False
4. MCP stdio (build_typed_tool_handlers) and MCP HTTP (MCPHttpApp) parity:
   - optional include_diagnostics schema and default False behavior
   - identical diagnostics payloads on abstention, zero-match miss, and non-empty hit
   - clean format="context" without diagnostics injection
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_CORE_ROOT = str(Path(__file__).resolve().parents[1])
if _CORE_ROOT not in sys.path:
    sys.path.insert(0, _CORE_ROOT)

from v3core import V3Core
from v3core.anti_echo import ANTI_ECHO_END, ANTI_ECHO_HEADER
from v3core.mcp_gateway import (
    MCP_TOOL_SCHEMAS,
    MCPCallerIdentity,
    MCPGateway,
    build_typed_tool_handlers,
)
from v3core.mcp_http import MCPStreamableHTTPDispatcher
from v3core.memory_scope import MemoryScope, ReadContext
from v3core.recall_pool import recall_pool
from v3core.serve import _Handler
from v3core.types import RecallHit


def _make_stub_core(config: dict | None = None) -> V3Core:
    core = V3Core.__new__(V3Core)
    core.config = config if config is not None else {"embed": {"endpoint": "http://127.0.0.1:1/embed", "model": "stub"}}
    core._pg = None
    core._pg_pool = None
    core._pg_was_connected = False
    core._topic_recall = SimpleNamespace()
    core._runtime = None
    core._injector = None
    core._session_contexts = {}
    core._active_session_id = ""
    core._store = SimpleNamespace(get_index=lambda: {"files": {}})
    core.get_latest_session_checkpoint = lambda *a, **kw: None
    core.get_session_context = lambda sid, create=False: None
    core._user_recall_priority = lambda: __import__("contextlib").nullcontext()
    return core


def _make_fresh_hit() -> RecallHit:
    h = RecallHit(
        source_id="topic_1",
        title="Deployment Status",
        content_preview="Service now runs on pg16",
        content="Service now runs on pg16 (migrated from pg14)",
        category="topic",
        tags=["infra"],
        rrf_score=0.042,
        kind="topic",
    )
    h.temporal_intent = "latest"
    h.active_claims = [
        {
            "claim_id": "c_active_1",
            "claim_text": "Service runs on pg16",
            "effective_at": "2026-10-01T00:00:00Z",
            "evidence_qa_ids": ["qa_10"],
        }
    ]
    h.superseded_claims = [
        {
            "claim_id": "c_old_1",
            "claim_text": "Service runs on pg14",
            "supersede_reason": "upgraded",
            "superseded_at": "2026-10-01T00:00:00Z",
        }
    ]
    return h


def _invoke_serve_prefetch(core, body: dict) -> tuple[int, dict]:
    sent: list[tuple[int, dict]] = []
    handler = _Handler.__new__(_Handler)
    handler.core = core
    handler._send_json = lambda status, payload: sent.append((status, payload))
    handler._handle_prefetch(body)
    assert len(sent) == 1
    return sent[0]


# ── 1. recall_pool _meta population ─────────────────────────────────────────


def test_recall_pool_populates_temporal_mode_and_abstention_on_empty_miss():
    meta: dict = {}
    hits, pg_fail = recall_pool(
        "what is the latest deployment status now?",
        card_index={},
        pg=None,
        q_emb=None,
        include_keyword=False,
        include_card_vector=False,
        include_topic=False,
        include_yin=False,
        include_notes=False,
        config={"prefetch": {"abstention_enabled": True}},
        telemetry_source="",
        recall_meta=meta,
    )
    assert hits == []
    assert pg_fail is False
    assert meta["temporal_mode"] == "latest"
    assert meta["abstention"] == {
        "enabled": True,
        "dropped_count": 0,
        "surviving_count": 0,
        "abstained": False,
        "rerank_ran": False,
    }


def test_recall_pool_populates_temporal_mode_and_abstention_on_low_confidence_drop(monkeypatch):
    import v3core.recall_pool as rp

    weak = RecallHit(
        source_id="qa_weak",
        title="Unrelated",
        content_preview="noise",
        content="noise",
        category="qa",
        tags=[],
        rrf_score=0.001,
        cosine=0.05,
        kind="qa",
    )

    def _fake_collect_kw(state):
        state.hits["qa_weak"] = weak
        state.kw_ids.add("qa_weak")

    def _fake_collect_vec(state):
        return None

    monkeypatch.setattr(rp, "_collect_keyword_and_qa_lanes", _fake_collect_kw)
    monkeypatch.setattr(rp, "_collect_vector_topic_yin_and_notes_lanes", _fake_collect_vec)

    meta: dict = {}
    hits, _ = recall_pool(
        "what is the current latest database version?",
        card_index={},
        pg=None,
        q_emb=None,
        config={
            "prefetch": {
                "abstention_enabled": True,
                "min_rrf_score": 0.5,
                "min_vector_cosine": 0.9,
            }
        },
        telemetry_source="",
        recall_meta=meta,
    )
    assert hits == []
    assert meta["temporal_mode"] == "latest"
    assert meta["abstention"]["enabled"] is True
    assert meta["abstention"]["abstained"] is True
    assert meta["abstention"]["dropped_count"] == 1
    assert meta["abstention"]["surviving_count"] == 0


# ── 2. V3Core propagation without breaking return types ──────────────────────


def test_v3core_prefetch_and_context_methods_preserve_meta_and_return_types(monkeypatch):
    import v3core.recall_pool as rp

    abstained_meta = {
        "hit_count": 0,
        "rerank_skipped": False,
        "timed_out": False,
        "temporal_mode": "latest",
        "abstention": {
            "enabled": True,
            "dropped_count": 2,
            "surviving_count": 0,
            "abstained": True,
            "rerank_ran": True,
        },
    }

    def _fake_recall_pool(query, *args, recall_meta=None, **kwargs):
        if recall_meta is not None:
            recall_meta.update(abstained_meta)
        return [], False

    monkeypatch.setattr(rp, "recall_pool", _fake_recall_pool)
    monkeypatch.setattr("v3core.call_query_embedding", lambda *a, **kw: None)

    core = _make_stub_core()

    # prefetch() returns list (unchanged) and populates both sink and accessor
    sink1: dict = {}
    res_list = core.prefetch("latest status?", limit=5, record_telemetry=False, recall_meta=sink1)
    assert isinstance(res_list, list) and res_list == []
    assert sink1["abstention"]["abstained"] is True
    assert sink1["temporal_mode"] == "latest"
    assert core.get_last_recall_meta()["abstention"]["abstained"] is True

    # prefetch_to_context_block() (unscoped) returns str (unchanged) and populates meta
    sink2: dict = {}
    res_block = core.prefetch_to_context_block("latest status?", session_id="s1", recall_meta=sink2)
    assert isinstance(res_block, str) and res_block == ""
    assert sink2["abstention"]["abstained"] is True
    assert sink2["temporal_mode"] == "latest"
    assert sink2["hit_count"] == 0

    # build_memory_context() (unscoped via MemoryInjector) returns str and populates meta
    core.get_identity_block = lambda: ""
    core.get_situation_block = lambda: ""
    core.get_first_round_units = lambda *a, **kw: ("", [])
    sink3: dict = {}
    res_bmc = core.build_memory_context("latest status?", session_id="s1", recall_meta=sink3)
    assert isinstance(res_bmc, str)
    assert sink3["abstention"]["abstained"] is True
    assert sink3["temporal_mode"] == "latest"
    assert core.get_last_recall_meta()["abstention"]["abstained"] is True


# ── 3. serve.py /prefetch diagnostics & freshness ────────────────────────────


def test_serve_prefetch_unscoped_hit_count_and_freshness_fields(monkeypatch):
    import v3core.recall_pool as rp

    hit = _make_fresh_hit()

    def _fake_recall_pool(query, *args, recall_meta=None, **kwargs):
        if recall_meta is not None:
            recall_meta.update({
                "hit_count": 1,
                "rerank_skipped": False,
                "timed_out": False,
                "temporal_mode": "latest",
                "abstention": {
                    "enabled": True,
                    "dropped_count": 0,
                    "surviving_count": 1,
                    "abstained": False,
                    "rerank_ran": False,
                },
            })
        return [hit], False

    monkeypatch.setattr(rp, "recall_pool", _fake_recall_pool)
    monkeypatch.setattr("v3core.call_query_embedding", lambda *a, **kw: None)

    core = _make_stub_core()

    # Legacy caller (include_diagnostics omitted) keeps exact minimal shape
    status_legacy, payload_legacy = _invoke_serve_prefetch(core, {"query": "latest deployment?", "session_id": "s1"})
    assert status_legacy == 200
    assert set(payload_legacy.keys()) == {"ok", "block"}
    assert payload_legacy["ok"] is True
    assert payload_legacy["block"].strip() != ""

    # Diagnostics-enabled unscoped caller gets non-zero hit_count, temporal_mode, abstention, and reference freshness
    status, payload = _invoke_serve_prefetch(
        core,
        {"query": "latest deployment?", "session_id": "s1", "include_diagnostics": True},
    )
    assert status == 200
    assert payload["ok"] is True
    assert payload["block"].strip() != ""
    diag = payload["diagnostics"]
    assert diag["hit_count"] == 1
    assert diag["empty_reason"] == ""
    assert diag["temporal_mode"] == "latest"
    assert diag["abstention"]["abstained"] is False
    assert diag["abstention"]["surviving_count"] == 1

    refs = payload["references"]
    assert len(refs) == 1
    assert refs[0]["sourceId"] == "topic_1"
    assert refs[0]["temporal_intent"] == "latest"
    assert refs[0]["active_claims"][0]["claim_id"] == "c_active_1"
    assert refs[0]["superseded_claims"][0]["claim_id"] == "c_old_1"


def test_serve_prefetch_distinguishes_abstention_vs_zero_match(monkeypatch):
    import v3core.recall_pool as rp

    monkeypatch.setattr("v3core.call_query_embedding", lambda *a, **kw: None)
    core = _make_stub_core()

    # Case A: confidence abstention
    def _abstain_pool(query, *args, recall_meta=None, **kwargs):
        if recall_meta is not None:
            recall_meta.update({
                "hit_count": 0,
                "temporal_mode": "historical",
                "abstention": {
                    "enabled": True,
                    "dropped_count": 3,
                    "surviving_count": 0,
                    "abstained": True,
                    "rerank_ran": True,
                },
            })
        return [], False

    monkeypatch.setattr(rp, "recall_pool", _abstain_pool)
    status_a, payload_a = _invoke_serve_prefetch(
        core,
        {"query": "what did we decide last year?", "session_id": "s1", "include_diagnostics": True},
    )
    assert status_a == 200
    assert payload_a["block"] == ""
    assert payload_a["diagnostics"]["hit_count"] == 0
    assert payload_a["diagnostics"]["empty_reason"] == "confidence_abstained"
    assert payload_a["diagnostics"]["abstention"]["abstained"] is True
    assert payload_a["diagnostics"]["abstention"]["dropped_count"] == 3
    assert payload_a["diagnostics"]["temporal_mode"] == "historical"

    # Case B: genuine zero-match miss
    def _empty_pool(query, *args, recall_meta=None, **kwargs):
        if recall_meta is not None:
            recall_meta.update({
                "hit_count": 0,
                "temporal_mode": "normal",
                "abstention": {
                    "enabled": True,
                    "dropped_count": 0,
                    "surviving_count": 0,
                    "abstained": False,
                    "rerank_ran": False,
                },
            })
        return [], False

    monkeypatch.setattr(rp, "recall_pool", _empty_pool)
    status_b, payload_b = _invoke_serve_prefetch(
        core,
        {"query": "completely unknown topic", "session_id": "s1", "include_diagnostics": True},
    )
    assert status_b == 200
    assert payload_b["block"] == ""
    assert payload_b["diagnostics"]["hit_count"] == 0
    assert payload_b["diagnostics"]["empty_reason"] == "no_matching_evidence"
    assert payload_b["diagnostics"]["abstention"]["abstained"] is False
    assert payload_b["diagnostics"]["temporal_mode"] == "normal"


# ── 4. MCP stdio & MCP HTTP parity ──────────────────────────────────────────


def test_mcp_schema_includes_optional_include_diagnostics():
    schema = MCP_TOOL_SCHEMAS["memory_recall"]["parameters"]
    assert "include_diagnostics" in schema["properties"]
    assert schema["properties"]["include_diagnostics"]["type"] == "boolean"
    assert "include_diagnostics" not in schema["required"]


def test_mcp_stdio_and_http_parity_for_diagnostics_and_backward_compat():
    class _FakeMCPCore:
        def __init__(self, mode: str):
            self.mode = mode
            self.config = {}
            self.pg = None
            self._pg_pool = None

        def prefetch(self, query, limit=5, *, read_context=None, recall_meta=None):
            if self.mode == "abstain":
                if recall_meta is not None:
                    recall_meta.update({
                        "hit_count": 0,
                        "temporal_mode": "latest",
                        "abstention": {
                            "enabled": True,
                            "dropped_count": 2,
                            "surviving_count": 0,
                            "abstained": True,
                            "rerank_ran": True,
                        },
                    })
                return []
            if self.mode == "miss":
                if recall_meta is not None:
                    recall_meta.update({
                        "hit_count": 0,
                        "temporal_mode": "normal",
                        "abstention": {
                            "enabled": True,
                            "dropped_count": 0,
                            "surviving_count": 0,
                            "abstained": False,
                            "rerank_ran": False,
                        },
                    })
                return []
            if recall_meta is not None:
                recall_meta.update({
                    "hit_count": 1,
                    "temporal_mode": "latest",
                    "abstention": {
                        "enabled": True,
                        "dropped_count": 0,
                        "surviving_count": 1,
                        "abstained": False,
                        "rerank_ran": False,
                    },
                })
            return [V3Core._serialize_recall_hit(_make_fresh_hit(), read_context=read_context)]

    identity = MCPCallerIdentity(
        harness="claude-code",
        machine_id="m1",
        project_id="proj-1",
        agent_id="mcp-agent",
        permission_tier="read_only",
        profile="test",
    )

    for mode, expected_reason, expected_abstained, expected_tmode in [
        ("abstain", "confidence_abstained", True, "latest"),
        ("miss", "no_matching_evidence", False, "normal"),
        ("hit", "", False, "latest"),
    ]:
        core = _FakeMCPCore(mode)
        gw = MCPGateway(core, identity=identity)
        handlers = {name: fn for name, _, fn in build_typed_tool_handlers(gw)}
        stdio_fn = handlers["memory_recall"]

        # Default (include_diagnostics omitted) preserves legacy keys without "diagnostics"
        legacy_stdio = json.loads(stdio_fn(query="status?"))
        legacy_http = json.loads(gw.call_tool("memory_recall", {"query": "status?"}))
        assert "diagnostics" not in legacy_stdio
        assert legacy_stdio == legacy_http

        # format="context" stays clean plain text even if include_diagnostics=True
        ctx_stdio = stdio_fn(query="status?", format="context", include_diagnostics=True)
        ctx_http = gw.call_tool("memory_recall", {"query": "status?", "format": "context", "include_diagnostics": True})
        assert ctx_stdio == ctx_http
        if mode == "hit":
            assert ANTI_ECHO_HEADER in ctx_stdio
            assert ANTI_ECHO_END in ctx_stdio
            assert "diagnostics" not in ctx_stdio
        else:
            assert ctx_stdio == ""

        # include_diagnostics=True in envelope and json formats matches identically across stdio & HTTP
        for fmt in ("envelope", "json"):
            res_stdio = json.loads(stdio_fn(query="status?", format=fmt, include_diagnostics=True))
            res_http = json.loads(gw.call_tool("memory_recall", {"query": "status?", "format": fmt, "include_diagnostics": True}))
            assert res_stdio == res_http
            diag = res_stdio["diagnostics"]
            assert diag["empty_reason"] == expected_reason
            assert diag["abstention"]["abstained"] is expected_abstained
            assert diag["temporal_mode"] == expected_tmode
            if mode == "hit":
                assert res_stdio["hit_count"] == 1
                assert res_stdio["items"][0]["temporal_intent"] == "latest"
                assert res_stdio["items"][0]["active_claims"][0]["claim_id"] == "c_active_1"
                assert res_stdio["items"][0]["superseded_claims"][0]["claim_id"] == "c_old_1"
                assert ANTI_ECHO_HEADER in res_stdio["envelope_text"]
                assert ANTI_ECHO_END in res_stdio["envelope_text"]

    # Also verify MCPStreamableHTTPDispatcher lists include_diagnostics in tools/list
    dispatcher = MCPStreamableHTTPDispatcher(_FakeMCPCore("abstain"))
    tools = dispatcher.list_tools_for(identity)
    recall_tool = next(t for t in tools if t["name"] == "memory_recall")
    assert "include_diagnostics" in recall_tool["inputSchema"]["properties"]
