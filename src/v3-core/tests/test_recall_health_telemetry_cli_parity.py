# -*- coding: utf-8 -*-
"""Contract tests for unified recall health, abstention telemetry, and CLI config parity."""
from __future__ import annotations

import http.client
import json
import socket
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
if str(V3CORE_SRC) not in sys.path:
    sys.path.insert(0, str(V3CORE_SRC))

from v3core import config_cli
from v3core.config_control import (
    PREFETCH_TOGGLE_KEYS,
    SUPPORTED_TOGGLE_PATHS,
    ConfigControlService,
    ConfigValidationError,
)
from v3core.config_model import PrefetchConfig, resolve_abstention_config
from v3core.delivery_baseline import DeliveryReceipt, get_delivery_baseline_tracker
from v3core.mcp_gateway import MCPGateway, resolve_caller_identity
from v3core.mcp_http import MCPTokenRegistry, build_mcp_http_handler
from v3core.recall_telemetry import (
    RecallLatencyTracker,
    RecallTimingRecord,
    get_recall_telemetry,
)
from v3core.serve import build_handler
from v3core.tools.health import handle_v3_health

M2_AND_ABSTENTION_TOGGLES: tuple[str, ...] = (
    "prefetch.abstention_enabled",
    "prefetch.m2_shadow_mode",
    "prefetch.m2_rerank_window",
    "prefetch.m2_source_dedupe",
    "prefetch.m2_bounded_complement",
    "prefetch.m2_last_slot_rerank",
    "prefetch.m2_extra_injection_passage",
    "prefetch.m2_qa_tail_reclaim",
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_get(port: int, path: str) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8")
        return resp.status, json.loads(body)
    finally:
        conn.close()


# ── 1. handle_v3_health checks["abstention"] ─────────────────────────────────


def test_handle_v3_health_exposes_abstention_config_and_degrades_safely(monkeypatch):
    cfg = {
        "prefetch": {
            "abstention_enabled": False,
            "min_rerank_score": 0.25,
            "min_rrf_score": 0.012,
            "min_vector_cosine": 0.42,
            "min_claim_lex_score": 0.08,
            "m2_shadow_mode": True,
            "m2_source_dedupe": True,
        }
    }
    raw = handle_v3_health({}, effective_config=cfg)
    data = json.loads(raw)
    abs_chk = data["checks"]["abstention"]
    assert abs_chk == {
        "abstention_enabled": False,
        "min_rerank_score": 0.25,
        "min_rrf_score": 0.012,
        "min_vector_cosine": 0.42,
        "min_keyword_score": 0.60,
        "min_claim_lex_score": 0.08,
        "rerank_single_candidate": False,
    }
    assert data["checks"]["m2"]["shadow_mode"] is True
    assert data["checks"]["m2"]["source_dedupe"] is True

    # Default config matches resolve_abstention_config({})
    raw_default = handle_v3_health({}, effective_config={})
    default_data = json.loads(raw_default)
    assert default_data["checks"]["abstention"] == resolve_abstention_config({})

    # Fail-safe error block when resolve_abstention_config raises
    from v3core import config_model

    def _boom(_cfg=None):
        raise RuntimeError("abstention config unavailable")

    monkeypatch.setattr(config_model, "resolve_abstention_config", _boom)
    raw_err = handle_v3_health({}, effective_config={})
    err_data = json.loads(raw_err)
    assert "error" in err_data["checks"]["abstention"]
    assert "abstention config unavailable" in err_data["checks"]["abstention"]["error"]


# ── 2. RecallLatencyTracker abstention counters & rate ───────────────────────


def test_recall_latency_tracker_abstention_counters_and_zero_rate():
    tracker = RecallLatencyTracker(capacity=10)
    empty_snap = tracker.snapshot()
    assert empty_snap["sample_count"] == 0
    assert empty_snap["abstention_count"] == 0
    assert empty_snap["abstention_dropped_total"] == 0
    assert empty_snap["abstention_rate"] == 0.0

    tracker.record(
        RecallTimingRecord(
            total_ms=100.0,
            abstained=True,
            abstention_dropped_count=3,
            source="prefetch",
        )
    )
    tracker.record(
        RecallTimingRecord(
            total_ms=80.0,
            abstained=False,
            abstention_dropped_count=1,
            source="recall_pool",
        )
    )
    tracker.record(
        RecallTimingRecord(
            total_ms=90.0,
            abstained=True,
            abstention_dropped_count=2,
            source="crl",
        )
    )
    tracker.record(
        RecallTimingRecord(
            total_ms=70.0,
            abstained=False,
            abstention_dropped_count=0,
            source="prefetch",
        )
    )

    snap = tracker.snapshot()
    assert snap["sample_count"] == 4
    assert snap["abstention_count"] == 2
    assert snap["abstention_dropped_total"] == 6
    assert snap["abstention_rate"] == 0.5
    assert len(snap["recent"]) == 4
    assert snap["recent"][0]["abstained"] is True
    assert snap["recent"][0]["abstention_dropped_count"] == 3
    assert snap["recent"][1]["abstained"] is False
    assert snap["recent"][1]["abstention_dropped_count"] == 1


# ── 3. recall_pool and V3Core.prefetch populate abstention telemetry ─────────


def test_recall_pool_and_prefetch_populate_abstention_telemetry(monkeypatch):
    from v3core import V3Core, recall_pool as rp

    tracker = get_recall_telemetry()
    tracker.reset()

    class _LowScoreTopicRecall:
        def match(self, query, top_k=5, query_embedding=None, deadline=None):
            return [
                (
                    0.05,
                    {
                        "id": "t_low_1",
                        "title": "Unrelated topic",
                        "summary": "low score",
                        "body": "unrelated body",
                    },
                )
            ]

    cfg = {
        "prefetch": {
            "abstention_enabled": True,
            "min_rrf_score": 0.99,
            "min_vector_cosine": 0.99,
        }
    }
    fake_core = SimpleNamespace(_topic_recall=_LowScoreTopicRecall())
    hits, pg_fail = rp.recall_pool(
        "totally unrelated query text",
        pg=None,
        q_emb=[0.1, 0.2],
        include_keyword=False,
        include_topic=True,
        include_yin=False,
        include_notes=False,
        rerank_top_n=None,
        limit=5,
        config=cfg,
        core=fake_core,
        telemetry_source="recall_pool",
    )
    assert pg_fail is False
    assert hits == []

    snap = tracker.snapshot()
    assert snap["sample_count"] == 1
    assert snap["abstention_count"] == 1
    assert snap["abstention_dropped_total"] >= 1
    assert snap["abstention_rate"] == 1.0
    assert snap["recent"][-1]["abstained"] is True
    assert snap["recent"][-1]["abstention_dropped_count"] >= 1
    assert "totally unrelated query text" not in json.dumps(snap)

    # Now verify V3Core.prefetch propagates recall_meta["abstention"] into telemetry
    tracker.reset()
    core = V3Core.__new__(V3Core)
    core.config = cfg
    core._pg = None
    core._pg_pool = None
    core._pg_was_connected = False
    core._store = None
    core._topic_recall = _LowScoreTopicRecall()
    core._embedding_cfg = lambda: {}
    core._has_active_pg = lambda: False

    def _fake_recall_pool(*args, **kwargs):
        rm = kwargs.get("recall_meta")
        if isinstance(rm, dict):
            rm["abstention"] = {
                "enabled": True,
                "dropped_count": 4,
                "surviving_count": 0,
                "abstained": True,
                "rerank_ran": False,
            }
        st = kwargs.get("stage_timings")
        if isinstance(st, dict):
            st["topic_ms"] = 12.5
        return [], False

    monkeypatch.setattr("v3core.recall_pool.recall_pool", _fake_recall_pool)
    out = core.prefetch("secret user query pii", limit=5, fast_lane=False)
    assert out == []
    snap2 = tracker.snapshot()
    assert snap2["sample_count"] == 1
    assert snap2["abstention_count"] == 1
    assert snap2["abstention_dropped_total"] == 4
    assert snap2["abstention_rate"] == 1.0
    assert snap2["recent"][-1]["source"] == "prefetch"
    assert snap2["recent"][-1]["abstained"] is True
    assert snap2["recent"][-1]["abstention_dropped_count"] == 4
    assert "secret user query pii" not in json.dumps(snap2)


# ── 4. Multi-host health parity, redaction safety, and scope isolation ───────


def test_multihost_health_parity_redaction_and_scope_isolation(tmp_path: Path):
    secret_pg_pw = "SUPER_SECRET_PG_PASS_999"
    secret_llm_key = "sk-SUPER_SECRET_LLM_KEY_888"
    secret_rerank_key = "rk-SUPER_SECRET_RERANK_KEY_777"
    secret_session_id = "sess_private_tenant_abc123"
    secret_token = "tok_mcp_bearer_xyz789"

    cfg = {
        "storage": {
            "pg": {
                "host": "127.0.0.1",
                "port": 5432,
                "database": "mem",
                "user": "u",
                "password": secret_pg_pw,
            },
            "rerank": {
                "endpoint": "https://rerank.invalid/v1/rerank",
                "api_key": secret_rerank_key,
            },
        },
        "llm": {"api_key": secret_llm_key, "model": "fake-llm"},
        "body": {"project_id": "proj_alpha", "agent_id": "codex@m1"},
        "prefetch": {
            "abstention_enabled": True,
            "min_rerank_score": 0.22,
            "min_rrf_score": 0.009,
            "min_vector_cosine": 0.35,
            "min_claim_lex_score": 0.07,
            "m2_shadow_mode": True,
            "m2_rerank_window": True,
            "m2_source_dedupe": False,
            "m2_bounded_complement": True,
            "m2_last_slot_rerank": False,
            "m2_extra_injection_passage": True,
            "m2_qa_tail_reclaim": False,
        },
    }

    # Seed telemetry and delivery baseline trackers (including a private session_id)
    lat_tracker = get_recall_telemetry()
    lat_tracker.reset()
    lat_tracker.record(
        RecallTimingRecord(
            total_ms=120.0,
            embed_ms=15.0,
            keyword_ms=20.0,
            vector_ms=30.0,
            topic_ms=10.0,
            fusion_ms=5.0,
            rerank_ms=40.0,
            abstained=True,
            abstention_dropped_count=2,
            source="prefetch",
        )
    )

    dlv_tracker = get_delivery_baseline_tracker()
    dlv_tracker.reset()
    dlv_tracker.record(
        DeliveryReceipt(
            session_id=secret_session_id,
            host="hermes-private-host",
            char_budget=4000,
            delivered_chars=1200,
            delivered_unit_count=3,
            admitted_source_ids=["qa_private_source_1"],
            admitted_layers={"qa": 2, "topic": 1},
            dropped_by_reason={"BELOW_THRESHOLD": 2},
        )
    )

    # Host 1: Hermes v3_health
    hermes_health = json.loads(handle_v3_health({}, effective_config=cfg))
    hermes_checks = hermes_health["checks"]

    # Host 2: MCPGateway.memory_status(include_health=True)
    fake_core = SimpleNamespace(config=cfg, _config=cfg, pg=None, _pg=None, _pg_pool=None)
    identity = resolve_caller_identity(
        cfg,
        harness="codex",
        machine_id="m1",
        project_id="proj_alpha",
        agent_id="codex@m1",
        permission_tier="read_only",
    )
    gw = MCPGateway(fake_core, identity=identity)
    mcp_status = json.loads(gw.memory_status(include_health=True))
    mcp_health = mcp_status["health"]
    # Backward-compatible keys + scope isolation preserved
    assert mcp_status["caller"]["project_id"] == "proj_alpha"
    assert mcp_status["caller"]["scope_mode"] == "scoped"
    assert "recall_latency_total_ms" in mcp_health
    assert mcp_health["recall_latency_total_ms"] == mcp_health["recall_latency"]["stages"]["total_ms"]

    # Re-seed telemetry to a single known sample for unauthenticated /health endpoints
    # (handle_v3_health above runs an internal prefetch self-check that appends a sample)
    lat_tracker.reset()
    lat_tracker.record(
        RecallTimingRecord(
            total_ms=120.0,
            embed_ms=15.0,
            keyword_ms=20.0,
            vector_ms=30.0,
            topic_ms=10.0,
            fusion_ms=5.0,
            rerank_ms=40.0,
            abstained=True,
            abstention_dropped_count=2,
            source="prefetch",
        )
    )

    # Host 3: serve.py GET /health (Pi / DSH)
    serve_port = _free_port()
    serve_handler = build_handler(fake_core)
    serve_server = ThreadingHTTPServer(("127.0.0.1", serve_port), serve_handler)
    serve_thread = threading.Thread(target=serve_server.serve_forever, daemon=True)
    serve_thread.start()
    try:
        serve_code, serve_health = _http_get(serve_port, "/health")
    finally:
        serve_server.shutdown()
        serve_server.server_close()
    assert serve_code == 200
    assert serve_health["ok"] is True

    # Host 4: mcp_http.py GET /health (MCP Streamable HTTP)
    http_port = _free_port()
    tokens_file = tmp_path / "mcp_tokens.json"
    tokens_file.write_text(
        json.dumps(
            {
                "tokens": [
                    {
                        "token_id": "t1",
                        "token": secret_token,
                        "harness": "codex",
                        "machine_id": "m1",
                        "project_id": "proj_alpha",
                        "agent_id": "codex@m1",
                        "permission_tier": "read_only",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    reg = MCPTokenRegistry.load_from_file(tokens_file, config=cfg)
    mcp_http_handler = build_mcp_http_handler(fake_core, registry=reg)
    mcp_http_server = ThreadingHTTPServer(("127.0.0.1", http_port), mcp_http_handler)
    mcp_http_thread = threading.Thread(target=mcp_http_server.serve_forever, daemon=True)
    mcp_http_thread.start()
    try:
        http_code, mcp_http_health = _http_get(http_port, "/health")
    finally:
        mcp_http_server.shutdown()
        mcp_http_server.server_close()
    assert http_code == 200
    assert mcp_http_health["ok"] is True

    # Parity assertions across all hosts
    expected_m2 = hermes_checks["m2"]
    expected_abs = hermes_checks["abstention"]

    for host_name, block in (
        ("mcp_gateway", mcp_health),
        ("serve_http", serve_health),
        ("mcp_http", mcp_http_health),
    ):
        assert block["m2"] == expected_m2, f"{host_name} m2 mismatch"
        assert block["abstention"] == expected_abs, f"{host_name} abstention mismatch"
        assert block["delivery_baseline"]["sample_count"] == 1, f"{host_name} delivery_baseline sample_count"
        assert block["delivery_baseline"]["admitted_layers"] == {"qa": 2, "topic": 1}
        assert block["delivery_baseline"]["dropped_by_reason"] == {"BELOW_THRESHOLD": 2}
        assert "latest" not in block["delivery_baseline"], f"{host_name} leaked latest receipt"

        rl = block["recall_latency"]
        assert rl["sample_count"] >= 1
        assert rl["abstention_count"] == 1
        assert rl["abstention_dropped_total"] == 2
        assert rl["abstention_rate"] > 0.0
        assert "total_ms" in rl["stages"]
        assert "rerank_ms" in rl["stages"]
        if host_name in ("serve_http", "mcp_http"):
            assert rl["sample_count"] == 1
            assert rl["abstention_rate"] == 1.0
            assert rl["stages"]["total_ms"]["p50_ms"] == 120.0
            assert rl["stages"]["rerank_ms"]["p50_ms"] == 40.0
        assert "recent" not in rl

        serialized = json.dumps(block)
        for forbidden in (
            secret_pg_pw,
            secret_llm_key,
            secret_rerank_key,
            secret_session_id,
            secret_token,
            "hermes-private-host",
            "qa_private_source_1",
        ):
            assert forbidden not in serialized, f"{host_name} leaked forbidden value {forbidden!r}"

    # Unauthenticated /health responses must not expose tenant/project/session IDs
    for unauth_name, payload in (("serve_http", serve_health), ("mcp_http", mcp_http_health)):
        raw_str = json.dumps(payload)
        assert "proj_alpha" not in raw_str, f"{unauth_name} leaked project_id"
        assert "codex@m1" not in raw_str, f"{unauth_name} leaked agent_id"
        assert secret_session_id not in raw_str, f"{unauth_name} leaked session_id"


# ── 5. CLI toggles, validation, show(), and help parity ──────────────────────


def test_config_control_and_cli_toggles_for_abstention_and_m2(tmp_path: Path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "basePath: /tmp/v3-test",
                "storage:",
                "  pg:",
                "    host: 127.0.0.1",
                "    port: 5432",
                "    database: mem",
                "    user: u",
                "    password: super-secret-pg-password",
                "llm:",
                "  provider: openai",
                "  base_url: http://llm.invalid/v1",
                "  model: test-model",
                "  api_key: sk-super-secret-llm-key",
                "prefetch:",
                "  enabled: true",
                "",
            ]
        ),
        encoding="utf-8",
    )

    svc = ConfigControlService(path=cfg_path)
    for toggle in M2_AND_ABSTENTION_TOGGLES:
        assert toggle in SUPPORTED_TOGGLE_PATHS
        key_suffix = toggle.split(".", 1)[1]
        assert key_suffix in PREFETCH_TOGGLE_KEYS
        svc.set_toggle(toggle, True)
        shown_json = json.loads(svc.show(as_json=True))
        assert shown_json["toggles"][toggle] is True

        svc.set_toggle(toggle, False)
        shown_json = json.loads(svc.show(as_json=True))
        assert shown_json["toggles"][toggle] is False

    # Redaction preserved in show()
    shown_text = svc.show(redact=True)
    assert "super-secret-pg-password" not in shown_text
    assert "sk-super-secret-llm-key" not in shown_text
    for toggle in M2_AND_ABSTENTION_TOGGLES:
        assert f"{toggle}: False" in shown_text

    # Reject unknown toggle and invalid type
    with pytest.raises(ConfigValidationError) as exc_unknown:
        svc.set_toggle("prefetch.m2_nonexistent", True)
    assert any(i.code == "UNKNOWN_TOGGLE" for i in exc_unknown.value.issues)

    with pytest.raises(ConfigValidationError) as exc_bad_type:
        svc.set_toggle("prefetch.abstention_enabled", "yes")  # type: ignore[arg-type]
    assert any(i.code == "BAD_TYPE" for i in exc_bad_type.value.issues)

    # CLI help lists all abstention and M2 toggles
    import argparse

    root_parser = argparse.ArgumentParser(prog="v3core")
    root_subs = root_parser.add_subparsers(dest="command")
    cfg_parser = config_cli.add_config_parser(root_subs)
    help_chunks: list[str] = []
    for sub_action in cfg_parser._actions:
        sub_choices = getattr(sub_action, "choices", None)
        if isinstance(sub_choices, dict) and "set-toggle" in sub_choices:
            help_chunks.append(sub_choices["set-toggle"].format_help())
    help_text = "\n".join(help_chunks)
    for toggle in M2_AND_ABSTENTION_TOGGLES:
        assert toggle in help_text, f"{toggle} missing from config set-toggle --help"


# ── 6. docs/CONFIGURATION.md parity with config_model.py defaults ────────────


def test_configuration_md_documents_abstention_and_m2_defaults():
    doc_path = REPO_ROOT / "docs" / "CONFIGURATION.md"
    text = doc_path.read_text(encoding="utf-8")
    defaults = PrefetchConfig()

    expected_entries = {
        "prefetch.abstention_enabled": str(defaults.abstention_enabled).lower(),
        "prefetch.min_rerank_score": f"{defaults.min_rerank_score:.2f}",
        "prefetch.min_rrf_score": f"{defaults.min_rrf_score}",
        "prefetch.min_vector_cosine": f"{defaults.min_vector_cosine:.2f}",
        "prefetch.min_claim_lex_score": f"{defaults.min_claim_lex_score:.2f}",
        "prefetch.m2_shadow_mode": str(defaults.m2_shadow_mode).lower(),
        "prefetch.m2_rerank_window": str(defaults.m2_rerank_window).lower(),
        "prefetch.m2_source_dedupe": str(defaults.m2_source_dedupe).lower(),
        "prefetch.m2_bounded_complement": str(defaults.m2_bounded_complement).lower(),
        "prefetch.m2_last_slot_rerank": str(defaults.m2_last_slot_rerank).lower(),
        "prefetch.m2_extra_injection_passage": str(defaults.m2_extra_injection_passage).lower(),
        "prefetch.m2_qa_tail_reclaim": str(defaults.m2_qa_tail_reclaim).lower(),
    }
    for key, default_str in expected_entries.items():
        assert f"`{key}`" in text, f"{key} missing from docs/CONFIGURATION.md"
        assert default_str in text, f"default {default_str} for {key} missing from docs/CONFIGURATION.md"
