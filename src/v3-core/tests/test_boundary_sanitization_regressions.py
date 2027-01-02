"""End-to-end regression tests for boundary sanitization and safe exception formatting.

Verifies that PostgreSQL DSN passwords, Bearer JWTs, query string API keys,
proxy credentials, and OS home-directory paths are scrubbed across:
  1. ``sanitize_nested()`` in ``v3core.reliability.redaction``
  2. ``RecallTrace.warn()``, ``error()``, ``to_dict()``, and ``to_json()``
  3. ``doctor_full._probe_bearer_auth()`` and ``health._default_deep_auth_runner()``
  4. ``derived_rebuild.rebuild_topic()`` and ``derived_rebuild_tool.handle_v3_rebuild()``
  5. ``active_memory_store`` errors and ``mcp_gateway`` response boundaries
  6. Recall loggers in ``recall_pool.py``, ``topic_recall.py``,
     ``claim_recall.py``, and ``graph_recall.py``
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from v3core import claim_recall, derived_rebuild, doctor_full, graph_recall
from v3core.active_memory_store import ActiveMemoryWriter
from v3core.mcp_gateway import MCPCallerIdentity, MCPGateway
from v3core.recall_v2.contracts import (
    ALL_LANES,
    CanonicalAlgorithmSnapshot,
    LanePlan,
    QueryContext,
    QueryPlan,
)
from v3core.recall_v2.trace import RecallTrace
from v3core.reliability import health as health_mod
from v3core.reliability.redaction import sanitize_nested, sanitize_text
from v3core.tools import derived_rebuild_tool
from v3core.topic_recall import TopicRecall


SECRET_VALUES = (
    "PgSuperSecret99",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SigSecretToken999",
    "sk-query-secret-12345",
    "AIzaQuerySecret67890",
    "ProxyPass!888",
    "alice_dev",
    "bob_ops",
    "carol_win",
)

LEAK_BLOB = (
    "db=postgresql://pgadmin:PgSuperSecret99@db.prod.internal:5432/v3embeddings "
    "auth=Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SigSecretToken999 "
    "url=https://api.provider.test/v1/embed?api_key=sk-query-secret-12345&key=AIzaQuerySecret67890 "
    "proxy=http://proxy_alice:ProxyPass!888@proxy.corp.internal:8080 "
    "mac=/Users/alice_dev/.hippocampus/config.yaml "
    "linux=/home/bob_ops/v3core/app.py "
    r"win=C:\Users\carol_win\AppData\Local\v3.db"
)


def _assert_no_secrets(text: str) -> None:
    for secret in SECRET_VALUES:
        assert secret not in text, f"secret {secret!r} leaked in: {text!r}"


# ── 1) sanitize_nested & sanitize_text ──────────────────────────────────────


def test_sanitize_nested_scrubs_recursive_containers_and_preserves_scalars():
    raw = {
        "status": "fail",
        "code": 502,
        "latency_ms": 12.5,
        "retryable": False,
        "empty": None,
        "detail": LEAK_BLOB,
        "evidence": {
            "endpoint": "https://proxy_alice:ProxyPass!888@api.test/v1?key=AIzaQuerySecret67890&api_key=sk-query-secret-12345",
            "nested_list": [LEAK_BLOB, 42, ("/Users/alice_dev/secret.txt", True)],
        },
    }
    cleaned = sanitize_nested(raw)
    assert cleaned["status"] == "fail"
    assert cleaned["code"] == 502
    assert cleaned["latency_ms"] == 12.5
    assert cleaned["retryable"] is False
    assert cleaned["empty"] is None
    assert cleaned["evidence"]["nested_list"][1] == 42
    assert isinstance(cleaned["evidence"]["nested_list"][2], tuple)
    assert cleaned["evidence"]["nested_list"][2][1] is True

    serialized = json.dumps(cleaned, ensure_ascii=False)
    _assert_no_secrets(serialized)


def test_sanitize_text_scrubs_query_key_param():
    out = sanitize_text(
        "GET https://generativelanguage.googleapis.com/v1/models?key=AIzaQuerySecret67890&alt=json",
        max_len=None,
    )
    assert "AIzaQuerySecret67890" not in out
    assert "key=<redacted>" in out
    assert "alt=json" in out


# ── 2) RecallTrace.warn / error / to_dict / to_json ─────────────────────────


def test_recall_trace_sanitizes_warn_error_and_to_json_including_direct_mutations():
    ctx = QueryContext(
        query_id="q-test",
        query_text="hello",
        deadline_monotonic=100.0,
        budget_ms=1000,
        limit=5,
        max_chars=2000,
    )
    plan = QueryPlan(
        query_id="q-test",
        lanes=tuple(
            LanePlan(
                name=lane,
                enabled=True,
                budget_ms=1000,
                deadline_monotonic=100.0,
                candidate_limit=10,
            )
            for lane in ALL_LANES
        ),
        deadline_monotonic=100.0,
        budget_ms=1000,
        rerank_enabled=False,
        rerank_limit=10,
        final_limit=5,
        max_chars=2000,
        algorithm=CanonicalAlgorithmSnapshot(),
    )
    trace = RecallTrace(query_context=ctx, query_plan=plan)

    trace.warn(f"warn: {LEAK_BLOB}")
    trace.error(f"lane=vector: {LEAK_BLOB}")

    # In-memory attributes must already be scrubbed
    _assert_no_secrets("\n".join(trace.warnings))
    _assert_no_secrets("\n".join(trace.errors))

    # Even if a caller bypasses warn()/error() and mutates lists directly,
    # to_dict() and to_json() must still scrub at the serialization boundary.
    trace.warnings.append(f"direct_warn: {LEAK_BLOB}")
    trace.errors.append(f"direct_error: {LEAK_BLOB}")

    as_dict = trace.to_dict()
    _assert_no_secrets("\n".join(as_dict["warnings"]))
    _assert_no_secrets("\n".join(as_dict["errors"]))

    as_json = trace.to_json()
    _assert_no_secrets(as_json)


# ── 3) doctor_full._probe_bearer_auth & health._default_deep_auth_runner ────


def test_doctor_full_probe_bearer_auth_redacts_detail_and_evidence(monkeypatch):
    def _boom_post(*args, **kwargs):
        raise requests.exceptions.ProxyError(f"proxy tunnel failed: {LEAK_BLOB}")

    monkeypatch.setattr(doctor_full.requests, "post", _boom_post)

    cfg_view = {
        "embed": {
            "api_key": "sk-top-secret-key",
            "endpoint": "https://proxy_alice:ProxyPass!888@api.provider.test/v1/embed?api_key=sk-query-secret-12345&key=AIzaQuerySecret67890",
            "model": "text-embedding-3-small",
        }
    }
    res = doctor_full._check_auth_embedding(cfg_view, timeout=2.0)
    assert res["status"] == "fail"
    serialized = json.dumps(res, ensure_ascii=False)
    _assert_no_secrets(serialized)
    assert "sk-top-secret-key" not in serialized


def test_default_deep_auth_runner_sanitizes_custom_probe_dicts(monkeypatch):
    def _leaky_probe(cfg_view, timeout):
        return {
            "id": "embedding_auth",
            "status": "fail",
            "detail": f"custom probe failed: {LEAK_BLOB}",
            "evidence": {
                "endpoint": "https://proxy_alice:ProxyPass!888@api.test/v1?key=AIzaQuerySecret67890",
                "paths": ["/Users/alice_dev/profile", r"C:\Users\carol_win\secret.ini"],
            },
        }

    monkeypatch.setattr(doctor_full, "_check_auth_embedding", _leaky_probe)
    monkeypatch.setattr(doctor_full, "_check_auth_rerank", _leaky_probe)
    monkeypatch.setattr(doctor_full, "_check_auth_llm", _leaky_probe)

    result = health_mod._default_deep_auth_runner({}, timeout=1.0)
    serialized = json.dumps(result, ensure_ascii=False)
    _assert_no_secrets(serialized)
    assert result["embedding"]["status"] == "fail"


# ── 4) derived_rebuild & handle_v3_rebuild ──────────────────────────────────


def test_derived_rebuild_and_tool_boundary_scrub_secrets(monkeypatch):
    # Direct derived_rebuild failure path
    class _FailingPg:
        def lease(self, timeout=None):
            raise RuntimeError(f"pg lease failed: {LEAK_BLOB}")

    receipt = derived_rebuild.rebuild_topic(_FailingPg(), correction_id="cor_1")
    assert receipt["success"] is False
    assert receipt["status"] == derived_rebuild.REBUILD_FAILED
    _assert_no_secrets(json.dumps(receipt, ensure_ascii=False))

    # Boundary defense in handle_v3_rebuild even if rebuild_topic returns raw secrets
    monkeypatch.setattr(
        derived_rebuild,
        "rebuild_topic",
        lambda *a, **kw: {
            "success": False,
            "status": derived_rebuild.REBUILD_FAILED,
            "error": f"upstream leak: {LEAK_BLOB}",
            "results": [{"derived_id": "t_1", "error": f"row leak: {LEAK_BLOB}"}],
        },
    )
    raw_json = derived_rebuild_tool.handle_v3_rebuild(
        {"correction_id": "cor_1"},
        pg=_FailingPg(),
    )
    parsed = json.loads(raw_json)
    assert parsed["success"] is False
    assert parsed["action"] == "rebuild"
    _assert_no_secrets(raw_json)


# ── 5) active_memory_store & mcp_gateway response boundaries ────────────────


def test_active_memory_store_and_mcp_gateway_scrub_errors(monkeypatch):
    class _BrokenPool:
        def lease(self, timeout=None, deadline=None):
            raise RuntimeError(f"pool connect error: {LEAK_BLOB}")

    writer = ActiveMemoryWriter(pool=_BrokenPool())
    res = writer.create(
        category="fact",
        title="Test",
        content="Some fact",
    )
    assert res.durable is False
    assert res.error
    _assert_no_secrets(res.error)

    # Now test mcp_gateway boundaries with a fake store/core returning raw secrets
    class _LeakyCore:
        def __init__(self):
            self._pg_pool = _BrokenPool()

        def store_card(self, **kw):
            return SimpleNamespace(
                durable=False,
                durable_store="pg",
                status="DURABLE_FAILED",
                source_id="m_1",
                card=None,
                error=f"store_card raw error: {LEAK_BLOB}",
                warnings=[f"warn raw: {LEAK_BLOB}"],
            )

    class _LeakyWriter:
        def __init__(self, *a, **kw):
            pass

        def correct(self, *a, **kw):
            return {
                "success": False,
                "error_code": "DURABLE_FAILED",
                "error": f"correct raw error: {LEAK_BLOB}",
                "warnings": [f"correct warn: {LEAK_BLOB}"],
            }

    class _LeakyReader:
        def __init__(self, *a, **kw):
            pass

        def get_by_id(self, mid):
            return {"memory_id": mid, "provenance": {"scope": "global"}}

        def read_version(self, *a, **kw):
            return {
                "success": False,
                "error_code": "DURABLE_FAILED",
                "error": f"timeline raw error: {LEAK_BLOB}",
                "warnings": [f"timeline warn: {LEAK_BLOB}"],
            }

    import v3core.active_memory_store as ams_mod

    monkeypatch.setattr(ams_mod, "ActiveMemoryWriter", _LeakyWriter)
    monkeypatch.setattr(ams_mod, "ActiveMemoryReader", _LeakyReader)

    identity = MCPCallerIdentity(
        harness="test",
        machine_id="host",
        permission_tier="full",
        allow_unscoped=True,
    )
    gw = MCPGateway(identity=identity, core=_LeakyCore())

    rem_json = gw.memory_remember(category="fact", title="T", content="C", scope="global")
    assert json.loads(rem_json)["success"] is False
    _assert_no_secrets(rem_json)

    cor_json = gw.memory_correct(memory_id="m_1", mode="withdraw")
    assert json.loads(cor_json)["success"] is False
    _assert_no_secrets(cor_json)

    tl_json = gw.memory_timeline(target="memory", memory_id="m_1")
    assert json.loads(tl_json)["success"] is False
    _assert_no_secrets(tl_json)


# ── 6) Recall loggers scrub before truncation ───────────────────────────────


def test_recall_loggers_scrub_secrets_before_truncation(monkeypatch, caplog):
    # Place secret right across the old 60/100/120 char slice boundaries
    padded_secret = (
        ("A" * 50)
        + " postgresql://pgadmin:PgSuperSecret99@db.prod.internal:5432/v3embeddings "
        + "Bearer eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SigSecretToken999 "
        + "/Users/alice_dev/secret.db"
    )

    class _FailingPg:
        def lease(self, timeout=None, deadline=None):
            raise RuntimeError(padded_secret)

    with caplog.at_level(logging.DEBUG):
        # 1) claim_recall
        out_claims = claim_recall.fetch_active_claims_for_topics(_FailingPg(), ["t_1"])
        assert out_claims == {}

        # 2) graph_recall
        out_graph = graph_recall.fetch_related_topics(_FailingPg(), ["t_1"])
        assert out_graph == []

        # 3) topic_recall.match embedding failure
        tr = TopicRecall.__new__(TopicRecall)
        tr._embed_cfg = {"endpoint": "http://localhost:9999"}
        tr._topics = []
        tr._emb_matrix = None
        tr._emb_norms = None
        monkeypatch.setattr(tr, "_ensure_loaded", lambda *a, **kw: None)
        import v3core.topic_recall as tr_mod

        monkeypatch.setattr(
            tr_mod,
            "call_embedding",
            lambda *a, **kw: (_ for _ in ()).throw(RuntimeError(padded_secret)),
        )
        out_topics = tr.match("hello world", top_k=3)
        assert out_topics == []

    combined_logs = "\n".join(rec.getMessage() for rec in caplog.records)
    assert combined_logs
    _assert_no_secrets(combined_logs)
    assert "PgSuper" not in combined_logs


def test_no_raw_exception_slices_in_recall_modules():
    src_root = Path(__file__).resolve().parents[1] / "src" / "v3core"
    pattern = re.compile(r"\bstr\(\s*(?:e|_e|exc|_qe|_am_kw_exc|_am_kw_outer|_am_vec_exc|_am_vec_outer|_err_exc)\s*\)\s*\[:")
    for filename in ("recall_pool.py", "topic_recall.py", "claim_recall.py", "graph_recall.py"):
        content = (src_root / filename).read_text(encoding="utf-8")
        # Ignore docstring lines
        code_lines = [
            (idx + 1, line)
            for idx, line in enumerate(content.splitlines())
            if not line.lstrip().startswith(("#", "*")) and "``error(" not in line
        ]
        matches = [f"{filename}:{ln}: {txt.strip()}" for ln, txt in code_lines if pattern.search(txt)]
        assert not matches, f"Found raw exception slices in {filename}: {matches}"
