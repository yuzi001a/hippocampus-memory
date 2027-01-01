"""Regression tests for unified text redaction and health/log scrubbing.

Covers all acceptance criteria:
  1. ``_safe_err`` redacts a PostgreSQL DSN starting at character 175 without
     leaking any password prefix, and preserves its ``(e, max_len=80)`` contract.
  2. Both ``_safe_err`` and ``sanitize_text`` redact JSON-quoted ``apiKey``,
     ``password``, ``token``, and ``secret`` values.
  3. ``v3_health`` never outputs sampled topic or explicit-memory text, raw
     ``basePath``, unredacted observer exceptions, or URL query parameters and
     userinfo.
  4. Embedding, LLM, gateway, MCP HTTP, recall, and serve log paths emit no raw
     secrets, unredacted tracebacks, or raw user queries.
"""
from __future__ import annotations

import inspect
import json
import logging
from types import SimpleNamespace

import pytest
import requests

import v3core
from v3core import _safe_err
from v3core.reliability.redaction import query_fingerprint, sanitize_text, sanitize_url
from v3core.tools import health as health_mod


# ── 1) _safe_err & sanitize_text contract ───────────────────────────────────


def test_safe_err_signature_compatible_with_hermes_plugin():
    sig = inspect.signature(_safe_err)
    params = list(sig.parameters.values())
    assert [p.name for p in params] == ["e", "max_len"]
    assert params[1].default == 80


def test_safe_err_redacts_dsn_starting_at_char_175_without_password_prefix():
    prefix = "X" * 175
    dsn = "postgresql://admin:SuperSecretPass99@db.prod.internal:5432/v3embeddings"
    exc = RuntimeError(f"{prefix}{dsn}")

    out_default = _safe_err(exc)
    assert len(out_default) <= 80
    assert "Super" not in out_default
    assert "admin" not in out_default

    out_200 = _safe_err(exc, max_len=200)
    assert len(out_200) <= 200
    assert "Super" not in out_200
    assert "Secret" not in out_200
    assert "admin" not in out_200
    assert "postgresql://***@" in out_200

    # Even if an upstream error string was already pre-truncated before '@',
    # _safe_err must still scrub the partial DSN userinfo.
    pre_truncated = RuntimeError(f"{prefix}postgresql://admin:SuperSecret")
    out_partial = _safe_err(pre_truncated, max_len=240)
    assert "Super" not in out_partial
    assert "admin" not in out_partial
    assert "postgresql://***" in out_partial


def test_safe_err_and_sanitize_text_redact_json_quoted_credentials():
    raw = json.dumps(
        {
            "error": "auth failed",
            "apiKey": "sk-json-key-777",
            "password": "JsonPassword!42",
            "token": "tok_json_999",
            "secret": "sec_json_888",
        }
    )
    for fn_out in (
        sanitize_text(raw, max_len=500),
        _safe_err(RuntimeError(raw), max_len=500),
    ):
        for secret in ("sk-json-key-777", "JsonPassword!42", "tok_json_999", "sec_json_888"):
            assert secret not in fn_out, f"secret {secret!r} leaked in {fn_out!r}"
        assert "<redacted>" in fn_out


# ── 2) v3_health scrubbing ──────────────────────────────────────────────────


def test_v3_health_never_leaks_memory_tokens_basepath_observer_err_or_url_creds(
    tmp_path, monkeypatch
):
    secret_dir = tmp_path / "private_user_home_alice" / "profile_dir"
    secret_dir.mkdir(parents=True, exist_ok=True)
    # Intentionally do NOT create observer_state.json to trigger missing-file path

    class _Cur:
        def __init__(self):
            self._rows = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            q = " ".join(str(sql).split()).lower()
            if "select title from public.topics" in q:
                self._rows = [("ProjectApollo-SSN-12345",)]
            elif "select content from public.explicit_memories" in q:
                self._rows = [("PrivateBankAccount-987654",)]
            elif q.startswith("select count(*) from"):
                self._rows = [(1,)]
            elif "group by 1" in q:
                self._rows = []
            else:
                self._rows = [(0,)]

        def fetchone(self):
            return self._rows[0] if self._rows else (0,)

        def fetchall(self):
            return list(self._rows)

        def close(self):
            pass

    class _Conn:
        autocommit = True

        def cursor(self):
            return _Cur()

        def rollback(self):
            pass

        def close(self):
            pass

    class _FakePgStore:
        def __init__(self, *a, **kw):
            pass

        def _connect(self):
            return _Conn()

        def lease(self, *a, **kw):
            import contextlib

            @contextlib.contextmanager
            def _cm():
                yield _Conn()

            return _cm()

    monkeypatch.setattr("v3core.pg_store.PgEmbedStore", _FakePgStore)
    monkeypatch.setattr("v3core.prefetch.prefetch", lambda query, limit=1, pg=None: [])
    monkeypatch.setattr("v3core.embedding.call_embedding", lambda text, cfg, **kw: [0.1, 0.2])
    monkeypatch.setattr("v3core.llmstatus.build_llm_check", lambda cfg: {"degraded": False})

    raw_endpoint = "https://embeduser:EmbedPass123@embed.example.com:8443/v1/embeddings?api_key=sk-url-secret&mode=fast"
    raw = health_mod.handle_v3_health(
        {},
        pool=object(),
        effective_config={
            "basePath": str(secret_dir),
            "storage": {
                "pg": {"host": "localhost"},
                "embed": {
                    "endpoint": raw_endpoint,
                    "model": "BAAI/bge-m3",
                    "apiKey": "sk-cfg-secret",
                    "dim": 2,
                },
            },
        },
    )
    payload = json.loads(raw)

    # 1. No sampled topic or explicit-memory token leaked
    assert "ProjectApollo" not in raw
    assert "SSN-12345" not in raw
    assert "PrivateBankAccount" not in raw
    assert payload["checks"]["prefetch"]["probe_query"] == "<redacted>"
    assert payload["checks"]["prefetch"]["probe_source"] == "topics"

    # 2. No raw basePath leaked in observer error
    assert "private_user_home_alice" not in raw
    assert str(secret_dir) not in raw
    obs = payload["checks"]["observer"]
    assert obs["stalled"] is True
    assert "path_label" in obs
    assert obs["path_label"]["kind"] == "observer_base"
    assert len(obs["path_label"]["hash12"]) == 12

    # 3. Embed endpoint stripped of userinfo and query parameters
    assert "embeduser" not in raw
    assert "EmbedPass123" not in raw
    assert "sk-url-secret" not in raw
    assert "sk-cfg-secret" not in raw
    assert payload["checks"]["embed"]["endpoint"] == "https://embed.example.com:8443/v1/embeddings"


def test_read_observer_state_redacts_exceptions(tmp_path, monkeypatch):
    state_file = tmp_path / "observer_state.json"
    state_file.write_text("{bad json", encoding="utf-8")

    def boom_read_text(*a, **kw):
        raise RuntimeError(
            'failed reading state with {"apiKey": "sk-obs-secret"} '
            "postgresql://obs:ObsPass99@db.local:5432/v3"
        )

    monkeypatch.setattr(type(state_file), "read_text", boom_read_text)
    res = health_mod._read_observer_state({"basePath": str(tmp_path)})
    assert "_error" in res
    assert "sk-obs-secret" not in res["_error"]
    assert "ObsPass99" not in res["_error"]

    obs = health_mod._observer_check(res, qa_count=10)
    assert "sk-obs-secret" not in obs["error"]
    assert "ObsPass99" not in obs["error"]


# ── 3) Embedding log scrubbing ──────────────────────────────────────────────


def test_embedding_call_and_batch_scrub_url_body_and_errors(monkeypatch, caplog):
    from v3core import embedding as emb_mod

    secret_endpoint = "https://u:EmbedUrlPass@api.embed.local/v1/embeddings?api_key=sk-query-secret"
    secret_body = '{"error": "bad key", "apiKey": "sk-body-secret", "token": "tok-body-99"}'

    class _FakeResp:
        status_code = 400
        text = secret_body

        def raise_for_status(self):
            raise requests.HTTPError(
                f"400 Client Error for url: {secret_endpoint} body={secret_body}",
                response=self,
            )

    monkeypatch.setattr(requests, "post", lambda *a, **kw: _FakeResp())

    embed_cfg = emb_mod.build_embed_cfg(
        {
            "storage": {
                "embed": {
                    "endpoint": secret_endpoint,
                    "model": "BAAI/bge-m3",
                    "apiKey": "sk-header-secret",
                    "dim": 4,
                }
            }
        }
    )

    with caplog.at_level(logging.WARNING, logger="v3core.embedding"):
        with pytest.raises(emb_mod.EmbeddingCallError) as exc_info:
            emb_mod.call_embedding("hello world", embed_cfg, cache=False, retries=0)

    log_blob = "\n".join(r.getMessage() for r in caplog.records)
    err_msg = str(exc_info.value)
    for leaked in ("EmbedUrlPass", "sk-query-secret", "sk-body-secret", "tok-body-99", "sk-header-secret"):
        assert leaked not in log_blob, f"call_embedding log leaked {leaked!r}: {log_blob}"
        assert leaked not in err_msg, f"EmbeddingCallError leaked {leaked!r}: {err_msg}"
    assert "https://api.embed.local/v1/embeddings" in log_blob

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="v3core.embedding"):
        with pytest.raises(requests.HTTPError):
            emb_mod.embed_batch(["hello"], embed_cfg, retries=1)

    batch_log = "\n".join(r.getMessage() for r in caplog.records)
    for leaked in ("EmbedUrlPass", "sk-query-secret", "sk-body-secret", "tok-body-99"):
        assert leaked not in batch_log, f"embed_batch log leaked {leaked!r}: {batch_log}"
    assert "https://api.embed.local/v1/embeddings" in batch_log


# ── 4) LLM & LLM Gateway log scrubbing ──────────────────────────────────────


def test_llm_and_gateway_scrub_http_error_bodies(monkeypatch, caplog):
    from v3core.llm import LLMClient
    from v3core.llm_gateway import ModelRequest, gateway as gw_mod

    secret_body = '{"error": "upstream", "apiKey": "sk-llm-body-secret", "password": "LlmBodyPassword!"}'

    class _FakeResp:
        def __init__(self, status_code: int, text: str):
            self.status_code = status_code
            self.text = text
            self.headers = {}

        def raise_for_status(self):
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)

    # 4a. llm_gateway retryable HTTP status warning
    responses = [_FakeResp(503, secret_body), _FakeResp(503, secret_body)]

    def fake_post(*a, **kw):
        return responses.pop(0)

    req = ModelRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hi"}],
        api_key="sk-req-key",
        base_url="https://api.llm.local/v1",
        retry_attempts=2,
        retry_backoff_schedule=(0.0,),
    )
    with caplog.at_level(logging.WARNING, logger="v3core.llm_gateway"):
        res = gw_mod.invoke(req, post_fn=fake_post, sleep_fn=lambda _: None)
    assert not res.ok
    gw_log = "\n".join(r.getMessage() for r in caplog.records)
    assert "sk-llm-body-secret" not in gw_log
    assert "LlmBodyPassword!" not in gw_log

    # 4b. llm.py HTTP >= 400 error log
    caplog.clear()
    client = LLMClient(
        config={
            "llm": {
                "provider": "minimax",
                "model": "MiniMax-M2.7",
                "api_key": "sk-client-key",
                "base_url": "https://api.minimaxi.com/v1",
            }
        }
    )
    fake_bad = _FakeResp(400, secret_body)
    fake_res = SimpleNamespace(
        ok=False,
        status_code=400,
        raw_response=fake_bad,
        exception=None,
        error="bad request",
    )
    monkeypatch.setattr("v3core.llm_gateway.invoke", lambda *a, **kw: fake_res)
    with caplog.at_level(logging.ERROR, logger="v3core.llm"):
        with pytest.raises(requests.HTTPError):
            client._chat_minimax("sys", [{"role": "user", "content": "hi"}], 0.3)

    llm_log = "\n".join(r.getMessage() for r in caplog.records)
    assert "sk-llm-body-secret" not in llm_log
    assert "LlmBodyPassword!" not in llm_log


# ── 5) MCP HTTP & serve.py traceback scrubbing ───────────────────────────────


def test_mcp_http_and_serve_sanitize_startup_tracebacks(monkeypatch, caplog):
    from v3core import mcp_http, serve

    dsn_secret = "postgresql://bootuser:BootPass999@db.local:5432/v3"

    class _BoomCore:
        def __init__(self, *a, **kw):
            pass

        def initialize(self):
            raise RuntimeError(f'init failed for {dsn_secret} {{"apiKey": "sk-boot-secret"}}')

    monkeypatch.setattr(v3core, "V3Core", _BoomCore)

    with caplog.at_level(logging.ERROR, logger="v3core.mcp_http"):
        with pytest.raises(SystemExit):
            mcp_http.run_mcp_http(host="127.0.0.1", port=0, profile="default")
    mcp_log = "\n".join(r.getMessage() for r in caplog.records)
    assert "BootPass999" not in mcp_log
    assert "sk-boot-secret" not in mcp_log
    assert "postgresql://***@" in mcp_log

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="v3core.serve"):
        with pytest.raises(SystemExit):
            serve.serve(host="127.0.0.1", port=0, profile="default")
    serve_log = "\n".join(r.getMessage() for r in caplog.records)
    assert "BootPass999" not in serve_log
    assert "sk-boot-secret" not in serve_log
    assert "postgresql://***@" in serve_log


# ── 6) recall_pool.py & serve.py query log scrubbing ────────────────────────


def test_recall_pool_query_expanded_log_emits_only_fingerprint(monkeypatch, caplog):
    from v3core import recall_pool as rp

    raw_query = "PatientJohnDoe-ConfidentialDiagnosis-42"
    expanded_query = f"{raw_query} ExpandedPrivateAlias-99"

    monkeypatch.setattr(rp, "_maybe_expand_query", lambda *a, **kw: expanded_query)

    with caplog.at_level(logging.INFO, logger="v3core.recall_pool"):
        rp.recall_pool(
            raw_query,
            include_keyword=False,
            include_card_vector=False,
            include_message_vector=False,
            include_effective=False,
            include_topic=False,
            include_yin=False,
            include_notes=False,
            pg=None,
        )

    rp_log = "\n".join(r.getMessage() for r in caplog.records)
    assert "PatientJohnDoe" not in rp_log
    assert "ConfidentialDiagnosis" not in rp_log
    assert "ExpandedPrivateAlias" not in rp_log
    assert query_fingerprint(raw_query) in rp_log
    assert query_fingerprint(expanded_query) in rp_log


def test_serve_prefetch_failure_log_emits_only_fingerprint(caplog):
    from v3core import serve

    raw_query = "PrivateMedicalRecord-SSN-555-0199"

    class _BoomCore:
        config = None

        def prefetch_to_context_block(self, *a, **kw):
            raise RuntimeError("boom password=ServePassSecret")

    handler_cls = serve.build_handler(_BoomCore(), {})
    handler = handler_cls.__new__(handler_cls)
    sent = []
    handler._send_json = lambda code, payload: sent.append((code, payload))

    with caplog.at_level(logging.WARNING, logger="v3core.serve"):
        handler._handle_prefetch({"query": raw_query, "session_id": "s1"})

    assert sent and sent[0][0] == 500
    assert "ServePassSecret" not in json.dumps(sent[0][1])
    serve_log = "\n".join(r.getMessage() for r in caplog.records)
    assert "PrivateMedicalRecord" not in serve_log
    assert "555-0199" not in serve_log
    assert "ServePassSecret" not in serve_log
    assert query_fingerprint(raw_query) in serve_log
