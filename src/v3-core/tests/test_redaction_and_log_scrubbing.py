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
    from v3core.reliability.redaction import RedactingLogFilter

    with caplog.at_level(logging.ERROR, logger="v3core.mcp_http"):
        with pytest.raises(SystemExit):
            mcp_http.run_mcp_http(host="127.0.0.1", port=0, profile="default")
    assert any(
        isinstance(f, RedactingLogFilter)
        for f in logging.getLogger("v3core.mcp_http").filters
    )
    mcp_log = "\n".join(r.getMessage() for r in caplog.records)
    assert "BootPass999" not in mcp_log
    assert "sk-boot-secret" not in mcp_log
    assert "postgresql://***@" in mcp_log

    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="v3core.serve"):
        with pytest.raises(SystemExit):
            serve.serve(host="127.0.0.1", port=0, profile="default")
    assert any(
        isinstance(f, RedactingLogFilter)
        for f in logging.getLogger("v3core.serve").filters
    )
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


# ── 7) Centralized helpers & RedactingLogFilter ─────────────────────────────


def test_mask_home_paths_format_safe_exception_and_sanitize_traceback():
    from v3core.reliability.redaction import (
        format_safe_exception,
        mask_home_paths,
        sanitize_traceback,
    )

    sample = (
        'File "/Users/alice/dev/app.py", line 12\n'
        'File "/home/bob/hippo/serve.py", line 34\n'
        r'File "C:\Users\charlie\repo\mcp.py", line 56'
        "\n"
        'File "D:/Users/dana/work/doc.py", line 78\n'
    )
    masked = mask_home_paths(sample)
    for username in ("alice", "bob", "charlie", "dana"):
        assert username not in masked
    assert "~/dev/app.py" in masked
    assert "~/hippo/serve.py" in masked
    assert r"~\repo\mcp.py" in masked
    assert "~/work/doc.py" in masked

    exc = RuntimeError(
        'connect postgresql://dbu:DbPass77@pg.local:5432/v3 '
        'Bearer tok_abc.123 {"apiKey": "sk-secret-99"} '
        '/home/alice/secrets.yaml'
    )
    formatted = format_safe_exception(exc, max_len=240)
    assert formatted.startswith("RuntimeError: ")
    for secret in ("DbPass77", "dbu", "tok_abc.123", "sk-secret-99", "alice"):
        assert secret not in formatted
    assert "postgresql://***@" in formatted
    assert "~/secrets.yaml" in formatted

    try:
        raise ValueError(
            "boom at /Users/eve/private/key.pem password=TbSecret42 Bearer tok_tb_99"
        )
    except ValueError:
        tb = sanitize_traceback(limit=3)
    for secret in ("eve", "TbSecret42", "tok_tb_99"):
        assert secret not in tb
    assert "ValueError" in tb
    assert "~/private/key.pem" in tb


def test_redacting_log_filter_scrubs_messages_args_and_exc_info():
    from v3core.reliability.redaction import (
        RedactingLogFilter,
        install_redacting_log_filter,
    )

    test_logger = logging.getLogger("v3core.test_filter_surface")
    test_logger.setLevel(logging.DEBUG)
    test_logger.propagate = False
    records: list[logging.LogRecord] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _ListHandler()
    test_logger.handlers[:] = [handler]
    try:
        install_redacting_log_filter(test_logger)
        # Idempotent re-install should not duplicate filters
        install_redacting_log_filter(test_logger)
        assert sum(isinstance(f, RedactingLogFilter) for f in handler.filters) == 1

        test_logger.warning(
            "dsn=%s path=%s auth=%s",
            "postgresql://u:FilterPass1@h:5432/db",
            "/Users/frank/secret.txt",
            "Bearer filter_tok_88",
        )
        try:
            raise RuntimeError("boom api_key=sk-exc-filter-77 /home/grace/app.py")
        except RuntimeError:
            test_logger.error("exc failure", exc_info=True)
    finally:
        test_logger.handlers.clear()
        test_logger.filters.clear()

    assert len(records) == 2
    msg0 = records[0].getMessage()
    for secret in ("FilterPass1", "frank", "filter_tok_88"):
        assert secret not in msg0
    assert "postgresql://***@" in msg0
    assert "~/secret.txt" in msg0

    tb1 = records[1].exc_text or ""
    assert records[1].exc_info is None
    for secret in ("sk-exc-filter-77", "grace"):
        assert secret not in tb1
    assert "~/app.py" in tb1


# ── 8) serve.py do_GET / do_POST 404 & 500 scrubbing ────────────────────────


def test_serve_do_get_and_do_post_scrub_404_and_500(caplog):
    from v3core import serve

    class _BoomCore:
        config = None

        def _get_base_path(self):
            raise RuntimeError(
                "boom postgresql://suser:Serve500Pass@db:5432/v3 "
                "Bearer serve_tok_500 /Users/helen/db.conf"
            )

    handler_cls = serve.build_handler(_BoomCore(), {})

    # 8a. GET 404 scrubs query string
    h_get_404 = handler_cls.__new__(handler_cls)
    h_get_404.path = "/unknown/route?api_key=sk-get-404&token=tok-get-404"
    h_get_404.headers = {"Host": "127.0.0.1:8787"}
    sent: list[tuple[int, dict]] = []
    h_get_404._send_json = lambda code, payload: sent.append((code, payload))
    h_get_404.do_GET()
    assert sent[0][0] == 404
    body_404 = json.dumps(sent[0][1])
    assert "sk-get-404" not in body_404
    assert "tok-get-404" not in body_404
    assert "/unknown/route" in body_404

    # 8b. GET 500 scrubs path query string, DSN, bearer token, and home path
    h_get_500 = handler_cls.__new__(handler_cls)
    h_get_500.path = "/status?api_key=sk-get-500"
    h_get_500.headers = {"Host": "127.0.0.1:8787"}
    sent.clear()
    h_get_500._send_json = lambda code, payload: sent.append((code, payload))
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="v3core.serve"):
        h_get_500.do_GET()
    assert sent[0][0] == 500
    assert "Serve500Pass" not in json.dumps(sent[0][1])
    get_log = "\n".join(r.getMessage() for r in caplog.records)
    for secret in ("sk-get-500", "Serve500Pass", "serve_tok_500", "helen"):
        assert secret not in get_log
    assert "postgresql://***@" in get_log

    # 8c. POST 404 scrubs query string
    h_post_404 = handler_cls.__new__(handler_cls)
    h_post_404.path = "/missing/post?password=Post404Pass"
    h_post_404.headers = {"Host": "127.0.0.1:8787", "Content-Type": "application/json"}
    h_post_404._read_body = lambda: {"k": "v"}
    sent.clear()
    h_post_404._send_json = lambda code, payload: sent.append((code, payload))
    h_post_404.do_POST()
    assert sent[0][0] == 404
    assert "Post404Pass" not in json.dumps(sent[0][1])

    # 8d. POST 500 scrubs path query string and traceback secrets
    h_post_500 = handler_cls.__new__(handler_cls)
    h_post_500.path = "/events?token=post-500-tok"
    h_post_500.headers = {"Host": "127.0.0.1:8787", "Content-Type": "application/json"}
    h_post_500._read_body = lambda: {"k": "v"}

    def _boom_events(_body):
        raise RuntimeError(
            "post fail postgresql://pu:Post500Pass@db:5432/v3 /home/ivan/ev.log"
        )

    h_post_500._handle_events = _boom_events
    sent.clear()
    h_post_500._send_json = lambda code, payload: sent.append((code, payload))
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="v3core.serve"):
        h_post_500.do_POST()
    assert sent[0][0] == 500
    post_log = "\n".join(r.getMessage() for r in caplog.records)
    for secret in ("post-500-tok", "Post500Pass", "ivan"):
        assert secret not in post_log
    assert "postgresql://***@" in post_log


# ── 9) mcp_server.py run_mcp traceback scrubbing ────────────────────────────


def test_mcp_server_run_mcp_scrubs_startup_build_and_runtime_tracebacks(
    monkeypatch, caplog
):
    from v3core import mcp_server

    class _BoomInitCore:
        def __init__(self, *a, **kw):
            pass

        def initialize(self):
            raise RuntimeError(
                "init postgresql://mu:McpInitPass@db:5432/v3 /Users/judy/init.py"
            )

    monkeypatch.setattr(v3core, "V3Core", _BoomInitCore)
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="v3core.mcp_server"):
        with pytest.raises(SystemExit):
            mcp_server.run_mcp(profile="default")
    from v3core.reliability.redaction import RedactingLogFilter

    assert any(
        isinstance(f, RedactingLogFilter)
        for f in logging.getLogger("v3core.mcp_server").filters
    )
    init_log = "\n".join(r.getMessage() for r in caplog.records)
    for secret in ("McpInitPass", "judy"):
        assert secret not in init_log
    assert "postgresql://***@" in init_log

    class _OkCore:
        config = {}

        def __init__(self, *a, **kw):
            pass

        def initialize(self):
            pass

        def shutdown(self):
            pass

    fake_identity = SimpleNamespace(
        body_id="test@local",
        permission_tier="scoped_write",
        is_unscoped=False,
        project_id="proj1",
    )
    monkeypatch.setattr(v3core, "V3Core", _OkCore)
    monkeypatch.setattr(
        "v3core.mcp_gateway.resolve_caller_identity", lambda *a, **kw: fake_identity
    )

    # Build failure
    def _boom_build(*a, **kw):
        raise RuntimeError(
            "build failed Bearer mcp_build_tok_77 /home/karl/build.py"
        )

    monkeypatch.setattr(mcp_server, "_build_mcp_server", _boom_build)
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="v3core.mcp_server"):
        with pytest.raises(SystemExit):
            mcp_server.run_mcp(profile="default")
    build_log = "\n".join(r.getMessage() for r in caplog.records)
    for secret in ("mcp_build_tok_77", "karl"):
        assert secret not in build_log

    # Runtime failure
    class _BoomMcp:
        def run(self, transport="stdio"):
            raise RuntimeError(
                'runtime fail {"apiKey": "sk-mcp-run-88"} /Users/liam/run.py'
            )

    monkeypatch.setattr(
        mcp_server, "_build_mcp_server", lambda *a, **kw: (_BoomMcp(), ["memory_recall"])
    )
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="v3core.mcp_server"):
        mcp_server.run_mcp(profile="default")
    run_log = "\n".join(r.getMessage() for r in caplog.records)
    for secret in ("sk-mcp-run-88", "liam"):
        assert secret not in run_log


# ── 10) doctor_full.py detail & evidence.trace scrubbing ────────────────────


def test_doctor_full_safe_and_cli_scrub_detail_and_trace(monkeypatch, capsys):
    from v3core import doctor_full

    def _boom_check():
        raise RuntimeError(
            'probe failed postgresql://du:DocPass99@db:5432/v3 '
            '{"apiKey": "sk-doc-99"} /Users/mona/doctor.cfg'
        )

    rec = doctor_full._safe(_boom_check, fallback_id="test_check")
    blob = json.dumps(rec)
    assert rec["status"] == "fail"
    for secret in ("DocPass99", "sk-doc-99", "mona"):
        assert secret not in blob
    assert "postgresql://***@" in blob

    monkeypatch.setattr(
        doctor_full,
        "run_full_checks",
        lambda **kw: (_ for _ in ()).throw(
            RuntimeError("cli fail Bearer doc_cli_tok_55 /home/noah/cfg.yaml")
        ),
    )
    rc = doctor_full.run_full_checks_cli([])
    assert rc == 2
    out = capsys.readouterr().out
    for secret in ("doc_cli_tok_55", "noah"):
        assert secret not in out
    payload = json.loads(out)
    assert payload["checks"][0]["id"] == "doctor_full_internal"


# ── 11) Mutation receipts & logs (invalidation, rebuild, active_memory, delete, handoff) ─


def test_mutation_receipts_and_logs_redact_credentials_and_preserve_table_missing(
    monkeypatch, caplog
):
    from v3core import active_memory_store as ams
    from v3core import derived_invalidation as di
    from v3core import derived_rebuild as dr
    from v3core import task_handoff as th
    from v3core.tools import api_delete

    secret_err = RuntimeError(
        'pg error postgresql://mu:MutPass123@db:5432/v3 '
        'Bearer mut_tok_456 {"apiKey": "sk-mut-789"} /Users/olivia/mem.py'
    )

    # 11a. derived_invalidation: propagate_correction & propagate_archive
    monkeypatch.setattr(di, "_read_correction_edge", lambda *a, **kw: (_ for _ in ()).throw(secret_err))
    rec_corr = di.propagate_correction(object(), correction_id="corr-1")
    assert rec_corr["success"] is False
    for s in ("MutPass123", "mut_tok_456", "sk-mut-789", "olivia"):
        assert s not in (rec_corr.get("error") or "")

    monkeypatch.setattr(di, "resolve_source_qa_ids", lambda *a, **kw: (_ for _ in ()).throw(secret_err))
    rec_arch = di.propagate_archive(object(), memory_id="mem-1", provenance={"source_qa_id": 1})
    assert rec_arch["success"] is False
    for s in ("MutPass123", "mut_tok_456", "sk-mut-789", "olivia"):
        assert s not in (rec_arch.get("error") or "")

    # 11b. derived_rebuild: _default_provider & _invoke_provider
    monkeypatch.setattr("v3core.config.resolve_config", lambda *a, **kw: (_ for _ in ()).throw(secret_err))
    _, _, _, _, code_def, err_def = dr._invoke_provider(None, {"k": "v"})
    assert code_def == dr.REBUILD_PROVIDER_UNAVAILABLE
    for s in ("MutPass123", "mut_tok_456", "sk-mut-789", "olivia"):
        assert s not in err_def

    def _boom_provider(_ctx):
        raise secret_err

    _, _, _, _, code_inv, err_inv = dr._invoke_provider(_boom_provider, {"k": "v"})
    assert code_inv == dr.REBUILD_FAILED
    for s in ("MutPass123", "mut_tok_456", "sk-mut-789", "olivia"):
        assert s not in err_inv

    # 11c. active_memory_store: archive lease error, SELECT error (table_missing & generic), correction propagation
    writer = ams.ActiveMemoryWriter(pool=object(), pg=None)
    monkeypatch.setattr(ams, "_acquire_lease", lambda *a, **kw: (_ for _ in ()).throw(secret_err))
    res_lease = writer.archive("mem-1")
    assert res_lease.table_available is False
    for s in ("MutPass123", "mut_tok_456", "sk-mut-789", "olivia"):
        assert s not in (res_lease.error or "")

    class _FakeLease:
        def __init__(self, exc_to_raise):
            self._exc = exc_to_raise
            self.connection = self

        def cursor(self):
            return self

        def execute(self, *a, **kw):
            raise self._exc

        def close(self):
            pass

    # table_missing preserved while redacting DSN
    tm_exc = RuntimeError(
        'relation "explicit_memories" does not exist (postgresql://u:TmPass99@h:5432/db)'
    )
    monkeypatch.setattr(ams, "_acquire_lease", lambda *a, **kw: _FakeLease(tm_exc))
    res_tm = writer.archive("mem-1")
    assert res_tm.table_available is False
    assert "does not exist" in (res_tm.error or "")
    assert "archive SELECT failed:" not in (res_tm.error or "")
    assert "TmPass99" not in (res_tm.error or "")

    # non-table_missing SELECT error prefixed and redacted
    monkeypatch.setattr(ams, "_acquire_lease", lambda *a, **kw: _FakeLease(secret_err))
    res_sel = writer.archive("mem-1")
    assert res_sel.table_available is False
    assert (res_sel.error or "").startswith("archive SELECT failed: ")
    for s in ("MutPass123", "mut_tok_456", "sk-mut-789", "olivia"):
        assert s not in (res_sel.error or "")

    # correction propagation warning + receipt
    monkeypatch.setattr(di, "propagate_correction", lambda *a, **kw: (_ for _ in ()).throw(secret_err))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="v3core.active_memory_store"):
        prop_val, prop_rec = writer._maybe_propagate_after_correction(
            "corr-9", {"source_qa_id": 42}
        )
    assert prop_val == di.DERIVED_PROPAGATION_PENDING
    prop_log = "\n".join(r.getMessage() for r in caplog.records)
    for s in ("MutPass123", "mut_tok_456", "sk-mut-789", "olivia"):
        assert s not in (prop_rec.get("error") or "")
        assert s not in prop_log

    # 11d. tools/api_delete.py probe failure log
    monkeypatch.setattr(
        api_delete,
        "_build_writer_and_pool",
        lambda *a, **kw: (_ for _ in ()).throw(secret_err),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="v3core.tools.api_delete"):
        del_raw = api_delete.handle_v3_delete(
            {"source_id": "mem-1"}, effective_config={"basePath": "/tmp"}
        )
    del_log = "\n".join(r.getMessage() for r in caplog.records)
    for s in ("MutPass123", "mut_tok_456", "sk-mut-789", "olivia"):
        assert s not in del_log
        assert s not in del_raw

    # 11e. task_handoff.py evidence loader debug log
    class _BoomPg:
        def lease(self, timeout=3.0):
            raise secret_err

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="v3core.task_handoff"):
        out_ev = th._load_scoped_explicit_evidence(_BoomPg())
    assert out_ev == []
    th_log = "\n".join(r.getMessage() for r in caplog.records)
    assert "load explicit handoff evidence skipped:" in th_log
    for s in ("MutPass123", "mut_tok_456", "sk-mut-789", "olivia"):
        assert s not in th_log


# ── 12) reliability/health.py runtime_integrity path_label redaction ────────


def test_runtime_integrity_health_uses_path_label_and_respects_debug_paths(tmp_path):
    import sys
    import zipfile

    from v3core.reliability.health import HealthService
    from v3core.runtime_integrity.models import ProcessInfo

    secret_home = tmp_path / "Users" / "secret_alice_user"
    sp = secret_home / "venv_sp"
    pkg = sp / "v3core"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("# fake\nMARKER = 'A'\n", encoding="utf-8")
    (pkg / "embed_chunks.py").write_text("# chunk\n", encoding="utf-8")
    (pkg / "embedding.py").write_text("# emb\n", encoding="utf-8")
    di_dir = sp / "v3_core-4.0.0.dist-info"
    di_dir.mkdir(parents=True, exist_ok=True)
    (di_dir / "METADATA").write_text("Name: v3-core\nVersion: 4.0.0\n", encoding="utf-8")

    wheel = tmp_path / "v3_core-4.0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr("v3core/__init__.py", "# fake\nMARKER = 'A'\n")
        z.writestr("v3core/embed_chunks.py", "# chunk\n")
        z.writestr("v3core/embedding.py", "# emb\n")
        z.writestr("v3_core-4.0.0.dist-info/METADATA", "Name: v3-core\nVersion: 4.0.0\n")

    proc = ProcessInfo(
        role="serve",
        pid=5001,
        ppid=1,
        name="python",
        executable=sys.executable,
        cmdline="python -m v3core serve",
        cwd=None,
        pythonpath=str(sp),
        virtual_env="",
        path_present=True,
        path_entry_count=1,
        started_at="2099-01-01 00:00:00",
    )

    # Default debug_paths=False: no raw paths anywhere in RT05/RT06/RT08/section
    svc_default = HealthService(
        pg=None,
        debug_paths=False,
        runtime_integrity_enabled=True,
        approved_wheel=str(wheel),
        runtime_extra_roots=[sp],
        runtime_processes=[proc],
        now=1_700_000_000.0,
    )
    report_default = svc_default.collect()
    d_default = report_default.to_dict()
    checks_by_id = {c["check_id"]: c for c in d_default["checks"]}

    rt05 = checks_by_id["RT05_runtime_duplicates"]
    rt06 = checks_by_id["RT06_runtime_active_install"]
    rt08 = checks_by_id["RT08_runtime_shadow_detected"]
    ri_sec = d_default["runtime_integrity"]

    default_blob = json.dumps({"rt05": rt05, "rt06": rt06, "rt08": rt08, "sec": ri_sec})
    assert "secret_alice_user" not in default_blob
    assert str(sp) not in default_blob

    for label in rt05["evidence"]["copy_paths"]:
        assert set(label.keys()) == {"kind", "leaf", "hash12"}
        assert len(label["hash12"]) == 12
    assert set(rt06["evidence"]["active_install"].keys()) == {"kind", "leaf", "hash12"}
    assert set(ri_sec["active_install"].keys()) == {"kind", "leaf", "hash12"}

    # Explicit debug_paths=True: raw path included in path_label and RT06 summary
    svc_debug = HealthService(
        pg=None,
        debug_paths=True,
        runtime_integrity_enabled=True,
        approved_wheel=str(wheel),
        runtime_extra_roots=[sp],
        runtime_processes=[proc],
        now=1_700_000_000.0,
    )
    report_debug = svc_debug.collect()
    d_debug = report_debug.to_dict()
    dbg_by_id = {c["check_id"]: c for c in d_debug["checks"]}
    assert dbg_by_id["RT06_runtime_active_install"]["evidence"]["active_install"]["path"] == str(pkg)
    assert str(pkg) in dbg_by_id["RT06_runtime_active_install"]["summary"]
    assert d_debug["runtime_integrity"]["active_install"]["path"] == str(pkg)
    assert dbg_by_id["RT05_runtime_duplicates"]["evidence"]["copy_paths"][0]["path"] == str(pkg)


# ── 13) Static AST regression guardrail ─────────────────────────────────────


def _find_unguarded_logging_calls(source: str, filename: str) -> list[str]:
    """Return violations for any ``logger.exception(...)`` or unguarded
    ``traceback.format_exc(...)`` call in ``source``.
    """
    import ast

    tree = ast.parse(source, filename=filename)
    parent_map: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[child] = parent

    def _is_guarded_format_exc(node: ast.Call) -> bool:
        cur = parent_map.get(node)
        while cur is not None:
            if isinstance(cur, ast.Call):
                fn = cur.func
                name = (
                    fn.id
                    if isinstance(fn, ast.Name)
                    else fn.attr
                    if isinstance(fn, ast.Attribute)
                    else ""
                )
                if name in {"sanitize_text", "sanitize_traceback"}:
                    return True
            cur = parent_map.get(cur)
        return False

    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            if func.attr == "exception":
                violations.append(f"{filename}:{node.lineno}: unguarded .exception() call")
            elif (
                func.attr == "format_exc"
                and isinstance(func.value, ast.Name)
                and func.value.id == "traceback"
                and not _is_guarded_format_exc(node)
            ):
                violations.append(
                    f"{filename}:{node.lineno}: unguarded traceback.format_exc() call"
                )
    return violations


def test_static_guardrail_catches_synthetic_violations():
    bad_src = (
        "import logging, traceback\n"
        "logger = logging.getLogger('x')\n"
        "def f():\n"
        "    logger.exception('boom')\n"
        "    return traceback.format_exc()\n"
    )
    hits = _find_unguarded_logging_calls(bad_src, "<synthetic>")
    assert len(hits) == 2
    assert any(".exception()" in h for h in hits)
    assert any("traceback.format_exc()" in h for h in hits)

    good_src = (
        "from v3core.reliability.redaction import sanitize_traceback\n"
        "def g():\n"
        "    return sanitize_traceback()\n"
    )
    assert _find_unguarded_logging_calls(good_src, "<synthetic>") == []


def test_no_unguarded_traceback_or_logger_exception_in_v3core():
    from pathlib import Path

    pkg_root = Path(v3core.__file__).resolve().parent
    redaction_file = (pkg_root / "reliability" / "redaction.py").resolve()
    violations: list[str] = []
    for py_file in sorted(pkg_root.rglob("*.py")):
        if py_file.resolve() == redaction_file:
            continue
        src = py_file.read_text(encoding="utf-8")
        rel = str(py_file.relative_to(pkg_root))
        violations.extend(_find_unguarded_logging_calls(src, rel))
    assert not violations, (
        "Unguarded traceback.format_exc() or logger.exception() detected in v3core; "
        "use sanitize_traceback() + logger.error() instead:\n  - "
        + "\n  - ".join(violations)
    )

