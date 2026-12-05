# -*- coding: utf-8 -*-
"""通道画像契约测试 — 换模型/换通道只改配置, 不改调用点。

覆盖:
1. 三种传输的 payload / header 形状
2. 响应解析统一折成 text/reasoning/usage
3. 模型 → 通道绑定解析 (含缺失绑定、未声明端点)
4. observer.call_m3 真的按画像发请求 (URL / 头 / 字段名 / schema)
"""
from __future__ import annotations

import json

import pytest

from v3core import model_params, providers

# ── 配置夹具 ────────────────────────────────────────────────────────────────
CFG = {
    "providers": {
        "opencode-go": {
            "api_mode": "responses",
            "base_url": "https://opencode.ai/zen/go/v1",
            "session_header": "x-opencode-session",
            "supports": {"reasoning_effort": True, "temperature": True},
        },
        "opencode-go-chat": {
            "api_mode": "chat_completions",
            "base_url": "https://opencode.ai/zen/go/v1",
            "session_header": "x-opencode-session",
            "max_tokens_field": "max_tokens",
            "supports": {"reasoning_effort": True, "response_format": True, "temperature": True},
        },
        "minimax-cn": {
            "api_mode": "chat_completions",
            "base_url": "https://api.minimaxi.com/v1",
            "max_tokens_field": "max_completion_tokens",
            "supports": {"thinking": True, "reasoning_split": True, "temperature": True},
        },
        "qwen-anthropic": {
            "api_mode": "anthropic_messages",
            "base_url": "https://opencode.ai/inference/go/anthropic/v1",
            "max_tokens_field": "max_tokens",
        },
    },
    "models": {
        "deepseek-v4.1-flash": {"provider": "opencode-go", "thinking": "none", "reasoning_effort": "low"},
        "minimax-m3.1": {"provider": "minimax-cn", "thinking": "adaptive", "reasoning_effort": "low"},
        "qwen3.8-flash": {"provider": "qwen-anthropic"},
    },
}


def test_model_binding_reads_provider_key():
    p = model_params.resolve("deepseek-v4.1-flash", CFG)
    assert p.provider == "opencode-go"
    assert p.declared is True


def test_resolve_profile_uses_bound_provider():
    prof = providers.resolve_profile("deepseek-v4.1-flash", CFG)
    assert prof.name == "opencode-go"
    assert prof.api_mode == providers.API_RESPONSES
    assert prof.url() == "https://opencode.ai/zen/go/v1/responses"


def test_resolve_profile_missing_provider_block_is_loud():
    cfg = {"models": {"ghost-model": {"provider": "nope"}}}
    with pytest.raises(RuntimeError, match="providers"):
        providers.resolve_profile("ghost-model", cfg)


def test_legacy_inference_keeps_opencode_shape():
    prof = providers.resolve_profile("unknown-model", {}, base_url="https://opencode.ai/zen/go/v1")
    assert prof.session_header == "x-opencode-session"
    assert prof.max_tokens_field == "max_tokens"
    assert not prof.supports_cap("reasoning_split")


def test_legacy_inference_keeps_minimax_shape():
    prof = providers.resolve_profile("unknown-model", {}, base_url="https://api.minimaxi.com/v1")
    assert prof.max_tokens_field == "max_completion_tokens"
    assert prof.supports_cap("thinking") and prof.supports_cap("reasoning_split")


def test_unknown_endpoint_warns_but_does_not_break_runtime():
    prof = providers.resolve_profile("x", {}, base_url="https://example.test/v1")
    assert prof.api_mode == providers.API_CHAT


# ── payload 形状 ────────────────────────────────────────────────────────────
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}


def test_chat_payload_respects_supported_caps():
    prof = providers.build_profile("chatty", CFG["providers"]["opencode-go-chat"])
    body = providers.build_payload(prof, "m", "hi", max_tokens=99, temperature=0.2,
                                   schema=SCHEMA, reasoning_effort="low", thinking={"type": "disabled"},
                                   reasoning_split=True)
    assert body["max_tokens"] == 99
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["reasoning_effort"] == "low"
    assert "thinking" not in body          # 画像没声明 → 不发
    assert "reasoning_split" not in body


def test_minimax_payload_keeps_legacy_fields():
    prof = providers.build_profile("minimax-cn", CFG["providers"]["minimax-cn"])
    body = providers.build_payload(prof, "MiniMax-M3.1-Flash", "hi", max_tokens=10,
                                   thinking={"type": "disabled"}, reasoning_split=True)
    assert body["max_completion_tokens"] == 10
    assert body["thinking"] == {"type": "disabled"}
    assert body["reasoning_split"] is True
    assert "response_format" not in body   # 不支持 strict schema → 不发


def test_responses_payload_uses_text_format():
    prof = providers.build_profile("opencode-go", CFG["providers"]["opencode-go"])
    body = providers.build_payload(prof, "deepseek-v4.1-flash", "hi", max_tokens=1234,
                                   schema=SCHEMA, reasoning_effort="low")
    assert body["input"] == "hi"
    assert body["max_output_tokens"] == 1234
    assert body["text"]["format"]["schema"] == SCHEMA
    assert body["reasoning"] == {"effort": "low"}
    assert "messages" not in body


def test_anthropic_payload_and_headers():
    prof = providers.build_profile("qwen-anthropic", CFG["providers"]["qwen-anthropic"])
    body = providers.build_payload(prof, "qwen3.8-flash", "hi", max_tokens=64)
    headers = providers.build_headers(prof, "sk-test")
    assert body["max_tokens"] == 64 and body["messages"][0]["role"] == "user"
    assert headers["x-api-key"] == "sk-test"
    assert "Authorization" not in headers
    assert headers["anthropic-version"] == "2023-06-01"


def test_session_header_only_when_id_present():
    prof = providers.build_profile("opencode-go", CFG["providers"]["opencode-go"])
    assert "x-opencode-session" not in providers.build_headers(prof, "k")
    assert providers.build_headers(prof, "k", session_id="sid-1")["x-opencode-session"] == "sid-1"


# ── 响应解析 ────────────────────────────────────────────────────────────────
def test_parse_chat_response():
    prof = providers.build_profile("c", CFG["providers"]["opencode-go-chat"])
    out = providers.parse_response(prof, {"choices": [{"message": {"content": "X", "reasoning_content": "R"},
                                                       "finish_reason": "stop"}],
                                          "usage": {"prompt_tokens": 5, "completion_tokens": 7}})
    assert (out["text"], out["reasoning"], out["finish_reason"]) == ("X", "R", "stop")
    assert providers.usage_tokens(out["usage"]) == (5, 7)


def test_parse_responses_response():
    prof = providers.build_profile("r", CFG["providers"]["opencode-go"])
    out = providers.parse_response(prof, {"status": "completed",
                                          "output": [{"type": "reasoning", "summary": [{"text": "think"}]},
                                                     {"type": "message", "content": [{"type": "output_text", "text": "BODY"}]}],
                                          "usage": {"input_tokens": 11, "output_tokens": 3}})
    assert out["text"] == "BODY"
    assert out["reasoning"] == "think"
    assert providers.usage_tokens(out["usage"]) == (11, 3)


def test_parse_anthropic_response():
    prof = providers.build_profile("a", CFG["providers"]["qwen-anthropic"])
    out = providers.parse_response(prof, {"content": [{"type": "text", "text": "HI"}],
                                          "stop_reason": "end_turn",
                                          "usage": {"input_tokens": 2, "output_tokens": 1}})
    assert out["text"] == "HI" and out["finish_reason"] == "end_turn"


# ── observer.call_m3 端到端 (假 HTTP) ───────────────────────────────────────
class _FakeResp:
    def __init__(self, payload, status=200):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def _patch_post(monkeypatch, captured, payload):
    """call_m3 内部 ``import requests``, 所以必须打在真正的 requests 模块上。"""
    from v3core import observer

    def fake_post(url, json=None, headers=None, timeout=None, proxies=None):
        captured.append({"url": url, "body": json, "headers": headers})
        return _FakeResp(payload)

    monkeypatch.setattr("requests.post", fake_post)
    return observer


def test_call_m3_sends_responses_request_with_schema(monkeypatch):
    captured: list = []
    payload = {"status": "completed",
               "output": [{"type": "message", "content": [{"type": "output_text",
                                                           "text": json.dumps({"note": {"content": "印"}, "topic_updates": []})}]}],
               "usage": {"input_tokens": 9, "output_tokens": 4}}
    observer = _patch_post(monkeypatch, captured, payload)
    cfg = {"model": "deepseek-v4.1-flash", "base_url": "https://opencode.ai/zen/go/v1",
           "providers": CFG["providers"], "models": CFG["models"], "timeout": 5}
    out = observer.call_m3(cfg, "sk-x", "提示词", max_completion_tokens=2048)
    sent = captured[0]
    assert sent["url"].endswith("/responses")
    assert sent["body"]["max_output_tokens"] == 2048
    assert sent["body"]["text"]["format"]["schema"]["properties"]["note"]
    # 会话 id 必须存在且是安装级稳定值（历史实现带进程号，重启就变 —— 已改）
    sid = sent["headers"]["x-opencode-session"]
    assert sid and not sid.startswith("v3core-")
    assert sent["headers"]["User-Agent"].startswith("hippocampus-memory/")
    assert json.loads(out["text"])["note"]["content"] == "印"


def test_call_m3_minimax_path_unchanged(monkeypatch):
    captured: list = []
    payload = {"choices": [{"message": {"content": json.dumps({"note": {"content": "x"}, "topic_updates": []}),
                                        "reasoning_content": ""}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    observer = _patch_post(monkeypatch, captured, payload)
    cfg = {"model": "MiniMax-M3.1-Flash", "base_url": "https://api.minimaxi.com/v1", "timeout": 5}
    observer.call_m3(cfg, "sk-y", "提示词", max_completion_tokens=1024)
    sent = captured[0]
    assert sent["url"].endswith("/chat/completions")
    assert "max_completion_tokens" in sent["body"]
    assert "response_format" not in sent["body"]       # 不支持 strict → 不发
    assert "x-opencode-session" not in sent["headers"]


# ── thinking 能力按模型给, 不按 provider 一刀切 ─────────────────────────────
#
# 实测 (直连 Go 端点, deepseek-v4.1-flash, chat/completions):
#   plain → reasoning_tokens=9; thinking={"type":"disabled"} → 0;
#   同一端点 /responses 传 thinking → 400。
# 所以 deepseek 家族在 chat 传输上放行 thinking, 其它模型不动。


def test_opencode_chat_exposes_thinking_for_deepseek_family():
    from v3core.providers_opencode import apply_defaults

    spec = apply_defaults("opencode-go", {}, "deepseek-v4.1-flash")
    assert spec["api_mode"] == "chat_completions"
    assert spec["supports"].get("thinking") is True
    assert spec["supports"].get("reasoning_effort") is True


def test_opencode_thinking_stays_out_of_responses_and_anthropic_modes():
    from v3core.providers_opencode import apply_defaults

    gpt = apply_defaults("opencode-go", {}, "gpt-5")
    assert gpt["api_mode"] == "responses"
    assert "thinking" not in gpt["supports"]

    claude = apply_defaults("opencode-go", {}, "claude-sonnet-4")
    assert claude["api_mode"] == "anthropic_messages"
    assert "thinking" not in claude["supports"]


def test_opencode_thinking_not_granted_to_unverified_models():
    from v3core.providers_opencode import apply_defaults

    spec = apply_defaults("opencode-go", {}, "some-unknown-model")
    assert spec["api_mode"] == "chat_completions"
    assert "thinking" not in spec["supports"]


def test_explicit_supports_can_still_disable_thinking():
    from v3core.providers_opencode import apply_defaults

    spec = apply_defaults(
        "opencode-go",
        {"api_mode": "chat_completions", "supports": {"thinking": False, "temperature": True}},
        "deepseek-v4.1-flash",
    )
    assert spec["supports"]["thinking"] is False


def test_illegal_thinking_value_warns_instead_of_silently_downgrading(caplog):
    """`thinking: none` 曾被静默当成 classic —— 配置看起来关掉了思考，实际没有。"""
    import logging

    from v3core import model_params

    model_params._WARNED.clear()
    cfg = {"models": {"probe-model-x": {"thinking": "none"}}}

    with caplog.at_level(logging.WARNING, logger="v3core.model_params"):
        params = model_params.resolve("probe-model-x", cfg)

    assert params.thinking == model_params.THINKING_CLASSIC
    assert any("不是合法值" in rec.getMessage() for rec in caplog.records), [
        r.getMessage() for r in caplog.records
    ]


# ── providers: 段必须是活的配置面 ──────────────────────────────────────────
#
# 事故：config.yaml 里整段 providers: 从未被 V3Config 解析（连 to_legacy_dict 都没这个
# 键），于是用户在 providers.<name> 下改 api_mode / base_url / supports 全都不生效，
# 而代码里没有任何声音。这里把"解析、透传、冲突"三条都钉住。


def _config_from(src: dict):
    from v3core.config_model import from_legacy_dict

    return from_legacy_dict(src)


def test_v3config_parses_providers_section():
    cfg = _config_from({
        "providers": {
            "my-proxy": {
                "api_mode": "chat_completions",
                "base_url": "https://proxy.example/v1",
                "supports": {"thinking": True, "temperature": True},
            }
        },
        "models": {"some-model": {"provider": "my-proxy"}},
    })
    assert cfg.providers["my-proxy"]["base_url"] == "https://proxy.example/v1"
    assert cfg.providers["my-proxy"]["supports"]["thinking"] is True

    legacy = cfg.to_legacy_dict()
    assert legacy["providers"]["my-proxy"]["api_mode"] == "chat_completions"

    profile = providers.resolve_profile("some-model", legacy, api_key="k")
    assert profile.base_url == "https://proxy.example/v1"
    assert profile.supports_cap("thinking") is True


def test_bad_providers_section_is_ignored_loudly(caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="v3core.config_model"):
        cfg = _config_from({"providers": ["not", "a", "mapping"]})
    assert cfg.providers == {}
    assert any("providers" in rec.getMessage() for rec in caplog.records), [
        r.getMessage() for r in caplog.records
    ]


def test_configured_api_mode_conflict_with_routing_table_is_loud(caplog):
    """显式配置优先，但和官方路由表打架时必须有声音（带错配对的报错极容易被误读）。"""
    import logging

    from v3core.providers_opencode import apply_defaults

    with caplog.at_level(logging.WARNING, logger="v3core.providers_opencode"):
        spec = apply_defaults(
            "opencode-go",
            {"api_mode": "responses", "base_url": "https://opencode.ai/zen/go/v1"},
            "claude-sonnet-4",
        )
    assert spec["api_mode"] == "responses", "显式配置仍然优先"
    assert any("不一致" in rec.getMessage() for rec in caplog.records), [
        r.getMessage() for r in caplog.records
    ]


def test_configured_api_mode_is_honoured_for_unknown_models():
    from v3core.providers_opencode import apply_defaults

    spec = apply_defaults(
        "opencode-go",
        {"api_mode": "responses", "base_url": "https://opencode.ai/zen/go/v1"},
        "my-self-hosted-model",
    )
    assert spec["api_mode"] == "responses"


def test_opencode_chat_exposes_thinking_for_prefixed_deepseek_models():
    from v3core.providers_opencode import apply_defaults

    for provider_name, model in (
        ("opencode-go", "opencode-go/deepseek-v4.1-flash"),
        ("opencode-go-bridge", "opencode-go-bridge/deepseek-v4.1-flash"),
        ("opencode-zen", "opencode-zen/deepseek-r1"),
    ):
        spec = apply_defaults(provider_name, {}, model)
        assert spec["api_mode"] == "chat_completions"
        assert spec["supports"].get("thinking") is True, (provider_name, model)

    resp_spec = apply_defaults(
        "opencode-go",
        {"api_mode": "responses", "base_url": "https://opencode.ai/zen/go/v1"},
        "opencode-go/deepseek-v4.1-flash",
    )
    assert "thinking" not in resp_spec["supports"]


def test_illegal_thinking_respects_warn_false_and_catches_yaml_bool_false(caplog):
    import logging

    from v3core import model_params

    model_params._WARNED.clear()
    cfg_none = {"models": {"probe-warn-false": {"thinking": "none"}}}
    with caplog.at_level(logging.WARNING, logger="v3core.model_params"):
        params = model_params.resolve("probe-warn-false", cfg_none, warn=False)
    assert params.thinking == model_params.THINKING_CLASSIC
    assert "thinking:probe-warn-false" not in model_params._WARNED
    assert not any("probe-warn-false" in r.getMessage() for r in caplog.records)

    with caplog.at_level(logging.WARNING, logger="v3core.model_params"):
        model_params.resolve("probe-warn-false", cfg_none, warn=True)
    assert any("probe-warn-false" in r.getMessage() for r in caplog.records)

    caplog.clear()
    cfg_bool = {"models": {"probe-bool-false": {"thinking": False}}}
    with caplog.at_level(logging.WARNING, logger="v3core.model_params"):
        assert model_params.resolve("probe-bool-false", cfg_bool, warn=False).thinking == model_params.THINKING_CLASSIC
    assert not any("probe-bool-false" in r.getMessage() for r in caplog.records)

    with caplog.at_level(logging.WARNING, logger="v3core.model_params"):
        assert model_params.resolve("probe-bool-false", cfg_bool, warn=True).thinking == model_params.THINKING_CLASSIC
    assert any("probe-bool-false" in r.getMessage() for r in caplog.records)


def test_v3config_parses_topic_v2_and_deep_copies_nested_dicts(caplog):
    import logging

    src = {
        "topic_v2": {"llm_max_tokens": 3200, "backfill_history": True},
        "providers": {
            "my-proxy": {
                "api_mode": "chat_completions",
                "base_url": "https://proxy.example/v1",
                "supports": {"thinking": True},
            }
        },
        "models": {"m": {"provider": "my-proxy", "extra": {"k": 1}}},
    }
    cfg = _config_from(src)
    assert cfg.topic_v2["llm_max_tokens"] == 3200
    assert cfg.prefetch.topic_v2_backfill_history is True

    legacy = cfg.to_legacy_dict()
    assert legacy["topic_v2"]["llm_max_tokens"] == 3200

    # Mutating source or legacy nested dicts must not leak into cfg.
    src["providers"]["my-proxy"]["supports"]["thinking"] = False
    legacy["providers"]["my-proxy"]["supports"]["thinking"] = False
    legacy["models"]["m"]["extra"]["k"] = 999
    assert cfg.providers["my-proxy"]["supports"]["thinking"] is True
    assert cfg.models["m"]["extra"]["k"] == 1

    with caplog.at_level(logging.WARNING, logger="v3core.config_model"):
        bad_cfg = _config_from({"topic_v2": ["not", "a", "mapping"]})
    assert bad_cfg.topic_v2 == {}
    assert bad_cfg.prefetch.topic_v2_backfill_history is False
    assert any("topic_v2" in r.getMessage() for r in caplog.records)
