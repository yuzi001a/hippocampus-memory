# -*- coding: utf-8 -*-
"""Isolated real PostgreSQL + pgvector acceptance tests for Observer/E1 decoupling
and unified llm_gateway routing.

Opt-in gate:
    Runs ONLY when ``HIPPOCAMPUS_TOPIC_V2_TEST_DSN`` is set and points to a
    loopback, non-production (port != 5433, dbname != 'v3embeddings') database.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import pytest
import requests

_TEST_DSN = os.environ.get("HIPPOCAMPUS_TOPIC_V2_TEST_DSN", "").strip()
if not _TEST_DSN:
    pytest.skip(
        "HIPPOCAMPUS_TOPIC_V2_TEST_DSN not set — opt-in isolated-PG Observer/E1 acceptance skipped",
        allow_module_level=True,
    )


def _parse_dsn(dsn: str) -> dict[str, str]:
    try:
        from psycopg2.extensions import parse_dsn as _pg_parse_dsn

        parsed = _pg_parse_dsn(dsn)
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items() if v is not None}
    except Exception:
        pass
    out: dict[str, str] = {}
    for tok in dsn.split():
        if "=" in tok:
            k, _, v = tok.partition("=")
            out[k.strip()] = v.strip()
    return out


_DSN_PARTS = _parse_dsn(_TEST_DSN)
_DSN_PORT = _DSN_PARTS.get("port", "")
_DSN_HOST = _DSN_PARTS.get("host", "")
_DSN_DB = _DSN_PARTS.get("dbname", _DSN_PARTS.get("database", ""))
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "localhost.localdomain"}

if _DSN_PORT == "5433" or _DSN_DB == "v3embeddings":
    pytest.skip(
        "HIPPOCAMPUS_TOPIC_V2_TEST_DSN targets production (port 5433 / v3embeddings); refusing to run.",
        allow_module_level=True,
    )
if _DSN_HOST and _DSN_HOST.lower() not in _LOOPBACK_HOSTS:
    pytest.skip(
        f"HIPPOCAMPUS_TOPIC_V2_TEST_DSN host={_DSN_HOST!r} is not loopback; refusing to run.",
        allow_module_level=True,
    )

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))


def _resolve_real_connect() -> Callable[..., Any]:
    try:
        from psycopg2._psycopg import connect as _real_connect  # type: ignore

        return _real_connect
    except Exception:
        pass
    try:
        from psycopg2._psycopg import _connect as _real_connect  # type: ignore

        return _real_connect
    except Exception:
        pass
    import psycopg2 as _psycopg2

    return _psycopg2.connect


_REAL_CONNECT = _resolve_real_connect()

import v3core  # noqa: E402
import v3core.config as v3_config  # noqa: E402
import v3core.e1 as e1_mod  # noqa: E402
import v3core.embedding as emb_mod  # noqa: E402
import v3core.llm as llm_mod  # noqa: E402
import v3core.observation_chunks as obs_chunks_mod  # noqa: E402
import v3core.observer as observer_mod  # noqa: E402
from v3core.config_model import from_legacy_dict  # noqa: E402
from v3core.generated_context_contract import (  # noqa: E402
    validate_identity_block,
    validate_situation_overview,
)
from v3core.pg_pool import PgPool  # noqa: E402
from v3core.pg_store import PgEmbedStore  # noqa: E402
from v3core.prefetch import prefetch  # noqa: E402
from v3core.topic_v2 import consolidate_pg_incremental  # noqa: E402

_QA_PREFIX = "oepg_qa_"
_TOPIC_PREFIX = "tv2_"
_EXTRA_TOPIC_PREFIX = "oepg_topic_"
_MARKER = "oepg_marker"

_THEME_KEYWORDS: list[tuple[int, tuple[str, ...]]] = [
    (0, ("定时", "任务", "调度", "cron", "scheduler", "worker", "event-scheduler")),
    (1, ("日志", "采集", "fluentd", "vector", "logging", "loki")),
    (2, ("数据库", "连接池", "pgbouncer", "postgres", "pg", "sql")),
    (3, ("鉴权", "认证", "jwt", "oauth", "auth", "token")),
]


def _make_1024d_embed_fn() -> Callable[[str], list[float]]:
    def _embed(text: str) -> list[float]:
        low = str(text or "").lower()
        vec = [0.0] * 1024
        matched = False
        for bucket, kws in _THEME_KEYWORDS:
            if any(k in low for k in kws):
                base = bucket * 32
                for j in range(16):
                    vec[base + j] += 2.0
                matched = True
        if not matched:
            vec[512] = 1.0
        padded = f"^{low}$"
        for i in range(max(len(padded) - 2, 1)):
            tri = padded[i : i + 3].encode("utf-8", errors="ignore")
            h = int.from_bytes(hashlib.blake2b(tri, digest_size=4).digest(), "little")
            vec[600 + (h % 424)] += 0.25
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [round(v / norm, 6) for v in vec]

    return _embed


_EMBED_FN = _make_1024d_embed_fn()


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(str(x) for x in vec) + "]"


class _FakeHttpResponse:
    def __init__(self, status_code: int = 200, payload: dict[str, Any] | None = None):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = json.dumps(self._payload, ensure_ascii=False)
        self.headers: dict[str, str] = {}

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            err = requests.exceptions.HTTPError(f"HTTP {self.status_code}")
            err.response = self
            raise err


@pytest.fixture(autouse=True)
def _restore_pg_connect():
    import psycopg2 as _psycopg2

    saved = getattr(_psycopg2, "connect", _REAL_CONNECT)
    try:
        _psycopg2.connect = _REAL_CONNECT  # type: ignore[assignment]
    except Exception:
        pass
    try:
        yield
    finally:
        try:
            _psycopg2.connect = saved  # type: ignore[assignment]
        except Exception:
            pass


def _pg_kwargs_from_dsn(parts: dict[str, str]) -> dict[str, Any]:
    return {
        "host": parts.get("host", "127.0.0.1"),
        "port": int(parts.get("port", 5432)),
        "database": parts.get("dbname", parts.get("database", "v3test_isolated")),
        "user": parts.get("user", "v3test"),
        "password": parts.get("password", ""),
    }


def _test_pg_dict_config(base_path: Path, *, provider: str = "deepseek", model: str = "deepseek-chat") -> dict[str, Any]:
    return {
        "basePath": str(base_path),
        "llm": {
            "provider": provider,
            "model": model,
            "api_key": "sk-oepg-test",
            "thinking": False,
        },
        "e1": {
            "enabled": True,
            "confidence_threshold": 0.3,
        },
        "observer": {
            "enabled": True,
            "debounce_minutes": 0,
            "event_time_now": True,
            "count_threshold": 1,
            "token_threshold": 1,
            "batch_size": 10,
            "max_qa_per_run": 20,
            "observer_cursor_file": str(base_path / "observer_cursor.json"),
        },
        "storage": {
            "pg": _pg_kwargs_from_dsn(_DSN_PARTS),
            "embed": {
                "endpoint": "http://127.0.0.1:0/v1/embeddings",
                "model": "bge-m3",
                "_fingerprint": "oepg-test",
            },
            "rerank": {},
        },
        "prefetch": {
            "dual_path": True,
            "rrf_k": 60,
            "include_message_vector": False,
        },
        "recall": {
            "vector_top_mult": 4,
            "qa_per_term_min": 10,
            "qa_freq_limit": 40,
        },
        "half_life": 30,
    }


@pytest.fixture(scope="module")
def pg_pool() -> PgPool:
    pool = PgPool(lambda: _REAL_CONNECT(_TEST_DSN), max_connections=4, min_connections=0)
    yield pool
    try:
        pool.shutdown()
    except Exception:
        pass


@pytest.fixture(scope="module")
def pg_store(pg_pool: PgPool) -> PgEmbedStore:
    return PgEmbedStore(config=None, pool=pg_pool)


def _cleanup_pg_rows(pool: PgPool) -> None:
    with pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT to_regclass('public.yin_topic_revisions')")
        if cur.fetchone()[0]:
            cur.execute(
                "DELETE FROM public.yin_topic_revisions WHERE topic_id LIKE %s OR topic_id LIKE %s",
                (_EXTRA_TOPIC_PREFIX + "%", _TOPIC_PREFIX + "%"),
            )
        cur.execute("DELETE FROM public.topic_claim_evidence WHERE topic_id LIKE %s", (_EXTRA_TOPIC_PREFIX + "%",))
        cur.execute("DELETE FROM public.topic_claims WHERE topic_id LIKE %s", (_EXTRA_TOPIC_PREFIX + "%",))
        cur.execute("DELETE FROM public.qa_pairs WHERE source_id LIKE %s", (_QA_PREFIX + "%",))
        cur.execute(
            "DELETE FROM public.topics WHERE topic_id LIKE %s OR topic_id LIKE %s",
            (_TOPIC_PREFIX + "%", _EXTRA_TOPIC_PREFIX + "%"),
        )
        cur.execute(
            "DELETE FROM public.topic_entries WHERE topic_id LIKE %s OR topic_id LIKE %s",
            (_TOPIC_PREFIX + "%", _EXTRA_TOPIC_PREFIX + "%"),
        )
        cur.execute(
            "DELETE FROM public.observation_notes WHERE prev_id IS NOT NULL AND (content LIKE %s OR version LIKE %s OR version IN ('v1', 'v1-compressed', 'v2', 'v2-compressed'))",
            ("%" + _MARKER + "%", "oepg_%"),
        )
        cur.execute(
            "DELETE FROM public.observation_notes WHERE content LIKE %s OR version LIKE %s OR version IN ('v1', 'v1-compressed', 'v2', 'v2-compressed')",
            ("%" + _MARKER + "%", "oepg_%"),
        )
        cur.execute("DELETE FROM public.yin WHERE content LIKE %s", ("%" + _MARKER + "%",))
        cur.execute("DELETE FROM public.yin_history WHERE content LIKE %s", ("%" + _MARKER + "%",))
        cur.execute("DELETE FROM public.yin_paragraphs WHERE content LIKE %s", ("%" + _MARKER + "%",))
        lease.connection.commit()


@pytest.fixture(autouse=True)
def _clean_each_test(pg_pool: PgPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(v3_config, "_resolve_data_dir", lambda cfg=None: tmp_path)
    _orig_plan = obs_chunks_mod.plan_observation_chunks

    def _offline_plan(content: str, embed_cfg: Any, **kwargs: Any):
        kwargs.setdefault("tokenizer_override", "char_estimate")
        return _orig_plan(content, embed_cfg, **kwargs)

    monkeypatch.setattr(obs_chunks_mod, "plan_observation_chunks", _offline_plan)
    _cleanup_pg_rows(pg_pool)
    yield
    _cleanup_pg_rows(pg_pool)


def _install_stubs(
    monkeypatch: pytest.MonkeyPatch,
    cfg_dict: dict[str, Any],
    *,
    llm_responder: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    captured_llm: list[dict[str, Any]] = []
    cfg_obj = from_legacy_dict(cfg_dict)

    def _fake_resolve_config(*args: Any, return_legacy: bool = False, **kwargs: Any):
        return cfg_dict if return_legacy else cfg_obj

    monkeypatch.setattr(v3_config, "resolve_config", _fake_resolve_config)
    monkeypatch.setattr(emb_mod, "call_embedding", lambda text, *a, **kw: _EMBED_FN(str(text)))

    def _fake_post(url: str, json: dict[str, Any] | None = None, headers: dict[str, str] | None = None, **kwargs: Any):
        body = json or {}
        if "/embeddings" in url:
            raw_in = body.get("input", "")
            inputs = [raw_in] if isinstance(raw_in, str) else list(raw_in)
            return _FakeHttpResponse(
                200,
                {
                    "data": [
                        {"index": idx, "embedding": _EMBED_FN(str(item))}
                        for idx, item in enumerate(inputs)
                    ]
                },
            )
        captured_llm.append({"url": url, "json": body, "headers": headers or {}})
        payload = llm_responder(url, body) if llm_responder else {"choices": [{"message": {"content": "ok"}}]}
        return _FakeHttpResponse(200, payload)

    monkeypatch.setattr(llm_mod.requests, "post", _fake_post)
    monkeypatch.setattr(emb_mod.requests, "post", _fake_post)
    monkeypatch.setattr(llm_mod.time, "sleep", lambda _s: None)
    return captured_llm


def _insert_qa(
    pool: PgPool,
    *,
    source_id: str,
    session_id: str,
    turn_id: int,
    question: str,
    answer: str,
    ts: datetime,
) -> int:
    emb = _vec_literal(_EMBED_FN(f"{question}\n{answer}"))
    with pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            """
            INSERT INTO public.qa_pairs
                (source_id, session_id, turn_id, question, answer, timestamp, source, embedding, embed_model)
            VALUES (%s, %s, %s, %s, %s, %s::timestamptz, 'oepg_test', %s::vector, 'bge-m3')
            RETURNING id
            """,
            (source_id, session_id, turn_id, question, answer, ts.isoformat(), emb),
        )
        qa_id = int(cur.fetchone()[0])
        lease.connection.commit()
    return qa_id


def test_pg_observer_and_topic_v2_no_double_write_conflict(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dict = _test_pg_dict_config(tmp_path)
    _install_stubs(monkeypatch, cfg_dict)

    t0 = datetime(2026, 11, 20, 10, 0, tzinfo=timezone.utc)
    qa1 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}no_dw_1",
        session_id="sess_oepg_dw",
        turn_id=1,
        question="定时任务调度方案现在选型是什么？",
        answer="决定采用 Event-Scheduler-V2，废止轮询 Cron-Worker-V1。",
        ts=t0,
    )

    state_dir = tmp_path / "tv2_state"
    tv2_res = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        backfill_history=True,
    )
    assert tv2_res["processed_qas"] == 1

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT topic_id, title, body, status, updated_at FROM public.topics WHERE topic_id LIKE %s ORDER BY topic_id",
            (_TOPIC_PREFIX + "%",),
        )
        topics_before = cur.fetchall()
    assert len(topics_before) == 1
    existing_tid = topics_before[0][0]

    # Legacy M3 output attempts to overwrite the existing Topic V2 row and create a rogue topic.
    fake_note = (
        "## 关键决策（拍板的决策 + 理由）\n"
        f"- [{_MARKER}] 生产定时调度方案确定采用 Event-Scheduler-V2，彻底废止 Cron-Worker-V1 轮询机制以消除延迟抖动 [用户]〔已验证〕[#1]\n\n"
        "## 进行中状态（未完事项）\n"
        f"- [{_MARKER}] 各服务配置已完成切换并与 Topic V2 保持一致性校验〔已实施〕[#1]\n"
    )
    monkeypatch.setattr(
        observer_mod,
        "call_m3",
        lambda *a, **kw: {
            "text": json.dumps(
                {
                    "note": {"content": fake_note},
                    "topic_updates": [
                        {
                            "action": "update",
                            "topic_id": existing_tid,
                            "title": "ROGUE_OVERWRITE",
                            "facts": ["Observer attempted corrupt overwrite"],
                        },
                        {
                            "action": "create",
                            "title": "ROGUE_NEW_TOPIC",
                            "facts": ["Observer attempted topic creation"],
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            "usage": {"total_tokens": 120},
        },
    )

    obs_cfg = dict(cfg_dict["observer"])
    obs_cfg["basePath"] = str(tmp_path)
    observer_mod._save_cursor(qa1 - 1, obs_cfg)
    observer_mod._observe_worker(obs_cfg, "", dry_run=False, pool=pg_pool)

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT topic_id, title, body, status, updated_at FROM public.topics WHERE topic_id LIKE %s ORDER BY topic_id",
            (_TOPIC_PREFIX + "%",),
        )
        topics_after = cur.fetchall()
        cur.execute("SELECT COUNT(*) FROM public.topic_entries WHERE topic_id = %s", (existing_tid,))
        entry_count = int(cur.fetchone()[0])
        cur.execute(
            "SELECT id, content, embedding IS NOT NULL, upper(source_qa_range) FROM public.observation_notes WHERE content LIKE %s",
            ("%" + _MARKER + "%",),
        )
        note_rows = cur.fetchall()

    assert topics_after == topics_before
    assert entry_count == 0
    assert len(note_rows) == 1
    assert note_rows[0][2] is True
    assert int(note_rows[0][3]) == qa1 + 1


def test_pg_e1_synthesize_yin_via_gateway_reads_clean_topics_and_never_mutates(
    pg_pool: PgPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dict = _test_pg_dict_config(tmp_path, provider="deepseek", model="deepseek-chat")
    valid_identity = (
        f"我是一个稳健的工程记忆协同助手（{_MARKER}），遵循只说已验证事实的原则，"
        "确保主题文档与连续身份快照互不越权修改。"
    )
    valid_situation = (
        "## 活跃主题\n"
        f"系统当前处于 Topic V2 单写者模式，调度器升级方案已完成收敛（{_MARKER}）。\n\n"
        "## 当前关注与待办\n"
        "验证多模型网关下 E1 态势生成与观察者快照压缩闭环。\n\n"
        "## 状态速记\n"
        "PostgreSQL 隔离验收与契约检查均处于活跃执行阶段。\n"
    )
    valid_yin = f"# 连续人格印（{_MARKER}）\n\n当前确认调度方案为 Event-Scheduler-V2，所有主题写权限归 Topic V2。"

    assert validate_identity_block(valid_identity) == valid_identity.strip()
    validate_situation_overview(valid_situation)

    seen_prompts: list[str] = []

    def _responder(_url: str, body: dict[str, Any]) -> dict[str, Any]:
        msgs = body.get("messages") or []
        sys_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
        usr_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") != "system")
        seen_prompts.append(usr_txt)
        assert "<!-- topic_v2:" not in usr_txt
        if "自我简述" in sys_txt or "identity" in sys_txt.lower():
            return {"choices": [{"message": {"content": valid_identity}}]}
        if "系统态势总览" in sys_txt or "活跃主题" in sys_txt:
            return {"choices": [{"message": {"content": valid_situation}}]}
        return {"choices": [{"message": {"content": valid_yin}}]}

    captured_llm = _install_stubs(monkeypatch, cfg_dict, llm_responder=_responder)

    t1 = f"{_EXTRA_TOPIC_PREFIX}dup_1"
    t2 = f"{_EXTRA_TOPIC_PREFIX}dup_2"
    emb_dup = _vec_literal(_EMBED_FN("定时任务 Event-Scheduler-V2 调度器配置升级"))
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        for tid, suffix in ((t1, "A"), (t2, "B")):
            body = (
                f'<!-- topic_v2:{{"version":2,"kind":"dossier","tag":"{suffix}"}} -->\n'
                f"## 当前结论\n定时调度系统已完成向 Event-Scheduler-V2 的切换并淘汰旧版轮询（{suffix}）。"
            )
            cur.execute(
                """
                INSERT INTO public.topics (topic_id, title, body, embedding, embed_model, status, created_at)
                VALUES (%s, %s, %s, %s::vector, 'bge-m3', 'active', NOW())
                """,
                (tid, f"调度器升级-{suffix}", body, emb_dup),
            )
        cur.execute(
            """
            INSERT INTO public.topics (topic_id, title, summary, updated_at)
            VALUES (%s, 'future-only', 'outside-window', NOW() + interval '1 day'),
                   (%s, 'expired-only', 'outside-window', NOW() - interval '8 days')
            """,
            (f"{_EXTRA_TOPIC_PREFIX}future", f"{_EXTRA_TOPIC_PREFIX}expired"),
        )
        cur.execute(
            """
            INSERT INTO public.observation_notes (version, content, embedding, embed_model, created_at)
            VALUES ('v1', %s, %s::vector, 'bge-m3', NOW())
            """,
            (
                f"[{_MARKER}] 观察快照：Event-Scheduler-V2 调度稳定性验证通过，旧方案不再使用。",
                _vec_literal(_EMBED_FN("观察快照：Event-Scheduler-V2")),
            ),
        )
        cur.execute(
            "SELECT topic_id, title, body, status, updated_at FROM public.topics WHERE topic_id IN (%s, %s) ORDER BY topic_id",
            (t1, t2),
        )
        topics_before = cur.fetchall()
        lease.connection.commit()

    res = e1_mod.synthesize_yin(from_legacy_dict(cfg_dict), dry_run=False, pool=pg_pool)
    assert "E1 完成" in res or "y_" in res
    assert len(captured_llm) == 3
    assert all(req["url"] == "https://api.deepseek.com/v1/chat/completions" for req in captured_llm)
    # Verify the real TIMESTAMPTZ rows reached the overview request, not just the file write.
    _, heading, active = seen_prompts[-1].partition("## 最近 7 天活跃主题")
    assert heading and "调度器升级-A" in active and "调度器升级-B" in active
    assert "outside-window" not in active

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT topic_id, title, body, status, updated_at FROM public.topics WHERE topic_id IN (%s, %s) ORDER BY topic_id",
            (t1, t2),
        )
        topics_after = cur.fetchall()
        cur.execute(
            "SELECT is_current, content FROM public.yin WHERE content LIKE %s",
            ("%" + _MARKER + "%",),
        )
        yin_rows = cur.fetchall()
        cur.execute(
            "SELECT COUNT(*) FROM public.yin_history WHERE content LIKE %s",
            ("%" + _MARKER + "%",),
        )
        yin_hist_count = int(cur.fetchone()[0])

    assert topics_after == topics_before
    assert len(yin_rows) == 1 and yin_rows[0][0] is True
    assert yin_hist_count >= 1
    assert (tmp_path / "identity_block.md").exists()
    assert (tmp_path / "situation_overview.md").exists()


def test_pg_e1_compress_observer_note_via_gateway_atomic(
    pg_pool: PgPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dict = _test_pg_dict_config(tmp_path, provider="deepseek", model="deepseek-chat")
    compressed_text = (
        f"[{_MARKER}] 压缩后观察者印：系统围绕定时调度与日志采集完成了架构收敛。"
        + ("核心迁移结论保持一致，旧轮询方案已废止。" * 35)
    )
    assert 500 <= len(compressed_text) <= 8000

    captured_llm = _install_stubs(
        monkeypatch,
        cfg_dict,
        llm_responder=lambda _u, _b: {"choices": [{"message": {"content": compressed_text}}]},
    )

    long_note = f"[{_MARKER}] 原始观察长快照：\n" + ("定时调度架构与参数审计记录明细。" * 320)
    assert len(long_note) >= 4500

    topic_id = f"{_EXTRA_TOPIC_PREFIX}compress_guard"
    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            """
            INSERT INTO public.topics (topic_id, title, body, status, created_at)
            VALUES (%s, '压缩守护主题', '话题内容不应被压缩路径修改。', 'active', NOW())
            """,
            (topic_id,),
        )
        cur.execute(
            """
            INSERT INTO public.observation_notes (version, content, embedding, embed_model, created_at)
            VALUES ('v1', %s, %s::vector, 'bge-m3', NOW())
            RETURNING id
            """,
            (long_note, _vec_literal(_EMBED_FN(long_note))),
        )
        orig_id = int(cur.fetchone()[0])
        lease.connection.commit()

    out = e1_mod.compress_observer_note_strict(
        from_legacy_dict(cfg_dict),
        notes_table="observation_notes",
        target_note_id=orig_id,
        pool=pg_pool,
    )
    assert out["accepted"] is True
    assert out["source_id"] == orig_id
    new_id = int(out["new_id"])
    assert len(captured_llm) == 1
    assert captured_llm[0]["url"] == "https://api.deepseek.com/v1/chat/completions"

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute(
            "SELECT version, content, embedding IS NOT NULL FROM public.observation_notes WHERE id IN (%s, %s) ORDER BY id",
            (orig_id, new_id),
        )
        rows = cur.fetchall()
        cur.execute("SELECT title, body, status FROM public.topics WHERE topic_id = %s", (topic_id,))
        topic_row = cur.fetchone()

    assert len(rows) == 2
    assert rows[0][0] == "v1" and rows[0][1] == long_note
    assert rows[1][0] == "v1-compressed" and rows[1][2] is True
    assert topic_row == ("压缩守护主题", "话题内容不应被压缩路径修改。", "active")


def test_pg_full_pipeline_topic_v2_observer_e1_freshness_preserved(
    pg_pool: PgPool, pg_store: PgEmbedStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dict = _test_pg_dict_config(tmp_path, provider="deepseek", model="deepseek-chat")
    valid_identity = f"我是工程研发助手（{_MARKER}），始终区分活跃结论与历史已废弃方案。"
    valid_situation = (
        "## 活跃主题\n"
        f"定时任务架构已演进至 Event-Scheduler-V2，旧方案 Cron-Worker-V1 已淘汰（{_MARKER}）。\n\n"
        "## 当前关注与待办\n"
        "确认 Topic V2、Observer、E1 全链路后召回排序保持最新结论领先。\n\n"
        "## 状态速记\n"
        "默认召回保鲜机制生效。\n"
    )
    valid_yin = f"# 连续人格印（{_MARKER}）\n\n已知定时任务方案经历从 Cron-Worker-V1 到 Event-Scheduler-V2 的演进。"

    def _responder(_url: str, body: dict[str, Any]) -> dict[str, Any]:
        msgs = body.get("messages") or []
        sys_txt = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
        if "自我简述" in sys_txt:
            return {"choices": [{"message": {"content": valid_identity}}]}
        if "系统态势总览" in sys_txt:
            return {"choices": [{"message": {"content": valid_situation}}]}
        return {"choices": [{"message": {"content": valid_yin}}]}

    _install_stubs(monkeypatch, cfg_dict, llm_responder=_responder)

    t1 = datetime(2026, 11, 21, 9, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(hours=3)
    qa1 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}pipe_1",
        session_id="sess_pipe_1",
        turn_id=1,
        question="定时任务架构最初采用什么？",
        answer="早期暂定使用 Cron-Worker-V1 进行轮询调度。",
        ts=t1,
    )
    qa2 = _insert_qa(
        pg_pool,
        source_id=f"{_QA_PREFIX}pipe_2",
        session_id="sess_pipe_2",
        turn_id=1,
        question="正式废弃 Cron-Worker-V1（轮询延迟高），全面升级为 Event-Scheduler-V2。",
        answer="已记录定时任务架构升级为 Event-Scheduler-V2。",
        ts=t2,
    )

    state_dir = tmp_path / "tv2_state"
    tv2_out = consolidate_pg_incremental(
        pg_store,
        embed_fn=_EMBED_FN,
        llm_fn=None,
        state_dir=state_dir,
        dry_run=False,
        backfill_history=True,
    )
    assert tv2_out["processed_qas"] == 2

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT topic_id, title, body, status, updated_at FROM public.topics WHERE topic_id LIKE %s", (_TOPIC_PREFIX + "%",))
        topics_before = cur.fetchall()
    assert len(topics_before) == 1
    fresh_topic_id = topics_before[0][0]

    obs_note = (
        "## 关键决策（拍板的决策 + 理由）\n"
        f"- [{_MARKER}] 早期曾暂定使用 Cron-Worker-V1 进行轮询调度〔已推翻〕[#1]\n"
        f"- [{_MARKER}] 正式废弃 Cron-Worker-V1，全面升级为 Event-Scheduler-V2 并停用旧方案 [用户]〔已验证〕[#2]\n\n"
        "## 进行中状态（未完事项）\n"
        f"- [{_MARKER}] 定时任务架构改造与默认召回保鲜链路验证〔已验证〕[#2]\n"
    )
    monkeypatch.setattr(
        observer_mod,
        "call_m3",
        lambda *a, **kw: {
            "text": json.dumps(
                {
                    "note": {"content": obs_note},
                    "topic_updates": [{"action": "update", "topic_id": fresh_topic_id, "title": "OVERWRITE_TEST"}],
                },
                ensure_ascii=False,
            ),
            "usage": {"total_tokens": 90},
        },
    )
    obs_cfg = dict(cfg_dict["observer"])
    obs_cfg["basePath"] = str(tmp_path)
    observer_mod._save_cursor(qa1 - 1, obs_cfg)
    observer_mod._observe_worker(obs_cfg, "", dry_run=False, pool=pg_pool)

    e1_mod.synthesize_yin(from_legacy_dict(cfg_dict), dry_run=False, pool=pg_pool)

    with pg_pool.lease() as lease:
        cur = lease.connection.cursor()
        cur.execute("SELECT topic_id, title, body, status, updated_at FROM public.topics WHERE topic_id LIKE %s", (_TOPIC_PREFIX + "%",))
        topics_after = cur.fetchall()
        cur.execute("SELECT id FROM public.observation_notes WHERE content LIKE %s", ("%" + _MARKER + "%",))
        note_id = int(cur.fetchone()[0])

    assert topics_after == topics_before

    query = "现在定时任务是用什么方案？"
    hits = prefetch(
        query,
        limit=8,
        config=cfg_dict,
        pg=pg_store,
        q_emb=_EMBED_FN(query),
        max_chars=4000,
    )
    ranked_ids = [h["source_id"] for h in hits]
    assert all("<!-- topic_v2:" not in str(h.get("text", "")) for h in hits)

    active_qa_sid = f"qa_{qa2}"
    fresh_topic_sid = f"topic_{fresh_topic_id}"
    stale_qa_sid = f"qa_{qa1}"
    obs_note_sid = "note:v1"
    assert active_qa_sid in ranked_ids and fresh_topic_sid in ranked_ids
    # Active QA, Topic V2 dossier, and the post-evolution observation note (created AFTER qa2
    # and carrying Event-Scheduler-V2) must all outrank the superseded raw QA.
    for active in (active_qa_sid, fresh_topic_sid, obs_note_sid):
        if active in ranked_ids and stale_qa_sid in ranked_ids:
            assert ranked_ids.index(active) < ranked_ids.index(stale_qa_sid), f"{active} vs {stale_qa_sid}: {ranked_ids}"


def _write_revision(pool, suffix, label, *, previous=None, padding=0):
    from v3core import topic_v2 as tv
    from v3core.yin_revisions import transaction

    tid = _EXTRA_TOPIC_PREFIX + suffix
    text = f"当前选择 {label}，仅用于日常情况，紧急情况除外。"
    qid = _insert_qa(
        pool,
        source_id=_QA_PREFIX + label,
        session_id="revision",
        turn_id=1,
        question=text,
        answer="已了解",
        ts=datetime.now(timezone.utc),
    )
    claim = tv.TopicClaim("claim_" + label, text, evidence_qa_ids=[qid])
    dossier = tv.TopicDossier(topic_id=tid, title="同名主题", current_claims=[claim])
    if padding:
        dossier.current_claims.insert(
            0, tv.TopicClaim("padding_" + suffix, "背景" * padding, kind="legacy_seed")
        )
    if previous:
        dossier.superseded_claims.append(
            tv.SupersededClaim(
                claim_id=previous.claim_id,
                text=previous.text,
                evidence_qa_ids=previous.evidence_qa_ids,
                replaced_by_claim_id=claim.claim_id,
                reason="更正",
            )
        )
    with pool.lease() as lease, transaction(lease.connection) as cur:
        cur.execute(
            "INSERT INTO topics(topic_id,title,body,created_at) VALUES (%s,%s,%s,NOW()-interval '30 days') "
            "ON CONFLICT(topic_id) DO UPDATE SET body=excluded.body,updated_at=NOW()",
            (tid, dossier.title, dossier.render_current_body()),
        )
        tv._sync_dossiers_to_pg_claims(cur, [dossier])
    return claim


def _revision_rows(pool):
    with pool.lease() as lease, lease.connection.cursor() as cur:
        cur.execute(
            "SELECT revision_id,claim_id,revision_kind,qa_ids,consumed_version "
            "FROM yin_topic_revisions WHERE topic_id LIKE %s ORDER BY revision_id",
            (_EXTRA_TOPIC_PREFIX + "%",),
        )
        return cur.fetchall()


def _revision_client(monkeypatch, cfg, generate):
    _install_stubs(monkeypatch, cfg)

    def chat(self, system, messages, **kwargs):
        if system == e1_mod.IDENTITY_SHORT_PROMPT:
            return "我会根据可复核的事实更新判断。"
        if system == e1_mod.SITUATION_OVERVIEW_PROMPT:
            return "## 活跃主题\n新的方向。\n## 当前关注与待办\n复查。\n## 状态速记\n待确认。"
        return "## 怎么判断\n- " + _MARKER + " " + generate(messages[0]["content"])

    monkeypatch.setattr(e1_mod.LLMClient, "chat", chat)


def test_pg_yin_revision_reaches_prompt_and_invalidates_only_the_old_judgment(
    pg_pool, pg_store, tmp_path, monkeypatch
):
    from v3core.yin_pool import search_yin

    cfg = _test_pg_dict_config(tmp_path)
    first = _write_revision(pg_pool, "a", "OLD_MARKER")
    _write_revision(pg_pool, "b", "STABLE_MARKER")
    old, stable = _revision_rows(pg_pool)
    prompts = []

    def generate(user):
        prompts.append(user)
        if len(prompts) == 1:
            return (
                "STABLE_POLICY "
                + f"【依据:R{stable[0]}】\n- OLD_POLICY "
                # This line used to lose its trailing reference at 5,000/6,000 chars.
                + "复核。" * 2100
                + f"【依据:R{old[0]}】"
            )
        return f"NEW_POLICY【依据:R{new_ref}】"

    _revision_client(monkeypatch, cfg, generate)
    assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    assert "OLD_MARKER" in prompts[0]
    assert all(row[-1] for row in _revision_rows(pg_pool))

    core = v3core.V3Core.__new__(v3core.V3Core)
    core._pg = pg_store
    core._pg_pool = pg_pool
    vec = _EMBED_FN("STABLE_POLICY")
    before = core._recall_yin_segments("q", {}, q_emb=vec)
    assert f"【依据:R{old[0]}】" in before and "OLD_POLICY" in before

    fresh = _write_revision(pg_pool, "a", "NEW_MARKER", previous=first, padding=400)
    events = [r for r in _revision_rows(pg_pool) if not r[-1]]
    assert {e[2] for e in events} == {"active", "retired"}
    new_ref = next(e[0] for e in events if e[2] == "active")
    with pg_pool.lease() as lease:
        rows = search_yin(None, keyword="STABLE_POLICY", pg=lease.connection)
        assert rows and "OLD_POLICY" not in rows[0]["content"]
        assert "STABLE_POLICY" in rows[0]["content"]

    # Automatic injection bypasses search_yin. Exercise both PostgreSQL
    # effective-pool queries and inspect exactly what the renderer returns.
    injected = core._recall_yin_segments("q", {}, q_emb=vec)
    assert "STABLE_POLICY" in injected and "OLD_POLICY" not in injected
    literal = f"{_MARKER} quoted notation 【依据:R{old[0]}】"
    with pg_pool.lease() as lease, lease.connection.cursor() as cur:
        cur.execute(
            "INSERT INTO observation_notes (version,content,embedding) VALUES (%s,%s,%s::vector)",
            ("oepg_literal", literal, _vec_literal(vec)),
        )
        lease.connection.commit()
    mixed = pg_store.search_effective(vec, limit=10)
    assert any(h["content"] == literal for h in mixed)
    assert any("STABLE_POLICY" in h["content"] for h in mixed)
    assert all("OLD_POLICY" not in h["content"] for h in mixed)
    assert all("is_yin" not in h for h in mixed)

    assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    assert fresh.text in prompts[-1] and "背景" not in prompts[-1]
    assert "OLD_POLICY" not in prompts[-1] and first.text not in prompts[-1]
    assert "STABLE_POLICY" in prompts[-1]
    assert '"successor":"claim_NEW_MARKER"' in prompts[-1]
    with pg_pool.lease() as lease, lease.connection.cursor() as cur:
        cur.execute("SELECT version,content FROM yin WHERE is_current")
        version, text = cur.fetchone()
        assert f"NEW_POLICY【依据:R{new_ref}】" in text
        cur.execute(
            "SELECT claim_id,qa_ids,consumed_version FROM yin_topic_revisions WHERE revision_id=%s",
            (new_ref,),
        )
        assert cur.fetchone() == (fresh.claim_id, fresh.evidence_qa_ids, version)


def test_pg_yin_rejects_invented_source_and_concurrent_change_then_retries(
    pg_pool, tmp_path, monkeypatch
):
    cfg = _test_pg_dict_config(tmp_path)
    old = _write_revision(pg_pool, "a", "FIRST")
    ref = _revision_rows(pg_pool)[0][0]
    _revision_client(monkeypatch, cfg, lambda _: "不存在【依据:R999999999】")
    assert "来源引用无效" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    assert _revision_rows(pg_pool)[0][-1] is None

    def concurrent(_):
        _write_revision(pg_pool, "a", "LATER", previous=old)
        return f"旧结论【依据:R{ref}】"

    _revision_client(monkeypatch, cfg, concurrent)
    assert "来源已变化" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    assert not list((tmp_path / "y").glob("*.md"))
    assert not (tmp_path / "state.json").exists()
    rows = _revision_rows(pg_pool)
    assert all(row[-1] is None for row in rows)
    ref = next(r[0] for r in rows if r[1] == "claim_LATER")
    observed = []

    def retry(prompt):
        observed.append(prompt)
        return f"最新【依据:R{ref}】"

    _revision_client(monkeypatch, cfg, retry)
    assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    assert "当前选择 FIRST" not in observed[0] and "当前选择 LATER" in observed[0]
    assert all(row[-1] for row in _revision_rows(pg_pool))


def test_pg_yin_receipts_rollback_and_do_not_ack_unseen_commits(pg_pool, tmp_path, monkeypatch):
    from v3core import yin_revisions as rev

    cfg = _test_pg_dict_config(tmp_path)
    _write_revision(pg_pool, "a", "SEEN")
    with pg_pool.lease() as lease:
        batch = rev.prepare(lease.connection)
        assert lease.connection.autocommit
        _write_revision(pg_pool, "b", "UNSEEN")
        with pytest.raises(RuntimeError, match="abort"):
            with rev.transaction(lease.connection) as cur:
                batch.confirm(cur, "interrupted")
                raise RuntimeError("abort")
        assert all(not r[-1] for r in _revision_rows(pg_pool))
        with rev.transaction(lease.connection) as cur:
            batch.confirm(cur, "seen-only")
        with pytest.raises(rev.RevisionConflict):
            with rev.transaction(lease.connection) as cur:
                batch.confirm(cur, "duplicate")
    assert [r[-1] for r in _revision_rows(pg_pool)] == ["seen-only", None]
    _revision_client(monkeypatch, cfg, lambda _: "无长期结论【来源未确认】")
    preview = e1_mod.synthesize_yin(cfg, dry_run=True, pool=pg_pool)
    assert "DRY RUN" in preview
    assert [r[-1] for r in _revision_rows(pg_pool)] == ["seen-only", None]


def test_pg_yin_budget_retry_and_same_topic_maintenance(pg_pool, tmp_path, monkeypatch):
    from v3core import yin_revisions as rev

    _write_revision(pg_pool, "a", "OVERSIZE" * 100)
    _write_revision(pg_pool, "b", "FITS")
    rows = _revision_rows(pg_pool)
    with pg_pool.lease() as lease:
        conn = lease.connection
        with rev.transaction(conn) as cur:
            cur.execute(
                "UPDATE topics SET updated_at=NOW(), embed_model='refreshed' WHERE topic_id=%s",
                (_EXTRA_TOPIC_PREFIX + "b",),
            )
            rev.record_changes(cur, [_EXTRA_TOPIC_PREFIX + "b"])
        assert _revision_rows(pg_pool) == rows
        with monkeypatch.context() as m:
            m.setattr(rev, "MAX_CHARS", 400)
            batch = rev.prepare(conn)
            assert batch.events == (rows[1][0],) and batch.deferred == 1
            assert "OVERSIZE" not in batch.material and "紧急情况除外" in batch.material
            with rev.transaction(conn) as cur:
                batch.confirm(cur, "fits")
        retry = rev.prepare(conn)
        assert retry.events == (rows[0][0],)
        assert "OVERSIZE" * 100 in retry.material
        with rev.transaction(conn) as cur:
            cur.execute(
                "DELETE FROM topic_claim_evidence WHERE topic_id=%s", (_EXTRA_TOPIC_PREFIX + "b",)
            )
            rev.record_changes(cur, [_EXTRA_TOPIC_PREFIX + "b"])
        changed = rev.prepare(conn)
        assert '"state":"unsupported"' in changed.material
        assert rows[1][0] not in changed.allowed
        assert "当前选择 FITS" not in changed.material


def test_pg_yin_preserves_intermediate_events_and_recovers_missing_mirror(
    pg_pool, tmp_path, monkeypatch
):
    from v3core import yin_revisions as rev

    tid = _EXTRA_TOPIC_PREFIX + "a"
    _write_revision(pg_pool, "a", "RESTORE")
    with pg_pool.lease() as lease:
        conn = lease.connection
        for status in ("archived", "active"):
            with rev.transaction(conn) as cur:
                cur.execute("UPDATE topics SET status=%s WHERE topic_id=%s", (status, tid))
                rev.record_changes(cur, [tid])
        events = _revision_rows(pg_pool)
        assert [e[2] for e in events] == ["active", "inactive", "active"]
        assert rev.prepare(conn).allowed == {events[-1][0]}

    cfg = _test_pg_dict_config(tmp_path)
    observed = []

    def respond(user):
        observed.append(user)
        return f"可以沿用【依据:R{events[-1][0]}】"

    _revision_client(monkeypatch, cfg, respond)
    with monkeypatch.context() as m:

        def fail_publish(*args):
            raise OSError("interrupted after commit")

        m.setattr(e1_mod, "_publish_yin", fail_publish)
        assert "写文件失败" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    receipts = _revision_rows(pg_pool)
    assert all(e[-1] for e in receipts)
    prior_file = tmp_path / "y" / f"y_{receipts[0][-1]}.md"
    assert not prior_file.exists()
    assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    assert prior_file.is_file() and "可以沿用" in prior_file.read_text(encoding="utf-8")
    assert "可以沿用" in observed[1] and "当前选择 RESTORE" not in observed[1]
    assert _revision_rows(pg_pool) == receipts


def test_pg_yin_audit_distinguishes_pending_new_inherited_and_stale(pg_pool, tmp_path, monkeypatch):
    from scripts.yin_revision_audit import audit

    cfg = _test_pg_dict_config(tmp_path)
    before = audit(_TEST_DSN)
    first = _write_revision(pg_pool, "a", "PRIVATE_A")
    original = _revision_rows(pg_pool)
    a = original[0][0]
    pending = audit(_TEST_DSN)
    assert pending["pending"] == before["pending"] + 1
    assert pending["delivered"] == before["delivered"]
    assert pending["current_yin"] == before["current_yin"]
    if not before["registered"]:
        assert before["first_retained_delivered"] is None
        assert pending["first_retained_delivered"] is False
    assert _revision_rows(pg_pool) == original

    _revision_client(monkeypatch, cfg, lambda _: f"PRIVATE_A【依据:R{a}】")
    assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    _write_revision(pg_pool, "b", "PRIVATE_B")
    b = _revision_rows(pg_pool)[-1][0]
    _revision_client(
        monkeypatch, cfg,
        lambda _: f"合并【依据:R{a},R{b}】\n- 单独【依据:R{b}】\n- 暂时无法验证",
    )
    assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    report = audit(_TEST_DSN)
    current = report["current_yin"]
    assert current["history_matches"] and current["consumed"] == 1
    assert current["consumed_utc"] and report["first_retained_delivered"] is True
    assert current["cited"] == current["cited_still_valid"] == 2
    assert current["cited_from_current_batch"] == current["cited_from_other_versions"] == 1
    assert current["judgments"] == 3 and current["judgments_marked_unconfirmed"] == 1
    assert current["judgments_with_citations"] == current["judgments_fully_linked_now"] == 2
    assert current["cited_without_active_receipt"] == 0
    encoded = json.dumps(report, ensure_ascii=False)
    for private in (_MARKER, "PRIVATE_A", "同名主题", f"R{a}", "暂时无法验证", _EXTRA_TOPIC_PREFIX):
        assert private not in encoded

    _write_revision(pg_pool, "a", "CORRECTED", previous=first)
    stale = audit(_TEST_DSN)["current_yin"]
    assert stale["cited"] == 2 and stale["cited_still_valid"] == 1
    assert stale["judgments_fully_linked_now"] == 1
    assert stale["consumed"] == 1  # future work must not alter this receipt


def test_pg_yin_audit_requires_real_same_topic_support_once_per_claim(pg_pool):
    from scripts.yin_revision_audit import audit

    base = audit(_TEST_DSN)["claims"]
    first = _write_revision(pg_pool, "a", "A_ONE", padding=2)
    second = _write_revision(pg_pool, "b", "B_TWO", padding=2)
    t1, t2 = _EXTRA_TOPIC_PREFIX + "a", _EXTRA_TOPIC_PREFIX + "b"
    q1, q2 = first.evidence_qa_ids[0], second.evidence_qa_ids[0]
    with pg_pool.lease() as lease, lease.connection.cursor() as cur:
        cur.executemany(
            "INSERT INTO topic_claim_evidence (topic_id,claim_id,qa_id,relation) VALUES (%s,%s,%s,%s)",
            [
                (t1, first.claim_id, q2, "supports"),  # second real QA for the same claim
                (t1, "padding_a", q1, "supports"),    # legitimate legacy support
                (t1, "padding_b", q2, "supports"),    # wrong topic
                (t2, "padding_b", q1, "refutes"),
                (t2, "padding_b", -1, "supports"),    # missing QA parent
            ],
        )
        lease.connection.commit()
    counts = audit(_TEST_DSN)["claims"]
    assert {k: counts[k] - base[k] for k in counts} == {
        "active": 4, "with_qa": 3,
        "legacy_seed": 2, "legacy_seed_with_qa": 1,
        "nonlegacy": 2, "nonlegacy_with_qa": 2,
    }


@pytest.fixture
def quote_source(pg_pool):
    from v3core.yin_revisions import transaction

    tid, cid = _EXTRA_TOPIC_PREFIX + "quote", "oepg_quote_claim"
    label = "日常合并验证，紧急情况除外"
    raw = label + "。"
    sid = "qa_import/oepg/quote_session/evt"
    with pg_pool.lease() as lease, transaction(lease.connection) as cur:
        cur.execute("INSERT INTO topics(topic_id,title) VALUES (%s, '交付')", (tid,))
        cur.execute(
            "INSERT INTO topic_claims(topic_id,claim_id,kind,claim_text) VALUES (%s,%s,'legacy_seed',%s)",
            (tid, cid, label),
        )
        cur.execute(
            """INSERT INTO conversation_stream(host,session_id,event_id,session_source,role,content)
               VALUES ('oepg','quote_session','evt','feishu','user',%s)""", (raw,),
        )
        cur.execute(
            """INSERT INTO qa_pairs(source_id,session_id,question,answer)
               VALUES (%s,'quote_session',%s,'ASSISTANT_ONLY') RETURNING id""", (sid, raw),
        )
        qid = cur.fetchone()[0]
        cur.execute(
            """INSERT INTO topic_entries(topic_id,source_qa_id)
               VALUES (%s,%s),(%s,%s)""", (tid, qid, tid, qid),
        )

    def change(sql, params=()):
        with pg_pool.lease() as lease, transaction(lease.connection) as cur:
            cur.execute(sql, params)

    try:
        yield tid, cid, label, qid, change
    finally:
        change("DELETE FROM derived_memory_invalidations WHERE correction_id='oepg_quote'")
        change("DELETE FROM conversation_stream WHERE host='oepg' AND session_id='quote_session'")
        change("DELETE FROM qa_pairs WHERE session_id='quote_session' AND source_id LIKE %s", ("%/oepg/quote_session/%",))


def test_pg_legacy_quote_enters_yin_without_forging_support(pg_pool, tmp_path, monkeypatch, quote_source):
    from scripts.yin_revision_audit import audit
    from v3core.tools.api_get import handle_v3_get
    from v3core.yin_revisions import filter_recalled

    tid, cid, label, qid, change = quote_source
    cfg = _test_pg_dict_config(tmp_path)

    def timeline(config, **opts):
        args = dict(target="topic_timeline", topic_id="topic_" + tid, **opts)
        result = json.loads(handle_v3_get(args, effective_config=config, pool=pg_pool, runtime_context=True))
        assert result["success"], result
        return next(row for row in result["claims"] if row["claim_id"] == cid)

    entry = timeline(cfg)
    assert entry["user_quote"]["qa_id"] == qid and entry["user_quote"]["spoken_at"]
    assert entry["evidence_qa_ids"] == []
    assert "user_quote" not in timeline(cfg, as_of=datetime.now(timezone.utc).isoformat())
    assert "user_quote" not in timeline({**cfg, "body": {"project_id": "one"}})
    initial = audit(_TEST_DSN)
    assert initial["verified_legacy_user_quotes"] == 1
    assert not _revision_rows(pg_pool)

    observed = []

    def respond(prompt):
        items = [json.loads(line) for line in prompt.splitlines() if line.startswith('{"claim"')]
        matched = next(item for item in items if item["claim"] == cid)
        observed.append(matched)
        return "用户曾说明过紧急例外【依据:" + matched["ref"] + "】"

    _revision_client(monkeypatch, cfg, respond)
    assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    quote, = observed
    assert quote["qa_ids"] == [qid] and quote["text"] == label
    assert quote["kind"] == "legacy_user_quote"
    assert quote["spoken_at"] == entry["user_quote"]["spoken_at"]
    rows = _revision_rows(pg_pool)
    assert len(rows) == 1 and rows[0][-1]
    assert timeline(cfg)["evidence_qa_ids"] == []
    snapshot = audit(_TEST_DSN)
    assert snapshot["claims"] == initial["claims"]
    assert snapshot["current_yin"]["cited_legacy_user_quotes"] == 1
    encoded = json.dumps(snapshot, ensure_ascii=False)
    assert label not in encoded and cid not in encoded and "ASSISTANT_ONLY" not in encoded

    from v3core.yin_revisions import prepare
    with pg_pool.lease() as lease:
        batch = prepare(lease.connection)
        assert batch.events == () and quote["ref"] in batch.previous
        hits = [{"content": batch.previous}]
        assert filter_recalled(lease.connection, hits) == hits
    change("DELETE FROM topic_entries WHERE topic_id=%s", (tid,))
    stale = audit(_TEST_DSN)
    assert stale["verified_legacy_user_quotes"] == stale["current_yin"]["cited_legacy_user_quotes"] == 0
    with pg_pool.lease() as lease:
        assert not filter_recalled(lease.connection, hits)
        retry = prepare(lease.connection)
        assert quote["ref"] not in retry.previous and label not in retry.material
        assert len(retry.events) == 1 and not retry.allowed


@pytest.mark.parametrize("damage", [
    "UPDATE conversation_stream SET role='assistant' WHERE host='oepg'",
    "UPDATE conversation_stream SET session_source='cron' WHERE host='oepg'",
    "UPDATE conversation_stream SET session_source=NULL WHERE host='oepg'",
    "UPDATE conversation_stream SET content='撤回' WHERE host='oepg'",
    "UPDATE conversation_stream SET event_id='other' WHERE host='oepg'",
    "UPDATE topic_entries SET source_qa_id=NULL WHERE topic_id=%s",
    "UPDATE topic_entries SET topic_id='oepg_topic_other' WHERE topic_id=%s",
    "UPDATE topic_claims SET claim_text='日常合并验证' WHERE topic_id=%s",
    "UPDATE topic_claims SET claim_text='ASSISTANT_ONLY' WHERE topic_id=%s",
    "UPDATE topic_claims SET status='superseded' WHERE topic_id=%s",
    """INSERT INTO topic_claims(topic_id,claim_id,kind,claim_text)
        SELECT topic_id,'duplicate_oepg','legacy_seed',claim_text FROM topic_claims WHERE topic_id=%s""",
    "UPDATE topics SET status='archived' WHERE topic_id=%s",
    "UPDATE qa_pairs SET timestamp=NOW()+interval '1 day' WHERE session_id='quote_session'",
    "INSERT INTO qa_pairs(source_id,session_id,question) VALUES ('qa_sync/oepg/quote_session/evt','quote_session','second')",
    """INSERT INTO derived_memory_invalidations(invalidation_id,correction_id,derived_kind,derived_id,source_memory_id,state)
        VALUES ('oepg_inv','oepg_quote','topic',%s,'m1','stale')""",
])
def test_pg_legacy_quote_rejects_unconfirmed_links(pg_pool, quote_source, damage):
    from v3core.topic_evidence import legacy_user_quotes

    tid, cid, _, _, change = quote_source
    with pg_pool.lease() as lease, lease.connection.cursor() as cur:
        assert (tid, cid) in legacy_user_quotes(cur, [tid])
    change(damage, (tid,) if "%s" in damage else ())
    with pg_pool.lease() as lease, lease.connection.cursor() as cur:
        assert legacy_user_quotes(cur, [tid]) == {}


def test_pg_legacy_quote_cannot_consume_a_newer_correction(pg_pool, quote_source, monkeypatch):
    from v3core import yin_revisions as rev

    _, cid, _, _, change = quote_source
    with pg_pool.lease() as lease:
        original = rev.prepare(lease.connection)
        assert cid in original.material
        _write_revision(pg_pool, "b", "LATEST")
        with monkeypatch.context() as m:
            m.setattr(rev, "MAX_REVISIONS", 1)
            fresh = rev.prepare(lease.connection)
            assert "LATEST" in fresh.material and cid not in fresh.material
            assert fresh.deferred == 1
        change("UPDATE conversation_stream SET content='撤回' WHERE host='oepg'")
        with pytest.raises(rev.RevisionConflict, match="source_changed"), rev.transaction(lease.connection) as cur:
            original.confirm(cur, "stale")
        assert all(not r[-1] for r in _revision_rows(pg_pool))


def test_pg_legacy_quote_rejects_two_distinct_valid_sources(pg_pool, quote_source):
    from v3core.topic_evidence import legacy_user_quotes

    tid, cid, label, qid, change = quote_source
    change(
        """INSERT INTO conversation_stream(host,session_id,event_id,session_source,role,content,timestamp)
               VALUES ('oepg','quote_session','evt2','desktop','user',%s,NOW()-interval '1 day');
           WITH q AS (
               INSERT INTO qa_pairs(source_id,session_id,question,timestamp)
               VALUES ('qa_sync/oepg/quote_session/evt2','quote_session',%s,NOW()-interval '1 day')
               RETURNING id
           )
           INSERT INTO topic_entries(topic_id,source_qa_id,timestamp)
               SELECT %s, id, NOW()-interval '1 day' FROM q""",
        (label, label, tid),
    )
    with pg_pool.lease() as lease, lease.connection.cursor() as cur:
        assert legacy_user_quotes(cur, [tid]) == {}
    change("DELETE FROM topic_entries WHERE topic_id=%s AND source_qa_id=%s", (tid, qid))
    with pg_pool.lease() as lease, lease.connection.cursor() as cur:
        assert legacy_user_quotes(cur, [tid])[tid, cid].qa_id != qid


def test_pg_legacy_quote_optional_lookup_does_not_abort_timeline(pg_pool, quote_source, monkeypatch):
    from v3core import topic_evidence
    from v3core.topic_v2 import query_topic_claims_timeline

    def broken(cur, topics):
        cur.execute("SELECT 1/0")

    tid, cid, _, _, _ = quote_source
    monkeypatch.setattr(topic_evidence, "legacy_user_quotes", broken)
    with pg_pool.lease() as lease:
        conn = lease.connection
        prior = conn.autocommit
        conn.autocommit = False
        try:
            result = query_topic_claims_timeline(conn, tid, include_user_quotes=True)
            row = next(c for c in result["claims"] if c["claim_id"] == cid)
            assert "user_quote" not in row
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                assert cur.fetchone() == (1,)
        finally:
            conn.rollback()
            conn.autocommit = prior


@pytest.fixture
def restatement(pg_pool, quote_source):
    """Pass synthesized phase-one results through the real phase-two writer."""
    from v3core import topic_v2 as tv
    from v3core.yin_revisions import transaction

    tid, cid, label, _, change = quote_source
    worker = tv.TopicConsolidatorV2(embed_fn=lambda _: [])

    def append(event, session="s1", *, question=None, role="user", origin="desktop",
               earlier=False, correct=False, only_entry=False, full_stop=False):
        sid = "oepg_again_" + session
        words = "临时调整为逐项验证" if correct else label
        question = words + "。" if question is None else question
        with pg_pool.lease() as lease, transaction(lease.connection) as cur:
            cur.execute("SELECT NOW() - %s * INTERVAL '1 day'", (1 if earlier else 0,))
            stamp = cur.fetchone()[0]
            cur.execute(
                """INSERT INTO conversation_stream(host,session_id,event_id,session_source,role,content,timestamp)
                   VALUES ('oepg',%s,%s,%s,%s,%s,%s)""", (sid, event, origin, role, question, stamp),
            )
            cur.execute(
                """INSERT INTO qa_pairs(source_id,session_id,question,answer,timestamp)
                   VALUES (%s,%s,%s,%s,%s) RETURNING id""",
                (f"qa_sync/oepg/{sid}/{event}", sid, question, words, stamp),
            )
            qid = cur.fetchone()[0]
            if only_entry:
                cur.execute("INSERT INTO topic_entries(topic_id,source_qa_id) VALUES (%s,%s)", (tid, qid))
            else:
                dossiers, _ = tv._load_dossiers_from_pg_claims(cur, [{"topic_id": tid, "title": "交付"}])
                note = tv.Phase1Note(
                    "attach", tid, "交付", "correct" if correct else "add", words + ("。" if full_stop else ""), "", "", [],
                    qid, stamp.isoformat(), replaces_claim_ids=(cid,) if correct else (),
                )
                assert worker.apply_note(note, dossiers) is dossiers[0]
                tv._sync_dossiers_to_pg_claims(cur, dossiers)
            return qid

    try:
        yield append
    finally:
        change("DELETE FROM conversation_stream WHERE host='oepg' AND session_id LIKE %s", ("oepg_again_%",))
        change("DELETE FROM qa_pairs WHERE source_id LIKE %s", ("qa_sync/oepg/oepg_again_%",))


def test_pg_restatement_delivered_once_per_session_and_retracted(pg_pool, tmp_path, monkeypatch, quote_source, restatement):
    from v3core import yin_revisions as rev

    tid, cid, label, _, change = quote_source
    change("DELETE FROM topic_entries WHERE topic_id=%s", (tid,))
    qid = restatement("first", full_stop=True)
    rows = _revision_rows(pg_pool)
    assert len(rows) == 1 and rows[0][1:4] == (cid, "active", [qid])
    cfg = _test_pg_dict_config(tmp_path)
    received = []

    def generate(prompt):
        items = [json.loads(line) for line in prompt.splitlines() if line.startswith('{"claim"')]
        matched = next(item for item in items if item["claim"] == cid and "ref" in item)
        received.append(matched)
        return "保留例外【依据:" + matched["ref"] + "】"

    _revision_client(monkeypatch, cfg, generate)
    assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    from scripts.yin_revision_audit import audit

    report = audit(_TEST_DSN)
    assert report["verified_legacy_user_quotes"] == 0
    assert report["verified_legacy_restatements"] == report["current_yin"]["cited_legacy_restatements"] == 1
    first, = received
    assert first["kind"] == "legacy_user_restatement" and first["text"] == label
    assert first["qa_ids"] == [qid] and first["spoken_at"] and first["user_sessions"] == 1
    assert "oepg_again" not in str(first)
    restatement("repeat")
    restatement("echo", "s2", question="你刚才说的是什么")
    with pg_pool.lease() as lease:
        assert rev.prepare(lease.connection).events == ()
    assert len(_revision_rows(pg_pool)) == 1

    q2 = restatement("again", "s2")
    assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
    last = received[-1]
    assert last["qa_ids"] == [qid, q2] and last["user_sessions"] == 2
    hit = [{"content": "- 当前依据【依据:" + last["ref"] + "】"}]
    with pg_pool.lease() as lease:
        assert rev.filter_recalled(lease.connection, hit) == hit
    restatement("correct", "s3", correct=True)
    with pg_pool.lease() as lease:
        assert not rev.filter_recalled(lease.connection, hit)
        corrected = rev.prepare(lease.connection)
        assert label not in corrected.material and "临时调整" in corrected.material
        assert last["ref"] not in corrected.previous


def test_pg_restatement_separates_historical_from_new_and_checks_during_generation(pg_pool, quote_source, restatement):
    from v3core import yin_revisions as rev

    tid, cid, _, historic, change = quote_source
    with pg_pool.lease() as lease:
        initial = rev.prepare(lease.connection)
        quote = json.loads(initial.material)
        assert quote["kind"] == "legacy_user_quote" and quote["qa_ids"] == [historic]
        with rev.transaction(lease.connection) as cur:
            initial.confirm(cur, "old")
        qid = restatement("later")
        proposal = rev.prepare(lease.connection)
        item = json.loads(proposal.material)
        assert item["claim"] == cid and item["qa_ids"] == [qid]
        assert item["kind"] == "legacy_user_restatement"
        assert item["spoken_at"] > quote["spoken_at"]
        change("DELETE FROM topic_claim_evidence WHERE topic_id=%s AND qa_id=%s", (tid, qid))
        with pytest.raises(rev.RevisionConflict, match="source_changed"), rev.transaction(lease.connection) as cur:
            proposal.confirm(cur, "stale")
        restored = rev.prepare(lease.connection)
        assert int(item["ref"][1:]) not in restored.allowed
        assert "legacy_user_quote" in restored.material and "legacy_user_restatement" not in restored.material


@pytest.mark.parametrize("opts", [
    {"question": "你刚才说的是什么"}, {"question": "只在小组内部，日常合并验证，紧急情况除外"},
    {"role": "assistant"}, {"origin": "cron"}, {"origin": None}, {"earlier": True}, {"only_entry": True},
])
def test_pg_restatement_requires_later_direct_user_turn_and_support(pg_pool, quote_source, restatement, opts):
    from v3core import yin_revisions as rev

    tid, _, _, _, change = quote_source
    change("DELETE FROM topic_entries WHERE topic_id=%s", (tid,))
    restatement("invalid", **opts)
    with pg_pool.lease() as lease:
        assert not rev.prepare(lease.connection).events
    assert not _revision_rows(pg_pool)


def test_pg_echo_does_not_amplify_regular_claim(pg_pool, quote_source, restatement):
    from v3core import yin_revisions as rev

    tid, _, _, _, change = quote_source
    change("UPDATE topic_claims SET kind='fact' WHERE topic_id=%s", (tid,))
    original = restatement("initial", question="这件事怎么办")
    with pg_pool.lease() as lease:
        first = rev.prepare(lease.connection)
        item = json.loads(first.material)
        assert item["qa_ids"] == [original] and item["user_sessions"] == 0
        with rev.transaction(lease.connection) as cur:
            first.confirm(cur, "primary")
        restatement("echo", "s2", question="请再说一遍")
        assert not rev.prepare(lease.connection).events
        direct = restatement("direct", "s3")
        now = json.loads(rev.prepare(lease.connection).material)
        assert now["qa_ids"] == [direct] and now["user_sessions"] == 1
        change("""INSERT INTO derived_memory_invalidations
                  (invalidation_id,correction_id,derived_kind,derived_id,source_memory_id,state)
                  VALUES ('oepg_inv','oepg_quote','topic',%s,'m1','rebuilt')""", (tid,))
        assert not rev.prepare(lease.connection).allowed


def test_pg_raw_qa_restatement_flows_through_both_phases_to_yin(pg_pool, quote_source):
    """Start before Phase 1, without manufacturing a matching Phase1Note."""
    from v3core import topic_v2 as tv, yin_revisions as rev

    tid, cid, label, _, change = quote_source
    raw = label + "。"
    change("""INSERT INTO conversation_stream(host,session_id,event_id,session_source,role,content)
              VALUES ('oepg','quote_session','raw','desktop','user',%s)""", (raw,))
    qid = _insert_qa(
        pg_pool, source_id="qa_sync/oepg/quote_session/raw", session_id="quote_session",
        turn_id=2, question=raw, answer="收到。", ts=datetime.now(timezone.utc),
    )
    worker = tv.TopicConsolidatorV2(embed_fn=_EMBED_FN)
    with pg_pool.lease() as lease:
        with rev.transaction(lease.connection) as cur:
            dossiers, _ = tv._load_dossiers_from_pg_claims(
                cur, [{"topic_id": tid, "title": "交付", "embedding": _EMBED_FN(label)}],
            )
            cur.execute("SELECT id, question, answer, timestamp FROM qa_pairs WHERE id=%s", (qid,))
            qa = dict(zip(("id", "question", "answer", "timestamp"), cur.fetchone(), strict=True))
            updated, _ = worker.consolidate_qa_stream([qa], dossiers)
            tv._sync_dossiers_to_pg_claims(cur, updated)
        batch = rev.prepare(lease.connection)
        items = [json.loads(line) for line in batch.material.splitlines()]
        assert [(row["claim"], row["kind"], row["qa_ids"], row["text"]) for row in items] == [
            (cid, "legacy_user_restatement", [qid], label),
        ]


def test_pg_frozen_profile_retirement_revokes_old_citations_and_hides_previews(
    pg_pool, tmp_path, monkeypatch,
):
    """Upgrade a previously cited field, an unseen event and a card without claims."""
    from v3core import yin_revisions as rev

    cfg = _test_pg_dict_config(tmp_path)
    _write_revision(pg_pool, "normal", "NORMAL")
    stable = _revision_rows(pg_pool)[0][0]
    tids = ["tv2_user_fact_oepg_" + name for name in ("consumed", "pending", "preview")]
    prompts = []

    def chat(self, system, messages, **kwargs):
        prompts.append(messages[0]["content"])
        if system == e1_mod.IDENTITY_SHORT_PROMPT:
            return "我会根据可复核的事实更新判断。"
        if system == e1_mod.SITUATION_OVERVIEW_PROMPT:
            return "## 活跃主题\n新的方向。\n## 当前关注与待办\n复查。\n## 状态速记\n待确认。"
        return f"## 怎么判断\n- {_MARKER} 保留【依据:R{stable}】"

    _install_stubs(monkeypatch, cfg)
    monkeypatch.setattr(e1_mod.LLMClient, "chat", chat)
    try:
        with pg_pool.lease() as lease, rev.transaction(lease.connection) as cur:
            for tid in tids:
                cur.execute("INSERT INTO topics(topic_id,title,body,summary) VALUES (%s,%s,%s,%s)",
                            (tid, "FROZEN_TITLE", "FROZEN_BODY" * 9, "FROZEN_SUMMARY"))
            cur.execute("UPDATE yin_topic_revisions SET consumed_version='old', consumed_at=NOW() "
                        "WHERE revision_id=%s", (stable,))
            cur.execute(
                "INSERT INTO yin_topic_revisions(topic_id,claim_id,revision_kind,fingerprint,"
                "consumed_version,consumed_at) VALUES (%s,'FROZEN_ID','active','fp','old',NOW()),"
                "(%s,'FROZEN_ID','active','fp',NULL,NULL) RETURNING revision_id", tuple(tids[:2]))
            old, pending = (row[0] for row in cur.fetchall())
            content = (f"- {_MARKER} KEEP【依据:R{stable}】\n"
                       f"- FROZEN_POLICY【依据:R{old}】\n- FROZEN_MIX【依据:R{stable},R{old}】")
            cur.execute("INSERT INTO yin(version,content,is_current) VALUES ('old',%s,TRUE)", (content,))
        with pg_pool.lease() as lease:
            filtered = rev.filter_recalled(lease.connection, [{"content": content}])
            assert filtered == [{"content": content.splitlines()[0]}]
            batch = rev.prepare(lease.connection)
            assert batch.allowed == {stable} and pending in batch.events
            assert "KEEP" in batch.previous and "FROZEN" not in batch.previous + batch.material
            assert not any(tid in batch.material for tid in tids)
            with pytest.raises(rev.RevisionConflict):
                batch.ground(f"- replay【依据:R{old}】")

        assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
        assert len(prompts) == 3 and "KEEP" in prompts[0] and "同名主题" in prompts[-1]
        assert all("FROZEN" not in p for p in prompts)
        with pg_pool.lease() as lease:
            again = rev.prepare(lease.connection)
            assert not again.events and again.allowed == {stable}
    finally:
        with pg_pool.lease() as lease, rev.transaction(lease.connection) as cur:
            cur.execute("DELETE FROM yin_topic_revisions WHERE topic_id = ANY(%s)", (tids,))
            cur.execute("DELETE FROM topics WHERE topic_id = ANY(%s)", (tids,))


def test_pg_prb_correction_propagates_to_all_derived_layers_and_next_turn_context(
    pg_pool, tmp_path, monkeypatch,
):
    """PR-B E2E on real PG16: claim correction propagates to all derived layers
    and leaves ZERO superseded tokens in the next-turn delivered context before
    and after on-demand E1 rebuild.
    """
    from v3core import V3Core, topic_v2 as tv, yin_revisions as rev
    from v3core.derived_dependency import has_pending_derived_rebuild
    from v3core.injector import MemoryInjector
    from v3core.recall_pool import recall_pool
    from v3core.tools.topic_correct import handle_v3_topic_correct
    from v3core.topic_recall import TopicRecall
    from v3core.yin_pool import search_yin

    cfg = _test_pg_dict_config(tmp_path)
    cfg.setdefault("embed", {})["dim"] = 1024
    old_token = "PRB_OLD_PORT_9101"
    new_token = "PRB_NEW_PORT_9202"
    tid = "t_prb_e2e_1"
    sess_id = "prb_e2e_sess"
    emb_fn = _make_1024d_embed_fn()
    q_vec = emb_fn(f"定时任务端口 {old_token} {new_token}")
    vec_literal = "[" + ",".join(str(x) for x in q_vec) + "]"

    base_ts = datetime.now(timezone.utc) - timedelta(hours=2)
    qid = _insert_qa(
        pg_pool,
        source_id=f"qa_sync/oepg/{sess_id}/evt1",
        session_id=sess_id,
        turn_id=1,
        question=f"目前定时任务端口是 {old_token}",
        answer=f"已记录定时任务端口为 {old_token}。",
        ts=base_ts,
    )

    dossier = tv.TopicDossier(
        topic_id=tid,
        title="PRB端口配置",
        summary=f"定时任务端口 {old_token}",
        current_claims=[
            tv.TopicClaim(
                claim_id="c_prb_old",
                text=f"定时任务使用端口 {old_token}",
                kind="decision",
                evidence_qa_ids=[qid],
                updated_at=base_ts.isoformat(),
            )
        ],
        keywords=["PRB", old_token],
        last_evidence_qa_id=qid,
        last_evidence_at=base_ts.isoformat(),
        embedding=q_vec,
        embed_model="",
        status="active",
    )

    note_id: int | None = None
    yin_para_id: int | None = None
    qid_new: int | None = None

    try:
        with pg_pool.lease() as lease, rev.transaction(lease.connection) as cur:
            cur.execute(
                "INSERT INTO public.topics(topic_id, title, summary, body, keywords, embedding, status, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, %s, %s::vector, 'active', %s, %s) "
                "ON CONFLICT (topic_id) DO UPDATE SET title=EXCLUDED.title, summary=EXCLUDED.summary, "
                "body=EXCLUDED.body, embedding=EXCLUDED.embedding, status='active'",
                (tid, dossier.title, dossier.summary, dossier.render_current_body(include_header=True),
                 dossier.keywords, vec_literal, base_ts, base_ts),
            )
            tv._sync_dossiers_to_pg_claims(cur, [dossier])
            cur.execute(
                "INSERT INTO public.observation_notes(version, content, source_qa_range, embedding, created_at) "
                "VALUES (%s, %s, %s::int8range, %s::vector, %s) RETURNING id",
                ("v_prb_1", f"观察者印：当前定时任务使用 {old_token}。", f"[{qid},{qid + 1})", vec_literal, base_ts),
            )
            note_id = int(cur.fetchone()[0])

        phase = {"rebuilt": False}

        def _chat(self, system, messages, **kwargs):
            if system == e1_mod.IDENTITY_SHORT_PROMPT:
                if not phase["rebuilt"]:
                    return f"我是身份核心，当前定时任务运行在 {old_token}。"
                return f"我是身份核心，当前定时任务已更正为 {new_token}。"
            if system == e1_mod.SITUATION_OVERVIEW_PROMPT:
                if not phase["rebuilt"]:
                    return f"## 活跃主题\n- 端口配置使用 {old_token}。\n\n## 当前关注与待办\n- 无。\n\n## 状态速记\n- 正常。"
                return f"## 活跃主题\n- 端口配置已更新为 {new_token}。\n\n## 当前关注与待办\n- 无。\n\n## 状态速记\n- 已更新。"
            items = [json.loads(line) for line in messages[0]["content"].splitlines() if line.startswith('{"')]
            matched = next(item for item in items if item.get("topic") == tid and item.get("ref"))
            ref_tag = matched["ref"]
            if not phase["rebuilt"]:
                return (
                    "## 怎么判断\n"
                    f"- 定时任务端口 {old_token}：在部署、巡检与排查定时任务配置时优先核对当前记录的端口与运行状态，确保所有自动化调度、健康检查探针和后台守护任务保持一致配置【依据:{ref_tag}】"
                )
            return (
                "## 怎么判断\n"
                f"- 定时任务端口已更正为 {new_token}：在部署、巡检与排查定时任务配置时优先核对最新更正后的端口与运行状态，避免旧端口继续参与上下文注入并影响后续调度与校验【依据:{ref_tag}】"
            )

        _install_stubs(monkeypatch, cfg)
        monkeypatch.setattr(e1_mod.LLMClient, "chat", _chat)

        # Build initial E1 artifacts (before correction)
        assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
        with pg_pool.lease() as lease, rev.transaction(lease.connection) as cur:
            cur.execute(
                "INSERT INTO public.yin_paragraphs(yin_version, section, content, embedding, created_at) "
                "VALUES (%s, %s, %s, %s::vector, %s) RETURNING id",
                ("y_prb_legacy", "怎么判断", f"旧印段落记录：{old_token}", vec_literal, base_ts),
            )
            yin_para_id = int(cur.fetchone()[0])

        assert old_token in (tmp_path / "identity_block.md").read_text(encoding="utf-8")
        assert old_token in (tmp_path / "situation_overview.md").read_text(encoding="utf-8")

        # Execute correction via v3_topic_correct(action="correct_claim")
        qid_new = _insert_qa(
            pg_pool,
            source_id=f"qa_sync/oepg/{sess_id}/evt2",
            session_id=sess_id,
            turn_id=2,
            question=f"定时任务使用端口 {new_token}",
            answer=f"已更新定时任务端口为 {new_token}。",
            ts=base_ts + timedelta(minutes=30),
        )
        res = json.loads(
            handle_v3_topic_correct(
                {
                    "action": "correct_claim",
                    "topic_id": tid,
                    "claim_id": "c_prb_old",
                    "new_claim_text": f"定时任务使用端口 {new_token}",
                    "source_qa_id": qid_new,
                    "reason": "user_misstatement_correction",
                },
                effective_config=cfg,
                pool=pg_pool,
                runtime_context=True,
                embed_fn=emb_fn,
            )
        )
        assert res["success"] is True, res
        assert res["evidence_provenance"] == "explicit_source_qa"
        assert res["inherited_evidence_qa_ids"] == []
        assert has_pending_derived_rebuild(tmp_path) is not None

        # Verify sidecar recorded observer_note invalidation with canonical_qa_id IS NULL
        with pg_pool.lease() as lease, lease.connection.cursor() as cur:
            cur.execute(
                "SELECT derived_id, canonical_qa_id FROM public.derived_memory_invalidations "
                "WHERE derived_kind = 'observer_note' AND derived_id = %s",
                (str(note_id),),
            )
            inv_row = cur.fetchone()
            assert inv_row is not None and inv_row[1] is None

        # Historical rows and files remain physically intact
        assert old_token in (tmp_path / "identity_block.md").read_text(encoding="utf-8")
        assert old_token in (tmp_path / "situation_overview.md").read_text(encoding="utf-8")

        # Next-turn delivered context BEFORE rebuild must contain ZERO old_token
        core = V3Core.__new__(V3Core)
        core.config = cfg
        core._pg_pool = pg_pool
        core._pg = PgEmbedStore(cfg, pool=pg_pool)
        core._identity_block = None
        core._identity_block_mtime = 0.0
        core._situation_overview = None
        core._situation_overview_mtime = 0.0
        core._e1_scheduler = None
        core._session_contexts = {}
        core._topic_recall = TopicRecall(emb_mod.safe_embed_cfg(cfg), pool=pg_pool)
        core.prefetch_to_context_block = lambda *a, **kw: ""

        assert core._compress_yin_to_identity() == ""
        assert core._read_situation_overview() == ""

        injector = MemoryInjector(core, strategy="identity_first")
        delivered_before = injector.build_context(f"定时任务端口 {old_token}", session_id="")
        assert old_token not in delivered_before

        rp_hits, _ = recall_pool(
            f"定时任务端口 {old_token}",
            pg=pg_pool,
            include_keyword=False,
            include_card_vector=False,
            include_message_vector=False,
            include_effective=False,
            include_topic=True,
            include_yin=True,
            include_notes=True,
            core=core,
            config=cfg,
            limit=10,
        )
        assert not any(old_token in (h.content or "") for h in rp_hits)

        with pg_pool.lease() as lease:
            yin_hits = search_yin(q_vec, keyword=old_token, pg=lease.connection, limit=5)
            assert not any(old_token in (h.get("content") or "") for h in yin_hits)

        obs_recall = observer_mod.recall_for_new_session(
            config=cfg, session_id=sess_id, pool=pg_pool
        )
        assert obs_recall is None or obs_recall.get("note") is None

        # On-demand E1 rebuild restores fresh identity/situation with new_token and ZERO old_token
        phase["rebuilt"] = True
        assert "E1 完成" in e1_mod.synthesize_yin(cfg, pool=pg_pool)
        assert has_pending_derived_rebuild(tmp_path) is None
        delivered_after = injector.build_context(f"定时任务端口 {new_token}", session_id="")
        assert new_token in delivered_after
        assert old_token not in delivered_after
    finally:
        with pg_pool.lease() as lease, rev.transaction(lease.connection) as cur:
            cur.execute("DELETE FROM public.derived_memory_invalidations WHERE derived_id = ANY(%s)", ([str(note_id or ""), tid],))
            cur.execute("DELETE FROM public.yin_topic_revisions WHERE topic_id = %s", (tid,))
            cur.execute("DELETE FROM public.topic_claim_evidence WHERE topic_id = %s", (tid,))
            cur.execute("DELETE FROM public.topic_claims WHERE topic_id = %s", (tid,))
            cur.execute("DELETE FROM public.topics WHERE topic_id = %s", (tid,))
            if note_id is not None:
                cur.execute("DELETE FROM public.observation_notes WHERE id = %s", (note_id,))
            if yin_para_id is not None:
                cur.execute("DELETE FROM public.yin_paragraphs WHERE id = %s", (yin_para_id,))
            cur.execute(
                "DELETE FROM public.yin_paragraphs WHERE content LIKE %s OR content LIKE %s",
                (f"%{old_token}%", f"%{new_token}%"),
            )
            qa_cleanup_ids = [qid] + ([qid_new] if qid_new is not None else [])
            cur.execute("DELETE FROM public.qa_pairs WHERE id = ANY(%s)", (qa_cleanup_ids,))
