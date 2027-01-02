# -*- coding: utf-8 -*-
"""Unit tests for unified bilingual/code tokenizer, deterministic redacted query
expansion, additive recall_pool expansion, and word-boundary claim recall.
"""
from __future__ import annotations

import contextlib
import logging
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from v3core import _expand_query as eq
from v3core import claim_recall as cr
from v3core import recall_pool as rp
from v3core import tokenizer as tok
from v3core.reliability.redaction import query_fingerprint


# ── 1. Code symbol normalization & compound/sub-token preservation ────────────


def test_code_symbols_strip_backticks_and_preserve_compounds_and_subtokens(monkeypatch):
    # Verify identically with jieba disabled and enabled.
    for jieba_flag in (False, True):
        monkeypatch.setattr(tok, "_jieba_available", jieba_flag)

        t_file = tok.tokenize("Fix Redis TTL in `recall_pool.py`")
        assert "recall_pool.py" in t_file
        assert "recall_pool" in t_file
        assert "recall" in t_file
        assert "pool" in t_file
        assert "py" in t_file
        assert all("`" not in x and "'" not in x and '"' not in x for x in t_file)

        t_path = tok.tokenize('Check "src/v3core/recall_pool.py" now')
        assert "src/v3core/recall_pool.py" in t_path
        assert "recall_pool.py" in t_path
        assert "v3core" in t_path
        assert "recall" in t_path
        assert "pool" in t_path

        t_dotted = tok.tokenize("Inspect `v3core.recall_pool`")
        assert "v3core.recall_pool" in t_dotted
        assert "v3core" in t_dotted
        assert "recall_pool" in t_dotted
        assert "recall" in t_dotted
        assert "pool" in t_dotted

        t_camel = tok.tokenize("Locate `getUserProfile` and HTTPSConnection")
        assert "getuserprofile" in t_camel
        assert "get" in t_camel
        assert "user" in t_camel
        assert "profile" in t_camel
        assert "httpsconnection" in t_camel
        assert "https" in t_camel
        assert "connection" in t_camel

        t_flag = tok.tokenize("Pass `--max-chars` or `--max-chars=500`")
        assert "--max-chars" in t_flag
        assert "max" in t_flag
        assert "chars" in t_flag
        assert "500" in t_flag
        assert all("`" not in x for x in t_flag)


def test_build_query_tokens_enforces_fixed_token_budget_and_determinism(monkeypatch):
    monkeypatch.setattr(tok, "_jieba_available", False)
    long_query = (
        "缓存部署方案 `src/v3core/recall_pool.py` `v3core.claim_recall` "
        "getUserProfile parseJSONResponse --max-chars --dry-run "
        "database_connection_pool_timeout_handler_v2"
    )
    first = tok.build_query_tokens(long_query)
    second = tok.build_query_tokens(long_query)
    assert first == second
    assert len(first) <= tok.MAX_QUERY_TOKENS
    assert len(first) > 0


# ── 2. CJK bigrams + trigrams fallback & jieba fast path ────────────────────


def test_cjk_2char_words_survive_fallback_and_jieba(monkeypatch):
    # Fallback mode (no jieba): emits 2-char bigrams alongside 3-char trigrams.
    monkeypatch.setattr(tok, "_jieba_available", False)
    fb_tokens = tok.build_query_tokens("缓存部署方案")
    assert "缓存" in fb_tokens
    assert "部署" in fb_tokens
    assert "方案" in fb_tokens
    assert "缓存部" in fb_tokens
    assert "部署方" in fb_tokens

    # 3-char CJK run also emits 2-char bigrams alongside the 3-char run.
    fb_3 = tok.build_query_tokens("数据库")
    assert "数据" in fb_3
    assert "据库" in fb_3
    assert "数据库" in fb_3

    # Jieba mode (when jieba is available): 2-char words survive cleanly.
    monkeypatch.setattr(tok, "_jieba_available", None)
    if tok._check_jieba():
        jb_tokens = tok.build_query_tokens("缓存部署方案")
        assert "缓存" in jb_tokens
        assert "部署" in jb_tokens
        assert "方案" in jb_tokens


def test_bilingual_stopword_filter_with_fail_open_fallback():
    assert tok.filter_stopwords(["where", "do", "i", "live", "now"]) == ["live"]
    assert tok.filter_stopwords(["请问", "的", "缓存", "是", "什么"]) == ["缓存"]
    # Fail-open when every token is a stopword.
    assert tok.filter_stopwords(["to", "be", "or", "not"]) == ["to", "be", "or", "not"]
    assert tok.filter_stopwords(["什么", "是", "的"]) == ["什么", "是", "的"]
    assert tok.build_query_tokens("to be or not") == ["to", "be", "or", "not"]


def test_salient_keyword_predicate_keeps_2char_cjk_and_drops_ascii_noise_and_stopwords():
    assert tok.is_salient_keyword_token("缓存") is True
    assert tok.is_salient_keyword_token("部署") is True
    assert tok.is_salient_keyword_token("缓存", min_ascii_len=4) is True
    assert tok.is_salient_keyword_token("redis") is True
    assert tok.is_salient_keyword_token("recall_pool.py") is True
    assert tok.is_salient_keyword_token("--max-chars") is True

    # Drops 1-2 char ASCII noise and stopwords (including 3-char English stopwords).
    assert tok.is_salient_keyword_token("i") is False
    assert tok.is_salient_keyword_token("in") is False
    assert tok.is_salient_keyword_token("ab") is False
    assert tok.is_salient_keyword_token("the") is False
    assert tok.is_salient_keyword_token("and") is False
    assert tok.is_salient_keyword_token("什么") is False
    assert tok.is_salient_keyword_token("的") is False
    # min_ascii_len=4 drops 3-char ASCII while keeping 2-char CJK.
    assert tok.is_salient_keyword_token("ttl", min_ascii_len=4) is False
    assert tok.is_salient_keyword_token("缓存", min_ascii_len=4) is True


# ── 3. Deterministic short-query expansion & redacted logging ───────────────


def test_expand_query_pg_sql_is_deterministic_and_redacts_logs(caplog):
    executed: list[tuple[str, tuple]] = []

    class _FakeCur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            executed.append((str(sql), tuple(params or ())))

        def fetchone(self):
            return ("Redis",)

    class _FakePool:
        @contextlib.contextmanager
        def lease(self, timeout=3, deadline=None):
            yield SimpleNamespace(connection=SimpleNamespace(cursor=lambda: _FakeCur()))

    with caplog.at_level(logging.INFO, logger="v3core._expand_query"):
        result = eq._maybe_expand_query("redis", pool=_FakePool())

    assert result == "Redis"
    assert len(executed) == 1
    sql, params = executed[0]
    assert "ORDER BY" in sql.upper()
    assert "LOWER(TITLE) = LOWER(%S)" in sql.upper()
    assert "LENGTH(TITLE) ASC" in sql.upper()
    assert params == ("%redis%", "redis", "redis%")

    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert "redis" not in log_text.lower()
    assert query_fingerprint("redis") in log_text
    assert query_fingerprint("Redis") in log_text


def test_expand_query_sqlite_deterministic_ranking_and_redaction(tmp_path: Path, monkeypatch, caplog):
    db_path = tmp_path / "v3_topic_full.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE topic_blocks (id INTEGER PRIMARY KEY, title TEXT)")
    # Insert substring match first, then longer prefix, then shorter prefix, then exact match last.
    conn.executemany(
        "INSERT INTO topic_blocks (title) VALUES (?)",
        [
            ("Production Redis Cluster Guide",),
            ("Redis Enterprise Deployment",),
            ("Redis Cache",),
            ("Redis",),
        ],
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr("v3core.config._resolve_data_dir", lambda: tmp_path)
    monkeypatch.setattr("v3core.config.resolve_config", lambda: None)

    with caplog.at_level(logging.INFO, logger="v3core._expand_query"):
        exact = eq._maybe_expand_query("redis", pool=None)
    assert exact == "Redis"

    # Without exact match, shorter prefix wins deterministically over longer prefix and substring.
    conn = sqlite3.connect(str(db_path))
    conn.execute("DELETE FROM topic_blocks WHERE title = 'Redis'")
    conn.commit()
    conn.close()

    prefix = eq._maybe_expand_query("redis", pool=None)
    assert prefix == "Redis Cache"

    # Verify raw query and title are never logged.
    log_text = "\n".join(r.getMessage() for r in caplog.records)
    assert "redis" not in log_text.lower()
    assert query_fingerprint("redis") in log_text
    assert query_fingerprint("Redis") in log_text


# ── 4. Additive short-query expansion in recall_pool.py ─────────────────────


def test_recall_pool_short_query_expansion_is_additive_and_preserves_original_query(monkeypatch, caplog):
    captured: dict[str, object] = {}

    def _capture_kw(state):
        captured["query"] = state.query
        captured["original_query"] = state.original_query
        captured["query_terms"] = list(state.query_terms)

    monkeypatch.setattr(rp, "_maybe_expand_query", lambda q, *a, **k: "Redis Cache TTL Strategy")
    monkeypatch.setattr(rp, "_collect_keyword_and_qa_lanes", _capture_kw)
    monkeypatch.setattr(rp, "_collect_vector_topic_yin_and_notes_lanes", lambda state: None)
    monkeypatch.setattr(rp, "_apply_suppression_rrf_and_freshness", lambda state: False)

    with caplog.at_level(logging.INFO, logger="v3core.recall_pool"):
        hits, _ = rp.recall_pool(
            "缓存",
            include_keyword=True,
            include_card_vector=False,
            include_message_vector=False,
            include_effective=False,
            include_topic=False,
            include_yin=False,
            include_notes=False,
            pg=None,
        )

    assert hits == []
    # Original query is preserved intact (not overwritten by expanded title).
    assert captured["query"] == "缓存"
    assert captured["original_query"] == "缓存"
    # Original query token comes first, followed by supplemental expansion tokens.
    q_terms = captured["query_terms"]
    assert isinstance(q_terms, list)
    assert q_terms[0] == "缓存"
    assert "redis" in q_terms
    assert "cache" in q_terms
    assert "ttl" in q_terms
    assert len(q_terms) <= tok.MAX_QUERY_TOKENS

    # Redacted expansion log still emits fingerprints only.
    rp_log = "\n".join(r.getMessage() for r in caplog.records)
    assert "缓存" not in rp_log
    assert "Redis" not in rp_log
    assert query_fingerprint("缓存") in rp_log
    assert query_fingerprint("Redis Cache TTL Strategy") in rp_log


def test_recall_pool_2char_cjk_topic_keyword_scoring(tmp_path: Path, monkeypatch):
    # SQLite fallback topic_blocks with a 2-char CJK hit vs a non-matching doc.
    db_path = tmp_path / "v3_topic_full.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE topic_blocks (id INTEGER PRIMARY KEY, title TEXT, summary TEXT, body TEXT)"
    )
    conn.executemany(
        "INSERT INTO topic_blocks (id, title, summary, body) VALUES (?, ?, ?, ?)",
        [
            (1, "缓存部署", "缓存配置说明", "Redis 缓存部署方案与 TTL 策略"),
            (2, "普通记录", "仅含缓存两字", "缓存"),
        ],
    )
    conn.commit()
    conn.close()

    monkeypatch.setattr("v3core.config._resolve_data_dir", lambda *a, **k: tmp_path)
    monkeypatch.setattr(rp, "_maybe_expand_query", lambda q, *a, **k: q)
    monkeypatch.setattr(rp, "_active_memory_reader_for", lambda *a, **k: None)

    hits, _ = rp.recall_pool(
        "缓存 部署",
        include_keyword=True,
        include_card_vector=False,
        include_message_vector=False,
        include_effective=False,
        include_topic=True,
        include_yin=False,
        include_notes=False,
        pg=None,
        limit=5,
    )

    assert len(hits) >= 2
    # Topic 1 matches both 2-char CJK words ("缓存" and "部署"), so it must outrank Topic 2 ("缓存" only).
    assert hits[0].source_id == "topic_1"
    assert hits[0].rrf_score > hits[1].rrf_score


# ── 5. Claim recall stopword filtering & ASCII word-boundary matching ───────


def test_select_relevant_claims_ignores_stopwords_and_uses_ascii_word_boundaries():
    claims = [
        {
            "claim_id": "c_unrelated",
            "topic_id": "t_1",
            "claim_text": "Initial indexing pipeline finished in wintertime",
            "kind": "fact",
            "status": "active",
            "effective_at": None,
            "updated_at": "2026-12-01T00:00:00+00:00",
            "evidence_qa_ids": [],
        },
        {
            "claim_id": "c_live",
            "topic_id": "t_1",
            "claim_text": "User currently live in Seattle",
            "kind": "fact",
            "status": "active",
            "effective_at": None,
            "updated_at": "2026-11-01T00:00:00+00:00",
            "evidence_qa_ids": [],
        },
        {
            "claim_id": "c_subword",
            "topic_id": "t_1",
            "claim_text": "Delivery driver delivered olive oil",
            "kind": "fact",
            "status": "active",
            "effective_at": None,
            "updated_at": "2026-12-02T00:00:00+00:00",
            "evidence_qa_ids": [],
        },
    ]

    # With default abstention floor (#239), zero-hit subword/unrelated claims are dropped.
    selected_default = cr.select_relevant_claims("Where do I live now?", claims, max_claims=3)
    assert [c["claim_id"] for c in selected_default] == ["c_live"]

    # With min_lex_score=0.0, verify "c_live" outranks "c_subword"/"c_unrelated" and both get zero lexical hit bonus.
    selected = cr.select_relevant_claims("Where do I live now?", claims, max_claims=3, min_lex_score=0.0)
    by_id = {c["claim_id"]: c for c in selected}
    assert selected[0]["claim_id"] == "c_live"
    assert by_id["c_live"]["relevance_score"] > by_id["c_subword"]["relevance_score"]
    assert by_id["c_subword"]["relevance_score"] == by_id["c_unrelated"]["relevance_score"]


def test_select_historical_superseded_claims_uses_word_boundaries_and_cjk_matching():
    claims = [
        {
            "claim_id": "h_subword",
            "topic_id": "t_1",
            "claim_text": "Delivered olive oil in winter",
            "supersede_reason": "Initial invoice updated",
            "status": "superseded",
            "superseded_at": "2026-12-02T00:00:00+00:00",
            "updated_at": "2026-12-02T00:00:00+00:00",
        },
        {
            "claim_id": "h_live",
            "topic_id": "t_1",
            "claim_text": "Previously live in Portland",
            "supersede_reason": "Relocated",
            "status": "superseded",
            "superseded_at": "2026-11-01T00:00:00+00:00",
            "updated_at": "2026-11-01T00:00:00+00:00",
        },
    ]

    selected = cr.select_historical_superseded_claims("Where did I live before?", claims, max_claims=2)
    assert [c["claim_id"] for c in selected] == ["h_live", "h_subword"]

    cjk_claims = [
        {
            "claim_id": "h_cjk_noise",
            "topic_id": "t_2",
            "claim_text": "每周五例行巡检任务",
            "supersede_reason": "调整频率",
            "status": "superseded",
            "superseded_at": "2026-12-02T00:00:00+00:00",
            "updated_at": "2026-12-02T00:00:00+00:00",
        },
        {
            "claim_id": "h_cjk_hit",
            "topic_id": "t_2",
            "claim_text": "旧版缓存部署方案使用单机 Redis",
            "supersede_reason": "升级为集群部署",
            "status": "superseded",
            "superseded_at": "2026-11-01T00:00:00+00:00",
            "updated_at": "2026-11-01T00:00:00+00:00",
        },
    ]
    selected_cjk = cr.select_historical_superseded_claims("之前的缓存部署方案是什么", cjk_claims, max_claims=2)
    assert selected_cjk[0]["claim_id"] == "h_cjk_hit"


def test_topic_v2_ranking_guard_demotes_boosted_superseded_qa_below_active_note():
    """Superseded QAs boosted by 2-char CJK exact_qa_boost must still sort below active notes."""
    from v3core.recall_pool import RecallHit
    from v3core.topic_v2 import apply_topic_v2_ranking_guard

    scored = [
        RecallHit(
            source_id="topic_tv2_q1",
            title="定时任务",
            content_preview="",
            content='<!-- topic_v2:{"v":2,"active_qas":[2],"superseded_qas":[1],"last_at":"2026-11-21T12:00:00+00:00"} -->\nEvent-Scheduler-V2',
            category="topic",
            tags=[],
            rrf_score=0.057117,
            kind="topic",
            created_at="2026-11-21T12:00:00+00:00",
        ),
        RecallHit(
            source_id="qa_1",
            title="old",
            content_preview="",
            content="早期暂定使用 Cron-Worker-V1",
            category="qa",
            tags=[],
            rrf_score=0.620984,
            kind="qa",
            created_at="2026-11-21T09:00:00+00:00",
        ),
        RecallHit(
            source_id="qa_2",
            title="new",
            content_preview="",
            content="全面升级为 Event-Scheduler-V2",
            category="qa",
            tags=[],
            rrf_score=0.620323,
            kind="qa",
            created_at="2026-11-21T12:00:00+00:00",
        ),
        RecallHit(
            source_id="note:v1",
            title="observation",
            content_preview="",
            content="定时任务架构升级为 Event-Scheduler-V2",
            category="note",
            tags=[],
            rrf_score=0.016393,
            kind="note",
            created_at="2026-11-21T12:05:00+00:00",
        ),
    ]

    info = apply_topic_v2_ranking_guard(scored, query="现在定时任务是用什么方案？")
    assert info["demoted_sids"] == ["qa_1"]

    scored.sort(key=lambda h: -h.rrf_score)
    ranked_ids = [h.source_id for h in scored]
    assert ranked_ids.index("qa_2") < ranked_ids.index("qa_1")
    assert ranked_ids.index("topic_tv2_q1") < ranked_ids.index("qa_1")
    assert ranked_ids.index("note:v1") < ranked_ids.index("qa_1")

