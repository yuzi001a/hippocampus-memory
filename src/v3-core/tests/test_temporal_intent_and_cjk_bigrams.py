"""Standalone unit tests for temporal_intent, shared CJK bigrams, and recall facade contracts.

Zero database dependencies required.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from v3core import claim_recall, recall_pool, temporal_intent, topic_recall
from v3core.temporal_intent import (
    TemporalIntent,
    _claim_sort_dt,
    _month_bounds,
    _parse_iso_dt,
    classify_temporal_intent,
)
from v3core.tokenizer import cjk_bigrams


# ── Standalone temporal_intent tests ─────────────────────────────────────────


class TestTemporalIntentClassifier:
    REF_NOW = datetime(2026, 4, 15, 12, 0, 0, tzinfo=timezone.utc)

    def test_normal_mode_for_empty_and_generic_queries(self):
        assert classify_temporal_intent("", now=self.REF_NOW) == TemporalIntent(mode="normal")
        assert classify_temporal_intent("   ", now=self.REF_NOW) == TemporalIntent(mode="normal")
        res_en = classify_temporal_intent("how does pgvector cosine search work?", now=self.REF_NOW)
        assert res_en.mode == "normal"
        assert res_en.from_ts is None
        assert res_en.to_ts is None

        res_zh = classify_temporal_intent("PostgreSQL 索引怎么优化", now=self.REF_NOW)
        assert res_zh.mode == "normal"

    @pytest.mark.parametrize(
        "query",
        [
            "目前用什么向量数据库",
            "最新的架构决定是什么",
            "现在采用哪个模型",
            "what do we use now for embeddings?",
            "current status of deployment",
            "latest decision on cache strategy",
        ],
    )
    def test_latest_mode_cues(self, query: str):
        res = classify_temporal_intent(query, now=self.REF_NOW)
        assert res.mode == "latest"
        assert res.from_ts is None
        assert res.to_ts is None
        assert len(res.matched_cues) >= 1

    @pytest.mark.parametrize(
        "query",
        [
            "以前为什么放弃了 Redis",
            "旧方案是什么",
            "历史演变过程",
            "why did we drop SQLite?",
            "what was the old architecture?",
            "historical reasons for migration",
        ],
    )
    def test_historical_mode_cues(self, query: str):
        res = classify_temporal_intent(query, now=self.REF_NOW)
        assert res.mode == "historical"
        assert res.from_ts is None
        assert res.to_ts is None
        assert len(res.matched_cues) >= 1

    def test_time_range_explicit_dates_and_range(self):
        single = classify_temporal_intent("2026-03-10 发生了什么", now=self.REF_NOW)
        assert single.mode == "time_range"
        assert single.from_ts == "2026-03-10T00:00:00+00:00"
        assert single.to_ts == "2026-03-10T23:59:59+00:00"

        span = classify_temporal_intent(
            "changes between 2026-01-05 and 2026-01-20", now=self.REF_NOW
        )
        assert span.mode == "time_range"
        assert span.from_ts == "2026-01-05T00:00:00+00:00"
        assert span.to_ts == "2026-01-20T23:59:59+00:00"

    def test_time_range_explicit_year_month_and_english_month_year(self):
        ym_zh = classify_temporal_intent("2025年3月以前为什么放弃了 Redis?", now=self.REF_NOW)
        assert ym_zh.mode == "time_range"
        assert ym_zh.from_ts == "2025-03-01T00:00:00+00:00"
        assert ym_zh.to_ts == "2025-03-31T23:59:59+00:00"

        ym_iso = classify_temporal_intent("metrics in 2026-02", now=self.REF_NOW)
        assert ym_iso.mode == "time_range"
        assert ym_iso.from_ts == "2026-02-01T00:00:00+00:00"
        assert ym_iso.to_ts == "2026-02-28T23:59:59+00:00"

        en_my = classify_temporal_intent("decisions in March 2026", now=self.REF_NOW)
        assert en_my.mode == "time_range"
        assert en_my.from_ts == "2026-03-01T00:00:00+00:00"
        assert en_my.to_ts == "2026-03-31T23:59:59+00:00"

        en_ym = classify_temporal_intent("2026 Feb summary", now=self.REF_NOW)
        assert en_ym.mode == "time_range"
        assert en_ym.from_ts == "2026-02-01T00:00:00+00:00"
        assert en_ym.to_ts == "2026-02-28T23:59:59+00:00"

    def test_time_range_relative_cues(self):
        yday = classify_temporal_intent("昨天聊了什么", now=self.REF_NOW)
        assert yday.mode == "time_range"
        assert yday.from_ts == "2026-04-14T00:00:00+00:00"
        assert yday.to_ts == "2026-04-14T23:59:59+00:00"

        recent = classify_temporal_intent("last 7 days errors", now=self.REF_NOW)
        assert recent.mode == "time_range"
        assert recent.from_ts == "2026-04-08T12:00:00+00:00"
        assert recent.to_ts == "2026-04-15T12:00:00+00:00"

        last_mo = classify_temporal_intent("上个月的决定", now=self.REF_NOW)
        assert last_mo.mode == "time_range"
        assert last_mo.from_ts == "2026-03-01T00:00:00+00:00"
        assert last_mo.to_ts == "2026-03-31T23:59:59+00:00"

        this_mo = classify_temporal_intent("this month updates", now=self.REF_NOW)
        assert this_mo.mode == "time_range"
        assert this_mo.from_ts == "2026-04-01T00:00:00+00:00"
        assert this_mo.to_ts == "2026-04-30T23:59:59+00:00"

        last_wk = classify_temporal_intent("last week notes", now=self.REF_NOW)
        assert last_wk.mode == "time_range"
        assert last_wk.from_ts == "2026-04-08T12:00:00+00:00"

        last_yr = classify_temporal_intent("去年的计划", now=self.REF_NOW)
        assert last_yr.mode == "time_range"
        assert last_yr.from_ts == "2025-01-01T00:00:00+00:00"
        assert last_yr.to_ts == "2025-12-31T23:59:59+00:00"

        en_mo = classify_temporal_intent("what happened in November", now=self.REF_NOW)
        assert en_mo.mode == "time_range"
        assert en_mo.from_ts == "2025-11-01T00:00:00+00:00"

        zh_mo = classify_temporal_intent("3月份的发布", now=self.REF_NOW)
        assert zh_mo.mode == "time_range"
        assert zh_mo.from_ts == "2026-03-01T00:00:00+00:00"

    def test_temporal_helpers_and_claim_recall_reexports(self):
        assert _month_bounds(2024, 2) == (
            "2024-02-01T00:00:00+00:00",
            "2024-02-29T23:59:59+00:00",
        )
        assert _month_bounds(1999, 1) is None
        assert _month_bounds(2026, 13) is None

        assert _parse_iso_dt("2026-04-15T12:00:00Z") == self.REF_NOW
        assert _parse_iso_dt("not-a-date") is None
        assert _parse_iso_dt(None) is None

        dt = _claim_sort_dt({"effective_at": None, "updated_at": "2026-04-15T12:00:00Z"}, "effective_at", "updated_at")
        assert dt == self.REF_NOW
        assert _claim_sort_dt({}, "effective_at") == datetime(1970, 1, 1, tzinfo=timezone.utc)

        # Re-export identity check on claim_recall facade
        assert claim_recall.TemporalIntent is temporal_intent.TemporalIntent
        assert claim_recall.classify_temporal_intent is temporal_intent.classify_temporal_intent


# ── Shared CJK bigram helper tests ───────────────────────────────────────────


class TestSharedCjkBigrams:
    def test_empty_and_ascii_only(self):
        for text in ("", "   ", "hello world 123"):
            assert cjk_bigrams(text) == []
            assert cjk_bigrams(text, include_single_char=False) == []
            assert recall_pool._cjk_bigrams(text) == []
            assert claim_recall._cjk_bigrams(text) == set()

        assert recall_pool._cjk_bigrams(None) == []
        assert claim_recall._cjk_bigrams(None) == set()  # type: ignore[arg-type]

    def test_single_character_cjk_runs(self):
        # recall_pool preserves 1-char CJK runs in deduplicated list order
        assert cjk_bigrams("我", include_single_char=True) == ["我"]
        assert recall_pool._cjk_bigrams("我") == ["我"]
        assert recall_pool._cjk_bigrams("a中b文c中") == ["中", "文"]

        # claim_recall omits 1-char CJK runs and returns a set
        assert cjk_bigrams("我", include_single_char=False) == []
        assert claim_recall._cjk_bigrams("我") == set()
        assert claim_recall._cjk_bigrams("a中b文c中") == set()

    def test_multi_character_cjk_runs_and_dedup(self):
        text = "数据库和数据库索引"
        expected_list = ["数据", "据库", "库和", "和数", "库索", "索引"]
        assert cjk_bigrams(text, include_single_char=True) == expected_list
        assert cjk_bigrams(text, include_single_char=False) == expected_list
        assert recall_pool._cjk_bigrams(text) == expected_list
        assert isinstance(recall_pool._cjk_bigrams(text), list)
        assert claim_recall._cjk_bigrams(text) == set(expected_list)
        assert isinstance(claim_recall._cjk_bigrams(text), set)

    def test_mixed_single_and_multi_char_runs(self):
        text = "a我b数据库c我"
        assert recall_pool._cjk_bigrams(text) == ["我", "数据", "据库"]
        assert claim_recall._cjk_bigrams(text) == {"数据", "据库"}


# ── Facade contract tests ────────────────────────────────────────────────────


def test_topic_recall_facade_exports_and_methods():
    required_exports = [
        "TopicRecall",
        "resolve_topic_recall",
        "hierarchical_recall",
        "MATCH_THRESHOLD",
        "TOPIC_META_NAME",
        "TOPIC_MATRIX_NAME",
        "CANDIDATE_PROJECTION_VERSION",
        "_get_pg_conn",
        "DB_PATH",
        "_LOAD_LOCK",
    ]
    for name in required_exports:
        assert hasattr(topic_recall, name), f"Missing export on v3core.topic_recall: {name}"

    expected_methods = [
        "__init__",
        "pool",
        "lease",
        "_ensure_loaded",
        "_try_load_npz_cache",
        "_save_npz_cache",
        "_normalize_updated_at",
        "_build_watermark",
        "_pg_active_watermark",
        "_pg_count_active",
        "_load_edges_for_pg",
        "_load_from_source",
        "_build_matrix",
        "_read_suppressed_topic_ids",
        "match",
        "enrich_matches_with_claims",
        "get_related_topics",
        "_find_topic",
        "format_context",
        "_format_single_topic",
        "hierarchical_recall",
        "_read_invalidated_qa_ids",
        "chain_recall",
    ]
    for method in expected_methods:
        assert hasattr(topic_recall.TopicRecall, method), (
            f"Missing TopicRecall method: {method}"
        )
