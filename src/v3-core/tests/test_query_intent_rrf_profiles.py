# -*- coding: utf-8 -*-
"""Unit, diagnostic (exp1_lane_weights), and trace tests for query-intent RRF weight profiles."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import patch

import pytest

from v3core.query_intent import (
    DEFAULT_RRF_WEIGHT_PROFILES,
    INTENT_GENERAL,
    INTENT_IDENTIFIER_EXACT,
    INTENT_TEMPORAL,
    MAX_RRF_LANE_WEIGHT,
    MIN_RRF_LANE_WEIGHT,
    RrfWeightProfile,
    classify_query_intent,
    has_exact_identifier_signal,
    resolve_rrf_weight_profile,
)
from v3core.recall_pool import (
    K,
    RecallHit,
    RecallRunState,
    _apply_suppression_rrf_and_freshness,
)
from v3core.recall_v2.contracts import (
    ALL_LANES,
    CanonicalAlgorithmSnapshot,
    LanePlan,
    QueryContext,
    QueryPlan,
)
from v3core.recall_v2.engine import LegacySink
from v3core.recall_v2.trace import RecallTrace


def _make_hit(
    source_id: str,
    *,
    kind: str = "card",
    content: str = "",
    rrf_score: float = 0.0,
    cosine: float = 0.0,
    created_at: str = "",
) -> RecallHit:
    return RecallHit(
        source_id=source_id,
        title=source_id,
        content_preview=content[:80],
        kind=kind,
        content=content,
        rrf_score=rrf_score,
        cosine=cosine,
        created_at=created_at,
    )


def _make_state(
    *,
    query: str,
    hits: dict[str, RecallHit],
    kw_ids: set[str] | None = None,
    vec_ids: set[str] | None = None,
    topic_ids: set[str] | None = None,
    config: Any = None,
    trace: Any = None,
    half_life: int = 30,
) -> RecallRunState:
    return RecallRunState(
        query=query,
        original_query=query,
        query_terms=[],
        card_index=None,
        pg=None,
        q_emb=None,
        q_emb_future=None,
        config=config,
        core=None,
        read_context=None,
        explicit_reader=None,
        scoped=False,
        deadline=None,
        pg_pool=None,
        use_combined_qa=False,
        half_life=half_life,
        include_keyword=True,
        include_card_vector=True,
        include_message_vector=False,
        include_effective=False,
        include_topic=True,
        include_yin=False,
        include_notes=False,
        rerank_top_n=0,
        rerank_cfg=None,
        limit=10,
        pg_was_connected=False,
        outer_admitted=False,
        injection_passages=None,
        trace=trace,
        meta=None,
        timings=None,
        hits=hits,
        kw_ids=set(kw_ids or ()),
        vec_ids=set(vec_ids or ()),
        topic_ids=set(topic_ids or ()),
    )


def _make_trace_sink(query: str) -> tuple[RecallTrace, LegacySink]:
    ctx = QueryContext(
        query_id="q-test",
        query_text=query,
        deadline_monotonic=1e9,
        budget_ms=1000,
        limit=10,
        max_chars=4000,
    )
    plan = QueryPlan(
        query_id=ctx.query_id,
        lanes=tuple(
            LanePlan(
                name=n,
                enabled=True,
                deadline_monotonic=ctx.deadline_monotonic,
                budget_ms=1000,
                candidate_limit=20,
            )
            for n in ALL_LANES
        ),
        deadline_monotonic=ctx.deadline_monotonic,
        budget_ms=ctx.budget_ms,
        rerank_enabled=False,
        rerank_limit=10,
        final_limit=10,
        max_chars=4000,
        algorithm=CanonicalAlgorithmSnapshot(),
    )
    trace = RecallTrace(query_context=ctx, query_plan=plan)
    return trace, LegacySink(trace)


# ===========================================================================
# 1. Deterministic query-intent classification
# ===========================================================================


class TestQueryIntentClassifier:
    @pytest.mark.parametrize(
        "query,expected_signal",
        [
            ("Where is parse_user_token implemented?", "snake_case"),
            ("Explain _internal_cache_reset behavior", "snake_case"),
            ("请问parse_user_token的作用是什么？", "snake_case"),
            ("Find HttpConnectionPool timeout handling", "camel_case"),
            ("how does getUserProfile normalize emails", "camel_case"),
            ("What does --max-retries control?", "cli_flag"),
            ("Run command with --output=json", "cli_flag"),
            ("Why is -v enabled in verbose mode?", "cli_flag"),
            ("Check MAX_RETRY_COUNT setting", "env_var"),
            ("What is $DATABASE_URL pointing to?", "env_var"),
            ("Open src/pkg/worker.py to inspect retries", "slashed_path"),
            ("Inspect /etc/service/config.yaml", "slashed_path"),
            ("Check ./scripts/run.sh permissions", "slashed_path"),
            ("Look up pkg.module.handler behavior", "dotted_path"),
            ("Read worker.py for queue limits", "dotted_path"),
            ("Inspect std::vector allocator notes", "scoped_symbol"),
            ("Set timeout=30 in client options", "kv_assignment"),
            ('Find the exact phrase "blue umbrella" in notes', "quoted_literal"),
            ("Locate 'exact verbatim token' in archive", "quoted_literal"),
            ("What does `flush_buffer` return?", "backtick_literal"),
            ("中文查询 `config.toml` 默认值是什么？", "backtick_literal"),
        ],
    )
    def test_identifier_exact_structural_signals(
        self, query: str, expected_signal: str
    ) -> None:
        res = classify_query_intent(query)
        assert res.profile == INTENT_IDENTIFIER_EXACT
        assert expected_signal in res.matched_signals
        # Deterministic across repeated calls
        assert classify_query_intent(query) == res

    @pytest.mark.parametrize(
        "query,expected_mode",
        [
            ("What is the latest decision on caching?", "latest"),
            ("目前最新的部署方案是什么？", "latest"),
            ("Why did we abandon the queue?", "historical"),
            ("以前为什么选择了这个方案？", "historical"),
            ("What did we discuss yesterday?", "time_range"),
            ("What happened in March 2026?", "time_range"),
            ("2025年3月我们讨论了什么？", "time_range"),
            ("Summarize updates from last week", "time_range"),
        ],
    )
    def test_temporal_queries(self, query: str, expected_mode: str) -> None:
        res = classify_query_intent(query)
        assert res.profile == INTENT_TEMPORAL
        assert res.temporal_intent.mode == expected_mode
        assert res.matched_signals == (f"temporal:{expected_mode}",)

    @pytest.mark.parametrize(
        "query",
        [
            "",
            "   ",
            "What are the main design principles of the memory system?",
            "什么是记忆系统的核心设计思路？",
            "don't forget what's important for the user's workflow",
            "Python 3.12 performance notes with 0.85 threshold",
            "Compare read/write and CN/EN support and/or yes/no flags",
            "Explain SQL and HTTP API caching tradeoffs",
            "determinismprobe anchorword",
        ],
    )
    def test_general_queries_and_false_positive_guards(self, query: str) -> None:
        res = classify_query_intent(query)
        assert res.profile == INTENT_GENERAL
        assert has_exact_identifier_signal(query) == ()

    def test_identifier_exact_takes_precedence_over_temporal_while_preserving_temporal_mode(
        self,
    ) -> None:
        query = "What changed in worker_pool.py last week?"
        res = classify_query_intent(query)
        assert res.profile == INTENT_IDENTIFIER_EXACT
        assert res.temporal_intent.mode == "time_range"


# ===========================================================================
# 2. Config overrides & strict numeric bounds
# ===========================================================================


class TestRrfWeightProfileConfig:
    def test_defaults_preserve_general_baseline_and_profile_invariants(self) -> None:
        gen = resolve_rrf_weight_profile(INTENT_GENERAL)
        assert gen.as_tuple() == (0.5, 1.0, 1.0, 1.0, 2.0)

        ident = resolve_rrf_weight_profile(INTENT_IDENTIFIER_EXACT)
        assert ident.kw > ident.topic
        assert ident.qa_kw > ident.topic

        temp = resolve_rrf_weight_profile(INTENT_TEMPORAL)
        assert temp.qa_kw >= temp.topic
        assert temp.qa_vec >= temp.topic
        assert temp.vec >= temp.topic

        for prof in DEFAULT_RRF_WEIGHT_PROFILES.values():
            for w in prof.as_tuple():
                assert MIN_RRF_LANE_WEIGHT <= w <= MAX_RRF_LANE_WEIGHT

    def test_valid_dict_and_tuple_overrides(self) -> None:
        cfg_dict = {
            "recall": {
                "rrf_weight_profiles": {
                    "identifier_exact": {"kw": 2.5, "topic": 0.8},
                    "temporal": (0.7, 1.5, 1.6, 1.3, 1.1),
                }
            }
        }
        ident = resolve_rrf_weight_profile(INTENT_IDENTIFIER_EXACT, cfg_dict)
        assert ident.kw == 2.5
        assert ident.topic == 0.8
        # Unspecified keys inherit defaults
        assert ident.qa_kw == DEFAULT_RRF_WEIGHT_PROFILES[INTENT_IDENTIFIER_EXACT].qa_kw

        temp = resolve_rrf_weight_profile(INTENT_TEMPORAL, cfg_dict)
        assert temp == RrfWeightProfile(0.7, 1.5, 1.6, 1.3, 1.1)

    @pytest.mark.parametrize(
        "bad_override",
        [
            {"kw": 0.0},
            {"kw": -0.5},
            {"kw": MAX_RRF_LANE_WEIGHT + 0.01},
            {"kw": float("nan")},
            {"kw": float("inf")},
            {"kw": True},
            {"kw": "2.0"},
            (1.0, 1.0, 1.0),  # wrong length
            (1.0, 1.0, 1.0, 1.0, False),  # bool in tuple
            "not-a-profile",
            12345,
        ],
    )
    def test_invalid_overrides_fall_back_safely_to_defaults(
        self, bad_override: Any
    ) -> None:
        cfg = {"recall": {"rrf_weight_profiles": {"identifier_exact": bad_override}}}
        resolved = resolve_rrf_weight_profile(INTENT_IDENTIFIER_EXACT, cfg)
        assert resolved == DEFAULT_RRF_WEIGHT_PROFILES[INTENT_IDENTIFIER_EXACT]

    def test_unknown_profile_falls_back_to_general(self) -> None:
        assert resolve_rrf_weight_profile("nonexistent_profile") == DEFAULT_RRF_WEIGHT_PROFILES[INTENT_GENERAL]


# ===========================================================================
# 3. Diagnostic suite: exp1_lane_weights (Hit@1 = 1.0 across all 5 cases)
# ===========================================================================


class TestExp1LaneWeightsDiagnostics:
    """Controlled 5-case diagnostic reproducing round-2 exp1_lane_weights.

    Each case pits an exact keyword/QA-keyword rank-1 match against a rank-1
    topic distractor. Static baseline weights (0.5/1.0 vs topic 2.0) score
    Hit@1 = 0.0 (0/5); query-intent profiles achieve Hit@1 = 1.0 (5/5).
    """

    CASES = (
        ("snake_case_card", "Where is parse_user_token defined?", "card", "card_exact_1"),
        ("camel_case_qa", "How does HttpConnectionPool handle timeouts?", "qa", "qa_exact_2"),
        ("cli_flag_card", "What does --max-retries control?", "card", "card_exact_3"),
        ("env_path_card", "Check src/pkg/worker.py and MAX_RETRY_COUNT", "card", "card_exact_4"),
        ("quoted_verbatim_qa", 'Find the exact note "blue umbrella" in memory', "qa", "qa_exact_5"),
    )

    def _run_case(
        self, query: str, target_kind: str, target_sid: str, *, config: Any = None
    ) -> list[RecallHit]:
        hits = {
            target_sid: _make_hit(
                target_sid,
                kind=target_kind,
                content=f"exact match for {query}",
                rrf_score=2.0,
                cosine=0.0,
            ),
            "topic_distractor": _make_hit(
                "topic_distractor",
                kind="topic",
                content="broad thematic topic summary",
                rrf_score=0.0,
                cosine=0.82,
            ),
        }
        state = _make_state(
            query=query,
            hits=hits,
            kw_ids={target_sid},
            topic_ids={"topic_distractor"},
            config=config,
        )
        assert _apply_suppression_rrf_and_freshness(state) is True
        return state.scored

    def test_exp1_lane_weights_reaches_hit_at_1_perfect_score(self) -> None:
        baseline_cfg = {
            "recall": {
                "rrf_weight_profiles": {
                    "identifier_exact": (0.5, 1.0, 1.0, 1.0, 2.0),
                }
            }
        }
        baseline_hits = 0
        profile_hits = 0
        for _name, query, kind, target_sid in self.CASES:
            base_ranked = self._run_case(query, kind, target_sid, config=baseline_cfg)
            if base_ranked[0].source_id == target_sid:
                baseline_hits += 1

            mod_ranked = self._run_case(query, kind, target_sid)
            assert mod_ranked[0].source_id == target_sid, (
                f"{_name}: expected {target_sid} at rank 1, got {mod_ranked[0].source_id}"
            )
            profile_hits += 1

        assert baseline_hits == 0, "Static baseline weights should miss rank 1 on all 5 cases"
        assert profile_hits == 5, "Intent-modulated profiles must achieve Hit@1 = 1.0 (5/5)"

    def test_temporal_profile_surfaces_recent_qa_over_stale_topic(self) -> None:
        now = datetime.now(timezone.utc)
        fresh_ts = (now - timedelta(days=1)).isoformat()
        stale_ts = (now - timedelta(days=90)).isoformat()
        hits = {
            "qa_recent": _make_hit(
                "qa_recent",
                kind="qa",
                content="latest decision recorded yesterday",
                rrf_score=1.5,
                cosine=0.75,
                created_at=fresh_ts,
            ),
            "topic_stale": _make_hit(
                "topic_stale",
                kind="topic",
                content="old broad topic summary",
                rrf_score=0.0,
                cosine=0.80,
                created_at=stale_ts,
            ),
        }
        state = _make_state(
            query="What is the latest decision on deployment?",
            hits=hits,
            vec_ids={"qa_recent"},
            topic_ids={"topic_stale"},
        )
        assert _apply_suppression_rrf_and_freshness(state) is True
        assert state.scored[0].source_id == "qa_recent"

    def test_general_profile_preserves_exact_baseline_weights(self) -> None:
        hits = {
            "card_kw": _make_hit("card_kw", kind="card", content="a", rrf_score=2.0),
            "topic_sem": _make_hit("topic_sem", kind="topic", content="b", cosine=0.8),
        }
        state = _make_state(
            query="What are the core design principles of this system?",
            hits=hits,
            kw_ids={"card_kw"},
            topic_ids={"topic_sem"},
        )
        assert _apply_suppression_rrf_and_freshness(state) is True
        assert state.scored[0].source_id == "topic_sem"
        assert state.scored[0].rrf_score == pytest.approx(round(2.0 / (K + 1), 6))
        assert state.scored[1].rrf_score == pytest.approx(round(0.5 / (K + 1), 6))


# ===========================================================================
# 4. Trace observability & single temporal classification reuse
# ===========================================================================


class TestTraceObservabilityAndReuse:
    def test_trace_records_intent_profile_weights_and_exact_rrf_contributions_without_mutating_scores(
        self,
    ) -> None:
        query = "Inspect parse_user_token behavior"
        expected = DEFAULT_RRF_WEIGHT_PROFILES[INTENT_IDENTIFIER_EXACT]

        def _build_hits() -> dict[str, RecallHit]:
            return {
                "card_1": _make_hit("card_1", kind="card", content="c", rrf_score=1.5),
                "qa_1": _make_hit("qa_1", kind="qa", content="q", rrf_score=2.0, cosine=0.7),
                "topic_1": _make_hit("topic_1", kind="topic", content="t", cosine=0.8),
            }

        # Run without trace
        s_no_trace = _make_state(
            query=query,
            hits=_build_hits(),
            kw_ids={"card_1", "qa_1"},
            vec_ids={"qa_1"},
            topic_ids={"topic_1"},
            trace=None,
        )
        assert _apply_suppression_rrf_and_freshness(s_no_trace) is True

        # Run with trace
        trace, sink = _make_trace_sink(query)
        s_with_trace = _make_state(
            query=query,
            hits=_build_hits(),
            kw_ids={"card_1", "qa_1"},
            vec_ids={"qa_1"},
            topic_ids={"topic_1"},
            trace=sink,
        )
        assert _apply_suppression_rrf_and_freshness(s_with_trace) is True

        # Trace must not mutate candidate scores or ordering
        assert [(h.source_id, h.rrf_score) for h in s_with_trace.scored] == [
            (h.source_id, h.rrf_score) for h in s_no_trace.scored
        ]

        # Trace metadata records active profile and effective weights
        assert trace.query_intent_profile == INTENT_IDENTIFIER_EXACT
        assert trace.rrf_lane_weights == expected.as_dict()
        assert trace.temporal_mode == "normal"

        d = trace.to_dict()
        assert d["query_intent_profile"] == INTENT_IDENTIFIER_EXACT
        assert d["rrf_lane_weights"] == expected.as_dict()

        # Per-candidate lane_evidence reflects modulated weights & exact rrf_contribution
        kw_ev = trace.candidate_snapshots["card_1"].lane_evidence_for("keyword", "keyword")
        assert kw_ev is not None
        assert kw_ev.intent_profile == INTENT_IDENTIFIER_EXACT
        assert kw_ev.weight == pytest.approx(expected.kw)
        assert kw_ev.rrf_contribution == pytest.approx(expected.kw / (K + 1))

        qa_kw_ev = trace.candidate_snapshots["qa_1"].lane_evidence_for("qa", "qa_keyword")
        assert qa_kw_ev is not None
        assert qa_kw_ev.weight == pytest.approx(expected.qa_kw)
        assert qa_kw_ev.rrf_contribution == pytest.approx(expected.qa_kw / (K + 1))

        qa_vec_ev = trace.candidate_snapshots["qa_1"].lane_evidence_for("qa", "qa_vector")
        assert qa_vec_ev is not None
        assert qa_vec_ev.weight == pytest.approx(expected.qa_vec)
        assert qa_vec_ev.rrf_contribution == pytest.approx(expected.qa_vec / (K + 1))

        topic_ev = trace.candidate_snapshots["topic_1"].lane_evidence_for("topic", "topic_vector")
        assert topic_ev is not None
        assert topic_ev.weight == pytest.approx(expected.topic)
        assert topic_ev.rrf_contribution == pytest.approx(expected.topic / (K + 1))

    def test_classify_temporal_intent_is_called_only_once_per_fusion(self) -> None:
        from v3core import query_intent as qi

        hits = {
            "qa_1": _make_hit(
                "qa_1",
                kind="qa",
                content="recent change",
                rrf_score=1.0,
                created_at="2026-01-01T00:00:00+00:00",
            ),
        }
        state = _make_state(
            query="What changed in worker_pool.py last week?",
            hits=hits,
            kw_ids={"qa_1"},
        )
        with patch.object(
            qi, "classify_temporal_intent", wraps=qi.classify_temporal_intent
        ) as spy:
            assert _apply_suppression_rrf_and_freshness(state) is True
            assert spy.call_count == 1

    def test_legacy_trace_stub_without_weight_kwargs_still_receives_lane_evidence(self) -> None:
        recorded: list[tuple[Any, ...]] = []

        class _LegacyStub:
            def lane_evidence(
                self,
                candidate_id: str,
                lane: str,
                present: bool = True,
                raw_rank: Any = None,
                raw_score: Any = None,
                rrf_contribution: Any = None,
                *,
                path: str | None = None,
            ) -> None:
                recorded.append((candidate_id, lane, path, rrf_contribution))

        hits = {"card_1": _make_hit("card_1", kind="card", content="c", rrf_score=1.0)}
        state = _make_state(
            query="Inspect parse_user_token",
            hits=hits,
            kw_ids={"card_1"},
            trace=_LegacyStub(),
        )
        assert _apply_suppression_rrf_and_freshness(state) is True
        assert len(recorded) == 1
        assert recorded[0][0] == "card_1"
        assert recorded[0][1] == "keyword"
        assert recorded[0][3] == pytest.approx(
            DEFAULT_RRF_WEIGHT_PROFILES[INTENT_IDENTIFIER_EXACT].kw / (K + 1)
        )
