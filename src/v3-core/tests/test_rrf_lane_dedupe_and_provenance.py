# -*- coding: utf-8 -*-
"""Regression tests for RRF lane deduplication, LegacySink multi-lane
provenance tuples, and LANE_QA enablement in build_effective_query_plan.
"""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from v3core import recall_pool as rp  # noqa: E402
from v3core.memory_scope import ReadContext  # noqa: E402
from v3core.recall_v2 import (  # noqa: E402
    LANE_EXPLICIT,
    LANE_KEYWORD,
    LANE_QA,
    LANE_TOPIC,
    LANE_VECTOR,
    build_default_query_plan,
    build_effective_query_plan,
)
from v3core.recall_v2.adapters import build_query_context  # noqa: E402
from v3core.recall_v2.engine import LegacySink  # noqa: E402
from v3core.recall_v2.trace import RecallTrace  # noqa: E402
from v3core.topic_recall import MATCH_THRESHOLD as TOPIC_MATCH_THRESHOLD  # noqa: E402
from v3core.types import RecallHit  # noqa: E402


class _StubTopicRecall:
    """In-memory topic matcher returning pre-configured (cosine, topic_dict) pairs."""

    def __init__(self, matches: list[tuple[float, dict[str, Any]]]) -> None:
        self._matches = matches

    def match(
        self,
        query: str,
        threshold: float = 0.0,
        top_k: int = 10,
        **kwargs: Any,
    ) -> list[tuple[float, dict[str, Any]]]:
        filtered = [(sim, t) for sim, t in self._matches if float(sim) >= threshold]
        filtered.sort(key=lambda item: -float(item[0]))
        return filtered[:top_k]


class _CoreWithTopicRecall:
    def __init__(self, tr: _StubTopicRecall) -> None:
        self._topic_recall = tr


class _DummyCursor:
    def execute(self, sql: str, params: Any = None) -> None:
        return None

    def fetchall(self) -> list[tuple]:
        return []

    def fetchone(self) -> tuple:
        return (0,)

    def __enter__(self) -> "_DummyCursor":
        return self

    def __exit__(self, *a: Any) -> None:
        return None


class _DummyConn:
    def cursor(self) -> _DummyCursor:
        return _DummyCursor()


class _DummyPg:
    def is_connected(self) -> bool:
        return True


def _base_config(rrf_k: int = 60) -> dict[str, Any]:
    return {
        "prefetch": {
            "rrf_k": rrf_k,
        },
        "recall": {
            "vector_top_mult": 3,
        },
        "time_decay": {
            "half_life_days": 30,
        },
    }


class TestRRFLaneDeduplication:
    def test_topic_vector_rrf_scores_once_at_2x_not_3x(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A topic match above TOPIC_MATCH_THRESHOLD with both include_card_vector
        and include_topic enabled must score only in topic_rank (2.0 / (K + 1)),
        NOT in both vec_rank and topic_rank (3.0 / (K + 1)).
        """
        monkeypatch.setattr(rp, "_maybe_expand_query", lambda *a, **k: a[0] if a else "")
        monkeypatch.setattr(rp, "_active_memory_reader_for", lambda *a, **k: None)

        tr = _StubTopicRecall([
            (0.90, {"id": "t_high", "title": "High Topic", "body": "High topic body"}),
        ])
        ctx = build_query_context("topic query", limit=5, max_chars=4000, deadline=None)
        trace = RecallTrace(query_context=ctx, query_plan=build_default_query_plan(ctx))
        sink = LegacySink(trace)

        hits, _ = rp.recall_pool(
            "topic query",
            card_index={},
            pg=None,
            q_emb=[1.0, 0.0, 0.0, 0.0],
            include_keyword=False,
            include_card_vector=True,
            include_message_vector=False,
            include_effective=False,
            include_topic=True,
            include_yin=False,
            include_notes=False,
            rerank_top_n=None,
            limit=5,
            config=_base_config(rrf_k=60),
            core=_CoreWithTopicRecall(tr),
            trace=sink,
        )

        assert [h.source_id for h in hits] == ["topic_t_high"]
        expected_2x = round(2.0 / (60 + 1), 6)
        unexpected_3x = round(3.0 / (60 + 1), 6)
        assert hits[0].rrf_score == pytest.approx(expected_2x, abs=1e-6)
        assert hits[0].rrf_score != pytest.approx(unexpected_3x, abs=1e-6)

    def test_mid_cosine_topic_and_include_topic_false_preserve_1x_vec_weight(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mid-cosine topics in [0.4, TOPIC_MATCH_THRESHOLD) and topic hits when
        include_topic=False are not in topic_ids, so they must remain in vec_rank
        and score at VEC_RRF_WEIGHT (1.0 / (K + rank)).
        """
        monkeypatch.setattr(rp, "_maybe_expand_query", lambda *a, **k: a[0] if a else "")
        monkeypatch.setattr(rp, "_active_memory_reader_for", lambda *a, **k: None)

        mid_cos = max(0.42, TOPIC_MATCH_THRESHOLD - 0.05)
        assert 0.4 <= mid_cos < TOPIC_MATCH_THRESHOLD

        tr = _StubTopicRecall([
            (0.90, {"id": "t_high", "title": "High Topic", "body": "High topic body"}),
            (mid_cos, {"id": "t_mid", "title": "Mid Topic", "body": "Mid topic body"}),
        ])

        # 1) include_topic=True: t_high gets 2.0/(60+1), t_mid gets 1.0/(60+1)
        hits_both, _ = rp.recall_pool(
            "topic query",
            card_index={},
            pg=None,
            q_emb=[1.0, 0.0, 0.0, 0.0],
            include_keyword=False,
            include_card_vector=True,
            include_message_vector=False,
            include_effective=False,
            include_topic=True,
            include_yin=False,
            include_notes=False,
            rerank_top_n=None,
            limit=5,
            config=_base_config(rrf_k=60),
            core=_CoreWithTopicRecall(tr),
        )
        assert [h.source_id for h in hits_both] == ["topic_t_high", "topic_t_mid"]
        assert hits_both[0].rrf_score == pytest.approx(round(2.0 / 61, 6), abs=1e-6)
        assert hits_both[1].rrf_score == pytest.approx(round(1.0 / 61, 6), abs=1e-6)
        assert hits_both[0].rrf_score > hits_both[1].rrf_score

        # 2) When topic_ids is empty (e.g. only mid-cosine topics below
        # TOPIC_MATCH_THRESHOLD), all matches stay in vec_rank at VEC_RRF_WEIGHT (1.0x)
        tr_mid_only = _StubTopicRecall([
            (mid_cos, {"id": "t_mid_1", "title": "Mid Topic 1", "body": "Mid body 1"}),
            (0.41, {"id": "t_mid_2", "title": "Mid Topic 2", "body": "Mid body 2"}),
        ])
        hits_vec_only, _ = rp.recall_pool(
            "topic query",
            card_index={},
            pg=None,
            q_emb=[1.0, 0.0, 0.0, 0.0],
            include_keyword=False,
            include_card_vector=True,
            include_message_vector=False,
            include_effective=False,
            include_topic=True,
            include_yin=False,
            include_notes=False,
            rerank_top_n=None,
            limit=5,
            config=_base_config(rrf_k=60),
            core=_CoreWithTopicRecall(tr_mid_only),
        )
        assert [h.source_id for h in hits_vec_only] == ["topic_t_mid_1", "topic_t_mid_2"]
        assert hits_vec_only[0].rrf_score == pytest.approx(round(1.0 / 61, 6), abs=1e-6)
        assert hits_vec_only[1].rrf_score == pytest.approx(round(1.0 / 62, 6), abs=1e-6)

    def test_qa_keyword_rrf_scores_once_at_1x_not_1_5x(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """QA keyword hits must score only in qa_kw_rank (QA_RRF_WEIGHT = 1.0),
        not in both kw_rank (0.5) and qa_kw_rank (1.0) for 1.5x total weight.
        Non-QA keyword hits continue scoring in kw_rank at KW_RRF_WEIGHT = 0.5.
        """
        monkeypatch.setattr(rp, "_maybe_expand_query", lambda *a, **k: a[0] if a else "")
        monkeypatch.setattr(rp, "resolve_scoped_qa_recall", lambda *a, **k: True)
        monkeypatch.setattr(rp, "_pg_is_connected", lambda *a, **k: True)
        monkeypatch.setattr(rp, "_active_memory_reader_for", lambda *a, **k: None)

        @contextlib.contextmanager
        def _fake_lease(*a: Any, **k: Any):
            yield _DummyConn()

        monkeypatch.setattr(rp, "_lease_pg_connection", _fake_lease)
        monkeypatch.setattr(
            rp,
            "_search_scoped_qa_keyword",
            lambda *a, **k: [
                (
                    RecallHit(
                        source_id="qa_42",
                        title="charity race",
                        content_preview="User ran a charity race.",
                        content="User ran a charity race.",
                        category="qa",
                        tags=[],
                        cosine=0.0,
                        rrf_score=5.0,
                        kind="qa",
                        created_at="",
                    ),
                    5.0,
                ),
            ],
        )

        scoped_ctx = ReadContext(project_id="proj-qa-rrf")

        hits, _ = rp.recall_pool(
            "charity race",
            card_index={},
            pg=_DummyPg(),
            q_emb=None,
            include_keyword=True,
            include_card_vector=False,
            include_message_vector=False,
            include_effective=False,
            include_topic=False,
            include_yin=False,
            include_notes=False,
            rerank_top_n=None,
            limit=5,
            config=_base_config(rrf_k=60),
            read_context=scoped_ctx,
        )

        by_id = {h.source_id: h for h in hits}
        assert list(by_id.keys()) == ["qa_42"]

        expected_qa_1x = round(1.0 / (60 + 1), 6)
        unexpected_qa_1_5x = round(1.5 / (60 + 1), 6)

        assert by_id["qa_42"].rrf_score == pytest.approx(expected_qa_1x, abs=1e-6)
        assert by_id["qa_42"].rrf_score != pytest.approx(unexpected_qa_1_5x, abs=1e-6)


class TestLegacySinkMultiLaneProvenance:
    def _make_sink(self) -> LegacySink:
        ctx = build_query_context("provenance query", limit=5, max_chars=4000, deadline=None)
        trace = RecallTrace(query_context=ctx, query_plan=build_default_query_plan(ctx))
        return LegacySink(trace)

    def test_single_and_multi_lane_provenance_tuples(self) -> None:
        sink = self._make_sink()

        # Single lane
        sink.lane_candidates("keyword", ["qa_42"], source_type="qa")
        assert sink.recorded_lane_for("qa_42") == "keyword"
        assert sink.recorded_extra_lanes_for("qa_42") == ()

        # Duplicate of same lane should not create a tuple or split characters
        sink.lane_candidates("keyword", ["qa_42"], source_type="qa")
        assert sink.recorded_lane_for("qa_42") == "keyword"
        assert sink.recorded_extra_lanes_for("qa_42") == ()

        # Second lane transitions str -> (first, second), not tuple(str) + (second,)
        sink.lane_candidates("vector", ["qa_42"], source_type="qa")
        assert sink.recorded_lane_for("qa_42") == "keyword"
        assert sink.recorded_extra_lanes_for("qa_42") == ("vector",)

        # Third lane appends to tuple; duplicate of existing lane is ignored
        sink.lane_candidates("qa", ["qa_42"], source_type="qa")
        sink.lane_candidates("vector", ["qa_42"], source_type="qa")
        assert sink.recorded_lane_for("qa_42") == "keyword"
        assert sink.recorded_extra_lanes_for("qa_42") == ("vector", "qa")

    def test_substring_lane_name_not_swallowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When existing is a string like 'qa_vector' and a second lane 'qa'
        arrives, exact inequality ('qa' != 'qa_vector') must record both lanes
        instead of matching 'qa' as a substring of 'qa_vector'.
        """
        import v3core.recall_v2.engine as eng

        monkeypatch.setattr(eng, "_VALID_LANES", eng._VALID_LANES | {"qa_vector"})
        sink = self._make_sink()
        sink.lane_candidates("qa_vector", ["qa_99"], source_type="qa")
        sink.lane_candidates("qa", ["qa_99"], source_type="qa")
        assert sink.recorded_lane_for("qa_99") == "qa_vector"
        assert sink.recorded_extra_lanes_for("qa_99") == ("qa",)


class TestBuildEffectiveQueryPlanQAEnablement:
    @pytest.mark.parametrize(
        "include_keyword,include_card_vector,expected_enabled,expected_reason",
        [
            (False, True, True, ""),
            (True, False, True, ""),
            (True, True, True, ""),
            (False, False, False, "include_keyword=False,include_card_vector=False"),
        ],
    )
    def test_qa_enabled_follows_keyword_or_card_vector(
        self,
        include_keyword: bool,
        include_card_vector: bool,
        expected_enabled: bool,
        expected_reason: str,
    ) -> None:
        ctx = build_query_context("plan query", limit=5, max_chars=4000, deadline=None)
        plan = build_effective_query_plan(
            ctx,
            include_keyword=include_keyword,
            include_card_vector=include_card_vector,
            include_message_vector=False,
            include_effective=False,
            include_topic=False,
            include_yin=False,
            include_notes=False,
        )
        qa_lane = plan.lane(LANE_QA)
        assert qa_lane.enabled is expected_enabled
        assert qa_lane.reason == expected_reason

        # Cross-check sibling lanes stay consistent
        assert plan.lane(LANE_KEYWORD).enabled is include_keyword
        assert plan.lane(LANE_VECTOR).enabled is include_card_vector
        assert plan.lane(LANE_EXPLICIT).enabled is expected_enabled
        assert plan.lane(LANE_TOPIC).enabled is False
