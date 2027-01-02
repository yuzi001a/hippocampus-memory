from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest


REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from v3core import rerank as rerank_module  # noqa: E402
from v3core.recall_pool import _rerank  # noqa: E402
from v3core.types import RecallHit  # noqa: E402


class _Response:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


def _install_results(monkeypatch: pytest.MonkeyPatch, results: list[dict[str, Any]]) -> None:
    monkeypatch.setattr(
        rerank_module.requests,
        "post",
        lambda *args, **kwargs: _Response({"results": results}),
    )


def test_reorders_scores_by_backend_index(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_results(
        monkeypatch,
        [
            {"index": 2, "relevance_score": 0.3},
            {"index": 0, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.4},
        ],
    )

    scores = rerank_module.rerank("q", ["A", "B", "C"], {"endpoint": "https://rerank.invalid"})

    assert scores == [0.9, 0.4, 0.3]


def test_recall_pool_keeps_score_bound_to_the_indexed_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_results(
        monkeypatch,
        [
            {"index": 2, "relevance_score": 0.99},
            {"index": 0, "relevance_score": 0.01},
            {"index": 1, "relevance_score": 0.90},
        ],
    )
    hits = [
        RecallHit(source_id=source_id, title=source_id, content_preview=source_id)
        for source_id in ("A", "B", "C")
    ]

    ranked = _rerank("q", hits, top_n=3, rerank_cfg={"endpoint": "https://rerank.invalid"})

    assert [(hit.source_id, hit.cosine) for hit in ranked] == [
        ("C", 0.99),
        ("B", 0.90),
        ("A", 0.01),
    ]


@pytest.mark.parametrize(
    "results",
    [
        pytest.param(
            [
                {"index": 0, "relevance_score": 0.1},
                {"relevance_score": 0.2},
                {"index": 2, "relevance_score": 0.3},
            ],
            id="missing-index-field",
        ),
        pytest.param(
            [
                {"index": 0, "relevance_score": 0.1},
                {"index": 0, "relevance_score": 0.2},
                {"index": 2, "relevance_score": 0.3},
            ],
            id="duplicate-index",
        ),
        pytest.param(
            [
                {"index": 0, "relevance_score": 0.1},
                {"index": 1, "relevance_score": 0.2},
                {"index": 3, "relevance_score": 0.3},
            ],
            id="out-of-range-index",
        ),
        pytest.param(
            [
                {"index": 0, "relevance_score": 0.1},
                {"index": 2, "relevance_score": 0.3},
            ],
            id="partial-results",
        ),
    ],
)
def test_invalid_or_incomplete_index_contract_falls_back(
    monkeypatch: pytest.MonkeyPatch,
    results: list[dict[str, Any]],
) -> None:
    _install_results(monkeypatch, results)

    scores = rerank_module.rerank("q", ["A", "B", "C"], {"endpoint": "https://rerank.invalid"})

    assert scores is None


class _RecordingTrace:
    def __init__(self) -> None:
        self.warns: list[str] = []
        self.events: list[tuple[str, str]] = []

    def warn(self, message: str) -> None:
        self.warns.append(message)

    def event(self, source_id: str, event_name: str, *args: Any) -> None:
        self.events.append((source_id, event_name))

    def select(self, source_id: str) -> None:
        pass

    def final_position(self, source_id: str, position: int) -> None:
        pass

    def drop(self, source_id: str, reason: str, **kwargs: Any) -> None:
        pass

    def rerank_evidence(self, *args: Any, **kwargs: Any) -> None:
        pass

    def rerank_window(self, *args: Any, **kwargs: Any) -> None:
        pass


@pytest.mark.parametrize("pool_size", [1, 2, 10, 30, 35])
def test_rerank_pool_gate_runs_for_all_multi_candidate_pools(
    monkeypatch: pytest.MonkeyPatch,
    pool_size: int,
) -> None:
    from types import SimpleNamespace
    from v3core import recall_pool as rp

    rerank_top_n = 30
    scored = [
        RecallHit(
            source_id=f"qa_{i}",
            title=f"Q{i}",
            content_preview=f"content {i}",
            content=f"content {i}",
            kind="qa",
            rrf_score=round(1.0 - i * 0.01, 4),
        )
        for i in range(pool_size)
    ]
    seen_doc_counts: list[int] = []

    def _fake_rerank_api(query: str, documents: list[str], cfg: dict[str, Any], **kwargs: Any) -> list[float]:
        seen_doc_counts.append(len(documents))
        # Reverse order inside the reranked shortlist so we can verify reranking took effect.
        # Keep synthetic scores >= default abstention min_rerank_score (0.15).
        return [round(0.2 + 0.01 * idx, 4) for idx in range(len(documents))]

    monkeypatch.setattr(rerank_module, "rerank", _fake_rerank_api)

    trace = _RecordingTrace()
    meta: dict[str, Any] = {"rerank_skipped": False}
    state = SimpleNamespace(
        query="test query",
        pg=None,
        # Disable abstention here so un-reranked tail hits (pool_size > rerank_top_n)
        # remain visible to verify the rerank pool gate and tail ordering directly.
        config={"prefetch": {"abstention_enabled": False}},
        read_context=None,
        deadline=None,
        rerank_top_n=rerank_top_n,
        rerank_cfg={"endpoint": "https://rerank.invalid"},
        limit=pool_size,
        injection_passages=None,
        trace=trace,
        meta=meta,
        timings={},
        hits={h.source_id: h for h in scored},
        scored=list(scored),
        demoted_sids=set(),
        tv2_guard_info={},
        t_fus0=0.0,
        top_explicit_passage_id=None,
        pg_fail=False,
    )

    final, pg_fail = rp._rerank_select_and_enrich(state)
    assert pg_fail is False
    assert len(final) == pool_size

    if pool_size <= 1:
        assert seen_doc_counts == []
        assert meta["rerank_skipped"] is True
        assert "rerank skipped: len_le_1" in trace.warns
        assert final[0].rerank_score is None
    else:
        expected_reranked = min(pool_size, rerank_top_n)
        assert seen_doc_counts == [expected_reranked]
        assert meta["rerank_skipped"] is False
        assert not any(w.startswith("rerank skipped:") for w in trace.warns)
        # First expected_reranked hits were reversed by rerank; any tail remains after them.
        assert [h.source_id for h in final[:expected_reranked]] == [
            f"qa_{i}" for i in range(expected_reranked - 1, -1, -1)
        ]
        assert all(h.rerank_score is not None for h in final[:expected_reranked])
        if pool_size > rerank_top_n:
            assert [h.source_id for h in final[expected_reranked:]] == [
                f"qa_{i}" for i in range(expected_reranked, pool_size)
            ]
            assert all(h.rerank_score is None for h in final[expected_reranked:])
