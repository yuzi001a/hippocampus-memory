"""Tests for query-centered excerpt fallback in prefetch_to_context_block
and recall reservation floors in MemoryInjector.build_context.
"""
from __future__ import annotations

import copy
import logging
from typing import Any

import pytest

from v3core import injector as injector_mod
from v3core import prefetch as prefetch_mod
from v3core.injector import (
    BALANCED_RECALL_FLOOR_RATIO,
    BUDGET_SECTION_SHARES,
    STRATEGY_BALANCED,
    STRATEGY_BUDGET,
    STRATEGY_IDENTITY_FIRST,
    STRATEGY_RECALL_FIRST,
    MemoryInjector,
)
from v3core.prefetch import (
    MIN_EXCERPT_BODY_CHARS,
    OLD_PATH_PREVIEW_MAX,
    _DEFAULT_RECALL_PREAMBLE,
    prefetch_to_context_block,
)


class _RecordingTrace:
    """Minimal trace/sink capturing inject, drop, offset shift, and positions."""

    def __init__(self) -> None:
        self.injects: list[tuple[str, int]] = []
        self.drops: list[tuple[str, str, str]] = []
        self.shifted_by: list[int] = []
        self.positions: list[dict[str, Any]] = []

    def inject(self, candidate_id: str, char_count: int = 0) -> None:
        self.injects.append((candidate_id, char_count))

    def drop(self, candidate_id: str, code: str, stage: str = "") -> None:
        self.drops.append((candidate_id, code, stage))

    def shift_injection_offsets(self, delta: int) -> None:
        self.shifted_by.append(delta)

    def injection_position(
        self,
        candidate_id: str,
        *,
        position: int,
        char_offset: int,
        char_len: int,
        unit_kind: str = "",
    ) -> None:
        self.positions.append(
            {
                "candidate_id": candidate_id,
                "position": position,
                "char_offset": char_offset,
                "char_len": char_len,
                "unit_kind": unit_kind,
            }
        )


def _patch_prefetch_results(monkeypatch: pytest.MonkeyPatch, results: list[dict]) -> None:
    monkeypatch.setattr(
        prefetch_mod,
        "prefetch",
        lambda *a, **kw: results,
    )
    monkeypatch.setattr(
        prefetch_mod,
        "_append_tail_qas",
        lambda *a, **kw: None,
    )


class TestPrefetchExcerptFallback:
    """Query-centered excerpt fallback in prefetch_to_context_block."""

    def test_rank1_2564_char_hit_excerpted_within_1500_chars(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Place the query anchor deep inside a 2564-char body so naive prefix
        # truncation would miss it, while build_rerank_window centers on it.
        needle = "quantum_calibration_token"
        prefix = "Background context sentence. " * 60  # 1740 chars
        match_section = f"Critical fact: {needle} requires 42ms warmup. "
        suffix = "Trailing archive filler. " * 40
        rank1_body = (prefix + match_section + suffix)[:2564]
        assert len(rank1_body) == 2564

        results = [
            {
                "source_id": "topic:rank1",
                "title": "Calibration Architecture",
                "category": "topic",
                "rrf_score": 0.912,
                "cosine": 0.88,
                "content": rank1_body,
            },
            {
                "source_id": "topic:rank2",
                "title": "Short Noise",
                "category": "topic",
                "rrf_score": 0.210,
                "cosine": 0.35,
                "content": "Unrelated brief note " * 5,
            },
        ]
        _patch_prefetch_results(monkeypatch, results)

        trace = _RecordingTrace()
        block_traced = prefetch_to_context_block(
            needle,
            limit=5,
            config={},
            max_chars=1500,
            trace=trace,
        )
        block_untraced = prefetch_to_context_block(
            needle,
            limit=5,
            config={},
            max_chars=1500,
            trace=None,
        )

        # Trace=None and traced paths must be byte-identical.
        assert block_traced == block_untraced
        assert len(block_traced) <= 1500
        assert "topic:rank1" in block_traced
        assert needle in block_traced

        # Rank-1 inject probe records the actual joined length of the excerpted unit.
        rank1_injects = [c for c in trace.injects if c[0] == "topic:rank1"]
        assert len(rank1_injects) == 1
        assert 0 < rank1_injects[0][1] < len(rank1_body)

    def test_below_excerpt_floor_skips_and_records_char_budget_drop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Preamble is ~104 chars. Rank-1 fits cleanly; set max_chars so that
        # remaining body budget for rank-2 is strictly below MIN_EXCERPT_BODY_CHARS.
        rank1_body = "First compact fact about deployment."
        rank2_body = "Second very long card body. " * 40
        results = [
            {
                "source_id": "topic:first",
                "title": "First",
                "category": "topic",
                "rrf_score": 0.9,
                "cosine": 0.9,
                "content": rank1_body,
            },
            {
                "source_id": "topic:second",
                "title": "Second",
                "category": "topic",
                "rrf_score": 0.7,
                "cosine": 0.7,
                "content": rank2_body,
            },
        ]
        _patch_prefetch_results(monkeypatch, results)

        # Compute a tight max_chars leaving ~50 chars of body budget (< MIN_EXCERPT_BODY_CHARS)
        first_only = prefetch_to_context_block(
            "deployment", limit=5, config={}, max_chars=5000
        )
        # First unit alone + preamble + second header + 50 chars < MIN_EXCERPT_BODY_CHARS
        assert MIN_EXCERPT_BODY_CHARS >= 64
        tight_max = len(_DEFAULT_RECALL_PREAMBLE) + 1 + 180

        trace = _RecordingTrace()
        block = prefetch_to_context_block(
            "deployment",
            limit=5,
            config={},
            max_chars=tight_max,
            trace=trace,
        )

        assert len(block) <= tight_max
        assert "topic:first" in block
        assert "topic:second" not in block
        assert ("topic:second", "CHAR_BUDGET", "injection") in trace.drops
        assert first_only  # sanity

    def test_max_chars_none_preserves_old_path_preview_300(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        long_body = "A" * 1000
        results = [
            {
                "source_id": "topic:legacy",
                "title": "Legacy",
                "category": "topic",
                "rrf_score": 0.8,
                "cosine": 0.8,
                "content": long_body,
            }
        ]
        _patch_prefetch_results(monkeypatch, results)

        block = prefetch_to_context_block("query", limit=5, config={}, max_chars=None)
        expected_preview = f"  {'A' * OLD_PATH_PREVIEW_MAX}…"
        assert expected_preview in block
        assert "A" * (OLD_PATH_PREVIEW_MAX + 1) not in block

    def test_raw_source_immutability(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original = [
            {
                "source_id": "topic:immutable",
                "title": "Immutable Card",
                "category": "topic",
                "rrf_score": 0.95,
                "cosine": 0.9,
                "content": "Prefix text. " * 200 + "target_anchor_value" + " Suffix. " * 100,
            }
        ]
        snapshot = copy.deepcopy(original)
        _patch_prefetch_results(monkeypatch, original)

        block = prefetch_to_context_block(
            "target_anchor_value", limit=5, config={}, max_chars=800
        )
        assert len(block) <= 800
        assert "target_anchor_value" in block
        assert original == snapshot


class _FakeCore:
    """Minimal Core double for MemoryInjector budget/strategy tests."""

    def __init__(
        self,
        *,
        max_chars: int = 2000,
        identity: str = "",
        situation: str = "",
        checkpoint: dict[str, Any] | None = None,
        recall_fn=None,
    ) -> None:
        self._config = {"inject": {"max_chars": max_chars}}
        self._identity = identity
        self._situation = situation
        self._checkpoint = checkpoint
        self._recall_fn = recall_fn
        self.recall_calls: list[dict[str, Any]] = []

    def _compress_yin_to_identity(self) -> str:
        return self._identity

    def _read_situation_overview(self) -> str:
        return self._situation

    def get_latest_session_checkpoint(self, session_id: str, **kwargs) -> dict[str, Any] | None:
        return self._checkpoint

    def prefetch_to_context_block(
        self,
        query: str,
        session_id: str = "",
        max_chars: int | None = None,
        **kwargs,
    ) -> str:
        self.recall_calls.append(
            {"query": query, "session_id": session_id, "max_chars": max_chars}
        )
        if self._recall_fn is not None:
            return self._recall_fn(query, max_chars=max_chars)
        return ""


def _bounded_recall(prefix: str, desired_len: int):
    """Return a recall_fn that emits a block up to desired_len if max_chars >= 150."""
    def _fn(query: str, max_chars: int | None = None) -> str:
        cap = desired_len if max_chars is None else min(desired_len, max_chars)
        if cap < 150:
            return ""
        body_len = max(0, cap - len(prefix))
        return prefix + ("R" * body_len)
    return _fn


class TestMemoryInjectorRecallFloors:
    """Recall reservation floors and budget redistribution in MemoryInjector."""

    @pytest.mark.parametrize("strategy", [STRATEGY_BALANCED, STRATEGY_BUDGET])
    def test_balanced_and_budget_deliver_recall_at_2000_with_large_identity_and_situation(
        self, strategy: str
    ) -> None:
        identity = "ID:" + ("I" * 1597)
        situation = "SIT:" + ("S" * 346)
        assert len(identity) == 1600
        assert len(situation) == 350

        core = _FakeCore(
            max_chars=2000,
            identity=identity,
            situation=situation,
            recall_fn=_bounded_recall("[RECALL_HIT] ", desired_len=550),
        )
        inj = MemoryInjector(core, strategy=strategy)
        out = inj.build_context("what is the calibration setting?", session_id="s-1")

        assert len(out) <= 2000
        assert "[RECALL_HIT]" in out
        assert len(core.recall_calls) == 1
        expected_floor = int(
            2000
            * (
                BALANCED_RECALL_FLOOR_RATIO
                if strategy == STRATEGY_BALANCED
                else BUDGET_SECTION_SHARES["recall"]
            )
        )
        assert core.recall_calls[0]["max_chars"] >= expected_floor

    def test_identity_first_and_recall_first_preserve_existing_behavior(self) -> None:
        identity = "ID:" + ("I" * 1597)
        situation = "SIT:" + ("S" * 346)
        recall_fn = _bounded_recall("[RECALL_HIT] ", desired_len=550)

        # identity_first: identity + situation consume 1952 chars, leaving 46 for recall -> empty recall.
        core_id = _FakeCore(
            max_chars=2000,
            identity=identity,
            situation=situation,
            recall_fn=recall_fn,
        )
        out_id = MemoryInjector(core_id, strategy=STRATEGY_IDENTITY_FIRST).build_context(
            "question", session_id="s-id"
        )
        assert len(out_id) <= 2000
        assert identity in out_id
        assert situation in out_id
        assert "[RECALL_HIT]" not in out_id
        assert core_id.recall_calls[0]["max_chars"] == 2000 - 1600 - 2 - 350 - 2

        # recall_first: recall receives full max_chars=2000 and appears first.
        core_rc = _FakeCore(
            max_chars=2000,
            identity=identity,
            situation=situation,
            recall_fn=recall_fn,
        )
        out_rc = MemoryInjector(core_rc, strategy=STRATEGY_RECALL_FIRST).build_context(
            "question", session_id="s-rc"
        )
        assert len(out_rc) <= 2000
        assert core_rc.recall_calls[0]["max_chars"] == 2000
        assert out_rc.startswith("[RECALL_HIT]")
        assert situation in out_rc
        assert out_rc.index("[RECALL_HIT]") < out_rc.index(situation)

    @pytest.mark.parametrize("strategy", [STRATEGY_BALANCED, STRATEGY_BUDGET])
    def test_empty_recall_redistributes_unused_budget_to_non_recall_and_first_round(
        self, strategy: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        identity = "ID:" + ("I" * 1597)  # 1600
        situation = "SIT:" + ("S" * 346)  # 350

        core = _FakeCore(
            max_chars=2000,
            identity=identity,
            situation=situation,
            recall_fn=lambda q, max_chars=None: "",
        )
        inj = MemoryInjector(core, strategy=strategy)
        out = inj.build_context("unmatched query", session_id="s-empty")

        # Both identity (1600) and situation (350) reclaim the unused recall floor!
        assert len(out) == 1600 + 2 + 350
        assert identity in out
        assert situation in out
        assert out.index(identity) < out.index(situation)

        # Also verify first_round units reclaim leftover budget when recall is empty.
        core2 = _FakeCore(
            max_chars=2000,
            identity="ID:" + ("I" * 1197),  # 1200
            situation="SIT:" + ("S" * 296),  # 300
            recall_fn=lambda q, max_chars=None: "",
        )
        inj2 = MemoryInjector(core2, strategy=strategy)
        monkeypatch.setattr(
            inj2,
            "_format_first_round_block",
            lambda sid, **kw: ("[新会话记忆召回]", ["FR_UNIT:" + ("F" * 300)]),
        )
        out2 = inj2.build_context("unmatched query", session_id="s-fr")
        assert len(out2) <= 2000
        assert "FR_UNIT:" in out2

    @pytest.mark.parametrize("strategy", [STRATEGY_BALANCED, STRATEGY_BUDGET])
    def test_partial_recall_redistributes_unused_floor(self, strategy: str) -> None:
        identity = "ID:" + ("I" * 1297)  # 1300 (> budget identity cap of 700)
        situation = "SIT:" + ("S" * 346)  # 350
        # Recall uses only 250 chars (< 600 floor), leaving 1748 chars ->
        # both identity (1300) and situation (350) fit alongside recall (1904 <= 2000)!
        core = _FakeCore(
            max_chars=2000,
            identity=identity,
            situation=situation,
            recall_fn=_bounded_recall("[SHORT_RECALL] ", desired_len=250),
        )
        inj = MemoryInjector(core, strategy=strategy)
        out = inj.build_context("query", session_id="s-partial")

        assert len(out) <= 2000
        assert "[SHORT_RECALL]" in out
        assert identity in out
        assert situation in out
        assert out.index(identity) < out.index(situation) < out.index("[SHORT_RECALL]")

    def test_budget_strategy_section_caps_protect_smaller_sections(self) -> None:
        # max_chars=2000 -> nominal caps: identity=700, situation=400, checkpoint=300, recall=600.
        # identity=1000 exceeds its 700 cap; situation=350 and checkpoint=250 fit their caps.
        identity = "ID:" + ("I" * 997)  # 1000
        situation = "SIT:" + ("S" * 346)  # 350
        checkpoint_text = "CP:" + ("C" * 247)  # 250

        core = _FakeCore(
            max_chars=2000,
            identity=identity,
            situation=situation,
            recall_fn=_bounded_recall("[RECALL] ", desired_len=550),
        )
        inj = MemoryInjector(core, strategy=STRATEGY_BUDGET)
        inj._get_session_checkpoint = lambda sid, ctx=None, **kw: ("cp-1", checkpoint_text)  # type: ignore[method-assign]

        trace = _RecordingTrace()
        out = inj.build_context("query", session_id="s-cap", trace=trace)

        assert len(out) <= 2000
        assert situation in out
        assert checkpoint_text in out
        assert "[RECALL]" in out
        assert identity not in out
        assert ("identity", "CHAR_BUDGET", "injection") in trace.drops

    @pytest.mark.parametrize("strategy", [STRATEGY_BALANCED, STRATEGY_BUDGET])
    def test_trace_offset_shifting_and_separator_budget_accuracy(
        self, strategy: str
    ) -> None:
        identity = "ID:" + ("I" * 297)  # 300
        situation = "SIT:" + ("S" * 196)  # 200
        recall_text = "[RECALL_BLOCK] " + ("R" * 485)  # 500
        # Exact boundary: 300 + 2 + 200 + 2 + 500 = 1004
        core = _FakeCore(
            max_chars=1004,
            identity=identity,
            situation=situation,
            recall_fn=lambda q, max_chars=None: recall_text,
        )
        trace = _RecordingTrace()
        out = MemoryInjector(core, strategy=strategy).build_context(
            "query", session_id="s-trace", trace=trace
        )

        assert len(out) == 1004
        assert trace.shifted_by == [out.index(recall_text)]
        pos_map = {p["unit_kind"]: p for p in trace.positions}
        assert pos_map["identity"]["char_offset"] == out.index(identity)
        assert pos_map["situation"]["char_offset"] == out.index(situation)


class TestZeroPiiInDebugLogs:
    """Debug logs in prefetch.py and injector.py must emit zero PII."""

    def test_no_pii_in_prefetch_and_injector_debug_logs(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        secret_query = "SECRET_QUERY_TOKEN_9911"
        secret_body = "SECRET_CARD_PII_ALICE_SSN_12345 " * 100
        secret_identity = "SECRET_IDENTITY_PII_BOB_777 " * 60
        secret_situation = "SECRET_SITUATION_PII_CAROL_888 " * 12

        results = [
            {
                "source_id": "topic:pii1",
                "title": "Secret Card 1",
                "category": "topic",
                "rrf_score": 0.9,
                "cosine": 0.9,
                "content": secret_body + secret_query,
            },
            {
                "source_id": "topic:pii2",
                "title": "Secret Card 2",
                "category": "topic",
                "rrf_score": 0.5,
                "cosine": 0.5,
                "content": secret_body,
            },
        ]
        _patch_prefetch_results(monkeypatch, results)

        caplog.set_level(logging.DEBUG, logger="v3core.prefetch")
        caplog.set_level(logging.DEBUG, logger="v3core.injector")

        # Trigger both excerpt fallback (pii1) and CHAR_BUDGET skip (pii2)
        _ = prefetch_to_context_block(secret_query, limit=5, config={}, max_chars=500)

        for strategy in (STRATEGY_BALANCED, STRATEGY_BUDGET):
            core = _FakeCore(
                max_chars=2000,
                identity=secret_identity,
                situation=secret_situation,
                recall_fn=lambda q, max_chars=None: prefetch_to_context_block(
                    q, limit=5, config={}, max_chars=max_chars
                ),
            )
            _ = MemoryInjector(core, strategy=strategy).build_context(
                secret_query, session_id=f"s-pii-{strategy}"
            )

        all_logs = "\n".join(rec.getMessage() for rec in caplog.records)
        assert all_logs  # ensure debug logs were actually emitted
        for secret in (
            "SECRET_QUERY_TOKEN_9911",
            "SECRET_CARD_PII_ALICE_SSN_12345",
            "SECRET_IDENTITY_PII_BOB_777",
            "SECRET_SITUATION_PII_CAROL_888",
        ):
            assert secret not in all_logs
