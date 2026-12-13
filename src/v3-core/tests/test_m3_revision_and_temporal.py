# -*- coding: utf-8 -*-
"""Offline tests for M3 universal revision verification & temporal semantics."""
from __future__ import annotations

import threading
from types import SimpleNamespace

from v3core.claim_recall import (
    TemporalIntent,
    enrich_topic_hits_with_claims,
    format_claim_enriched_topic_content,
    select_relevant_claims,
)
from v3core.injector import MemoryInjector
from v3core.memory_scope import MemoryScope, ReadContext
from v3core.revision_guard import (
    MISSTATEMENT_REASON_PREFIX,
    RevisionProposal,
    SourceUtterance,
    encode_misstatement_reason,
    filter_stale_checkpoint,
    invalidate_recall_caches,
    is_misstatement_reason,
    verify_revision_proposal,
)
from v3core.topic_v2 import Phase1Note, TopicClaim, TopicConsolidatorV2, TopicDossier


def test_verify_revision_proposal_covers_all_six_outcomes_and_guards():
    active = [
        TopicClaim(
            claim_id="c_1",
            text="Dune 一开始走红线。",
            kind="decision",
            evidence_qa_ids=[10],
            updated_at="2026-12-01T00:00:00+00:00",
        )
    ]

    # 1. Same-event retry / assistant echo -> link experience, no new vote
    v_retry = verify_revision_proposal(
        RevisionProposal(claim_text="Dune 走红线", quote="走红线", proposal_kind="auto"),
        utterances=[SourceUtterance(qa_id=10, role="user", text="Dune 一开始走红线。")],
        active_claims=active,
    )
    assert v_retry.allowed is True and v_retry.outcome == "link_existing_experience"

    # 2. Independent confirmation -> append_support_source
    v_confirm = verify_revision_proposal(
        RevisionProposal(
            claim_text="Dune 一开始走红线。",
            quote="确实走红线",
            proposal_kind="independent_confirm",
            target_claim_ids=("c_1",),
        ),
        utterances=[SourceUtterance(qa_id=11, role="user", text="我确认，确实走红线。")],
        active_claims=active,
    )
    assert v_confirm.allowed is True and v_confirm.outcome == "append_support_source"
    assert v_confirm.target_claim_id == "c_1"

    # 3. Explicit effective change on import without explicit date -> never substitute import time
    v_eff = verify_revision_proposal(
        RevisionProposal(
            claim_text="Eider 使用端口 6100",
            quote="使用端口 6100",
            proposal_kind="effective_change",
            target_claim_ids=("c_1",),
            effective_at="2026-12-10T00:00:00+00:00",
        ),
        utterances=[
            SourceUtterance(
                qa_id=12,
                role="user",
                text="Eider 使用端口 6100。",
                recorded_at="2026-12-10T00:00:00+00:00",
                is_import=True,
            )
        ],
        active_claims=active,
    )
    assert v_eff.allowed is True and v_eff.outcome == "create_effective_version"
    assert v_eff.effective_at is None

    # 4. Misstatement correction -> record_misstatement_correction with misstatement: prefix
    v_mis = verify_revision_proposal(
        RevisionProposal(
            claim_text="Dune 当初就是绿线",
            quote="红线是误述",
            proposal_kind="misstatement_correction",
            target_claim_ids=("c_1",),
            reason="用户更正误述",
        ),
        utterances=[SourceUtterance(qa_id=13, role="user", text="更正，当初就是绿线，红线是误述。")],
        active_claims=active,
    )
    assert v_mis.allowed is True and v_mis.outcome == "record_misstatement_correction"
    assert is_misstatement_reason(v_mis.supersede_reason)

    # 5. Discussion / temporary exception / future plan -> keep_context_or_candidate
    v_temp = verify_revision_proposal(
        RevisionProposal(claim_text="Flint 单独验证", quote="仅本周单独验证"),
        utterances=[SourceUtterance(qa_id=14, role="user", text="Flint 仅本周单独验证，紧急事项除外。")],
        active_claims=active,
    )
    assert v_temp.allowed is True and v_temp.outcome == "keep_context_or_candidate"

    # 6. Ambiguous multiple targets -> preserve_conflict
    two_claims = [*active, TopicClaim(claim_id="c_2", text="另一条", kind="decision", evidence_qa_ids=[15])]
    v_conf = verify_revision_proposal(
        RevisionProposal(
            claim_text="改方案",
            quote="改方案",
            proposal_kind="conflict",
            target_claim_ids=("c_1", "c_2"),
        ),
        utterances=[SourceUtterance(qa_id=16, role="user", text="改方案。")],
        active_claims=two_claims,
    )
    assert v_conf.allowed is True and v_conf.outcome == "preserve_conflict"
    assert v_conf.conflict_claim_ids == ("c_1", "c_2")

    # Guards: wrong role quote, unauthorized actor, concurrent writer mismatch
    v_bad_role = verify_revision_proposal(
        RevisionProposal(claim_text="X", quote="建议自动发出", proposal_kind="effective_change"),
        utterances=[SourceUtterance(qa_id=17, role="assistant", text="建议自动发出。")],
        active_claims=active,
    )
    assert v_bad_role.allowed is False and v_bad_role.reason_code == "QUOTE_ROLE_UNVERIFIED"

    v_unauth = verify_revision_proposal(
        RevisionProposal(
            claim_text="X",
            quote="X",
            actor=ReadContext(agent_id="ag-b"),
            target_scope=MemoryScope(scope="agent", agent_id="ag-a"),
        ),
        utterances=[SourceUtterance(qa_id=18, role="user", text="X")],
    )
    assert v_unauth.allowed is False and v_unauth.reason_code == "SCOPE_OWNERSHIP_CONFLICT"

    v_stale = verify_revision_proposal(
        RevisionProposal(
            claim_text="X",
            quote="X",
            proposal_kind="effective_change",
            target_claim_ids=("c_1",),
            expected_target_versions={"c_1": "2026-11-01T00:00:00+00:00"},
        ),
        utterances=[SourceUtterance(qa_id=19, role="user", text="X")],
        active_claims=active,
    )
    assert v_stale.allowed is False and v_stale.reason_code == "CONCURRENT_REVISION_CONFLICT"


def test_apply_note_respects_proposal_verdict_and_reinstatement():
    consolidator = TopicConsolidatorV2(llm_fn=lambda *a, **k: {}, embed_fn=lambda *a, **k: [])
    dossiers = [
        TopicDossier(
            topic_id="t_dune",
            title="Dune 线路",
            current_claims=[TopicClaim(claim_id="c_1", text="Dune 走红线", kind="decision", evidence_qa_ids=[1])],
        )
    ]

    # Tentative note does NOT overwrite active claim.
    v_temp = verify_revision_proposal(
        RevisionProposal(claim_text="Dune 暂用黄线", quote="暂用黄线"),
        utterances=[SourceUtterance(qa_id=2, role="user", text="Dune 暂用黄线。")],
        active_claims=dossiers[0].current_claims,
    )
    consolidator.apply_note(
        Phase1Note("attach", "t_dune", "Dune 线路", "evolve", "Dune 暂用黄线", "红线", "", [], 2, "2026-12-02T00:00:00Z"),
        dossiers,
        proposal_verdict=v_temp,
    )
    assert [c.text for c in dossiers[0].current_claims] == ["Dune 走红线"]

    # Misstatement correction creates active replacement and tags superseded claim with misstatement:.
    v_mis = verify_revision_proposal(
        RevisionProposal(
            claim_text="Dune 当初就是绿线",
            quote="红线是误述",
            proposal_kind="misstatement_correction",
            target_claim_ids=("c_1",),
            reason="用户更正误述",
        ),
        utterances=[SourceUtterance(qa_id=3, role="user", text="当初就是绿线，红线是误述。")],
        active_claims=dossiers[0].current_claims,
    )
    consolidator.apply_note(
        Phase1Note("attach", "t_dune", "Dune 线路", "correct", "Dune 当初就是绿线", "红线", "", [], 3, "2026-12-03T00:00:00Z"),
        dossiers,
        proposal_verdict=v_mis,
    )
    assert [c.text for c in dossiers[0].current_claims] == ["Dune 当初就是绿线"]
    assert len(dossiers[0].superseded_claims) == 1
    assert dossiers[0].superseded_claims[0].reason.startswith(MISSTATEMENT_REASON_PREFIX)

    # A -> B -> A reinstatement creates a NEW claim_id instead of reviving c_1.
    cur_id = dossiers[0].current_claims[0].claim_id
    v_back = verify_revision_proposal(
        RevisionProposal(
            claim_text="Dune 走红线",
            quote="切回红线",
            proposal_kind="effective_change",
            target_claim_ids=(cur_id,),
            effective_at="2026-12-05T00:00:00Z",
        ),
        utterances=[SourceUtterance(qa_id=4, role="user", text="2026-12-05 正式切回红线。")],
        active_claims=dossiers[0].current_claims,
    )
    consolidator.apply_note(
        Phase1Note("attach", "t_dune", "Dune 线路", "evolve", "Dune 走红线", "绿线", "", [], 4, "2026-12-05T00:00:00Z"),
        dossiers,
        proposal_verdict=v_back,
    )
    assert dossiers[0].current_claims[0].claim_id != "c_1"
    assert dossiers[0].current_claims[0].effective_at == "2026-12-05T00:00:00Z"


def test_claim_recall_misstatement_label_legacy_seed_and_scope_guard():
    claims = [
        {"claim_id": "c_seed", "claim_text": "历史遗留未版本化正文", "kind": "legacy_seed", "status": "active"},
        {"claim_id": "c_ver", "claim_text": "版本化事实", "kind": "fact", "status": "active", "effective_at": "2026-12-02T00:00:00Z"},
    ]
    sel = select_relevant_claims(
        "之前用什么方案", claims, temporal_intent=TemporalIntent(mode="historical")
    )
    assert [c["claim_id"] for c in sel] == ["c_ver"]

    formatted = format_claim_enriched_topic_content(
        "Dune",
        "总结",
        sel,
        superseded_claims=[
            {"claim_text": "红线", "supersede_reason": encode_misstatement_reason("误述"), "superseded_at": "2026-12-03"}
        ],
    )
    assert "[已更正误述]" in formatted

    # Restricted ReadContext must not enrich unscoped topics.
    fake_hit = SimpleNamespace(kind="topic", source_id="topic_t1", title="T", content="body", content_preview="body")
    assert enrich_topic_hits_with_claims("q", [fake_hit], pg=object(), read_context=ReadContext(project_id="proj-a")) == 0


def test_invalidate_recall_caches_and_stale_checkpoint_filter(tmp_path):
    pool = SimpleNamespace(
        _prefetch_qa_snapshot_cache={"version": (10, 10), "rows": [("r",)], "scope_key": ("k",), "lock": threading.RLock()},
        _prefetch_topic_snapshot_cache={"version": (5, "t", "ts"), "rows": [("t",)], "lock": threading.RLock()},
        _prefetch_qa_keyword_cache={"version": (10, 10), "params": (1,), "rows": [("k",)], "lock": threading.RLock()},
    )
    res = invalidate_recall_caches(pool)
    assert all(res.values())
    assert pool._prefetch_qa_snapshot_cache["rows"] is None
    assert pool._prefetch_topic_snapshot_cache["version"] is None
    assert pool._prefetch_qa_keyword_cache["params"] is None

    stale_cp = {
        "checkpoint_id": "cp_1",
        "summary": "正在推进 t_stale_1 方案",
        "evidence_refs": ["qa_42"],
        "active_entities": ["mem_old"],
    }
    is_stale, refs = filter_stale_checkpoint(
        stale_cp, invalidated_topic_ids=["t_stale_1"], invalidated_memory_ids=["mem_old"], superseded_qa_ids=[42]
    )
    assert is_stale is True
    assert set(refs) == {"topic:t_stale_1", "memory:mem_old", "qa:42"}

    # MemoryInjector skips stale checkpoint when PG topic suppression hits it.
    class _FakeCur:
        def execute(self, sql, params=None):
            return None

        def fetchall(self):
            return [("t_stale_1",)]

    class _FakeConn:
        def cursor(self):
            return _FakeCur()

    class _FakeLease:
        def __enter__(self):
            return _FakeConn()

        def __exit__(self, *a):
            return False

    fake_core = SimpleNamespace(
        _config={"basePath": str(tmp_path)},
        pg=SimpleNamespace(lease=lambda timeout=None: _FakeLease()),
        get_latest_session_checkpoint=lambda *a, **k: stale_cp,
    )
    inj = MemoryInjector(fake_core)
    assert inj._get_session_checkpoint("s1") == ("", "")
