"""Offline unit tests for v4.11.0 temporal intelligence, compaction & lifecycle."""
from __future__ import annotations

import contextlib
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from v3core import __main__ as cli_main
from v3core import _resolve_rerank_top_n
from v3core.claim_recall import (
    classify_temporal_intent,
    enrich_topic_hits_with_claims,
    format_claim_enriched_topic_content,
    select_historical_superseded_claims,
    select_relevant_claims,
)
from v3core.config_model import (
    PrefetchConfig,
    RerankConfig,
    from_legacy_dict,
    resolve_topic_v2_auto_effective_at,
    validate_config,
)
from v3core.session_checkpoint import (
    SessionCheckpoint,
    delete_checkpoint,
    list_checkpoints,
    main as cp_main,
    prune_checkpoints,
    save_checkpoint,
)
from v3core.tools.api_get import handle_v3_get
from v3core.tools.api_manage import handle_v3_manage
from v3core.tools.health import _prefetch_self_check, _select_probe_query
from v3core.topic_v2 import (
    TopicConsolidatorV2,
    TopicDossier,
    _plan_topic_compaction_clusters,
    backfill_claims_effective_at,
    compact_bloated_topics,
    extract_explicit_effective_at,
)


# ── 1) Health probe honest query selection ─────────────────────────────────


def test_select_probe_query_samples_topics_and_falls_back():
    class _Cur:
        def __init__(self, mode: str):
            self.mode = mode
            self.closed = False
            self._row = None

        def execute(self, sql, params=None):
            s = str(sql).lower()
            if self.mode == "topics" and "from public.topics" in s:
                self._row = ("PostgreSQL 索引策略",)
            elif self.mode == "explicit" and "from public.explicit_memories" in s:
                self._row = ("记忆系统规则",)
            elif self.mode == "int_row":
                self._row = (1,)
            else:
                self._row = None

        def fetchone(self):
            return self._row

        def close(self):
            self.closed = True

    class _Conn:
        autocommit = True

        def __init__(self, mode: str):
            self.mode = mode

        def cursor(self):
            return _Cur(self.mode)

    assert _select_probe_query(_Conn("topics")) == ("PostgreSQL", "topics")
    assert _select_probe_query(_Conn("explicit")) == ("记忆系统规则", "explicit_memories")
    assert _select_probe_query(_Conn("int_row")) == ("health check", "fallback")
    assert _select_probe_query(_Conn("empty")) == ("health check", "fallback")


def test_prefetch_self_check_reports_sampled_probe_and_lease_ok(monkeypatch):
    class _Cur:
        def execute(self, sql, params=None):
            pass

        def fetchone(self):
            return ("Hippocampus",)

        def close(self):
            pass

    class _Conn:
        autocommit = True

        def cursor(self):
            return _Cur()

    class _Store:
        def __init__(self, conn):
            self._conn = conn

        @contextlib.contextmanager
        def lease(self, timeout=None, *, deadline=None):
            yield self._conn

    seen_queries = []

    def fake_prefetch(query, limit=1, pg=None):
        seen_queries.append(query)
        with pg.lease() as lease:
            cur = lease.connection.cursor()
            cur.execute("SELECT 1")
        return [SimpleNamespace(source_id="t1")]

    monkeypatch.setattr("v3core.prefetch.prefetch", fake_prefetch)
    out = _prefetch_self_check(_Store(_Conn()), object(), pg_connected=True)
    assert seen_queries == ["Hippocampus"]
    assert out["working"] is True
    assert out["hit_count"] == 1
    assert out["probe_query"] == "<redacted>"
    assert "Hippocampus" not in json.dumps(out, ensure_ascii=False)
    assert out["probe_source"] == "topics"
    assert out["lease_probe_ok"] is True
    assert "lease_probe" not in out


# ── 2) Configurable rerank.top_n ───────────────────────────────────────────


def test_rerank_top_n_config_and_validation():
    cfg_default = from_legacy_dict({"storage": {"rerank": {"endpoint": "http://r/v1"}}})
    assert cfg_default.rerank is not None
    assert cfg_default.rerank.top_n == 30
    assert _resolve_rerank_top_n(cfg_default.rerank.to_legacy_dict()) == 30

    cfg_custom = from_legacy_dict({"storage": {"rerank": {"endpoint": "http://r/v1", "top_n": 15}}})
    assert cfg_custom.rerank is not None
    assert cfg_custom.rerank.top_n == 15
    assert _resolve_rerank_top_n(cfg_custom.rerank.to_legacy_dict()) == 15

    assert _resolve_rerank_top_n({"endpoint": "http://r/v1", "top_n": True}, default=30) == 30
    assert _resolve_rerank_top_n({"endpoint": "http://r/v1", "top_n": 0}, default=10) == 10
    assert _resolve_rerank_top_n({"endpoint": ""}) is None

    bad_cfg = from_legacy_dict({"storage": {"rerank": {"endpoint": "http://r/v1", "top_n": 0}}})
    warns = validate_config(bad_cfg)
    assert any("top_n" in w for w in warns)


@pytest.mark.parametrize(
    ("query", "expected"), [
        ("JET SDK 只接受完整文件名，为什么？", 8),
        ("JET SDK", 8),
        ("jet sdk 只接受完整文件名", 8),
        ("只接受完整文件名", 8),
        ("file-import-guide", 8),
        ("JET", 5),
        ("完整文件名", 5),
        ("JET SD", 5),
        ("JET SDKX", 5),
        ("JET JET", 5),
        ("", 5),
    ],
)
def test_explicit_passage_literal_evidence(query, expected):
    import hashlib
    from v3core.explicit_embedding import choose_explicit_passage, passage_phrases

    parts = {
        0: "备份需要完整文件名。操作详见 file-import-guide-old。",
        5: "JET 安装与授权。JET SDKTools 安装指南。",
        8: "文件导入：Jet  sdk 只接受完整文件名，详见 file-import-guide。",
    }
    text = ""
    spans = {}
    for index, part in parts.items():
        digest = hashlib.sha256(part.encode()).hexdigest()
        spans[index] = (index, len(text), len(text) + len(part), digest, 0.55 if index == 5 else 0.3)
        text += part
    chunks = [spans[5], spans[0], spans[8]]
    phrases = passage_phrases(query)
    assert choose_explicit_passage(text, chunks, phrases) == spans[expected]


def test_explicit_passage_ties_and_invalid_alternatives_keep_vector_winner():
    import hashlib
    from v3core.explicit_embedding import choose_explicit_passage, passage_phrases

    parts = ["Deployment.", "JET SDK setup.", "JET SDK examples."]
    content = "".join(parts)
    chunks = []
    for index, text in enumerate(parts):
        start = content.index(text)
        chunks.append((index, start, start + len(text), hashlib.sha256(text.encode()).hexdigest(), 0.6 - index / 10))
    phrases = passage_phrases("JET SDK")
    assert choose_explicit_passage(content, chunks, phrases) == chunks[0]
    assert choose_explicit_passage(content, chunks[:2], phrases) == chunks[1]
    assert choose_explicit_passage(content.replace("setup", "guide"), chunks[:2], phrases) == chunks[0]
    assert choose_explicit_passage(content[:15], chunks[:2], phrases) == chunks[0]


@pytest.mark.parametrize(
    "case", ["strong", "weak", "parent_match", "disallowed_passage", "disallowed_window", "provider_error"],
)
def test_explicit_passage_can_use_the_last_rerank_slot(monkeypatch, case):
    from v3core import recall_pool, rerank

    top_n = 30
    passage = "Relevant passage from an explicit memory"
    first = {
        "memory_id": "mem_best",
        "content": "Full parent memory with unrelated sections\n" + passage,
        "created_at": "2020-01-01T00:00:00Z",
        "cosine": 0.49 if case == "weak" else 0.64,
    }
    if case != "parent_match":
        first["matched_content"] = passage
        first["matched_span"] = {
            "start": len(first["content"]) - len(passage),
            "end": len(first["content"]),
        }
    second = {
        "memory_id": "mem_other",
        "content": "Another parent memory",
        "matched_content": "Another passage",
        "cosine": 0.48 if case == "weak" else 0.59,
    }
    if case == "disallowed_passage":
        first["provenance"] = {"scope": "agent", "agent_id": "local"}
    if case == "disallowed_window":
        second["provenance"] = {"scope": "agent", "agent_id": "local"}

    reader = SimpleNamespace(search_vector=lambda *a, **k: [first, second])
    monkeypatch.setattr(recall_pool, "_active_memory_reader_for", lambda *a, **k: reader)

    # In the disallowed-window case the second memory is just inside the
    # original window, and replacing it would make the batch permissible.
    topic_count = top_n - 1 if case == "disallowed_window" else top_n + 1
    topics = [
        (0.90 - index / 200, {"id": index, "title": f"Topic {index}", "body": f"Topic body {index}"})
        for index in range(topic_count)
    ]
    core = SimpleNamespace(_topic_recall=SimpleNamespace(match=lambda *a, **k: topics))

    payloads = []

    def _mock_post(url, *, json, **kwargs):
        payloads.append(json)
        results = [] if case == "provider_error" else [
            {"index": index, "relevance_score": 0.98 if doc == passage else 0.40}
            for index, doc in reversed(list(enumerate(json["documents"])))
        ]
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"results": results})

    monkeypatch.setattr(rerank.requests, "post", _mock_post)
    fusion = {}
    evidence = {}

    def _record_fusion(source_id, *, post_fusion_position, **kwargs):
        fusion[source_id] = post_fusion_position

    def _record_rerank(source_id, **kwargs):
        evidence.setdefault(source_id, {}).update(kwargs)

    hits, _ = recall_pool.recall_pool(
        "Find the relevant passage",
        core=core,
        q_emb=[1.0],
        # Disable abstention here so un-reranked tail candidates remain in the returned list
        # when verifying last-slot swap and evicted-item tail placement.
        config={"prefetch": {"abstention_enabled": False}},
        include_keyword=False,
        include_card_vector=True,
        include_yin=False,
        include_notes=False,
        rerank_top_n=top_n,
        rerank_cfg={"endpoint": "https://rerank.invalid"},
        limit=topic_count + 2,
        telemetry_source="",
        trace=SimpleNamespace(fusion_position=_record_fusion, rerank_evidence=_record_rerank),
    )
    assert fusion["mem_best"] > top_n
    fused_ids = sorted(fusion, key=fusion.get)
    result_ids = [hit.source_id for hit in hits]
    assert sorted(result_ids) == sorted(fused_ids)

    if case == "disallowed_window":
        assert fused_ids[top_n - 1] == "mem_other"
        assert not payloads
        assert result_ids == fused_ids
        return

    assert len(payloads) == 1
    assert payloads[0]["top_n"] == top_n
    documents = payloads[0]["documents"]
    assert len(documents) == top_n
    assert first["content"] not in documents
    assert second["matched_content"] not in documents
    if case == "strong":
        assert documents[-1] == passage
        assert evidence["mem_best"] == {
            "input_position": top_n,
            "provider_index": top_n - 1,
            "score": 0.98,
        }
        assert hits[0].source_id == "mem_best"
        assert hits[0].content == passage
        assert hits[0].matched_span == first["matched_span"]
        assert result_ids[top_n] == fused_ids[top_n - 1]
    elif case == "provider_error":
        assert documents[-1] == passage
        assert evidence["mem_best"] == {"input_position": top_n}
        assert result_ids == fused_ids
    else:
        assert passage not in documents
        assert "mem_best" not in evidence


@pytest.mark.parametrize(
    ("case", "rank", "score", "decision"), [
        ("in_top", 8, 0.62, None),
        ("first_extra", 9, 0.62, "consider_for_budget"),
        ("next_extra", 10, 0.61, "consider_for_budget"),
        ("boundary", 12, 0.50, "consider_for_budget"),
        ("too_far", 13, 0.62, "outside_window"),
        ("weak_rerank", 9, 0.05, "score_out_of_range"),
        ("weak_vector", 9, 0.62, None),
        ("other_passage", 10, 0.62, "passage_in_top_k"),
        ("provider_error", 9, None, None),
        ("no_room", 9, 0.62, "consider_for_budget"),
    ],
)
def test_injection_can_consider_one_extra_reranked_passage(monkeypatch, caplog, case, rank, score, decision):
    import v3core
    from v3core import V3Core, recall_pool, rerank
    from v3core.injector import MemoryInjector

    passage = "Start\n" + "m" * 3_300 + "\nEnd"
    best = {
        "memory_id": "mem_best", "title": "Best", "content": "Parent only\n" + passage,
        "matched_content": passage, "matched_span": {"start": 12, "end": 12 + len(passage)},
        "cosine": 0.49 if case == "weak_vector" else 0.64,
    }
    # Eight stronger topics put the best vector at fused rank nine on fallback.
    # Age it in the other cases so it competes via the last rerank slot.
    if case not in ("provider_error", "weak_vector"):
        best["created_at"] = "2020-01-01T00:00:00Z"
    others = [
        {"memory_id": f"mem_{i}", "content": f"Other {i}", "cosine": 0.45 - i / 100}
        for i in range(23)
    ]
    if case == "other_passage":
        others[0].update(matched_content="Other 0", matched_span={"start": 0, "end": 7})
    vector_limits = []

    def search_vector(*args, limit, **kwargs):
        vector_limits.append(limit)
        return [best, *others][:limit]

    reader = SimpleNamespace(search_vector=search_vector)
    monkeypatch.setattr(recall_pool, "_active_memory_reader_for", lambda *a, **k: reader)
    topics = [
        (0.90 - i / 100, {"id": i, "title": f"Topic {i}", "body": f"Body {i}"})
        for i in range(8)
    ]
    payloads = []

    def post(url, *, json, **kwargs):
        payloads.append(json)
        results = []
        if score is not None:
            for i, doc in enumerate(json["documents"]):
                value = 0.99 - i / 100 if i < rank - 1 else 0.01
                if doc == passage[:2000]:
                    value = score
                elif case == "other_passage" and doc == "Other 0":
                    value = 1.0
                results.append({"index": i, "relevance_score": value})
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"results": results[::-1]})

    monkeypatch.setattr(rerank.requests, "post", post)
    core = V3Core.__new__(V3Core)
    max_chars = 2_000 if case == "no_room" else 10_000
    core.config = {"inject": {"max_chars": max_chars}, "storage": {"rerank": {"endpoint": "https://rerank.invalid"}}}
    core._topic_recall = SimpleNamespace(match=lambda *a, **k: topics)
    core._pg = object()
    core._injector = MemoryInjector(core)
    monkeypatch.setattr(core._injector, "_get_session_checkpoint", lambda *a: ("", ""))
    monkeypatch.setattr(core, "_compress_yin_to_identity", lambda: "Identity")
    monkeypatch.setattr(core, "_read_situation_overview", lambda: "")
    monkeypatch.setattr(core, "_anchor_expand", lambda *a, **k: [])
    monkeypatch.setattr(core, "_attach_qa_timestamps", lambda text, **k: text)
    monkeypatch.setattr(core, "_recall_yin_segments", lambda *a, **k: "")
    monkeypatch.setattr(v3core, "safe_embed_cfg", lambda config: {"model": "fixture"})
    monkeypatch.setattr(v3core, "call_query_embedding", lambda *a, **k: [1.0])
    real_pool = recall_pool.recall_pool
    selected = []
    returned = []

    def offline_pool(*args, **kwargs):
        kwargs.update(pg=None, include_keyword=False, include_yin=False, include_notes=False,
                      trace=SimpleNamespace(select=selected.append))
        hits, failed = real_pool(*args, **kwargs)
        returned.extend(h.source_id for h in hits)
        return hits, failed

    monkeypatch.setattr(recall_pool, "recall_pool", offline_pool)
    with caplog.at_level("DEBUG", logger="v3core"):
        block = core.build_memory_context("Find the relevant passage")

    assert vector_limits == [30]
    assert len(payloads) == 1 and len(payloads[0]["documents"]) == payloads[0]["top_n"] == 30
    assert selected == returned and len(returned) == 8
    assert ("mem_best" in returned) == (case == "in_top")
    assert len(block) <= max_chars and "Parent only" not in block
    assert ("Other " in block) == (case == "other_passage")
    if decision:
        assert f"source_id=mem_best rank={rank} rerank_score={score:.4f} decision={decision}" in caplog.text
    else:
        assert "explicit memory injection source_id=mem_best" not in caplog.text
    if case in ("in_top", "first_extra", "next_extra", "boundary"):
        assert block.count(f"[主动记忆] Best\n{passage}") == 1
    else:
        assert "Start" not in block
    if case == "no_room":
        assert "exceeds remaining injection budget source_id=mem_best" in caplog.text


@pytest.mark.parametrize(
    ("case", "max_chars"), [
        ("overflow", 10_000),
        ("borrow_tail", 10_000),
        ("later_fits", 10_000),
        ("insufficient", 6_500),
        ("already_fits", 7_000),
    ],
)
def test_selected_explicit_passage_uses_remaining_hermes_injection_budget(monkeypatch, caplog, case, max_chars):
    import v3core
    from v3core import V3Core, recall_pool
    from v3core.injector import MemoryInjector
    from v3core.types import RecallHit

    identity = "Identity\n" + "I" * 900
    situation = "Situation\n" + "S" * 700
    checkpoint = "Checkpoint\n" + "C" * 800
    yin = "Yin\n" + "Y" * 400
    if case in ("borrow_tail", "later_fits"):
        # Reserve enough yin to leave the passage 270 chars short after QA.
        yin += "Y" * 2_030
    large_anchor = "Large anchor\n" + "A" * 5_000
    small_anchor = "Small anchor\n" + "a" * 400
    passage = "Passage begin\n" + "m" * 3_300 + "\nPassage end"
    second_passage_size = 4_000 if case in ("borrow_tail", "insufficient") else 1_500
    second_passage = "Second passage\n" + "n" * second_passage_size
    qa_contents = [f"QA {i} " + "q" * size for i, size in enumerate((1_000, 460, 250, 250))]

    hits = [
        RecallHit(f"qa_{i}", "", text[:200], kind="qa", content=text)
        for i, text in enumerate(qa_contents)
    ]
    hits.extend([
        RecallHit("topic_1", "Topic one", "", kind="topic", content="T" * 1_000),
        RecallHit("topic_2", "Topic two", "", kind="topic", content="t" * 800),
        RecallHit(
            "mem_best", "Selected memory", passage[:200], kind="active_memory",
            content=passage, matched_span={"start": 0, "end": len(passage)},
        ),
        RecallHit(
            "mem_other", "Another memory", second_passage[:200], kind="active_memory",
            content=second_passage, matched_span={"start": 0, "end": len(second_passage)},
        ),
    ])
    if case == "already_fits":
        hits.insert(0, hits.pop(6))

    core = V3Core.__new__(V3Core)
    core.config = {"inject": {"max_chars": max_chars, "qa": 4}}
    core._topic_recall = object()
    core._pg = object()
    core._injector = MemoryInjector(core)
    monkeypatch.setattr(core._injector, "_get_session_checkpoint", lambda *a: ("checkpoint-fixture", checkpoint))
    monkeypatch.setattr(core, "_compress_yin_to_identity", lambda: identity)
    monkeypatch.setattr(core, "_read_situation_overview", lambda: situation)
    monkeypatch.setattr(core, "_anchor_expand", lambda *a, **k: [large_anchor, small_anchor])
    monkeypatch.setattr(core, "_attach_qa_timestamps", lambda text, **k: text)
    monkeypatch.setattr(core, "_recall_yin_segments", lambda *a, **k: yin)
    monkeypatch.setattr(v3core, "safe_embed_cfg", lambda config: {"model": "fixture"})
    monkeypatch.setattr(v3core, "call_query_embedding", lambda *a, **k: [1.0])
    monkeypatch.setattr(recall_pool, "recall_pool", lambda *a, **k: (hits, False))

    with caplog.at_level("DEBUG", logger="v3core"):
        block = core.build_memory_context("Find a passage")

    assert len(block) <= max_chars
    for unit in [identity, situation, checkpoint, yin]:
        assert unit in block
    if case == "borrow_tail":
        assert all(text in block for text in qa_contents[:2])
        assert all(text not in block for text in qa_contents[2:])
        assert "needed_chars=3351 remaining_chars=3081 released_chars=524 released_units=2" in caplog.text
    elif case != "already_fits":
        for unit in [small_anchor, *qa_contents]:
            assert unit in block
    assert large_anchor not in block
    if case == "insufficient":
        assert "[主动记忆]" not in block
        assert "source_id=mem_best needed_chars=" in caplog.text
        assert "releasing QA tail" not in caplog.text
    elif case == "later_fits":
        assert f"[主动记忆] Another memory\n{second_passage}" in block
        assert passage not in block
        assert "releasing QA tail" not in caplog.text
    else:
        assert f"[主动记忆] Selected memory\n{passage}" in block
        assert block.count("[主动记忆]") == 1
        assert second_passage not in block


# ── 3) Session Checkpoints lifecycle (list / delete / prune) ───────────────


def test_session_checkpoint_list_delete_prune_local_and_tools(tmp_path):
    now = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    for i in range(4):
        cp = SessionCheckpoint(
            checkpoint_id=f"cp_a_{i}",
            session_id="sess_a",
            goal=f"goal a {i}",
            created_at=(now - timedelta(days=10 - i * 3)).isoformat(),
            scope="session",
        )
        save_checkpoint(cp, state_dir=tmp_path)
    save_checkpoint(
        SessionCheckpoint(
            checkpoint_id="cp_b_0",
            session_id="sess_b",
            goal="goal b",
            project_id="proj_x",
            scope="project",
            created_at=now.isoformat(),
        ),
        state_dir=tmp_path,
    )

    unscoped_cps = list_checkpoints("*", state_dir=tmp_path, limit=20)
    assert len(unscoped_cps) == 4
    all_cps = list_checkpoints("*", state_dir=tmp_path, limit=20, unrestricted=True)
    assert len(all_cps) == 5
    proj_cps = list_checkpoints("*", state_dir=tmp_path, limit=20, project_id="proj_x", scope="project")
    assert [c.checkpoint_id for c in proj_cps] == ["cp_b_0"]

    dry_prune = prune_checkpoints(
        session_id="sess_a",
        keep_last_n=2,
        max_age_days=5,
        dry_run=True,
        state_dir=tmp_path,
        now=now,
    )
    assert dry_prune["dry_run"] is True
    assert dry_prune["matched_count"] == 2
    assert dry_prune["pruned_count"] == 0
    assert len(list_checkpoints("sess_a", state_dir=tmp_path, limit=10)) == 4

    apply_prune = prune_checkpoints(
        session_id="sess_a",
        keep_last_n=2,
        max_age_days=5,
        dry_run=False,
        state_dir=tmp_path,
        now=now,
    )
    assert apply_prune["dry_run"] is False
    assert apply_prune["pruned_count"] == 2
    assert [c.checkpoint_id for c in list_checkpoints("sess_a", state_dir=tmp_path, limit=10)] == ["cp_a_3", "cp_a_2"]

    # Unscoped delete cannot remove a project-scoped checkpoint; matching scope can.
    unscoped_del = delete_checkpoint("cp_b_0", state_dir=tmp_path)
    assert unscoped_del["success"] is True and unscoped_del["deleted"] is False
    del_res = delete_checkpoint("cp_b_0", state_dir=tmp_path, project_id="proj_x")
    assert del_res["success"] is True and del_res["deleted"] is True
    assert list_checkpoints("sess_b", state_dir=tmp_path, limit=10, project_id="proj_x") == []

    # Wire check through v3_get / v3_manage using a minimal core stub
    class _CoreStub:
        _active_session_id = "sess_a"

        def list_session_checkpoints(self, session_id="", *, limit=5, all_sessions=False, **kw):
            return [c.to_dict() for c in list_checkpoints("*" if all_sessions else session_id, state_dir=tmp_path, limit=limit)]

        def delete_session_checkpoint(self, cid, *, session_id=""):
            return delete_checkpoint(cid, session_id=session_id, state_dir=tmp_path)

        def prune_session_checkpoints(self, **kw):
            return prune_checkpoints(state_dir=tmp_path, now=now, **kw)

    stub = _CoreStub()
    got = json.loads(handle_v3_get({"target": "checkpoints", "limit": 10}, core=stub))
    assert got["success"] is True and got["count"] == 2

    managed_prune = json.loads(
        handle_v3_manage({"action": "checkpoint_prune", "session_id": "sess_a", "keep_last_n": 1, "dry_run": False}, core=stub)
    )
    assert managed_prune["pruned_count"] == 1
    managed_del = json.loads(
        handle_v3_manage({"action": "checkpoint_delete", "checkpoint_id": "cp_a_3"}, core=stub)
    )
    assert managed_del["deleted"] is True


def test_session_checkpoint_cli_list_delete_prune(tmp_path, monkeypatch, capsys):
    save_checkpoint(
        SessionCheckpoint(checkpoint_id="cp_cli_1", session_id="s_cli", goal="g1", created_at="2026-12-01T00:00:00+00:00"),
        state_dir=tmp_path,
    )
    save_checkpoint(
        SessionCheckpoint(checkpoint_id="cp_cli_2", session_id="s_cli", goal="g2", created_at="2026-12-08T00:00:00+00:00"),
        state_dir=tmp_path,
    )
    monkeypatch.setattr("v3core.config.resolve_config", lambda: {"basePath": str(tmp_path)})
    monkeypatch.setattr("v3core.config._resolve_data_dir", lambda cfg: tmp_path)

    assert cp_main(["--list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert [x["checkpoint_id"] for x in listed] == ["cp_cli_2", "cp_cli_1"]

    assert cp_main(["--prune", "--keep-last-n", "1", "--apply", "--json"]) == 0
    pruned = json.loads(capsys.readouterr().out)
    assert pruned["pruned_count"] == 1 and pruned["pruned_checkpoint_ids"] == ["cp_cli_1"]

    assert cp_main(["--delete", "cp_cli_2", "--json"]) == 0
    deleted = json.loads(capsys.readouterr().out)
    assert deleted["deleted"] is True


# ── 4) Topic V2 automatic effective_at extraction & backfill ───────────────


def test_extract_explicit_effective_at_fail_closed():
    anchor = "2026-12-08T10:30:00+08:00"
    assert extract_explicit_effective_at("自 2026-11-15 起切换到 PgPool", anchor_ts=anchor) == "2026-11-15T00:00:00+00:00"
    assert extract_explicit_effective_at("Effective from 2026-10-01 we use Redis", anchor_ts=anchor) == "2026-10-01T00:00:00+00:00"
    assert extract_explicit_effective_at("从今天起改用 Dragonfly", anchor_ts=anchor) == "2026-12-08T02:30:00+00:00"
    assert extract_explicit_effective_at("Effective immediately we switch to v4", anchor_ts=anchor) == "2026-12-08T02:30:00+00:00"
    assert extract_explicit_effective_at("精确时间戳 2026-11-20T09:00:00Z 生效", anchor_ts=anchor) == "2026-11-20T09:00:00+00:00"
    # Invalid calendar date or plain undated statement MUST fail-closed to ""
    assert extract_explicit_effective_at("自 2026-02-30 起启用", anchor_ts=anchor) == ""
    assert extract_explicit_effective_at("系统采用 PostgreSQL 16 存储向量", anchor_ts=anchor) == ""
    assert extract_explicit_effective_at("从今天起改用 Dragonfly", anchor_ts="") == ""


def test_phase1_propagates_effective_at_and_preserves_on_supersede():
    consolidator = TopicConsolidatorV2(
        embed_fn=lambda text: [1.0, 0.0],
        llm_fn=None,
        auto_effective_at=True,
    )
    dossiers: list[TopicDossier] = []
    n1 = consolidator.distill_qa(
        {
            "id": 101,
            "question": "缓存用什么？",
            "answer": "自 2026-11-01 起系统采用 Redis-Cache。",
            "timestamp": "2026-11-01T08:00:00+00:00",
        },
        dossiers,
    )
    assert n1 is not None and n1.effective_at == "2026-11-01T00:00:00+00:00"
    d1 = consolidator.apply_note(n1, dossiers)
    assert d1 is not None and d1.current_claims[0].effective_at == "2026-11-01T00:00:00+00:00"

    assistant_only = consolidator.distill_qa(
        {
            "id": 102,
            "question": "缓存改了吗？",
            "answer": "从今天起废弃 Redis-Cache，改为 Dragonfly-Cluster。",
            "timestamp": "2026-12-01T09:00:00+00:00",
        },
        dossiers,
    )
    assert assistant_only is not None and assistant_only.action == "skip"
    assert assistant_only.effective_at == ""
    assert consolidator.apply_note(assistant_only, dossiers) is None
    assert not d1.superseded_claims

    n2 = consolidator.distill_qa(
        {
            "id": 102,
            "question": "从今天起废弃 Redis-Cache，改为 Dragonfly-Cluster。",
            "answer": "已记录。",
            "timestamp": "2026-12-01T09:00:00+00:00",
        },
        dossiers,
    )
    assert n2 is not None and n2.effective_at == "2026-12-01T09:00:00+00:00"
    d2 = consolidator.apply_note(n2, dossiers)
    assert d2 is not None
    assert d2.current_claims[0].effective_at == "2026-12-01T09:00:00+00:00"
    assert d2.superseded_claims[0].effective_at == "2026-11-01T00:00:00+00:00"


# ── 5) Temporal intent routing in claim_recall ─────────────────────────────


def test_classify_temporal_intent_and_claim_recall_routing():
    ref = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    assert classify_temporal_intent("PostgreSQL 连接池怎么配？", now=ref).mode == "normal"
    assert classify_temporal_intent("现在缓存方案采用什么？", now=ref).mode == "latest"
    assert classify_temporal_intent("以前为什么放弃 Memcached？", now=ref).mode == "historical"

    tr = classify_temporal_intent("上个月缓存做了什么变更？", now=ref)
    assert tr.mode == "time_range"
    assert tr.from_ts == "2026-11-01T00:00:00+00:00"
    assert tr.to_ts == "2026-11-30T23:59:59+00:00"

    claims = [
        {
            "claim_id": "c_old",
            "topic_id": "t1",
            "claim_text": "缓存采用 Valkey-Alpha",
            "kind": "decision",
            "status": "active",
            "effective_at": "2026-10-05T00:00:00+00:00",
            "updated_at": "2026-10-05T00:00:00+00:00",
            "evidence_qa_ids": [1],
        },
        {
            "claim_id": "c_nov",
            "topic_id": "t1",
            "claim_text": "缓存采用 Dragonfly-Nov",
            "kind": "decision",
            "status": "active",
            "effective_at": "2026-11-15T00:00:00+00:00",
            "updated_at": "2026-11-15T00:00:00+00:00",
            "evidence_qa_ids": [2],
        },
        {
            "claim_id": "c_sup",
            "topic_id": "t1",
            "claim_text": "早期采用 Memcached-Legacy",
            "kind": "decision",
            "status": "superseded",
            "supersede_reason": "集群扩容受限",
            "superseded_at": "2026-10-05T00:00:00+00:00",
            "evidence_qa_ids": [0],
        },
    ]

    # Normal / latest / time_range MUST NEVER leak superseded claims!
    sel_latest = select_relevant_claims("现在缓存采用什么？", claims, now=ref)
    assert [c["claim_id"] for c in sel_latest] == ["c_nov", "c_old"]
    assert all(c["status"] == "active" for c in sel_latest)

    sel_nov = select_relevant_claims("上个月缓存方案", claims, now=ref)
    assert sel_nov[0]["claim_id"] == "c_nov"
    assert all(c["status"] == "active" for c in sel_nov)

    # Historical explicitly surfaces superseded claims in a separate section
    sup_sel = select_historical_superseded_claims("以前为什么放弃 Memcached？", claims)
    assert [s["claim_id"] for s in sup_sel] == ["c_sup"]
    rendered = format_claim_enriched_topic_content("缓存", "", sel_latest, superseded_claims=sup_sel)
    assert "核心结论 (Active Claims):" in rendered
    assert "历史演变 (Superseded):" in rendered
    assert "集群扩容受限" in rendered


# ── 6) Bloated-topic compaction clustering & numeric guard ─────────────────


def test_compaction_clustering_preserves_numeric_diffs_and_lineage():
    claims = [
        {
            "claim_id": "c_seed",
            "claim_text": "网关服务部署在本地节点并开启健康检查",
            "kind": "legacy_seed",
            "effective_at": "",
            "updated_at": "2026-11-01T00:00:00+00:00",
            "evidence_qa_ids": [],
        },
        {
            "claim_id": "c_dup_1",
            "claim_text": "网关服务部署在本地节点，并开启健康检查。",
            "kind": "fact",
            "effective_at": "2026-11-10T00:00:00+00:00",
            "updated_at": "2026-11-10T00:00:00+00:00",
            "evidence_qa_ids": [10, 11],
        },
        {
            "claim_id": "c_dup_2",
            "claim_text": "网关服务部署在本地节点并开启健康检查",
            "kind": "fact",
            "effective_at": "",
            "updated_at": "2026-11-05T00:00:00+00:00",
            "evidence_qa_ids": [9],
        },
        {
            "claim_id": "c_port_8080",
            "claim_text": "网关监听端口 8080 对外提供服务",
            "kind": "fact",
            "effective_at": "",
            "updated_at": "2026-11-10T00:00:00+00:00",
            "evidence_qa_ids": [12],
        },
        {
            "claim_id": "c_port_9090",
            "claim_text": "网关监听端口 9090 对外提供服务",
            "kind": "fact",
            "effective_at": "",
            "updated_at": "2026-11-11T00:00:00+00:00",
            "evidence_qa_ids": [13],
        },
    ]
    plans = _plan_topic_compaction_clusters(claims)
    assert len(plans) == 1
    assert plans[0]["winner_claim_id"] == "c_dup_1"
    assert set(plans[0]["loser_claim_ids"]) == {"c_seed", "c_dup_2"}


def test_topics_v2_cli_forwards_backfill_and_compact_flags(monkeypatch):
    seen: list[list[str]] = []

    def fake_topic_v2_main(argv):
        seen.append(list(argv))
        return 0

    monkeypatch.setattr("v3core.topic_v2.main", fake_topic_v2_main)
    monkeypatch.setattr(
        "sys.argv",
        ["v3-core", "topics-v2", "--compact", "--apply", "--bloat-threshold", "15", "--topic-id", "t_1", "--json"],
    )
    try:
        cli_main.main()
    except SystemExit as exc:
        assert exc.code == 0
    assert seen == [["--compact", "--apply", "--topic-id", "t_1", "--bloat-threshold", "15", "--json"]]

    seen.clear()
    monkeypatch.setattr("sys.argv", ["v3-core", "topics-v2", "--backfill-effective-at", "--limit", "50"])
    try:
        cli_main.main()
    except SystemExit as exc:
        assert exc.code == 0
    assert seen == [["--limit", "50", "--backfill-effective-at"]]


def test_backfill_and_compact_fail_open_without_pg():
    bf = backfill_claims_effective_at(None)
    assert bf["available"] is False and bf["reason"] == "pg_unavailable"
    comp = compact_bloated_topics(None)
    assert comp["available"] is False and comp["reason"] == "pg_unavailable"


# ── 7) v4.11.1 regressions: historical quota, latest regex, prefetch JSON, future guard ──


def test_v4111_historical_quota_preserved_on_dense_topic():
    active_claims = [
        {
            "claim_id": f"c_act_{i}",
            "claim_text": f"活跃结论条目 #{i}：详细记录了系统当前的配置参数、连接池上限与路由策略细节" * 2,
            "effective_at": "2026-12-01T00:00:00+00:00",
            "evidence_qa_ids": [100 + i],
        }
        for i in range(16)
    ]
    superseded_claims = [
        {
            "claim_id": "c_sup_1",
            "claim_text": "早期使用单连接直连方案",
            "supersede_reason": "连接风暴导致超时",
            "superseded_at": "2026-10-15T00:00:00+00:00",
        },
        {
            "claim_id": "c_sup_2",
            "claim_text": "中期使用固定 3 秒 CRL 预算",
            "supersede_reason": "冷启动首轮命中被截断",
            "superseded_at": "2026-11-20T00:00:00+00:00",
        },
    ]
    rendered = format_claim_enriched_topic_content(
        "高密度主题",
        "主题摘要信息",
        active_claims,
        max_chars=1200,
        superseded_claims=superseded_claims,
    )
    assert len(rendered) <= 1200
    assert "历史演变 (Superseded):" in rendered
    assert "连接风暴导致超时" in rendered
    assert "冷启动首轮命中被截断" in rendered


def test_v4111_latest_regex_and_future_date_guard():
    ref = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
    assert classify_temporal_intent("最新的召回方案是什么", now=ref).mode == "latest"
    assert classify_temporal_intent("最新的决定是什么？", now=ref).mode == "latest"
    assert classify_temporal_intent("最新的代理配置怎么改", now=ref).mode == "latest"
    assert classify_temporal_intent("PostgreSQL 连接池怎么配？", now=ref).mode == "normal"

    # Reject expiry ("截至") and future effective dates by default
    anchor = "2026-12-08T10:00:00+00:00"
    assert extract_explicit_effective_at("截至 2027-01-06 有效的临时规则", anchor_ts=anchor, now=ref) == ""
    assert extract_explicit_effective_at("自 2027-01-06 起切换新网关", anchor_ts=anchor, now=ref) == ""
    assert (
        extract_explicit_effective_at("自 2027-01-06 起切换新网关", anchor_ts=anchor, now=ref, allow_future=True)
        == "2027-01-06T00:00:00+00:00"
    )
    assert extract_explicit_effective_at("截至 2026-11-15 有效的临时规则", anchor_ts=anchor, now=ref) == ""


def test_v4111_prefetch_json_exposes_temporal_and_superseded_fields(monkeypatch, tmp_path):
    from v3core import V3Core

    class _DummyCore:
        _config = {"basePath": str(tmp_path)}
        config = _config
        pg = None
        _pg_pool = None
        _pg_was_connected = False
        store = SimpleNamespace(get_index=lambda: {"files": {}})
        _prefetch_impl = V3Core._prefetch_impl

        def _active_read_context(self):
            return None

        def _admit_outer_reader(self, deadline):
            return None

    dummy = _DummyCore()
    topic_hit = SimpleNamespace(
        source_id="topic_t_hist",
        title="召回演进",
        rrf_score=0.95,
        kind="topic",
        content_preview="核心结论...\n历史演变 (Superseded):"[:200],
        content="核心结论 (Active Claims):\n- 使用新方案\n历史演变 (Superseded):\n- [已替代] 旧方案 (reason: 延迟过高)",
        temporal_intent="historical",
        active_claims=[{"claim_id": "c1", "claim_text": "使用新方案", "effective_at": None, "evidence_qa_ids": [1]}],
        superseded_claims=[
            {
                "claim_id": "c0",
                "claim_text": "旧方案",
                "supersede_reason": "延迟过高",
                "superseded_at": "2026-11-01T00:00:00+00:00",
            }
        ],
    )
    qa_hit = SimpleNamespace(
        source_id="qa_99",
        title="QA",
        rrf_score=0.5,
        kind="qa",
        content_preview="qa preview",
        content="qa full body",
    )

    monkeypatch.setattr("v3core.recall_pool.recall_pool", lambda *a, **kw: ([topic_hit, qa_hit], False))
    monkeypatch.setattr("v3core.safe_embed_cfg", lambda cfg: None)
    cards = V3Core.prefetch(dummy, "以前为什么放弃旧方案？", limit=5, fmt="json", record_telemetry=False)
    assert isinstance(cards, list) and len(cards) == 2
    assert cards[0]["temporal_intent"] == "historical"
    assert cards[0]["superseded_claims"][0]["supersede_reason"] == "延迟过高"
    assert "历史演变 (Superseded):" in cards[0]["content"]
    assert "content" not in cards[1]
    assert "superseded_claims" not in cards[1]


# ── 8) v4.11.2 regressions: LLM grounding guard & handle_v3_prefetch parity ──


def test_v4112_effective_at_rejects_query_params_and_ungrounded_llm_dates():
    ref = datetime(2026, 12, 9, 1, 30, tzinfo=timezone.utc)
    anchor = "2026-12-09T01:00:00+08:00"

    # Query params / log timestamps MUST be rejected
    assert extract_explicit_effective_at("查询 as_of=2026-12-09T00:00:00+08:00 核查结果", anchor_ts=anchor, now=ref) == ""
    assert extract_explicit_effective_at("updated_at=2026-12-08T17:27:34Z 记录", anchor_ts=anchor, now=ref) == ""
    assert extract_explicit_effective_at("于 2026-12-08 查了一次日志", anchor_ts=anchor, now=ref) == ""
    assert (
        extract_explicit_effective_at(
            "2026-12-01 这是一段很长很长很长很长很长很长很长的背景说明然后才说启用了新模块",
            anchor_ts=anchor,
            now=ref,
        )
        == ""
    )

    # Valid adjacent cues still pass
    assert (
        extract_explicit_effective_at("商务部第 48 号公告技术出口前登记要求 2026-10-16 生效", anchor_ts=anchor, now=ref)
        == "2026-10-16T00:00:00+00:00"
    )

    # Phase 1 LLM returning ungrounded/param/future effective_at MUST be rejected
    def bad_llm(_msgs):
        return json.dumps(
            {
                "action": "create",
                "topic_title": "核查记录",
                "update_type": "add",
                "claim_text": "核查 timeline 参数",
                "effective_at": "2026-12-09T00:00:00+08:00",
                "keywords": ["timeline"],
            }
        )

    c_bad = TopicConsolidatorV2(
        embed_fn=lambda _t: [1.0, 0.0],
        llm_fn=bad_llm,
        auto_effective_at=True,
    )
    n_bad = c_bad.distill_qa(
        {
            "id": 901,
            "question": "核查结果如何？",
            "answer": "执行 v3_get(target='topic_timeline', as_of=2026-12-09T00:00:00+08:00) 验证通过。",
            "timestamp": anchor,
        },
        [],
    )
    assert n_bad is not None and n_bad.effective_at == ""

    def good_llm(_msgs):
        return json.dumps(
            {
                "action": "create",
                "topic_title": "公告",
                "update_type": "add",
                "claim_text": "第 48 号公告 2026-10-16 生效",
                "effective_at": "2026-10-16T00:00:00+00:00",
                "keywords": ["公告"],
            }
        )

    c_good = TopicConsolidatorV2(
        embed_fn=lambda _t: [1.0, 0.0],
        llm_fn=good_llm,
        auto_effective_at=True,
    )
    n_good = c_good.distill_qa(
        {
            "id": 902,
            "question": "第 48 号公告何时生效？",
            "answer": "第 48 号公告 2026-10-16 生效。",
            "timestamp": anchor,
        },
        [],
    )
    assert n_good is not None and n_good.effective_at == "2026-10-16T00:00:00+00:00"


def test_v4112_handle_v3_prefetch_aligns_temporal_and_superseded_fields(monkeypatch):
    from v3core.tools import handle_v3_prefetch

    class _FakeCur:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=None):
            s = " ".join(str(sql).lower().split())
            if "to_regclass('public.topic_claims')" in s:
                self._one = ("public.topic_claims", "public.topic_claim_evidence")
            else:
                self._rows = [
                    (
                        "c_act_1",
                        "t_align",
                        "当前使用 PgPool 连接池",
                        "decision",
                        "active",
                        "2026-12-01T00:00:00+00:00",
                        "2026-12-01T00:00:00+00:00",
                        "",
                        "",
                        None,
                        [10],
                    ),
                    (
                        "c_sup_1",
                        "t_align",
                        "早期单连接直连",
                        "decision",
                        "superseded",
                        None,
                        "2026-10-01T00:00:00+00:00",
                        "c_act_1",
                        "并发连接风暴",
                        "2026-12-01T00:00:00+00:00",
                        [5],
                    ),
                ]

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._rows

    class _FakePool:
        @contextlib.contextmanager
        def lease(self, timeout=5.0):
            yield SimpleNamespace(connection=SimpleNamespace(cursor=lambda: _FakeCur()))

    from v3core.topic_recall import TopicRecall as _RealTopicRecall

    _real_enrich = _RealTopicRecall.enrich_matches_with_claims

    class _FakeTopicRecall:
        def __init__(self, embed_cfg=None, pool=None):
            self._pool = pool

        def match(self, query, top_k=5):
            return [(0.92, {"id": "t_align", "title": "连接池", "summary": "", "body": "raw"})]

        def enrich_matches_with_claims(self, query, matches, **kw):
            return _real_enrich(self, query, matches, **kw)

    monkeypatch.setattr("v3core.topic_recall.TopicRecall", _FakeTopicRecall)
    monkeypatch.setattr("v3core.embedding.safe_embed_cfg", lambda cfg: {"endpoint": "http://e"})

    raw = handle_v3_prefetch(
        {"query": "以前为什么放弃单连接直连？", "format": "json"},
        effective_config={},
        pool=_FakePool(),
    )
    payload = json.loads(raw)
    assert payload["success"] is True
    assert payload["count"] == 1
    card = payload["cards"][0]
    assert card["temporal_intent"] == "historical"
    assert card["superseded_claims"][0]["supersede_reason"] == "并发连接风暴"
    assert "历史演变 (Superseded):" in card["content"]


def test_v4113_historical_intent_allows_intervening_topic_nouns():
    assert classify_temporal_intent("以前 stream-up 方案为什么被证伪").mode == "historical"
    assert classify_temporal_intent("v2rayN stream-up 以前为什么被证伪").mode == "historical"
    assert classify_temporal_intent("为什么 stream-up 会被证伪").mode == "historical"
    assert classify_temporal_intent("今天天气怎么样").mode == "normal"


def test_v4121_effective_at_ignores_identifiers_negation_and_code_spans():
    ref = datetime(2026, 12, 9, 16, 0, tzinfo=timezone.utc)
    anchor = "2026-12-09T15:00:00+00:00"
    neg = [
        "c_19866_51 的 effective_at 2026-12-08 16:00 已清理",
        "effective_at_count 从 0 变成 6，2026-12-08 新写入一条",
        "4.12.0 重启未生效，包 2026-12-08 已就绪",
        "新网关尚未启用，计划日期 2026-11-20",
        'timeline basis="effective" 查询 2026-12-08 的结果',
        "结果：`'2026-12-08T00:00:00+00:00' <- 升级于 2026-12-08 生效`",
        "```\n2026-12-08 生效\n```",
        "The new policy is not effective yet, drafted 2026-11-01",
    ]
    for text in neg:
        assert extract_explicit_effective_at(text, anchor_ts=anchor, now=ref) == "", text
    assert (
        extract_explicit_effective_at("商务部第 48 号公告技术出口前登记要求 2026-10-16 生效", anchor_ts=anchor, now=ref)
        == "2026-10-16T00:00:00+00:00"
    )
    assert extract_explicit_effective_at("自 2026-11-15 起切换到 PgPool", anchor_ts=anchor, now=ref) == "2026-11-15T00:00:00+00:00"
    assert extract_explicit_effective_at("该方案 2026-11-15 起实施", anchor_ts=anchor, now=ref) == "2026-11-15T00:00:00+00:00"
    assert (
        extract_explicit_effective_at("Effective from 2026-10-01 we use Redis", anchor_ts=anchor, now=ref)
        == "2026-10-01T00:00:00+00:00"
    )


# ── 9) v4.12.2: auto_effective_at default off + 21-case freeze suite ──────


def test_v4122_auto_effective_at_config_defaults_and_boolean_only(monkeypatch, tmp_path):
    from v3core import V3Core
    from v3core.tools.topic_maintain_tool import handle_v3_topic_maintain

    assert PrefetchConfig().topic_v2_auto_effective_at is False
    cfg_default = from_legacy_dict({})
    assert cfg_default.prefetch.topic_v2_auto_effective_at is False
    assert cfg_default.topic_v2 == {}
    assert resolve_topic_v2_auto_effective_at(None) is False
    assert resolve_topic_v2_auto_effective_at(cfg_default) is False

    cfg_on = from_legacy_dict({"topic_v2": {"auto_effective_at": "on"}})
    assert cfg_on.topic_v2["auto_effective_at"] is True
    assert cfg_on.prefetch.topic_v2_auto_effective_at is True
    assert resolve_topic_v2_auto_effective_at(cfg_on) is True
    assert cfg_on.to_legacy_dict()["topic_v2"]["auto_effective_at"] is True

    # Non-boolean enum strings fail closed to False (strict boolean surface only)
    cfg_invalid = from_legacy_dict({"topic_v2": {"auto_effective_at": "strict"}})
    assert cfg_invalid.topic_v2["auto_effective_at"] is False
    assert cfg_invalid.prefetch.topic_v2_auto_effective_at is False
    assert resolve_topic_v2_auto_effective_at(cfg_invalid) is False
    assert resolve_topic_v2_auto_effective_at({"topic_v2": {"auto_effective_at": "llm_quoted"}}) is False

    seen: list[bool] = []
    monkeypatch.setattr(
        "v3core.topic_v2.consolidate_pg_incremental",
        lambda *a, **kw: seen.append(bool(kw.get("auto_effective_at"))) or {"processed_qas": 0},
    )

    core = V3Core.__new__(V3Core)
    core._config = from_legacy_dict({"basePath": str(tmp_path)})
    core._pg = object()
    core.consolidate_topics_v2(embed_fn=lambda _t: [1.0, 0.0], llm_fn=lambda _m: '{"action":"skip"}')
    handle_v3_topic_maintain(
        {"dry_run": False},
        pool=object(),
        effective_config=core._config,
        embed_fn=lambda _t: [1.0, 0.0],
        llm_fn=lambda _m: '{"action":"skip"}',
    )

    core._config = from_legacy_dict({"basePath": str(tmp_path), "topic_v2": {"auto_effective_at": True}})
    core.consolidate_topics_v2(embed_fn=lambda _t: [1.0, 0.0], llm_fn=lambda _m: '{"action":"skip"}')
    handle_v3_topic_maintain(
        {"dry_run": False},
        pool=object(),
        effective_config=core._config,
        embed_fn=lambda _t: [1.0, 0.0],
        llm_fn=lambda _m: '{"action":"skip"}',
    )
    assert seen == [False, False, True, True]


def test_v4122_default_off_bypasses_extractor_and_writes_no_effective_at(monkeypatch):
    import v3core.topic_v2 as tv2

    calls: list[str] = []

    def _forbid_extract(*args, **kwargs):
        calls.append(str(args[0] if args else ""))
        raise AssertionError("extract_explicit_effective_at must not run when auto_effective_at=False")

    monkeypatch.setattr(tv2, "extract_explicit_effective_at", _forbid_extract)

    anchor = "2026-12-09T15:00:00+00:00"
    det_consolidator = TopicConsolidatorV2(embed_fn=lambda _t: [1.0, 0.0], llm_fn=None)
    assert det_consolidator.auto_effective_at is False
    det_note = det_consolidator.distill_qa(
        {
            "id": 1001,
            "question": "缓存用什么？",
            "answer": "自 2026-11-01 起系统采用 Redis-Cache。",
            "timestamp": anchor,
        },
        [],
    )
    assert det_note is not None and det_note.effective_at == ""
    det_dossier = det_consolidator.apply_note(det_note, [])
    assert det_dossier is not None and det_dossier.current_claims[0].effective_at == ""

    llm_consolidator = TopicConsolidatorV2(
        embed_fn=lambda _t: [1.0, 0.0],
        llm_fn=lambda _m: json.dumps(
            {
                "action": "create",
                "topic_title": "验收记录",
                "update_type": "add",
                "claim_text": "如果 2026-12-08 生效了，那么清理就该在之后",
                "effective_at": "2026-12-08T00:00:00+00:00",
                "keywords": ["验收"],
            }
        ),
    )
    llm_note = llm_consolidator.distill_qa(
        {
            "id": 1002,
            "question": "如果 2026-12-08 生效了怎么处理？",
            "answer": "（2026-12-08 16:00，updated 2026-12-09 16:11Z），系 4.12.0 掩码上线前写入。",
            "timestamp": anchor,
        },
        [],
    )
    assert llm_note is not None and llm_note.effective_at == ""
    llm_dossier = llm_consolidator.apply_note(llm_note, [])
    assert llm_dossier is not None and llm_dossier.current_claims[0].effective_at == ""
    assert calls == []


_V4122_ADVERSARIAL_ANCHOR = "2026-12-09T15:00:00+00:00"
_V4122_ADVERSARIAL_NOW = datetime(2026, 12, 9, 16, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "text",
    [
        "updated_at=2026-12-08T00:00:00Z 升级检查",
        "created_at: 2026-12-08 已记录",
        "timestamp=2026-12-08 16:00:00Z 执行上线",
        "区间 2026-12-01 到 2026-12-08 共 7 天",
        "`2026-12-08 生效` 只是示例",
        "```\n2026-12-08 生效\n```",
        "该规则尚未生效，日期 2026-12-08",
        "not yet effective, review 2026-12-08",
        'c_19871_54 basis="effective" effective_at_count=5 (2026-12-08)',
        pytest.param(
            "（2026-12-08 16:00，updated 2026-12-09 16:11Z），系 4.12.0 掩码上线前写入",
            marks=pytest.mark.xfail(
                strict=True,
                reason="Frozen adversarial gap: non-prefix metadata label + nearby cue; guarded by auto_effective_at=False",
            ),
        ),
        pytest.param(
            "这不是 2026-12-08 生效的，是更早",
            marks=pytest.mark.xfail(
                strict=True,
                reason="Frozen adversarial gap: split-token negation across date; guarded by auto_effective_at=False",
            ),
        ),
        pytest.param(
            "2026-12-08 生效了吗？我查一下",
            marks=pytest.mark.xfail(
                strict=True,
                reason="Frozen adversarial gap: interrogative sentence; guarded by auto_effective_at=False",
            ),
        ),
        pytest.param(
            "如果 2026-12-08 生效了，那么清理就该在之后",
            marks=pytest.mark.xfail(
                strict=True,
                reason="Frozen adversarial gap: hypothetical clause; guarded by auto_effective_at=False",
            ),
        ),
        pytest.param(
            "``2026-12-08 生效`` 只是样例",
            marks=pytest.mark.xfail(
                strict=True,
                reason="Frozen adversarial gap: double-backtick span; guarded by auto_effective_at=False",
            ),
        ),
        pytest.param(
            "| 2026-12-08 | 生效 | 已清理 |",
            marks=pytest.mark.xfail(
                strict=True,
                reason="Frozen adversarial gap: markdown table cells; guarded by auto_effective_at=False",
            ),
        ),
        pytest.param(
            "not yet effective as of 2026-12-08, cleanup pending",
            marks=pytest.mark.xfail(
                strict=True,
                reason="Frozen adversarial gap: 'as of' cue after negation; guarded by auto_effective_at=False",
            ),
        ),
    ],
)
def test_v4122_adversarial_negative_suite_frozen(text):
    assert (
        extract_explicit_effective_at(
            text,
            anchor_ts=_V4122_ADVERSARIAL_ANCHOR,
            now=_V4122_ADVERSARIAL_NOW,
        )
        == ""
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("商务部第 48 号公告技术出口前登记要求 2026-10-16 生效", "2026-10-16T00:00:00+00:00"),
        ("自 2026-11-15 起切换到 PgPool", "2026-11-15T00:00:00+00:00"),
        ("该方案 2026-11-15 起实施", "2026-11-15T00:00:00+00:00"),
        ("Effective from 2026-10-01 we use Redis", "2026-10-01T00:00:00+00:00"),
        ("精确时间戳 2026-11-20T09:00:00Z 生效", "2026-11-20T09:00:00+00:00"),
    ],
)
def test_v4122_adversarial_positive_suite_frozen(text, expected):
    assert (
        extract_explicit_effective_at(
            text,
            anchor_ts=_V4122_ADVERSARIAL_ANCHOR,
            now=_V4122_ADVERSARIAL_NOW,
        )
        == expected
    )
