"""Deterministic product contract tests; no real model, host data or database."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json

import pytest

from v3core import V3Core, derived_dependency as dep, topic_v2 as tv, yin_revisions as yr
from v3core.claim_recall import select_relevant_claims
from v3core.scheduler import E1Scheduler


def _apply(question, answer, text, *, ids=("c1",), quote="", old="TealCache", qid=12,
           stamp="2026-01-12T00:00:00Z", multiple=False):
    existing = [
        tv.TopicClaim(claim_id="c1", text="使用 TealCache", kind="decision",
                      evidence_qa_ids=[10], updated_at="2026-01-10T00:00:00Z"),
    ]
    if multiple:
        existing.append(tv.TopicClaim(claim_id="c2", text="日志使用 TealCache", kind="decision",
                                      evidence_qa_ids=[11], updated_at="2026-01-10T00:00:00Z"))
    topic = tv.TopicDossier("test_cache", "缓存", current_claims=existing)
    response = {
        "action": "attach", "target_topic_id": "test_cache", "topic_title": "缓存",
        "update_type": "evolve", "claim_text": text, "replaces_text": old,
        "replaces_claim_ids": list(ids), "user_evidence": quote,
    }
    worker = tv.TopicConsolidatorV2(embed_fn=lambda _: [1.0], llm_fn=lambda _: json.dumps(response))
    result, report = worker.consolidate_qa_stream(
        [{"id": qid, "timestamp": stamp, "question": question, "answer": answer}], [topic],
        allow_update_existing_qa=True,
    )
    return result[0], report


@pytest.mark.parametrize(("question", "answer", "text", "quote"), [
    ("缓存用什么？", "改用 IndigoCache。", "改用 IndigoCache", ""),
    ("检查 TealCache 大小。", "已检查。", "改用 IndigoCache", "TealCache 大小"),
    ("检查 TealCache 大小。", "已检查。", "改用 IndigoCache，停用 TealCache", ""),
    ("没说改用 IndigoCache。", "收到。", "改用 IndigoCache", ""),
    ("Don't switch to IndigoCache.", "Understood.", "switch to IndigoCache", ""),
    ("如果以后改用 IndigoCache 呢？", "待议。", "改用 IndigoCache", ""),
])
def test_replacement_needs_same_user_clause_not_echo_or_unrelated_quote(question, answer, text, quote):
    d, rep = _apply(question, answer, text, quote=quote)
    assert rep.superseded_claims == 0
    assert d.active_qa_ids() == [10]
    assert "IndigoCache" not in d.render_current_body()


@pytest.mark.parametrize(("question", "answer", "text"), [
    ("不再用旧方案，从今天起改用 IndigoCache。", "临时文件稍后清掉。", "改用 IndigoCache"),
    ("Switch to IndigoCache 4.23. We might retry the optional import.", "This was planned.", "Switch to IndigoCache 4.23"),
])
def test_affirmed_change_survives_incidental_tentativeness(question, answer, text):
    d, rep = _apply(question, answer, text)
    assert rep.superseded_claims == 1
    assert d.active_qa_ids() == [12] and d.superseded_qa_ids() == [10]


@pytest.mark.parametrize(("qid", "stamp"), [(8, "2026-01-08T00:00:00Z"),
                                            (12, "2026-01-08T00:00:00Z")])
def test_inferred_replacement_checked_after_resolution(qid, stamp):
    d, rep = _apply("改用 IndigoCache。", "收到。", "改用 IndigoCache",
                    ids=(), qid=qid, stamp=stamp)
    assert rep.superseded_claims == 0
    assert d.active_qa_ids() == [10]


def test_candidate_is_saved_but_not_indexed_or_serialized_for_injection():
    d, rep = _apply("改用 IndigoCache。", "收到。", "改用 IndigoCache",
                    ids=("c1", "c2"), multiple=True)
    assert rep.superseded_claims == 0
    assert [c.text for c in d.current_claims if c.kind == "candidate"] == ["改用 IndigoCache"]
    assert d.active_qa_ids() == [10, 11]
    body = d.render_current_body()
    assert "IndigoCache" not in body and "TealCache" in body
    assert tv.parse_topic_v2_header(body)["candidate_safe"] is True
    assert "IndigoCache" not in d.embedding_text()
    assert not select_relevant_claims("IndigoCache", [{
        "claim_id": "old_candidate", "status": "active", "kind": "candidate",
        "claim_text": "改用 IndigoCache",
    }])


class _Lock:
    def acquire(self):
        return {"granted": True, "owner": "test"}

    def release(self):
        pass


def test_real_stale_injection_enqueues_durably_and_retry_is_rate_limited(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc)
    (tmp_path / "identity_block.md").write_text("这是用于测试的身份资料。", encoding="utf-8")
    (tmp_path / "state.json").write_text(json.dumps({
        "processed": {"lastE1Run": (now - timedelta(minutes=5)).isoformat()},
    }))
    attempts = []
    scheduler = E1Scheduler(
        state_dir=tmp_path, lock_provider=_Lock(),
        callback=lambda: attempts.append(True) or "E1 合成失败: 测试",
    )
    core = V3Core.__new__(V3Core)
    core._get_base_path = lambda: tmp_path
    core._pg_pool = object()
    core._identity_block = None
    core._identity_block_mtime = 0.0
    core._e1_scheduler = scheduler
    monkeypatch.setattr(dep, "check_artifact_freshness", lambda *_a, **_kw: dep.ArtifactFreshness(
        "identity_block", True, True, ("tracked_topic_claim_retired",),
    ))
    assert core._compress_yin_to_identity() == ""
    assert core._derived_context_status["identity_block"]["rebuild_requested"] is True
    receipt = dep.has_pending_derived_rebuild(tmp_path)
    assert receipt and receipt["request_id"]
    assert core._compress_yin_to_identity() == ""
    assert dep.has_pending_derived_rebuild(tmp_path) == receipt
    assert scheduler.tick()["trigger"] == "derived_rebuild"
    assert scheduler.tick()["reason"] == "derived_rebuild_cooldown"
    # A different process with the same profile must not retry either.
    other = E1Scheduler(state_dir=tmp_path, lock_provider=_Lock(), callback=lambda: attempts.append(False))
    assert other.tick()["reason"] == "derived_rebuild_cooldown"
    assert attempts == [True]
    assert dep.has_pending_derived_rebuild(tmp_path)["attempt_count"] == 1


def test_newer_request_survives_partial_or_racing_ack(tmp_path):
    dep.request_derived_rebuild(tmp_path, reason="older")
    older = dep.rebuild_request_token(dep.has_pending_derived_rebuild(tmp_path))
    dep.record_artifact_dependency(tmp_path, "identity_block", content="ready")
    assert dep.rebuild_request_token(dep.has_pending_derived_rebuild(tmp_path)) == older
    dep.request_derived_rebuild(tmp_path, reason="newer")
    assert not dep.clear_pending_derived_rebuild(tmp_path, expected_request=older)
    pending = dep.has_pending_derived_rebuild(tmp_path, last_run=datetime.now(timezone.utc))
    assert pending["reason"] == "newer"
    assert dep.clear_pending_derived_rebuild(tmp_path, expected_request=dep.rebuild_request_token(pending))


def test_prepare_drops_uncited_old_premise_but_carries_independent_supported_line(monkeypatch):
    class Cursor:
        def execute(self, _sql):
            pass

        def fetchall(self):
            return [(3, "cache", "old", "retired", "new")]

    @contextmanager
    def txn(_conn):
        yield Cursor()

    monkeypatch.setattr(yr, "transaction", txn)
    monkeypatch.setattr(yr, "installed", lambda _cur: True)
    monkeypatch.setattr(yr, "_register", lambda *_: (
        {("cache", "old"): yr.Source("retired"),
         ("other", "live"): yr.Source("active", (8,), text="另一个已核验证据")},
        {("cache", "old"): (3, "retired"), ("other", "live"): (2, "valid")},
    ))
    monkeypatch.setattr(yr, "_current_yin", lambda _cur: (1, "old", (
        "## 判断\n- 旧值【依据:R1】\n- 同一旧值的无引用复述\n- 不相关有效结论【依据:R2】"
    )))
    batch = yr.prepare(object())
    assert batch.has_pending_retirement
    assert "旧值" not in batch.previous
    assert "不相关有效结论【依据:R2】" in batch.previous
    assert batch.events == (3,)


def test_legacy_candidate_projection_is_missing_from_phrase_index():
    from types import SimpleNamespace
    from v3core.recall_pool import _topic_snapshot_load, _topic_snapshot_lookup

    class Cursor:
        def execute(self, sql, params=None):
            if "SELECT topic_id, title, summary, body" in sql:
                self.rows = [
                    ("affected", "Topic", "provisionalmatch", "provisionalmatch", []),
                    ("stable", "Topic", "verifiedmatch", "verifiedmatch", []),
                ]
            elif "to_regclass(" in sql:
                self.rows = [("topic_claims", "topic_claim_evidence")]
            else:
                assert "c.kind = 'candidate'" in sql and params == ('"candidate_safe":true',)
                self.rows = [("affected",)]

        def fetchone(self):
            return self.rows[0]

        def fetchall(self):
            return self.rows

    snapshot = _topic_snapshot_load(None, SimpleNamespace(), Cursor(), (2, "latest"))
    assert [row[0] for row in snapshot["rows"]] == ["stable"]
    assert _topic_snapshot_lookup(snapshot, ["provisionalmatch"], limit=3) == ([], [[]])
