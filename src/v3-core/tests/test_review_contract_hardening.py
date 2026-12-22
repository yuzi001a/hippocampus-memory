# -*- coding: utf-8 -*-
"""Offline tests for PR-A review contract hardening (#1, #2, #4, #5)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
V3CORE_SRC = REPO_ROOT / "src" / "v3-core" / "src"
if str(V3CORE_SRC) not in sys.path:
    sys.path.insert(0, str(V3CORE_SRC))

from v3core import distribution_cli as dcli  # noqa: E402
from v3core import observer as obs  # noqa: E402
from v3core import topic_v2 as tv2  # noqa: E402
from v3core.memory_scope import ReadContext  # noqa: E402
from v3core.task_events import TaskEventError  # noqa: E402
from v3core.task_handoff import (  # noqa: E402
    HandoffEvidence,
    assemble_task_handoff,
    build_task_handoff_from_store,
)
from v3core.tools import topic_correct as tc  # noqa: E402


# ── #1: Observer & Topic V2 unscoped QA scope parity ──────────────────────────

def test_observer_and_topic_v2_unscoped_scope_clause_helpers(monkeypatch):
    monkeypatch.setattr("v3core.memory_scope.has_table_scope_columns", lambda cur, tbl: True)
    obs_clause = obs._unscoped_qa_scope_clause(object())
    tv2_clause = tv2._qa_unscoped_sql_and(object())
    assert obs_clause == tv2_clause
    assert "scope IS NULL" in obs_clause and "global" in obs_clause

    monkeypatch.setattr("v3core.memory_scope.has_table_scope_columns", lambda cur, tbl: False)
    assert obs._unscoped_qa_scope_clause(object()) == ""
    assert tv2._qa_unscoped_sql_and(object()) == ""


def test_observer_batch_and_tail_queries_apply_unscoped_scope_filter(monkeypatch, tmp_path: Path):
    executed_sqls: list[str] = []

    class _Cur:
        def __init__(self):
            self._sql = ""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, params=()):
            s = " ".join(str(sql).split())
            self._sql = s
            executed_sqls.append(s)

        def fetchone(self):
            if "SELECT COUNT(*)" in self._sql:
                return (1, 100, None)
            if "SELECT max(id) FROM qa_pairs" in self._sql or "SELECT COALESCE(MAX(id)" in self._sql:
                return (0,)
            return None

        def fetchall(self):
            if "SELECT session_id, COUNT(*)" in self._sql:
                return [("sess_1", 100)]
            if "AS chars" in self._sql:
                return [(1, "sess_1", None, "q", "a", 2)]
            if "SELECT id, session_id, timestamp, question, answer" in self._sql:
                return [(1, "sess_1", None, "q", "a")]
            return []

    class _Pg:
        def cursor(self):
            return _Cur()

        def rollback(self):
            pass

        def close(self):
            pass

    class _Pool:
        class _Lease:
            def __init__(self):
                self.connection = _Pg()

            def close(self):
                pass

        def lease(self, timeout=5):
            return self._Lease()

    monkeypatch.setattr("v3core.memory_scope.has_table_scope_columns", lambda cur, tbl: True)
    monkeypatch.setattr(obs, "_load_cursor", lambda cfg: 0)
    monkeypatch.setattr(obs, "_load_blocked_qa_ids", lambda cfg: [])
    monkeypatch.setattr(obs, "_load_stalled_state", lambda cfg: None)
    monkeypatch.setattr(obs, "_load_adaptive_batch", lambda cfg: (None, None))
    monkeypatch.setattr(obs, "_build_pg_dsn", lambda: "host=127.0.0.1")
    monkeypatch.setattr(obs, "_load_observer_config", lambda: {})
    monkeypatch.setattr(obs, "_recall_candidates", lambda *a, **k: [])

    obs._observe_worker(
        {"basePath": str(tmp_path), "batch_size": 1, "debounce_minutes": 0},
        "host=127.0.0.1",
        dry_run=True,
        pool=_Pool(),
    )
    batch_sqls = [s for s in executed_sqls if "SELECT id, session_id, timestamp, question, answer" in s]
    assert batch_sqls, "observer batch SELECT not executed"
    assert "scope IS NULL" in batch_sqls[-1]

    # recall_for_new_session tail path
    executed_sqls.clear()
    monkeypatch.setattr(
        "v3core.derived_suppression.read_suppression",
        lambda *a, **k: SimpleNamespace(degraded=False, ids=frozenset()),
    )
    monkeypatch.setattr("v3core.derived_suppression.select_note_head", lambda cur, sup: None)
    obs.recall_for_new_session(config={"basePath": str(tmp_path)}, pool=_Pool())
    tail_sqls = [s for s in executed_sqls if "FROM qa_pairs" in s]
    assert tail_sqls and all("scope IS NULL" in s for s in tail_sqls)


# ── #2: Topic V2 evolve vs correct revision guard + manual provenance ─────────

def _embed_stub(text: str) -> list[float]:
    v = [0.0] * 8
    for i, ch in enumerate(str(text or "")[:8]):
        v[i] = (ord(ch) % 97) / 100.0 + 0.01
    return v


def test_topic_v2_evolve_respects_revision_guard_and_clock_monotonicity():
    base_dossier = tv2.TopicDossier(
        topic_id="tv2_cache_1",
        title="缓存架构",
        current_claims=[
            tv2.TopicClaim(
                claim_id="c_main",
                text="缓存使用 Redis-V7",
                kind="decision",
                evidence_qa_ids=[10],
                updated_at="2026-12-10T00:00:00Z",
            )
        ],
        last_evidence_qa_id=10,
        last_evidence_at="2026-12-10T00:00:00Z",
    )

    # 1. Hypothetical / tentative suggestion disguised as evolve -> old claim NOT retired
    d1 = tv2.TopicDossier.from_dict(base_dossier.to_dict())
    c1 = tv2.TopicConsolidatorV2(
        embed_fn=_embed_stub,
        llm_fn=lambda _: json.dumps({
            "action": "attach",
            "target_topic_id": "tv2_cache_1",
            "topic_title": "缓存架构",
            "update_type": "evolve",
            "claim_text": "改用 Valkey-V8",
            "replaces_claim_ids": ["c_main"],
            "replaces_text": "Redis-V7",
            "reason": "讨论备选",
        }, ensure_ascii=False),
    )
    out1, rep1 = c1.consolidate_qa_stream(
        [{"id": 11, "timestamp": "2026-12-11T00:00:00Z", "question": "假如以后暂用 Valkey-V8 怎么样？", "answer": "只是备选建议，暂未决定。"}],
        existing_dossiers=[d1],
    )
    assert rep1.superseded_claims == 0
    assert [c.text for c in out1[0].current_claims] == ["缓存使用 Redis-V7"]

    # 2. Misstatement cue disguised as evolve without user grounding -> old claim NOT retired
    d2 = tv2.TopicDossier.from_dict(base_dossier.to_dict())
    c2 = tv2.TopicConsolidatorV2(
        embed_fn=_embed_stub,
        llm_fn=lambda _: json.dumps({
            "action": "attach",
            "target_topic_id": "tv2_cache_1",
            "topic_title": "缓存架构",
            "update_type": "evolve",
            "claim_text": "其实当初就是 Memcached",
            "replaces_claim_ids": ["c_main"],
            "replaces_text": "Redis-V7",
            "reason": "纠偏",
        }, ensure_ascii=False),
    )
    out2, rep2 = c2.consolidate_qa_stream(
        [{"id": 12, "timestamp": "2026-12-12T00:00:00Z", "question": "缓存方案是什么？", "answer": "也许以前搞错了。"}],
        existing_dossiers=[d2],
    )
    assert rep2.superseded_claims == 0
    assert [c.text for c in out2[0].current_claims] == ["缓存使用 Redis-V7"]

    # 3. Hallucinated evolve claim not present in QA -> old claim NOT retired
    d3 = tv2.TopicDossier.from_dict(base_dossier.to_dict())
    c3 = tv2.TopicConsolidatorV2(
        embed_fn=_embed_stub,
        llm_fn=lambda _: json.dumps({
            "action": "attach",
            "target_topic_id": "tv2_cache_1",
            "topic_title": "缓存架构",
            "update_type": "evolve",
            "claim_text": "全面切换 Aerospike-X9",
            "replaces_claim_ids": ["c_main"],
            "replaces_text": "Redis-V7",
            "reason": "幻觉",
        }, ensure_ascii=False),
    )
    out3, rep3 = c3.consolidate_qa_stream(
        [{"id": 13, "timestamp": "2026-12-13T00:00:00Z", "question": "今天天气真好", "answer": "是的，阳光不错。"}],
        existing_dossiers=[d3],
    )
    assert rep3.superseded_claims == 0
    assert [c.text for c in out3[0].current_claims] == ["缓存使用 Redis-V7"]

    # 4. Clock / QA-ID regression on evolve -> cannot supersede newer claim
    d4 = tv2.TopicDossier.from_dict(base_dossier.to_dict())
    c4 = tv2.TopicConsolidatorV2(
        embed_fn=_embed_stub,
        llm_fn=lambda _: json.dumps({
            "action": "attach",
            "target_topic_id": "tv2_cache_1",
            "topic_title": "缓存架构",
            "update_type": "evolve",
            "claim_text": "切换为 KeyDB-Old",
            "replaces_claim_ids": ["c_main"],
            "replaces_text": "Redis-V7",
            "reason": "迟到补录",
        }, ensure_ascii=False),
    )
    out4, rep4 = c4.consolidate_qa_stream(
        [{"id": 9, "timestamp": "2026-12-09T00:00:00Z", "question": "缓存切到 KeyDB-Old", "answer": "已切到 KeyDB-Old。"}],
        existing_dossiers=[d4],
        allow_update_existing_qa=True,
    )
    assert rep4.superseded_claims == 0
    assert [c.text for c in out4[0].current_claims] == ["缓存使用 Redis-V7"]

    # 5. Ambiguous multi-target evolve -> preserves both old claims active & records candidate
    d5 = tv2.TopicDossier(
        topic_id="tv2_cache_2",
        title="缓存架构",
        current_claims=[
            tv2.TopicClaim(claim_id="c1", text="主缓存用 Redis-V7", kind="decision", evidence_qa_ids=[10]),
            tv2.TopicClaim(claim_id="c2", text="会话缓存用 Redis-V7", kind="decision", evidence_qa_ids=[11]),
        ],
        last_evidence_qa_id=11,
        last_evidence_at="2026-12-10T00:00:00Z",
    )
    c5 = tv2.TopicConsolidatorV2(
        embed_fn=_embed_stub,
        llm_fn=lambda _: json.dumps({
            "action": "attach",
            "target_topic_id": "tv2_cache_2",
            "topic_title": "缓存架构",
            "update_type": "evolve",
            "claim_text": "改用 Valkey-V8",
            "replaces_claim_ids": ["c1", "c2"],
            "replaces_text": "Redis-V7",
            "reason": "歧义多目标",
        }, ensure_ascii=False),
    )
    out5, rep5 = c5.consolidate_qa_stream(
        [{"id": 14, "timestamp": "2026-12-14T00:00:00Z", "question": "我们把缓存改用 Valkey-V8", "answer": "已切换 Valkey-V8。"}],
        existing_dossiers=[d5],
    )
    assert rep5.superseded_claims == 0
    assert {"c1", "c2"}.issubset({c.claim_id for c in out5[0].current_claims})
    assert any(c.kind == "candidate" and "Valkey-V8" in c.text for c in out5[0].current_claims)


def test_topic_correct_claim_explicit_vs_manual_unlinked_evidence(tmp_path: Path, monkeypatch):
    from contextlib import nullcontext

    writes: list[tuple] = []

    class _Cur:
        def __init__(self):
            self.claims = [
                ("c_old", "t_1", "旧结论", "fact", "active", "", "", None, None),
            ]
            self.ev = [("c_old", 11, "supports")]

        def execute(self, sql, params=()):
            self._one = None
            self._many = []
            if "to_regclass('public.topic_claims')" in sql:
                self._one = ("topic_claims", "topic_claim_evidence")
            elif "to_regclass(%s)" in sql:
                self._one = (None,)
            elif "FROM public.topics WHERE" in sql:
                self._one = ("t_1", "标题", "摘要", "正文", ["k"], "active")
            elif "FROM public.topic_claims " in sql:
                self._many = self.claims
            elif "FROM public.topic_claim_evidence " in sql:
                self._many = self.ev
            elif sql.startswith(("INSERT INTO", "UPDATE ")):
                writes.append((sql, params))

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._many

    cur = _Cur()
    monkeypatch.setattr(tv2, "_topic_write_guard", lambda *a: nullcontext())
    monkeypatch.setattr(tc, "_pg_tx_exec", lambda pg, fn: fn(cur))

    res_exp = tc._pg_correct_claim(
        {
            "topic_id": "t_1",
            "claim_id": "c_old",
            "new_claim_text": "新结论",
            "source_qa_id": 99,
        },
        pg=object(),
        state_dir=tmp_path,
        embed_cfg=None,
    )
    assert res_exp["success"] is True
    assert res_exp["evidence_provenance"] == "explicit_source_qa"
    assert res_exp["inherited_evidence_qa_ids"] == []
    ev_inserts = [
        (s, p)
        for s, p in writes
        if "INTO public.topic_claim_evidence" in s and p[0] == res_exp["new_claim_id"]
    ]
    assert len(ev_inserts) == 1
    assert "'supports'" in ev_inserts[0][0]
    assert ev_inserts[0][1] == (res_exp["new_claim_id"], "t_1", 99)

    writes.clear()
    res_inh = tc._pg_correct_claim(
        {
            "topic_id": "t_1",
            "claim_id": "c_old",
            "new_claim_text": "手工新结论",
        },
        pg=object(),
        state_dir=tmp_path,
        embed_cfg=None,
    )
    assert res_inh["success"] is True
    assert res_inh["evidence_provenance"] == "manual_unlinked"
    assert res_inh["inherited_evidence_qa_ids"] == []
    assert res_inh["derived_rebuild_requested"] is True
    assert not any(p[0] == res_inh["new_claim_id"] for s, p in writes
                   if "INTO public.topic_claim_evidence" in s)
    assert any(p[:3] == (res_inh["superseded_claim_id"], "t_1", 11)
               for s, p in writes if "INTO public.topic_claim_evidence" in s)


# ── #4: task_handoff background separation & task_events degradation ──────────

def test_task_handoff_separates_explicit_background_and_surfaces_degradation(monkeypatch):
    pkt = assemble_task_handoff(
        task_id="task:release-42",
        reliable_evidence=[
            HandoffEvidence(
                source_id="mem_pref_1",
                kind="explicit_memory",
                summary="用户偏好简洁中文回复",
                verified=True,
                scope="project",
                project_id="proj-a",
                task_id="",
            ),
            HandoffEvidence(
                source_id="mem_arch_old",
                kind="explicit_memory",
                summary="无关已归档偏好",
                rejected=True,
                rejection_reason="archived",
                scope="project",
                project_id="proj-a",
                task_id="",
            ),
            HandoffEvidence(
                source_id="receipt_1",
                kind="ci_receipt",
                summary="6/6 CI 通过",
                verified=True,
                scope="project",
                project_id="proj-a",
                task_id="task:release-42",
            ),
        ],
        read_context=ReadContext(project_id="proj-a"),
        task_events_status="migration_required",
        task_events_degraded=True,
        task_events_error="MIGRATION_REQUIRED",
    )
    assert [x["source_id"] for x in pkt.verified_progress] == ["receipt_1"]
    assert len(pkt.relevant_background) == 1
    assert pkt.relevant_background[0]["source_id"] == "mem_pref_1"
    assert pkt.relevant_background[0]["authoritative_for_task_progress"] is False
    assert pkt.rejected_approaches == []
    assert pkt.task_events_degraded is True
    assert pkt.task_events_status == "migration_required"

    block = pkt.format_handoff_block()
    assert "可信背景: 用户偏好简洁中文回复" in block
    assert "降级提示:" in block
    assert "MIGRATION_REQUIRED" in block

    # build_task_handoff_from_store surfaces TaskEventError cleanly
    class _BrokenStore:
        def __init__(self, pg):
            pass

        def state(self, tid):
            raise TaskEventError("MIGRATION_REQUIRED", "public.task_events missing")

    monkeypatch.setattr("v3core.task_handoff.TaskEventStore", _BrokenStore)
    monkeypatch.setattr("v3core.task_handoff._load_scoped_explicit_evidence", lambda pg: [])
    monkeypatch.setattr("v3core.task_handoff.load_latest_checkpoint", lambda *a, **k: None)
    monkeypatch.setattr("v3core.task_handoff.read_suppression", lambda *a, **k: SimpleNamespace(degraded=False, ids=set()))

    pkt_store = build_task_handoff_from_store(object(), task_id="task:missing-table")
    assert pkt_store.task_events_degraded is True
    assert pkt_store.task_events_status == "migration_required"
    assert pkt_store.task_events_error == "MIGRATION_REQUIRED"


# ── #5: doctor --static separates packaged plugin.yaml vs host importability ──

def test_doctor_static_separates_packaged_yaml_from_missing_host(monkeypatch, tmp_path: Path):
    pkg_dir = tmp_path / "v3hermes"
    pkg_dir.mkdir(parents=True)
    yaml_text = "name: deep_memory_v3\nversion: 4.23.1\n"
    (pkg_dir / "plugin.yaml").write_text(yaml_text, encoding="utf-8")

    class _FakeDist:
        version = "4.24.0"
        files = ["v3hermes/plugin.yaml"]

        def locate_file(self, f):
            return tmp_path / str(f)

    monkeypatch.setattr(dcli.importlib_metadata, "distribution", lambda name: _FakeDist())
    assert dcli._plugin_yaml_text() == yaml_text

    # Simulate missing Hermes host module (`agent.memory_provider` not importable)
    monkeypatch.delitem(sys.modules, "agent.memory_provider", raising=False)
    monkeypatch.setattr(dcli, "_probe_hermes_host_importable", lambda: False)
    monkeypatch.setattr(dcli, "_entry_point_presence", lambda group, name: {"present": True, "value": "v3hermes:register"})

    import argparse
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = dcli._doctor(argparse.Namespace(static=True, dsn=None, runtime=False, wheel=None, json=True))
    payload = json.loads(buf.getvalue())
    pcheck = payload["checks"]["plugin_yaml"]
    assert pcheck["present"] is True
    assert pcheck["resource_present"] is True
    assert pcheck["host_importable"] is False
    assert pcheck["provider_loaded"] is False
    assert not any("not packaged" in w for w in payload["warnings"])
    assert any("agent.memory_provider" in w for w in payload["warnings"])
    assert rc == 1
