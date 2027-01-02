"""v3core.task_handoff — M4 deterministic cross-session task handoff assembler.

Assembles:
  1. goal
  2. verified_progress (never includes unverified claimed_done)
  3. rejected_approaches (failed/corrected events or superseded/withdrawn evidence)
  4. open_items (blocked steps, open questions, unverified claims)
  5. next_step_preconditions (explicitly marked requires_current_authorization=True)

Strict invariants:
  * Task identity and M1 scope only; text guesses stay non-authoritative in
    ``candidate_matches``.
  * Stale checkpoints (referencing invalidated artifacts or older than newer
    task events/decisions/receipts) never overwrite newer truth.
  * Restricted ReadContext fails closed (unauthorized or unscoped items are
    excluded and counted in ``skipped_by_scope``).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from .derived_suppression import DERIVED_KIND_TOPIC, read_suppression
from .reliability.redaction import sanitize_text
from .memory_scope import (
    VALID_SCOPES,
    MemoryScope,
    ReadContext,
    is_visible,
    limits_recall,
    session_scope_sql_predicate,
)
from .revision_guard import filter_stale_checkpoint
from .session_checkpoint import SessionCheckpoint, load_latest_checkpoint
from .task_events import TaskEventError, TaskEventStore, TaskState

logger = logging.getLogger("v3core.task_handoff")


def _parse_iso_dt(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _norm_scope_for(
    *,
    scope: str = "",
    project_id: str = "",
    agent_id: str = "",
    session_id: str = "",
) -> MemoryScope | None:
    s = str(scope or "").strip().lower()
    proj = str(project_id or "").strip()
    ag = str(agent_id or "").strip()
    sess = str(session_id or "").strip()
    if not s:
        if proj:
            s = "project"
        elif ag:
            s = "agent"
        elif sess:
            s = "session"
        else:
            return None
    try:
        return MemoryScope(scope=s, project_id=proj, agent_id=ag, session_id=sess).validate()
    except ValueError:
        return None


def _is_item_visible(
    reader: ReadContext | None,
    *,
    scope: str = "",
    project_id: str = "",
    agent_id: str = "",
    session_id: str = "",
) -> bool:
    if reader is None:
        s = str(scope or "").strip().lower()
        proj = str(project_id or "").strip()
        ag = str(agent_id or "").strip()
        sess = str(session_id or "").strip()
        if not s and not proj and not ag and not sess:
            return True
        ms = _norm_scope_for(
            scope=scope,
            project_id=project_id,
            agent_id=agent_id,
            session_id=session_id,
        )
        return ms is not None and ms.scope == "global"
    if not limits_recall(reader):
        return True
    ms = _norm_scope_for(
        scope=scope,
        project_id=project_id,
        agent_id=agent_id,
        session_id=session_id,
    )
    if ms is None:
        return False
    return is_visible(ms, reader)


def _effective_event_status(ev: Mapping[str, Any]) -> tuple[str, str]:
    """Return ``(effective_status, verification)``, downgrading unverified ``verified_done``."""
    raw_status = str(ev.get("status") or "").strip()
    prov = ev.get("provenance")
    verification = str(prov.get("verification") or "").strip() if isinstance(prov, Mapping) else ""
    if raw_status == "verified_done" and not verification:
        return "claimed_done", ""
    return raw_status, verification


def _dedupe_dicts(items: Sequence[dict[str, Any]], key_fn) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for it in items:
        k = str(key_fn(it) or "")
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out


def _dedupe_strs(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = " ".join(str(raw or "").split())
        if not s:
            continue
        lk = s.lower()
        if lk in seen:
            continue
        seen.add(lk)
        out.append(s)
    return out


@dataclass
class HandoffEvidence:
    source_id: str
    kind: str
    summary: str
    occurred_at: str = ""
    verified: bool = False
    rejected: bool = False
    rejection_reason: str = ""
    scope: str = ""
    project_id: str = ""
    agent_id: str = ""
    session_id: str = ""
    task_id: str = ""
    preconditions: tuple[str, ...] = ()
    open_items: tuple[str, ...] = ()


@dataclass
class TaskHandoffPacket:
    task_id: str
    project_id: str
    scope: str
    latest_status: str
    goal: str
    verified_progress: list[dict[str, Any]] = field(default_factory=list)
    unverified_claims: list[dict[str, Any]] = field(default_factory=list)
    rejected_approaches: list[dict[str, Any]] = field(default_factory=list)
    open_items: list[str] = field(default_factory=list)
    next_step_preconditions: list[dict[str, Any]] = field(default_factory=list)
    candidate_matches: list[dict[str, Any]] = field(default_factory=list)
    relevant_background: list[dict[str, Any]] = field(default_factory=list)
    superseded_checkpoint_fields: list[dict[str, Any]] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    skipped_by_scope: int = 0
    task_events_status: str = "ok"
    task_events_degraded: bool = False
    task_events_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "project_id": self.project_id,
            "scope": self.scope,
            "latest_status": self.latest_status,
            "goal": self.goal,
            "verified_progress": list(self.verified_progress),
            "unverified_claims": list(self.unverified_claims),
            "rejected_approaches": list(self.rejected_approaches),
            "open_items": list(self.open_items),
            "next_step_preconditions": list(self.next_step_preconditions),
            "candidate_matches": list(self.candidate_matches),
            "relevant_background": list(self.relevant_background),
            "superseded_checkpoint_fields": list(self.superseded_checkpoint_fields),
            "evidence_refs": list(self.evidence_refs),
            "skipped_by_scope": int(self.skipped_by_scope),
            "task_events_status": self.task_events_status,
            "task_events_degraded": bool(self.task_events_degraded),
            "task_events_error": self.task_events_error,
        }

    def format_handoff_block(self, max_chars: int = 2400) -> str:
        """Render whole lines within ``max_chars`` for host context injection."""
        header = f"[任务接手摘要] (task={self.task_id or 'unbound'}, status={self.latest_status or 'unknown'})"
        lines: list[str] = [header]
        if self.goal:
            lines.append(f"目标: {self.goal}")
        if self.verified_progress:
            lines.append(
                "已证实进展: " + " | ".join(str(x.get("summary") or "") for x in self.verified_progress[:5])
            )
        if self.relevant_background:
            lines.append(
                "可信背景: " + " | ".join(str(x.get("summary") or "") for x in self.relevant_background[:4])
            )
        if self.unverified_claims:
            lines.append(
                "待验证声明: " + " | ".join(str(x.get("summary") or "") for x in self.unverified_claims[:3])
            )
        if self.rejected_approaches:
            lines.append(
                "已否决方案: "
                + " | ".join(
                    f"{x.get('approach', '')} (原因: {x.get('reason', '')})"
                    for x in self.rejected_approaches[:4]
                )
            )
        if self.open_items:
            lines.append("未决项: " + " | ".join(self.open_items[:5]))
        if self.next_step_preconditions:
            lines.append(
                "下一步条件: "
                + " | ".join(str(x.get("condition") or "") for x in self.next_step_preconditions[:5])
            )
        if self.task_events_degraded:
            err_suffix = f", error={self.task_events_error}" if self.task_events_error else ""
            lines.append(f"降级提示: 任务事件来源不可用 (status={self.task_events_status}{err_suffix})")
        if self.evidence_refs:
            lines.append("证据引用: " + ", ".join(self.evidence_refs[:8]))
        if len(lines) <= 1:
            return ""
        kept: list[str] = []
        total = 0
        for ln in lines:
            cost = len(ln) + (1 if kept else 0)
            if total + cost > max_chars:
                break
            kept.append(ln)
            total += cost
        return "\n".join(kept) if len(kept) > 1 else ""


def assemble_task_handoff(
    *,
    task_id: str = "",
    task_state: TaskState | Mapping[str, Any] | None = None,
    task_events: Sequence[Mapping[str, Any]] = (),
    checkpoint: SessionCheckpoint | Mapping[str, Any] | None = None,
    reliable_evidence: Sequence[HandoffEvidence | Mapping[str, Any]] = (),
    text_candidates: Sequence[Mapping[str, Any]] = (),
    read_context: ReadContext | None = None,
    invalidated_topic_ids: Sequence[str] = (),
    invalidated_memory_ids: Sequence[str] = (),
    superseded_qa_ids: Sequence[int] = (),
    task_events_status: str = "ok",
    task_events_degraded: bool = False,
    task_events_error: str = "",
) -> TaskHandoffPacket:
    """Deterministically assemble a scoped, tamper-resistant TaskHandoffPacket."""
    eff_task_id = str(task_id or _attr(task_state, "task_id", "") or "").strip()
    raw_events: list[Mapping[str, Any]] = list(task_events or ())
    if not raw_events and task_state is not None:
        raw_events = list(_attr(task_state, "events", ()) or ())

    skipped_by_scope = 0
    accepted_events: list[dict[str, Any]] = []
    for ev in raw_events:
        ev_tid = str(_attr(ev, "task_id", "") or eff_task_id).strip()
        if eff_task_id and ev_tid and ev_tid != eff_task_id:
            continue
        prov = dict(_attr(ev, "provenance", {}) or {})
        ev_proj = str(_attr(ev, "project", "") or prov.get("project_id") or prov.get("project") or "").strip()
        ev_scope = str(prov.get("scope") or ("project" if ev_proj else "")).strip()
        ev_agent = str(prov.get("agent_id") or "").strip()
        ev_sess = str(prov.get("session_id") or "").strip()
        if not _is_item_visible(
            read_context,
            scope=ev_scope,
            project_id=ev_proj,
            agent_id=ev_agent,
            session_id=ev_sess,
        ):
            skipped_by_scope += 1
            continue
        accepted_events.append(dict(ev))

    accepted_events.sort(
        key=lambda e: (
            str(e.get("occurred_at") or ""),
            str(e.get("recorded_at") or ""),
            str(e.get("event_id") or ""),
        )
    )

    accepted_evidence: list[HandoffEvidence] = []
    for raw_ev in reliable_evidence or ():
        if isinstance(raw_ev, HandoffEvidence):
            ev_obj = raw_ev
        else:
            ev_obj = HandoffEvidence(
                source_id=str(_attr(raw_ev, "source_id", "") or ""),
                kind=str(_attr(raw_ev, "kind", "evidence") or "evidence"),
                summary=str(_attr(raw_ev, "summary", "") or ""),
                occurred_at=str(_attr(raw_ev, "occurred_at", "") or ""),
                verified=bool(_attr(raw_ev, "verified", False)),
                rejected=bool(_attr(raw_ev, "rejected", False)),
                rejection_reason=str(_attr(raw_ev, "rejection_reason", "") or ""),
                scope=str(_attr(raw_ev, "scope", "") or ""),
                project_id=str(_attr(raw_ev, "project_id", "") or ""),
                agent_id=str(_attr(raw_ev, "agent_id", "") or ""),
                session_id=str(_attr(raw_ev, "session_id", "") or ""),
                task_id=str(_attr(raw_ev, "task_id", "") or ""),
                preconditions=tuple(_attr(raw_ev, "preconditions", ()) or ()),
                open_items=tuple(_attr(raw_ev, "open_items", ()) or ()),
            )
        if eff_task_id and ev_obj.task_id and ev_obj.task_id != eff_task_id:
            continue
        if not _is_item_visible(
            read_context,
            scope=ev_obj.scope,
            project_id=ev_obj.project_id,
            agent_id=ev_obj.agent_id,
            session_id=ev_obj.session_id,
        ):
            skipped_by_scope += 1
            continue
        accepted_evidence.append(ev_obj)

    candidate_matches: list[dict[str, Any]] = []
    for cand in text_candidates or ():
        c_proj = str(_attr(cand, "project_id", "") or _attr(cand, "project", "") or "").strip()
        c_scope = str(_attr(cand, "scope", "") or ("project" if c_proj else "")).strip()
        c_agent = str(_attr(cand, "agent_id", "") or "").strip()
        c_sess = str(_attr(cand, "session_id", "") or "").strip()
        if not _is_item_visible(
            read_context,
            scope=c_scope,
            project_id=c_proj,
            agent_id=c_agent,
            session_id=c_sess,
        ):
            skipped_by_scope += 1
            continue
        candidate_matches.append(
            {
                "source_id": str(_attr(cand, "source_id", "") or ""),
                "summary": str(_attr(cand, "summary", "") or _attr(cand, "text", "") or ""),
                "authoritative": False,
                "reason": "text_candidate_only",
            }
        )

    goal = ""
    latest_status = ""
    for ev in accepted_events:
        if not goal and ev.get("event_type") in ("created", "requirement"):
            goal = str(ev.get("summary") or "").strip()
        eff_status, _ = _effective_event_status(ev)
        if eff_status:
            latest_status = eff_status
    if not goal and accepted_events:
        goal = str(accepted_events[0].get("summary") or "").strip()

    verified_progress: list[dict[str, Any]] = []
    relevant_background: list[dict[str, Any]] = []
    unverified_claims: list[dict[str, Any]] = []
    rejected_approaches: list[dict[str, Any]] = []
    open_items: list[str] = []
    preconditions: list[dict[str, Any]] = []
    evidence_refs: list[str] = []

    for ev in accepted_events:
        etype = str(ev.get("event_type") or "")
        status, verification = _effective_event_status(ev)
        summary = str(ev.get("summary") or "").strip()
        sid = str(ev.get("source_id") or "").strip()
        occ = str(ev.get("occurred_at") or "").strip()
        prov = dict(ev.get("provenance") or {})
        if sid:
            evidence_refs.append(sid)

        if status == "verified_done" and verification:
            verified_progress.append(
                {
                    "summary": summary,
                    "source_id": sid,
                    "occurred_at": occ,
                    "verification": verification,
                }
            )
        elif status == "claimed_done":
            unverified_claims.append(
                {"summary": summary, "source_id": sid, "occurred_at": occ}
            )
            open_items.append(f"待验证声明完成: {summary}")
        elif etype in ("failed", "corrected"):
            reason = str(prov.get("reason") or prov.get("error") or etype).strip()
            rejected_approaches.append(
                {
                    "approach": summary,
                    "reason": reason,
                    "source_id": sid,
                    "occurred_at": occ,
                }
            )
        elif etype == "blocked":
            open_items.append(f"阻塞项: {summary}")
            pre_text = str(prov.get("precondition") or summary).strip()
            if pre_text:
                preconditions.append(
                    {
                        "condition": pre_text,
                        "source_id": sid,
                        "requires_current_authorization": True,
                    }
                )

    for ev_obj in accepted_evidence:
        task_bound = (not eff_task_id) or (bool(ev_obj.task_id) and ev_obj.task_id == eff_task_id)
        if ev_obj.kind == "explicit_memory" or (eff_task_id and not ev_obj.task_id):
            if ev_obj.rejected:
                if task_bound:
                    rejected_approaches.append(
                        {
                            "approach": ev_obj.summary,
                            "reason": ev_obj.rejection_reason or "rejected",
                            "source_id": ev_obj.source_id,
                            "occurred_at": ev_obj.occurred_at,
                        }
                    )
            else:
                relevant_background.append(
                    {
                        "source_id": ev_obj.source_id,
                        "kind": ev_obj.kind,
                        "summary": ev_obj.summary,
                        "occurred_at": ev_obj.occurred_at,
                        "task_id": ev_obj.task_id,
                        "authoritative_for_task_progress": False,
                    }
                )
            continue
        if ev_obj.source_id:
            evidence_refs.append(ev_obj.source_id)
        if ev_obj.rejected:
            rejected_approaches.append(
                {
                    "approach": ev_obj.summary,
                    "reason": ev_obj.rejection_reason or "rejected",
                    "source_id": ev_obj.source_id,
                    "occurred_at": ev_obj.occurred_at,
                }
            )
        elif ev_obj.verified:
            verified_progress.append(
                {
                    "summary": ev_obj.summary,
                    "source_id": ev_obj.source_id,
                    "occurred_at": ev_obj.occurred_at,
                    "verification": ev_obj.kind,
                }
            )
        for item in ev_obj.open_items:
            open_items.append(str(item))
        for pre in ev_obj.preconditions:
            preconditions.append(
                {
                    "condition": str(pre),
                    "source_id": ev_obj.source_id,
                    "requires_current_authorization": True,
                }
            )

    superseded_cp_fields: list[dict[str, Any]] = []
    if checkpoint is not None:
        cp_proj = str(_attr(checkpoint, "project_id", "") or "").strip()
        cp_agent = str(_attr(checkpoint, "agent_id", "") or "").strip()
        cp_sess = str(_attr(checkpoint, "session_id", "") or "").strip()
        cp_scope = str(_attr(checkpoint, "scope", "") or "").strip()
        if not _is_item_visible(
            read_context,
            scope=cp_scope,
            project_id=cp_proj,
            agent_id=cp_agent,
            session_id=cp_sess,
        ):
            skipped_by_scope += 1
        else:
            is_stale, stale_refs = filter_stale_checkpoint(
                checkpoint,
                invalidated_topic_ids=invalidated_topic_ids,
                invalidated_memory_ids=invalidated_memory_ids,
                superseded_qa_ids=superseded_qa_ids,
            )
            if is_stale:
                superseded_cp_fields.append(
                    {
                        "field": "checkpoint",
                        "reason": "invalidated_artifact_ref",
                        "refs": list(stale_refs),
                    }
                )
            else:
                cp_dt = _parse_iso_dt(_attr(checkpoint, "created_at", ""))
                authoritative_dts = [
                    dt
                    for dt in (
                        [_parse_iso_dt(e.get("occurred_at")) for e in accepted_events]
                        + [_parse_iso_dt(x.occurred_at) for x in accepted_evidence]
                    )
                    if dt is not None
                ]
                newest_auth_dt = max(authoritative_dts) if authoritative_dts else None
                cp_older = bool(cp_dt is not None and newest_auth_dt is not None and cp_dt < newest_auth_dt)

                cp_goal = str(_attr(checkpoint, "goal", "") or "").strip()
                if cp_goal:
                    if goal and cp_older:
                        superseded_cp_fields.append(
                            {"field": "goal", "value": cp_goal, "reason": "older_than_newer_event_or_decision"}
                        )
                    elif not goal:
                        goal = cp_goal

                for dec in list(_attr(checkpoint, "decisions", ()) or ()):
                    if cp_older or accepted_events or accepted_evidence:
                        superseded_cp_fields.append(
                            {
                                "field": "decisions",
                                "value": str(dec),
                                "reason": "older_than_newer_event_or_decision" if cp_older else "advisory_only",
                            }
                        )
                for step in list(_attr(checkpoint, "completed_steps", ()) or ()):
                    if cp_older:
                        superseded_cp_fields.append(
                            {
                                "field": "completed_steps",
                                "value": str(step),
                                "reason": "older_than_newer_event_or_decision",
                            }
                        )
                if not cp_older and latest_status != "verified_done":
                    for q in list(_attr(checkpoint, "open_questions", ()) or ()):
                        open_items.append(str(q))
                    for nxt in list(_attr(checkpoint, "next_steps", ()) or ()):
                        preconditions.append(
                            {
                                "condition": str(nxt),
                                "source_id": f"checkpoint:{_attr(checkpoint, 'checkpoint_id', '')}",
                                "requires_current_authorization": True,
                            }
                        )
                    for ref in list(_attr(checkpoint, "evidence_refs", ()) or ()):
                        evidence_refs.append(str(ref))
                else:
                    stale_reason = (
                        "older_than_newer_event_or_decision"
                        if cp_older
                        else "task_verified_done"
                    )
                    for q in list(_attr(checkpoint, "open_questions", ()) or ()):
                        superseded_cp_fields.append(
                            {
                                "field": "open_questions",
                                "value": str(q),
                                "reason": stale_reason,
                            }
                        )
                    for nxt in list(_attr(checkpoint, "next_steps", ()) or ()):
                        superseded_cp_fields.append(
                            {
                                "field": "next_steps",
                                "value": str(nxt),
                                "reason": stale_reason,
                            }
                        )
                    for ref in list(_attr(checkpoint, "evidence_refs", ()) or ()):
                        superseded_cp_fields.append(
                            {
                                "field": "evidence_refs",
                                "value": str(ref),
                                "reason": stale_reason,
                            }
                        )

    eff_project = str(getattr(read_context, "project_id", "") or "").strip()
    if not eff_project:
        for ev in accepted_events:
            if ev.get("project"):
                eff_project = str(ev["project"])
                break
    eff_scope = "project" if eff_project else ("agent" if getattr(read_context, "agent_id", "") else "session")

    return TaskHandoffPacket(
        task_id=eff_task_id,
        project_id=eff_project,
        scope=eff_scope,
        latest_status=latest_status or ("open" if goal else "unknown"),
        goal=goal,
        verified_progress=_dedupe_dicts(verified_progress, lambda x: f"{x.get('source_id')}|{x.get('summary')}"),
        unverified_claims=_dedupe_dicts(unverified_claims, lambda x: f"{x.get('source_id')}|{x.get('summary')}"),
        rejected_approaches=_dedupe_dicts(rejected_approaches, lambda x: f"{x.get('source_id')}|{x.get('approach')}"),
        open_items=_dedupe_strs(open_items),
        next_step_preconditions=_dedupe_dicts(preconditions, lambda x: str(x.get("condition") or "").lower()),
        candidate_matches=_dedupe_dicts(candidate_matches, lambda x: f"{x.get('source_id')}|{x.get('summary')}"),
        relevant_background=_dedupe_dicts(relevant_background, lambda x: f"{x.get('source_id')}|{x.get('summary')}"),
        superseded_checkpoint_fields=superseded_cp_fields,
        evidence_refs=_dedupe_strs(evidence_refs),
        skipped_by_scope=skipped_by_scope,
        task_events_status=task_events_status,
        task_events_degraded=bool(task_events_degraded),
        task_events_error=str(task_events_error or ""),
    )


def _explicit_evidence_scope_sql(
    reader: ReadContext | None,
    *,
    alias: str = "",
) -> tuple[str, tuple[Any, ...]]:
    """Build parameterized SQL scope predicate for ``public.explicit_memories``."""
    col = f"{alias}.provenance" if alias else "provenance"
    raw_scope = f"NULLIF(LOWER(BTRIM(COALESCE({col}->>'scope', ''))), '')"
    proj_col = f"NULLIF(BTRIM(COALESCE({col}->>'project_id', '')), '')"
    ag_col = f"NULLIF(BTRIM(COALESCE({col}->>'agent_id', '')), '')"
    sess_col = f"NULLIF(BTRIM(COALESCE({col}->>'session_id', '')), '')"
    eff_scope = (
        f"COALESCE({raw_scope}, "
        f"CASE WHEN {proj_col} IS NOT NULL THEN 'project' "
        f"WHEN {ag_col} IS NOT NULL THEN 'agent' "
        f"WHEN {sess_col} IS NOT NULL THEN 'session' "
        f"ELSE NULL END)"
    )

    if reader is None:
        return f"({eff_scope} IS NULL OR {eff_scope} = 'global')", ()

    allowed = set(reader.include_scopes) if reader.include_scopes is not None else set(VALID_SCOPES)
    if reader.unrestricted:
        if reader.include_scopes is None:
            return "TRUE", ()
        if not allowed:
            return "FALSE", ()
        return f"{eff_scope} = ANY(%s::text[])", (sorted(allowed),)

    clauses: list[str] = []
    params: list[Any] = []
    if "global" in allowed:
        clauses.append(f"{eff_scope} = 'global'")
    if "project" in allowed and reader.project_id:
        clauses.append(f"({eff_scope} = 'project' AND {proj_col} = %s)")
        params.append(reader.project_id)
    if "agent" in allowed and reader.agent_id:
        clauses.append(f"({eff_scope} = 'agent' AND {ag_col} = %s)")
        params.append(reader.agent_id)
    if "session" in allowed and str(reader.session_id or "").strip():
        sess_sql, sess_params = session_scope_sql_predicate(
            reader,
            scope_expr=eff_scope,
            session_expr=sess_col,
            project_expr=proj_col,
            agent_expr=ag_col,
            already_trimmed_null=True,
        )
        clauses.append(sess_sql)
        params.extend(sess_params)
    if not clauses:
        return "FALSE", ()
    return "(" + " OR ".join(clauses) + ")", tuple(params)


def _load_scoped_explicit_evidence(
    pg: Any,
    *,
    read_context: ReadContext | None = None,
) -> list[HandoffEvidence]:
    if pg is None or not callable(getattr(pg, "lease", None)):
        return []
    out: list[HandoffEvidence] = []
    try:
        with pg.lease(timeout=3.0) as lease:
            conn = getattr(lease, "connection", lease)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT to_regclass('public.explicit_memories'), to_regclass('public.memory_relations')"
                )
                reg = cur.fetchone()
                if not reg or not reg[0]:
                    return []
                has_rel = bool(reg[1])
                if has_rel:
                    where_sql, where_params = _explicit_evidence_scope_sql(read_context, alias="m")
                    cur.execute(
                        f"""
                        SELECT m.memory_id, m.title, m.content, m.status, m.updated_at, m.provenance,
                               r.relation_type
                          FROM public.explicit_memories m
                          LEFT JOIN public.memory_relations r ON r.from_memory_id = m.memory_id
                         WHERE {where_sql}
                         ORDER BY m.updated_at DESC
                         LIMIT 50
                        """,
                        where_params,
                    )
                else:
                    where_sql, where_params = _explicit_evidence_scope_sql(read_context, alias="")
                    cur.execute(
                        f"""
                        SELECT memory_id, title, content, status, updated_at, provenance, NULL::text
                          FROM public.explicit_memories
                         WHERE {where_sql}
                         ORDER BY updated_at DESC
                         LIMIT 50
                        """,
                        where_params,
                    )
                for mid, title, content, status, updated_at, prov_raw, rel_type in cur.fetchall() or ():
                    prov = json.loads(prov_raw) if isinstance(prov_raw, str) else dict(prov_raw or {})
                    is_rej = bool(rel_type in ("supersedes", "withdraws") or status == "archived")
                    out.append(
                        HandoffEvidence(
                            source_id=str(mid),
                            kind="explicit_memory",
                            summary=f"{title}: {content}".strip(": "),
                            occurred_at=updated_at.isoformat() if hasattr(updated_at, "isoformat") else str(updated_at or ""),
                            verified=False,
                            rejected=is_rej,
                            rejection_reason=str(rel_type or status or ""),
                            scope=str(prov.get("scope") or ""),
                            project_id=str(prov.get("project_id") or ""),
                            agent_id=str(prov.get("agent_id") or ""),
                            session_id=str(prov.get("session_id") or ""),
                            task_id=str(prov.get("task_id") or ""),
                        )
                    )
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        logger.debug("load explicit handoff evidence skipped: %s", format_safe_exception(exc))
    return out


def _load_invalidated_handoff_refs(pg: Any) -> tuple[list[str], list[int]]:
    """Load archived/superseded memory IDs and superseded canonical QA IDs (fail-open)."""
    if pg is None or not callable(getattr(pg, "lease", None)):
        return [], []
    inv_memories: set[str] = set()
    superseded_qas: set[int] = set()
    try:
        with pg.lease(timeout=3.0) as lease:
            conn = getattr(lease, "connection", lease)
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT to_regclass('public.explicit_memories'), "
                    "to_regclass('public.memory_relations'), "
                    "to_regclass('public.derived_memory_invalidations')"
                )
                reg = cur.fetchone() or (None, None, None)
                has_mem, has_rel, has_dmi = bool(reg[0]), bool(reg[1]), bool(reg[2])
                if has_mem:
                    cur.execute(
                        "SELECT memory_id FROM public.explicit_memories WHERE status = 'archived'"
                    )
                    for row in cur.fetchall() or ():
                        if row and row[0]:
                            clean = str(row[0]).strip()
                            if clean:
                                inv_memories.add(clean)
                if has_rel:
                    cur.execute(
                        "SELECT DISTINCT from_memory_id FROM public.memory_relations "
                        "WHERE relation_type IN ('supersedes', 'withdraws')"
                    )
                    for row in cur.fetchall() or ():
                        if row and row[0]:
                            clean = str(row[0]).strip()
                            if clean:
                                inv_memories.add(clean)
                if has_dmi:
                    cur.execute(
                        "SELECT DISTINCT canonical_qa_id FROM public.derived_memory_invalidations "
                        "WHERE canonical_qa_id IS NOT NULL"
                    )
                    for row in cur.fetchall() or ():
                        if row and row[0] is not None:
                            try:
                                qint = int(row[0])
                            except (TypeError, ValueError):
                                continue
                            if qint > 0:
                                superseded_qas.add(qint)
    except Exception as exc:
        logger.debug("load invalidated handoff refs skipped: %s", sanitize_text(str(exc), max_len=160))
    return sorted(inv_memories), sorted(superseded_qas)


def build_task_handoff_from_store(
    pg: Any,
    *,
    task_id: str = "",
    session_id: str = "",
    parent_session_id: str = "",
    read_context: ReadContext | None = None,
    state_dir: str | Path | None = None,
    text_candidates: Sequence[Mapping[str, Any]] = (),
) -> TaskHandoffPacket:
    """Load task events, checkpoint, invalidations, and explicit evidence from PG/local store."""
    t_state: TaskState | None = None
    task_events_status = "unbound" if not task_id else "ok"
    task_events_degraded = False
    task_events_error = ""
    if task_id:
        if pg is None:
            task_events_status = "unavailable"
            task_events_degraded = True
            task_events_error = "no_pg_pool"
        else:
            try:
                t_state = TaskEventStore(pg).state(task_id)
                task_events_status = "ok" if t_state is not None else "empty"
            except TaskEventError as exc:
                task_events_degraded = True
                task_events_error = exc.code
                task_events_status = "migration_required" if exc.code == "MIGRATION_REQUIRED" else "error"
                logger.debug("task_events unavailable for handoff: %s", exc)
            except Exception as exc:
                task_events_degraded = True
                task_events_error = type(exc).__name__
                task_events_status = "error"
                logger.debug("task_events load failed for handoff: %s", exc)

    cp: SessionCheckpoint | None = None
    if session_id or (read_context and read_context.project_id):
        cp = load_latest_checkpoint(
            session_id,
            pg=pg,
            state_dir=state_dir,
            parent_session_id=parent_session_id,
            include_parent=True,
            project_id=getattr(read_context, "project_id", "") or "",
            agent_id=getattr(read_context, "agent_id", "") or "",
        )

    inv_topics: list[str] = []
    if pg is not None:
        try:
            sup = read_suppression(pg, DERIVED_KIND_TOPIC)
            if not sup.degraded:
                inv_topics = sorted(sup.ids)
        except Exception:
            pass

    inv_memories, superseded_qas = _load_invalidated_handoff_refs(pg)

    try:
        evidence = _load_scoped_explicit_evidence(pg, read_context=read_context)
    except TypeError:
        if read_context is not None:
            raise
        evidence = _load_scoped_explicit_evidence(pg)
    return assemble_task_handoff(
        task_id=task_id,
        task_state=t_state,
        checkpoint=cp,
        reliable_evidence=evidence,
        text_candidates=text_candidates,
        read_context=read_context,
        invalidated_topic_ids=inv_topics,
        invalidated_memory_ids=inv_memories,
        superseded_qa_ids=superseded_qas,
        task_events_status=task_events_status,
        task_events_degraded=task_events_degraded,
        task_events_error=task_events_error,
    )


__all__ = [
    "HandoffEvidence",
    "TaskHandoffPacket",
    "assemble_task_handoff",
    "build_task_handoff_from_store",
]
