"""Internal mixin: Phase 3B Session Checkpoints and CRL for V3Core."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ._deadline import coerce_deadline
from .memory_scope import ReadContext


class _CheckpointsCrlMixin:
    """Session checkpoint and Cognitive Recall Loop (CRL) methods for V3Core."""

    def _checkpoint_state_dir(self) -> Path:
        try:
            from .config import _resolve_data_dir

            return Path(_resolve_data_dir(self._config))
        except Exception:
            return Path(self.get_v3_data_root())

    def _checkpoint_pg_target(self):
        return getattr(self, "_pg_pool", None) or getattr(self, "_pg", None)

    def save_session_checkpoint(
        self,
        session_id: str,
        *,
        messages: list | None = None,
        checkpoint: dict[str, Any] | None = None,
        parent_session_id: str = "",
        host: str = "legacy",
        trigger: str = "manual",
        **fields,
    ) -> dict[str, Any]:
        """Extract or construct a SessionCheckpoint and persist it durably."""
        from .anti_echo import (
            CHECKPOINT_LIST_FIELDS,
            CHECKPOINT_TEXT_FIELDS,
            ERR_ECHO_RECAPTURE_REJECTED,
            sanitize_checkpoint_fields,
            sanitize_checkpoint_messages,
        )
        from .session_checkpoint import (
            SessionCheckpoint,
            extract_checkpoint_from_messages,
            save_checkpoint,
        )

        sid = str(session_id or getattr(self, "_active_session_id", "") or "").strip()
        if not sid:
            return {"success": False, "error": "session_id 不能为空"}
        ctx = self.get_session_context(sid, create=True)
        eff_parent = str(parent_session_id or getattr(ctx, "parent_session_id", "") or "").strip()

        had_msg_echo = False
        msg_provided_count = 0
        clean_messages = messages
        if messages is not None:
            clean_messages, had_msg_echo, msg_provided_count, _ = sanitize_checkpoint_messages(messages)

        if isinstance(checkpoint, SessionCheckpoint):
            cp = checkpoint
        elif isinstance(checkpoint, dict):
            payload = dict(checkpoint)
            payload.setdefault("session_id", sid)
            payload.setdefault("parent_session_id", eff_parent)
            payload.setdefault("host", host)
            payload.setdefault("trigger", trigger)
            cp = SessionCheckpoint.from_dict(payload)
        elif clean_messages is not None:
            cp = extract_checkpoint_from_messages(
                sid,
                clean_messages,
                parent_session_id=eff_parent,
                host=host,
                trigger=trigger,
            )
            for k in ("goal", "summary", "decisions", "completed_steps",
                      "open_questions", "next_steps", "active_entities", "evidence_refs",
                      "agent_id", "project_id", "scope"):
                if k in fields and fields[k] is not None:
                    setattr(cp, k, fields[k])
        else:
            payload = {
                "session_id": sid,
                "parent_session_id": eff_parent,
                "host": host,
                "trigger": trigger,
                "turn_count": int(getattr(ctx, "turn", 0) or 0),
                "message_count": int(getattr(ctx, "msg_counter", 0) or 0),
            }
            payload.update({k: v for k, v in fields.items() if v is not None})
            cp = SessionCheckpoint.from_dict(payload)

        cp_fields_raw = {
            k: getattr(cp, k)
            for k in (*CHECKPOINT_TEXT_FIELDS, *CHECKPOINT_LIST_FIELDS)
        }
        cp_fields_clean, had_field_echo, field_provided_count, remaining_nonempty = sanitize_checkpoint_fields(
            cp_fields_raw
        )
        for k, v in cp_fields_clean.items():
            setattr(cp, k, v)

        had_any_echo = had_msg_echo or had_field_echo
        provided_any = (msg_provided_count + field_provided_count) > 0
        if had_any_echo and provided_any and not remaining_nonempty:
            return {
                "success": False,
                "error_code": ERR_ECHO_RECAPTURE_REJECTED,
                "code": ERR_ECHO_RECAPTURE_REJECTED,
                "error": "checkpoint save contained only recalled-memory anti-echo envelope or adapter banner text",
            }

        try:
            _cp_cfg = ReadContext.from_config(getattr(self, "_config", None), session_id=sid)
            if _cp_cfg.project_id and not cp.project_id:
                cp.project_id = _cp_cfg.project_id
            if _cp_cfg.agent_id and not cp.agent_id:
                cp.agent_id = _cp_cfg.agent_id
        except Exception:
            pass

        res = save_checkpoint(
            cp,
            pg=self._checkpoint_pg_target(),
            state_dir=self._checkpoint_state_dir(),
        )
        if had_any_echo and isinstance(res, dict) and res.get("success", True):
            warns = list(res.get("warnings") or [])
            if "stripped_recalled_memory_envelope" not in warns:
                warns.append("stripped_recalled_memory_envelope")
            res = {**res, "warnings": warns}
        if res.get("success") and ctx is not None:
            ctx.checkpoint_count = int(getattr(ctx, "checkpoint_count", 0) or 0) + 1
        return res

    def get_latest_session_checkpoint(
        self,
        session_id: str,
        *,
        parent_session_id: str = "",
        include_parent: bool = True,
        project_id: str = "",
        agent_id: str = "",
        deadline: Any = None,
    ) -> dict[str, Any] | None:
        from .memory_scope import enforce_read_scope
        from .session_checkpoint import load_latest_checkpoint

        bound = coerce_deadline(deadline)
        if bound is not None:
            bound.check(context="get_latest_session_checkpoint")
        sid = str(session_id or getattr(self, "_active_session_id", "") or "").strip()
        if not sid:
            return None
        ctx = self.get_session_context(sid, create=False)
        eff_parent = str(parent_session_id or (getattr(ctx, "parent_session_id", "") if ctx else "") or "").strip()
        resolved = enforce_read_scope(
            getattr(self, "_config", None),
            session_id=sid,
            project_id=project_id,
            agent_id=agent_id,
        )
        cp = load_latest_checkpoint(
            sid,
            pg=self._checkpoint_pg_target(),
            state_dir=self._checkpoint_state_dir(),
            parent_session_id=eff_parent,
            include_parent=include_parent,
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
            deadline=bound,
        )
        return cp.to_dict() if cp is not None else None

    def get_task_handoff(
        self,
        task_id: str = "",
        *,
        session_id: str = "",
        parent_session_id: str = "",
        read_context=None,
        text_candidates=(),
    ) -> dict[str, Any]:
        """Assemble a scoped M4 task handoff packet from task events, checkpoints, and reliable evidence."""
        from .memory_scope import ReadContext
        from .task_handoff import build_task_handoff_from_store

        sid = str(session_id or getattr(self, "_active_session_id", "") or "").strip()
        ctx = self.get_session_context(sid, create=False) if sid else None
        eff_parent = str(parent_session_id or (getattr(ctx, "parent_session_id", "") if ctx else "") or "").strip()
        eff_reader = read_context or ReadContext.from_config(
            getattr(self, "_config", None), session_id=sid
        )
        packet = build_task_handoff_from_store(
            self._checkpoint_pg_target(),
            task_id=str(task_id or "").strip(),
            session_id=sid,
            parent_session_id=eff_parent,
            read_context=eff_reader,
            state_dir=self._checkpoint_state_dir(),
            text_candidates=text_candidates,
        )
        return {
            "success": True,
            "handoff": packet.to_dict(),
            "block": packet.format_handoff_block(),
        }

    def list_session_checkpoints(
        self,
        session_id: str = "",
        *,
        limit: int = 5,
        all_sessions: bool = False,
        project_id: str = "",
        agent_id: str = "",
        scope: str = "",
    ) -> list[dict[str, Any]]:
        from .memory_scope import enforce_read_scope
        from .session_checkpoint import list_checkpoints

        raw_sid = str(session_id or "").strip()
        if all_sessions or raw_sid == "*":
            sid = "*"
        else:
            sid = str(raw_sid or getattr(self, "_active_session_id", "") or "").strip()
            if not sid:
                return []
        resolved = enforce_read_scope(
            getattr(self, "_config", None),
            session_id=sid,
            project_id=project_id,
            agent_id=agent_id,
        )
        cps = list_checkpoints(
            sid,
            pg=self._checkpoint_pg_target(),
            state_dir=self._checkpoint_state_dir(),
            limit=limit,
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
            scope=scope,
        )
        return [c.to_dict() for c in cps]

    def delete_session_checkpoint(
        self,
        checkpoint_id: str,
        *,
        session_id: str = "",
        project_id: str = "",
        agent_id: str = "",
    ) -> dict[str, Any]:
        from .memory_scope import enforce_read_scope
        from .session_checkpoint import delete_checkpoint

        resolved = enforce_read_scope(
            getattr(self, "_config", None),
            session_id=session_id,
            project_id=project_id,
            agent_id=agent_id,
        )
        return delete_checkpoint(
            checkpoint_id,
            session_id=session_id,
            pg=self._checkpoint_pg_target(),
            state_dir=self._checkpoint_state_dir(),
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
        )

    def prune_session_checkpoints(
        self,
        *,
        session_id: str = "",
        keep_last_n: int | None = 5,
        max_age_days: int | None = None,
        dry_run: bool = True,
        project_id: str = "",
        agent_id: str = "",
    ) -> dict[str, Any]:
        from .memory_scope import enforce_read_scope
        from .session_checkpoint import prune_checkpoints

        resolved = enforce_read_scope(
            getattr(self, "_config", None),
            session_id=session_id,
            project_id=project_id,
            agent_id=agent_id,
        )
        return prune_checkpoints(
            session_id=session_id,
            keep_last_n=keep_last_n,
            max_age_days=max_age_days,
            dry_run=dry_run,
            pg=self._checkpoint_pg_target(),
            state_dir=self._checkpoint_state_dir(),
            project_id=resolved.project_id,
            agent_id=resolved.agent_id,
        )

    def _resolve_crl_session_key(self, session_id: str = "") -> tuple[str, str]:
        sid = str(session_id or getattr(self, "_active_session_id", "") or "").strip()
        return sid, (sid or "__default__")

    def evaluate_crl_event(
        self,
        event: Any,
        *,
        session_id: str = "",
        turn_id: str | None = None,
        budget_s: float | None = None,
    ) -> dict[str, Any]:
        """Evaluate a CognitiveEvent against bounded CRL policy (fail-open)."""
        from .crl import (
            CognitiveEvent,
            CognitiveRecallLoop,
            V3CoreMemoryRetriever,
            get_crl_telemetry,
            new_crl_state,
            policy_from_config,
        )

        sid, _ = self._resolve_crl_session_key(session_id)
        if isinstance(event, dict):
            ev = CognitiveEvent(
                event_type=str(event.get("event_type") or ""),
                query=str(event.get("query") or ""),
                session_id=str(event.get("session_id") or sid),
                turn_id=str(turn_id if turn_id is not None else (event.get("turn_id") or "")),
                event_id=str(event.get("event_id") or ""),
                source=str(event.get("source") or ""),
                metadata=dict(event.get("metadata") or {}),
            )
        else:
            ev = event
            if sid and not ev.session_id:
                ev.session_id = sid
            if turn_id is not None and not ev.turn_id:
                ev.turn_id = str(turn_id)

        ctx_key = str(ev.session_id or sid or "__default__").strip() or "__default__"
        ctx = self.get_session_context(ctx_key, create=True)
        state = getattr(ctx, "crl_state", None)
        if not isinstance(state, dict) or "stats" not in state:
            state = new_crl_state()
            ctx.crl_state = state
        policy = policy_from_config(self.config)
        if budget_s is not None:
            policy.budget_seconds = max(0.05, float(budget_s))
        loop = CognitiveRecallLoop(V3CoreMemoryRetriever(self), policy=policy)
        decision = loop.evaluate(ev, state=state)
        ctx.crl_state = state
        try:
            get_crl_telemetry().record(decision)
        except Exception:
            pass
        return decision.to_dict()

    def observe_tool_result(
        self,
        tool_name: str,
        tool_output: str,
        *,
        session_id: str = "",
        turn_id: str | None = None,
        is_error: bool = False,
        context_hint: str = "",
        budget_s: float | None = None,
    ) -> dict[str, Any]:
        """Detect cognitive events from a tool result and evaluate CRL (fail-open)."""
        from .crl import detect_from_tool_observation

        sid, _ = self._resolve_crl_session_key(session_id)
        events = detect_from_tool_observation(
            tool_name,
            tool_output,
            is_error=is_error,
            context_hint=context_hint,
            session_id=sid,
            turn_id=str(turn_id or ""),
        )
        if not events:
            return {
                "triggered": False,
                "reason": "no_cognitive_event",
                "event_type": "",
                "event_id": "",
                "query": "",
                "items": [],
                "item_count": 0,
                "block": "",
                "elapsed_ms": 0.0,
                "bypassed_limits": False,
            }
        return self.evaluate_crl_event(
            events[0], session_id=sid, turn_id=turn_id, budget_s=budget_s
        )

    def get_crl_status(self, session_id: str = "") -> dict[str, Any]:
        from .crl import new_crl_state, policy_from_config

        sid, ctx_key = self._resolve_crl_session_key(session_id)
        ctx = self.get_session_context(ctx_key, create=False)
        raw_st = getattr(ctx, "crl_state", None)
        st = raw_st if isinstance(raw_st, dict) else new_crl_state()
        stats = dict(st.get("stats") or {})
        stats["would_trigger"] = int(stats.get("would_trigger", 0))
        stats["skipped_by_reason"] = dict(stats.get("skipped_by_reason") or {})
        pol = policy_from_config(self.config)
        return {
            "success": True,
            "session_id": sid,
            "enabled": pol.enabled,
            "mode": pol.mode,
            "shadow_only": pol.shadow_only,
            "max_auto_recalls_per_turn": pol.max_auto_recalls_per_turn,
            "cooldown_seconds": pol.cooldown_seconds,
            "budget_seconds": pol.budget_seconds,
            "fast_lane": pol.fast_lane,
            "turn_id": st.get("turn_id", ""),
            "auto_recalls_in_turn": int(st.get("auto_recalls_in_turn", 0)),
            "seen_event_count": len(st.get("seen_event_ids") or []),
            "injected_fingerprint_count": len(st.get("injected_fingerprints") or []),
            "shadow_event_count": len(st.get("shadow_events") or []),
            "stats": stats,
        }
