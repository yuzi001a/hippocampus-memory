-- =============================================================================
-- session_checkpoints — Phase 3B / Phase 4 durable continuity checkpoints.
--
-- Additive and idempotent by construction (CREATE TABLE / CREATE INDEX /
-- ADD COLUMN IF NOT EXISTS only). Stores structured task-continuity snapshots
-- (goal, summary, decisions, completed_steps, open_questions, next_steps,
-- active_entities, evidence_refs) across pre_compress, session switch, and
-- manual checkpoints, plus Phase 4 Shared Brain scope metadata (agent_id,
-- project_id, scope).
-- =============================================================================

CREATE TABLE IF NOT EXISTS public.session_checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    parent_session_id TEXT NOT NULL DEFAULT '',
    host TEXT NOT NULL DEFAULT 'legacy',
    trigger TEXT NOT NULL DEFAULT 'manual',
    goal TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    decisions JSONB NOT NULL DEFAULT '[]'::jsonb,
    completed_steps JSONB NOT NULL DEFAULT '[]'::jsonb,
    open_questions JSONB NOT NULL DEFAULT '[]'::jsonb,
    next_steps JSONB NOT NULL DEFAULT '[]'::jsonb,
    active_entities JSONB NOT NULL DEFAULT '[]'::jsonb,
    evidence_refs JSONB NOT NULL DEFAULT '[]'::jsonb,
    turn_count INTEGER NOT NULL DEFAULT 0,
    message_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    agent_id TEXT NOT NULL DEFAULT '',
    project_id TEXT NOT NULL DEFAULT '',
    scope TEXT NOT NULL DEFAULT 'session'
);

ALTER TABLE public.session_checkpoints
    ADD COLUMN IF NOT EXISTS agent_id TEXT NOT NULL DEFAULT '';

ALTER TABLE public.session_checkpoints
    ADD COLUMN IF NOT EXISTS project_id TEXT NOT NULL DEFAULT '';

ALTER TABLE public.session_checkpoints
    ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL DEFAULT 'session';

CREATE INDEX IF NOT EXISTS session_checkpoints_session_created_idx
    ON public.session_checkpoints (session_id, created_at DESC);

CREATE INDEX IF NOT EXISTS session_checkpoints_parent_created_idx
    ON public.session_checkpoints (parent_session_id, created_at DESC);

CREATE INDEX IF NOT EXISTS session_checkpoints_project_scope_idx
    ON public.session_checkpoints (project_id, scope, created_at DESC);
