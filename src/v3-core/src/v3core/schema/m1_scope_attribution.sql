-- =============================================================================
-- m1_scope_attribution.sql — M1-3 additive scope/attribution columns
--
-- Scope (additive only — no destructive reset, no historic backfill):
--   * Adds nullable scope, project_id, agent_id columns to
--     public.conversation_stream and public.qa_pairs.
--   * Adds partial indexes on non-NULL scope rows.
--   * Historic rows keep NULL scope and are never inferred as global.
-- =============================================================================

ALTER TABLE public.conversation_stream
    ADD COLUMN IF NOT EXISTS scope TEXT;
ALTER TABLE public.conversation_stream
    ADD COLUMN IF NOT EXISTS project_id TEXT;
ALTER TABLE public.conversation_stream
    ADD COLUMN IF NOT EXISTS agent_id TEXT;

CREATE INDEX IF NOT EXISTS conversation_stream_scope_project_idx
    ON public.conversation_stream (scope, project_id)
    WHERE scope IS NOT NULL;

CREATE INDEX IF NOT EXISTS conversation_stream_scope_agent_idx
    ON public.conversation_stream (scope, agent_id)
    WHERE scope IS NOT NULL AND agent_id IS NOT NULL;

ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS scope TEXT;
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS project_id TEXT;
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS agent_id TEXT;

CREATE INDEX IF NOT EXISTS qa_pairs_scope_project_idx
    ON public.qa_pairs (scope, project_id)
    WHERE scope IS NOT NULL;

CREATE INDEX IF NOT EXISTS qa_pairs_scope_agent_idx
    ON public.qa_pairs (scope, agent_id)
    WHERE scope IS NOT NULL AND agent_id IS NOT NULL;
