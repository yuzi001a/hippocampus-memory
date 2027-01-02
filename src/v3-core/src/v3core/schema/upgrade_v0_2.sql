-- =============================================================================
-- upgrade_v0_2.sql — additive existing-install upgrade for v0.2 (first-user
-- release). Owned by the existing-install closure task; child A owns the
-- qa_embedding_chunks.sql artifact and that file is NOT duplicated here.
--
-- Scope (additive only — no destructive reset, no data rewrite):
--   * Create public.explicit_memories (verbatim reuse of explicit_memories.sql
--     via the canonical ALPHA_BOOTSTRAP_INCLUDE marker, so the table stays
--     single-sourced across fresh bootstrap and existing-install upgrade).
--   * Create public.schema_versions (a tiny migration ledger used to record
--     that the upgrade ran; it is the single artifact that the doctor and
--     downstream tools key off for "has this install been upgraded to v0.2?").
--   * Idempotent ADD COLUMN IF NOT EXISTS guards for any later columns that
--     an older install may lack (qa_pairs.embed_model / created_at /
--     tool_calls / tool_results / turn_id / source / source_id, topics
--     .embed_model / note_ref / last_observer_ts, topic_entries.embed_model /
--     source_qa_id, observation_notes.embed_model, yin_paragraphs.embed_model).
--     These are the same ADD COLUMN IF NOT EXISTS seams that ship in
--     alpha_bootstrap.sql — the upgrade file is intentionally a strict subset
--     of that file, so re-running bootstrap after upgrade is safe.
--   * IF NOT EXISTS on every CREATE TABLE / CREATE INDEX / CREATE EXTENSION.
--   * schema_versions row is INSERTed via INSERT ... ON CONFLICT DO NOTHING
--     so the upgrade is safe to re-run.
--
-- Out of scope (child A owns):
--   * qa_embedding_chunks sidecar DDL — the upgrade tool will *consume* that
--     artifact if and only if the file is present in the installed package
--     (v3core.schema.qa_embedding_chunks.sql). The upgrade MUST NOT silently
--     succeed when qa_embedding_chunks.sql is missing on a v0.2 install: the
--     tool reports the missing artifact and exits with status 2 (operator
--     must decide: rebuild child-A artifact, or accept the partial upgrade).
--
-- Boundary (hard guarantee — enforced by test):
--   * No DROP, no TRUNCATE, no DELETE, no ALTER COLUMN ... DROP, no UPDATE.
--   * No data rewrite — every statement is structural only.
--   * Single BEGIN / COMMIT transaction. If any statement raises, the
--     entire upgrade rolls back; the schema_versions row is only written
--     on a successful COMMIT.
--
-- This file is wrapped in BEGIN / COMMIT by the apply path. The dry-run path
-- parses it without executing it.
-- =============================================================================

BEGIN;

-- -----------------------------------------------------------------------------
-- pgvector extension — required by VECTOR(1024) columns on the explicit
-- memory table. Idempotent: no-op when the extension is already installed.
-- -----------------------------------------------------------------------------
CREATE EXTENSION IF NOT EXISTS vector;

-- -----------------------------------------------------------------------------
-- explicit_memories — verbatim reuse of the canonical artifact. The marker
-- line below is the same single-source-of-truth anchor the bootstrap uses;
-- the apply path replaces it with the body of explicit_memories.sql at apply
-- time, and the dry-run path reports "explicit_memories.sql present" without
-- writing anything.
-- -----------------------------------------------------------------------------
-- >>> ALPHA_BOOTSTRAP_INCLUDE: schema/explicit_memories.sql <<<

-- -----------------------------------------------------------------------------
-- memory_relations — M01 memory-correction relation sidecar.
--
-- Same single-source-of-truth pattern as explicit_memories: the marker
-- below is replaced with the body of memory_relations.sql at apply time.
-- Placement is immediately AFTER explicit_memories because every edge
-- references public.explicit_memories(memory_id).
--
-- Additive and idempotent by construction (CREATE TABLE / CREATE INDEX
-- IF NOT EXISTS only). Historic rows pre-date the relation and are left
-- untouched — no backfill, no data rewrite, no assumption that old
-- memories already have version relations.
-- -----------------------------------------------------------------------------
-- >>> ALPHA_BOOTSTRAP_INCLUDE: schema/memory_relations.sql <<<

-- -----------------------------------------------------------------------------
-- derived_memory_invalidations — M03 derived-memory invalidation sidecar.
--
-- Body is NOT inlined: schema/derived_memory_invalidations.sql is the canonical
-- artifact and is spliced here through the same ALPHA_BOOTSTRAP_INCLUDE
-- mechanism as explicit_memories / memory_relations, so the repo DDL stays
-- single-sourced and the packaged copy ships inside the installed wheel.
--
-- Placement: immediately AFTER memory_relations (and therefore after
-- explicit_memories), because the sidecar references
-- public.explicit_memories(memory_id) and records the
-- public.memory_relations(relation_id) edge. Do not move this marker above
-- either of them — the fresh-install dependency-order test enforces the order.
--
-- The table is REQUIRED, not optional. An expansion that cannot splice it
-- fails loudly (FileNotFoundError) rather than producing an install that
-- silently lacks the invalidation schema. Additive and idempotent by
-- construction (CREATE TABLE / CREATE INDEX IF NOT EXISTS only): historic
-- derived artifacts pre-date the sidecar and are left untouched — no backfill,
-- no data rewrite.
-- -----------------------------------------------------------------------------
-- >>> ALPHA_BOOTSTRAP_INCLUDE: schema/derived_memory_invalidations.sql <<<

-- -----------------------------------------------------------------------------
-- schema_versions — minimal migration ledger. One row per applied upgrade.
-- A separate upgrade tool MAY add additional rows; this file's role is to
-- create the table + record the v0.2 upgrade.
--
-- The doctor `_check_schema_version` and `_check_migration_state` checks key
-- off this table when it exists; on an install that pre-dates the table they
-- fall back to counting canonical alpha tables (existing behavior, preserved).
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS public.schema_versions (
    version        TEXT        PRIMARY KEY,
    description    TEXT        NOT NULL DEFAULT '',
    applied_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    applied_by     TEXT        NOT NULL DEFAULT 'hippocampus upgrade'
);

-- The v0.2 upgrade row. Idempotent: re-running the upgrade is a no-op.
INSERT INTO public.schema_versions (version, description)
VALUES ('v0.2', 'additive existing-install upgrade: explicit_memories + schema_versions ledger + ADD COLUMN IF NOT EXISTS guards')
ON CONFLICT (version) DO NOTHING;

-- M01 memory-correction migration row. This row is the operator-facing
-- answer to "has this install been migrated for explicit correction?".
-- It is keyed on the SAME artifact the apply path just ran, so the
-- ledger can never claim the relation schema exists when it does not.
-- Idempotent: re-running the upgrade is a no-op.
INSERT INTO public.schema_versions (version, description)
VALUES ('v0.3', 'additive memory-correction migration: public.memory_relations sidecar (schema/memory_relations.sql); existing memories are not backfilled')
ON CONFLICT (version) DO NOTHING;

-- -----------------------------------------------------------------------------
-- Idempotent ADD COLUMN IF NOT EXISTS guards — match the same set of "later
-- columns" alpha_bootstrap.sql ships. Re-applying the upgrade on a database
-- that already has them is a no-op; running it on an older install adds
-- exactly what alpha_bootstrap.sql would add on a fresh bootstrap.
-- -----------------------------------------------------------------------------
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS source_id    TEXT;
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS turn_id      INTEGER;
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS source       TEXT NOT NULL DEFAULT 'live_sync';
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS tool_calls   JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS tool_results JSONB NOT NULL DEFAULT '[]'::jsonb;
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS embed_model  TEXT NOT NULL DEFAULT '';
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW();
-- Legacy observer row shape column. Nullable, never written by the live path,
-- but the file-import writer (importers/qa_pairing.emit_qa_pairs) still names
-- it in its INSERT — an install without it fails every import with 42703.
-- Additive and nullable, so adding it to a populated table rewrites nothing.
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS chars        INTEGER;
-- P0-A: per-QA membership ledger of assistant events already merged into the
-- answer row (same DDL as alpha_bootstrap.sql). Existing rows default to an
-- empty ledger.
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS merged_event_ids JSONB NOT NULL DEFAULT '[]'::jsonb;
-- Canonical QA identity (additive only): same DDL as alpha_bootstrap.sql so
-- existing installs converge with fresh bootstrap. Nullable source_host and
-- source_event_id plus a partial unique index over complete identity tuples;
-- historic NULL rows are untouched and unconstrained; no backfill, no rewrite.
--
-- Optional read-only detection check for pre-upgrade legacy duplicate QA rows
-- (both qa_sync/<host>/<session_id>/<event_id> and
-- qa_import/<host>/<session_id>/<event_id> present for one canonical turn):
--   SELECT s.host, s.session_id, s.event_id, array_agg(q.id ORDER BY q.id) AS qa_ids
--     FROM public.conversation_stream s
--     JOIN public.qa_pairs q
--       ON (q.source_host = s.host AND q.session_id = s.session_id AND q.source_event_id = s.event_id)
--       OR ((q.source_host IS NULL OR q.source_event_id IS NULL)
--           AND q.source_id IN (
--               'qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
--               'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id
--           ))
--    WHERE s.role = 'user' AND s.host IS NOT NULL AND s.session_id IS NOT NULL AND s.event_id IS NOT NULL
--    GROUP BY s.host, s.session_id, s.event_id
--   HAVING COUNT(DISTINCT q.id) > 1;
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS source_host TEXT;
ALTER TABLE public.qa_pairs
    ADD COLUMN IF NOT EXISTS source_event_id TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS qa_pairs_canonical_source_uniq
    ON public.qa_pairs (source_host, session_id, source_event_id)
    WHERE source_host IS NOT NULL AND session_id IS NOT NULL AND source_event_id IS NOT NULL;

ALTER TABLE public.topics
    ADD COLUMN IF NOT EXISTS note_ref         TEXT;
ALTER TABLE public.topics
    ADD COLUMN IF NOT EXISTS last_observer_ts TIMESTAMPTZ;
ALTER TABLE public.topics
    ADD COLUMN IF NOT EXISTS embed_model      TEXT;
ALTER TABLE public.topics
    ADD COLUMN IF NOT EXISTS created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW();

ALTER TABLE public.topic_entries
    ADD COLUMN IF NOT EXISTS source_qa_id BIGINT;
ALTER TABLE public.topic_entries
    ADD COLUMN IF NOT EXISTS embed_model  TEXT;

ALTER TABLE public.observation_notes
    ADD COLUMN IF NOT EXISTS embed_model TEXT NOT NULL DEFAULT '';

ALTER TABLE public.yin_paragraphs
    ADD COLUMN IF NOT EXISTS embed_model TEXT NOT NULL DEFAULT '';

-- F2 canonical source identity (additive only, 2026-09-28): same DDL as
-- alpha_bootstrap.sql so existing installs converge with fresh bootstrap.
-- Nullable columns + partial unique index over complete identity tuples;
-- historic NULL rows are untouched and unconstrained; no backfill, no rewrite.
ALTER TABLE public.conversation_stream
    ADD COLUMN IF NOT EXISTS host TEXT;
ALTER TABLE public.conversation_stream
    ADD COLUMN IF NOT EXISTS event_id TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS conversation_stream_host_session_event_uniq
    ON public.conversation_stream (host, session_id, event_id)
    WHERE host IS NOT NULL AND session_id IS NOT NULL AND event_id IS NOT NULL;

-- P0-A source provenance (additive only, 2026-10-04): same DDL as
-- alpha_bootstrap.sql so existing installs converge with fresh bootstrap.
-- Nullable host_turn_id + partial index; historic NULL rows untouched.
ALTER TABLE public.conversation_stream
    ADD COLUMN IF NOT EXISTS host_turn_id TEXT;
CREATE INDEX IF NOT EXISTS conversation_stream_host_turn_idx
    ON public.conversation_stream (session_id, host_turn_id)
    WHERE host_turn_id IS NOT NULL;

-- Session provenance (additive only, 2026-11-11): same DDL as
-- alpha_bootstrap.sql. session_source = host-native "how was this session
-- created" (tool/cron/oneshot/subagent = machine, desktop/tui/feishu = human).
-- Pairing excludes machine sessions from the QA layer; NULL rows stay
-- fail-open so upgraded installs keep their historic pairing behaviour.
ALTER TABLE public.conversation_stream
    ADD COLUMN IF NOT EXISTS session_source TEXT;
CREATE INDEX IF NOT EXISTS conversation_stream_session_source_idx
    ON public.conversation_stream (host, session_source)
    WHERE session_source IS NOT NULL;

-- M1-3 additive scope/attribution columns (nullable, no historic backfill).
-- >>> ALPHA_BOOTSTRAP_INCLUDE: schema/m1_scope_attribution.sql <<<

-- >>> ALPHA_BOOTSTRAP_INCLUDE: schema/observation_embedding_chunks.sql <<<

-- -----------------------------------------------------------------------------
-- embedding_failures — durable retry ledger for failed embedding writes.
--
-- This table is declared by alpha_bootstrap.sql but was missing from the
-- upgrade path until v0.4: an existing install could never obtain it through
-- the formal additive upgrade, so `hippocampus upgrade` reported success while
-- the failure ledger stayed unbuildable. Same single-source marker as the other
-- sidecars; additive and idempotent (CREATE TABLE / INDEX IF NOT EXISTS only).
-- -----------------------------------------------------------------------------
-- >>> ALPHA_BOOTSTRAP_INCLUDE: schema/embedding_failures.sql <<<

-- -----------------------------------------------------------------------------
-- assistant_deliveries — P0-C2 autonomous/async assistant delivery (derived).
--
-- Same single-source-of-truth pattern as the other sidecars: the marker below
-- is replaced with the body of assistant_deliveries.sql at apply time.
-- Additive and idempotent by construction (CREATE TABLE / CREATE INDEX
-- IF NOT EXISTS only).  Historic source rows pre-date the delivery container
-- and are left untouched — no backfill, no data rewrite.
-- -----------------------------------------------------------------------------
-- >>> ALPHA_BOOTSTRAP_INCLUDE: schema/assistant_deliveries.sql <<<

-- -----------------------------------------------------------------------------
-- topic_claims + topic_claim_evidence — Topic V2 relational claims & evidence.
-- -----------------------------------------------------------------------------
-- >>> ALPHA_BOOTSTRAP_INCLUDE: schema/topic_claims.sql <<<

-- -----------------------------------------------------------------------------
-- session_checkpoints — Phase 3B durable continuity checkpoints.
-- -----------------------------------------------------------------------------
-- >>> ALPHA_BOOTSTRAP_INCLUDE: schema/session_checkpoints.sql <<<

-- -----------------------------------------------------------------------------
-- v0.4 — the cumulative schema revision this upgrade brings an existing
-- install to. Recorded LAST, inside the same transaction, so the row can only
-- exist if every statement above committed.
--
-- Why a new row instead of relying on v0.2: v0.2 does not describe the columns
-- and tables added after 2026-09-18 (merged_event_ids, the F2 identity
-- columns, note_ref/last_observer_ts, the sidecars). An install that carries
-- only v0.2 is NOT current, and the doctor now says so instead of treating any
-- ledger row as proof of a healthy schema.
-- -----------------------------------------------------------------------------
INSERT INTO public.schema_versions (version, description)
VALUES ('v0.4', 'cumulative existing-install contract: P0-A merged_event_ids + F2 identity columns + qa_pairs.chars + memory_relations/derived_memory_invalidations/assistant_deliveries/embedding_failures sidecars')
ON CONFLICT (version) DO NOTHING;


-- Full-text yin tables (E1 identity layer). Same DDL as e1._ensure_yin_tables():
-- E1 creates them itself so a fresh database can dual-write before bootstrap runs,
-- but an upgraded install must get them from here as well — otherwise the schema
-- contract reports "these tables exist in the DDL but no upgrade path creates them".
CREATE TABLE IF NOT EXISTS public.yin (
    id BIGSERIAL PRIMARY KEY,
    version TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_current BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS yin_version_idx ON public.yin (version);
CREATE INDEX IF NOT EXISTS yin_is_current_idx ON public.yin (id DESC) WHERE is_current = TRUE;
CREATE TABLE IF NOT EXISTS public.yin_history (
    id BIGSERIAL PRIMARY KEY,
    version TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    is_current BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS yin_history_version_idx ON public.yin_history (version);
CREATE INDEX IF NOT EXISTS yin_history_is_current_idx ON public.yin_history (id DESC) WHERE is_current = TRUE;

ALTER TABLE public.derived_memory_invalidations
    ADD COLUMN IF NOT EXISTS rebuilt_from_memory_id TEXT;
CREATE INDEX IF NOT EXISTS derived_memory_invalidations_rebuilt_from_memory_id_idx
    ON public.derived_memory_invalidations (rebuilt_from_memory_id)
    WHERE rebuilt_from_memory_id IS NOT NULL;

-- -----------------------------------------------------------------------------
-- v0.5 — cumulative post-v0.4 schema contract: M1 scope attribution, Topic V2
-- claims/state, session_checkpoints, yin/yin_history,
-- derived_memory_invalidations.rebuilt_from_memory_id, and topics.created_at.
-- Recorded LAST inside the transaction so the row exists only if every
-- statement above committed.
-- -----------------------------------------------------------------------------
INSERT INTO public.schema_versions (version, description)
VALUES ('v0.5', 'cumulative existing-install contract: M1 scope attribution + Topic V2 claims/state + session_checkpoints + yin/yin_history + derived_memory_invalidations.rebuilt_from_memory_id + topics.created_at guard')
ON CONFLICT (version) DO NOTHING;

COMMIT;

-- =============================================================================
-- End of artifact. The apply path appends the qa_embedding_chunks.sql artifact
-- (when present) BEFORE this COMMIT, in a separate transaction that records
-- its own schema_versions row. See distribution_cli._upgrade_apply for the
-- orchestration.
-- =============================================================================
