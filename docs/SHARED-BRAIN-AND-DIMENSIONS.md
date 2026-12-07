# Shared Brain + Local Bodies & Configurable Dimensions (`v4.7.0`)

Phase 4 establishes multi-body isolation, cross-body project handoff, configurable pgvector dimensions, and cross-platform packaging toward Beta / v1.0.

## 1. Shared Brain + Local Bodies (`v3core.memory_scope`)

- **4 Scopes**: `global` (default, backward-compatible), `project` (requires `project_id`), `agent` (requires `agent_id`), `session` (requires `session_id`).
- **Fail-Closed Validation & Ownership Protection**:
  - `ActiveMemoryWriter.create()` validates `scope` / `project_id` / `agent_id` when supplied in `provenance` and rejects incomplete scope declarations.
  - `ActiveMemoryWriter.correct()` and `archive()` enforce `can_mutate(...)` when `actor_agent_id` / `actor_project_id` is supplied, returning `SCOPE_OWNERSHIP_CONFLICT` on cross-agent or cross-project mutation attempts.
  - `ActiveMemoryReader.search_keyword()`, `search_vector()`, and `prefetch(..., read_context=...)` filter results via `ReadContext` visibility rules (`is_visible`).
- **Session Checkpoints Cross-Body Project Handoff**:
  - `public.session_checkpoints` includes additive `agent_id`, `project_id`, and `scope` columns (`schema/session_checkpoints.sql`).
  - `load_latest_checkpoint(..., project_id=...)` falls back to the latest `scope='project'` checkpoint when no session/parent checkpoint matches.
- **Multi-Body PG Advisory Lock**:
  - `topic_v2.consolidate_pg_incremental()` acquires `pg_try_advisory_lock(hashtext('v3core:topic_v2:consolidate'))` via `pg_advisory_lock()`, serializing Topic V2 consolidation across separate machines/bodies sharing one PostgreSQL brain.

## 2. Configurable Embedding Dimensions (`v3core.vector_dim`)

- Default remains `1024` (`BAAI/bge-m3`); valid range is `32..4096`.
- `hippocampus bootstrap --embed-dim <DIM>` and `scripts/bootstrap_alpha_db.py --embed-dim <DIM>` render `VECTOR(1024)` to `VECTOR(<DIM>)` cleanly (and automatically skip `USING ivfflat` indexes when `dim > 2000`, pgvector's IVFFlat limit).
- `doctor_full._check_dimensions_consistency()` checks all canonical pgvector tables (`qa_pairs`, `conversation_stream`, `explicit_memories`, `topics`, `assistant_deliveries`) to detect cross-table skew as well as config-vs-DB mismatches.

## 3. Cross-Platform Packaging

- Added POSIX installers [install/install.sh](file:///d:/hippocampus-memory/install/install.sh) and [install/uninstall.sh](file:///d:/hippocampus-memory/install/uninstall.sh) alongside Windows `install.ps1`.
- CI now verifies wheel/sdist build + clean install + `hippocampus doctor --static` + `uv pip check` on **Windows, Ubuntu, and macOS**.
