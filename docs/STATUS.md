# Current status

_Last updated: 2027-01-02_

This page is the maintained public snapshot of what Hippocampus currently supports. It intentionally separates **current product capability** from older milestone/evidence documents retained in the repository.

## Project stage

Hippocampus is a **public beta (`v4.27.1`)**. It is self-hosted, local-first software with strong automated CI coverage (Linux/PG16+pgvector, Node 22, Windows, and macOS), though first-party interactive use is still primarily developer-focused.

The project has completed its first major host-adapter phase:

- core install/bootstrap and source durability;
- a thin shared bridge contract;
- source-level idempotency;
- automatic memory for pi;
- automatic memory for DeepSeek Harness (DSH);
- source-trace closure for recalled QA references;
- one-click import of existing history (Hermes / DSH / pi / memory-md).

One-click history import, explicit-memory correction, and **M03 derived correction propagation are complete**. M03 preserves stale derived artifacts physically while suppressing them from current recall when they can be deterministically linked to a user correction. Final isolated Y400 acceptance: **136/136 checks PASS**, exact-head CI green, production mutation NONE. Evidence: `evidence/m03-derived-propagation-20261003/`.

## Supported host surface

| Host | Support | Tested version / evidence | Notes |
| --- | --- | --- | --- |
| **MCP Clients** (Claude Code, Codex, Cursor, Antigravity) | **SCOPED GATEWAY** | `v3-core mcp --transport stdio\|http` (`2025-03-26` / `2025-06-18`); loopback & Bearer-token tests in CI | 7 focused tools (`memory_recall`, `memory_remember`, `memory_correct`, `memory_checkpoint`, `memory_handoff`, `memory_timeline`, `memory_status`), server-pinned identity/project/tier (`read_only` / `scoped_write` / `full`), centralized anti-echo envelopes. |
| DeepSeek Harness (DSH) | **AUTO** | `@deepseek-ai/dsh@0.2.0-rc.2`, upstream `639ed015397290b3745d163aafe02ffee4aa3f84`; 54 adapter unit tests + real-host isolated integration (**18/18 checks PASS**) | Automatic user/assistant capture, current-turn recall through `agent/pre-step`, handshake scope gating, 5xx/timeout transport classification, once-per-turn latch, self-recapture exclusion, fail-open. |
| pi | **AUTO** | pi `0.99.2` (adapter), `1.0.0` (session format, import); Node `24.21.0`; real host load + isolated PostgreSQL ingest/recall/source-trace PASS | Automatic persisted-message capture, handshake scope gating, 5xx/timeout transport classification, one additive recall per user input; historical sessions importable — see [`docs/IMPORT.md`](IMPORT.md). |
| Hermes Agent | Provider / tools | Existing `v3-hermes-plugin` contract and 13-tool public surface | Hardened lifecycle guards, cold-start deadline deduction, and scoped tool blocking for shared-only targets (`topic_timeline`, `handbook`, `MOC`). |

### DSH

Current adapter: [packages/dsh-adapter](../packages/dsh-adapter/README.md)

Evidence-backed behavior:

- reads the current upstream lifecycle rather than an old local install;
- captures native DSH message/session identities;
- recalls on the current turn and injects into the same request;
- does not recapture its own injected memory;
- preserves downstream host decisions;
- fails open if the memory backend is unavailable;
- durable dedupe remains the core B01/F2 `(host, session_id, event_id)` identity.

Real-host isolated integration finished with **18 checks / 0 failures** on the final archived driver.

The model endpoint in that integration was a local credential-free stub. This validates the host/adapter/bridge/recall contract; it is not a claim about any particular external model provider.

### pi

Current adapter: [packages/pi-adapter](../packages/pi-adapter/README.md)

Evidence-backed behavior:

- package builds and loads in a real pi 0.99.2 host;
- persisted user/assistant messages are captured with native identities;
- recall is automatic and limited to once per user input;
- injection is additive and does not replace host context;
- recalled QA references resolve through the core source-read path;
- isolated PostgreSQL persistence, recall and source trace pass.

A live-model A→B conversation is an optional smoke and has **not** been run on the dedicated test laptop because no model credential is configured there. It is not treated as a code-acceptance blocker.

## Core status

Current evidence-backed core behavior includes:

- PostgreSQL/pgvector-backed source storage;
- fresh bootstrap;
- source event ingest;
- source-level idempotent replay;
- explicit-memory canonical writes;
- keyword recall and optional embedding/vector paths;
- source trace from recall reference back to stored evidence;
- backup/restore;
- fail-closed test isolation fixes;
- host-facing fail-open behavior.

The repository contains additional observer/topic/yin/E1/journal and research paths. Their presence does **not** automatically make them part of the supported product surface.

Structured Topic V2 (`prefetch.topic_v2_mode`, **enabled by default**) replaces legacy HDBSCAN/cosine-threshold clustering (`topic_cluster.py`, `topic_fusion.py`, `topic_maintain.py`, `topic_refine.py`, now removed) with two-phase structured dossiers, a read-side freshness guard, single-writer isolation on `public.topics` (Observer writes `observation_notes` only; E1 reads `topics` read-only and routes supported providers through `llm_gateway`), and an isolated PostgreSQL + pgvector CI acceptance gate — see [TOPIC-V2-ARCHITECTURE.md](TOPIC-V2-ARCHITECTURE.md).

## Reliability rules that are now part of the product contract

1. **Raw/source memory is authoritative.** Derived indexes may be rebuilt; the source should not be truncated to satisfy an embedding limit.
2. **Durability and derivation are separate outcomes.** A source write can succeed even when an optional embedding/provider step fails.
3. **Canonical event identity is host + session + event.** Retry/reload must not create a second durable source for the same event.
4. **Host integration fails open.** Memory failure must not make the host agent unusable.
5. **Destructive tests fail closed on isolation.** Missing test configuration must never fall back to production.
6. **Recall references must resolve.** The system should not emit a source reference that its own read path cannot open.

## Current limitations

- Public alpha; no production-readiness claim.
- First-party acceptance is still Windows-heavy.
- Current DSH/pi adapters are text-first.
- pi live-model A→B smoke has not been executed on the dedicated test machine.
- DSH live integration used a credential-free model stub.
- Minimum compatible DSH version is not claimed; the current tested target is `0.2.0-rc.2`.
- The pi package is still a local package workflow rather than a broad registry-distribution promise.
- Not every internal memory derivation path has the same acceptance depth as source ingest and host adapters.
- The history-import acceptance run used synthetic Hermes content (on the real schema) plus real DSH/pi session files; a full real-history import on an end-user machine has not been executed yet.
- Multi-host portability beyond the current adapters remains a later expansion area.

See [KNOWN-LIMITATIONS.md](KNOWN-LIMITATIONS.md) for the longer engineering inventory.

## Current development direction

The host-adapter milestone is complete enough to stop making integrations the default priority.

**Completed milestones through `v4.4.1` (PR #44 – #82+):**

- **I01 / P0-A / P0-C1 & C2 / B6**: one-click history import (`hippocampus import auto`), late-assistant QA derivation, autonomous/async delivery durability (`assistant_deliveries`) with lexical + vector recall (`vector_delivery_candidates`), and metadata-only async boundary persistence.
- **M04-1 point-in-time read (`as_of`)**: `read_version(id, as_of=T)` across `recorded` and `effective` timelines.
- **Observer & Unified `llm_gateway`**: strict observer output contract, anti-growth / degeneration retry, live `providers:` / `models:` / `topic_v2:` config surfaces, and per-model thinking capability routing.
- **Topic V2 (default on) & Operational Hardening (`v4.3.8`–`v4.3.9`)**: three-layer PostgreSQL `topic_claims` / `topic_claim_evidence` / `topic_v2_state` persistence, bounded worker recovery, fallback polling (`60s` default) + stale-backlog degradation, dead-letter & truncation isolation, `v3_health` + `hippocampus health --json` `DM05_topic_v2` observability, `topics-v2 --inspect-dead-letters` / `--retry-dead-letter` CLI, and an isolated `pgvector/pg16` CI gate (verified by 5.9h production soak).
- **Phase 2 Closeout (`v4.4.0`–`v4.4.1`)**:
  - M03 `derived_invalidation` connected to Topic V2 `public.topic_claim_evidence` (+ `PgPool` `_lease_slots` fix in `ActiveMemoryReader`);
  - `v3_topic_correct` graduated to PostgreSQL + Topic V2 (`edit` / `merge` / `add_entry` / `delete` / `create` / `correct_claim`) with recall-cache invalidation;
  - `assistant_deliveries` non-blocking embedding write, `vector_delivery_candidates()` recall, `embedding_backfill --table assistant_deliveries [--reembed-mismatched]`, and `DM06_assistant_deliveries` / `v3_health` coverage checks;
  - `v3hermes` cold-start & rebind `prefetch` lock safety (`_ensure_core_for_read`).

- **Phase 3A — Temporal Depth (`v4.5.0`)**:
  - **M04-2 interval queries**: `ActiveMemoryReader.read_version(..., from_ts=..., to_ts=..., basis='recorded'|'effective')` + `v3_get(target='memory'|'hm')` return single-snapshot ordered `segments` and `transitions` over `[from_ts, to_ts]`, preserving fail-closed `EFFECTIVE_TIME_INDETERMINATE` and `NO_VERSION_IN_INTERVAL`.
  - **Topic V2 `effective_at` & claim timeline**: additive `public.topic_claims.effective_at`, `v3_topic_correct(..., effective_at=...)`, `query_topic_claims_timeline()` / `v3_get(target='topic_timeline')`, and `topics-v2 --timeline`.
- **Phase 3B — CRL & Long-Task Continuity (`v4.6.0`)**:
  - **Cognitive Recall Loop (`v3core.crl`)**: 7 event types, zero-LLM detectors, bounded policy (max 2 auto-recalls/turn, 30s cooldown, `EXPLICIT_MEMORY_CUE` bypass, `PrefetchDeadline` fail-open), wired into `V3Core`, `V3HermesProvider.on_tool_result`, `v3_manage(action='crl_evaluate')` / `v3_get(target='crl_status')`, and `POST /crl/evaluate`.
  - **Session Checkpoints (`v3core.session_checkpoint`)**: additive `public.session_checkpoints` + atomic local JSON dual-store, `on_pre_compress` checkpoint persistence (preserving v1 API), `MemoryInjector` continuity injection + `parent_session_id` handoff, `v3_manage(action='checkpoint')` / `v3_get(target='checkpoint')`, `GET/POST /checkpoints`, and LoCoMo lab full-sidecar bootstrap parity — see [CRL-AND-CHECKPOINTS.md](CRL-AND-CHECKPOINTS.md).
- **Phase 4 — Shared Brain + Local Bodies (`v4.7.0`)**:
  - **Multi-Body Scopes & Advisory Locks (`v3core.memory_scope`)**: `global` / `project` / `agent` / `session` scopes, fail-closed `SCOPE_OWNERSHIP_CONFLICT` mutation protection, `ReadContext` read filtering across `ActiveMemoryReader` and `prefetch`, `session_checkpoints` `scope='project'` cross-body handoff, and PostgreSQL `pg_advisory_lock` serialization on Topic V2 consolidation.
  - **Configurable Embedding Dimensions (`v3core.vector_dim`)**: `hippocampus bootstrap --embed-dim <32..4096>` (auto-stripping IVFFlat above 2000 dims), `yin_pool` dynamic dim DDL, and multi-table `doctor_full` dimension-skew detection.
  - **Cross-Platform Packaging**: POSIX installers (`install/install.sh`, `install/uninstall.sh`) and Ubuntu/macOS wheel packaging CI matrix — see [SHARED-BRAIN-AND-DIMENSIONS.md](SHARED-BRAIN-AND-DIMENSIONS.md).
- **Phase 5A (`v4.8.0`) — Recall Latency Telemetry, CRL Fast-Lane & Health Hygiene**:
  - **Recall Telemetry (`v3core.recall_telemetry`)**: PII-free stage-level P50/P95/max tracking (`embed` / `keyword` / `vector` / `topic` / `yin_notes` / `fusion` / `rerank` / `total`) surfaced in `v3_health` (`checks.recall_latency`), whitespace-normalized query embedding caching, and `prefetch.crl_fast_lane` (default `true`) skipping slow rerank/yin/notes during mid-turn CRL recalls.
  - **Health Warn Zeroing & Topic Hygiene**: `DM01_topics` / `DM04_derived_last` now recognize Topic V2 timestamps, `embedding_backfill` supports `explicit_memories` (`MW05`), and `v3-core topics-v2 --hygiene` reports active-claim bloat & `effective_at` coverage.
- **Phase 5B (`v4.9.0`) — Claim-Aware Structured Topic Recall & Quantitative Eval**:
  - **Claim-Aware Recall (`v3core.claim_recall`)**: selects top relevant `status='active'` claims from `public.topic_claims` + `topic_claim_evidence` with `effective_at` & `#qa_id` lineage (`prefetch.claim_aware_topic_recall`, default `true`), eliminating superseded-claim leakage from bloated dossiers.
  - **Quantitative A/B Benchmark & PG16 E2E**: added `eval.locomo_recall_v2.benchmark_v490` and closed PG16 integration coverage for multi-version `explicit_memories` M04-2 interval reads, M03 Topic V2 invalidation propagation, and `correct_claim + effective_at` timelines.
- **M1–M5 & Evidence Selection (`v4.21`–`v4.24.2`)**:
  - **M1–M5 Foundation**: provenance audit & `m1_scope_attribution` schema, M2 bounded evidence selection (`rerank_window` + `source_dedupe` active in production), M3 revision/temporal continuity, M4 cross-host `TaskHandoff`, and M5 scale/recovery verification.
  - **Recall Latency & Runtime Integrity**: vector/snapshot latency optimization, timeout fallback to base layers (`identity` / `situation` / `checkpoint`), and bounded parent-child launcher verification in `hippocampus doctor --runtime`.
- **Scoped Rollout & Zero-Leak Isolation (`v4.25.0`–`v4.25.1`)**:
  - Scoped `build_memory_context` session continuity, IVFFLAT-safe `WITH scoped_candidates AS MATERIALIZED (...)` pre-filtering, `hippocampus doctor --scope`, and strict `4.25.1` isolation keeping legacy unscoped `explicit_memories` owned by `default` (never implicitly inherited as `global` by scoped callers).
- **Universal Scoped MCP Gateway (`v4.26.0`–`v4.26.1`)**:
  - **Focused 7-Tool Kernel (`v4.26.0`)**: `v3core.mcp_gateway` exposes `memory_recall`, `memory_remember`, `memory_correct`, `memory_checkpoint`, `memory_handoff`, `memory_timeline`, and `memory_status` with server-pinned `body_id`/`project_id`/`permission_tier` (`read_only` / `scoped_write` / `full`) and anti-echo provenance envelopes.
  - **Streamable HTTP Transport (`v4.26.1`)**: `v3core.mcp_http` adds zero-dependency Streamable HTTP (`POST /mcp`, `DELETE /mcp`, `GET /health`) with SHA-256 Bearer token-to-identity binding, `Mcp-Session-Id` ownership enforcement, and Host/Origin CSRF protection so multiple hosts share one `V3Core` + `PgPool`.
- **Public Beta Hardening (`v4.27.0`–`v4.27.1`, PR #169–#221)**:
  - **Reliability & Zero Silent Loss**: fixed history-import SQL `%` escaping & multi-profile DB routing, canonical provider `event_id` shadow anchoring, periodic disk outbox redrive sweep (15s), per-job LiveBuffer fallback deduplication, and 6-stage PG16+pgvector E2E lifecycle acceptance tests.
  - **Security, Isolation & Anti-Echo**: centralized `v3core.anti_echo` (fail-closed unclosed-tag truncation + adapter recall banner detection across all write paths), symmetric `session` owner checks across read paths, fail-closed blocking of scoped access to `topic_timeline`/`handbook`/`MOC`/checkpoints/legacy deletes, Host/Origin guards on `v3core.serve`, pinned MCP session conflict checks, substantive-quote `revision_guard`, post-commit cache invalidation + invalidated-topic merge blocking, and centralized error/traceback/home-path log redaction across 20 core modules.
  - **Concurrency & Host Stability**: single-flight snapshot coalescing with monotonic `write_seq`/`invalidation_epoch`, lock-free `PgPool` closes, non-blocking vector executor teardown with reservation-token callbacks, bounded HTTP/MCP servers (503 shedding, socket/chunked timeouts, timed drain), Hermes lifecycle deadlock prevention, and Pi/DSH handshake scope gating + 5xx/timeout transport classification.
  - **Unified Release Tagging & Cross-Platform CI**: `main` push triggers enabled; Linux/PG16/Node, Windows, and macOS packaging/smoke checks all green.
  - **Existing-DB Upgrade Hotfix (`v4.27.1`)**: placed `ALTER TABLE public.derived_memory_invalidations ADD COLUMN IF NOT EXISTS rebuilt_from_memory_id TEXT` before its partial index in `derived_memory_invalidations.sql` so `hippocampus upgrade --apply` succeeds cleanly on pre-`v4.27.0` databases.

**Next milestone:**

1. **v1.0 Stabilization & Modularization**: staged extraction of oversized core modules (`v3core/__init__.py`, `recall_pool.py`), real-world recall quality evaluation, and streamlined onboarding UX.

## Research signal

Historical LoCoMo evaluation:

- Hippocampus: **1077.5 / 1540 = 69.97%**
- no-long-term-memory baseline: **6.85%**
- gold-context reference: **75.84%**

See [evaluation/locomo-recall-v2.md](evaluation/locomo-recall-v2.md) for protocol details and caveats.

## Historical documents

Older files such as [PUBLIC_ALPHA_SUPPORTED_SURFACE.md](PUBLIC_ALPHA_SUPPORTED_SURFACE.md), B01/F2/F3 milestone documents and integration evidence are intentionally kept for traceability.

They answer **“how did we establish this?”**

This page answers **“what do we support now?”**
