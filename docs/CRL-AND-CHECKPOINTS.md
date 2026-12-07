# Cognitive Recall Loop (CRL) & Session Checkpoints (`v4.6.0`)

Phase 3B completes the **CRL & Long-Task Continuity** contract while keeping Hippocampus storage/retrieval cleanly separated from cognitive orchestration.

## 1. Cognitive Recall Loop (`v3core.crl`)

- **7 Canonical Event Types**:
  `HYPOTHESIS_CONFLICT`, `NEW_ENTITY`, `PHASE_CHANGE`, `CONTEXT_GROWTH`, `HIGH_IMPACT_DECISION`, `EXPLICIT_MEMORY_CUE`, `TOOL_OBSERVATION`.
- **Bounded & Fail-Open Policy (`RecallPolicy`)**:
  - Max `2` auto-recalls per turn (`prefetch.crl_max_auto_recalls_per_turn`).
  - `30s` cooldown between auto-recalls (`prefetch.crl_cooldown_seconds`).
  - `event_id` deduplication + injected item fingerprint deduplication (`V3SessionContext.crl_state`).
  - `EXPLICIT_MEMORY_CUE` bypasses turn budget and cooldown.
  - Strict `PrefetchDeadline` budget; timeouts and retriever errors fail open without interrupting the host turn.
- **Zero-LLM Detectors**: `detect_from_tool_observation()` and `detect_from_text()`.
- **Production Entry Points**:
  - `V3Core.evaluate_crl_event()` / `V3Core.observe_tool_result()` / `V3Core.get_crl_status()`
  - `V3HermesProvider.on_tool_result()`
  - `v3_manage(action="crl_evaluate")` & `v3_get(target="crl_status")`
  - HTTP Bridge `POST /crl/evaluate` (`CAPABILITIES["crl"] = "v1"`)

## 2. Session Checkpoints (`v3core.session_checkpoint`)

- **Dual-Store Persistence**:
  - Atomic local JSON under `<state_dir>/session_checkpoints/<safe_sid>.json` (keeps latest 20 per session).
  - PostgreSQL `public.session_checkpoints` (`schema/session_checkpoints.sql`, included in `alpha_bootstrap.sql` & `upgrade_v0_2.sql`), checked dynamically via `to_regclass('public.session_checkpoints')` with automatic local fallback.
- **Lifecycle Integration**:
  - `V3HermesProvider.on_pre_compress()` persists a deterministic `SessionCheckpoint` (keeping `pre_compress_checkpoint_api_version = 1` intact) and returns `[任务检查点恢复]` + high-signal snippets.
  - `V3Core.switch_session()` / `V3HermesProvider.on_session_switch()` captures `parent_session_id` on `V3SessionContext`.
  - `MemoryInjector.build_context()` injects the latest session or parent checkpoint once per `checkpoint_id` within `inject.max_chars` (`prefetch.include_session_checkpoint = True`).
- **Tools, CLI & Bridge**:
  - `v3_manage(action="checkpoint")` & `v3_get(target="checkpoint")`
  - `python -m v3core.session_checkpoint --session <sid> [--list] [--json]`
  - HTTP Bridge `POST /checkpoints` & `GET /checkpoints` (`CAPABILITIES["checkpoints"] = "v1"`)

## 3. LoCoMo Lab Topic V2 & Phase 3A/3B Bootstrap Parity

`eval/locomo_recall_v2/lab.py` (`_compose_bootstrap_sql`) now expands all `ALPHA_BOOTSTRAP_INCLUDE` sidecars (`memory_relations`, `derived_memory_invalidations`, `topic_claims` with `effective_at`, `session_checkpoints`, etc.) so isolated LoCoMo / three-layer eval runs automatically receive the full current schema.
