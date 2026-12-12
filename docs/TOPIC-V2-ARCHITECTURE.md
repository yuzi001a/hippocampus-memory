# Topic V2: Codex-Style Two-Phase Consolidation & Freshness Guard

**Status**: **Enabled by default** (`prefetch.topic_v2_mode: true` by default; set `false` only to opt out).  
**Related Philosophy**: [DESIGN-PHILOSOPHY.md](DESIGN-PHILOSOPHY.md)

## 1. Why Replace Unsupervised Vector Clustering?

The legacy topic pipeline (`topic_cluster.py`, `topic_maintain.py`, `topic_fusion.py`, `topic_refine.py`) relied on HDBSCAN density clustering, an orphan buffer, and hardcoded cosine thresholds (`SEED_COSINE = 0.65`) followed by prose rewriting:

1. **Embedding-model brittleness**: Cosine distributions vary across OpenAI, BGE, Qwen, and Ollama models, so hardcoded thresholds misclassify or stall when developers swap providers.
2. **Stale prose accumulation**: Rewriting discussions into narrative paragraphs blurred old choices (`A`) and new decisions (`B`), causing outdated `Topic` cards (weighted `2.0` vs QA `1.0` in RRF) to outrank newer raw QA pairs.
3. **High maintenance complexity**: Nine intertwined modules and auxiliary state machines hindered debugging and open-source adoption.

Topic V2 replaces clustering with **scale-free Vector Top-K routing** + **Two-Phase Structured Consolidation** + a **Read-Side Freshness & Supersession Guard**, and removes the 4 obsolete HDBSCAN/SQLite-refine modules for a net reduction in core code size and complexity.

## 2. Two-Phase Architecture (`v3core/topic_v2.py`)

### Write Side (`TopicConsolidatorV2` + `consolidate_pg_incremental`)

1. **Phase 1 — Incremental Distillation (`distill_qa`)**:
   - Computes or reuses the QA embedding and retrieves the **Top-K** active candidate dossiers (`route_candidate_topics`, zero threshold cutoff).
   - Distills each QA into a structured `Phase1Note` (`add`, `problem`, `evolve`, `correct`, `historical_note`, or `skip`) either through `v3core.llm_gateway` or via bilingual deterministic fallback rules.
2. **Phase 2 — Structured Dossier Merge (`apply_note`)**:
   - Separates `current_claims` (active truth) from `superseded_claims` (auditable history).
   - Never mutates or deletes `qa_pairs`; every claim records `evidence_qa_ids`.
   - Advances `last_evidence_qa_id` / `last_evidence_at`, recomputes topic embeddings solely from active state, and writes a compact metadata header `<!-- topic_v2:{"v":2,"last_qa":...,"active_qas":[...],"superseded_qas":[...]} -->` (kept well under `TopicRecall`'s 500-char body slice).
   - Maintains durable crash-safe checkpoints (`topic_v2_state.json`, `topic_v2_dossiers.json`) in the profile data directory alongside PG `topics` upserts.

### Read Side (`apply_topic_v2_ranking_guard` in `recall_pool.py`)

When `prefetch.topic_v2_mode` is enabled:

1. Parses and strips internal `<!-- topic_v2:... -->` headers so metadata never leaks into prompts.
2. Demotes unstructured legacy topics or `v2` topics whose `last_qa` trails recalled raw `qa_pairs`.
3. On current-state queries: demotes `superseded_qas` and older derived `note`/`yin` layers strictly below active evidence, breaking remaining QA ties by recency.
4. On retrospective queries (`is_historical_trace_query`, e.g. *"以前为什么放弃..."* / *"Why did we drop..."*): preserves raw historical QA evidence and suppresses recency decay.

### User statements and corrections (4.18.0)

Within a single-user, unscoped Topic V2 store, the consolidator can recognize a
short self-report about residence, workplace, default editor, browser or reply
language. Each property has its own topic. The extractor reads only the user
side of the QA. It runs before the model and records the QA ID as evidence.
An explicit change retires the previous value. A correction marks the earlier
statement as erroneous. Another mention of the same value adds evidence.
Conflicting values without a clear change, mismatched predecessors, late
older events and replayed QAs leave the current claim alone.

Direct questions such as “我现在住在哪里？” and “我以前住在哪里？” read the
committed claim and check it against the original user text. A verified answer
uses the full context budget for that question without adding conversation
tails, guesses or unrelated first-round notes. A historical answer can show up
to four linked predecessors with changes distinguished from mistakes.
If there is no verified answer, ordinary retrieval still applies. Broad or
compound questions still use the standard retrieval pipeline.

The feature assumes one person per unscoped store. It does not infer ownership
across projects or agents. Scoped profiles keep the explicit-memory read
boundary. There is no automatic scan of old conversations, schema change or
rewrite of explicit memories, Observer notes or Yin paragraphs.

For other topics a model-proposed `correct` update must quote the user, extract
the new conclusion from that quote and identify active claims shown in the
chosen topic. The original conversation remains available even when the
proposal is skipped. This guard does not verify every model-generated
technical decision or summary.

## 3. Verified Benchmark Results

### Offline Ablation (`eval.topic_ablation_bench`, 18 scenarios / 5 categories)

| Profile | Overall Pass | A->B Evolution | Cross-Session Synth | Correction Residual | Historical Trace | Stale Outranks Current | False Recall | Avg Context Chars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `G0_qa_only` | 6/18 (33.3%) | 0.0% | 0.0% | 0.0% | 100.0% | 100.0% | 0.0% | 315.1 |
| `G1_obs` | 10/18 (55.6%) | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% | 384.0 |
| `G1_full` | 10/18 (55.6%) | 0.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% | 541.4 |
| `G2_freshness_only` | 18/18 (100.0%) | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 541.4 |
| `G2_structured` | 18/18 (100.0%) | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 550.0 |

### Live LLM Benchmark (`eval.topic_v2_live_bench` with `MiniMax-M3.1-Flash`)

- **42 / 42** Phase 1 calls succeeded (`failed = 0`, `adaptive_fallbacks = 0`, **`valid_json_rate = 100.0%`**)
- Total tokens: `33,341` (`prompt = 25,366`, `completion = 7,975`), total latency `119.057s`
- `G1_full`: `10/18 (55.6%)` -> `G2_live_llm`: **`18/18 (100.0%)`** (`A->B Evolution = 100.0%`, `Correction Residual = 100.0%`, `Cross-Session Synth = 100.0%`, `Historical Trace = 100.0%`, `Stale Outranks Current = 0.0%`)

## 4. Usage & Operations

```bash
# Enable / disable opt-in Topic V2 mode
python -m v3core config set-toggle prefetch.topic_v2_mode true

# Inspect persisted watermark and dossiers
python -m v3core topics-v2 --inspect

# Preview incremental PG consolidation without writing
python -m v3core topics-v2 --dry-run

# LoCoMo evaluator runs Topic V2 by default (use --no-topic-v2-mode for baseline ablation)
python -m eval.locomo_recall_v2.cli run ...
```

By default (`prefetch.topic_v2_mode: true`), `V3Core._on_live_flush` and `v3_topic_maintain` route incremental consolidation directly to Topic V2 (invalidating `TopicRecallCache` after PG commit). Setting `prefetch.topic_v2_mode` to `false` disables both flush-time consolidation and the read-side ranking guard.

## 5. Legacy Module Retirement & Verification

1. **Default-on + net code reduction (Current)**: `PrefetchConfig.topic_v2_mode` defaults to `true`, `v3_topic_maintain` routes through Topic V2, and the legacy clustering/fusion/maintain/refine modules (`topic_cluster.py`, `topic_fusion.py`, `topic_maintain.py`, `topic_refine.py`) have been removed.
2. **Single-writer decoupling & unified `llm_gateway`**:
   - **Single-writer boundary on `public.topics`**: Topic V2 exclusively owns writes to `public.topics` (and `topic_entries`). `observer.py` writes only `observation_notes` (strip-reading `topics` headers for candidate context and safely ignoring legacy `topic_updates`), and `e1.py` reads `topics` strictly read-only (`radar_scan` diagnostics only; `yin`, `yin_history`, `yin_paragraphs`, `identity_block.md`, `situation_overview.md` outputs).
   - **Multi-provider gateway**: `LLMClient` (`llm.py`) and `e1.py` route supported providers (`minimax-cn`, `deepseek`, `siliconflow`, `anthropic`, `openrouter`, `qwen`, `moonshot`, `zhipu`, `ollama`, `openai-compat`, `opencode*`, declared `providers:`, custom `base_url`) through `v3core.llm_gateway` with provider-agnostic API key resolution.
3. **Isolated PostgreSQL + pgvector CI gate**: `.github/workflows/product-ci.yml` (`isolated-pg-topic-v2`) runs idempotent `bootstrap_alpha_db.py`, `tests/test_topic_v2_pg_integration.py`, and `tests/test_observer_e1_pg_integration.py` against a live `pgvector/pgvector:pg16` instance on every PR.


## Relational topic writes, compaction, and older profiles

For a structured topic, the committed `topic_claims` rows and
`topic_claim_evidence` links decide which conclusions are active. A profile's
`topic_v2_dossiers.json` does not vote against those rows. Incremental
consolidation, claim compaction and manual topic maintenance serialize against
the same PostgreSQL advisory lock, including when two profiles share one
database. A competing manual writer returns a retryable busy result. A database
error is not evidence that the tables are empty. This uses existing tables and
does not add a schema migration or a public revision number.

Compaction commits the status change, retained evidence and the displayed
topic body/header together. It does not recalculate a vector or call an external
model. A newly fetched relational dossier cannot re-activate the discarded
claim simply because it still appears in a local file. Do not mix this writer
with an *older* writer against the same shared DB during rollout; an older
binary does not observe the new admin guard. Upgrade or stop all writer
processes first. Tool-level consistency is not a lock on ad-hoc SQL.

- **Relational database:** the optional local dossier may be stale or absent;
  read canonical claims online for an authoritative answer. A manual mutation
  need not create a cache in the caller's profile.
- **Matching older topic:** if an active PG topic has no relational claims,
  the next maintenance pass uses the matching, intact structured local history
  when available, rather than dropping claim IDs and evidence to parse prose.
  An untracked unstructured card alongside existing relational topics is not
  automatically promoted to a claim.
- **Unmatched local dossier:** ID absence is ambiguous (unmigrated legacy
  record or a deleted topic). It is **not** automatically inserted; maintenance
  reports `mirror_status=unmatched_legacy_mirror_preserved` and leaves the local
  dossier file intact for explicit reconciliation. A malformed mirror is never
  replaced silently. Both relational tables absent retains legacy mode;
  a partial claims/evidence schema or failed schema probe stops the write.
- **Do not delete the whole profile.** This concerns the *dossier cache*, not
  unacknowledged ingest outboxes or a legacy-only copy of your history.
  This change prevents new stale writes. It cannot infer which older active
  claims were once compacted, and does not rewind or rewrite raw conversations.

### Which fact was in effect, and what was known then?

Use the normal `v3_topic_correct` create/correct operations with an optional
timezone-aware `effective_at`. A replacement is a new claim, even when a
decision returns to an earlier value (A → B → A). A future effective date
does not schedule an update: writes remain immediately visible in the
ordinary current view.

The existing `v3_get(target="topic_timeline", topic_id=...)` supports:

- `as_of=T, basis="recorded"` (default basis): membership of a claim in the
  recorded active set at T. The interval is half-open, from the first database
  insert up to, but not including, the transaction recording its retirement.
  These are PostgreSQL transaction timestamps (not commit/WAL timestamps).
  Evidence/QA time, last edit time and user-declared dates are not substitutes.
  This ordinary timeline is an audit view: it also lists current claim metadata
  and the separate future/superseded buckets; it is not a knowledge filter.
- `as_of=T, basis="effective"`: evaluate the declared dates using today's
  available evidence. Unknown starts or required ends remain indeterminate.
- Add `known_at=K` to that effective-time point query to use **only the claim
  state provably known at K**. Example: a change effective February 1 was
  recorded March 1. Querying February 15 with a February 20 knowledge cutoff
  returns the old claim; querying the same date with a March 2 cutoff returns
  the correction. The cutoff is inclusive. Later claims and their IDs are
  excluded from all buckets. Unversioned titles, reasons, evidence links and
  update timestamps are omitted. Status in these buckets describes recorded
  status at K; membership of `active_at_as_of` describes declared status at T.

Both parameters require timezone offsets. `known_at` is only supported for
topic effective-time point queries, not interval queries, search, or automatic
prefetch. The ordinary interval API also uses the corrected recorded windows.
These are claim timelines for a *surviving* topic, not snapshots of the entire
database or a way to recover deleted topics or pre-merge topic membership.

**Upgrade:** apply the packaged additive topic-claims DDL and upgrade all
writers sharing the database. No rewrite or automatic backfill is performed.
Older retired rows without a retirement receipt and JSON-only mirrors cannot
prove recorded windows. A combined query without sufficient receipts returns
`TOPIC_HISTORY_INDETERMINATE`; a known claim without a declared effective
time appears in `indeterminate_claims`. Newly written claims carry a receipt
for their displayed fact payload; if it was edited in place (including a late
effective-date backfill) its earlier wording/date isn't reconstructed or
silently substituted. No API, trigger or WAL capture for arbitrary external
SQL edits is implied.
