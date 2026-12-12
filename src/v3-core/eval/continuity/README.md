# Continuity: paired project traces (development set)

From src/v3-core, with the core, plugin and host dependencies available:

    python -m eval.continuity --hermes /clean/hermes-agent --b /clean/4174 --c /clean/4180 \
      --d /clean/candidate --budget 900 --jobs 2 --out /tmp/continuity-900
    python -m pytest -q tests/test_continuity_trajectory.py tests/test_recall_v2_trace_diagnostics.py \
      tests/test_v411_temporal_intelligence_and_compaction.py

Use independent clean checkouts. The exact commits for the host, B and C
are in PINS. D defaults to the current repository, not the installed wheel.
The pinned Hermes source uses ruamel.yaml and its native MemoryStore and
SessionDB. Missing/dirty refs and broken workers remain in all denominators
and cause exit status 2. --dev permits a dirty candidate only for diagnosis.

* 12 story pairs, each changing just one event, with the same history and
  query for all four arms. Only synthetic events and the final request go
  into a new subprocess, home and native SQLite store for each trial.
  The judge keeps labels.json separately. The C-derived legacy fixture
  freezes synthetic 4.18.0 dossiers, including supersession links and
  source identifiers; generated embeddings are omitted.
* A uses the native empty-at-start profile and one deterministic bounded
  session search. B/C/D add each checkout's Hermes MemoryManager →
  V3HermesProvider → core → recall_pool → injector, using the repository's
  fixed QA test substrate, direct-connection SQL protocol, offline vectors
  and local deterministic scoring. The search policy consumes only remaining
  characters. Oversize units do not get sliced and a provider overflow is
  counted, not hidden. Cold timings include lazy loads; jobs compete for CPU.
* Positions are candidate, post-fusion, reranker input and final (one-based).
  Null is unobserved; [] is an observed empty list. The candidate probe maps
  source IDs to raw QA and does not prove passage selection. Text tests use
  complete phrases within individual units and allow alternative sets.
  Exposure of old text is a conservative signal, not proof of misuse.
  A skipped reranker, missing trace, failed lane and empty search differ.
* This is fixed-snapshot instrumentation. Synthetic foreign, withdrawn and
  retry events deliberately pressure a substrate without authoritative scope
  columns or ingestion. Their exposure is a blocker for that setup, NOT
  evidence of a real leak, retry write, or success in a scoped deployment.
  Do not use this tool with actual conversations or a production database.
  It does not run the consolidation model, live hosts, or final answer model.
* The default report contains only IDs, hashes, ranks, counts, timings and
  reason codes. For a separate authorized answer evaluation, --blind FILE
  creates a new JSONL file of synthetic id/query/context prompts (no answer,
  arm, expected action or story name); do not commit it. --ratings FILE
  accepts externally adjudicated JSONL with id, action and boolean answer_ok.
  A pair needs both correct answers and simulated actions. Never call a
  context score a decision, a model win, or authorization to act.

Repeat at 520 and 900 characters, with separate output directories. For
the long-tail case repeat with a budget above the full unit length to
distinguish preview clipping from the actual budget. The companion tests
exercise the 30th slot and positions 8–12 (plus 13 as a negative control).
The 12 stories are exposed development examples, not a held-out sample;
do not claim statistical superiority from them.
