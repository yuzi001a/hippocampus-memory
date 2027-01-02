<div align="center">

# Hippocampus

### Give an agent a past.

**Local-first, source-traceable long-term memory for AI agents — powered by PostgreSQL + pgvector, built for multi-agent isolation and universal MCP access.**

[![Release](https://img.shields.io/badge/release-v4.27.1-blue)](https://github.com/yuzi001a/hippocampus-memory/releases/tag/v4.27.1)
[![Status](https://img.shields.io/badge/status-public%20beta-brightgreen)](docs/STATUS.md)
[![License](https://img.shields.io/badge/license-AGPL--3.0%20%2F%20MIT-blue)](LICENSE)
[![MCP](https://img.shields.io/badge/MCP-stdio%20%26%20Streamable%20HTTP-purple)](docs/FUTURE-UNIVERSAL-MCP-GATEWAY.md)
[![DSH](https://img.shields.io/badge/DeepSeek%20Harness-auto%20memory-success)](packages/dsh-adapter/README.md)
[![pi](https://img.shields.io/badge/pi-auto%20memory-success)](packages/pi-adapter/README.md)

[Get started](docs/INSTALL.md) · [中文](README.zh-CN.md) · [How it works](docs/ARCHITECTURE-OVERVIEW.md) · [Current status](docs/STATUS.md)

</div>

---

## Your agent should not wake up as a stranger

You can spend days working with an agent. It learns the project, the decisions you made, the way you like things done.

Then a new session starts.

The context is gone.

Hippocampus gives agents a durable past. It records what actually happened, brings relevant memories into later sessions automatically, and keeps those memories traceable back to their source.

```text
Session A
You: The internal codename is "North Star".

        ↓  Hippocampus remembers

New session
You: What was the codename again?

Agent: North Star.
       ↳ recalled from the earlier conversation
```

For supported automatic adapters, you do **not** need to manually call `remember` or `search`.

---

## What makes Hippocampus different

### 🧠 Memory that follows the agent across sessions

Hippocampus can automatically capture real user/assistant messages and recall relevant history when a later conversation needs it.

### 🔎 A memory can point back to what really happened

A remembered claim should not become an orphaned summary. Hippocampus keeps source provenance so recalled material can be traced back toward the original conversation.

### ♻️ The past is durable; its interpretation can change

Raw history is treated differently from embeddings, topics, notes, and summaries.

**Preserve the source. Rebuild the interpretation.**

That matters because forgetting is inconvenient — but confidently remembering the wrong thing can be worse.

### 🏠 Local-first by design

Your durable memory store lives under your control. External embedding, rerank, or LLM providers are optional and explicitly configured.

### 🧩 Built for more than one agent

The memory engine is separate from the host integration. Thin adapters connect agent runtimes to the same memory core.

---

## Works with

| Agent host | Experience today |
| --- | --- |
| **MCP Clients** (Claude Code, Codex, Cursor, Antigravity) | **Scoped MCP Gateway.** `stdio` and zero-dependency Streamable HTTP (`2025-03-26` / `2025-06-18`) exposing 7 focused tools (`memory_recall`, `memory_remember`, `memory_correct`, `memory_checkpoint`, `memory_handoff`, `memory_timeline`, `memory_status`) with Bearer token-pinned identity and permission tiers (`read_only` / `scoped_write` / `full`). |
| **DeepSeek Harness (DSH)** | **Automatic memory.** Captures user/assistant messages and recalls relevant memory into the current turn with handshake scope gating and transport backoff. |
| **pi** | **Automatic memory.** Captures persisted messages and recalls once per user input with handshake scope gating and transport backoff. |
| **Hermes Agent** | Provider/tool integration through `v3-hermes-plugin` with hardened lifecycle guards. |

The current tested versions and exact evidence boundaries live in [STATUS.md](docs/STATUS.md).

---

## Core capabilities in v4.27.1

- **Strict multi-project & multi-agent isolation (fail-closed)** — scoped readers never leak default unscoped history, cross-project records, or colliding `session_id` checkpoints/memories.
- **Centralized anti-echo & zero-PII log redaction** — `v3core.anti_echo` strips unclosed envelopes fail-closed and rejects recaptured memories across write paths (`ECHO_RECAPTURE_REJECTED`); centralized redaction masks DSNs, bearer tokens, secrets, and OS home-directory paths across logs and error responses.
- **Source-preserving Topic V2 & derived invalidation** — structured claim dossiers with `effective_at` timelines, post-commit cache invalidation, and M03 propagation that blocks superseded or invalidated topics from resurrecting.
- **Cross-session Checkpoints & Task Handoff** — structured session continuity that separates verified task progress from stale open questions or background memory.
- **One-command history import & crash-resilient redrive** — idempotent local imports plus a background disk outbox sweep that automatically retries failed QA writes after PostgreSQL outages without restarting the host.

---

## Bring your existing history

A memory system is much less useful if it only starts remembering the day you install it.

Hippocampus now includes **one-command history import** for:

- **Hermes** — `state.db`, JSONL and JSON exports;
- **DeepSeek Harness (DSH)** — local `session.v*.jsonl.zstd` history;
- **pi** — local session JSONL history;
- **curated memory files** — `MEMORY.md`, `USER.md`, `SOUL.md`, `AGENTS.md` and other Markdown notes.

```bash
hippocampus import auto --dry-run   # discover and preview
hippocampus import auto             # import supported local history
```

The import is idempotent, keeps source provenance, requires no LLM or embedding provider for the base path, and makes deterministic QA pairs available to recall immediately. See [Import existing history](docs/IMPORT.md).

---

## The idea in one picture

```text
                        your agents
      MCP (Claude Code · Codex · Cursor · Antigravity)
                    DSH · pi · Hermes
                            │
               real conversation / MCP calls
                            │
                            ▼
                     ┌───────────────┐
                     │  Hippocampus  │
                     │               │
                     │  remember     │
                     │  retrieve     │
                     │  trace source │
                     └───────┬───────┘
                             │
                     ┌───────┴────────┐
                     │                │
                     ▼                ▼
               durable sources   revisable memory
               what happened     what it may mean
                     │                │
                     └───────┬────────┘
                             ▼
                      future sessions
```

The important split is simple:

> **What happened, what the system later concluded, and what the model believes right now are not the same thing.**

That distinction is the foundation of the project.

---

## Try it

Hippocampus is in **public beta (`v4.27.1`)** with cross-platform CI (Linux/PG16+pgvector, Node 22, Windows, macOS) and versioned release wheels attached to [GitHub Releases](https://github.com/yuzi001a/hippocampus-memory/releases/tag/v4.27.1).

**1. Install the core**

Follow [the installation guide](docs/INSTALL.md).

**2. Connect your agent**

- **Universal MCP Gateway** (Claude Code / Codex / Cursor / Antigravity):
  ```bash
  v3-core mcp --transport stdio                               # single local host
  v3-core mcp --transport http --host 127.0.0.1 --port 39091  # shared Streamable HTTP server
  ```
- [DeepSeek Harness adapter](packages/dsh-adapter/README.md)
- [pi adapter](packages/pi-adapter/README.md)
- [Hermes plugin](src/v3-hermes-plugin/README.md)

**3. Start a new session later and ask about something from the past**

If the relevant memory is recalled, its source remains inspectable.

For configuration, backup and upgrades:

[Configuration](docs/CONFIGURATION.md) · [Backup & restore](docs/BACKUP-RESTORE.md) · [Upgrade](docs/UPGRADE.md)

---

## Why not just use a vector database?

Because long-term memory has more failure modes than “similarity search returned the wrong chunk.”

A useful memory layer has to care about:

- whether the original history survived;
- whether retries created duplicates;
- whether old facts were superseded;
- whether a summary drifted away from its source;
- whether memory can be rebuilt after models change;
- whether the agent still works when the memory backend is unavailable.

Hippocampus treats embeddings as one retrieval tool, not as the definition of memory.

---

## Built from real long-running use

This project grew out of using agents on ongoing work where continuity mattered.

That experience changed the original goal from:

> “make the agent remember more”

to:

> **“make the agent remember without losing the difference between memory and evidence.”**

One practical test is whether a new session can act on the latest decision and still explain why the team once chose a different approach.

Read the longer story in [Why Hippocampus](docs/WHY_HIPPOCAMPUS.md).

---

## Where the project is now

**Done (`v4.27.1`):** durable PostgreSQL + pgvector core · universal Scoped MCP Gateway (`stdio` & Streamable HTTP) · pi & DSH automatic memory · Hermes plugin · multi-project/agent fail-closed isolation · centralized anti-echo & error/log redaction · Topic V2 & M03 derived invalidation · cross-session checkpoints & task handoff · one-command history import · crash-resilient outbox redrive · 6-stage PG16 E2E acceptance suite.

The [proposed roadmap (中文)](docs/MEMORY-ROADMAP.zh-CN.md) starts with cross-session task evaluation and covers repeated evidence, automatic correction and isolation across hosts. The [research notes (中文)](docs/MEMORY-RESEARCH.zh-CN.md) explain the design choices and their limits.

See [Current status](docs/STATUS.md) for the maintained technical snapshot.

---

## Evaluation

Hippocampus has also been evaluated on LoCoMo as a research signal:

| Setup | Score |
| --- | ---: |
| Hippocampus | **69.97%** |
| No long-term memory | **6.85%** |
| Gold-context reference | **75.84%** |

Benchmark score is not treated as a substitute for real product behavior. Protocol and caveats: [LoCoMo evaluation](docs/evaluation/locomo-recall-v2.md).

---

## Documentation

**For users:** [Install](docs/INSTALL.md) · [Configuration](docs/CONFIGURATION.md) · [Status](docs/STATUS.md) · [Known limitations](docs/KNOWN-LIMITATIONS.md)

**For builders:** [Architecture](docs/ARCHITECTURE-OVERVIEW.md) · [Privacy/data flow](docs/PRIVACY-DATA-FLOW.md) · [Documentation index](docs/README.md)

**For the curious:** [Why Hippocampus](docs/WHY_HIPPOCAMPUS.md) · [Comparison](docs/COMPARISON.md)

---

## Public beta

Hippocampus `v4.27.1` is under active development with full automated CI across Linux (PostgreSQL 16 + pgvector + Node 22), Windows, and macOS. Self-hosted setup is still developer-oriented, and not every internal experimental memory path is part of the supported surface.

Claims on this page are intentionally narrower than “everything the repository can theoretically do.”

---

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports should follow [SECURITY.md](SECURITY.md).

## License

- Core engine (`src/v3-core`), Hermes plugin (`src/v3-hermes-plugin`), and repository default: **AGPL-3.0-or-later** — see [LICENSE](LICENSE).
- Thin host adapters (`packages/dsh-adapter`, `packages/pi-adapter`): **MIT** — see [packages/dsh-adapter/LICENSE](packages/dsh-adapter/LICENSE) and [packages/pi-adapter/LICENSE](packages/pi-adapter/LICENSE).

<div align="center">

**Give an agent a past — without asking it to forget where that past came from.**

</div>
