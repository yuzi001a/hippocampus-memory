# Future RFC: Universal Standard MCP Memory Gateway

> **Status:** Implemented (`v4.26.0` stdio kernel + `v4.26.1` Streamable HTTP transport).

## Quick-Start (`v3-core mcp --transport http`)

```bash
# Single-token local pilot (scoped_write or read_only)
export V3CORE_MCP_TOKEN="replace-with-local-secret"
v3-core mcp --transport http --profile scoped_pilot --harness codex --port 39091 --tier scoped_write --ready-json
```

Or pass `--tokens-file tokens.yaml` (mapping `token_env` / `token` entries to per-harness `project_id` and `permission_tier` across Codex, Antigravity, Claude Code, and Cursor sharing one `V3Core` + `PgPool`).

## Goal

Enable heterogeneous agent harnesses (**Hermes**, **Antigravity (AGY)**, **WorkBuddy**, **Codex**, **ChatGPT Desktop/Web**) across multiple machines to share one Hippocampus PostgreSQL + pgvector brain while preserving per-harness and per-machine provenance (`<harness>@<machine_id>`) and preventing cross-harness memory pollution.

## Key Design Guardrails (to implement when resumed)

1. **Composite Body Identity (`body_id = <harness>@<machine_id>`)**:
   - Server-stamped from authenticated connection/headers (`X-Hippocampus-Harness`, `X-Hippocampus-Machine`, `X-Hippocampus-Project`), never trusting model-supplied identity fields.
2. **Three-Tier Token Permissions (Zero-Pollution Onboarding)**:
   - `read_only`: read `global`/`project` knowledge only; all write tools disabled.
   - `scoped_write`: writes restricted to `scope='agent'` (`body_id`) and `session_checkpoints`; cannot touch `global` or `conversation_stream`/`qa_pairs`.
   - `full`: opt-in `global`/`project` writes.
3. **Anti-Echo Envelope & Self-Recapture Filter**:
   - All recalled payloads carry explicit Hippocampus read-only provenance headers to avoid secondary storage into host-native memory systems, and writes strip/reject echoed envelopes.
4. **Dual-Transport MCP Gateway + Focused Typed Schemas**:
   - Replace the single union-parameter `mcp_server.py` surface with per-tool typed schemas (`memory_recall`, `memory_remember`, `memory_correct`, `memory_checkpoint`, `memory_handoff`, `memory_timeline`, `memory_status`) over both `stdio` and `Streamable HTTP` (plus optional single-user OAuth 2.1 + PKCE for ChatGPT Desktop/Web).
