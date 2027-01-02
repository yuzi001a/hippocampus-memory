// Per-turn recall: at most one additive memory message per user turn.
//
// The latch is local runtime control, not an event: the key is
// `sessionId + turn`, so a tool-continuation step (which carries no
// user-sourced message) never triggers a second recall inside the same turn,
// and two sessions never share a latch.
//
// Every failure path returns `undefined`, which the plugin entry turns into
// the untouched downstream decision. A memory miss must never be able to stop
// a DSH turn.
import { randomUUID } from "node:crypto";

import { wrapAntiEchoEnvelope } from "./bridge.js";
import { RECALL_SOURCE_KIND, userQueryOf } from "./mapping.js";

export const RECALL_NOTE = "[hippocampus memory — recalled context, not a new user fact]";
const DEFAULT_MAX_LATCHED = 10000;
const DEFAULT_WARN_THROTTLE_MS = 5000;

function messageIdOf(session, turn) { return `${sessionIdOf(session)}\u0000${String(turn)}`; }
function sessionIdOf(session) {
  const id = typeof session === "string" ? session : session?.id;
  return typeof id === "string" ? id : "";
}

export class RecallLatch {
  constructor({
    warn = () => {},
    maxLatched = DEFAULT_MAX_LATCHED,
    warnThrottleMs = DEFAULT_WARN_THROTTLE_MS,
    now = Date.now,
    onTransportError = null,
  } = {}) {
    this.warn = warn;
    this.maxLatched = Number.isInteger(maxLatched) && maxLatched > 0 ? maxLatched : DEFAULT_MAX_LATCHED;
    this.warnThrottleMs = Number.isInteger(warnThrottleMs) && warnThrottleMs >= 0
      ? warnThrottleMs
      : DEFAULT_WARN_THROTTLE_MS;
    this.now = typeof now === "function" ? now : Date.now;
    this.onTransportError = typeof onTransportError === "function" ? onTransportError : null;
    this.latched = new Set();
    // Throttled warnings per failure class; cleared on recovery when a recall succeeds.
    this.lastWarnAt = new Map();
    this.lastDiagnostics = null;
  }

  #rememberLatched(key) {
    if (this.latched.has(key)) return;
    if (this.latched.size >= this.maxLatched) {
      const oldest = this.latched.values().next().value;
      if (oldest !== undefined) this.latched.delete(oldest);
    }
    this.latched.add(key);
  }

  #warnThrottled(class_, message) {
    const current = this.now();
    const last = this.lastWarnAt.get(class_);
    if (last !== undefined && current - last < this.warnThrottleMs) return;
    this.lastWarnAt.set(class_, current);
    this.warn(message);
  }

  resetWarnings() {
    this.lastWarnAt.clear();
  }

  // Returns the additive UserMessage, or undefined for "inject nothing".
  async recallFor({ session, sessionId: explicitSessionId, turn, messages, client, memoryBudgetChars, prefetchOptions }) {
    const sessionId = explicitSessionId ?? sessionIdOf(session);
    if (!sessionId) return undefined;

    // Consume the latch for this (session, turn) whether or not the injection
    // ends up happening: a step that produced nothing must not be retried by
    // the next step of the same turn.
    const key = messageIdOf(sessionId, turn);
    if (this.latched.has(key)) return undefined;
    this.#rememberLatched(key);

    // Only a step that actually claims user-sourced text is a user turn.
    const query = userQueryOf(messages);
    if (!query) return undefined;
    // No client means the runtime already reported the backend as unavailable
    // (a failed handshake, or no config at all). That class is warned once
    // there, so this path is silent — it must not double-warn.
    if (!client) return undefined;

    let result;
    try {
      result = prefetchOptions
        ? await client.prefetch(query, sessionId, prefetchOptions)
        : await client.prefetch(query, sessionId);
    } catch {
      // The client already swallows transport errors; a third-party or
      // unexpected throw is contained here. No error text is ever printed.
      this.lastDiagnostics = null;
      this.onTransportError?.();
      this.#warnThrottled("recall-failed", "hippocampus: recall unavailable; continuing without memory context");
      return undefined;
    }
    this.lastDiagnostics = result?.diagnostics || null;
    if (!result?.ok) {
      if (result?.transportError) this.onTransportError?.();
      this.#warnThrottled("recall-failed", "hippocampus: recall unavailable; continuing without memory context");
      return undefined;
    }
    const block = typeof result.block === "string" ? result.block : "";
    if (!block.trim()) {
      const abstained =
        this.lastDiagnostics?.empty_reason === "confidence_abstained" ||
        this.lastDiagnostics?.abstention?.abstained === true;
      if (!abstained) {
        this.#warnThrottled("no-block", "hippocampus: no memory to recall for this turn");
      }
      return undefined;
    }

    const budget = Number.isInteger(memoryBudgetChars) && memoryBudgetChars > 0 ? memoryBudgetChars : Infinity;
    if (block.length > budget) {
      // Refuse the whole injection: a substring would misrepresent what was
      // recalled, and a silently trimmed block is a lie about the memory.
      this.#warnThrottled("over-budget",
        `hippocampus: recalled block exceeds the injection budget (${block.length} > ${budget} chars); skipped`);
      return undefined;
    }

    const wrapped = wrapAntiEchoEnvelope(block, {
      bodyId: prefetchOptions?.agentId || "",
      projectId: prefetchOptions?.projectId || "",
    });
    if (!wrapped) return undefined;

    // Recall succeeded: clear latched warnings so a future outage warns promptly.
    this.resetWarnings();

    return {
      id: randomUUID(),
      role: "user",
      content: [{ type: "text", text: wrapped }],
      source: {
        kind: RECALL_SOURCE_KIND,
        form: "recall",
        version: 1,
        // The core's own source references, copied verbatim; never invented.
        references: Array.isArray(result.references) ? result.references : [],
      },
    };
  }
}
