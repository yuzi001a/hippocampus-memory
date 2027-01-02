// Session-scoped memory thin client for pi.
// Responsibilities: map persisted native entries to B01 events, drain them in
// order, and inject one additive custom memory message per user input.
// It never invents identity (no hashed ids, no synthetic turn/branch ids, no
// timers), never replaces host context, and never reports a failed send as
// "remembered".
import { BridgeClient, OwnedBackend, HOST_ID, classifyEventAck, wrapAntiEchoEnvelope } from "./bridge.js";

export const MEMORY_CUSTOM_TYPE = "hippocampus-memory";
const MAX_SEEN = 10000;
const MAX_SESSIONS = 256;
const DEFAULT_HANDSHAKE_RETRY_MS = 5000;

// Only these two roles are recordable; custom/system/toolResult entries and
// compaction/branch summaries are structurally not messages we own.
function roleOf(entry) {
  const message = entry?.message;
  return message && typeof message === "object" ? message.role : undefined;
}

// Verbatim text blocks, in order. Non-text parts (image / thinking / toolCall)
// are a documented first-version limitation: they are dropped, never converted
// into invented prose.
export function textOf(message) {
  const content = message?.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .filter((block) => block && block.type === "text" && typeof block.text === "string")
    .map((block) => block.text)
    .join("");
}

export function mapEntry(entry, { sessionId, projectId } = {}) {
  if (!entry || entry.type !== "message") return null;
  if (typeof entry.id !== "string" || !entry.id) return null;
  const role = roleOf(entry);
  if (role !== "user" && role !== "assistant") return null;
  // An aborted or errored assistant result is not a completed answer.
  if (role === "assistant" && (entry.message.stopReason === "aborted" || entry.message.stopReason === "error")) {
    return null;
  }
  const content = textOf(entry.message);
  if (!content) return null;
  return {
    host: HOST_ID,
    session_id: sessionId,
    event_id: entry.id,
    role,
    content,
    timestamp: typeof entry.timestamp === "string" ? entry.timestamp : undefined,
    parent_event_id: typeof entry.parentId === "string" && entry.parentId ? entry.parentId : undefined,
    project_id: projectId || undefined,
  };
}

export class MemoryAdapter {
  constructor({
    config,
    configState = "ok",
    fetchImpl,
    spawnImpl,
    readyTimeoutMs,
    handshakeRetryMs = DEFAULT_HANDSHAKE_RETRY_MS,
    warnThrottleMs = undefined,
    now = Date.now,
    warn = () => {},
  } = {}) {
    this.config = config || null;
    this.configState = config ? "ok" : configState;
    this.fetchImpl = fetchImpl;
    this.spawnImpl = spawnImpl;
    // Internal runtime bound for owned readiness. Deliberately NOT a config
    // file field: config owns the HTTP timeout only.
    this.readyTimeoutMs = readyTimeoutMs;
    this.handshakeRetryMs = Number.isInteger(handshakeRetryMs) && handshakeRetryMs >= 0
      ? handshakeRetryMs
      : DEFAULT_HANDSHAKE_RETRY_MS;
    this.warnThrottleMs = Number.isInteger(warnThrottleMs) && warnThrottleMs >= 0
      ? warnThrottleMs
      : (this.handshakeRetryMs > 0 ? this.handshakeRetryMs : DEFAULT_HANDSHAKE_RETRY_MS);
    this.now = now;
    this.warn = warn;
    this.sessionEnabled = Boolean(config);
    this.client = null;
    this._clientPromise = null;
    this.owned = null;
    this.handshake = null;
    this._nextRetryAt = 0;
    this._handshakeWarned = false;
    this._scopesUnsupportedWarned = false;
    this._lastWarnAt = new Map();
    this.seen = new Set();          // `${sessionId}::${entryId}` — native identity only
    this.cursors = new Map();       // sessionId -> { index, lastId } incremental anchor
    this.recallArmed = false;        // per-input latch; local control, not an event
    this.lastRecallDiagnostics = null;
    this.chain = Promise.resolve();  // serial drain
    this.closed = false;
  }

  #warnThrottled(key, message) {
    const current = this.now();
    const last = this._lastWarnAt.get(key);
    if (last !== undefined && current - last < this.warnThrottleMs) return;
    this._lastWarnAt.set(key, current);
    this.warn(message);
  }

  #tripBackoff() {
    this.client = null;
    this._nextRetryAt = this.now() + this.handshakeRetryMs;
  }

  get state() {
    if (this.configState === "ok" && !this.sessionEnabled) return "disabled";
    return this.config ? "configured" : this.configState;
  }

  // Lazy on purpose: no process, socket or timer at import or factory time.
  // Deduplicated via `_clientPromise` so concurrent callers (e.g. readSource +
  // drain in owned mode) can never spawn two child processes.
  async #ensureClient() {
    if (this.owned?.exited) {
      this.client = null;
      this.owned = null;
      this.handshake = { ok: false, reason: "unreachable" };
    }
    if (this.client) return this.client;
    if (this._clientPromise) return await this._clientPromise;
    if (!this.config || !this.sessionEnabled || this.closed) return null;
    if (this.now() < this._nextRetryAt) return null;
    this._clientPromise = (async () => {
      // External mode always talks to the configured URL. Owned mode binds an
      // ephemeral port the child reports at readiness, so THAT url is the only
      // correct base: user config is never rewritten to hide the difference.
      let baseUrl = this.config.bridgeUrl;
      if (this.config.mode === "owned") {
        if (this.owned && !this.owned.exited && this.owned.baseUrl) {
          baseUrl = this.owned.baseUrl;
        } else {
          this.owned = new OwnedBackend({ ...this.config, spawnImpl: this.spawnImpl,
            readyTimeoutMs: this.readyTimeoutMs });
          baseUrl = await this.owned.start();
          if (!baseUrl) {
            this.owned = null;
            this.handshake = { ok: false, reason: "unreachable" };
            this.#tripBackoff();
            if (!this._handshakeWarned) {
              this._handshakeWarned = true;
              this.warn("hippocampus: backend did not become ready");
            }
            return null;
          }
        }
      }
      const authOptions = this.config.mode === "owned"
        ? { token: this.owned?.getAuthToken?.() || "" }
        : { token: this.config.token, tokenEnv: this.config.tokenEnv };
      const client = new BridgeClient({
        baseUrl,
        timeoutMs: this.config.timeoutMs,
        fetchImpl: this.fetchImpl,
        ...authOptions,
      });
      const result = await client.handshake();
      const { projectId, agentId } = this.#resolveScope();
      const hasScope = Boolean(projectId || agentId);
      if (result.ok && hasScope && !result.capabilities?.scopes) {
        this.handshake = { ok: false, reason: "scopes-unsupported" };
        this.#tripBackoff();
        if (!this._scopesUnsupportedWarned) {
          this._scopesUnsupportedWarned = true;
          this.warn("hippocampus: memory backend does not support scoped memory; memory features are off");
        }
        if (this.owned) { await this.owned.close(); this.owned = null; }
        return null;
      }
      this.handshake = result;
      if (!this.handshake.ok) {
        this.#tripBackoff();
        if (!this._handshakeWarned) {
          this._handshakeWarned = true;
          this.warn("hippocampus: memory backend unavailable (handshake failed)");
        }
        if (this.owned) { await this.owned.close(); this.owned = null; }
        return null;
      }
      this._nextRetryAt = 0;
      this._handshakeWarned = false;
      if (this.handshake.capabilities?.scopes) this._scopesUnsupportedWarned = false;
      this.client = client;
      return this.client;
    })();
    try {
      return await this._clientPromise;
    } finally {
      this._clientPromise = null;
    }
  }

  #rememberSeen(key) {
    if (this.seen.has(key)) return;
    if (this.seen.size >= MAX_SEEN) {
      const oldest = this.seen.values().next().value;
      if (oldest !== undefined) this.seen.delete(oldest);
    }
    this.seen.add(key);
  }

  #rememberCursor(sessionId, index, lastId) {
    if (this.cursors.has(sessionId)) {
      this.cursors.delete(sessionId);
    } else if (this.cursors.size >= MAX_SESSIONS) {
      const oldestSession = this.cursors.keys().next().value;
      if (oldestSession !== undefined) this.cursors.delete(oldestSession);
    }
    this.cursors.set(sessionId, { index, lastId });
  }

  // Serialized: one drain at a time, so ordering is never raced.
  #serial(task) {
    const run = this.chain.then(task, task);
    this.chain = run.then(() => undefined, () => undefined);
    return run;
  }

  #resolveScope() {
    const projectId = typeof this.config?.projectId === "string" ? this.config.projectId.trim() : "";
    const agentId = typeof this.config?.agentId === "string" ? this.config.agentId.trim() : "";
    return { projectId, agentId };
  }

  // Synchronous snapshot, taken BEFORE any await. The SDK sessionManager is a
  // LIVE object: a session switch that lands while this drain waits for
  // readiness would otherwise attribute the old entries to the new session.
  #capture(ctx) {
    const sessionId = this.#sessionId(ctx);
    if (!sessionId) return null;
    const { projectId, agentId } = this.#resolveScope();
    let entries;
    try { entries = ctx?.sessionManager?.getEntries?.(); } catch { return null; }
    if (!Array.isArray(entries)) return null;
    const events = [];
    for (const entry of entries) {
      const event = mapEntry(entry, { sessionId, projectId });
      if (event) {
        if (agentId) event.agent_id = agentId;
        events.push(event);
      }
    }
    return { sessionId, events };
  }

  // A loaded session replays its persisted eligible entries once; every later
  // drain sends only unacknowledged deltas. Drain stops at the first failed
  // event so a later assistant answer can never pass a missing user turn.
  drain(ctx) {
    if (!this.config || !this.sessionEnabled || this.closed) return this.#settled();
    const snapshot = this.#capture(ctx);
    if (!snapshot) return this.#settled();
    return this.#serial(async () => {
      if (this.closed) return;
      const client = await this.#ensureClient();
      if (!client) return;
      const { sessionId, events } = snapshot;
      const cursor = this.cursors.get(sessionId);
      let startIndex = 0;
      if (
        cursor &&
        cursor.index > 0 &&
        cursor.index <= events.length &&
        events[cursor.index - 1].event_id === cursor.lastId
      ) {
        startIndex = cursor.index;
      }
      for (let i = startIndex; i < events.length; i += 1) {
        const event = events[i];
        const key = `${sessionId}::${event.event_id}`;
        if (!this.seen.has(key)) {
          const ack = await client.sendEvent(event);
          const decision = classifyEventAck(ack);
          if (decision.outcome !== "accepted") {
            this.#warnThrottled(decision.warningKey, decision.warningMessage);
            if (decision.skip) {
              this.#rememberCursor(sessionId, i + 1, event.event_id);
              continue;
            }
            if (decision.tripBackoff) this.#tripBackoff();
            return;
          }
          this.#rememberSeen(key);
        }
        this.#rememberCursor(sessionId, i + 1, event.event_id);
      }
    });
  }

  #settled() { return Promise.resolve(); }

  #sessionId(ctx) {
    try { return ctx?.sessionManager?.getSessionId?.() || ""; } catch { return ""; }
  }

  // One recall per user input: the latch is armed by `input` and consumed by
  // the first before-agent call, so a repeated call performs no second
  // prefetch. The injected message is additive: it never replaces the prompt,
  // the system prompt, or any host context.
  async onBeforeAgentStart(event, ctx) {
    const armed = this.recallArmed;
    this.recallArmed = false;              // consumed exactly once
    if (!armed) return undefined;
    if (!this.config || !this.sessionEnabled || this.closed) return undefined;
    const query = typeof event?.prompt === "string" ? event.prompt : "";
    if (!query.trim()) return undefined;
    // Session id is read NOW: the manager is live, and the recall must be
    // attributed to the session that was selected when the hook fired.
    const sessionId = this.#sessionId(ctx);
    if (!sessionId) return undefined;
    // Unacknowledged entries from a previous turn are flushed BEFORE the
    // recall, so the block can never be older than what pi already knows.
    // drain() takes its own serial slot; it is not re-entered from inside one.
    await this.drain(ctx);
    return this.#serial(async () => {
      const client = await this.#ensureClient();
      if (!client) {
        this.lastRecallDiagnostics = null;
        return undefined;
      }
      const caps = this.handshake?.capabilities || {};
      const { projectId, agentId } = this.#resolveScope();
      const hasScope = Boolean(projectId || agentId);
      const includeDiagnostics = Boolean(caps.prefetch_diagnostics);
      const sendScope = Boolean(caps.scopes) && hasScope;
      const result = (includeDiagnostics || sendScope)
        ? await client.prefetch(query, sessionId, {
            includeDiagnostics,
            sendScope,
            projectId,
            agentId,
          })
        : await client.prefetch(query, sessionId);
      this.lastRecallDiagnostics = result.diagnostics || null;
      if (!result.ok) {
        if (result.transportError) this.#tripBackoff();
        // One generic warning: no raw error, endpoint or path ever escapes.
        this.#warnThrottled("recall-failed", "hippocampus: recall unavailable; continuing without memory context");
        return undefined;
      }
      if (!result.block.trim()) return undefined;
      const budget = this.config.memoryBudgetChars;
      if (result.block.length > budget) {
        // Refuse the whole injection; a partial block would misrepresent the
        // memory content. Never substring it.
        this.warn(`hippocampus: recalled block exceeds budget (${result.block.length} > ${budget} chars); skipped`);
        return undefined;
      }
      const wrapped = wrapAntiEchoEnvelope(result.block, { bodyId: agentId, projectId });
      if (!wrapped) return undefined;
      const details = { host: HOST_ID, sessionId, chars: result.block.length, budgetChars: budget, origin: "prefetch" };
      if (result.diagnostics) details.diagnostics = result.diagnostics;
      return { message: { customType: MEMORY_CUSTOM_TYPE, display: false,
        content: wrapped,
        details } };
    });
  }

  async getHandoff({ taskId = "", sessionId = "", parentSessionId = "" } = {}) {
    const client = await this.#ensureClient();
    if (!client) {
      const reason = (this.config && this.sessionEnabled && !this.closed && this.handshake?.reason === "scopes-unsupported")
        ? "scopes-unsupported"
        : "unavailable";
      return { ok: false, reason, handoff: null, block: "" };
    }
    if (!this.handshake?.capabilities?.task_handoff) {
      return { ok: false, reason: "unsupported", handoff: null, block: "" };
    }
    const { projectId, agentId } = this.#resolveScope();
    const result = await client.getHandoff({
      taskId,
      sessionId,
      parentSessionId,
      projectId,
      agentId,
    });
    if (!result?.ok && result?.transportError) this.#tripBackoff();
    return result;
  }

  async saveCheckpoint(options = {}) {
    const sessionId = (typeof options.sessionId === "string" && options.sessionId.trim())
      ? options.sessionId.trim()
      : this.#sessionId(options.ctx);
    if (!sessionId) {
      return { ok: false, reason: "missing-session", checkpoint: null };
    }
    const client = await this.#ensureClient();
    if (!client) {
      const reason = (this.config && this.sessionEnabled && !this.closed && this.handshake?.reason === "scopes-unsupported")
        ? "scopes-unsupported"
        : "unavailable";
      return { ok: false, reason, checkpoint: null };
    }
    if (!this.handshake?.capabilities?.checkpoints) {
      return { ok: false, reason: "unsupported", checkpoint: null };
    }
    let messages = options.messages;
    if (messages === undefined && options.ctx) {
      const snapshot = this.#capture(options.ctx);
      if (snapshot?.events?.length) {
        messages = snapshot.events.map((e) => ({ role: e.role, content: e.content }));
      }
    }
    const { projectId, agentId } = this.#resolveScope();
    const { ctx: _ctx, ...rest } = options;
    const result = await client.saveCheckpoint({
      ...rest,
      sessionId,
      messages,
      host: HOST_ID,
      projectId,
      agentId,
    });
    if (!result?.ok && result?.transportError) this.#tripBackoff();
    return result;
  }

  async getCheckpoints({ sessionId = "", parentSessionId = "", limit, ctx } = {}) {
    const resolvedSessionId = (typeof sessionId === "string" && sessionId.trim())
      ? sessionId.trim()
      : this.#sessionId(ctx);
    if (!resolvedSessionId) {
      return { ok: false, reason: "missing-session", checkpoint: null, checkpoints: null };
    }
    const client = await this.#ensureClient();
    if (!client) {
      const reason = (this.config && this.sessionEnabled && !this.closed && this.handshake?.reason === "scopes-unsupported")
        ? "scopes-unsupported"
        : "unavailable";
      return { ok: false, reason, checkpoint: null, checkpoints: null };
    }
    if (!this.handshake?.capabilities?.checkpoints) {
      return { ok: false, reason: "unsupported", checkpoint: null, checkpoints: null };
    }
    const { projectId, agentId } = this.#resolveScope();
    const result = await client.getCheckpoints({
      sessionId: resolvedSessionId,
      parentSessionId,
      projectId,
      agentId,
      limit,
    });
    if (!result?.ok && result?.transportError) this.#tripBackoff();
    return result;
  }

  async readSource(sourceId) {
    const client = await this.#ensureClient();
    if (!client) {
      const reason = (this.config && this.sessionEnabled && !this.closed && this.handshake?.reason === "scopes-unsupported")
        ? "scopes-unsupported"
        : "unavailable";
      return { ok: false, reason, found: false, text: "" };
    }
    const { projectId, agentId } = this.#resolveScope();
    const toolArgs = { target: "message", source_id: sourceId };
    if (projectId) toolArgs.project_id = projectId;
    if (agentId) toolArgs.agent_id = agentId;
    const response = await client.tool("v3_get", toolArgs);
    if (!response.ok) {
      if (response.transportError) this.#tripBackoff();
      return { ok: false, reason: "failed", found: false, text: "" };
    }
    let found = true;
    if (typeof response.result === "string") {
      try {
        const parsed = JSON.parse(response.result);
        if (parsed && typeof parsed === "object" && parsed.success === false) found = false;
      } catch { /* non-JSON result is returned verbatim, treated as found */ }
    }
    return { ok: true, found, text: response.result ?? "" };
  }

  status() {
    if (this.closed) return "closed";
    if (!this.config) return `unavailable (config ${this.configState})`;
    if (!this.sessionEnabled) return "disabled (session off)";
    if (!this.handshake) return "configured (not connected yet)";
    return this.handshake.ok
      ? `active (backend ready, capabilities: ${Object.keys(this.handshake.capabilities || {}).join(", ") || "none"})`
      : `unavailable (${this.handshake.reason})`;
  }

  // Idempotent: only a child this adapter spawned is ever released. The final
  // persisted entries are drained FIRST, while the bridge is still reachable.
  async shutdown(ctx) {
    if (this.closed) return;
    await this.drain(ctx);
    this.closed = true;
    this.client = null;
    if (this.owned) { await this.owned.close(); this.owned = null; }
  }
}
