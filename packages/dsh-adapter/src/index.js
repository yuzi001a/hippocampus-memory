// DSH plugin entry for Hippocampus memory.
//
// It does two things and nothing else:
//   1. `session/event`  — records committed user/assistant text to the B01 bridge.
//   2. `agent/pre-step` — injects at most ONE additive recalled-memory message
//      per user turn, into the SAME model request.
//
// No top-level side effect: importing this module opens no socket, reads no
// config, starts no process and creates no timer. Everything is lazy, and
// every failure path leaves the host exactly as it found it.
import { BridgeClient, HOST_ID, classifyEventAck } from "./bridge.js";
import { loadConfig, normalizeConfig } from "./config.js";
import { RecallLatch, RECALL_NOTE } from "./recall.js";
import { TurnTracker, mapSessionEvent, textOf, userQueryOf } from "./mapping.js";

export const name = "hippocampus";
const DEFAULT_HANDSHAKE_RETRY_MS = 5000;
const MAX_SEEN = 10000;
const DEFAULT_MAX_PENDING = 256;

// Optional DSH service injection (see upstream `export const inject` in
// packages/acp/acp/src/index.ts:62). `sessions` backs `session/event`; the
// agent scope backs `agent/pre-step`.
export const inject = ["sessions"];

export { configPathFor, loadConfig, normalizeConfig } from "./config.js";
export { BridgeClient, HOST_ID, REQUIRED_PROTOCOL } from "./bridge.js";
export { RecallLatch, RECALL_NOTE } from "./recall.js";
export { TurnTracker, mapSessionEvent, textOf, userQueryOf } from "./mapping.js";

function sessionIdOf(session) {
  const id = typeof session === "string" ? session : session?.id;
  return typeof id === "string" ? id : "";
}

// The runtime: everything with state. `apply()` is a thin binding of it to a
// DSH `ctx`; tests construct it directly with an injected fetchImpl, a fake
// ctx and an explicit config, so nothing on disk or on the network is read.
export function createMemoryRuntime({
  ctx = null,
  config = null,
  configState = "ok",
  fetchImpl = globalThis.fetch,
  warn = () => {},
  handshakeRetryMs = DEFAULT_HANDSHAKE_RETRY_MS,
  warnThrottleMs = undefined,
  maxPending = DEFAULT_MAX_PENDING,
  maxLatched = undefined,
  maxSessions = undefined,
  now = Date.now,
} = {}) {
  const client = config
    ? new BridgeClient({
        baseUrl: config.bridgeUrl,
        timeoutMs: config.timeoutMs,
        token: config.token,
        tokenEnv: config.tokenEnv,
        fetchImpl,
      })
    : null;
  const effectiveMaxPending = Number.isInteger(maxPending) && maxPending > 0 ? maxPending : DEFAULT_MAX_PENDING;
  const effectiveWarnThrottleMs = Number.isInteger(warnThrottleMs) && warnThrottleMs >= 0
    ? warnThrottleMs
    : (handshakeRetryMs > 0 ? handshakeRetryMs : DEFAULT_HANDSHAKE_RETRY_MS);
  const tracker = new TurnTracker({ maxSessions });
  const seen = new Set();          // `${sessionId}::${eventId}` — native identity only
  const lastWarnAt = new Map();
  const hasScope = Boolean(
    (typeof config?.projectId === "string" && config.projectId.trim()) ||
    (typeof config?.agentId === "string" && config.agentId.trim())
  );
  let chain = Promise.resolve();   // serial capture chain: emission order preserved
  let pendingCount = 0;
  let handshake = null;
  let handshakePromise = null;
  let nextRetryAt = 0;
  let captureBackoffUntil = 0;
  let handshakeWarned = false;
  let scopesUnsupportedWarned = false;

  function invalidateHandshake() {
    handshake = { ok: false, reason: "unreachable" };
    nextRetryAt = now() + handshakeRetryMs;
  }

  function warnThrottled(class_, message) {
    const current = now();
    const last = lastWarnAt.get(class_);
    if (last !== undefined && current - last < effectiveWarnThrottleMs) return;
    lastWarnAt.set(class_, current);
    warn(message);
  }

  const latch = new RecallLatch({
    warn,
    maxLatched,
    warnThrottleMs: effectiveWarnThrottleMs,
    now,
    onTransportError: invalidateHandshake,
  });

  const active = () => Boolean(config) && !latch.disabled;

  function rememberSeen(key) {
    if (seen.has(key)) return;
    if (seen.size >= MAX_SEEN) {
      const oldest = seen.values().next().value;
      if (oldest !== undefined) seen.delete(oldest);
    }
    seen.add(key);
  }

  // Lazy: no socket, no timer, no work until the host actually emits an event.
  // Shares in-flight handshake promise across concurrent hooks (e.g. session/event
  // and agent/pre-step on turn 1) and backs off after failures so a transient
  // outage can recover without spamming warnings.
  async function ensureReady() {
    if (!client) return null;
    if (handshake?.ok) return client;
    if (handshakePromise) return await handshakePromise;
    if (handshake && !handshake.ok && now() < nextRetryAt) return null;
    handshakePromise = (async () => {
      const result = await client.handshake();
      if (result.ok && hasScope && !result.capabilities?.scopes) {
        handshake = { ok: false, reason: "scopes-unsupported" };
        nextRetryAt = now() + handshakeRetryMs;
        if (!scopesUnsupportedWarned) {
          scopesUnsupportedWarned = true;
          warn("hippocampus: memory backend does not support scoped memory; memory features are off");
        }
        return null;
      }
      handshake = result;
      if (result.ok) {
        nextRetryAt = 0;
        handshakeWarned = false;
        if (result.capabilities?.scopes) scopesUnsupportedWarned = false;
        return client;
      }
      nextRetryAt = now() + handshakeRetryMs;
      if (!handshakeWarned) {
        handshakeWarned = true;
        warn("hippocampus: memory backend unavailable (handshake failed); memory features are off");
      }
      return null;
    })();
    try {
      return await handshakePromise;
    } finally {
      handshakePromise = null;
    }
  }

  // One drain at a time, so a later message can never overtake an earlier one.
  // Bounded depth prevents unbounded memory retention during bridge outages.
  function enqueue(task) {
    if (pendingCount >= effectiveMaxPending) {
      warnThrottled("queue-full", "hippocampus: capture queue full; dropping event");
      return Promise.resolve();
    }
    pendingCount += 1;
    const run = chain.then(task, task).finally(() => { pendingCount -= 1; });
    chain = run.then(() => undefined, () => undefined);
    return run;
  }

  async function onSessionEvent(session, event) {
    if (!config || !active() || !config.capture) return;
    const sessionId = sessionIdOf(session);
    if (!sessionId) return;
    tracker.observe(session, event);

    const mapped = mapSessionEvent(session, event, {
      turn: tracker.turnOf(session),
      projectId: config.projectId,
      agentId: config.agentId,
    });
    if (!mapped) return;
    const key = `${sessionId}::${mapped.event_id}`;
    if (seen.has(key)) return;
    // Fire-and-forget by design: `session/event` is a post-commit feed, and
    // the host must never await a memory write.
    void enqueue(async () => {
      if (seen.has(key)) return;
      if (now() < captureBackoffUntil) return;
      const ready = await ensureReady();
      if (!ready) return;
      const ack = await ready.sendEvent(mapped);
      const decision = classifyEventAck(ack);
      if (decision.outcome === "accepted") {
        captureBackoffUntil = 0;
        rememberSeen(key);
        return;
      }
      if (decision.outcome === "scope-conflict") {
        captureBackoffUntil = now() + handshakeRetryMs;
        warnThrottled(decision.warningKey, decision.warningMessage);
        return;
      }
      if (decision.outcome === "permanent-reject") {
        warnThrottled(decision.warningKey, decision.warningMessage);
        rememberSeen(key);
        return;
      }
      // Retryable or transport failure: do NOT advance the dedupe set, so the
      // same event is retried if the log offers it again.
      if (decision.invalidateHandshake) {
        invalidateHandshake();
      } else if (decision.tripBackoff) {
        captureBackoffUntil = now() + handshakeRetryMs;
      }
      warnThrottled(decision.warningKey, decision.warningMessage);
    });
  }

  async function onPreStep(payload, next) {
    // `next()` first: the decision is the host's, and a rejection must be
    // returned untouched and unrebuilt.
    const downstream = await next();
    if (!config || !active() || !config.recall) return downstream;
    if (downstream?.kind !== "enter") return downstream;

    const session = payload?.agent?.session ?? null;
    const readyClient = await ensureReady();
    const caps = handshake?.capabilities || {};
    const includeDiagnostics = Boolean(caps.prefetch_diagnostics);
    const sendScope = Boolean(caps.scopes) && hasScope;
    const prefetchOptions = (includeDiagnostics || sendScope)
      ? { includeDiagnostics, sendScope, projectId: config.projectId, agentId: config.agentId }
      : undefined;
    const message = await latch.recallFor({
      session,
      sessionId: sessionIdOf(session),
      turn: payload?.turn,
      messages: payload?.messages,
      client: readyClient,
      memoryBudgetChars: config.memoryBudgetChars,
      prefetchOptions,
    });
    // Purely additive: the claimed messages are never replaced, reordered,
    // mutated or spliced, and the system prompt is never touched.
    return message ? { ...downstream, messages: [...downstream.messages, message] } : downstream;
  }

  function status() {
    if (!config) return configState === "disabled" ? "disabled" : `unavailable (config ${configState})`;
    if (!handshake) return "configured (not connected yet)";
    return handshake.ok
      ? `active (backend ready, capabilities: ${Object.keys(handshake.capabilities || {}).join(", ") || "none"})`
      : `unavailable (${handshake.reason})`;
  }

  async function getHandoff({ taskId = "", sessionId = "", parentSessionId = "" } = {}) {
    const readyClient = await ensureReady();
    if (!readyClient) {
      const reason = (config && handshake?.reason === "scopes-unsupported") ? "scopes-unsupported" : "unavailable";
      return { ok: false, reason, handoff: null, block: "" };
    }
    if (!handshake?.capabilities?.task_handoff) {
      return { ok: false, reason: "unsupported", handoff: null, block: "" };
    }
    const result = await readyClient.getHandoff({
      taskId,
      sessionId,
      parentSessionId,
      projectId: config?.projectId || "",
      agentId: config?.agentId || "",
    });
    if (!result?.ok && result?.transportError) invalidateHandshake();
    return result;
  }

  async function saveCheckpoint(options = {}) {
    const sessionId = typeof options.sessionId === "string"
      ? options.sessionId.trim()
      : sessionIdOf(options.session);
    if (!sessionId) {
      return { ok: false, reason: "missing-session", checkpoint: null };
    }
    const readyClient = await ensureReady();
    if (!readyClient) {
      const reason = (config && handshake?.reason === "scopes-unsupported") ? "scopes-unsupported" : "unavailable";
      return { ok: false, reason, checkpoint: null };
    }
    if (!handshake?.capabilities?.checkpoints) {
      return { ok: false, reason: "unsupported", checkpoint: null };
    }
    const result = await readyClient.saveCheckpoint({
      ...options,
      sessionId,
      host: HOST_ID,
      projectId: config?.projectId || "",
      agentId: config?.agentId || "",
    });
    if (!result?.ok && result?.transportError) invalidateHandshake();
    return result;
  }

  async function getCheckpoints({ sessionId = "", session = null, parentSessionId = "", limit } = {}) {
    const resolvedSessionId = (typeof sessionId === "string" && sessionId.trim())
      ? sessionId.trim()
      : sessionIdOf(session);
    if (!resolvedSessionId) {
      return { ok: false, reason: "missing-session", checkpoint: null, checkpoints: null };
    }
    const readyClient = await ensureReady();
    if (!readyClient) {
      const reason = (config && handshake?.reason === "scopes-unsupported") ? "scopes-unsupported" : "unavailable";
      return { ok: false, reason, checkpoint: null, checkpoints: null };
    }
    if (!handshake?.capabilities?.checkpoints) {
      return { ok: false, reason: "unsupported", checkpoint: null, checkpoints: null };
    }
    const result = await readyClient.getCheckpoints({
      sessionId: resolvedSessionId,
      parentSessionId,
      projectId: config?.projectId || "",
      agentId: config?.agentId || "",
      limit,
    });
    if (!result?.ok && result?.transportError) invalidateHandshake();
    return result;
  }

  async function handleCommand(args = "", commandCtx = {}) {
    const [verb = "status", ...rest] = String(args || "").trim().split(/\s+/);
    const value = rest.join(" ").trim();
    const sessionId = commandCtx?.sessionId || sessionIdOf(commandCtx?.session);
    if (verb === "status") {
      return { ok: true, text: `hippocampus: ${status()}` };
    }
    if (verb === "handoff") {
      const result = await getHandoff({
        taskId: value,
        sessionId,
        parentSessionId: commandCtx?.parentSessionId || "",
      });
      if (!result.ok) {
        const text = result.reason === "unsupported"
          ? "hippocampus: task handoff is not supported by the memory backend"
          : result.reason === "scopes-unsupported"
            ? "hippocampus: handoff unavailable (backend does not support scoped memory)"
            : result.reason === "scope-conflict"
              ? "hippocampus: handoff unavailable (scope conflict)"
              : "hippocampus: handoff unavailable (backend did not answer)";
        return { ...result, text };
      }
      const text = result.block || (result.handoff ? JSON.stringify(result.handoff, null, 2) : "hippocampus: no handoff available");
      return { ...result, text };
    }
    if (verb === "checkpoint") {
      const [sub = "get", ...subRest] = rest;
      const subValue = subRest.join(" ").trim();
      if (sub === "save") {
        const result = await saveCheckpoint({
          sessionId,
          parentSessionId: commandCtx?.parentSessionId || "",
          trigger: "manual",
          goal: subValue || undefined,
          messages: commandCtx?.messages,
        });
        if (!result.ok) {
          const text = result.reason === "unsupported"
            ? "hippocampus: checkpoints are not supported by the memory backend"
            : `hippocampus: checkpoint save failed (${result.reason})`;
          return { ...result, text };
        }
        return { ...result, text: "hippocampus: checkpoint saved" };
      }
      const result = await getCheckpoints({
        sessionId,
        parentSessionId: commandCtx?.parentSessionId || "",
      });
      if (!result.ok) {
        const text = result.reason === "unsupported"
          ? "hippocampus: checkpoints are not supported by the memory backend"
          : `hippocampus: checkpoint retrieval failed (${result.reason})`;
        return { ...result, text };
      }
      const text = result.checkpoint ? JSON.stringify(result.checkpoint, null, 2) : "hippocampus: no checkpoint found";
      return { ...result, text };
    }
    return { ok: false, reason: "unknown-command", text: "hippocampus: unknown command (use status | handoff [task-id] | checkpoint [save|get])" };
  }

  // Observable idle point for tests; also what a host shutdown awaits.
  function whenIdle() { return chain; }

  async function shutdown() { await whenIdle(); }

  function forgetSession(session) { tracker.forget(session); }

  return {
    onSessionEvent,
    onPreStep,
    getHandoff,
    saveCheckpoint,
    getCheckpoints,
    handleCommand,
    status,
    whenIdle,
    shutdown,
    forgetSession,
    get pendingCount() { return pendingCount; },
    seen,
    tracker,
    latch,
  };
}

function hostWarn(ctx, message) {
  try { ctx?.logger?.warn?.(message); } catch { /* a host without a logger is still fine */ }
}

// The DSH plugin shape: `export const name` / `export function apply(ctx, config)`.
// Registration goes through `ctx.on`, so every listener is disposed with the
// plugin's scope on unload.
//
// Configuration comes from two sources, in this precedence order:
//   1. the DSH overlay object DSH passes as `config` (the DSH-native path —
//      the profile's cordis.patch.yml row carries a `config` block);
//   2. otherwise the file convention of §2.1 (env `HIPPOCAMPUS_DSH_CONFIG`,
//      else `<cwd>/.dsh/hippocampus.json`).
// Both go through the same normalizer, so both yield the identical shape.
// A missing or invalid configuration in BOTH places leaves the plugin inert
// with at most one warning, and never throws.
//
// The third argument is a test seam only: it lets a unit test exercise this
// exact wiring with an injected loader and factory, so that no config file and
// no socket are ever touched.
export function apply(ctx, config, { loadConfigImpl = loadConfig, createRuntime = createMemoryRuntime } = {}) {
  const warn = (message) => hostWarn(ctx, message);

  const loaded = resolveConfig(config, loadConfigImpl);
  const resolved = loaded.ok ? loaded.config : null;

  if (!loaded.ok && loaded.reason !== "disabled") {
    warn(`hippocampus: configuration not usable (${loaded.reason}); memory features are off`);
  }

  const runtime = createRuntime({ ctx, config: resolved, configState: loaded.ok ? "ok" : loaded.reason, warn });

  ctx.on("session/event", (session, event) => runtime.onSessionEvent(session, event));
  ctx.on("agent/pre-step", (payload, next) => runtime.onPreStep(payload, next));
  ctx.on("dispose", async () => { await runtime.whenIdle(); });
  ctx.on("hippocampus/handoff", (params = {}) => runtime.getHandoff(params));
  ctx.on("hippocampus/checkpoint/save", (params = {}) => runtime.saveCheckpoint(params));
  ctx.on("hippocampus/checkpoint/get", (params = {}) => runtime.getCheckpoints(params));

  if (typeof ctx?.registerCommand === "function") {
    ctx.registerCommand("hippocampus", {
      description: "Hippocampus memory status, handoff, and checkpoints",
      handler: (args, commandCtx) => runtime.handleCommand(args, commandCtx),
    });
  }
  if (typeof ctx?.command === "function") {
    try {
      ctx.command("hippocampus.handoff [taskId]", "Fetch Hippocampus task handoff block")
        ?.action?.((commandCtx, taskId = "") => runtime.handleCommand(`handoff ${taskId || ""}`.trim(), commandCtx));
      ctx.command("hippocampus.checkpoint [action] [goal]", "Save or retrieve Hippocampus session checkpoint")
        ?.action?.((commandCtx, action = "get", goal = "") => runtime.handleCommand(`checkpoint ${action} ${goal}`.trim(), commandCtx));
    } catch { /* host without Cordis command builder is still fine */ }
  }

  return runtime;
}

// An overlay object counts as "supplied" only when it is a non-array object
// that actually carries a key: an absent, null or `{}` config falls through to
// the file. An overlay that is present but invalid is NOT silently replaced by
// the file — the operator's explicit row wins, and an invalid one is inert.
function overlayIsSupplied(config) {
  return Boolean(config) && typeof config === "object" && !Array.isArray(config)
    && Object.keys(config).length > 0;
}

function resolveConfig(config, loadConfigImpl) {
  if (overlayIsSupplied(config)) return { ...normalizeConfig(config), source: "overlay" };
  const loaded = loadConfigImpl();
  return loaded.ok ? { ...loaded, source: "file" } : { ...loaded, source: "file" };
}
