// B01 bridge client for the pi adapter.
// Owns exactly two things: config resolution, and the transport/lifecycle of
// the frozen v3core HTTP surface (GET /health, POST /events, POST /prefetch,
// POST /tool). Nothing here writes memory semantics, and no endpoint,
// credential or profile is ever hardcoded.
import { spawn as nodeSpawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { readFileSync } from "node:fs";
import { isAbsolute, join } from "node:path";

export const HOST_ID = "pi";
export const REQUIRED_PROTOCOL = "b01.1";
export const DEFAULT_MEMORY_BUDGET_CHARS = 8000;
export const OWNED_TOKEN_ENV = "V3CORE_SERVE_TOKEN";
const DEFAULT_TIMEOUT_MS = 10000;
const READY_TIMEOUT_MS = 20000;
const CLOSE_TIMEOUT_MS = 5000;

// ── config ────────────────────────────────────────────────────────────────
export function configPathFor({ env = process.env, cwd = process.cwd() } = {}) {
  const explicit = (env.HIPPOCAMPUS_PI_CONFIG || "").trim();
  return explicit || join(cwd, ".pi", "hippocampus.json");
}

export function loadConfig({ env = process.env, cwd = process.cwd(), readFile = readFileSync } = {}) {
  const path = configPathFor({ env, cwd });
  let raw;
  try {
    raw = readFile(path, "utf8");
  } catch {
    return { ok: false, path, reason: "unreadable" };
  }
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return { ok: false, path, reason: "invalid-json" };
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    return { ok: false, path, reason: "not-an-object" };
  }
  if (parsed.enabled !== true) {
    const safeConfig = { ...parsed };
    delete safeConfig.token;
    return { ok: false, path, reason: "disabled", config: safeConfig };
  }
  const mode = parsed.mode === "owned" ? "owned" : "external";
  const base = { mode, timeoutMs: positiveInt(parsed.timeoutMs, DEFAULT_TIMEOUT_MS),
    memoryBudgetChars: positiveInt(parsed.memoryBudgetChars, DEFAULT_MEMORY_BUDGET_CHARS) };
  if (typeof parsed.projectId === "string" && parsed.projectId.trim()) base.projectId = parsed.projectId.trim();
  if (typeof parsed.agentId === "string" && parsed.agentId.trim()) base.agentId = parsed.agentId.trim();
  if (typeof parsed.tokenEnv === "string" && parsed.tokenEnv.trim()) base.tokenEnv = parsed.tokenEnv.trim();
  if (mode === "external") {
    if (!isHttpUrl(parsed.bridgeUrl)) return { ok: false, path, reason: "invalid-config", config: base };
    const cfg = { ...base, bridgeUrl: stripSlash(parsed.bridgeUrl) };
    if (typeof parsed.token === "string" && parsed.token.trim()) cfg.token = parsed.token.trim();
    return { ok: true, path, config: cfg };
  }
  const owned = { pythonExecutable: parsed.pythonExecutable, coreConfig: parsed.coreConfig,
    profile: typeof parsed.profile === "string" ? parsed.profile.trim() : "" };
  if (!isAbsolute(owned.pythonExecutable || "") || !isAbsolute(owned.coreConfig || "") || !owned.profile) {
    return { ok: false, path, reason: "invalid-config", config: base };
  }
  return { ok: true, path, config: { ...base, ...owned } };
}

function positiveInt(value, fallback) {
  const n = Number(value);
  return Number.isInteger(n) && n > 0 ? n : fallback;
}
function isHttpUrl(value) {
  if (typeof value !== "string" || !value.trim()) return false;
  try {
    const u = new URL(value.trim());
    return (u.protocol === "http:" || u.protocol === "https:") && Boolean(u.host);
  } catch { return false; }
}
function stripSlash(url) { return url.trim().replace(/\/+$/, ""); }

function resolveBearerToken({ token = "", tokenEnv = "", env = process.env } = {}) {
  if (typeof token === "string" && token.trim()) return token.trim();
  if (typeof tokenEnv === "string" && tokenEnv.trim()) {
    const fromEnv = env?.[tokenEnv.trim()];
    if (typeof fromEnv === "string" && fromEnv.trim()) return fromEnv.trim();
  }
  return "";
}

// ── transport ─────────────────────────────────────────────────────────────
export class BridgeClient {
  #token = "";

  constructor({
    baseUrl,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    fetchImpl = globalThis.fetch,
    token = "",
    tokenEnv = "",
    env = process.env,
  } = {}) {
    this.baseUrl = baseUrl;
    this.timeoutMs = timeoutMs;
    this.fetchImpl = fetchImpl;
    this.#token = resolveBearerToken({ token, tokenEnv, env });
  }

  async #request(path, body) {
    const headers = { "content-type": "application/json" };
    if (this.#token) headers.authorization = `Bearer ${this.#token}`;
    let response;
    try {
      response = await this.fetchImpl(`${this.baseUrl}${path}`, {
        method: body === undefined ? "GET" : "POST",
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch {
      const err = new Error("transport-error");
      err.transportError = true;
      throw err;
    }
    const status = typeof response?.status === "number" ? response.status : 0;
    let payload;
    try {
      payload = await response.json();
    } catch (err) {
      const isSyntaxError = err instanceof SyntaxError || err?.name === "SyntaxError";
      if (!isSyntaxError || status >= 500) {
        const transportErr = new Error("transport-error");
        transportErr.transportError = true;
        throw transportErr;
      }
      throw new Error("malformed-response");
    }
    if (!payload || typeof payload !== "object") {
      if (status >= 500) {
        const transportErr = new Error("transport-error");
        transportErr.transportError = true;
        throw transportErr;
      }
      throw new Error("malformed-response");
    }
    return { status, payload, transportError: status >= 500 };
  }

  // Actual protocol handshake: only b01.1 is accepted, everything else is
  // reported as unavailable instead of being silently tolerated.
  async handshake() {
    try {
      const { payload, transportError } = await this.#request("/health");
      if (transportError) return { ok: false, reason: "unreachable" };
      if (payload.bridge_protocol_version !== REQUIRED_PROTOCOL) return { ok: false, reason: "protocol-mismatch" };
      return { ok: true, capabilities: payload.capabilities || {}, core: payload.core || "unknown" };
    } catch {
      return { ok: false, reason: "unreachable" };
    }
  }

  // Only an explicit accepted/duplicate ACK counts as transport acceptance.
  async sendEvent(event) {
    try {
      const { status, payload, transportError } = await this.#request("/events", event);
      const ok = !transportError && payload.ok === true && (payload.status === "accepted" || payload.status === "duplicate");
      const out = {
        ok,
        status: typeof payload.status === "string" ? payload.status : "failed",
        sourceId: typeof payload.source_id === "string" ? payload.source_id : undefined,
      };
      if (!ok) {
        out.httpStatus = status;
        if (typeof payload.error === "string" && payload.error.trim()) out.error = payload.error.trim().slice(0, 120);
        if (transportError) out.transportError = true;
      }
      return out;
    } catch (err) {
      return err?.transportError
        ? { ok: false, status: "failed", transportError: true }
        : { ok: false, status: "failed" };
    }
  }

  async prefetch(query, sessionId, options = {}) {
    try {
      const body = { query, session_id: sessionId };
      if (options.includeDiagnostics === true) body.include_diagnostics = true;
      if (options.sendScope === true) {
        if (typeof options.projectId === "string" && options.projectId.trim()) body.project_id = options.projectId.trim();
        if (typeof options.agentId === "string" && options.agentId.trim()) body.agent_id = options.agentId.trim();
      }
      const { payload, transportError } = await this.#request("/prefetch", body);
      if (transportError || payload.ok !== true || typeof payload.block !== "string") {
        return transportError
          ? { ok: false, block: "", transportError: true }
          : { ok: false, block: "" };
      }
      const out = { ok: true, block: payload.block };
      if (Array.isArray(payload.references)) out.references = payload.references;
      if (payload.diagnostics && typeof payload.diagnostics === "object") out.diagnostics = payload.diagnostics;
      return out;
    } catch (err) {
      return err?.transportError
        ? { ok: false, block: "", transportError: true }
        : { ok: false, block: "" };
    }
  }

  async getHandoff({ taskId = "", sessionId = "", parentSessionId = "", projectId = "", agentId = "" } = {}) {
    const params = new URLSearchParams();
    if (taskId) params.set("task_id", taskId);
    if (sessionId) params.set("session_id", sessionId);
    if (parentSessionId) params.set("parent_session_id", parentSessionId);
    if (projectId) params.set("project_id", projectId);
    if (agentId) params.set("agent_id", agentId);
    const qs = params.toString();
    try {
      const { status, payload, transportError } = await this.#request(`/handoff${qs ? `?${qs}` : ""}`);
      if (transportError || payload.ok !== true) {
        const out = {
          ok: false,
          handoff: null,
          block: "",
          reason: status === 403 ? "scope-conflict" : "failed",
        };
        if (transportError) out.transportError = true;
        return out;
      }
      return { ok: true, handoff: payload.handoff || null, block: typeof payload.block === "string" ? payload.block : "" };
    } catch (err) {
      return err?.transportError
        ? { ok: false, handoff: null, block: "", reason: "unreachable", transportError: true }
        : { ok: false, handoff: null, block: "", reason: "unreachable" };
    }
  }

  async tool(name, args) {
    try {
      const { payload, transportError } = await this.#request("/tool", { name, args });
      if (transportError || payload.ok !== true) {
        return transportError
          ? { ok: false, result: null, found: false, transportError: true }
          : { ok: false, result: null, found: false };
      }
      return { ok: true, result: typeof payload.result === "string" ? payload.result : null, found: true };
    } catch (err) {
      return err?.transportError
        ? { ok: false, result: null, found: false, transportError: true }
        : { ok: false, result: null, found: false };
    }
  }
}

// ── owned child lifecycle ─────────────────────────────────────────────────
// Lazily launched, bounded readiness, released only when this object owns it.
export class OwnedBackend {
  #token = null;

  constructor({ pythonExecutable, coreConfig, profile, spawnImpl = nodeSpawn,
    env = process.env, readyTimeoutMs = READY_TIMEOUT_MS, closeTimeoutMs = CLOSE_TIMEOUT_MS,
    killGraceMs = undefined } = {}) {
    this.spec = { pythonExecutable, coreConfig, profile };
    this.spawnImpl = spawnImpl;
    this.env = env;
    this.readyTimeoutMs = readyTimeoutMs;
    this.closeTimeoutMs = closeTimeoutMs;
    this.killGraceMs = killGraceMs;
    this.child = null;
    this.closePromise = null;
    this.exited = false;
  }

  getAuthToken() {
    return this.#token || "";
  }

  async start() {
    if (this.child) return this.baseUrl;
    this.closePromise = null;     // a restart begins a fresh lifecycle
    this.exited = false;
    const token = randomBytes(32).toString("hex");
    this.#token = token;
    const args = ["-u", "-m", "v3core", "serve", "--host", "127.0.0.1", "--port", "0",
      "--profile", this.spec.profile, "--token-env", OWNED_TOKEN_ENV, "--require-auth", "--ready-json"];
    let child;
    try {
      child = this.spawnImpl(this.spec.pythonExecutable, args, {
        env: { ...this.env, V3CORE_CONFIG: this.spec.coreConfig, [OWNED_TOKEN_ENV]: token },
        stdio: ["ignore", "pipe", "pipe"],
      });
      this.child = child;
    } catch {
      await this.close();
      return null;
    }
    child.on("error", () => { this.exited = true; child._exited = true; });
    child.on("exit", () => { this.exited = true; child._exited = true; });
    try { child.stdin?.end?.(); } catch { /* the serve surface never reads stdin */ }
    try { child.stderr?.resume?.(); } catch { /* consumed, never echoed */ }
    const ready = await this.#awaitReady();
    if (!ready) { await this.close(); return null; }
    this.baseUrl = `http://${ready.host || "127.0.0.1"}:${ready.port}`;
    return this.baseUrl;
  }

  #awaitReady() {
    const child = this.child;
    if (!child?.stdout) return Promise.resolve(null);
    return new Promise((resolve) => {
      let buffer = "";
      let settled = false;
      const finish = (value) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        child.stdout.off("data", onData);
        child.stdout.off("end", onEnd);
        child.off("exit", onExit);
        child.off("error", onError);
        if (value) {
          try { child.stdout.resume?.(); } catch { /* drained post-ready so pipe buffer cannot stall child */ }
        }
        resolve(value);
      };
      const onData = (chunk) => {
        buffer += String(chunk);
        for (const line of buffer.split("\n")) {
          if (!line.trim().startsWith("{")) continue;
          try {
            const msg = JSON.parse(line);
            if (msg && msg.event === "ready" && Number.isInteger(msg.port)) { finish(msg); return; }
          } catch { /* keep scanning: ready json is one line among others */ }
        }
      };
      const onEnd = () => finish(null);
      const onExit = () => finish(null);
      const onError = () => finish(null);
      // Deliberately NOT unref'd: this is a bounded, short-lived wait and the
      // process must not be able to exit out from under a pending readiness.
      const timer = setTimeout(() => finish(null), this.readyTimeoutMs);
      child.stdout.on("data", onData);
      child.stdout.on("end", onEnd);
      child.once("exit", onExit);
      child.once("error", onError);
    });
  }

  // Only the child this object spawned is ever signalled, through its own
  // handle. An external backend is never borrowed, killed or tree-killed, and
  // no bare pid/taskkill is ever used. The exit wait is installed BEFORE the
  // signal so a child that exits instantly is still observed, and it is
  // bounded: a stubborn child yields `{ ok: false }` instead of an endless
  // wait or a false claim of release. Idempotent.
  close() {
    if (this.closePromise) return this.closePromise;
    const child = this.child;
    this.child = null;
    this.baseUrl = null;
    this.#token = null;
    if (!child) return (this.closePromise = Promise.resolve({ ok: true, reason: "no-child" }));
    this.closePromise = this.#awaitExit(child).then((exited) => {
      if (exited) return { ok: true, reason: "exited", code: child.exitCode };
      return { ok: false, reason: "still-alive" };
    });
    return this.closePromise;
  }

  #awaitExit(child) {
    if (child.exitCode !== null || child._exited) return Promise.resolve(true);
    return new Promise((resolve) => {
      let settled = false;
      let graceTimer = null;
      let killTimer = null;
      const finish = (value) => {
        if (settled) return;
        settled = true;
        if (graceTimer) clearTimeout(graceTimer);
        if (killTimer) clearTimeout(killTimer);
        child.off("exit", onExit);
        child.off("error", onError);
        resolve(value);
      };
      const onExit = () => finish(true);
      const onError = () => finish(true);     // spawn/handle errors mean it is gone
      const graceMs = Number.isInteger(this.killGraceMs) && this.killGraceMs > 0 && this.killGraceMs < this.closeTimeoutMs
        ? this.killGraceMs
        : Math.max(1, Math.floor(this.closeTimeoutMs * 0.6));
      const killWaitMs = Math.max(1, this.closeTimeoutMs - graceMs);
      graceTimer = setTimeout(() => {
        if (settled) return;
        try { if (child.exitCode === null) child.kill("SIGKILL"); } catch { /* already gone */ }
        killTimer = setTimeout(() => finish(false), killWaitMs);
      }, graceMs);
      child.on("exit", onExit);
      child.on("error", onError);
      try { child.stdin?.end?.(); } catch { /* already gone */ }
      try { if (child.exitCode === null && !child.killed) child.kill("SIGTERM"); } catch { /* already gone */ }
    });
  }
}
