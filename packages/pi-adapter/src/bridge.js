// B01 bridge client for the pi adapter.
// Owns exactly two things: config resolution, and the transport/lifecycle of
// the frozen v3core HTTP surface (GET /health, POST /events, POST /prefetch,
// POST /tool). Nothing here writes memory semantics, and no endpoint,
// credential or profile is ever hardcoded.
import { spawn as nodeSpawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { readFileSync } from "node:fs";
import { isAbsolute, join } from "node:path";

import {
  BridgeClient,
  REQUIRED_PROTOCOL,
  DEFAULT_MEMORY_BUDGET_CHARS,
  DEFAULT_TIMEOUT_MS,
  PERMANENT_REJECT_STATUSES,
  classifyEventAck,
  ANTI_ECHO_VERSION,
  ANTI_ECHO_HEADER,
  ANTI_ECHO_END,
  wrapAntiEchoEnvelope,
} from "../../bridge-core/src/index.js";

export {
  BridgeClient,
  REQUIRED_PROTOCOL,
  DEFAULT_MEMORY_BUDGET_CHARS,
  DEFAULT_TIMEOUT_MS,
  PERMANENT_REJECT_STATUSES,
  classifyEventAck,
  ANTI_ECHO_VERSION,
  ANTI_ECHO_HEADER,
  ANTI_ECHO_END,
  wrapAntiEchoEnvelope,
};

export const HOST_ID = "pi";
export const OWNED_TOKEN_ENV = "V3CORE_SERVE_TOKEN";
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
