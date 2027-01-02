// Shared zero-dependency B01.1 HTTP transport client for Hippocampus JS adapters.
// Owns GET /health, POST /events, POST /prefetch, POST /tool, GET /handoff,
// POST /checkpoints, and GET /checkpoints.
// Never throws or logs: every bridge failure is returned as a structured value.

export const REQUIRED_PROTOCOL = "b01.1";
export const DEFAULT_MEMORY_BUDGET_CHARS = 8000;
export const DEFAULT_TIMEOUT_MS = 10000;

function resolveBearerToken({ token = "", tokenEnv = "", env = process.env } = {}) {
  if (typeof token === "string" && token.trim()) return token.trim();
  if (typeof tokenEnv === "string" && tokenEnv.trim()) {
    const fromEnv = env?.[tokenEnv.trim()];
    if (typeof fromEnv === "string" && fromEnv.trim()) return fromEnv.trim();
  }
  return "";
}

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
      const references = Array.isArray(payload.references) ? payload.references : [];
      const out = { ok: true, block: payload.block, references };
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

  async saveCheckpoint(options = {}) {
    const sessionId = typeof options.sessionId === "string"
      ? options.sessionId.trim()
      : (typeof options.session_id === "string" ? options.session_id.trim() : "");
    const body = { session_id: sessionId };
    const fieldMap = [
      ["parentSessionId", "parent_session_id"],
      ["host", "host"],
      ["trigger", "trigger"],
      ["messages", "messages"],
      ["goal", "goal"],
      ["summary", "summary"],
      ["decisions", "decisions"],
      ["completedSteps", "completed_steps"],
      ["openQuestions", "open_questions"],
      ["nextSteps", "next_steps"],
      ["activeEntities", "active_entities"],
      ["evidenceRefs", "evidence_refs"],
      ["projectId", "project_id"],
      ["agentId", "agent_id"],
      ["scope", "scope"],
    ];
    for (const [camel, snake] of fieldMap) {
      const value = options[camel] !== undefined ? options[camel] : options[snake];
      if (value === undefined || value === null) continue;
      if (typeof value === "string") {
        const trimmed = value.trim();
        if (trimmed) body[snake] = trimmed;
      } else {
        body[snake] = value;
      }
    }
    try {
      const { status, payload, transportError } = await this.#request("/checkpoints", body);
      if (transportError || payload.ok !== true) {
        const out = {
          ok: false,
          checkpoint: null,
          reason: status === 403
            ? "scope-conflict"
            : (typeof payload.error_code === "string" && payload.error_code ? payload.error_code : "failed"),
          httpStatus: status,
        };
        if (typeof payload.error === "string" && payload.error.trim()) out.error = payload.error.trim().slice(0, 120);
        if (transportError) out.transportError = true;
        return out;
      }
      return {
        ok: true,
        checkpoint: payload.checkpoint || null,
        warnings: Array.isArray(payload.warnings) ? payload.warnings : [],
      };
    } catch (err) {
      return err?.transportError
        ? { ok: false, checkpoint: null, reason: "unreachable", transportError: true }
        : { ok: false, checkpoint: null, reason: "unreachable" };
    }
  }

  async getCheckpoints({ sessionId = "", parentSessionId = "", projectId = "", agentId = "", limit } = {}) {
    const params = new URLSearchParams();
    if (sessionId) params.set("session_id", sessionId);
    if (parentSessionId) params.set("parent_session_id", parentSessionId);
    if (projectId) params.set("project_id", projectId);
    if (agentId) params.set("agent_id", agentId);
    if (Number.isInteger(limit) && limit > 0) params.set("limit", String(limit));
    const qs = params.toString();
    try {
      const { status, payload, transportError } = await this.#request(`/checkpoints${qs ? `?${qs}` : ""}`);
      if (transportError || payload.ok !== true) {
        const out = {
          ok: false,
          checkpoint: null,
          checkpoints: null,
          reason: status === 403 ? "scope-conflict" : "failed",
          httpStatus: status,
        };
        if (transportError) out.transportError = true;
        return out;
      }
      return {
        ok: true,
        sessionId: typeof payload.session_id === "string" ? payload.session_id : sessionId,
        checkpoint: payload.checkpoint ?? null,
        checkpoints: Array.isArray(payload.checkpoints) ? payload.checkpoints : null,
      };
    } catch (err) {
      return err?.transportError
        ? { ok: false, checkpoint: null, checkpoints: null, reason: "unreachable", transportError: true }
        : { ok: false, checkpoint: null, checkpoints: null, reason: "unreachable" };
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
