// B01 bridge client for the DSH adapter.
// Owns exactly one thing: the transport and lifecycle of the frozen v3core
// HTTP surface (GET /health, POST /events, POST /prefetch, POST /tool).
// No endpoint, credential, profile or port is hardcoded, and no method here
// throws or logs: a bridge problem is a value, never an exception that could
// escape into the DSH host.
export const HOST_ID = "dsh";
export const REQUIRED_PROTOCOL = "b01.1";
export const DEFAULT_MEMORY_BUDGET_CHARS = 8000;
export const DEFAULT_TIMEOUT_MS = 10000;

export class BridgeClient {
  constructor({ baseUrl, timeoutMs = DEFAULT_TIMEOUT_MS, fetchImpl = globalThis.fetch } = {}) {
    this.baseUrl = baseUrl;
    this.timeoutMs = timeoutMs;
    this.fetchImpl = fetchImpl;
  }

  // Every call carries an abort deadline: a bridge that accepts a connection
  // and then stalls must never hold a DSH turn open.
  async #request(path, body) {
    let response;
    try {
      response = await this.fetchImpl(`${this.baseUrl}${path}`, {
        method: body === undefined ? "GET" : "POST",
        headers: { "content-type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch {
      const err = new Error("transport-error");
      err.transportError = true;
      throw err;
    }
    const payload = await response.json().catch(() => null);
    if (!payload || typeof payload !== "object") throw new Error("malformed-response");
    return { status: response.status, payload };
  }

  // The protocol handshake: only b01.1 is accepted. Anything else is reported
  // as unavailable rather than silently tolerated.
  async handshake() {
    try {
      const { payload } = await this.#request("/health");
      if (payload.bridge_protocol_version !== REQUIRED_PROTOCOL) return { ok: false, reason: "protocol-mismatch" };
      return { ok: true, capabilities: payload.capabilities || {}, core: payload.core || "unknown" };
    } catch {
      return { ok: false, reason: "unreachable" };
    }
  }

  // Only an explicit accepted/duplicate ACK counts as transport acceptance;
  // the raw server body never leaves this method.
  async sendEvent(event) {
    try {
      const { status, payload } = await this.#request("/events", event);
      const ok = payload.ok === true && (payload.status === "accepted" || payload.status === "duplicate");
      const out = {
        ok,
        status: typeof payload.status === "string" ? payload.status : "failed",
        sourceId: typeof payload.source_id === "string" ? payload.source_id : undefined,
      };
      if (!ok) {
        out.httpStatus = status;
        if (typeof payload.error === "string" && payload.error.trim()) out.error = payload.error.trim().slice(0, 120);
      }
      return out;
    } catch (err) {
      return err?.transportError
        ? { ok: false, status: "failed", transportError: true }
        : { ok: false, status: "failed" };
    }
  }

  // A block is only ever the core's own text: on any failure it is "" and
  // never a fabricated one.
  async prefetch(query, sessionId, options = {}) {
    try {
      const body = { query, session_id: sessionId };
      if (options.includeDiagnostics === true) body.include_diagnostics = true;
      if (options.sendScope === true) {
        if (typeof options.projectId === "string" && options.projectId.trim()) body.project_id = options.projectId.trim();
        if (typeof options.agentId === "string" && options.agentId.trim()) body.agent_id = options.agentId.trim();
      }
      const { payload } = await this.#request("/prefetch", body);
      if (payload.ok !== true || typeof payload.block !== "string") return { ok: false, block: "" };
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
      const { status, payload } = await this.#request(`/handoff${qs ? `?${qs}` : ""}`);
      if (payload.ok !== true) return { ok: false, handoff: null, block: "", reason: status === 403 ? "scope-conflict" : "failed" };
      return { ok: true, handoff: payload.handoff || null, block: typeof payload.block === "string" ? payload.block : "" };
    } catch {
      return { ok: false, handoff: null, block: "", reason: "unreachable" };
    }
  }

  async tool(name, args) {
    try {
      const { payload } = await this.#request("/tool", { name, args });
      if (payload.ok !== true) return { ok: false, result: null, found: false };
      return { ok: true, result: typeof payload.result === "string" ? payload.result : null, found: true };
    } catch {
      return { ok: false, result: null, found: false };
    }
  }
}
