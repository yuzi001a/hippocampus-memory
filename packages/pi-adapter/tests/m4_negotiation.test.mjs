import { test } from "node:test";
import assert from "node:assert/strict";

import { MemoryAdapter } from "../src/adapter.js";
import { REQUIRED_PROTOCOL } from "../src/bridge.js";

function fakeFetch(routes) {
  const calls = [];
  const impl = async (url, init = {}) => {
    const full = String(url);
    const path = full.replace(/^https?:\/\/[^/]+/, "").split("?")[0];
    const body = init.body ? JSON.parse(init.body) : undefined;
    calls.push({ url: full, path, method: init.method || "GET", body });
    const route = routes[path];
    if (!route) return { status: 404, json: async () => ({ ok: false, error: "not found" }) };
    const reply = typeof route === "function" ? route(body, full) : route;
    return { status: reply.status || 200, json: async () => reply.payload };
  };
  impl.calls = calls;
  return impl;
}

function ctxFor(entries = [], sessionId = "sess-pi") {
  return { cwd: "/proj", ui: { notify() {} }, sessionManager: { getSessionId: () => sessionId, getEntries: () => entries } };
}

test("pi degrades cleanly on legacy server without prefetch_diagnostics or task_handoff", async () => {
  const fetchImpl = fakeFetch({
    "/health": { payload: { ok: true, bridge_protocol_version: REQUIRED_PROTOCOL, capabilities: { events: "v1", prefetch: "v1" } } },
    "/prefetch": { payload: { ok: true, block: "LEGACY-BLOCK" } },
  });
  const adapter = new MemoryAdapter({
    config: { mode: "external", bridgeUrl: "http://127.0.0.1:9", timeoutMs: 500, memoryBudgetChars: 8000, projectId: "proj-a" },
    fetchImpl,
  });
  adapter.recallArmed = true;
  const msg = await adapter.onBeforeAgentStart({ prompt: "hello" }, ctxFor());
  const prefetchCall = fetchImpl.calls.find((c) => c.path === "/prefetch");
  assert.deepEqual(prefetchCall.body, { query: "hello", session_id: "sess-pi" });
  assert.ok(msg.message.content.includes("LEGACY-BLOCK"));
  assert.equal(adapter.lastRecallDiagnostics, null);

  const handoff = await adapter.getHandoff({ taskId: "task:1", sessionId: "sess-pi" });
  assert.equal(handoff.ok, false);
  assert.equal(handoff.reason, "unsupported");
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/handoff").length, 0);
});

test("pi negotiates diagnostics, scopes, and task_handoff when advertised", async () => {
  const fetchImpl = fakeFetch({
    "/health": {
      payload: {
        ok: true,
        bridge_protocol_version: REQUIRED_PROTOCOL,
        capabilities: { events: "v1", prefetch: "v1", scopes: "v1", prefetch_diagnostics: "v1", task_handoff: "v1" },
      },
    },
    "/prefetch": {
      payload: {
        ok: true,
        block: "SCOPED-BLOCK",
        references: [{ sourceId: "qa_1", kind: "qa", label: "T1" }],
        diagnostics: { protocol_version: REQUIRED_PROTOCOL, scope_bound: true, project_id: "proj-a", hit_count: 1 },
      },
    },
    "/handoff": {
      payload: { ok: true, handoff: { task_id: "task:1", project_id: "proj-a" }, block: "[任务接手摘要] task:1" },
    },
  });
  const adapter = new MemoryAdapter({
    config: { mode: "external", bridgeUrl: "http://127.0.0.1:9", timeoutMs: 500, memoryBudgetChars: 8000, projectId: "proj-a", agentId: "pi-1" },
    fetchImpl,
  });
  adapter.recallArmed = true;
  const msg = await adapter.onBeforeAgentStart({ prompt: "hello" }, ctxFor());
  const prefetchCall = fetchImpl.calls.find((c) => c.path === "/prefetch");
  assert.deepEqual(prefetchCall.body, {
    query: "hello",
    session_id: "sess-pi",
    include_diagnostics: true,
    project_id: "proj-a",
    agent_id: "pi-1",
  });
  assert.equal(msg.message.details.diagnostics.project_id, "proj-a");
  assert.equal(adapter.lastRecallDiagnostics.scope_bound, true);

  const handoff = await adapter.getHandoff({ taskId: "task:1", sessionId: "sess-pi" });
  assert.equal(handoff.ok, true);
  assert.equal(handoff.handoff.project_id, "proj-a");
});
