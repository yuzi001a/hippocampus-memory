import { test } from "node:test";
import assert from "node:assert/strict";

import { createMemoryRuntime } from "../src/index.js";
import { normalizeConfig } from "../src/config.js";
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

function preStep(sessionId, text, turn = 1) {
  return {
    sessionId,
    turn,
    step: 1,
    messages: [{ id: "u1", role: "user", content: text, source: { kind: "user" } }],
    agent: { session: { id: sessionId, header: {} } },
  };
}

test("dsh degrades cleanly on legacy server and keeps exact normalized keys when scope omitted", async () => {
  const normPlain = normalizeConfig({ enabled: true, mode: "external", bridgeUrl: "http://127.0.0.1:9" });
  assert.deepEqual(Object.keys(normPlain.config).sort(), [
    "bridgeUrl", "capture", "memoryBudgetChars", "mode", "recall", "timeoutMs",
  ]);

  const fetchImpl = fakeFetch({
    "/health": { payload: { ok: true, bridge_protocol_version: REQUIRED_PROTOCOL, capabilities: { events: "v1", prefetch: "v1" } } },
    "/prefetch": { payload: { ok: true, block: "LEGACY-DSH-BLOCK" } },
  });
  const rt = createMemoryRuntime({
    config: { ...normPlain.config },
    fetchImpl,
  });
  const decision = await rt.onPreStep(preStep("sess-dsh", "hello"), async () => ({
    kind: "enter",
    messages: [{ id: "u1", role: "user", content: "hello", source: { kind: "user" } }],
  }));
  const prefetchCall = fetchImpl.calls.find((c) => c.path === "/prefetch");
  assert.deepEqual(prefetchCall.body, { query: "hello", session_id: "sess-dsh" });
  assert.equal(decision.messages.length, 2);
  assert.equal(rt.latch.lastDiagnostics, null);

  const handoff = await rt.getHandoff({ taskId: "task:1", sessionId: "sess-dsh" });
  assert.equal(handoff.ok, false);
  assert.equal(handoff.reason, "unsupported");
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/handoff").length, 0);
});

test("dsh skips scoped prefetch with one generic warning when capabilities.scopes is absent", async () => {
  const baseConfig = {
    mode: "external",
    bridgeUrl: "http://127.0.0.1:9",
    timeoutMs: 500,
    memoryBudgetChars: 8000,
    capture: true,
    recall: true,
  };
  for (const scopeOverride of [{ projectId: "proj-a" }, { agentId: "dsh-1" }]) {
    const fetchImpl = fakeFetch({
      "/health": { payload: { ok: true, bridge_protocol_version: REQUIRED_PROTOCOL, capabilities: { events: "v1", prefetch: "v1" } } },
      "/prefetch": { payload: { ok: true, block: "SHOULD-NOT-BE-FETCHED" } },
    });
    const warnings = [];
    const rt = createMemoryRuntime({
      config: { ...baseConfig, ...scopeOverride },
      fetchImpl,
      warn: (m) => warnings.push(m),
    });
    const downstream1 = {
      kind: "enter",
      messages: [{ id: "u1", role: "user", content: "hello", source: { kind: "user" } }],
    };
    const decision1 = await rt.onPreStep(preStep("sess-dsh", "hello", 1), async () => downstream1);
    assert.equal(decision1, downstream1);
    assert.equal(decision1.messages.length, 1);

    const downstream2 = {
      kind: "enter",
      messages: [{ id: "u2", role: "user", content: "again", source: { kind: "user" } }],
    };
    const decision2 = await rt.onPreStep(preStep("sess-dsh", "again", 2), async () => downstream2);
    assert.equal(decision2, downstream2);

    assert.equal(fetchImpl.calls.filter((c) => c.path === "/prefetch").length, 0);
    assert.equal(warnings.length, 1);
    assert.doesNotMatch(warnings[0], /proj-a|dsh-1|127\.0\.0\.1|http:\/\//);
  }
});

test("dsh negotiates diagnostics, scope, and task_handoff when advertised", async () => {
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
        block: "SCOPED-DSH-BLOCK",
        references: [{ sourceId: "qa_2", kind: "qa", label: "T2" }],
        diagnostics: { protocol_version: REQUIRED_PROTOCOL, scope_bound: true, project_id: "proj-a", hit_count: 1 },
      },
    },
    "/handoff": {
      payload: { ok: true, handoff: { task_id: "task:2", project_id: "proj-a" }, block: "[任务接手摘要] task:2" },
    },
  });
  const rt = createMemoryRuntime({
    config: { mode: "external", bridgeUrl: "http://127.0.0.1:9", timeoutMs: 500, memoryBudgetChars: 8000, capture: true, recall: true, projectId: "proj-a", agentId: "dsh-1" },
    fetchImpl,
  });
  const decision = await rt.onPreStep(preStep("sess-dsh", "hello"), async () => ({
    kind: "enter",
    messages: [{ id: "u1", role: "user", content: "hello", source: { kind: "user" } }],
  }));
  const prefetchCall = fetchImpl.calls.find((c) => c.path === "/prefetch");
  assert.deepEqual(prefetchCall.body, {
    query: "hello",
    session_id: "sess-dsh",
    include_diagnostics: true,
    project_id: "proj-a",
    agent_id: "dsh-1",
  });
  assert.equal(decision.messages.length, 2);
  assert.equal(rt.latch.lastDiagnostics.project_id, "proj-a");

  const handoff = await rt.getHandoff({ taskId: "task:2", sessionId: "sess-dsh" });
  assert.equal(handoff.ok, true);
  assert.equal(handoff.handoff.project_id, "proj-a");
});
