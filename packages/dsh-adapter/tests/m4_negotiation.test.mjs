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

function userEvent(id, text, time = 1_700_000_000_000) {
  return { type: "user/message", seq: 1, time, data: { id, role: "user", content: text, source: { kind: "user" } } };
}

test("dsh gates scoped sessions during handshake when capabilities.scopes is absent", async () => {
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
      "/health": { payload: { ok: true, bridge_protocol_version: REQUIRED_PROTOCOL, capabilities: { events: "v1", prefetch: "v1", task_handoff: "v1" } } },
      "/events": { payload: { ok: true, status: "accepted" } },
      "/prefetch": { payload: { ok: true, block: "SHOULD-NOT-BE-FETCHED" } },
      "/handoff": { payload: { ok: true, handoff: { task_id: "task:1" }, block: "SHOULD-NOT-BE-READ" } },
    });
    const warnings = [];
    const rt = createMemoryRuntime({
      config: { ...baseConfig, ...scopeOverride },
      fetchImpl,
      warn: (m) => warnings.push(m),
    });

    await rt.onSessionEvent({ id: "sess-dsh" }, userEvent("u1", "private turn"));
    await rt.whenIdle();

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

    const handoff = await rt.getHandoff({ taskId: "task:1", sessionId: "sess-dsh" });
    assert.equal(handoff.ok, false);
    assert.equal(handoff.reason, "scopes-unsupported");
    assert.equal(handoff.handoff, null);
    assert.equal(handoff.block, "");

    assert.equal(fetchImpl.calls.filter((c) => c.path === "/events").length, 0);
    assert.equal(fetchImpl.calls.filter((c) => c.path === "/prefetch").length, 0);
    assert.equal(fetchImpl.calls.filter((c) => c.path === "/handoff").length, 0);
    assert.equal(rt.seen.size, 0);
    assert.equal(rt.status(), "unavailable (scopes-unsupported)");
    assert.equal(warnings.length, 1);
    assert.doesNotMatch(warnings[0], /proj-a|dsh-1|127\.0\.0\.1|http:\/\//);
  }

  // Unreachable bridge still reports reason: "unavailable" from getHandoff.
  const unreachableFetch = async () => { throw new Error("ECONNREFUSED"); };
  const unreachableRt = createMemoryRuntime({
    config: { ...baseConfig, projectId: "proj-a" },
    fetchImpl: unreachableFetch,
  });
  const unreachableHandoff = await unreachableRt.getHandoff({ taskId: "task:1", sessionId: "sess-dsh" });
  assert.equal(unreachableHandoff.ok, false);
  assert.equal(unreachableHandoff.reason, "unavailable");
});

test("dsh scoped session recovers after handshakeRetryMs when bridge advertises capabilities.scopes", async () => {
  let clock = 1000;
  let upgraded = false;
  const fetchImpl = fakeFetch({
    "/health": () => ({
      payload: {
        ok: true,
        bridge_protocol_version: REQUIRED_PROTOCOL,
        capabilities: upgraded
          ? { events: "v1", prefetch: "v1", scopes: "v1", task_handoff: "v1" }
          : { events: "v1", prefetch: "v1", task_handoff: "v1" },
      },
    }),
    "/events": { payload: { ok: true, status: "accepted" } },
    "/prefetch": { payload: { ok: true, block: "RECOVERED-DSH-BLOCK" } },
    "/handoff": { payload: { ok: true, handoff: { task_id: "task:9", project_id: "proj-a" }, block: "HANDOFF" } },
  });
  const warnings = [];
  const rt = createMemoryRuntime({
    config: {
      mode: "external",
      bridgeUrl: "http://127.0.0.1:9",
      timeoutMs: 500,
      memoryBudgetChars: 8000,
      capture: true,
      recall: true,
      projectId: "proj-a",
      agentId: "dsh-1",
    },
    fetchImpl,
    handshakeRetryMs: 5000,
    now: () => clock,
    warn: (m) => warnings.push(m),
  });

  await rt.onSessionEvent({ id: "sess-dsh" }, userEvent("u1", "first turn"));
  await rt.whenIdle();
  assert.equal(rt.status(), "unavailable (scopes-unsupported)");
  assert.equal(rt.seen.size, 0);
  assert.equal(warnings.length, 1);

  // Within backoff window: still gated, no extra /health probe.
  clock += 2000;
  const gatedHandoff = await rt.getHandoff({ taskId: "task:9", sessionId: "sess-dsh" });
  assert.equal(gatedHandoff.reason, "scopes-unsupported");
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/health").length, 1);

  // Bridge is upgraded and retry backoff expires.
  upgraded = true;
  clock += 3000;
  await rt.onSessionEvent({ id: "sess-dsh" }, userEvent("u1", "first turn"));
  await rt.whenIdle();
  const decision = await rt.onPreStep(preStep("sess-dsh", "hello", 2), async () => ({
    kind: "enter",
    messages: [{ id: "u2", role: "user", content: "hello", source: { kind: "user" } }],
  }));
  const handoff = await rt.getHandoff({ taskId: "task:9", sessionId: "sess-dsh" });

  assert.equal(rt.seen.has("sess-dsh::u1"), true);
  assert.equal(decision.messages.length, 2);
  assert.equal(handoff.ok, true);
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/events").length, 1);
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/prefetch").length, 1);
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/handoff").length, 1);
  assert.equal(rt.status().startsWith("active (backend ready"), true);
  assert.equal(warnings.length, 1);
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
