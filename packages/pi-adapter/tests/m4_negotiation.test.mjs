import { test } from "node:test";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import hippocampusExtension from "../src/index.js";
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
    config: { mode: "external", bridgeUrl: "http://127.0.0.1:9", timeoutMs: 500, memoryBudgetChars: 8000 },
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

function fakeChild({ ready } = {}) {
  const child = new EventEmitter();
  child.stdout = new EventEmitter();
  child.stdout.resume = () => {};
  child.stderr = new EventEmitter();
  child.stderr.resume = () => {};
  child.killed = false;
  child.exitCode = null;
  child.kill = () => {
    if (child.exitCode !== null) return false;
    child.killed = true;
    setImmediate(() => {
      if (child.exitCode !== null) return;
      child.exitCode = 0;
      child.emit("exit", 0, null);
    });
    return true;
  };
  if (ready) setImmediate(() => child.stdout.emit("data", `${JSON.stringify(ready)}\n`));
  return child;
}

test("pi gates scoped sessions during handshake when capabilities.scopes is absent", async () => {
  const baseConfig = {
    mode: "external",
    bridgeUrl: "http://127.0.0.1:9",
    timeoutMs: 500,
    memoryBudgetChars: 8000,
  };
  const entries = [
    {
      type: "message",
      id: "u1",
      parentId: null,
      timestamp: "2026-10-02T01:00:00.000Z",
      message: { role: "user", content: "private turn", timestamp: 1 },
    },
  ];
  for (const scopeOverride of [{ projectId: "proj-a" }, { agentId: "pi-1" }]) {
    const fetchImpl = fakeFetch({
      "/health": { payload: { ok: true, bridge_protocol_version: REQUIRED_PROTOCOL, capabilities: { events: "v1", prefetch: "v1", task_handoff: "v1" } } },
      "/events": { payload: { ok: true, status: "accepted" } },
      "/prefetch": { payload: { ok: true, block: "SHOULD-NOT-BE-FETCHED" } },
      "/handoff": { payload: { ok: true, handoff: { task_id: "task:1" }, block: "SHOULD-NOT-BE-READ" } },
      "/tool": { payload: { ok: true, result: JSON.stringify({ success: true, content: "SHOULD-NOT-BE-READ" }) } },
    });
    const warnings = [];
    const adapter = new MemoryAdapter({
      config: { ...baseConfig, ...scopeOverride },
      fetchImpl,
      warn: (m) => warnings.push(m),
    });

    await adapter.drain(ctxFor(entries));

    adapter.recallArmed = true;
    const msg1 = await adapter.onBeforeAgentStart({ prompt: "hello" }, ctxFor(entries));
    assert.equal(msg1, undefined);
    assert.equal(adapter.lastRecallDiagnostics, null);

    adapter.recallArmed = true;
    const msg2 = await adapter.onBeforeAgentStart({ prompt: "again" }, ctxFor(entries));
    assert.equal(msg2, undefined);

    const handoff = await adapter.getHandoff({ taskId: "task:1", sessionId: "sess-pi" });
    assert.equal(handoff.ok, false);
    assert.equal(handoff.reason, "scopes-unsupported");

    const source = await adapter.readSource("qa_1");
    assert.equal(source.ok, false);
    assert.equal(source.reason, "scopes-unsupported");

    assert.equal(fetchImpl.calls.filter((c) => c.path === "/events").length, 0);
    assert.equal(fetchImpl.calls.filter((c) => c.path === "/prefetch").length, 0);
    assert.equal(fetchImpl.calls.filter((c) => c.path === "/handoff").length, 0);
    assert.equal(fetchImpl.calls.filter((c) => c.path === "/tool").length, 0);
    assert.equal(adapter.seen.size, 0);
    assert.equal(adapter.cursors.size, 0);
    assert.equal(adapter.status(), "unavailable (scopes-unsupported)");
    assert.equal(warnings.length, 1);
    assert.doesNotMatch(warnings[0], /proj-a|pi-1|127\.0\.0\.1|http:\/\//);
  }

  // Unreachable bridge still returns reason: "unavailable" from getHandoff and readSource.
  const unreachableAdapter = new MemoryAdapter({
    config: { ...baseConfig, projectId: "proj-a" },
    fetchImpl: async () => { throw new Error("ECONNREFUSED"); },
  });
  assert.equal((await unreachableAdapter.getHandoff({ taskId: "task:1", sessionId: "sess-pi" })).reason, "unavailable");
  assert.equal((await unreachableAdapter.readSource("qa_1")).reason, "unavailable");
});

test("pi scoped owned mode closes spawned child process when bridge omits capabilities.scopes", async () => {
  const child = fakeChild({
    ready: { event: "ready", service: "v3core-serve", host: "127.0.0.1", port: 51888, pid: 4242, profile: "test" },
  });
  const fetchImpl = fakeFetch({
    "/health": { payload: { ok: true, bridge_protocol_version: REQUIRED_PROTOCOL, capabilities: { events: "v1", prefetch: "v1" } } },
    "/events": { payload: { ok: true, status: "accepted" } },
  });
  const warnings = [];
  const adapter = new MemoryAdapter({
    config: {
      mode: "owned",
      pythonExecutable: "/abs/python",
      coreConfig: "/abs/cfg.yaml",
      profile: "test",
      timeoutMs: 500,
      memoryBudgetChars: 8000,
      projectId: "proj-owned",
    },
    spawnImpl: () => child,
    fetchImpl,
    warn: (m) => warnings.push(m),
  });

  await adapter.drain(ctxFor([{
    type: "message",
    id: "u1",
    parentId: null,
    timestamp: "2026-10-02T01:00:00.000Z",
    message: { role: "user", content: "hello", timestamp: 1 },
  }]));

  assert.equal(child.killed, true);
  assert.equal(adapter.owned, null);
  assert.equal(adapter.client, null);
  assert.equal(adapter.status(), "unavailable (scopes-unsupported)");
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/events").length, 0);
  assert.equal(warnings.length, 1);
  assert.doesNotMatch(warnings[0], /proj-owned|\/abs\/|127\.0\.0\.1|http:\/\//);
});

test("pi scoped session recovers after handshakeRetryMs when bridge advertises capabilities.scopes", async () => {
  let clock = 1000;
  let upgraded = false;
  const entries = [
    {
      type: "message",
      id: "u1",
      parentId: null,
      timestamp: "2026-10-02T01:00:00.000Z",
      message: { role: "user", content: "hello", timestamp: 1 },
    },
  ];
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
    "/prefetch": { payload: { ok: true, block: "RECOVERED-PI-BLOCK" } },
    "/handoff": { payload: { ok: true, handoff: { task_id: "task:7", project_id: "proj-a" }, block: "HANDOFF" } },
    "/tool": { payload: { ok: true, result: JSON.stringify({ success: true, content: "src" }) } },
  });
  const warnings = [];
  const adapter = new MemoryAdapter({
    config: {
      mode: "external",
      bridgeUrl: "http://127.0.0.1:9",
      timeoutMs: 500,
      memoryBudgetChars: 8000,
      projectId: "proj-a",
      agentId: "pi-1",
    },
    fetchImpl,
    handshakeRetryMs: 5000,
    now: () => clock,
    warn: (m) => warnings.push(m),
  });

  await adapter.drain(ctxFor(entries));
  assert.equal(adapter.status(), "unavailable (scopes-unsupported)");
  assert.equal(adapter.seen.size, 0);
  assert.equal(adapter.cursors.size, 0);
  assert.equal(warnings.length, 1);

  // Within backoff window: fast-fails without re-probing /health.
  clock += 2000;
  assert.equal((await adapter.readSource("qa_1")).reason, "scopes-unsupported");
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/health").length, 1);

  // After backoff expires and bridge advertises scopes: all scoped operations resume.
  upgraded = true;
  clock += 3000;
  adapter.recallArmed = true;
  const msg = await adapter.onBeforeAgentStart({ prompt: "hello" }, ctxFor(entries));
  const handoff = await adapter.getHandoff({ taskId: "task:7", sessionId: "sess-pi" });
  const source = await adapter.readSource("qa_1");

  assert.equal(adapter.seen.has("sess-pi::u1"), true);
  assert.deepEqual(adapter.cursors.get("sess-pi"), { index: 1, lastId: "u1" });
  assert.ok(msg.message.content.includes("RECOVERED-PI-BLOCK"));
  assert.equal(handoff.ok, true);
  assert.equal(source.ok, true);
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/events").length, 1);
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/prefetch").length, 1);
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/handoff").length, 1);
  assert.equal(fetchImpl.calls.filter((c) => c.path === "/tool").length, 1);
  assert.equal(adapter.status().startsWith("active (backend ready"), true);
  assert.equal(warnings.length, 1);
});

test("pi /hippocampus source reports a generic warning when bridge omits capabilities.scopes", async () => {
  const dir = mkdtempSync(join(tmpdir(), "hippocampus-src-scope-"));
  const configPath = join(dir, "hippocampus.json");
  writeFileSync(configPath, JSON.stringify({
    enabled: true,
    mode: "external",
    bridgeUrl: "http://127.0.0.1:9",
    timeoutMs: 500,
    projectId: "proj-secret",
  }));
  const commands = {};
  const sentMessages = [];
  const pi = {
    on: () => {},
    registerCommand: (n, o) => { commands[n] = o; },
    sendMessage: (m) => { sentMessages.push(m); },
  };
  const notes = [];
  const ctx = {
    cwd: "/proj",
    ui: { notify: (msg, type) => notes.push([msg, type]) },
    sessionManager: { getSessionId: () => "sess-pi", getEntries: () => [] },
  };
  const previous = process.env.HIPPOCAMPUS_PI_CONFIG;
  const originalFetch = globalThis.fetch;
  const originalWarn = console.warn;
  process.env.HIPPOCAMPUS_PI_CONFIG = configPath;
  console.warn = () => {};
  try {
    globalThis.fetch = async (url) => {
      const path = String(url).replace(/^https?:\/\/[^/]+/, "");
      if (path === "/health") {
        return { status: 200, json: async () => ({ ok: true, bridge_protocol_version: REQUIRED_PROTOCOL, capabilities: { events: "v1", prefetch: "v1" } }) };
      }
      throw new Error(`unexpected fetch to ${path}`);
    };
    hippocampusExtension(pi);
    await commands.hippocampus.handler("source qa_42", ctx);
    assert.equal(sentMessages.length, 0);
    assert.equal(notes.length, 1);
    assert.equal(notes[0][1], "warning");
    assert.match(notes[0][0], /scoped/i);
    assert.doesNotMatch(notes[0][0], /proj-secret|127\.0\.0\.1|http:\/\//);
  } finally {
    console.warn = originalWarn;
    globalThis.fetch = originalFetch;
    if (previous === undefined) delete process.env.HIPPOCAMPUS_PI_CONFIG;
    else process.env.HIPPOCAMPUS_PI_CONFIG = previous;
  }
});

test("pi unifies project_id and agent_id across capture, prefetch, handoff, and readSource", async () => {
  const entries = [
    {
      type: "message",
      id: "u1",
      parentId: null,
      timestamp: "2026-10-02T01:00:00.000Z",
      message: { role: "user", content: "hello", timestamp: 1 },
    },
  ];
  const fullCaps = {
    events: "v1",
    prefetch: "v1",
    scopes: "v1",
    prefetch_diagnostics: "v1",
    task_handoff: "v1",
  };
  const makeRoutes = () => ({
    "/health": { payload: { ok: true, bridge_protocol_version: REQUIRED_PROTOCOL, capabilities: fullCaps } },
    "/events": { payload: { ok: true, status: "accepted" } },
    "/prefetch": { payload: { ok: true, block: "RECALL-BLOCK" } },
    "/handoff": { payload: { ok: true, handoff: { task_id: "task:1" }, block: "HANDOFF" } },
    "/tool": { payload: { ok: true, result: JSON.stringify({ success: true, content: "src" }) } },
  });

  // Case 1: configured projectId + agentId override ctx.cwd everywhere.
  const fetchScoped = fakeFetch(makeRoutes());
  const scoped = new MemoryAdapter({
    config: {
      mode: "external",
      bridgeUrl: "http://127.0.0.1:9",
      timeoutMs: 500,
      memoryBudgetChars: 8000,
      projectId: "proj-unified",
      agentId: "pi-unified",
    },
    fetchImpl: fetchScoped,
  });
  scoped.recallArmed = true;
  await scoped.onBeforeAgentStart({ prompt: "hello" }, ctxFor(entries, "sess-u"));
  await scoped.getHandoff({ taskId: "task:1", sessionId: "sess-u" });
  await scoped.readSource("qa_1");

  const scopedEvent = fetchScoped.calls.find((c) => c.path === "/events").body;
  const scopedPrefetch = fetchScoped.calls.find((c) => c.path === "/prefetch").body;
  const scopedHandoffUrl = new URL(fetchScoped.calls.find((c) => c.path === "/handoff").url);
  const scopedToolArgs = fetchScoped.calls.find((c) => c.path === "/tool").body.args;

  assert.equal(scopedEvent.project_id, "proj-unified");
  assert.equal(scopedEvent.agent_id, "pi-unified");
  assert.equal(scopedPrefetch.project_id, "proj-unified");
  assert.equal(scopedPrefetch.agent_id, "pi-unified");
  assert.equal(scopedHandoffUrl.searchParams.get("project_id"), "proj-unified");
  assert.equal(scopedHandoffUrl.searchParams.get("agent_id"), "pi-unified");
  assert.equal(scopedToolArgs.project_id, "proj-unified");
  assert.equal(scopedToolArgs.agent_id, "pi-unified");

  // Case 2: unconfigured projectId + agentId stay unscoped everywhere (no ctx.cwd write-only fallback).
  const fetchUnscoped = fakeFetch(makeRoutes());
  const unscoped = new MemoryAdapter({
    config: {
      mode: "external",
      bridgeUrl: "http://127.0.0.1:9",
      timeoutMs: 500,
      memoryBudgetChars: 8000,
    },
    fetchImpl: fetchUnscoped,
  });
  unscoped.recallArmed = true;
  await unscoped.onBeforeAgentStart({ prompt: "hello" }, ctxFor(entries, "sess-u2"));
  await unscoped.getHandoff({ taskId: "task:1", sessionId: "sess-u2" });
  await unscoped.readSource("qa_1");

  const unscopedEvent = fetchUnscoped.calls.find((c) => c.path === "/events").body;
  const unscopedPrefetch = fetchUnscoped.calls.find((c) => c.path === "/prefetch").body;
  const unscopedHandoffUrl = new URL(fetchUnscoped.calls.find((c) => c.path === "/handoff").url);
  const unscopedToolArgs = fetchUnscoped.calls.find((c) => c.path === "/tool").body.args;

  assert.equal(unscopedEvent.project_id, undefined);
  assert.equal(unscopedEvent.agent_id, undefined);
  assert.equal(unscopedPrefetch.project_id, undefined);
  assert.equal(unscopedPrefetch.agent_id, undefined);
  assert.equal(unscopedHandoffUrl.searchParams.get("project_id"), null);
  assert.equal(unscopedHandoffUrl.searchParams.get("agent_id"), null);
  assert.equal(unscopedToolArgs.project_id, undefined);
  assert.equal(unscopedToolArgs.agent_id, undefined);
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

test("pi retains abstention and temporal freshness fields in lastRecallDiagnostics and details.diagnostics", async () => {
  let turn = 0;
  const fetchImpl = fakeFetch({
    "/health": {
      payload: {
        ok: true,
        bridge_protocol_version: REQUIRED_PROTOCOL,
        capabilities: { events: "v1", prefetch: "v1", scopes: "v1", prefetch_diagnostics: "v1" },
      },
    },
    "/prefetch": () => {
      turn += 1;
      if (turn === 1) {
        return {
          payload: {
            ok: true,
            block: "",
            references: [],
            diagnostics: {
              protocol_version: REQUIRED_PROTOCOL,
              scope_bound: false,
              project_id: "",
              agent_id: "",
              block_chars: 0,
              hit_count: 0,
              empty_reason: "confidence_abstained",
              abstention: { enabled: true, dropped_count: 2, surviving_count: 0, abstained: true, rerank_ran: true },
              temporal_mode: "latest",
            },
          },
        };
      }
      return {
        payload: {
          ok: true,
          block: "Service runs on pg16",
          references: [{
            sourceId: "topic_1",
            kind: "topic",
            label: "Deployment Status",
            temporal_intent: "latest",
            active_claims: [{ claim_id: "c1", claim_text: "Service runs on pg16" }],
            superseded_claims: [{ claim_id: "c0", claim_text: "Service runs on pg14" }],
          }],
          diagnostics: {
            protocol_version: REQUIRED_PROTOCOL,
            scope_bound: false,
            project_id: "",
            agent_id: "",
            block_chars: 20,
            hit_count: 1,
            empty_reason: "",
            abstention: { enabled: true, dropped_count: 0, surviving_count: 1, abstained: false, rerank_ran: false },
            temporal_mode: "latest",
          },
        },
      };
    },
  });
  const adapter = new MemoryAdapter({
    config: { mode: "external", bridgeUrl: "http://127.0.0.1:9", timeoutMs: 500, memoryBudgetChars: 8000 },
    fetchImpl,
  });

  // Turn 1: abstained empty recall populates lastRecallDiagnostics and injects nothing
  adapter.recallArmed = true;
  const msg1 = await adapter.onBeforeAgentStart({ prompt: "latest status?" }, ctxFor());
  assert.equal(msg1, undefined);
  assert.equal(adapter.lastRecallDiagnostics.empty_reason, "confidence_abstained");
  assert.equal(adapter.lastRecallDiagnostics.abstention.abstained, true);
  assert.equal(adapter.lastRecallDiagnostics.temporal_mode, "latest");

  // Turn 2: non-empty recall propagates diagnostics into both lastRecallDiagnostics and details.diagnostics
  adapter.recallArmed = true;
  const msg2 = await adapter.onBeforeAgentStart({ prompt: "latest deployment?" }, ctxFor());
  assert.ok(msg2?.message?.content.includes("Service runs on pg16"));
  assert.equal(adapter.lastRecallDiagnostics.hit_count, 1);
  assert.equal(adapter.lastRecallDiagnostics.temporal_mode, "latest");
  assert.equal(adapter.lastRecallDiagnostics.abstention.abstained, false);
  assert.deepEqual(msg2.message.details.diagnostics, adapter.lastRecallDiagnostics);
});

