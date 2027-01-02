// LIVE PG16 smoke test for @hippocampus-memory/dsh against a real v3core.serve HTTP bridge.
// Runs in CI (`isolated-pg-topic-v2`) with HIPPOCAMPUS_CI_PG_DSN set.
// Keeps `tests/plugin.test.mjs` fast, unit-only, and database-free.
import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash, randomUUID } from "node:crypto";
import { createServer } from "node:http";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { spawn, spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { apply } from "../src/index.js";
import { REQUIRED_PROTOCOL } from "../src/bridge.js";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "../../..");
const V3CORE_SRC = join(REPO_ROOT, "src", "v3-core", "src");
const PYTHON = process.env.V3CORE_PYTHON || "python3";
const PG_DSN = process.env.HIPPOCAMPUS_CI_PG_DSN || "";
const EMBED_DIM = 1024;

function parsePgDsn(dsn) {
  const trimmed = String(dsn || "").trim();
  if (!trimmed) {
    throw new Error("HIPPOCAMPUS_CI_PG_DSN must be set to run live PG16 adapter smoke tests");
  }
  if (trimmed.startsWith("postgresql://") || trimmed.startsWith("postgres://")) {
    const u = new URL(trimmed);
    return {
      host: u.hostname || "127.0.0.1",
      port: Number(u.port || 5432),
      database: u.pathname.replace(/^\//, ""),
      user: decodeURIComponent(u.username || ""),
      password: decodeURIComponent(u.password || ""),
    };
  }
  const parts = {};
  for (const token of trimmed.split(/\s+/)) {
    const eq = token.indexOf("=");
    if (eq > 0) parts[token.slice(0, eq)] = token.slice(eq + 1);
  }
  return {
    host: parts.host || "127.0.0.1",
    port: Number(parts.port || 5432),
    database: parts.dbname || parts.database || "",
    user: parts.user || "",
    password: parts.password || "",
  };
}

function deterministicEmbed(text, dim = EMBED_DIM) {
  const vec = new Float64Array(dim);
  const tokens = (String(text || "").toLowerCase().match(/[a-z0-9_]+|[\u4e00-\u9fff]/g)) || [];
  if (tokens.length === 0) {
    vec[0] = 1.0;
    return Array.from(vec);
  }
  for (const tok of tokens) {
    const digest = createHash("sha256").update(tok, "utf8").digest();
    for (let slot = 0; slot < 4; slot += 1) {
      const idx = digest.readUInt16BE(slot * 2) % dim;
      const sign = (digest[8 + slot] & 1) === 0 ? 1.0 : -1.0;
      vec[idx] += sign;
    }
  }
  let normSq = 0;
  for (let i = 0; i < dim; i += 1) normSq += vec[i] * vec[i];
  const norm = Math.sqrt(normSq);
  if (norm <= 1e-12) {
    vec[0] = 1.0;
    return Array.from(vec);
  }
  return Array.from(vec, (v) => v / norm);
}

async function startLocalEmbedServer() {
  const server = createServer((req, res) => {
    const chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      try {
        const body = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
        const inp = body.input ?? "";
        const items = Array.isArray(inp) ? inp : [inp];
        const data = items.map((item, i) => ({
          index: i,
          embedding: deterministicEmbed(String(item)),
        }));
        const payload = JSON.stringify({ data });
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end(payload);
      } catch (err) {
        res.writeHead(400, { "Content-Type": "application/json" });
        res.end(JSON.stringify({ error: String(err) }));
      }
    });
  });
  await new Promise((resolveListen) => server.listen(0, "127.0.0.1", resolveListen));
  const { port } = server.address();
  return {
    url: `http://127.0.0.1:${port}/v1/embeddings`,
    close: () => new Promise((resolveClose) => server.close(resolveClose)),
  };
}

async function startBridgeProcess(configPath) {
  const env = {
    ...process.env,
    PYTHONPATH: process.env.PYTHONPATH ? `${V3CORE_SRC}:${process.env.PYTHONPATH}` : V3CORE_SRC,
    V3CORE_CONFIG: configPath,
    V3CORE_PG_PASSWORD: "",
    OPENAI_API_KEY: "",
    V3_LLM_API_KEY: "",
  };
  const child = spawn(
    PYTHON,
    ["-u", "-m", "v3core", "serve", "--host", "127.0.0.1", "--port", "0", "--ready-json"],
    { env, stdio: ["ignore", "pipe", "pipe"] },
  );
  let stderr = "";
  child.stderr.on("data", (chunk) => { stderr += chunk.toString("utf8"); });

  const ready = await new Promise((resolveReady, rejectReady) => {
    let buf = "";
    const timer = setTimeout(() => {
      rejectReady(new Error(`v3core.serve did not become ready within 15s. stderr:\n${stderr}`));
    }, 15_000);
    child.stdout.on("data", (chunk) => {
      buf += chunk.toString("utf8");
      for (const line of buf.split(/\r?\n/)) {
        if (!line.trim().startsWith("{")) continue;
        try {
          const parsed = JSON.parse(line);
          if (parsed.event === "ready" && parsed.port) {
            clearTimeout(timer);
            resolveReady(parsed);
            return;
          }
        } catch {
          // ignore non-JSON log lines
        }
      }
    });
    child.on("exit", (code) => {
      clearTimeout(timer);
      rejectReady(new Error(`v3core.serve exited early (code=${code}). stderr:\n${stderr}`));
    });
  });

  child.stdout.resume();
  const stop = async () => {
    if (child.exitCode !== null) return;
    child.kill("SIGTERM");
    await new Promise((resolveExit) => {
      const killTimer = setTimeout(() => {
        if (child.exitCode === null) child.kill("SIGKILL");
        resolveExit();
      }, 5000);
      child.once("exit", () => {
        clearTimeout(killTimer);
        resolveExit();
      });
    });
  };

  return {
    baseUrl: `http://${ready.host || "127.0.0.1"}:${ready.port}`,
    ready,
    stop,
  };
}

function cleanupAndAssertZeroLeaks(dsn, sessionId) {
  const script = `
import sys, psycopg2
dsn, sid = sys.argv[1], sys.argv[2]
conn = psycopg2.connect(dsn)
try:
    with conn.cursor() as cur:
        cur.execute("SELECT id FROM public.qa_pairs WHERE session_id = %s", (sid,))
        qa_ids = [int(r[0]) for r in cur.fetchall()]
        if qa_ids:
            cur.execute("DELETE FROM public.topic_claim_evidence WHERE qa_id = ANY(%s)", (qa_ids,))
            cur.execute("DELETE FROM public.topic_entries WHERE source_qa_id = ANY(%s)", (qa_ids,))
            cur.execute("DELETE FROM public.qa_embedding_chunks WHERE qa_id = ANY(%s)", (qa_ids,))
            cur.execute("DELETE FROM public.qa_pairs WHERE id = ANY(%s)", (qa_ids,))
        cur.execute("DELETE FROM public.qa_pairs WHERE session_id = %s", (sid,))
        cur.execute("DELETE FROM public.conversation_stream WHERE session_id = %s", (sid,))
    conn.commit()
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM public.conversation_stream WHERE session_id = %s", (sid,))
        cs_left = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM public.qa_pairs WHERE session_id = %s", (sid,))
        qa_left = cur.fetchone()[0]
        assert cs_left == 0 and qa_left == 0, f"leaked rows: conversation_stream={cs_left}, qa_pairs={qa_left}"
finally:
    conn.close()
`;
  const proc = spawnSync(PYTHON, ["-c", script, dsn, sessionId], {
    encoding: "utf8",
    env: { ...process.env, PYTHONPATH: V3CORE_SRC },
  });
  assert.equal(proc.status, 0, `PG16 cleanup/audit failed:\n${proc.stderr || proc.stdout}`);
}

test("DSH adapter completes live /health, /events, and /prefetch round-trip against PG16-backed v3core.serve with zero leaked rows", async () => {
  const pg = parsePgDsn(PG_DSN);
  const workDir = mkdtempSync(join(tmpdir(), "dsh-pg16-smoke-"));
  const basePath = join(workDir, "core_base");
  const sessionId = `dsh_smoke_${randomUUID().slice(0, 12)}`;
  const marker = `dsh_pg16_marker_${randomUUID().slice(0, 8)}`;
  const factText = `${marker} uses postgres16_pgvector_bridge_smoke`;
  const embedServer = await startLocalEmbedServer();
  let bridge = null;

  try {
    const configPath = join(workDir, "v3core.yaml");
    writeFileSync(
      configPath,
      [
        `basePath: "${basePath}"`,
        "ingest_buffer:",
        "  flush_sec: 0.2",
        "storage:",
        "  pg:",
        `    host: "${pg.host}"`,
        `    port: ${pg.port}`,
        `    database: "${pg.database}"`,
        `    user: "${pg.user}"`,
        `    password: "${pg.password}"`,
        "  embed:",
        `    endpoint: "${embedServer.url}"`,
        '    model: "deterministic-local-smoke-1024"',
        `    dim: ${EMBED_DIM}`,
        "",
      ].join("\n"),
      "utf8",
    );

    bridge = await startBridgeProcess(configPath);
    assert.equal(bridge.ready.bridge_protocol_version, REQUIRED_PROTOCOL);

    // 1. Verify live /health directly
    const healthResp = await fetch(`${bridge.baseUrl}/health`);
    assert.equal(healthResp.status, 200);
    const healthJson = await healthResp.json();
    assert.equal(healthJson.ok, true);
    assert.equal(healthJson.bridge_protocol_version, REQUIRED_PROTOCOL);

    // 2. Wire real DSH plugin via apply(ctx, overlay) using real globalThis.fetch
    const handlers = new Map();
    const warnings = [];
    const ctx = {
      logger: {
        info() {},
        debug() {},
        warn(m) { warnings.push(String(m)); },
        error(m) { warnings.push(String(m)); },
      },
      on(event, handler) {
        handlers.set(event, handler);
        return () => handlers.delete(event);
      },
    };
    const overlay = {
      enabled: true,
      mode: "external",
      bridgeUrl: bridge.baseUrl,
      timeoutMs: 10_000,
      memoryBudgetChars: 8000,
      capture: true,
      recall: true,
    };
    const rt = apply(ctx, overlay);
    const onEvent = handlers.get("session/event");
    const onPreStep = handlers.get("agent/pre-step");
    assert.equal(typeof onEvent, "function");
    assert.equal(typeof onPreStep, "function");

    const t0 = Date.now();
    const session = { id: sessionId, header: {} };

    // Turn 1: user + assistant containing unique marker fact
    onEvent(session, { type: "turn/start", seq: 0, time: t0, data: { turn: 1 } });
    onEvent(session, {
      type: "user/message",
      seq: 1,
      time: t0 + 10,
      data: { id: `${sessionId}_u1`, role: "user", content: `Remember architecture decision: ${factText}`, source: { kind: "user" } },
    });
    onEvent(session, {
      type: "assistant/message",
      seq: 2,
      time: t0 + 20,
      data: {
        turn: 1,
        step: 1,
        stream: "chat",
        message: { id: `${sessionId}_a1`, role: "assistant", content: [{ type: "text", text: `Confirmed and stored: ${factText}` }] },
      },
    });
    // Turn 2: new user message triggers immediate pending QA flush for Turn 1
    onEvent(session, { type: "turn/start", seq: 3, time: t0 + 30, data: { turn: 2 } });
    onEvent(session, {
      type: "user/message",
      seq: 4,
      time: t0 + 40,
      data: { id: `${sessionId}_u2`, role: "user", content: `What engine does ${marker} use?`, source: { kind: "user" } },
    });
    await rt.whenIdle();
    assert.match(rt.status(), /^active \(/, `unexpected DSH runtime status: ${rt.status()} warnings=${warnings.join("; ")}`);

    // 3. Trigger live /prefetch via agent/pre-step (brief poll for LiveBuffer/QA visibility)
    const claimed = [{ id: "claimed-smoke", role: "user", content: `What engine does ${marker} use?`, source: { kind: "user" } }];
    let decision = null;
    for (let attempt = 0; attempt < 20; attempt += 1) {
      decision = await onPreStep(
        { sessionId, turn: 2, step: 1, messages: claimed, agent: { session: { id: sessionId, header: {} } } },
        async () => ({ kind: "enter", messages: claimed, startsRequestSeries: true }),
      );
      if (decision.messages.length === 2 && decision.messages[1].content?.[0]?.text?.includes(marker)) {
        break;
      }
      await new Promise((r) => setTimeout(r, 250));
    }

    assert.equal(decision.kind, "enter");
    assert.equal(decision.startsRequestSeries, true);
    assert.equal(decision.messages.length, 2, `expected recalled memory injection; warnings=${warnings.join("; ")}`);
    assert.equal(decision.messages[1].source.kind, "hippocampus");
    const injectedText = decision.messages[1].content[0].text;
    assert.ok(injectedText.includes(marker), `injected recall missing marker ${marker}: ${injectedText}`);
    assert.ok(injectedText.includes("postgres16_pgvector_bridge_smoke"), `injected recall missing fact: ${injectedText}`);
  } finally {
    if (bridge) await bridge.stop();
    await embedServer.close();
    cleanupAndAssertZeroLeaks(PG_DSN, sessionId);
    rmSync(workDir, { recursive: true, force: true });
  }
});
