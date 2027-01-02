// Reproducible build: copy runtime sources and shared bridge-core modules into dist/.
// No bundler, no dependency install, no network — the same inputs always
// produce the same dist bytes, which is what npm run build must guarantee.
import { mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = dirname(dirname(fileURLToPath(import.meta.url)));
const srcDir = join(root, "src");
const bridgeCoreSrcDir = join(dirname(root), "bridge-core", "src");
const outDir = join(root, "dist");
const outBridgeCoreDir = join(outDir, "bridge-core");
const SOURCES = ["index.js", "adapter.js", "bridge.js"];
const BRIDGE_CORE_SOURCES = ["index.js", "client.js", "events.js", "anti-echo.js"];

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outBridgeCoreDir, { recursive: true });

const available = new Set(readdirSync(srcDir).filter((name) => statSync(join(srcDir, name)).isFile()));
for (const name of SOURCES) {
  if (!available.has(name)) throw new Error(`missing runtime source: src/${name}`);
  const content = readFileSync(join(srcDir, name), "utf8")
    .replaceAll('"../../bridge-core/src/', '"./bridge-core/')
    .replaceAll("'../../bridge-core/src/", "'./bridge-core/");
  writeFileSync(join(outDir, name), content, "utf8");
}

const availableCore = new Set(
  readdirSync(bridgeCoreSrcDir).filter((name) => statSync(join(bridgeCoreSrcDir, name)).isFile()),
);
for (const name of BRIDGE_CORE_SOURCES) {
  if (!availableCore.has(name)) throw new Error(`missing bridge-core source: packages/bridge-core/src/${name}`);
  const content = readFileSync(join(bridgeCoreSrcDir, name), "utf8");
  writeFileSync(join(outBridgeCoreDir, name), content, "utf8");
}

process.stdout.write(
  `built dist/: ${SOURCES.join(", ")}, bridge-core/${BRIDGE_CORE_SOURCES.join(", bridge-core/")}\n`,
);
