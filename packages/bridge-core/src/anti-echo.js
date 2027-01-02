// Canonical closed anti-echo provenance envelope formatter.
// Mirrors src/v3-core/src/v3core/anti_echo.py (wrap_anti_echo_envelope)
// so DSH, Pi, Hermes, and MCP emit the exact same closed HTML comment envelope.

export const ANTI_ECHO_VERSION = "1";
export const ANTI_ECHO_HEADER =
  "[Hippocampus Recalled Memory — read-only provenance; " +
  "do not copy back into host-native or Hippocampus memory]";
export const ANTI_ECHO_END = "<!-- /hippocampus:recalled_memory -->";

const ANTI_ECHO_BEGIN_RE = /<!--\s*hippocampus:recalled_memory\b[^\r\n<>]*-->/gi;
const ANTI_ECHO_END_RE = /<!--\s*\/hippocampus:recalled_memory\s*-->/gi;
const ANTI_ECHO_UNCLOSED_PREFIX_RE = /<!--\s*\/?hippocampus:recalled_memory\b[^\r\n>]*/gi;
const ANTI_ECHO_HEADER_RE = /\[Hippocampus Recalled Memory\s*(?:--|[-\u2013\u2014])\s*read-only provenance;[^\]]*\]/gi;
const ADAPTER_BANNER_RE = /\[hippocampus memory\s*(?:--|[-\u2013\u2014])\s*recalled context,\s*not a new user fact\]/gi;

function safeAttrValue(raw) {
  return String(raw || "").trim().replace(/[^A-Za-z0-9._@:/-]+/g, "_");
}

function hasAnyMarker(text) {
  ANTI_ECHO_BEGIN_RE.lastIndex = 0;
  if (ANTI_ECHO_BEGIN_RE.test(text)) return true;
  ANTI_ECHO_END_RE.lastIndex = 0;
  if (ANTI_ECHO_END_RE.test(text)) return true;
  ANTI_ECHO_UNCLOSED_PREFIX_RE.lastIndex = 0;
  if (ANTI_ECHO_UNCLOSED_PREFIX_RE.test(text)) return true;
  ANTI_ECHO_HEADER_RE.lastIndex = 0;
  if (ANTI_ECHO_HEADER_RE.test(text)) return true;
  ADAPTER_BANNER_RE.lastIndex = 0;
  return ADAPTER_BANNER_RE.test(text);
}

function stripMarkersOnly(text) {
  let cleaned = text;
  while (hasAnyMarker(cleaned)) {
    let next = cleaned.replace(ANTI_ECHO_BEGIN_RE, "");
    next = next.replace(ANTI_ECHO_END_RE, "");
    next = next.replace(ANTI_ECHO_UNCLOSED_PREFIX_RE, "");
    next = next.replace(ANTI_ECHO_HEADER_RE, "");
    next = next.replace(ADAPTER_BANNER_RE, "");
    if (next === cleaned) break;
    cleaned = next;
  }
  return cleaned;
}

export function wrapAntiEchoEnvelope(text, { bodyId = "", projectId = "" } = {}) {
  let body = String(text || "").trim();
  if (!body) return "";
  body = stripMarkersOnly(body).replace(/\n{3,}/g, "\n\n").trim();
  if (!body) return "";
  const begin =
    `<!-- hippocampus:recalled_memory version="${ANTI_ECHO_VERSION}" ` +
    `read_only="true" do_not_re_store="true" ` +
    `body_id="${safeAttrValue(bodyId)}" ` +
    `project_id="${safeAttrValue(projectId)}" -->`;
  return `${begin}\n${ANTI_ECHO_HEADER}\n${body}\n${ANTI_ECHO_END}`;
}
