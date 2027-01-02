// B01 bridge client for the DSH adapter.
// Delegates B01.1 HTTP transport, event status classification, and canonical
// anti-echo envelope formatting to the shared zero-dependency bridge core.
export const HOST_ID = "dsh";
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
} from "../../bridge-core/src/index.js";
