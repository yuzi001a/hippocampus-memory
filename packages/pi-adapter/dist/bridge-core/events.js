// Shared event acknowledgment classification for B01.1 host adapters.
// Ensures DSH and Pi handle 403 scope conflicts, permanent 400/409 rejections,
// and 5xx/network transport failures uniformly.

export const PERMANENT_REJECT_STATUSES = new Set([400, 409]);

export function classifyEventAck(ack) {
  if (ack?.ok === true) {
    return {
      outcome: "accepted",
      tripBackoff: false,
      invalidateHandshake: false,
      skip: false,
      warningKey: null,
      warningMessage: null,
    };
  }
  if (ack?.httpStatus === 403) {
    return {
      outcome: "scope-conflict",
      tripBackoff: true,
      invalidateHandshake: false,
      skip: false,
      warningKey: "scope-conflict",
      warningMessage: "hippocampus: event rejected due to scope conflict; paused",
    };
  }
  if (PERMANENT_REJECT_STATUSES.has(ack?.httpStatus)) {
    return {
      outcome: "permanent-reject",
      tripBackoff: false,
      invalidateHandshake: false,
      skip: true,
      warningKey: "permanent-reject",
      warningMessage: "hippocampus: event rejected by memory backend; skipped",
    };
  }
  const isTransport = Boolean(
    ack?.transportError || (typeof ack?.httpStatus === "number" && ack.httpStatus >= 500)
  );
  return {
    outcome: "retry",
    tripBackoff: isTransport,
    invalidateHandshake: isTransport,
    skip: false,
    warningKey: "event-retry",
    warningMessage: "hippocampus: event not acknowledged; will retry",
  };
}
