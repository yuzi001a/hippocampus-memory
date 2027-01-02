"""v3core.derived_invalidation — M03 deterministic invalidation of derived memory.

Scope (docs/M03-CORRECTION-PROPAGATION.md, docs/M03-DERIVED-LINEAGE-MAP.md):

  After an M01/M02 correction ``A -> B`` commits durably, anything the system
  DERIVED from A can keep being injected as if the user had never spoken. This
  module is the deterministic invalidation layer that closes exactly that gap:

      CORRECTION FIRST  →  INVALIDATION SECOND  →  REBUILD THIRD (not here)

  It is pure and bounded: no LLM, no embedding, no body-text matching, no
  vector similarity, no "closest" heuristics. Work is bounded by the resolved
  ``qa_pairs`` ids and the structurally linked derived rows.

SOURCE IDENTITY — TWO ENTRY POINTS, ONE IDENTITY
------------------------------------------------
An explicit memory carries a free-form ``provenance`` JSONB. M03 reads exactly
two keys from it and accepts two entry forms:

  ``source_conversation_stream_id``  a real ``public.conversation_stream.id``
                                     of a ``role='user'`` row
  ``source_qa_id``                   a real ``public.qa_pairs.id``

Accepting two entry points does **NOT** mean accepting two identities. The one
canonical internal identity is always ``qa_pairs.id``; both forms are
normalised to it before anything is matched, and the normalisation is never
allowed to enter ``invalidation_id`` (that id is computed from
``correction_id|derived_kind|derived_id`` only, so there is exactly one derived
identity per artifact).

Resolution rules (frozen contract):

  * ``conversation_stream_id``: read the row's real ``(role, host, session_id,
    event_id)``. Missing row, or ``role <> 'user'`` → ``SOURCE_NOT_MAPPED``.
    Build the two EXACT candidate strings from that identity and require
    EXACTLY ONE ``qa_pairs.source_id`` equality hit:

        ``qa_sync/<host>/<session_id>/<event_id>``     (live sync, __init__.py:4053)
        ``qa_import/<host>/<session_id>/<event_id>``   (I01 import, qa_pairing.py:97)

    0 hits → ``SOURCE_NOT_MAPPED``; >1 hit → ``SOURCE_AMBIGUOUS``; exactly 1 →
    that ``qa_pairs.id``.
  * ``qa_pairs_id``: must exist → else ``SOURCE_NOT_MAPPED``.
  * Both supplied: resolve each independently and require the SAME canonical
    ``qa_pairs.id``; a mismatch is ``SOURCE_IDENTITY_CONFLICT`` (refused — one
    side is never silently preferred).
  * Neither supplied → ``NO_SOURCE``.

Recorded, unresolved boundaries (reported truthfully, never worked around):

  * The legacy live form ``qa_sync/<session_id>/<turn>/<msg_id[:16]>`` needs
    ``q_turn``, which ``conversation_stream`` does not carry as a canonical
    truth, so such rows are ``SOURCE_NOT_MAPPED``. A turn is never inferred and
    a "nearest" QA is never picked.
  * I01 merges consecutive user messages into ONE question and only the FIRST
    user event becomes that QA's identity (qa_pairing.py:104-109), so a
    ``role='user'`` row does NOT guarantee a QA row exists. That is
    ``SOURCE_NOT_MAPPED`` — never "pick the most recent QA for this session".

FORBIDDEN RESOLUTION METHODS (must not appear in this module):
  text/body matching, timestamp proximity, "nearest QA in the session",
  approximate turn inference, embedding / cosine similarity guessing. Only
  structural equality on real ids/columns is allowed.

WHAT IS INVALIDATED
-------------------
  ``topic``          via ``topic_entries.source_qa_id`` (whole topic)
  ``observer_note``  via ``observation_notes.source_qa_range @> qa_id``
  ``yin_paragraph``  never — the table has no structural source column, so the
                     list stays empty instead of being guessed

INVALIDATION IS A SIDECAR FACT, NEVER AN EDIT
---------------------------------------------
``public.derived_memory_invalidations`` records one row per
``(correction_id, derived_kind, derived_id)``. The old artifact keeps its body
verbatim and stays readable by id / history / source trace; it only stops being
eligible for current automatic injection. No derived body is rewritten and
nothing is ever DELETEd. A deterministic ``invalidation_id`` plus the
``UNIQUE (correction_id, derived_kind, derived_id)`` constraint make propagation
idempotent: replaying it inserts ZERO new rows. A missing sidecar table is a
truthful ``MIGRATION_REQUIRED`` — never a silent fallback.

State: a correction with a live replacement leaves its dependents
``pending_rebuild`` (a rebuild toward B is pending); a withdrawal — or a chain
that now terminates with nothing current — leaves them ``stale`` with
``replacement_memory_id`` NULL — no replacement fact is ever invented. This
layer only INVALIDATES: it never runs a rebuild, so ``rebuilt`` is always 0 here
and a row reaches ``rebuilt`` only when the rebuild stage runs.

``state`` tracks the rebuild lifecycle ONLY — it never encodes admissibility.
Every sidecar row keeps its ``derived_id`` PERMANENTLY suppressed, so a row that
reaches ``rebuilt`` still never re-activates the old artifact: task book §31
freezes ``D2 allowed / D1 suppressed``, with ``replacement_derived_id`` pointing
at the admissible new artifact ``D2`` while the stale ``D1`` stays suppressed.

Receipt ``success`` is True for a completed propagation AND for a truthful
"nothing to do" outcome (``NO_LINEAGE``: no source, or no structurally linked
derived artifact). It is False only when the request is refused
(``SOURCE_NOT_MAPPED`` / ``SOURCE_AMBIGUOUS`` / ``SOURCE_IDENTITY_CONFLICT``) or
the propagation itself failed — in which case ``derived_propagation`` is
``pending`` and the correction stays durable.

Transaction ownership mirrors ``active_memory_store``: every sidecar write opens
and commits its OWN transaction on a leased connection (never inside an M02
correction transaction), and a ``pg`` that exposes ``open_side_connection`` but
yields no connection fails closed instead of borrowing a shared connection.
"""
from __future__ import annotations

import hashlib
import json
import logging
from contextlib import contextmanager
from typing import Any, Optional

from . import active_memory_store as _canonical

logger = logging.getLogger("v3core.derived_invalidation")

# ── derived kinds ─────────────────────────────────────────────────────────

DERIVED_KIND_TOPIC = "topic"
DERIVED_KIND_OBSERVER_NOTE = "observer_note"
DERIVED_KIND_YIN_PARAGRAPH = "yin_paragraph"
DERIVED_KINDS = (
    DERIVED_KIND_TOPIC,
    DERIVED_KIND_OBSERVER_NOTE,
    DERIVED_KIND_YIN_PARAGRAPH,
)

# ── invalidation states ───────────────────────────────────────────────────

STATE_STALE = "stale"
STATE_PENDING_REBUILD = "pending_rebuild"
STATE_REBUILT = "rebuilt"
STATE_UNRESOLVED = "unresolved"
STATES = (STATE_STALE, STATE_PENDING_REBUILD, STATE_REBUILT, STATE_UNRESOLVED)

# ── propagation outcome codes ─────────────────────────────────────────────

PROPAGATION_APPLIED = "PROPAGATION_APPLIED"
PROPAGATION_DEDUPLICATED = "PROPAGATION_DEDUPLICATED"
PROPAGATION_NO_LINEAGE = "PROPAGATION_NO_LINEAGE"
PROPAGATION_MIGRATION_REQUIRED = "MIGRATION_REQUIRED"
PROPAGATION_FAILED = "PROPAGATION_FAILED"

#: ``derived_propagation`` receipt values.
DERIVED_PROPAGATION_APPLIED = "applied"
DERIVED_PROPAGATION_DEDUPLICATED = "deduplicated"
DERIVED_PROPAGATION_PENDING = "pending"
DERIVED_PROPAGATION_NONE = "none"

# ── source-resolution codes (frozen contract) ─────────────────────────────

RESOLVE_OK = "OK"
NO_SOURCE = "NO_SOURCE"
SOURCE_NOT_MAPPED = "SOURCE_NOT_MAPPED"
SOURCE_AMBIGUOUS = "SOURCE_AMBIGUOUS"
SOURCE_IDENTITY_CONFLICT = "SOURCE_IDENTITY_CONFLICT"
SOURCE_CODES = (
    RESOLVE_OK,
    NO_SOURCE,
    SOURCE_NOT_MAPPED,
    SOURCE_AMBIGUOUS,
    SOURCE_IDENTITY_CONFLICT,
)

INPUT_SOURCE_KIND_CONVERSATION_STREAM = "conversation_stream"
INPUT_SOURCE_KIND_QA_PAIRS = "qa_pairs"

PROV_KEY_CONVERSATION_STREAM_ID = "source_conversation_stream_id"
PROV_KEY_QA_ID = "source_qa_id"

# ── table / column surface ────────────────────────────────────────────────

_INVALIDATION_TABLE = "public.derived_memory_invalidations"
_RELATION_TABLE = "public.memory_relations"
_EXPLICIT_MEMORIES_TABLE = "public.explicit_memories"
_STREAM_TABLE = "public.conversation_stream"
_QA_TABLE = "public.qa_pairs"
_TOPIC_ENTRIES_TABLE = "public.topic_entries"
_TOPIC_CLAIM_EVIDENCE_TABLE = "public.topic_claim_evidence"

#: Bound on the rebuild-replacement chain walk in :func:`_discover`.
_REPLACEMENT_CHAIN_MAX_HOPS = 16
_OBSERVATION_TABLE = "public.observation_notes"
_TOPICS_TABLE = "public.topics"
_YIN_TABLE = "public.yin_paragraphs"

_INVALIDATION_COLUMNS = (
    "invalidation_id", "correction_id", "relation_id", "derived_kind",
    "derived_id", "source_memory_id", "replacement_memory_id", "state",
    "reason", "canonical_qa_id", "input_source_kind", "input_source_id",
    "created_at", "resolved_at", "replacement_derived_id",
)
#: The columns bound by the INSERT (the rest keep their SQL defaults / NULL).
_INVALIDATION_INSERT_COLUMNS = _INVALIDATION_COLUMNS[:12]

# The two exact canonical source_id templates. Both are built from the SAME
# real (host, session_id, event_id) tuple read out of conversation_stream.
_QA_SYNC_PREFIX = "qa_sync"
_QA_IMPORT_PREFIX = "qa_import"


class _MissingInvalidationTable(RuntimeError):
    """The sidecar table (or a required relation) is absent.

    Raised so a missing migration is never mistaken for "nothing to do".
    """


# ── public identity ───────────────────────────────────────────────────────


ARCHIVE_CORRECTION_PREFIX = "arc_"


def is_archive_correction_id(correction_id: Any) -> bool:
    """True when ``correction_id`` is a synthetic archive invalidation ID."""
    return isinstance(correction_id, str) and correction_id.strip().startswith(
        ARCHIVE_CORRECTION_PREFIX
    )


def archive_correction_id(memory_id: str) -> str:
    """``'arc_' + sha256('archive|{memory_id}')``.

    Deterministic synthetic ``correction_id`` for an explicit memory soft
    archive. Replaying archive propagation yields the same ``correction_id``
    and therefore the same ``invalidation_id`` per derived artifact.
    """
    return ARCHIVE_CORRECTION_PREFIX + hashlib.sha256(
        f"archive|{memory_id}".encode("utf-8")
    ).hexdigest()


def invalidation_id(correction_id: str, derived_kind: str, derived_id: str) -> str:
    """``'inv_' + sha256('{correction_id}|{derived_kind}|{derived_id}')``.

    Deterministic and recomputable. Source-identity normalisation is
    deliberately NOT part of the payload: one artifact has exactly one derived
    identity regardless of which entry form the caller used.
    """
    raw = f"{correction_id}|{derived_kind}|{derived_id}"
    return "inv_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ── lease / transaction plumbing (mirrors active_memory_store) ────────────


@contextmanager
def _lease(pg: Any):
    """One lease from the injected pg/pool, with canonical cleanup.

    Reuses ``active_memory_store._acquire_lease`` so the ``open_side_connection``
    fail-closed rule is identical: a store that exposes the seam but yields no
    connection raises instead of silently borrowing the shared connection.

    The single injected ``pg`` target is routed into the slot
    ``_acquire_lease`` expects (``_lease_slots``): a real ``PgPool`` must go to
    the ``pool`` slot, because its ``lease()`` yields a ``PgLease`` whose
    ``__enter__`` returns the lease itself — treating it as a DBAPI connection
    (the ``pg``-slot adapter path) makes every ``.cursor()`` raise and fails
    suppression OPEN.
    """
    lease = _canonical._acquire_lease(*_canonical._lease_slots(pg))
    try:
        yield lease.connection
    finally:
        try:
            _canonical._end_open_transaction(lease.connection)
        except Exception as exc:  # pragma: no cover - best-effort cleanup
            logger.warning("derived_invalidation 读租约事务清理失败: %r", exc)
        lease.close()


def _is_missing_table(exc: BaseException) -> bool:
    """True only for a genuinely absent relation / table."""
    if isinstance(exc, _MissingInvalidationTable):
        return True
    text = str(exc).lower()
    if "undefinedtable" in text or "undefined_table" in text:
        return True
    if "does not exist" in text and (
        "relation" in text or "derived_memory_invalidations" in text
    ):
        return True
    return False


def _classify_db_error(exc: BaseException) -> str:
    return (
        PROPAGATION_MIGRATION_REQUIRED if _is_missing_table(exc)
        else PROPAGATION_FAILED
    )


# ── provenance input ──────────────────────────────────────────────────────


def _as_provenance_dict(provenance: Any) -> dict:
    prov = provenance
    if isinstance(prov, str):
        try:
            prov = json.loads(prov)
        except ValueError:
            prov = {}
    if not isinstance(prov, dict):
        return {}
    return prov


def _prov_raw(prov: dict, key: str) -> Any:
    """The caller's literal value, or None when the key is absent / null.

    ``None`` means ABSENT. An explicitly empty string is a present, invalid
    value (refused, never normalised into a real row).
    """
    if key not in prov:
        return None
    value = prov[key]
    return None if value is None else value


def source_input_identity(provenance: Any) -> tuple[Optional[str], Optional[str]]:
    """``(input_source_kind, input_source_id)`` — the caller's verbatim input.

    ``input_source_id`` is the literal the caller stored, never repaired or
    renormalised. When both keys are present the stream form is recorded (it is
    the richer identity); the resolution still requires both to agree.
    """
    prov = _as_provenance_dict(provenance)
    raw_stream = _prov_raw(prov, PROV_KEY_CONVERSATION_STREAM_ID)
    raw_qa = _prov_raw(prov, PROV_KEY_QA_ID)
    if raw_stream is not None:
        return INPUT_SOURCE_KIND_CONVERSATION_STREAM, str(raw_stream)
    if raw_qa is not None:
        return INPUT_SOURCE_KIND_QA_PAIRS, str(raw_qa)
    return None, None


# ── source resolution ─────────────────────────────────────────────────────


def resolve_source_qa_ids(
    pg: Any, provenance: dict
) -> tuple[list[int], str]:
    """Normalise a memory's provenance to canonical ``qa_pairs.id`` values.

    Returns ``(qa_ids, status)`` with ``status`` one of ``OK`` / ``NO_SOURCE`` /
    ``SOURCE_NOT_MAPPED`` / ``SOURCE_AMBIGUOUS`` / ``SOURCE_IDENTITY_CONFLICT``.

    Only structural equality on real ids/columns is used. Text matching,
    timestamp proximity, "nearest QA in the session", approximate turn
    inference and embedding similarity are explicitly forbidden here.
    """
    prov = _as_provenance_dict(provenance)
    raw_stream = _prov_raw(prov, PROV_KEY_CONVERSATION_STREAM_ID)
    raw_qa = _prov_raw(prov, PROV_KEY_QA_ID)

    if raw_stream is None and raw_qa is None:
        return [], NO_SOURCE

    stream_ids: Optional[list[int]] = None
    qa_ids: Optional[list[int]] = None

    with _lease(pg) as conn:
        cur = conn.cursor()
        if raw_stream is not None:
            stream_ids, code = _resolve_stream_identity(cur, raw_stream)
            if code != RESOLVE_OK:
                return [], code
        if raw_qa is not None:
            qa_ids, code = _resolve_qa_identity(cur, raw_qa)
            if code != RESOLVE_OK:
                return [], code

    if stream_ids is not None and qa_ids is not None:
        if sorted(set(stream_ids)) != sorted(set(qa_ids)):
            # Two entry points, one identity: a disagreement is refused. One
            # side is never silently preferred over the other.
            return [], SOURCE_IDENTITY_CONFLICT
        return sorted(set(stream_ids)), RESOLVE_OK

    resolved = stream_ids if stream_ids is not None else qa_ids
    return sorted(set(resolved or [])), RESOLVE_OK


def _resolve_stream_identity(cur: Any, raw_stream: Any) -> tuple[list[int], str]:
    """One ``conversation_stream.id`` → exactly one canonical ``qa_pairs.id``."""
    if not _canonical._is_source_id_literal(raw_stream):
        return [], SOURCE_NOT_MAPPED
    cur.execute(
        f"SELECT role, host, session_id, event_id FROM {_STREAM_TABLE} "
        f"WHERE id = %s",
        (int(raw_stream),),
    )
    row = cur.fetchone()
    if row is None:
        return [], SOURCE_NOT_MAPPED
    role, host, session_id, event_id = row[0], row[1], row[2], row[3]
    if role != "user":
        return [], SOURCE_NOT_MAPPED

    candidates = _exact_source_candidates(host, session_id, event_id)
    if not candidates:
        # The legacy live form needs q_turn, which conversation_stream does not
        # carry as a canonical truth. Such rows are truthfully NOT MAPPED: a
        # turn is never inferred and a "nearest" QA is never selected.
        return [], SOURCE_NOT_MAPPED

    h = str(host or "").strip()
    s = str(session_id or "").strip()
    e = str(event_id or "").strip()
    try:
        cur.execute(
            f"SELECT id FROM {_QA_TABLE} "
            f"WHERE ((source_host IS NULL OR source_event_id IS NULL) AND source_id = ANY(%s)) "
            f"OR (source_host = %s AND session_id = %s AND source_event_id = %s)",
            (candidates, h, s, e),
        )
    except Exception as exc:
        msg = str(exc).lower()
        if getattr(exc, "pgcode", None) == "42703" or (
            ("source_host" in msg or "source_event_id" in msg)
            and "does not exist" in msg
        ):
            conn = getattr(cur, "connection", None)
            if (
                conn is not None
                and getattr(conn, "autocommit", None) is not True
                and callable(getattr(conn, "rollback", None))
            ):
                try:
                    conn.rollback()
                except Exception:
                    pass
            cur.execute(
                f"SELECT id FROM {_QA_TABLE} WHERE source_id = ANY(%s)",
                (candidates,),
            )
        else:
            raise
    hits = sorted({int(r[0]) for r in cur.fetchall() if r and r[0] is not None})
    if not hits:
        # role='user' does NOT guarantee a QA row: I01 merges consecutive user
        # messages into one question and only the FIRST user event becomes that
        # QA's identity. Absent → NOT MAPPED, never "the most recent QA".
        return [], SOURCE_NOT_MAPPED
    if len(hits) > 1:
        return [], SOURCE_AMBIGUOUS
    return [hits[0]], RESOLVE_OK


def _resolve_qa_identity(cur: Any, raw_qa: Any) -> tuple[list[int], str]:
    """One ``qa_pairs.id`` literal, validated against a real row."""
    if not _canonical._is_source_id_literal(raw_qa):
        return [], SOURCE_NOT_MAPPED
    cur.execute(f"SELECT 1 FROM {_QA_TABLE} WHERE id = %s", (int(raw_qa),))
    if cur.fetchone() is None:
        return [], SOURCE_NOT_MAPPED
    return [int(raw_qa)], RESOLVE_OK


def _exact_source_candidates(
    host: Any, session_id: Any, event_id: Any
) -> list[str]:
    """The two EXACT canonical source_id templates for one real identity tuple.

    Both are equality candidates — nothing is inferred or fuzzed. An
    incomplete identity yields no candidate (→ NOT MAPPED).
    """
    h = str(host or "").strip()
    s = str(session_id or "").strip()
    e = str(event_id or "").strip()
    if not (h and s and e):
        return []
    return [
        f"{_QA_SYNC_PREFIX}/{h}/{s}/{e}",
        f"{_QA_IMPORT_PREFIX}/{h}/{s}/{e}",
    ]


# ── discovery ─────────────────────────────────────────────────────────────


def _replacement_chain_tail(cur: Any, heads: Any, correction_id: Any = None) -> set:
    """Walk ``derived_id -> replacement_derived_id`` forward to each tail.

    A rebuild records ``replacement_derived_id = D2`` on D1's row. ``D2`` carries
    content derived from the same source, so a LATER correction must invalidate
    ``D2`` — the artifact currently in circulation — instead of re-invalidating
    the already superseded ``D1`` and letting ``D2`` keep being injected as the
    current conclusion.

    Hops recorded by ``correction_id`` itself are NOT followed: those are the
    replacements produced BY the correction being replayed, so following them
    would make a replay resolve differently from the first pass and stop being
    idempotent.

    Read-only and bounded (``_REPLACEMENT_CHAIN_MAX_HOPS``). An id with no
    replacement is its own tail, so a first correction resolves exactly as
    before.
    """
    tails: set = set()
    for head in heads:
        current = str(head)
        seen = {current}
        for _ in range(_REPLACEMENT_CHAIN_MAX_HOPS):
            sql = (
                f"SELECT replacement_derived_id FROM {_INVALIDATION_TABLE} "
                f"WHERE derived_kind = %s AND derived_id = %s "
                f"AND replacement_derived_id IS NOT NULL"
            )
            params: list = [DERIVED_KIND_TOPIC, current]
            if correction_id is not None:
                sql += " AND correction_id <> %s"
                params.append(correction_id)
            sql += " ORDER BY created_at DESC, invalidation_id DESC LIMIT 1"
            cur.execute(sql, tuple(params))
            row = cur.fetchone()
            nxt = str(row[0]) if row and row[0] is not None else None
            if not nxt or nxt in seen:
                break
            seen.add(nxt)
            current = nxt
        tails.add(current)
    return tails


def _discover(
    pg: Any,
    qa_ids: Any,
    correction_id: Any = None,
    source_memory_id: Optional[str] = None,
) -> tuple[dict, set]:
    """``(affected, covered_qa_ids)`` — structural discovery only.

    ``covered_qa_ids`` is the subset of resolved qa ids for which at least one
    derived artifact was found; it is what makes the ``unmapped`` count a
    runtime value rather than an estimate.

    When ``source_memory_id`` is provided, discovery also traverses rebuild
    lineage recorded in ``public.derived_memory_invalidations``
    (``replacement_memory_id = source_memory_id AND replacement_derived_id IS
    NOT NULL``) and resolves each discovered topic through
    :func:`_replacement_chain_tail`.
    """
    affected: dict[str, list[str]] = {kind: [] for kind in DERIVED_KINDS}
    covered: set[int] = set()
    ids: list[int] = []
    for value in (qa_ids or []):
        try:
            ids.append(int(value))
        except (TypeError, ValueError):
            continue
    ids = sorted(set(ids))
    src_mem = (
        source_memory_id.strip()
        if isinstance(source_memory_id, str) and source_memory_id.strip()
        else None
    )
    if not ids and not src_mem:
        return affected, covered

    with _lease(pg) as conn:
        cur = conn.cursor()
        topic_ids_raw: set[str] = set()
        if ids:
            cur.execute(
                f"SELECT DISTINCT topic_id FROM {_TOPIC_ENTRIES_TABLE} "
                f"WHERE source_qa_id = ANY(%s)",
                (ids,),
            )
            topic_ids_raw = {str(r[0]) for r in cur.fetchall() if r and r[0] is not None}
            cur.execute(
                f"SELECT DISTINCT source_qa_id FROM {_TOPIC_ENTRIES_TABLE} "
                f"WHERE source_qa_id = ANY(%s)",
                (ids,),
            )
            covered |= {int(r[0]) for r in cur.fetchall() if r and r[0] is not None}

            try:
                cur.execute(
                    f"SELECT DISTINCT topic_id, qa_id FROM {_TOPIC_CLAIM_EVIDENCE_TABLE} "
                    f"WHERE qa_id = ANY(%s::bigint[]) AND relation = %s",
                    (ids, "supports"),
                )
                for row in cur.fetchall():
                    if not row:
                        continue
                    if row[0] is not None:
                        topic_ids_raw.add(str(row[0]))
                    if len(row) > 1 and row[1] is not None:
                        covered.add(int(row[1]))
            except Exception as exc:
                if _is_missing_table(exc) or getattr(exc, "pgcode", None) == "42P01":
                    if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                else:
                    raise

        if src_mem is not None:
            sql = (
                f"SELECT DISTINCT replacement_derived_id "
                f"FROM {_INVALIDATION_TABLE} "
                f"WHERE derived_kind = %s "
                f"AND (replacement_memory_id = %s OR rebuilt_from_memory_id = %s) "
                f"AND replacement_derived_id IS NOT NULL"
            )
            params: list = [DERIVED_KIND_TOPIC, src_mem, src_mem]
            if correction_id is not None:
                sql += " AND correction_id <> %s"
                params.append(correction_id)
            try:
                cur.execute(sql, tuple(params))
                lineage_rows = cur.fetchall()
            except Exception as exc:
                if getattr(exc, "pgcode", None) == "42703" or (
                    "rebuilt_from_memory_id" in str(exc).lower()
                    and "does not exist" in str(exc).lower()
                ):
                    if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                    fallback_sql = (
                        f"SELECT DISTINCT replacement_derived_id "
                        f"FROM {_INVALIDATION_TABLE} "
                        f"WHERE derived_kind = %s "
                        f"AND replacement_memory_id = %s "
                        f"AND replacement_derived_id IS NOT NULL"
                    )
                    fallback_params: list = [DERIVED_KIND_TOPIC, src_mem]
                    if correction_id is not None:
                        fallback_sql += " AND correction_id <> %s"
                        fallback_params.append(correction_id)
                    cur.execute(fallback_sql, tuple(fallback_params))
                    lineage_rows = cur.fetchall()
                else:
                    raise
            for row in lineage_rows:
                if row and row[0] is not None:
                    topic_ids_raw.add(str(row[0]))

        affected[DERIVED_KIND_TOPIC] = sorted(
            _replacement_chain_tail(
                cur,
                topic_ids_raw,
                correction_id,
            )
        )

        notes: set[str] = set()
        for qa in ids:
            cur.execute(
                f"SELECT id FROM {_OBSERVATION_TABLE} "
                f"WHERE source_qa_range @> %s::bigint",
                (qa,),
            )
            found = [r[0] for r in cur.fetchall() if r and r[0] is not None]
            if found:
                covered.add(qa)
                notes |= {str(x) for x in found}
        affected[DERIVED_KIND_OBSERVER_NOTE] = sorted(notes)

    # yin_paragraphs has no structural source column: it is never guessed and
    # therefore always empty here.
    return affected, covered


def discover_affected(pg: Any, qa_ids: list[int]) -> dict[str, list[str]]:
    """``{'topic': [...], 'observer_note': [...], 'yin_paragraph': []}``."""
    affected, _covered = _discover(pg, qa_ids)
    return affected


# ── sidecar writes (own transaction) ──────────────────────────────────────


def _insert_invalidation_row(cur: Any, row: dict) -> bool:
    """Execute the single idempotent sidecar INSERT and return True if inserted."""
    cur.execute(
        f"""
        INSERT INTO {_INVALIDATION_TABLE}
            ({", ".join(_INVALIDATION_INSERT_COLUMNS)})
        VALUES
            (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (invalidation_id) DO NOTHING
        RETURNING invalidation_id
        """,
        (
            row["invalidation_id"], row["correction_id"],
            row["relation_id"], row["derived_kind"],
            row["derived_id"], row["source_memory_id"],
            row["replacement_memory_id"], row["state"],
            row["reason"], row["canonical_qa_id"],
            row["input_source_kind"], row["input_source_id"],
        ),
    )
    return cur.fetchone() is not None


def _write_invalidations(pg: Any, rows: list[dict]) -> tuple[int, int]:
    """Insert the invalidation rows in ONE own transaction.

    ``ON CONFLICT (invalidation_id) DO NOTHING`` plus the deterministic id make
    the write idempotent, so a replay inserts nothing. Returns
    ``(inserted, pending_rebuild_written)``.

    Transaction ownership mirrors ``active_memory_store.ActiveMemoryWriter``:
    when the leased connection arrives in autocommit mode it is taken out of it
    BEFORE the explicit BEGIN (a BEGIN under autocommit=True never commits and
    leaks a live transaction to the next lease), and the delivered baseline is
    restored before the lease is released.
    """
    lease = _canonical._acquire_lease(*_canonical._lease_slots(pg))
    conn = lease.connection
    took_txn_ownership = False
    inserted = 0
    pending = 0
    try:
        try:
            if getattr(conn, "autocommit", False) is True:
                conn.autocommit = False
                took_txn_ownership = True
            cur = conn.cursor()
            cur.execute("BEGIN")
            try:
                for row in rows:
                    if _insert_invalidation_row(cur, row):
                        inserted += 1
                        if row["state"] == STATE_PENDING_REBUILD:
                            pending += 1
                conn.commit()
            except Exception:
                try:
                    conn.rollback()
                except Exception as rollback_exc:  # pragma: no cover
                    logger.warning(
                        "derived_invalidation 侧车 rollback 失败: %r",
                        rollback_exc,
                    )
                raise
        finally:
            if took_txn_ownership:
                try:
                    conn.autocommit = True
                except Exception as restore_exc:  # pragma: no cover
                    logger.warning(
                        "恢复 autocommit 基线失败: %r", restore_exc,
                    )
            lease.close()
    except Exception as exc:
        if _is_missing_table(exc):
            raise _MissingInvalidationTable(str(exc)) from exc
        raise
    return inserted, pending


def _existing_invalidation_ids(pg: Any, ids: list[str]) -> set:
    if not ids:
        return set()
    with _lease(pg) as conn:
        cur = conn.cursor()
        cur.execute(
            f"SELECT invalidation_id FROM {_INVALIDATION_TABLE} "
            f"WHERE invalidation_id = ANY(%s)",
            (list(ids),),
        )
        return {str(r[0]) for r in cur.fetchall() if r and r[0] is not None}


def _read_correction_edge(pg: Any, correction_id: str) -> Optional[dict]:
    with _lease(pg) as conn:
        cur = conn.cursor()
        cur.execute(
            f"SELECT relation_id, relation_type, from_memory_id, to_memory_id, "
            f"correction_id FROM {_RELATION_TABLE} WHERE correction_id = %s",
            (correction_id,),
        )
        row = cur.fetchone()
    if row is None:
        return None
    return {
        "relation_id": row[0],
        "relation_type": row[1],
        "from_memory_id": row[2],
        "to_memory_id": row[3],
        "correction_id": row[4],
    }


# ── receipt ───────────────────────────────────────────────────────────────


def _empty_counts() -> dict:
    return {
        "mapped": 0, "invalidated": 0, "unmapped": 0,
        "pending_rebuild": 0, "rebuilt": 0,
    }


def _receipt(
    *,
    status: str,
    success: bool,
    correction_id: str,
    relation_id: Optional[str] = None,
    source_memory_id: Optional[str] = None,
    replacement_memory_id: Optional[str] = None,
    resolved_qa_ids: Optional[list] = None,
    canonical_qa_id: Optional[int] = None,
    input_source_kind: Optional[str] = None,
    input_source_id: Optional[str] = None,
    resolution_status: Optional[str] = None,
    counts: Optional[dict] = None,
    derived: Optional[dict] = None,
    derived_propagation: str = DERIVED_PROPAGATION_NONE,
    dry_run: bool = False,
    error: Optional[str] = None,
) -> dict:
    return {
        "status": status,
        "success": success,
        "correction_id": correction_id,
        "relation_id": relation_id,
        "source_memory_id": source_memory_id,
        "replacement_memory_id": replacement_memory_id,
        "resolved_qa_ids": list(resolved_qa_ids or []),
        "canonical_qa_id": canonical_qa_id,
        "input_source_kind": input_source_kind,
        "input_source_id": input_source_id,
        "resolution_status": resolution_status,
        "counts": counts if counts is not None else _empty_counts(),
        "derived": derived if derived is not None else {k: [] for k in DERIVED_KINDS},
        "derived_propagation": derived_propagation,
        "dry_run": bool(dry_run),
        "error": error,
    }


# ── propagation ───────────────────────────────────────────────────────────


def propagate_correction(
    pg: Any,
    *,
    correction_id: str,
    memory_id: Optional[str] = None,
    dry_run: bool = False,
) -> dict:
    """Deterministically invalidate the derived artifacts of one correction.

    Reads the committed M01 edge, resolves the source memory's provenance to
    canonical ``qa_pairs.id`` values, discovers structurally linked derived
    artifacts and writes the idempotent invalidation sidecar. The correction
    itself is never touched; a failure here leaves it durable and reports
    ``derived_propagation = pending``.

    Synthetic ``arc_``-prefixed archive IDs are delegated to
    :func:`propagate_archive_by_correction_id` so failed archive invalidations
    can be replayed through the same maintenance entry point.

    The source-resolution status (``SOURCE_NOT_MAPPED`` / ``SOURCE_AMBIGUOUS`` /
    ``SOURCE_IDENTITY_CONFLICT`` / ``NO_SOURCE``) is surfaced verbatim in both
    ``status`` (for the refusal codes) and ``resolution_status`` — it is never
    swallowed into a generic failure.
    """
    cid = correction_id if isinstance(correction_id, str) else ""
    if not cid.strip():
        return _receipt(
            status=PROPAGATION_FAILED, success=False, correction_id="",
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error="correction_id 必须为非空字符串",
        )
    cid_stripped = cid.strip()
    if is_archive_correction_id(cid_stripped):
        return propagate_archive_by_correction_id(
            pg,
            correction_id=cid_stripped,
            memory_id=memory_id,
            dry_run=dry_run,
        )

    # 1) the committed correction edge
    try:
        edge = _read_correction_edge(pg, cid)
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"读取 {_RELATION_TABLE} 失败: {format_safe_exception(exc)}",
        )
    if edge is None:
        return _receipt(
            status=PROPAGATION_NO_LINEAGE, success=True, correction_id=cid,
            derived_propagation=DERIVED_PROPAGATION_NONE, dry_run=dry_run,
            error=f"{cid} 没有对应的纠正关系；无可传播的血缘",
        )

    relation_id = edge["relation_id"]
    source_memory_id = edge["from_memory_id"]

    # 2) the source memory's provenance, through the canonical read path
    try:
        reader = _canonical.ActiveMemoryReader(*_canonical._lease_slots(pg))
        record = reader.get_by_memory_id(source_memory_id)
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            relation_id=relation_id, source_memory_id=source_memory_id,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"读取 {source_memory_id} 的 provenance 失败: {format_safe_exception(exc)}",
        )
    if record is None:
        return _receipt(
            status=PROPAGATION_FAILED, success=False, correction_id=cid,
            relation_id=relation_id, source_memory_id=source_memory_id,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"源记忆 {source_memory_id} 不存在",
        )
    provenance = record.get("provenance") or {}
    input_kind, input_id = source_input_identity(provenance)

    # 3) resolve the source reference (status surfaced verbatim)
    try:
        qa_ids, resolution = resolve_source_qa_ids(pg, provenance)
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            relation_id=relation_id, source_memory_id=source_memory_id,
            input_source_kind=input_kind, input_source_id=input_id,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"解析 source reference 失败: {format_safe_exception(exc)}",
        )

    if resolution not in (RESOLVE_OK, NO_SOURCE):
        return _receipt(
            status=resolution, success=False, correction_id=cid,
            relation_id=relation_id, source_memory_id=source_memory_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"source reference 解析失败: {resolution}",
        )

    canonical_qa_id = qa_ids[0] if len(qa_ids) == 1 else None

    # 4) structural discovery (including rebuild lineage when resolution is NO_SOURCE)
    try:
        affected, covered = _discover(
            pg, qa_ids, cid, source_memory_id=source_memory_id,
        )
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            relation_id=relation_id, source_memory_id=source_memory_id,
            resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"发现受影响派生失败: {format_safe_exception(exc)}",
        )

    if resolution == NO_SOURCE and not any(affected.values()):
        return _receipt(
            status=PROPAGATION_NO_LINEAGE, success=True, correction_id=cid,
            relation_id=relation_id, source_memory_id=source_memory_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution,
            derived_propagation=DERIVED_PROPAGATION_NONE, dry_run=dry_run,
            error=None,
        )

    # 5) the CURRENT successor, resolved through the canonical chain walk
    #    (ActiveMemoryReader.read_version → read_chain). A→B→C resolves to C.
    try:
        version = reader.read_version(source_memory_id, mode="current")
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            relation_id=relation_id, source_memory_id=source_memory_id,
            resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"读取 {source_memory_id} 的当前版本失败: {format_safe_exception(exc)}",
        )
    if not version.get("success"):
        return _receipt(
            status=PROPAGATION_FAILED, success=False, correction_id=cid,
            relation_id=relation_id, source_memory_id=source_memory_id,
            resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"读取 {source_memory_id} 的当前版本失败: {version.get('error')}",
        )
    replacement_memory_id = version.get("resolved_memory_id")

    # A live replacement means "rebuild toward B is still pending"; nothing
    # current (a withdrawal, or a chain that now terminates withdrawn) means
    # the dependents are simply stale — no replacement fact is invented.
    state = (
        STATE_PENDING_REBUILD if replacement_memory_id is not None
        else STATE_STALE
    )
    rows = _build_invalidation_rows(
        correction_id=cid,
        relation_id=relation_id,
        source_memory_id=source_memory_id,
        replacement_memory_id=replacement_memory_id,
        state=state,
        reason=edge.get("relation_type"),
        canonical_qa_id=canonical_qa_id,
        input_source_kind=input_kind,
        input_source_id=input_id,
        affected=affected,
    )
    unmapped = len([q for q in qa_ids if q not in covered])

    if not rows:
        counts = _empty_counts()
        counts["unmapped"] = unmapped
        return _receipt(
            status=PROPAGATION_NO_LINEAGE, success=True, correction_id=cid,
            relation_id=relation_id, source_memory_id=source_memory_id,
            replacement_memory_id=replacement_memory_id,
            resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution, counts=counts, derived=affected,
            derived_propagation=DERIVED_PROPAGATION_NONE, dry_run=dry_run,
            error=None,
        )

    if dry_run:
        try:
            existing = _existing_invalidation_ids(
                pg, [r["invalidation_id"] for r in rows]
            )
        except Exception as exc:
            from .reliability.redaction import format_safe_exception

            return _receipt(
                status=_classify_db_error(exc), success=False, correction_id=cid,
                relation_id=relation_id, source_memory_id=source_memory_id,
                replacement_memory_id=replacement_memory_id,
                resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
                input_source_kind=input_kind, input_source_id=input_id,
                resolution_status=resolution,
                derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=True,
                error=f"dry-run 读取侧车失败: {format_safe_exception(exc)}",
            )
        would = len(rows) - len(existing)
        counts = {
            "mapped": len(rows), "invalidated": 0, "unmapped": unmapped,
            "pending_rebuild": 0, "rebuilt": 0, "would_invalidate": would,
        }
        return _receipt(
            status=(PROPAGATION_APPLIED if would else PROPAGATION_DEDUPLICATED),
            success=True, correction_id=cid, relation_id=relation_id,
            source_memory_id=source_memory_id,
            replacement_memory_id=replacement_memory_id,
            resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution, counts=counts, derived=affected,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=True,
            error=None,
        )

    # 6) idempotent sidecar write in its OWN transaction
    try:
        inserted, pending_written = _write_invalidations(pg, rows)
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            relation_id=relation_id, source_memory_id=source_memory_id,
            replacement_memory_id=replacement_memory_id,
            resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=False,
            error=f"写入 {_INVALIDATION_TABLE} 失败: {format_safe_exception(exc)}",
        )

    counts = {
        "mapped": len(rows), "invalidated": inserted, "unmapped": unmapped,
        "pending_rebuild": pending_written, "rebuilt": 0,
    }
    applied = inserted > 0
    return _receipt(
        status=PROPAGATION_APPLIED if applied else PROPAGATION_DEDUPLICATED,
        success=True, correction_id=cid, relation_id=relation_id,
        source_memory_id=source_memory_id,
        replacement_memory_id=replacement_memory_id,
        resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
        input_source_kind=input_kind, input_source_id=input_id,
        resolution_status=resolution, counts=counts, derived=affected,
        derived_propagation=(
            DERIVED_PROPAGATION_APPLIED if applied
            else DERIVED_PROPAGATION_DEDUPLICATED
        ),
        dry_run=False, error=None,
    )


def _lookup_archive_source_memory_ids_in_invalidations(
    pg: Any, correction_id: str
) -> list[str]:
    """Return distinct ``source_memory_id`` values already recorded for ``correction_id``."""
    with _lease(pg) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT DISTINCT source_memory_id "
                f"FROM {_INVALIDATION_TABLE} "
                f"WHERE correction_id = %s "
                f"  AND source_memory_id IS NOT NULL "
                f"ORDER BY source_memory_id ASC",
                (correction_id,),
            )
            return [
                str(r[0]) for r in cur.fetchall()
                if r and r[0] is not None and str(r[0]).strip()
            ]


def _lookup_archived_memory_id_by_archive_correction_id(
    pg: Any, correction_id: str
) -> Optional[str]:
    """Scan archived rows in ``explicit_memories`` to match ``archive_correction_id``."""
    with _lease(pg) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT memory_id "
                f"FROM {_EXPLICIT_MEMORIES_TABLE} "
                f"WHERE status = 'archived' "
                f"ORDER BY updated_at DESC, memory_id ASC",
            )
            for row in cur.fetchall():
                cand = row[0] if row else None
                if isinstance(cand, str) and cand and archive_correction_id(cand) == correction_id:
                    return cand
    return None


def propagate_archive_by_correction_id(
    pg: Any,
    *,
    correction_id: str,
    memory_id: Optional[str] = None,
    dry_run: bool = False,
) -> dict:
    """Resolve an ``arc_`` synthetic ``correction_id`` and replay :func:`propagate_archive`.

    Resolution runs without DDL in three deterministic steps:
      1. Explicit ``memory_id`` (if supplied): must satisfy
         ``archive_correction_id(memory_id) == correction_id`` and point to an
         ``explicit_memories`` row with ``status = 'archived'``. Mismatched,
         missing, or non-archived targets fail closed with ``PROPAGATION_FAILED``.
      2. ``derived_memory_invalidations`` lookup by ``correction_id``.
      3. ``explicit_memories`` scan over rows with ``status = 'archived'``.

    Unresolved ``arc_`` IDs return ``status = PROPAGATION_FAILED``,
    ``success = False``, and ``derived_propagation = 'pending'`` (never a false
    ``PROPAGATION_NO_LINEAGE``).
    """
    cid = correction_id.strip() if isinstance(correction_id, str) else ""
    if not cid or not is_archive_correction_id(cid):
        return _receipt(
            status=PROPAGATION_FAILED, success=False, correction_id=cid,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error="archive correction_id 必须以 arc_ 开头且非空",
        )

    explicit_mid = memory_id.strip() if isinstance(memory_id, str) else ""
    from .reliability.redaction import sanitize_text
    reader = _canonical.ActiveMemoryReader(*_canonical._lease_slots(pg))

    if explicit_mid:
        if archive_correction_id(explicit_mid) != cid:
            return _receipt(
                status=PROPAGATION_FAILED, success=False, correction_id=cid,
                source_memory_id=explicit_mid,
                derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
                error=f"memory_id {explicit_mid} 与 archive correction_id {cid} 不匹配",
            )
        try:
            record = reader.get_by_memory_id(explicit_mid)
        except Exception as exc:
            return _receipt(
                status=_classify_db_error(exc), success=False, correction_id=cid,
                source_memory_id=explicit_mid,
                derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
                error=f"读取 {explicit_mid} 失败: {sanitize_text(f'{type(exc).__name__}: {exc}', max_len=160)}",
            )
        if record is None:
            return _receipt(
                status=PROPAGATION_FAILED, success=False, correction_id=cid,
                source_memory_id=explicit_mid,
                derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
                error=f"归档源记忆 {explicit_mid} 不存在",
            )
        if record.get("status") != "archived":
            return _receipt(
                status=PROPAGATION_FAILED, success=False, correction_id=cid,
                source_memory_id=explicit_mid,
                derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
                error=f"源记忆 {explicit_mid} 当前状态为 {record.get('status')!r}，并非 archived",
            )
        return propagate_archive(
            pg,
            memory_id=explicit_mid,
            provenance=record.get("provenance") or {},
            dry_run=dry_run,
        )

    # 1) Check existing sidecar rows first (fast path for already-propagated archives).
    try:
        sidecar_mids = _lookup_archive_source_memory_ids_in_invalidations(pg, cid)
    except Exception as exc:
        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"读取 {_INVALIDATION_TABLE} 失败: {sanitize_text(f'{type(exc).__name__}: {exc}', max_len=160)}",
        )

    for cand_mid in sidecar_mids:
        if archive_correction_id(cand_mid) != cid:
            continue
        try:
            record = reader.get_by_memory_id(cand_mid)
        except Exception as exc:
            return _receipt(
                status=_classify_db_error(exc), success=False, correction_id=cid,
                source_memory_id=cand_mid,
                derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
                error=f"读取 {cand_mid} 失败: {sanitize_text(f'{type(exc).__name__}: {exc}', max_len=160)}",
            )
        if record is not None and record.get("status") == "archived":
            return propagate_archive(
                pg,
                memory_id=cand_mid,
                provenance=record.get("provenance") or {},
                dry_run=dry_run,
            )

    # 2) Scan archived explicit_memories rows (recovery path when initial sidecar write failed).
    try:
        resolved_mid = _lookup_archived_memory_id_by_archive_correction_id(pg, cid)
    except Exception as exc:
        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"读取 {_EXPLICIT_MEMORIES_TABLE} 失败: {sanitize_text(f'{type(exc).__name__}: {exc}', max_len=160)}",
        )

    if resolved_mid:
        try:
            record = reader.get_by_memory_id(resolved_mid)
        except Exception as exc:
            return _receipt(
                status=_classify_db_error(exc), success=False, correction_id=cid,
                source_memory_id=resolved_mid,
                derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
                error=f"读取 {resolved_mid} 失败: {sanitize_text(f'{type(exc).__name__}: {exc}', max_len=160)}",
            )
        if record is not None and record.get("status") == "archived":
            return propagate_archive(
                pg,
                memory_id=resolved_mid,
                provenance=record.get("provenance") or {},
                dry_run=dry_run,
            )

    return _receipt(
        status=PROPAGATION_FAILED, success=False, correction_id=cid,
        derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
        error=f"无法将 archive correction_id {cid} 解析到已归档记忆",
    )


def propagate_archive(
    pg: Any,
    *,
    memory_id: str,
    provenance: Any = None,
    dry_run: bool = False,
) -> dict:
    """Deterministically mark derived artifacts of a soft-archived memory ``stale``.

    Uses a deterministic archive-prefixed ``correction_id``
    (:func:`archive_correction_id`), ``relation_id = None``,
    ``replacement_memory_id = None``, and ``state = 'stale'``. Discovers linked
    topics (via ``topic_entries``, ``topic_claim_evidence``, and
    ``derived_memory_invalidations`` rebuild lineage) and observer notes
    (via ``observation_notes.source_qa_range``). Idempotent on replay.
    """
    mid = memory_id.strip() if isinstance(memory_id, str) else ""
    if not mid:
        return _receipt(
            status=PROPAGATION_FAILED, success=False, correction_id="",
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error="memory_id 必须为非空字符串",
        )

    cid = archive_correction_id(mid)

    if provenance is None:
        try:
            reader = _canonical.ActiveMemoryReader(*_canonical._lease_slots(pg))
            record = reader.get_by_memory_id(mid)
        except Exception as exc:
            from .reliability.redaction import format_safe_exception

            return _receipt(
                status=_classify_db_error(exc), success=False, correction_id=cid,
                source_memory_id=mid,
                derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
                error=f"读取 {mid} 的 provenance 失败: {format_safe_exception(exc)}",
            )
        if record is None:
            return _receipt(
                status=PROPAGATION_FAILED, success=False, correction_id=cid,
                source_memory_id=mid,
                derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
                error=f"源记忆 {mid} 不存在",
            )
        prov = record.get("provenance") or {}
    else:
        prov = _as_provenance_dict(provenance)

    input_kind, input_id = source_input_identity(prov)

    try:
        qa_ids, resolution = resolve_source_qa_ids(pg, prov)
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            source_memory_id=mid,
            input_source_kind=input_kind, input_source_id=input_id,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"解析 source reference 失败: {format_safe_exception(exc)}",
        )

    if resolution not in (RESOLVE_OK, NO_SOURCE):
        return _receipt(
            status=resolution, success=False, correction_id=cid,
            source_memory_id=mid,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"source reference 解析失败: {resolution}",
        )

    canonical_qa_id = qa_ids[0] if len(qa_ids) == 1 else None

    try:
        affected, covered = _discover(
            pg, qa_ids, cid, source_memory_id=mid,
        )
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            source_memory_id=mid,
            resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=dry_run,
            error=f"发现受影响派生失败: {format_safe_exception(exc)}",
        )

    rows = _build_invalidation_rows(
        correction_id=cid,
        relation_id=None,
        source_memory_id=mid,
        replacement_memory_id=None,
        state=STATE_STALE,
        reason="archive",
        canonical_qa_id=canonical_qa_id,
        input_source_kind=input_kind,
        input_source_id=input_id,
        affected=affected,
    )
    unmapped = len([q for q in qa_ids if q not in covered])

    if not rows:
        counts = _empty_counts()
        counts["unmapped"] = unmapped
        return _receipt(
            status=PROPAGATION_NO_LINEAGE, success=True, correction_id=cid,
            source_memory_id=mid, replacement_memory_id=None,
            resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution, counts=counts, derived=affected,
            derived_propagation=DERIVED_PROPAGATION_NONE, dry_run=dry_run,
            error=None,
        )

    if dry_run:
        try:
            existing = _existing_invalidation_ids(
                pg, [r["invalidation_id"] for r in rows]
            )
        except Exception as exc:
            from .reliability.redaction import format_safe_exception

            return _receipt(
                status=_classify_db_error(exc), success=False, correction_id=cid,
                source_memory_id=mid, replacement_memory_id=None,
                resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
                input_source_kind=input_kind, input_source_id=input_id,
                resolution_status=resolution,
                derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=True,
                error=f"dry-run 读取侧车失败: {format_safe_exception(exc)}",
            )
        would = len(rows) - len(existing)
        counts = {
            "mapped": len(rows), "invalidated": 0, "unmapped": unmapped,
            "pending_rebuild": 0, "rebuilt": 0, "would_invalidate": would,
        }
        return _receipt(
            status=(PROPAGATION_APPLIED if would else PROPAGATION_DEDUPLICATED),
            success=True, correction_id=cid, source_memory_id=mid,
            replacement_memory_id=None,
            resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution, counts=counts, derived=affected,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=True,
            error=None,
        )

    try:
        inserted, pending_written = _write_invalidations(pg, rows)
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        return _receipt(
            status=_classify_db_error(exc), success=False, correction_id=cid,
            source_memory_id=mid, replacement_memory_id=None,
            resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
            input_source_kind=input_kind, input_source_id=input_id,
            resolution_status=resolution,
            derived_propagation=DERIVED_PROPAGATION_PENDING, dry_run=False,
            error=f"写入 {_INVALIDATION_TABLE} 失败: {format_safe_exception(exc)}",
        )

    counts = {
        "mapped": len(rows), "invalidated": inserted, "unmapped": unmapped,
        "pending_rebuild": pending_written, "rebuilt": 0,
    }
    applied = inserted > 0
    return _receipt(
        status=PROPAGATION_APPLIED if applied else PROPAGATION_DEDUPLICATED,
        success=True, correction_id=cid, source_memory_id=mid,
        replacement_memory_id=None,
        resolved_qa_ids=qa_ids, canonical_qa_id=canonical_qa_id,
        input_source_kind=input_kind, input_source_id=input_id,
        resolution_status=resolution, counts=counts, derived=affected,
        derived_propagation=(
            DERIVED_PROPAGATION_APPLIED if applied
            else DERIVED_PROPAGATION_DEDUPLICATED
        ),
        dry_run=False, error=None,
    )


def _build_invalidation_rows(
    *,
    correction_id: str,
    relation_id: Optional[str],
    source_memory_id: str,
    replacement_memory_id: Optional[str],
    state: str,
    reason: Optional[str],
    canonical_qa_id: Optional[int],
    input_source_kind: Optional[str],
    input_source_id: Optional[str],
    affected: dict,
) -> list[dict]:
    rows: list[dict] = []
    for kind in DERIVED_KINDS:
        for derived_id in affected.get(kind) or []:
            rows.append({
                "invalidation_id": invalidation_id(
                    correction_id, kind, str(derived_id)
                ),
                "correction_id": correction_id,
                "relation_id": relation_id,
                "derived_kind": kind,
                "derived_id": str(derived_id),
                "source_memory_id": source_memory_id,
                "replacement_memory_id": replacement_memory_id,
                "state": state,
                "reason": reason,
                "canonical_qa_id": canonical_qa_id,
                "input_source_kind": input_source_kind,
                "input_source_id": input_source_id,
            })
    rows.sort(key=lambda r: (r["derived_kind"], r["derived_id"]))
    return rows


# ── reads ─────────────────────────────────────────────────────────────────


def list_invalidations(
    pg: Any,
    *,
    correction_id: Optional[str] = None,
    derived_kind: Optional[str] = None,
) -> list[dict]:
    """Debug / history read of the invalidation sidecar.

    Each row exposes the derived id, its best-effort ``content`` (read from the
    artifact's own table — the artifact is NOT modified), ``state``,
    ``invalidated_by`` (the correction), ``source_memory`` and ``replacement``.
    """
    clauses: list[str] = []
    params: list = []
    if correction_id is not None:
        clauses.append("correction_id = %s")
        params.append(correction_id)
    if derived_kind is not None:
        clauses.append("derived_kind = %s")
        params.append(derived_kind)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    sql = (
        f"SELECT {', '.join(_INVALIDATION_COLUMNS)} "
        f"FROM {_INVALIDATION_TABLE}{where} "
        f"ORDER BY derived_kind, derived_id"
    )
    with _lease(pg) as conn:
        cur = conn.cursor()
        cur.execute(sql, tuple(params))
        rows = cur.fetchall()

    out = [_invalidation_row_to_dict(r) for r in rows]
    _attach_content(pg, out)
    return out


def _invalidation_row_to_dict(row: Any) -> dict:
    if isinstance(row, dict):
        raw = dict(row)
    else:
        raw = dict(zip(_INVALIDATION_COLUMNS, row))
    return {
        "invalidation_id": raw.get("invalidation_id"),
        "correction_id": raw.get("correction_id"),
        "relation_id": raw.get("relation_id"),
        "derived_kind": raw.get("derived_kind"),
        "derived_id": raw.get("derived_id"),
        "content": None,
        "state": raw.get("state"),
        "invalidated_by": raw.get("correction_id"),
        "source_memory": raw.get("source_memory_id"),
        "replacement": raw.get("replacement_memory_id"),
        "reason": raw.get("reason"),
        "canonical_qa_id": raw.get("canonical_qa_id"),
        "input_source_kind": raw.get("input_source_kind"),
        "input_source_id": raw.get("input_source_id"),
        "created_at": _iso(raw.get("created_at")),
        "resolved_at": _iso(raw.get("resolved_at")),
        "replacement_derived_id": raw.get("replacement_derived_id"),
    }


def _iso(value: Any) -> Optional[str]:
    return value.isoformat() if hasattr(value, "isoformat") else value


def _attach_content(pg: Any, rows: list[dict]) -> None:
    """Best-effort body read for debug/history output. Never a mutation."""
    wanted: dict[str, set] = {}
    for row in rows:
        kind = row.get("derived_kind")
        if kind in DERIVED_KINDS and row.get("derived_id") is not None:
            wanted.setdefault(kind, set()).add(str(row["derived_id"]))
    if not wanted:
        return
    mapping: dict[tuple, Any] = {}
    try:
        with _lease(pg) as conn:
            cur = conn.cursor()
            _content_for(cur, DERIVED_KIND_TOPIC, wanted.get(DERIVED_KIND_TOPIC),
                         f"SELECT topic_id, title FROM {_TOPICS_TABLE} "
                         f"WHERE topic_id = ANY(%s)", mapping)
            _content_for(cur, DERIVED_KIND_OBSERVER_NOTE,
                         wanted.get(DERIVED_KIND_OBSERVER_NOTE),
                         f"SELECT id, content FROM {_OBSERVATION_TABLE} "
                         f"WHERE id = ANY(%s)", mapping)
            _content_for(cur, DERIVED_KIND_YIN_PARAGRAPH,
                         wanted.get(DERIVED_KIND_YIN_PARAGRAPH),
                         f"SELECT id, content FROM {_YIN_TABLE} "
                         f"WHERE id = ANY(%s)", mapping)
    except Exception as exc:
        logger.warning("derived content 读取失败（非致命）: %r", exc)
        return
    for row in rows:
        row["content"] = mapping.get((row.get("derived_kind"), row.get("derived_id")))


def _content_for(cur: Any, kind: str, ids: Optional[set], sql: str,
                 mapping: dict) -> None:
    if not ids:
        return
    keys: list = []
    for value in sorted(ids):
        try:
            keys.append(int(value))
        except (TypeError, ValueError):
            keys.append(value)
    try:
        cur.execute(sql, (keys,))
        for row in cur.fetchall():
            if row and row[0] is not None:
                mapping[(kind, str(row[0]))] = row[1]
    except Exception as exc:
        logger.warning("derived content(%s) 读取失败（非致命）: %r", kind, exc)


def invalidated_ids(pg: Any, derived_kind: str) -> set:
    """The derived ids PERMANENTLY suppressed for ``derived_kind``.

    EVERY row of ``public.derived_memory_invalidations`` marks one derived
    artifact that a committed correction has made permanently stale, so this
    returns the ``derived_id`` of ALL rows of that kind: the ``state`` column is
    deliberately NOT a filter. ``state`` only tracks the rebuild lifecycle
    (``stale`` / ``pending_rebuild`` / ``rebuilt`` / ``unresolved``) and NEVER
    encodes admissibility. A row reaching ``rebuilt`` records that a replacement
    artifact was produced (``replacement_derived_id``) — it does NOT mean the
    old id may re-enter injection. Rebuild success must never re-activate stale
    content.

    Authority (task book §31):

        old D1 stale
        new D2 active
        replacement_derived_id = D2

        current recall:
        D2 allowed
        D1 suppressed

    ``D1`` stays suppressed for every state, forever; ``D2`` is a different id
    and is never in this set. The returned set is empty on any read failure — a
    caller that must fail closed on a missing sidecar table should treat an
    empty result as "unknown", not as "nothing invalidated".
    """
    if derived_kind not in DERIVED_KINDS:
        return set()
    from ._deadline import PrefetchDeadlineExceeded
    try:
        with _lease(pg) as conn:
            cur = conn.cursor()
            cur.execute(
                f"SELECT derived_id FROM {_INVALIDATION_TABLE} "
                f"WHERE derived_kind = %s",
                (derived_kind,),
            )
            rows = cur.fetchall()
    except PrefetchDeadlineExceeded:
        raise
    except Exception as exc:
        logger.warning("invalidated_ids(%s) 读取失败: %r", derived_kind, exc)
        return set()
    return {str(r[0]) for r in rows if r and r[0] is not None}


def propagate_topic_claim_invalidations(
    cur: Any,
    *,
    topic_id: str,
    superseded_claim_id: str,
    evidence_qa_ids: Any,
    replacement_claim_id: str = "",
    reason: str = "",
) -> int:
    """Propagate a Topic V2 claim retirement/deletion to linked ``observation_notes``.

    Runs inside the caller's open cursor/transaction using deterministic structural
    links (``observation_notes.source_qa_range @> qa_id::bigint``). Leaves
    ``canonical_qa_id`` NULL so unrelated active claims sharing a QA turn are
    never suppressed. Idempotent via ``invalidation_id`` + ``ON CONFLICT DO NOTHING``.
    """
    if str(reason or "").strip() == "compacted_duplicate":
        return 0

    qids_set: set[int] = set()
    for raw in (evidence_qa_ids or ()):
        if isinstance(raw, bool):
            continue
        try:
            qval = int(raw)
        except (TypeError, ValueError):
            continue
        if qval > 0:
            qids_set.add(qval)
    qids = sorted(qids_set)
    if not qids:
        return 0

    cur.execute("SELECT to_regclass(%s)::text", (_INVALIDATION_TABLE,))
    inv_reg = cur.fetchone()
    if not (inv_reg and inv_reg[0] in ("derived_memory_invalidations", _INVALIDATION_TABLE)):
        return 0

    cur.execute("SELECT to_regclass(%s)::text", (_OBSERVATION_TABLE,))
    obs_reg = cur.fetchone()
    if not (obs_reg and obs_reg[0] in ("observation_notes", _OBSERVATION_TABLE)):
        return 0

    note_to_qa: dict[str, int] = {}
    for qid in qids:
        cur.execute(
            f"SELECT id FROM {_OBSERVATION_TABLE} WHERE source_qa_range @> %s::bigint",
            (qid,),
        )
        for row in cur.fetchall() or ():
            if row and row[0] is not None:
                nid = str(row[0])
                if nid not in note_to_qa:
                    note_to_qa[nid] = qid
    if not note_to_qa:
        return 0

    tid = str(topic_id or "").strip()
    scid = str(superseded_claim_id or "").strip()
    rep_cid = str(replacement_claim_id or "").strip()
    correction_id = f"topic_claim:{tid}:{scid}"
    state = STATE_PENDING_REBUILD if rep_cid else STATE_STALE
    source_memory_id = correction_id
    replacement_memory_id = f"topic_claim:{tid}:{rep_cid}" if rep_cid else None
    clean_reason = str(reason or "").strip()
    reason_val = (
        f"topic_claim_superseded:{clean_reason[:160]}"
        if clean_reason
        else "topic_claim_superseded"
    )

    inserted = 0
    for nid in sorted(note_to_qa):
        inv_id = invalidation_id(correction_id, DERIVED_KIND_OBSERVER_NOTE, nid)
        row = {
            "invalidation_id": inv_id,
            "correction_id": correction_id,
            "relation_id": None,
            "derived_kind": DERIVED_KIND_OBSERVER_NOTE,
            "derived_id": nid,
            "source_memory_id": source_memory_id,
            "replacement_memory_id": replacement_memory_id,
            "state": state,
            "reason": reason_val,
            "canonical_qa_id": None,
            "input_source_kind": INPUT_SOURCE_KIND_QA_PAIRS,
            "input_source_id": str(note_to_qa[nid]),
        }
        if _insert_invalidation_row(cur, row):
            inserted += 1
    return inserted


__all__ = [
    "DERIVED_KIND_TOPIC",
    "DERIVED_KIND_OBSERVER_NOTE",
    "DERIVED_KIND_YIN_PARAGRAPH",
    "DERIVED_KINDS",
    "STATE_STALE",
    "STATE_PENDING_REBUILD",
    "STATE_REBUILT",
    "STATE_UNRESOLVED",
    "STATES",
    "PROPAGATION_APPLIED",
    "PROPAGATION_DEDUPLICATED",
    "PROPAGATION_NO_LINEAGE",
    "PROPAGATION_MIGRATION_REQUIRED",
    "PROPAGATION_FAILED",
    "DERIVED_PROPAGATION_APPLIED",
    "DERIVED_PROPAGATION_DEDUPLICATED",
    "DERIVED_PROPAGATION_PENDING",
    "DERIVED_PROPAGATION_NONE",
    "RESOLVE_OK",
    "NO_SOURCE",
    "SOURCE_NOT_MAPPED",
    "SOURCE_AMBIGUOUS",
    "SOURCE_IDENTITY_CONFLICT",
    "SOURCE_CODES",
    "INPUT_SOURCE_KIND_CONVERSATION_STREAM",
    "INPUT_SOURCE_KIND_QA_PAIRS",
    "PROV_KEY_CONVERSATION_STREAM_ID",
    "PROV_KEY_QA_ID",
    "invalidation_id",
    "source_input_identity",
    "resolve_source_qa_ids",
    "discover_affected",
    "propagate_correction",
    "propagate_topic_claim_invalidations",
    "list_invalidations",
    "invalidated_ids",
]
