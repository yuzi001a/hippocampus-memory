"""v3core.evidence_resolver — M1-1 read-only batch provenance & scope resolver.

Purely read-only, bounded, and deterministic:
- Zero LLM calls, zero vector/cosine/text-similarity guessing, zero writes.
- Resolves derived artifacts back to canonical ``conversation_stream`` events,
  authoritative scope ownership, validity/supersession state, and relations.
- Unknown or ambiguous sources are never collapsed by similarity and never
  authorized for scoped reads or external egress.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from . import active_memory_store as _ams
from . import yin_revisions as _rev
from .importers.qa_pairing import MACHINE_SESSION_SOURCES
from .memory_scope import MemoryScope

# ── Resolution status codes (aligned with derived_invalidation) ───────────

RESOLVE_OK = "OK"
RESOLVE_PARTIAL = "PARTIAL"
NO_SOURCE = "NO_SOURCE"
SOURCE_NOT_MAPPED = "SOURCE_NOT_MAPPED"
SOURCE_AMBIGUOUS = "SOURCE_AMBIGUOUS"
SOURCE_IDENTITY_CONFLICT = "SOURCE_IDENTITY_CONFLICT"

# ── Scope attribution codes ───────────────────────────────────────────────

SCOPE_VERIFIED = "verified"
SCOPE_LEGACY_UNSCOPED = "legacy_unscoped"
SCOPE_MISSING = "missing"
SCOPE_INVALID = "invalid"
SCOPE_CONFLICT = "conflict"

VALID_HUMAN_SESSION_SOURCES: frozenset[str] = frozenset(
    {"desktop", "tui", "feishu", "weixin"}
)

_CANONICAL_STREAM_MATCH_SQL = (
    "btrim(COALESCE(s.host, '')) <> '' "
    "AND lower(btrim(s.host)) <> 'legacy' "
    "AND btrim(COALESCE(s.session_id, '')) <> '' "
    "AND btrim(COALESCE(s.event_id, '')) <> ''"
)


@dataclass(frozen=True)
class SourceRef:
    stream_id: int
    host: str
    session_id: str
    event_id: str
    role: str
    session_source: str | None
    occurred_at: str | None


@dataclass(frozen=True)
class ScopeAttribution:
    status: str
    scope: str
    project_id: str
    agent_id: str
    host: str
    session_id: str
    reason: str


@dataclass(frozen=True)
class ResolvedEvidence:
    artifact_kind: str
    artifact_id: str
    version: str
    source_status: str
    sources: tuple[SourceRef, ...]
    roles: tuple[str, ...]
    validity_status: str
    recorded_at: str | None
    relations: tuple[dict[str, str], ...]
    scope: ScopeAttribution
    reason: str
    scoped_read_allowed: bool
    egress_allowed: bool


def can_dedupe_by_source(item: ResolvedEvidence) -> bool:
    """Allow source-family deduplication only when provenance is verified."""
    return item.source_status == RESOLVE_OK and len(item.sources) > 0


def _iso_utc(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return value.replace(tzinfo=timezone.utc).isoformat()
        return value.astimezone(timezone.utc).isoformat()
    text = str(value).strip()
    return text or None


def _as_dict(value: Any) -> dict[str, Any] | None:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return None
        if isinstance(parsed, Mapping):
            return dict(parsed)
    return None


def _missing_scope(reason: str) -> ScopeAttribution:
    return ScopeAttribution(
        status=SCOPE_MISSING,
        scope="",
        project_id="",
        agent_id="",
        host="",
        session_id="",
        reason=reason,
    )


def classify_explicit_scope(
    provenance: Any, *, is_correction_target: bool = False
) -> ScopeAttribution:
    """Classify explicit-memory scope ownership without guessing."""
    prov = _as_dict(provenance)
    if prov is None:
        return ScopeAttribution(
            status=SCOPE_INVALID,
            scope="",
            project_id="",
            agent_id="",
            host="",
            session_id="",
            reason="invalid_provenance_payload",
        )
    raw_scope = str(prov.get("scope") or "").strip().lower()
    if raw_scope:
        try:
            parsed = MemoryScope.from_mapping(prov).validate()
        except ValueError:
            return ScopeAttribution(
                status=SCOPE_INVALID,
                scope=raw_scope,
                project_id=str(prov.get("project_id") or prov.get("project") or "").strip(),
                agent_id=str(prov.get("agent_id") or prov.get("agent") or "").strip(),
                host=str(prov.get("host") or prov.get("writer_host") or "").strip(),
                session_id=str(prov.get("session_id") or "").strip(),
                reason="invalid_scope_declaration",
            )
        return ScopeAttribution(
            status=SCOPE_VERIFIED,
            scope=parsed.scope,
            project_id=parsed.project_id,
            agent_id=parsed.agent_id,
            host=parsed.host,
            session_id=parsed.session_id,
            reason="explicit_scope_provenance",
        )
    if "corrected_from" in prov or is_correction_target:
        return _missing_scope("legacy_correction_missing_scope")
    return ScopeAttribution(
        status=SCOPE_LEGACY_UNSCOPED,
        scope="global",
        project_id="",
        agent_id="",
        host=str(prov.get("host") or prov.get("writer_host") or "").strip(),
        session_id=str(prov.get("session_id") or "").strip(),
        reason="legacy_unscoped_explicit_memory",
    )


def classify_qa_source_id(
    source_id: str | None, session_id: str | None = None
) -> str:
    """Classify qa_pairs.source_id format without guessing or splitting on '/' blindly."""
    sid = str(source_id or "").strip()
    if not sid:
        return "missing"
    for prefix, canonical_label, legacy_label in (
        ("qa_sync/", "canonical_sync", "legacy_sync"),
        ("qa_import/", "canonical_import", "legacy_import"),
    ):
        if sid.startswith(prefix):
            rest = sid[len(prefix) :]
            host_part, sep1, tail = rest.partition("/")
            if not sep1 or not host_part or host_part.lower() == "legacy":
                return legacy_label
            if session_id:
                sess = str(session_id).strip()
                if tail.startswith(sess + "/") and len(tail) > len(sess) + 1:
                    return canonical_label
                return legacy_label
            if "/" in tail and not tail.endswith("/"):
                return canonical_label
            return legacy_label
    return "other"


def parse_artifact_ref(ref: str | tuple[str, str]) -> tuple[str, str]:
    """Normalize a reference string or ``(kind, id)`` pair."""
    if isinstance(ref, tuple):
        if len(ref) != 2:
            raise ValueError(f"Expected (kind, id) pair, got {ref!r}")
        kind = str(ref[0] or "").strip().lower()
        ident = str(ref[1] or "").strip()
        aliases = {
            "qa_pair": "qa",
            "qa_pairs": "qa",
            "explicit": "explicit_memory",
            "explicit_memories": "explicit_memory",
            "delivery": "assistant_delivery",
            "assistant_deliveries": "assistant_delivery",
            "claim": "topic_claim",
            "topic_claims": "topic_claim",
            "topics": "topic",
            "note": "observation_note",
            "observation_notes": "observation_note",
            "yin_paragraphs": "yin_paragraph",
        }
        return aliases.get(kind, kind), ident

    text = str(ref or "").strip()
    if text.startswith("qa_"):
        return "qa", text[3:]
    if text.startswith("mem_"):
        return "explicit_memory", text
    if text.startswith("delivery/"):
        return "assistant_delivery", text
    if text.startswith("topic_"):
        return "topic", text[6:]
    for prefix, kind in (
        ("claim:", "topic_claim"),
        ("topic:", "topic"),
        ("note:", "observation_note"),
        ("yin_paragraph:", "yin_paragraph"),
        ("yin:", "yin"),
        ("qa:", "qa"),
        ("explicit_memory:", "explicit_memory"),
        ("assistant_delivery:", "assistant_delivery"),
    ):
        if text.startswith(prefix):
            return kind, text[len(prefix) :]
    raise ValueError(f"Unrecognized artifact reference: {ref!r}")


# ── Schema probe ──────────────────────────────────────────────────────────

_TABLES = (
    "conversation_stream",
    "qa_pairs",
    "assistant_deliveries",
    "explicit_memories",
    "memory_relations",
    "derived_memory_invalidations",
    "topics",
    "topic_entries",
    "topic_claims",
    "topic_claim_evidence",
    "observation_notes",
    "yin",
    "yin_paragraphs",
    "yin_topic_revisions",
    "session_checkpoints",
)


def _schema_capabilities(cur: Any) -> dict[str, bool]:
    caps: dict[str, bool] = {}
    for tbl in _TABLES:
        cur.execute("SELECT to_regclass(%s)", (f"public.{tbl}",))
        row = cur.fetchone()
        caps[tbl] = bool(row and row[0] is not None)

    for col in ("host", "event_id", "host_turn_id", "session_source"):
        if caps["conversation_stream"]:
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM pg_attribute
                     WHERE attrelid = to_regclass('public.conversation_stream')
                       AND attname = %s AND NOT attisdropped
                )
                """,
                (col,),
            )
            row = cur.fetchone()
            caps[f"conversation_stream.{col}"] = bool(row and row[0] is True)
        else:
            caps[f"conversation_stream.{col}"] = False

    for col in ("merged_event_ids", "source_host", "source_event_id"):
        if caps["qa_pairs"]:
            cur.execute(
                """
                SELECT EXISTS (
                    SELECT 1 FROM pg_attribute
                     WHERE attrelid = to_regclass('public.qa_pairs')
                       AND attname = %s AND NOT attisdropped
                )
                """,
                (col,),
            )
            row = cur.fetchone()
            caps[f"qa_pairs.{col}"] = bool(row and row[0] is True)
        else:
            caps[f"qa_pairs.{col}"] = False

    for tbl in ("conversation_stream", "qa_pairs"):
        if caps[tbl]:
            cur.execute(
                """
                SELECT (
                    SELECT count(*) FROM pg_attribute
                     WHERE attrelid = to_regclass('public.' || %s)
                       AND attname IN ('scope', 'project_id', 'agent_id')
                       AND NOT attisdropped
                ) = 3
                """,
                (tbl,),
            )
            row = cur.fetchone()
            caps[f"{tbl}.scope"] = bool(row and row[0] is True)
        else:
            caps[f"{tbl}.scope"] = False

    return caps


# ── Batch resolution helpers ──────────────────────────────────────────────


def _empty_result(
    kind: str,
    ident: str,
    *,
    source_status: str = SOURCE_NOT_MAPPED,
    validity_status: str = "missing",
    reason: str = "not_found",
    scope: ScopeAttribution | None = None,
) -> ResolvedEvidence:
    sc = scope or _missing_scope("no_scope_column")
    return ResolvedEvidence(
        artifact_kind=kind,
        artifact_id=ident,
        version="",
        source_status=source_status,
        sources=(),
        roles=(),
        validity_status=validity_status,
        recorded_at=None,
        relations=(),
        scope=sc,
        reason=reason,
        scoped_read_allowed=False,
        egress_allowed=False,
    )


def _stream_ref(row: tuple[Any, ...]) -> SourceRef:
    return SourceRef(
        stream_id=int(row[0]),
        host=str(row[1] or ""),
        session_id=str(row[2] or ""),
        event_id=str(row[3] or ""),
        role=str(row[4] or ""),
        session_source=str(row[5]) if len(row) > 5 and row[5] is not None else None,
        occurred_at=_iso_utc(row[6]) if len(row) > 6 else None,
    )


def _canonical_stream_select(caps: dict[str, bool]) -> str:
    ss_expr = "s.session_source" if caps["conversation_stream.session_source"] else "NULL::text"
    return (
        f"s.id, s.host, s.session_id, s.event_id, s.role, {ss_expr}, s.timestamp"
    )


def _scope_from_columns(
    scope_val: Any,
    project_id: Any,
    agent_id: Any,
    session_id: Any,
    *,
    host: Any = "",
    reason_missing: str = "missing_scope",
) -> ScopeAttribution:
    sc = str(scope_val or "").strip().lower()
    pid = str(project_id or "").strip()
    aid = str(agent_id or "").strip()
    sid = str(session_id or "").strip()
    hst = str(host or "").strip()
    if not sc:
        if pid or aid:
            return ScopeAttribution(
                status=SCOPE_INVALID,
                scope="",
                project_id=pid,
                agent_id=aid,
                host=hst,
                session_id=sid,
                reason="missing_scope_with_owner",
            )
        return _missing_scope(reason_missing)
    try:
        from .memory_scope import MemoryScope

        ms = MemoryScope(scope=sc, project_id=pid, agent_id=aid, host=hst, session_id=sid).validate()
        return ScopeAttribution(
            status=SCOPE_VERIFIED,
            scope=ms.scope,
            project_id=ms.project_id,
            agent_id=ms.agent_id,
            host=ms.host,
            session_id=ms.session_id,
            reason="scope_columns_verified",
        )
    except Exception:
        return ScopeAttribution(
            status=SCOPE_INVALID,
            scope=sc,
            project_id=pid,
            agent_id=aid,
            host=hst,
            session_id=sid,
            reason="invalid_scope_columns",
        )


def _resolve_qas_map(
    cur: Any, qa_ids: Sequence[int], caps: dict[str, bool]
) -> dict[int, ResolvedEvidence]:
    out: dict[int, ResolvedEvidence] = {}
    ids = sorted({int(q) for q in qa_ids})
    if not ids or not caps["qa_pairs"]:
        return out

    merged_col = "q.merged_event_ids" if caps["qa_pairs.merged_event_ids"] else "'[]'::jsonb"
    scope_cols = (
        "q.scope, q.project_id, q.agent_id"
        if caps.get("qa_pairs.scope")
        else "NULL::text, NULL::text, NULL::text"
    )
    cur.execute(
        f"""
        SELECT q.id, q.source_id, q.session_id, q.answer, q.created_at, {merged_col}, {scope_cols}
          FROM public.qa_pairs q
         WHERE q.id = ANY(%s)
        """,
        (ids,),
    )
    qa_rows = {int(r[0]): r for r in cur.fetchall()}

    invalidated: set[int] = set()
    if caps["derived_memory_invalidations"]:
        cur.execute(
            """
            SELECT DISTINCT canonical_qa_id
              FROM public.derived_memory_invalidations
             WHERE canonical_qa_id = ANY(%s)
            """,
            (ids,),
        )
        invalidated = {int(r[0]) for r in cur.fetchall() if r and r[0] is not None}

    stream_hits: dict[int, list[SourceRef]] = {}
    ambiguous_stream_ids: set[int] = set()
    if caps["conversation_stream"] and caps["conversation_stream.host"] and caps["conversation_stream.event_id"]:
        sel = _canonical_stream_select(caps)
        all_have_session = bool(qa_rows) and all(
            str(r[2] or "").strip() for r in qa_rows.values()
        )
        qa_sessions = sorted(
            {str(r[2]).strip() for r in qa_rows.values() if str(r[2] or "").strip()}
        )
        sess_clause = " AND s.session_id = ANY(%s)" if all_have_session else ""
        sess_params: tuple[Any, ...] = (ids, qa_sessions) if all_have_session else (ids,)
        has_qa_canonical = bool(caps.get("qa_pairs.source_host") and caps.get("qa_pairs.source_event_id"))
        if has_qa_canonical:
            cur.execute(
                f"""
                SELECT DISTINCT q.id, {sel}
                  FROM public.conversation_stream s
                  JOIN public.qa_pairs q
                    ON (
                        (q.source_host = s.host AND q.session_id = s.session_id AND q.source_event_id = s.event_id)
                        OR ((q.source_host IS NULL OR q.source_event_id IS NULL)
                            AND q.source_id IN (
                                'qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
                                'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id
                            ))
                    )
                 WHERE s.role = 'user'
                   AND {_CANONICAL_STREAM_MATCH_SQL}
                   AND q.id = ANY(%s){sess_clause}
                """,
                sess_params,
            )
        else:
            cur.execute(
                f"""
                SELECT q.id, {sel}
                  FROM public.conversation_stream s
                  CROSS JOIN LATERAL (
                      VALUES
                          ('qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id),
                          ('qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id)
                  ) AS v(source_id)
                  JOIN public.qa_pairs q ON q.source_id = v.source_id
                 WHERE s.role = 'user'
                   AND {_CANONICAL_STREAM_MATCH_SQL}
                   AND q.id = ANY(%s){sess_clause}
                """,
                sess_params,
            )
        for r in cur.fetchall():
            qid = int(r[0])
            stream_hits.setdefault(qid, []).append(_stream_ref(r[1:]))

        user_stream_ids = sorted(
            {
                h.stream_id
                for hits in stream_hits.values()
                for h in hits
                if h.role == "user"
            }
        )
        if user_stream_ids:
            if has_qa_canonical:
                cur.execute(
                    """
                    SELECT s.id
                      FROM public.conversation_stream s
                      JOIN public.qa_pairs q
                        ON (
                            (q.source_host = s.host AND q.session_id = s.session_id AND q.source_event_id = s.event_id)
                            OR ((q.source_host IS NULL OR q.source_event_id IS NULL)
                                AND q.source_id IN (
                                    'qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
                                    'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id
                                ))
                        )
                     WHERE s.id = ANY(%s)
                     GROUP BY s.id
                    HAVING COUNT(DISTINCT q.id) > 1
                    """,
                    (user_stream_ids,),
                )
            else:
                cur.execute(
                    """
                    SELECT s.id
                      FROM public.conversation_stream s
                      CROSS JOIN LATERAL (
                          VALUES
                              ('qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id),
                              ('qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id)
                      ) AS v(source_id)
                      JOIN public.qa_pairs q ON q.source_id = v.source_id
                     WHERE s.id = ANY(%s)
                     GROUP BY s.id
                    HAVING COUNT(DISTINCT q.id) > 1
                    """,
                    (user_stream_ids,),
                )
            ambiguous_stream_ids = {int(r[0]) for r in cur.fetchall()}

        # Resolve assistant merged_event_ids when canonical user host is known.
        asst_keys: list[tuple[int, str, str, str]] = []
        for qid, row in qa_rows.items():
            refs = stream_hits.get(qid) or []
            if len(refs) != 1:
                continue
            host = refs[0].host
            sess = str(row[2] or refs[0].session_id)
            merged = row[5] if isinstance(row[5], list) else []
            for ev in merged:
                ev_s = str(ev or "").strip()
                if ev_s:
                    asst_keys.append((qid, host, sess, ev_s))
        if asst_keys:
            asst_hosts = sorted({k[1] for k in asst_keys})
            asst_sess = sorted({k[2] for k in asst_keys})
            asst_eids = sorted({k[3] for k in asst_keys})
            cur.execute(
                f"""
                SELECT {sel}
                  FROM public.conversation_stream s
                 WHERE s.host = ANY(%s)
                   AND s.session_id = ANY(%s)
                   AND s.event_id = ANY(%s)
                """,
                (asst_hosts, asst_sess, asst_eids),
            )
            asst_by_tuple: dict[tuple[str, str, str], list[SourceRef]] = {}
            for r in cur.fetchall():
                sr = _stream_ref(r)
                asst_by_tuple.setdefault((sr.host, sr.session_id, sr.event_id), []).append(sr)
            for qid, host, sess, ev_s in asst_keys:
                for sr in asst_by_tuple.get((host, sess, ev_s), ()):
                    stream_hits.setdefault(qid, []).append(sr)

    stream_scopes: dict[int, tuple[str, str, str]] = {}
    if caps.get("conversation_stream.scope") and stream_hits:
        all_sids = sorted({h.stream_id for hits in stream_hits.values() for h in hits})
        if all_sids:
            cur.execute(
                "SELECT id, COALESCE(scope, ''), COALESCE(project_id, ''), COALESCE(agent_id, '') "
                "FROM public.conversation_stream WHERE id = ANY(%s)",
                (all_sids,),
            )
            for r in cur.fetchall():
                stream_scopes[int(r[0])] = (
                    str(r[1] or "").strip().lower(),
                    str(r[2] or "").strip(),
                    str(r[3] or "").strip(),
                )

    for qid in ids:
        row = qa_rows.get(qid)
        if row is None:
            out[qid] = _empty_result("qa", str(qid))
            continue
        source_id = str(row[1] or "")
        session_id = str(row[2] or "")
        fmt = classify_qa_source_id(source_id, session_id)
        hits = stream_hits.get(qid) or []
        user_hits = [h for h in hits if h.role == "user"]
        is_ambig = len(user_hits) > 1 or any(
            h.stream_id in ambiguous_stream_ids for h in user_hits
        )
        qa_scope = (
            _scope_from_columns(
                row[6], row[7], row[8], session_id,
                host=user_hits[0].host if len(user_hits) == 1 else "",
            )
            if caps.get("qa_pairs.scope") and len(row) >= 9
            else _missing_scope("no_scope_column")
        )
        scope_conflict = False
        if caps.get("conversation_stream.scope") and user_hits:
            qa_tuple = (
                str(qa_scope.scope or "").strip().lower(),
                str(qa_scope.project_id or "").strip(),
                str(qa_scope.agent_id or "").strip(),
            )
            for uh in user_hits:
                st_tuple = stream_scopes.get(uh.stream_id)
                if st_tuple is not None and any(st_tuple) and any(qa_tuple) and st_tuple != qa_tuple:
                    scope_conflict = True
                    break

        if fmt == "missing":
            status, reason = NO_SOURCE, "missing_qa_source_id"
        elif scope_conflict:
            status, reason = SOURCE_IDENTITY_CONFLICT, "qa_stream_scope_conflict"
            qa_scope = ScopeAttribution(
                status=SCOPE_CONFLICT,
                scope=qa_scope.scope,
                project_id=qa_scope.project_id,
                agent_id=qa_scope.agent_id,
                host=qa_scope.host,
                session_id=qa_scope.session_id,
                reason="qa_stream_scope_conflict",
            )
        elif is_ambig:
            status, reason = SOURCE_AMBIGUOUS, "ambiguous_qa_stream_mapping"
        elif len(user_hits) == 1:
            status, reason = RESOLVE_OK, fmt
        else:
            status, reason = SOURCE_NOT_MAPPED, f"unmapped_{fmt}"
        validity = "invalidated" if qid in invalidated else "active"
        roles = tuple(sorted({h.role for h in hits if h.role}))
        read_ok = (
            status == RESOLVE_OK
            and validity == "active"
            and qa_scope.status == "verified"
        )
        egress_ok = read_ok and qa_scope.scope == "global"
        out[qid] = ResolvedEvidence(
            artifact_kind="qa",
            artifact_id=str(qid),
            version="",
            source_status=status,
            sources=tuple(hits),
            roles=roles,
            validity_status=validity,
            recorded_at=_iso_utc(row[4]),
            relations=(),
            scope=qa_scope,
            reason=reason,
            scoped_read_allowed=read_ok,
            egress_allowed=egress_ok,
        )
    return out


def _resolve_deliveries(
    cur: Any, source_ids: Sequence[str], caps: dict[str, bool]
) -> dict[str, ResolvedEvidence]:
    out: dict[str, ResolvedEvidence] = {}
    sids = sorted({str(s) for s in source_ids if s})
    if not sids or not caps["assistant_deliveries"]:
        return out

    cur.execute(
        """
        SELECT source_id, host, session_id, trigger_event_id, event_ids, created_at
          FROM public.assistant_deliveries
         WHERE source_id = ANY(%s)
        """,
        (sids,),
    )
    rows = {str(r[0]): r for r in cur.fetchall()}

    stream_map: dict[tuple[str, str, str], list[SourceRef]] = {}
    if rows and caps["conversation_stream"] and caps["conversation_stream.host"] and caps["conversation_stream.event_id"]:
        hosts = sorted({str(r[1] or "") for r in rows.values() if r[1]})
        sessions = sorted({str(r[2] or "") for r in rows.values() if r[2]})
        eids: set[str] = set()
        for r in rows.values():
            if r[3]:
                eids.add(str(r[3]))
            if isinstance(r[4], list):
                for ev in r[4]:
                    if ev:
                        eids.add(str(ev))
        if hosts and sessions and eids:
            sel = _canonical_stream_select(caps)
            cur.execute(
                f"""
                SELECT {sel}
                  FROM public.conversation_stream s
                 WHERE s.host = ANY(%s)
                   AND s.session_id = ANY(%s)
                   AND s.event_id = ANY(%s)
                """,
                (hosts, sessions, sorted(eids)),
            )
            for r in cur.fetchall():
                sr = _stream_ref(r)
                stream_map.setdefault((sr.host, sr.session_id, sr.event_id), []).append(sr)

    for sid in sids:
        row = rows.get(sid)
        if row is None:
            out[sid] = _empty_result("assistant_delivery", sid)
            continue
        host, sess, trig = str(row[1] or ""), str(row[2] or ""), str(row[3] or "")
        ev_list = [str(e) for e in (row[4] if isinstance(row[4], list) else []) if str(e or "").strip()]
        if not ev_list:
            out[sid] = _empty_result(
                "assistant_delivery",
                sid,
                source_status=NO_SOURCE,
                validity_status="active",
                reason="empty_delivery_event_ids",
            )
            continue
        trig_hits = stream_map.get((host, sess, trig), [])
        ev_hits: list[SourceRef] = []
        missing_ev = 0
        ambig = len(trig_hits) > 1
        for ev in ev_list:
            hits = stream_map.get((host, sess, ev), [])
            if not hits:
                missing_ev += 1
            else:
                if len(hits) > 1:
                    ambig = True
                ev_hits.extend(hits)
        all_sources = tuple(trig_hits + ev_hits)
        if ambig:
            status, reason = SOURCE_AMBIGUOUS, "ambiguous_delivery_stream"
        elif len(trig_hits) == 1 and missing_ev == 0:
            status, reason = RESOLVE_OK, "delivery_stream_verified"
        elif trig_hits or ev_hits:
            status, reason = RESOLVE_PARTIAL, "partial_delivery_stream"
        else:
            status, reason = SOURCE_NOT_MAPPED, "unmapped_delivery_stream"
        out[sid] = ResolvedEvidence(
            artifact_kind="assistant_delivery",
            artifact_id=sid,
            version="",
            source_status=status,
            sources=all_sources,
            roles=tuple(sorted({s.role for s in all_sources if s.role})),
            validity_status="active",
            recorded_at=_iso_utc(row[5]),
            relations=(),
            scope=_missing_scope("no_scope_column"),
            reason=reason,
            scoped_read_allowed=False,
            egress_allowed=False,
        )
    return out


def _resolve_explicit_memories(
    cur: Any, memory_ids: Sequence[str], caps: dict[str, bool]
) -> dict[str, ResolvedEvidence]:
    out: dict[str, ResolvedEvidence] = {}
    mids = sorted({str(m) for m in memory_ids if m})
    if not mids or not caps["explicit_memories"]:
        return out

    cur.execute(
        """
        SELECT memory_id, provenance, status, created_at, updated_at
          FROM public.explicit_memories
         WHERE memory_id = ANY(%s)
        """,
        (mids,),
    )
    mem_rows = {str(r[0]): r for r in cur.fetchall()}

    rels_by_mem: dict[str, list[dict[str, str]]] = {}
    targets_of_corr: set[str] = set()
    superseded_ids: set[str] = set()
    withdrawn_ids: set[str] = set()
    if caps["memory_relations"]:
        cur.execute(
            """
            SELECT relation_id, relation_type, from_memory_id, to_memory_id
              FROM public.memory_relations
             WHERE from_memory_id = ANY(%s) OR to_memory_id = ANY(%s)
            """,
            (mids, mids),
        )
        for rid, rtype, fmid, tmid in cur.fetchall():
            rel = {
                "relation_id": str(rid),
                "relation_type": str(rtype),
                "from_memory_id": str(fmid),
                "to_memory_id": str(tmid or ""),
            }
            if fmid in mem_rows:
                rels_by_mem.setdefault(str(fmid), []).append(rel)
                if rtype == "supersedes":
                    superseded_ids.add(str(fmid))
                elif rtype == "withdraws":
                    withdrawn_ids.add(str(fmid))
            if tmid and tmid in mem_rows:
                rels_by_mem.setdefault(str(tmid), []).append(rel)
                targets_of_corr.add(str(tmid))

    # Batch resolve source_conversation_stream_id & source_qa_id literals.
    stream_ids_to_check: set[int] = set()
    qa_ids_to_check: set[int] = set()
    parsed_inputs: dict[str, tuple[Any, Any]] = {}
    for mid, row in mem_rows.items():
        prov = _as_dict(row[1]) or {}
        raw_s = prov.get("source_conversation_stream_id")
        raw_q = prov.get("source_qa_id")
        parsed_inputs[mid] = (raw_s, raw_q)
        if raw_s is not None and _ams._is_source_id_literal(raw_s):
            stream_ids_to_check.add(int(raw_s))
        if raw_q is not None and _ams._is_source_id_literal(raw_q):
            qa_ids_to_check.add(int(raw_q))

    stream_to_qa: dict[int, tuple[str, list[int]]] = {}
    if stream_ids_to_check and caps["conversation_stream"] and caps["qa_pairs"]:
        if caps["conversation_stream.host"] and caps["conversation_stream.event_id"]:
            has_qa_canonical = bool(caps.get("qa_pairs.source_host") and caps.get("qa_pairs.source_event_id"))
            if has_qa_canonical:
                cur.execute(
                    f"""
                    SELECT s.id, s.role, s.host, s.session_id, s.event_id,
                           array_agg(DISTINCT q.id) FILTER (WHERE q.id IS NOT NULL)
                      FROM public.conversation_stream s
                      LEFT JOIN public.qa_pairs q
                        ON {_CANONICAL_STREAM_MATCH_SQL}
                       AND (
                           (q.source_host = s.host AND q.session_id = s.session_id AND q.source_event_id = s.event_id)
                           OR ((q.source_host IS NULL OR q.source_event_id IS NULL)
                               AND q.source_id IN (
                                   'qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
                                   'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id
                               ))
                       )
                     WHERE s.id = ANY(%s)
                     GROUP BY s.id, s.role, s.host, s.session_id, s.event_id
                    """,
                    (sorted(stream_ids_to_check),),
                )
            else:
                cur.execute(
                    f"""
                    SELECT s.id, s.role, s.host, s.session_id, s.event_id,
                           array_agg(q.id) FILTER (WHERE q.id IS NOT NULL)
                      FROM public.conversation_stream s
                      LEFT JOIN LATERAL (
                          VALUES
                              ('qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id),
                              ('qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id)
                      ) AS v(source_id) ON {_CANONICAL_STREAM_MATCH_SQL}
                      LEFT JOIN public.qa_pairs q ON q.source_id = v.source_id
                     WHERE s.id = ANY(%s)
                     GROUP BY s.id, s.role, s.host, s.session_id, s.event_id
                    """,
                    (sorted(stream_ids_to_check),),
                )
            for sid_int, role, *_rest, qids in cur.fetchall():
                qlist = sorted({int(x) for x in (qids or []) if x is not None})
                if str(role or "") != "user" or not qlist:
                    stream_to_qa[int(sid_int)] = (SOURCE_NOT_MAPPED, [])
                elif len(qlist) > 1:
                    stream_to_qa[int(sid_int)] = (SOURCE_AMBIGUOUS, qlist)
                else:
                    stream_to_qa[int(sid_int)] = (RESOLVE_OK, qlist)
                    qa_ids_to_check.update(qlist)

    qa_resolved = _resolve_qas_map(cur, sorted(qa_ids_to_check), caps) if qa_ids_to_check else {}

    for mid in mids:
        row = mem_rows.get(mid)
        if row is None:
            out[mid] = _empty_result("explicit_memory", mid)
            continue
        prov_raw = row[1]
        status_col = str(row[2] or "active")
        scope_attr = classify_explicit_scope(
            prov_raw, is_correction_target=(mid in targets_of_corr)
        )
        raw_s, raw_q = parsed_inputs[mid]

        source_status = NO_SOURCE
        sources: tuple[SourceRef, ...] = ()
        reason = "no_source_declared"

        if raw_s is not None or raw_q is not None:
            s_code: str | None = None
            s_qids: list[int] = []
            q_code: str | None = None
            q_qids: list[int] = []
            if raw_s is not None:
                if not _ams._is_source_id_literal(raw_s):
                    s_code = SOURCE_NOT_MAPPED
                else:
                    s_code, s_qids = stream_to_qa.get(int(raw_s), (SOURCE_NOT_MAPPED, []))
            if raw_q is not None:
                if not _ams._is_source_id_literal(raw_q):
                    q_code = SOURCE_NOT_MAPPED
                elif int(raw_q) not in qa_resolved or qa_resolved[int(raw_q)].validity_status == "missing":
                    q_code = SOURCE_NOT_MAPPED
                else:
                    q_code, q_qids = RESOLVE_OK, [int(raw_q)]

            if s_code and s_code != RESOLVE_OK:
                source_status, reason = s_code, "stream_source_unresolved"
            elif q_code and q_code != RESOLVE_OK:
                source_status, reason = q_code, "qa_source_unresolved"
            elif s_code == RESOLVE_OK and q_code == RESOLVE_OK and s_qids != q_qids:
                source_status, reason = SOURCE_IDENTITY_CONFLICT, "stream_qa_mismatch"
            else:
                target_qids = s_qids if s_code == RESOLVE_OK else q_qids
                ev = qa_resolved.get(target_qids[0]) if target_qids else None
                if ev is None:
                    source_status, reason = SOURCE_NOT_MAPPED, "qa_missing"
                else:
                    source_status = ev.source_status
                    sources = ev.sources
                    reason = ev.reason

        if mid in withdrawn_ids:
            validity = "withdrawn"
        elif mid in superseded_ids:
            validity = "superseded"
        elif status_col == "archived":
            validity = "archived"
        else:
            validity = "active"

        source_bad = source_status in (SOURCE_AMBIGUOUS, SOURCE_IDENTITY_CONFLICT)
        scoped_ok = (
            scope_attr.status in (SCOPE_VERIFIED, SCOPE_LEGACY_UNSCOPED)
        ) and not source_bad
        egress_ok = scoped_ok and scope_attr.scope == "global"
        out[mid] = ResolvedEvidence(
            artifact_kind="explicit_memory",
            artifact_id=mid,
            version="",
            source_status=source_status,
            sources=sources,
            roles=tuple(sorted({s.role for s in sources if s.role})),
            validity_status=validity,
            recorded_at=_iso_utc(row[3]),
            relations=tuple(rels_by_mem.get(mid, ())),
            scope=scope_attr,
            reason=reason,
            scoped_read_allowed=scoped_ok,
            egress_allowed=egress_ok,
        )
    return out


def _resolve_topic_claims(
    cur: Any, claim_ids: Sequence[str], caps: dict[str, bool]
) -> dict[str, ResolvedEvidence]:
    out: dict[str, ResolvedEvidence] = {}
    cids = sorted({str(c) for c in claim_ids if c})
    if not cids or not caps["topic_claims"]:
        return out

    cur.execute(
        """
        SELECT c.claim_id, c.topic_id, c.kind, c.status, c.replaced_by_claim_id,
               c.created_at, t.status
          FROM public.topic_claims c
          LEFT JOIN public.topics t ON t.topic_id = c.topic_id
         WHERE c.claim_id = ANY(%s)
        """,
        (cids,),
    )
    claim_rows = {str(r[0]): r for r in cur.fetchall()}

    sup_map: dict[str, list[int]] = {}
    all_qids: set[int] = set()
    if caps["topic_claim_evidence"]:
        cur.execute(
            """
            SELECT claim_id, qa_id
              FROM public.topic_claim_evidence
             WHERE claim_id = ANY(%s) AND relation = 'supports'
            """,
            (cids,),
        )
        for cid, qid in cur.fetchall():
            sup_map.setdefault(str(cid), []).append(int(qid))
            all_qids.add(int(qid))

    inv_topics: set[str] = set()
    if caps["derived_memory_invalidations"]:
        tids = sorted({str(r[1]) for r in claim_rows.values() if r[1]})
        if tids:
            cur.execute(
                """
                SELECT DISTINCT derived_id
                  FROM public.derived_memory_invalidations
                 WHERE derived_kind = 'topic' AND derived_id = ANY(%s)
                """,
                (tids,),
            )
            inv_topics = {str(r[0]) for r in cur.fetchall()}

    qa_map = _resolve_qas_map(cur, sorted(all_qids), caps) if all_qids else {}

    for cid in cids:
        row = claim_rows.get(cid)
        if row is None:
            out[cid] = _empty_result("topic_claim", cid)
            continue
        tid, ckind, cstatus, repl, created_at, tstatus = (
            str(row[1] or ""),
            str(row[2] or ""),
            str(row[3] or ""),
            str(row[4] or ""),
            row[5],
            str(row[6] or ""),
        )
        qids = sorted(set(sup_map.get(cid, ())))
        rels: tuple[dict[str, str], ...] = (
            ({"relation_type": "replaced_by", "to_claim_id": repl},)
            if repl
            else ()
        )
        if not qids:
            status = NO_SOURCE
            reason = "legacy_seed_no_supports" if ckind == "legacy_seed" else "no_supports_evidence"
            sources: tuple[SourceRef, ...] = ()
        else:
            ev_list = [qa_map[q] for q in qids if q in qa_map]
            sources = tuple(s for ev in ev_list for s in ev.sources)
            ok_n = sum(1 for ev in ev_list if ev.source_status == RESOLVE_OK)
            ambig_n = sum(1 for ev in ev_list if ev.source_status == SOURCE_AMBIGUOUS)
            if ambig_n:
                status, reason = SOURCE_AMBIGUOUS, "ambiguous_claim_qa_stream"
            elif ok_n == len(qids):
                status, reason = RESOLVE_OK, "claim_supports_verified"
            elif ok_n > 0:
                status, reason = RESOLVE_PARTIAL, "partial_claim_supports"
            else:
                status, reason = SOURCE_NOT_MAPPED, "unmapped_or_dangling_qa"

        if tid in inv_topics:
            validity = "invalidated"
        elif cstatus != "active":
            validity = cstatus or "superseded"
        elif tstatus and tstatus != "active":
            validity = tstatus
        else:
            validity = "active"

        out[cid] = ResolvedEvidence(
            artifact_kind="topic_claim",
            artifact_id=cid,
            version="",
            source_status=status,
            sources=sources,
            roles=tuple(sorted({s.role for s in sources if s.role})),
            validity_status=validity,
            recorded_at=_iso_utc(created_at),
            relations=rels,
            scope=_missing_scope("no_scope_column"),
            reason=reason,
            scoped_read_allowed=False,
            egress_allowed=False,
        )
    return out


def _resolve_topics(
    cur: Any, topic_ids: Sequence[str], caps: dict[str, bool]
) -> dict[str, ResolvedEvidence]:
    out: dict[str, ResolvedEvidence] = {}
    tids = sorted({str(t) for t in topic_ids if t})
    if not tids or not caps["topics"]:
        return out

    cur.execute(
        "SELECT topic_id, status, created_at FROM public.topics WHERE topic_id = ANY(%s)",
        (tids,),
    )
    topic_rows = {str(r[0]): r for r in cur.fetchall()}

    inv_topics: set[str] = set()
    if caps["derived_memory_invalidations"]:
        cur.execute(
            """
            SELECT DISTINCT derived_id
              FROM public.derived_memory_invalidations
             WHERE derived_kind = 'topic' AND derived_id = ANY(%s)
            """,
            (tids,),
        )
        inv_topics = {str(r[0]) for r in cur.fetchall()}

    topic_qas: dict[str, set[int]] = {}
    if caps["topic_claim_evidence"]:
        cur.execute(
            """
            SELECT e.topic_id, e.qa_id
              FROM public.topic_claim_evidence e
              JOIN public.topic_claims c ON c.claim_id = e.claim_id AND c.topic_id = e.topic_id
             WHERE e.topic_id = ANY(%s) AND e.relation = 'supports' AND c.status = 'active'
            """,
            (tids,),
        )
        for tid, qid in cur.fetchall():
            topic_qas.setdefault(str(tid), set()).add(int(qid))

    if caps["topic_entries"]:
        cur.execute(
            """
            SELECT topic_id, source_qa_id
              FROM public.topic_entries
             WHERE topic_id = ANY(%s) AND source_qa_id IS NOT NULL
            """,
            (tids,),
        )
        for tid, qid in cur.fetchall():
            topic_qas.setdefault(str(tid), set()).add(int(qid))

    all_qids = sorted({q for qs in topic_qas.values() for q in qs})
    qa_map = _resolve_qas_map(cur, all_qids, caps) if all_qids else {}

    for tid in tids:
        row = topic_rows.get(tid)
        if row is None:
            out[tid] = _empty_result("topic", tid)
            continue
        qids = sorted(topic_qas.get(tid, ()))
        if not qids:
            status, reason, sources = NO_SOURCE, "topic_no_qa_links", ()
        else:
            ev_list = [qa_map[q] for q in qids if q in qa_map]
            sources = tuple(s for ev in ev_list for s in ev.sources)
            ok_n = sum(1 for ev in ev_list if ev.source_status == RESOLVE_OK)
            if ok_n == len(qids):
                status, reason = RESOLVE_OK, "topic_qa_links_verified"
            elif ok_n > 0:
                status, reason = RESOLVE_PARTIAL, "partial_topic_qa_links"
            else:
                status, reason = SOURCE_NOT_MAPPED, "unmapped_topic_qa_links"
        validity = "invalidated" if tid in inv_topics else str(row[1] or "active")
        out[tid] = ResolvedEvidence(
            artifact_kind="topic",
            artifact_id=tid,
            version="",
            source_status=status,
            sources=sources,
            roles=tuple(sorted({s.role for s in sources if s.role})),
            validity_status=validity,
            recorded_at=_iso_utc(row[2]),
            relations=(),
            scope=_missing_scope("no_scope_column"),
            reason=reason,
            scoped_read_allowed=False,
            egress_allowed=False,
        )
    return out


def _resolve_observation_notes(
    cur: Any, note_ids: Sequence[int], caps: dict[str, bool]
) -> dict[int, ResolvedEvidence]:
    out: dict[int, ResolvedEvidence] = {}
    nids = sorted({int(n) for n in note_ids})
    if not nids or not caps["observation_notes"]:
        return out

    cur.execute(
        """
        SELECT id, version, source_qa_range IS NOT NULL AND NOT isempty(source_qa_range),
               created_at
          FROM public.observation_notes
         WHERE id = ANY(%s)
        """,
        (nids,),
    )
    rows = {int(r[0]): r for r in cur.fetchall()}

    inv_ids: set[str] = set()
    if caps["derived_memory_invalidations"]:
        cur.execute(
            """
            SELECT DISTINCT derived_id
              FROM public.derived_memory_invalidations
             WHERE derived_kind = 'observer_note' AND derived_id = ANY(%s)
            """,
            ([str(n) for n in nids],),
        )
        inv_ids = {str(r[0]) for r in cur.fetchall()}

    for nid in nids:
        row = rows.get(nid)
        if row is None:
            out[nid] = _empty_result("observation_note", str(nid))
            continue
        has_range = bool(row[2])
        out[nid] = ResolvedEvidence(
            artifact_kind="observation_note",
            artifact_id=str(nid),
            version=str(row[1] or ""),
            source_status=RESOLVE_PARTIAL if has_range else NO_SOURCE,
            sources=(),
            roles=(),
            validity_status="invalidated" if str(nid) in inv_ids else "active",
            recorded_at=_iso_utc(row[3]),
            relations=(),
            scope=_missing_scope("no_scope_column"),
            reason="coarse_qa_range" if has_range else "no_source_qa_range",
            scoped_read_allowed=False,
            egress_allowed=False,
        )
    return out


def _resolve_yin_rows(
    cur: Any,
    *,
    kind: str,
    ids: Sequence[str],
    caps: dict[str, bool],
) -> dict[str, ResolvedEvidence]:
    out: dict[str, ResolvedEvidence] = {}
    if not ids or not caps[kind if kind == "yin" else "yin_paragraphs"]:
        return out

    if kind == "yin":
        versions = sorted({str(i) for i in ids if i})
        cur.execute(
            "SELECT version, content, created_at, is_current FROM public.yin WHERE version = ANY(%s)",
            (versions,),
        )
        rows = {str(r[0]): (str(r[0]), str(r[1] or ""), r[2], bool(r[3])) for r in cur.fetchall()}
    else:
        pids = sorted({int(i) for i in ids})
        cur.execute(
            "SELECT id, yin_version, content, created_at FROM public.yin_paragraphs WHERE id = ANY(%s)",
            (pids,),
        )
        rows = {str(int(r[0])): (str(r[1] or ""), str(r[2] or ""), r[3], True) for r in cur.fetchall()}

    all_refs: set[int] = set()
    refs_by_id: dict[str, set[int]] = {}
    for key, (_, content, _, _) in rows.items():
        refs = _rev.references(content)
        refs_by_id[key] = refs
        all_refs.update(refs)

    rev_rows: dict[int, tuple[str, str, str, list[int]]] = {}
    heads: dict[tuple[str, str], tuple[int, str]] = {}
    claim_status: dict[tuple[str, str], str] = {}
    all_qids: set[int] = set()
    if all_refs and caps["yin_topic_revisions"]:
        cur.execute(
            """
            SELECT revision_id, topic_id, claim_id, fingerprint, qa_ids
              FROM public.yin_topic_revisions
             WHERE revision_id = ANY(%s) AND revision_kind = 'active'
            """,
            (sorted(all_refs),),
        )
        topics_seen: set[str] = set()
        for rid, tid, cid, fp, qids in cur.fetchall():
            qlist = [int(q) for q in (qids or []) if q is not None]
            rev_rows[int(rid)] = (str(tid), str(cid), str(fp), qlist)
            topics_seen.add(str(tid))
            all_qids.update(qlist)
        if topics_seen:
            heads = _rev._heads(cur, sorted(topics_seen))
            if caps["topic_claims"]:
                cur.execute(
                    """
                    SELECT topic_id, claim_id, status
                      FROM public.topic_claims
                     WHERE topic_id = ANY(%s)
                    """,
                    (sorted(topics_seen),),
                )
                for tid, cid, st in cur.fetchall():
                    claim_status[(str(tid), str(cid))] = str(st or "")

    qa_map = _resolve_qas_map(cur, sorted(all_qids), caps) if all_qids else {}

    for key in [str(i) for i in ids]:
        row = rows.get(key)
        if row is None:
            out[key] = _empty_result(kind, key)
            continue
        version, _, created_at, is_current = row
        refs = refs_by_id.get(key, set())
        if not refs:
            out[key] = ResolvedEvidence(
                artifact_kind=kind,
                artifact_id=key,
                version=version,
                source_status=NO_SOURCE,
                sources=(),
                roles=(),
                validity_status="active" if is_current else "historical",
                recorded_at=_iso_utc(created_at),
                relations=(),
                scope=_missing_scope("no_scope_column"),
                reason="unmarked_legacy_yin",
                scoped_read_allowed=False,
                egress_allowed=False,
            )
            continue

        valid_refs = 0
        stale_or_missing = 0
        collected_sources: list[SourceRef] = []
        for rid in sorted(refs):
            rinfo = rev_rows.get(rid)
            if not rinfo:
                stale_or_missing += 1
                continue
            tid, cid, fp, qids = rinfo
            head = heads.get((tid, cid))
            cst = claim_status.get((tid, cid), "active")
            if head != (rid, fp) or cst != "active":
                stale_or_missing += 1
                continue
            valid_refs += 1
            for q in qids:
                ev = qa_map.get(q)
                if ev:
                    collected_sources.extend(ev.sources)

        if valid_refs == len(refs) and collected_sources:
            status, reason = RESOLVE_OK, "yin_citations_verified"
        elif valid_refs > 0:
            status, reason = RESOLVE_PARTIAL, "partial_or_unmapped_yin_citations"
        else:
            status, reason = SOURCE_NOT_MAPPED, "stale_or_dangling_yin_citations"
        validity = "stale" if stale_or_missing and not valid_refs else ("active" if is_current else "historical")
        out[key] = ResolvedEvidence(
            artifact_kind=kind,
            artifact_id=key,
            version=version,
            source_status=status,
            sources=tuple(collected_sources),
            roles=tuple(sorted({s.role for s in collected_sources if s.role})),
            validity_status=validity,
            recorded_at=_iso_utc(created_at),
            relations=(),
            scope=_missing_scope("no_scope_column"),
            reason=reason,
            scoped_read_allowed=False,
            egress_allowed=False,
        )
    return out


def resolve_batch(
    cur: Any, items: Sequence[tuple[str, str] | str]
) -> list[ResolvedEvidence]:
    """Resolve a mixed batch of memory artifacts without N+1 queries."""
    if not items:
        return []
    parsed = [parse_artifact_ref(it) for it in items]
    caps = _schema_capabilities(cur)

    grouped: dict[str, list[str]] = {}
    for kind, ident in parsed:
        grouped.setdefault(kind, []).append(ident)

    results: dict[tuple[str, str], ResolvedEvidence] = {}

    if "qa" in grouped:
        q_ints: list[int] = []
        for ident in grouped["qa"]:
            if _ams._is_source_id_literal(ident):
                q_ints.append(int(ident))
            else:
                results[("qa", ident)] = _empty_result("qa", ident, reason="invalid_qa_id")
        for qid, ev in _resolve_qas_map(cur, q_ints, caps).items():
            results[("qa", str(qid))] = ev

    if "assistant_delivery" in grouped:
        for sid, ev in _resolve_deliveries(cur, grouped["assistant_delivery"], caps).items():
            results[("assistant_delivery", sid)] = ev

    if "explicit_memory" in grouped:
        for mid, ev in _resolve_explicit_memories(cur, grouped["explicit_memory"], caps).items():
            results[("explicit_memory", mid)] = ev

    if "topic_claim" in grouped:
        for cid, ev in _resolve_topic_claims(cur, grouped["topic_claim"], caps).items():
            results[("topic_claim", cid)] = ev

    if "topic" in grouped:
        for tid, ev in _resolve_topics(cur, grouped["topic"], caps).items():
            results[("topic", tid)] = ev

    if "observation_note" in grouped:
        n_ints: list[int] = []
        for ident in grouped["observation_note"]:
            if _ams._is_source_id_literal(ident):
                n_ints.append(int(ident))
            else:
                results[("observation_note", ident)] = _empty_result(
                    "observation_note", ident, reason="invalid_note_id"
                )
        for nid, ev in _resolve_observation_notes(cur, n_ints, caps).items():
            results[("observation_note", str(nid))] = ev

    if "yin" in grouped:
        for key, ev in _resolve_yin_rows(cur, kind="yin", ids=grouped["yin"], caps=caps).items():
            results[("yin", key)] = ev

    if "yin_paragraph" in grouped:
        p_strs: list[str] = []
        for ident in grouped["yin_paragraph"]:
            if _ams._is_source_id_literal(ident):
                p_strs.append(str(int(ident)))
            else:
                results[("yin_paragraph", ident)] = _empty_result(
                    "yin_paragraph", ident, reason="invalid_yin_paragraph_id"
                )
        for key, ev in _resolve_yin_rows(
            cur, kind="yin_paragraph", ids=p_strs, caps=caps
        ).items():
            results[("yin_paragraph", key)] = ev

    out: list[ResolvedEvidence] = []
    for kind, ident in parsed:
        out.append(
            results.get((kind, ident))
            or _empty_result(kind, ident, reason="unsupported_or_missing")
        )
    return out


# ── Database-wide read-only aggregate coverage ────────────────────────────


def _audit_conversation_stream(cur: Any, caps: dict[str, bool]) -> dict[str, Any] | None:
    if not caps["conversation_stream"]:
        return None
    host_ok = caps["conversation_stream.host"]
    ev_ok = caps["conversation_stream.event_id"]
    ht_ok = caps["conversation_stream.host_turn_id"]
    ss_ok = caps["conversation_stream.session_source"]

    host_real = "COUNT(*) FILTER (WHERE btrim(COALESCE(host, '')) <> '' AND lower(btrim(host)) <> 'legacy')" if host_ok else "0"
    host_leg = "COUNT(*) FILTER (WHERE lower(btrim(COALESCE(host, ''))) = 'legacy')" if host_ok else "0"
    host_miss = "COUNT(*) FILTER (WHERE btrim(COALESCE(host, '')) = '')" if host_ok else "COUNT(*)"
    ev_cnt = "COUNT(*) FILTER (WHERE btrim(COALESCE(event_id, '')) <> '')" if ev_ok else "0"
    f2_cnt = (
        "COUNT(*) FILTER (WHERE btrim(COALESCE(host, '')) <> '' AND btrim(COALESCE(session_id, '')) <> '' AND btrim(COALESCE(event_id, '')) <> '')"
        if (host_ok and ev_ok)
        else "0"
    )
    ht_cnt = "COUNT(*) FILTER (WHERE btrim(COALESCE(host_turn_id, '')) <> '')" if ht_ok else "0"
    if ss_ok:
        human_ss = tuple(sorted(VALID_HUMAN_SESSION_SOURCES))
        mach_ss = tuple(sorted(MACHINE_SESSION_SOURCES))
        ss_expr = (
            "COUNT(*) FILTER (WHERE lower(btrim(COALESCE(session_source, ''))) = ANY(%s)), "
            "COUNT(*) FILTER (WHERE lower(btrim(COALESCE(session_source, ''))) = ANY(%s)), "
            "COUNT(*) FILTER (WHERE btrim(COALESCE(session_source, '')) <> '' "
            "AND NOT (lower(btrim(session_source)) = ANY(%s)) "
            "AND NOT (lower(btrim(session_source)) = ANY(%s))), "
            "COUNT(*) FILTER (WHERE btrim(COALESCE(session_source, '')) = '')"
        )
        params: tuple[Any, ...] = (list(human_ss), list(mach_ss), list(human_ss), list(mach_ss))
    else:
        ss_expr = "0, 0, 0, COUNT(*)"
        params = ()

    cur.execute(
        f"""
        SELECT COUNT(*),
               {host_real}, {host_leg}, {host_miss},
               {ev_cnt}, {f2_cnt}, {ht_cnt},
               {ss_expr},
               COUNT(*) FILTER (WHERE role = 'user'),
               COUNT(*) FILTER (WHERE role = 'assistant'),
               COUNT(*) FILTER (WHERE LEFT(COALESCE(role, ''), 11) = 'host_event:'),
               COUNT(*) FILTER (WHERE role IS NULL OR (role NOT IN ('user', 'assistant') AND LEFT(COALESCE(role, ''), 11) <> 'host_event:'))
          FROM public.conversation_stream
        """,
        params,
    )
    row = cur.fetchone()
    total = int(row[0])

    collisions = 0
    if host_ok:
        cur.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT session_id
                  FROM public.conversation_stream
                 WHERE btrim(COALESCE(session_id, '')) <> ''
                 GROUP BY session_id
                HAVING COUNT(DISTINCT COALESCE(NULLIF(lower(btrim(host)), ''), 'legacy')) > 1
            ) s
            """
        )
        collisions = int(cur.fetchone()[0])

    scope_counts = {
        "verified": 0,
        "legacy_unscoped": 0,
        "missing": total,
        "invalid": 0,
        "conflict": 0,
    }
    if caps.get("conversation_stream.scope"):
        cur.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE (
                    lower(btrim(COALESCE(scope, ''))) = 'global'
                    OR (lower(btrim(COALESCE(scope, ''))) = 'project' AND btrim(COALESCE(project_id, '')) <> '')
                    OR (lower(btrim(COALESCE(scope, ''))) = 'agent' AND btrim(COALESCE(agent_id, '')) <> '')
                    OR (lower(btrim(COALESCE(scope, ''))) = 'session' AND btrim(COALESCE(session_id, '')) <> '')
                )),
                COUNT(*) FILTER (WHERE btrim(COALESCE(scope, '')) = '' AND btrim(COALESCE(project_id, '')) = '' AND btrim(COALESCE(agent_id, '')) = '')
              FROM public.conversation_stream
            """
        )
        s_ver, s_miss = [int(x) for x in cur.fetchone()]
        scope_counts = {
            "verified": s_ver,
            "legacy_unscoped": 0,
            "missing": s_miss,
            "invalid": max(0, total - s_ver - s_miss),
            "conflict": 0,
        }

    return {
        "total": total,
        "with_real_host": int(row[1]),
        "with_legacy_host": int(row[2]),
        "missing_host": int(row[3]),
        "with_event_id": int(row[4]),
        "complete_f2_identity": int(row[5]),
        "with_host_turn_id": int(row[6]),
        "session_source": {
            "human_verified": int(row[7]),
            "machine": int(row[8]),
            "other": int(row[9]),
            "null": int(row[10]),
        },
        "roles": {
            "user": int(row[11]),
            "assistant": int(row[12]),
            "host_event": int(row[13]),
            "other": int(row[14]),
        },
        "cross_host_session_id_collisions": collisions,
        "scope_attribution": scope_counts,
    }


def _audit_qa_pairs(cur: Any, caps: dict[str, bool]) -> dict[str, Any] | None:
    if not caps["qa_pairs"]:
        return None
    merged_ok = caps["qa_pairs.merged_event_ids"]
    merged_expr = (
        "COUNT(*) FILTER (WHERE jsonb_typeof(merged_event_ids) = 'array' AND jsonb_array_length(merged_event_ids) > 0)"
        if merged_ok
        else "0"
    )
    cur.execute(
        f"""
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE btrim(COALESCE(answer, '')) <> ''),
               COUNT(*) FILTER (WHERE btrim(COALESCE(answer, '')) = ''),
               {merged_expr}
          FROM public.qa_pairs
        """
    )
    total, with_ans, empty_ans, with_merged = [int(x) for x in cur.fetchone()]

    cur.execute("SELECT source_id, session_id FROM public.qa_pairs")
    fmt_counts = {
        "canonical_sync": 0,
        "canonical_import": 0,
        "legacy_sync": 0,
        "legacy_import": 0,
        "missing": 0,
        "other": 0,
    }
    for sid, sess in cur.fetchall():
        fmt_counts[classify_qa_source_id(sid, sess)] += 1

    resolvable = ambiguous = unmapped = 0
    if caps["conversation_stream"] and caps["conversation_stream.host"] and caps["conversation_stream.event_id"]:
        has_qa_canonical = bool(caps.get("qa_pairs.source_host") and caps.get("qa_pairs.source_event_id"))
        if has_qa_canonical:
            joined_cte = f"""
            joined AS (
                SELECT DISTINCT q.id AS qa_id,
                       s.id AS stream_id
                  FROM public.qa_pairs q
                  JOIN public.conversation_stream s
                    ON s.role = 'user'
                   AND {_CANONICAL_STREAM_MATCH_SQL}
                   AND (
                       (q.source_host = s.host AND q.session_id = s.session_id AND q.source_event_id = s.event_id)
                       OR ((q.source_host IS NULL OR q.source_event_id IS NULL)
                           AND q.source_id IN (
                               'qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
                               'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id
                           ))
                   )
            )"""
        else:
            joined_cte = f"""
            stream_keys AS (
                SELECT s.id AS stream_id,
                       v.source_id
                  FROM public.conversation_stream s
                  CROSS JOIN LATERAL (
                      VALUES
                          ('qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id),
                          ('qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id)
                  ) AS v(source_id)
                 WHERE s.role = 'user'
                   AND {_CANONICAL_STREAM_MATCH_SQL}
            ),
            joined AS (
                SELECT q.id AS qa_id,
                       k.stream_id
                  FROM public.qa_pairs q
                  JOIN stream_keys k ON k.source_id = q.source_id
            )"""
        cur.execute(
            f"""
            WITH {joined_cte},
            ambiguous_streams AS (
                SELECT stream_id
                  FROM joined
                 GROUP BY stream_id
                HAVING COUNT(DISTINCT qa_id) > 1
            ),
            per_qa AS (
                SELECT j.qa_id,
                       COUNT(DISTINCT j.stream_id) AS user_hits,
                       COALESCE(bool_or(a.stream_id IS NOT NULL), FALSE) AS is_ambig
                  FROM joined j
                  LEFT JOIN ambiguous_streams a ON a.stream_id = j.stream_id
                 GROUP BY j.qa_id
            )
            SELECT COUNT(*) FILTER (WHERE COALESCE(p.user_hits, 0) = 1 AND NOT COALESCE(p.is_ambig, FALSE)),
                   COUNT(*) FILTER (WHERE COALESCE(p.user_hits, 0) > 1 OR (COALESCE(p.user_hits, 0) >= 1 AND COALESCE(p.is_ambig, FALSE))),
                   COUNT(*) FILTER (WHERE COALESCE(p.user_hits, 0) = 0 AND btrim(COALESCE(q.source_id, '')) <> '')
              FROM public.qa_pairs q
              LEFT JOIN per_qa p ON p.qa_id = q.id
            """
        )
        resolvable, ambiguous, unmapped = [int(x) for x in cur.fetchone()]
    else:
        unmapped = total - fmt_counts["missing"]

    inv_cnt = 0
    if caps["derived_memory_invalidations"]:
        cur.execute(
            """
            SELECT COUNT(DISTINCT q.id)
              FROM public.qa_pairs q
              JOIN public.derived_memory_invalidations d ON d.canonical_qa_id = q.id
            """
        )
        inv_cnt = int(cur.fetchone()[0])

    qa_scope_counts = {"verified": 0, "missing": total, "invalid": 0}
    if caps.get("qa_pairs.scope"):
        cur.execute(
            """
            SELECT
                COUNT(*) FILTER (WHERE (
                    lower(btrim(COALESCE(scope, ''))) = 'global'
                    OR (lower(btrim(COALESCE(scope, ''))) = 'project' AND btrim(COALESCE(project_id, '')) <> '')
                    OR (lower(btrim(COALESCE(scope, ''))) = 'agent' AND btrim(COALESCE(agent_id, '')) <> '')
                    OR (lower(btrim(COALESCE(scope, ''))) = 'session' AND btrim(COALESCE(session_id, '')) <> '')
                )),
                COUNT(*) FILTER (WHERE btrim(COALESCE(scope, '')) = '' AND btrim(COALESCE(project_id, '')) = '' AND btrim(COALESCE(agent_id, '')) = '')
              FROM public.qa_pairs
            """
        )
        q_ver, q_miss = [int(x) for x in cur.fetchone()]
        qa_scope_counts = {
            "verified": q_ver,
            "missing": q_miss,
            "invalid": max(0, total - q_ver - q_miss),
        }

    return {
        "total": total,
        "with_answer": with_ans,
        "unpaired_empty_answer": empty_ans,
        "source_id_format": fmt_counts,
        "stream_resolution": {
            "resolvable": resolvable,
            "ambiguous": ambiguous,
            "unmapped": unmapped,
            "no_source": fmt_counts["missing"],
        },
        "with_assistant_event_ids": with_merged,
        "invalidated": inv_cnt,
        "scope_attribution": qa_scope_counts,
    }


def _audit_deliveries(cur: Any, caps: dict[str, bool]) -> dict[str, Any] | None:
    if not caps["assistant_deliveries"]:
        return None
    cur.execute(
        "SELECT source_id, host, session_id, trigger_event_id, event_ids FROM public.assistant_deliveries"
    )
    rows = cur.fetchall()
    total = len(rows)
    if not rows:
        return {
            "total": 0,
            "trigger_resolvable": 0,
            "all_events_resolvable": 0,
            "partial_events_resolvable": 0,
            "events_unmapped": 0,
            "no_events": 0,
            "scope_attribution": {"missing": 0},
        }
    stream_counts: dict[tuple[str, str, str], int] = {}
    if caps["conversation_stream"] and caps["conversation_stream.host"] and caps["conversation_stream.event_id"]:
        hosts = sorted({str(r[1] or "") for r in rows if r[1]})
        sessions = sorted({str(r[2] or "") for r in rows if r[2]})
        if hosts and sessions:
            cur.execute(
                """
                SELECT host, session_id, event_id, COUNT(*)
                  FROM public.conversation_stream
                 WHERE host = ANY(%s)
                   AND session_id = ANY(%s)
                   AND btrim(COALESCE(event_id, '')) <> ''
                 GROUP BY host, session_id, event_id
                """,
                (hosts, sessions),
            )
            stream_counts = {(str(h), str(s), str(e)): int(c) for h, s, e, c in cur.fetchall()}

    trig_ok = all_ok = partial_ok = unmapped = no_ev = 0
    for _, host, sess, trig, ev_ids in rows:
        h, s, t = str(host or ""), str(sess or ""), str(trig or "")
        if stream_counts.get((h, s, t), 0) == 1:
            trig_ok += 1
        evs = [str(e) for e in (ev_ids if isinstance(ev_ids, list) else []) if str(e or "").strip()]
        if not evs:
            no_ev += 1
            continue
        found = sum(1 for e in evs if stream_counts.get((h, s, e), 0) >= 1)
        if found == len(evs):
            all_ok += 1
        elif found > 0:
            partial_ok += 1
        else:
            unmapped += 1
    return {
        "total": total,
        "trigger_resolvable": trig_ok,
        "all_events_resolvable": all_ok,
        "partial_events_resolvable": partial_ok,
        "events_unmapped": unmapped,
        "no_events": no_ev,
        "scope_attribution": {"missing": total},
    }


def _audit_explicit_memories(cur: Any, caps: dict[str, bool]) -> dict[str, Any] | None:
    if not caps["explicit_memories"]:
        return None
    cur.execute("SELECT memory_id, provenance, status FROM public.explicit_memories")
    rows = cur.fetchall()
    total = len(rows)
    active = sum(1 for _, _, st in rows if st == "active")
    archived = sum(1 for _, _, st in rows if st == "archived")

    sup_out = wdr_out = 0
    targets_of_corr: set[str] = set()
    if caps["memory_relations"]:
        cur.execute(
            """
            SELECT COUNT(*) FILTER (WHERE relation_type = 'supersedes'),
                   COUNT(*) FILTER (WHERE relation_type = 'withdraws')
              FROM public.memory_relations
            """
        )
        sup_out, wdr_out = [int(x) for x in cur.fetchone()]
        cur.execute(
            "SELECT DISTINCT to_memory_id FROM public.memory_relations WHERE to_memory_id IS NOT NULL"
        )
        targets_of_corr = {str(r[0]) for r in cur.fetchall()}

    scope_counts = {
        "verified": 0,
        "legacy_unscoped": 0,
        "missing_legacy_correction": 0,
        "invalid": 0,
    }
    for mid, prov, _ in rows:
        sc = classify_explicit_scope(prov, is_correction_target=(str(mid) in targets_of_corr))
        if sc.status == SCOPE_VERIFIED:
            scope_counts["verified"] += 1
        elif sc.status == SCOPE_LEGACY_UNSCOPED:
            scope_counts["legacy_unscoped"] += 1
        elif sc.status == SCOPE_MISSING:
            scope_counts["missing_legacy_correction"] += 1
        else:
            scope_counts["invalid"] += 1

    src_counts = {
        "ok": 0,
        "no_source": 0,
        "source_not_mapped": 0,
        "source_ambiguous": 0,
        "source_identity_conflict": 0,
    }
    if rows:
        resolved = _resolve_explicit_memories(cur, [str(r[0]) for r in rows], caps)
        for ev in resolved.values():
            key = ev.source_status.lower()
            if key in src_counts:
                src_counts[key] += 1
            else:
                src_counts["source_not_mapped"] += 1

    return {
        "total": total,
        "active": active,
        "archived": archived,
        "with_relations_out": {"supersedes": sup_out, "withdraws": wdr_out},
        "scope_attribution": scope_counts,
        "source_resolution": src_counts,
    }


def _audit_topic_claims(cur: Any, caps: dict[str, bool]) -> dict[str, Any] | None:
    if not caps["topic_claims"]:
        return None
    cur.execute(
        """
        SELECT COUNT(*) FILTER (WHERE status = 'active'),
               COUNT(*) FILTER (WHERE status = 'active' AND kind = 'legacy_seed'),
               COUNT(*) FILTER (WHERE status <> 'active')
          FROM public.topic_claims
        """
    )
    active_total, active_legacy, sup_total = [int(x) for x in cur.fetchone()]

    with_supports = with_canonical = with_unmapped_only = with_dangling = no_supports = 0
    if caps["topic_claim_evidence"]:
        cur.execute(
            """
            SELECT c.claim_id
              FROM public.topic_claims c
             WHERE c.status = 'active'
            """
        )
        cids = [str(r[0]) for r in cur.fetchall()]
        if cids:
            resolved = _resolve_topic_claims(cur, cids, caps)
            # Also detect dangling qa_ids directly in SQL.
            cur.execute(
                """
                SELECT DISTINCT e.claim_id
                  FROM public.topic_claim_evidence e
                  JOIN public.topic_claims c ON c.claim_id = e.claim_id
                  LEFT JOIN public.qa_pairs q ON q.id = e.qa_id
                 WHERE c.status = 'active' AND e.relation = 'supports' AND q.id IS NULL
                """
            )
            dangling_claims = {str(r[0]) for r in cur.fetchall()}
            for cid, ev in resolved.items():
                if cid in dangling_claims:
                    with_dangling += 1
                if ev.source_status == NO_SOURCE:
                    no_supports += 1
                else:
                    with_supports += 1
                    if ev.source_status in (RESOLVE_OK, RESOLVE_PARTIAL):
                        with_canonical += 1
                    else:
                        with_unmapped_only += 1
    else:
        no_supports = active_total

    inv_claims = 0
    if caps["derived_memory_invalidations"]:
        cur.execute(
            """
            SELECT COUNT(DISTINCT c.claim_id)
              FROM public.topic_claims c
              JOIN public.derived_memory_invalidations d
                ON d.derived_kind = 'topic' AND d.derived_id = c.topic_id
             WHERE c.status = 'active'
            """
        )
        inv_claims = int(cur.fetchone()[0])

    return {
        "active_total": active_total,
        "active_legacy_seed": active_legacy,
        "active_nonlegacy": active_total - active_legacy,
        "with_supports_qa": with_supports,
        "with_canonical_stream_qa": with_canonical,
        "with_unmapped_qa_only": with_unmapped_only,
        "with_dangling_qa": with_dangling,
        "no_supports": no_supports,
        "superseded_total": sup_total,
        "invalidated_topics_active_claims": inv_claims,
        "scope_attribution": {"missing": active_total},
    }


def _audit_topics(cur: Any, caps: dict[str, bool]) -> dict[str, Any] | None:
    if not caps["topics"]:
        return None
    cur.execute(
        "SELECT COUNT(*), COUNT(*) FILTER (WHERE status = 'active') FROM public.topics"
    )
    total, active = [int(x) for x in cur.fetchone()]

    with_claims = 0
    if caps["topic_claims"]:
        cur.execute(
            """
            SELECT COUNT(DISTINCT t.topic_id)
              FROM public.topics t
              JOIN public.topic_claims c ON c.topic_id = t.topic_id AND c.status = 'active'
             WHERE t.status = 'active'
            """
        )
        with_claims = int(cur.fetchone()[0])

    with_entry_qa = 0
    if caps["topic_entries"]:
        cur.execute(
            """
            SELECT COUNT(DISTINCT t.topic_id)
              FROM public.topics t
              JOIN public.topic_entries e ON e.topic_id = t.topic_id AND e.source_qa_id IS NOT NULL
             WHERE t.status = 'active'
            """
        )
        with_entry_qa = int(cur.fetchone()[0])

    inv = 0
    if caps["derived_memory_invalidations"]:
        cur.execute(
            """
            SELECT COUNT(DISTINCT t.topic_id)
              FROM public.topics t
              JOIN public.derived_memory_invalidations d
                ON d.derived_kind = 'topic' AND d.derived_id = t.topic_id
            """
        )
        inv = int(cur.fetchone()[0])

    return {
        "total": total,
        "active": active,
        "with_active_claims": with_claims,
        "with_entry_source_qa": with_entry_qa,
        "invalidated": inv,
        "scope_attribution": {"missing": active},
    }


def _audit_observation_notes(cur: Any, caps: dict[str, bool]) -> dict[str, Any] | None:
    if not caps["observation_notes"]:
        return None
    cur.execute(
        """
        SELECT COUNT(*),
               COUNT(*) FILTER (WHERE source_qa_range IS NOT NULL AND NOT isempty(source_qa_range)),
               COUNT(*) FILTER (WHERE source_qa_range IS NULL OR isempty(source_qa_range))
          FROM public.observation_notes
        """
    )
    total, with_range, without_range = [int(x) for x in cur.fetchone()]
    inv = 0
    if caps["derived_memory_invalidations"]:
        cur.execute(
            """
            SELECT COUNT(DISTINCT n.id)
              FROM public.observation_notes n
              JOIN public.derived_memory_invalidations d
                ON d.derived_kind = 'observer_note' AND d.derived_id = n.id::text
            """
        )
        inv = int(cur.fetchone()[0])
    return {
        "total": total,
        "with_source_qa_range": with_range,
        "without_source_qa_range": without_range,
        "invalidated": inv,
        "scope_attribution": {"missing": total},
    }


def _audit_yin(cur: Any, caps: dict[str, bool]) -> dict[str, Any] | None:
    if not caps["yin"]:
        return None
    cur.execute("SELECT COUNT(*), COUNT(*) FILTER (WHERE is_current) FROM public.yin")
    total, cur_cnt = [int(x) for x in cur.fetchone()]

    bullets = cited_lines = unconfirmed = valid_cites = invalid_cites = 0
    if cur_cnt:
        cur.execute("SELECT content FROM public.yin WHERE is_current")
        all_refs: set[int] = set()
        for (content,) in cur.fetchall():
            for line in str(content or "").splitlines():
                if not _rev._BULLET.match(line):
                    continue
                bullets += 1
                refs = _rev.references(line)
                if refs:
                    cited_lines += 1
                    all_refs.update(refs)
                elif _rev._UNKNOWN in line:
                    unconfirmed += 1
        if all_refs and caps["yin_topic_revisions"]:
            cur.execute(
                """
                SELECT revision_id, topic_id, claim_id, fingerprint
                  FROM public.yin_topic_revisions
                 WHERE revision_id = ANY(%s) AND revision_kind = 'active'
                """,
                (sorted(all_refs),),
            )
            found = {int(r[0]): (str(r[1]), str(r[2]), str(r[3])) for r in cur.fetchall()}
            tids = sorted({v[0] for v in found.values()})
            heads = _rev._heads(cur, tids) if tids else {}
            claim_status: dict[tuple[str, str], str] = {}
            if tids and caps["topic_claims"]:
                cur.execute(
                    "SELECT topic_id, claim_id, status FROM public.topic_claims WHERE topic_id = ANY(%s)",
                    (tids,),
                )
                claim_status = {(str(t), str(c)): str(st or "") for t, c, st in cur.fetchall()}
            for rid in all_refs:
                item = found.get(rid)
                cst = claim_status.get((item[0], item[1]), "active") if item else ""
                if item and cst == "active" and heads.get((item[0], item[1])) == (rid, item[2]):
                    valid_cites += 1
                else:
                    invalid_cites += 1
        elif all_refs:
            invalid_cites = len(all_refs)

    return {
        "total": total,
        "current_count": cur_cnt,
        "current_bullet_lines": bullets,
        "current_cited_lines": cited_lines,
        "current_unconfirmed_lines": unconfirmed,
        "current_citations_valid": valid_cites,
        "current_citations_invalid_or_stale": invalid_cites,
        "scope_attribution": {"missing": cur_cnt},
    }


def _audit_yin_paragraphs(cur: Any, caps: dict[str, bool]) -> dict[str, Any] | None:
    if not caps["yin_paragraphs"]:
        return None
    cur.execute("SELECT id, content FROM public.yin_paragraphs")
    rows = cur.fetchall()
    total = len(rows)
    with_cites = unmarked = valid_only = stale_or_dangling = 0
    all_refs: set[int] = set()
    row_refs: list[set[int]] = []
    for _, content in rows:
        refs = _rev.references(str(content or ""))
        row_refs.append(refs)
        if refs:
            with_cites += 1
            all_refs.update(refs)
        else:
            unmarked += 1

    valid_set: set[int] = set()
    if all_refs and caps["yin_topic_revisions"]:
        cur.execute(
            """
            SELECT revision_id, topic_id, claim_id, fingerprint
              FROM public.yin_topic_revisions
             WHERE revision_id = ANY(%s) AND revision_kind = 'active'
            """,
            (sorted(all_refs),),
        )
        found = {int(r[0]): (str(r[1]), str(r[2]), str(r[3])) for r in cur.fetchall()}
        tids = sorted({v[0] for v in found.values()})
        heads = _rev._heads(cur, tids) if tids else {}
        claim_status: dict[tuple[str, str], str] = {}
        if tids and caps["topic_claims"]:
            cur.execute(
                "SELECT topic_id, claim_id, status FROM public.topic_claims WHERE topic_id = ANY(%s)",
                (tids,),
            )
            claim_status = {(str(t), str(c)): str(st or "") for t, c, st in cur.fetchall()}
        for rid, item in found.items():
            cst = claim_status.get((item[0], item[1]), "active")
            if cst == "active" and heads.get((item[0], item[1])) == (rid, item[2]):
                valid_set.add(rid)

    for refs in row_refs:
        if not refs:
            continue
        if refs <= valid_set:
            valid_only += 1
        else:
            stale_or_dangling += 1

    return {
        "total": total,
        "with_citations": with_cites,
        "unmarked_legacy": unmarked,
        "with_valid_citations_only": valid_only,
        "with_stale_or_dangling_citations": stale_or_dangling,
        "scope_attribution": {"missing": total},
    }


def _audit_session_checkpoints(cur: Any, caps: dict[str, bool]) -> dict[str, Any] | None:
    if not caps["session_checkpoints"]:
        return None
    cur.execute(
        """
        SELECT scope, project_id, agent_id, session_id
          FROM public.session_checkpoints
        """
    )
    rows = cur.fetchall()
    by_scope = {"global": 0, "project": 0, "agent": 0, "session": 0, "other": 0}
    with_proj = with_agent = verified = invalid = 0
    for sc, pid, aid, sid in rows:
        s = str(sc or "").strip().lower()
        p = str(pid or "").strip()
        a = str(aid or "").strip()
        se = str(sid or "").strip()
        if p:
            with_proj += 1
        if a:
            with_agent += 1
        if s in ("global", "project", "agent", "session"):
            by_scope[s] += 1
        else:
            by_scope["other"] += 1
        try:
            MemoryScope(scope=s, project_id=p, agent_id=a, session_id=se).validate()
            verified += 1
        except ValueError:
            invalid += 1
    return {
        "total": len(rows),
        "by_scope": by_scope,
        "with_project_id": with_proj,
        "with_agent_id": with_agent,
        "scope_attribution": {"verified": verified, "invalid": invalid},
    }


def collect_provenance_coverage(cur: Any) -> dict[str, Any]:
    """Collect aggregate-only provenance & scope coverage across all memory tables."""
    cur.execute("SELECT transaction_timestamp()")
    snapshot_utc = _iso_utc(cur.fetchone()[0])
    caps = _schema_capabilities(cur)

    return {
        "snapshot_utc": snapshot_utc,
        "schema_capabilities": caps,
        "materials": {
            "conversation_stream": _audit_conversation_stream(cur, caps),
            "qa_pairs": _audit_qa_pairs(cur, caps),
            "assistant_deliveries": _audit_deliveries(cur, caps),
            "explicit_memories": _audit_explicit_memories(cur, caps),
            "topic_claims": _audit_topic_claims(cur, caps),
            "topics": _audit_topics(cur, caps),
            "observation_notes": _audit_observation_notes(cur, caps),
            "yin": _audit_yin(cur, caps),
            "yin_paragraphs": _audit_yin_paragraphs(cur, caps),
            "session_checkpoints": _audit_session_checkpoints(cur, caps),
        },
    }
