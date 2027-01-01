"""Verify direct user turns and recover historical quotes without adding supports.

A topic entry locates the QA. Only its canonical user event can attest the
words. Neither a nearby QA, the assistant answer nor the entry summary is
evidence for a legacy claim. Re-evaluate the chain at each use.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import timezone
from typing import Any

# Reserved by 4.18 for fixed profile fields, including private extensions.
# Preserve these records for timeline inspection, never as fresh Yin inputs.
LEGACY_PROFILE_PREFIX = "tv2_user_fact_"


@dataclass(frozen=True)
class UserQuote:
    text: str
    qa_id: int
    spoken_at: str
    title: str
    kind: str


def available(cur: Any) -> bool:
    # Older databases lack canonical event identities or the invalidation
    # ledger. The ordinary claim path remains available on such installations.
    cur.execute("""
        SELECT to_regclass('public.derived_memory_invalidations') IS NOT NULL
           AND EXISTS (SELECT 1 FROM pg_attribute
                       WHERE attrelid = to_regclass('public.topic_entries')
                         AND attname = 'source_qa_id' AND NOT attisdropped)
           AND (SELECT count(*) FROM pg_attribute
                WHERE attrelid = to_regclass('public.conversation_stream')
                  AND attname IN ('host','event_id','session_source') AND NOT attisdropped) = 3
    """)
    present = cur.fetchone()
    return bool(present and present[0] is True)


def _has_qa_canonical_columns(cur: Any) -> bool:
    cur.execute("""
        SELECT (SELECT count(*) FROM pg_attribute
                WHERE attrelid = to_regclass('public.qa_pairs')
                  AND attname IN ('source_host', 'source_event_id') AND NOT attisdropped) = 2
    """)
    present = cur.fetchone()
    return bool(present and present[0] is True)


def _verified(cur: Any, topics: list[str] | None, *, historical: bool) -> list[tuple]:
    """Verify canonical user turns without retrieving answers or raw messages.

    Both paths need the exact same provenance checks. The older path reconstructs
    an unambiguous quotation from entries. New statements must have an explicit
    claim-level link. A later message must never become a seed's original source.
    """
    if topics == [] or not available(cur):
        return []
    has_qa_canonical = _has_qa_canonical_columns(cur)
    where = "" if topics is None else " AND c.topic_id = ANY(%s)"
    if historical:
        links = """
              JOIN public.topic_entries e ON e.topic_id=c.topic_id
              JOIN public.qa_pairs q ON q.id=e.source_qa_id
               AND c.kind='legacy_seed' AND q.timestamp <= c.created_at AND e.timestamp <= c.created_at
        """
    else:
        links = """
              JOIN public.topic_claim_evidence e ON e.topic_id=c.topic_id AND e.claim_id=c.claim_id
               AND e.relation='supports'
              JOIN public.qa_pairs q ON q.id=e.qa_id
               AND (c.kind <> 'legacy_seed' OR (q.timestamp > c.created_at AND e.created_at >= c.created_at))
        """
    if has_qa_canonical:
        cand_extra = ", q.source_host, q.source_event_id"
        match_clause = """
           AND (
               (a.source_host = s.host AND a.session_id = s.session_id AND a.source_event_id = s.event_id)
               OR ((a.source_host IS NULL OR a.source_event_id IS NULL)
                   AND a.source_id IN ('qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
                                       'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id))
           )
           AND NOT EXISTS (
               SELECT 1 FROM public.qa_pairs other
                WHERE other.id <> a.qa_id
                  AND (
                      (other.source_host = s.host AND other.session_id = s.session_id AND other.source_event_id = s.event_id)
                      OR ((other.source_host IS NULL OR other.source_event_id IS NULL)
                          AND other.source_id IN ('qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
                                                  'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id))
                  ))"""
    else:
        cand_extra = ""
        match_clause = """
           AND a.source_id IN ('qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
                               'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id)
           AND NOT EXISTS (
               SELECT 1 FROM public.qa_pairs other
                WHERE other.id <> a.qa_id AND other.source_id IN
                    ('qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
                     'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id))"""
    cur.execute(
        """
        WITH candidates AS MATERIALIZED (
            SELECT DISTINCT c.topic_id, c.claim_id, c.claim_text, c.created_at, c.kind,
                            q.id AS qa_id, q.session_id, q.source_id""" + cand_extra + """, %s AS historical
              FROM public.topic_claims c
              CROSS JOIN LATERAL (VALUES (c.claim_text),
                     (CASE WHEN right(c.claim_text, 1) <> '。' THEN c.claim_text || '。' END)) v(words)
              JOIN public.topics t ON t.topic_id=c.topic_id AND t.status='active'
        """ + links + """
             WHERE c.status='active' AND c.kind <> 'candidate' AND c.replaced_by_claim_id='' AND q.id > 0
               AND btrim(c.claim_text) <> ''
               AND btrim(q.question) COLLATE "C" = v.words
        """ + where + """
        )
        SELECT a.topic_id, a.claim_id, a.claim_text, a.qa_id, s.timestamp, t.title, s.host, s.session_id, a.kind
          FROM candidates a
          JOIN public.topics t ON t.topic_id=a.topic_id
          JOIN public.conversation_stream s ON s.session_id=a.session_id AND s.role='user'
          JOIN public.qa_pairs q ON q.id=a.qa_id
         WHERE btrim(s.host) <> '' AND btrim(s.session_id) <> '' AND btrim(s.event_id) <> ''
           -- A user-role message can also be an automated dispatch.
           -- Require positive session provenance for a historical quotation.
           AND lower(btrim(s.session_source)) IN ('desktop','tui','feishu','weixin')
           AND isfinite(s.timestamp)
           AND (a.kind <> 'legacy_seed' OR
                CASE WHEN a.historical THEN s.timestamp <= a.created_at
                     ELSE s.timestamp > a.created_at END)
           AND s.content COLLATE "C" = q.question
        """ + match_clause + """
           AND NOT EXISTS (
               SELECT 1 FROM public.derived_memory_invalidations d
                WHERE d.canonical_qa_id=a.qa_id OR
                      (d.derived_kind='topic' AND d.derived_id=a.topic_id))
           AND NOT EXISTS (
               SELECT 1 FROM public.topic_claim_evidence ev
                 JOIN public.topic_claims old ON old.claim_id=ev.claim_id
                WHERE ev.qa_id=a.qa_id AND ev.relation='supports' AND old.status='superseded')
        """,
        (historical,) if topics is None else (historical, topics),
    )
    return cur.fetchall()


def legacy_user_quotes(cur: Any, topics: list[str] | None) -> dict[tuple[str, str], UserQuote]:
    """Only one original user turn may be attributed to a legacy seed."""
    # Duplicate entries to the same QA were collapsed above. Reject both
    # multiple witnesses for one seed and a witness shared by duplicate seeds.
    found = {}
    witnesses = {}
    ambiguous = set()
    for tid, cid, text, qid, stamp, title, _, _, kind in _verified(cur, topics, historical=True):
        key = (tid, cid)
        witness = (tid, qid)
        if key in found:
            ambiguous.add(key)
        if witness in witnesses:
            ambiguous.update((key, witnesses[witness]))
        witnesses[witness] = key
        found[key] = UserQuote(text, qid, stamp.astimezone(timezone.utc).isoformat(), title, kind)
    return {key: value for key, value in found.items() if key not in ambiguous}


def user_statements(cur: Any, topics: list[str] | None) -> dict[tuple[str, str], tuple[UserQuote, ...]]:
    """One representative per host session, never one vote per QA or message.

    Select the first qualifying user turn deterministically. Replays and later
    repetitions within that session leave revision IDs intact. Reject ambiguous
    assignments to duplicate claims. Session identifiers stay local.
    """
    rows = _verified(cur, topics, historical=False)
    uses = Counter((tid, qid) for tid, _, _, qid, *_ in rows)
    grouped: dict[tuple[str, str], dict[tuple[str, str], UserQuote]] = {}
    ordered = sorted(rows, key=lambda r: (r[4], r[3]))
    for tid, cid, text, qid, stamp, title, host, session, kind in ordered:
        if uses[tid, qid] != 1:
            continue
        by_session = grouped.setdefault((tid, cid), {})
        quote = UserQuote(text, qid, stamp.astimezone(timezone.utc).isoformat(), title, kind)
        by_session.setdefault((host, session), quote)
    return {key: tuple(turns.values()) for key, turns in grouped.items()}
