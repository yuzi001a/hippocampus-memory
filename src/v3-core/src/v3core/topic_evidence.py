"""Recover a historical user quotation without synthesizing a supports edge.

A topic entry locates the QA. Only its canonical user event can attest the
words. Neither a nearby QA, the assistant answer nor the entry summary is
evidence for a legacy claim. Re-evaluate the chain at each use.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone
from typing import Any


@dataclass(frozen=True)
class UserQuote:
    text: str
    qa_id: int
    spoken_at: str
    title: str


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


def legacy_user_quotes(cur: Any, topics: list[str] | None) -> dict[tuple[str, str], UserQuote]:
    """Find unique, verbatim prior user turns for active legacy seeds.

    No fuzzy matches, substring extraction or backdating. The old seeder
    splits on the Chinese full stop, so permit that one final delimiter.
    The two source_id forms match derived_invalidation._exact_source_candidates.
    """
    if topics == [] or not available(cur):
        return {}
    where = "" if topics is None else " AND c.topic_id = ANY(%s)"
    cur.execute(
        """
        WITH candidates AS MATERIALIZED (
            SELECT DISTINCT c.topic_id, c.claim_id, c.claim_text, c.created_at,
                            q.id AS qa_id, q.session_id, q.source_id
              FROM public.topic_claims c
              CROSS JOIN LATERAL (VALUES (c.claim_text), (c.claim_text || '。')) v(words)
              JOIN public.topics t ON t.topic_id=c.topic_id AND t.status='active'
              JOIN public.topic_entries e ON e.topic_id=c.topic_id
              JOIN public.qa_pairs q ON q.id=e.source_qa_id
             WHERE c.kind='legacy_seed' AND c.status='active' AND c.replaced_by_claim_id=''
               AND q.id > 0 AND q.timestamp <= c.created_at AND e.timestamp <= c.created_at
               AND btrim(c.claim_text) <> ''
               AND btrim(q.question) COLLATE "C" = v.words
        """ + where + """
        )
        SELECT a.topic_id, a.claim_id, a.claim_text, a.qa_id, s.timestamp, t.title
          FROM candidates a
          JOIN public.topics t ON t.topic_id=a.topic_id
          JOIN public.conversation_stream s ON s.session_id=a.session_id AND s.role='user'
          JOIN public.qa_pairs q ON q.id=a.qa_id
         WHERE btrim(s.host) <> '' AND btrim(s.session_id) <> '' AND btrim(s.event_id) <> ''
           -- A user-role message can also be an automated dispatch.
           -- Require positive session provenance for a historical quotation.
           AND lower(btrim(s.session_source)) IN ('desktop','tui','feishu','weixin')
           AND s.timestamp <= a.created_at
           AND s.content COLLATE "C" = q.question
           AND a.source_id IN ('qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
                               'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id)
           AND NOT EXISTS (
               SELECT 1 FROM public.qa_pairs other
                WHERE other.id <> a.qa_id AND other.source_id IN
                    ('qa_sync/' || s.host || '/' || s.session_id || '/' || s.event_id,
                     'qa_import/' || s.host || '/' || s.session_id || '/' || s.event_id))
           AND NOT EXISTS (
               SELECT 1 FROM public.derived_memory_invalidations d
                WHERE d.canonical_qa_id=a.qa_id OR
                      (d.derived_kind='topic' AND d.derived_id=a.topic_id))
           AND NOT EXISTS (
               SELECT 1 FROM public.topic_claim_evidence ev
                 JOIN public.topic_claims old ON old.claim_id=ev.claim_id
                WHERE ev.qa_id=a.qa_id AND ev.relation='supports' AND old.status='superseded')
        """,
        () if topics is None else (topics,),
    )
    # Duplicate entries to the same QA were collapsed above. Reject both
    # multiple witnesses for one seed and a witness shared by duplicate seeds.
    found = {}
    witnesses = {}
    ambiguous = set()
    for tid, cid, text, qid, stamp, title in cur.fetchall():
        key = (tid, cid)
        witness = (tid, qid)
        if key in found:
            ambiguous.add(key)
        if witness in witnesses:
            ambiguous.update((key, witnesses[witness]))
        witnesses[witness] = key
        found[key] = UserQuote(text, qid, stamp.astimezone(timezone.utc).isoformat(), title)
    return {key: value for key, value in found.items() if key not in ambiguous}
