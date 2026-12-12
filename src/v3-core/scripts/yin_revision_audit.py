"""Read-only E1 acceptance for a 4.19.0 or later database. No runtime or model calls.

Run with the installed core's Python and an explicit V3CORE_AUDIT_DSN.
The JSON contains counts, timestamps and consistency checks only.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import closing
from datetime import timezone

import psycopg2

from v3core import yin_revisions as rev


class AmbiguousCurrentYin(RuntimeError):
    """A receipt cannot be attributed to a single current version."""


def _coverage(cur):
    # One row per active claim, even with several QA parents. A topic entry's
    # source_qa_id alone cannot establish a specific claim's evidence.
    cur.execute("""
        WITH supported AS (
            SELECT DISTINCT e.topic_id, e.claim_id
              FROM public.topic_claim_evidence e
              JOIN public.qa_pairs q ON q.id = e.qa_id
             WHERE e.relation = 'supports'
        )
        SELECT count(*), count(s.claim_id),
               count(*) FILTER (WHERE c.kind = 'legacy_seed'),
               count(s.claim_id) FILTER (WHERE c.kind = 'legacy_seed')
          FROM public.topic_claims c
          JOIN public.topics t ON t.topic_id = c.topic_id
          LEFT JOIN supported s ON s.topic_id = c.topic_id AND s.claim_id = c.claim_id
         WHERE t.status = 'active' AND c.status = 'active'
    """)
    total, supported, legacy, legacy_supported = cur.fetchone()
    return {
        "active": total,
        "with_qa": supported,
        "legacy_seed": legacy,
        "legacy_seed_with_qa": legacy_supported,
        "nonlegacy": total - legacy,
        "nonlegacy_with_qa": supported - legacy_supported,
    }


def _judgments(cur, version, content, quotes, restatements):
    # E1 reports unique cited revision IDs, which may include prior receipts.
    refs = rev.references(content)
    receipts = {}
    live = set()
    cited_quotes = set()
    cited_restatements = set()
    if refs:
        cur.execute(
            """SELECT revision_id, topic_id, claim_id, consumed_version
                 FROM public.yin_topic_revisions
                WHERE revision_id = ANY(%s) AND revision_kind = 'active'
                  AND consumed_version IS NOT NULL""",
            (sorted(refs),),
        )
        rows = cur.fetchall()
        topics = sorted({r[1] for r in rows})
        if topics:
            heads = rev._heads(cur, topics)
            sources = rev._snapshot(cur, topics)
            for n, tid, cid, receipt in rows:
                receipts[n] = receipt
                source = sources.get((tid, cid))
                if (
                    source
                    and source.status == "active"
                    and heads.get((tid, cid)) == (n, source.fingerprint)
                ):
                    live.add(n)
                    if source.kind == "legacy_user_quote":
                        cited_quotes.add(n)
                    elif source.kind == "legacy_user_restatement":
                        cited_restatements.add(n)

    lines = [line for line in content.splitlines() if rev._BULLET.match(line)]
    linked = [rev.references(line) for line in lines]
    return {
        "cited": len(refs),
        "cited_legacy_restatements": len(cited_restatements) if restatements is not None else None,
        "cited_legacy_user_quotes": len(cited_quotes) if quotes is not None else None,
        "cited_from_current_batch": sum(v == version for v in receipts.values()),
        "cited_from_other_versions": sum(v != version for v in receipts.values()),
        "cited_without_active_receipt": len(refs - receipts.keys()),
        "cited_still_valid": len(live),
        "judgments": len(lines),
        "judgments_with_citations": sum(bool(r) for r in linked),
        "judgments_fully_linked_now": sum(bool(r) and r <= live for r in linked),
        "judgments_marked_unconfirmed": sum(rev._UNKNOWN in line for line in lines),
    }


def _snapshot(cur):
    cur.execute("SELECT transaction_timestamp()")
    snapshot_at = cur.fetchone()[0].astimezone(timezone.utc).isoformat()
    cur.execute("""
        SELECT count(*), count(*) FILTER (WHERE consumed_version IS NULL),
               (SELECT consumed_version IS NOT NULL FROM public.yin_topic_revisions
                 ORDER BY revision_id LIMIT 1)
          FROM public.yin_topic_revisions
    """)
    registered, pending, first_delivered = cur.fetchone()
    # Source-only audits still run against installed 4.19.0. An unavailable
    # verifier must not look like a measured zero.
    evidence = getattr(rev, "topic_evidence", None)
    quotes = restatements = None
    if evidence and evidence.available(cur):
        quotes = len(evidence.legacy_user_quotes(cur, None))
        if hasattr(evidence, "user_statements"):
            turns = evidence.user_statements(cur, None)
            restatements = sum(group[0].kind == "legacy_seed" for group in turns.values())
    result = {
        "verified_legacy_user_quotes": quotes,
        "verified_legacy_restatements": restatements,
        "snapshot_utc": snapshot_at,
        "claims": _coverage(cur),
        "registered": registered,
        "pending": pending,
        "delivered": registered - pending,
        "first_retained_delivered": first_delivered,
        "current_yin": None,
    }
    cur.execute("""
        SELECT y.version, y.created_at, y.content,
               (SELECT count(*) = 1 AND bool_and(h.content = y.content)
                  FROM public.yin_history h WHERE h.version = y.version),
               batch.consumed, batch.consumed_at
          FROM public.yin y
          CROSS JOIN LATERAL (
              SELECT count(*) AS consumed, max(r.consumed_at) AS consumed_at
                FROM public.yin_topic_revisions r WHERE r.consumed_version = y.version
          ) batch
         WHERE y.is_current LIMIT 2
    """)
    current = cur.fetchall()
    if not current:
        return result
    if len(current) != 1:
        raise AmbiguousCurrentYin()
    version, created, content, history_matches, consumed, consumed_at = current[0]
    result["current_yin"] = {
        "created_utc": created.astimezone(timezone.utc).isoformat(),
        "history_matches": history_matches,
        "consumed": consumed,
        "consumed_utc": consumed_at.astimezone(timezone.utc).isoformat()
        if consumed_at
        else None,
        **_judgments(cur, version, content, quotes, restatements),
    }
    return result


def audit(dsn):
    if not dsn.strip():
        raise ValueError("missing_dsn")
    target = psycopg2.extensions.make_dsn(dsn, connect_timeout=5)
    with closing(psycopg2.connect(target)) as conn:
        conn.set_session(
            readonly=True, isolation_level="REPEATABLE READ", autocommit=False
        )
        try:
            with conn.cursor() as cur:
                cur.execute("SHOW transaction_read_only")
                if cur.fetchone() != ("on",):
                    raise RuntimeError("read_only_required")
                cur.execute("SET LOCAL statement_timeout = '15s'")
                cur.execute("SET LOCAL lock_timeout = '2s'")
                return _snapshot(cur)
        finally:
            conn.rollback()


def main():
    dsn = os.environ.get("V3CORE_AUDIT_DSN", "")
    if not dsn.strip() or len(sys.argv) != 1:
        print(json.dumps({"error": "use_V3CORE_AUDIT_DSN_only"}))
        return 2
    try:
        result = audit(dsn)
    except Exception as exc:  # noqa: BLE001 - never print driver error details
        # Even a driver error can contain a target, a credential or SQL data.
        print(json.dumps({"error": type(exc).__name__}))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
