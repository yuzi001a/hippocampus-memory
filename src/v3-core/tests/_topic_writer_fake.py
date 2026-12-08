"""Small SQL result model for explicitly opted-in, single-writer offline cursors."""

CLAIM_TABLE_PROBE = "select to_regclass('public.topic_claims'), to_regclass('public.topic_claim_evidence')"
LEGACY_SCHEMA = (None, None)
CLAIMS_SCHEMA = ("public.topic_claims", "public.topic_claim_evidence")


def topic_writer_probe(query, params, schema):
    """Return the one PG result row, or None for ordinary fixture SQL."""
    if query in ("select pg_try_advisory_lock(hashtext(%s))", "select pg_advisory_unlock(hashtext(%s))"):
        assert tuple(params or ()) == ("v3core:topic_v2:consolidate",)
        return (True,)
    if query == CLAIM_TABLE_PROBE:
        return schema
    return None
