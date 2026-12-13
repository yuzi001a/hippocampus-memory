"""Read-only M1 provenance & scope coverage audit. No runtime or model calls.

Run with the installed core's Python and an explicit V3CORE_AUDIT_DSN.
The JSON contains aggregate counts, capability flags, and timestamps only.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import closing

import psycopg2

from v3core import evidence_resolver as er


def audit(dsn: str) -> dict:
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
                cur.execute("SET LOCAL statement_timeout = '30s'")
                cur.execute("SET LOCAL lock_timeout = '2s'")
                return er.collect_provenance_coverage(cur)
        finally:
            conn.rollback()


def main() -> int:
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
