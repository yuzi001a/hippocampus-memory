"""Opt-in cross-host control for the canonical PostgreSQL embedding backfill."""
from __future__ import annotations

from contextlib import contextmanager, suppress
import json
import re

from ._deadline import FOREGROUND_PG_APP

_TABLE = "public.hippocampus_backfill_jobs"
_LOCK = (173152059, 1)
_JOB = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")


class ManagedBackfillError(RuntimeError):
    """Operator-safe job error; does not include source payload."""


def _check(job):
    if not _JOB.fullmatch(job or ""):
        raise ManagedBackfillError("invalid job id (1–64 ASCII letters, digits, dots, '_' or '-')")


def _commit(conn):
    if not conn.autocommit:
        conn.commit()


def install_control(conn):
    with conn.cursor() as cur:
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS {_TABLE} (
                job_key TEXT PRIMARY KEY,
                spec JSONB NOT NULL, checkpoint JSONB, upper_bound JSONB,
                phase TEXT NOT NULL, paused BOOLEAN NOT NULL DEFAULT FALSE, worker_pid INTEGER,
                rows_processed BIGINT NOT NULL DEFAULT 0, rows_repaired BIGINT NOT NULL DEFAULT 0,
                rows_rejected BIGINT NOT NULL DEFAULT 0, foreground_yields BIGINT NOT NULL DEFAULT 0,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
            )
        """)
    _commit(conn)


def _require_table(conn, *, finalize=True):
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s) IS NOT NULL", (_TABLE,))
        ready = cur.fetchone()[0]
    if finalize:
        _commit(conn)
    if not ready:
        raise ManagedBackfillError("managed backfill not installed; run --control install first")


def status(conn, job=None):
    if job is not None:
        _check(job)
    _require_table(conn, finalize=False)
    with conn.cursor() as cur:
        cur.execute(f"""
            SELECT j.job_key, j.spec->>'table', j.phase, j.paused,
                   j.rows_processed, j.rows_repaired, j.rows_rejected, j.foreground_yields, j.updated_at,
                   EXISTS (SELECT 1 FROM pg_locks l
                       WHERE l.locktype='advisory' AND l.granted AND l.pid=j.worker_pid
                         AND l.database=(SELECT oid FROM pg_database WHERE datname=current_database())
                         AND l.classid=%s AND l.objid=%s AND l.objsubid=2)
              FROM {_TABLE} j
             WHERE (%s::text IS NULL OR j.job_key=%s)
             ORDER BY j.updated_at DESC, j.job_key LIMIT 50
        """, (*_LOCK, job, job))
        rows = cur.fetchall()
    return [
        dict(job=key, table=table, phase="interrupted" if phase == "running" and not held else phase,
             paused=paused, worker_active=held, rows_processed=done, rows_repaired=repaired,
             rows_rejected=rejected, foreground_yields=yields, updated_at=stamp.isoformat())
        for key, table, phase, paused, done, repaired, rejected, yields, stamp, held in rows
    ]


def set_paused(conn, job, paused):
    _check(job)
    _require_table(conn)
    with conn.cursor() as cur:
        cur.execute(f"""
            UPDATE {_TABLE} SET paused=%s, updated_at=clock_timestamp() WHERE job_key=%s RETURNING 1
        """, (paused, job))
        found = cur.fetchone()
    _commit(conn)
    if found is None:
        raise ManagedBackfillError("unknown managed backfill job")
    return status(conn, job)[0]


def foreground_active(conn):
    """Only explicit, same-database foreground leases count; never read their SQL."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT EXISTS(SELECT 1 FROM pg_stat_activity WHERE datname=current_database()
                          AND pid<>pg_backend_pid() AND application_name=%s)
        """, (FOREGROUND_PG_APP,))
        found = bool(cur.fetchone()[0])
    _commit(conn)
    return found


@contextmanager
def _single_worker(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT pg_try_advisory_lock(%s,%s)", _LOCK)
        found = cur.fetchone()[0]
    _commit(conn)
    if not found:
        raise ManagedBackfillError("another managed backfill owns this database's worker slot")
    try:
        yield
    finally:
        try:
            if not conn.autocommit:
                conn.rollback()
            with conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_unlock(%s,%s)", _LOCK)
            _commit(conn)
        except Exception:
            with suppress(Exception):
                conn.close()


def run(conn, job, table, *, embed_cfg, **opts):
    from .tools.embedding_backfill import BackfillStats, CANONICAL_TABLES, backfill_table

    _check(job)
    if table not in CANONICAL_TABLES:
        raise ManagedBackfillError("unsupported backfill table")
    fingerprint = str(embed_cfg.get("_fingerprint") or "")
    if not fingerprint:
        raise ManagedBackfillError("embedding fingerprint required")
    _require_table(conn)
    spec = dict(table=table, fingerprint=fingerprint, max_chars=opts.get("max_chars"),
                include_nonretryable=bool(opts.get("include_nonretryable")),
                reembed_mismatched=bool(opts.get("reembed_mismatched")))
    opts.setdefault("limit", None)
    opts["max_seconds"] = opts.get("max_seconds") or 60.0
    opts["batch_size"] = min(opts.get("batch_size") or 16, 16)
    local_pause = opts.pop("pause_check", None)
    with _single_worker(conn):
        with conn.cursor() as cur:
            cur.execute(f"SELECT spec, checkpoint, upper_bound, phase FROM {_TABLE} WHERE job_key=%s", (job,))
            row = cur.fetchone()
            if row is None:
                cur.execute(f"SELECT MAX({CANONICAL_TABLES[table]['pk']}) FROM public.{table}")
                bound = cur.fetchone()[0]
                initial = "ready" if bound is not None else "exhausted"
                cur.execute(f"INSERT INTO {_TABLE}(job_key,spec,upper_bound,phase) VALUES (%s,%s::jsonb,%s::jsonb,%s)",
                            (job, json.dumps(spec), json.dumps(bound), initial))
                row = (spec, None, bound, initial)
            saved, checkpoint, upper, phase = row
            if saved != spec:
                _commit(conn)
                raise ManagedBackfillError("job filters or embedding profile changed; use a new job id")
            if phase != "exhausted":
                cur.execute(f"""UPDATE {_TABLE} SET phase='running', worker_pid=pg_backend_pid(),
                                updated_at=clock_timestamp() WHERE job_key=%s""", (job,))
        _commit(conn)
        if phase == "exhausted":
            result = BackfillStats(table=table, exhausted=True)
        else:
            def paused():
                if local_pause and local_pause():
                    return True
                return _read_pause(conn, job)

            def acknowledge(key, *, repaired, permanent_failure):
                with conn.cursor() as cur:
                    cur.execute(f"""UPDATE {_TABLE} SET checkpoint=%s::jsonb, rows_processed=rows_processed+1,
                                    rows_repaired=rows_repaired+%s, rows_rejected=rows_rejected+%s,
                                    updated_at=clock_timestamp() WHERE job_key=%s RETURNING 1""",
                                (json.dumps(key), int(repaired), int(permanent_failure), job))
                    if cur.fetchone() is None:
                        raise ManagedBackfillError("managed job disappeared while checkpointing")
                _commit(conn)

            result = backfill_table(
                conn, table, embed_cfg=embed_cfg, apply=True, start_after=checkpoint, upper_key=upper,
                on_checkpoint=acknowledge, pause_check=paused, stop_on_retryable=True,
                foreground_active=lambda: foreground_active(conn), guard_first_page=True, **opts,
            )
            phase = (
                "retry_pending" if result.stopped_for_retry else "paused" if result.paused
                else "exhausted" if result.exhausted else "budget_reached" if result.stopped_for_time_budget
                else "ready"
            )
            with conn.cursor() as cur:
                cur.execute(f"""UPDATE {_TABLE} SET phase=%s, worker_pid=NULL,
                                foreground_yields=foreground_yields+%s,
                                updated_at=clock_timestamp() WHERE job_key=%s""",
                            (phase, result.foreground_yields, job))
            _commit(conn)
    receipt = status(conn, job)[0]
    _commit(conn)
    return result, receipt


def _read_pause(conn, job):
    with conn.cursor() as cur:
        cur.execute(f"SELECT paused FROM {_TABLE} WHERE job_key=%s", (job,))
        row = cur.fetchone()
    _commit(conn)
    if row is None:
        raise ManagedBackfillError("managed job disappeared")
    return bool(row[0])
