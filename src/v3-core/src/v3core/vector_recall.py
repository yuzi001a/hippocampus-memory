"""Helpers for reliable pgvector IVFFlat recall."""
from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("v3core.vector_recall")

DEFAULT_RECALL_CACHE_TTL_SECONDS = 300.0
_BROKEN_CONNECTION_ERROR_NAMES = frozenset({"OperationalError", "InterfaceError"})

# SQL identifiers interpolated by query_with_exact_fallback must be selected from
# this fixed set. Callers use unqualified names and set their normal search_path.
_ALLOWED_TABLES = frozenset(
    {
        "explicit_memories",
        "qa_pairs",
        "conversation_stream",
        "topics",
        "topic_entries",
        "observation_notes",
        "yin_paragraphs",
    }
)
_LISTS_RE = re.compile(r"\blists\s*=\s*['\"]?([0-9]+)", re.IGNORECASE)


def _debug(log: Any, message: str, *args: Any, exc_info: bool = False) -> None:
    target = logger if log is None else log
    try:
        debug = getattr(target, "debug", None)
        if callable(debug):
            debug(message, *args, exc_info=exc_info)
    except Exception:
        # Diagnostic logging must never make connection setup fail.
        pass


def _connection_in_transaction(conn: Any) -> bool:
    """Conservatively detect a transaction without importing a DB driver."""
    status = getattr(conn, "status", None)
    in_transaction = getattr(status, "in_transaction", None)
    if in_transaction is not None:
        return bool(in_transaction)

    get_status = getattr(conn, "get_transaction_status", None)
    if callable(get_status):
        try:
            # psycopg2.extensions.TRANSACTION_STATUS_IDLE is zero.
            return int(get_status()) != 0
        except Exception:
            return True
    return False


def _ivfflat_stats(conn: Any) -> tuple[float, int]:
    """Return summed table row estimates and the largest declared IVFFlat lists."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT tbl.oid, GREATEST(tbl.reltuples, 0)::double precision, "
            "pg_get_indexdef(idx.oid) "
            "FROM pg_index AS ix "
            "JOIN pg_class AS tbl ON tbl.oid = ix.indrelid "
            "JOIN pg_class AS idx ON idx.oid = ix.indexrelid "
            "JOIN pg_am AS am ON am.oid = idx.relam "
            "WHERE am.amname = 'ivfflat'"
        )
        records = cur.fetchall()

    rows_by_table: dict[Any, float] = {}
    list_limits: list[int] = []
    for table_oid, row_estimate, index_definition in records:
        rows_by_table[table_oid] = max(
            rows_by_table.get(table_oid, 0.0), float(row_estimate or 0.0)
        )
        match = _LISTS_RE.search(str(index_definition or ""))
        if match:
            list_limits.append(int(match.group(1)))
    return sum(rows_by_table.values()), max(list_limits, default=100)


def _is_connection_error(exc: BaseException) -> bool:
    """Detect broken or closed DB-API/socket connection errors without importing psycopg2."""
    if isinstance(exc, (OSError, ConnectionError)):
        return True
    return any(cls.__name__ in _BROKEN_CONNECTION_ERROR_NAMES for cls in type(exc).__mro__)


def reapply_connection_recall(
    conn: Any,
    probes: int | None,
    *,
    log: Any = None,
    raise_on_broken_connection: bool = False,
) -> bool:
    """Best-effort reapply of ``SET ivfflat.probes = <n>`` after a session reset.

    Errors from non-pgvector servers (e.g. ``UndefinedObject`` / ``ProgrammingError``)
    or stub connections are debug-logged and ignored. When
    ``raise_on_broken_connection=True`` (used by ``PgPool`` post-reset hooks),
    closed or broken connection errors are propagated so the pool discards the
    connection fail-closed instead of returning it to idle.
    """
    if conn is None:
        return False
    if getattr(conn, "closed", False):
        if raise_on_broken_connection:
            raise RuntimeError("cannot reapply IVFFlat probes on a closed connection")
        _debug(log, "skip IVFFlat probes reapply on closed connection")
        return False
    if probes is None:
        return False

    probes_int = int(probes)
    if probes_int < 1:
        raise ValueError("probes must be a positive integer")

    changed_autocommit = False
    try:
        if _connection_in_transaction(conn):
            _debug(log, "skip IVFFlat probes reapply on connection with an open transaction")
            return False

        if getattr(conn, "autocommit", None) is False:
            conn.autocommit = True
            changed_autocommit = True

        with conn.cursor() as cur:
            # probes_int is a validated positive integer; PostgreSQL SET cannot bind a parameter.
            cur.execute(f"SET ivfflat.probes = {probes_int}")
        return True
    except Exception as exc:
        if raise_on_broken_connection and (
            getattr(conn, "closed", False) or _is_connection_error(exc)
        ):
            raise
        _debug(log, "best-effort IVFFlat probes reapply failed", exc_info=True)
        return False
    finally:
        if changed_autocommit:
            try:
                conn.autocommit = False
            except Exception as exc:
                if raise_on_broken_connection and (
                    getattr(conn, "closed", False) or _is_connection_error(exc)
                ):
                    raise
                _debug(log, "could not restore autocommit after IVFFlat probes reapply", exc_info=True)


def _configure_connection_recall_impl(
    conn: Any,
    *,
    small_rows: int = 20_000,
    small_probes: int | None = None,
    log: Any = None,
    raise_on_broken_connection: bool = False,
) -> int | None:
    if conn is None:
        return None
    if getattr(conn, "closed", False):
        if raise_on_broken_connection:
            raise RuntimeError("cannot configure IVFFlat probes on a closed connection")
        _debug(log, "skip IVFFlat recall setup on closed connection")
        return None

    changed_autocommit = False
    try:
        if _connection_in_transaction(conn):
            _debug(log, "skip IVFFlat recall setup on connection with an open transaction")
            return None

        if getattr(conn, "autocommit", None) is False:
            conn.autocommit = True
            changed_autocommit = True

        estimated_rows, list_limit = _ivfflat_stats(conn)
        if estimated_rows >= int(small_rows):
            _debug(
                log,
                "keep default IVFFlat probes: estimated_rows=%s threshold=%s",
                estimated_rows,
                small_rows,
            )
            return None

        probes = list_limit if small_probes is None else int(small_probes)
        if probes < 1:
            raise ValueError("small_probes must be a positive integer")
        with conn.cursor() as cur:
            # probes is an integer derived from trusted catalog text or the
            # explicit integer argument; PostgreSQL SET cannot bind a parameter.
            cur.execute(f"SET ivfflat.probes = {probes}")
        return probes
    except Exception as exc:
        if raise_on_broken_connection and (
            getattr(conn, "closed", False) or _is_connection_error(exc)
        ):
            raise
        _debug(log, "best-effort IVFFlat recall setup failed", exc_info=True)
        return None
    finally:
        if changed_autocommit:
            try:
                conn.autocommit = False
            except Exception as exc:
                if raise_on_broken_connection and (
                    getattr(conn, "closed", False) or _is_connection_error(exc)
                ):
                    raise
                _debug(log, "could not restore autocommit after IVFFlat setup", exc_info=True)


def configure_connection_recall(
    conn: Any,
    *,
    small_rows: int = 20_000,
    small_probes: int | None = None,
    log: Any = None,
) -> int | None:
    """Set IVFFlat probes to the index-list ceiling for small indexed datasets.

    Catalog inspection and ``SET`` are best-effort: absent pgvector, unsupported
    connection wrappers, or any other setup error are debug-logged and ignored.
    Existing transactions are left completely untouched. On an idle DB-API
    connection with autocommit disabled, autocommit is temporarily enabled so the
    catalog read and session-level setting do not leave a transaction open.

    Returns the applied integer probe count when configured, or ``None`` when
    default probes are kept or setup is skipped.
    """
    return _configure_connection_recall_impl(
        conn,
        small_rows=small_rows,
        small_probes=small_probes,
        log=log,
        raise_on_broken_connection=False,
    )


class _RecallConfiguredConnector:
    """Per-pool connect wrapper with TTL-cached probe ceiling and post-reset hook."""

    def __init__(
        self,
        connect: Callable[[], Any],
        *,
        small_rows: int = 20_000,
        small_probes: int | None = None,
        cache_ttl: float = DEFAULT_RECALL_CACHE_TTL_SECONDS,
        log: Any = None,
    ) -> None:
        if not callable(connect):
            raise TypeError("connect must be callable")
        cache_ttl_f = float(cache_ttl)
        if cache_ttl_f < 0:
            raise ValueError("cache_ttl must be non-negative")
        if small_probes is not None and int(small_probes) < 1:
            raise ValueError("small_probes must be a positive integer")

        self._connect = connect
        self._small_rows = int(small_rows)
        self._small_probes = None if small_probes is None else int(small_probes)
        self._cache_ttl = cache_ttl_f
        self._log = log

        self._lock = threading.Lock()
        self._has_cached = False
        self._cached_probes: int | None = None
        self._cached_at = 0.0

    def _get_cached(self) -> tuple[bool, int | None]:
        if self._cache_ttl <= 0:
            return False, None
        now = time.monotonic()
        with self._lock:
            if self._has_cached and (now - self._cached_at) < self._cache_ttl:
                return True, self._cached_probes
        return False, None

    def _set_cached(self, probes: int | None) -> None:
        if self._cache_ttl <= 0:
            return
        now = time.monotonic()
        with self._lock:
            self._cached_probes = probes
            self._cached_at = now
            self._has_cached = True

    def __call__(self) -> Any:
        conn = self._connect()
        hit, cached_probes = self._get_cached()
        if hit:
            reapply_connection_recall(
                conn,
                cached_probes,
                log=self._log,
                raise_on_broken_connection=False,
            )
            return conn

        if self._small_rows == 20_000 and self._small_probes is None and self._log is None:
            probes = configure_connection_recall(conn)
        else:
            probes = configure_connection_recall(
                conn,
                small_rows=self._small_rows,
                small_probes=self._small_probes,
                log=self._log,
            )
        if conn is not None and not getattr(conn, "closed", False) and not _connection_in_transaction(conn):
            self._set_cached(probes)
        return conn

    def after_reset(self, conn: Any) -> None:
        """Reapply cached ``ivfflat.probes`` after ``PgPool`` executes ``DISCARD ALL``."""
        if conn is None:
            return
        if getattr(conn, "closed", False):
            raise RuntimeError("cannot reapply IVFFlat probes on a closed connection")

        hit, cached_probes = self._get_cached()
        if hit:
            reapply_connection_recall(
                conn,
                cached_probes,
                log=self._log,
                raise_on_broken_connection=True,
            )
            return

        probes = _configure_connection_recall_impl(
            conn,
            small_rows=self._small_rows,
            small_probes=self._small_probes,
            log=self._log,
            raise_on_broken_connection=True,
        )
        if not getattr(conn, "closed", False) and not _connection_in_transaction(conn):
            self._set_cached(probes)


def with_recall_configuration(
    connect: Callable[[], Any],
    *,
    small_rows: int = 20_000,
    small_probes: int | None = None,
    cache_ttl: float = DEFAULT_RECALL_CACHE_TTL_SECONDS,
    log: Any = None,
) -> _RecallConfiguredConnector:
    """Wrap a PgPool connection factory with TTL-cached recall configuration.

    The returned callable also exposes ``.after_reset`` for ``PgPool(after_reset=...)``
    so ``ivfflat.probes`` is reapplied after ``DISCARD ALL`` without querying
    ``pg_index`` on every lease release.
    """
    return _RecallConfiguredConnector(
        connect,
        small_rows=small_rows,
        small_probes=small_probes,
        cache_ttl=cache_ttl,
        log=log,
    )


def query_with_exact_fallback(
    cur: Any,
    sql: Any,
    params: Any,
    *,
    table: str,
    context: str = "vector",
) -> tuple[list[Any], bool]:
    """Run an ANN query and retry an empty result without index scans.

    The primary ANN query runs directly on the cursor so normal autocommit
    searches avoid unnecessary BEGIN/COMMIT round-trips. When the primary query
    returns no rows on an autocommit connection that is not already in a
    transaction, this helper starts and finishes a short owned transaction so
    SET LOCAL applies to the retry only. An existing caller transaction is
    never committed or rolled back here.
    """
    if not isinstance(table, str) or table not in _ALLOWED_TABLES:
        raise ValueError(f"unsupported vector fallback table: {table!r}")

    cur.execute(sql, params)
    rows = cur.fetchall()
    if rows:
        return rows, False

    conn = getattr(cur, "connection", None)
    own_transaction = bool(getattr(conn, "autocommit", False))
    if own_transaction:
        try:
            own_transaction = not _connection_in_transaction(conn)
        except Exception:
            own_transaction = False
    transaction_started = False
    try:
        if own_transaction:
            cur.execute("BEGIN")
            transaction_started = True

        cur.execute("SET LOCAL enable_indexscan = off")
        cur.execute("SET LOCAL enable_seqscan = on")
        cur.execute(sql, params)
        rows = cur.fetchall()
        cur.execute(f"SELECT EXISTS (SELECT 1 FROM {table})")
        if cur.fetchone()[0]:
            logger.warning(
                "vector ANN returned no rows for nonempty table; exact fallback used "
                "table=%s context=%s",
                table,
                context,
            )

        if transaction_started:
            # psycopg2 leaves SQL BEGIN open on an autocommit connection
            # when its driver-level commit()/rollback() methods are called.
            cur.execute("COMMIT")
        return rows, True
    except BaseException:
        if transaction_started:
            try:
                # Cleanup must still run if the query deadline has expired.
                with conn.cursor() as cleanup:
                    cleanup.execute("ROLLBACK")
            except Exception:
                logger.debug("failed to rollback exact vector fallback transaction", exc_info=True)
        raise
