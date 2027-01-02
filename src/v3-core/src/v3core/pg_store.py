"""PostgreSQL + pgvector + hnsw 存储层"""
from __future__ import annotations
import contextlib
import json
import logging
import math
import os
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from .pg_pool import DEFAULT_LEASE_TIMEOUT
from .vector_recall import configure_connection_recall, query_with_exact_fallback


try:
    from . import _safe_err
except (ImportError, AttributeError):
    try:
        from .. import _safe_err
    except (ImportError, AttributeError):
        def _safe_err(e, max_len=80):
            try:
                from . import _safe_err as _impl
            except ImportError:
                from .. import _safe_err as _impl
            globals()["_safe_err"] = _impl
            return _impl(e, max_len)

logger = logging.getLogger("v3core.pg_store")


@contextlib.contextmanager
def embedding_write_transaction(conn):
    """Commit a complete vector projection on a borrowed connection."""
    manual_tx = getattr(conn, "autocommit", False)
    with conn.cursor() as cur:
        if manual_tx:
            cur.execute("BEGIN")
        try:
            yield cur
            if manual_tx:
                cur.execute("COMMIT")
            else:
                conn.commit()
        except BaseException:
            with contextlib.suppress(Exception):
                if manual_tx:
                    cur.execute("ROLLBACK")
                else:
                    conn.rollback()
            raise


def _normalize_timestamp(value: Any) -> datetime | None:
    """Normalize supported timestamp inputs for PostgreSQL timestamptz."""
    if value is None:
        return None

    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            return value.replace(tzinfo=timezone.utc)
        return value

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = Decimal(text)
        except InvalidOperation:
            try:
                iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
                parsed = datetime.fromisoformat(iso_text)
                return _normalize_timestamp(parsed)
            except (TypeError, ValueError):
                logger.warning("Invalid timestamp %r; using database NOW()", text[:120])
                return None

    if isinstance(value, bool):
        logger.warning("Invalid boolean timestamp %r; using database NOW()", value)
        return None

    try:
        number = float(value if isinstance(value, (int, float, Decimal)) else Decimal(str(value)))
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        logger.warning("Invalid timestamp %r; using database NOW()", str(value)[:120])
        return None
    if not math.isfinite(number):
        logger.warning("Non-finite timestamp %r; using database NOW()", value)
        return None

    magnitude = abs(number)
    if magnitude >= 1e17:
        divisor = 1_000_000_000
    elif magnitude >= 1e14:
        divisor = 1_000_000
    elif magnitude >= 1e11:
        divisor = 1_000
    else:
        divisor = 1
    try:
        return datetime.fromtimestamp(number / divisor, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        logger.warning("Out-of-range timestamp %r; using database NOW()", value)
        return None


def _resolve_embed_cfg(embed_cfg):
    """内部 helper — 解析写入路径传入的 embed_cfg, 返 ``(fingerprint, raw_dict)``.

    契约:
    * ``embed_cfg`` 为 None / 空 / 不是 dict → ``ValueError("embed_cfg 缺 _fingerprint ...")``,
      fail-closed, 禁止静默伪造. 调用方必须经 build_embed_cfg(cfg) 工厂构造.
    * ``embed_cfg`` 是 dict 但缺 ``_fingerprint`` → 同上 ValueError.
    * 正常 cfg → 返 ``(_fingerprint, embed_cfg)``.

    不做 HTTP / 不连 PG. 测试可 monkeypatch ``v3core.embedding.build_embed_cfg`` 拦截.

    注: 该 helper 是 fail-closed 入口 — 调用方必须显式决定传不传 cfg.
    如果写入路径要走"无 cfg"分支, 调用方在调用前自己判断, 不要让该 helper
    静默放过.
    """
    if not embed_cfg:
        raise ValueError(
            "embed_cfg 缺失或为空 — 必须经 build_embed_cfg(cfg) 工厂构造, "
            "禁止手拼 dict / 写空值占位"
        )
    if not isinstance(embed_cfg, dict):
        raise ValueError(
            "embed_cfg 必须是 dict (来自 build_embed_cfg(cfg) 工厂), "
            f"实际类型={type(embed_cfg).__name__}"
        )
    fp = embed_cfg.get("_fingerprint") or ""
    if not fp:
        raise ValueError(
            "embed_cfg 缺 _fingerprint — 必须经 build_embed_cfg(cfg) 工厂构造, "
            "禁止手拼 dict"
        )
    return fp, embed_cfg


def _is_undefined_column_error(err: Exception) -> bool:
    """仅判 psycopg2 "undefined_column" / "column ... does not exist" 错误.

    旧 schema 兼容: 当 PG 表缺 ``embed_model`` 列时, 该分支必须回退旧 SQL 而
    **不是**把列写入报错冒泡出去. 但禁止用 catch-all 静默吞掉配置错误.
    """
    msg = str(err).lower()
    if "undefined_column" in msg:
        return True
    if "does not exist" in msg and "column" in msg:
        return True
    return False


#: Semantic-identity unique index on ``conversation_stream``:
#: ``(host, session_id, role, timestamp, md5(content))``.  A violation means the
#: very same message is already durable, which is a no-op success — not a failure.
_CONVERSATION_SEMANTIC_UNIQ = "conversation_stream_semantic_uniq"


class AttributionConflictError(RuntimeError):
    """Raised when an existing canonical row has a conflicting attribution."""


class ScopeSchemaRequiredError(RuntimeError):
    """Raised when a scoped write targets a table missing scope columns."""


def is_semantic_duplicate_error(exc: BaseException) -> bool:
    """True when ``exc`` is the semantic-identity index rejecting an already-durable row.

    The host redelivers the same turn (with a fresh ``event_id``), so the F2 identity
    index does not absorb it and the insert lands on the semantic index instead.  Callers
    must treat this as durable success: retrying it can never succeed, and ack-less
    retries keep the pending marker alive forever (that is how 176 stale live-buffer
    markers accumulated) while burning three PG round-trips per flush.

    The constraint name is read from ``exc.diag`` when psycopg2 provides it, with a
    message-text fallback for wrappers that drop the diagnostics object.
    """
    diag = getattr(exc, "diag", None)
    if str(getattr(diag, "constraint_name", "") or "") == _CONVERSATION_SEMANTIC_UNIQ:
        return True
    msg = str(exc)
    return "duplicate key value" in msg and _CONVERSATION_SEMANTIC_UNIQ in msg


class PgEmbedStore:
    """pgvector 存储 — 消息/卡/事实 embedding + hnsw 索引"""

    def __init__(self, config=None, pool=None):
        self._config = config
        self._pool = pool
        self._conn = None
        self._connected = False
        self._closed = False  # facade fence: after close(), lease/_connect must be rejected

    @property
    def pool(self) -> Any:
        """返回注入的连接池（如有）。"""
        return getattr(self, "_pool", None)

    @contextlib.contextmanager
    def lease(self, timeout: float | None = DEFAULT_LEASE_TIMEOUT):
        """获取一个 PostgreSQL 连接 lease 的上下文管理器。

        如果配置了连接池 (_pool)，向池请求 lease 并在退出时确保释放；
        如果是遗留模式 (无 _pool)，使用 _connect() 并在退出时不主动关闭共享的 _conn。
        """
        if getattr(self, "_closed", False):
            raise RuntimeError("PgEmbedStore is closed; lease rejected (fenced)")
        pool = getattr(self, "_pool", None)
        if pool is not None:
            lease = pool.lease(timeout=timeout)
            try:
                yield lease.connection
            finally:
                lease.close()
        else:
            conn = self._connect()
            yield conn

    def _get_pg_config(self) -> dict:
        """兼容 V3Config / dict / None. 总返回 raw dict 给下游 psycopg2.connect.
        如果 V3Config.pg 为 None, 仍返回默认空 dict, _connect 会自然失败并记日志."""
        cfg = self._config
        # V3Config dataclass
        if cfg is not None and hasattr(cfg, "pg") and not isinstance(cfg, dict):
            pgc = getattr(cfg, "pg", None)
            if pgc is None:
                return {}
            return {
                "host": pgc.host,
                "port": pgc.port,
                "database": pgc.database,
                "user": pgc.user,
                "password": pgc.password,
            }
        if isinstance(cfg, dict):
            return cfg.get("storage", {}).get("pg", {}) or {}
        return {}

    def _connect(self):
        """懒连接 pg (遗留直连路径)"""
        if getattr(self, "_closed", False):
            raise RuntimeError("PgEmbedStore is closed; _connect rejected (fenced)")
        if getattr(self, "_pool", None) is not None:
            raise RuntimeError(
                "PgEmbedStore is configured with a connection pool; "
                "direct _connect() is disabled. Callers must use store.lease() instead."
            )
        if self._connected and self._conn:
            return self._conn
        pg_cfg = self._get_pg_config()
        try:
            import psycopg2
            self._conn = psycopg2.connect(
                host=pg_cfg.get("host", "localhost"),
                port=pg_cfg.get("port", 5433),
                dbname=pg_cfg.get("database", "v3embeddings"),
                user=pg_cfg.get("user", "v3user"),
                password=pg_cfg.get("password", ""),
                connect_timeout=5,
            )
            self._conn.autocommit = True
            configure_connection_recall(self._conn)
            self._connected = True
            self._ensure_schema()
            return self._conn
        except Exception as e:
            logger.warning("pg 连接失败: %s", _safe_err(e)[:200])
            return None

    def is_connected(self) -> bool:
        try:
            with self.lease() as conn:
                if conn:
                    cur = conn.cursor()
                    cur.execute("SELECT 1")
                    return True
        except Exception:
            pass
        return False

    def open_side_connection(self):
        """Open an INDEPENDENT connection for rare side-writes.

        Failure accounting (``public.embedding_failures``) must be able to record a
        marker even when this store is pool-backed — in which case ``_connect()``
        deliberately refuses and callers are required to ``lease()``. Borrowing a
        lease and holding it across a 10s × 3 embedding attempt would be worse than
        opening one short-lived connection. Callers own the returned connection and
        must close it.

        Returns None (never raises) if a connection cannot be established; the
        caller is responsible for reporting that it could not record the failure.
        """
        try:
            import psycopg2
        except Exception:
            logger.error("open_side_connection: psycopg2 不可用", exc_info=True)
            return None
        pg_cfg = self._get_pg_config()
        try:
            conn = psycopg2.connect(
                host=pg_cfg.get("host", "localhost"),
                port=pg_cfg.get("port", 5433),
                dbname=pg_cfg.get("database", "v3embeddings"),
                user=pg_cfg.get("user", "v3user"),
                password=pg_cfg.get("password", ""),
                connect_timeout=5,
            )
            conn.autocommit = True
            return conn
        except Exception as e:
            logger.warning("open_side_connection 失败: %s", _safe_err(e)[:200])
            return None

    def _ensure_schema(self):
        """建表 + hnsw 索引"""
        if not self._conn:
            return
        cur = self._conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        # 2026-08-06: v3_messages/v3_cards/v3_facts/v3_effective 已归档
        # (v3_*_archived_20260806) — 观察者 v2 后 topics/topic_entries/observation_notes
        # 是唯一数据面, 不再重建旧表。旧 search/insert 方法保留仅作兜底 (调用者 try/except)。

    def search(self, query_emb: list[float], kind: str = "card", limit: int = 20) -> list[dict]:
        """hnsw ANN 搜索 -- 返回 [{source_id, title, content, cosine, ...}]"""
        with self.lease() as conn:
            if not conn:
                return []
            table_spec = {
                "card": ("topics", "topic_id", "title", "body", "created_at"),
                "fact": ("topics", "topic_id", "title", "body", "created_at"),
                "message": ("conversation_stream", "id", "content", "content", "timestamp"),
            }
            table, id_col, title_col, preview_col, ts_col = table_spec.get(
                kind, table_spec["card"]
            )
            cur = conn.cursor()
            emb_str = "[" + ",".join(str(x) for x in query_emb) + "]"
            # 2026-08-06 P0-1: SQL 参数化 — 表名/列名来自内部白名单 dict (无用户输入),
            # 用 psycopg2.sql.Identifier 安全拼接; emb_str 走参数绑定, 不再字符串内插。
            from psycopg2 import sql as _psql
            _id_col = id_col
            _ts_col = ts_col
            _stmt = _psql.SQL(
                "SELECT {idc}::text, COALESCE({tcol}, ''), {pcol},"
                " 1 - (embedding <=> %s::vector) AS cosine,"
                " COALESCE({tsc}::text, '')"
                " FROM {tbl} WHERE embedding IS NOT NULL"
                " ORDER BY embedding <=> %s::vector LIMIT %s"
            ).format(
                idc=_psql.Identifier(_id_col),
                tcol=_psql.Identifier(title_col),
                pcol=_psql.Identifier(preview_col),
                tsc=_psql.Identifier(_ts_col),
                tbl=_psql.Identifier(table),
            )
            rows, _ = query_with_exact_fallback(
                cur, _stmt, (emb_str, emb_str, limit),
                table=table, context=f"pg_store.search.{kind}",
            )
            results = []
            for row in rows:
                results.append({
                    "source_id": row[0],
                    "title": row[1],
                    "content_preview": (row[2] or "")[:500],  # 列表展示用短版
                    "content": row[2] or "",  # 2026-08-08: 全文通道 (不再只给 500 字)
                    "cosine": float(row[3]) if row[3] else 0.0,
                    "created_at": row[4] if len(row) > 4 else "",
                    "kind": kind,
                })
            return results

    def insert_message(self, source_id: str, content: str,
                        embedding: list[float] | None = None,
                        metadata: dict | None = None):
        """写入 conversation_stream（2026-08-08 融合：原 v3_messages 已归档，改目标表）。

        字段映射:
          session_id <- metadata.session_id
          role       <- metadata.role
          turn_id    <- metadata.turn_id (int)
          trigger    <- 'live_buffer' (来源标识)
          source     <- 'live_buffer'
          timestamp  <- NOW() (LiveBuffer 批量路径无原始时间戳; sync_turn 直写段保留真实 ts)
          embedding  <- 计算好的向量 (可选)
          tool_calls / tool_results <- metadata 里的 (可选)

        2026-09-07 compression-aware durability (D):
          when ``timestamp`` is a valid value (not None, not fallback to NOW),
          the INSERT is rewritten as
            ``INSERT ... SELECT ... WHERE NOT EXISTS
               (matching session_id + role + timestamp)``
          so a re-attempted live-buffer PG insert for the same durable
          row is a no-op rather than a duplicate row.  Existing-row
          no-op is treated as durable success and committed.

          ``timestamp is None`` keeps the legacy INSERT shape (no dedupe
          predicate), preserving the existing batch path.

        F2 canonical source identity (2026-09-28, Candidate A):
          when ``metadata`` carries a COMPLETE identity tuple
          (host, session_id, event_id — ``msg_id`` accepted as the
          event_id alias; empty host normalises to ``'legacy'``), the
          INSERT takes the atomic path
            ``INSERT ... ON CONFLICT (host, session_id, event_id)
               WHERE <partial-index predicate> DO NOTHING RETURNING id``
          enforced by the partial unique index
          ``conversation_stream_host_session_event_uniq``.  No
          SELECT-then-INSERT race: concurrent writers of the same
          identity collapse to one row.  A conflict (duplicate) is a
          durable no-op, committed, and reported as ``False``; a fresh
          insert reports ``True``.  Callers that ignore the return value
          (e.g. LiveBuffer._flush, which acks on no-exception) are
          unaffected.  Incomplete identity (missing event_id/session_id)
          keeps the exact legacy shapes below, so historic callers and
          NULL-identity rows are untouched.
        """
        with self.lease() as conn:
            if not conn:
                return None
            cur = conn.cursor()
            emb_str = None
            if embedding:
                emb_str = "[" + ",".join(str(x) for x in embedding) + "]"
            metadata = metadata or {}
            role = str(metadata.get("role", ""))
            session_id = str(metadata.get("session_id", ""))
            turn_id = metadata.get("turn_id")
            tc_json = json.dumps(metadata.get("tool_calls") or [])
            tr_json = json.dumps(metadata.get("tool_results") or [])
            # F2 identity normalisation (additive; legacy callers unaffected).
            _host = str(metadata.get("host") or "").strip() or "legacy"
            _event = str(metadata.get("event_id") or metadata.get("msg_id") or "").strip()
            # P0-A provenance: the host turn this source row belongs to.
            # Absent/empty for callers that do not carry it; the identity
            # INSERT binds it as NULL in that case (see
            # _insert_message_with_identity).
            _host_turn = str(metadata.get("host_turn_id") or "").strip()
            _session_source = str(metadata.get("session_source") or "").strip()
            _scope = ""
            _project_id = ""
            _agent_id = ""
            if metadata.get("_trusted_attribution") is True:
                _scope = str(metadata.get("scope") or "").strip().lower()
                _project_id = str(metadata.get("project_id") or "").strip()
                _agent_id = str(metadata.get("agent_id") or "").strip()
            if _host and session_id and _event:
                _inserted = self._insert_message_with_identity(
                    cur, session_id, role, content, turn_id,
                    metadata.get("timestamp"), tc_json, tr_json,
                    emb_str, _host, _event, _host_turn,
                    session_source=_session_source,
                    scope=_scope,
                    project_id=_project_id,
                    agent_id=_agent_id)
                conn.commit()
                return _inserted
            # Normalize all supported input forms before binding to timestamptz.
            ts_value = _normalize_timestamp(metadata.get("timestamp"))
            # 2026-09-07 (D): decide whether timestamp is "real" (not the
            # NOW() fallback).  ``_normalize_timestamp`` returns None for
            # unknown / unset inputs; only then do we fall back to NOW()
            # and skip dedupe.  Any other value (datetime / str / epoch)
            # is treated as authoritative and enables the
            # WHERE-NOT-EXISTS dedupe predicate.
            ts_authoritative = ts_value is not None
            if emb_str:
                if ts_authoritative:
                    cur.execute("""
                        INSERT INTO conversation_stream
                            (session_id, role, content, trigger, turn_id, timestamp, source,
                             embedding, tool_calls, tool_results)
                        SELECT %s, %s, %s, 'live_buffer', %s, %s::timestamptz, 'live_buffer',
                               %s::vector, %s::jsonb, %s::jsonb
                        WHERE NOT EXISTS (
                            SELECT 1 FROM conversation_stream
                             WHERE session_id = %s
                               AND role = %s
                               AND timestamp = %s::timestamptz
                        )
                    """, (session_id, role, content, turn_id, ts_value,
                          emb_str, tc_json, tr_json,
                          session_id, role, ts_value))
                else:
                    cur.execute("""
                        INSERT INTO conversation_stream
                            (session_id, role, content, trigger, turn_id, timestamp, source,
                             embedding, tool_calls, tool_results)
                        VALUES (%s, %s, %s, 'live_buffer', %s,
                                COALESCE(%s::timestamptz, NOW()), 'live_buffer',
                                %s::vector, %s::jsonb, %s::jsonb)
                    """, (session_id, role, content, turn_id, ts_value, emb_str, tc_json, tr_json))
            else:
                if ts_authoritative:
                    cur.execute("""
                        INSERT INTO conversation_stream
                            (session_id, role, content, trigger, turn_id, timestamp, source,
                             tool_calls, tool_results)
                        SELECT %s, %s, %s, 'live_buffer', %s, %s::timestamptz, 'live_buffer',
                               %s::jsonb, %s::jsonb
                        WHERE NOT EXISTS (
                            SELECT 1 FROM conversation_stream
                             WHERE session_id = %s
                               AND role = %s
                               AND timestamp = %s::timestamptz
                        )
                    """, (session_id, role, content, turn_id, ts_value,
                          tc_json, tr_json,
                          session_id, role, ts_value))
                else:
                    cur.execute("""
                        INSERT INTO conversation_stream
                            (session_id, role, content, trigger, turn_id, timestamp, source,
                             tool_calls, tool_results)
                        VALUES (%s, %s, %s, 'live_buffer', %s,
                                COALESCE(%s::timestamptz, NOW()), 'live_buffer',
                                %s::jsonb, %s::jsonb)
                    """, (session_id, role, content, turn_id, ts_value, tc_json, tr_json))
            conn.commit()

    _F2_IDENTITY_CONFLICT_PREDICATE = (
        "host IS NOT NULL AND session_id IS NOT NULL AND event_id IS NOT NULL"
    )

    #: Columns only the F2 identity INSERT names. A missing *any other* column
    #: is a genuine error and must not be mistaken for "pre-F2 schema".
    _F2_IDENTITY_COLUMNS = ("host", "event_id")

    #: SQLSTATEs that mean "this install has no F2 identity support yet":
    #:   42703 undefined_column        — host / event_id do not exist
    #:   42P10 invalid_column_reference — ON CONFLICT has no matching unique
    #:                                    index (the partial arbiter is absent)
    _F2_PRESCHEMA_SQLSTATES = frozenset({"42703", "42P10"})

    def _is_f2_preschema_error(self, err: Exception) -> bool:
        """True only for "no F2 identity columns / no arbiter index" errors.

        The previous predicate was ``"does not exist" in msg and (... or
        "column" in msg)``, which matched *any* missing column and silently
        degraded unrelated failures into a legacy insert. The 42P10 case (the
        arbiter index simply not being created) was not matched at all, so the
        fallback never ran and the source row was lost with an exception.

        Detection is by SQLSTATE, not by string matching, with a narrow textual
        fallback for drivers/doubles that carry no SQLSTATE. Neither branch
        logs the statement or its parameters.
        """
        sqlstate = getattr(err, "sqlstate", None) or ""
        diag = getattr(err, "diag", None)
        if not sqlstate and diag is not None:
            sqlstate = getattr(diag, "sqlstate", None) or ""
        if not sqlstate:
            pgcode = getattr(type(err), "pgcode", None)
            sqlstate = pgcode if isinstance(pgcode, str) else ""
        text = str(err).lower()
        mentions_index = "conversation_stream_host_session_event_uniq" in text
        if sqlstate in self._F2_PRESCHEMA_SQLSTATES:
            if sqlstate == "42P10" or mentions_index:
                return True
            # 42703: only the identity columns justify the legacy shape
            return any(f'"{col}"' in text for col in self._F2_IDENTITY_COLUMNS)
        # No usable SQLSTATE: accept only an unambiguous, F2-specific message.
        if "does not exist" in text and mentions_index:
            return True
        if "does not exist" in text and "column" in text and any(
                f'"{col}"' in text for col in self._F2_IDENTITY_COLUMNS):
            return True
        return False

    #: The provenance column added by the P0-A upgrade. A missing column here
    #: means a partial upgrade window (code new, schema SQL not yet applied);
    #: it justifies dropping ONLY this column, never the F2 identity.
    _HOST_TURN_COLUMN = "host_turn_id"
    _OPTIONAL_PROVENANCE_COLUMNS = ("host_turn_id", "session_source")

    @staticmethod
    def _extract_sqlstate(err: Exception) -> str:
        sqlstate = getattr(err, "sqlstate", None) or ""
        diag = getattr(err, "diag", None)
        if not sqlstate and diag is not None:
            sqlstate = getattr(diag, "sqlstate", None) or ""
        if not sqlstate:
            pgcode = getattr(type(err), "pgcode", None)
            sqlstate = pgcode if isinstance(pgcode, str) else ""
        return sqlstate

    def _is_missing_host_turn_column_error(self, err: Exception) -> bool:
        """True only for SQLSTATE 42703 undefined_column on ``host_turn_id``."""
        return self._missing_optional_provenance_column(err, (self._HOST_TURN_COLUMN,)) is not None

    def _missing_optional_provenance_column(self, err: Exception, active_cols) -> str | None:
        """Return the active optional provenance column missing in a partial upgrade (42703)."""
        if self._extract_sqlstate(err) != "42703":
            return None
        msg = str(err)
        for col in active_cols:
            if f'"{col}"' in msg:
                return col
        return None

    def _insert_message_with_identity(self, cur, session_id: str, role: str,
                                      content: str, turn_id,
                                      timestamp, tc_json: str, tr_json: str,
                                      emb_str: str | None,
                                      host: str, event_id: str,
                                      host_turn_id: str = "",
                                      session_source: str = "",
                                      scope: str = "",
                                      project_id: str = "",
                                      agent_id: str = "") -> bool:
        """Atomic insert-if-absent for one canonical (host, session, event).

        Returns True when the row was freshly inserted, False when the
        identity already existed (duplicate no-op).  Never SELECTs first:
        the partial unique index arbiter makes concurrent writers collapse
        to a single row.

        When trusted scope attribution is supplied, ``scope`` / ``project_id``
        / ``agent_id`` are mandatory columns (never silently dropped) and an
        existing row with a conflicting attribution raises
        :class:`AttributionConflictError`.
        """
        ts_value = _normalize_timestamp(timestamp)
        scope_n = str(scope or "").strip().lower()
        pid_n = str(project_id or "").strip()
        aid_n = str(agent_id or "").strip()
        has_scope = bool(scope_n or pid_n or aid_n)
        if has_scope:
            from .memory_scope import MemoryScope

            MemoryScope(
                scope=scope_n,
                project_id=pid_n,
                agent_id=aid_n,
                session_id=session_id,
            ).validate()

        opt_values = {
            "host_turn_id": host_turn_id or None,
            "session_source": session_source or None,
        }
        opt_cols = list(self._OPTIONAL_PROVENANCE_COLUMNS)

        def _build_identity_insert(active_opt_cols: list[str]) -> tuple[str, tuple]:
            cols = ["session_id", "role", "content", "trigger", "turn_id", "timestamp", "source"]
            vals = ["%s", "%s", "%s", "'live_buffer'", "%s", "COALESCE(%s::timestamptz, NOW())", "'live_buffer'"]
            params: list[Any] = [session_id, role, content, turn_id, ts_value]
            if emb_str:
                cols.append("embedding")
                vals.append("%s::vector")
                params.append(emb_str)
            cols.extend(["tool_calls", "tool_results", "host", "event_id", *active_opt_cols])
            vals.extend(["%s::jsonb", "%s::jsonb", "%s", "%s", *(["%s"] * len(active_opt_cols))])
            params.extend([tc_json, tr_json, host, event_id, *(opt_values[c] for c in active_opt_cols)])
            if has_scope:
                cols.extend(["scope", "project_id", "agent_id"])
                vals.extend(["%s", "%s", "%s"])
                params.extend([scope_n, pid_n or None, aid_n or None])
            stmt = f"""
                        INSERT INTO conversation_stream
                            ({", ".join(cols)})
                        VALUES ({", ".join(vals)})
                        ON CONFLICT (host, session_id, event_id)
                        WHERE host IS NOT NULL AND session_id IS NOT NULL AND event_id IS NOT NULL
                        DO NOTHING RETURNING id
                    """
            return stmt, tuple(params)

        last_err: Exception | None = None
        while True:
            _stmt, _params = _build_identity_insert(opt_cols)
            try:
                cur.execute(_stmt, _params)
                try:
                    _row = cur.fetchone()
                except Exception:
                    _row = None
                if _row is not None:
                    return True
                if has_scope:
                    cur.execute(
                        "SELECT COALESCE(scope, ''), COALESCE(project_id, ''), COALESCE(agent_id, '') "
                        "FROM conversation_stream WHERE host = %s AND session_id = %s AND event_id = %s LIMIT 1",
                        (host, session_id, event_id),
                    )
                    ex_row = cur.fetchone()
                    if ex_row is not None:
                        ex_tuple = (
                            str(ex_row[0] or "").strip().lower(),
                            str(ex_row[1] or "").strip(),
                            str(ex_row[2] or "").strip(),
                        )
                        if ex_tuple != (scope_n, pid_n, aid_n):
                            raise AttributionConflictError(
                                "existing conversation_stream row has conflicting attribution"
                            )
                return False
            except AttributionConflictError:
                raise
            except Exception as _e:
                last_err = _e
                if has_scope and self._missing_optional_provenance_column(_e, ("scope", "project_id", "agent_id")) is not None:
                    _conn = getattr(cur, "connection", None)
                    if _conn is not None:
                        try:
                            _conn.rollback()
                        except Exception:
                            pass
                    raise ScopeSchemaRequiredError(
                        "conversation_stream scope columns missing; run m1_scope_attribution migration"
                    ) from _e
                _missing = self._missing_optional_provenance_column(_e, opt_cols)
                if _missing is not None:
                    _conn = getattr(cur, "connection", None)
                    if _conn is None:
                        raise
                    try:
                        _conn.rollback()
                    except Exception as _rb:
                        raise RuntimeError(
                            f"cannot roll back after the {_missing} fallback was "
                            f"required; the source row was NOT written: {_safe_err(_rb)}"
                        ) from _e
                    logger.warning(
                        "insert_message %s fallback (partial upgrade): %s "
                        "— canonical identity retained, provenance "
                        "UNAVAILABLE until the upgrade is applied",
                        _missing, _safe_err(_e)[:160],
                    )
                    opt_cols.remove(_missing)
                    continue
                break
        assert last_err is not None
        if has_scope or not self._is_f2_preschema_error(last_err):
            raise last_err
        conn = getattr(cur, "connection", None)
        if conn is None:
            raise last_err
        logger.warning(
            "insert_message identity fallback (pre-F2 schema): %s "
            "— source row preserved, canonical idempotency UNAVAILABLE "
            "until the F2 upgrade is applied",
            _safe_err(last_err)[:160])
        try:
            conn.rollback()
        except Exception as _rb:
            raise RuntimeError(
                "cannot roll back after the pre-F2 identity fallback was "
                f"required; the source row was NOT written: {_safe_err(_rb)}"
            ) from last_err
        if emb_str:
            cur.execute("""
                INSERT INTO conversation_stream
                    (session_id, role, content, trigger, turn_id, timestamp, source,
                     embedding, tool_calls, tool_results)
                VALUES (%s, %s, %s, 'live_buffer', %s,
                        COALESCE(%s::timestamptz, NOW()), 'live_buffer',
                        %s::vector, %s::jsonb, %s::jsonb)
            """, (session_id, role, content, turn_id, ts_value,
                  emb_str, tc_json, tr_json))
        else:
            cur.execute("""
                INSERT INTO conversation_stream
                    (session_id, role, content, trigger, turn_id, timestamp, source,
                     tool_calls, tool_results)
                VALUES (%s, %s, %s, 'live_buffer', %s,
                        COALESCE(%s::timestamptz, NOW()), 'live_buffer',
                        %s::jsonb, %s::jsonb)
            """, (session_id, role, content, turn_id, ts_value,
                  tc_json, tr_json))
        return True

    def _fire_topics_commit(self, on_topics_commit=None) -> None:
        cb = on_topics_commit
        if cb is None:
            cb = getattr(self, "_on_topics_commit", None)
        if not callable(cb):
            return
        try:
            cb()
        except Exception:
            logger.debug("on_topics_commit callback failed", exc_info=True)

    def insert_card(self, source_id: str, title: str, content: str, category: str,
                    tags: list[str] | None = None, embedding: list[float] | None = None,
                    embed_cfg=None, on_topics_commit=None):
        """写 topics.

        embed_cfg: ``build_embed_cfg(cfg)`` 的工厂结果 — **有 embedding 必须传**,
        fingerprint 从 ``embed_cfg['_fingerprint']`` 取得后写到 ``embed_model`` 列.
        未传 embed_cfg 但传了 embedding → fail-closed, 立即 ValueError, 禁止
        手拼 fingerprint / 硬编码默认 model / 零向量兜底.

        旧 schema 兼容: 表缺 ``embed_model`` 列时, INSERT 走 fallback 旧 SQL,
        静默退化为不写该列 (列 DEFAULT '' 由迁移后 schema 接住).
        """
        committed = False
        with self.lease() as conn:
            if not conn:
                return
            cur = conn.cursor()
            emb_str = None
            fp = ""
            if embedding:
                emb_str = "[" + ",".join(str(x) for x in embedding) + "]"
                fp, _ = _resolve_embed_cfg(embed_cfg)
            if emb_str:
                try:
                    cur.execute("""
                        INSERT INTO topics
                            (topic_id, title, summary, body, keywords, note_ref,
                             embedding, embed_model, status, created_at, updated_at)
                        VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s,
                                'active', NOW(), NOW())
                        ON CONFLICT (topic_id) DO UPDATE SET
                            title = EXCLUDED.title,
                            summary = EXCLUDED.summary,
                            body = EXCLUDED.body,
                            keywords = EXCLUDED.keywords,
                            note_ref = EXCLUDED.note_ref,
                            embedding = COALESCE(EXCLUDED.embedding, topics.embedding),
                            embed_model = EXCLUDED.embed_model,
                            status = 'active',
                            updated_at = NOW()
                    """, (source_id, title, content, content, tags or [],
                          category, emb_str, fp))
                except Exception as _e_ins:
                    if _is_undefined_column_error(_e_ins):
                        # 2026-08-22: 先 rollback 再兜底 — psycopg2 事务已 abort,
                        # 直接跑旧 SQL 必然 InFailedSqlTransaction (生产实证的死 fallback).
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                        # 旧 schema 兼容: 表缺 embed_model 列, 走不带该列的 fallback
                        logger.warning(
                            "pg_store.insert_card: 表缺 embed_model 列, 走旧 SQL "
                            "(DEFAULT '' 由迁移后 schema 接住): %s", _safe_err(_e_ins)[:120]
                        )
                        cur.execute("""
                            INSERT INTO topics
                                (topic_id, title, summary, body, keywords, note_ref,
                                 embedding, status, created_at, updated_at)
                            VALUES (%s, %s, %s, %s, %s, %s, %s::vector,
                                    'active', NOW(), NOW())
                            ON CONFLICT (topic_id) DO UPDATE SET
                                title = EXCLUDED.title,
                                summary = EXCLUDED.summary,
                                body = EXCLUDED.body,
                                keywords = EXCLUDED.keywords,
                                note_ref = EXCLUDED.note_ref,
                                embedding = COALESCE(EXCLUDED.embedding, topics.embedding),
                                status = 'active',
                                updated_at = NOW()
                        """, (source_id, title, content, content, tags or [],
                              category, emb_str))
                    else:
                        raise
            else:
                cur.execute("""
                    INSERT INTO topics
                        (topic_id, title, summary, body, keywords, note_ref, status, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, 'active', NOW(), NOW())
                    ON CONFLICT (topic_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        summary = EXCLUDED.summary,
                        body = EXCLUDED.body,
                        keywords = EXCLUDED.keywords,
                        note_ref = EXCLUDED.note_ref,
                        status = 'active',
                        updated_at = NOW()
                """, (source_id, title, content, content, tags or [], category))
            conn.commit()
            committed = True
        if committed:
            self._fire_topics_commit(on_topics_commit)

    def delete_card(self, source_id: str, on_topics_commit=None, actor: ReadContext | None = None):
        """删除主题卡及其 topic_entries，返回删除的总行数。"""
        if actor is not None and not getattr(actor, "unrestricted", False):
            from .memory_scope import ERR_SCOPE_OWNERSHIP_CONFLICT, ScopeEnforcementError
            raise ScopeEnforcementError(
                "Scoped delete_card is not permitted on unscoped topics/topic_entries tables",
                error_code=ERR_SCOPE_OWNERSHIP_CONFLICT,
            )
        removed = 0
        committed = False
        with self.lease() as conn:
            if not conn:
                return 0
            cur = conn.cursor()
            cur.execute("DELETE FROM topic_entries WHERE topic_id = %s", (source_id,))
            removed_entries = cur.rowcount or 0
            cur.execute("DELETE FROM topics WHERE topic_id = %s", (source_id,))
            removed_topics = cur.rowcount or 0
            conn.commit()
            removed = removed_entries + removed_topics
            committed = True
        if committed:
            self._fire_topics_commit(on_topics_commit)
        return removed

    def _get_qa_pair(self, source_id: str, read_context: Any = None) -> dict | None:
        """按引擎自己打印的 qa 引用形态取 qa_pairs 原文。

        接受两种形式:
          * 数字代理形式 ``qa_<qa_pairs.id>`` —— recall_pool.py 里
            ``f"qa_{_r[0]}"``（``_r[0]`` 即 qa_pairs.id）打印的就是它;
          * 规范形式 ``qa_pairs.source_id`` 原串（如
            ``qa_sync/pi/b03-session-a/b03A-0001``）。

        查不到一律返回 None（不抛异常），由调用方落回旧命名空间分支。
        """
        from .memory_scope import has_table_scope_columns, qa_scope_sql_filter

        _rest = source_id[3:]
        _scoped = read_context is not None and not getattr(read_context, "unrestricted", False)
        try:
            with self.lease() as conn:
                if not conn:
                    return None
                with conn.cursor() as cur:
                    has_scope = has_table_scope_columns(cur, "qa_pairs")
                    if _scoped and not has_scope:
                        return None
                    if has_scope:
                        scope_sql, scope_params = qa_scope_sql_filter(read_context)
                        scope_clause = f" AND {scope_sql}"
                    else:
                        scope_clause = ""
                        scope_params = ()
                    if _rest.isdigit():
                        cur.execute(
                            "SELECT id, source_id, session_id, turn_id, question, answer, "
                            f"timestamp FROM qa_pairs WHERE id = %s{scope_clause} LIMIT 1",
                            (int(_rest), *scope_params),
                        )
                    else:
                        cur.execute(
                            "SELECT id, source_id, session_id, turn_id, question, answer, "
                            f"timestamp FROM qa_pairs WHERE source_id = %s{scope_clause} LIMIT 1",
                            (source_id, *scope_params),
                        )
                    row = cur.fetchone()
                    if not row:
                        return None
                    # content 必须非空: question 缺失时只让 Q 段为空，A 段保留
                    _ts = str(row[6])[:19] if row[6] else ""
                    return {
                        "content": f"[{_ts}] Q: {row[4] or ''}\nA: {row[5] or ''}",
                        "metadata": {
                            "role": "qa",
                            "qa_id": row[0],
                            "qa_source_id": row[1],
                            # 必须是该行自己的 session_id，绝不从传入字符串编造
                            "session_id": row[2],
                            "turn_id": row[3],
                            "timestamp": str(row[6]) if row[6] else None,
                        },
                    }
        except Exception as e:
            logger.error("_get_qa_pair(%r) 失败: %s", source_id, e)
            return None

    def get_message_context(self, source_id: str, read_context: Any = None) -> dict | None:
        """按 source_id/id 从 conversation_stream 获取消息原文。"""
        from .memory_scope import has_table_scope_columns, qa_scope_sql_filter

        # 缺陷修复: 召回引擎打印的引用（qa_<row id> / 规范 qa_*）此前读路径
        # 从不解析，qa_1 落空 -> "source_id 未找到"。这里先解析引擎自己发出的
        # 引用，查不到再原样落回下面未改动的 conversation_stream 逻辑。
        sid = (source_id or "").strip()
        if sid.startswith("qa_"):
            _qa = self._get_qa_pair(sid, read_context=read_context)
            if _qa:
                return _qa
        _scoped = read_context is not None and not getattr(read_context, "unrestricted", False)
        try:
            with self.lease() as conn:
                if not conn:
                    return None
                with conn.cursor() as cur:
                    has_scope = has_table_scope_columns(cur, "conversation_stream")
                    if _scoped and not has_scope:
                        return None
                    if has_scope:
                        scope_sql, scope_params = qa_scope_sql_filter(read_context)
                        scope_clause = f" AND {scope_sql}"
                    else:
                        scope_clause = ""
                        scope_params = ()
                    # 主路径: conversation_stream（按 id 或 session_id+content 前缀兜底）
                    # source_id 可能是纯数字 id 或 live/session/msg_id 格式
                    _id = None
                    if source_id.isdigit():
                        _id = int(source_id)
                    if _id is not None:
                        cur.execute(
                            "SELECT content, role, session_id, turn_id, timestamp, tool_calls "
                            f"FROM conversation_stream WHERE id = %s{scope_clause} LIMIT 1",
                            (_id, *scope_params),
                        )
                    else:
                        cur.execute(
                            "SELECT content, role, session_id, turn_id, timestamp, tool_calls "
                            "FROM conversation_stream "
                            f"WHERE session_id = %s{scope_clause} ORDER BY id DESC LIMIT 1",
                            (source_id, *scope_params),
                        )
                    row = cur.fetchone()
                    if row:
                        return {
                            "content": row[0],
                            "metadata": {
                                "role": row[1],
                                "session_id": row[2],
                                "turn_id": row[3],
                                "timestamp": str(row[4]) if row[4] else None,
                                "tool_calls": row[5],
                            },
                        }
                    return None
        except Exception as e:
            logger.error("get_message_context(%r) 失败: %s", source_id, e)
            return None

    def get_card_by_source_id(self, source_id: str, read_context: Any = None) -> dict | None:
        """按 source_id 从 v3_cards 取卡片内容"""
        from .memory_scope import has_table_scope_columns, qa_scope_sql_filter

        _scoped = read_context is not None and not getattr(read_context, "unrestricted", False)
        try:
            with self.lease() as conn:
                if not conn:
                    return None
                with conn.cursor() as cur:
                    has_scope = has_table_scope_columns(cur, "topics")
                    if _scoped and not has_scope:
                        return None
                    if has_scope:
                        scope_sql, scope_params = qa_scope_sql_filter(read_context)
                        scope_clause = f" AND {scope_sql}"
                    else:
                        scope_clause = ""
                        scope_params = ()
                    # topic lane 打印的是 f"topic_{tid}"（recall_pool.py），
                    # topics.topic_id 存的是裸 tid，故先剥命名空间前缀
                    _lookup = source_id[6:] if source_id.startswith("topic_") else source_id
                    cur.execute(
                        f"SELECT COALESCE(body, summary, '') FROM topics WHERE topic_id = %s{scope_clause}",
                        (_lookup, *scope_params),
                    )
                    row = cur.fetchone()
                    if row:
                        return {"content": row[0] if row[0] else ""}
                    return None
        except Exception as e:
            logger.error("get_card_by_source_id(%r) 失败: %s", source_id, e)
            return None

    def close(self):
        self._closed = True
        if getattr(self, "_pool", None) is not None:
            self._conn = None
            self._connected = False
            return
        if self._conn:
            self._conn.close()
            self._conn = None
            self._connected = False

    def get_all_card_embeddings(self) -> tuple[list[str], list[str], list]:
        """获取全部 v3_cards 的 embedding + title (用于聚类去重)

        Returns:
            (source_ids, titles, embeddings_matrix)
            embeddings_matrix 是 list[list[float]]，每行一个 card 的 embedding
            无 embedding 的 card 不返回
        """
        try:
            with self.lease() as conn:
                if not conn:
                    return [], [], []
                cur = conn.cursor()
                cur.execute(
                    "SELECT topic_id, COALESCE(title, ''), embedding::text "
                    "FROM topics WHERE embedding IS NOT NULL"
                )
                sids, titles, embs = [], [], []
                for row in cur.fetchall():
                    sids.append(row[0])
                    titles.append(row[1])
                    emb_str = row[2].strip("[]") if row[2] else ""
                    if emb_str:
                        try:
                            embs.append([float(x) for x in emb_str.split(",")])
                        except Exception:
                            continue
                return sids, titles, embs
        except Exception as e:
            logger.warning("get_all_card_embeddings 失败: %s", _safe_err(e)[:200])
            return [], [], []

    def search_keyword(self, query: str, limit: int = 20) -> list[dict]:
        """关键词搜索 v3_cards — SQL ILIKE，不走文件扫描

        Args:
            query: 搜索词（中文直接子串匹配）
            limit: 返回上限

        Returns:
            [{source_id, title, category, tags, content_preview, cosine=0, rrf_score}, ...]
        """
        terms = [t.strip() for t in query.split() if t.strip() and len(t.strip()) > 1]
        if not terms and query.strip():
            terms = [query.strip()]
        if not terms:
            return []

        try:
            with self.lease() as conn:
                if not conn:
                    return []
                cur = conn.cursor()
                # 用参数化 LIKE 模式避免 psycopg2 的 % 转义问题
                like_conditions = []
                params = []
                for t in terms:
                    pat = f"%{t}%"
                    like_conditions.append(
                        "(title ILIKE %s OR COALESCE(note_ref, status, '') ILIKE %s"
                        " OR EXISTS (SELECT 1 FROM unnest(COALESCE(keywords, ARRAY[]::text[])) AS kw WHERE kw ILIKE %s)"
                        " OR COALESCE(body, '') ILIKE %s)"
                    )
                    params.extend([pat, pat, pat, pat])

                where = " AND ".join(like_conditions) if len(like_conditions) > 1 else like_conditions[0]

                # ORDER BY 也参数化
                title_pat = f"%{terms[0]}%"
                sql = f"""
                    SELECT topic_id, COALESCE(title, ''), COALESCE(note_ref, status, ''),
                           keywords::text, LEFT(COALESCE(body, summary, ''), 200),
                           COALESCE(created_at::text, '')
                    FROM topics
                    WHERE {where}
                    ORDER BY
                        CASE WHEN title ILIKE %s THEN 0 ELSE 1 END,
                        created_at DESC
                    LIMIT %s
                """
                params.append(title_pat)
                params.append(limit)
                cur.execute(sql, params)

                results = []
                for row in cur.fetchall():
                    source_id, title, category, tags_str, preview = row[0], row[1], row[2], row[3], row[4]
                    created_at = row[5] if len(row) > 5 else ""
                    tags = []
                    if tags_str and tags_str.startswith("{"):
                        tags = [t.strip('"') for t in tags_str.strip("{}").split(",") if t.strip()]
                    score = 0.0
                    q = query.lower()
                    tl = title.lower() if title else ""
                    if q in tl:
                        score = 0.8
                    elif tags and any(q in (t.lower() if t else "") for t in tags):
                        score = 0.6
                    else:
                        score = 0.4
                    results.append({
                        "source_id": source_id,
                        "title": title,
                        "category": category,
                        "tags": tags,
                        "content_preview": preview,
                        "cosine": 0.0,
                        "rrf_score": score,
                        "created_at": created_at,
                        "kind": "card",
                    })
                return results
        except Exception as e:
            logger.warning("search_keyword 失败: %s", _safe_err(e)[:200])
            return []

    def insert_effective(self, source_id, pool_role, title, content, embedding, scope_id="", metadata=None,
                         embed_cfg=None):
        """插入 effective_pool

        metadata: 可选 dict — 存关联信息 (如 yin_segment 的 topic_ids)。

        embed_cfg: ``build_embed_cfg(cfg)`` 工厂结果. **有 embedding 必须传**:
        fingerprint 从 ``embed_cfg['_fingerprint']`` 取得后写到 ``embed_model`` 列.
        未传 embed_cfg 但传了 embedding → fail-closed, 立即 ValueError, 禁止
        手拼 fingerprint / 硬编码默认 model / 零向量兜底.

        旧 schema 兼容: yin_paragraphs / observation_notes 表缺 ``embed_model`` 列时,
        INSERT/UPDATE 走 fallback 旧 SQL, 静默退化为不写该列 (列 DEFAULT '' 由迁移后
        schema 接住). 仅 catch psycopg2 "undefined_column" / "column does not exist"
        错误, 不静默吞配置 / 指纹错误.
        """
        with self.lease() as conn:
            if not conn:
                return
            emb_str = "[" + ",".join(str(x) for x in embedding) + "]" if embedding else None
            fp = ""
            if embedding:
                fp, _ = _resolve_embed_cfg(embed_cfg)
            import json as _json
            meta_str = _json.dumps(metadata, ensure_ascii=False) if metadata else None
            # source_qa_range 是 int8range；历史调用方也会传 "all" 等标签。
            # 非范围值写 NULL，原始标签保留在 links，避免类型错误和语义丢失。
            if isinstance(scope_id, str):
                scope_value = scope_id if scope_id[:1] in ("[", "(") and "," in scope_id else None
            else:
                scope_value = scope_id
            with conn.cursor() as cur:
                if pool_role == "yin_segment":
                    from .yin_revisions import paragraph_text
                    content = paragraph_text(content, 5000)
                    try:
                        cur.execute(
                            "UPDATE yin_paragraphs SET section = %s, content = %s, "
                            "embedding = %s::vector, embed_model = %s "
                            "WHERE yin_version = %s",
                            (title or "", content, emb_str, fp, str(source_id)),
                        )
                        if cur.rowcount == 0:
                            cur.execute(
                                "INSERT INTO yin_paragraphs "
                                "(yin_version, section, content, embedding, "
                                "embed_model, created_at) "
                                "VALUES (%s, %s, %s, %s::vector, %s, NOW())",
                                (str(source_id), title or "", content, emb_str, fp),
                            )
                    except Exception as _e_ins:
                        if _is_undefined_column_error(_e_ins):
                            # 2026-08-22: 先 rollback 再兜底 (同 insert_card, 防 InFailedSqlTransaction).
                            try:
                                conn.rollback()
                            except Exception:
                                pass
                            logger.warning(
                                "pg_store.insert_effective: yin_paragraphs 缺 embed_model 列, "
                                "走旧 SQL: %s", _safe_err(_e_ins)[:120]
                            )
                            cur.execute(
                                "UPDATE yin_paragraphs SET section = %s, content = %s, "
                                "embedding = %s::vector "
                                "WHERE yin_version = %s",
                                (title or "", content, emb_str, str(source_id)),
                            )
                            if cur.rowcount == 0:
                                cur.execute(
                                    "INSERT INTO yin_paragraphs "
                                    "(yin_version, section, content, embedding, created_at) "
                                    "VALUES (%s, %s, %s, %s::vector, NOW())",
                                    (str(source_id), title or "", content, emb_str),
                                )
                        else:
                            raise
                else:
                    meta_str = _json.dumps({**(metadata or {}), "title": title, "pool_role": pool_role, "scope_id": scope_id}, ensure_ascii=False)
                    try:
                        cur.execute(
                            "UPDATE observation_notes SET content = %s, source_qa_range = %s, "
                            "links = %s::jsonb, embedding = %s::vector, "
                            "embed_model = %s WHERE version = %s",
                            (content[:5000], scope_value, meta_str, emb_str, fp, str(source_id)),
                        )
                        if cur.rowcount == 0:
                            cur.execute(
                                "INSERT INTO observation_notes "
                                "(version, content, source_qa_range, links, "
                                "embedding, embed_model, created_at) "
                                "VALUES (%s, %s, %s, %s::jsonb, %s::vector, %s, NOW())",
                                (str(source_id), content[:5000], scope_value, meta_str,
                                 emb_str, fp),
                            )
                    except Exception as _e_ins:
                        if _is_undefined_column_error(_e_ins):
                            # 2026-08-22: 先 rollback 再兜底 (同 insert_card, 防 InFailedSqlTransaction).
                            try:
                                conn.rollback()
                            except Exception:
                                pass
                            logger.warning(
                                "pg_store.insert_effective: observation_notes 缺 embed_model 列, "
                                "走旧 SQL: %s", _safe_err(_e_ins)[:120]
                            )
                            cur.execute(
                                "UPDATE observation_notes SET content = %s, source_qa_range = %s, "
                                "links = %s::jsonb, embedding = %s::vector WHERE version = %s",
                                (content[:5000], scope_value, meta_str, emb_str, str(source_id)),
                            )
                            if cur.rowcount == 0:
                                cur.execute(
                                    "INSERT INTO observation_notes "
                                    "(version, content, source_qa_range, links, "
                                    "embedding, created_at) "
                                    "VALUES (%s, %s, %s, %s::jsonb, %s::vector, NOW())",
                                    (str(source_id), content[:5000], scope_value, meta_str,
                                     emb_str),
                                )
                        else:
                            raise

            conn.commit()

    def search_effective(self, query_emb, pool_role=None, limit=10):
        """cosine 召回 effective_pool"""
        with self.lease() as conn:
            if not conn:
                return []
            emb_str = "[" + ",".join(str(x) for x in query_emb) + "]"
            with conn.cursor() as cur:
                exact_table = None
                if pool_role == "yin_segment":
                    # M03: expose the paragraph ``id`` so the injection layer can
                    # suppress an invalidated paragraph (additive column only —
                    # the row set, order and cosine are unchanged).
                    sql = (
                        "SELECT yin_version, section, content, "
                        "1 - (embedding <=> %s::vector) AS cosine, id, created_at "
                        "FROM yin_paragraphs WHERE embedding IS NOT NULL "
                    )
                    params = [emb_str, emb_str]
                    sql += "ORDER BY embedding <=> %s::vector LIMIT %s"
                    params.append(limit)
                    exact_table = "yin_paragraphs"
                elif pool_role:
                    sql = (
                        "SELECT version, COALESCE(links->>'title', ''), content, "
                        "1 - (embedding <=> %s::vector) AS cosine, id "
                        "FROM observation_notes WHERE embedding IS NOT NULL "
                    )
                    params = [emb_str, emb_str]
                    sql += "ORDER BY embedding <=> %s::vector LIMIT %s"
                    params.append(limit)
                    exact_table = "observation_notes"
                else:
                    yin_sql = (
                        "SELECT yin_version AS source_id, section AS title, content, "
                        "1 - (embedding <=> %s::vector) AS cosine, TRUE AS is_yin, id, created_at "
                        "FROM yin_paragraphs WHERE embedding IS NOT NULL "
                        "ORDER BY embedding <=> %s::vector LIMIT %s"
                    )
                    obs_sql = (
                        "SELECT version AS source_id, COALESCE(links->>'title', ''), content, "
                        "1 - (embedding <=> %s::vector) AS cosine, FALSE AS is_yin, id, created_at "
                        "FROM observation_notes WHERE embedding IS NOT NULL "
                        "ORDER BY embedding <=> %s::vector LIMIT %s"
                    )
                    yin_rows, _ = query_with_exact_fallback(
                        cur, yin_sql, [emb_str, emb_str, limit], table="yin_paragraphs",
                        context="pg_store.search_effective",
                    )
                    obs_rows, _ = query_with_exact_fallback(
                        cur, obs_sql, [emb_str, emb_str, limit], table="observation_notes",
                        context="pg_store.search_effective",
                    )
                    rows = sorted(
                        list(yin_rows) + list(obs_rows),
                        key=lambda r: float(r[3]) if r[3] is not None else -1.0,
                        reverse=True,
                    )[: max(int(limit or 0), 0)]
                if exact_table is not None:
                    rows, _ = query_with_exact_fallback(
                        cur, sql, params, table=exact_table,
                        context="pg_store.search_effective",
                    )
                suppressed_notes: frozenset[str] = frozenset()
                if pool_role != "yin_segment" and callable(getattr(cur, "fetchone", None)):
                    from .derived_suppression import (
                        DERIVED_KIND_OBSERVER_NOTE,
                        log_degraded,
                        read_suppression_cursor,
                        table_installed,
                    )

                    if table_installed(cur):
                        note_sup = read_suppression_cursor(cur, DERIVED_KIND_OBSERVER_NOTE)
                        log_degraded(note_sup, "pg_store.search_effective notes", logger)
                        suppressed_notes = note_sup.ids
                out = []
                yin_indices = set()
                for r in rows:
                    is_yin_row = (
                        pool_role == "yin_segment"
                        or (not pool_role and len(r) > 4 and bool(r[4]))
                    )
                    if not is_yin_row:
                        note_id = r[5] if (not pool_role and len(r) > 5) else (r[4] if (pool_role and len(r) > 4) else None)
                        if note_id is not None and str(note_id) in suppressed_notes:
                            continue
                    item = {
                        "source_id": r[0],
                        "title": r[1],
                        "content": r[2],
                        "cosine": float(r[3]),
                    }
                    # The mixed query uses a private discriminator. Do not
                    # interpret literal citation text in an observation as Yin.
                    if pool_role == "yin_segment":
                        if len(r) > 4:
                            item["id"] = r[4]
                        if len(r) > 5 and r[5] is not None:
                            item["created_at"] = r[5].isoformat() if hasattr(r[5], "isoformat") else str(r[5])
                        yin_indices.add(len(out))
                    elif not pool_role and len(r) > 4 and r[4]:
                        if len(r) > 5:
                            item["id"] = r[5]
                        if len(r) > 6 and r[6] is not None:
                            item["created_at"] = r[6].isoformat() if hasattr(r[6], "isoformat") else str(r[6])
                        yin_indices.add(len(out))
                    out.append(item)
                if yin_indices:
                    from .yin_revisions import filter_recalled
                    return filter_recalled(conn, out, yin_indices=yin_indices)
                return out

    def promote_fallback_event_id(
        self,
        session_id: str,
        fb_event_id: str,
        canonical_event_id: str,
        *,
        host: str = "",
        anchor_user_event_id: str = "",
        timestamp: Any = None,
    ) -> bool:
        """Promote a persisted ``fb:assistant|...`` row to its canonical event_id.

        Never modifies ``content``. Rewrites ``source_id`` to
        ``live/<session_id>/<canonical_event_id>`` when the column is present,
        guarded by ``NOT EXISTS`` on both canonical ``(host, session_id, event_id)``
        and canonical ``source_id`` so duplicate rows or unique-constraint errors
        never occur. Records the canonical accepted tombstone on promotion.
        """
        sid = str(session_id or "").strip()
        fb_eid = str(fb_event_id or "").strip()
        canon_eid = str(canonical_event_id or "").strip()
        if not sid or not fb_eid.startswith("fb:assistant|") or not canon_eid or canon_eid.startswith("fb:"):
            return False
        _host = str(host or "").strip() or "legacy"
        _anchor = str(anchor_user_event_id or "").strip()
        ts_val = _normalize_timestamp(timestamp)
        canon_source_id = f"live/{sid}/{canon_eid}"

        def _exec_promote(cur, include_source_id: bool) -> None:
            if _anchor:
                if include_source_id:
                    cur.execute(
                        """
                        WITH anchor AS (
                            SELECT id FROM public.conversation_stream
                            WHERE session_id = %s
                              AND COALESCE(host, 'legacy') = %s
                              AND role = 'user'
                              AND event_id = %s
                            ORDER BY id DESC LIMIT 1
                        ),
                        next_bound AS (
                            SELECT MIN(b.id) AS bound_id
                            FROM public.conversation_stream b, anchor
                            WHERE b.session_id = %s
                              AND COALESCE(b.host, 'legacy') = %s
                              AND b.id > anchor.id
                              AND b.role <> 'assistant'
                        ),
                        candidate AS (
                            SELECT c.id
                            FROM public.conversation_stream c, anchor, next_bound
                            WHERE c.session_id = %s
                              AND COALESCE(c.host, 'legacy') = %s
                              AND c.role = 'assistant'
                              AND c.event_id = %s
                              AND c.id > anchor.id
                              AND c.id < COALESCE(next_bound.bound_id, 9223372036854775807)
                            ORDER BY c.id DESC LIMIT 1
                        )
                        UPDATE public.conversation_stream cs
                        SET event_id = %s,
                            source_id = %s,
                            timestamp = COALESCE(%s::timestamptz, cs.timestamp)
                        FROM candidate
                        WHERE cs.id = candidate.id
                          AND NOT EXISTS (
                              SELECT 1 FROM public.conversation_stream ex
                              WHERE (
                                  ex.session_id = %s
                                  AND COALESCE(ex.host, 'legacy') = %s
                                  AND ex.event_id = %s
                              ) OR ex.source_id = %s
                          )
                        """,
                        (
                            sid, _host, _anchor,
                            sid, _host,
                            sid, _host, fb_eid,
                            canon_eid, canon_source_id, ts_val,
                            sid, _host, canon_eid, canon_source_id,
                        ),
                    )
                else:
                    cur.execute(
                        """
                        WITH anchor AS (
                            SELECT id FROM public.conversation_stream
                            WHERE session_id = %s
                              AND COALESCE(host, 'legacy') = %s
                              AND role = 'user'
                              AND event_id = %s
                            ORDER BY id DESC LIMIT 1
                        ),
                        next_bound AS (
                            SELECT MIN(b.id) AS bound_id
                            FROM public.conversation_stream b, anchor
                            WHERE b.session_id = %s
                              AND COALESCE(b.host, 'legacy') = %s
                              AND b.id > anchor.id
                              AND b.role <> 'assistant'
                        ),
                        candidate AS (
                            SELECT c.id
                            FROM public.conversation_stream c, anchor, next_bound
                            WHERE c.session_id = %s
                              AND COALESCE(c.host, 'legacy') = %s
                              AND c.role = 'assistant'
                              AND c.event_id = %s
                              AND c.id > anchor.id
                              AND c.id < COALESCE(next_bound.bound_id, 9223372036854775807)
                            ORDER BY c.id DESC LIMIT 1
                        )
                        UPDATE public.conversation_stream cs
                        SET event_id = %s,
                            timestamp = COALESCE(%s::timestamptz, cs.timestamp)
                        FROM candidate
                        WHERE cs.id = candidate.id
                          AND NOT EXISTS (
                              SELECT 1 FROM public.conversation_stream ex
                              WHERE ex.session_id = %s
                                AND COALESCE(ex.host, 'legacy') = %s
                                AND ex.event_id = %s
                          )
                        """,
                        (
                            sid, _host, _anchor,
                            sid, _host,
                            sid, _host, fb_eid,
                            canon_eid, ts_val,
                            sid, _host, canon_eid,
                        ),
                    )
            else:
                if include_source_id:
                    cur.execute(
                        """
                        WITH candidate AS (
                            SELECT c.id
                            FROM public.conversation_stream c
                            WHERE c.session_id = %s
                              AND COALESCE(c.host, 'legacy') = %s
                              AND c.role = 'assistant'
                              AND c.event_id = %s
                            ORDER BY c.id DESC LIMIT 1
                        )
                        UPDATE public.conversation_stream cs
                        SET event_id = %s,
                            source_id = %s,
                            timestamp = COALESCE(%s::timestamptz, cs.timestamp)
                        FROM candidate
                        WHERE cs.id = candidate.id
                          AND NOT EXISTS (
                              SELECT 1 FROM public.conversation_stream ex
                              WHERE (
                                  ex.session_id = %s
                                  AND COALESCE(ex.host, 'legacy') = %s
                                  AND ex.event_id = %s
                              ) OR ex.source_id = %s
                          )
                        """,
                        (
                            sid, _host, fb_eid,
                            canon_eid, canon_source_id, ts_val,
                            sid, _host, canon_eid, canon_source_id,
                        ),
                    )
                else:
                    cur.execute(
                        """
                        WITH candidate AS (
                            SELECT c.id
                            FROM public.conversation_stream c
                            WHERE c.session_id = %s
                              AND COALESCE(c.host, 'legacy') = %s
                              AND c.role = 'assistant'
                              AND c.event_id = %s
                            ORDER BY c.id DESC LIMIT 1
                        )
                        UPDATE public.conversation_stream cs
                        SET event_id = %s,
                            timestamp = COALESCE(%s::timestamptz, cs.timestamp)
                        FROM candidate
                        WHERE cs.id = candidate.id
                          AND NOT EXISTS (
                              SELECT 1 FROM public.conversation_stream ex
                              WHERE ex.session_id = %s
                                AND COALESCE(ex.host, 'legacy') = %s
                                AND ex.event_id = %s
                          )
                        """,
                        (
                            sid, _host, fb_eid,
                            canon_eid, ts_val,
                            sid, _host, canon_eid,
                        ),
                    )

        conn = None
        try:
            with self.lease() as conn:
                if not conn:
                    return False
                with conn.cursor() as cur:
                    try:
                        _exec_promote(cur, include_source_id=True)
                    except Exception as _src_err:
                        _err_txt = str(_src_err).lower()
                        _missing_source_id = (
                            self._missing_optional_provenance_column(_src_err, ("source_id",)) == "source_id"
                            or ("source_id" in _err_txt and "does not exist" in _err_txt)
                        )
                        if not _missing_source_id:
                            raise
                        if getattr(conn, "autocommit", None) is not True:
                            conn.rollback()
                        _exec_promote(cur, include_source_id=False)
                    promoted = bool(cur.rowcount and cur.rowcount > 0)
                conn.commit()
                if promoted:
                    try:
                        from .ingest import persist_accepted_tombstone

                        persist_accepted_tombstone(
                            self._config,
                            sid,
                            canon_eid,
                            host=str(host or "").strip(),
                            fallback_event_id=fb_eid,
                        )
                    except Exception:
                        pass
                return promoted
        except Exception:
            try:
                if conn is not None and getattr(conn, "autocommit", None) is not True:
                    conn.rollback()
            except Exception:
                pass
            return False

    def has_reliable_user_message(
        self,
        session_id: str,
        content: str,
        *,
        host: str = "",
        timestamp: Any = None,
    ) -> bool:
        """Read-only check whether ``conversation_stream`` already holds a
        provider-ID (non-``fb:``, non-``ts:``) user row matching content (and timestamp if given).
        """
        sid = str(session_id or "").strip()
        body = str(content or "").strip()
        if not sid or not body:
            return False
        _host = str(host or "").strip() or "legacy"
        ts_val = _normalize_timestamp(timestamp)
        conn = None
        try:
            with self.lease() as conn:
                if not conn:
                    return False
                with conn.cursor() as cur:
                    if ts_val is not None:
                        cur.execute(
                            """
                            SELECT EXISTS (
                                SELECT 1
                                FROM public.conversation_stream
                                WHERE session_id = %s
                                  AND COALESCE(host, 'legacy') = %s
                                  AND role = 'user'
                                  AND event_id IS NOT NULL
                                  AND event_id NOT LIKE 'fb:%%'
                                  AND event_id NOT LIKE 'ts:%%'
                                  AND timestamp >= (%s::timestamptz - INTERVAL '10 milliseconds')
                                  AND timestamp <= (%s::timestamptz + INTERVAL '10 milliseconds')
                                  AND BTRIM(content, ' ' || CHR(9) || CHR(10) || CHR(13)) = BTRIM(%s, ' ' || CHR(9) || CHR(10) || CHR(13))
                            )
                            """,
                            (sid, _host, ts_val, ts_val, body),
                        )
                    else:
                        cur.execute(
                            """
                            SELECT EXISTS (
                                SELECT 1
                                FROM (
                                    SELECT content
                                    FROM public.conversation_stream
                                    WHERE session_id = %s
                                      AND COALESCE(host, 'legacy') = %s
                                      AND role = 'user'
                                      AND event_id IS NOT NULL
                                      AND event_id NOT LIKE 'fb:%%'
                                      AND event_id NOT LIKE 'ts:%%'
                                    ORDER BY id DESC
                                    LIMIT 20
                                ) recent
                                WHERE BTRIM(recent.content, ' ' || CHR(9) || CHR(10) || CHR(13)) = BTRIM(%s, ' ' || CHR(9) || CHR(10) || CHR(13))
                            )
                            """,
                            (sid, _host, body),
                        )
                    res = cur.fetchone()
                    return bool(res and res[0])
        except Exception:
            try:
                if conn is not None and getattr(conn, "autocommit", None) is not True:
                    conn.rollback()
            except Exception:
                pass
            return False

    def has_reliable_assistant_content(
        self,
        session_id: str,
        content: str,
        *,
        host: str = "",
        anchor_user_event_id: str = "",
        anchor_user_content: str = "",
    ) -> bool:
        """Read-only check whether ``conversation_stream`` already holds a reliable
        (non-``fb:``) assistant row with matching trimmed content in this session.
        """
        sid = str(session_id or "").strip()
        body = str(content or "").strip()
        if not sid or not body:
            return False
        _host = str(host or "").strip() or "legacy"
        _anchor_eid = str(anchor_user_event_id or "").strip()
        _anchor_ucontent = str(anchor_user_content or "").strip()
        conn = None
        try:
            with self.lease() as conn:
                if not conn:
                    return False
                with conn.cursor() as cur:
                    if _anchor_eid and not _anchor_eid.startswith(("fb:", "ts:")):
                        cur.execute(
                            """
                            SELECT id
                            FROM public.conversation_stream
                            WHERE session_id = %s
                              AND COALESCE(host, 'legacy') = %s
                              AND role = 'user'
                              AND event_id = %s
                            ORDER BY id DESC LIMIT 1
                            """,
                            (sid, _host, _anchor_eid),
                        )
                        u_row = cur.fetchone()
                        if u_row is not None:
                            u_id = int(u_row[0])
                            cur.execute(
                                """
                                WITH next_bound AS (
                                    SELECT MIN(b.id) AS bound_id
                                    FROM public.conversation_stream b
                                    WHERE b.session_id = %s
                                      AND COALESCE(b.host, 'legacy') = %s
                                      AND b.id > %s
                                      AND b.role <> 'assistant'
                                )
                                SELECT EXISTS (
                                    SELECT 1
                                    FROM public.conversation_stream a, next_bound
                                    WHERE a.session_id = %s
                                      AND COALESCE(a.host, 'legacy') = %s
                                      AND a.role = 'assistant'
                                      AND a.event_id IS NOT NULL
                                      AND a.event_id NOT LIKE 'fb:%%'
                                      AND BTRIM(a.content, ' ' || CHR(9) || CHR(10) || CHR(13)) = BTRIM(%s, ' ' || CHR(9) || CHR(10) || CHR(13))
                                      AND a.id > %s
                                      AND a.id < COALESCE(next_bound.bound_id, 9223372036854775807)
                                )
                                """,
                                (sid, _host, u_id, sid, _host, body, u_id),
                            )
                            res = cur.fetchone()
                            return bool(res and res[0])

                    if _anchor_ucontent:
                        cur.execute(
                            """
                            WITH anchor AS (
                                SELECT id
                                FROM public.conversation_stream
                                WHERE session_id = %s
                                  AND COALESCE(host, 'legacy') = %s
                                  AND role = 'user'
                                  AND BTRIM(content, ' ' || CHR(9) || CHR(10) || CHR(13)) = BTRIM(%s, ' ' || CHR(9) || CHR(10) || CHR(13))
                                ORDER BY id DESC LIMIT 1
                            ),
                            next_bound AS (
                                SELECT MIN(b.id) AS bound_id
                                FROM public.conversation_stream b, anchor
                                WHERE b.session_id = %s
                                  AND COALESCE(b.host, 'legacy') = %s
                                  AND b.id > anchor.id
                                  AND b.role <> 'assistant'
                            )
                            SELECT EXISTS (
                                SELECT 1
                                FROM public.conversation_stream a, anchor, next_bound
                                WHERE a.session_id = %s
                                  AND COALESCE(a.host, 'legacy') = %s
                                  AND a.role = 'assistant'
                                  AND a.event_id IS NOT NULL
                                  AND a.event_id NOT LIKE 'fb:%%'
                                  AND BTRIM(a.content, ' ' || CHR(9) || CHR(10) || CHR(13)) = BTRIM(%s, ' ' || CHR(9) || CHR(10) || CHR(13))
                                  AND a.id > anchor.id
                                  AND a.id < COALESCE(next_bound.bound_id, 9223372036854775807)
                            )
                            """,
                            (sid, _host, _anchor_ucontent, sid, _host, sid, _host, body),
                        )
                        res = cur.fetchone()
                        return bool(res and res[0])

                    cur.execute(
                        """
                        SELECT EXISTS (
                            SELECT 1
                            FROM (
                                SELECT content
                                FROM public.conversation_stream
                                WHERE session_id = %s
                                  AND COALESCE(host, 'legacy') = %s
                                  AND role = 'assistant'
                                  AND event_id IS NOT NULL
                                  AND event_id NOT LIKE 'fb:%%'
                                ORDER BY id DESC
                                LIMIT 20
                            ) recent
                            WHERE BTRIM(recent.content, ' ' || CHR(9) || CHR(10) || CHR(13)) = BTRIM(%s, ' ' || CHR(9) || CHR(10) || CHR(13))
                        )
                        """,
                        (sid, _host, body),
                    )
                    res = cur.fetchone()
                    return bool(res and res[0])
        except Exception:
            try:
                if conn is not None and getattr(conn, "autocommit", None) is not True:
                    conn.rollback()
            except Exception:
                pass
            return False

    def has_reliable_user_message(
        self,
        session_id: str,
        content: str,
        *,
        host: str = "",
        timestamp: Any = None,
    ) -> bool:
        """Read-only check whether ``conversation_stream`` already holds a
        provider-ID (non-``fb:``, non-``ts:``) user row matching content (and timestamp if given).
        """
        sid = str(session_id or "").strip()
        body = str(content or "").strip()
        if not sid or not body:
            return False
        _host = str(host or "").strip() or "legacy"
        ts_val = _normalize_timestamp(timestamp)
        conn = None
        try:
            with self.lease() as conn:
                if not conn:
                    return False
                with conn.cursor() as cur:
                    if ts_val is not None:
                        cur.execute(
                            """
                            SELECT EXISTS (
                                SELECT 1
                                FROM public.conversation_stream
                                WHERE session_id = %s
                                  AND COALESCE(host, 'legacy') = %s
                                  AND role = 'user'
                                  AND event_id IS NOT NULL
                                  AND event_id NOT LIKE 'fb:%%'
                                  AND event_id NOT LIKE 'ts:%%'
                                  AND timestamp >= (%s::timestamptz - INTERVAL '10 milliseconds')
                                  AND timestamp <= (%s::timestamptz + INTERVAL '10 milliseconds')
                                  AND BTRIM(content, ' ' || CHR(9) || CHR(10) || CHR(13)) = BTRIM(%s, ' ' || CHR(9) || CHR(10) || CHR(13))
                            )
                            """,
                            (sid, _host, ts_val, ts_val, body),
                        )
                    else:
                        cur.execute(
                            """
                            SELECT EXISTS (
                                SELECT 1
                                FROM (
                                    SELECT content
                                    FROM public.conversation_stream
                                    WHERE session_id = %s
                                      AND COALESCE(host, 'legacy') = %s
                                      AND role = 'user'
                                      AND event_id IS NOT NULL
                                      AND event_id NOT LIKE 'fb:%%'
                                      AND event_id NOT LIKE 'ts:%%'
                                    ORDER BY id DESC
                                    LIMIT 20
                                ) recent
                                WHERE BTRIM(recent.content, ' ' || CHR(9) || CHR(10) || CHR(13)) = BTRIM(%s, ' ' || CHR(9) || CHR(10) || CHR(13))
                            )
                            """,
                            (sid, _host, body),
                        )
                    res = cur.fetchone()
                    return bool(res and res[0])
        except Exception:
            try:
                if conn is not None and getattr(conn, "autocommit", None) is not True:
                    conn.rollback()
            except Exception:
                pass
            return False
