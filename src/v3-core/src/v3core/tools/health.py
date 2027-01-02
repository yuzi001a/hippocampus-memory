"""v3_health - 三链路 + PG + embed + cron 健康检查"""
from __future__ import annotations
import contextlib, json, logging, re, time
from pathlib import Path
from typing import Any

from ..reliability.redaction import path_label, sanitize_text, sanitize_url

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

logger = logging.getLogger("v3core.tools.health")
V3_HEALTH_SCHEMA = {
    "name": "v3_health",
    "description": "[3-读取] 系统健康检查 - 三链路(PG/j/y/b) + embed + cron 状态",
    "parameters": {"type": "object", "properties": {}},
}
CURRENT_TABLES = (
    "topics", "conversation_stream", "qa_pairs",
    "topic_entries", "observation_notes", "yin_paragraphs",
)

# ---- P0-E (2026-08-26): 观察者/指纹/E1 真实故障门禁 ----
# backlog 占比超此值且游标停滞 → stalled
_OBSERVER_BACKLOG_RATIO = 0.10
# 失败段达到此数 = 卡死信号(正常重试中的 1-2 条不算)
_FAILED_SEGMENTS_STALL = 5


def _segment_end(seg) -> int | None:
    """兼容读取 qa_range_end / source_end_id / end_id（int 或纯数字 str）；非 dict 或全缺 → None."""
    if not isinstance(seg, dict):
        return None
    for key in ("qa_range_end", "source_end_id", "end_id"):
        if key in seg:
            v = seg[key]
            if isinstance(v, bool):
                continue
            if isinstance(v, int):
                if v < 0:
                    return None
                return v
            if isinstance(v, str):
                s = v.strip()
                if not s:
                    continue
                # 纯数字 str：允许可选 +/- 前缀
                if s.isdigit() or (s[0] in "+-" and s[1:].isdigit()):
                    try:
                        v_int = int(s)
                        if v_int < 0:
                            return None
                        return v_int
                    except Exception:
                        continue
                continue
            # 其他类型不认
            continue
    return None


def _classify_failed_segments(segments, cursor) -> dict:
    """分类 failed_segments：total/active/malformed/first（fail-closed）。"""
    container_malformed = segments is not None and not isinstance(segments, list)
    if not isinstance(segments, list):
        segments = []
    total = len(segments)
    malformed = 0
    active = 0
    first = None
    for seg in segments:
        end = _segment_end(seg)  # seg 非 dict 时返回 None
        is_malformed = end is None
        if is_malformed:
            malformed += 1
        # cursor 缺失（None）时所有段按 active 计（fail-closed）
        if cursor is None:
            active += 1
        else:
            if is_malformed:
                active += 1
            elif isinstance(cursor, int) and not isinstance(cursor, bool) and end > cursor:
                active += 1
    if total > 0:
        seg0 = segments[0]
        if isinstance(seg0, dict):
            end0 = _segment_end(seg0)
            malformed0 = end0 is None
            segment_id = seg0.get("segment_id")
            error_class = seg0.get("error_class")
            if error_class is None:
                error_class = seg0.get("error")
            reason = seg0.get("reason")
            if reason is None:
                # 兼容旧 error 字段
                reason = seg0.get("error")
            if reason is not None:
                reason = sanitize_text(str(reason), max_len=80)
            first = {
                "segment_id": segment_id,
                "end": end0,
                "error_class": error_class,
                "reason": reason,
                "malformed": bool(malformed0),
            }
        else:
            # 首段非 dict → malformed
            first = {
                "segment_id": None,
                "end": None,
                "error_class": None,
                "reason": sanitize_text(str(seg0), max_len=80) if seg0 is not None else None,
                "malformed": True,
            }
    return {"total": total, "active": active, "malformed": malformed, "first": first, "container_malformed": container_malformed}


class _BorrowedPgLease:
    """``PgLease``-shaped wrapper over a connection the caller already owns.

    The lifetime of the underlying connection belongs to the caller's outer
    ``pg.lease()`` block, so releasing this wrapper must never close it.
    """

    __slots__ = ("connection",)

    def __init__(self, conn: Any) -> None:
        self.connection = conn

    def close(self) -> None:
        return None

    def __enter__(self) -> "_BorrowedPgLease":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class _PrefetchPgView:
    """Bounded PG view for prefetch/recall_pool compatibility in pool mode."""

    def __init__(self, conn: Any) -> None:
        self._connection = conn
        # 自检用：prefetch 的 keyword 路径会吞掉 lease 异常后返回空列表，
        # 所以"没抛异常"不能当作这条链走到了 PG 的证据。计数才作数。
        self.lease_acquisitions = 0

    def is_connected(self) -> bool:
        return self._connection is not None and not getattr(self._connection, "closed", False)

    def _connect(self) -> Any:
        return self._connection

    @contextlib.contextmanager
    def lease(self, timeout: float | None = None, *, deadline: Any = None):
        """Hand the borrowed connection out in the shape ``_acquire_lease`` expects.

        ``active_memory_store._acquire_lease`` takes ``pg.lease(timeout=...)``
        when the store exposes no ``open_side_connection`` seam, wraps it in
        ``_PgStoreLeaseAdapter`` and then reads ``lease.connection``. Without
        this method that lookup raises ``AttributeError``, the keyword search
        swallows it and returns no rows — which health used to report as
        "working, hit_count=0".
        """
        self.lease_acquisitions += 1
        yield _BorrowedPgLease(self._connection)


def _prefetch_lease_probe(view: _PrefetchPgView) -> tuple[bool, str | None]:
    """Prove the health view can really hand out a usable lease."""
    try:
        with view.lease() as lease:
            cur = lease.connection.cursor()
            try:
                cur.execute("SELECT 1")
                cur.fetchone()
            finally:
                cur.close()
        return True, None
    except Exception as e:  # pragma: no cover - exercised by the failure test
        return False, _safe_err(e)[:200]


_PROBE_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-]{2,24}|[\u4e00-\u9fff]{2,12}")


def _extract_probe_token(raw: Any) -> str:
    """Extract a short non-numeric probe token from a string row; ignore non-strings."""
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    if len(text) < 2:
        return ""
    for m in _PROBE_TOKEN_RE.finditer(text):
        tok = m.group(0).strip("-_")
        if len(tok) >= 2 and not tok.isdigit():
            return tok
    return ""


def _select_probe_query(conn: Any) -> tuple[str, str]:
    """Sample a real term from ``topics`` or ``explicit_memories`` when populated."""
    if conn is None or not callable(getattr(conn, "cursor", None)):
        return "health check", "fallback"
    probes = (
        (
            "topics",
            "SELECT title FROM public.topics "
            "WHERE status = 'active' AND length(btrim(COALESCE(title, ''))) >= 2 "
            "LIMIT 1",
        ),
        (
            "explicit_memories",
            "SELECT content FROM public.explicit_memories "
            "WHERE status = 'active' AND length(btrim(COALESCE(content, ''))) >= 2 "
            "LIMIT 1",
        ),
    )
    for source, sql in probes:
        cur = None
        try:
            cur = conn.cursor()
            cur.execute(sql)
            row = cur.fetchone()
            tok = _extract_probe_token(row[0] if row else None)
            if tok:
                return tok, source
        except Exception:
            if getattr(conn, "autocommit", True) is False and callable(getattr(conn, "rollback", None)):
                try:
                    conn.rollback()
                except Exception:
                    pass
        finally:
            if cur is not None and callable(getattr(cur, "close", None)):
                try:
                    cur.close()
                except Exception:
                    pass
    return "health check", "fallback"


def _prefetch_self_check(pg: Any, pool: Any, *, pg_connected: bool) -> dict:
    """Run prefetch once and report honestly whether it ever reached PG.

    ``prefetch`` swallows the keyword-path lease failure, so a bare
    ``working: True`` is a false positive: a broken view reported success with
    ``hit_count=0`` forever. Two independent signals now gate "working":
    the number of leases the real prefetch took, and — when that is zero — an
    explicit probe of the lease seam.
    """
    from ..prefetch import prefetch

    probe_query, probe_source = "health check", "fallback"
    view = None
    if pool is not None and pg is not None:
        if pg_connected:
            with pg.lease() as pf_conn:
                probe_query, probe_source = _select_probe_query(pf_conn)
                view = _PrefetchPgView(pf_conn)
                hits = prefetch(probe_query, limit=1, pg=view)
                leases = int(getattr(view, "lease_acquisitions", 0) or 0)
        else:
            hits = prefetch(probe_query, limit=1, pg=None)
            leases = None
    else:
        pg_conn = pg if pg_connected else None
        if pg_conn is not None:
            probe_query, probe_source = _select_probe_query(pg_conn)
        hits = prefetch(probe_query, limit=1, pg=pg_conn)
        leases = None

    out: dict = {
        "working": True,
        "hit_count": len(hits),
        "probe_query": "<redacted>" if probe_source != "fallback" else probe_query,
        "probe_source": probe_source,
    }
    if view is not None:
        out["leases_during_prefetch"] = leases
        if leases > 0:
            out["lease_probe_ok"] = True
        else:
            ok, err = _prefetch_lease_probe(view)
            out["lease_probe"] = {"ok": ok}
            out["lease_probe_ok"] = bool(ok)
            if not ok:
                out["lease_probe"]["error"] = err
                out["working"] = False
                out["error"] = "prefetch lease probe failed: " + str(err)
    return out


def _read_observer_state(cfg: dict) -> dict:
    """读 observer state 文件; 读不到返回 {'_error': ...} — 调用方按 fail-closed 处理."""
    try:
        base = Path(cfg.get("basePath", str(Path.home() / ".v3-core" / "profiles" / "default")))
        p = Path(base).parent.parent / "observer_state.json" if False else (
            Path(str(base)) / "observer_state.json")
        # basePath 形如 ~/.v3-core/profiles/default, observer state 与其同级
        if not p.exists():
            alt = Path(base).parent / "observer_state.json"
            if alt.exists():
                p = alt
        if not p.exists():
            label = path_label(base, "observer_base")
            return {
                "_error": f"observer_state.json not found ({label['kind']}:{label['leaf']}#{label['hash12']})",
                "_path_label": label,
            }
        import json as _json
        return _json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return {"_error": _safe_err(e, max_len=120)}


def _observer_check(state: dict, qa_head=None, *, qa_count=None, qa_head_id=None, backlog=None, cursor=None) -> dict:
    """observer cursor/backlog/stalled 判定 — fail-closed，度量注入式。

    兼容旧调用：qa_head 作为 COUNT 语义的 qa_count 兼容值。
    新调用应通过 kwargs 注入 qa_count/qa_head_id/backlog/cursor。
    """
    effective_qa_count = qa_count if qa_count is not None else qa_head
    out: dict = {
        "cursor": None,
        "qa_head": effective_qa_count,
        "qa_count": effective_qa_count,
        "qa_head_id": qa_head_id,
        "backlog": backlog,
        "backlog_ratio": None,
        "failed_segments_total": 0,
        "active_failed_segments": 0,
        "malformed_segments": 0,
        "first_failed_segment": None,
        "stalled": True,
    }
    # 1. state 无效 / _error → stalled + error
    if not isinstance(state, dict) or "_error" in state:
        # 尝试保留 cursor 以便观测（若注入）
        cur_tmp = cursor if cursor is not None else (state.get("last_qa_id") if isinstance(state, dict) else None)
        out["cursor"] = cur_tmp
        if isinstance(state, dict):
            out["error"] = sanitize_text(str(state.get("_error", "unreadable")), max_len=120)
            if isinstance(state.get("_path_label"), dict):
                out["path_label"] = state["_path_label"]
        else:
            out["error"] = f"unreadable observer state ({type(state).__name__})"
        out["failed_segments"] = out["failed_segments_total"]
        return out
    # 2. cursor 判定（注入优先，否则读 state）
    cur = cursor if cursor is not None else state.get("last_qa_id")
    out["cursor"] = cur
    out["qa_head"] = effective_qa_count
    out["qa_count"] = effective_qa_count
    out["qa_head_id"] = qa_head_id
    out["backlog"] = backlog
    if not isinstance(cur, int) or isinstance(cur, bool):
        out["stall_reason"] = "cursor missing/unreadable"
        segs = state.get("failed_segments")
        segs = [] if segs is None else segs
        cls = _classify_failed_segments(segs, None)
        out["failed_segments_total"] = cls["total"]
        out["active_failed_segments"] = cls["active"]
        out["malformed_segments"] = cls["malformed"]
        out["first_failed_segment"] = cls["first"]
        out["failed_segments"] = cls["total"]
        out["backlog_ratio"] = None
        return out
    # 3. metrics 缺失 fail-closed；空表例外：qa_count==0 时 backlog 必 0，ratio=None，不触发阈值
    if effective_qa_count == 0:
        out["backlog"] = 0
        out["backlog_ratio"] = None
        out["qa_head"] = 0
        out["qa_count"] = 0
        out["qa_head_id"] = qa_head_id
    else:
        if backlog is None or effective_qa_count is None:
            out["stall_reason"] = "metrics unavailable (qa_count/backlog missing)"
            segs = state.get("failed_segments")
            segs = [] if segs is None else segs
            cls = _classify_failed_segments(segs, cur)
            out["failed_segments_total"] = cls["total"]
            out["active_failed_segments"] = cls["active"]
            out["malformed_segments"] = cls["malformed"]
            out["first_failed_segment"] = cls["first"]
            out["failed_segments"] = cls["total"]
            out["backlog_ratio"] = None
            return out
        # 4. backlog_ratio 判定（禁用 MAX-cursor，真实 backlog）
        try:
            ratio = backlog / effective_qa_count if effective_qa_count else 0.0
            ratio_r = round(ratio, 4)
            out["backlog_ratio"] = ratio_r
            # 同步 backlog/qa_count 已在 out 中
            if ratio_r > _OBSERVER_BACKLOG_RATIO:
                out["stall_reason"] = f"backlog {backlog} ({ratio_r:.0%}) > threshold"
                segs = state.get("failed_segments")
                segs = [] if segs is None else segs
                cls = _classify_failed_segments(segs, cur)
                out["failed_segments_total"] = cls["total"]
                out["active_failed_segments"] = cls["active"]
                out["malformed_segments"] = cls["malformed"]
                out["first_failed_segment"] = cls["first"]
                out["failed_segments"] = cls["total"]
                return out
        except Exception:
            out["stall_reason"] = "metrics unavailable (backlog ratio calc failed)"
            out["backlog_ratio"] = None
            segs = state.get("failed_segments")
            segs = [] if segs is None else segs
            cls = _classify_failed_segments(segs, cur)
            out["failed_segments_total"] = cls["total"]
            out["active_failed_segments"] = cls["active"]
            out["malformed_segments"] = cls["malformed"]
            out["first_failed_segment"] = cls["first"]
            out["failed_segments"] = cls["total"]
            return out
    # 5. failed_segments 活性判定（active=end>cursor，malformed计active）
    segs = state.get("failed_segments")
    segs = [] if segs is None else segs
    cls = _classify_failed_segments(segs, cur)
    out["failed_segments_total"] = cls["total"]
    out["active_failed_segments"] = cls["active"]
    out["malformed_segments"] = cls["malformed"]
    out["first_failed_segment"] = cls["first"]
    out["failed_segments"] = cls["total"]
    if cls["container_malformed"]:
        out["failed_segments_malformed_container"] = True
        out["stalled"] = True
        out["stall_reason"] = "malformed failed_segments container (not a list)"
        return out
    if cls["malformed"] > 0:
        out["stalled"] = True
        out["stall_reason"] = f"malformed failed_segments={cls['malformed']}"
        return out
    if cls["active"] >= _FAILED_SEGMENTS_STALL:
        out["stalled"] = True
        out["stall_reason"] = f"active_failed_segments={cls['active']} >= {_FAILED_SEGMENTS_STALL}"
        return out
    # 6. 否则健康
    out["stalled"] = False
    out.pop("stall_reason", None)
    return out


def handle_v3_health(args: dict, **kw) -> str:
    result = {"timestamp": time.time(), "checks": {}}
    # B01: HTTP /health 与 MCP v3_health 共用同一 capability 真值
    try:
        from ..bridge_contract import get_bridge_capabilities
        result["bridge"] = get_bridge_capabilities()
    except Exception:
        pass
    cfg = {}
    pg = None
    counts = {}
    pool = kw.get("pool") or kw.get("pg_pool")
    if kw.get("runtime_context") and pool is None:
        return json.dumps({
            "success": False,
            "error": "Runtime-backed health requires its PgPool owner",
        }, ensure_ascii=False)

    @contextlib.contextmanager
    def _stage_conn():
        if pool is not None and pg is not None:
            with pg.lease() as leased_conn:
                yield leased_conn
        else:
            yield pg._connect() if pg is not None else None

    try:
        from ..config import resolve_config
        cfg = kw.get("effective_config")
        if cfg is None:
            cfg = resolve_config()
    except Exception:
        pass
    # 解析 base 路径 — j/ 和 y/ 段文件检查需要
    try:
        base = Path(cfg.get("basePath", str(Path.home() / ".v3-core" / "profiles" / "default")))
    except Exception:
        base = Path.home() / ".v3-core" / "profiles" / "default"
    # 1. PG：六张当前核心表必须全部可读
    try:
        from ..pg_store import PgEmbedStore
        if pool is not None:
            pg = PgEmbedStore(config=cfg, pool=pool)
        else:
            pg = PgEmbedStore(config=cfg)

        with _stage_conn() as conn:
            if conn:
                cur = conn.cursor()
                probed = []
                missing = []
                for table in CURRENT_TABLES:
                    try:
                        cur.execute(f"SELECT COUNT(*) FROM {table}")
                        row = cur.fetchone()
                        counts[table] = int(row[0]) if row else 0
                        probed.append(table)
                    except Exception:
                        missing.append(table)
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                pgc = cfg.get("storage", {}).get("pg", {}) if isinstance(cfg, dict) else {}
                result["checks"]["pg"] = {
                    "connected": not missing,
                    "host": pgc.get("host", ""),
                    "topics": counts.get("topics"),
                    "messages": counts.get("conversation_stream"),
                    "qa_pairs": counts.get("qa_pairs"),
                    "topic_entries": counts.get("topic_entries"),
                    "observation_notes": counts.get("observation_notes"),
                    "yin_paragraphs": counts.get("yin_paragraphs"),
                    "yin_current": counts.get("yin_paragraphs"),
                    "core_tables": counts,
                    "probed_tables": probed,
                    "missing_tables": missing,
                }
                if missing:
                    result["checks"]["pg"]["error"] = "missing/unreadable current tables: " + ", ".join(missing)
            else:
                result["checks"]["pg"] = {"connected": False, "missing_tables": list(CURRENT_TABLES), "error": "PG not connected"}
    except Exception as e:
        result["checks"]["pg"] = {"connected": False, "missing_tables": list(CURRENT_TABLES), "error": _safe_err(e)[:200]}
    # 2. 碑 b/ (SQLite) — 信息项，不作为当前主链路健康门槛
    try:
        from ..card_store import DeepStore
        store = DeepStore(config=cfg)
        st = store.status()
        result["checks"]["b"] = {"total_cards": st["total_cards"], "categories": st["by_category"]}
    except Exception as e:
        result["checks"]["b"] = {"error": _safe_err(e)[:200]}
    # 3. 迹 j/
    try:
        jd = base / "j"
        if jd.is_dir():
            flat_files = sorted(jd.glob("*.md"))
            subdirs = [d for d in jd.iterdir() if d.is_dir() and (d / "turns.md").exists()]
            journal_dirs = [d for d in jd.iterdir() if d.is_dir() and d.name.startswith("journal_")]
            journal_files = [f for d in journal_dirs for f in d.glob("*.md")]
            total_files = len(flat_files) + len(subdirs) + len(journal_files)
            if total_files > 0:
                all_times = ([f.stat().st_mtime for f in flat_files]
                             + [(d / "turns.md").stat().st_mtime for d in subdirs]
                             + [f.stat().st_mtime for f in journal_files])
                nt = max(all_times)
                do = (time.time() - nt) / 86400
                result["checks"]["j"] = {"sessions": total_files, "flat_files": len(flat_files), "subdirs": len(subdirs), "journal_files": len(journal_files), "newest": time.strftime("%Y-%m-%d %H:%M", time.localtime(nt)), "days_since_update": round(do, 1), "healthy": do < 1.0}
            else:
                result["checks"]["j"] = {"file_count": 0, "healthy": False}
        else:
            result["checks"]["j"] = {"error": "j/ not found"}
    except Exception as e:
        result["checks"]["j"] = {"error": _safe_err(e)[:200]}
    # 4. 印 y/
    try:
        yd = base / "y"
        if yd.is_dir():
            fc = len(list(yd.glob("*.md")))
            result["checks"]["y"] = {"file_count": fc, "healthy": fc > 0}
        else:
            result["checks"]["y"] = {"error": "y/ not found"}
    except Exception as e:
        result["checks"]["y"] = {"error": _safe_err(e)[:200]}
    # 5. Embed
    try:
        from ..embedding import call_embedding, safe_embed_cfg, HEALTH_EMBED_POLICY
        ec = safe_embed_cfg(cfg)
        ep = ec.get("endpoint", "") if ec is not None else ""
        ak = (ec.get("apiKey", "") or ec.get("api_key", "")) if ec is not None else ""
        safe_ep = sanitize_url(ep) if ep else ""
        result["checks"]["embed"] = {"configured": ec is not None, "endpoint": safe_ep if safe_ep else "(未配置)", "has_key": bool(ak)}
        if ec is not None:
            t0 = time.time()
            # A diagnostic probe must declare its own budget instead of inheriting the
            # realtime default — and it must never masquerade as a production data path.
            emb = call_embedding("health check", ec, policy=HEALTH_EMBED_POLICY)
            dt = time.time() - t0
            result["checks"]["embed"]["reachable"] = bool(emb and len(emb) > 0)
            result["checks"]["embed"]["latency_ms"] = round(dt * 1000) if emb and len(emb) > 0 else None
    except Exception as e:
        result["checks"].setdefault("embed", {})["reachable"] = False
        result["checks"]["embed"]["error"] = _safe_err(e)[:200]
    # 6. Prefetch（自检必须是真自检：keyword 路径吞掉 lease 异常后返回空列表，
    #    旧写法照样报 working=True，hit_count 恒为 0 —— 验收假阳性）
    try:
        result["checks"]["prefetch"] = _prefetch_self_check(
            pg, pool,
            pg_connected=bool(result["checks"].get("pg", {}).get("connected")),
        )
    except Exception as e:
        result["checks"]["prefetch"] = {"working": False, "error": _safe_err(e)[:200]}
    # 7. 一致性（旧 b/ 仅观测信息）
    bt = result["checks"].get("b", {}).get("total_cards", 0)
    pc = result["checks"].get("pg", {}).get("topics", 0)
    result["checks"]["consistency"] = {"b_cards": bt, "pg_topics": pc, "note": "b/ 为兼容信息项；PG topics 是当前主数据面"}
    # 8. 主题统计：核心表不完整时显式失败，不吞成健康
    if result["checks"].get("pg", {}).get("connected"):
        try:
            with _stage_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT count(*) FROM topics WHERE status='active'"); topics = cur.fetchone()[0]
                    cur.execute("SELECT count(*) FROM topic_entries"); entries = cur.fetchone()[0]
                    cur.execute("SELECT count(*) FROM topic_entries WHERE timestamp >= NOW() - INTERVAL '24 hours'"); active = cur.fetchone()[0]
                result["checks"]["topic"] = {"topics": topics, "entries": entries, "source": "PG topics + topic_entries", "active_24h": active}
        except Exception as e:
            result["checks"]["topic"] = {"error": _safe_err(e)[:200]}
    else:
        result["checks"]["topic"] = {"error": "current topic data plane unavailable"}
    # 9. 证据链覆盖率（2026-08-22 G1C）：表在但链断 = 假健康，必须显式降级。
    #    指标: 直接 QA 来源覆盖率 / embedding 覆盖率 / 可展开原文覆盖率。
    #    source_qa_id 列可能尚未迁移（G1A 执行），列缺失时 reported as schema_pending，不算失败。
    evidence_chain_degraded = False
    if result["checks"].get("pg", {}).get("connected"):
        try:
            with _stage_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT count(*) FROM topic_entries")
                    ec_total = int(cur.fetchone()[0])
                    cur.execute("SELECT count(*) FROM topic_entries WHERE embedding IS NOT NULL")
                    ec_with_emb = int(cur.fetchone()[0])
                    cur.execute("SELECT COALESCE(sum(char_length(COALESCE(question,'')||COALESCE(answer,''))),0) FROM topic_entries")
                    ec_chars = int(cur.fetchone()[0] or 0)
                coverage = {
                    "entries_total": ec_total,
                    "embedding_coverage": round(ec_with_emb / ec_total, 4) if ec_total else None,
                }
                # source_qa_id 覆盖率 — 列存在才统计
                try:
                    cur = conn.cursor()
                    cur.execute("SELECT count(*) FROM topic_entries WHERE source_qa_id IS NOT NULL")
                    ec_sourced = int(cur.fetchone()[0])
                    cur.execute("SELECT count(*) FROM topic_entries te JOIN qa_pairs qp ON qp.id = te.source_qa_id")
                    ec_expandable = int(cur.fetchone()[0])
                    cur.close()
                    coverage["source_qa_coverage"] = round(ec_sourced / ec_total, 4) if ec_total else None
                    coverage["expandable_fulltext_coverage"] = round(ec_expandable / ec_total, 4) if ec_total else None
                    coverage["schema_pending"] = False
                except Exception as e_col:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    msg = str(e_col).lower()
                    if "source_qa_id" in msg and "does not exist" in msg:
                        coverage["schema_pending"] = True   # G1A 未执行 — 观测项非故障
                    else:
                        raise
                # 判定链断裂: 有 entry 但 embedding 覆盖率 < 50%（生产现状 19359/19628 无向量 → 必降级）
                if ec_total and ec_with_emb / ec_total < 0.5:
                    coverage["degraded"] = True
                    coverage["reason"] = (
                        f"embedding coverage {ec_with_emb}/{ec_total} below 0.5 — "
                        "evidence chain broken; G1A rebuild required"
                    )
                    evidence_chain_degraded = True
                result["checks"]["evidence_chain"] = coverage
        except Exception as e:
            result["checks"]["evidence_chain"] = {"error": _safe_err(e)[:200]}
            evidence_chain_degraded = True
    else:
        result["checks"]["evidence_chain"] = {"skipped": "pg not connected"}
    pg_ok = result["checks"].get("pg", {}).get("connected", False)
    prefetch_ok = result["checks"].get("prefetch", {}).get("working", False)
    topic_ok = not result["checks"].get("topic", {}).get("error")
    # ---- P0-E 三门禁 (2026-08-26): observer / fingerprint / E1, fail-closed ----
    # 10. Observer: cursor/backlog/stalled/failed_segments
    try:
        qa_count = counts.get("qa_pairs") if pg_ok else None
        if not pg_ok:
            obs_state: dict = {"_error": "pg not connected"}
        else:
            obs_state = _read_observer_state(cfg)
        cur_for_metrics = None
        qa_head_id = None
        backlog = None
        metrics_error = None
        if pg_ok and isinstance(obs_state, dict) and "_error" not in obs_state:
            cur_for_metrics = obs_state.get("last_qa_id")
            if isinstance(cur_for_metrics, int):
                try:
                    with _stage_conn() as conn:
                        with conn.cursor() as cur:
                            from ..memory_scope import has_table_scope_columns, qa_scope_sql_filter, recall_read_context
                            _obs_scope_and = ""
                            if recall_read_context(cfg) is None and has_table_scope_columns(cur, "qa_pairs"):
                                _sc_sql, _ = qa_scope_sql_filter(None)
                                _obs_scope_and = f" AND {_sc_sql}"
                            cur.execute(
                                f"SELECT COALESCE(MAX(id), 0) FROM qa_pairs WHERE TRUE {_obs_scope_and}"
                                if _obs_scope_and
                                else "SELECT COALESCE(MAX(id), 0) FROM qa_pairs"
                            )
                            qa_head_id = int(cur.fetchone()[0])
                            cur.execute(
                                f"SELECT COUNT(*) FROM qa_pairs WHERE id > %s {_obs_scope_and}",
                                (cur_for_metrics,),
                            )
                            backlog = int(cur.fetchone()[0])
                except Exception as e:
                    metrics_error = _safe_err(e)[:160]
        obs = _observer_check(obs_state, qa_count, qa_count=qa_count, qa_head_id=qa_head_id,
                              backlog=backlog, cursor=cur_for_metrics)
        if metrics_error:
            obs["metrics_error"] = metrics_error
        result["checks"]["observer"] = obs
    except Exception as e:
        result["checks"]["observer"] = {"stalled": True, "error": _safe_err(e)[:160]}
    # 11. 指纹分布: topics 表向量非空但指纹空 = 旁路 → fail
    fingerprint_ok = False
    if pg_ok:
        try:
            with _stage_conn() as conn2:
                with conn2.cursor() as cur2:
                    cur2.execute(
                        "SELECT COALESCE(embed_model,''), count(*) FROM topics "
                        "WHERE embedding IS NOT NULL GROUP BY 1")
                    dist = {str(k): int(v) for k, v in cur2.fetchall()}
                dirty = sum(n for k, n in dist.items() if not k)
                result["checks"]["fingerprint"] = {
                    "models": dist, "dirty": dirty, "ok": dirty == 0 and len(dist) <= 1}
                fingerprint_ok = result["checks"]["fingerprint"]["ok"]
        except Exception as e:
            result["checks"]["fingerprint"] = {"ok": False, "error": _safe_err(e)[:160]}
    else:
        result["checks"]["fingerprint"] = {"ok": False, "error": "pg not connected"}
    # 12. E1 同窗重复印 — yin_paragraphs 是"版本×段落"结构, 每版固定 3 个 section
    #     (我是谁/怎么判断/行为基线), 同版 3 行是正常形态。真正的多写故障 =
    #     同一 (version, section) 出现 >1 行。
    e1_ok = False
    if pg_ok:
        try:
            with _stage_conn() as conn3:
                with conn3.cursor() as cur3:
                    cur3.execute(
                        "SELECT count(*) FROM (SELECT yin_version, section, count(*) AS c "
                        "FROM yin_paragraphs GROUP BY yin_version, section HAVING count(*) > 1) d")
                    dup = int(cur3.fetchone()[0])
                result["checks"]["e1"] = {"duplicate_section_rows": dup, "ok": dup == 0}
                e1_ok = dup == 0
        except Exception as e:
            result["checks"]["e1"] = {"ok": False, "error": _safe_err(e)[:160]}
    else:
        result["checks"]["e1"] = {"ok": False, "error": "pg not connected"}
    # 13. LLM
    llm_ok = False
    try:
        from ..llmstatus import build_llm_check
        llm_check = build_llm_check(cfg)
        llm_ok = not llm_check["degraded"]
        result["checks"]["llm"] = llm_check
    except Exception as e:
        result["checks"]["llm"] = {"degraded": True, "error": _safe_err(e)[:160]}
    # 14. Topic V2 observability (additive: watermark, backlog, dead letters, live worker state)
    try:
        from ..config import _resolve_data_dir
        from ..topic_v2 import get_topic_v2_health_snapshot

        try:
            tv2_dir = _resolve_data_dir(cfg) if cfg is not None else base
        except Exception:
            tv2_dir = base
        result["checks"]["topic_v2"] = get_topic_v2_health_snapshot(
            cfg,
            pg=(pg if pg_ok else None),
            core=kw.get("core"),
            state_dir=tv2_dir,
        )
    except Exception as e:
        result["checks"]["topic_v2"] = {"status": "error", "error": _safe_err(e)[:160]}
    # 15. assistant_deliveries embedding coverage (additive visibility for vector lane)
    if pg_ok:
        try:
            with _stage_conn() as conn_d:
                with conn_d.cursor() as cur_d:
                    cur_d.execute("SELECT to_regclass('public.assistant_deliveries')")
                    tbl_row = cur_d.fetchone()
                    if not (tbl_row and tbl_row[0]):
                        result["checks"]["assistant_deliveries"] = {
                            "status": "skipped",
                            "reason": "table_missing",
                        }
                    else:
                        cur_d.execute(
                            "SELECT COUNT(*), "
                            "COUNT(*) FILTER (WHERE embedding IS NOT NULL), "
                            "COUNT(*) FILTER (WHERE embedding IS NULL AND btrim(COALESCE(content, '')) <> '') "
                            "FROM public.assistant_deliveries"
                        )
                        arow = cur_d.fetchone() or (0, 0, 0)
                        ad_total = int(arow[0] or 0)
                        ad_embedded = int(arow[1] or 0)
                        ad_missing = int(arow[2] or 0)
                        cur_d.execute(
                            "SELECT COALESCE(embed_model, ''), COUNT(*) "
                            "FROM public.assistant_deliveries "
                            "WHERE embedding IS NOT NULL GROUP BY 1"
                        )
                        ad_models = {str(k): int(v) for k, v in (cur_d.fetchall() or [])}
                        expected_fp = ""
                        try:
                            from ..embedding import safe_embed_cfg
                            ecfg = safe_embed_cfg(cfg) if cfg is not None else None
                            expected_fp = str((ecfg or {}).get("_fingerprint") or "")
                        except Exception:
                            expected_fp = ""
                        ad_mismatched = sum(
                            v for k, v in ad_models.items() if expected_fp and k != expected_fp
                        )
                        ad_degraded = (ad_missing > 0) or (ad_mismatched > 0)
                        ad_info: dict[str, Any] = {
                            "status": "degraded" if ad_degraded else "ok",
                            "total": ad_total,
                            "embedded": ad_embedded,
                            "missing_embedding": ad_missing,
                            "models": ad_models,
                            "mismatched_model": ad_mismatched,
                        }
                        if ad_degraded:
                            ad_info["hint"] = (
                                "python -m v3core.tools.embedding_backfill "
                                "--table assistant_deliveries --apply"
                            )
                        result["checks"]["assistant_deliveries"] = ad_info
        except Exception as e:
            result["checks"]["assistant_deliveries"] = {
                "status": "error",
                "error": _safe_err(e)[:160],
            }
    else:
        result["checks"]["assistant_deliveries"] = {
            "status": "skipped",
            "reason": "pg_not_connected",
        }
    # 16. Recall latency telemetry (in-memory P50/P95/max stage timings, PII-free)
    try:
        from ..recall_telemetry import get_recall_telemetry
        result["checks"]["recall_latency"] = get_recall_telemetry().snapshot()
    except Exception as e:
        result["checks"]["recall_latency"] = {
            "sample_count": 0,
            "error": _safe_err(e)[:160],
        }
    # 17. Data hygiene semantic probe (read-only, PII-free)
    if result["checks"].get("pg", {}).get("connected"):
        try:
            from ..data_hygiene import collect_data_hygiene
            with _stage_conn() as conn:
                result["checks"]["data_hygiene"] = collect_data_hygiene(conn)
        except Exception as e:
            result["checks"]["data_hygiene"] = {
                "status": "error",
                "degraded": False,
                "error": _safe_err(e)[:160],
            }
    else:
        result["checks"]["data_hygiene"] = {
            "status": "skipped",
            "degraded": False,
            "reason": "pg_not_connected",
        }
    # 18. Scope isolation readiness (read-only, informational)
    try:
        from ..config_model import resolve_scoped_qa_recall
        from ..memory_scope import (
            ReadContext,
            has_table_scope_columns,
            normalize_rerank_scopes,
            recall_read_context,
        )

        configured_scope = ReadContext.from_config(cfg)
        is_scoped = recall_read_context(cfg) is not None
        body_cfg = cfg.get("body") if isinstance(cfg, dict) else getattr(cfg, "body", None)
        if isinstance(body_cfg, dict):
            default_scope = str(body_cfg.get("default_scope") or "global").strip().lower() or "global"
        elif body_cfg is not None:
            default_scope = str(getattr(body_cfg, "default_scope", "global") or "global").strip().lower() or "global"
        else:
            default_scope = "global"

        pg_connected = bool(result["checks"].get("pg", {}).get("connected"))
        if pg_connected:
            with _stage_conn() as conn_s:
                with conn_s.cursor() as cur_s:
                    cs_ready = bool(has_table_scope_columns(cur_s, "conversation_stream"))
                    qa_ready = bool(has_table_scope_columns(cur_s, "qa_pairs"))
            schema_ready: dict[str, Any] = {
                "conversation_stream": cs_ready,
                "qa_pairs": qa_ready,
                "all_ready": bool(cs_ready and qa_ready),
            }
        else:
            schema_ready = {"available": False, "reason": "pg_not_connected"}

        if isinstance(cfg, dict):
            storage_cfg = cfg.get("storage")
            rerank_cfg = (
                storage_cfg.get("rerank")
                if isinstance(storage_cfg, dict)
                else cfg.get("rerank")
            )
        else:
            rerank_cfg = getattr(cfg, "rerank", None)
            if rerank_cfg is None:
                storage_cfg = getattr(cfg, "storage", None)
                rerank_cfg = (
                    storage_cfg.get("rerank")
                    if isinstance(storage_cfg, dict)
                    else getattr(storage_cfg, "rerank", None)
                ) if storage_cfg is not None else None
        if isinstance(rerank_cfg, dict):
            rerank_endpoint = str(rerank_cfg.get("endpoint") or "").strip()
            raw_allowed = rerank_cfg.get("allowed_scopes")
        elif rerank_cfg is not None:
            rerank_endpoint = str(getattr(rerank_cfg, "endpoint", "") or "").strip()
            raw_allowed = getattr(rerank_cfg, "allowed_scopes", None)
        else:
            rerank_endpoint = ""
            raw_allowed = None

        rerank_configured = bool(rerank_endpoint)
        rerank_allowed_scopes = list(
            normalize_rerank_scopes(raw_allowed if raw_allowed is not None else ("global",))
        )
        required_scopes = {
            s
            for s, val in (("project", configured_scope.project_id), ("agent", configured_scope.agent_id))
            if val
        }
        rerank_allowed_for_current_scope: bool | None = (
            None
            if not rerank_configured
            else (True if not is_scoped else required_scopes.issubset(set(rerank_allowed_scopes)))
        )

        scoped_qa_enabled = bool(resolve_scoped_qa_recall(cfg))
        scope_warnings: list[str] = []
        if is_scoped and pg_connected and not schema_ready.get("all_ready"):
            scope_warnings.append("m1_scope_columns_missing")
        if is_scoped and not scoped_qa_enabled:
            scope_warnings.append("scoped_qa_recall_disabled")
        if is_scoped and rerank_configured and rerank_allowed_for_current_scope is False:
            scope_warnings.append("rerank_blocked_by_allowed_scopes")

        result["checks"]["scope"] = {
            "mode": "scoped" if is_scoped else "unscoped",
            "project_id": configured_scope.project_id,
            "agent_id": configured_scope.agent_id,
            "host": configured_scope.host,
            "default_scope": default_scope,
            "scoped_qa_recall": scoped_qa_enabled,
            "e1_paused_by_scope": bool(is_scoped),
            "schema_ready": schema_ready,
            "rollout_readiness": {
                "ready_for_scoped_writes": bool(isinstance(schema_ready, dict) and schema_ready.get("all_ready")),
                "ready_for_scoped_qa_recall": bool(
                    isinstance(schema_ready, dict)
                    and schema_ready.get("all_ready")
                    and scoped_qa_enabled
                ),
                "rerank_configured": rerank_configured,
                "rerank_allowed_scopes": rerank_allowed_scopes,
                "rerank_allowed_for_current_scope": rerank_allowed_for_current_scope,
                "warnings": scope_warnings,
            },
        }
    except Exception as e:
        result["checks"]["scope"] = {
            "mode": "unknown",
            "error": _safe_err(e)[:160],
        }
    # 19. CRL shadow/active telemetry (in-memory, PII-free, informational)
    try:
        from ..crl import get_crl_telemetry, policy_from_config

        crl_pol = policy_from_config(cfg)
        result["checks"]["crl"] = get_crl_telemetry().snapshot(policy=crl_pol)
    except Exception as e:
        result["checks"]["crl"] = {
            "error": _safe_err(e)[:160],
        }
    # 20. Delivery baseline observability (in-memory, PII-free, informational)
    try:
        from ..delivery_baseline import get_delivery_baseline_tracker

        result["checks"]["delivery_baseline"] = get_delivery_baseline_tracker().summary(window=50)
    except Exception as e:
        result["checks"]["delivery_baseline"] = {
            "sample_count": 0,
            "error": _safe_err(e)[:160],
        }
    # 21. M2 evidence selection config visibility (informational)
    result["checks"]["m2"] = _collect_m2_check(cfg)
    # 22. Confidence-gated abstention config visibility (informational)
    result["checks"]["abstention"] = _collect_abstention_check(cfg)
    from ..pipeline_progress import collect_live_pending_health, collect_pipeline_progress

    try:
        if pool is not None or (cfg is not None and cfg.get("storage", {}).get("pg")):
            with _stage_conn() as conn:
                result["pipeline_progress"] = collect_pipeline_progress(base, conn, config=cfg)
    except Exception:
        pass
    if "pipeline_progress" not in result:
        result["pipeline_progress"] = collect_pipeline_progress(base, config=cfg)

    try:
        live_pending_status = collect_live_pending_health(base, config=cfg)
    except Exception as e:
        live_pending_status = {
            "pending_live_markers": None,
            "oldest_pending_live_age_s": None,
            "degraded_age_threshold_s": None,
            "degraded": False,
            "error": _safe_err(e)[:160],
        }
    result["checks"]["live_pending"] = live_pending_status
    live_pending_degraded = bool(live_pending_status.get("degraded", False))

    observer_stalled = bool(result["checks"].get("observer", {}).get("stalled", True))
    result["healthy"] = bool(pg_ok and prefetch_ok and topic_ok
                             and fingerprint_ok and e1_ok and not observer_stalled and llm_ok)
    gate_summary = {
        "pg": "connected=" + str(pg_ok),
        "prefetch": "working=" + str(prefetch_ok),
        "topic": "ok=" + str(topic_ok),
        "fingerprint": "ok=" + str(fingerprint_ok),
        "e1": "ok=" + str(e1_ok),
        "observer_stalled": str(observer_stalled),
        "llm": "ok=" + str(llm_ok),
    }
    hard_fail = not result["healthy"]
    data_hygiene_degraded = bool(result["checks"].get("data_hygiene", {}).get("degraded", False))
    result["evidence_chain_degraded"] = evidence_chain_degraded
    result["data_hygiene_degraded"] = data_hygiene_degraded
    result["live_pending_degraded"] = live_pending_degraded
    if hard_fail:
        result["summary"] = "异常: " + "; ".join(f"{k}={v}" for k, v in gate_summary.items())
    elif evidence_chain_degraded and data_hygiene_degraded and live_pending_degraded:
        result["summary"] = (
            "DEGRADED: evidence chain, data hygiene, and pending live buffer anomalies "
            "(see checks.evidence_chain, checks.data_hygiene, checks.live_pending)"
        )
    elif evidence_chain_degraded and live_pending_degraded:
        result["summary"] = (
            "DEGRADED: evidence chain and pending live buffer anomalies "
            "(see checks.evidence_chain, checks.live_pending)"
        )
    elif data_hygiene_degraded and live_pending_degraded:
        result["summary"] = (
            "DEGRADED: data hygiene and pending live buffer anomalies "
            "(see checks.data_hygiene, checks.live_pending)"
        )
    elif evidence_chain_degraded and data_hygiene_degraded:
        result["summary"] = (
            "DEGRADED: evidence chain and data hygiene anomalies "
            "(see checks.evidence_chain, checks.data_hygiene)"
        )
    elif live_pending_degraded:
        result["summary"] = (
            "DEGRADED: pending live buffer markers older than threshold (see checks.live_pending)"
        )
    elif evidence_chain_degraded:
        result["summary"] = "DEGRADED: evidence chain coverage below threshold (see checks.evidence_chain)"
    elif data_hygiene_degraded:
        result["summary"] = "DEGRADED: data hygiene anomaly detected (see checks.data_hygiene)"
    else:
        result["summary"] = "OK"
    return json.dumps(result, ensure_ascii=False)


def _collect_m2_check(cfg: Any = None) -> dict[str, Any]:
    """Collect M2 evidence selection config flags (PII-free, fail-safe)."""
    try:
        from ..config_model import resolve_m2_option

        return {
            "shadow_mode": bool(resolve_m2_option(cfg, "m2_shadow_mode", False)),
            "rerank_window": bool(resolve_m2_option(cfg, "m2_rerank_window", False)),
            "source_dedupe": bool(resolve_m2_option(cfg, "m2_source_dedupe", False)),
            "bounded_complement": bool(resolve_m2_option(cfg, "m2_bounded_complement", False)),
            "last_slot_rerank": bool(resolve_m2_option(cfg, "m2_last_slot_rerank", True)),
            "extra_injection_passage": bool(resolve_m2_option(cfg, "m2_extra_injection_passage", True)),
            "qa_tail_reclaim": bool(resolve_m2_option(cfg, "m2_qa_tail_reclaim", True)),
        }
    except Exception as e:
        return {"error": _safe_err(e)[:160]}


def _collect_abstention_check(cfg: Any = None) -> dict[str, Any]:
    """Collect confidence-gated abstention config settings (PII-free, fail-safe)."""
    try:
        from ..config_model import resolve_abstention_config

        abs_cfg = resolve_abstention_config(cfg)
        return {
            "abstention_enabled": bool(abs_cfg["abstention_enabled"]),
            "min_rerank_score": float(abs_cfg["min_rerank_score"]),
            "min_rrf_score": float(abs_cfg["min_rrf_score"]),
            "min_vector_cosine": float(abs_cfg["min_vector_cosine"]),
            "min_keyword_score": float(abs_cfg["min_keyword_score"]),
            "min_claim_lex_score": float(abs_cfg["min_claim_lex_score"]),
            "rerank_single_candidate": bool(abs_cfg["rerank_single_candidate"]),
        }
    except Exception as e:
        return {"error": _safe_err(e)[:160]}


def sanitize_m2_check(raw: Any) -> dict[str, Any]:
    """Return a sanitized M2 flag dict containing only booleans or a safe error."""
    if not isinstance(raw, dict):
        return {}
    if "error" in raw:
        return {"error": str(raw["error"])[:160]}
    keys = (
        "shadow_mode",
        "rerank_window",
        "source_dedupe",
        "bounded_complement",
        "last_slot_rerank",
        "extra_injection_passage",
        "qa_tail_reclaim",
    )
    return {k: bool(raw[k]) for k in keys if k in raw}


def sanitize_abstention_check(raw: Any) -> dict[str, Any]:
    """Return a sanitized abstention config dict containing only flags/thresholds or a safe error."""
    if not isinstance(raw, dict):
        return {}
    if "error" in raw:
        return {"error": str(raw["error"])[:160]}
    out: dict[str, Any] = {}
    if "abstention_enabled" in raw:
        out["abstention_enabled"] = bool(raw["abstention_enabled"])
    for k in (
        "min_rerank_score",
        "min_rrf_score",
        "min_vector_cosine",
        "min_keyword_score",
        "min_claim_lex_score",
    ):
        if k in raw:
            out[k] = float(raw[k])
    if "rerank_single_candidate" in raw:
        out["rerank_single_candidate"] = bool(raw["rerank_single_candidate"])
    return out


def sanitize_delivery_baseline_check(raw: Any) -> dict[str, Any]:
    """Return aggregate-only delivery baseline counters (no session/host/source IDs)."""
    if not isinstance(raw, dict):
        return {"sample_count": 0}
    if "error" in raw:
        return {
            "sample_count": int(raw.get("sample_count", 0) or 0),
            "error": str(raw["error"])[:160],
        }
    admitted_raw = raw.get("admitted_layers")
    admitted_layers = (
        {str(k)[:64]: int(v or 0) for k, v in admitted_raw.items()}
        if isinstance(admitted_raw, dict)
        else {}
    )
    dropped_raw = raw.get("dropped_by_reason")
    dropped_by_reason = (
        {str(k)[:64]: int(v or 0) for k, v in dropped_raw.items()}
        if isinstance(dropped_raw, dict)
        else {}
    )
    m2_raw = raw.get("m2_shadow") if isinstance(raw.get("m2_shadow"), dict) else {}
    m2_shadow = {
        "sample_count": int(m2_raw.get("sample_count", 0) or 0),
        "changed_count": int(m2_raw.get("changed_count", 0) or 0),
        "deduped_total": int(m2_raw.get("deduped_total", 0) or 0),
        "stale_suppressed_total": int(m2_raw.get("stale_suppressed_total", 0) or 0),
        "window_rescued_total": int(m2_raw.get("window_rescued_total", 0) or 0),
        "long_docs_in_rerank_total": int(m2_raw.get("long_docs_in_rerank_total", 0) or 0),
        "avg_same_source_ratio": float(m2_raw.get("avg_same_source_ratio", 0.0) or 0.0),
        "avg_valid_state_ratio": float(m2_raw.get("avg_valid_state_ratio", 0.0) or 0.0),
    }
    return {
        "sample_count": int(raw.get("sample_count", 0) or 0),
        "empty_delivery_count": int(raw.get("empty_delivery_count", 0) or 0),
        "timeout_count": int(raw.get("timeout_count", 0) or 0),
        "degraded_count": int(raw.get("degraded_count", 0) or 0),
        "derived_suspensions_count": int(raw.get("derived_suspensions_count", 0) or 0),
        "avg_delivered_chars": float(raw.get("avg_delivered_chars", 0.0) or 0.0),
        "max_delivered_chars": int(raw.get("max_delivered_chars", 0) or 0),
        "avg_budget_utilization": float(raw.get("avg_budget_utilization", 0.0) or 0.0),
        "admitted_layers": admitted_layers,
        "dropped_by_reason": dropped_by_reason,
        "m2_shadow": m2_shadow,
    }


def sanitize_recall_latency_check(raw: Any) -> dict[str, Any]:
    """Return aggregate-only recall latency counters and per-stage percentiles."""
    if not isinstance(raw, dict):
        return {"sample_count": 0, "stages": {}}
    if "error" in raw:
        return {
            "sample_count": int(raw.get("sample_count", 0) or 0),
            "error": str(raw["error"])[:160],
        }
    stages_raw = raw.get("stages")
    stages: dict[str, dict[str, float]] = {}
    if isinstance(stages_raw, dict):
        for stage_name, stats in stages_raw.items():
            if not isinstance(stats, dict):
                continue
            stages[str(stage_name)[:32]] = {
                stat: float(stats[stat])
                for stat in ("p50_ms", "p95_ms", "avg_ms", "max_ms")
                if stat in stats
            }
    return {
        "sample_count": int(raw.get("sample_count", 0) or 0),
        "fast_lane_count": int(raw.get("fast_lane_count", 0) or 0),
        "timeout_count": int(raw.get("timeout_count", 0) or 0),
        "rerank_skipped_count": int(raw.get("rerank_skipped_count", 0) or 0),
        "abstention_count": int(raw.get("abstention_count", 0) or 0),
        "abstention_dropped_total": int(raw.get("abstention_dropped_total", 0) or 0),
        "abstention_rate": float(raw.get("abstention_rate", 0.0) or 0.0),
        "stages": stages,
    }


def collect_sanitized_recall_observability(cfg: Any = None) -> dict[str, Any]:
    """Collect sanitized m2, abstention, delivery_baseline, and recall_latency blocks.

    Safe for unauthenticated ``GET /health`` endpoints: contains only aggregate
    counters, stage latency summaries, and config flags/thresholds with zero
    secrets, query text, PII, or tenant/session identifiers.
    """
    m2 = sanitize_m2_check(_collect_m2_check(cfg))
    abstention = sanitize_abstention_check(_collect_abstention_check(cfg))

    try:
        from ..delivery_baseline import get_delivery_baseline_tracker

        raw_delivery = get_delivery_baseline_tracker().summary(window=50)
    except Exception as e:
        raw_delivery = {"sample_count": 0, "error": _safe_err(e)[:160]}
    delivery_baseline = sanitize_delivery_baseline_check(raw_delivery)

    try:
        from ..recall_telemetry import get_recall_telemetry

        raw_latency = get_recall_telemetry().snapshot()
    except Exception as e:
        raw_latency = {"sample_count": 0, "error": _safe_err(e)[:160]}
    recall_latency = sanitize_recall_latency_check(raw_latency)

    return {
        "m2": m2,
        "abstention": abstention,
        "delivery_baseline": delivery_baseline,
        "recall_latency": recall_latency,
    }
