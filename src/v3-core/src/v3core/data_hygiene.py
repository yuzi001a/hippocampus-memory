"""Read-only, PII-free semantic data-hygiene probes for ``v3_health``.

Surfaces silent data regressions that structural liveness checks miss:
  1. Empty-answer ``qa_pairs`` where ``conversation_stream`` actually contains an
     unmerged ``assistant`` reply before the next non-assistant boundary.
  2. Elevated ``fb:assistant|...`` fallback duplicate ratio in ``conversation_stream``.
  3. Future-skewed ``public.yin.created_at`` timestamps.
  4. ``topic_v2_state`` lag and dead-letter QA counts.
"""
from __future__ import annotations

from typing import Any


def _safe_rollback(conn: Any) -> None:
    try:
        if conn is not None and getattr(conn, "autocommit", None) is not True:
            conn.rollback()
    except Exception:
        pass


def _parse_canonical_qa_sync_source_id(source_id: str, session_id: str) -> tuple[str, str] | None:
    """Parse ``qa_sync/<host>/<session_id>/<event_id>`` -> ``(host, event_id)``."""
    sid = str(source_id or "").strip()
    sess = str(session_id or "").strip()
    if not sid.startswith("qa_sync/") or not sess:
        return None
    rest = sid[len("qa_sync/"):]
    host, sep, tail = rest.partition("/")
    if not sep or not host:
        return None
    prefix = f"{sess}/"
    if not tail.startswith(prefix):
        return None
    event_id = tail[len(prefix):].strip()
    if not event_id:
        return None
    return (host, event_id)


def _check_empty_answer_qa(conn: Any, window_hours: int) -> dict[str, Any]:
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.qa_pairs')")
            t_qa = cur.fetchone()
            if not (t_qa and t_qa[0]):
                return {"status": "skipped", "reason": "qa_pairs_missing"}

            cur.execute(
                "SELECT COUNT(*), "
                "COUNT(*) FILTER (WHERE COALESCE(BTRIM(answer), '') = '') "
                "FROM public.qa_pairs "
                "WHERE timestamp >= NOW() - make_interval(hours => %s)",
                (int(window_hours),),
            )
            row = cur.fetchone() or (0, 0)
            recent_total = int(row[0] or 0)
            recent_empty_total = int(row[1] or 0)

            recent_empty_with_stream_assistant = 0
            recent_empty_fallback_shadow = 0
            checked_canonical_empty = 0
            if recent_empty_total > 0:
                cur.execute("SELECT to_regclass('public.conversation_stream')")
                t_cs = cur.fetchone()
                has_cs = bool(t_cs and t_cs[0])
                if has_cs:
                    cur.execute(
                        "SELECT id, source_id, session_id "
                        "FROM public.qa_pairs "
                        "WHERE timestamp >= NOW() - make_interval(hours => %s) "
                        "AND COALESCE(BTRIM(answer), '') = '' "
                        "AND source_id LIKE 'qa_sync/%%' "
                        "ORDER BY id DESC LIMIT 50",
                        (int(window_hours),),
                    )
                    candidates = list(cur.fetchall() or ())
                    for _qid, q_source_id, q_session_id in candidates:
                        parsed = _parse_canonical_qa_sync_source_id(q_source_id, q_session_id)
                        if parsed is None:
                            continue
                        checked_canonical_empty += 1
                        host_key, event_id = parsed
                        cur.execute(
                            """
                            SELECT EXISTS (
                                SELECT 1
                                FROM public.conversation_stream u
                                JOIN public.conversation_stream a
                                  ON a.session_id = u.session_id
                                 AND COALESCE(a.host, 'legacy') = COALESCE(u.host, 'legacy')
                                 AND a.id > u.id
                                WHERE u.session_id = %s
                                  AND COALESCE(u.host, 'legacy') = %s
                                  AND u.event_id = %s
                                  AND u.role = 'user'
                                  AND a.role = 'assistant'
                                  AND COALESCE(BTRIM(a.content), '') <> ''
                                  AND a.id < COALESCE(
                                      (
                                          SELECT MIN(b.id)
                                          FROM public.conversation_stream b
                                          WHERE b.session_id = u.session_id
                                            AND COALESCE(b.host, 'legacy') = COALESCE(u.host, 'legacy')
                                            AND b.id > u.id
                                            AND b.role <> 'assistant'
                                      ),
                                      2147483647
                                  )
                            )
                            """,
                            (str(q_session_id), host_key, event_id),
                        )
                        exists_row = cur.fetchone()
                        if exists_row and bool(exists_row[0]):
                            recent_empty_with_stream_assistant += 1
                        elif event_id.startswith(("ts:", "fb:")):
                            cur.execute(
                                """
                                SELECT COUNT(*)
                                FROM public.qa_pairs q1
                                JOIN public.qa_pairs q2
                                  ON q2.session_id = q1.session_id
                                 AND q2.id <> q1.id
                                 AND COALESCE(BTRIM(q2.question), '') = COALESCE(BTRIM(q1.question), '')
                                 AND COALESCE(BTRIM(q2.answer), '') <> ''
                                 AND q2.source_id NOT LIKE '%%/ts:%%'
                                 AND q2.source_id NOT LIKE '%%/fb:%%'
                                WHERE q1.id = %s
                                """,
                                (int(_qid),),
                            )
                            shadow_row = cur.fetchone()
                            if shadow_row and int(shadow_row[0] or 0) > 0:
                                recent_empty_fallback_shadow += 1

        if recent_empty_with_stream_assistant > 0:
            status = "degraded"
        elif recent_empty_fallback_shadow > 0:
            status = "warn"
        else:
            status = "ok"
        return {
            "status": status,
            "recent_total": recent_total,
            "recent_empty_total": recent_empty_total,
            "checked_canonical_empty": checked_canonical_empty,
            "recent_empty_with_stream_assistant": recent_empty_with_stream_assistant,
            "recent_empty_fallback_shadow": recent_empty_fallback_shadow,
        }
    except Exception as exc:
        _safe_rollback(conn)
        return {"status": "skipped", "reason": f"probe_error:{type(exc).__name__}"}


def _check_fb_assistant_duplicates(conn: Any, window_hours: int) -> dict[str, Any]:
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.conversation_stream')")
            t_cs = cur.fetchone()
            if not (t_cs and t_cs[0]):
                return {"status": "skipped", "reason": "conversation_stream_missing"}

            cur.execute(
                "SELECT COUNT(*), "
                "COUNT(*) FILTER (WHERE event_id LIKE 'fb:assistant|%%') "
                "FROM public.conversation_stream "
                "WHERE role = 'assistant' "
                "AND timestamp >= NOW() - make_interval(hours => %s)",
                (int(window_hours),),
            )
            row = cur.fetchone() or (0, 0)
            assistant_total = int(row[0] or 0)
            fb_count = int(row[1] or 0)
            fb_ratio = round(fb_count / assistant_total, 4) if assistant_total > 0 else 0.0
        status = "warn" if (fb_count >= 3 and fb_ratio >= 0.10) else "ok"
        return {
            "status": status,
            "assistant_total": assistant_total,
            "fb_count": fb_count,
            "fb_ratio": fb_ratio,
        }
    except Exception as exc:
        _safe_rollback(conn)
        return {"status": "skipped", "reason": f"probe_error:{type(exc).__name__}"}


def _check_future_yin_timestamps(conn: Any, future_skew_minutes: int) -> dict[str, Any]:
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.yin')")
            t_yin = cur.fetchone()
            if not (t_yin and t_yin[0]):
                return {"status": "skipped", "reason": "yin_missing"}

            cur.execute(
                "SELECT COUNT(*) FROM public.yin "
                "WHERE created_at > NOW() + make_interval(mins => %s)",
                (int(future_skew_minutes),),
            )
            row = cur.fetchone() or (0,)
            future_rows = int(row[0] or 0)
        status = "degraded" if future_rows > 0 else "ok"
        return {
            "status": status,
            "future_rows": future_rows,
            "skew_minutes": int(future_skew_minutes),
        }
    except Exception as exc:
        _safe_rollback(conn)
        return {"status": "skipped", "reason": f"probe_error:{type(exc).__name__}"}


def _check_topic_v2_backlog(conn: Any) -> dict[str, Any]:
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.topic_v2_state')")
            t_state = cur.fetchone()
            if not (t_state and t_state[0]):
                return {"status": "skipped", "reason": "topic_v2_state_missing"}

            cur.execute("SELECT to_regclass('public.qa_pairs')")
            t_qa = cur.fetchone()
            if not (t_qa and t_qa[0]):
                return {"status": "skipped", "reason": "qa_pairs_missing"}

            last_qa_id = 0
            dead_letter_count = 0
            try:
                cur.execute(
                    "SELECT COALESCE(last_qa_id, 0), "
                    "jsonb_array_length(COALESCE(dead_letter_qa_ids, '[]'::jsonb)) "
                    "FROM public.topic_v2_state WHERE state_key = 'default' LIMIT 1"
                )
                srow = cur.fetchone()
                if srow:
                    last_qa_id = int(srow[0] or 0)
                    dead_letter_count = int(srow[1] or 0)
            except Exception:
                _safe_rollback(conn)
                cur.execute(
                    "SELECT COALESCE(last_qa_id, 0) "
                    "FROM public.topic_v2_state WHERE state_key = 'default' LIMIT 1"
                )
                srow = cur.fetchone()
                if srow:
                    last_qa_id = int(srow[0] or 0)

            cur.execute("SELECT COALESCE(MAX(id), 0) FROM public.qa_pairs")
            qrow = cur.fetchone() or (0,)
            max_qa_id = int(qrow[0] or 0)

        lag = max(0, max_qa_id - last_qa_id)
        if dead_letter_count > 0:
            status = "degraded"
        elif lag > 50:
            status = "warn"
        else:
            status = "ok"
        return {
            "status": status,
            "last_qa_id": last_qa_id,
            "max_qa_id": max_qa_id,
            "lag": lag,
            "dead_letter_count": dead_letter_count,
        }
    except Exception as exc:
        _safe_rollback(conn)
        return {"status": "skipped", "reason": f"probe_error:{type(exc).__name__}"}


def collect_data_hygiene(
    conn: Any,
    *,
    window_hours: int = 48,
    future_skew_minutes: int = 5,
) -> dict[str, Any]:
    """Run all read-only data-hygiene semantic checks against ``conn``."""
    checks = {
        "empty_answer_qa": _check_empty_answer_qa(conn, window_hours),
        "fb_assistant_duplicates": _check_fb_assistant_duplicates(conn, window_hours),
        "future_yin_timestamps": _check_future_yin_timestamps(conn, future_skew_minutes),
        "topic_v2_backlog": _check_topic_v2_backlog(conn),
    }

    warnings: list[str] = []
    if checks["empty_answer_qa"].get("status") == "degraded":
        warnings.append(
            "empty_answer_qa:unmerged_stream_assistant="
            f"{checks['empty_answer_qa'].get('recent_empty_with_stream_assistant', 0)}"
        )
    elif checks["empty_answer_qa"].get("status") == "warn":
        warnings.append(
            "empty_answer_qa:fallback_shadow="
            f"{checks['empty_answer_qa'].get('recent_empty_fallback_shadow', 0)}"
        )
    if checks["fb_assistant_duplicates"].get("status") == "warn":
        warnings.append(
            "fb_assistant_duplicates:ratio="
            f"{checks['fb_assistant_duplicates'].get('fb_ratio', 0.0)}"
        )
    if checks["future_yin_timestamps"].get("status") == "degraded":
        warnings.append(
            "future_yin_timestamps:future_rows="
            f"{checks['future_yin_timestamps'].get('future_rows', 0)}"
        )
    if checks["topic_v2_backlog"].get("status") == "degraded":
        warnings.append(
            "topic_v2_backlog:dead_letter_count="
            f"{checks['topic_v2_backlog'].get('dead_letter_count', 0)}"
        )
    elif checks["topic_v2_backlog"].get("status") == "warn":
        warnings.append(
            "topic_v2_backlog:lag="
            f"{checks['topic_v2_backlog'].get('lag', 0)}"
        )

    statuses = [str(c.get("status") or "ok") for c in checks.values()]
    if "degraded" in statuses:
        overall_status = "degraded"
    elif "warn" in statuses:
        overall_status = "warn"
    else:
        overall_status = "ok"

    return {
        "status": overall_status,
        "degraded": overall_status == "degraded",
        "window_hours": int(window_hours),
        "warnings": warnings,
        "checks": checks,
    }


__all__ = [
    "collect_data_hygiene",
    "_parse_canonical_qa_sync_source_id",
]
