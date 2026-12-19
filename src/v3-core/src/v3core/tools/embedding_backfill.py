"""Repair pass for NULL embeddings — fills the holes the silent-swallow bug left behind.

DESIGN CONSTRAINTS (these are the contract, not preferences)
------------------------------------------------------------
1. **UPDATE-only.** No source table ever loses a row. The one DELETE is the canonical
   sidecar replace (`qa_embedding_chunks` for the single parent being repaired), which is
   exactly what the live `_flush_pending_qa` path already does — it is scoped to one
   parent and is required for correctness when a chunk count shrinks.
2. **Idempotent.** Re-running converges. Rows that already have a vector are never
   selected (`WHERE embedding IS NULL`), and sidecar writes are `ON CONFLICT DO UPDATE`.
3. **Resumable.** Because the selection is "still NULL", a run that dies part-way leaves a
   smaller remaining set. There is no cursor to corrupt.
4. **Dry-run by default.** `--apply` is required to write anything.
5. **Canonical pipeline only.** `qa_pairs` MUST go through
   `build_qa_embedding_representation` + `embed_batch` + `aggregate_parent_embedding` and
   write the sidecar. A bare `UPDATE qa_pairs SET embedding = <one vector>` would produce a
   parent vector that disagrees with what the live path would have produced, and would
   leave long rows without their chunk provenance. Tables with no canonical
   representation defined are **refused**, not guessed.
6. **Per-row failure markers.** A row that cannot be repaired gets a durable marker via
   `embed_for_write`, so it leaves the "unexplained NULL" set honestly instead of being
   silently skipped.
7. **Bounded passes.** Read candidates in primary-key pages. An optional time budget
   stops admitting work between rows. Each repair commits its vector and sidecar together.

This module deliberately does NOT import the ingest daemon: a repair pass must not start
writers or touch cursors.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Callable

DEFAULT_BATCH_SIZE = 100
DEFAULT_ROW_LIMIT = 100_000

# ─────────────────────────────────────────────────────────────────────────────
# Canonical representations. A table appears here only when we can reproduce the EXACT
# text the live path embeds. Anything absent is refused rather than guessed.
# ─────────────────────────────────────────────────────────────────────────────

CANONICAL_TABLES: dict[str, dict] = {
    "qa_pairs": {
        "pk": "id",
        "vec_col": "embedding",
        "model_col": "embed_model",
        "text_col": "question",
        "source_fields": ("question", "answer"),
        "mode": "qa_chunked",
        "note": "long-QA chunked pipeline + qa_embedding_chunks sidecar",
    },
    "topics": {
        "pk": "topic_id",
        "vec_col": "embedding",
        "model_col": "embed_model",
        "text_col": "title",
        "source_fields": ("title", "summary", "body", "keywords", "status"),
        "mode": "plain",
        "note": "topic card text (title/summary/body/keywords)",
    },
    "conversation_stream": {
        "pk": "id",
        "vec_col": "embedding",
        # Production `conversation_stream` has NO embed_model column (verified against
        # information_schema) and no production writer sets one, so the repair UPDATE must
        # not name one — doing so fails the whole statement on the real schema.
        "model_col": None,
        "text_col": "content",
        "mode": "plain",
        "note": "live stream row text, first 2000 chars — same slice ingest._flush uses",
    },
    "observation_notes": {
        "pk": "id",
        "vec_col": "embedding",
        "model_col": "embed_model",
        "text_col": "content",
        "source_fields": ("version", "content"),
        "mode": "observation_chunked",
        "note": "full source; short parent vector or v1-long-observation sidecar",
    },
    "yin_paragraphs": {
        "pk": "id",
        "vec_col": "embedding",
        "model_col": "embed_model",
        "text_col": "content",
        "source_fields": ("yin_version", "section", "content"),
        "mode": "plain",
        # PK is a SERIAL assigned at INSERT, so the failure marker is keyed on the natural
        # composite key instead.
        "marker_key_sql": "(t.yin_version || '/' || t.section)",
        "note": ("印 paragraph text — two live writers, two canonical inputs: "
                 "e1.py segments (yin_version LIKE 'e1_seg_%' AND section LIKE 'E1/%') "
                 "embed content[:2000]; yin_pool.py sections embed "
                 "f\"{section}. {content[:1500]}\""),
    },
    "assistant_deliveries": {
        "pk": "id",
        "vec_col": "embedding",
        "model_col": "embed_model",
        "text_col": "content",
        "mode": "plain",
        "marker_key_sql": "t.source_id",
        "note": "autonomous assistant delivery text, trimmed first 2000 chars — matches assistant_delivery._best_effort_embed_delivery",
    },
    "explicit_memories": {
        "pk": "memory_id",
        "vec_col": "embedding",
        "model_col": "embed_model",
        "text_col": "content",
        "source_fields": ("content", "status"),
        "mode": "explicit_chunked",
        "note": "canonical active-memory content with token-safe chunks for long rows",
    },
}


@dataclass
class BackfillStats:
    table: str = ""
    selected: int = 0
    repaired: int = 0
    already_ok: int = 0
    failed_retryable: int = 0
    failed_permanent: int = 0
    skipped_nonretryable: int = 0
    deferred_oversized: int = 0
    sidecar_written: int = 0
    plans: list[dict] = field(default_factory=list)
    elapsed_s: float = 0.0
    errors: list = field(default_factory=list)
    attempted: int = 0
    skipped_concurrent: int = 0
    stopped_for_time_budget: bool = False
    stopped_for_retry: bool = False
    exhausted: bool = False
    paused: bool = False
    batches_completed: int = 0
    foreground_yields: int = 0
    yielded_seconds: float = 0.0

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d.pop("stopped_for_retry", None)
        d.pop("exhausted", None)
        d["elapsed_s"] = round(self.elapsed_s, 2)
        d["errors"] = self.errors[:20]
        return d


def _vec_literal(v) -> str:
    return "[" + ",".join(str(x) for x in v) + "]"


def _yin_writer_kind(row: dict) -> str:
    """Which live writer produced this ``yin_paragraphs`` row?

    ``yin_paragraphs`` is written by two code paths that embed DIFFERENT texts, so the
    canonical repair input depends on the writer, not just the table:

      * ``"e1"``      — e1.py ``_ingest_yin_segments`` via
                        ``pg_store.insert_effective(pool_role="yin_segment")``:
                        stores ``yin_version = "e1_seg_<ts>_<i>"`` (the segment source_id)
                        and ``section = "E1/" + title[:50]``. It embeds ``seg_text[:2000]``.
      * ``"yin_pool"`` — yin_pool.py ``_ingest_yin``: stores ``yin_version = <印 filename>``
                        and ``section = <section title>``. It embeds
                        ``f"{title}. {body[:1500]}"``.

    Both predicates are required: the ``section`` prefix alone could collide with a real 印
    section named "E1/...", and the ``yin_version`` prefix alone would misclassify if a 印
    file were ever named ``e1_seg_*``. Verified against the live database: writer-B rows are
    620/620 matched by both predicates, and all 589 remaining rows (8 of them currently
    NULL) are writer-A rows.
    """
    yin_version = row.get("yin_version") or ""
    section = row.get("section") or ""
    if yin_version.startswith("e1_seg_") and section.startswith("E1/"):
        return "e1"
    return "yin_pool"


def _row_text(table: str, row: dict) -> str:
    """Reproduce the EXACT text the live path embeds for this row."""
    if table == "qa_pairs":
        # The live path builds its own representation; this is only the short-path text.
        q = row.get("question") or ""
        a = row.get("answer") or ""
        return f"{q}\n{a}" if a else q
    if table == "topics":
        parts = [
            row.get("title") or "",
            row.get("summary") or "",
            (row.get("body") or "")[:800],
        ]
        kw = row.get("keywords") or []
        if isinstance(kw, str):
            try:
                kw = json.loads(kw)
            except Exception:
                kw = [kw]
        if isinstance(kw, list):
            parts.append(" ".join(str(x) for x in kw))
        # live writer (topic_store.upsert_topic) builds the FULL canonical text first and
        # only then slices it. Truncating the body alone is NOT equivalent: for the 173
        # production cards longer than 1000 chars it would embed a different string than
        # the live path, silently putting repair vectors in a second semantic space.
        return f"{parts[0]}. {parts[1]} {parts[2]} {parts[3]}".strip()[:1000]
    if table == "conversation_stream":
        return (row.get("content") or "")[:2000]
    if table == "observation_notes":
        # 印 note text: the live path (pg_store.insert_effective, non-"yin_segment" role)
        # embeds the note content as-is, so bare `content` IS the canonical input here.
        return row.get("content") or ""
    if table == "yin_paragraphs":
        # 印 paragraph text — TWO live writers store TWO different embedding texts in the
        # SAME table, so the canonical input has to be discriminated per row.
        #
        #   Writer A — yin_pool.py (`_ingest_yin`, around line 124):
        #       sections = (title, body) split out of the 印 on "## "
        #       emb_text = f"{title}. {body[:1500]}"
        #       INSERT (yin_version, section, content) VALUES (..., title, body[:6000], ...)
        #       => reconstruct from the row as f"{section}. {content[:1500]}".
        #          Exact: content == body[:6000], so content[:1500] == body[:1500] whenever
        #          len(body) >= 1500, and content == body when len(body) < 1500.
        #
        #   Writer B — e1.py `_ingest_yin_segments` (around line 1027) via
        #              pg_store.insert_effective(pool_role="yin_segment"):
        #       seg_text = "## " + title + "\n\n" + body
        #       emb = _ce(seg_text[:2000], embed_cfg)
        #       stores section = "E1/" + title[:50], content = seg_text[:5000]
        #       => reconstruct from the row as content[:2000].
        #          Exact: content == seg_text[:5000], so content[:2000] == seg_text[:2000]
        #          whenever len(seg_text) >= 2000, and content == seg_text when it is shorter.
        #
        # Embedding bare `content` (the pre-fix behaviour) would produce a vector that no
        # live path ever writes, splitting the table's vectors across two semantic spaces.
        if _yin_writer_kind(row) == "e1":
            return (row.get("content") or "")[:2000]
        section = row.get("section") or ""
        return f"{section}. {(row.get('content') or '')[:1500]}"
    if table == "assistant_deliveries":
        return str(row.get("content") or "").strip()[:2000]
    if table == "explicit_memories":
        return str(row.get("content") or "")
    raise KeyError(table)


def _vector_filter(spec: dict, reembed_mismatched: bool) -> str:
    needs_vector = f"t.{spec['vec_col']} IS NULL"
    if reembed_mismatched and spec.get("model_col"):
        return f"({needs_vector} OR COALESCE(t.{spec['model_col']}, '') <> %(expected_model)s)"
    return needs_vector


def _select_sql(spec: dict, include_nonretryable: bool, table: str,
                max_chars: int | None = None,
                reembed_mismatched: bool = False, *, after_key: bool = False,
                upper_key: bool = False) -> str:
    """Rows that still need a vector and are worth attempting.

    A row whose previous attempt failed permanently (bad config, unsupported input) is
    skipped unless explicitly included: retrying it on every run would burn the provider
    budget forever and pollute the log with a known-false signal.
    """
    marker_expr = spec.get("marker_key_sql") or f"t.{spec['pk']}"
    skip = "" if include_nonretryable else """
       AND NOT EXISTS (
             SELECT 1 FROM public.embedding_failures f2
              WHERE f2.entity_table = %(table_literal)s
                AND f2.entity_id = ({marker_expr})::text
                AND f2.retryable = FALSE
                AND f2.resolved_at IS NULL)
    """.format(marker_expr=marker_expr)
    after = f"AND t.{spec['pk']} > %(after_key)s" if after_key else ""
    upper = f"AND t.{spec['pk']} <= %(upper_key)s" if upper_key else ""
    active = "AND t.status = 'active'" if table == "explicit_memories" else ""
    # max_chars defers rows whose canonical text exceeds the budget for THIS pass.
    # They stay NULL (visible, countable) instead of silently getting a truncated
    # vector that disagrees with the live writer.
    too_long = ""
    if max_chars is not None:
        # qa_pairs embeds question AND answer (chunked), so the size gate must see both;
        # filtering on `question` alone lets 16k-char answers through a 8k gate.
        len_expr = ("length(COALESCE(t.question, '')) + length(COALESCE(t.answer, ''))"
                    if table == "qa_pairs"
                    else "length(COALESCE(t.{txt}, ''))".format(txt=spec["text_col"]))
        too_long = "AND {expr} <= %(max_chars)s".format(expr=len_expr)
    return """
        SELECT t.*, ({marker_expr})::text AS _marker_id FROM public.{table} t
         WHERE {vec_filter}
           AND COALESCE(btrim(t.{txt}), '') <> ''
           {skip}
           {too_long}
           {active}
           {after}
           {upper}
         ORDER BY t.{pk}
         LIMIT %(limit)s
    """.format(table=table, vec_filter=_vector_filter(spec, reembed_mismatched),
               txt=spec["text_col"], pk=spec["pk"], marker_expr=marker_expr,
               skip=skip, too_long=too_long, active=active, after=after, upper=upper)


@contextmanager
def _lock_current_row(conn, table, spec, row, *, reembed_mismatched, expected_model):
    """Hold a row lock only while persisting a repair of the same source."""
    from v3core.pg_store import embedding_write_transaction

    marker_expr = spec.get("marker_key_sql") or f"t.{spec['pk']}"
    fields = spec.get("source_fields", (spec["text_col"],))
    with embedding_write_transaction(conn) as cur:
        cur.execute(
            f"SELECT {', '.join(f't.{column}' for column in fields)}, ({marker_expr})::text "
            f"FROM public.{table} t WHERE t.{spec['pk']} = %(pk)s "
            f"AND {_vector_filter(spec, reembed_mismatched)} FOR UPDATE SKIP LOCKED",
            {"pk": row[spec["pk"]], "expected_model": expected_model},
        )
        current = cur.fetchone()
        expected = tuple(row[column] for column in fields) + (row["_marker_id"],)
        yield cur if current is not None and tuple(current) == expected else None


def _observation_ledger_state(conn, entity_id: object) -> dict:
    """Read unresolved ledger phases without exposing source text."""
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT COUNT(*) AS total,
                       COALESCE(array_agg(DISTINCT phase ORDER BY phase), ARRAY[]::text[]) AS phases
                  FROM public.embedding_failures
                 WHERE entity_table=%s AND entity_id=%s::text AND resolved_at IS NULL
                """,
                ("observation_notes", str(entity_id)),
            )
            row = cur.fetchone()
        return {"unresolved": int(row[0] or 0), "phases": list(row[1] or [])}
    except Exception as exc:  # a dry-run must surface, not hide, ledger drift
        return {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def _observation_sidecar_count(conn, observation_id: object) -> dict:
    """Read current sidecar state; absence is explicit for old schemas."""
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.observation_embedding_chunks')")
            if cur.fetchone()[0] is None:
                return {"present": False, "count": 0}
            cur.execute(
                "SELECT COUNT(*) FROM public.observation_embedding_chunks WHERE observation_id=%s",
                (observation_id,),
            )
            return {"present": True, "count": int(cur.fetchone()[0] or 0)}
    except Exception as exc:
        return {"present": False, "count": 0, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}


def _observation_plan_metadata(conn, row: dict, embed_cfg: dict) -> dict:
    """Return private-safe dry-run metadata for one observation row."""
    from v3core.observation_chunks import plan_observation_chunks, validate_observation_chunk_plan
    observation_id = row.get("id")
    content = row.get("content") or ""
    plan = plan_observation_chunks(content, embed_cfg)
    validate_observation_chunk_plan(content, plan, embed_cfg=embed_cfg)
    sidecar = _observation_sidecar_count(conn, observation_id)
    calls = len(plan.chunks) if plan.is_long else (1 if content else 0)
    return {
        "id": observation_id,
        "version": row.get("version") or "",
        "source_sha256": plan.source_sha256,
        "chars": len(content),
        "bytes": len(content.encode("utf-8")),
        "tokens": plan.token_count,
        "is_long": plan.is_long,
        "representation_version": plan.representation_version,
        "chunk_count": len(plan.chunks),
        "child_tokens": [c.token_count for c in plan.chunks],
        "source_offsets": [[c.source_start, c.source_end] for c in plan.chunks],
        "estimated_calls": calls,
        "current_ledger": _observation_ledger_state(conn, observation_id),
        "existing_chunks": sidecar,
        "current_parent_vector": row.get("embedding") is not None,
        "current_embed_model": row.get("embed_model") or "",
    }


def _validate_budget(batch_size: int, max_seconds: float | None, yield_seconds: float = 0.0) -> None:
    if batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("--max-seconds must be a positive, finite duration")
    if not math.isfinite(yield_seconds) or yield_seconds < 0:
        raise ValueError("--yield-ms must be a nonnegative, finite duration")


def _preview_row(conn, table, spec, row, st, embed_cfg, index) -> None:
    if table == "explicit_memories":
        from v3core.explicit_embedding import plan_explicit_embedding

        memory_id = row["memory_id"]
        try:
            plan = plan_explicit_embedding(row["content"], embed_cfg)
        except Exception as exc:
            st.failed_retryable += 1
            st.errors.append(f"explicit_memories:{memory_id} plan {type(exc).__name__}: {str(exc)[:160]}")
            return
        st.plans.append({
            "id": memory_id,
            "token_count": plan.token_count,
            "safe_target": plan.safe_target,
            "chunk_count": len(plan.chunks),
            "chunk_tokens": [chunk.token_count for chunk in plan.chunks],
        })
        return

    if table != "observation_notes":
        if index < 5:
            txt = _row_text(table, row)
            print(f"    [dry-run] {spec['pk']}={row[spec['pk']]} text_len={len(txt)} head={txt[:60]!r}")
        return

    try:
        plan = _observation_plan_metadata(conn, row, embed_cfg)
    except Exception as exc:
        st.failed_retryable += 1
        detail = f"{type(exc).__name__}: {str(exc)[:160]}"
        st.errors.append(f"observation_notes:{row[spec['pk']]} plan {detail}")
        print(f"    [dry-run] id={row[spec['pk']]} PLAN_ERROR={detail}")
        return

    st.plans.append(plan)
    print(
        f"    [dry-run] id={plan['id']} tokens={plan['tokens']} "
        f"is_long={plan['is_long']} chunks={plan['chunk_count']} "
        f"calls={plan['estimated_calls']} source_sha={plan['source_sha256']}"
    )


def backfill_table(conn, table: str, *, embed_cfg: dict, apply: bool,
                   limit: int | None, include_nonretryable: bool = False,
                   max_chars: int | None = None,
                   reembed_mismatched: bool = False,
                   batch_size: int = DEFAULT_BATCH_SIZE,
                   max_seconds: float | None = None,
                   yield_seconds: float = 0.0,
                   foreground_active: Callable[[], bool] | None = None,
                   pause_check: Callable[[], bool] | None = None,
                   start_after=None, upper_key=None,
                   on_checkpoint: Callable | None = None,
                   stop_on_retryable: bool = False,
                   guard_first_page: bool = False,
                   sleep_fn: Callable[[float], None] | None = None,
                   clock_fn: Callable[[], float] | None = None) -> BackfillStats:
    from v3core.embed_failures import resolve_embedding_failures_for_entity

    if table not in CANONICAL_TABLES:
        raise SystemExit(
            f"refused: no canonical embedding representation defined for {table!r}. "
            f"Known: {sorted(CANONICAL_TABLES)}. "
            "Add one deliberately rather than guessing at the text to embed."
        )
    _validate_budget(batch_size, max_seconds, yield_seconds)
    clock = clock_fn if clock_fn is not None else monotonic
    do_sleep = sleep_fn if sleep_fn is not None else time.sleep
    spec = CANONICAL_TABLES[table]
    st = BackfillStats(table=table)
    started = clock()
    deadline = started + max_seconds if max_seconds is not None else None
    expected_model = str((embed_cfg or {}).get("_fingerprint") or "")
    row_limit = limit or DEFAULT_ROW_LIMIT
    if row_limit < 0:
        raise ValueError("--limit must be nonnegative")
    end_read_transaction = apply and not getattr(conn, "autocommit", False)
    params = {
        "table_literal": table,
        "max_chars": max_chars,
        "expected_model": expected_model,
    }

    if max_chars is not None and not guard_first_page:
        len_expr = ("length(COALESCE(t.question, '')) + length(COALESCE(t.answer, ''))"
                    if table == "qa_pairs"
                    else f"length(COALESCE(t.{spec['text_col']}, ''))")
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT COUNT(*) FROM public.{table} t "
                f"WHERE {_vector_filter(spec, reembed_mismatched)} AND {len_expr} > %(max_chars)s"
                + (" AND t.status = 'active'" if table == "explicit_memories" else ""),
                params,
            )
            st.deferred_oversized = int(cur.fetchone()[0])
        if end_read_transaction:
            conn.commit()
        print(f"  deferred {st.deferred_oversized} row(s) longer than {max_chars} chars")

    after_key = start_after
    while st.selected < row_limit:
        if pause_check is not None and pause_check():
            st.paused = True
            break
        if deadline is not None and clock() >= deadline:
            st.stopped_for_time_budget = True
            break
        if guard_first_page and st.selected == 0 and foreground_active is not None:
            while foreground_active():
                if pause_check is not None and pause_check():
                    st.paused = True
                    break
                remaining = deadline - clock() if deadline is not None else float("inf")
                if remaining <= 0:
                    st.stopped_for_time_budget = True
                    break
                delay = min(yield_seconds or 0.05, remaining)
                do_sleep(delay)
                st.foreground_yields += 1
                st.yielded_seconds = round(st.yielded_seconds + delay, 6)
            if st.paused or st.stopped_for_time_budget:
                break
        page_size = min(batch_size, row_limit - st.selected)
        sql = _select_sql(
            spec, include_nonretryable, table, max_chars, reembed_mismatched,
            after_key=after_key is not None, upper_key=upper_key is not None,
        )
        with conn.cursor() as cur:
            cur.execute(sql, {**params, "limit": page_size, "after_key": after_key, "upper_key": upper_key})
            columns = [col[0] for col in cur.description]
            rows = [dict(zip(columns, values)) for values in cur.fetchall()]
        if end_read_transaction:
            # Do not keep the page's read transaction open during provider work.
            conn.commit()
        if not rows:
            st.exhausted = True
            break

        page_start = st.selected
        st.selected += len(rows)
        for index, row in enumerate(rows, start=page_start):
            if pause_check is not None and pause_check():
                st.paused = True
                break
            if deadline is not None and clock() >= deadline:
                st.stopped_for_time_budget = True
                break
            if not apply:
                _preview_row(conn, table, spec, row, st, embed_cfg, index)
                continue

            st.attempted += 1
            before_retry, before_permanent, before_concurrent = st.failed_retryable, st.failed_permanent, st.skipped_concurrent
            marker_id = row["_marker_id"]
            write_cursor = _lock_current_row(
                conn, table, spec, row, reembed_mismatched=reembed_mismatched,
                expected_model=expected_model,
            )
            if spec["mode"] == "qa_chunked":
                ok = _repair_qa_row(conn, row, spec, embed_cfg, st, marker_id, write_cursor)
            elif spec["mode"] == "observation_chunked":
                ok = _repair_observation_row(conn, row, spec, embed_cfg, st, marker_id, write_cursor)
            elif spec["mode"] == "explicit_chunked":
                ok = _repair_explicit_row(conn, row, spec, embed_cfg, st, marker_id, write_cursor)
            else:
                ok = _repair_plain_row(conn, row, spec, table, embed_cfg, st, marker_id, write_cursor)

            if ok:
                resolve_embedding_failures_for_entity(
                    conn, entity_table=table, entity_id=str(marker_id),
                )

            if stop_on_retryable and (st.failed_retryable > before_retry or st.skipped_concurrent > before_concurrent):
                st.stopped_for_retry = True
                break
            if on_checkpoint is not None:
                on_checkpoint(row[spec["pk"]], repaired=ok, permanent_failure=st.failed_permanent > before_permanent)

        st.batches_completed += 1
        if st.paused or st.stopped_for_retry or st.stopped_for_time_budget:
            break
        if len(rows) < page_size:
            st.exhausted = True
            break
        if st.selected >= row_limit:
            break

        yielded_this_batch = False
        while True:
            if pause_check is not None and pause_check():
                st.paused = True
                break
            if deadline is not None and clock() >= deadline:
                st.stopped_for_time_budget = True
                break
            fg_busy = bool(foreground_active is not None and foreground_active())
            if not fg_busy and (yield_seconds <= 0 or yielded_this_batch):
                break
            step = yield_seconds if yield_seconds > 0 else 0.05
            if deadline is not None:
                rem = deadline - clock()
                if rem <= 0:
                    st.stopped_for_time_budget = True
                    break
                step = min(step, rem)
            do_sleep(step)
            st.foreground_yields += 1
            st.yielded_seconds = round(st.yielded_seconds + step, 6)
            yielded_this_batch = True
            if not fg_busy:
                break

        if st.paused or st.stopped_for_time_budget:
            break
        # A failed row is still eligible. Move past its key for this pass so it
        # can be retried on a later run without blocking every page after it.
        after_key = rows[-1][spec["pk"]]

    print(f"  selected {st.selected} candidate row(s) in {table} (mode={spec['mode']})")
    st.elapsed_s = clock() - started
    return st


def _repair_plain_row(conn, row, spec, table, embed_cfg, st, marker_id, write_cursor) -> bool:
    from v3core.embedding import BATCH_EMBED_POLICY
    from v3core.embed_failures import embed_for_write

    txt = _row_text(table, row)
    out = embed_for_write(
        txt, embed_cfg,
        entity_table=table, entity_id=str(marker_id),
        phase="backfill", conn=conn, policy=BATCH_EMBED_POLICY, cache=False,
        resolve_on_success=False,
    )
    if not out.ok:
        if out.retryable:
            st.failed_retryable += 1
        else:
            st.failed_permanent += 1
        st.errors.append(f"{table}:{row.get(spec['pk'])} {out.status.value} {out.error_class}")
        return False
    with write_cursor as cur:
        if cur is None:
            st.skipped_concurrent += 1
            return False
        if spec.get("model_col"):
            fp = out.model_fingerprint or str((embed_cfg or {}).get("_fingerprint") or "")
            cur.execute(
                f"UPDATE public.{table} SET {spec['vec_col']}=%s::vector, "
                f"{spec['model_col']}=%s WHERE {spec['pk']}=%s",
                (_vec_literal(out.vector), fp, row.get(spec["pk"])),
            )
        else:
            # table carries no model fingerprint column; store the vector only
            cur.execute(
                f"UPDATE public.{table} SET {spec['vec_col']}=%s::vector "
                f"WHERE {spec['pk']}=%s",
                (_vec_literal(out.vector), row.get(spec["pk"])),
            )
    st.repaired += 1
    return True


def _repair_explicit_row(conn, row, spec, embed_cfg, st, marker_id, write_cursor) -> bool:
    from v3core.embedding import BATCH_EMBED_POLICY, EmbeddingCallError, call_embedding, classify_embed_error
    from v3core.explicit_embedding import (
        embed_explicit_chunks,
        plan_explicit_embedding,
        require_embedding_chunk_table,
        store_explicit_chunks,
    )
    from v3core.pg_store import _resolve_embed_cfg

    table = "explicit_memories"
    content = row["content"]
    phase = "tokenizer"
    try:
        plan = plan_explicit_embedding(content, embed_cfg)
        if plan.chunks:
            phase = "chunk_schema"
            require_embedding_chunk_table(conn)
            if not getattr(conn, "autocommit", False):
                conn.commit()
            phase = "chunk_embedding"
            model, _ = _resolve_embed_cfg(embed_cfg)
            parent, vectors = embed_explicit_chunks(
                plan.chunks,
                lambda text, cfg: call_embedding(text, cfg, policy=BATCH_EMBED_POLICY, cache=False),
                embed_cfg,
            )
    except Exception as exc:
        retryable = exc.retryable if isinstance(exc, EmbeddingCallError) else classify_embed_error(exc).retryable
        if retryable:
            st.failed_retryable += 1
        else:
            st.failed_permanent += 1
        st.errors.append(f"{table}:{marker_id} {phase} {type(exc).__name__}: {str(exc)[:160]}")
        _mark(conn, table, marker_id, exc, phase=phase)
        return False

    if not plan.chunks:
        return _repair_plain_row(conn, row, spec, table, embed_cfg, st, marker_id, write_cursor)

    try:
        with write_cursor as cur:
            if cur is None or not store_explicit_chunks(
                cur, row["memory_id"], content, model, parent, plan.chunks, vectors,
            ):
                st.skipped_concurrent += 1
                return False
    except Exception as exc:
        st.failed_retryable += 1
        st.errors.append(f"{table}:{marker_id} sidecar {type(exc).__name__}: {str(exc)[:160]}")
        _mark(conn, table, marker_id, exc, phase="sidecar")
        return False

    st.repaired += 1
    st.sidecar_written += len(plan.chunks)
    return True


def _repair_qa_row(conn, row, spec, embed_cfg, st, marker_id, write_cursor) -> bool:
    """The chunked long-QA repair. Mirrors `_flush_pending_qa` exactly."""
    from v3core.embedding import BATCH_EMBED_POLICY, embed_batch
    from v3core.embed_chunks import (
        build_qa_embedding_representation, aggregate_parent_embedding,
        TokenizerUnavailableError,
    )

    q = row.get("question") or ""
    a = row.get("answer") or ""
    qa_id = row.get("id")
    short_text = f"{q}\n{a}" if a else q

    pending_chunks: list = []
    parent_vec = None
    phase = "embedding"
    try:
        rep = build_qa_embedding_representation(
            q, a, embed_cfg, short_text_for_emb=short_text)
        if rep.is_long:
            phase = "chunk_embedding"
            chunk_texts = [c.embed_text for c in rep.chunks]
            child_vecs = embed_batch(
                chunk_texts, embed_cfg, collision_safe_key=True, policy=BATCH_EMBED_POLICY,
            )
            if len(child_vecs) != len(rep.chunks):
                raise RuntimeError(
                    f"chunk vector count mismatch: {len(child_vecs)}/{len(rep.chunks)}")
            # Only aggregate once EVERY child succeeded — a parent built from a partial
            # child set would be a vector that means nothing.
            parent_vec = aggregate_parent_embedding(child_vecs)
            pending_chunks = list(zip(rep.chunks, child_vecs))
        else:
            vecs = embed_batch([short_text], embed_cfg, policy=BATCH_EMBED_POLICY)
            parent_vec = vecs[0] if vecs else None
        if not parent_vec or not any(x != 0.0 for x in parent_vec):
            raise RuntimeError("embedding API returned an empty vector")
    except TokenizerUnavailableError as e:
        st.failed_retryable += 1
        st.errors.append(f"qa_pairs:{qa_id} tokenizer unavailable: {e}")
        _mark(conn, "qa_pairs", marker_id, e, phase="tokenizer")
        return False
    except Exception as e:
        st.failed_retryable += 1
        st.errors.append(f"qa_pairs:{qa_id} {type(e).__name__}: {str(e)[:120]}")
        _mark(conn, "qa_pairs", marker_id, e, phase=phase)
        return False

    # Persist: parent vector first, then the sidecar replace (canonical semantics).
    from v3core.pg_store import _resolve_embed_cfg
    fp, _ = _resolve_embed_cfg(embed_cfg)
    with write_cursor as cur:
        if cur is None:
            st.skipped_concurrent += 1
            return False
        cur.execute(
            "UPDATE public.qa_pairs SET embedding=%s::vector, embed_model=%s WHERE id=%s",
            (_vec_literal(parent_vec), fp, qa_id),
        )
        if pending_chunks:
            # Canonical replace, scoped to THIS parent only — required when a chunk count
            # shrinks, otherwise stale higher-index chunks would survive and corrupt the
            # parent/child provenance.
            cur.execute("DELETE FROM public.qa_embedding_chunks WHERE qa_id=%s", (qa_id,))
            for chunk, child_vec in pending_chunks:
                cur.execute(
                    """
                    INSERT INTO public.qa_embedding_chunks
                        (qa_id, chunk_index, source_field, source_start, source_end,
                         source_sha256, token_count, representation_version, embedding,
                         embed_model, content, created_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::vector,%s,%s,NOW())
                    ON CONFLICT (qa_id, chunk_index) DO UPDATE SET
                        source_field=EXCLUDED.source_field,
                        source_start=EXCLUDED.source_start,
                        source_end=EXCLUDED.source_end,
                        source_sha256=EXCLUDED.source_sha256,
                        token_count=EXCLUDED.token_count,
                        representation_version=EXCLUDED.representation_version,
                        embedding=EXCLUDED.embedding,
                        embed_model=EXCLUDED.embed_model,
                        content=EXCLUDED.content
                    """,
                    (qa_id, chunk.chunk_index, chunk.source_field,
                     chunk.source_start, chunk.source_end, chunk.source_sha256,
                     chunk.token_count, chunk.representation_version,
                     _vec_literal(child_vec), fp, chunk.text),
                )
    st.sidecar_written += len(pending_chunks)
    st.repaired += 1
    return True


def _repair_observation_row(conn, row, spec, embed_cfg, st, marker_id, write_cursor) -> bool:
    """Repair one observation with the live short/long representation contract."""
    from v3core.embedding import BATCH_EMBED_POLICY, embed_batch
    from v3core.embed_chunks import TokenizerUnavailableError, aggregate_parent_embedding
    from v3core.observation_chunks import (
        plan_observation_chunks,
        validate_observation_chunk_plan,
    )
    from v3core.pg_store import _resolve_embed_cfg

    observation_id = row.get("id")
    content = row.get("content") or ""
    version = str(row.get("version") or "")
    phase = "embedding"
    pending_chunks = []
    try:
        plan = plan_observation_chunks(content, embed_cfg)
        validate_observation_chunk_plan(content, plan, embed_cfg=embed_cfg)
        if plan.is_long:
            phase = "chunk_embedding"
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('public.observation_embedding_chunks')")
                if cur.fetchone()[0] is None:
                    raise RuntimeError(
                        "observation_embedding_chunks schema is absent; refusing long parent-only repair"
                    )
            if not getattr(conn, "autocommit", False):
                conn.commit()
            child_vecs = []
            for child_index, chunk in enumerate(plan.chunks):
                try:
                    one = embed_batch(
                        [chunk.embed_text],
                        embed_cfg,
                        collision_safe_key=True,
                        policy=BATCH_EMBED_POLICY,
                    )
                    if len(one) != 1 or not one[0]:
                        raise RuntimeError(
                            f"observation child {child_index} returned no vector"
                        )
                    child_vecs.append(one[0])
                except Exception as child_exc:
                    raise RuntimeError(
                        f"observation child {child_index} embedding failed: "
                        f"{type(child_exc).__name__}: {str(child_exc)[:120]}"
                    ) from child_exc
            if len(child_vecs) != len(plan.chunks):
                raise RuntimeError(
                    f"observation child vector count mismatch: {len(child_vecs)}/{len(plan.chunks)}"
                )
            parent_vec = aggregate_parent_embedding(child_vecs)
            pending_chunks = list(zip(plan.chunks, child_vecs))
        else:
            vecs = embed_batch([plan.embed_text], embed_cfg, policy=BATCH_EMBED_POLICY)
            parent_vec = vecs[0] if vecs else None
        if not parent_vec or not any(float(x) != 0.0 for x in parent_vec):
            raise RuntimeError("embedding API returned an empty observation vector")
    except TokenizerUnavailableError as exc:
        st.failed_retryable += 1
        st.errors.append(f"observation_notes:{observation_id} tokenizer unavailable: {exc}")
        _mark(conn, "observation_notes", marker_id, exc, phase="tokenizer")
        return False
    except Exception as exc:
        st.failed_retryable += 1
        st.errors.append(
            f"observation_notes:{observation_id} {type(exc).__name__}: {str(exc)[:160]}"
        )
        _mark(conn, "observation_notes", marker_id, exc, phase=phase)
        return False

    try:
        fingerprint, _ = _resolve_embed_cfg(embed_cfg)
        with write_cursor as cur:
            if cur is None:
                st.skipped_concurrent += 1
                return False
            cur.execute("SELECT to_regclass('public.observation_embedding_chunks')")
            sidecar_present = cur.fetchone()[0] is not None
            if pending_chunks and not sidecar_present:
                raise RuntimeError("observation_embedding_chunks schema disappeared before persist")
            if sidecar_present:
                # Scoped replacement is what removes stale index 3 when a planner
                # changes a parent from four children to three.
                cur.execute(
                    "DELETE FROM public.observation_embedding_chunks "
                    "WHERE observation_id=%s AND observation_version=%s",
                    (observation_id, version),
                )
            cur.execute(
                "UPDATE public.observation_notes SET embedding=%s::vector, embed_model=%s WHERE id=%s",
                (_vec_literal(parent_vec), fingerprint, observation_id),
            )
            for chunk, child_vec in pending_chunks:
                cur.execute(
                    """
                    INSERT INTO public.observation_embedding_chunks
                        (observation_id, observation_version, chunk_index,
                         source_start, source_end, source_sha256, chunk_sha256,
                         token_count, representation_version, embedding,
                         embed_model, content, created_at, updated_at)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector,%s,%s,NOW(),NOW())
                    ON CONFLICT (observation_id, observation_version, chunk_index) DO UPDATE SET
                        source_start=EXCLUDED.source_start,
                        source_end=EXCLUDED.source_end,
                        source_sha256=EXCLUDED.source_sha256,
                        chunk_sha256=EXCLUDED.chunk_sha256,
                        token_count=EXCLUDED.token_count,
                        representation_version=EXCLUDED.representation_version,
                        embedding=EXCLUDED.embedding,
                        embed_model=EXCLUDED.embed_model,
                        content=EXCLUDED.content,
                        updated_at=NOW()
                    """,
                    (
                        observation_id,
                        version,
                        chunk.chunk_index,
                        chunk.source_start,
                        chunk.source_end,
                        plan.source_sha256,
                        chunk.source_sha256,
                        chunk.token_count,
                        chunk.representation_version,
                        _vec_literal(child_vec),
                        fingerprint,
                        chunk.text,
                    ),
                )
        st.sidecar_written += len(pending_chunks)
        st.repaired += 1
        return True
    except Exception as exc:
        st.failed_retryable += 1
        st.errors.append(
            f"observation_notes:{observation_id} sidecar {type(exc).__name__}: {str(exc)[:160]}"
        )
        _mark(conn, "observation_notes", marker_id, exc, phase="sidecar")
        return False


def _mark(conn, table, entity_id, exc, phase) -> None:
    """Record a durable failure marker so the row leaves the 'unexplained' set."""
    try:
        from v3core.embedding import BATCH_EMBED_POLICY
        from v3core.embed_failures import record_embedding_failure
        record_embedding_failure(conn, entity_table=table, entity_id=str(entity_id),
                                 error=exc, phase=phase, policy=BATCH_EMBED_POLICY)
    except Exception as e:  # never let accounting break the repair run
        print(f"    WARN could not record marker for {table} ({type(e).__name__})")


def _control(args) -> int:
    from v3core.config import resolve_config
    from v3core.managed_backfill import ManagedBackfillError, install_control, set_paused, status
    from v3core.pg_store import PgEmbedStore

    pg = PgEmbedStore(resolve_config())
    try:
        with pg.lease() as conn:
            if conn is None:
                raise ManagedBackfillError("could not obtain PostgreSQL connection")
            if args.control == "install":
                install_control(conn)
                payload = {"installed": True}
            elif args.control == "status":
                payload = {"jobs": status(conn, args.managed_job)}
            else:
                payload = set_paused(conn, args.managed_job, args.control == "pause")
        print(json.dumps(payload, indent=2))
        return 0
    except ManagedBackfillError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"operator command failed ({type(exc).__name__})", file=sys.stderr)
        return 3
    finally:
        pg.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Repair NULL embeddings (canonical pipeline only).")
    ap.add_argument("--table", choices=sorted(CANONICAL_TABLES))
    ap.add_argument("--managed-job", help="durable PostgreSQL job id (requires --apply to run)")
    ap.add_argument("--control", choices=("install", "status", "pause", "resume"),
                    help="operate durable jobs without calling an embedding model")
    ap.add_argument("--apply", action="store_true",
                    help="actually write. Without it this is a dry run.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                    help="maximum candidate rows read per page (default: %(default)s)")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="stop admitting rows after this many seconds, finishing any in-flight row")
    ap.add_argument("--max-chars", type=int, default=None,
                    help="defer rows whose canonical text is longer than this instead of "
                         "chunking them in this pass (they stay NULL and are counted)")
    ap.add_argument("--include-nonretryable", action="store_true",
                    help="also retry rows that previously failed permanently")
    ap.add_argument("--reembed-mismatched", action="store_true",
                    help="also re-embed rows whose embed_model differs from the configured embedding fingerprint")
    ap.add_argument("--yield-ms", type=float, default=0.0,
                    help="milliseconds to yield between batches so foreground queries stay responsive")
    ap.add_argument("--pause-file", default=None,
                    help="if this path exists, pause cleanly between batches/rows for safe resume")
    ap.add_argument("--out", default=None, help="write stats JSON here")
    args = ap.parse_args(argv)
    if args.control:
        if args.table:
            ap.error("--table is not accepted with --control")
        if args.control != "status" and not args.apply:
            ap.error("mutating --control requires --apply")
        if args.control in ("pause", "resume") and not args.managed_job:
            ap.error("--control pause/resume requires --managed-job")
        return _control(args)
    if not args.table:
        ap.error("--table is required outside --control")
    if args.managed_job and not args.apply:
        ap.error("managed commands require --apply; without it use the legacy dry run")
    yield_seconds = float(args.yield_ms) / 1000.0
    try:
        _validate_budget(args.batch_size, args.max_seconds, yield_seconds)
    except ValueError as exc:
        ap.error(str(exc))
    if args.limit is not None and args.limit < 0:
        ap.error("--limit must be nonnegative")

    from v3core.config import resolve_config
    from v3core.embedding import safe_embed_cfg
    from v3core.pg_store import PgEmbedStore

    cfg = resolve_config()

    # 唯一 embed_cfg 入口 —— 禁止手拼 dict，也禁止读 cfg["embedding"]：
    # resolve_config() 返回 typed V3Config，那条路径从写出第一天就是错的
    # （"embedding" 是 None，"embed" 是 EmbedConfig 对象，没有 .get()）。
    # 配置非法时 fail-closed，绝不把配置错误伪装成 disabled。
    try:
        embed_cfg = safe_embed_cfg(cfg)
    except ValueError as exc:
        print(f"refused: embedding configuration invalid ({exc}) (fail-closed)",
              file=sys.stderr)
        return 2
    if not embed_cfg:
        print("refused: no embedding configured (fail-closed)", file=sys.stderr)
        return 2
    _missing = [k for k in ("model", "endpoint", "_fingerprint") if not embed_cfg.get(k)]
    if _missing:
        print(f"refused: embedding config missing {_missing} (fail-closed)", file=sys.stderr)
        return 2

    # PgEmbedStore 只有 lease() 一条合法取连接路径；既没有 PGStore，也没有 .conn。
    # 遗留模式下 _connect() 失败会**返回 None 而不抛**，所以必须显式 fail-closed，
    # 否则后面的 cursor() 会以 AttributeError 的形式伪装成崩溃。
    pg = PgEmbedStore(cfg)
    try:
        with pg.lease() as conn:
            if conn is None:
                print("refused: could not obtain a PostgreSQL connection (fail-closed)",
                      file=sys.stderr)
                return 3
            print(f"backfill table={args.table} apply={args.apply} limit={args.limit}")
            pause_fn = (lambda: Path(args.pause_file).exists()) if args.pause_file else None
            opts = dict(limit=args.limit, include_nonretryable=args.include_nonretryable, max_chars=args.max_chars,
                        reembed_mismatched=args.reembed_mismatched, batch_size=args.batch_size,
                        max_seconds=args.max_seconds, yield_seconds=yield_seconds, pause_check=pause_fn)
            if args.managed_job:
                from v3core.managed_backfill import ManagedBackfillError, run

                try:
                    st, receipt = run(conn, args.managed_job, args.table, embed_cfg=embed_cfg, **opts)
                except ManagedBackfillError as exc:
                    print(f"refused: {exc}", file=sys.stderr)
                    return 3
                except Exception as exc:
                    print(f"managed job interrupted ({type(exc).__name__}); inspect --control status", file=sys.stderr)
                    return 3
                print(json.dumps(receipt, indent=2))
                if args.out:
                    Path(args.out).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
                return 4 if st.stopped_for_retry else 1 if st.failed_permanent else 0
            st = backfill_table(conn, args.table, embed_cfg=embed_cfg, apply=args.apply, **opts)
    finally:
        try:
            pg.close()
        except Exception:
            pass
    print(json.dumps(st.as_dict(), indent=2, ensure_ascii=False))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(st.as_dict(), fh, indent=2, ensure_ascii=False)
    if st.failed_permanent:
        print(f"VERDICT: BACKFILL_COMPLETED_WITH_PERMANENT_FAILURES ({st.failed_permanent})")
        return 1
    if st.paused:
        print("VERDICT: PAUSED_FOR_RESUME")
    elif st.stopped_for_time_budget:
        print("VERDICT: TIME_BUDGET_REACHED")
    else:
        print("VERDICT: BACKFILL_OK" if args.apply else "VERDICT: DRY_RUN_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
