"""One isolated synthetic trial. Its only inputs are history, query and settings.

Run as a script with PYTHONPATH pointing at exactly one plugin checkout.
Do not import the judging module or read the label file from this process.
"""
from __future__ import annotations

import contextlib
import json
import logging
import re
import socket
import sys
import time
from pathlib import Path
from unittest.mock import patch


def deny_network(*args, **kwargs):
    raise RuntimeError("offline replay")


def render(event):
    return event["text"] + "例" * event.get("pad", 0) + event.get("suffix", "")


def archive(events, query):
    # A new state.db per trial, closed and reopened across the session boundary.
    from hermes_state import SessionDB
    from tools.memory_tool import MemoryStore

    path = Path.cwd() / "state.db"
    db = SessionDB(path)
    try:
        for i, event in enumerate(events, 1):
            sid = f"s{i}"
            db.create_session(sid, "cli")
            ts = 1700000000 + event.get("day", i) * 86400
            db.append_message(sid, "user", render(event), timestamp=ts)
            if event.get("reply"):
                db.append_message(sid, "assistant", event["reply"], timestamp=ts + 1)
    finally:
        db.close()
    db = SessionDB(path)
    try:
        # A deterministic session-search policy, not a claim about model tool use.
        tokens = re.findall(r"[A-Za-z]{3,}", query)
        hits = db.search_messages(" OR ".join(tokens), limit=8) if tokens else []
        bodies = ["\n".join(m["content"] for m in h["context"]
                             if m.get("role") in {"user", "assistant"}) for h in hits]
        memory = MemoryStore()
        memory.load_from_disk()
        notes = [memory.format_for_system_prompt(t) for t in ("memory", "user")]
        return [x for x in notes if x], list(dict.fromkeys(bodies))
    finally:
        db.close()


def snapshots(events, layers, bench):
    """Deterministic extracts only. No query, assistant text, labels or model."""
    topics, paragraphs = [], []
    # Deliberately retain raw pressure cases, exactly like the QA fixture.
    # Ingestion order is not effective time. No inference of current truth.
    if "topic" in layers and events:
        body = render(events[-1])
        topics.append(bench._make_topic("snapshot", "最近一次记录", body, body, []))
    if "yin" in layers and len(events) > 1:
        # Fixed across both endings, including cases where the prior is stale.
        paragraphs.append(bench._make_yin("早期记录", "待复核的旧依据：" + render(events[0])))
    return topics, paragraphs


def run_plugin(events, query, budget, checkout, layers=None):
    from agent.memory_manager import MemoryManager
    from eval import topic_ablation_bench as bench
    import v3core
    import v3hermes
    from v3core import recall_pool as rp
    from v3core.config_model import from_legacy_dict
    from v3core.recall_v2 import QueryContext, RecallTrace, build_default_query_plan
    from v3core.recall_v2.engine import LegacySink

    for module in (v3core, v3hermes, bench):
        if not Path(module.__file__).resolve().is_relative_to(Path(checkout).resolve()):
            raise RuntimeError("arm checkout mismatch")

    topics, paragraphs = snapshots(events, layers or (), bench)
    pg = bench._AblationFakePg(
        qa_pairs=[bench._make_qa(i, 100 - event.get("day", i), render(event),
                                 event.get("reply", ""), f"s{i}")
                  for i, event in enumerate(events, 1)],
        topics=topics, observation_notes=[], yin_paragraphs=paragraphs,
    )
    # The deterministic fixture implements the direct-connection SQL protocol,
    # not production pool snapshot SQL. Do not silently test a zero-row fake.
    pg.pool = None
    if layers is not None:
        # The injector reads Yin independently of the fused hits. Reuse its
        # real store method over the offline SQL fixture, including its limit.
        from v3core.pg_store import PgEmbedStore
        pg.search_effective = PgEmbedStore.search_effective.__get__(pg)

    cfg = {
        "basePath": str(Path.cwd() / "core"),
        "inject": {"max_chars": budget},
        "storage": {
            "embed": {"endpoint": "http://127.0.0.1:0", "model": "bge-m3"},
            "rerank": {"endpoint": "http://127.0.0.1:0"},
        },
        "prefetch": {"dual_path": True, "include_message_vector": False,
                     "include_notes": False, "include_yin": bool(paragraphs), "include_topic": bool(topics)},
    }
    core = v3core.V3Core(effective_config=from_legacy_dict(cfg))
    core._pg = pg
    core._pg_was_connected = True
    provider = v3hermes.V3HermesProvider()
    provider._core = core
    manager = MemoryManager()
    manager.add_provider(provider)
    ctx = QueryContext(query_id="blind", query_text=query, deadline_monotonic=time.monotonic() + 8,
                       budget_ms=8000, limit=8, max_chars=budget)
    trace = RecallTrace(query_context=ctx, query_plan=build_default_query_plan(ctx))
    rerank_docs, selected, called, errors = [], [], [], []
    selected_ids = set()
    original = rp.recall_pool

    def observed(*args, **kwargs):
        called.append(True)
        if kwargs.get("trace") is None:
            kwargs["trace"] = LegacySink(trace)
        try:
            hits, failed = original(*args, **kwargs)
        except Exception as exc:
            errors.append("probe_signature" if isinstance(exc, TypeError) else "lane_exception")
            raise
        if failed:
            errors.append("lane_exception")
        selected_ids.update(h.source_id for h in hits)
        selected.extend(h.content or h.content_preview or "" for h in hits)
        return hits, failed

    def local_rank(q, documents, cfg, *, on_result=None):
        # Deterministic synthetic scorer, never a provider score.
        rerank_docs.extend(documents)
        scores = [bench._cosine(bench.embed_text(q), bench.embed_text(d)) for d in documents]
        if on_result:
            for i, score in enumerate(scores):
                on_result(i, score)
        return scores

    with (
        patch.object(rp, "recall_pool", observed),
        patch("v3core.observer.recall_for_new_session", return_value=None),
        patch("v3core.call_query_embedding", side_effect=lambda text, *a, **k: bench.embed_text(text)),
        patch("v3core.rerank.rerank", side_effect=local_rank),
    ):
        start = time.perf_counter()
        block = manager.prefetch_all(query, session_id="new")
        elapsed = (time.perf_counter() - start) * 1000
    trace.finish()
    snaps = list(trace.candidate_snapshots.values())
    candidate_ids = {str(s.source_id) for s in snaps}
    candidates = [render(event) + "\n" + event.get("reply", "")
                  for i, event in enumerate(events, 1) if f"qa_{i}" in candidate_ids]
    coverage = {}
    for name, source_id, body, unit in [
        *(("topic", "topic_" + t["topic_id"], t["body"], f"━━━ {t['title']} ━━━\n{t['body']}")
          for t in topics),
        *(("yin", f"yin:{y['yin_version']}#{y['section']}", y["content"], "  " + y["content"])
          for y in paragraphs),
    ]:
        if source_id in candidate_ids:
            candidates.append(body)
        coverage[name] = {
            "candidate": source_id in candidate_ids, "selected": source_id in selected_ids,
            "formatted": unit in block,
        }
    positions = [
        [s.pre_fusion_position, s.post_fusion_position, s.rerank_input_position, s.final_position]
        for s in snaps
    ]
    if any(s.error or s.timed_out for s in trace.lane_summaries.values()) or trace.errors:
        errors.append("lane_exception")
    if not called:
        errors.append("probe_unobserved")
    manager.shutdown_all()
    return {
        "layers": coverage,
        "positions": positions if called else None, "candidates": candidates if called else None,
        "rerank": rerank_docs or None, "selected": selected if called else None,
        "formatted": block, "probe": errors[0] if errors else None,
        "prefetch_ms": round(elapsed, 3),
    }


def trial(data):
    events = data["events"]
    budget, query = data["budget"], data["query"]
    notes, search = archive(events, query)
    plugin = (run_plugin(events, query, budget, data["checkout"], data.get("layers"))
              if data.get("checkout") else {})
    units = notes + ([plugin["formatted"]] if plugin.get("formatted") else [])
    for item in search:
        if len("\n\n".join([*units, item])) <= budget:
            units.append(item)
    return {**plugin, "search": search, "context": "\n\n".join(units)}


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    with (
        contextlib.redirect_stdout(sys.stderr),
        patch("psycopg2.connect", side_effect=deny_network),
        patch.object(socket.socket, "connect", deny_network),
        patch.object(socket, "getaddrinfo", deny_network),
    ):
        result = trial(json.load(sys.stdin))
    print(json.dumps(result, ensure_ascii=False))
