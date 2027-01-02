"""M3 Universal Revision Verification, Cache Invalidation, and Mixed-Summary Fallback.

Enforces pre-commit grounding, authorization, concurrency, and temporal hygiene
across all six logical revision categories without adding new database status
columns, and coordinates post-commit derived invalidation, recall-cache reset,
stale-checkpoint filtering, and verified raw-evidence fallback.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ._deadline import (
    DeadlinePoolView,
    PrefetchDeadlineExceeded,
    bind_store_deadline,
    coerce_deadline,
)
from .derived_invalidation import (
    DERIVED_KIND_OBSERVER_NOTE,
    DERIVED_KIND_TOPIC,
    DERIVED_KIND_YIN_PARAGRAPH,
    _lease as _lease_invalidation_conn,
    propagate_correction,
)
from .derived_suppression import read_suppression, read_suppression_cursor
from .memory_scope import (
    MemoryScope,
    ReadContext,
    can_mutate,
    has_table_scope_columns,
    qa_scope_sql_filter,
    resolve_qa_scope_sql_filter,
)

logger = logging.getLogger("v3core.revision_guard")

MISSTATEMENT_REASON_PREFIX = "misstatement:"

_TENTATIVE_OR_EXCEPTION_RE = re.compile(
    r"(?:暂用|临时|仅本周|暂时|例外|计划|预计|打算|准备|讨论|引述|拟定|待定|"
    r"\b(?:temporary|temp|exception|for\s+this\s+week\s+only|planned|tentative|draft|quoted)\b)",
    re.I,
)
_MISSTATEMENT_CUE_RE = re.compile(
    r"(?:说错了|误述|当初就是|搞错了|笔误|更正一下|"
    r"\b(?:misspoke|was\s+wrong|incorrect\s+earlier|actually\s+from\s+the\s+start)\b)",
    re.I,
)
_EXPLICIT_DATE_CUE_RE = re.compile(
    r"(?:\b\d{4}-\d{1,2}-\d{1,2}\b|\d{4}年\d{1,2}月\d{1,2}日|"
    r"\b(?:effective|since|starting|from)\s+\d{4}[-/]\d{1,2}[-/]\d{1,2}\b)",
    re.I,
)
_WS_RE = re.compile(r"\s+")
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_MIN_CJK_QUOTE_CHARS = 2
_MIN_NON_CJK_QUOTE_ALNUM = 4


def is_misstatement_reason(reason: Any) -> bool:
    """Return True when ``reason`` marks a retracted misstatement."""
    return str(reason or "").strip().lower().startswith(MISSTATEMENT_REASON_PREFIX)


def encode_misstatement_reason(reason: str = "") -> str:
    """Prefix ``reason`` with :data:`MISSTATEMENT_REASON_PREFIX` idempotently."""
    clean = str(reason or "").strip()
    if is_misstatement_reason(clean):
        return clean
    return f"{MISSTATEMENT_REASON_PREFIX}{clean or 'user_corrected_misstatement'}"


def _norm_ws(text: Any) -> str:
    return _WS_RE.sub(" ", str(text or "").strip()).casefold()


@dataclass(frozen=True)
class SourceUtterance:
    """Raw utterance supplying provenance for a proposed revision."""

    qa_id: int
    role: str
    text: str
    source_event_key: str = ""
    recorded_at: str = ""
    scope: MemoryScope | None = None
    is_import: bool = False


@dataclass(frozen=True)
class RevisionProposal:
    """Candidate revision proposed by consolidation or explicit tool request."""

    claim_text: str
    quote: str = ""
    proposal_kind: str = "auto"  # auto | retry_or_echo | independent_confirm | effective_change | misstatement_correction | tentative_or_exception | conflict
    expected_role: str = "user"
    target_claim_ids: tuple[str, ...] = ()
    expected_target_versions: Mapping[str, str] | None = None
    effective_at: str | None = None
    reason: str = ""
    actor: ReadContext | None = None
    target_scope: MemoryScope | None = None
    allow_plan_auto_execute: bool = False


@dataclass(frozen=True)
class RevisionVerdict:
    """Pre-commit verification verdict across the 6 M3 logical outcomes."""

    allowed: bool
    outcome: str
    reason_code: str
    verified_quote: bool
    authorized: bool
    target_claim_id: str = ""
    effective_at: str | None = None
    supersede_reason: str = ""
    conflict_claim_ids: tuple[str, ...] = ()
    missing_disambiguation: str = ""


def _claim_attr(claim: Any, key: str, default: Any = None) -> Any:
    if isinstance(claim, Mapping):
        return claim.get(key, default)
    return getattr(claim, key, default)


def _claim_text(claim: Any) -> str:
    return str(_claim_attr(claim, "text", "") or _claim_attr(claim, "claim_text", "") or "")


def _is_substantive_quote(q_norm: str) -> bool:
    """Return True when a normalized quote has enough CJK or alphanumeric content."""
    if not q_norm:
        return False
    cjk_count = len(_CJK_CHAR_RE.findall(q_norm))
    if cjk_count >= _MIN_CJK_QUOTE_CHARS:
        return True
    non_cjk_alnum = sum(1 for ch in q_norm if ch.isalnum() and not _CJK_CHAR_RE.match(ch))
    return non_cjk_alnum >= _MIN_NON_CJK_QUOTE_ALNUM


def _verify_quote_in_role(
    quote: str, utterances: Sequence[SourceUtterance], expected_role: str
) -> tuple[bool, SourceUtterance | None]:
    q_norm = _norm_ws(quote)
    if not _is_substantive_quote(q_norm):
        return False, None
    exp_role = str(expected_role or "user").strip().lower()
    for utt in utterances:
        if str(utt.role or "").strip().lower() != exp_role:
            continue
        if q_norm in _norm_ws(utt.text):
            return True, utt
    return False, None


def verify_revision_proposal(
    proposal: RevisionProposal,
    *,
    utterances: Sequence[SourceUtterance],
    active_claims: Sequence[Any] = (),
    superseded_claims: Sequence[Any] = (),
    known_event_keys: set[str] | None = None,
) -> RevisionVerdict:
    """Verify a revision proposal before committing any state change.

    Enforces:
    - M1 scope ownership (``can_mutate``);
    - literal quote + role grounding (quote match proves utterance only, never
      alone grants authority or execution semantics);
    - concurrent writer detection via ``target_claim_ids`` & ``expected_target_versions``;
    - import-time-as-effective-time guard ("unknown stays None");
    - the 6 logical M3 outcomes: ``link_existing_experience``,
      ``append_support_source``, ``create_effective_version``,
      ``record_misstatement_correction``, ``keep_context_or_candidate``,
      ``preserve_conflict`` (plus ``reject`` on failed checks).
    """
    # 1. Authority check (independent of quote match).
    if proposal.target_scope is not None:
        auth_ok, auth_err = can_mutate(proposal.target_scope, proposal.actor)
        if not auth_ok:
            return RevisionVerdict(
                allowed=False,
                outcome="reject",
                reason_code=auth_err or "SCOPE_OWNERSHIP_CONFLICT",
                verified_quote=False,
                authorized=False,
            )

    kind = str(proposal.proposal_kind or "auto").strip().lower()
    mutating_kinds = {
        "effective_change",
        "misstatement_correction",
        "independent_confirm",
        "conflict",
    }

    # 2. Quote & role grounding.
    verified_quote = False
    matched_utt: SourceUtterance | None = None
    if proposal.quote:
        verified_quote, matched_utt = _verify_quote_in_role(
            proposal.quote, utterances, proposal.expected_role
        )
        if not verified_quote:
            return RevisionVerdict(
                allowed=False,
                outcome="reject",
                reason_code="QUOTE_ROLE_UNVERIFIED",
                verified_quote=False,
                authorized=True,
            )
    elif kind in mutating_kinds:
        return RevisionVerdict(
            allowed=False,
            outcome="reject",
            reason_code="QUOTE_ROLE_UNVERIFIED",
            verified_quote=False,
            authorized=True,
        )

    if matched_utt is None and utterances:
        exp_role = str(proposal.expected_role or "user").strip().lower()
        matched_utt = next(
            (u for u in utterances if str(u.role or "").strip().lower() == exp_role),
            utterances[0],
        )

    # 2b. Source-vs-target scope isolation (fail-closed on missing, malformed, or mismatched scope).
    if proposal.target_scope is not None and matched_utt is not None:
        if matched_utt.scope is None:
            return RevisionVerdict(
                allowed=False,
                outcome="reject",
                reason_code="SCOPE_OWNERSHIP_CONFLICT",
                verified_quote=verified_quote,
                authorized=False,
            )
        try:
            src_owner = matched_utt.scope.owner_key()
            dst_owner = proposal.target_scope.owner_key()
        except ValueError:
            return RevisionVerdict(
                allowed=False,
                outcome="reject",
                reason_code="SCOPE_OWNERSHIP_CONFLICT",
                verified_quote=verified_quote,
                authorized=False,
            )
        if src_owner != dst_owner:
            return RevisionVerdict(
                allowed=False,
                outcome="reject",
                reason_code="SCOPE_OWNERSHIP_CONFLICT",
                verified_quote=verified_quote,
                authorized=False,
            )

    # 3. Same-event retry or assistant-only echo -> link experience, no independent vote.
    existing_qa_ids = {
        int(qid)
        for c in (*active_claims, *superseded_claims)
        for qid in (_claim_attr(c, "evidence_qa_ids", ()) or ())
        if int(qid) > 0
    }
    is_retry = (
        kind == "retry_or_echo"
        or (matched_utt is not None and matched_utt.qa_id in existing_qa_ids)
        or (
            matched_utt is not None
            and bool(matched_utt.source_event_key)
            and known_event_keys is not None
            and matched_utt.source_event_key in known_event_keys
        )
    )
    if is_retry:
        return RevisionVerdict(
            allowed=True,
            outcome="link_existing_experience",
            reason_code="RETRY_OR_ECHO_LINKED",
            verified_quote=verified_quote,
            authorized=True,
        )

    # 4. Discussion / quote / temporary exception / future plan -> keep candidate, never overwrite.
    combined_cue_text = " ".join(
        x for x in (proposal.quote, proposal.claim_text, matched_utt.text if matched_utt else "") if x
    )
    if kind == "tentative_or_exception" or (
        kind == "auto"
        and _TENTATIVE_OR_EXCEPTION_RE.search(combined_cue_text)
        and not proposal.allow_plan_auto_execute
    ):
        return RevisionVerdict(
            allowed=True,
            outcome="keep_context_or_candidate",
            reason_code="TENTATIVE_OR_EXCEPTION_PRESERVED",
            verified_quote=verified_quote,
            authorized=True,
        )

    # 4b. Fail closed: any mutating or conflict outcome requires a non-empty verified quote.
    if not verified_quote:
        return RevisionVerdict(
            allowed=False,
            outcome="reject",
            reason_code="QUOTE_ROLE_UNVERIFIED",
            verified_quote=False,
            authorized=True,
        )

    # 5. Concurrent writer / missing target validation.
    active_by_id = {
        str(_claim_attr(c, "claim_id", "") or ""): c
        for c in active_claims
        if str(_claim_attr(c, "claim_id", "") or "")
    }
    if proposal.target_claim_ids:
        for tid in proposal.target_claim_ids:
            if tid not in active_by_id:
                return RevisionVerdict(
                    allowed=False,
                    outcome="reject",
                    reason_code="CONCURRENT_REVISION_CONFLICT",
                    verified_quote=verified_quote,
                    authorized=True,
                )
            if proposal.expected_target_versions and tid in proposal.expected_target_versions:
                cur_ver = str(_claim_attr(active_by_id[tid], "updated_at", "") or "")
                if cur_ver != str(proposal.expected_target_versions[tid] or ""):
                    return RevisionVerdict(
                        allowed=False,
                        outcome="reject",
                        reason_code="CONCURRENT_REVISION_CONFLICT",
                        verified_quote=verified_quote,
                        authorized=True,
                    )

    # 6. Contradictory evidence / multiple ambiguous targets -> preserve conflict.
    if kind == "conflict" or len(proposal.target_claim_ids) > 1:
        conflict_ids = tuple(proposal.target_claim_ids) or tuple(active_by_id.keys())
        return RevisionVerdict(
            allowed=True,
            outcome="preserve_conflict",
            reason_code="CONFLICT_PRESERVED",
            verified_quote=verified_quote,
            authorized=True,
            conflict_claim_ids=conflict_ids,
            missing_disambiguation="multiple_targets_require_user_disambiguation",
        )

    # Effective-time hygiene: never substitute import time for effective time.
    eff_at = proposal.effective_at
    if (
        eff_at
        and matched_utt is not None
        and matched_utt.is_import
        and matched_utt.recorded_at
        and str(eff_at).strip() == str(matched_utt.recorded_at).strip()
        and not _EXPLICIT_DATE_CUE_RE.search(matched_utt.text)
    ):
        eff_at = None

    target_id = proposal.target_claim_ids[0] if len(proposal.target_claim_ids) == 1 else ""

    # 7. Misstatement correction.
    if kind == "misstatement_correction" or (
        kind == "auto" and _MISSTATEMENT_CUE_RE.search(combined_cue_text)
    ):
        if not target_id and len(active_claims) == 1:
            target_id = str(_claim_attr(active_claims[0], "claim_id", "") or "")
        if not target_id:
            return RevisionVerdict(
                allowed=True,
                outcome="preserve_conflict",
                reason_code="CONFLICT_PRESERVED",
                verified_quote=verified_quote,
                authorized=True,
                conflict_claim_ids=tuple(active_by_id.keys()),
                missing_disambiguation="misstatement_target_ambiguous",
            )
        return RevisionVerdict(
            allowed=True,
            outcome="record_misstatement_correction",
            reason_code="MISSTATEMENT_CORRECTION_VERIFIED",
            verified_quote=verified_quote,
            authorized=True,
            target_claim_id=target_id,
            effective_at=eff_at,
            supersede_reason=encode_misstatement_reason(proposal.reason),
        )

    # 8. Independent confirmation of an existing active claim.
    if kind == "independent_confirm":
        if not target_id:
            norm_new = _norm_ws(proposal.claim_text)
            matched = [
                str(_claim_attr(c, "claim_id", "") or "")
                for c in active_claims
                if _norm_ws(_claim_text(c)) == norm_new
            ]
            if len(matched) == 1:
                target_id = matched[0]
        if not target_id:
            return RevisionVerdict(
                allowed=True,
                outcome="preserve_conflict",
                reason_code="CONFLICT_PRESERVED",
                verified_quote=verified_quote,
                authorized=True,
                conflict_claim_ids=tuple(active_by_id.keys()),
                missing_disambiguation="confirmation_target_ambiguous",
            )
        return RevisionVerdict(
            allowed=True,
            outcome="append_support_source",
            reason_code="INDEPENDENT_CONFIRM_LINKED",
            verified_quote=verified_quote,
            authorized=True,
            target_claim_id=target_id,
            effective_at=eff_at,
        )

    # 9. Explicit effective change.
    if not target_id and len(active_claims) == 1:
        target_id = str(_claim_attr(active_claims[0], "claim_id", "") or "")
    return RevisionVerdict(
        allowed=True,
        outcome="create_effective_version",
        reason_code="EFFECTIVE_VERSION_VERIFIED",
        verified_quote=verified_quote,
        authorized=True,
        target_claim_id=target_id,
        effective_at=eff_at,
        supersede_reason=str(proposal.reason or ""),
    )


def invalidate_recall_caches(pg_or_pool: Any) -> dict[str, bool]:
    """Thread-safely clear pool-owner recall caches after a committed revision."""
    cleared = {"qa_snapshot": False, "topic_snapshot": False, "qa_keyword": False}
    if pg_or_pool is None:
        return cleared
    owners: list[Any] = []
    pool = getattr(pg_or_pool, "pool", None)
    for candidate in (pool, pg_or_pool, getattr(pool, "_pool", None)):
        if candidate is not None and candidate not in owners:
            owners.append(candidate)

    attr_map = (
        ("_prefetch_qa_snapshot_cache", "qa_snapshot"),
        ("_prefetch_topic_snapshot_cache", "topic_snapshot"),
        ("_prefetch_qa_keyword_cache", "qa_keyword"),
    )
    for owner in owners:
        lru = getattr(owner, "_prefetch_qa_snapshot_lru", None)
        if isinstance(lru, dict):
            lru_lock = getattr(owner, "_prefetch_qa_snapshot_lru_lock", None)
            if lru_lock is not None:
                with lru_lock:
                    slots = list(lru.values())
                    lru.clear()
            else:
                slots = list(lru.values())
                lru.clear()
            for slot in slots:
                if not isinstance(slot, dict):
                    continue
                slot_lock = slot.get("lock")
                in_flight = None
                if slot_lock is not None:
                    with slot_lock:
                        slot["version"] = None
                        slot["rows"] = None
                        slot["invalidation_epoch"] = int(slot.get("invalidation_epoch", 0)) + 1
                        in_flight = slot.get("in_flight")
                        if in_flight is not None:
                            slot["in_flight"] = None
                        if "term_cache" in slot:
                            slot["term_cache"] = {}
                        if "scope_key" in slot:
                            slot["scope_key"] = None
                else:
                    slot["version"] = None
                    slot["rows"] = None
                    slot["invalidation_epoch"] = int(slot.get("invalidation_epoch", 0)) + 1
                    in_flight = slot.get("in_flight")
                    if in_flight is not None:
                        slot["in_flight"] = None
                    if "term_cache" in slot:
                        slot["term_cache"] = {}
                if in_flight is not None:
                    ev = getattr(in_flight, "event", None)
                    if ev is not None:
                        ev.set()
            cleared["qa_snapshot"] = True
        for attr, key in attr_map:
            cache = getattr(owner, attr, None)
            if not isinstance(cache, dict):
                continue
            lock = cache.get("lock")
            in_flight = None
            if lock is not None:
                with lock:
                    cache["version"] = None
                    cache["rows"] = None
                    cache["invalidation_epoch"] = int(cache.get("invalidation_epoch", 0)) + 1
                    in_flight = cache.get("in_flight")
                    if in_flight is not None:
                        cache["in_flight"] = None
                    if "scope_key" in cache:
                        cache["scope_key"] = None
                    if "params" in cache:
                        cache["params"] = None
            else:
                cache["version"] = None
                cache["rows"] = None
                cache["invalidation_epoch"] = int(cache.get("invalidation_epoch", 0)) + 1
                in_flight = cache.get("in_flight")
                if in_flight is not None:
                    cache["in_flight"] = None
            if in_flight is not None:
                ev = getattr(in_flight, "event", None)
                if ev is not None:
                    ev.set()
            cleared[key] = True
        if hasattr(owner, "_identity_block"):
            owner._identity_block = None
        if hasattr(owner, "_identity_block_mtime"):
            owner._identity_block_mtime = 0.0
        if hasattr(owner, "_situation_overview"):
            owner._situation_overview = None
        if hasattr(owner, "_situation_overview_mtime"):
            owner._situation_overview_mtime = 0.0
    return cleared


@dataclass(frozen=True)
class CheckpointInvalidations:
    """Invalidated topic, explicit memory, and canonical QA IDs for checkpoint filtering."""

    topic_ids: tuple[str, ...] = ()
    memory_ids: tuple[str, ...] = ()
    superseded_qa_ids: tuple[int, ...] = ()


def load_checkpoint_invalidations(
    pg: Any,
    *,
    deadline: Any = None,
) -> CheckpointInvalidations:
    """Load invalidated topics, archived/withdrawn explicit memories, and superseded QAs.

    Uses a single PG lease and fails open on storage errors while always
    propagating :class:`PrefetchDeadlineExceeded`.
    """
    bound = coerce_deadline(deadline)
    if bound is not None:
        bound.check(context="checkpoint invalidations")
    if pg is None:
        return CheckpointInvalidations()

    target = pg
    if bound is not None:
        from .pg_pool import PgPool

        if isinstance(target, PgPool):
            target = DeadlinePoolView(target, bound)
        elif not isinstance(target, DeadlinePoolView):
            target = bind_store_deadline(target, bound)

    inv_topics: set[str] = set()
    inv_memories: set[str] = set()
    superseded_qas: set[int] = set()
    try:
        with _lease_invalidation_conn(target) as conn:
            cur = conn.cursor()
            try:
                if callable(getattr(cur, "fetchone", None)):
                    cur.execute(
                        "SELECT to_regclass('public.explicit_memories'), "
                        "to_regclass('public.memory_relations'), "
                        "to_regclass('public.derived_memory_invalidations')"
                    )
                    reg = cur.fetchone()
                    if reg is not None and len(reg) >= 3:
                        has_mem, has_rel, has_dmi = bool(reg[0]), bool(reg[1]), bool(reg[2])
                    elif reg is not None and len(reg) == 1:
                        has_mem, has_rel, has_dmi = False, False, bool(reg[0])
                    else:
                        has_mem, has_rel, has_dmi = False, False, False

                    if has_mem:
                        cur.execute(
                            "SELECT memory_id FROM public.explicit_memories WHERE status = 'archived'"
                        )
                        for row in cur.fetchall() or ():
                            if row and row[0]:
                                clean = str(row[0]).strip()
                                if clean:
                                    inv_memories.add(clean)

                    if has_rel:
                        cur.execute(
                            "SELECT DISTINCT from_memory_id FROM public.memory_relations "
                            "WHERE relation_type IN ('supersedes', 'withdraws')"
                        )
                        for row in cur.fetchall() or ():
                            if row and row[0]:
                                clean = str(row[0]).strip()
                                if clean:
                                    inv_memories.add(clean)

                    if has_dmi:
                        sup = read_suppression_cursor(cur, DERIVED_KIND_TOPIC)
                        if not sup.degraded and sup.ids:
                            inv_topics.update(str(t).strip() for t in sup.ids if str(t).strip())
                        cur.execute(
                            "SELECT DISTINCT canonical_qa_id FROM public.derived_memory_invalidations "
                            "WHERE canonical_qa_id IS NOT NULL"
                        )
                        for row in cur.fetchall() or ():
                            if row and row[0] is not None:
                                try:
                                    qint = int(row[0])
                                except (TypeError, ValueError):
                                    continue
                                if qint > 0:
                                    superseded_qas.add(qint)
                else:
                    sup = read_suppression_cursor(cur, DERIVED_KIND_TOPIC)
                    if not sup.degraded and sup.ids:
                        inv_topics.update(str(t).strip() for t in sup.ids if str(t).strip())
            finally:
                close_cur = getattr(cur, "close", None)
                if callable(close_cur):
                    try:
                        close_cur()
                    except Exception:
                        pass
    except PrefetchDeadlineExceeded:
        raise
    except Exception as exc:
        from .reliability.redaction import format_safe_exception

        logger.debug("load_checkpoint_invalidations skipped: %s", format_safe_exception(exc))

    return CheckpointInvalidations(
        topic_ids=tuple(sorted(inv_topics)),
        memory_ids=tuple(sorted(inv_memories)),
        superseded_qa_ids=tuple(sorted(superseded_qas)),
    )


def _normalize_topic_id(raw_tid: Any) -> str:
    """Normalize ``topic_<id>``, ``topic:<id>``, or ``<id>`` to bare ``<id>``."""
    text = str(raw_tid or "").strip()
    if text.startswith("topic_"):
        text = text[len("topic_"):]
    elif text.startswith("topic:"):
        text = text[len("topic:"):]
    return text.strip()


def filter_stale_checkpoint(
    checkpoint: Mapping[str, Any] | Any,
    *,
    invalidated_topic_ids: Sequence[str] = (),
    invalidated_memory_ids: Sequence[str] = (),
    superseded_qa_ids: Sequence[int] = (),
) -> tuple[bool, list[str]]:
    """Return ``(is_stale, matched_refs)`` when a checkpoint cites invalidated artifacts."""
    if checkpoint is None:
        return False, []
    get_field = (
        (lambda k: checkpoint.get(k))
        if isinstance(checkpoint, Mapping)
        else (lambda k: getattr(checkpoint, k, None))
    )
    texts: list[str] = []
    for key in (
        "evidence_refs",
        "active_entities",
        "decisions",
        "completed_steps",
        "open_questions",
        "next_steps",
    ):
        vals = get_field(key) or ()
        if isinstance(vals, str):
            texts.append(vals)
        elif isinstance(vals, Sequence):
            texts.extend(str(v) for v in vals if v)
    for key in ("summary", "goal"):
        v = get_field(key)
        if v:
            texts.append(str(v))

    haystack = "\n".join(texts)
    if not haystack:
        return False, []

    matched: list[str] = []
    seen_topics: set[str] = set()
    for tid in invalidated_topic_ids or ():
        clean = _normalize_topic_id(tid)
        if not clean or clean in seen_topics:
            continue
        seen_topics.add(clean)
        escaped = re.escape(clean)
        if clean.isdigit():
            pattern = rf"(?<![A-Za-z0-9_])topic[_:]{escaped}(?![A-Za-z0-9_])"
        else:
            pattern = rf"(?<![A-Za-z0-9_])(?:topic[_:])?{escaped}(?![A-Za-z0-9_])"
        if re.search(pattern, haystack):
            matched.append(f"topic:{clean}")
    for mid in invalidated_memory_ids or ():
        clean = str(mid or "").strip()
        if clean and re.search(rf"(?<![A-Za-z0-9_]){re.escape(clean)}(?![A-Za-z0-9_])", haystack):
            matched.append(f"memory:{clean}")
    for qid in superseded_qa_ids or ():
        try:
            qint = int(qid)
        except (TypeError, ValueError):
            continue
        if qint > 0 and re.search(rf"(?:qa_{qint}|#{qint})\b", haystack):
            matched.append(f"qa:{qint}")
    return bool(matched), matched


def mixed_summary_fallback_units(
    pg: Any,
    *,
    affected_qa_ids: Sequence[int],
    reader: ReadContext | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Fetch verifiable raw QA rows when mixed Observer/Yin summaries cannot be repaired."""
    qids = sorted({int(q) for q in (affected_qa_ids or ()) if int(q) > 0})
    if not qids or pg is None:
        return []

    cm = None
    conn = None
    lease_fn = getattr(pg, "lease", None)
    if callable(lease_fn):
        cm = lease_fn(timeout=2.0)
        if hasattr(cm, "__enter__"):
            obj = cm.__enter__()
            conn = getattr(obj, "connection", obj)
        else:
            conn = getattr(cm, "connection", cm)
    elif callable(getattr(pg, "_connect", None)):
        conn = pg._connect()
    if conn is None:
        return []

    out: list[dict[str, Any]] = []
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('public.qa_pairs'), to_regclass('public.derived_memory_invalidations')")
            reg = cur.fetchone()
            if not reg or not reg[0]:
                return []
            has_inv = bool(reg[1])
            resolved = resolve_qa_scope_sql_filter(cur, reader, alias="q")
            if resolved.fail_closed:
                return []
            scope_sql, scope_params = (
                (resolved.sql, resolved.params) if resolved.sql else ("TRUE", ())
            )
            inv_sql = (
                "AND NOT EXISTS (SELECT 1 FROM public.derived_memory_invalidations d WHERE d.canonical_qa_id = q.id)"
                if has_inv
                else ""
            )
            cur.execute(
                f"""
                SELECT q.id, q.timestamp, q.question, q.answer, q.session_id
                  FROM public.qa_pairs q
                 WHERE q.id = ANY(%s)
                   AND q.answer IS NOT NULL
                   AND {scope_sql}
                   {inv_sql}
                 ORDER BY q.id ASC
                 LIMIT %s
                """,
                (qids, *scope_params, max(1, int(limit))),
            )
            for qid, qts, qq, qa_ans, qsess in cur.fetchall():
                out.append(
                    {
                        "source_id": f"qa_{qid}",
                        "qa_id": int(qid),
                        "timestamp": qts.isoformat() if hasattr(qts, "isoformat") else str(qts or ""),
                        "question": str(qq or ""),
                        "answer": str(qa_ans or ""),
                        "session_id": str(qsess or ""),
                    }
                )
    except Exception as exc:
        logger.debug("mixed_summary_fallback_units skipped: %s", exc)
        return []
    finally:
        if cm is not None:
            exit_fn = getattr(cm, "__exit__", None)
            if callable(exit_fn):
                exit_fn(None, None, None)
            elif hasattr(cm, "close"):
                cm.close()
    return out


def track_post_commit_revision(
    pg: Any,
    *,
    revision_id: str,
    memory_id: str | None = None,
    topic_id: str | None = None,
    affected_qa_ids: Sequence[int] = (),
    state_dir: str | Path | None = None,
    reader: ReadContext | None = None,
) -> dict[str, Any]:
    """Coordinate idempotent post-commit invalidation, cache reset, and fallback audit."""
    propagation_receipt: dict[str, Any] | None = None
    if pg is not None and memory_id:
        propagation_receipt = propagate_correction(pg, correction_id=revision_id)

    caches_cleared = invalidate_recall_caches(pg)

    suppressed: dict[str, list[str]] = {}
    if pg is not None:
        for kind in (DERIVED_KIND_TOPIC, DERIVED_KIND_OBSERVER_NOTE, DERIVED_KIND_YIN_PARAGRAPH):
            sup = read_suppression(pg, kind)
            suppressed[kind] = sorted(sup.ids) if not sup.degraded else []
    else:
        for kind in (DERIVED_KIND_TOPIC, DERIVED_KIND_OBSERVER_NOTE, DERIVED_KIND_YIN_PARAGRAPH):
            suppressed[kind] = []

    mixed_avoided: list[str] = []
    if suppressed.get(DERIVED_KIND_OBSERVER_NOTE):
        mixed_avoided.extend(f"observer_note:{i}" for i in suppressed[DERIVED_KIND_OBSERVER_NOTE])
    if suppressed.get(DERIVED_KIND_YIN_PARAGRAPH):
        mixed_avoided.extend(f"yin_paragraph:{i}" for i in suppressed[DERIVED_KIND_YIN_PARAGRAPH])

    fallback_units = mixed_summary_fallback_units(
        pg, affected_qa_ids=affected_qa_ids, reader=reader
    )

    derived_rebuild_requested = False
    inv_count = int(((propagation_receipt or {}).get("counts") or {}).get("invalidated", 0) or 0)
    if state_dir is not None and (inv_count > 0 or topic_id):
        try:
            from .derived_dependency import request_derived_rebuild

            request_derived_rebuild(
                Path(state_dir),
                reason=f"post_commit_revision:{revision_id}",
                topic_id=str(topic_id or ""),
            )
            derived_rebuild_requested = True
        except Exception as exc:
            logger.debug("request_derived_rebuild skipped: %s", exc)

    return {
        "revision_id": str(revision_id),
        "topic_id": str(topic_id or ""),
        "propagation": propagation_receipt,
        "caches_cleared": caches_cleared,
        "suppressed_ids": suppressed,
        "mixed_summary_avoided": mixed_avoided,
        "fallback_raw_qa_ids": [u["qa_id"] for u in fallback_units],
        "fallback_units": fallback_units,
        "derived_rebuild_requested": derived_rebuild_requested,
        "state_dir_checked": str(state_dir) if state_dir is not None else "",
    }
