# -*- coding: utf-8 -*-
"""v3core.topic_v2 — Codex-style two-phase structured topic consolidation & freshness guard.

Design goals (see docs/DESIGN-PHILOSOPHY.md):
  1. Zero HDBSCAN / zero brittle cosine clustering cutoffs (e.g. ``SEED_COSINE=0.65``).
     Routing uses scale-free vector Top-K candidate matching + optional lexical tie-break.
  2. Source-preserving: raw ``qa_pairs`` are never rewritten or deleted. Every structured
     claim carries explicit ``evidence_qa_ids``; superseded conclusions remain auditable in
     ``superseded_claims``.
  3. Two-phase write side (``TopicConsolidatorV2``):
       - Phase 1 (``distill_qa``): distills one raw QA into a structured delta note
         (``add`` / ``problem`` / ``evolve`` / ``correct`` / ``historical_note`` / ``skip``)
         against Top-K existing topic dossiers. Supports both real ``llm_gateway`` JSON
         mode and deterministic bilingual offline extraction (tests / zero-API CI).
       - Phase 2 (``apply_note``): mutates the target ``TopicDossier`` so
         ``current_claims`` ONLY holds active truths, obsolete claims move into
         ``superseded_claims``, ``last_evidence_qa_id`` watermark advances, and topic
         embeddings are recomputed from active state only.
  4. Read-side freshness & supersession guard (``apply_topic_v2_ranking_guard``):
       - Parses and strips ``<!-- topic_v2:... -->`` metadata before prompt injection.
       - Enforces LLM-established explicit relations ONLY (zero read-side keyword or
         bigram topic-overlap guessing):
           * On current-state queries, demotes ``qa`` hits in persisted ``superseded_qas``
             and Topic V2 dossiers whose ``active_qas`` were superseded by another dossier.
           * Preserves derived ``note``/``yin`` hits (fail-safe: whole multi-topic notes
             are never demoted merely from coarse ``source_qa_range`` intervals; they rely
             on UTC half-life decay until paragraph-level provenance lands).
           * Breaks non-superseded QA ties via recency without hiding unique old facts.
       - On retrospective ``why did we drop X`` queries, preserves raw historical QA
         evidence and suppresses recency decay.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .topic_evidence import LEGACY_PROFILE_PREFIX as _LEGACY_PROFILE_PREFIX

logger = logging.getLogger("v3core.topic_v2")


_TOPIC_V2_HEADER_RE = re.compile(r"^\s*<!--\s*topic_v2:(\{[^\n]*?\})\s*-->\s*\n?")

_HISTORICAL_QUERY_PATTERNS = (
    re.compile(r"(以前|早期|之前|当初|曾经|原来|早先).{0,16}(为什么|为何|怎么).{0,16}(放弃|淘汰|移除|下线|废除|替换|弃用)"),
    re.compile(r"(为什么|为何).{0,12}(下线|放弃|淘汰|移除|废除|弃用)"),
    re.compile(r"\bwhy\b.{0,28}\b(drop|dropped|remove|removed|replace|replaced|deprecate|deprecated|sunset|abandon|abandoned)\b", re.I),
    re.compile(r"\b(previously|originally|earlier|used to)\b.{0,24}\b(why|drop|dropped|remove|removed|replaced)\b", re.I),
)

_CURRENT_STATE_OVERRIDE_RE = re.compile(r"(现在采用|目前决定|当前确定|当前采用|现在用什么|currently use|right now)", re.I)

# General bilingual A -> B replacement / evolution patterns (used only when llm_fn is None).
_EVOLVE_ZH_RE = re.compile(
    r"(?:正式)?(?:废弃|放弃|淘汰|替换掉|移除|下线|停用)\s*(?P<old>[^，。,;\n]+?)\s*[，,]\s*"
    r"(?:全面)?(?:改为|改用|切换为|切换到|升级为|迁移至|迁移到|采用)\s*(?P<new>[^，。,;\n]+)"
)
_EVOLVE_EN_RE = re.compile(
    r"\b(?:replaced|switched\s+from|migrated\s+from|deprecated)\s+(?P<old>[^,.;\n]+?)\s+"
    r"(?:with|to|for|in\s+favor\s+of)\s+(?P<new>[^,.;\n]+)",
    re.I,
)

# General bilingual user-correction / prohibition patterns (used only when llm_fn is None).
_CORRECT_ZH_RE = re.compile(
    r"(?:明确纠正|纠正一下|更正|以后一律|从现在起)?[：:，,]?\s*(?:禁止|不要再用|取消|废止)\s*(?P<old>[^，。,;\n]+?)\s*[，,]\s*"
    r"(?P<new>(?:必须|一律|改用|改为|统一|严格遵守)[^。；;\n]+)"
)
_CORRECT_EN_RE = re.compile(
    r"\b(?:stop\s+using|do\s+not\s+use|don't\s+use|forbid|ban)\s+(?P<old>[^,.;\n]+?)[,;.]\s*"
    r"(?P<new>(?:must|always|use|switch\s+to|follow)[^.;\n]+)",
    re.I,
)

_UNSAFE_CORRECTION_RE = re.compile(
    r"[?？“”\x22]|假如|如果|假设|比如|是否|建议|举例|他说|她说|\b(?:if|suppose|example)\b", re.I,
)
_EVOLVE_HYPOTHETICAL_RE = re.compile(
    r"假如|如果|假设|比如|建议|举例|未采纳|试想|是否|能否|能不能|是不是|要不要|怎么样|"
    r"不采用|不要改|不改用|别改|不能改|没说|没有说|不是说|尚未|未决定|未切换|他说|她说|你说|"
    r"\b(?:if|suppose|suggest|suggested|maybe|perhaps|hypothetical|could|should|"
    r"consider|might|would|not|never|don.t)\b", re.I,
)
_EVOLVE_USER_AUTHORITY_RE = re.compile(
    r"改用|改为|切换(?:为|到)|迁移(?:至|到)|升级为|当前采用|现在采用|现已采用|"
    r"从现在起|从今天起|今后|已经采用|决定采用|一律|统一|明确纠正|更正|禁止|必须(?:使用|采用)|"
    r"\b(?:switch(?:ed|ing)?\s+to|migrat(?:e|ed|ing)\s+to|"
    r"use\s+\S+\s+(?:now|instead)|now\s+us(?:e|ing)|replace\s+.+?\s+with|"
    r"start(?:ing)?\s+using|stop\s+using|must\s+(?:use|follow)|"
    r"from\s+now\s+on|effective\s+immediately)\b", re.I,
)
_USER_SENTENCE_RE = re.compile(r".+?(?:[。！？!?]|\.(?=\s|$)|$)", re.M)

# General bilingual historical postmortem patterns.
_HIST_ZH_RE = re.compile(
    r"因为\s*(?P<old>[A-Za-z0-9_.-]+|\S+?)\s+(?P<reason>[^，。,;\n]+?)\s*[，,]\s*(?:因此|所以).{0,16}(?:下线|放弃|淘汰|移除|停用)"
)
_HIST_EN_RE = re.compile(
    r"\b(?:because|since)\s+(?P<old>[A-Za-z0-9_.-]+)\s+(?P<reason>[^,.;\n]+?)[,;]\s*(?:it\s+was\s+|we\s+)?(?:dropped|removed|retired|deprecated)",
    re.I,
)

_PROBLEM_HINT_RE = re.compile(
    r"(锁库|不持久化|误拦|空轮询|阻塞|漏拷|卡顿|超时|失败|问题|故障|缺陷|无法满足|bug|crash|deadlock|stall|fail)",
    re.I,
)

_ASCII_CODE_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+|[A-Za-z0-9_]{3,}")
_ZH_WORD_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

_TRIVIAL_NOISE_WORD = (
    r"(?:好的|收到|谢谢|感谢|明白(?:了)?|了解(?:了)?|嗯嗯?|哈哈+|哦哦?|行|没问题|ok|okay|thanks|thank you|thx|got it|cool|nice|hi|hello|你好)"
)
_TRIVIAL_NOISE_RE = re.compile(
    rf"^{_TRIVIAL_NOISE_WORD}(?:[!！。.,，~～\s]+{_TRIVIAL_NOISE_WORD})*[!！。.,，~～\s]*$",
    re.I,
)

_PHASE1_SYSTEM_PROMPT = (
    "你是长期记忆系统中的两阶段主题整理器（Phase 1）。\n"
    "给定一条新对话 QA 与向量检索得到的 Top-K 候选主题摘要（含 active_claims），请输出严格 JSON（不要 Markdown 代码块）：\n"
    "{\n"
    '  "action": "attach" | "create" | "skip",\n'
    '  "target_topic_id": "若 attach 填候选 topic_id，否则留空",\n'
    '  "topic_title": "简短主题名",\n'
    '  "update_type": "add" | "problem" | "evolve" | "correct" | "historical_note" | "skip",\n'
    '  "claim_text": "当前生效的简洁结论，仅写新状态，不要把已废弃旧方案写进来",\n'
    '  "replaces_claim_ids": ["correct 必填，evolve 优先填写被替代的候选 claim_id"],\n'
    '  "replaces_text": "若 update_type 为 evolve/correct/historical_note，填写被替代或已下线的旧方案标识",\n'
    '  "reason": "变更/替代/下线原因",\n'
    '  "user_evidence": "correct 必填（逐字引用 question 内用户明确纠正的原句，claim_text 须截取其中新结论原文）；evolve 引用 question 中确认变更的完整原句，claim_text 用该原句中的新结论；其他留空",\n'
    '  "effective_at": "可选 ISO-8601 时间戳；仅当对话明确给出具体生效日期或「从今天起/即日起/effective immediately」时填写，不确定必须留空",\n'
    '  "keywords": ["关键词1", "关键词2"]\n'
    "}\n"
    "规则：1) 发生 A->B 演进或纠正时必须标为 evolve/correct，优先填写 replaces_claim_ids 并填 replaces_text；\n"
    "2) 回溯历史下线原因时标为 historical_note，不得污染当前结论；\n"
    "3) 区分 question 用户原话和 answer 助手回复。助手猜测、建议、复述不构成用户确认，不能作为用户事实。\n"
    "用户纠正原有错误用 correct，必须 attach 并给出被更正的准确 claim_id 和 user_evidence。"
    "原事实曾经成立、后来变化用 evolve。条件、假设、反问、引用他人、未采纳的建议不得覆盖旧事实。\n"
    "4) 若当前 QA 只是零碎上下文或子模块代号、缺乏独立主题价值，优先 attach 到最相关的候选主题或 skip，避免拆出碎小主题；\n"
    '5) effective_at 严禁猜测或编造；无明确生效时间时必须留空 ""。'
    'action 为 skip 时，update_type 必须同样是 "skip"（其余字段留空或省略），不要填 add 等变更类型。\n'
)


def cosine_similarity(a: Sequence[float] | None, b: Sequence[float] | None) -> float:
    """Return cosine similarity in ``[-1, 1]`` (``0.0`` for empty/mismatched vectors)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return float(dot / (math.sqrt(na) * math.sqrt(nb)))


def _slugify_topic_id(title: str, qa_id: int) -> str:
    ascii_parts = re.findall(r"[a-z0-9]+", str(title or "").lower())
    stem = "_".join(ascii_parts[:4])[:28] or f"q{qa_id}"
    return f"tv2_{stem}_{qa_id}"


def _clean_clause(text: str) -> str:
    s = str(text or "").strip()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip("。.!！;；,，")
    s = re.sub(r"\s*(?:作为唯一当前方案|作为当前方案|作为最终方案)$", "", s).strip()
    return s


def _extract_tokens(text: str) -> set[str]:
    low = str(text or "").lower()
    tokens = {m.lower() for m in _ASCII_CODE_TOKEN_RE.findall(str(text or ""))}
    for run in _ZH_WORD_RUN_RE.findall(low):
        if len(run) <= 6:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return tokens


@dataclass
class TopicClaim:
    claim_id: str
    text: str
    kind: str = "fact"  # fact | user_fact | decision | rule | problem | legacy_seed
    evidence_qa_ids: list[int] = field(default_factory=list)
    updated_at: str = ""
    effective_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        out = {
            "claim_id": self.claim_id,
            "text": self.text,
            "kind": self.kind,
            "evidence_qa_ids": list(self.evidence_qa_ids),
            "updated_at": self.updated_at,
        }
        if self.effective_at:
            out["effective_at"] = self.effective_at
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TopicClaim":
        return cls(
            claim_id=str(data.get("claim_id") or ""),
            text=str(data.get("text") or ""),
            kind=str(data.get("kind") or "fact"),
            evidence_qa_ids=[int(x) for x in (data.get("evidence_qa_ids") or [])],
            updated_at=str(data.get("updated_at") or ""),
            effective_at=str(data.get("effective_at") or ""),
        )


def _matches_claim(claim: TopicClaim, incoming: str) -> bool:
    # The legacy seeder splits on 。 and drops that delimiter. Nothing else
    # (in particular no substring of a rule) establishes a match.
    text = claim.text.strip()
    return incoming == text or (
        claim.kind == "legacy_seed" and not text.endswith("。") and incoming == text + "。"
    )


@dataclass
class SupersededClaim:
    text: str
    replaced_by_claim_id: str = ""
    reason: str = ""
    superseded_at: str = ""
    evidence_qa_ids: list[int] = field(default_factory=list)
    claim_id: str = ""
    kind: str = "decision"
    effective_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "text": self.text,
            "replaced_by_claim_id": self.replaced_by_claim_id,
            "reason": self.reason,
            "superseded_at": self.superseded_at,
            "evidence_qa_ids": list(self.evidence_qa_ids),
            "kind": self.kind or "decision",
        }
        if self.claim_id:
            out["claim_id"] = self.claim_id
        if self.effective_at:
            out["effective_at"] = self.effective_at
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SupersededClaim":
        return cls(
            text=str(data.get("text") or ""),
            replaced_by_claim_id=str(data.get("replaced_by_claim_id") or ""),
            reason=str(data.get("reason") or ""),
            superseded_at=str(data.get("superseded_at") or ""),
            evidence_qa_ids=[int(x) for x in (data.get("evidence_qa_ids") or [])],
            claim_id=str(data.get("claim_id") or ""),
            kind=str(data.get("kind") or "decision"),
            effective_at=str(data.get("effective_at") or ""),
        )


@dataclass
class TopicDossier:
    topic_id: str
    title: str
    summary: str = ""
    current_claims: list[TopicClaim] = field(default_factory=list)
    superseded_claims: list[SupersededClaim] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    last_evidence_qa_id: int = 0
    last_evidence_at: str = ""
    status: str = "active"
    embed_model: str = ""
    embedding: list[float] | None = None
    scope: Any = None
    needs_candidate_projection_repair: bool = field(default=False, repr=False, compare=False)

    def authoritative_claims(self) -> list[TopicClaim]:
        """Pending alternatives are preserved for editing, not recalled as facts."""
        return [c for c in self.current_claims if c.kind != "candidate"]

    def authoritative_summary(self) -> str:
        if any(c.kind == "candidate" for c in self.current_claims):
            return "；".join(c.text for c in self.authoritative_claims()[-2:] if c.text)[:240]
        return self.summary

    def active_qa_ids(self) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        for c in self.authoritative_claims():
            for qid in c.evidence_qa_ids:
                iq = int(qid)
                if iq not in seen:
                    seen.add(iq)
                    out.append(iq)
        return sorted(out)

    def superseded_qa_ids(self) -> list[int]:
        active = set(self.active_qa_ids())
        out: set[int] = set()
        for s in self.superseded_claims:
            for qid in s.evidence_qa_ids:
                iq = int(qid)
                if iq not in active:
                    out.add(iq)
        return sorted(out)

    def embedding_text(self) -> str:
        """Text indexed for vector retrieval: ONLY active claims + title/summary/keywords."""
        parts = [self.title, self.authoritative_summary()]
        parts.extend(c.text for c in self.authoritative_claims() if c.text)
        if self.keywords:
            parts.append(" ".join(self.keywords))
        return "\n".join(p for p in parts if p)

    def render_current_body(self, include_header: bool = True) -> str:
        lines: list[str] = []
        for c in self.authoritative_claims():
            if not c.text:
                continue
            ev = ", ".join(f"qa_{q}" for q in c.evidence_qa_ids)
            if ev:
                lines.append(f"- 当前结论：{c.text} [证据: {ev}]")
            else:
                lines.append(f"- 当前结论：{c.text}")
        summary = self.authoritative_summary()
        if not lines and summary:
            lines.append(f"- 当前结论：{summary}")
        body = "\n".join(lines)
        if include_header:
            return f"{encode_topic_v2_header(self)}\n{body}" if body else encode_topic_v2_header(self)
        return body

    def render_history_block(self) -> str:
        lines: list[str] = []
        for s in self.superseded_claims:
            if not s.text and not s.reason:
                continue
            ev = ", ".join(f"qa_{q}" for q in s.evidence_qa_ids)
            suffix = f" [证据: {ev}]" if ev else ""
            why = f"（原因：{s.reason}）" if s.reason else ""
            lines.append(f"- 已废止：{s.text}{why}{suffix}")
        return "\n".join(lines)

    def to_topic_row(self, embed_fn: Callable[[str], list[float]] | None = None) -> dict[str, Any]:
        emb = self.embedding
        if emb is None and embed_fn is not None:
            emb = embed_fn(self.embedding_text())
            self.embedding = emb
        return {
            "topic_id": self.topic_id,
            "title": self.title,
            "summary": self.authoritative_summary(),
            "body": self.render_current_body(include_header=True),
            "keywords": list(self.keywords),
            "status": self.status,
            "embed_model": self.embed_model,
            "embedding": emb,
        }

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "topic_id": self.topic_id,
            "title": self.title,
            "summary": self.summary,
            "current_claims": [c.to_dict() for c in self.current_claims],
            "superseded_claims": [s.to_dict() for s in self.superseded_claims],
            "keywords": list(self.keywords),
            "last_evidence_qa_id": int(self.last_evidence_qa_id),
            "last_evidence_at": self.last_evidence_at,
            "status": self.status,
            "embed_model": self.embed_model,
            "embedding": list(self.embedding) if self.embedding is not None else None,
        }
        if self.scope is not None:
            if hasattr(self.scope, "to_provenance_dict"):
                out["scope"] = self.scope.to_provenance_dict()
            elif isinstance(self.scope, Mapping):
                out["scope"] = dict(self.scope)
            else:
                out["scope"] = str(self.scope)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TopicDossier":
        raw_emb = data.get("embedding")
        raw_scope = data.get("scope")
        parsed_scope: Any = None
        if raw_scope is not None:
            from .memory_scope import MemoryScope

            if isinstance(raw_scope, MemoryScope):
                parsed_scope = raw_scope
            elif isinstance(raw_scope, Mapping):
                parsed_scope = MemoryScope.from_mapping(raw_scope)
            elif isinstance(raw_scope, str) and raw_scope.strip():
                parsed_scope = MemoryScope(scope=raw_scope.strip())
        return cls(
            topic_id=str(data.get("topic_id") or ""),
            title=str(data.get("title") or ""),
            summary=str(data.get("summary") or ""),
            current_claims=[TopicClaim.from_dict(c) for c in (data.get("current_claims") or [])],
            superseded_claims=[SupersededClaim.from_dict(s) for s in (data.get("superseded_claims") or [])],
            keywords=[str(k) for k in (data.get("keywords") or [])],
            last_evidence_qa_id=int(data.get("last_evidence_qa_id") or 0),
            last_evidence_at=str(data.get("last_evidence_at") or ""),
            status=str(data.get("status") or "active"),
            embed_model=str(data.get("embed_model") or ""),
            embedding=[float(x) for x in raw_emb] if raw_emb is not None else None,
            scope=parsed_scope,
        )


@dataclass(frozen=True)
class Phase1Note:
    action: str  # attach | create | skip
    target_topic_id: str
    topic_title: str
    update_type: str  # add | problem | evolve | correct | historical_note | skip
    claim_text: str
    replaces_text: str
    reason: str
    keywords: list[str]
    evidence_qa_id: int
    timestamp: str
    replaces_claim_ids: tuple[str, ...] = ()
    effective_at: str = ""
    user_evidence: str = ""


_EFF_ISO_TS_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2}))\b"
)
_EFF_ZH_DATE_CUE_RE = re.compile(
    r"(?P<cue>自|从|于|将于|起自|生效(?:时间|日期)?[为：:]?)\s*(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})日?"
)
_EFF_EN_DATE_CUE_RE = re.compile(
    r"\b(?:effective(?:\s+(?:from|on|as\s+of))?|starting(?:\s+on)?|since|as\s+of|from)\s+(\d{4})-(\d{1,2})-(\d{1,2})\b",
    re.I,
)
_EFF_TRANSITION_VERB_RE = re.compile(
    r"(?:生效|启用|上线|切换|改为|改用|采用|废弃|迁移|定于|开始|发布|升级|停止|effective|switch|migrat|deprecat|adopt|launch|rollout|cutoff|start)",
    re.I,
)
_EFF_PARAM_PREFIX_RE = re.compile(
    r"(?:as_of|from_ts|to_ts|updated_at|created_at|timestamp|superseded_at|last_at|effective_at_count|scanned)\s*[:=]\s*['\"]?$",
    re.I,
)
_EFF_LOCAL_CUE_RE = re.compile(
    r"(?:生效|起实施|起启用|起采用|起切换|起改为|起改用|正式上线|正式启用|正式切换|改为|改用|采用|切换|启用|上线|实施|迁移|发布|废弃|停止|effective|starting|in\s+effect|switch|migrat|adopt|launch|rollout|deprecat)",
    re.I,
)
_EFF_STANDALONE_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_EFF_STANDALONE_ZH_DATE_RE = re.compile(r"(\d{4})年(\d{1,2})月(\d{1,2})日")
_EFF_NOW_ZH_RE = re.compile(
    r"(?:从今天起|从现在起|即日起|今日起|从此刻起|现已正式(?:切换|改为|改用|启用|上线|废弃)|(?:今天|现在)起(?:改用|改为|切换|启用|生效))"
)
_EFF_NOW_EN_RE = re.compile(
    r"\b(?:effective\s+immediately|starting\s+today|as\s+of\s+today|from\s+today\s+on(?:wards?)?|effective\s+now)\b",
    re.I,
)
_EFF_CODE_SPAN_RE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
_EFF_IDENTIFIER_RE = re.compile(
    r"[A-Za-z0-9]*_[A-Za-z0-9_]*|\bbasis\s*=\s*[\"']?[A-Za-z]+[\"']?",
    re.I,
)
_EFF_NEGATED_CUE_RE = re.compile(
    r"(?:尚未|并未|还未|仍未|没有|未能|未|没|不会|不再|无法|不)\s*(?:正式)?"
    r"(?:生效|启用|上线|切换|实施|采用|改用|改为|迁移|发布|废弃|停止)"
    r"|\b(?:not|never|no\s+longer|didn't|did\s+not|isn't|wasn't|is\s+not|was\s+not)\s+(?:yet\s+)?"
    r"(?:effective|in\s+effect|switch\w*|migrat\w*|adopt\w*|launch\w*|deprecat\w*)",
    re.I,
)


def _mask_non_effective_spans(src: str) -> str:
    """Blank (same length) code spans, identifiers and negated cues so they never ground effective_at."""
    out = src
    for pat in (_EFF_CODE_SPAN_RE, _EFF_IDENTIFIER_RE, _EFF_NEGATED_CUE_RE):
        out = pat.sub(lambda m: " " * len(m.group(0)), out)
    return out


def _has_non_effective_prefix(src: str, start_idx: int) -> bool:
    prefix = src[max(0, start_idx - 36) : start_idx]
    return bool(_EFF_PARAM_PREFIX_RE.search(prefix))


def _normalize_effective_at(
    raw: str,
    *,
    anchor_ts: str = "",
    now: datetime | None = None,
    allow_future: bool = False,
) -> str:
    """Normalize an explicit ISO-8601 or YYYY-MM-DD string; fail-closed on invalid/future."""
    s = str(raw or "").strip()
    if not s:
        return ""
    anchor_dt = _parse_iso_ts(anchor_ts)
    ref_now = now if isinstance(now, datetime) else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    else:
        ref_now = ref_now.astimezone(timezone.utc)
    upper_bound = (max(anchor_dt, ref_now) if anchor_dt is not None else ref_now) + timedelta(days=1)

    dt = _parse_iso_ts(s)
    if dt is not None and dt.tzinfo is not None:
        dt_utc = dt.astimezone(timezone.utc)
        if not allow_future and dt_utc > upper_bound:
            return ""
        return dt_utc.isoformat()
    m_date = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m_date:
        try:
            y, mo, d = int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3))
            if not (2000 <= y <= 2100):
                return ""
            tz = anchor_dt.tzinfo if (anchor_dt is not None and anchor_dt.tzinfo is not None) else timezone.utc
            dt_utc = datetime(y, mo, d, 0, 0, 0, tzinfo=tz).astimezone(timezone.utc)
            if not allow_future and dt_utc > upper_bound:
                return ""
            return dt_utc.isoformat()
        except ValueError:
            return ""
    return ""


def extract_explicit_effective_at(
    text: str,
    *,
    anchor_ts: str = "",
    now: datetime | None = None,
    allow_future: bool = False,
) -> str:
    """Extract verifiable ``effective_at`` ONLY from grounded local effective-time cues."""
    src = str(text or "").strip()
    if not src:
        return ""
    scan = _mask_non_effective_spans(src)
    anchor_dt = _parse_iso_ts(anchor_ts)
    tz = anchor_dt.tzinfo if (anchor_dt is not None and anchor_dt.tzinfo is not None) else timezone.utc
    ref_now = now if isinstance(now, datetime) else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    else:
        ref_now = ref_now.astimezone(timezone.utc)
    upper_bound = (max(anchor_dt, ref_now) if anchor_dt is not None else ref_now) + timedelta(days=1)

    def _accept_dt(dt: datetime | None) -> str:
        if dt is None:
            return ""
        dt_utc = dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        if not allow_future and dt_utc > upper_bound:
            return ""
        return dt_utc.isoformat()

    for m_iso in _EFF_ISO_TS_RE.finditer(scan):
        if _has_non_effective_prefix(src, m_iso.start()):
            continue
        ctx = scan[max(0, m_iso.start() - 24) : min(len(scan), m_iso.end() + 24)]
        if not _EFF_LOCAL_CUE_RE.search(ctx):
            continue
        norm = _normalize_effective_at(
            m_iso.group(1), anchor_ts=anchor_ts, now=ref_now, allow_future=allow_future
        )
        if norm:
            return norm

    for m_cue in _EFF_ZH_DATE_CUE_RE.finditer(scan):
        if _has_non_effective_prefix(src, m_cue.start()):
            continue
        cue_kw = str(m_cue.group("cue") or "")
        if not any(k in cue_kw for k in ("生效", "起自", "将于")):
            ctx = scan[max(0, m_cue.start() - 12) : min(len(scan), m_cue.end() + 24)]
            if not _EFF_LOCAL_CUE_RE.search(ctx):
                continue
        try:
            y, mo, d = int(m_cue.group(2)), int(m_cue.group(3)), int(m_cue.group(4))
            if 2000 <= y <= 2100:
                accepted = _accept_dt(datetime(y, mo, d, 0, 0, 0, tzinfo=tz))
                if accepted:
                    return accepted
        except ValueError:
            pass

    for m_cue in _EFF_EN_DATE_CUE_RE.finditer(scan):
        if _has_non_effective_prefix(src, m_cue.start()):
            continue
        try:
            y, mo, d = int(m_cue.group(1)), int(m_cue.group(2)), int(m_cue.group(3))
            if 2000 <= y <= 2100:
                accepted = _accept_dt(datetime(y, mo, d, 0, 0, 0, tzinfo=tz))
                if accepted:
                    return accepted
        except ValueError:
            pass

    for pat in (_EFF_STANDALONE_ISO_DATE_RE, _EFF_STANDALONE_ZH_DATE_RE):
        for m_sd in pat.finditer(scan):
            if _has_non_effective_prefix(src, m_sd.start()):
                continue
            ctx = scan[max(0, m_sd.start() - 24) : min(len(scan), m_sd.end() + 24)]
            if not _EFF_LOCAL_CUE_RE.search(ctx):
                continue
            try:
                y, mo, d = int(m_sd.group(1)), int(m_sd.group(2)), int(m_sd.group(3))
                if 2000 <= y <= 2100:
                    accepted = _accept_dt(datetime(y, mo, d, 0, 0, 0, tzinfo=tz))
                    if accepted:
                        return accepted
            except ValueError:
                pass

    if anchor_dt is not None and anchor_dt.tzinfo is not None:
        if _EFF_NOW_ZH_RE.search(scan) or _EFF_NOW_EN_RE.search(scan):
            accepted = _accept_dt(anchor_dt)
            if accepted:
                return accepted

    return ""


@dataclass(frozen=True)
class ConsolidationReport:
    processed_qas: int
    created_topics: int
    updated_topics: int
    superseded_claims: int
    skipped_qas: int
    max_qa_id: int
    failed_qa_ids: tuple[int, ...] = ()
    deterministic_failed_qa_ids: tuple[int, ...] = ()
    truncation_failed_qa_ids: tuple[int, ...] = ()


def encode_topic_v2_header(dossier: TopicDossier) -> str:
    """Encode compact freshness + explicit lineage metadata under ``TopicRecall``'s 500-char slice."""
    sup_all = dossier.superseded_qa_ids()[-32:]
    payload: dict[str, Any] = {
        "v": 2,
        "last_qa": int(dossier.last_evidence_qa_id),
        "last_at": str(dossier.last_evidence_at or "")[:32],
        "active_qas": dossier.active_qa_ids()[-8:],
        "superseded_qas": sup_all,
    }
    if any(c.kind == "candidate" for c in dossier.current_claims):
        payload["candidate_safe"] = True
    encoded = f"<!-- topic_v2:{json.dumps(payload, separators=(',', ':'), ensure_ascii=False)} -->"
    while len(encoded) > 460 and len(payload["superseded_qas"]) > 12:
        payload["superseded_qas"] = payload["superseded_qas"][-max(12, len(payload["superseded_qas"]) // 2):]
        encoded = f"<!-- topic_v2:{json.dumps(payload, separators=(',', ':'), ensure_ascii=False)} -->"
    return encoded


def parse_topic_v2_header(text: str) -> dict[str, Any] | None:
    """Parse ``<!-- topic_v2:{...} -->`` metadata prefix, or ``None`` for legacy topics."""
    if not text:
        return None
    m = _TOPIC_V2_HEADER_RE.match(str(text))
    if not m:
        return None
    try:
        data = json.loads(m.group(1))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return data


def strip_topic_v2_header(text: str) -> str:
    """Remove leading ``<!-- topic_v2:... -->`` comment before prompt rendering."""
    if not text:
        return ""
    return _TOPIC_V2_HEADER_RE.sub("", str(text), count=1).lstrip("\r\n")


def is_historical_trace_query(query: str) -> bool:
    """Detect retrospective 'why did we drop/replace X previously' queries."""
    q = str(query or "").strip()
    if not q:
        return False
    if _CURRENT_STATE_OVERRIDE_RE.search(q) and not any(
        w in q.lower() for w in ("以前为什么", "早期为什么", "之前为什么", "当初为什么", "why did")
    ):
        return False
    return any(pat.search(q) for pat in _HISTORICAL_QUERY_PATTERNS)


def route_candidate_topics(
    query_emb: Sequence[float] | None,
    dossiers: Sequence[TopicDossier],
    top_k: int = 5,
    *,
    query_text: str = "",
) -> list[tuple[float, TopicDossier]]:
    """Scale-free Top-K candidate routing (zero hardcoded cosine threshold)."""
    if not dossiers or top_k <= 0:
        return []
    q_toks = _extract_tokens(query_text) if query_text else set()
    q_codes = {m.lower() for m in _ASCII_CODE_TOKEN_RE.findall(str(query_text or ""))} if query_text else set()
    scored: list[tuple[float, TopicDossier]] = []
    for dossier in dossiers:
        if dossier.status != "active":
            continue
        sim = cosine_similarity(query_emb, dossier.embedding)
        d_text = dossier.embedding_text()
        d_hist = dossier.render_history_block()
        d_toks = _extract_tokens(d_text)
        # Small lexical & distinctive entity-code tie-break (useful for short bilingual CJK/code strings).
        lex_bonus = 0.0
        if q_toks and d_toks:
            overlap = len(q_toks & d_toks)
            lex_bonus += 0.08 * min(overlap, 4)
        if q_codes:
            d_codes = {
                m.lower()
                for m in _ASCII_CODE_TOKEN_RE.findall(f"{dossier.title}\n{d_text}\n{d_hist}")
            }
            code_overlap = len(q_codes & d_codes)
            if code_overlap:
                lex_bonus += 0.22 * min(code_overlap, 3)
        score = sim + lex_bonus
        scored.append((round(score, 6), dossier))
    scored.sort(key=lambda pair: (-pair[0], pair[1].topic_id))
    return scored[:top_k]


def save_dossiers(path: str | Path, dossiers: Sequence[TopicDossier]) -> None:
    """Persist structured topic dossiers atomically as UTF-8 JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 2,
        "topics": [d.to_dict() for d in dossiers],
    }
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def load_dossiers(path: str | Path) -> list[TopicDossier]:
    """Load persisted topic dossiers from JSON (returns ``[]`` if missing)."""
    target = Path(path)
    if not target.is_file():
        return []
    raw = json.loads(target.read_text(encoding="utf-8"))
    items = raw.get("topics") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    return [TopicDossier.from_dict(item) for item in items if isinstance(item, dict)]


@dataclass
class GatewayLLMStats:
    """Secret-free invocation and token telemetry for gateway-backed Topic V2."""

    calls: int = 0
    succeeded: int = 0
    failed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_latency_s: float = 0.0
    adaptive_fallbacks: int = 0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": int(self.calls),
            "succeeded": int(self.succeeded),
            "failed": int(self.failed),
            "prompt_tokens": int(self.prompt_tokens),
            "completion_tokens": int(self.completion_tokens),
            "total_tokens": int(self.total_tokens),
            "total_latency_s": round(float(self.total_latency_s), 3),
            "adaptive_fallbacks": int(self.adaptive_fallbacks),
            "errors": list(self.errors[-10:]),
        }


#: Output budget for the Phase 1 distill call.
#:
#: Reasoning tokens are billed against this same budget on channels that think by
#: default, so an 800-token cap leaves too little room for the JSON body on long
#: answers: the reply comes back empty (reasoning ate the whole budget) or ends
#: mid-object, and the payload then fails JSON parsing.  Reasoning length is highly
#: variable — the same QA has been observed at 297 and at 2,520+ tokens — and a cap
#: that reasoning alone can exhaust is a truncation generator.  8,000 keeps a whole
#: reasoning phase plus the JSON body well inside one call, and an unused budget is
#: never billed.
_PHASE1_DEFAULT_MAX_TOKENS = 8000


def _cfg_value(cfg: Any, section: str, key: str) -> Any:
    """Read ``<section>.<key>`` from a mapping cfg or a config object cfg."""
    if cfg is None:
        return None
    sec = cfg.get(section) if isinstance(cfg, Mapping) else getattr(cfg, section, None)
    if isinstance(sec, Mapping):
        return sec.get(key)
    return getattr(sec, key, None) if sec is not None else None


def resolve_phase1_max_tokens(cfg: Any = None) -> int:
    """Resolve the Phase 1 output budget.

    Order: explicit ``topic_v2.llm_max_tokens`` -> ``_PHASE1_DEFAULT_MAX_TOKENS``.
    A value <= 0 or an unparsable value falls back to the default so a typo can
    never silently disable the budget.
    """
    raw = _cfg_value(cfg, "topic_v2", "llm_max_tokens")
    try:
        if raw is not None:
            val = int(raw)
            if val > 0:
                return val
    except (TypeError, ValueError):
        pass
    return _PHASE1_DEFAULT_MAX_TOKENS


_DEFAULT_BACKLOG_STALE_S = 900.0
_DEFAULT_WORKER_POLL_INTERVAL_S = 60.0


def _resolve_topic_v2_backlog_stale_s(cfg: Any = None) -> float:
    """Resolve backlog staleness threshold (seconds; <=0 disables stale degradation)."""
    raw_s = _cfg_value(cfg, "topic_v2", "backlog_stale_s")
    if raw_s is not None and not isinstance(raw_s, bool):
        try:
            return max(0.0, float(raw_s))
        except (TypeError, ValueError):
            pass
    raw_min = _cfg_value(cfg, "topic_v2", "backlog_stale_minutes")
    if raw_min is not None and not isinstance(raw_min, bool):
        try:
            return max(0.0, float(raw_min) * 60.0)
        except (TypeError, ValueError):
            pass
    return _DEFAULT_BACKLOG_STALE_S


def _resolve_topic_v2_worker_poll_interval_s(cfg: Any = None) -> float:
    """Resolve fallback worker poll interval (seconds; <=0 disables polling)."""
    raw = _cfg_value(cfg, "topic_v2", "worker_poll_interval_s")
    if raw is not None and not isinstance(raw, bool):
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            pass
    return _DEFAULT_WORKER_POLL_INTERVAL_S


def _coerce_utc_now(now: datetime | float | int | None = None) -> datetime:
    if isinstance(now, datetime):
        dt = now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    if isinstance(now, (int, float)) and not isinstance(now, bool):
        return datetime.fromtimestamp(float(now), tz=timezone.utc)
    return datetime.now(timezone.utc)


class GatewayLLMAdapter:
    """Callable wrapper around ``v3core.llm_gateway.invoke_simple`` with telemetry."""

    def __init__(
        self,
        llm_cfg: Mapping[str, Any],
        *,
        cfg: Any = None,
        max_tokens: int = _PHASE1_DEFAULT_MAX_TOKENS,
        temperature: float = 0.1,
        timeout: float = 60.0,
    ) -> None:
        self.llm_cfg = dict(llm_cfg)
        self.cfg = cfg if cfg is not None else self.llm_cfg.get("config")
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.stats = GatewayLLMStats()
        #: Diagnostic metadata for the most recent call (finish reason / usage /
        #: text size).  Never contains the response body, only sizes and counters.
        self.last_response_meta: dict[str, Any] = {}

    def __call__(self, messages: list[dict[str, str]]) -> str:
        from .llm_gateway import invoke_simple

        self.stats.calls += 1
        self.last_response_meta = {}
        res = invoke_simple(
            self.llm_cfg,
            messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            timeout=self.timeout,
            cfg=self.cfg,
        )
        self.stats.total_latency_s += float(getattr(res, "latency", 0.0) or 0.0)
        if getattr(res, "adaptive_fallback_used", False):
            self.stats.adaptive_fallbacks += 1
        usage = getattr(res, "usage", None) or {}
        if isinstance(usage, Mapping):
            pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            tt = int(usage.get("total_tokens") or (pt + ct))
            self.stats.prompt_tokens += pt
            self.stats.completion_tokens += ct
            self.stats.total_tokens += tt
        if not res.ok:
            self.stats.failed += 1
            err_msg = str(res.error or "topic_v2 llm call failed")[:180]
            self.stats.errors.append(err_msg)
            raise RuntimeError(err_msg)
        self.stats.succeeded += 1
        text = str(res.text or "")
        completion_tokens = 0
        reasoning_tokens = 0
        if isinstance(usage, Mapping):
            completion_tokens = int(
                usage.get("completion_tokens") or usage.get("output_tokens") or 0
            )
            for details_key in ("completion_tokens_details", "output_tokens_details"):
                details = usage.get(details_key)
                if isinstance(details, Mapping):
                    rt = int(details.get("reasoning_tokens") or 0)
                    if rt:
                        reasoning_tokens = rt
                        break
        self.last_response_meta = {
            "finish_reason": str(getattr(res, "finish_reason", "") or ""),
            "text_chars": len(text),
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "max_tokens": self.max_tokens,
        }
        return text


def _routing_input_char_limit(embed_cfg: Mapping[str, Any] | None) -> int:
    """Character budget for one routing/dossier embedding call.

    The provider answers an over-long input with a hard 400 that no retry can fix, and
    the topic worker turns that into a worker-level failure (five recovery cycles, then
    a pause).  Routing only needs the head of a long QA — the tail is what produced the
    failure — so oversized text is clamped to the model window instead of being sent
    whole.  ``max_input_tokens`` is a token budget; for CJK text one token is roughly one
    character, so the same number is a safe character ceiling.
    """
    cfg = embed_cfg or {}
    raw_max = cfg.get("max_input_tokens")
    try:
        if raw_max is None or isinstance(raw_max, bool):
            max_tokens = 8192
        else:
            max_tokens = int(raw_max)
            if max_tokens <= 0:
                max_tokens = 8192
    except (TypeError, ValueError):
        max_tokens = 8192
    raw_margin = cfg.get("chunk_safety_margin")
    try:
        if raw_margin is None or isinstance(raw_margin, bool):
            margin = 512
        else:
            margin = max(0, int(raw_margin))
    except (TypeError, ValueError):
        margin = 512
    return max(256, max_tokens - margin)


def make_routing_embed_fn(
    embed_cfg: Mapping[str, Any],
    call_fn: Callable[..., list[float]] | None = None,
) -> Callable[[str], list[float]]:
    """Build the ``embed_fn`` used for QA routing and topic dossier vectors.

    Clamps oversized text to the model window before calling the provider.  This embedding
    is used for QA routing and topic dossier vectors — never the stored QA source vector —
    so truncating the tail is safe, whereas a 400 here stops the whole consolidation worker.

    ``call_fn`` lets a host module pass its own ``call_embedding`` symbol instead of the
    one imported here, so hosts that expose it as a patchable module attribute keep
    working (the v3core runtime and its tests monkey-patch ``v3core.call_embedding``).
    """
    limit = _routing_input_char_limit(embed_cfg)

    def _embed(text: str) -> list[float]:
        raw = str(text or "")
        if len(raw) > limit:
            logger.debug(
                "topic_v2: routing embed clamped %d -> %d chars (model window)",
                len(raw),
                limit,
            )
            raw = raw[:limit]
        if call_fn is not None:
            return call_fn(raw, dict(embed_cfg), policy=_durable_write_policy()) or []
        from .embedding import call_embedding

        return call_embedding(raw, dict(embed_cfg), policy=_durable_write_policy()) or []

    return _embed


def _durable_write_policy():
    from .embedding import DURABLE_WRITE_EMBED_POLICY

    return DURABLE_WRITE_EMBED_POLICY


def make_gateway_llm_fn(
    cfg: Any = None,
    *,
    llm_cfg: Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.1,
    timeout: float = 60.0,
) -> GatewayLLMAdapter:
    """Build a telemetry-equipped ``llm_fn(messages) -> str`` backed by ``llm_gateway``.

    ``max_tokens=None`` (the default) resolves the Phase 1 output budget from
    ``topic_v2.llm_max_tokens`` and otherwise uses
    ``_PHASE1_DEFAULT_MAX_TOKENS``.  The budget must stay large enough for the
    JSON body *after* the model's reasoning phase; passing ``None`` explicitly
    is how call sites get the resolver instead of a hardcoded 800.
    """
    from .llm_gateway import resolve_simple_llm_cfg

    resolved = dict(llm_cfg) if llm_cfg is not None else resolve_simple_llm_cfg(cfg)
    if not resolved:
        raise RuntimeError("topic_v2: LLM configuration or API key is missing")
    if max_tokens is None:
        max_tokens = resolve_phase1_max_tokens(cfg)
    return GatewayLLMAdapter(
        resolved,
        cfg=cfg,
        max_tokens=max_tokens,
        temperature=temperature,
        timeout=timeout,
    )


def _format_iso_ts(raw: Any) -> str:
    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return str(raw or "")


_TRUNCATION_FINISH_REASONS = frozenset({"length", "incomplete", "max_tokens"})

_DETERMINISTIC_ERROR_CODES = frozenset({
    "invalid_api_key",
    "authentication_error",
    "permission_error",
    "invalid_request_error",
    "context_length_exceeded",
    "model_not_found",
    "unsupported_model",
    "content_filter",
})

_DETERMINISTIC_HTTP_STATUS_RE = re.compile(
    r"\b(?:http(?:/\d(?:\.\d)?)?\s+|status(?:[\s_]+code)?\s*[:=]?\s*)(?:400|401|403|404|422)\b"
    r"|\b(?:400\s+bad\s+request|401\s+unauthorized|403\s+forbidden)\b",
    re.IGNORECASE,
)

_DETERMINISTIC_ERROR_TOKENS = (
    "invalid api key",
    "invalid_api_key",
    "authentication failed",
    "authentication_error",
    "unauthorized",
    "content_filter",
    "content filter",
    "invalid_request_error",
    "context_length_exceeded",
    "model_not_found",
    "unsupported_model",
    # Missing/blank model (llm_gateway raises "config_error: 未配置模型") never
    # self-heals: retrying it only burns the worker's recovery budget before the
    # same pause, so classify it as deterministic and stop loudly on the first hit.
    "config_error",
)


def _is_deterministic_llm_error(exc: BaseException) -> bool:
    """Return True only for explicit auth/config/HTTP-4xx upstream LLM errors.

    Unknown SDK exceptions (including bare ValueError/JSONDecodeError from truncated
    responses, even if the message contains numbers like 'char 401') default to
    transient so valid user memories are never permanently skipped.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (400, 401, 403, 404, 422):
        return True
    err_code = str(getattr(exc, "code", "") or "").strip().lower()
    if err_code in _DETERMINISTIC_ERROR_CODES:
        return True
    msg = str(exc)
    if _DETERMINISTIC_HTTP_STATUS_RE.search(msg):
        return True
    msg_low = msg.lower()
    return any(tok in msg_low for tok in _DETERMINISTIC_ERROR_TOKENS)


def _is_deterministic_error(exc: BaseException) -> bool:
    """Return True for non-transient worker errors (internal TypeError/ImportError or LLM 4xx)."""
    if isinstance(exc, (TypeError, AttributeError, ImportError, PermissionError)):
        return True
    return _is_deterministic_llm_error(exc)


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    s = str(raw_text or "").strip()
    if not s:
        return None
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s)
        s = s.strip()
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _clip_for_log(raw: Any, limit: int = 120) -> str:
    """Collapse a model reply to a single short line for diagnostics.

    Bounded on purpose: the log needs the *shape* of the failure (empty, prose,
    half an object), not a copy of the answer text.
    """
    s = " ".join(str(raw or "").split())
    if len(s) <= limit:
        return s or "<empty>"
    return s[:limit] + f"...(+{len(s) - limit} chars)"


def _derive_topic_title(question: str, answer: str) -> str:
    q = str(question or "").strip()
    m = re.match(r"^(?:关于|对于|针对)\s*([^，。,？?\n]+)", q)
    if m and len(m.group(1).strip()) >= 2:
        return _clean_clause(m.group(1))[:40]
    m2 = re.search(r"[，,]\s*([^，。,？?\n]+?)(?:最新确认|现在|目前|当前|以后)", q)
    if m2 and len(m2.group(1).strip()) >= 2:
        return _clean_clause(m2.group(1))[:40]
    cleaned = re.sub(r"[？?！!。]+$", "", q)
    return (cleaned or str(answer or ""))[:40]


class TopicConsolidatorV2:
    """Codex-style two-phase topic consolidator (Phase 1 distill + Phase 2 merge/supersede)."""

    def __init__(
        self,
        *,
        embed_fn: Callable[[str], list[float]],
        llm_fn: Callable[[list[dict[str, str]]], str] | None = None,
        top_k_candidates: int = 5,
        embed_model: str = "",
        auto_effective_at: bool = False,
        actor: Any = None,
        target_scope: Any = None,
    ) -> None:
        self.embed_fn = embed_fn
        self.llm_fn = llm_fn
        self.top_k_candidates = max(int(top_k_candidates), 1)
        self.embed_model = str(embed_model or "").strip()
        self.auto_effective_at = bool(auto_effective_at)
        self.actor = actor
        self.target_scope = target_scope

    def seed_from_legacy_topics(self, legacy_topics: Sequence[Mapping[str, Any]]) -> list[TopicDossier]:
        """Convert legacy ``topics`` rows into initial ``TopicDossier`` instances.

        Preserves legacy vocabulary bridges (``summary`` / ``body`` / ``keywords``) at
        watermark ``last_evidence_qa_id=0`` so subsequent ``evolve`` / ``correct`` notes
        selectively supersede matching claims while preserving unrelated legacy facts.
        """
        dossiers: list[TopicDossier] = []
        for t in legacy_topics:
            tid = str(t.get("topic_id") or "")
            if not tid:
                continue
            title = str(t.get("title") or "")
            summary = str(t.get("summary") or "").strip()
            body = strip_topic_v2_header(str(t.get("body") or "")).strip()
            # Keep detailed body clauses alongside summary without dropping facts.
            combined_parts: list[str] = []
            if summary and summary not in body:
                combined_parts.append(summary)
            if body:
                combined_parts.append(body)
            raw_seed_text = "\n".join(combined_parts) or summary
            clauses: list[str] = []
            seen_clauses: set[str] = set()
            for part in re.split(r"[\n。；;]+", raw_seed_text):
                cleaned = re.sub(r"^\s*[-*•]\s*", "", part).strip()
                cleaned = re.sub(r"^当前结论[：:]\s*", "", cleaned).strip()
                cleaned = re.sub(r"\s*\[证据:[^\]]+\]\s*$", "", cleaned).strip()
                if len(cleaned) < 3:
                    continue
                low = cleaned.lower()
                if low not in seen_clauses:
                    seen_clauses.add(low)
                    clauses.append(cleaned)
            claims: list[TopicClaim] = []
            if clauses:
                for idx, clause in enumerate(clauses[:12], start=1):
                    cid = f"c_seed_{tid}" if idx == 1 and len(clauses) == 1 else f"c_seed_{tid}_{idx}"
                    claims.append(
                        TopicClaim(
                            claim_id=cid,
                            text=clause,
                            kind="legacy_seed",
                            evidence_qa_ids=[],
                        )
                    )
            elif raw_seed_text:
                claims.append(
                    TopicClaim(
                        claim_id=f"c_seed_{tid}",
                        text=raw_seed_text,
                        kind="legacy_seed",
                        evidence_qa_ids=[],
                    )
                )
            seed_summary = summary or (clauses[0][:240] if clauses else raw_seed_text[:240])
            raw_emb = t.get("embedding")
            emb = [float(x) for x in raw_emb] if raw_emb is not None else None
            dossier = TopicDossier(
                topic_id=tid,
                title=title,
                summary=seed_summary,
                current_claims=claims,
                superseded_claims=[],
                keywords=[str(k) for k in (t.get("keywords") or [])],
                last_evidence_qa_id=0,
                last_evidence_at="",
                status=str(t.get("status") or "active"),
                embed_model=str(t.get("embed_model") or ""),
                embedding=emb,
            )
            if dossier.embedding is None and self.embed_fn is not None:
                new_emb = self.embed_fn(dossier.embedding_text())
                if new_emb:
                    dossier.embedding = new_emb
                    if self.embed_model:
                        dossier.embed_model = self.embed_model
            dossiers.append(dossier)
        return dossiers

    def _pick_target_candidate(
        self,
        qa_text: str,
        candidates: list[tuple[float, TopicDossier]],
        *,
        replaces_text: str = "",
    ) -> TopicDossier | None:
        if not candidates:
            return None
        qa_codes = {m.lower() for m in _ASCII_CODE_TOKEN_RE.findall(qa_text)}
        rep_low = replaces_text.strip().lower()
        qa_low = qa_text.lower()

        best_score = -1.0
        best_dossier: TopicDossier | None = None
        for sim_score, dossier in candidates:
            d_all = f"{dossier.title}\n{dossier.embedding_text()}\n{dossier.render_history_block()}"
            d_low = d_all.lower()
            d_codes = {m.lower() for m in _ASCII_CODE_TOKEN_RE.findall(d_all)}

            strong_match = False
            if rep_low and rep_low in d_low:
                strong_match = True
            elif dossier.title and len(dossier.title) >= 4 and dossier.title.lower() in qa_low:
                strong_match = True
            elif qa_codes & d_codes:
                strong_match = True

            # Require either explicit entity/title grounding OR solid semantic alignment.
            if strong_match or sim_score >= 0.42:
                if sim_score > best_score:
                    best_score = sim_score
                    best_dossier = dossier
        return best_dossier

    def distill_qa(
        self,
        qa: Mapping[str, Any],
        dossiers: Sequence[TopicDossier],
    ) -> Phase1Note | None:
        """Phase 1: Distill one QA pair against Top-K candidate topic dossiers."""
        note, _failed = self._distill_qa_with_status(qa, dossiers)
        return note

    def _distill_qa_with_status(
        self,
        qa: Mapping[str, Any],
        dossiers: Sequence[TopicDossier],
    ) -> tuple[Phase1Note | None, bool]:
        """Distill one QA and return ``(note, failed)`` where ``failed=True`` blocks watermark advance."""
        qa_id = int(qa.get("id") or 0)
        question = str(qa.get("question") or "").strip()
        answer = str(qa.get("answer") or "").strip()
        ts = _format_iso_ts(qa.get("timestamp"))
        if not question and not answer:
            return None, False

        qa_text = f"{question}\n{answer}".strip()
        qa_emb = qa.get("embedding")
        if qa_emb is None:
            qa_emb = self.embed_fn(qa_text)
        candidates = route_candidate_topics(
            qa_emb, [d for d in dossiers if not d.topic_id.startswith(_LEGACY_PROFILE_PREFIX)],
            top_k=self.top_k_candidates, query_text=qa_text
        )

        if self.llm_fn is not None:
            note = self._distill_with_llm(qa_id, question, answer, ts, candidates)
            if note is None:
                return None, True
        else:
            note = self._distill_deterministic(qa_id, question, answer, ts, qa_text, candidates)

        # Keep the selected topic and operation. An acknowledgement or a
        # shortened summary can lose the exception in a verbatim restatement.
        # Only the complete user turn can identify a seed; Phase 2 still
        # rejects ambiguous matches and Yin verifies the canonical user event.
        if (
            note.action == "attach" and note.update_type in ("add", "problem")
            and note.claim_text
            and (_TRIVIAL_NOISE_RE.fullmatch(note.claim_text) or note.claim_text in question)
        ):
            target = next((d for _, d in candidates if d.topic_id == note.target_topic_id), None)
            matches = [c for c in target.authoritative_claims() if _matches_claim(c, question)] if target else []
            if any(c.kind == "legacy_seed" for c in matches):
                if len(matches) != 1:
                    return None, False
                # Use the seed spelling so the second ambiguity check also
                # sees ordinary claims without the trailing delimiter.
                effective = extract_explicit_effective_at(question, anchor_ts=ts) if self.auto_effective_at else ""
                note = replace(note, claim_text=matches[0].text, effective_at=effective)
        return note, False

    def _select_active_claims_for_prompt(
        self,
        dossier: TopicDossier,
        query_text: str,
        limit: int = 16,
    ) -> list[dict[str, str]]:
        claims = [c for c in dossier.authoritative_claims() if c.text]
        if len(claims) <= limit:
            return [{"claim_id": c.claim_id, "text": c.text} for c in claims]
        q_toks = _extract_tokens(query_text)
        scored: list[tuple[int, int, TopicClaim]] = []
        for idx, c in enumerate(claims):
            overlap = len(q_toks & _extract_tokens(c.text)) if q_toks else 0
            scored.append((overlap, idx, c))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        picked = sorted(scored[:limit], key=lambda item: item[1])
        return [{"claim_id": c.claim_id, "text": c.text} for _, _, c in picked]

    def _distill_with_llm(
        self,
        qa_id: int,
        question: str,
        answer: str,
        ts: str,
        candidates: list[tuple[float, TopicDossier]],
    ) -> Phase1Note | None:
        qa_text = f"{question}\n{answer}"
        cand_desc = [
            {
                "topic_id": d.topic_id,
                "title": d.title,
                "summary": d.authoritative_summary(),
                "active_claims": self._select_active_claims_for_prompt(d, qa_text, limit=16),
                "keywords": d.keywords[:8],
                "similarity": round(score, 4),
            }
            for score, d in candidates
        ]
        user_prompt = json.dumps(
            {
                "qa_id": qa_id,
                "timestamp": ts,
                "question": question,
                "answer": answer,
                "candidate_topics": cand_desc,
            },
            ensure_ascii=False,
        )
        self._last_llm_failure_kind = ""
        self._last_llm_failure_reason = ""
        try:
            raw = self.llm_fn(
                [
                    {"role": "system", "content": _PHASE1_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ]
            )
        except Exception as exc:
            self._last_llm_failure_kind = "deterministic" if _is_deterministic_llm_error(exc) else "transient"
            logger.warning("topic_v2: Phase 1 LLM call failed for qa_id=%s: %s", qa_id, str(exc)[:140])
            return None
        # Consecutive invalid model JSON/schema outputs use the same per-QA isolation
        # counter (max_qa_failures) so repeated malformed outputs cannot wedge the queue.
        data = _extract_json_object(raw)
        if not data:
            # A budget-truncated reply (reasoning consumed max_tokens, or nothing came
            # back at all) is a scale problem, not a content-deterministic one.  Classify
            # it transient so the QA is retried later instead of being dead-lettered
            # immediately, and always leave the diagnostics in the log — the silent form of
            # this failure is indistinguishable from "the model had nothing to say".
            meta = dict(getattr(self.llm_fn, "last_response_meta", None) or {})
            finish_reason = str(meta.get("finish_reason") or "")
            text_chars = int(meta.get("text_chars") or 0)
            # Only the gateway adapter can tell us *why* the reply was unusable.  Without
            # its metadata stay conservative (deterministic) rather than retrying an
            # unknown failure forever; with it, an exhausted budget is transient.
            reported_truncation = finish_reason.lower() in _TRUNCATION_FINISH_REASONS or (
                "text_chars" in meta and text_chars <= 0
            )
            self._last_llm_failure_kind = "transient" if reported_truncation else "deterministic"
            self._last_llm_failure_reason = "truncation" if reported_truncation else ""
            logger.warning(
                "topic_v2: Phase 1 output is not parseable JSON for qa_id=%s "
                "(raw_chars=%d finish_reason=%s completion_tokens=%s reasoning_tokens=%s "
                "max_tokens=%s classified=%s): %s",
                qa_id,
                len(str(raw or "")),
                finish_reason or "-",
                meta.get("completion_tokens", "-"),
                meta.get("reasoning_tokens", "-"),
                meta.get("max_tokens", "-"),
                self._last_llm_failure_kind,
                _clip_for_log(raw),
            )
            return None

        raw_action = data.get("action")
        if not isinstance(raw_action, str) or not raw_action.strip():
            self._last_llm_failure_kind = "deterministic"
            logger.warning("topic_v2: Phase 1 JSON missing explicit action for qa_id=%s", qa_id)
            return None
        action = raw_action.strip().lower()
        if action not in ("attach", "create", "skip"):
            self._last_llm_failure_kind = "deterministic"
            logger.warning("topic_v2: Phase 1 JSON invalid action=%r for qa_id=%s", raw_action, qa_id)
            return None

        raw_utype = data.get("update_type")
        if action == "skip":
            update_type = str(raw_utype or "skip").strip().lower() or "skip"
            if update_type != "skip":
                # action 是权威字段。模型（或旧版 schema 的枚举）常给 action=skip 同时带上
                # update_type=add 这类残留字段 —— 那是自相矛盾但不是"这次提炼失败"：按 skip
                # 消费掉即可。曾经把它判成 deterministic，导致正常的 skip 三次后永久死信
                # (qa 19756, 2026-12-03)。
                logger.info(
                    "topic_v2: action=skip with update_type=%r for qa_id=%s — 按 skip 消费",
                    raw_utype, qa_id,
                )
                update_type = "skip"
        else:
            if not isinstance(raw_utype, str) or not raw_utype.strip():
                self._last_llm_failure_kind = "deterministic"
                logger.warning("topic_v2: Phase 1 JSON missing explicit update_type for qa_id=%s", qa_id)
                return None
            update_type = raw_utype.strip().lower()
            if update_type not in ("add", "problem", "evolve", "correct", "historical_note"):
                self._last_llm_failure_kind = "deterministic"
                logger.warning("topic_v2: Phase 1 JSON invalid update_type=%r for qa_id=%s", raw_utype, qa_id)
                return None

        valid_ids = {d.topic_id for _, d in candidates}
        target_id = str(data.get("target_topic_id") or "").strip()
        if action != "attach":
            target_id = ""  # A model cannot assign IDs to new topics.
        if action == "attach" and target_id not in valid_ids:
            self._last_llm_failure_kind = "deterministic"
            logger.warning(
                "topic_v2: Phase 1 attach JSON has invalid target_topic_id=%r (valid=%s) for qa_id=%s",
                target_id,
                sorted(valid_ids),
                qa_id,
            )
            return None

        kws = [str(k).strip() for k in (data.get("keywords") or []) if str(k).strip()]
        raw_rep_ids = data.get("replaces_claim_ids")
        rep_ids = (
            tuple(str(cid).strip() for cid in raw_rep_ids if str(cid).strip())
            if isinstance(raw_rep_ids, (list, tuple))
            else ()
        )
        claim_text = _clean_clause(str(data.get("claim_text") or ""))
        replaces_text = _clean_clause(str(data.get("replaces_text") or ""))
        reason = _clean_clause(str(data.get("reason") or ""))

        if action != "skip":
            if update_type == "historical_note":
                if not (reason or claim_text):
                    self._last_llm_failure_kind = "deterministic"
                    logger.warning(
                        "topic_v2: Phase 1 historical_note missing reason/claim_text for qa_id=%s",
                        qa_id,
                    )
                    return None
            else:
                if not claim_text:
                    self._last_llm_failure_kind = "deterministic"
                    logger.warning(
                        "topic_v2: Phase 1 JSON missing non-empty claim_text for qa_id=%s (action=%s update_type=%s)",
                        qa_id,
                        action,
                        update_type,
                    )
                    return None
                if update_type == "evolve" and not (rep_ids or replaces_text):
                    self._last_llm_failure_kind = "deterministic"
                    logger.warning(
                        "topic_v2: Phase 1 %s JSON missing replaces_claim_ids/replaces_text for qa_id=%s",
                        update_type,
                        qa_id,
                    )
                    return None

        if update_type == "correct":
            # A generated answer is not authority to retire another claim.
            # Consume unsupported proposals without retrying a valid QA forever.
            quote = data.get("user_evidence")
            visible_ids = {
                c["claim_id"] for d in cand_desc if d["topic_id"] == target_id
                for c in d["active_claims"] if c["claim_id"]
            }
            if (not isinstance(quote, str) or len(quote.strip()) < 2 or quote.strip() not in question
                    or _UNSAFE_CORRECTION_RE.search(question)
                    or not claim_text or claim_text not in _clean_clause(quote)
                    or len(set(rep_ids)) != 1 or not set(rep_ids) <= visible_ids):
                logger.info("topic_v2: skipped ungrounded correction qa_id=%s", qa_id)
                return Phase1Note("skip", "", "", "skip", "", "", "", [], qa_id, ts)

        eff_at = ""
        if self.auto_effective_at and action != "skip":
            source_text = question if update_type in ("correct", "evolve") else f"{question}\n{answer}"
            grounded_eff = extract_explicit_effective_at(source_text, anchor_ts=ts)
            if not grounded_eff and claim_text and update_type != "correct":
                grounded_eff = extract_explicit_effective_at(claim_text, anchor_ts=ts)
            llm_eff = _normalize_effective_at(str(data.get("effective_at") or ""), anchor_ts=ts)
            if grounded_eff:
                eff_at = llm_eff if (llm_eff and llm_eff[:10] == grounded_eff[:10]) else grounded_eff

        raw_user_evidence = str(data.get("user_evidence") or "").strip()
        return Phase1Note(
            action=action,
            target_topic_id=target_id,
            topic_title=str(data.get("topic_title") or _derive_topic_title(question, answer)).strip(),
            update_type=update_type,
            claim_text=claim_text,
            replaces_text=replaces_text,
            reason=reason,
            keywords=kws,
            evidence_qa_id=qa_id,
            timestamp=ts,
            replaces_claim_ids=rep_ids,
            effective_at=eff_at,
            user_evidence=raw_user_evidence,
        )

    def _distill_deterministic(
        self,
        qa_id: int,
        question: str,
        answer: str,
        ts: str,
        qa_text: str,
        candidates: list[tuple[float, TopicDossier]],
    ) -> Phase1Note:
        title_hint = _derive_topic_title(question, answer)
        det_eff = (
            extract_explicit_effective_at(f"{question}\n{answer}", anchor_ts=ts)
            if self.auto_effective_at
            else ""
        )

        # 1. Explicit bilingual user correction / rule override (checked before evolve).
        m_corr = _CORRECT_ZH_RE.search(question) or _CORRECT_EN_RE.search(question)
        if (m_corr and _UNSAFE_CORRECTION_RE.search(question)) or (
            not m_corr and (_CORRECT_ZH_RE.search(answer) or _CORRECT_EN_RE.search(answer))
        ):
            return Phase1Note("skip", "", "", "skip", "", "", "unverified_correction", [], qa_id, ts)
        if m_corr:
            old_tok = _clean_clause(m_corr.group("old"))
            new_rule = _clean_clause(m_corr.group("new"))
            # Similarity alone cannot authorize a correction. A short name
            # shared by two subjects needs an explicit topic in the user turn.
            pattern = re.compile(
                r"(?<![a-zA-Z0-9_-])" + re.escape(old_tok) + r"(?![a-zA-Z0-9_-])", re.I,
            )
            matches = [
                (d, [c for c in d.authoritative_claims() if pattern.search(c.text)])
                for _, d in candidates
            ]
            matches = [(d, cs) for d, cs in matches if cs]
            named = [(d, cs) for d, cs in matches if d.title and d.title.casefold() in question.casefold()]
            if named:
                matches = named
            target, claims = matches[0] if matches else (None, [])
            if (not old_tok or len(matches) > 1 or any(not c.claim_id for c in claims)
                    or sum(c.kind not in ("problem", "legacy_seed") for c in claims) > 1):
                return Phase1Note("skip", "", "", "skip", "", "", "ambiguous_correction", [], qa_id, ts)
            new_codes = _ASCII_CODE_TOKEN_RE.findall(new_rule)
            prefix = target.title if target else "用户规则"
            return Phase1Note(
                action="attach" if target else "create",
                target_topic_id=target.topic_id if target else "",
                topic_title=prefix,
                update_type="correct",
                claim_text=f"{prefix}：{new_rule}",
                replaces_text=old_tok,
                reason=f"用户纠正：{new_rule}",
                replaces_claim_ids=tuple(c.claim_id for c in claims),
                keywords=new_codes,
                evidence_qa_id=qa_id,
                timestamp=ts,
                effective_at=extract_explicit_effective_at(question, anchor_ts=ts) if self.auto_effective_at else "",
                user_evidence=m_corr.group(0),
            )

        # 2. Explicit A -> B architecture/decision evolution.
        m_evo = _EVOLVE_ZH_RE.search(question) or _EVOLVE_EN_RE.search(question)
        if m_evo:
            old_tok = _clean_clause(m_evo.group("old"))
            new_tok = _clean_clause(m_evo.group("new"))
            target = self._pick_target_candidate(qa_text, candidates, replaces_text=old_tok)
            new_codes = _ASCII_CODE_TOKEN_RE.findall(new_tok)
            prefix = target.title if target else title_hint
            return Phase1Note(
                action="attach" if target else "create",
                target_topic_id=target.topic_id if target else "",
                topic_title=prefix,
                update_type="evolve",
                claim_text=f"{prefix} 当前采用 {new_tok}",
                replaces_text=old_tok,
                reason=f"方案演进为 {new_tok}",
                keywords=new_codes,
                evidence_qa_id=qa_id,
                timestamp=ts,
                effective_at=extract_explicit_effective_at(question, anchor_ts=ts) if self.auto_effective_at else "",
                user_evidence=m_evo.group(0),
            )
        if _EVOLVE_ZH_RE.search(answer) or _EVOLVE_EN_RE.search(answer):
            return Phase1Note("skip", "", "", "skip", "", "", "", [], qa_id, ts)

        # 3. Historical postmortem explaining why an obsolete module was retired.
        m_hist = _HIST_ZH_RE.search(answer) or _HIST_EN_RE.search(answer)
        if m_hist or ("当初为什么要" in question and _ASCII_CODE_TOKEN_RE.search(qa_text)):
            if m_hist:
                old_tok = _clean_clause(m_hist.group("old"))
                reason = _clean_clause(m_hist.group("reason"))
            else:
                codes = _ASCII_CODE_TOKEN_RE.findall(qa_text)
                old_tok = codes[0] if codes else title_hint
                reason = _clean_clause(answer)
            target = self._pick_target_candidate(qa_text, candidates, replaces_text=old_tok)
            return Phase1Note(
                action="attach" if target else "create",
                target_topic_id=target.topic_id if target else "",
                topic_title=target.title if target else title_hint,
                update_type="historical_note",
                claim_text="",
                replaces_text=old_tok,
                reason=reason,
                keywords=[],
                evidence_qa_id=qa_id,
                timestamp=ts,
                effective_at=det_eff,
            )

        # 4. Problem / limitation report on an existing approach (skip trivial chitchat/acks).
        target = self._pick_target_candidate(qa_text, candidates)
        clean_ans = _clean_clause(answer)
        codes = _ASCII_CODE_TOKEN_RE.findall(qa_text)
        update_type = "problem" if _PROBLEM_HINT_RE.search(qa_text) else "add"
        if (
            target is None
            and update_type == "add"
            and not codes
            and (
                _TRIVIAL_NOISE_RE.match(clean_ans)
                or (_TRIVIAL_NOISE_RE.match(_clean_clause(question)) and len(clean_ans) <= 24)
            )
        ):
            return Phase1Note(
                action="skip",
                target_topic_id="",
                topic_title="",
                update_type="skip",
                claim_text="",
                replaces_text="",
                reason="trivial_chitchat",
                keywords=[],
                evidence_qa_id=qa_id,
                timestamp=ts,
            )
        return Phase1Note(
            action="attach" if target else "create",
            target_topic_id=target.topic_id if target else "",
            topic_title=target.title if target else title_hint,
            update_type=update_type,
            claim_text=clean_ans,
            replaces_text="",
            reason="",
            keywords=codes[:4],
            evidence_qa_id=qa_id,
            timestamp=ts,
            effective_at=det_eff,
        )

    @staticmethod
    def _qa_is_import(qa: Mapping[str, Any]) -> bool:
        raw_flag = qa.get("is_import")
        if raw_flag is not None:
            return bool(raw_flag)
        prov = qa.get("provenance") if isinstance(qa.get("provenance"), Mapping) else {}
        if prov.get("is_import") is not None:
            return bool(prov.get("is_import"))
        src = str(qa.get("source") or prov.get("source") or "").strip().lower()
        src_id = str(qa.get("source_id") or prov.get("source_id") or "").strip().lower()
        return "import" in src or src_id.startswith("qa_import/")

    def _resolve_retiring_scopes(
        self,
        qa: Mapping[str, Any],
        target: TopicDossier,
        *,
        actor: Any = None,
        target_scope: Any = None,
    ) -> tuple[Any, Any, Any]:
        from .memory_scope import MemoryScope, ReadContext

        raw_qa_scope = qa.get("scope")
        if isinstance(raw_qa_scope, MemoryScope):
            utt_scope = raw_qa_scope
        else:
            utt_scope = MemoryScope.from_mapping(qa)

        resolved_target_scope: MemoryScope | None = None
        if isinstance(target_scope, MemoryScope):
            resolved_target_scope = target_scope
        elif isinstance(getattr(target, "target_scope", None), MemoryScope):
            resolved_target_scope = getattr(target, "target_scope")
        elif isinstance(getattr(target, "scope", None), MemoryScope):
            resolved_target_scope = getattr(target, "scope")
        else:
            t_scope_val = getattr(target, "scope", None)
            t_prov = getattr(target, "provenance", None)
            t_proj = str(getattr(target, "project_id", "") or "").strip()
            t_agent = str(getattr(target, "agent_id", "") or "").strip()
            t_host = str(getattr(target, "host", "") or "").strip()
            t_sess = str(getattr(target, "session_id", "") or "").strip()
            if (
                (isinstance(t_scope_val, str) and t_scope_val.strip())
                or isinstance(t_prov, Mapping)
                or t_proj
                or t_agent
                or t_sess
            ):
                resolved_target_scope = MemoryScope.from_mapping(
                    {
                        "scope": t_scope_val if isinstance(t_scope_val, str) else "",
                        "project_id": t_proj,
                        "agent_id": t_agent,
                        "host": t_host,
                        "session_id": t_sess,
                        "provenance": t_prov if isinstance(t_prov, Mapping) else {},
                    }
                )
            elif isinstance(qa.get("target_scope"), MemoryScope):
                resolved_target_scope = qa["target_scope"]
            elif isinstance(self.target_scope, MemoryScope):
                resolved_target_scope = self.target_scope
            else:
                resolved_target_scope = MemoryScope(scope="global")

        if isinstance(actor, ReadContext):
            resolved_actor = actor
        elif isinstance(qa.get("actor"), ReadContext):
            resolved_actor = qa["actor"]
        elif isinstance(self.actor, ReadContext):
            resolved_actor = self.actor
        elif utt_scope.project_id or utt_scope.agent_id or utt_scope.session_id:
            resolved_actor = ReadContext(
                agent_id=utt_scope.agent_id,
                project_id=utt_scope.project_id,
                session_id=utt_scope.session_id,
                host=utt_scope.host,
            )
        else:
            resolved_actor = None

        return utt_scope, resolved_target_scope, resolved_actor

    def _verify_retiring_note(
        self,
        note: Phase1Note,
        qa: dict[str, Any],
        target: TopicDossier,
        *,
        actor: Any = None,
        target_scope: Any = None,
    ) -> Any:
        """Verify an incoming retiring proposal (evolve/correct) via revision_guard."""
        from .revision_guard import (
            RevisionProposal,
            RevisionVerdict,
            SourceUtterance,
            _MISSTATEMENT_CUE_RE,
            _TENTATIVE_OR_EXCEPTION_RE,
            _norm_ws,
            verify_revision_proposal,
        )

        if note.update_type not in ("evolve", "correct"):
            return None

        question = str(qa.get("question") or "").strip()
        qid = int(qa.get("id") or note.evidence_qa_id or 0)
        ts = str(qa.get("timestamp") or note.timestamp or "")
        utt_scope, resolved_target_scope, resolved_actor = self._resolve_retiring_scopes(
            qa, target, actor=actor, target_scope=target_scope
        )
        is_import = self._qa_is_import(qa)
        utterances = [
            SourceUtterance(
                qa_id=qid,
                role="user",
                text=question,
                recorded_at=ts,
                scope=utt_scope,
                is_import=is_import,
            )
        ]
        active_claims = target.authoritative_claims()
        target_ids = tuple(dict.fromkeys(cid.strip() for cid in note.replaces_claim_ids if cid.strip()))
        claim = _norm_ws(note.claim_text)
        supplied = _norm_ws(note.user_evidence)
        quote = ""
        correction = note.update_type == "correct"
        question_norm = _norm_ws(question)
        for match in _USER_SENTENCE_RE.finditer(question):
            clause = match.group().strip()
            at = _norm_ws(clause)
            if not at or (supplied and supplied not in question_norm):
                continue
            # The user's statement, not the assistant's reply or model-generated
            # reason, decides whether this specific proposition is in force.
            if any(mark in clause for mark in ('?', '？', '“', '”', '"', '「', '」')):
                continue
            if _TENTATIVE_OR_EXCEPTION_RE.search(clause):
                # A permanent correction mentioning the old plan may be valid.
                # Prefixes that truly qualify the proposal remain disallowed.
                if not (correction and _MISSTATEMENT_CUE_RE.search(clause)):
                    continue
            if _EVOLVE_HYPOTHETICAL_RE.search(clause):
                continue
            if supplied and supplied not in at:
                continue
            proposed = claim and claim in at
            if not proposed and not self.llm_fn:
                # The built-in extractor may prepend the existing topic title.
                # Check its exact transformation against the matched user text.
                parser = (_CORRECT_ZH_RE, _CORRECT_EN_RE) if correction else (_EVOLVE_ZH_RE, _EVOLVE_EN_RE)
                det = next((m for pat in parser if (m := pat.search(clause))), None)
                if det:
                    new = _clean_clause(det.group("new"))
                    expected = f"{note.topic_title}：{new}" if correction else f"{note.topic_title} 当前采用 {new}"
                    proposed = claim == _norm_ws(expected)
            if not proposed:
                continue
            if not (
                _EVOLVE_USER_AUTHORITY_RE.search(clause) or _MISSTATEMENT_CUE_RE.search(clause)
            ):
                continue
            quote = clause
            correction = correction or bool(_MISSTATEMENT_CUE_RE.search(clause))
            break

        if not quote:
            return RevisionVerdict(
                allowed=False, outcome="reject", reason_code="USER_CHANGE_NOT_GROUNDED",
                verified_quote=False, authorized=False,
            )

        if not target_ids:
            old = _norm_ws(re.sub(r"[（(][^）)]*[）)]", "", note.replaces_text))
            if old:
                matches = [c for c in active_claims if c.claim_id and old in _norm_ws(c.text)]
                primary = [c for c in matches if c.kind != "problem"]
                target_ids = tuple(c.claim_id for c in (primary or matches))
        if not target_ids:
            return RevisionVerdict(
                allowed=True, outcome="preserve_conflict", reason_code="NO_VERIFIED_TARGET",
                verified_quote=True, authorized=True,
                missing_disambiguation="verified_change_requires_replacement_target",
            )
        return verify_revision_proposal(
            RevisionProposal(
                claim_text=note.claim_text,
                quote=quote,
                proposal_kind="misstatement_correction" if correction else "effective_change",
                expected_role="user",
                target_claim_ids=target_ids,
                effective_at=note.effective_at or None,
                reason=note.reason,
                actor=resolved_actor,
                target_scope=resolved_target_scope,
            ),
            utterances=utterances,
            active_claims=active_claims,
            superseded_claims=target.superseded_claims,
        )

    def apply_note(
        self,
        note: Phase1Note,
        dossiers: list[TopicDossier],
        *,
        allow_update_existing_qa: bool = False,
        proposal_verdict: Any = None,
    ) -> TopicDossier | None:
        """Phase 2: Merge delta note into dossiers, separating current vs superseded state."""
        if note.action == "skip" or note.update_type == "skip":
            return None

        # Also enforce this at the write boundary for replayed/staged notes.
        if note.target_topic_id.startswith(_LEGACY_PROFILE_PREFIX):
            return None
        target: TopicDossier | None = None
        if note.action == "attach" and note.target_topic_id:
            for d in dossiers:
                if d.topic_id == note.target_topic_id:
                    target = d
                    break

        if target is None:
            tid = note.target_topic_id or _slugify_topic_id(note.topic_title, note.evidence_qa_id)
            if tid.startswith(_LEGACY_PROFILE_PREFIX):
                return None
            while any(d.topic_id == tid for d in dossiers):
                tid = f"{tid}_n"
            target = TopicDossier(
                topic_id=tid,
                title=note.topic_title or f"主题 {note.evidence_qa_id}",
                keywords=[k for k in note.keywords if k],
            )
            dossiers.append(target)

        # Replay idempotency: if this QA was already materialized before a crash, do not duplicate claims.
        if not allow_update_existing_qa and note.evidence_qa_id > 0 and (
            any(note.evidence_qa_id in c.evidence_qa_ids for c in target.current_claims)
            or note.evidence_qa_id in target.superseded_qa_ids()
            or any(note.evidence_qa_id in s.evidence_qa_ids for s in target.superseded_claims)
        ):
            return target

        if proposal_verdict is not None:
            v_outcome = str(getattr(proposal_verdict, "outcome", "") or "")
            if v_outcome == "preserve_conflict":
                if (
                    note.update_type == "evolve"
                    and note.claim_text
                    and bool(getattr(proposal_verdict, "verified_quote", False))
                    and not any(c.text.strip() == note.claim_text.strip() for c in target.current_claims)
                ):
                    if note.evidence_qa_id > target.last_evidence_qa_id:
                        target.last_evidence_qa_id = note.evidence_qa_id
                    if note.timestamp:
                        target.last_evidence_at = note.timestamp
                    cand_cid = f"c_{note.evidence_qa_id}_{len(target.current_claims) + len(target.superseded_claims) + 1}"
                    target.current_claims.append(
                        TopicClaim(
                            claim_id=cand_cid,
                            text=note.claim_text,
                            kind="candidate",
                            evidence_qa_ids=[note.evidence_qa_id] if note.evidence_qa_id > 0 else [],
                            updated_at=note.timestamp,
                            effective_at=note.effective_at,
                        )
                    )
                return target
            if not getattr(proposal_verdict, "allowed", False) or v_outcome in (
                "reject", "keep_context_or_candidate", "link_existing_experience"
            ):
                return target
            if v_outcome == "append_support_source":
                v_tid = str(getattr(proposal_verdict, "target_claim_id", "") or "")
                for claim in target.current_claims:
                    if claim.claim_id == v_tid:
                        if note.evidence_qa_id > 0 and note.evidence_qa_id not in claim.evidence_qa_ids:
                            claim.evidence_qa_ids.append(note.evidence_qa_id)
                        claim.updated_at = note.timestamp or claim.updated_at
                        break
                return target
            if v_outcome in ("record_misstatement_correction", "create_effective_version"):
                v_tid = str(getattr(proposal_verdict, "target_claim_id", "") or "")
                inferred_aux_ids: tuple[str, ...] = ()
                if v_tid and not note.replaces_claim_ids and v_outcome == "create_effective_version":
                    old = _norm_for_replacement(note.replaces_text)
                    inferred_aux_ids = tuple(
                        c.claim_id for c in target.authoritative_claims()
                        if old and c.claim_id and c.claim_id != v_tid and c.kind == "problem"
                        and old in _norm_for_replacement(c.text)
                        and _is_strictly_newer(note, c)
                    )
                v_eff = getattr(proposal_verdict, "effective_at", None)
                v_reason = str(getattr(proposal_verdict, "supersede_reason", "") or note.reason)
                note = Phase1Note(
                    action=note.action,
                    target_topic_id=note.target_topic_id,
                    topic_title=note.topic_title,
                    update_type="correct" if v_outcome == "record_misstatement_correction" else "evolve",
                    claim_text=note.claim_text,
                    replaces_text=note.replaces_text,
                    reason=v_reason,
                    keywords=note.keywords,
                    evidence_qa_id=note.evidence_qa_id,
                    timestamp=note.timestamp,
                    replaces_claim_ids=(v_tid, *inferred_aux_ids) if v_tid else note.replaces_claim_ids,
                    effective_at=str(v_eff or ""),
                )

        if note.update_type in ("correct", "evolve") and note.replaces_claim_ids:
            # An old correction/evolution routed again after a late answer cannot
            # supersede a more recent rule, or recreate a retired claim.
            selected = [c for c in target.authoritative_claims() if c.claim_id in note.replaces_claim_ids]
            if len(selected) != len(set(note.replaces_claim_ids)):
                return None
            for claim in selected:
                if not _is_strictly_newer(note, claim):
                    return None

        if note.evidence_qa_id > target.last_evidence_qa_id:
            target.last_evidence_qa_id = note.evidence_qa_id
        if note.timestamp:
            target.last_evidence_at = note.timestamp

        if note.update_type in ("evolve", "correct"):
            new_cid = f"c_{note.evidence_qa_id}_{len(target.current_claims) + len(target.superseded_claims) + 1}"
            replaces_id_set = {cid.strip() for cid in note.replaces_claim_ids if cid.strip()}
            old_low = note.replaces_text.strip().lower()
            old_clean = re.sub(r"[（(][^）)]*[）)]", "", old_low).strip()
            old_codes = [c.lower() for c in _ASCII_CODE_TOKEN_RE.findall(note.replaces_text)]
            old_terms = [t for t in dict.fromkeys([old_low, old_clean, *old_codes]) if len(t) >= 2]
            matched_indices: set[int] = set()
            if replaces_id_set:
                # Strict ID-only replacement when LLM provided explicit replaces_claim_ids:
                # never fall through to text matching that could wipe sibling claims.
                for idx, claim in enumerate(target.current_claims):
                    if claim.claim_id and claim.claim_id in replaces_id_set:
                        matched_indices.add(idx)
            else:
                # Compatibility fallback (deterministic extractor / legacy LLM without IDs):
                # require unambiguous match on primary claims (fact/decision/rule) so a shared
                # term never wipes multiple distinct sibling claims.
                primary_matches: list[int] = []
                aux_matches: list[int] = []
                for idx, claim in enumerate(target.current_claims):
                    if claim.kind == "candidate":
                        continue
                    c_low = claim.text.lower()
                    if old_terms and any(term in c_low for term in old_terms):
                        if claim.kind in ("problem", "legacy_seed"):
                            aux_matches.append(idx)
                        else:
                            primary_matches.append(idx)
                if len(primary_matches) == 1:
                    matched_indices.add(primary_matches[0])
                    matched_indices.update(aux_matches)
                elif len(primary_matches) == 0:
                    if aux_matches:
                        matched_indices.update(aux_matches)
                    else:
                        # Unparsed pre-V2 legacy_seed blob inside this exact dossier.
                        for idx, claim in enumerate(target.current_claims):
                            if claim.kind == "legacy_seed":
                                matched_indices.add(idx)
                # When len(primary_matches) > 1, text matching is ambiguous: preserve sibling
                # claims rather than wiping them indiscriminately.
            kept_claims: list[TopicClaim] = []
            for idx, claim in enumerate(target.current_claims):
                if idx in matched_indices:
                    target.superseded_claims.append(
                        SupersededClaim(
                            text=claim.text,
                            replaced_by_claim_id=new_cid,
                            reason=note.reason or f"被 {note.claim_text} 替代",
                            superseded_at=note.timestamp,
                            evidence_qa_ids=list(claim.evidence_qa_ids),
                            claim_id=claim.claim_id,
                            kind=claim.kind or "decision",
                            effective_at=claim.effective_at,
                        )
                    )
                else:
                    kept_claims.append(claim)
            target.current_claims = kept_claims
            if note.claim_text:
                target.current_claims.append(
                    TopicClaim(
                        claim_id=new_cid,
                        text=note.claim_text,
                        kind="rule" if note.update_type == "correct" else "decision",
                        evidence_qa_ids=[note.evidence_qa_id],
                        updated_at=note.timestamp,
                        effective_at=note.effective_at,
                    )
                )
            # Prune obsolete identifier from keywords and add new clean keywords.
            if old_terms:
                target.keywords = [
                    kw for kw in target.keywords if not any(term == kw.lower() for term in old_terms)
                ]
            for kw in note.keywords:
                if kw and not any(term == kw.lower() for term in old_terms) and kw not in target.keywords:
                    target.keywords.append(kw)

        elif note.update_type == "historical_note":
            target.superseded_claims.append(
                SupersededClaim(
                    text=note.replaces_text or note.topic_title,
                    replaced_by_claim_id="",
                    reason=note.reason or note.claim_text,
                    superseded_at=note.timestamp,
                    evidence_qa_ids=[note.evidence_qa_id] if note.evidence_qa_id > 0 else [],
                    claim_id=f"hist_{note.evidence_qa_id}_{len(target.superseded_claims) + 1}",
                )
            )
            if not target.current_claims and note.topic_title:
                target.summary = target.summary or note.topic_title

        else:  # add | problem
            if note.claim_text:
                # A short phrase cannot support the conditions or negation
                # around it. Never attach to the first of several equal claims.
                incoming = note.claim_text.strip()
                matches = [c for c in target.authoritative_claims() if _matches_claim(c, incoming)]
                if len(matches) == 1:
                    c = matches[0]
                    if note.evidence_qa_id > 0 and note.evidence_qa_id not in c.evidence_qa_ids:
                        c.evidence_qa_ids.append(note.evidence_qa_id)
                        c.updated_at = note.timestamp or c.updated_at
                        if not c.effective_at and note.effective_at:
                            c.effective_at = note.effective_at
                elif not matches:
                    new_cid = f"c_{note.evidence_qa_id}_{len(target.current_claims) + len(target.superseded_claims) + 1}"
                    target.current_claims.append(
                        TopicClaim(
                            claim_id=new_cid,
                            text=note.claim_text,
                            kind="problem" if note.update_type == "problem" else "fact",
                            evidence_qa_ids=[note.evidence_qa_id] if note.evidence_qa_id > 0 else [],
                            updated_at=note.timestamp,
                            effective_at=note.effective_at,
                        )
                    )
            for kw in note.keywords:
                if kw and kw not in target.keywords:
                    target.keywords.append(kw)

        active_texts = [c.text for c in target.authoritative_claims() if c.text]
        if active_texts:
            target.summary = "；".join(active_texts[-2:])[:240]
        new_emb = self.embed_fn(target.embedding_text())
        if new_emb:
            target.embedding = new_emb
            if self.embed_model:
                target.embed_model = self.embed_model
        return target

    def consolidate_qa_stream(
        self,
        qa_pairs: Sequence[Mapping[str, Any]],
        existing_dossiers: Sequence[TopicDossier] | None = None,
        *,
        allow_update_existing_qa: bool = False,
        source_cursor: int | None = None,
    ) -> tuple[list[TopicDossier], ConsolidationReport]:
        """Consolidate QAs; an ID-keyset consumer must supply its starting cursor.

        Standalone/offline and explicit reprocessing batches retain event-time
        order. A fresh PG batch instead follows its source IDs: conversation
        timestamps may be backdated, and dossier evidence is not a queue receipt.
        The original timestamp is still passed unmodified to the distiller.
        """
        dossiers: list[TopicDossier] = [
            TopicDossier.from_dict(d.to_dict()) for d in (existing_dossiers or [])
        ]
        if source_cursor is not None:
            ordered = sorted(qa_pairs, key=lambda q: int(q["id"]))
            max_qa_id = source_cursor
        else:
            ordered = sorted(
                qa_pairs,
                key=lambda q: (_format_iso_ts(q.get("timestamp")), int(q.get("id") or 0)),
            )
            max_qa_id = max((d.last_evidence_qa_id for d in dossiers), default=0)
        initial_ids = {d.topic_id for d in dossiers}
        updated_ids: set[str] = set()
        superseded_before = sum(len(d.superseded_claims) for d in dossiers)
        skipped = 0
        processed = 0
        failed_qa_ids: list[int] = []
        deterministic_failed_qa_ids: list[int] = []
        truncation_failed_qa_ids: list[int] = []

        # A late assistant reply must not re-distill archived profile
        # evidence into a new general topic. Filter only exact source IDs.
        archived = {
            qid for d in dossiers if d.topic_id.startswith(_LEGACY_PROFILE_PREFIX)
            for claim in (*d.current_claims, *d.superseded_claims)
            for qid in claim.evidence_qa_ids if qid > 0
        }
        for qa in ordered:
            qid = int(qa.get("id") or 0)
            processed += 1
            if qid in archived:
                skipped += 1
                max_qa_id = max(max_qa_id, qid)
                continue
            note, failed = self._distill_qa_with_status(qa, dossiers)
            if failed:
                skipped += 1
                if qid > 0:
                    failed_qa_ids.append(qid)
                    if getattr(self, "_last_llm_failure_kind", "") == "deterministic":
                        deterministic_failed_qa_ids.append(qid)
                    elif getattr(self, "_last_llm_failure_reason", "") == "truncation":
                        truncation_failed_qa_ids.append(qid)
                # Stop at the first failure in this consumer's processing order.
                break
            if note is None or note.action == "skip" or note.update_type == "skip":
                skipped += 1
                if qid > max_qa_id:
                    max_qa_id = qid
                continue
            verdict = None
            if note.update_type in ("evolve", "correct") and note.action == "attach" and note.target_topic_id:
                target_dossier = next((d for d in dossiers if d.topic_id == note.target_topic_id), None)
                if target_dossier is not None:
                    verdict = self._verify_retiring_note(note, qa, target_dossier)
            touched = self.apply_note(
                note,
                dossiers,
                allow_update_existing_qa=allow_update_existing_qa,
                proposal_verdict=verdict,
            )
            if touched is None:
                skipped += 1
                if qid > max_qa_id:
                    max_qa_id = qid
                continue
            if qid > max_qa_id:
                max_qa_id = qid
            if touched.topic_id in initial_ids:
                updated_ids.add(touched.topic_id)

        created = len([d for d in dossiers if d.topic_id not in initial_ids])
        superseded_after = sum(len(d.superseded_claims) for d in dossiers)
        report = ConsolidationReport(
            processed_qas=processed,
            created_topics=created,
            updated_topics=len(updated_ids),
            superseded_claims=max(0, superseded_after - superseded_before),
            skipped_qas=skipped,
            max_qa_id=max_qa_id,
            failed_qa_ids=tuple(failed_qa_ids),
            deterministic_failed_qa_ids=tuple(deterministic_failed_qa_ids),
            truncation_failed_qa_ids=tuple(truncation_failed_qa_ids),
        )
        return dossiers, report


def _norm_for_replacement(text: str) -> str:
    return re.sub(r"[（(][^）)]*[）)]", "", text).strip().casefold()


def _is_strictly_newer(note: Phase1Note, claim: TopicClaim) -> bool:
    if claim.kind == "legacy_seed" and not claim.evidence_qa_ids:
        return note.evidence_qa_id > 0
    old_ts, incoming_ts = _parse_iso_ts(claim.updated_at), _parse_iso_ts(note.timestamp)
    return max(claim.evidence_qa_ids, default=0) < note.evidence_qa_id and (
        old_ts is None or (incoming_ts is not None and incoming_ts >= old_ts)
    )


def _parse_qa_id(source_id: str) -> int | None:
    sid = str(source_id or "")
    if not sid.startswith("qa_"):
        return None
    tail = sid[3:]
    if not tail.isdigit():
        return None
    return int(tail)


def _parse_iso_ts(raw: str) -> datetime | None:
    s = str(raw or "").strip()
    if not s:
        return None
    norm = s.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(norm)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _cap_demoted_score(raw_score: float, factor: float, min_fresh_score: float) -> float:
    scaled = float(raw_score) * float(factor)
    if min_fresh_score > 0.0:
        # Preserve monotonic order among demoted items while guaranteeing every demoted hit
        # sorts strictly below the lowest active/fresh evidence score (e.g. overriding +0.5 boosts).
        ceiling = min_fresh_score * 0.4 * (float(raw_score) / (float(raw_score) + 0.1)) if raw_score > 0 else 0.0
        return round(min(scaled, ceiling), 6)
    return round(scaled, 6)


def enforce_topic_v2_post_rerank_order(
    ranked: list[Any],
    *,
    demoted_sids: Sequence[str] | set[str],
    is_historical: bool = False,
) -> list[Any]:
    """Enforce Topic V2 demotion invariants after optional cross-encoder rerank.

    Preserves Rerank's relative ordering inside the active group and inside the
    demoted group, while ensuring demoted stale items never rank above active hits.
    """
    if is_historical or not demoted_sids or not ranked:
        return ranked
    demoted_set = set(demoted_sids)
    active_group = [h for h in ranked if str(getattr(h, "source_id", "") or "") not in demoted_set]
    demoted_group = [h for h in ranked if str(getattr(h, "source_id", "") or "") in demoted_set]
    if not demoted_group or not active_group:
        return ranked
    return active_group + demoted_group


def apply_topic_v2_ranking_guard(
    scored: list[Any],
    *,
    query: str,
    trace: Any = None,
    probe_fn: Callable[..., Any] | None = None,
    extra_superseded_qa_ids: Sequence[int] | set[int] | None = None,
) -> dict[str, Any]:
    """Enforce read-side freshness and explicit LLM-established supersession in ``scored``.

    Design invariant:
      - Topic membership and supersession are established by the LLM during consolidation
        and persisted as explicit QA IDs (``active_qas``, ``superseded_qas``).
      - Recall NEVER guesses topic membership via keyword/bigram overlap and NEVER demotes
        whole multi-topic Observation Notes or Yin paragraphs from coarse ``source_qa_range``
        intervals (fail-safe preservation; notes rely on UTC half-life decay until
        paragraph-level provenance lands).

    Mutates ``hit.content``, ``hit.content_preview`` (stripping internal ``topic_v2`` headers),
    and ``hit.rrf_score`` in place prior to final score sorting. Returns guard metadata
    including ``demoted_sids`` for downstream post-rerank enforcement.
    """
    is_hist = is_historical_trace_query(query)
    topic_meta: dict[str, dict[str, Any] | None] = {}
    qa_ids_seen: list[int] = []
    qa_timestamps: dict[str, datetime] = {}

    for hit in scored:
        kind = getattr(hit, "kind", "")
        sid = str(getattr(hit, "source_id", "") or "")
        raw_body = str(getattr(hit, "content", "") or getattr(hit, "content_preview", "") or "")
        if kind == "topic":
            meta = parse_topic_v2_header(raw_body)
            topic_meta[sid] = meta
            if meta is not None:
                clean_full = strip_topic_v2_header(raw_body)
                hit.content = clean_full
                hit.content_preview = clean_full[:500]
        elif kind == "qa":
            qid = _parse_qa_id(sid)
            dt = _parse_iso_ts(getattr(hit, "created_at", ""))
            if dt is not None:
                qa_timestamps[sid] = dt
            if qid is not None:
                qa_ids_seen.append(qid)

    max_qa_id = max(qa_ids_seen, default=0)
    latest_qa_ts = max(qa_timestamps.values(), default=None)
    earliest_qa_ts = min(qa_timestamps.values(), default=None)
    qa_span_days = (
        (latest_qa_ts - earliest_qa_ts).total_seconds() / 86400.0
        if (latest_qa_ts is not None and earliest_qa_ts is not None)
        else 0.0
    )

    hit_dt_by_sid = {
        str(getattr(hit, "source_id", "") or ""): _parse_iso_ts(getattr(hit, "created_at", ""))
        for hit in scored
        if getattr(hit, "kind", "") == "topic"
    }

    # Collect explicit LLM-confirmed supersession relations from Topic V2 headers + PG claims store.
    superseded_qa_ids: set[int] = set()
    if extra_superseded_qa_ids:
        for qid in extra_superseded_qa_ids:
            try:
                superseded_qa_ids.add(int(qid))
            except (TypeError, ValueError):
                pass
    superseded_qa_by_topic: dict[str, set[int]] = {}
    superseded_qa_ts: dict[int, datetime | None] = {}
    topic_active_qas: dict[str, set[int]] = {}

    for sid, meta in topic_meta.items():
        if meta is None or int(meta.get("v") or 0) != 2:
            continue
        t_dt = _parse_iso_ts(meta.get("last_at", "")) or hit_dt_by_sid.get(sid)
        act_set: set[int] = set()
        for qid in (meta.get("active_qas") or []):
            try:
                act_set.add(int(qid))
            except (TypeError, ValueError):
                pass
        topic_active_qas[sid] = act_set

        sup_set: set[int] = set()
        for qid in (meta.get("superseded_qas") or []):
            try:
                iq = int(qid)
            except (TypeError, ValueError):
                continue
            sup_set.add(iq)
            superseded_qa_ids.add(iq)
            prev_dt = superseded_qa_ts.get(iq)
            if t_dt is not None and (prev_dt is None or t_dt > prev_dt):
                superseded_qa_ts[iq] = t_dt
            elif iq not in superseded_qa_ts:
                superseded_qa_ts[iq] = None
        superseded_qa_by_topic[sid] = sup_set

    # A Topic V2 dossier is stale ONLY when another Topic V2 dossier explicitly superseded
    # one of its active evidence QAs. Never demote any Topic V2 dossier via keyword guessing
    # or global max_qa_id.
    fresh_topic_sids: set[str] = set()
    stale_topic_sids: set[str] = set()
    for sid, meta in topic_meta.items():
        if meta is None or int(meta.get("v") or 0) != 2:
            continue
        act_set = topic_active_qas.get(sid, set())
        other_sup = set().union(
            *(s for other_sid, s in superseded_qa_by_topic.items() if other_sid != sid)
        ) if superseded_qa_by_topic else set()
        if act_set and (act_set & other_sup):
            stale_topic_sids.add(sid)
        else:
            fresh_topic_sids.add(sid)

    # Schema-version precedence (zero keyword guessing): when structured Topic V2 dossiers
    # are present, unmigrated pre-V2 legacy topic rows (meta is None) yield rank to them.
    if fresh_topic_sids:
        for sid, meta in topic_meta.items():
            if meta is None:
                stale_topic_sids.add(sid)

    # First, adjust non-demoted QA recency tie-breaks on current-state queries (pure timestamp recency).
    # Relaxed from 3.0d to 1h (1/24 day) so sub-72h knowledge updates receive proportional recency tie-breaking.
    _min_qa_span_days = 1.0 / 24.0
    qa_recency_adjusted = 0
    if not is_hist and len(qa_timestamps) >= 2 and qa_span_days >= _min_qa_span_days and latest_qa_ts is not None:
        decay_tau = 14.0 if qa_span_days >= 3.0 else max(qa_span_days, 0.25)
        for hit in scored:
            if getattr(hit, "kind", "") != "qa":
                continue
            sid = str(getattr(hit, "source_id", "") or "")
            if sid not in qa_timestamps:
                continue
            qid = _parse_qa_id(sid)
            if qid is not None and qid in superseded_qa_ids:
                continue
            age_delta_days = max(0.0, (latest_qa_ts - qa_timestamps[sid]).total_seconds() / 86400.0)
            factor = 0.70 + 0.30 * math.exp(-age_delta_days / decay_tau)
            if factor < 0.9999:
                hit.rrf_score = round(float(hit.rrf_score) * factor, 6)
                qa_recency_adjusted += 1
                if probe_fn is not None and trace is not None:
                    probe_fn(trace, "score", sid, "temporal", hit.rrf_score, operation="topic_v2_qa_recency")

    # Compute the lowest score among fresh active candidates so every explicitly demoted hit sorts below it.
    fresh_active_scores: list[float] = []
    fresh_window_s = 86400.0 if qa_span_days >= 3.0 else min(86400.0, max(3600.0, qa_span_days * 86400.0 * 0.5))
    for hit in scored:
        kind = getattr(hit, "kind", "")
        sid = str(getattr(hit, "source_id", "") or "")
        if kind == "topic" and sid in fresh_topic_sids and not is_hist:
            fresh_active_scores.append(float(hit.rrf_score))
        elif kind == "qa":
            qid = _parse_qa_id(sid)
            if qid is not None and qid in superseded_qa_ids:
                continue
            if not is_hist and len(qa_timestamps) >= 2 and qa_span_days >= _min_qa_span_days and latest_qa_ts is not None:
                dt = qa_timestamps.get(sid)
                if dt is not None and (latest_qa_ts - dt).total_seconds() <= fresh_window_s:
                    fresh_active_scores.append(float(hit.rrf_score))
            elif is_hist or len(qa_timestamps) < 2 or qa_span_days < _min_qa_span_days:
                fresh_active_scores.append(float(hit.rrf_score))
        elif not is_hist and kind not in ("topic", "qa"):
            score_val = float(getattr(hit, "rrf_score", 0.0) or 0.0)
            if score_val > 0.0:
                fresh_active_scores.append(score_val)
    min_fresh_score = min(fresh_active_scores, default=0.0)

    demoted_topics = 0
    demoted_superseded_qas = 0
    demoted_derived = 0
    demoted_sids: set[str] = set()

    for hit in scored:
        kind = getattr(hit, "kind", "")
        sid = str(getattr(hit, "source_id", "") or "")
        if kind == "topic" and sid in stale_topic_sids and not is_hist:
            hit.rrf_score = _cap_demoted_score(float(hit.rrf_score), 0.25, min_fresh_score)
            demoted_topics += 1
            demoted_sids.add(sid)
            if probe_fn is not None and trace is not None:
                probe_fn(trace, "score", sid, "temporal", hit.rrf_score, operation="topic_v2_freshness_guard")
        elif kind == "qa" and not is_hist:
            qid = _parse_qa_id(sid)
            if qid is not None and qid in superseded_qa_ids:
                hit.rrf_score = _cap_demoted_score(float(hit.rrf_score), 0.20, min_fresh_score)
                demoted_superseded_qas += 1
                demoted_sids.add(sid)
                if probe_fn is not None and trace is not None:
                    probe_fn(trace, "score", sid, "temporal", hit.rrf_score, operation="topic_v2_freshness_guard")
        # Derived multi-topic Observation Notes & Yin paragraphs are fail-safe preserved here:
        # coarse source_qa_range intervals cannot prove an entire multi-topic note is stale.

    return {
        "is_historical": is_hist,
        "max_qa_id": max_qa_id,
        "fresh_topics": len(fresh_topic_sids),
        "demoted_topics": demoted_topics,
        "demoted_superseded_qas": demoted_superseded_qas,
        "demoted_derived": demoted_derived,
        "qa_recency_adjusted": qa_recency_adjusted,
        "demoted_sids": sorted(demoted_sids),
    }


@contextlib.contextmanager
def _pg_conn_ctx(pg: Any):
    """Use the session holding our writer lock; otherwise take a normal lease."""
    from .memory_scope import _held_advisory_connection

    held = _held_advisory_connection(pg)
    if held is not None:
        yield held
        return
    if pg is None:
        yield None
        return
    lease_fn = getattr(pg, "lease", None)
    if callable(lease_fn):
        with pg.lease(timeout=10.0) as conn:
            yield getattr(conn, "connection", conn)
        return
    connect_fn = getattr(pg, "_connect", None)
    if callable(connect_fn):
        yield connect_fn()
        return
    if hasattr(pg, "cursor"):
        yield pg
        return
    yield None


def _parse_pg_emb(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return [float(x) for x in raw]
    s = str(raw).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            return [float(x) for x in json.loads(s)]
        except Exception:
            return None
    return None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


_STATE_DIR_LOCKS_GUARD = threading.Lock()
_STATE_DIR_LOCKS: dict[str, threading.Lock] = {}


def _get_state_dir_lock(state_dir: str | Path) -> threading.Lock:
    key = str(Path(state_dir).resolve())
    with _STATE_DIR_LOCKS_GUARD:
        lock = _STATE_DIR_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _STATE_DIR_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _state_dir_file_lock(
    state_dir: Path, timeout: float = 15.0, *, filename: str = ".topic_v2.lock",
):
    """Fail-closed advisory file lock serializing multi-process writers on the same state_dir."""
    lock_path = state_dir / filename
    state_dir.mkdir(parents=True, exist_ok=True)
    fh = open(lock_path, "a+b")
    locked = False
    try:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write(b"0")
            fh.flush()
        deadline = time.monotonic() + max(0.05, float(timeout))
        while True:
            try:
                try:
                    import fcntl  # type: ignore

                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except ImportError:
                    import msvcrt  # type: ignore

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
            except (BlockingIOError, PermissionError, OSError) as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"topic_v2: failed to acquire file lock {lock_path} within {timeout:.1f}s"
                    ) from exc
                time.sleep(0.02)
        yield
    finally:
        if locked:
            try:
                import fcntl  # type: ignore

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except ImportError:
                try:
                    import msvcrt  # type: ignore

                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                except Exception:
                    pass
            except Exception:
                pass
        try:
            fh.close()
        except Exception:
            pass


def _stable_claim_id(
    topic_id: str,
    existing_id: str,
    text: str,
    status: str,
    qa_ids: Sequence[int] = (),
) -> str:
    del qa_ids  # Identity must remain stable when additional supporting QA evidence arrives.
    cid = str(existing_id or "").strip()
    if cid:
        return cid
    digest = hashlib.sha1(
        f"{topic_id}|{status}|{_clean_clause(text)}".encode("utf-8")
    ).hexdigest()[:12]
    prefix = "sc" if status == "superseded" else "c"
    return f"{prefix}_{topic_id}_{digest}"


_WARNED_MISSING_PG_CLAIMS = False


def _warn_missing_pg_claims_once(context: str) -> None:
    """Emit one clear warning when Topic V2 relational PG tables are absent."""
    global _WARNED_MISSING_PG_CLAIMS
    if not _WARNED_MISSING_PG_CLAIMS:
        _WARNED_MISSING_PG_CLAIMS = True
        logger.warning(
            "topic_v2: PG relational tables (topic_claims / topic_claim_evidence / topic_v2_state) "
            "unavailable during %s; operating in degraded JSON/header fallback mode. "
            "Run schema bootstrap/upgrade (schema/topic_claims.sql) and verify health ST04.",
            context,
        )


class _TopicWriteBusy(RuntimeError):
    """Another writer owns this database's topic mutation session."""


@contextlib.contextmanager
def _topic_write_guard(pg: Any, state_dir: str | Path | None = None, *, skip_if_busy: bool = False):
    """Same lock order for all Topic V2 writers, including separate profiles."""
    from .memory_scope import pg_advisory_lock

    with contextlib.ExitStack() as stack:
        if state_dir is not None:
            root = Path(state_dir)
            stack.enter_context(_get_state_dir_lock(root))
            stack.enter_context(_state_dir_file_lock(root))
        acquired = stack.enter_context(pg_advisory_lock(pg, "v3core:topic_v2:consolidate", strict=True))
        if not acquired and not skip_if_busy:
            raise _TopicWriteBusy("pg_advisory_lock_busy: another topic writer is active; retry")
        yield acquired


def _has_pg_claims_tables(cur: Any, *, strict: bool = False) -> bool:
    """Missing both tables is legacy mode; a broken authority is not legacy."""
    from ._deadline import PrefetchDeadlineExceeded

    try:
        cur.execute(
            "SELECT to_regclass('public.topic_claims'), to_regclass('public.topic_claim_evidence')"
        )
        row = cur.fetchone()
        if strict and (row is None or len(row) != 2 or bool(row[0]) != bool(row[1])):
            raise RuntimeError("Incomplete Topic V2 claims/evidence schema; refusing to write")
        return bool(row and len(row) >= 2 and row[0] and row[1])
    except PrefetchDeadlineExceeded:
        raise
    except Exception:
        if strict:
            raise
        return False


def _has_pg_state_table(cur: Any) -> bool:
    """Return True when ``public.topic_v2_state`` exists."""
    try:
        cur.execute("SELECT to_regclass('public.topic_v2_state')")
        row = cur.fetchone()
        return bool(row and row[0])
    except Exception:
        return False


def _topic_claims_has_effective_at(cur: Any) -> bool:
    try:
        cur.execute(
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = 'topic_claims' "
            "AND column_name = 'effective_at'"
        )
        row = cur.fetchone()
        return bool(row and row[0])
    except Exception:
        return False


def _topic_claims_has_recording_clocks(cur: Any) -> bool:
    # An un-upgraded schema remains usable; an unavailable historical end is
    # unknown, never a reason to substitute an evidence/event timestamp.
    cur.execute(
        "SELECT 1 FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = 'topic_claims' "
        "AND column_name = 'recorded_superseded_at'"
    )
    row = cur.fetchone()
    return bool(row and row[0])


def _claim_clock_iso(value: Any) -> str:
    # Adjacent transactions (and declared transitions) can share a second.
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return str(value or "")


def _sync_dossiers_to_pg_claims(cur: Any, dossiers: Sequence[TopicDossier]) -> int:
    """Transactionally upsert ``topic_claims`` and ``topic_claim_evidence`` for ``dossiers``."""
    has_eff = _topic_claims_has_effective_at(cur)
    has_end = has_eff and _topic_claims_has_recording_clocks(cur)
    # NOW() is the transaction clock, shared with the successor's created_at.
    # Replaying a superseded projection must never stamp it with today's time;
    # a historical loser with no receipt must retain its unknown end.
    payload_col = ", recorded_payload_at" if has_end else ""
    payload_value = ", NOW()" if has_end else ""
    # Repeated projection writes preserve the receipt. If a payload is changed
    # in-place instead of by creating a successor, do not show that later
    # payload to an earlier knowledge-cutoff read.
    payload_update = (
        ", recorded_payload_at = CASE WHEN "
        "(public.topic_claims.topic_id, public.topic_claims.claim_text, public.topic_claims.kind, "
        " public.topic_claims.effective_at) IS DISTINCT FROM "
        "(EXCLUDED.topic_id, EXCLUDED.claim_text, EXCLUDED.kind, "
        " COALESCE(EXCLUDED.effective_at, public.topic_claims.effective_at)) "
        "THEN NOW() ELSE public.topic_claims.recorded_payload_at END"
    ) if has_end else ""
    end_col = ", recorded_superseded_at" if has_end else ""
    end_value = ", NOW()" if has_end else ""
    end_update = (
        ", recorded_superseded_at = CASE WHEN public.topic_claims.status = 'active' "
        "THEN NOW() ELSE public.topic_claims.recorded_superseded_at END"
    ) if has_end else ""
    upserted_claims = 0
    for dossier in dossiers:
        tid = dossier.topic_id
        # Map every claim_id (active and superseded) -> evidence_qa_ids so same-batch
        # multi-hop A -> B -> C chains record explicit 'supersedes' audit links.
        all_ev_by_cid: dict[str, list[int]] = {}
        for claim in dossier.current_claims:
            cid = _stable_claim_id(tid, claim.claim_id, claim.text, "active", claim.evidence_qa_ids)
            if not claim.claim_id:
                claim.claim_id = cid
            all_ev_by_cid[cid] = [int(q) for q in claim.evidence_qa_ids if int(q) > 0]
            updated_dt = _parse_iso_ts(claim.updated_at) or _parse_iso_ts(dossier.last_evidence_at)
            if has_eff:
                eff_dt = _parse_iso_ts(claim.effective_at)
                cur.execute(
                    "INSERT INTO public.topic_claims "
                    "(claim_id, topic_id, claim_text, kind, status, replaced_by_claim_id, "
                    f" supersede_reason, updated_at, superseded_at, effective_at{payload_col}) "
                    f"VALUES (%s, %s, %s, %s, 'active', '', '', COALESCE(%s, NOW()), NULL, %s{payload_value}) "
                    "ON CONFLICT (claim_id) DO UPDATE SET "
                    "topic_id = EXCLUDED.topic_id, claim_text = EXCLUDED.claim_text, "
                    "kind = EXCLUDED.kind, status = 'active', replaced_by_claim_id = '', "
                    "supersede_reason = '', updated_at = EXCLUDED.updated_at, superseded_at = NULL, "
                    "effective_at = COALESCE(EXCLUDED.effective_at, public.topic_claims.effective_at)"
                    f"{payload_update}",
                    (cid, tid, claim.text, claim.kind or "fact", updated_dt, eff_dt),
                )
            else:
                cur.execute(
                    "INSERT INTO public.topic_claims "
                    "(claim_id, topic_id, claim_text, kind, status, replaced_by_claim_id, "
                    " supersede_reason, updated_at, superseded_at) "
                    "VALUES (%s, %s, %s, %s, 'active', '', '', COALESCE(%s, NOW()), NULL) "
                    "ON CONFLICT (claim_id) DO UPDATE SET "
                    "topic_id = EXCLUDED.topic_id, claim_text = EXCLUDED.claim_text, "
                    "kind = EXCLUDED.kind, status = 'active', replaced_by_claim_id = '', "
                    "supersede_reason = '', updated_at = EXCLUDED.updated_at, superseded_at = NULL",
                    (cid, tid, claim.text, claim.kind or "fact", updated_dt),
                )
            upserted_claims += 1
            for qid in all_ev_by_cid[cid]:
                cur.execute(
                    "INSERT INTO public.topic_claim_evidence (claim_id, topic_id, qa_id, relation) "
                    "VALUES (%s, %s, %s, 'supports') "
                    "ON CONFLICT (claim_id, qa_id, relation) DO NOTHING",
                    (cid, tid, qid),
                )

        for sup in dossier.superseded_claims:
            scid = _stable_claim_id(tid, sup.claim_id, sup.text, "superseded", sup.evidence_qa_ids)
            if not sup.claim_id:
                sup.claim_id = scid
            all_ev_by_cid.setdefault(
                scid, [int(q) for q in sup.evidence_qa_ids if int(q) > 0]
            )

        for sup in dossier.superseded_claims:
            scid = sup.claim_id
            sup_kind = str(getattr(sup, "kind", "") or "decision")
            sup_dt = _parse_iso_ts(sup.superseded_at) or _parse_iso_ts(dossier.last_evidence_at)
            if has_eff:
                sup_eff_dt = _parse_iso_ts(sup.effective_at)
                cur.execute(
                    "INSERT INTO public.topic_claims "
                    "(claim_id, topic_id, claim_text, kind, status, replaced_by_claim_id, "
                    f" supersede_reason, updated_at, superseded_at, effective_at{end_col}{payload_col}) "
                    f"VALUES (%s, %s, %s, %s, 'superseded', %s, %s, COALESCE(%s, NOW()), COALESCE(%s, NOW()), %s{end_value}{payload_value}) "
                    "ON CONFLICT (claim_id) DO UPDATE SET "
                    "topic_id = EXCLUDED.topic_id, claim_text = EXCLUDED.claim_text, "
                    "kind = EXCLUDED.kind, "
                    "status = 'superseded', replaced_by_claim_id = EXCLUDED.replaced_by_claim_id, "
                    "supersede_reason = EXCLUDED.supersede_reason, "
                    "updated_at = EXCLUDED.updated_at, superseded_at = EXCLUDED.superseded_at, "
                    "effective_at = COALESCE(EXCLUDED.effective_at, public.topic_claims.effective_at)"
                    f"{end_update}{payload_update}",
                    (scid, tid, sup.text, sup_kind, sup.replaced_by_claim_id or "", sup.reason or "", sup_dt, sup_dt, sup_eff_dt),
                )
            else:
                cur.execute(
                    "INSERT INTO public.topic_claims "
                    "(claim_id, topic_id, claim_text, kind, status, replaced_by_claim_id, "
                    " supersede_reason, updated_at, superseded_at) "
                    "VALUES (%s, %s, %s, %s, 'superseded', %s, %s, COALESCE(%s, NOW()), COALESCE(%s, NOW())) "
                    "ON CONFLICT (claim_id) DO UPDATE SET "
                    "topic_id = EXCLUDED.topic_id, claim_text = EXCLUDED.claim_text, "
                    "kind = EXCLUDED.kind, "
                    "status = 'superseded', replaced_by_claim_id = EXCLUDED.replaced_by_claim_id, "
                    "supersede_reason = EXCLUDED.supersede_reason, "
                    "updated_at = EXCLUDED.updated_at, superseded_at = EXCLUDED.superseded_at",
                    (scid, tid, sup.text, sup_kind, sup.replaced_by_claim_id or "", sup.reason or "", sup_dt, sup_dt),
                )
            upserted_claims += 1
            for qid in sup.evidence_qa_ids:
                iq = int(qid)
                if iq > 0:
                    cur.execute(
                        "INSERT INTO public.topic_claim_evidence (claim_id, topic_id, qa_id, relation) "
                        "VALUES (%s, %s, %s, 'supports') "
                        "ON CONFLICT (claim_id, qa_id, relation) DO NOTHING",
                        (scid, tid, iq),
                    )
            for rep_qid in all_ev_by_cid.get(sup.replaced_by_claim_id or "", []):
                cur.execute(
                    "INSERT INTO public.topic_claim_evidence (claim_id, topic_id, qa_id, relation) "
                    "VALUES (%s, %s, %s, 'supersedes') "
                    "ON CONFLICT (claim_id, qa_id, relation) DO NOTHING",
                    (scid, tid, rep_qid),
                )
    from .derived_invalidation import propagate_topic_claim_invalidations
    from .yin_revisions import record_changes

    record_changes(cur, [d.topic_id for d in dossiers])
    for d in dossiers:
        for sup in d.superseded_claims:
            if str(getattr(sup, "reason", "") or "").strip() == "compacted_duplicate":
                continue
            if not getattr(sup, "evidence_qa_ids", None):
                continue
            propagate_topic_claim_invalidations(
                cur,
                topic_id=d.topic_id,
                superseded_claim_id=sup.claim_id,
                evidence_qa_ids=sup.evidence_qa_ids,
                replacement_claim_id=sup.replaced_by_claim_id or "",
                reason=sup.reason or "",
            )
    return upserted_claims


def _load_writer_dossiers(
    cur: Any, conn: Any, path: Path, consolidator: TopicConsolidatorV2, *, has_pg_claims: bool,
) -> tuple[list[TopicDossier], set[str], str]:
    """Select ONE owner per topic under the DB writer guard.

    A legacy dossier is a migration input *only* for a matching active PG
    topic with no relational claims. Neither a deleted topic nor an older
    claim can reappear merely because another machine kept a JSON file.
    """
    mirror_status = "ok"
    try:
        local = load_dossiers(path)
    except (OSError, ValueError, TypeError):
        if not has_pg_claims:
            raise  # This may be the only structured copy on a pre-claims install.
        local = []
        mirror_status = "unreadable_mirror_preserved"

    if not has_pg_claims and local:
        return local, set(), mirror_status

    query = (
        "SELECT topic_id, title, COALESCE(summary, ''), COALESCE(body, ''), "
        "keywords, status, embedding"
    )
    try:
        cur.execute(query + ", COALESCE(embed_model, '') FROM topics WHERE status='active'")
    except Exception as exc:
        if getattr(exc, "pgcode", "") != "42703":  # undefined_column, old DB only
            raise
        if getattr(conn, "autocommit", None) is not True:
            conn.rollback()
        cur.execute(query + " FROM topics WHERE status='active'")
    rows = [
        dict(topic_id=r[0], title=r[1] or "", summary=r[2] or "", body=r[3] or "",
             keywords=list(r[4] or []), status=r[5] or "active",
             embedding=_parse_pg_emb(r[6]), embed_model=(r[7] or "") if len(r) > 7 else "")
        for r in cur.fetchall() or []
    ]
    if not has_pg_claims:
        return consolidator.seed_from_legacy_topics(rows), set(), mirror_status

    authoritative, legacy = _load_dossiers_from_pg_claims(cur, rows)
    if legacy and mirror_status == "unreadable_mirror_preserved":
        raise RuntimeError("Unreadable legacy dossier; repair the mirror before migrating unstructured topics")

    # A local-only dossier might be an unmigrated legacy record OR a stale
    # snapshot of a deleted topic. Neither insert it nor overwrite its only copy.
    local_by_id = {d.topic_id: d for d in local}
    if local_by_id.keys() - {r["topic_id"] for r in rows}:
        mirror_status = "unmatched_legacy_mirror_preserved"

    by_id = {d.topic_id: d for d in authoritative}
    migrate: set[str] = set()
    for row in legacy:
        tid = row["topic_id"]
        old = local_by_id.get(tid)
        if not old and authoritative and parse_topic_v2_header(row["body"]) is None:
            # Once relational topics exist, an unrelated unstructured card is
            # not a new Topic V2 claim solely because it shares the topics table.
            continue
        if old and (old.current_claims or old.superseded_claims):
            # Existing structured claims/links are richer than a rendered body.
            # PG owns the topic's identity and editable metadata.
            old.title, old.summary, old.keywords = row["title"], row["summary"], row["keywords"]
            old.status, old.embedding, old.embed_model = row["status"], row["embedding"], row["embed_model"]
            by_id[tid] = old
        else:
            seeds = consolidator.seed_from_legacy_topics([row])
            if not seeds:
                continue
            by_id[tid] = seeds[0]
        if by_id[tid].current_claims or by_id[tid].superseded_claims:
            migrate.add(tid)
    return [by_id[r["topic_id"]] for r in rows if r["topic_id"] in by_id], migrate, mirror_status


def _load_dossiers_from_pg_claims(
    cur: Any,
    topic_rows: Sequence[Mapping[str, Any]],
    *,
    recorded_windows: dict[str, tuple[str, str, str]] | None = None,
) -> tuple[list[TopicDossier], list[Mapping[str, Any]]]:
    """Reconstruct TopicDossiers directly from PG ``topic_claims`` + ``topic_claim_evidence``.

    Returns ``(reconstructed_dossiers, remaining_legacy_rows)`` for topics that do not yet
    have relational claims in PG.
    """
    if not topic_rows:
        return [], []
    tids = [str(r.get("topic_id") or "") for r in topic_rows if r.get("topic_id")]
    if not tids:
        return [], list(topic_rows)
    has_eff = _topic_claims_has_effective_at(cur)
    clocks = ""
    if recorded_windows is not None:
        # Read status, start and retirement from the SAME row snapshot. These
        # receipts never come from a JSON mirror or a caller-supplied clock.
        has_clocks = _topic_claims_has_recording_clocks(cur)
        clocks = ", created_at, " + ("recorded_superseded_at, recorded_payload_at" if has_clocks else "NULL, NULL")
    cur.execute(
        "SELECT claim_id, topic_id, claim_text, kind, status, replaced_by_claim_id, "
        " supersede_reason, updated_at, superseded_at, "
        f"{'effective_at' if has_eff else 'NULL'}{clocks} "
        "FROM public.topic_claims WHERE topic_id = ANY(%s) "
        "ORDER BY created_at ASC, claim_id ASC",
        (tids,),
    )
    claim_rows = list(cur.fetchall() or [])
    if not claim_rows:
        return [], list(topic_rows)

    cur.execute(
        "SELECT claim_id, qa_id, relation FROM public.topic_claim_evidence "
        "WHERE topic_id = ANY(%s) AND relation = 'supports' "
        "ORDER BY qa_id ASC",
        (tids,),
    )
    ev_by_claim: dict[str, list[int]] = {}
    for cid, qid, _rel in (cur.fetchall() or []):
        ev_by_claim.setdefault(str(cid), []).append(int(qid))

    claims_by_topic: dict[str, list[tuple[Any, ...]]] = {}
    for row in claim_rows:
        claims_by_topic.setdefault(str(row[1]), []).append(row)

    reconstructed: list[TopicDossier] = []
    remaining_legacy: list[Mapping[str, Any]] = []
    for trow in topic_rows:
        tid = str(trow.get("topic_id") or "")
        t_claims = claims_by_topic.get(tid)
        if not t_claims:
            remaining_legacy.append(trow)
            continue
        cur_claims: list[TopicClaim] = []
        sup_claims: list[SupersededClaim] = []
        max_qid = 0
        latest_ts = ""
        for raw_row in t_claims:
            cid, _tid, ctext, ckind, cstatus, rep_by, sreason, upd_at, sup_at = raw_row[:9]
            eff_at = raw_row[9] if len(raw_row) > 9 else None
            qids = sorted(set(ev_by_claim.get(str(cid), [])))
            if qids:
                max_qid = max(max_qid, max(qids))
            upd_str = _format_iso_ts(upd_at)
            sup_str = _format_iso_ts(sup_at)
            eff_str = _claim_clock_iso(eff_at)
            if recorded_windows is not None and len(raw_row) == 13:
                recorded_windows[str(cid)] = tuple(_claim_clock_iso(v) for v in raw_row[10:13])
            if upd_str and upd_str > latest_ts:
                latest_ts = upd_str
            if sup_str and sup_str > latest_ts:
                latest_ts = sup_str
            if str(cstatus or "active") == "superseded":
                sup_claims.append(
                    SupersededClaim(
                        text=str(ctext or ""),
                        replaced_by_claim_id=str(rep_by or ""),
                        reason=str(sreason or ""),
                        superseded_at=sup_str,
                        evidence_qa_ids=qids,
                        claim_id=str(cid),
                        kind=str(ckind or "decision"),
                        effective_at=eff_str,
                    )
                )
            else:
                cur_claims.append(
                    TopicClaim(
                        claim_id=str(cid),
                        text=str(ctext or ""),
                        kind=str(ckind or "fact"),
                        evidence_qa_ids=qids,
                        updated_at=upd_str,
                        effective_at=eff_str,
                    )
                )
        header = parse_topic_v2_header(str(trow.get("body") or "")) or {}
        if int(header.get("last_qa") or 0) > max_qid:
            max_qid = int(header.get("last_qa") or 0)
        if str(header.get("last_at") or "") > latest_ts:
            latest_ts = str(header.get("last_at") or "")
        reconstructed.append(
            TopicDossier(
                topic_id=tid,
                title=str(trow.get("title") or tid),
                summary=str(trow.get("summary") or ""),
                needs_candidate_projection_repair=(
                    any(c.kind == "candidate" for c in cur_claims)
                    and not header.get("candidate_safe")
                ),
                current_claims=cur_claims,
                superseded_claims=sup_claims,
                keywords=list(trow.get("keywords") or []),
                last_evidence_qa_id=max_qid,
                last_evidence_at=latest_ts,
                status=str(trow.get("status") or "active"),
                embed_model=str(trow.get("embed_model") or ""),
                embedding=trow.get("embedding"),
            )
        )
    return reconstructed, remaining_legacy


_LOCAL_SUP_CACHE_LOCK = threading.Lock()
_LOCAL_SUP_CACHE: dict[str, tuple[int, int, set[int], set[int]]] = {}


def load_local_superseded_qa_ids(state_dir: str | Path, qa_ids: Sequence[int]) -> set[int]:
    """Return recalled QA IDs that ONLY support superseded claims in local ``topic_v2_dossiers.json``."""
    clean_ids = {int(q) for q in (qa_ids or []) if int(q) > 0}
    if not clean_ids or not state_dir:
        return set()
    dossiers_path = Path(state_dir) / "topic_v2_dossiers.json"
    try:
        st = dossiers_path.stat()
    except OSError:
        return set()
    cache_key = str(dossiers_path)
    sig = (int(getattr(st, "st_mtime_ns", 0)), int(st.st_size))
    with _LOCAL_SUP_CACHE_LOCK:
        cached = _LOCAL_SUP_CACHE.get(cache_key)
        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
            active_qas, superseded_qas = cached[2], cached[3]
            return {q for q in clean_ids if q in superseded_qas and q not in active_qas}

    dossiers = load_dossiers(dossiers_path)
    active_qas_new: set[int] = set()
    superseded_qas_new: set[int] = set()
    for d in dossiers:
        active_qas_new.update(d.active_qa_ids())
        superseded_qas_new.update(d.superseded_qa_ids())
    with _LOCAL_SUP_CACHE_LOCK:
        _LOCAL_SUP_CACHE[cache_key] = (sig[0], sig[1], active_qas_new, superseded_qas_new)
    return {q for q in clean_ids if q in superseded_qas_new and q not in active_qas_new}


def fetch_pg_superseded_qa_ids(
    pg: Any,
    qa_ids: Sequence[int],
    *,
    state_dir: str | Path | None = None,
) -> set[int]:
    """Query PG relational claim tables for recalled QA IDs that ONLY support superseded claims.

    Lifts the 32/12-item Topic V2 header budget cap so arbitrarily old superseded evidence
    stays accurately demoted even when its parent topic is not in the top-K topic hits.
    Falls back to local ``topic_v2_dossiers.json`` when PG or relational tables are unavailable.
    """
    clean_ids = sorted({int(q) for q in (qa_ids or []) if int(q) > 0})
    if not clean_ids:
        return set()
    if pg is None:
        return load_local_superseded_qa_ids(state_dir, clean_ids) if state_dir is not None else set()
    try:
        with _pg_conn_ctx(pg) as conn:
            if conn is None:
                return load_local_superseded_qa_ids(state_dir, clean_ids) if state_dir is not None else set()
            with conn.cursor() as cur:
                if not _has_pg_claims_tables(cur):
                    _warn_missing_pg_claims_once("recall_hydration")
                    return load_local_superseded_qa_ids(state_dir, clean_ids) if state_dir is not None else set()
                cur.execute(
                    "SELECT DISTINCT e.qa_id "
                    "FROM public.topic_claim_evidence e "
                    "JOIN public.topic_claims c ON c.claim_id = e.claim_id "
                    "WHERE e.qa_id = ANY(%s) "
                    "  AND e.relation = 'supports' "
                    "  AND c.status = 'superseded' "
                    "  AND NOT EXISTS ("
                    "      SELECT 1 "
                    "      FROM public.topic_claim_evidence e2 "
                    "      JOIN public.topic_claims c2 ON c2.claim_id = e2.claim_id "
                    "      WHERE e2.qa_id = e.qa_id "
                    "        AND e2.relation = 'supports' "
                    "        AND c2.status = 'active' AND c2.kind <> 'candidate'"
                    "  )",
                    (clean_ids,),
                )
                return {int(row[0]) for row in (cur.fetchall() or []) if row and row[0] is not None}
    except Exception:
        return load_local_superseded_qa_ids(state_dir, clean_ids) if state_dir is not None else set()


def _qa_unscoped_sql_and(cur: Any) -> str:
    """Return ' AND <unscoped predicate>' when qa_pairs has M1 scope columns."""
    from .memory_scope import has_table_scope_columns, qa_scope_sql_filter

    if has_table_scope_columns(cur, "qa_pairs"):
        sc_sql, _ = qa_scope_sql_filter(None)
        return f" AND {sc_sql}"
    return ""


def _compute_safe_baseline_qa_id(
    cur: Any,
    *,
    pending_answer_grace_s: float = 900.0,
    strict: bool = False,
) -> int:
    """Compute a first-boot baseline watermark that skips historical completed QAs
    without swallowing any recent in-flight empty-answer QA awaiting late derivation.
    """
    max_completed = 0
    _wm_scope_and = _qa_unscoped_sql_and(cur)
    try:
        cur.execute(
            "SELECT COALESCE(MAX(id), 0) FROM qa_pairs "
            "WHERE COALESCE(BTRIM(answer), '') <> '' "
            "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%'"
            f"{_wm_scope_and}"
        )
        mrow = cur.fetchone()
        max_completed = int(mrow[0] or 0) if mrow and mrow[0] is not None else 0
    except Exception:
        try:
            cur.execute(
                "SELECT COALESCE(MAX(id), 0) FROM qa_pairs "
                "WHERE answer IS NOT NULL "
                "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%'"
                f"{_wm_scope_and}"
            )
            mrow = cur.fetchone()
            max_completed = int(mrow[0] or 0) if mrow and mrow[0] is not None else 0
        except Exception:
            if strict:
                raise
            max_completed = 0

    try:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=max(0.0, float(pending_answer_grace_s)))
        cur.execute(
            "SELECT MIN(id) FROM qa_pairs "
            "WHERE COALESCE(BTRIM(answer), '') = '' "
            "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%' "
            f"AND (timestamp IS NULL OR timestamp >= %s){_wm_scope_and}",
            (cutoff,),
        )
        prow = cur.fetchone()
        if prow is not None and prow[0] is not None:
            min_pending = int(prow[0])
            if min_pending > 0:
                return max(0, min(max_completed, min_pending - 1))
    except Exception:
        if strict:
            raise
    return max(0, max_completed)


def _parse_local_topic_v2_state(state_path: Path) -> tuple[int, bool]:
    """Read local ``topic_v2_state.json`` and distinguish legacy zero-watermark files.

    A legacy file containing only ``{"last_qa_id": 0}`` without
    ``"baseline_initialized": true`` is treated as uninitialized so first-boot
    baseline protection still pins ``MAX(completed)`` when ``backfill_history=False``.
    """
    if not state_path.is_file():
        return 0, False
    try:
        raw_state = json.loads(state_path.read_text(encoding="utf-8"))
        if not isinstance(raw_state, dict):
            return 0, False
        last_qa_id = max(0, int(raw_state.get("last_qa_id") or 0))
        has_valid = last_qa_id > 0 or bool(raw_state.get("baseline_initialized"))
        return last_qa_id, has_valid
    except Exception:
        return 0, False


def _parse_reprocess_qa_ids(raw_val: Any) -> list[int]:
    """Normalize a JSONB/list ``reprocess_qa_ids`` payload into sorted positive ints."""
    if raw_val is None:
        return []
    if isinstance(raw_val, str):
        try:
            raw_val = json.loads(raw_val)
        except Exception:
            return []
    if not isinstance(raw_val, (list, tuple)):
        return []
    out: set[int] = set()
    for item in raw_val:
        try:
            qid = int(item)
            if qid > 0:
                out.add(qid)
        except Exception:
            continue
    return sorted(out)


def _parse_reprocess_qa_versions(raw_val: Any) -> dict[int, int]:
    """Normalize a JSONB/dict ``reprocess_qa_versions`` payload into ``{qa_id: version}``."""
    if raw_val is None:
        return {}
    if isinstance(raw_val, str):
        try:
            raw_val = json.loads(raw_val)
        except Exception:
            return {}
    if not isinstance(raw_val, Mapping):
        return {}
    out: dict[int, int] = {}
    for k, v in raw_val.items():
        try:
            qid = int(k)
            ver = int(v)
            if qid > 0 and ver >= 0:
                out[qid] = ver
        except Exception:
            continue
    return out


def _read_local_reprocess_qa_ids(state_path: Path) -> list[int]:
    """Read persisted ``reprocess_qa_ids`` from local ``topic_v2_state.json`` if present."""
    if not state_path.is_file():
        return []
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(raw, dict):
        return []
    return _parse_reprocess_qa_ids(raw.get("reprocess_qa_ids"))


def _read_local_failure_state(state_path: Path) -> tuple[dict[int, int], list[int]]:
    """Read persisted ``qa_failure_counts`` and ``dead_letter_qa_ids`` from local state."""
    if not state_path.is_file():
        return {}, []
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {}, []
    if not isinstance(raw, dict):
        return {}, []
    counts: dict[int, int] = {}
    raw_counts = raw.get("qa_failure_counts")
    if isinstance(raw_counts, Mapping):
        for k, v in raw_counts.items():
            try:
                qid = int(k)
                cnt = int(v)
                if qid > 0 and cnt > 0:
                    counts[qid] = cnt
            except Exception:
                continue
    dead_letters = _parse_reprocess_qa_ids(raw.get("dead_letter_qa_ids"))
    return counts, dead_letters


def _read_local_truncation_counts(state_path: Path) -> dict[int, int]:
    """Read persisted ``qa_truncation_counts`` from local ``topic_v2_state.json``."""
    if not state_path.is_file():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    counts: dict[int, int] = {}
    raw_counts = raw.get("qa_truncation_counts")
    if isinstance(raw_counts, Mapping):
        for k, v in raw_counts.items():
            try:
                qid = int(k)
                cnt = int(v)
                if qid > 0 and cnt > 0:
                    counts[qid] = cnt
            except Exception:
                continue
    return counts


def ensure_topic_v2_baseline_watermark(
    pg: Any,
    *,
    state_dir: str | Path,
    backfill_history: bool = False,
    pending_answer_grace_s: float = 900.0,
) -> dict[str, Any]:
    """Initialize Topic V2 global watermark at application startup BEFORE live ingestion starts."""
    if pg is None:
        return {"initialized": False, "last_qa_id": 0, "reason": "no_pg"}
    if backfill_history:
        return {"initialized": False, "last_qa_id": 0, "reason": "backfill_enabled"}

    root = Path(state_dir)
    state_path = root / "topic_v2_state.json"
    dir_lock = _get_state_dir_lock(root)

    with dir_lock, _state_dir_file_lock(root):
        local_last_qa, has_valid_local = _parse_local_topic_v2_state(state_path)

        with _pg_conn_ctx(pg) as conn:
            if conn is None:
                return {"initialized": False, "last_qa_id": local_last_qa, "reason": "no_conn"}
            has_pg_state = False
            migrated_local = False
            baseline = 0
            with conn.cursor() as cur:
                has_pg_state = _has_pg_state_table(cur)
                if has_pg_state:
                    try:
                        cur.execute(
                            "SELECT last_qa_id FROM public.topic_v2_state WHERE state_key = %s",
                            ("default",),
                        )
                        srow = cur.fetchone()
                        if srow is not None and srow[0] is not None:
                            return {"initialized": False, "last_qa_id": int(srow[0]), "reason": "pg_state_exists"}
                    except Exception:
                        pass
                if has_valid_local:
                    if has_pg_state:
                        local_reprocess = _read_local_reprocess_qa_ids(state_path)
                        cur.execute(
                            "INSERT INTO public.topic_v2_state "
                            "(state_key, last_qa_id, topic_count, failed_qa_ids, reprocess_qa_ids, reprocess_qa_versions, updated_at) "
                            "VALUES (%s, %s, 0, '[]'::jsonb, %s::jsonb, '{}'::jsonb, NOW()) "
                            "ON CONFLICT (state_key) DO NOTHING",
                            ("default", int(local_last_qa), json.dumps(local_reprocess)),
                        )
                        migrated_local = True
                    else:
                        return {"initialized": False, "last_qa_id": local_last_qa, "reason": "local_state_exists"}

                if not migrated_local:
                    baseline = _compute_safe_baseline_qa_id(
                        cur, pending_answer_grace_s=pending_answer_grace_s, strict=has_pg_state
                    )
                    if has_pg_state:
                        cur.execute(
                            "INSERT INTO public.topic_v2_state "
                            "(state_key, last_qa_id, topic_count, failed_qa_ids, updated_at) "
                            "VALUES (%s, %s, 0, '[]'::jsonb, NOW()) "
                            "ON CONFLICT (state_key) DO NOTHING",
                            ("default", int(baseline)),
                        )
            if has_pg_state and getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "commit", None)):
                conn.commit()
            if migrated_local:
                return {"initialized": False, "last_qa_id": int(local_last_qa), "reason": "local_state_migrated"}
        _atomic_write_json(
            state_path,
            {
                "last_qa_id": int(baseline),
                "baseline_initialized": True,
                "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "topic_count": 0,
                "failed_qa_ids": [],
                "reprocess_qa_ids": [],
            },
        )
        return {"initialized": True, "last_qa_id": int(baseline), "reason": "baseline_pinned"}


def consolidate_pg_incremental(
    pg: Any,
    *,
    embed_fn: Callable[[str], list[float]],
    llm_fn: Callable[[list[dict[str, str]]], str] | None = None,
    state_dir: str | Path,
    dry_run: bool = False,
    batch_limit: int = 100,
    embed_model: str = "",
    backfill_history: bool = False,
    pending_answer_grace_s: float = 900.0,
    max_qa_failures: int = 3,
    max_truncation_failures: int = 6,
    auto_effective_at: bool = False,
) -> dict[str, Any]:
    """Incrementally consolidate new PG ``qa_pairs`` into ``TopicDossier``s and PG tables.

    Persists global watermark in ``public.topic_v2_state`` (mirrored to
    ``<state_dir>/topic_v2_state.json``) and full relational claims/evidence in
    ``public.topic_claims`` / ``public.topic_claim_evidence`` in the same PG
    transaction. When no watermark exists yet, ``backfill_history=False`` (default)
    initializes ``last_qa_id`` to ``MAX(qa_pairs.id)`` so existing deployments do not
    trigger an unexpected full-history LLM backfill on first boot.
    """
    if pg is None:
        raise ValueError("consolidate_pg_incremental requires a non-None PG store")

    with _topic_write_guard(pg, state_dir, skip_if_busy=True) as lock_acquired:
        if not lock_acquired:
            return {
                "processed_qas": 0,
                "topics_touched": 0,
                "skipped_reason": "pg_advisory_lock_busy",
            }
        return _consolidate_pg_incremental_locked(
            pg,
            embed_fn=embed_fn,
            llm_fn=llm_fn,
            state_dir=state_dir,
            dry_run=dry_run,
            batch_limit=batch_limit,
            embed_model=embed_model,
            backfill_history=backfill_history,
            pending_answer_grace_s=pending_answer_grace_s,
            max_qa_failures=max_qa_failures,
            max_truncation_failures=max_truncation_failures,
            auto_effective_at=auto_effective_at,
        )


def _consolidate_pg_incremental_locked(
    pg: Any,
    *,
    embed_fn: Callable[[str], list[float]],
    llm_fn: Callable[[list[dict[str, str]]], str] | None = None,
    state_dir: str | Path,
    dry_run: bool = False,
    batch_limit: int = 100,
    embed_model: str = "",
    backfill_history: bool = False,
    pending_answer_grace_s: float = 900.0,
    max_qa_failures: int = 3,
    max_truncation_failures: int = 6,
    auto_effective_at: bool = False,
) -> dict[str, Any]:
    root = Path(state_dir)
    state_path = root / "topic_v2_state.json"
    dossiers_path = root / "topic_v2_dossiers.json"
    if True:
        last_qa_id, has_local_state = _parse_local_topic_v2_state(state_path)
        qa_failure_counts, local_dead_letters = _read_local_failure_state(state_path)
        qa_truncation_counts = _read_local_truncation_counts(state_path)

        eff_embed_model = str(embed_model or "").strip()
        consolidator = TopicConsolidatorV2(
            embed_fn=embed_fn,
            llm_fn=llm_fn,
            embed_model=eff_embed_model,
            auto_effective_at=bool(auto_effective_at),
        )
        mirror_status = "ok"
        reembedded_dossiers: set[str] = set()
        claims_backfill_ids: set[str] = set()
        has_pg_claims = False
        has_pg_state = False
        has_pg_reprocess_col = False
        has_pg_reprocess_versions_col = False
        has_pg_dead_letter_col = False
        pg_state_present = False
        initialized_baseline = False
        reprocess_qa_ids: list[int] = []
        reprocess_qa_versions: dict[int, int] = {}
        dead_letter_qa_ids: list[int] = list(local_dead_letters)
        reprocess_qas: list[dict[str, Any]] = []
        pre_consumed_reprocess_ids: list[int] = []
        now_utc = datetime.now(timezone.utc)

        new_qas: list[dict[str, Any]] = []
        with _pg_conn_ctx(pg) as conn:
            if conn is None:
                raise RuntimeError("consolidate_pg_incremental: failed to obtain PG connection")
            with conn.cursor() as cur:
                has_pg_claims = _has_pg_claims_tables(cur, strict=True)
                has_pg_state = _has_pg_state_table(cur)
                if not has_pg_claims or not has_pg_state:
                    _warn_missing_pg_claims_once("consolidate_pg_incremental")

                if has_pg_state:
                    try:
                        cur.execute(
                            "SELECT last_qa_id, COALESCE(reprocess_qa_ids, '[]'::jsonb), "
                            "COALESCE(reprocess_qa_versions, '{}'::jsonb), "
                            "COALESCE(dead_letter_qa_ids, '[]'::jsonb) "
                            "FROM public.topic_v2_state WHERE state_key = %s",
                            ("default",),
                        )
                        srow = cur.fetchone()
                        has_pg_reprocess_col = True
                        has_pg_reprocess_versions_col = True
                        has_pg_dead_letter_col = True
                        if srow is not None and srow[0] is not None:
                            last_qa_id = int(srow[0])
                            reprocess_qa_ids = _parse_reprocess_qa_ids(srow[1] if len(srow) > 1 else [])
                            reprocess_qa_versions = _parse_reprocess_qa_versions(srow[2] if len(srow) > 2 else {})
                            pg_dl = _parse_reprocess_qa_ids(srow[3] if len(srow) > 3 else [])
                            dead_letter_qa_ids = sorted(set(dead_letter_qa_ids) | set(pg_dl))
                            pg_state_present = True
                    except Exception:
                        has_pg_dead_letter_col = False
                        if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                            try:
                                conn.rollback()
                            except Exception:
                                pass
                        try:
                            cur.execute(
                                "SELECT last_qa_id, COALESCE(reprocess_qa_ids, '[]'::jsonb), "
                                "COALESCE(reprocess_qa_versions, '{}'::jsonb) "
                                "FROM public.topic_v2_state WHERE state_key = %s",
                                ("default",),
                            )
                            srow = cur.fetchone()
                            has_pg_reprocess_col = True
                            has_pg_reprocess_versions_col = True
                            if srow is not None and srow[0] is not None:
                                last_qa_id = int(srow[0])
                                reprocess_qa_ids = _parse_reprocess_qa_ids(srow[1] if len(srow) > 1 else [])
                                reprocess_qa_versions = _parse_reprocess_qa_versions(srow[2] if len(srow) > 2 else {})
                                pg_state_present = True
                        except Exception:
                            has_pg_reprocess_versions_col = False
                            if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                                try:
                                    conn.rollback()
                                except Exception:
                                    pass
                            try:
                                cur.execute(
                                    "SELECT last_qa_id, COALESCE(reprocess_qa_ids, '[]'::jsonb) "
                                    "FROM public.topic_v2_state WHERE state_key = %s",
                                    ("default",),
                                )
                                srow = cur.fetchone()
                                has_pg_reprocess_col = True
                                if srow is not None and srow[0] is not None:
                                    last_qa_id = int(srow[0])
                                    reprocess_qa_ids = _parse_reprocess_qa_ids(srow[1] if len(srow) > 1 else [])
                                    pg_state_present = True
                            except Exception:
                                has_pg_reprocess_col = False
                                if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                                    try:
                                        conn.rollback()
                                    except Exception:
                                        pass
                                try:
                                    cur.execute(
                                        "SELECT last_qa_id FROM public.topic_v2_state WHERE state_key = %s",
                                        ("default",),
                                    )
                                    srow = cur.fetchone()
                                    if srow is not None and srow[0] is not None:
                                        last_qa_id = int(srow[0])
                                        pg_state_present = True
                                except Exception:
                                    pg_state_present = False

                if not pg_state_present and has_local_state:
                    reprocess_qa_ids = sorted(set(reprocess_qa_ids) | set(_read_local_reprocess_qa_ids(state_path)))

                has_persisted_state = pg_state_present or has_local_state
                if not has_persisted_state and not backfill_history:
                    last_qa_id = _compute_safe_baseline_qa_id(
                        cur, pending_answer_grace_s=pending_answer_grace_s
                    )
                    initialized_baseline = True

                dossiers, claims_backfill_ids, mirror_status = _load_writer_dossiers(
                    cur, conn, dossiers_path, consolidator, has_pg_claims=has_pg_claims
                )

                _tv2_scope_and = _qa_unscoped_sql_and(cur)

                due_reprocess_ids = [rid for rid in reprocess_qa_ids if rid <= last_qa_id][: max(int(batch_limit), 1)]
                if due_reprocess_ids:
                    cur.execute(
                        "SELECT id, timestamp, question, answer FROM qa_pairs "
                        "WHERE id = ANY(%s) "
                        "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%' "
                        f"{_tv2_scope_and} "
                        "ORDER BY id ASC",
                        (due_reprocess_ids,),
                    )
                    found_rep: dict[int, dict[str, Any]] = {}
                    for row in cur.fetchall() or []:
                        qid = int(row[0])
                        found_rep[qid] = {
                            "id": qid,
                            "timestamp": row[1],
                            "question": str(row[2] or ""),
                            "answer": str(row[3] or ""),
                        }
                    for rid in due_reprocess_ids:
                        qa_item = found_rep.get(rid)
                        if qa_item is None:
                            pre_consumed_reprocess_ids.append(rid)
                        elif str(qa_item.get("answer") or "").strip():
                            reprocess_qas.append(qa_item)
                        else:
                            qa_dt = _parse_iso_ts(_format_iso_ts(qa_item.get("timestamp")))
                            if qa_dt is not None and (now_utc - qa_dt).total_seconds() >= max(0.0, float(pending_answer_grace_s)):
                                pre_consumed_reprocess_ids.append(rid)

                cur.execute(
                    "SELECT id, timestamp, question, answer FROM qa_pairs "
                    "WHERE id > %s "
                    "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%' "
                    f"{_tv2_scope_and} "
                    "ORDER BY id ASC LIMIT %s",
                    (last_qa_id, max(int(batch_limit), 1)),
                )
                raw_fetched_qas: list[dict[str, Any]] = []
                for row in cur.fetchall() or []:
                    raw_fetched_qas.append(
                        {
                            "id": int(row[0]),
                            "timestamp": row[1],
                            "question": str(row[2] or ""),
                            "answer": str(row[3] or ""),
                        }
                    )

        # Preserve contiguous watermark across in-flight empty-answer QAs awaiting late
        # assistant derivation: halt the batch BEFORE any recent empty-answer QA so a
        # subsequent completed QA cannot advance last_qa_id past it. Abandoned empty-answer
        # QAs older than pending_answer_grace_s are skipped cleanly so they never deadlock.
        pending_incomplete_qa_ids: list[int] = []
        expired_empty_ids: set[int] = set()
        for qa in raw_fetched_qas:
            if str(qa.get("answer") or "").strip():
                new_qas.append(qa)
                continue
            qa_dt = _parse_iso_ts(_format_iso_ts(qa.get("timestamp")))
            is_recent_pending = (
                qa_dt is None
                or (now_utc - qa_dt).total_seconds() < max(0.0, float(pending_answer_grace_s))
            )
            if is_recent_pending:
                pending_incomplete_qa_ids.append(int(qa["id"]))
                break
            expired_empty_ids.add(int(qa["id"]))

        claims_store = "pg" if (has_pg_claims and has_pg_state) else "degraded"
        before_map = {d.topic_id: d.to_dict() for d in dossiers}

        # Do not re-create claims or send a frozen profile to an embedding endpoint.
        claims_backfill_ids = {tid for tid in claims_backfill_ids if not tid.startswith(_LEGACY_PROFILE_PREFIX)}
        # Re-embed eligible dossiers whose model fingerprint does
        # not match the active model BEFORE consolidating new QAs or stamping PG metadata.
        if eff_embed_model:
            for d in dossiers:
                if not d.topic_id.startswith(_LEGACY_PROFILE_PREFIX) and d.embed_model != eff_embed_model:
                    new_emb = embed_fn(d.embedding_text())
                    if new_emb:
                        d.embedding = new_emb
                        d.embed_model = eff_embed_model
                        reembedded_dossiers.add(d.topic_id)

        candidate_repairs = {d.topic_id for d in dossiers if d.needs_candidate_projection_repair}
        for d in dossiers:
            if d.topic_id in candidate_repairs:
                d.summary = d.authoritative_summary()
                d.embedding = None  # never persist the old candidate-contaminated vector
        if (
            not new_qas
            and not reprocess_qas
            and not pre_consumed_reprocess_ids
            and not reembedded_dossiers
            and not claims_backfill_ids
            and not candidate_repairs
            and not expired_empty_ids
        ):
            if not dry_run and (initialized_baseline or (has_pg_state and not pg_state_present)):
                with _pg_conn_ctx(pg) as conn:
                    if conn is not None and has_pg_state:
                        with conn.cursor() as cur:
                            if has_pg_reprocess_col:
                                cur.execute(
                                    "INSERT INTO public.topic_v2_state "
                                    "(state_key, last_qa_id, topic_count, failed_qa_ids, reprocess_qa_ids, updated_at) "
                                    "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, NOW()) "
                                    "ON CONFLICT (state_key) DO UPDATE SET "
                                    "last_qa_id = GREATEST(public.topic_v2_state.last_qa_id, EXCLUDED.last_qa_id), "
                                    "topic_count = EXCLUDED.topic_count, "
                                    "failed_qa_ids = EXCLUDED.failed_qa_ids, "
                                    "updated_at = NOW()",
                                    ("default", int(last_qa_id), len(dossiers), "[]", json.dumps(reprocess_qa_ids)),
                                )
                            else:
                                cur.execute(
                                    "INSERT INTO public.topic_v2_state "
                                    "(state_key, last_qa_id, topic_count, failed_qa_ids, updated_at) "
                                    "VALUES (%s, %s, %s, %s::jsonb, NOW()) "
                                    "ON CONFLICT (state_key) DO UPDATE SET "
                                    "last_qa_id = GREATEST(public.topic_v2_state.last_qa_id, EXCLUDED.last_qa_id), "
                                    "topic_count = EXCLUDED.topic_count, "
                                    "failed_qa_ids = EXCLUDED.failed_qa_ids, "
                                    "updated_at = NOW()",
                                    ("default", int(last_qa_id), len(dossiers), "[]"),
                                )
                        if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "commit", None)):
                            conn.commit()
                _atomic_write_json(
                    state_path,
                    {
                        "last_qa_id": int(last_qa_id),
                        "baseline_initialized": True,
                        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "topic_count": len(dossiers),
                        "failed_qa_ids": [],
                        "reprocess_qa_ids": reprocess_qa_ids,
                        "dead_letter_qa_ids": dead_letter_qa_ids,
                        "qa_failure_counts": {str(k): int(v) for k, v in qa_failure_counts.items()},
                        "qa_truncation_counts": {str(k): int(v) for k, v in qa_truncation_counts.items()},
                    },
                )
            return {
                "dry_run": bool(dry_run),
                "previous_last_qa_id": last_qa_id,
                "new_last_qa_id": last_qa_id,
                "processed_qas": 0,
                "created_topics": 0,
                "updated_topics": 0,
                "superseded_claims": 0,
                "skipped_qas": 0,
                "upserted_topics": 0,
                "upserted_claims": 0,
                "migrated_claim_topics": 0,
                "claims_store": claims_store,
                "mirror_status": mirror_status,
                "initialized_baseline": initialized_baseline,
                "pending_incomplete_qa_ids": pending_incomplete_qa_ids,
                "failed_qa_ids": [],
                "reprocessed_qa_ids": [],
                "remaining_reprocess_qa_ids": reprocess_qa_ids,
                "dead_letter_qa_ids": dead_letter_qa_ids,
                "newly_dead_lettered_qa_ids": [],
            }

        updated_dossiers = dossiers
        rep_report: ConsolidationReport | None = None
        new_report: ConsolidationReport | None = None
        succeeded_reprocess_ids: list[int] = []

        if reprocess_qas:
            updated_dossiers, rep_report = consolidator.consolidate_qa_stream(
                reprocess_qas,
                existing_dossiers=updated_dossiers,
                allow_update_existing_qa=True,
            )
            if not rep_report.failed_qa_ids:
                succeeded_reprocess_ids = [int(q["id"]) for q in reprocess_qas]
            else:
                rep_failed = set(rep_report.failed_qa_ids)
                rep_ordered = sorted(
                    reprocess_qas,
                    key=lambda q: (_format_iso_ts(q.get("timestamp")), int(q.get("id") or 0)),
                )
                for q in rep_ordered:
                    qid = int(q.get("id") or 0)
                    if qid in rep_failed:
                        break
                    succeeded_reprocess_ids.append(qid)

        if new_qas and not (rep_report and rep_report.failed_qa_ids):
            updated_dossiers, new_report = consolidator.consolidate_qa_stream(
                new_qas,
                existing_dossiers=updated_dossiers,
                source_cursor=last_qa_id,
            )

        combined_failed = list(rep_report.failed_qa_ids if rep_report else ()) + list(
            new_report.failed_qa_ids if new_report else ()
        )
        combined_det_failed = set(rep_report.deterministic_failed_qa_ids if rep_report else ()) | set(
            new_report.deterministic_failed_qa_ids if new_report else ()
        )
        combined_trunc_failed = set(rep_report.truncation_failed_qa_ids if rep_report else ()) | set(
            new_report.truncation_failed_qa_ids if new_report else ()
        )
        remaining_failed = list(combined_failed)
        newly_dead_lettered: list[int] = []
        for qid in sorted(combined_det_failed):
            qa_failure_counts[qid] = qa_failure_counts.get(qid, 0) + 1
            if max_qa_failures > 0 and qa_failure_counts[qid] >= max_qa_failures:
                newly_dead_lettered.append(qid)
                if qid not in dead_letter_qa_ids:
                    dead_letter_qa_ids.append(qid)
                qa_failure_counts.pop(qid, None)
                qa_truncation_counts.pop(qid, None)
                remaining_failed = [x for x in remaining_failed if x != qid]
                if qid in set(reprocess_qa_ids) and qid not in succeeded_reprocess_ids:
                    succeeded_reprocess_ids.append(qid)
                logger.warning(
                    "topic_v2: dead-lettering poison qa_id=%s after %d deterministic failures",
                    qid,
                    max_qa_failures,
                )
        for qid in sorted(combined_trunc_failed):
            if qid in set(newly_dead_lettered):
                continue
            qa_truncation_counts[qid] = qa_truncation_counts.get(qid, 0) + 1
            if max_truncation_failures > 0 and qa_truncation_counts[qid] >= max_truncation_failures:
                newly_dead_lettered.append(qid)
                if qid not in dead_letter_qa_ids:
                    dead_letter_qa_ids.append(qid)
                qa_truncation_counts.pop(qid, None)
                qa_failure_counts.pop(qid, None)
                remaining_failed = [x for x in remaining_failed if x != qid]
                if qid in set(reprocess_qa_ids) and qid not in succeeded_reprocess_ids:
                    succeeded_reprocess_ids.append(qid)
                logger.warning(
                    "topic_v2: dead-lettering repeatedly truncated qa_id=%s after %d budget-truncation failures",
                    qid,
                    max_truncation_failures,
                )
        dead_letter_qa_ids = sorted(set(dead_letter_qa_ids))

        # Advance over the settled prefix of *this bounded SQL page*, never a
        # maximum from a dossier, a future empty row, or an older reprocess job.
        # Missing numeric IDs are fine; an unattempted row in the page is not.
        settled_ids = expired_empty_ids.union(newly_dead_lettered)
        if new_report is not None:
            settled_ids.update(q["id"] for q in new_qas if q["id"] <= new_report.max_qa_id)
        new_max_qa = last_qa_id
        for qa in raw_fetched_qas:
            if qa["id"] not in settled_ids:
                break
            new_max_qa = qa["id"]
        succeeded_reprocess_ids.extend(
            rid for rid in reprocess_qa_ids if last_qa_id < rid <= new_max_qa and rid in settled_ids
        )

        report = ConsolidationReport(
            processed_qas=(rep_report.processed_qas if rep_report else 0) + (new_report.processed_qas if new_report else 0),
            created_topics=(rep_report.created_topics if rep_report else 0) + (new_report.created_topics if new_report else 0),
            updated_topics=(
                (rep_report.updated_topics if rep_report else 0)
                + (new_report.updated_topics if new_report else 0)
                + (len(reembedded_dossiers) if (rep_report is None and new_report is None) else 0)
            ),
            superseded_claims=(rep_report.superseded_claims if rep_report else 0) + (new_report.superseded_claims if new_report else 0),
            skipped_qas=(rep_report.skipped_qas if rep_report else 0) + (new_report.skipped_qas if new_report else 0),
            max_qa_id=new_max_qa,
            failed_qa_ids=tuple(remaining_failed),
            deterministic_failed_qa_ids=tuple(sorted(combined_det_failed - set(newly_dead_lettered))),
            truncation_failed_qa_ids=tuple(sorted(combined_trunc_failed - set(newly_dead_lettered))),
        )
        changed_dossiers = [
            d
            for d in updated_dossiers
            if d.topic_id in reembedded_dossiers or d.topic_id in candidate_repairs
            or before_map.get(d.topic_id) != d.to_dict()
        ]
        changed_ids = {d.topic_id for d in changed_dossiers}
        claims_sync_dossiers = [
            d for d in updated_dossiers if d.topic_id in changed_ids or d.topic_id in claims_backfill_ids
        ]
        for qid in list(qa_failure_counts.keys()):
            if (qid <= new_max_qa or qid in set(succeeded_reprocess_ids)) and qid not in set(remaining_failed):
                qa_failure_counts.pop(qid, None)
        for qid in list(qa_truncation_counts.keys()):
            if (qid <= new_max_qa or qid in set(succeeded_reprocess_ids)) and qid not in set(remaining_failed):
                qa_truncation_counts.pop(qid, None)
        consumed_reprocess_qa_ids = sorted(set(pre_consumed_reprocess_ids) | set(succeeded_reprocess_ids))
        remaining_reprocess_qa_ids = [rid for rid in reprocess_qa_ids if rid not in set(consumed_reprocess_qa_ids)]
        upserted_claims = 0

        if not dry_run:
            need_pg_tx = bool(
                changed_dossiers
                or (has_pg_claims and claims_sync_dossiers)
                or (
                    has_pg_state
                    and (
                        not pg_state_present
                        or new_max_qa > last_qa_id
                        or remaining_failed
                        or consumed_reprocess_qa_ids
                        or newly_dead_lettered
                    )
                )
            )
            if need_pg_tx:
                with _pg_conn_ctx(pg) as conn:
                    if conn is None:
                        raise RuntimeError("consolidate_pg_incremental: PG connection lost before upsert")
                    manual_tx = getattr(conn, "autocommit", None) is True
                    with conn.cursor() as cur:
                        if manual_tx:
                            cur.execute("BEGIN")
                        try:
                            for dossier in changed_dossiers:
                                row = dossier.to_topic_row(embed_fn)
                                emb = row.get("embedding")
                                emb_str = "[" + ",".join(str(x) for x in emb) + "]" if emb is not None else None
                                row_fp = str(row.get("embed_model") or "")
                                try:
                                    cur.execute(
                                        "INSERT INTO topics (topic_id, title, summary, body, keywords, status, embed_model, embedding, updated_at) "
                                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, NOW()) "
                                        "ON CONFLICT (topic_id) DO UPDATE SET "
                                        "title = EXCLUDED.title, summary = EXCLUDED.summary, body = EXCLUDED.body, "
                                        "keywords = EXCLUDED.keywords, status = EXCLUDED.status, "
                                        "embed_model = COALESCE(NULLIF(EXCLUDED.embed_model, ''), topics.embed_model), "
                                        "embedding = EXCLUDED.embedding, "
                                        "updated_at = NOW()",
                                        (
                                            row["topic_id"],
                                            row["title"],
                                            row["summary"],
                                            row["body"],
                                            row["keywords"],
                                            row["status"],
                                            row_fp,
                                            emb_str,
                                        ),
                                    )
                                except Exception:
                                    if manual_tx:
                                        raise
                                    # Compat fallback for minimal fake test cursors lacking embed_model/updated_at.
                                    cur.execute(
                                        "INSERT INTO topics (topic_id, title, summary, body, keywords, status, embedding) "
                                        "VALUES (%s, %s, %s, %s, %s, %s, %s::vector) "
                                        "ON CONFLICT (topic_id) DO UPDATE SET "
                                        "title = EXCLUDED.title, summary = EXCLUDED.summary, body = EXCLUDED.body, "
                                        "keywords = EXCLUDED.keywords, status = EXCLUDED.status, embedding = EXCLUDED.embedding",
                                        (
                                            row["topic_id"],
                                            row["title"],
                                            row["summary"],
                                            row["body"],
                                            row["keywords"],
                                            row["status"],
                                            emb_str,
                                        ),
                                    )
                            if has_pg_claims and claims_sync_dossiers:
                                upserted_claims = _sync_dossiers_to_pg_claims(cur, claims_sync_dossiers)
                            if has_pg_state:
                                if has_pg_dead_letter_col:
                                    consumed_versions_json = json.dumps(
                                        {
                                            str(int(rid)): int(reprocess_qa_versions.get(rid, 0))
                                            for rid in consumed_reprocess_qa_ids
                                        }
                                    )
                                    cur.execute(
                                        "INSERT INTO public.topic_v2_state "
                                        "(state_key, last_qa_id, topic_count, failed_qa_ids, reprocess_qa_ids, reprocess_qa_versions, dead_letter_qa_ids, updated_at) "
                                        "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, '{}'::jsonb, %s::jsonb, NOW()) "
                                        "ON CONFLICT (state_key) DO UPDATE SET "
                                        "last_qa_id = GREATEST(public.topic_v2_state.last_qa_id, EXCLUDED.last_qa_id), "
                                        "topic_count = EXCLUDED.topic_count, "
                                        "failed_qa_ids = EXCLUDED.failed_qa_ids, "
                                        "dead_letter_qa_ids = EXCLUDED.dead_letter_qa_ids, "
                                        "reprocess_qa_ids = COALESCE(("
                                        "    SELECT jsonb_agg(elem) "
                                        "    FROM jsonb_array_elements("
                                        "        COALESCE(public.topic_v2_state.reprocess_qa_ids, '[]'::jsonb)"
                                        "    ) AS elem "
                                        "    WHERE NOT ("
                                        "        (%s::jsonb ? elem::text) "
                                        "        AND COALESCE((public.topic_v2_state.reprocess_qa_versions ->> elem::text)::bigint, 0) "
                                        "            <= (%s::jsonb ->> elem::text)::bigint"
                                        "    )"
                                        "), '[]'::jsonb), "
                                        "reprocess_qa_versions = COALESCE(("
                                        "    SELECT jsonb_object_agg(kv.key, kv.value) "
                                        "    FROM jsonb_each("
                                        "        COALESCE(public.topic_v2_state.reprocess_qa_versions, '{}'::jsonb)"
                                        "    ) AS kv(key, value) "
                                        "    WHERE NOT ("
                                        "        (%s::jsonb ? kv.key) "
                                        "        AND COALESCE((public.topic_v2_state.reprocess_qa_versions ->> kv.key)::bigint, 0) "
                                        "            <= (%s::jsonb ->> kv.key)::bigint"
                                        "    )"
                                        "), '{}'::jsonb), "
                                        "updated_at = NOW()",
                                        (
                                            "default",
                                            int(new_max_qa),
                                            len(updated_dossiers),
                                            json.dumps(list(report.failed_qa_ids)),
                                            json.dumps(remaining_reprocess_qa_ids),
                                            json.dumps(dead_letter_qa_ids),
                                            consumed_versions_json,
                                            consumed_versions_json,
                                            consumed_versions_json,
                                            consumed_versions_json,
                                        ),
                                    )
                                elif has_pg_reprocess_versions_col:
                                    consumed_versions_json = json.dumps(
                                        {
                                            str(int(rid)): int(reprocess_qa_versions.get(rid, 0))
                                            for rid in consumed_reprocess_qa_ids
                                        }
                                    )
                                    cur.execute(
                                        "INSERT INTO public.topic_v2_state "
                                        "(state_key, last_qa_id, topic_count, failed_qa_ids, reprocess_qa_ids, reprocess_qa_versions, updated_at) "
                                        "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, '{}'::jsonb, NOW()) "
                                        "ON CONFLICT (state_key) DO UPDATE SET "
                                        "last_qa_id = GREATEST(public.topic_v2_state.last_qa_id, EXCLUDED.last_qa_id), "
                                        "topic_count = EXCLUDED.topic_count, "
                                        "failed_qa_ids = EXCLUDED.failed_qa_ids, "
                                        "reprocess_qa_ids = COALESCE(("
                                        "    SELECT jsonb_agg(elem) "
                                        "    FROM jsonb_array_elements("
                                        "        COALESCE(public.topic_v2_state.reprocess_qa_ids, '[]'::jsonb)"
                                        "    ) AS elem "
                                        "    WHERE NOT ("
                                        "        (%s::jsonb ? elem::text) "
                                        "        AND COALESCE((public.topic_v2_state.reprocess_qa_versions ->> elem::text)::bigint, 0) "
                                        "            <= (%s::jsonb ->> elem::text)::bigint"
                                        "    )"
                                        "), '[]'::jsonb), "
                                        "reprocess_qa_versions = COALESCE(("
                                        "    SELECT jsonb_object_agg(kv.key, kv.value) "
                                        "    FROM jsonb_each("
                                        "        COALESCE(public.topic_v2_state.reprocess_qa_versions, '{}'::jsonb)"
                                        "    ) AS kv(key, value) "
                                        "    WHERE NOT ("
                                        "        (%s::jsonb ? kv.key) "
                                        "        AND COALESCE((public.topic_v2_state.reprocess_qa_versions ->> kv.key)::bigint, 0) "
                                        "            <= (%s::jsonb ->> kv.key)::bigint"
                                        "    )"
                                        "), '{}'::jsonb), "
                                        "updated_at = NOW()",
                                        (
                                            "default",
                                            int(new_max_qa),
                                            len(updated_dossiers),
                                            json.dumps(list(report.failed_qa_ids)),
                                            json.dumps(remaining_reprocess_qa_ids),
                                            consumed_versions_json,
                                            consumed_versions_json,
                                            consumed_versions_json,
                                            consumed_versions_json,
                                        ),
                                    )
                                elif has_pg_reprocess_col:
                                    cur.execute(
                                        "INSERT INTO public.topic_v2_state "
                                        "(state_key, last_qa_id, topic_count, failed_qa_ids, reprocess_qa_ids, updated_at) "
                                        "VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, NOW()) "
                                        "ON CONFLICT (state_key) DO UPDATE SET "
                                        "last_qa_id = GREATEST(public.topic_v2_state.last_qa_id, EXCLUDED.last_qa_id), "
                                        "topic_count = EXCLUDED.topic_count, "
                                        "failed_qa_ids = EXCLUDED.failed_qa_ids, "
                                        "reprocess_qa_ids = COALESCE(("
                                        "    SELECT jsonb_agg(elem) "
                                        "    FROM jsonb_array_elements("
                                        "        COALESCE(public.topic_v2_state.reprocess_qa_ids, '[]'::jsonb)"
                                        "    ) AS elem "
                                        "    WHERE NOT (elem::text::bigint = ANY(%s::bigint[]))"
                                        "), '[]'::jsonb), "
                                        "updated_at = NOW()",
                                        (
                                            "default",
                                            int(new_max_qa),
                                            len(updated_dossiers),
                                            json.dumps(list(report.failed_qa_ids)),
                                            json.dumps(remaining_reprocess_qa_ids),
                                            list(consumed_reprocess_qa_ids),
                                        ),
                                    )
                                else:
                                    cur.execute(
                                        "INSERT INTO public.topic_v2_state "
                                        "(state_key, last_qa_id, topic_count, failed_qa_ids, updated_at) "
                                        "VALUES (%s, %s, %s, %s::jsonb, NOW()) "
                                        "ON CONFLICT (state_key) DO UPDATE SET "
                                        "last_qa_id = EXCLUDED.last_qa_id, "
                                        "topic_count = EXCLUDED.topic_count, "
                                        "failed_qa_ids = EXCLUDED.failed_qa_ids, "
                                        "updated_at = NOW()",
                                        (
                                            "default",
                                            int(new_max_qa),
                                            len(updated_dossiers),
                                            json.dumps(list(report.failed_qa_ids)),
                                        ),
                                    )
                            if manual_tx:
                                cur.execute("COMMIT")
                        except Exception:
                            if manual_tx:
                                try:
                                    cur.execute("ROLLBACK")
                                except Exception:
                                    pass
                            raise
                    if not manual_tx and callable(getattr(conn, "commit", None)):
                        conn.commit()
            if mirror_status == "ok":
                try:
                    save_dossiers(dossiers_path, updated_dossiers)
                except OSError:
                    if not has_pg_claims:
                        raise
                    mirror_status = "committed_mirror_refresh_failed"
                    logger.warning("Topic V2 claims committed; optional dossier mirror refresh failed")
            _atomic_write_json(
                state_path,
                {
                    "last_qa_id": int(new_max_qa),
                    "baseline_initialized": True,
                    "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "topic_count": len(updated_dossiers),
                    "failed_qa_ids": list(report.failed_qa_ids),
                    "reprocess_qa_ids": remaining_reprocess_qa_ids,
                    "dead_letter_qa_ids": dead_letter_qa_ids,
                    "qa_failure_counts": {str(k): int(v) for k, v in qa_failure_counts.items()},
                    "qa_truncation_counts": {str(k): int(v) for k, v in qa_truncation_counts.items()},
                },
            )
            if state_dir and (report.superseded_claims > 0 or int(getattr(report, "evolved_topics", 0) or 0) > 0):
                try:
                    from .derived_dependency import request_derived_rebuild

                    changed_tids = [
                        d.topic_id
                        for d in claims_sync_dossiers
                        if any(
                            str(getattr(s, "reason", "") or "").strip() != "compacted_duplicate"
                            for s in d.superseded_claims
                        )
                    ]
                    if changed_tids:
                        request_derived_rebuild(
                            Path(state_dir),
                            reason="topic_v2_claim_superseded",
                            topic_id=changed_tids[0],
                        )
                except Exception as exc:
                    logger.debug("Topic V2 derived rebuild request skipped: %s", exc)

        return {
            "dry_run": bool(dry_run),
            "previous_last_qa_id": last_qa_id,
            "new_last_qa_id": int(new_max_qa),
            "processed_qas": report.processed_qas,
            "created_topics": report.created_topics,
            "updated_topics": report.updated_topics,
            "superseded_claims": report.superseded_claims,
            "skipped_qas": report.skipped_qas,
            "upserted_topics": 0 if dry_run else len(changed_dossiers),
            "upserted_claims": 0 if dry_run else upserted_claims,
            "migrated_claim_topics": 0 if dry_run else len(claims_backfill_ids),
            "claims_store": claims_store,
            "mirror_status": mirror_status,
            "initialized_baseline": initialized_baseline,
            "pending_incomplete_qa_ids": pending_incomplete_qa_ids,
            "failed_qa_ids": list(report.failed_qa_ids),
            "reprocessed_qa_ids": sorted(set(succeeded_reprocess_ids)),
            "remaining_reprocess_qa_ids": remaining_reprocess_qa_ids,
            "dead_letter_qa_ids": dead_letter_qa_ids,
            "newly_dead_lettered_qa_ids": newly_dead_lettered,
        }


def _read_pg_topic_v2_state_summary(
    pg: Any,
    *,
    local_last_qa: int = 0,
    now: datetime | float | int | None = None,
) -> dict[str, Any]:
    """Read-only PG summary for Topic V2 state, claims-store status, and QA backlog."""
    if pg is None:
        return {}
    try:
        with _pg_conn_ctx(pg) as conn:
            if conn is None:
                return {"claims_store": "degraded", "pg_error": "no_conn"}
            with conn.cursor() as cur:
                has_claims = _has_pg_claims_tables(cur)
                has_state = _has_pg_state_table(cur)
                claims_store = "pg" if (has_claims and has_state) else "degraded"
                pg_state_present = False
                pg_last_qa = int(local_last_qa)
                failed_qa_ids: list[int] = []
                reprocess_qa_ids: list[int] = []
                dead_letter_qa_ids: list[int] = []
                reprocess_count: int | None = None
                dead_letter_count: int | None = None
                updated_at = ""

                if has_state:
                    try:
                        cur.execute(
                            "SELECT last_qa_id, COALESCE(failed_qa_ids, '[]'::jsonb), "
                            "COALESCE(reprocess_qa_ids, '[]'::jsonb), "
                            "COALESCE(dead_letter_qa_ids, '[]'::jsonb), updated_at "
                            "FROM public.topic_v2_state WHERE state_key = %s",
                            ("default",),
                        )
                        srow = cur.fetchone()
                        if srow is not None and srow[0] is not None:
                            pg_last_qa = int(srow[0])
                            failed_qa_ids = _parse_reprocess_qa_ids(srow[1] if len(srow) > 1 else [])
                            reprocess_qa_ids = _parse_reprocess_qa_ids(srow[2] if len(srow) > 2 else [])
                            dead_letter_qa_ids = _parse_reprocess_qa_ids(srow[3] if len(srow) > 3 else [])
                            reprocess_count = len(reprocess_qa_ids)
                            dead_letter_count = len(dead_letter_qa_ids)
                            updated_at = _format_iso_ts(srow[4]) if len(srow) > 4 and srow[4] is not None else ""
                            pg_state_present = True
                    except Exception:
                        if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                            try:
                                conn.rollback()
                            except Exception:
                                pass
                        try:
                            cur.execute(
                                "SELECT last_qa_id, COALESCE(failed_qa_ids, '[]'::jsonb), "
                                "COALESCE(reprocess_qa_ids, '[]'::jsonb), updated_at "
                                "FROM public.topic_v2_state WHERE state_key = %s",
                                ("default",),
                            )
                            srow = cur.fetchone()
                            if srow is not None and srow[0] is not None:
                                pg_last_qa = int(srow[0])
                                failed_qa_ids = _parse_reprocess_qa_ids(srow[1] if len(srow) > 1 else [])
                                reprocess_qa_ids = _parse_reprocess_qa_ids(srow[2] if len(srow) > 2 else [])
                                reprocess_count = len(reprocess_qa_ids)
                                updated_at = _format_iso_ts(srow[3]) if len(srow) > 3 and srow[3] is not None else ""
                                pg_state_present = True
                        except Exception:
                            if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                                try:
                                    conn.rollback()
                                except Exception:
                                    pass
                            try:
                                cur.execute(
                                    "SELECT last_qa_id, COALESCE(failed_qa_ids, '[]'::jsonb), updated_at "
                                    "FROM public.topic_v2_state WHERE state_key = %s",
                                    ("default",),
                                )
                                srow = cur.fetchone()
                                if srow is not None and srow[0] is not None:
                                    pg_last_qa = int(srow[0])
                                    failed_qa_ids = _parse_reprocess_qa_ids(srow[1] if len(srow) > 1 else [])
                                    updated_at = _format_iso_ts(srow[2]) if len(srow) > 2 and srow[2] is not None else ""
                                    pg_state_present = True
                            except Exception:
                                if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                                    try:
                                        conn.rollback()
                                    except Exception:
                                        pass
                                pg_state_present = False

                eff_last_qa = pg_last_qa if pg_state_present else int(local_last_qa)
                qa_head_id: int | None = None
                backlog: int | None = None
                oldest_backlog_at = ""
                backlog_age_s: float | None = None
                try:
                    _tv2_h_scope_and = _qa_unscoped_sql_and(cur)
                    cur.execute(
                        "SELECT COALESCE(MAX(id), 0) FROM qa_pairs "
                        "WHERE COALESCE(BTRIM(answer), '') <> '' "
                        "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%'"
                        f"{_tv2_h_scope_and}"
                    )
                    hrow = cur.fetchone()
                    if hrow is not None and hrow[0] is not None:
                        qa_head_id = int(hrow[0])
                    brow = None
                    try:
                        cur.execute(
                            "SELECT COUNT(*), MIN(COALESCE(created_at, timestamp)) FROM qa_pairs "
                            "WHERE id > %s "
                            "AND COALESCE(BTRIM(answer), '') <> '' "
                            "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%'"
                            f"{_tv2_h_scope_and}",
                            (eff_last_qa,),
                        )
                        brow = cur.fetchone()
                    except Exception:
                        if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                            try:
                                conn.rollback()
                            except Exception:
                                pass
                        try:
                            cur.execute(
                                "SELECT COUNT(*), MIN(created_at) FROM qa_pairs "
                                "WHERE id > %s "
                                "AND COALESCE(BTRIM(answer), '') <> '' "
                                "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%'"
                                f"{_tv2_h_scope_and}",
                                (eff_last_qa,),
                            )
                            brow = cur.fetchone()
                        except Exception:
                            if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                                try:
                                    conn.rollback()
                                except Exception:
                                    pass
                            cur.execute(
                                "SELECT COUNT(*) FROM qa_pairs "
                                "WHERE id > %s "
                                "AND COALESCE(BTRIM(answer), '') <> '' "
                                "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%'"
                                f"{_tv2_h_scope_and}",
                                (eff_last_qa,),
                            )
                            brow = cur.fetchone()
                    if brow is not None and brow[0] is not None:
                        backlog = int(brow[0])
                        if backlog == 0:
                            backlog_age_s = 0.0
                        elif len(brow) > 1 and brow[1] is not None:
                            oldest_backlog_at = _format_iso_ts(brow[1])
                            oldest_dt = _parse_iso_ts(oldest_backlog_at)
                            if oldest_dt is not None:
                                backlog_age_s = round(
                                    max(0.0, (_coerce_utc_now(now) - oldest_dt).total_seconds()),
                                    1,
                                )
                except Exception:
                    if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                        try:
                            conn.rollback()
                        except Exception:
                            pass
                    qa_head_id = None
                    backlog = None
                    oldest_backlog_at = ""
                    backlog_age_s = None

                return {
                    "claims_store": claims_store,
                    "pg_state_present": pg_state_present,
                    "last_qa_id": pg_last_qa,
                    "failed_qa_ids": failed_qa_ids,
                    "reprocess_qa_ids": reprocess_qa_ids,
                    "dead_letter_qa_ids": dead_letter_qa_ids,
                    "reprocess_count": reprocess_count,
                    "dead_letter_count": dead_letter_count,
                    "updated_at": updated_at,
                    "qa_head_id": qa_head_id,
                    "backlog": backlog,
                    "oldest_backlog_at": oldest_backlog_at,
                    "backlog_age_s": backlog_age_s,
                }
    except Exception as exc:
        return {"claims_store": "degraded", "pg_error": str(exc)[:160]}


def legacy_candidate_topic_ids(
    cur: Any, topic_ids: Sequence[str] | None = None, *, limit: int | None = None,
) -> set[str]:
    """Quarantine pre-fix stored projections until the next Topic V2 writer run."""
    if topic_ids is not None and not topic_ids:
        return set()
    where = " AND t.topic_id = ANY(%s)" if topic_ids is not None else ""
    params: tuple[Any, ...] = ('"candidate_safe":true',)
    if topic_ids is not None:
        params += (list(topic_ids),)
    if limit is not None:
        where += " LIMIT %s"
        params += (limit,)
    cur.execute(
        "SELECT DISTINCT t.topic_id FROM public.topics t "
        "JOIN public.topic_claims c ON c.topic_id = t.topic_id AND c.kind = 'candidate' "
        "WHERE t.status = 'active' AND c.status = 'active' "
        "AND strpos(split_part(COALESCE(t.body, ''), chr(10), 1), %s) = 0"
        + where,
        params,
    )
    return {str(r[0]) for r in cur.fetchall() if r and r[0] is not None}


def has_topic_v2_pending_work(pg: Any, state_dir: str | Path) -> bool:
    """Lightweight read-only PG probe for pending new or due-reprocess Topic V2 QAs."""
    if pg is None:
        return False
    root = Path(state_dir)
    state_path = root / "topic_v2_state.json"
    local_last_qa, _ = _parse_local_topic_v2_state(state_path)
    _, local_dl = _read_local_failure_state(state_path)
    local_reprocess = _read_local_reprocess_qa_ids(state_path)

    try:
        with _pg_conn_ctx(pg) as conn:
            if conn is None:
                return False
            with conn.cursor() as cur:
                if _has_pg_claims_tables(cur) and legacy_candidate_topic_ids(cur, limit=1):
                    return True
                pg_state_present = False
                pg_last_qa = int(local_last_qa)
                pg_reprocess: list[int] = []
                pg_dl: list[int] = []

                if _has_pg_state_table(cur):
                    try:
                        cur.execute(
                            "SELECT last_qa_id, COALESCE(reprocess_qa_ids, '[]'::jsonb), "
                            "COALESCE(dead_letter_qa_ids, '[]'::jsonb) "
                            "FROM public.topic_v2_state WHERE state_key = %s",
                            ("default",),
                        )
                        srow = cur.fetchone()
                        if srow is not None and srow[0] is not None:
                            pg_last_qa = int(srow[0])
                            pg_reprocess = _parse_reprocess_qa_ids(srow[1] if len(srow) > 1 else [])
                            pg_dl = _parse_reprocess_qa_ids(srow[2] if len(srow) > 2 else [])
                            pg_state_present = True
                    except Exception:
                        if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                            try:
                                conn.rollback()
                            except Exception:
                                pass
                        try:
                            cur.execute(
                                "SELECT last_qa_id, COALESCE(reprocess_qa_ids, '[]'::jsonb) "
                                "FROM public.topic_v2_state WHERE state_key = %s",
                                ("default",),
                            )
                            srow = cur.fetchone()
                            if srow is not None and srow[0] is not None:
                                pg_last_qa = int(srow[0])
                                pg_reprocess = _parse_reprocess_qa_ids(srow[1] if len(srow) > 1 else [])
                                pg_state_present = True
                        except Exception:
                            if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                                try:
                                    conn.rollback()
                                except Exception:
                                    pass
                            try:
                                cur.execute(
                                    "SELECT last_qa_id FROM public.topic_v2_state WHERE state_key = %s",
                                    ("default",),
                                )
                                srow = cur.fetchone()
                                if srow is not None and srow[0] is not None:
                                    pg_last_qa = int(srow[0])
                                    pg_state_present = True
                            except Exception:
                                if getattr(conn, "autocommit", None) is not True and callable(getattr(conn, "rollback", None)):
                                    try:
                                        conn.rollback()
                                    except Exception:
                                        pass
                                pg_state_present = False

                eff_last_qa = pg_last_qa if pg_state_present else int(local_last_qa)
                eff_reprocess = pg_reprocess if pg_state_present else local_reprocess
                dead_letters = sorted(set(local_dl) | set(pg_dl))
                dead_letter_set = set(dead_letters)

                _tv2_p_scope_and = _qa_unscoped_sql_and(cur)
                if dead_letters:
                    cur.execute(
                        "SELECT 1 FROM qa_pairs "
                        "WHERE id > %s "
                        "AND COALESCE(BTRIM(answer), '') <> '' "
                        "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%' "
                        "AND NOT (id = ANY(%s::bigint[])) "
                        f"{_tv2_p_scope_and} "
                        "LIMIT 1",
                        (eff_last_qa, dead_letters),
                    )
                else:
                    cur.execute(
                        "SELECT 1 FROM qa_pairs "
                        "WHERE id > %s "
                        "AND COALESCE(BTRIM(answer), '') <> '' "
                        "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%' "
                        f"{_tv2_p_scope_and} "
                        "LIMIT 1",
                        (eff_last_qa,),
                    )
                if cur.fetchone() is not None:
                    return True

                due_reprocess = [
                    q for q in eff_reprocess
                    if q <= eff_last_qa and q not in dead_letter_set
                ]
                if due_reprocess:
                    cur.execute(
                        "SELECT 1 FROM qa_pairs "
                        "WHERE id = ANY(%s::bigint[]) "
                        "AND COALESCE(BTRIM(answer), '') <> '' "
                        "AND COALESCE(session_id, '') NOT LIKE '%%.trajectory%%' "
                        f"{_tv2_p_scope_and} "
                        "LIMIT 1",
                        (due_reprocess,),
                    )
                    if cur.fetchone() is not None:
                        return True
                return False
    except Exception:
        return False


def inspect_dossiers_summary(
    state_dir: str | Path,
    *,
    pg: Any = None,
    now: datetime | float | int | None = None,
) -> dict[str, Any]:
    """Return a concise JSON-serializable snapshot of persisted Topic V2 state."""
    root = Path(state_dir)
    state_path = root / "topic_v2_state.json"
    dossiers_path = root / "topic_v2_dossiers.json"

    state: dict[str, Any] = {}
    if state_path.is_file():
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                state = raw
        except Exception:
            state = {}

    local_last_qa = int(state.get("last_qa_id") or 0)
    local_updated_at = str(state.get("updated_at") or "")
    failed_qa_ids = _parse_reprocess_qa_ids(state.get("failed_qa_ids"))
    reprocess_qa_ids = _parse_reprocess_qa_ids(state.get("reprocess_qa_ids"))
    qa_failure_counts, local_dead_letters = _read_local_failure_state(state_path)
    qa_truncation_counts = _read_local_truncation_counts(state_path)
    dead_letter_qa_ids = list(local_dead_letters)

    claims_store = "local_only"
    qa_head_id: int | None = None
    backlog: int | None = None
    oldest_backlog_at = ""
    backlog_age_s: float | None = None
    pg_error = ""
    last_qa_id = local_last_qa
    updated_at = local_updated_at

    if pg is not None:
        pg_info = _read_pg_topic_v2_state_summary(pg, local_last_qa=local_last_qa, now=now)
        claims_store = str(pg_info.get("claims_store") or "degraded")
        qa_head_id = pg_info.get("qa_head_id")
        backlog = pg_info.get("backlog")
        oldest_backlog_at = str(pg_info.get("oldest_backlog_at") or "")
        backlog_age_s = pg_info.get("backlog_age_s")
        pg_error = str(pg_info.get("pg_error") or "")
        if pg_info.get("pg_state_present"):
            last_qa_id = int(pg_info.get("last_qa_id") or 0)
            failed_qa_ids = list(pg_info.get("failed_qa_ids") or [])
            reprocess_qa_ids = list(pg_info.get("reprocess_qa_ids") or [])
            if pg_info.get("updated_at"):
                updated_at = str(pg_info["updated_at"])
        dead_letter_qa_ids = sorted(set(local_dead_letters) | set(pg_info.get("dead_letter_qa_ids") or []))

    dossiers = load_dossiers(dossiers_path)
    out: dict[str, Any] = {
        "state_dir": str(root),
        "last_qa_id": last_qa_id,
        "updated_at": updated_at,
        "topic_count": len(dossiers),
        "claims_store": claims_store,
        "qa_head_id": qa_head_id,
        "backlog": backlog,
        "oldest_backlog_at": oldest_backlog_at,
        "backlog_age_s": backlog_age_s,
        "failed_qa_ids": failed_qa_ids,
        "reprocess_qa_ids": reprocess_qa_ids,
        "dead_letter_qa_ids": dead_letter_qa_ids,
        "qa_failure_counts": {str(k): int(v) for k, v in sorted(qa_failure_counts.items())},
        "qa_truncation_counts": {str(k): int(v) for k, v in sorted(qa_truncation_counts.items())},
        "topics": [
            {
                "topic_id": d.topic_id,
                "title": d.title,
                "last_evidence_qa_id": int(d.last_evidence_qa_id),
                "current_claims_count": len(d.current_claims),
                "superseded_claims_count": len(d.superseded_claims),
                "summary": d.summary,
            }
            for d in dossiers
        ],
    }
    if pg_error:
        out["pg_error"] = pg_error
    return out


def inspect_topic_hygiene(
    pg: Any,
    *,
    bloat_claim_threshold: int = 40,
    top_n: int = 10,
) -> dict[str, Any]:
    """SELECT-only inspection of Topic V2 claim bloat & temporal coverage."""
    threshold = max(1, int(bloat_claim_threshold))
    lim = max(1, int(top_n))
    if pg is None:
        return {"available": False, "reason": "pg_unavailable"}
    try:
        with _pg_conn_ctx(pg) as conn:
            if conn is None:
                return {"available": False, "reason": "pg_unavailable"}
            with conn.cursor() as cur:
                cur.execute("SELECT to_regclass('public.topic_claims')")
                reg = cur.fetchone()
                if not reg or reg[0] is None:
                    return {"available": False, "reason": "topic_claims_missing"}

                cur.execute(
                    "SELECT "
                    "COUNT(DISTINCT topic_id), "
                    "COUNT(*) FILTER (WHERE status = 'active'), "
                    "COUNT(*) FILTER (WHERE status = 'superseded'), "
                    "COUNT(*) FILTER (WHERE status = 'retracted'), "
                    "COUNT(*) FILTER (WHERE effective_at IS NOT NULL) "
                    "FROM public.topic_claims"
                )
                agg = cur.fetchone() or (0, 0, 0, 0, 0)
                topics_with_claims = int(agg[0] or 0)
                active_total = int(agg[1] or 0)
                superseded_total = int(agg[2] or 0)
                retracted_total = int(agg[3] or 0)
                effective_at_count = int(agg[4] or 0)
                total_claims = active_total + superseded_total + retracted_total

                cur.execute(
                    "SELECT c.topic_id, COALESCE(t.title, ''), "
                    "COUNT(*) FILTER (WHERE c.status = 'active') AS active_cnt, "
                    "COUNT(*) FILTER (WHERE c.status = 'superseded') AS sup_cnt "
                    "FROM public.topic_claims c "
                    "LEFT JOIN public.topics t ON t.topic_id = c.topic_id "
                    "GROUP BY c.topic_id, t.title "
                    "HAVING COUNT(*) FILTER (WHERE c.status = 'active') >= %s "
                    "ORDER BY active_cnt DESC, c.topic_id ASC "
                    "LIMIT %s",
                    (threshold, lim),
                )
                bloated_rows = cur.fetchall() or []

                cur.execute(
                    "SELECT COALESCE(MAX(cnt), 0) FROM ("
                    "  SELECT COUNT(*) AS cnt FROM public.topic_claims "
                    "  WHERE status = 'active' GROUP BY topic_id"
                    ") sub"
                )
                max_row = cur.fetchone()
                max_active = int((max_row[0] if max_row else 0) or 0)

                cur.execute(
                    "SELECT COUNT(*) FROM ("
                    "  SELECT topic_id FROM public.topic_claims "
                    "  WHERE status = 'active' GROUP BY topic_id HAVING COUNT(*) >= %s"
                    ") b",
                    (threshold,),
                )
                bloat_cnt_row = cur.fetchone()
                bloated_count = int((bloat_cnt_row[0] if bloat_cnt_row else 0) or 0)

        avg_active = round(active_total / topics_with_claims, 2) if topics_with_claims > 0 else 0.0
        eff_cov = round(effective_at_count / total_claims, 4) if total_claims > 0 else 0.0
        return {
            "available": True,
            "total_topics_with_claims": topics_with_claims,
            "active_claims_total": active_total,
            "superseded_claims_total": superseded_total,
            "retracted_claims_total": retracted_total,
            "avg_active_claims_per_topic": avg_active,
            "max_active_claims_in_topic": max_active,
            "bloat_claim_threshold": threshold,
            "bloated_topic_count": bloated_count,
            "bloated_topics": [
                {
                    "topic_id": str(r[0]),
                    "title": str(r[1] or ""),
                    "active_claims": int(r[2] or 0),
                    "superseded_claims": int(r[3] or 0),
                }
                for r in bloated_rows
            ],
            "effective_at_count": effective_at_count,
            "effective_at_coverage": eff_cov,
        }
    except Exception as exc:
        return {"available": False, "reason": str(exc)[:120]}


def get_topic_v2_health_snapshot(
    cfg: Any = None,
    *,
    pg: Any = None,
    core: Any = None,
    state_dir: str | Path | None = None,
    now: datetime | float | int | None = None,
    backlog_stale_s: float | None = None,
) -> dict[str, Any]:
    """Return a compact Topic V2 health/observability snapshot (no full topic list)."""
    if cfg is None:
        enabled = True
    elif isinstance(cfg, Mapping):
        enabled = bool((cfg.get("prefetch") or {}).get("topic_v2_mode", True))
    else:
        pf = getattr(cfg, "prefetch", None)
        enabled = bool(getattr(pf, "topic_v2_mode", True)) if pf is not None else True

    if state_dir is not None:
        eff_dir = Path(state_dir)
    else:
        from .config import _resolve_data_dir

        eff_dir = Path(_resolve_data_dir(cfg))

    summary = inspect_dossiers_summary(eff_dir, pg=pg, now=now)
    worker_info: dict[str, Any] | None = None
    if core is not None:
        worker_thread = getattr(core, "_topic_v2_worker", None)
        busy_ev = getattr(core, "_topic_v2_busy", None)
        paused_reason = str(getattr(core, "_topic_v2_paused_reason", "") or "")
        worker_info = {
            "alive": bool(worker_thread is not None and worker_thread.is_alive()),
            "busy": bool(busy_ev is not None and busy_ev.is_set()),
            "paused": bool(paused_reason),
            "paused_reason": paused_reason,
            "pending_recovery": bool(getattr(core, "_topic_v2_pending_recovery", False)),
        }

    claims_store = str(summary.get("claims_store") or "local_only")
    dead_letters = list(summary.get("dead_letter_qa_ids") or [])
    failed_qas = list(summary.get("failed_qa_ids") or [])
    pg_error = str(summary.get("pg_error") or "")
    backlog = summary.get("backlog")
    oldest_backlog_at = str(summary.get("oldest_backlog_at") or "")
    backlog_age_s = summary.get("backlog_age_s")
    eff_stale_s = (
        max(0.0, float(backlog_stale_s))
        if backlog_stale_s is not None
        else _resolve_topic_v2_backlog_stale_s(cfg)
    )
    stale_backlog = bool(
        eff_stale_s > 0.0
        and isinstance(backlog, int)
        and not isinstance(backlog, bool)
        and backlog > 0
        and backlog_age_s is not None
        and float(backlog_age_s) >= eff_stale_s
    )

    degraded_reasons: list[str] = []
    if claims_store == "degraded":
        degraded_reasons.append("claims_store_degraded")
    if dead_letters:
        degraded_reasons.append("dead_letters")
    if failed_qas:
        degraded_reasons.append("failed_qas")
    if pg_error:
        degraded_reasons.append("pg_error")
    if stale_backlog:
        degraded_reasons.append("stale_backlog")

    if not enabled:
        status = "disabled"
    elif worker_info is not None and worker_info["paused"]:
        status = "paused"
    elif degraded_reasons:
        status = "degraded"
    else:
        status = "ok"

    out: dict[str, Any] = {
        "enabled": enabled,
        "status": status,
        "claims_store": claims_store,
        "last_qa_id": int(summary.get("last_qa_id") or 0),
        "qa_head_id": summary.get("qa_head_id"),
        "backlog": backlog,
        "oldest_backlog_at": oldest_backlog_at,
        "backlog_age_s": backlog_age_s,
        "backlog_stale_threshold_s": eff_stale_s,
        "stale_backlog": stale_backlog,
        "degraded_reasons": degraded_reasons,
        "topic_count": int(summary.get("topic_count") or 0),
        "failed_qa_ids": failed_qas,
        "reprocess_qa_ids": list(summary.get("reprocess_qa_ids") or []),
        "dead_letter_qa_ids": dead_letters,
        "dead_letter_count": len(dead_letters),
        "qa_failure_counts": dict(summary.get("qa_failure_counts") or {}),
        "qa_truncation_counts": dict(summary.get("qa_truncation_counts") or {}),
        "updated_at": str(summary.get("updated_at") or ""),
    }
    if worker_info is not None:
        out["worker"] = worker_info
    if pg_error:
        out["pg_error"] = pg_error
    if pg is not None:
        hyg = inspect_topic_hygiene(pg)
        if hyg.get("available"):
            out["hygiene"] = hyg
    return out


def retry_dead_letter_qas(
    pg: Any,
    state_dir: str | Path,
    qa_ids: Sequence[int] | None = None,
    *,
    all_dead_letters: bool = False,
    dry_run: bool = False,
    core: Any = None,
    wake: bool = True,
) -> dict[str, Any]:
    """Move dead-lettered QA IDs back into the Topic V2 reprocess queue."""
    root = Path(state_dir)
    state_path = root / "topic_v2_state.json"
    dir_lock = _get_state_dir_lock(root)

    with dir_lock, _state_dir_file_lock(root):
        local_raw: dict[str, Any] = {}
        if state_path.is_file():
            try:
                loaded = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    local_raw = loaded
            except Exception:
                local_raw = {}

        local_last_qa, _ = _parse_local_topic_v2_state(state_path)
        qa_failure_counts, local_dl = _read_local_failure_state(state_path)
        qa_truncation_counts = _read_local_truncation_counts(state_path)
        local_reprocess = _read_local_reprocess_qa_ids(state_path)

        pg_info = _read_pg_topic_v2_state_summary(pg, local_last_qa=local_last_qa) if pg is not None else {}
        pg_dl = list(pg_info.get("dead_letter_qa_ids") or [])
        pg_reprocess = list(pg_info.get("reprocess_qa_ids") or [])
        pg_state_present = bool(pg_info.get("pg_state_present"))

        current_dl = sorted(set(local_dl) | set(pg_dl))
        current_reprocess = sorted(set(pg_reprocess if pg_state_present else local_reprocess))

        if all_dead_letters:
            to_retry = list(current_dl)
            not_in_dl: list[int] = []
        else:
            requested = sorted({int(q) for q in (qa_ids or []) if int(q) > 0})
            dl_set = set(current_dl)
            to_retry = [q for q in requested if q in dl_set]
            not_in_dl = [q for q in requested if q not in dl_set]

        retry_set = set(to_retry)
        remaining_dl = [q for q in current_dl if q not in retry_set]
        next_reprocess = sorted(set(current_reprocess) | retry_set)
        pg_updated = False

        if not dry_run and to_retry:
            if pg is not None:
                with _pg_conn_ctx(pg) as conn:
                    if conn is not None:
                        manual_tx = getattr(conn, "autocommit", None) is True
                        with conn.cursor() as cur:
                            if _has_pg_state_table(cur):
                                if manual_tx:
                                    cur.execute("BEGIN")
                                try:
                                    ver_inc = json.dumps({str(q): 1 for q in to_retry})
                                    try:
                                        cur.execute(
                                            "INSERT INTO public.topic_v2_state "
                                            "(state_key, last_qa_id, topic_count, failed_qa_ids, reprocess_qa_ids, reprocess_qa_versions, dead_letter_qa_ids, updated_at) "
                                            "VALUES (%s, %s, 0, '[]'::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, NOW()) "
                                            "ON CONFLICT (state_key) DO UPDATE SET "
                                            "dead_letter_qa_ids = %s::jsonb, "
                                            "reprocess_qa_ids = COALESCE(("
                                            "    SELECT jsonb_agg(DISTINCT val ORDER BY val) "
                                            "    FROM jsonb_array_elements("
                                            "        COALESCE(public.topic_v2_state.reprocess_qa_ids, '[]'::jsonb) || %s::jsonb"
                                            "    ) AS val"
                                            "), '[]'::jsonb), "
                                            "reprocess_qa_versions = COALESCE(public.topic_v2_state.reprocess_qa_versions, '{}'::jsonb) || ("
                                            "    SELECT COALESCE(jsonb_object_agg(kv.key, to_jsonb("
                                            "        COALESCE((public.topic_v2_state.reprocess_qa_versions ->> kv.key)::bigint, 0) + kv.value::bigint"
                                            "    )), '{}'::jsonb) "
                                            "    FROM jsonb_each_text(%s::jsonb) AS kv(key, value)"
                                            "), "
                                            "updated_at = NOW()",
                                            (
                                                "default",
                                                int(local_last_qa),
                                                json.dumps(next_reprocess),
                                                ver_inc,
                                                json.dumps(remaining_dl),
                                                json.dumps(remaining_dl),
                                                json.dumps(to_retry),
                                                ver_inc,
                                            ),
                                        )
                                    except Exception:
                                        if manual_tx:
                                            cur.execute("ROLLBACK")
                                            cur.execute("BEGIN")
                                        else:
                                            conn.rollback()
                                        try:
                                            cur.execute(
                                                "UPDATE public.topic_v2_state "
                                                "SET reprocess_qa_ids = COALESCE(("
                                                "    SELECT jsonb_agg(DISTINCT val ORDER BY val) "
                                                "    FROM jsonb_array_elements("
                                                "        COALESCE(public.topic_v2_state.reprocess_qa_ids, '[]'::jsonb) || %s::jsonb"
                                                "    ) AS val"
                                                "), '[]'::jsonb), "
                                                "reprocess_qa_versions = COALESCE(public.topic_v2_state.reprocess_qa_versions, '{}'::jsonb) || ("
                                                "    SELECT COALESCE(jsonb_object_agg(kv.key, to_jsonb("
                                                "        COALESCE((public.topic_v2_state.reprocess_qa_versions ->> kv.key)::bigint, 0) + kv.value::bigint"
                                                "    )), '{}'::jsonb) "
                                                "    FROM jsonb_each_text(%s::jsonb) AS kv(key, value)"
                                                "), "
                                                "updated_at = NOW() "
                                                "WHERE state_key = %s",
                                                (json.dumps(to_retry), ver_inc, "default"),
                                            )
                                        except Exception:
                                            if manual_tx:
                                                cur.execute("ROLLBACK")
                                                cur.execute("BEGIN")
                                            else:
                                                conn.rollback()
                                            cur.execute(
                                                "UPDATE public.topic_v2_state "
                                                "SET reprocess_qa_ids = COALESCE(("
                                                "    SELECT jsonb_agg(DISTINCT val ORDER BY val) "
                                                "    FROM jsonb_array_elements("
                                                "        COALESCE(public.topic_v2_state.reprocess_qa_ids, '[]'::jsonb) || %s::jsonb"
                                                "    ) AS val"
                                                "), '[]'::jsonb), "
                                                "updated_at = NOW() "
                                                "WHERE state_key = %s",
                                                (json.dumps(to_retry), "default"),
                                            )
                                    if manual_tx:
                                        cur.execute("COMMIT")
                                    pg_updated = True
                                except Exception:
                                    if manual_tx:
                                        try:
                                            cur.execute("ROLLBACK")
                                        except Exception:
                                            pass
                                    raise
                        if not manual_tx and pg_updated and callable(getattr(conn, "commit", None)):
                            conn.commit()

            for qid in to_retry:
                qa_failure_counts.pop(qid, None)
                qa_truncation_counts.pop(qid, None)
            local_failed = [q for q in _parse_reprocess_qa_ids(local_raw.get("failed_qa_ids")) if q not in retry_set]
            updated_local = dict(local_raw)
            updated_local["last_qa_id"] = int(pg_info.get("last_qa_id") if pg_state_present else local_last_qa)
            updated_local["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            updated_local["failed_qa_ids"] = local_failed
            updated_local["reprocess_qa_ids"] = next_reprocess
            updated_local["dead_letter_qa_ids"] = remaining_dl
            updated_local["qa_failure_counts"] = {str(k): int(v) for k, v in qa_failure_counts.items()}
            updated_local["qa_truncation_counts"] = {str(k): int(v) for k, v in qa_truncation_counts.items()}
            _atomic_write_json(state_path, updated_local)

        worker_woken = False
        if not dry_run and to_retry and wake and core is not None:
            paused_reason = str(getattr(core, "_topic_v2_paused_reason", "") or "")
            reset_fn = getattr(core, "reset_topic_v2_worker_recovery", None)
            wake_fn = getattr(core, "wake_topic_v2_worker", None)
            if paused_reason and callable(reset_fn):
                res_w = reset_fn(wake=True)
                worker_woken = True if res_w is None else bool(res_w)
            elif callable(wake_fn):
                worker_woken = bool(wake_fn())
            elif callable(reset_fn):
                res_w = reset_fn(wake=True)
                worker_woken = True if res_w is None else bool(res_w)
            else:
                wake_ev = getattr(core, "_topic_v2_wake", None)
                if wake_ev is not None:
                    wake_ev.set()
                    worker_woken = True

        return {
            "dry_run": bool(dry_run),
            "retried_qa_ids": to_retry,
            "not_in_dead_letter": not_in_dl,
            "remaining_dead_letter_qa_ids": remaining_dl if not dry_run else current_dl,
            "reprocess_qa_ids": next_reprocess if not dry_run else current_reprocess,
            "pg_updated": pg_updated,
            "worker_woken": worker_woken,
        }


def _timeline_quotes(cur: Any, tid: str) -> dict:
    """Failure of the optional proof must not discard the loaded PG dossier."""
    from psycopg2 import Error as PgError

    from .topic_evidence import legacy_user_quotes

    savepoint = not cur.connection.autocommit
    if savepoint:
        cur.execute("SAVEPOINT topic_timeline_quote")
    try:
        return legacy_user_quotes(cur, [tid])
    except (PgError, ValueError, OverflowError) as exc:
        if savepoint:
            cur.execute("ROLLBACK TO SAVEPOINT topic_timeline_quote")
        logger.warning("topic_timeline: user quote verification unavailable (%s)", type(exc).__name__)
        return {}
    finally:
        if savepoint:
            cur.execute("RELEASE SAVEPOINT topic_timeline_quote")


def query_topic_claims_timeline(
    pg: Any,
    topic_id: str,
    *,
    as_of: str | None = None,
    from_ts: str | None = None,
    to_ts: str | None = None,
    basis: str = "recorded",
    known_at: str | None = None,
    state_dir: str | Path | None = None,
    include_user_quotes: bool = False,
    read_context: Any = None,
) -> dict[str, Any]:
    """Query Topic V2 claims temporally by ``as_of`` or ``[from_ts, to_ts]``."""
    from .active_memory_store import AS_OF_BASES, ERR_INVALID_REQUEST, _parse_as_of
    from .memory_scope import limits_recall
    from .revision_guard import is_misstatement_reason

    if read_context is not None and limits_recall(read_context):
        return {
            "success": False,
            "error_code": "SCOPE_UNAUTHORIZED",
            "error": "unauthorized historical topic read",
            "claims": [],
        }

    tid = str(topic_id or "").strip().removeprefix("topic_")
    if not tid:
        return {"success": False, "error_code": ERR_INVALID_REQUEST, "error": "topic_id 不能为空"}
    if basis not in AS_OF_BASES:
        return {"success": False, "error_code": ERR_INVALID_REQUEST, "error": f"basis 必须为 {list(AS_OF_BASES)} 之一"}
    has_interval = (from_ts is not None) or (to_ts is not None)
    if as_of is not None and has_interval:
        return {"success": False, "error_code": ERR_INVALID_REQUEST, "error": "as_of 不能与 from_ts/to_ts 同时使用"}
    if (from_ts is None) != (to_ts is None):
        return {"success": False, "error_code": ERR_INVALID_REQUEST, "error": "from_ts 和 to_ts 必须成对提供"}

    as_of_dt = None
    from_dt = None
    to_dt = None
    if as_of is not None:
        as_of_dt, err = _parse_as_of(as_of)
        if err is not None:
            return {"success": False, "error_code": ERR_INVALID_REQUEST, "error": err}
    elif has_interval:
        from_dt, err_f = _parse_as_of(from_ts)
        if err_f is not None:
            return {"success": False, "error_code": ERR_INVALID_REQUEST, "error": f"from_ts 无效: {err_f}"}
        to_dt, err_t = _parse_as_of(to_ts)
        if err_t is not None:
            return {"success": False, "error_code": ERR_INVALID_REQUEST, "error": f"to_ts 无效: {err_t}"}
        if from_dt > to_dt:
            return {"success": False, "error_code": ERR_INVALID_REQUEST, "error": "from_ts 不能晚于 to_ts"}

    recorded_windows: dict[str, tuple[str, str, str]] = {}
    known_dt = None
    if known_at is not None:
        if basis != "effective" or as_of_dt is None:
            return {"success": False, "error_code": ERR_INVALID_REQUEST, "error": "known_at requires as_of and basis='effective'"}
        known_dt, err = _parse_as_of(known_at)
        if err is not None:
            return {"success": False, "error_code": ERR_INVALID_REQUEST, "error": f"known_at: {err}"}
    dossier: TopicDossier | None = None
    quotes = {}
    if pg is not None:
        try:
            with _pg_conn_ctx(pg) as conn:
                if conn is not None:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT topic_id, title, summary, body, keywords, status "
                            "FROM public.topics WHERE topic_id = %s",
                            (tid,),
                        )
                        trow = cur.fetchone()
                        if trow is not None and _has_pg_claims_tables(cur):
                            rec, _ = _load_dossiers_from_pg_claims(
                                cur,
                                [{
                                    "topic_id": trow[0],
                                    "title": trow[1],
                                    "summary": trow[2],
                                    "body": trow[3],
                                    "keywords": trow[4] or [],
                                    "status": trow[5] or "active",
                                }],
                                recorded_windows=recorded_windows,
                            )
                            if rec:
                                dossier = rec[0]
                                if (
                                    include_user_quotes and not as_of_dt and not has_interval
                                    and any(c.kind == "legacy_seed" for c in dossier.current_claims)
                                ):
                                    quotes = _timeline_quotes(cur, tid)
        except Exception:
            dossier = None

    if dossier is None and state_dir is not None:
        dpath = Path(state_dir) / "topic_v2_dossiers.json"
        if dpath.is_file():
            for item in load_dossiers(dpath):
                if item.topic_id == tid:
                    dossier = item
                    break

    if dossier is None:
        return {"success": False, "error_code": "NOT_FOUND", "error": f"主题 {tid} 不存在"}

    entries: list[dict[str, Any]] = []
    by_cid: dict[str, dict[str, Any]] = {}
    for c in dossier.current_claims:
        entry = {
            "claim_id": c.claim_id,
            "text": c.text,
            "kind": c.kind or "fact",
            "status": "candidate" if c.kind == "candidate" else "active",
            "evidence_qa_ids": list(c.evidence_qa_ids),
            "updated_at": c.updated_at or dossier.last_evidence_at,
            "superseded_at": "",
            "effective_at": c.effective_at,
            "replaced_by_claim_id": "",
            "supersede_reason": "",
        }
        # A matching user turn is distinct from an asserted supports link.
        # Never copy a present-day lookup into a historical answer.
        quote = quotes.get((tid, c.claim_id))
        if quote and c.kind == "legacy_seed" and quote.text == c.text:
            entry["user_quote"] = {"qa_id": quote.qa_id, "spoken_at": quote.spoken_at}
        entries.append(entry)
        if c.claim_id:
            by_cid[c.claim_id] = entry

    for s in dossier.superseded_claims:
        entry = {
            "claim_id": s.claim_id,
            "text": s.text,
            "kind": s.kind or "decision",
            "status": "superseded",
            "evidence_qa_ids": list(s.evidence_qa_ids),
            "updated_at": s.superseded_at or dossier.last_evidence_at,
            "superseded_at": s.superseded_at,
            "effective_at": s.effective_at,
            "replaced_by_claim_id": s.replaced_by_claim_id,
            "supersede_reason": s.reason,
        }
        entries.append(entry)
        if s.claim_id:
            by_cid[s.claim_id] = entry

    for entry in entries:
        start_clock, end_clock, _ = recorded_windows.get(entry["claim_id"], ("", "", ""))
        entry["recorded_from"] = start_clock or None
        entry["recorded_until"] = end_clock or None

    if known_dt is not None:
        if not recorded_windows:
            return {"success": False, "error_code": "TOPIC_HISTORY_INDETERMINATE",
                    "error": "No authoritative PostgreSQL receipts for this topic."}
        visible = []
        for entry in entries:
            cid = entry["claim_id"]
            born, retired, payload = (
                _parse_iso_ts(v) for v in recorded_windows.get(cid, ("", "", ""))
            )
            if born is not None and born > known_dt:
                continue  # even the id/text of a later correction is not known
            if (born is None or payload is None or payload > known_dt
                    or (entry["status"] == "superseded" and retired is None)
                    or (entry["status"] == "active" and retired is not None)):
                return {
                    "success": False, "error_code": "TOPIC_HISTORY_INDETERMINATE",
                    "error": "No authoritative receipt for the claim state at the requested knowledge cutoff.",
                }
            was_retired = retired is not None and retired <= known_dt
            # Current evidence links, reason, topic title, update times, and
            # other mutable presentation metadata are not versioned. Exclude
            # them rather than pretending they were visible at known_dt.
            visible.append({
                "claim_id": cid, "text": entry["text"], "kind": entry["kind"],
                "effective_at": entry["effective_at"],
                "status": "superseded" if was_retired else "active",
                "replaced_by_claim_id": entry["replaced_by_claim_id"] if was_retired else "",
                "supersede_reason": entry["supersede_reason"] if was_retired else "",
            })
        entries = visible
        by_cid = {entry["claim_id"]: entry for entry in visible}
        # A successor may not be in this topic (merge/retirement). Do not
        # disclose an unproven link or infer an effective end from it.
        for entry in entries:
            if entry["replaced_by_claim_id"] not in by_cid:
                entry["replaced_by_claim_id"] = ""

    def _window_for(e: dict[str, Any]) -> tuple[datetime | None, datetime | None, bool]:
        if basis == "recorded":
            start = _parse_iso_ts(e["recorded_from"])
            end = _parse_iso_ts(e["recorded_until"]) if e["status"] == "superseded" else None
            return start, end, start is None or (e["status"] == "superseded" and end is None)
        start = _parse_iso_ts(e["effective_at"])
        if start is None:
            return None, None, True
        end = None
        if e["status"] == "superseded":
            rep = by_cid.get(e["replaced_by_claim_id"])
            end = _parse_iso_ts(rep["effective_at"]) if rep is not None else None
            if end is None:
                return start, None, True
        return start, end, False

    out: dict[str, Any] = {
        "success": True,
        "topic_id": dossier.topic_id,
        "title": dossier.title,
        "basis": basis,
        "claims": entries,
    }

    if known_dt is not None:
        out.pop("title", None)
        out["known_at"] = known_dt.isoformat()
    if as_of_dt is not None:
        active_at: list[dict[str, Any]] = []
        sup_before: list[dict[str, Any]] = []
        future: list[dict[str, Any]] = []
        indet: list[dict[str, Any]] = []
        misstated: list[dict[str, Any]] = []
        for e in entries:
            if e.get("kind") == "legacy_seed":
                indet.append(e)
                continue
            if e.get("status") == "superseded" and is_misstatement_reason(e.get("supersede_reason", "")):
                misstated.append(e)
                continue
            start, end, is_indet = _window_for(e)
            if start is not None and start > as_of_dt:
                future.append(e)
            elif is_indet or start is None:
                indet.append(e)
            elif end is not None and end <= as_of_dt:
                sup_before.append(e)
            else:
                active_at.append(e)
        out.update({
            "as_of": as_of_dt.isoformat(),
            "active_at_as_of": active_at,
            "superseded_before_as_of": sup_before,
            "future_claims": future,
            "indeterminate_claims": indet,
            "misstated_claims": misstated,
        })
    elif from_dt is not None and to_dt is not None:
        in_iv: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        indet_iv: list[dict[str, Any]] = []
        for e in entries:
            if e.get("kind") == "legacy_seed":
                indet_iv.append(e)
                continue
            start, end, is_indet = _window_for(e)
            if start is not None and start > to_dt:
                continue
            if is_indet or start is None:
                indet_iv.append(e)
                continue
            if (end is None or start < end) and (end is None or end > from_dt):
                in_iv.append(e)
            if (end is None or start < end) and from_dt <= start <= to_dt:
                events.append({
                    "event": "claim_started",
                    "at": start.isoformat(),
                    "claim_id": e["claim_id"],
                    "text": e["text"],
                })
            if end is not None and from_dt <= end <= to_dt:
                events.append({
                    "event": "claim_superseded",
                    "at": end.isoformat(),
                    "claim_id": e["claim_id"],
                    "replaced_by_claim_id": e["replaced_by_claim_id"],
                    "reason": e["supersede_reason"],
                })
        events.sort(key=lambda ev: (ev["at"], ev["event"], ev["claim_id"]))
        out.update({
            "from_ts": from_dt.isoformat(),
            "to_ts": to_dt.isoformat(),
            "claims_in_interval": in_iv,
            "events": events,
            "indeterminate_claims": indet_iv,
        })
    return out


_COMPACT_PUNCT_RE = re.compile(r"[\s`~!@#$%^&*()\-_=+\[\]{};:'\",.<>/?\\|，。！？；：、“”‘’（）【】《》]+")
_COMPACT_NUM_RE = re.compile(r"\b\d+(?:\.\d+)*\b")


def _normalize_claim_for_compaction(text: str) -> str:
    return _COMPACT_PUNCT_RE.sub("", str(text or "").strip().lower())


def _numeric_discriminators(text: str) -> set[str]:
    return set(_COMPACT_NUM_RE.findall(str(text or "")))


def _claim_pair_similarity(a_text: str, b_text: str) -> float:
    na = _normalize_claim_for_compaction(a_text)
    nb = _normalize_claim_for_compaction(b_text)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    a_nums = _numeric_discriminators(a_text)
    b_nums = _numeric_discriminators(b_text)
    if a_nums and b_nums and a_nums != b_nums:
        return 0.0
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    if len(shorter) >= 8 and shorter in longer and (len(shorter) / max(1, len(longer))) >= 0.70:
        return 0.90
    ta = _extract_tokens(a_text)
    tb = _extract_tokens(b_text)
    if len(ta) >= 3 and len(tb) >= 3:
        return len(ta & tb) / max(1, len(ta | tb))
    return 0.0


def _plan_topic_compaction_clusters(
    claims: Sequence[Mapping[str, Any]],
    *,
    similarity_threshold: float = 0.72,
) -> list[dict[str, Any]]:
    """Cluster exact/near-duplicate active claims in one topic with deterministic winners."""
    items = [dict(c) for c in (claims or ()) if str(c.get("claim_id") or "").strip()]
    n = len(items)
    if n < 2:
        return []

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    for i in range(n):
        ki = str(items[i].get("kind") or "fact").lower()
        ti = str(items[i].get("claim_text") or "")
        for j in range(i + 1, n):
            kj = str(items[j].get("kind") or "fact").lower()
            if ki != kj and "legacy_seed" not in (ki, kj):
                continue
            tj = str(items[j].get("claim_text") or "")
            if _claim_pair_similarity(ti, tj) >= similarity_threshold:
                _union(i, j)

    groups: dict[int, list[dict[str, Any]]] = {}
    for idx, item in enumerate(items):
        groups.setdefault(_find(idx), []).append(item)

    plans: list[dict[str, Any]] = []
    for _root, comp in sorted(groups.items()):
        if len(comp) < 2:
            continue
        # Deterministic winner: smallest claim_id breaks ties; higher priority attrs win.
        comp_sorted = sorted(comp, key=lambda c: str(c.get("claim_id") or ""))
        comp_sorted.sort(
            key=lambda c: (
                0 if str(c.get("kind") or "fact").lower() == "legacy_seed" else 1,
                len(c.get("evidence_qa_ids") or ()),
                1 if c.get("effective_at") else 0,
                str(c.get("effective_at") or ""),
                str(c.get("updated_at") or ""),
                len(str(c.get("claim_text") or "")),
            ),
            reverse=True,
        )
        winner = comp_sorted[0]
        losers = comp_sorted[1:]
        plans.append(
            {
                "winner_claim_id": str(winner["claim_id"]),
                "winner_text": str(winner.get("claim_text") or ""),
                "loser_claim_ids": [str(l["claim_id"]) for l in losers],
                "loser_texts": [str(l.get("claim_text") or "") for l in losers],
            }
        )
    return plans


def backfill_claims_effective_at(
    pg: Any,
    *,
    dry_run: bool = True,
    limit: int = 500,
    topic_id: str = "",
    now: datetime | None = None,
    allow_future: bool = False,
) -> dict[str, Any]:
    """Backfill ``topic_claims.effective_at`` strictly from verifiable dates/cues."""
    if pg is None:
        return {"available": False, "reason": "pg_unavailable", "dry_run": bool(dry_run)}
    lim = max(1, min(10000, int(limit or 500)))
    tid_filter = str(topic_id or "").strip()

    @contextlib.contextmanager
    def _maybe_lock():
        if dry_run:
            yield True
            return
        with _topic_write_guard(pg, skip_if_busy=True) as acquired:
            yield acquired

    try:
        with _maybe_lock() as lock_acquired:
            if not dry_run and not lock_acquired:
                return {
                    "available": True,
                    "dry_run": False,
                    "skipped_reason": "pg_advisory_lock_busy",
                    "scanned": 0,
                    "matched": 0,
                    "updated": 0,
                    "skipped_ambiguous": 0,
                    "samples": [],
                }
            with _pg_conn_ctx(pg) as conn:
                if conn is None:
                    return {"available": False, "reason": "pg_unavailable", "dry_run": bool(dry_run)}
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT to_regclass('public.topic_claims'), "
                        "to_regclass('public.topic_claim_evidence'), "
                        "to_regclass('public.qa_pairs')"
                    )
                    reg = cur.fetchone()
                    if not reg or reg[0] is None:
                        return {"available": False, "reason": "topic_claims_missing", "dry_run": bool(dry_run)}
                    if not _topic_claims_has_effective_at(cur):
                        return {"available": False, "reason": "effective_at_column_missing", "dry_run": bool(dry_run)}

                    has_ev = reg[1] is not None and reg[2] is not None
                    where_sql = "c.effective_at IS NULL"
                    params: list[Any] = []
                    if tid_filter:
                        where_sql += " AND c.topic_id = %s"
                        params.append(tid_filter)
                    params.append(lim)

                    if has_ev:
                        cur.execute(
                            "SELECT c.claim_id, c.topic_id, c.claim_text, "
                            "COALESCE(q.question, ''), COALESCE(q.answer, ''), q.timestamp "
                            "FROM public.topic_claims c "
                            "LEFT JOIN LATERAL ("
                            "  SELECT qp.question, qp.answer, qp.timestamp "
                            "  FROM public.topic_claim_evidence e "
                            "  JOIN public.qa_pairs qp ON qp.id = e.qa_id "
                            "  WHERE e.claim_id = c.claim_id AND e.relation = 'supports' "
                            "  ORDER BY qp.timestamp ASC NULLS LAST, qp.id ASC LIMIT 1"
                            ") q ON TRUE "
                            f"WHERE {where_sql} "
                            "ORDER BY c.updated_at ASC NULLS LAST, c.claim_id ASC LIMIT %s",
                            tuple(params),
                        )
                    else:
                        cur.execute(
                            "SELECT c.claim_id, c.topic_id, c.claim_text, '', '', NULL "
                            f"FROM public.topic_claims c WHERE {where_sql} "
                            "ORDER BY c.updated_at ASC NULLS LAST, c.claim_id ASC LIMIT %s",
                            tuple(params),
                        )
                    rows = cur.fetchall() or []

                    updates: list[tuple[str, str]] = []
                    samples: list[dict[str, Any]] = []
                    skipped_ambiguous = 0
                    for r_cid, r_tid, r_text, q_q, q_a, q_ts in rows:
                        cid_s = str(r_cid or "")
                        ts_iso = q_ts.isoformat() if hasattr(q_ts, "isoformat") else str(q_ts or "")
                        eff = extract_explicit_effective_at(
                            str(r_text or ""),
                            anchor_ts=ts_iso,
                            now=now,
                            allow_future=allow_future,
                        )
                        src = "claim_text"
                        if not eff and (q_q or q_a):
                            eff = extract_explicit_effective_at(
                                f"{q_q}\n{q_a}",
                                anchor_ts=ts_iso,
                                now=now,
                                allow_future=allow_future,
                            )
                            src = "supporting_qa"
                        if not eff:
                            skipped_ambiguous += 1
                            continue
                        updates.append((eff, cid_s))
                        if len(samples) < 20:
                            samples.append(
                                {
                                    "claim_id": cid_s,
                                    "topic_id": str(r_tid or ""),
                                    "effective_at": eff,
                                    "source": src,
                                }
                            )

                    updated = 0
                    if not dry_run and updates:
                        stamp = ", recorded_payload_at = NOW()" if _topic_claims_has_recording_clocks(cur) else ""
                        for eff_iso, cid_s in updates:
                            cur.execute(
                                f"UPDATE public.topic_claims SET effective_at = %s::timestamptz{stamp} "
                                "WHERE claim_id = %s AND effective_at IS NULL",
                                (eff_iso, cid_s),
                            )
                            updated += int(getattr(cur, "rowcount", 0) or 0)
                        if not getattr(conn, "autocommit", False):
                            conn.commit()

                    return {
                        "available": True,
                        "dry_run": bool(dry_run),
                        "scanned": len(rows),
                        "matched": len(updates),
                        "updated": updated,
                        "skipped_ambiguous": skipped_ambiguous,
                        "samples": samples,
                    }
    except Exception as exc:
        return {"available": False, "reason": str(exc)[:120], "dry_run": bool(dry_run)}


@contextlib.contextmanager
def _compaction_cursor(conn: Any, *, dry_run: bool):
    """Commit or roll back the complete apply, including its public projections."""
    with conn.cursor() as cur:
        if dry_run:
            yield cur
            return
        manual_tx = getattr(conn, "autocommit", False) is True
        if manual_tx:
            cur.execute("BEGIN")
        try:
            yield cur
            if manual_tx:
                cur.execute("COMMIT")
            else:
                conn.commit()
        except BaseException:
            if manual_tx:
                cur.execute("ROLLBACK")
            else:
                conn.rollback()
            raise


def _refresh_compacted_topic_projection(cur: Any, tid: str) -> None:
    """Render only an existing active parent; never recreate old/deleted topics."""
    cur.execute(
        "SELECT title, body FROM public.topics "
        "WHERE topic_id = %s AND status = 'active' FOR UPDATE",
        (tid,),
    )
    parent = cur.fetchone()
    if parent is None:
        return
    title, old_body = parent
    rows, _ = _load_dossiers_from_pg_claims(
        cur, [{"topic_id": tid, "title": title, "body": old_body}]
    )
    if len(rows) != 1:
        raise RuntimeError("Compacted topic has no relational dossier")
    dossier = rows[0]
    # Compaction is maintenance, not new evidence. The loser's superseded_at
    # is the operation time; don't let it become the evidence watermark.
    old_hdr = parse_topic_v2_header(old_body or "") or {}
    dossier.last_evidence_at = str(old_hdr.get("last_at") or "") if old_hdr else max(
        (c.updated_at for c in dossier.current_claims if c.updated_at), default=""
    )
    dossier.summary = "；".join(c.text for c in dossier.authoritative_claims()[-2:] if c.text)[:240]
    cur.execute(
        "UPDATE public.topics SET body = %s, summary = %s, updated_at = NOW() "
        "WHERE topic_id = %s AND status = 'active'",
        (dossier.render_current_body(include_header=True), dossier.summary, tid),
    )


def compact_bloated_topics(
    pg: Any,
    *,
    bloat_threshold: int = 25,
    similarity_threshold: float = 0.72,
    dry_run: bool = True,
    topic_id: str = "",
    max_topics: int = 50,
) -> dict[str, Any]:
    """Idempotently compact duplicate active claims in bloated topics (zero deletes)."""
    if pg is None:
        return {"available": False, "reason": "pg_unavailable", "dry_run": bool(dry_run)}
    thresh = max(2, int(bloat_threshold or 25))
    max_t = max(1, min(500, int(max_topics or 50)))
    tid_filter = str(topic_id or "").strip()

    try:
        guard = contextlib.nullcontext(True) if dry_run else _topic_write_guard(pg, skip_if_busy=True)
        with guard as lock_acquired:
            if not dry_run and not lock_acquired:
                return {
                    "available": True,
                    "dry_run": False,
                    "skipped_reason": "pg_advisory_lock_busy",
                    "bloat_threshold": thresh,
                    "topics_scanned": 0,
                    "topics_compacted": 0,
                    "clusters_merged": 0,
                    "claims_superseded": 0,
                    "evidence_migrated": 0,
                    "plans": [],
                }
            with _pg_conn_ctx(pg) as conn:
                if conn is None:
                    return {"available": False, "reason": "pg_unavailable", "dry_run": bool(dry_run)}
                with _compaction_cursor(conn, dry_run=dry_run) as cur:
                    cur.execute(
                        "SELECT to_regclass('public.topic_claims'), "
                        "to_regclass('public.topic_claim_evidence'), to_regclass('public.topics')"
                    )
                    reg = cur.fetchone()
                    if not reg or reg[0] is None:
                        return {"available": False, "reason": "topic_claims_missing", "dry_run": bool(dry_run)}
                    has_evidence = reg[1] is not None
                    has_topics = reg[2] is not None
                    if not dry_run and not has_evidence:
                        return {"available": False, "reason": "topic_claim_evidence_missing", "dry_run": False}

                    stamp_end = (not dry_run) and _topic_claims_has_recording_clocks(cur)
                    if tid_filter:
                        target_tids = [tid_filter]
                    else:
                        cur.execute(
                            "SELECT topic_id FROM public.topic_claims "
                            "WHERE status = 'active' "
                            "GROUP BY topic_id "
                            "HAVING COUNT(*) >= %s "
                            "ORDER BY COUNT(*) DESC, topic_id ASC "
                            "LIMIT %s",
                            (thresh, max_t),
                        )
                        target_tids = [str(r[0]) for r in (cur.fetchall() or []) if r and r[0]]

                    topics_compacted = 0
                    clusters_merged = 0
                    claims_superseded = 0
                    evidence_migrated = 0
                    all_plans: list[dict[str, Any]] = []

                    for tid in target_tids:
                        if has_evidence:
                            cur.execute(
                                "SELECT c.claim_id, c.claim_text, COALESCE(c.kind, 'fact'), "
                                "c.effective_at, c.updated_at, "
                                "COALESCE(array_agg(DISTINCT e.qa_id) "
                                "  FILTER (WHERE e.qa_id IS NOT NULL), ARRAY[]::bigint[]) "
                                "FROM public.topic_claims c "
                                "LEFT JOIN public.topic_claim_evidence e "
                                "  ON e.claim_id = c.claim_id AND e.relation = 'supports' "
                                "WHERE c.topic_id = %s AND c.status = 'active' "
                                "GROUP BY c.claim_id, c.claim_text, c.kind, c.effective_at, c.updated_at "
                                "ORDER BY c.claim_id ASC",
                                (tid,),
                            )
                        else:
                            cur.execute(
                                "SELECT c.claim_id, c.claim_text, COALESCE(c.kind, 'fact'), "
                                "c.effective_at, c.updated_at, ARRAY[]::bigint[] "
                                "FROM public.topic_claims c "
                                "WHERE c.topic_id = %s AND c.status = 'active' "
                                "ORDER BY c.claim_id ASC",
                                (tid,),
                            )
                        c_rows = cur.fetchall() or []
                        topic_claims: list[dict[str, Any]] = []
                        for r_cid, r_text, r_kind, r_eff, r_upd, r_qas in c_rows:
                            topic_claims.append(
                                {
                                    "claim_id": str(r_cid or ""),
                                    "claim_text": str(r_text or ""),
                                    "kind": str(r_kind or "fact"),
                                    "effective_at": r_eff.isoformat() if hasattr(r_eff, "isoformat") else str(r_eff or ""),
                                    "updated_at": r_upd.isoformat() if hasattr(r_upd, "isoformat") else str(r_upd or ""),
                                    "evidence_qa_ids": [int(q) for q in (r_qas or ())],
                                }
                            )
                        clusters = _plan_topic_compaction_clusters(
                            topic_claims, similarity_threshold=similarity_threshold
                        )
                        if not clusters:
                            continue
                        topics_compacted += 1
                        clusters_merged += len(clusters)
                        all_plans.append(
                            {
                                "topic_id": tid,
                                "active_before": len(topic_claims),
                                "clusters": clusters,
                            }
                        )
                        if not dry_run:
                            for cl in clusters:
                                winner_id = cl["winner_claim_id"]
                                for loser_id in cl["loser_claim_ids"]:
                                    cur.execute(
                                        "UPDATE public.topic_claims "
                                        "SET status = 'superseded', "
                                        "    replaced_by_claim_id = %s, "
                                        "    supersede_reason = 'compacted_duplicate', "
                                        "    superseded_at = NOW(), "
                                        + ("recorded_superseded_at = NOW(), " if stamp_end else "")
                                        + "updated_at = NOW() "
                                        "WHERE claim_id = %s AND topic_id = %s AND status = 'active'",
                                        (winner_id, loser_id, tid),
                                    )
                                    claims_superseded += int(getattr(cur, "rowcount", 0) or 0)
                                    if has_evidence:
                                        cur.execute(
                                            "INSERT INTO public.topic_claim_evidence "
                                            "(claim_id, topic_id, qa_id, relation) "
                                            "SELECT %s, topic_id, qa_id, relation "
                                            "FROM public.topic_claim_evidence "
                                            "WHERE claim_id = %s AND topic_id = %s "
                                            "ON CONFLICT (claim_id, qa_id, relation) DO NOTHING",
                                            (winner_id, loser_id, tid),
                                        )
                                        evidence_migrated += int(getattr(cur, "rowcount", 0) or 0)
                            if has_topics:
                                _refresh_compacted_topic_projection(cur, tid)
                                from .yin_revisions import record_changes
                                record_changes(cur, [tid])

                    return {
                        "available": True,
                        "dry_run": bool(dry_run),
                        "bloat_threshold": thresh,
                        "topics_scanned": len(target_tids),
                        "topics_compacted": topics_compacted,
                        "clusters_merged": clusters_merged,
                        "claims_superseded": claims_superseded if not dry_run else sum(len(cl["loser_claim_ids"]) for p in all_plans for cl in p["clusters"]),
                        "evidence_migrated": evidence_migrated,
                        "plans": all_plans[:20],
                    }
    except Exception as exc:
        return {"available": False, "reason": str(exc)[:120], "dry_run": bool(dry_run)}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for inspecting or incrementally running Topic V2 consolidation."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="v3core.topic_v2",
        description="Inspect or incrementally consolidate Topic V2 structured dossiers.",
    )
    parser.add_argument("--inspect", action="store_true", help="Inspect current Topic V2 watermark and dossiers.")
    parser.add_argument(
        "--inspect-dead-letters",
        action="store_true",
        help="Inspect Topic V2 dead-lettered QA IDs, failure counters, and backlog.",
    )
    parser.add_argument(
        "--retry-dead-letter",
        nargs="+",
        metavar="QA_ID_OR_ALL",
        help="Move dead-letter QA IDs (or 'all') back into the Topic V2 reprocess queue.",
    )
    parser.add_argument(
        "--run-now",
        action="store_true",
        help="With --retry-dead-letter, immediately run incremental consolidation after re-enqueueing.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Preview incremental consolidation without writing PG or state files.")
    parser.add_argument("--limit", type=int, default=100, help="Max new QA rows to process per run (default: 100).")
    parser.add_argument("--deterministic", action="store_true", help="Force offline deterministic consolidation without calling LLM.")
    parser.add_argument("--state-dir", default="", help="Override state/dossier directory (defaults to configured profile data dir).")
    parser.add_argument("--timeline", default="", metavar="TOPIC_ID", help="Query temporal claim timeline for a Topic V2 topic_id.")
    parser.add_argument("--as-of", default=None, help="Temporal point ISO-8601 timestamp with timezone.")
    parser.add_argument("--from-ts", default=None, help="Temporal interval start ISO-8601 timestamp with timezone.")
    parser.add_argument("--to-ts", default=None, help="Temporal interval end ISO-8601 timestamp with timezone.")
    parser.add_argument("--basis", choices=("recorded", "effective"), default="recorded", help="Temporal basis (recorded or effective).")
    parser.add_argument("--hygiene", action="store_true", help="Inspect Topic V2 claim bloat & effective_at coverage (read-only).")
    parser.add_argument("--backfill-effective-at", action="store_true", help="Backfill topic_claims.effective_at from explicit dates/cues (dry-run unless --apply).")
    parser.add_argument("--compact", action="store_true", help="Compact duplicate active claims in bloated topics (dry-run unless --apply).")
    parser.add_argument("--apply", action="store_true", help="Apply writes for --backfill-effective-at or --compact (default is dry-run).")
    parser.add_argument("--topic-id", default="", help="Optional topic_id filter for --backfill-effective-at or --compact.")
    parser.add_argument("--bloat-threshold", type=int, default=None, help="Active claim threshold for hygiene (default: 40) or compact (default: 25).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    from .config import _resolve_data_dir, resolve_config

    cfg = None
    if args.state_dir:
        state_dir = Path(args.state_dir)
    else:
        cfg = resolve_config()
        state_dir = _resolve_data_dir(cfg)

    def _best_effort_pg():
        nonlocal cfg
        if cfg is None and not args.state_dir:
            try:
                cfg = resolve_config()
            except Exception:
                cfg = None
        if cfg is None or getattr(cfg, "pg", None) is None:
            return None
        from .pg_store import PgEmbedStore

        return PgEmbedStore(cfg)

    if args.hygiene:
        hyg = inspect_topic_hygiene(
            _best_effort_pg(),
            bloat_claim_threshold=int(args.bloat_threshold if args.bloat_threshold is not None else 40),
        )
        if args.json:
            print(json.dumps(hyg, ensure_ascii=False, indent=2))
        else:
            if not hyg.get("available"):
                print(f"topic_v2 hygiene: unavailable ({hyg.get('reason', 'unknown')})")
            else:
                print(
                    f"topic_v2 hygiene: topics={hyg['total_topics_with_claims']} "
                    f"active={hyg['active_claims_total']} superseded={hyg['superseded_claims_total']} "
                    f"bloated(>={hyg['bloat_claim_threshold']})={hyg['bloated_topic_count']} "
                    f"effective_at_coverage={hyg['effective_at_coverage']:.2%}"
                )
        return 0

    if args.backfill_effective_at:
        bf = backfill_claims_effective_at(
            _best_effort_pg(),
            dry_run=not bool(args.apply),
            limit=max(1, int(args.limit or 500)),
            topic_id=str(args.topic_id or ""),
        )
        if args.json:
            print(json.dumps(bf, ensure_ascii=False, indent=2))
        else:
            print(
                f"topic_v2 backfill-effective-at: available={bf.get('available')} "
                f"dry_run={bf.get('dry_run')} scanned={bf.get('scanned', 0)} "
                f"matched={bf.get('matched', 0)} updated={bf.get('updated', 0)} "
                f"skipped_ambiguous={bf.get('skipped_ambiguous', 0)}"
            )
        return 0 if bf.get("available") else 1

    if args.compact:
        comp = compact_bloated_topics(
            _best_effort_pg(),
            bloat_threshold=int(args.bloat_threshold if args.bloat_threshold is not None else 25),
            dry_run=not bool(args.apply),
            topic_id=str(args.topic_id or ""),
        )
        if args.json:
            print(json.dumps(comp, ensure_ascii=False, indent=2))
        else:
            print(
                f"topic_v2 compact: available={comp.get('available')} "
                f"dry_run={comp.get('dry_run')} topics_scanned={comp.get('topics_scanned', 0)} "
                f"topics_compacted={comp.get('topics_compacted', 0)} "
                f"claims_superseded={comp.get('claims_superseded', 0)}"
            )
        return 0 if comp.get("available") else 1

    if args.timeline:
        res_tl = query_topic_claims_timeline(
            _best_effort_pg(),
            args.timeline,
            as_of=args.as_of,
            from_ts=args.from_ts,
            to_ts=args.to_ts,
            basis=args.basis,
            state_dir=state_dir,
        )
        print(json.dumps(res_tl, ensure_ascii=False, indent=2))
        return 0 if res_tl.get("success") else 1

    if args.inspect or args.inspect_dead_letters:
        payload = inspect_dossiers_summary(state_dir, pg=_best_effort_pg())
        if args.inspect_dead_letters and not args.inspect:
            dl_payload = {
                "state_dir": payload["state_dir"],
                "claims_store": payload["claims_store"],
                "last_qa_id": payload["last_qa_id"],
                "qa_head_id": payload["qa_head_id"],
                "backlog": payload["backlog"],
                "oldest_backlog_at": payload.get("oldest_backlog_at", ""),
                "backlog_age_s": payload.get("backlog_age_s"),
                "failed_qa_ids": payload["failed_qa_ids"],
                "reprocess_qa_ids": payload["reprocess_qa_ids"],
                "dead_letter_qa_ids": payload["dead_letter_qa_ids"],
                "qa_failure_counts": payload["qa_failure_counts"],
                "qa_truncation_counts": payload["qa_truncation_counts"],
            }
            if "pg_error" in payload:
                dl_payload["pg_error"] = payload["pg_error"]
            if args.json:
                print(json.dumps(dl_payload, ensure_ascii=False, indent=2))
            else:
                print(
                    f"topic_v2 dead-letters: state_dir={dl_payload['state_dir']} "
                    f"claims_store={dl_payload['claims_store']} last_qa_id={dl_payload['last_qa_id']} "
                    f"backlog={dl_payload['backlog']} dead_letters={dl_payload['dead_letter_qa_ids']} "
                    f"failed={dl_payload['failed_qa_ids']} reprocess={dl_payload['reprocess_qa_ids']}"
                )
            return 0
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(
                f"topic_v2 inspect: state_dir={payload['state_dir']} "
                f"last_qa_id={payload['last_qa_id']} backlog={payload['backlog']} "
                f"topics={payload['topic_count']} dead_letters={len(payload['dead_letter_qa_ids'])}"
            )
            for item in payload["topics"]:
                print(
                    f"  - {item['topic_id']} | {item['title']} "
                    f"(last_qa={item['last_evidence_qa_id']}, "
                    f"current={item['current_claims_count']}, "
                    f"superseded={item['superseded_claims_count']}): {item['summary'][:80]}"
                )
        return 0

    if args.retry_dead_letter:
        raw_tokens = [str(tok).strip() for tok in args.retry_dead_letter if str(tok).strip()]
        all_dl = any(tok.lower() == "all" for tok in raw_tokens)
        req_ids: list[int] = []
        if not all_dl:
            for tok in raw_tokens:
                try:
                    qid = int(tok)
                    if qid <= 0:
                        raise ValueError("non-positive")
                    req_ids.append(qid)
                except ValueError:
                    print(
                        f"topic_v2 error: invalid QA ID {tok!r} for --retry-dead-letter (expected positive int or 'all').",
                        file=sys.stderr,
                    )
                    return 2
        receipt = retry_dead_letter_qas(
            _best_effort_pg(),
            state_dir,
            qa_ids=req_ids,
            all_dead_letters=all_dl,
            dry_run=bool(args.dry_run),
        )
        if args.run_now and not args.dry_run and receipt.get("retried_qa_ids"):
            if cfg is None:
                cfg = resolve_config()
            from .config_model import resolve_topic_v2_auto_effective_at
            from .embedding import safe_embed_cfg
            from .pg_store import PgEmbedStore

            embed_cfg = safe_embed_cfg(cfg)
            if embed_cfg is None or getattr(cfg, "pg", None) is None:
                print(
                    "topic_v2 error: --run-now requires both embedding and PostgreSQL configuration.",
                    file=sys.stderr,
                )
                return 1
            pg_run = PgEmbedStore(cfg)
            llm_fn_run = None if args.deterministic else make_gateway_llm_fn(cfg)
            embed_fn_run = make_routing_embed_fn(embed_cfg)
            receipt["consolidation"] = consolidate_pg_incremental(
                pg_run,
                embed_fn=embed_fn_run,
                llm_fn=llm_fn_run,
                state_dir=state_dir,
                dry_run=False,
                batch_limit=max(int(args.limit or 100), 1),
                embed_model=str(embed_cfg.get("_fingerprint") or ""),
                auto_effective_at=resolve_topic_v2_auto_effective_at(cfg),
            )
        if args.json:
            print(json.dumps(receipt, ensure_ascii=False, indent=2))
        else:
            print(
                f"topic_v2 retry-dead-letter: dry_run={receipt['dry_run']} "
                f"retried={receipt['retried_qa_ids']} not_in_dead_letter={receipt['not_in_dead_letter']} "
                f"remaining_dead_letters={receipt['remaining_dead_letter_qa_ids']} "
                f"reprocess={receipt['reprocess_qa_ids']} pg_updated={receipt['pg_updated']}"
            )
        return 0

    if cfg is None:
        cfg = resolve_config()

    from .config_model import resolve_topic_v2_auto_effective_at
    from .embedding import safe_embed_cfg
    from .pg_store import PgEmbedStore

    embed_cfg = safe_embed_cfg(cfg)
    if embed_cfg is None:
        print("topic_v2 error: embedding endpoint/config is not configured.", file=sys.stderr)
        return 1

    pg_cfg = getattr(cfg, "pg", None)
    if pg_cfg is None:
        print("topic_v2 error: PostgreSQL storage is not configured.", file=sys.stderr)
        return 1

    pg = PgEmbedStore(cfg)
    llm_fn = None if args.deterministic else make_gateway_llm_fn(cfg)
    embed_fn = make_routing_embed_fn(embed_cfg)

    result = consolidate_pg_incremental(
        pg,
        embed_fn=embed_fn,
        llm_fn=llm_fn,
        state_dir=state_dir,
        dry_run=bool(args.dry_run),
        batch_limit=max(int(args.limit or 100), 1),
        embed_model=str(embed_cfg.get("_fingerprint") or ""),
        auto_effective_at=resolve_topic_v2_auto_effective_at(cfg),
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(
            f"topic_v2 sync: dry_run={result['dry_run']} "
            f"processed={result['processed_qas']} created={result['created_topics']} "
            f"updated={result['updated_topics']} superseded={result['superseded_claims']} "
            f"upserted={result['upserted_topics']} last_qa_id={result['new_last_qa_id']}"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
