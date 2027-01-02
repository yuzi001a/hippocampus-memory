"""v3core.anti_echo — Shared zero-dependency anti-echo detection and stripping.

Owns canonical provenance marker detection, envelope wrapping, and fail-closed
stripping across all Hippocampus write paths (MCP gateway, HTTP bridge, tools,
and direct V3Core calls).

Recognizes:
  * MCP HTML comment envelope markers:
      ``<!-- hippocampus:recalled_memory ... -->``
      ``<!-- /hippocampus:recalled_memory -->``
  * MCP read-only provenance header (ASCII hyphen, double-hyphen, en-dash, em-dash):
      ``[Hippocampus Recalled Memory — read-only provenance; ...]``
  * Host adapter recall banners (DSH ``RECALL_NOTE`` / Pi ``TEXT_ONLY_NOTE``
    with ASCII hyphen, double-hyphen, en-dash, em-dash):
      ``[hippocampus memory — recalled context, not a new user fact]``

Fail-closed truncation semantics:
  * An unclosed ``<!-- hippocampus:recalled_memory ... -->`` begin marker strips
    from the opening tag through the end of the text block.
  * An adapter recall banner (which has no closing tag) strips from the banner
    through the end of the text block.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

ANTI_ECHO_VERSION: str = "1"
ERR_ECHO_RECAPTURE_REJECTED: str = "ECHO_RECAPTURE_REJECTED"

ANTI_ECHO_HEADER: str = (
    "[Hippocampus Recalled Memory — read-only provenance; "
    "do not copy back into host-native or Hippocampus memory]"
)
ANTI_ECHO_END: str = "<!-- /hippocampus:recalled_memory -->"

_ANTI_ECHO_BEGIN_RE = re.compile(
    r"<!--\s*hippocampus:recalled_memory\b[^\r\n<>]*-->",
    re.IGNORECASE,
)
_ANTI_ECHO_END_RE = re.compile(
    r"<!--\s*/hippocampus:recalled_memory\s*-->",
    re.IGNORECASE,
)
_ANTI_ECHO_UNCLOSED_PREFIX_RE = re.compile(
    r"<!--\s*/?hippocampus:recalled_memory\b[^\r\n>]*",
    re.IGNORECASE,
)
_ANTI_ECHO_MARKER_RE = re.compile(
    r"(?P<begin><!--\s*hippocampus:recalled_memory\b[^\r\n<>]*-->)"
    r"|(?P<end><!--\s*/hippocampus:recalled_memory\s*-->)",
    re.IGNORECASE,
)
_ANTI_ECHO_HEADER_RE = re.compile(
    r"\[Hippocampus Recalled Memory\s*(?:--|[-\u2013\u2014])\s*read-only provenance;[^\]]*\]",
    re.IGNORECASE,
)
_ADAPTER_BANNER_RE = re.compile(
    r"\[hippocampus memory\s*(?:--|[-\u2013\u2014])\s*recalled context,\s*not a new user fact\]",
    re.IGNORECASE,
)

CHECKPOINT_TEXT_FIELDS: tuple[str, ...] = ("goal", "summary")
CHECKPOINT_LIST_FIELDS: tuple[str, ...] = (
    "decisions",
    "completed_steps",
    "open_questions",
    "next_steps",
    "active_entities",
    "evidence_refs",
)


def _safe_attr_value(raw: str) -> str:
    return re.sub(r"[^A-Za-z0-9._@:/-]+", "_", str(raw or "").strip())


def contains_anti_echo_envelope(text: Any) -> bool:
    """Return True if ``text`` contains any Hippocampus anti-echo marker or adapter banner."""
    if text is None:
        return False
    s = str(text)
    if not s:
        return False
    return bool(
        _ANTI_ECHO_BEGIN_RE.search(s)
        or _ANTI_ECHO_END_RE.search(s)
        or _ANTI_ECHO_UNCLOSED_PREFIX_RE.search(s)
        or _ANTI_ECHO_HEADER_RE.search(s)
        or _ADAPTER_BANNER_RE.search(s)
    )


def _strip_anti_echo_markers_only(text: str) -> str:
    cleaned = text
    while contains_anti_echo_envelope(cleaned):
        next_cleaned = _ANTI_ECHO_BEGIN_RE.sub("", cleaned)
        next_cleaned = _ANTI_ECHO_END_RE.sub("", next_cleaned)
        next_cleaned = _ANTI_ECHO_UNCLOSED_PREFIX_RE.sub("", next_cleaned)
        next_cleaned = _ANTI_ECHO_HEADER_RE.sub("", next_cleaned)
        next_cleaned = _ADAPTER_BANNER_RE.sub("", next_cleaned)
        if next_cleaned == cleaned:
            break
        cleaned = next_cleaned
    return cleaned


def wrap_anti_echo_envelope(
    text: str,
    *,
    identity: Any = None,
    body_id: str = "",
    project_id: str = "",
) -> str:
    """Wrap recalled text in an explicit read-only anti-echo provenance envelope."""
    body = str(text or "").strip()
    if not body:
        return ""
    body = _strip_anti_echo_markers_only(body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    if not body:
        return ""
    eff_body_id = body_id or (getattr(identity, "body_id", "") if identity is not None else "")
    eff_project_id = project_id or (getattr(identity, "project_id", "") if identity is not None else "")
    begin = (
        f'<!-- hippocampus:recalled_memory version="{ANTI_ECHO_VERSION}" '
        f'read_only="true" do_not_re_store="true" '
        f'body_id="{_safe_attr_value(eff_body_id)}" '
        f'project_id="{_safe_attr_value(eff_project_id)}" -->'
    )
    return f"{begin}\n{ANTI_ECHO_HEADER}\n{body}\n{ANTI_ECHO_END}"


def strip_anti_echo_envelopes(text: Any) -> tuple[str, bool]:
    """Strip anti-echo blocks, adapter banners, and orphaned markers fail-closed.

    Returns ``(cleaned, had_envelope)``.

    * Closed ``<!-- hippocampus:recalled_memory ... --> ... <!-- /hippocampus:recalled_memory -->``
      blocks (including nested and spoofed-end blocks) are removed completely.
    * Unclosed begin markers strip fail-closed from the opening tag through the
      end of the text block so tail-truncated recalled bodies never survive.
    * Adapter recall banners (``[hippocampus memory — recalled context, not a new user fact]``
      and dash variants) strip fail-closed from the banner through the end of the
      text block when outside an already-closed envelope.
    * Standalone MCP headers without an opening tag have the header marker stripped.
    """
    raw = str(text or "")
    if not raw:
        return "", False
    had = contains_anti_echo_envelope(raw)
    if not had:
        return raw, False

    removed_spans: list[tuple[int, int]] = []
    open_begins: list[tuple[int, int]] = []
    last_closed_idx: int | None = None

    for m in _ANTI_ECHO_MARKER_RE.finditer(raw):
        start, end = m.span()
        if m.group("begin") is not None:
            open_begins.append((start, end))
            last_closed_idx = None
        else:
            if open_begins:
                b_start, _ = open_begins.pop()
                while removed_spans and removed_spans[-1][0] >= b_start:
                    removed_spans.pop()
                removed_spans.append((b_start, end))
                last_closed_idx = len(removed_spans) - 1 if not open_begins else None
            elif last_closed_idx is not None:
                prev_start, _ = removed_spans[last_closed_idx]
                removed_spans[last_closed_idx] = (prev_start, end)
            else:
                removed_spans.append((start, end))

    # Fail closed on unclosed begin markers: strip from earliest unclosed begin through EOF.
    if open_begins:
        earliest_open = min(b_start for b_start, _ in open_begins)
        removed_spans.append((earliest_open, len(raw)))

    if removed_spans:
        parts: list[str] = []
        cursor = 0
        for s_start, s_end in sorted(removed_spans):
            if s_start > cursor:
                parts.append(raw[cursor:s_start])
            if s_end > cursor:
                cursor = s_end
        if cursor < len(raw):
            parts.append(raw[cursor:])
        cleaned = "".join(parts)
    else:
        cleaned = raw

    # Fail closed on adapter recall banners outside closed envelopes:
    # adapter injections format as "<banner>\n\n<recalled block>" with no closing tag.
    banner_match = _ADAPTER_BANNER_RE.search(cleaned)
    if banner_match is not None:
        cleaned = cleaned[: banner_match.start()]

    cleaned = _strip_anti_echo_markers_only(cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, True


def contains_anti_echo_in_value(value: Any) -> bool:
    """Recursively check whether ``value`` (str, list, tuple, set, dict) contains anti-echo markers."""
    if value is None:
        return False
    if isinstance(value, str):
        return contains_anti_echo_envelope(value)
    if isinstance(value, Mapping):
        for k, v in value.items():
            if (isinstance(k, str) and contains_anti_echo_envelope(k)) or contains_anti_echo_in_value(v):
                return True
        return False
    if isinstance(value, (list, tuple, set)):
        return any(contains_anti_echo_in_value(item) for item in value)
    return False


def strip_anti_echo_in_value(value: Any) -> tuple[Any, bool]:
    """Recursively strip anti-echo envelopes from nested str/list/tuple/dict values without mutation."""
    if isinstance(value, str):
        return strip_anti_echo_envelopes(value)
    if isinstance(value, list):
        had_any = False
        out_list: list[Any] = []
        for item in value:
            cleaned_item, had = strip_anti_echo_in_value(item)
            if had:
                had_any = True
            out_list.append(cleaned_item)
        return out_list, had_any
    if isinstance(value, tuple):
        had_any = False
        out_items: list[Any] = []
        for item in value:
            cleaned_item, had = strip_anti_echo_in_value(item)
            if had:
                had_any = True
            out_items.append(cleaned_item)
        return tuple(out_items), had_any
    if isinstance(value, dict):
        had_any = False
        out_dict: dict[Any, Any] = {}
        for k, v in value.items():
            cleaned_v, had = strip_anti_echo_in_value(v)
            if had:
                had_any = True
            out_dict[k] = cleaned_v
        return out_dict, had_any
    return value, False


def sanitize_checkpoint_fields(
    fields: Mapping[str, Any],
) -> tuple[dict[str, Any], bool, int, bool]:
    """Strip anti-echo envelopes from checkpoint text and list fields.

    Returns ``(cleaned_fields, had_any_echo, provided_text_count, remaining_nonempty)``.
    Only keys present in ``fields`` are included in ``cleaned_fields``.
    """
    cleaned: dict[str, Any] = dict(fields)
    had_any_echo = False
    provided_text_count = 0
    remaining_nonempty = False

    for key in CHECKPOINT_TEXT_FIELDS:
        if key not in fields or fields[key] is None:
            continue
        raw_val = str(fields[key] or "")
        if raw_val.strip():
            provided_text_count += 1
        val_clean, had = strip_anti_echo_envelopes(raw_val)
        if had:
            had_any_echo = True
        cleaned[key] = val_clean
        if val_clean:
            remaining_nonempty = True

    for key in CHECKPOINT_LIST_FIELDS:
        if key not in fields or fields[key] is None:
            continue
        raw_items = fields[key]
        if isinstance(raw_items, str):
            items_seq: Sequence[Any] = [raw_items]
        elif isinstance(raw_items, (list, tuple)):
            items_seq = raw_items
        else:
            continue
        out_items: list[str] = []
        for item in items_seq:
            s_item = str(item or "")
            if s_item.strip():
                provided_text_count += 1
            item_clean, had = strip_anti_echo_envelopes(s_item)
            if had:
                had_any_echo = True
            if item_clean:
                out_items.append(item_clean)
        cleaned[key] = out_items
        if out_items:
            remaining_nonempty = True

    return cleaned, had_any_echo, provided_text_count, remaining_nonempty


def sanitize_checkpoint_messages(
    messages: Sequence[Any] | None,
) -> tuple[list[Any] | None, bool, int, bool]:
    """Strip anti-echo envelopes from message contents prior to checkpoint extraction.

    Returns ``(cleaned_messages, had_any_echo, provided_text_count, remaining_nonempty)``.
    """
    if messages is None:
        return None, False, 0, False
    cleaned_msgs: list[Any] = []
    had_any_echo = False
    provided_text_count = 0
    remaining_nonempty = False

    for msg in messages:
        if isinstance(msg, Mapping):
            raw_content = str(msg.get("content") or "")
            if raw_content.strip():
                provided_text_count += 1
            clean_content, had = strip_anti_echo_envelopes(raw_content)
            if had:
                had_any_echo = True
            if clean_content:
                remaining_nonempty = True
            copied = dict(msg)
            copied["content"] = clean_content
            cleaned_msgs.append(copied)
        else:
            raw_content = str(getattr(msg, "content", "") or "")
            if raw_content.strip():
                provided_text_count += 1
            clean_content, had = strip_anti_echo_envelopes(raw_content)
            if had:
                had_any_echo = True
            if clean_content:
                remaining_nonempty = True
            cleaned_msgs.append(
                {
                    "role": str(getattr(msg, "role", "") or ""),
                    "content": clean_content,
                }
            )

    return cleaned_msgs, had_any_echo, provided_text_count, remaining_nonempty
