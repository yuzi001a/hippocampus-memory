"""Stateless zero-LLM temporal intent classifier for claim recall routing."""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

_TEMPORAL_QUERY_RE = re.compile(
    r"(什么时候|何时|哪天|几月|去年|今年|之前|当时|历史|现在|目前|最新|when|date|time|before|after|since|current|latest)",
    re.I,
)

_HISTORICAL_INTENT_RE = re.compile(
    r"(?:(?:以前|之前|当初|曾经|早期|早先).{0,16}(?:为什么|为何|用过什么|用什么|的旧方案|被证伪|被放弃|被废弃|废弃|淘汰|下线)|"
    r"为什么.{0,12}(?:放弃|废弃|弃用|替换|下线|改掉|不再用|被?证伪|淘汰)|"
    r"以前(?:的方案|是用)|曾经(?:用过|使用)|历史(?:版本|演变|原因|方案)|"
    r"旧方案|废弃原因|演变过程|"
    r"\b(?:why\s+(?:did\s+we\s+|was\s+)?(?:drop|abandon|deprecate|replace|stop\s+using|migrate\s+away)|"
    r"previously\s+used|used\s+to\s+use|historical|supersede(?:d)?|"
    r"old\s+(?:approach|architecture|stack|solution)|evolution\s+of|deprecated\s+reason)\b)",
    re.I,
)

_LATEST_INTENT_RE = re.compile(
    r"(?:(?:现在|目前|当前).{0,12}(?:用什么|用哪个|用哪款|是什么|采用|方案|状态|怎么|版本|使用|选型|配置|住在哪|在哪)|"
    r"最新(?:的)?.{0,10}(?:决定|方案|状态|版本|进展|配置|策略|架构|规则|是什么|用什么)|如今|"
    r"\b(?:current(?:ly)?|right\s+now|as\s+of\s+now|"
    r"what\s+do\s+we\s+use\s+now|"
    r"latest\s+(?:decision|version|status|approach|strategy|config)|"
    r"now)\b)",
    re.I,
)

_EXPLICIT_DATE_RE = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_EXPLICIT_YM_RE = re.compile(r"(?:(\d{4})年(\d{1,2})月|\b(\d{4})-(\d{1,2})\b)")
_EN_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_EN_MONTH_YEAR_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+(\d{4})\b",
    re.I,
)
_EN_YEAR_MONTH_RE = re.compile(
    r"\b(\d{4})\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b",
    re.I,
)
_EN_MONTH_ONLY_RE = re.compile(
    r"\b(?:in|during|for|of|since|from)\s+"
    r"(January|February|March|April|May|June|July|August|September|October|November|December)\b",
    re.I,
)
_ZH_MONTH_ONLY_RE = re.compile(r"(?<!\d)(\d{1,2})月份?")
_RECENT_DAYS_RE = re.compile(r"(?:最近|过去)\s*(\d{1,3})\s*天|\blast\s+(\d{1,3})\s+days\b", re.I)
_YESTERDAY_RE = re.compile(r"(?:昨天|昨日|\byesterday\b)", re.I)
_MIN_UTC_DT = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class TemporalIntent:
    mode: str = "normal"  # normal | latest | time_range | historical
    from_ts: str | None = None
    to_ts: str | None = None
    matched_cues: tuple[str, ...] = ()


def _month_bounds(year: int, month: int) -> tuple[str, str] | None:
    if not (2000 <= year <= 2100 and 1 <= month <= 12):
        return None
    last_day = calendar.monthrange(year, month)[1]
    start = datetime(year, month, 1, 0, 0, 0, tzinfo=timezone.utc)
    end = datetime(year, month, last_day, 23, 59, 59, tzinfo=timezone.utc)
    return start.isoformat(), end.isoformat()


def _parse_iso_dt(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw.astimezone(timezone.utc) if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
    s = str(raw or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _claim_sort_dt(claim: dict[str, Any], *fields: str) -> datetime:
    for field in fields:
        dt = _parse_iso_dt(claim.get(field))
        if dt is not None:
            return dt
    return _MIN_UTC_DT


def classify_temporal_intent(query: str, *, now: datetime | None = None) -> TemporalIntent:
    """Zero-LLM lightweight temporal intent classifier for claim recall routing."""
    q = str(query or "").strip()
    if not q:
        return TemporalIntent()

    ref_now = now if now is not None else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    else:
        ref_now = ref_now.astimezone(timezone.utc)

    # 1. Explicit dates BEFORE historical intent so queries like
    #    "2025年3月以前为什么放弃了 Redis?" preserve their exact date bounds.
    dates: list[datetime] = []
    for y_s, mo_s, d_s in _EXPLICIT_DATE_RE.findall(q):
        try:
            y, mo, d = int(y_s), int(mo_s), int(d_s)
            if 2000 <= y <= 2100:
                dates.append(datetime(y, mo, d, tzinfo=timezone.utc))
        except ValueError:
            continue
    if dates:
        d_min = min(dates)
        d_max = max(dates).replace(hour=23, minute=59, second=59)
        return TemporalIntent(
            mode="time_range",
            from_ts=d_min.isoformat(),
            to_ts=d_max.isoformat(),
            matched_cues=("explicit_date",),
        )

    # Explicit YYYY-MM or YYYY年MM月
    m_ym = _EXPLICIT_YM_RE.search(q)
    if m_ym:
        y = int(m_ym.group(1) or m_ym.group(3))
        mo = int(m_ym.group(2) or m_ym.group(4))
        bounds = _month_bounds(y, mo)
        if bounds:
            return TemporalIntent(
                mode="time_range",
                from_ts=bounds[0],
                to_ts=bounds[1],
                matched_cues=(m_ym.group(0),),
            )

    # Explicit English Month + Year (e.g. "March 2026" / "2026 March")
    m_en_my = _EN_MONTH_YEAR_RE.search(q)
    if m_en_my:
        mo = _EN_MONTH_MAP.get(m_en_my.group(1).lower(), 0)
        y = int(m_en_my.group(2))
        bounds = _month_bounds(y, mo)
        if bounds:
            return TemporalIntent(
                mode="time_range",
                from_ts=bounds[0],
                to_ts=bounds[1],
                matched_cues=(m_en_my.group(0),),
            )

    m_en_ym = _EN_YEAR_MONTH_RE.search(q)
    if m_en_ym:
        y = int(m_en_ym.group(1))
        mo = _EN_MONTH_MAP.get(m_en_ym.group(2).lower(), 0)
        bounds = _month_bounds(y, mo)
        if bounds:
            return TemporalIntent(
                mode="time_range",
                from_ts=bounds[0],
                to_ts=bounds[1],
                matched_cues=(m_en_ym.group(0),),
            )

    # 2. Historical intent (when no explicit date bound was specified)
    m_hist = _HISTORICAL_INTENT_RE.search(q)
    if m_hist:
        return TemporalIntent(mode="historical", matched_cues=(m_hist.group(0),))

    # 3. Relative time-range cues
    m_yday = _YESTERDAY_RE.search(q)
    if m_yday:
        yday = ref_now - timedelta(days=1)
        start = datetime(yday.year, yday.month, yday.day, 0, 0, 0, tzinfo=timezone.utc)
        end = datetime(yday.year, yday.month, yday.day, 23, 59, 59, tzinfo=timezone.utc)
        return TemporalIntent(
            mode="time_range",
            from_ts=start.isoformat(),
            to_ts=end.isoformat(),
            matched_cues=("yesterday",),
        )

    m_days = _RECENT_DAYS_RE.search(q)
    if m_days:
        n_days = max(1, min(3650, int(m_days.group(1) or m_days.group(2))))
        return TemporalIntent(
            mode="time_range",
            from_ts=(ref_now - timedelta(days=n_days)).isoformat(),
            to_ts=ref_now.isoformat(),
            matched_cues=(m_days.group(0),),
        )

    if re.search(r"(?:上个月|\blast\s+month\b)", q, re.I):
        prev_mo = ref_now.month - 1 or 12
        prev_yr = ref_now.year if ref_now.month > 1 else ref_now.year - 1
        bounds = _month_bounds(prev_yr, prev_mo)
        if bounds:
            return TemporalIntent(mode="time_range", from_ts=bounds[0], to_ts=bounds[1], matched_cues=("last_month",))

    if re.search(r"(?:这个月|本月|\bthis\s+month\b)", q, re.I):
        bounds = _month_bounds(ref_now.year, ref_now.month)
        if bounds:
            return TemporalIntent(mode="time_range", from_ts=bounds[0], to_ts=bounds[1], matched_cues=("this_month",))

    if re.search(r"(?:上周|上一周|\blast\s+week\b)", q, re.I):
        return TemporalIntent(
            mode="time_range",
            from_ts=(ref_now - timedelta(days=7)).isoformat(),
            to_ts=ref_now.isoformat(),
            matched_cues=("last_week",),
        )

    if re.search(r"(?:去年|\blast\s+year\b)", q, re.I):
        yr = ref_now.year - 1
        return TemporalIntent(
            mode="time_range",
            from_ts=datetime(yr, 1, 1, 0, 0, 0, tzinfo=timezone.utc).isoformat(),
            to_ts=datetime(yr, 12, 31, 23, 59, 59, tzinfo=timezone.utc).isoformat(),
            matched_cues=("last_year",),
        )

    m_en_mo = _EN_MONTH_ONLY_RE.search(q)
    if m_en_mo:
        mo = _EN_MONTH_MAP.get(m_en_mo.group(1).lower(), 0)
        if 1 <= mo <= 12:
            yr = ref_now.year if mo <= ref_now.month else ref_now.year - 1
            bounds = _month_bounds(yr, mo)
            if bounds:
                return TemporalIntent(mode="time_range", from_ts=bounds[0], to_ts=bounds[1], matched_cues=(m_en_mo.group(0),))

    m_zh_mo = _ZH_MONTH_ONLY_RE.search(q)
    if m_zh_mo:
        mo = int(m_zh_mo.group(1))
        if 1 <= mo <= 12:
            yr = ref_now.year if mo <= ref_now.month else ref_now.year - 1
            bounds = _month_bounds(yr, mo)
            if bounds:
                return TemporalIntent(mode="time_range", from_ts=bounds[0], to_ts=bounds[1], matched_cues=(m_zh_mo.group(0),))

    # 4. Current-state / latest intent
    m_lat = _LATEST_INTENT_RE.search(q)
    if m_lat:
        return TemporalIntent(mode="latest", matched_cues=(m_lat.group(0),))

    return TemporalIntent()


__all__ = [
    "TemporalIntent",
    "classify_temporal_intent",
]
