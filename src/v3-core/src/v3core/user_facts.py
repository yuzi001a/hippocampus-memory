"""High-confidence single-valued self-reports in the user half of a QA.

An entire utterance must match. No scanning assistant answers, transcripts,
embedded examples or other people's statements for a replacement value.
The key names a subject within the existing single-user Topic V2 store.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

TOPIC_PREFIX = "tv2_user_fact_"
CORRECTED = "用户纠正，旧说法有误"
TITLES = {
    "residence": "用户常住地",
    "workplace": "用户工作地点",
    "editor": "用户默认编辑器",
    "browser": "用户默认浏览器",
    "language": "用户默认回复语言",
}
FACT_TOPICS = frozenset(TOPIC_PREFIX + key for key in TITLES)
_DEFAULTS = {"编辑器": "editor", "浏览器": "browser", "回复语言": "language"}
_DEFAULT = r"(?:编辑器|浏览器|回复语言)"
_PLACE = r"[\u3400-\u9fff]{2,8}?"
_NAME = r"[a-zA-Z0-9\u3400-\u9fff][a-zA-Z0-9\u3400-\u9fff.+#_-]{0,23}(?: [A-Za-z0-9.+#_-]{1,16}){0,2}"
_EN_CITY = r"[A-Z][a-zA-Z'-]{1,24}(?: [A-Z][a-zA-Z'-]{1,24}){0,2}"
_CORRECTION = re.compile(r"^(?:纠正一下|更正一下|更正|我说错了|之前说错了|你记错了|我之前说错了)[，,:： ]*")
_NOW = r"(?P<now>现在|目前|如今|已经|已|最近)?"
# Single clauses only. In particular don't consume trailing purpose, travel,
# uncertainty or question words as part of a place name.
_UNCERTAIN = re.compile(
    r"如果|假如|可能|暂时|临时|打算|计划|想要|准备|希望|以后|明年|未来|不确定|"
    r"哪|什么|是否|还是|或者|是不是|吗|呢|吧|么|旅游|出差|开会|看看|的话|附近|"
    r"一段|几天|个月|周末|然后|同时|因为|为了|原来|以前|曾经|应该|也许|大概|好像|"
    r"[一二三四五六七八九十几半多]+[年天周]|不想|不再|的话|想搬|举例|假设|会不会|搬到哪|"
    r"(?i:\b(?:maybe|if|temporarily|probably|tomorrow|next|soon|or|and|nowhere)\b)"
)


@dataclass(frozen=True)
class UserFact:
    key: str
    value: str
    change: str = "add"
    previous: str = ""

    @property
    def text(self) -> str:
        return f"{TITLES[self.key]}为{self.value}"


def parse_statement(question: str) -> UserFact | None:
    s = question.strip().rstrip("。！!.").strip()
    if not s or len(s) > 100:
        return None
    transition = re.fullmatch(
        rf"我(?:以前|之前|原来)住在(?P<old>{_PLACE})[，, ]+(?:我)?(?:现在|最近|已经)"
        rf"(?:住在|搬到了?|搬家到)(?P<value>{_PLACE})了?", s,
    )
    if transition and "的" not in s and not _UNCERTAIN.search(transition["old"] + transition["value"]):
        return UserFact("residence", transition["value"], "evolve", transition["old"])
    if _UNCERTAIN.search(s):
        return None
    correction = _CORRECTION.match(s)
    if correction:
        s = s[correction.end():]
    if "的" in s.removeprefix("我的"):
        return None  # “我住在上海的朋友” refers to somebody else.
    m = re.fullmatch(
        rf"我{_NOW}(?:从(?P<old>{_PLACE}))?搬(?:家)?(?:到了|到|去|至)(?P<value>{_PLACE})了?", s,
    )
    if m:
        return UserFact("residence", m["value"], "correct" if correction else "evolve", m["old"] or "")
    m = re.fullmatch(
        rf"我(?:并)?(?:不是住在|不住在)(?P<old>{_PLACE})[，, ]+(?:我)?(?:(?:而是|是)(?:住在)?|住在)(?P<value>{_PLACE})", s,
    )
    if m:
        return UserFact("residence", m["value"], "correct", m["old"])
    for key, pattern in (
        ("residence", rf"我{_NOW}(?:住在|定居在|常住在?)(?P<value>{_PLACE})了?"),
        ("workplace", rf"我{_NOW}在(?P<value>{_PLACE})(?:工作|上班)了?"),
        ("workplace", rf"我的工作地点{_NOW}(?P<verb>是|在|改到|改为|换到)(?P<value>{_PLACE})了?"),
        ("default", rf"我的默认(?P<name>{_DEFAULT}){_NOW}(?P<verb>是|改用|改成|改为|换成) *"
                    rf"(?P<value>{_NAME})"),
        ("residence", rf"(?i:I (?P<now>now |currently )?live in )(?P<value>{_EN_CITY})"),
        ("workplace", rf"(?i:I (?P<now>now |currently )?work in )(?P<value>{_EN_CITY})"),
        ("residence", rf"(?i:I (?:have |just )?(?P<now>moved) (?:from (?P<old>{_EN_CITY}) )?to )(?P<value>{_EN_CITY})"),
    ):
        m = re.fullmatch(pattern, s)
        if m:
            fields = m.groupdict()
            if key == "default":
                key = _DEFAULTS[m["name"]]
            changed = fields.get("now") or fields.get("verb") not in (None, "是", "在")
            change = "correct" if correction else "evolve" if changed else "add"
            return UserFact(key, m["value"].removesuffix("了"), change, fields.get("old") or "")
    return None


def fact_query(query: str) -> tuple[str, bool] | None:
    """Only a direct, single-subject question can request a focused recall."""
    q = (query or "").strip().rstrip("?？。").strip()
    if len(q) > 72:
        return None
    when = r"(?P<when>现在|目前|如今|原来|之前|以前|曾经|过去)?"
    where = r"(?:哪里|哪儿|哪|哪个城市)"
    for key, pattern in (
        ("residence", rf"我{when}(?:住在?|常住在?|定居在?|搬到){where}了?"),
        ("workplace", rf"我{when}在{where}(?:工作|上班)"),
        ("workplace", rf"我的工作地点{when}(?:是|在){where}"),
        ("default", rf"我{when}的默认(?P<name>{_DEFAULT})是(?:什么|哪个)"),
        ("residence", r"where (?P<when>do|did) i (?:use to )?live(?: now)?"),
        ("workplace", r"where (?P<when>do|did) i (?:use to )?work(?: now)?"),
    ):
        m = re.fullmatch(pattern, q, re.I)
        if m:
            if key == "default":
                key = _DEFAULTS[m["name"]]
            return key, (m["when"] or "").lower() in ("之前", "以前", "原来", "曾经", "过去", "did")
    return None
