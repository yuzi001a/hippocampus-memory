"""分词器 — jieba 优先, CJK bi-gram + tri-gram 兜底, 统一双语与代码符号切分

使用策略:
1. 将文本按 CJK 连续段与非 CJK 段拆分（保留原始大小写以支持 camelCase 切分）
2. CJK 段: 优先尝试 jieba 精准模式分词（cut_all=False）; 不可用时走 CJK bi-gram + tri-gram 滑动窗口
3. 非 CJK / 代码段: 剥离包裹反引号与引号, 保留规范化的复合标识符（路径、点分模块、snake_case、camelCase、CLI flag）
   并按确定顺序输出子 token, 受固定 token 预算约束以控制 SQL ILIKE 扇出
4. 提供共享的中英文停用词过滤（全停用词查询 fail-open 回退）与 CJK 感知的关键词显著性判断
"""
from __future__ import annotations

import logging
import re
from typing import Sequence

logger = logging.getLogger("v3core.tokenizer")

_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\ufa00-\ufaff]+")
_CJK_SPLIT_RE = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\ufa00-\ufaff]+)")
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\ufa00-\ufaff]")
_HAS_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_NON_CJK_CHUNK_SPLIT_RE = re.compile(r"[\s,;!?()\[\]{}<>]+")
_CLI_FLAG_RE = re.compile(r"^--?[A-Za-z][A-Za-z0-9_-]*(?:=.*)?$")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_SUBTOKEN_SPLIT_RE = re.compile(r"[./\\:_=\-]+")

# Fixed token budget for build_query_tokens to bound SQL ILIKE fanout.
MAX_QUERY_TOKENS = 24

ENGLISH_STOPWORDS: frozenset[str] = frozenset({
    "a", "about", "again", "all", "also", "am", "an", "and", "any", "are",
    "as", "at", "be", "been", "being", "both", "but", "by", "can", "could",
    "did", "do", "does", "down", "each", "few", "for", "from", "had", "has",
    "have", "he", "her", "here", "hers", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "just", "may", "me", "might", "mine",
    "more", "most", "must", "my", "no", "not", "now", "of", "on", "once",
    "only", "or", "other", "our", "out", "over", "own", "same", "shall",
    "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "them", "then", "there", "these", "they", "this", "those", "to", "too",
    "up", "us", "very", "was", "we", "were", "what", "when", "where",
    "which", "who", "whom", "whose", "why", "will", "with", "would", "you",
    "your", "yours",
})

CJK_STOPWORDS: frozenset[str] = frozenset({
    "的", "了", "吗", "呢", "吧", "啊", "呀", "哦", "嗯",
    "在", "是", "我", "你", "他", "她", "它", "我们", "你们", "他们",
    "这", "那", "这个", "那个", "这些", "那些",
    "什么", "怎么", "怎样", "为什么", "哪里", "哪儿", "哪个", "哪些", "如何", "是否",
    "请问", "一下", "可以", "能够", "应该", "已经", "正在", "曾经",
    "关于", "以及", "和", "与", "或", "或者", "还是", "但是", "因为", "所以", "如果", "虽然", "而且",
    "都", "也", "就", "还", "又", "很", "非常", "比较", "有些", "一些", "一个", "一种",
    "没有", "不是", "不要", "不能",
})

STOPWORDS: frozenset[str] = ENGLISH_STOPWORDS | CJK_STOPWORDS

_jieba_available: bool | None = None


def _check_jieba() -> bool:
    global _jieba_available
    if _jieba_available is not None:
        return _jieba_available
    try:
        import jieba  # noqa: F401
        _jieba_available = True
    except ImportError:
        _jieba_available = False
    return _jieba_available


def has_cjk(text: str) -> bool:
    """Return True if ``text`` contains at least one CJK ideograph."""
    return bool(text and _CJK_CHAR_RE.search(text))


def cjk_bigrams(text: str, *, include_single_char: bool = True) -> list[str]:
    """Extract deduplicated CJK bigrams in deterministic order.

    When ``include_single_char`` is True (default), 1-character CJK runs are
    preserved as-is. When False, only 2-character bigrams from runs of length
    >= 2 are emitted.
    """
    if not text:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            if include_single_char and run not in seen:
                seen.add(run)
                out.append(run)
            continue
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            if bg not in seen:
                seen.add(bg)
                out.append(bg)
    return out


def is_stopword(token: str) -> bool:
    """Return True if ``token`` is a bilingual English/Chinese stopword."""
    if not token:
        return False
    return token.strip().lower() in STOPWORDS


def filter_stopwords(tokens: Sequence[str]) -> list[str]:
    """Filter bilingual stopwords with fail-open fallback when every token is a stopword."""
    items = [t for t in tokens if t]
    if not items:
        return []
    kept = [t for t in items if not is_stopword(t)]
    return kept if kept else list(items)


def is_salient_keyword_token(token: str, *, min_ascii_len: int = 3) -> bool:
    """CJK-aware salience predicate for keyword scoring and rare-term selection.

    - Rejects empty tokens and bilingual stopwords.
    - Retains 2-character (and longer) CJK words.
    - Filters 1-2 character ASCII noise (or < ``min_ascii_len``) while keeping
      meaningful ASCII words and compound code identifiers.
    """
    t = (token or "").strip().lower()
    if not t or is_stopword(t):
        return False
    if has_cjk(t):
        return len(t) >= 2
    return len(t) >= min_ascii_len


def _strip_wrapping_quotes_and_punct(piece: str) -> str:
    """Strip wrapping backticks, quotes, and sentence punctuation while preserving CLI flags/paths."""
    s = piece.strip()
    if not s:
        return ""
    # Iteratively strip wrapping backticks/quotes and outer sentence punctuation.
    prev = None
    while s and s != prev:
        prev = s
        s = s.strip("`'\"")
        s = s.rstrip(".,;:!?`'\"-~+*=|@#$%^&")
        if _CLI_FLAG_RE.match(s):
            # Preserve leading '-' / '--' for CLI flags like --max-chars.
            continue
        if s.startswith("/") and len(s) > 1 and _HAS_ALNUM_RE.search(s[1:]):
            # Preserve leading '/' for Unix paths like /tmp/file.py.
            continue
        s = s.lstrip(".,;:!?`'\"-~+*=|@#$%^&")
    return s


def _split_camel(segment: str) -> list[str]:
    if not segment:
        return []
    parts = [p for p in _CAMEL_BOUNDARY_RE.split(segment) if p]
    return parts if len(parts) > 1 else [segment]


def _extract_code_and_ascii_tokens(seg: str) -> list[str]:
    """Extract normalized compound code identifiers and deterministic sub-tokens from a non-CJK segment."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        cleaned = tok.strip("`'\"").lower()
        if not cleaned or not _HAS_ALNUM_RE.search(cleaned):
            return
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)

    for raw_piece in _NON_CJK_CHUNK_SPLIT_RE.split(seg):
        piece = _strip_wrapping_quotes_and_punct(raw_piece)
        if not piece or not _HAS_ALNUM_RE.search(piece):
            continue

        # Handle --flag=value or key=value by keeping the flag/key compound and emitting value parts.
        if "=" in piece:
            lhs, rhs = piece.split("=", 1)
            lhs_clean = _strip_wrapping_quotes_and_punct(lhs)
            rhs_clean = _strip_wrapping_quotes_and_punct(rhs)
            if lhs_clean:
                _add(lhs_clean)
                for sub in _SUBTOKEN_SPLIT_RE.split(lhs_clean):
                    sub = sub.strip("`'\"")
                    if not sub:
                        continue
                    for cpart in _split_camel(sub):
                        _add(cpart)
            if rhs_clean:
                _add(rhs_clean)
                for sub in _SUBTOKEN_SPLIT_RE.split(rhs_clean):
                    sub = sub.strip("`'\"")
                    if not sub:
                        continue
                    for cpart in _split_camel(sub):
                        _add(cpart)
            continue

        # 1. Preserve normalized compound identifier (e.g. recall_pool.py, v3core.recall_pool,
        #    getuserprofile, --max-chars, src/v3core/recall_pool.py).
        _add(piece)

        # 2. For file paths (containing / or \), also preserve intermediate path components
        #    such as the filename (e.g. recall_pool.py) before splitting further.
        if "/" in piece or "\\" in piece:
            path_parts = [p.strip("`'\"") for p in re.split(r"[/\\]+", piece) if p.strip("`'\"")]
            for pp in path_parts:
                _add(pp)
        else:
            path_parts = [piece]

        # 3. Split dotted modules / colon-separated symbols to preserve inner snake_case/camelCase
        #    identifiers (e.g. v3core.recall_pool -> recall_pool -> recall, pool).
        for pp in path_parts:
            dot_parts = [p.strip("`'\"") for p in re.split(r"[.:]+", pp) if p.strip("`'\"")]
            for dp in dot_parts:
                if "_" in dp or "-" in dp:
                    dp_no_leading_dash = dp.lstrip("-")
                    if dp_no_leading_dash:
                        _add(dp_no_leading_dash)
                # 4. Split snake_case / kebab-case / remaining separators and camelCase boundaries.
                for sub in _SUBTOKEN_SPLIT_RE.split(dp):
                    sub = sub.strip("`'\"")
                    if not sub:
                        continue
                    camel_parts = _split_camel(sub)
                    if len(camel_parts) > 1:
                        _add(sub)
                        for cp in camel_parts:
                            _add(cp)
                    else:
                        _add(sub)

    return out


def _extract_cjk_tokens(seg: str) -> list[str]:
    """Extract CJK tokens using jieba if available, otherwise 2-char bigrams + 3-char trigrams + full run."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        w = tok.strip()
        if w and w not in seen:
            seen.add(w)
            out.append(w)

    if _check_jieba():
        import jieba
        for word in jieba.cut(seg, cut_all=False):
            _add(word)
        return out

    n = len(seg)
    if n <= 2:
        _add(seg)
        return out

    # Emit 2-character CJK bigrams first so 2-char words survive even under tight token budgets.
    for i in range(n - 1):
        _add(seg[i : i + 2])
    # Emit 3-character CJK trigrams alongside bigrams.
    for i in range(n - 2):
        _add(seg[i : i + 3])
    # Keep full run for exact phrase hits.
    _add(seg)
    return out


def tokenize(text: str, *, max_tokens: int | None = None) -> list[str]:
    """RETURN: 去重且顺序稳定的分词 token 列表"""
    if not text:
        return []
    tokens: list[str] = []
    seen: set[str] = set()

    for seg in _CJK_SPLIT_RE.split(text):
        if not seg:
            continue
        if _CJK_RUN_RE.fullmatch(seg):
            seg_tokens = _extract_cjk_tokens(seg)
        else:
            seg_tokens = _extract_code_and_ascii_tokens(seg)
        for tk in seg_tokens:
            if tk not in seen:
                seen.add(tk)
                tokens.append(tk)
                if max_tokens is not None and len(tokens) >= max_tokens:
                    return tokens

    return tokens


def build_query_tokens(query: str, *, max_tokens: int = MAX_QUERY_TOKENS) -> list[str]:
    """RETURN: 经双语停用词过滤（全停用词 fail-open）并受预算上限约束的查询 token 列表"""
    raw_tokens = tokenize(query)
    filtered = filter_stopwords(raw_tokens)
    if max_tokens is not None and max_tokens > 0:
        return filtered[:max_tokens]
    return filtered


def score_keyword_on_text(title: str, tags: list[str], content: str, query_tokens: list[str]) -> float:
    """RETURN: 0.0-1.0 的关键词匹配分数"""
    if not query_tokens:
        return 0.0
    score = 0.0
    title_lower = title.lower()
    content_lower = content.lower() if content else ""
    tag_lower_list = [t.lower() for t in tags if isinstance(t, str)]

    for qt in query_tokens:
        if not qt:
            continue
        if qt in title_lower:
            score += 0.4
            continue
        tag_hit = False
        for tl in tag_lower_list:
            if qt in tl:
                score += 0.3
                tag_hit = True
                break
        if tag_hit:
            continue
        if content_lower and qt in content_lower:
            score += 0.25
    return min(score, 1.0)
