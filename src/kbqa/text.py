"""中文文本处理：分词、停用词、句子切分。BM25 与关键词打分都依赖这里。"""

from __future__ import annotations

import re
from functools import lru_cache

STOPWORDS = {
    "的", "了", "和", "与", "及", "或", "在", "是", "有", "为", "对", "从", "到", "就", "也",
    "都", "而", "并", "被", "把", "让", "给", "吗", "呢", "吧", "啊", "呀", "么", "什么",
    "怎么", "如何", "多少", "哪些", "哪个", "可以", "一个", "这个", "那个", "我们", "你们",
    "他们", "它", "我", "你", "他", "她", "请问", "一下", "需要", "应该", "是否", "能", "会",
}

_SENT_END = re.compile(r"(?<=[。！？；\n])")


@lru_cache(maxsize=1)
def _jieba():
    try:
        import jieba

        jieba.setLogLevel("ERROR")
        for word in ("青禾科技", "工单", "调休", "差旅", "报销", "年假", "灰度", "回滚"):
            jieba.add_word(word)
        return jieba
    except Exception:  # pragma: no cover - 无 jieba 时退化为字符 n-gram
        return None


def tokenize(text: str) -> list[str]:
    """分词并过滤停用词；英文/数字保持原样并统一小写。"""
    text = text.strip()
    if not text:
        return []
    jieba = _jieba()
    if jieba is not None:
        raw = jieba.lcut(text)
    else:  # pragma: no cover
        raw = re.findall(r"[a-zA-Z0-9\-\.]+|[\u4e00-\u9fa5]{2}", text)

    tokens: list[str] = []
    for tok in raw:
        tok = tok.strip().lower()
        if not tok or tok in STOPWORDS:
            continue
        if re.fullmatch(r"[\W_]+", tok):
            continue
        tokens.append(tok)
    return tokens


def split_sentences(text: str, max_len: int = 120) -> list[str]:
    """按中文句末标点切句，超长句子再按逗号兜底切分。"""
    parts = [p.strip() for p in _SENT_END.split(text) if p and p.strip()]
    out: list[str] = []
    for part in parts:
        if len(part) <= max_len:
            out.append(part)
            continue
        buf = ""
        for piece in re.split(r"(?<=[，,])", part):
            if len(buf) + len(piece) > max_len and buf:
                out.append(buf.strip())
                buf = piece
            else:
                buf += piece
        if buf.strip():
            out.append(buf.strip())
    return out


def snippets_to_text(sentences: list[str], limit: int = 3, max_chars: int = 260) -> str:
    picked = sentences[:limit]
    text = "".join(picked)
    return text[:max_chars]


def normalize_ws(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()
