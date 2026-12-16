"""查询改写：多查询扩展 + 指代消解。

两类改写分别解决两个真实失败：
1. 口语化提问 vs 制度书面语 —— 用同义改写扩大召回面；
2. 多轮追问里的「那…呢」「它」—— 用历史对话把指代补全，否则检索必然跑偏。
"""

from __future__ import annotations

import re

from .llm import LLMClient, extract_json_array
from .text import tokenize

PRONOUNS = ("它", "这个", "那个", "该", "上述", "这项", "那条", "此")
FOLLOWUP_MARKERS = ("那", "还有", "另外", "呢")

REWRITE_PROMPT = (
    "你是企业知识库检索助手。把用户问题改写成 {n} 条适合检索的独立查询，要求：\n"
    "1. 补全指代（结合对话历史）；2. 用制度/文档里的书面表述，而不是口语；\n"
    "3. 不要臆造答案，不要包含「请问」这类客套词；4. 每条控制在 20 字以内。\n"
    "只输出 JSON 数组，例如 [\"年假天数规定\",\"司龄与年假对应\"]。"
)


def _history_lines(history: list[dict] | None, limit: int = 4) -> str:
    if not history:
        return ""
    lines = []
    for item in history[-limit:]:
        role = "用户" if item.get("role") == "user" else "助手"
        lines.append(f"{role}：{item.get('content', '')[:200]}")
    return "\n".join(lines)


class QueryRewriter:
    def __init__(self, llm: LLMClient | None = None, num: int = 3):
        self.llm = llm
        self.num = max(1, num)

    # ------------------------------------------------------------------ rules
    def _rule_variants(self, question: str, history: list[dict] | None) -> list[str]:
        variants = [question]
        needs_context = any(p in question for p in PRONOUNS) or any(
            question.strip().startswith(m) for m in FOLLOWUP_MARKERS
        )
        if history and needs_context:
            last_user = next(
                (h.get("content", "") for h in reversed(history) if h.get("role") == "user"), ""
            )
            if last_user:
                resolved = f"{last_user.strip('？?')}，{question}"
                variants.append(re.sub(r"^那|^还有|^另外", "", resolved).strip())
        return [v for v in variants if v.strip()]

    # -------------------------------------------------------------------- llm
    def _llm_variants(self, question: str, history: list[dict] | None) -> list[str]:
        if self.llm is None or not self.llm.available:
            return []
        messages = [
            {"role": "system", "content": REWRITE_PROMPT.format(n=self.num)},
            {
                "role": "user",
                "content": (
                    f"对话历史：\n{_history_lines(history) or '（无）'}\n\n当前问题：{question}"
                ),
            },
        ]
        try:
            out = self.llm.chat(messages, temperature=0.2, max_tokens=300)
        except Exception:
            return []
        return extract_json_array(out)[: self.num]

    def rewrite(self, question: str, history: list[dict] | None = None) -> list[str]:
        variants = self._llm_variants(question, history)
        if not variants:
            variants = self._rule_variants(question, history)
        else:
            variants = [question, *variants]
        # 去重（保序）
        seen: set[str] = set()
        out: list[str] = []
        for item in variants:
            key = item.strip()
            if key and key not in seen:
                seen.add(key)
                out.append(key)
        return out


def keyword_query(question: str) -> str:
    """关键词式查询，只喂给 BM25：向量模型对「空格分隔的关键词串」不敏感，喂进去只会引入噪声。"""
    return " ".join(tokenize(question))
