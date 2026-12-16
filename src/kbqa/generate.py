"""生成层：严格约束 Prompt、引用编号回填、无 Key 时的抽取式兜底。"""

from __future__ import annotations

import re
from typing import Sequence

from .schema import Answer, Citation, Retrieved
from .text import split_sentences, tokenize

SYSTEM_PROMPT = (
    "你是企业制度知识库问答助手，只依据给定的【资料】回答，遵守以下规则：\n"
    "1. 不得使用资料以外的知识，不得推测、不得补全不存在的条款；\n"
    "2. 每个结论后面用 [编号] 标注来源，编号与资料条目一一对应；\n"
    "3. 资料不足以回答时，直接说明「资料中未提及」并指出还缺什么信息，不要编造；\n"
    "4. 金额、天数、时限、编号、系统名必须与资料原文完全一致，不得换算或近似；\n"
    "5. 若资料同时包含现行制度与已废止版本，以现行版本为准，并提示版本差异；\n"
    "6. 先给结论，再给适用条件，总字数控制在 300 字以内。"
)

ABSTAIN = "资料中未提及相关内容，无法据此回答该问题。"


def format_context(contexts: Sequence[Retrieved]) -> str:
    blocks = []
    for idx, item in enumerate(contexts, start=1):
        where = f"第 {item.chunk.page} 页" if item.chunk.page else item.chunk.section
        blocks.append(f"[{idx}] 《{item.chunk.doc_title}》·{where}\n{item.chunk.text}")
    return "\n\n".join(blocks)


def parse_citations(text: str, contexts: Sequence[Retrieved]) -> list[Citation]:
    used = {int(m) for m in re.findall(r"\[(\d+)\]", text)}
    citations: list[Citation] = []
    for idx in sorted(used):
        if 1 <= idx <= len(contexts):
            item = contexts[idx - 1]
            citations.append(
                Citation(
                    index=idx,
                    chunk_id=item.chunk.chunk_id,
                    doc_title=item.chunk.doc_title,
                    section=item.chunk.section,
                    page=item.chunk.page,
                    snippet=item.chunk.text[:160].replace("\n", " "),
                    score=round(float(item.score), 4),
                )
            )
    return citations


def _table_to_sentences(lines: list[str]) -> list[str]:
    """把 Markdown 表格还原成「列名：值；列名：值」的句子，便于抽取与引用。

    制度类问题大量答案是表格，纯文本抽取如果直接丢掉表格行，会答非所问。
    """
    rows = [ln.strip() for ln in lines if ln.strip().startswith("|")]
    if not rows:
        return []
    cells = [[c.strip() for c in row.strip("|").split("|")] for row in rows]
    header = cells[0]
    out: list[str] = []
    for row in cells[1:]:
        if all(re.fullmatch(r"[-: ]*", c) for c in row):
            continue
        pairs = []
        for idx, cell in enumerate(row):
            name = header[idx] if idx < len(header) and header[idx] else f"列{idx + 1}"
            pairs.append(f"{name}：{cell}")
        # 用逗号而不是分号，避免表格行被后续切句逻辑切碎
        out.append("，".join(pairs) + "。")
    return out


def _clean_body(text: str) -> str:
    """去掉 chunk 首行的「文档·章节」上下文标签，并把表格转成可读句子。"""
    lines = text.splitlines()
    if lines and lines[0].startswith("《"):
        lines = lines[1:]
    out: list[str] = []
    table_buf: list[str] = []
    for line in lines:
        if line.strip().startswith("|"):
            table_buf.append(line)
            continue
        if table_buf:
            out.extend(_table_to_sentences(table_buf))
            table_buf = []
        out.append(line)
    if table_buf:
        out.extend(_table_to_sentences(table_buf))
    return "\n".join(out).strip()


def _units(body: str) -> list[str]:
    """把正文切成「可独立作答的单元」：连续表格行合成一个单元，其余按句子切。"""
    lines = [ln for ln in body.splitlines() if ln.strip()]
    units: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        # 表格还原后的行形如「列名：值，列名：值」，连续多行视为同一张表
        if line.count("：") >= 2:
            block: list[str] = []
            while i < len(lines) and lines[i].count("：") >= 2:
                block.append(lines[i])
                i += 1
            units.append("\n".join(block))
            continue
        units.extend(split_sentences(line))
        i += 1
    return [u for u in units if u.strip()]


def _extractive(question: str, contexts: Sequence[Retrieved], limit: int = 4) -> str:
    """无 LLM 时的抽取式回答：按关键词覆盖度选单元，仍带引用编号，保证可核验。"""
    if not contexts:
        return ABSTAIN
    q_tokens = set(tokenize(question))
    q_nums = {t for t in q_tokens if re.search(r"\d", t)}
    picked: list[tuple[float, str, int]] = []
    for idx, item in enumerate(contexts, start=1):
        body = _clean_body(item.chunk.text)
        for unit in _units(body):
            if len(unit.strip()) < 8:
                continue
            s_tokens = set(tokenize(unit))
            hits = len(q_tokens & s_tokens)
            if hits == 0:
                continue
            # 命中问题里的数字/编号优先级更高：制度问答的答案往往就是那个值
            num_bonus = 0.6 * len(q_nums & s_tokens)
            rank_bonus = 0.08 / idx
            multi = 0.1 if unit.count("\n") else 0.0
            picked.append((((hits + num_bonus) / (len(q_tokens) or 1)) + rank_bonus + multi, unit, idx))
    if not picked:
        return ABSTAIN
    picked.sort(key=lambda x: -x[0])
    lines: list[str] = []
    seen: set[str] = set()
    covered: set[str] = set()
    for _, unit, idx in picked:
        key = unit.strip().strip("。")
        if key in seen:
            continue
        # 优先选「能带来新信息」的单元：避免三条都在说同一件事，导致答案不完整
        new_terms = (set(tokenize(unit)) & q_tokens) - covered
        if lines and not new_terms:
            continue
        seen.add(key)
        covered |= set(tokenize(unit)) & q_tokens
        body = key.replace("\n", "；").replace("。；", "；").strip("；")
        lines.append(f"{body}（[{idx}]）")
        if len(lines) >= limit:
            break
    return "；".join(lines) + "。"
    if not picked:
        return ABSTAIN
    picked.sort(key=lambda x: -x[0])
    lines: list[str] = []
    seen: set[str] = set()
    for _, sent, idx in picked:
        if sent in seen:
            continue
        seen.add(sent)
        lines.append(f"{sent.rstrip('。')}（[{idx}]）")
        if len(lines) >= limit:
            break
    return "；".join(lines) + "。"


def generate_answer(
    question: str,
    contexts: Sequence[Retrieved],
    history: list[dict] | None,
    llm,
    debug: dict | None = None,
) -> Answer:
    if not contexts:
        return Answer(question=question, text=ABSTAIN, contexts=list(contexts), mode="extractive")

    if llm is None or not getattr(llm, "available", False):
        text = _extractive(question, contexts)
        return Answer(
            question=question,
            text=text,
            contexts=list(contexts),
            citations=parse_citations(text, contexts),
            mode="extractive",
        )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        recent = "\n".join(
            f"{'用户' if h.get('role') == 'user' else '助手'}：{h.get('content', '')[:200]}"
            for h in history[-4:]
        )
        messages.append({"role": "user", "content": f"【对话历史】\n{recent}"})
    messages.append(
        {
            "role": "user",
            "content": f"【资料】\n{format_context(contexts)}\n\n【问题】\n{question}\n\n请按规则作答。",
        }
    )
    text = llm.chat(messages)
    answer = Answer(
        question=question,
        text=text or ABSTAIN,
        contexts=list(contexts),
        citations=parse_citations(text or "", contexts),
        mode="llm",
    )
    if debug is not None:
        answer.debug = debug
    return answer
