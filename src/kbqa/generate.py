"""生成层：严格约束 Prompt、引用编号回填、无 Key 时的抽取式兜底。"""

from __future__ import annotations

import re
from collections import Counter
from typing import Sequence

from .schema import Answer, Citation, Retrieved
from .text import split_sentences, tokenize

# 问「多久/多少/上限」这类问题时，答案必然是一个数量，不含数字的句子要降权
QUANTITY_RE = re.compile(r"多久|多少|几天|几个|几小时|几点|上限|阈值|比例|费率|时限|有效期|不少于|超过|达到")

# 引用回查用的数字/编号模式（金额、比例、代码、期限都算）
NUM_RE = re.compile(r"[0-9][0-9,]*(?:\.[0-9]+)?")


def _flat(text: str) -> str:
    """把数字文本归一：去掉逗号与空格，便于在片段里做包含判断。"""
    return re.sub(r"[\s,，]", "", text or "")

SYSTEM_PROMPT = (
    "你是基金产品要素与合规知识库问答助手，服务对象是客服与投顾助理，只依据给定的【资料】回答：\n"
    "1. 不得使用资料以外的知识，不得推测、不得补全不存在的条款；\n"
    "2. 每个结论后面用 [编号] 标注来源，编号与资料条目一一对应；\n"
    "3. 资料不足以回答时，直接说明「资料中未提及」并指出还缺什么信息，不要编造；\n"
    "4. 费率、比例、金额、期限、编号、系统名必须与资料原文完全一致，不得换算或近似；\n"
    "5. 若资料同时包含现行标准与已废止版本，以现行版本为准，并提示版本差异；\n"
    "6. 不提供投资建议、不预测涨跌、不承诺收益；遇到这类问题说明边界并引导转持牌投顾；\n"
    "7. 引用编号只在 [1] 到 [5] 之间，不得引用上下文中不存在的编号；\n"
    "8. 先给结论，再给适用条件，总字数控制在 300 字以内；直接输出答案，不要输出思考过程。\n"
    "9. 数值类问题要把资料里同一指标的多档取值、上限与例外一并列出（如现金 5 万与转账 20 万的两个阈值），不要只给最直接的一个数字。\n"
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
    """把正文切成「可独立作答的单元」：连续表格行合成一个单元，其余按句子切。

    另外把「…不得使用以下表述：」这类引言句与其后的列表项合并成一个单元，
    否则抽取只会拿到引言，答案里一个具体条款都没有。
    """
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
        # 引言句 + 紧随其后的列表项，合成一个单元
        if line.rstrip().endswith(("：", ":")):
            block = [line]
            j = i + 1
            while j < len(lines) and lines[j].lstrip().startswith(("-", "*", "1.", "2.", "3.", "4.")):
                block.append(lines[j].strip())
                j += 1
            if len(block) > 1:
                units.append("；".join(block))
                i = j
                continue
        units.extend(split_sentences(line))
        i += 1
    return [u for u in units if u.strip()]


def _extractive(question: str, contexts: Sequence[Retrieved], limit: int = 4) -> str:
    """无 LLM 时的抽取式回答：按「稀有词加权 + 数字命中」选单元，仍带引用编号，保证可核验。

    纯「词命中个数」有两个真实坑：口语填充词（一般、怎么办）在所有片段里都有，
    会把答案拽到不相干的句子上；问「多久/多少」时不含数字的句子基本不可能对。
    所以按词在候选集里的出现频率降权，并对含数字的单元加权。
    """
    if not contexts:
        return ABSTAIN
    q_tokens = set(tokenize(question))
    q_nums = {t for t in q_tokens if re.search(r"\d", t)}
    asks_quantity = bool(QUANTITY_RE.search(question))

    units: list[tuple[int, str, set[str]]] = []
    for idx, item in enumerate(contexts, start=1):
        for unit in _units(_clean_body(item.chunk.text)):
            text = unit.strip()
            if len(text) < 8:
                continue
            units.append((idx, text, set(tokenize(text))))
    if not units:
        return ABSTAIN

    df: Counter = Counter()
    for _, _, tokens in units:
        df.update(tokens)

    def weight(token: str) -> float:
        return 1.0 / (1.0 + 0.3 * df.get(token, 0))

    qw = {t: weight(t) for t in q_tokens}
    denom = sum(qw.values()) or 1.0

    picked: list[tuple[float, str, int]] = []
    for idx, text, tokens in units:
        inter = q_tokens & tokens
        if not inter:
            continue
        score = sum(qw[t] for t in inter) / denom
        has_digit = bool(re.search(r"\d", text))
        if asks_quantity:
            # 问数量却不含数字的句子，几乎一定不是答案
            score = score + 0.3 if has_digit else score * 0.6
        score += 0.6 * len(q_nums & tokens)  # 命中问题里的编号/数值，优先级最高
        score += 0.25 / idx  # 重排后的名次本身就是强信号：优先用最靠前的上下文
        picked.append((score, text, idx))
    if not picked:
        return ABSTAIN

    picked.sort(key=lambda x: -x[0])
    lines: list[str] = []
    selected: list[set[str]] = []
    for _, unit, idx in picked:
        toks = set(tokenize(unit))
        # 只去「几乎重复」的单元：同一句话被切成两半、或两个 chunk 重叠段互相覆盖
        if any(len(toks & s) / (len(toks | s) or 1) > 0.7 for s in selected):
            continue
        selected.append(toks)
        body = unit.strip().strip("。").replace("\n", "；").replace("。；", "；").strip("；")
        lines.append(f"{body}（[{idx}]）")
        if len(lines) >= limit:
            break
    return "；".join(lines) + "。"


def verify_citations(text: str, contexts: Sequence[Retrieved]) -> list[str]:
    """引用回查：句子里的数字/编号必须能在它引用的片段里找到。

    `parse_citations` 只保证编号在 1..N 之内，不保证「引用了对的段落」。
    这里做第二道闸：答了数字但没标引用、或标了引用但该片段没有这个数字，
    都会记录为 warning（不阻断输出，交给上层决定降级或加人工确认标记）。
    """
    if not contexts:
        return []
    pool = {i: _flat(item.chunk.text) for i, item in enumerate(contexts, start=1)}
    # 引用编号常写在句末标点之后（"……条款。[4]"），按标点切句会把它切到下一句，
    # 导致「有引用却判成没引用」。先把紧跟标点的 [n] 挪回标点前。
    text = re.sub(r"([。；\n])\s*((?:\[\d+\]\s*)+)", lambda m: m.group(2).strip() + m.group(1), text or "")
    # 整段引用池：答案常在结尾统一标一组引用，覆盖前面若干句，这也算合法
    all_cited = [int(c) for c in re.findall(r"\[(\d+)\]", text) if 1 <= int(c) <= len(contexts)]
    whole = " ".join(pool[i] for i in all_cited)
    warnings: list[str] = []
    for sent in re.split(r"[。；\n]", text):
        sent = sent.strip()
        if not sent:
            continue
        nums = [t for t in NUM_RE.findall(sent) if len(t) >= 2]
        if not nums:
            continue
        cited = [int(c) for c in re.findall(r"\[(\d+)\]", sent) if 1 <= int(c) <= len(contexts)]
        haystack = " ".join(pool[i] for i in cited) if cited else whole
        missing = [t for t in nums if _flat(t) not in haystack]
        if missing:
            where = f"[{'/'.join(map(str, cited))}]" if cited else "全部引用片段"
            warnings.append(f"数字 {missing} 不在{where}中：{sent[:40]}")
    return warnings


def generate_answer(
    question: str,
    contexts: Sequence[Retrieved],
    history: list[dict] | None,
    llm,
    debug: dict | None = None,
    sel_query: str | None = None,
) -> Answer:
    if not contexts:
        return Answer(question=question, text=ABSTAIN, contexts=list(contexts), mode="extractive")

    if llm is None or not getattr(llm, "available", False):
        # 选句用的是「补过书面术语的查询」：客户说「钱没到」，制度里写的是「赎回款到账」
        text = _extractive(sel_query or question, contexts)
        return Answer(
            question=question,
            text=text,
            contexts=list(contexts),
            citations=parse_citations(text, contexts),
            mode="extractive",
            warnings=verify_citations(text, contexts),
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
        warnings=verify_citations(text or "", contexts),
    )
    if debug is not None:
        answer.debug = debug
    return answer
