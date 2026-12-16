"""切分器：按 Markdown 标题层级与段落边界切块，PDF 按页切块。

设计要点：
1. 先按标题建「章节路径」，保证一个 chunk 不跨章节，避免把「年假」和「病假」的条款混在一块；
2. 章节内按段落打包，超出 chunk_size 时按句子滑窗切分并保留 overlap；
3. chunk 首行带上「文档 · 章节」上下文，降低同名词跨文档的歧义，正文保留原样供引用厤对。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..schema import Chunk, Document
from ..text import normalize_ws, split_sentences

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
PAGE_MARK = re.compile(r"^\s*<!--\s*page:\s*(\d+)\s*-->\s*$")


@dataclass
class Block:
    text: str
    section: str
    page: int | None


def _iter_markdown_blocks(text: str) -> list[Block]:
    """把 markdown 拆成「块（段落/表格/列表）+ 当前章节路径」。"""
    blocks: list[Block] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    page: int | None = None

    def flush() -> None:
        if not buf:
            return
        content = normalize_ws("\n".join(buf))
        if content:
            # 一级标题是文档名，不进章节路径，避免 chunk 首行重复
            section = " > ".join(title for level, title in stack if level >= 2) or "正文"
            blocks.append(Block(text=content, section=section, page=page))
        buf.clear()

    for raw in text.splitlines():
        line = raw.rstrip()
        page_match = PAGE_MARK.match(line)
        if page_match:
            flush()
            page = int(page_match.group(1))
            continue
        heading = HEADING.match(line.strip())
        if heading:
            flush()
            level = len(heading.group(1))
            title = heading.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            continue
        if not line.strip():
            flush()
            continue
        buf.append(line)
    flush()
    return blocks


def _pack(blocks: list[Block], chunk_size: int, overlap: int) -> list[tuple[str, int | None]]:
    """按段落打包，超长段落按句子滑窗切分。返回 [(text, page)]。"""
    out: list[tuple[str, int | None]] = []
    cur: list[str] = []
    cur_page: int | None = None

    def size(items: list[str]) -> int:
        return sum(len(item) + 1 for item in items)

    def emit() -> None:
        nonlocal cur, cur_page
        if cur:
            out.append(("\n".join(cur).strip(), cur_page))
        cur = []
        cur_page = None

    for block in blocks:
        text = block.text
        page = block.page

        if len(text) > chunk_size:
            # 超长段落：先落盘已积累内容，再按句子滑窗切分
            if cur:
                emit()
            sentences = split_sentences(text, max_len=max(40, chunk_size // 3))
            window: list[str] = []
            for sent in sentences:
                if window and size(window) + len(sent) > chunk_size:
                    joined = "\n".join(window)
                    out.append((joined.strip(), page))
                    tail = joined[-overlap:] if overlap > 0 else ""
                    window = [tail] if tail else []
                window.append(sent)
            if window:
                out.append(("\n".join(window).strip(), page))
            continue

        if cur and size(cur) + len(text) > chunk_size:
            prev = "\n".join(cur).strip()
            out.append((prev, cur_page))
            if overlap > 0:
                cur = [prev[-overlap:]]
            else:
                cur = []
            cur_page = page

        if not cur:
            cur_page = page
        cur.append(text)
        if cur_page is None:
            cur_page = page

    if cur:
        out.append(("\n".join(cur).strip(), cur_page))
    return [item for item in out if item[0].strip()]


def split_document(doc: Document, chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    blocks = _iter_markdown_blocks(doc.text)
    grouped: dict[str, list[Block]] = {}
    order: list[str] = []
    for block in blocks:
        key = f"{block.section}|{block.page}"
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(block)

    chunks: list[Chunk] = []
    index = 0
    for key in order:
        section, page_raw = key.rsplit("|", 1)
        page = int(page_raw) if page_raw not in {"None", ""} else None
        for text, packed_page in _pack(grouped[key], chunk_size, overlap):
            header = f"《{doc.title}》· {section}"
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{index:03d}",
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section=section,
                    text=f"{header}\n{text}",
                    page=page if page is not None else packed_page,
                    position=index,
                    doc_type=doc.doc_type,
                    status=doc.status,
                )
            )
            index += 1
    return chunks


def split_documents(docs: list[Document], chunk_size: int = 500, overlap: int = 50) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(split_document(doc, chunk_size=chunk_size, overlap=overlap))
    return chunks
