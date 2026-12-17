"""数据结构定义，全部可序列化，便于落盘与评测对账。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    doc_id: str
    title: str
    path: str
    text: str
    doc_type: str = "policy"  # policy | summary | archive
    status: str = "active"  # active | superseded
    pages: list[tuple[int | None, str]] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    text: str
    page: int | None = None
    position: int = 0
    doc_type: str = "policy"
    status: str = "active"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


@dataclass
class Retrieved:
    chunk: Chunk
    score: float = 0.0
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Citation:
    index: int
    chunk_id: str
    doc_title: str
    section: str
    page: int | None
    snippet: str
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def label(self) -> str:
        where = f"第 {self.page} 页" if self.page else self.section
        return f"[{self.index}] 《{self.doc_title}》· {where}"


@dataclass
class Answer:
    question: str
    text: str
    contexts: list[Retrieved] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    mode: str = "llm"  # llm | extractive | routed
    debug: dict[str, Any] = field(default_factory=dict)
    # 引用回查发现的问题（数字/编号在其引用片段里找不到）。为空表示通过。
    warnings: list[str] = field(default_factory=list)

    def context_texts(self) -> list[str]:
        return [item.chunk.text for item in self.contexts]
