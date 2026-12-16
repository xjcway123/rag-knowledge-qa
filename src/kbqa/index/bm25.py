"""纯 Python BM25（Okapi），不依赖第三方检索库，便于在任意环境复现。

为什么需要它：向量检索对「编号、金额、专有系统名」这类字面精确匹配的召回不稳定，
BM25 正好互补，两路融合后再重排，是这次评测里收益最直接的一处改动。
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from ..text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.doc_len: list[int] = []
        self.avg_len: float = 0.0
        self.df: Counter = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.n_docs: int = 0

    def build(self, texts: list[str]) -> "BM25Index":
        self.doc_tokens = [tokenize(t) for t in texts]
        self.doc_len = [len(toks) for toks in self.doc_tokens]
        self.n_docs = len(texts)
        self.avg_len = (sum(self.doc_len) / self.n_docs) if self.n_docs else 0.0
        self.df = Counter()
        self.postings = defaultdict(list)
        for idx, toks in enumerate(self.doc_tokens):
            counts = Counter(toks)
            for term, tf in counts.items():
                self.df[term] += 1
                self.postings[term].append((idx, tf))
        return self

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 20) -> list[tuple[int, float]]:
        if not self.n_docs:
            return []
        q_terms = tokenize(query)
        if not q_terms:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in q_terms:
            if term not in self.postings:
                continue
            idf = self._idf(term)
            for doc_idx, tf in self.postings[term]:
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[doc_idx] / (self.avg_len or 1))
                scores[doc_idx] += idf * (tf * (self.k1 + 1)) / (denom or 1)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
        return [(int(i), float(s)) for i, s in ranked]

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "k1": self.k1,
                    "b": self.b,
                    "doc_tokens": self.doc_tokens,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        index = cls(k1=data.get("k1", 1.5), b=data.get("b", 0.75))
        # 复用 build 的统计逻辑
        tokens = data["doc_tokens"]
        index.doc_tokens = tokens
        index.doc_len = [len(t) for t in tokens]
        index.n_docs = len(tokens)
        index.avg_len = (sum(index.doc_len) / index.n_docs) if index.n_docs else 0.0
        for idx, toks in enumerate(tokens):
            for term, tf in Counter(toks).items():
                index.df[term] += 1
                index.postings[term].append((idx, tf))
        return index
