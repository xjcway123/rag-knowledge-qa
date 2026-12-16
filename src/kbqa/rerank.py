"""重排：cross-encoder（fastembed ONNX）→ LLM 打分 → 词面启发式，逐级降级。

降级是刻意的：本地没有 reranker 模型时仍然能跑通链路，但必须在结果里标明用的是哪种重排，
避免把「词面重排」的效果记成「bge-reranker」的效果。
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from .config import BASE_DIR
from .schema import Retrieved
from .text import tokenize

MODEL_CACHE = BASE_DIR / "storage" / "models"

CROSS_ENCODER_CANDIDATES = (
    "BAAI/bge-reranker-base",
    "jinaai/jina-reranker-v2-base-multilingual",
    "Xenova/bge-reranker-base",
)


class BaseReranker:
    name = "none"

    def rerank(self, query: str, candidates: Sequence[Retrieved]) -> list[Retrieved]:
        return list(candidates)


class LexicalReranker(BaseReranker):
    name = "lexical"

    def rerank(self, query: str, candidates: Sequence[Retrieved]) -> list[Retrieved]:
        q_tokens = set(tokenize(query))
        q_nums = {t for t in q_tokens if re.search(r"\d", t)}
        scored: list[Retrieved] = []
        for item in candidates:
            doc_tokens = set(tokenize(item.chunk.text))
            hit = len(q_tokens & doc_tokens) / (len(q_tokens) or 1)
            num_bonus = 0.15 * len(q_nums & doc_tokens) / (len(q_nums) or 1) if q_nums else 0.0
            title_hit = 0.1 if any(t in item.chunk.section for t in q_tokens) else 0.0
            item.rerank_score = float(hit + num_bonus + title_hit)
            scored.append(item)
        return sorted(scored, key=lambda x: -(x.rerank_score or 0))


def _rerank_text(text: str) -> str:
    """给重排模型的文本 = 「文档·章节」标题 + 结构化的正文。

    实测这个组合比原始 Markdown 更有效：标题提供主题先验，表格转成「列名：值」后
    语义更完整。直接去掉标题反而会让表格类片段的分数崩掉（章节名就是最关键的线索）。
    """
    from .generate import _clean_body

    lines = text.splitlines()
    head = lines[0] if lines and lines[0].startswith("《") else ""
    body = _clean_body(text)
    return f"{head}\n{body}".strip() if head else body


class CrossEncoderReranker(BaseReranker):
    name = "cross_encoder"

    def __init__(self, model_name: str | None = None):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        MODEL_CACHE.mkdir(parents=True, exist_ok=True)
        errors: list[str] = []
        models = [model_name] if model_name else list(CROSS_ENCODER_CANDIDATES)
        for name in models:
            if not name:
                continue
            try:
                self.model = TextCrossEncoder(model_name=name, cache_dir=str(MODEL_CACHE))
                self.model_name = name
                return
            except Exception as exc:  # pragma: no cover - 模型可用性依赖网络
                errors.append(f"{name}: {exc}")
        raise RuntimeError("没有可用的 cross-encoder 模型：" + "; ".join(errors)[:300])

    def rerank(self, query: str, candidates: Sequence[Retrieved]) -> list[Retrieved]:
        if not candidates:
            return []
        docs = [_rerank_text(item.chunk.text) for item in candidates]
        try:
            raw = list(self.model.rerank(query, docs))
        except Exception:
            raw = list(self.model.rerank(docs, query))
        scores = np.asarray([float(x) for x in raw], dtype=np.float32)
        for item, score in zip(candidates, scores):
            item.rerank_score = float(score)
        return sorted(candidates, key=lambda x: -(x.rerank_score or 0))


class LLMReranker(BaseReranker):
    name = "llm"

    PROMPT = (
        "你是检索结果排序器。给定用户问题和若干候选文档片段，请为每个片段打 0-10 的相关性分，"
        "只输出 JSON 数组，例如 [8,3,5]，顺序与输入一致，不要解释。"
    )

    def __init__(self, llm):
        self.llm = llm

    def rerank(self, query: str, candidates: Sequence[Retrieved]) -> list[Retrieved]:
        if not candidates or not getattr(self.llm, "available", False):
            return list(candidates)
        payload = "\n\n".join(
            f"片段{i + 1}：{item.chunk.text[:300]}" for i, item in enumerate(candidates)
        )
        messages = [
            {"role": "system", "content": self.PROMPT},
            {"role": "user", "content": f"用户问题：{query}\n\n{payload}"},
        ]
        try:
            out = self.llm.chat(messages, temperature=0, max_tokens=200)
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", out)]
            if len(nums) < len(candidates):
                return list(candidates)
            for item, score in zip(candidates, nums[: len(candidates)]):
                item.rerank_score = score / 10.0
            return sorted(candidates, key=lambda x: -(x.rerank_score or 0))
        except Exception:  # pragma: no cover - 网络/额度异常时保持原序
            return list(candidates)


def build_reranker(settings, llm=None) -> BaseReranker:
    backend = settings.rerank_backend.lower()
    if backend == "none":
        return BaseReranker()
    if backend == "lexical":
        return LexicalReranker()
    if backend == "llm" and llm is not None and getattr(llm, "available", False):
        return LLMReranker(llm)
    if backend in {"auto", "cross_encoder"}:
        try:
            return CrossEncoderReranker(settings.rerank_model if backend != "auto" else None)
        except Exception:
            if llm is not None and getattr(llm, "available", False):
                return LLMReranker(llm)
            return LexicalReranker()
    return LexicalReranker()
